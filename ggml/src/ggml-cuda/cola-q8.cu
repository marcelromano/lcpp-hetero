#include "cola-q8.cuh"

// t2692: ported from the production 35B (t2362 fork, 8289d29cb ggml/src/ggml-cuda/cola.cu, sections
// 2-4 under GGML_EXP_COLA): the decode-time fusions that end in a quantize_q8_1 -- norm+mul (bit 2 of
// GGML_COLA), residual add+norm+mul (bit 64), GDN gated norm (bit 8) and swiglu (bit 16). The gates
// kernel (bit 1) is not here: the unified tree already has it (fusion.cu, glue gates).
// The q8_1 blocks land in ctx.cola_q8_buf and the following mul_mat_vec_q picks them up
// (ggml_cuda_cola_pending_q8), which is what elides the separate quantize kernel.
#ifdef GGML_EXP_COLA

static __device__ __forceinline__ float cola_silu(float x) {
    return x / (1.0f + expf(-x));
}

#define COLA_Q8_BUF_BYTES (1u << 20)

static void * cola_q8_buffer(ggml_backend_cuda_context & ctx) {
    if (ctx.cola_q8_buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&ctx.cola_q8_buf, COLA_Q8_BUF_BYTES));
    }
    return ctx.cola_q8_buf;
}

// one q8_1 block per 32 lanes, as quantize_q8_1 does (xi: this lane's value, 0 for lanes past the end)
static __device__ __forceinline__ void cola_quant_lane(block_q8_1 * __restrict__ q, const int64_t e, const float xi, const bool valid) {
    float amax = fabsf(xi);
    float sum  = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);
    if (valid) {
        const float d = amax / 127.0f;
        const int8_t qv = amax == 0.0f ? 0 : roundf(xi / d);
        const int64_t ib  = e / QK8_1;
        const int     iqs = (int) (e % QK8_1);
        q[ib].qs[iqs] = qv;
        if (iqs == 0) {
            q[ib].ds = make_half2(d, sum);
        }
    }
}

// 2. [ADD(a, b) ->] RMS_NORM -> MUL(w) + quantize_q8_1. One block per row, the row in registers (NPT columns per thread);
//    block_reduce over per-thread partial sums col = tid + k*BS. Writes the f32 result (other consumers, e.g. the bf16
//    gate projections), optionally the sum (residual stream) and the q8_1 blocks into ctx.cola_q8_buf, where the following
//    mmvq nodes pick them up.
// ---------------------------------------------------------------------------------------------------------------------

template <int BS, int NPT, bool ADD>
static __global__ void __launch_bounds__(BS) cola_rms_q8_kernel(
        const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ sum_out, const float * __restrict__ w,
        float * __restrict__ dst, block_q8_1 * __restrict__ q,
        const int ncols, const int64_t s_a, const int64_t s_b, const int64_t s_sumo, const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    a += row*s_a;
    if constexpr (ADD) {
        b       += row*s_b;
        sum_out += row*s_sumo;
    }
    dst += (int64_t) row*ncols;
    q   += (int64_t) row*(ncols/QK8_1);

    float xv[NPT];
    float wv[NPT];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*BS;
        float v = 0.0f;
        float wk = 0.0f;
        if (col < ncols) {
            v = a[col];
            if constexpr (ADD) {
                v += b[col];
                sum_out[col] = v;
            }
            wk = w[col];   // issued with the activations: the norm weights are not waited for after the reduction
            tmp += v * v;
        }
        xv[k] = v;
        wv[k] = wk;
    }

    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*BS;
        float o = 0.0f;
        if (col < ncols) {
            o = scale * xv[k] * wv[k];
            dst[col] = o;
        }
        cola_quant_lane(q, (int64_t) col, o, col < ncols);
    }
}

bool ggml_cuda_cola_rms_q8_supported(const ggml_tensor * rms, const ggml_tensor * mul) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = x->ne[0];
    const int64_t nrows = x->ne[1];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || nrows < 1 || nrows > 8 || ncols % MATRIX_ROW_PADDING != 0 || ncols < 1024 || ncols > 8192) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, x) ||
        w->ne[0] != ncols || ggml_nelements(w) != ncols || !ggml_is_contiguous(w)) {
        return false;
    }
    const size_t need = (size_t) nrows * ncols / QK8_1 * sizeof(block_q8_1);
    return need <= COLA_Q8_BUF_BYTES;
}

template <int BS, int NPT, bool ADD>
static void cola_rms_q8_launch(const float * a, const float * b, float * sum_out, const float * w, float * dst, block_q8_1 * q,
        int ncols, int nrows, int64_t s_a, int64_t s_b, int64_t s_sum, float eps, cudaStream_t stream) {
    cola_rms_q8_kernel<BS, NPT, ADD><<<nrows, BS, 0, stream>>>(a, b, sum_out, w, dst, q, ncols, s_a, s_b, s_sum, eps);
}

template <int BS, bool ADD>
static void cola_rms_q8_dispatch(int ncols, const float * a, const float * b, float * sum_out, const float * w, float * dst, block_q8_1 * q,
        int nrows, int64_t s_a, int64_t s_b, int64_t s_sum, float eps, cudaStream_t stream) {
    const int npt = (ncols + BS - 1) / BS;
#define COLA_RMS_CASE(N) case N: cola_rms_q8_launch<BS, N, ADD>(a, b, sum_out, w, dst, q, ncols, nrows, s_a, s_b, s_sum, eps, stream); break;
    switch (npt) {
        COLA_RMS_CASE(1) COLA_RMS_CASE(2) COLA_RMS_CASE(3) COLA_RMS_CASE(4) COLA_RMS_CASE(5) COLA_RMS_CASE(6) COLA_RMS_CASE(7) COLA_RMS_CASE(8)
        COLA_RMS_CASE(9) COLA_RMS_CASE(10) COLA_RMS_CASE(11) COLA_RMS_CASE(12) COLA_RMS_CASE(13) COLA_RMS_CASE(14) COLA_RMS_CASE(15) COLA_RMS_CASE(16)
        COLA_RMS_CASE(17) COLA_RMS_CASE(18) COLA_RMS_CASE(19) COLA_RMS_CASE(20) COLA_RMS_CASE(21) COLA_RMS_CASE(22) COLA_RMS_CASE(23) COLA_RMS_CASE(24)
        COLA_RMS_CASE(25) COLA_RMS_CASE(26) COLA_RMS_CASE(27) COLA_RMS_CASE(28) COLA_RMS_CASE(29) COLA_RMS_CASE(30) COLA_RMS_CASE(31) COLA_RMS_CASE(32)
        default: GGML_ABORT("cola rms_q8: ncols out of range");
    }
#undef COLA_RMS_CASE
}

static int cola_rms_bs() {
    static const int bs = [] {
        const char * e = getenv("GGML_COLA_RMSBS");
        const int v = e ? std::atoi(e) : 1024;
        return (v == 256 || v == 512 || v == 1024) ? v : 1024;
    }();
    return bs;
}

template <bool ADD>
static void cola_rms_q8_run(ggml_backend_cuda_context & ctx, const ggml_tensor * a_t, const ggml_tensor * b_t, const ggml_tensor * sum_t,
        const ggml_tensor * rms, const ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int ncols = (int) a_t->ne[0];
    const int nrows = (int) a_t->ne[1];
    block_q8_1 * q = (block_q8_1 *) cola_q8_buffer(ctx);
    cudaStream_t stream = ctx.stream();
    const float * a_d = (const float *) a_t->data;
    const float * b_d = ADD ? (const float *) b_t->data : nullptr;
    float * sum_d = ADD ? (float *) sum_t->data : nullptr;
    const float * w_d = (const float *) w->data;
    float * dst_d = (float *) mul->data;
    const int64_t s_a   = a_t->nb[1] / sizeof(float);
    const int64_t s_b   = ADD ? b_t->nb[1] / sizeof(float) : 0;
    const int64_t s_sum = ADD ? sum_t->nb[1] / sizeof(float) : 0;
    switch (cola_rms_bs()) {
        case 256:  cola_rms_q8_dispatch<256,  ADD>(ncols, a_d, b_d, sum_d, w_d, dst_d, q, nrows, s_a, s_b, s_sum, eps, stream); break;
        case 1024: cola_rms_q8_dispatch<1024, ADD>(ncols, a_d, b_d, sum_d, w_d, dst_d, q, nrows, s_a, s_b, s_sum, eps, stream); break;
        default:   cola_rms_q8_dispatch<512,  ADD>(ncols, a_d, b_d, sum_d, w_d, dst_d, q, nrows, s_a, s_b, s_sum, eps, stream); break;
    }
    ctx.cola_q8_src1 = mul;
    ctx.cola_q8_ne0  = ncols;
    ctx.cola_q8_ne1  = nrows;
}

void ggml_cuda_cola_rms_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul) {
    cola_rms_q8_run<false>(ctx, rms->src[0], nullptr, nullptr, rms, mul);
}

void ggml_cuda_cola_add_rms_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul) {
    cola_rms_q8_run<true>(ctx, add->src[0], add->src[1], add, rms, mul);
}

const char * ggml_cuda_cola_pending_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    if (ctx.cola_q8_src1 == src1 && ctx.cola_q8_buf != nullptr && src1->ne[0] == ctx.cola_q8_ne0 && src1->ne[1] == ctx.cola_q8_ne1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1) {
        return (const char *) ctx.cola_q8_buf;
    }
    return nullptr;
}


// 3. GDN gated norm + quantize: RMS_NORM(x) * w * silu(z) per head row (ncols = head dim, 128), the f32 result and its q8_1
//    blocks (the input of ssm_out). As rms_norm_f32<256, true> followed by unary_gated_op_kernel<silu> (silu(z) * normed)
//    and quantize_q8_1: block of 256 threads, partial sums col = tid (zero for tid >= ncols).
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256) cola_gnorm_q8_kernel(
        const float * __restrict__ x, const float * __restrict__ z, const float * __restrict__ w, float * __restrict__ dst,
        block_q8_1 * __restrict__ q, const int ncols, const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t base = (int64_t) row * ncols;

    float v = 0.0f, wk = 0.0f, zk = 0.0f;
    float tmp = 0.0f;
    if (tid < ncols) {
        v  = x[base + tid];
        wk = w[tid];
        zk = z[base + tid];
        tmp += v * v;
    }
    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    float o = 0.0f;
    if (tid < ncols) {
        o = cola_silu(zk) * (scale * v * wk);
        dst[base + tid] = o;
    }
    cola_quant_lane(q, base + tid, o, tid < ncols);
}

bool ggml_cuda_cola_gnorm_q8_supported(const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * out) {
    const ggml_tensor * x = rms->src[0];
    const int64_t ncols = x->ne[0];
    const int64_t nel   = ggml_nelements(x);
    if (x->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols > 256 || ncols % QK8_1 != 0 || nel % MATRIX_ROW_PADDING != 0 || nel / MATRIX_ROW_PADDING < 1 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(z) || !ggml_is_contiguous(out) || !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, out) ||
        w->ne[0] != ncols || ggml_nelements(w) != ncols || !ggml_is_contiguous(w)) {
        return false;
    }
    return (size_t) nel / QK8_1 * sizeof(block_q8_1) <= COLA_Q8_BUF_BYTES;
}

void ggml_cuda_cola_gnorm_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * z,
        const ggml_tensor * out, const ggml_tensor * consumer_src1) {
    const ggml_tensor * x = rms->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int ncols = (int) x->ne[0];
    const int rows  = (int) (ggml_nelements(x) / ncols);
    cola_gnorm_q8_kernel<<<rows, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) z->data, (const float *) w->data,
        (float *) out->data, (block_q8_1 *) cola_q8_buffer(ctx), ncols, eps);
    ctx.cola_q8_src1 = consumer_src1;
    ctx.cola_q8_ne0  = consumer_src1->ne[0];
    ctx.cola_q8_ne1  = consumer_src1->ne[1];
}

// ---------------------------------------------------------------------------------------------------------------------

// 4. SWIGLU (split) + quantize_q8_1: dst = silu(gate) * up (as unary_gated_op_kernel<silu>) and its q8_1 blocks, the input
//    of ffn_down. One thread per element like quantize_q8_1 (32-lane groups).
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256) cola_swiglu_q8_kernel(
        const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ dst, block_q8_1 * __restrict__ q, const int64_t n) {
    const int64_t e = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    float v = 0.0f;
    if (e < n) {
        v = cola_silu(gate[e]) * up[e];
        dst[e] = v;
    }
    cola_quant_lane(q, e, v, e < n);
}

bool ggml_cuda_cola_swiglu_q8_supported(const ggml_tensor * glu) {
    const ggml_tensor * g = glu->src[0];
    const ggml_tensor * u = glu->src[1];
    if (!u || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(u) || !ggml_is_contiguous(glu) || !ggml_are_same_shape(g, u) || !ggml_are_same_shape(g, glu) ||
        glu->ne[2] != 1 || glu->ne[3] != 1 || glu->ne[1] > 8 || glu->ne[0] % MATRIX_ROW_PADDING != 0) {
        return false;
    }
    return (size_t) ggml_nelements(glu) / QK8_1 * sizeof(block_q8_1) <= COLA_Q8_BUF_BYTES;
}

void ggml_cuda_cola_swiglu_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * glu) {
    const int64_t n = ggml_nelements(glu);
    cola_swiglu_q8_kernel<<<(unsigned int) ((n + 255) / 256), 256, 0, ctx.stream()>>>((const float *) glu->src[0]->data, (const float *) glu->src[1]->data,
        (float *) glu->data, (block_q8_1 *) cola_q8_buffer(ctx), n);
    ctx.cola_q8_src1 = glu;
    ctx.cola_q8_ne0  = glu->ne[0];
    ctx.cola_q8_ne1  = glu->ne[1];
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. t2788: bloco `hc_*` do qwen4exp (hyper-connection). Por hc_mix o grafo tem
//      MUL_MAT(down_inject) -> SCALE(1/hc) -> [VIEW lo | VIEW inject] -> SILU(lo) -> MUL_MAT(up)
//    e depois SIGMOID(inject) -> SCALE(2) -> DSV4_HC_POST. Os tres primeiros lancamentos viram um so'
//    (esta kernel): escreve o resultado do SCALE (o `inject` e' lido adiante pela cadeia do gate),
//    escreve o SILU em F32 e os blocos q8_1 no mesmo layout de quantize_q8_1 -- o matvec seguinte pega
//    esses blocos por ggml_cuda_cola_pending_q8 e nao lanca o proprio quantize.
//    Rounding identico ao nao fundido: scale_f32 escreve `scale*x + bias` e o silu e' `x/(1+expf(-x))`
//    (as duas expressoes do fork); o q8_1 repete quantize_q8_1 linha a linha (d, qs, e ds=(d, d*sum_q)).
// ---------------------------------------------------------------------------------------------------------------------

// one q8_1 block per 32 lanes, byte-for-byte as quantize_q8_1 (quantize.cu): sum over the int8 quants
static __device__ __forceinline__ void cola_hc_quant_lane(block_q8_1 * __restrict__ q, const int64_t e, const float xi) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d  = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : roundf(xi / d);
    const int    sum = warp_reduce_sum<QK8_1, true>((int) qv);

    const int64_t ib  = e / QK8_1;
    const int     iqs = (int) (e % QK8_1);
    q[ib].qs[iqs] = qv;
    if (iqs > 0) {
        return;
    }
    q[ib].ds = make_half2(d, d * sum);
}

static __global__ void __launch_bounds__(256) cola_hc_lo_kernel(
        const float * __restrict__ x, float * __restrict__ scaled, float * __restrict__ silu_out,
        block_q8_1 * __restrict__ q, const float scale, const float bias,
        const int ncols, const int n_lo, const int n_pad,
        const int64_t s_x, const int64_t s_sc, const int64_t s_si) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*256 + threadIdx.x;
    const int t  = blockIdx.y;

    ggml_cuda_pdl_sync();
    if (i0 >= n_pad) {
        return;
    }

    const float * xr = x + t*s_x;
    float v = 0.0f;
    if (i0 < ncols) {
        v = scale*xr[i0] + bias;
        scaled[t*s_sc + i0] = v;
    }
    float sv = 0.0f;
    if (i0 < n_lo) {
        sv = v / (1.0f + expf(-v));
        silu_out[t*s_si + i0] = sv;
    }
    cola_hc_quant_lane(q, int64_t(t)*n_pad + i0, sv);
}

bool ggml_cuda_cola_hc_lo_supported(const ggml_tensor * sc, const ggml_tensor * silu) {
    const ggml_tensor * x = sc->src[0];
    const ggml_tensor * sv = silu->src[0];
    if (!x || !sv || sc->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(x, sc) || !ggml_is_contiguous(x) || !ggml_is_contiguous(sc) ||
        !ggml_is_contiguous(silu) || !ggml_are_same_shape(sv, silu)) {
        return false;
    }
    // a entrada do SILU e' a fatia [0, n_lo) do resultado do SCALE (o resto das linhas e' o `inject`)
    if (sv->op != GGML_OP_VIEW || sv->view_src != sc || sv->view_offs != 0 ||
        sv->nb[0] != sizeof(float) || sv->nb[1] != sc->nb[1] || sv->ne[0] <= 0 ||
        sv->ne[0] >= sc->ne[0] || sv->ne[1] != sc->ne[1]) {
        return false;
    }
    if (sc->ne[2] != 1 || sc->ne[3] != 1 || sc->ne[1] < 1 || sc->ne[1] > 8 || sc->ne[0] > 65536) {
        return false;
    }
    const int64_t n_lo = sv->ne[0];
    if (n_lo % QK8_1 != 0 || (size_t) ggml_nelements(silu) / QK8_1 * sizeof(block_q8_1) > COLA_Q8_BUF_BYTES) {
        return false;
    }
    return true;
}

void ggml_cuda_cola_hc_lo_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * sc, const ggml_tensor * silu) {
    const ggml_tensor * x  = sc->src[0];
    const ggml_tensor * sv = silu->src[0];

    const int     ncols = (int) sc->ne[0];
    const int     n_lo  = (int) sv->ne[0];
    const int     n_pad = (int) GGML_PAD(n_lo, MATRIX_ROW_PADDING);
    const int64_t s_x   = x->nb[1] / sizeof(float);
    const int64_t s_sc  = sc->nb[1] / sizeof(float);
    const int64_t s_si  = silu->nb[1] / sizeof(float);

    const dim3 grid((unsigned int) (n_pad / 256), (unsigned int) sc->ne[1], 1);
    cola_hc_lo_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (float *) sc->data, (float *) silu->data,
        (block_q8_1 *) cola_q8_buffer(ctx),
        ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1),
        ncols, n_lo, n_pad, s_x, s_sc, s_si);

    ctx.cola_q8_src1 = silu;
    ctx.cola_q8_ne0  = sv->ne[0];
    ctx.cola_q8_ne1  = sv->ne[1];
}

#endif // GGML_EXP_COLA
