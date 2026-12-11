#include "a5-conv.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {
// Stage 32 adjacent tokens per channel. The padded row gives each lane a distinct bank.
static __global__ void conv_l2_tiled(ggml_cuda_t2307_conv_args a) {
    constexpr int tile_tokens = 32;
    constexpr int row_stride = tile_tokens + 3;
    constexpr int threads = 128;
    __shared__ float x_tile[128][row_stride];
    const int tid = threadIdx.x, group = blockIdx.x, seq = blockIdx.z;
    const int t0 = blockIdx.y * tile_tokens;
    const int nt = min(tile_tokens, a.tokens - t0);
    const float * x = a.x + seq*a.x2 + group*128*a.x1 + t0;
    const float * w = a.w + group*128*a.w1;
    for (int i = tid; i < 128*row_stride; i += threads) {
        const int c = i / row_stride, t = i % row_stride;
        if (t < nt + 3) {
            x_tile[c][t] = x[c*a.x1 + t];
        }
    }
    __syncthreads();

    if (group >= 2*a.kh) {
        float * out = a.out + seq*a.o2 + t0*a.o1 + group*128 + tid;
        const float w0 = w[tid*a.w1], w1 = w[tid*a.w1+1], w2 = w[tid*a.w1+2], w3 = w[tid*a.w1+3];
        float x0 = x_tile[tid][0], x1 = x_tile[tid][1], x2 = x_tile[tid][2];
        for (int t = 0; t < nt; ++t) {
            const float x3 = x_tile[tid][t+3];
            float v = x0*w0;
            v += x1*w1;
            v += x2*w2;
            v += x3*w3;
            out[t*a.o1] = ggml_cuda_op_silu_single(v);
            x0 = x1; x1 = x2; x2 = x3;
        }
        return;
    }

    const int lane = tid % 32;
    const int start = (tid / 32) * (tile_tokens / 4);
    const int end = min(start + tile_tokens / 4, nt);
    if (start >= end) {
        return;
    }
    const bool is_k = group >= a.kh;
    const float eps = is_k ? a.keps : a.qeps;
    const int h = is_k ? group - a.kh : group;
    float * out = (is_k ? a.k : a.q) + ((int64_t(seq)*a.tokens + t0)*a.kh + h)*128 + lane;
    float wt[4][4], xt[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32*j;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            wt[j][tap] = w[c*a.w1 + tap];
        }
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            xt[j][tap] = x_tile[c][start + tap];
        }
    }
    for (int t = start; t < end; ++t) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x3 = x_tile[lane + 32*j][t+3];
            float sum = xt[j][0]*wt[j][0];
            sum += xt[j][1]*wt[j][1];
            sum += xt[j][2]*wt[j][2];
            sum += x3*wt[j][3];
            v[j] = ggml_cuda_op_silu_single(sum);
            xt[j][0] = xt[j][1]; xt[j][1] = xt[j][2]; xt[j][2] = x3;
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ss += v[j]*v[j];
        }
        ss = warp_reduce_sum<32>(ss);
        const float r = rsqrtf(fmaxf(ss, eps*eps));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[t*int64_t(a.kh)*128 + 32*j] = r*v[j];
        }
    }
}
} // namespace
#endif

void ggml_cuda_t2307_conv_l2(ggml_backend_cuda_context & ctx, const ggml_cuda_t2307_conv_args & a) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    conv_l2_tiled<<<dim3(a.channels/128, (a.tokens+31)/32, a.seqs), 128, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, a);
#endif
}
