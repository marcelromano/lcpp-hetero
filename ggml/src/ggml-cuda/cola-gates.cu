#include "cola-gates.cuh"
#include "convert.cuh"

// COLA gates only. No Q8 hand-off, global counters, or cross-stream scratch.
// Keep MMVF's per-thread pair order and avoid applying any projection scale.
template <int NT>
static __global__ void cola_gdn_gates_kernel(const nv_bfloat16 * wa, const nv_bfloat16 * wb, const float2 * y,
        const float * dt, const float * decay, float * gate, float * beta, int k, int heads) {
    extern __shared__ float scratch[];
    const int h = blockIdx.x;
    const bool is_beta = blockIdx.y != 0;
    const auto * w = reinterpret_cast<const uint32_t *>((is_beta ? wb : wa) + int64_t(h)*k*2);
    float sum[NT] = {};
    constexpr int U = NT <= 2 ? 8 : (NT <= 4 ? 4 : 2);
    int j = threadIdx.x;
    for (; j + (U - 1)*blockDim.x < unsigned(k); j += U*blockDim.x) {
        uint32_t wi[U];
        float2 yi[U][NT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = j + u*blockDim.x;
            wi[u] = w[c];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                yi[u][t] = y[t*k + c];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const auto * x = reinterpret_cast<const nv_bfloat16 *>(&wi[u]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                ggml_cuda_mad(sum[t], ggml_cuda_cast<float>(x[0]), yi[u][t].x);
                ggml_cuda_mad(sum[t], ggml_cuda_cast<float>(x[1]), yi[u][t].y);
            }
        }
    }
    for (; j < k; j += blockDim.x) {
        const uint32_t bits = w[j];
        const auto * x = reinterpret_cast<const nv_bfloat16 *>(&bits);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float2 v = y[t*k + j];
            ggml_cuda_mad(sum[t], ggml_cuda_cast<float>(x[0]), v.x);
            ggml_cuda_mad(sum[t], ggml_cuda_cast<float>(x[1]), v.y);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = block_reduce<block_reduce_method::SUM>(sum[t], scratch);
        if (threadIdx.x == 0) {
            if (is_beta) {
                beta[t*heads + h] = 1.0f/(1.0f + expf(-v));
            } else {
                const float z = v + dt[h];
                gate[t*heads + h] = decay[h]*(z > 20.0f ? z : log1pf(expf(z)));
            }
        }
        __syncthreads();
    }
}

void ggml_cuda_cola_gdn_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * wa, const ggml_tensor * wb,
        const ggml_tensor * y, const ggml_tensor * dt, const ggml_tensor * decay, ggml_tensor * gate, ggml_tensor * beta) {
    const int heads = wa->ne[1], k = wa->ne[0]/2;
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int warp = dev.warp_size;
    const int max_block = dev.cc > GGML_CUDA_CC_OFFSET_AMD && dev.cc < GGML_CUDA_CC_RDNA1 ? 128 : 256;
    int block = warp;
    for (int b = 2*warp; b <= max_block; b += warp) {
        if ((k + b - 1)/b < (k + block - 1)/block) {
            block = b;
        }
    }
    const dim3 grid(heads, 2);
    const auto launch = [&](auto n) {
        cola_gdn_gates_kernel<decltype(n)::value><<<grid, block, warp*sizeof(float), ctx.stream()>>>(
            (const nv_bfloat16 *) wa->data, (const nv_bfloat16 *) wb->data, (const float2 *) y->data,
            (const float *) dt->data, (const float *) decay->data, (float *) gate->data, (float *) beta->data, k, heads);
    };
    switch (y->ne[1]) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported COLA gate token count");
    }
}
