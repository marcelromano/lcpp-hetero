#pragma once

#include "common.cuh"

// Keep the sealed reduction tree where production HIP rounding order matters.
// The generic HIP helper uses a different DPP tree for floating-point sums.
template<int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum_sealed(float x) {
#if defined(GGML_USE_HIP)
#pragma unroll
    for (int offset = width / 2; offset > 0; offset /= 2) {
        x += ggml_cuda_shfl_xor(x, offset, width);
    }
    return x;
#else
    return warp_reduce_sum<width, only_lane0_is_used>(x);
#endif
}
