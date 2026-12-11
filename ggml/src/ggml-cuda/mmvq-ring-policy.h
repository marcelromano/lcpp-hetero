#pragma once

// Shared, backend-free policy of the contiguous MMVQ ring (CUDA) and of the
// caller that has to prove the readable tail. Header-only so ggml-cuda.cu and
// the ring kernel agree on the same quant list and the same tail size (t2662).

#include "ggml.h"

// Bytes the ring may read past the last logical row byte: the last 16 B chunk
// of a row is copied whole, and rows are byte-packed (bs is not a multiple of
// 16), so at most 15 bytes of the final chunk are outside the row.
static constexpr size_t GGML_CUDA_MMVQ_RING_TAIL = 15;

static constexpr __host__ __device__ bool ggml_cuda_mmvq_ring_quant(ggml_type type) {
    return type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ2_XXS ||
           type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS ||
           type == GGML_TYPE_Q2_K;
}
