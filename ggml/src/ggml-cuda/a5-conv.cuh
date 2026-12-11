#pragma once
#include "common.cuh"
struct ggml_cuda_t2307_conv_args {
    const float * x; const float * w;
    float * out; float * q; float * k;
    int64_t x1, x2, w1, o1, o2;
    int channels, kh, tokens, seqs;
    float qeps, keps;
};
void ggml_cuda_t2307_conv_l2(ggml_backend_cuda_context &, const ggml_cuda_t2307_conv_args &);
