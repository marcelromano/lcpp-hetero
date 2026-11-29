#pragma once
#include "common.cuh"
bool ggml_cuda_t2366_tc2_supported(ggml_backend_cuda_context &, const ggml_tensor *, int64_t);
void ggml_cuda_t2366_tc2_launch(ggml_backend_cuda_context &, const ggml_tensor *, const float *, float *, int64_t);
