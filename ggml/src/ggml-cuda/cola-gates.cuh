#pragma once
#include "common.cuh"

void ggml_cuda_cola_gdn_gates(ggml_backend_cuda_context &, const ggml_tensor * wa, const ggml_tensor * wb,
        const ggml_tensor * y, const ggml_tensor * dt, const ggml_tensor * decay, ggml_tensor * gate, ggml_tensor * beta);
