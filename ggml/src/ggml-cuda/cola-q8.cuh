#pragma once

// t2692: q8_1-producing decode-time fusions of the production 35B (t2362 fork, cola.cu sections 2-4).
// Runtime switches (fusion.cu): GGML_CUDA_GLUE_COLA_Q8=1, or the production bits of GGML_COLA
// 2 (norm+mul), 8 (gated norm), 16 (swiglu), 64 (add+norm+mul) -- see ggml/include/ggml-glue.h.
#ifdef GGML_EXP_COLA
#include "common.cuh"

// ADD(a, b) -> RMS_NORM -> MUL(w) + quantize_q8_1: also writes the sum (the residual stream)
bool ggml_cuda_cola_rms_q8_supported(const ggml_tensor * rms, const ggml_tensor * mul);
void ggml_cuda_cola_rms_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul);
void ggml_cuda_cola_add_rms_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul);

// GDN gated norm RMS_NORM(x)*w * silu(z) + quantize_q8_1 of the result (input of ssm_out)
bool ggml_cuda_cola_gnorm_q8_supported(const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * out);
void ggml_cuda_cola_gnorm_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * z,
        const ggml_tensor * out, const ggml_tensor * consumer_src1);

// SWIGLU (split gate/up) + quantize_q8_1 of the result (input of ffn_down)
bool ggml_cuda_cola_swiglu_q8_supported(const ggml_tensor * glu);
void ggml_cuda_cola_swiglu_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * glu);

// pre-quantized activations produced by the kernels above (nullptr when src1 is not the pending tensor)
const char * ggml_cuda_cola_pending_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * src1);

// t2788: hc_lo do qwen4exp -- SCALE(1/hc) -> [VIEW lo | VIEW inject] -> SILU(lo): um lancamento que
// escreve o resultado do SCALE, o SILU em F32 e os blocos q8_1 do SILU (o matvec seguinte os pega).
bool ggml_cuda_cola_hc_lo_supported(const ggml_tensor * sc, const ggml_tensor * silu);
void ggml_cuda_cola_hc_lo_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * sc, const ggml_tensor * silu);

#endif // GGML_EXP_COLA
