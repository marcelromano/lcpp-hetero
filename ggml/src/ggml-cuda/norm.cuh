#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);

// t2692 sk-fusao: decode-time fusions around RMS_NORM+MUL (production 35B, macros GGML_EXP_SK_*)
#if defined(GGML_EXP_SK_ADD_RMS) || defined(GGML_EXP_SK_FFN_TAIL) || defined(GGML_EXP_SK_RMS_GATE)
#define GGML_EXP_SK_NORM_FUSE
#define GGML_EXP_SK_MAX_TOKENS 16

void ggml_cuda_op_sk_add_rms(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul);

void ggml_cuda_op_sk_ffn_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, const ggml_tensor * mul,
        const ggml_tensor * add1, const ggml_tensor * add2, const ggml_tensor * rms, const ggml_tensor * mul2);

void ggml_cuda_op_sk_rms_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * silu, const ggml_tensor * mul2);

void ggml_cuda_op_sk_rms_gate_sig(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * sig, const ggml_tensor * mul2);
#endif // GGML_EXP_SK_*
void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
