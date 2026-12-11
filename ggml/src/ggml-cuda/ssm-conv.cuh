#include "common.cuh"

void ggml_cuda_op_ikcs_replay(ggml_backend_cuda_context &, const ggml_tensor *,
                             const ggml_tensor *, ggml_tensor *, ggml_tensor *);

void ggml_cuda_op_ikcs_conv(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);
