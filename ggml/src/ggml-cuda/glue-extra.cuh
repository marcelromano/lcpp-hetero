#pragma once

// t2692: glue fusions ported from the production 35B (see glue-extra.cu). Declared separately so
// fusion.cu only needs one call site; everything is inert unless the fusion/env switch is on.
#ifdef GGML_EXP_COLA
#include "common.cuh"

// conv-state chain of the production regime + q8_1-producing norm/activation fusions (lever 1)
int ggml_cuda_try_glue_state_chain(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
#endif // GGML_EXP_COLA
