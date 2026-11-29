#pragma once
#include "ggml.h"
#include "llama-moe-mailbox.h"
#include <cstring>

// Select, do not add: biases/activations in the inactive branch need not be
// zero. Preserve every (token, rank), including duplicate expert IDs. Router
// weighting and canonical rank reduction remain outside this operation.
inline void llama_moe_merge_rows(ggml_tensor * dst, const ggml_tensor * gpu,
        const ggml_tensor * cpu, const ggml_tensor * ids, int ith, int nth, void * userdata) {
    GGML_ASSERT(ith == 0 && nth == 1);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && gpu->type == GGML_TYPE_F32 && cpu->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(dst, gpu) && ggml_are_same_shape(dst, cpu));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(ids->ne[0] == dst->ne[1] && ids->ne[1] == dst->ne[2] && dst->ne[3] == 1);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && gpu->nb[0] == sizeof(float) && cpu->nb[0] == sizeof(float));
    const auto * routes = static_cast<const int32_t *>(ids->data);
    const auto * mailbox = static_cast<const llama_moe_mailbox *>(userdata);
    GGML_ASSERT(mailbox && mailbox->matches(routes, size_t(ggml_nelements(ids))));
    for (int64_t token = 0; token < dst->ne[2]; ++token) {
        for (int64_t rank = 0; rank < dst->ne[1]; ++rank) {
            const ggml_tensor * src = routes[token*dst->ne[1] + rank] >= 0 ? cpu : gpu;
            memcpy(static_cast<char *>(dst->data) + token*dst->nb[2] + rank*dst->nb[1],
                   static_cast<const char *>(src->data) + token*src->nb[2] + rank*src->nb[1],
                   size_t(dst->ne[0])*sizeof(float));
        }
    }
}
