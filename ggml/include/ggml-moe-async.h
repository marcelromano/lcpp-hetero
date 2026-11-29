#pragma once
#include "ggml-backend.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Experimental native MoE protocol. Backend owns mapped mailboxes, worker and
// DMA events. The model owns weights/LRU; callbacks only run on ONE worker.
struct ggml_moe_async_upload { void * dst; const void * src; size_t bytes; uint64_t tag; };
struct ggml_moe_async_callbacks {
    void * user;
    size_t (*plan)(void *, int layer, const int32_t *, int tokens, int used,
                   int32_t * slots, uint8_t * misses, struct ggml_moe_async_upload *, size_t capacity);
    void (*compute)(void *, int layer, const float *, const int32_t *, const uint8_t *,
                    int tokens, int used, float * output);
    void (*filled)(void *, uint64_t tag);
};
struct ggml_moe_async_api {
    void * (*create)(ggml_backend_t, struct ggml_moe_async_callbacks, int mode, int embd, int max_tokens, int used, size_t upload_bytes);
    void (*destroy)(void *);
    void * (*layer)(void *, int);
    void (*flush)(void *);
};
// userdata is a backend-owned layer handle; stage 0 publishes inputs and
// returns slot IDs, stage 1 merges completed CPU misses with GPU hits.
struct ggml_moe_async_op { void * layer; int stage; };
GGML_API void ggml_moe_async_marker(struct ggml_tensor *, int, int, void *);
#ifdef __cplusplus
}
#endif
