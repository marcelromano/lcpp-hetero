#pragma once
#include "ggml-moe-async-core.h"

#ifdef GGML_USE_HIP
struct moe_async_session {
    int device = 0;
    hipStream_t fill_stream = nullptr;
    moe_async_core core;

    static void hip_init_thread(void * user) {
        auto * s = (moe_async_session *) user;
        CUDA_CHECK(hipSetDevice(s->device));
    }
    static void * hip_submit(void * user, const ggml_moe_async_upload & u, const void * stage) {
        auto * s = (moe_async_session *) user;
        CUDA_CHECK(hipMemcpyAsync(u.dst, stage, u.bytes, hipMemcpyHostToDevice, s->fill_stream));
        hipEvent_t event = nullptr;
        CUDA_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
        CUDA_CHECK(hipEventRecord(event, s->fill_stream));
        return (void *) event;
    }
    static int hip_poll(void * user, void * handle, bool wait) {
        GGML_UNUSED(user);
        hipEvent_t event = (hipEvent_t) handle;
        hipError_t rc = wait ? hipEventSynchronize(event) : hipEventQuery(event);
        if (rc == hipErrorNotReady) { return 0; }
        CUDA_CHECK(rc);
        CUDA_CHECK(hipEventDestroy(event));
        return 1;
    }
};

static __global__ void k_moe_async_publish(const int32_t * ids, const float * x,
        int32_t * h_ids, float * h_x, uint32_t * flags, uint32_t generation, int nr, int nx) {
    for (int i = threadIdx.x; i < nr; i += blockDim.x) { h_ids[i] = ids[i]; }
    for (int i = threadIdx.x; i < nx; i += blockDim.x) { h_x[i] = x[i]; }
    __threadfence_system(); // every writer, not just the flag-publishing lane
    __syncthreads();
    if (!threadIdx.x) { __hip_atomic_store(flags, generation, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); __threadfence_system(); }
}
static __device__ bool moe_async_wait(uint32_t * flags, int which, uint32_t generation) {
    const unsigned long long start = wall_clock64();
    while (((volatile uint32_t *) flags)[which] != generation) {
        const unsigned long long now = wall_clock64();
        if ((long long) (now - start) > 3000000000LL) { // 30s at 100 MHz wall_clock64
            ((volatile uint32_t *) flags)[4] = (uint32_t) (start & 0xffffffffu);
            ((volatile uint32_t *) flags)[5] = (uint32_t) (start >> 32);
            ((volatile uint32_t *) flags)[6] = (uint32_t) (now & 0xffffffffu);
            ((volatile uint32_t *) flags)[7] = (uint32_t) (now >> 32);
            ((volatile uint32_t *) flags)[8] = (uint32_t) which;
            ((volatile uint32_t *) flags)[9] = (uint32_t) blockIdx.x;
            __threadfence_system();
            ((volatile uint32_t *) flags)[3] = 1;
            __threadfence_system();
            return false;
        }
        if (which == 1) { __builtin_amdgcn_s_sleep(2); }
        else { __builtin_amdgcn_s_sleep(127); }
    }
    __threadfence_system();
    return true;
}
static __global__ void k_moe_async_split_wait(const int32_t * h_slots, int32_t * slots,
        uint32_t * flags, uint32_t generation, int nr) {
    __shared__ bool s_ok;
    if (!threadIdx.x) { s_ok = moe_async_wait(flags, 1, generation); }
    __syncthreads();
    if (!s_ok) {
        for (int i = threadIdx.x; i < nr; i += blockDim.x) { slots[i] = 0; }
        return;
    }
    for (int i = threadIdx.x; i < nr; i += blockDim.x) { slots[i] = h_slots[i]; }
}
static __global__ void k_moe_async_hosted_merge(const float * hits, const float * misses,
        const uint8_t * mask, float * out, uint32_t * flags, uint32_t generation, int embd, int n) {
    __shared__ bool s_ok;
    if (!threadIdx.x) { s_ok = moe_async_wait(flags, 2, generation); }
    __syncthreads();
    const bool ok = s_ok;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        out[i] = ok ? (mask[i/embd] ? misses[i] : hits[i]) : __int_as_float(0x7fffffff);
    }
}
static void * ggml_cuda_moe_async_create(ggml_backend_t backend, ggml_moe_async_callbacks cb,
        int mode, int embd, int max_tokens, int used, size_t upload_bytes) {
    GGML_ASSERT((mode == 1 || mode == 2) && max_tokens > 0 && max_tokens <= 32 && used > 0 && used <= 64);
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    std::unique_ptr<moe_async_session> s(new moe_async_session());
    s->device = ctx->device;
    CUDA_CHECK(hipSetDevice(s->device));
    CUDA_CHECK(hipStreamCreateWithFlags(&s->fill_stream, hipStreamNonBlocking));
    GGML_ASSERT(upload_bytes > 0 && upload_bytes <= 16*1024*1024/3);
    size_t n_slots = 16*1024*1024 / upload_bytes;
    void * staging = nullptr;
    CUDA_CHECK(hipHostMalloc(&staging, n_slots * upload_bytes, hipHostMallocDefault));
    std::memset(staging, 0, n_slots * upload_bytes);
    auto * result = s.release();
    moe_async_dma_ops dops = { result, moe_async_session::hip_init_thread, moe_async_session::hip_submit, moe_async_session::hip_poll };
    result->core.start(mode, embd, max_tokens, used, cb, dops, staging, upload_bytes, n_slots);
    return result;
}
static void ggml_cuda_moe_async_destroy(void * ptr) {
    auto * s = (moe_async_session *) ptr;
    s->core.stop();
    CUDA_CHECK(hipSetDevice(s->device));
    CUDA_CHECK(hipDeviceSynchronize()); // teardown only, all device mailbox readers must be gone
    for (auto & kv : s->core.layers) { CUDA_CHECK(hipHostFree(kv.second->allocation)); }
    CUDA_CHECK(hipStreamDestroy(s->fill_stream));
    CUDA_CHECK(hipHostFree(s->core.staging));
    delete s;
}
static void * ggml_cuda_moe_async_layer(void * ptr, int il) {
    auto * s = (moe_async_session *) ptr;
    auto it = s->core.layers.find(il);
    if (it != s->core.layers.end()) { return it->second->ops; }
    std::unique_ptr<moe_async_layer_state> l(new moe_async_layer_state());
    l->owner = s; l->il = il;
    size_t nr = size_t(s->core.max_tokens)*s->core.used, nx = size_t(s->core.max_tokens)*s->core.embd;
    size_t bytes = 64 + 2*nr*sizeof(int32_t) + nr*sizeof(uint32_t) + (nx + nr*s->core.embd)*sizeof(float);
    CUDA_CHECK(hipSetDevice(s->device));
    CUDA_CHECK(hipHostMalloc(&l->allocation, bytes, hipHostMallocMapped | hipHostMallocCoherent));
    memset(l->allocation, 0, bytes);
    void * device = nullptr;
    CUDA_CHECK(hipHostGetDevicePointer(&device, l->allocation, 0));
    auto layout = [&](char * p, bool host) {
        uint32_t * flags = (uint32_t *) p; p += 64;
        int32_t * ids = (int32_t *) p; p += nr*sizeof(int32_t);
        int32_t * slots = (int32_t *) p; p += nr*sizeof(int32_t);
        uint8_t * miss = (uint8_t *) p; p += nr*sizeof(uint32_t);
        float * x = (float *) p; p += nx*sizeof(float);
        float * output = (float *) p;
        if (host) { l->h_flags=flags; l->h_ids=ids; l->h_slots=slots; l->h_miss=miss; l->h_x=x; l->h_output=output; }
        else { l->d_flags=flags; l->d_ids=ids; l->d_slots=slots; l->d_miss=miss; l->d_x=x; l->d_output=output; }
    };
    layout((char *) l->allocation, true); layout((char *) device, false);
    l->ops[0] = { l.get(), 0 }; l->ops[1] = { l.get(), 1 };
    auto * result = l->ops;
    s->core.layers.emplace(il, std::move(l));
    return result;
}
static void ggml_cuda_moe_async_flush(void * ptr) {
    auto * s = (moe_async_session *) ptr;
    s->core.flush();
}
static const ggml_moe_async_api moe_async_api = {
    ggml_cuda_moe_async_create, ggml_cuda_moe_async_destroy, ggml_cuda_moe_async_layer, ggml_cuda_moe_async_flush
};
static bool ggml_cuda_is_moe_async(const ggml_tensor * t) {
    if (t->op != GGML_OP_CUSTOM) { return false; }
    ggml_custom_op_params p;
    memcpy(&p, t->op_params, sizeof(p));
    return p.fun == ggml_moe_async_marker;
}
static void ggml_cuda_moe_async(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_custom_op_params p; memcpy(&p, dst->op_params, sizeof(p));
    auto * op = (ggml_moe_async_op *) p.userdata;
    auto * l = (moe_async_layer_state *) op->layer;
    auto * s = (moe_async_session *) l->owner;
    GGML_ASSERT(s->device == ctx.device);
    if (!op->stage) {
        auto * ids = dst->src[0]; auto * x = dst->src[1];
        int used = ids->ne[0], tokens = ids->ne[1];
        GGML_ASSERT(used == s->core.used && tokens <= s->core.max_tokens && tokens > 0);
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && x->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(ids) && ggml_is_contiguous(x));
        GGML_ASSERT(ggml_nelements(x) == int64_t(s->core.embd)*tokens);
        if (++l->generation == 0) { GGML_ABORT("MoE generation exhausted"); }
        auto generation = l->generation;
        s->core.enqueue(l, generation, tokens, used);
        ctx.split_wait_queued = true;
        if (s->core.mode == 1) {
            CUDA_CHECK(hipMemcpyAsync(l->h_ids, ids->data, ggml_nbytes(ids), hipMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(hipMemcpyAsync(l->h_x, x->data, ggml_nbytes(x), hipMemcpyDeviceToHost, ctx.stream()));
            for (;;) {
                hipError_t rc = hipStreamQuery(ctx.stream());
                if (rc == hipSuccess) { break; }
                if (rc != hipErrorNotReady) { CUDA_CHECK(rc); break; }
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            __atomic_store_n(l->h_flags, generation, __ATOMIC_RELEASE);
        } else {
            k_moe_async_publish<<<1,256,0,ctx.stream()>>>((int32_t *)ids->data,(float *)x->data,
                l->d_ids,l->d_x,l->d_flags,generation,used*tokens,s->core.embd*tokens);
            (void) hipStreamQuery(ctx.stream());
        }
        k_moe_async_split_wait<<<1,256,0,ctx.stream()>>>(l->d_slots,(int32_t *)dst->data,l->d_flags,generation,used*tokens);
    } else {
        GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[0]));
        int n = ggml_nelements(dst);
        k_moe_async_hosted_merge<<<std::min(256,(n+255)/256),256,0,ctx.stream()>>>(
            (float *)dst->src[0]->data,l->d_output,l->d_miss,(float *)dst->data,l->d_flags,l->generation,s->core.embd,n);
    }
    CUDA_CHECK(hipGetLastError());
}
#else
static bool ggml_cuda_is_moe_async(const ggml_tensor *) { return false; }
#endif
