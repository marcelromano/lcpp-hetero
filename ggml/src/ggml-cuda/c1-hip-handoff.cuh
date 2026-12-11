// Included in ggml-cuda.cu; experimental HIP-only transport, not a scheduler.
// All calls are made by one submitter. Each ticket denotes one slot/epoch and
// two non-overlapping ggml allocations which the caller retains until recycle.
struct ggml_c1_hip_handoff {
    ggml_backend_cuda_context * a;
    ggml_backend_cuda_context * b;
    bool peer = false;
    struct lane {
        void * staging = nullptr;
        size_t capacity = 0;
        hipEvent_t arrived = nullptr;
        hipEvent_t consumed = nullptr;
        enum { free, arrived_on_b, retiring } phase = free;
    } lanes[2];
};

static bool ggml_c1_hip_in_device(const ggml_tensor * t, int device) {
    if (!t || !t->data || ggml_is_empty(t) || !ggml_is_contiguous(t)) {
        return false;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf && buf->buft == ggml_backend_cuda_buffer_type(device);
}

static void ggml_c1_hip_free(ggml_c1_hip_handoff * h) {
    if (!h) {
        return;
    }
    for (auto & lane : h->lanes) {
        // arrived_on_b is also fenced on B: the wait for DMA was enqueued there
        // by send, and any consuming work submitted so far is before this fence.
        if (lane.phase == ggml_c1_hip_handoff::lane::arrived_on_b) {
            ggml_cuda_set_device(h->b->device);
            CUDA_CHECK(hipEventRecord(lane.consumed, h->b->stream()));
            lane.phase = ggml_c1_hip_handoff::lane::retiring;
        }
        if (lane.phase == ggml_c1_hip_handoff::lane::retiring) {
            ggml_cuda_set_device(h->b->device);
            CUDA_CHECK(hipEventSynchronize(lane.consumed));
        }
        if (lane.consumed) {
            ggml_cuda_set_device(h->b->device);
            CUDA_CHECK(hipEventDestroy(lane.consumed));
        }
        if (lane.arrived) {
            ggml_cuda_set_device(h->a->device);
            CUDA_CHECK(hipEventDestroy(lane.arrived));
        }
        if (lane.staging) CUDA_CHECK(hipHostFree(lane.staging));
    }
    delete h;
}

static ggml_c1_hip_handoff * ggml_c1_hip_new(ggml_backend_t a, ggml_backend_t b) {
    if (!a || !b || !ggml_backend_is_cuda(a) || !ggml_backend_is_cuda(b)) {
        return nullptr;
    }
    auto * ac = static_cast<ggml_backend_cuda_context *>(a->context);
    auto * bc = static_cast<ggml_backend_cuda_context *>(b->context);
    const int ap = ggml_cuda_get_physical_device(ac->device);
    const int bp = ggml_cuda_get_physical_device(bc->device);
    int access = 0;
    if (ap == bp || hipDeviceCanAccessPeer(&access, ap, bp) != hipSuccess) {
        return nullptr;
    }
    // Heterogeneous gfx1100/gfx906 may have no peer mapping. Keep the
    // dependency on-device with a pinned host bounce, not a host synchronize.
    auto * h = new ggml_c1_hip_handoff{ac, bc, access != 0, {}};
    if (getenv("LLAMA_C1_TRACE")) GGML_LOG_INFO("C1 transport peer=%d src=%d dst=%d\n", int(h->peer), ac->device, bc->device);
    for (auto & lane : h->lanes) {
        ggml_cuda_set_device(ac->device);
        if (hipEventCreateWithFlags(&lane.arrived, ggml_cuda_event_flags(hipEventDisableTiming)) != hipSuccess) {
            ggml_c1_hip_free(h);
            return nullptr;
        }
        ggml_cuda_set_device(bc->device);
        if (hipEventCreateWithFlags(&lane.consumed, ggml_cuda_event_flags(hipEventDisableTiming)) != hipSuccess) {
            ggml_c1_hip_free(h);
            return nullptr;
        }
    }
    return h;
}

// Stream A orders DMA after production; only stream B waits for arrival.
static bool ggml_c1_hip_send(ggml_c1_hip_handoff * h, unsigned ticket, const ggml_tensor * src, ggml_tensor * dst) {
    if (!h || ticket >= 2 || h->lanes[ticket].phase != ggml_c1_hip_handoff::lane::free ||
            !ggml_c1_hip_in_device(src, h->a->device) || !ggml_c1_hip_in_device(dst, h->b->device) ||
            src->type != dst->type || !ggml_are_same_shape(src, dst)) {
        return false;
    }
    auto & lane = h->lanes[ticket];
    ggml_cuda_set_device(h->a->device);
    const size_t bytes = ggml_nbytes(src);
    if (h->peer) {
        CUDA_CHECK(hipMemcpyPeerAsync(dst->data, ggml_cuda_get_physical_device(h->b->device),
                src->data, ggml_cuda_get_physical_device(h->a->device), bytes, h->a->stream()));
    } else {
        if (lane.capacity < bytes) {
            if (lane.staging) CUDA_CHECK(hipHostFree(lane.staging));
            CUDA_CHECK(hipHostMalloc(&lane.staging, bytes, hipHostMallocPortable));
            lane.capacity = bytes;
        }
        CUDA_CHECK(hipMemcpyAsync(lane.staging, src->data, bytes, hipMemcpyDeviceToHost, h->a->stream()));
    }
    CUDA_CHECK(hipEventRecord(lane.arrived, h->a->stream()));
    ggml_cuda_set_device(h->b->device);
    CUDA_CHECK(hipStreamWaitEvent(h->b->stream(), lane.arrived, 0));
    if (!h->peer) {
        CUDA_CHECK(hipMemcpyAsync(dst->data, lane.staging, bytes, hipMemcpyHostToDevice, h->b->stream()));
    }
    lane.phase = ggml_c1_hip_handoff::lane::arrived_on_b;
    return true;
}

// Record after submitting the last reader, or immediately on cancellation
// if no reader was submitted. No wait occurs on enqueue/retire.
static bool ggml_c1_hip_retire(ggml_c1_hip_handoff * h, unsigned ticket) {
    if (!h || ticket >= 2 || h->lanes[ticket].phase != ggml_c1_hip_handoff::lane::arrived_on_b) {
        return false;
    }
    auto & lane = h->lanes[ticket];
    ggml_cuda_set_device(h->b->device);
    CUDA_CHECK(hipEventRecord(lane.consumed, h->b->stream()));
    lane.phase = ggml_c1_hip_handoff::lane::retiring;
    return true;
}

// Invoke before reusing either buffer, including before enqueueing A's write.
// Only this ticket's fence is waited; there is no device-wide synchronization.
static bool ggml_c1_hip_recycle(ggml_c1_hip_handoff * h, unsigned ticket) {
    if (!h || ticket >= 2 || h->lanes[ticket].phase != ggml_c1_hip_handoff::lane::retiring) {
        return false;
    }
    auto & lane = h->lanes[ticket];
    ggml_cuda_set_device(h->b->device);
    CUDA_CHECK(hipEventSynchronize(lane.consumed));
    lane.phase = ggml_c1_hip_handoff::lane::free;
    return true;
}
