#pragma once
#include "a5-conv.cuh"
#include <atomic>

static bool t2307_device_f32(const ggml_tensor * t, int dev) {
    return t && t->type == GGML_TYPE_F32 && t->data && t->buffer && ggml_is_contiguous(t) &&
        ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cuda_buffer_type(dev);
}
static bool t2307_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t x = uintptr_t(a->data), y = uintptr_t(b->data);
    return x <= y ? y-x < ggml_nbytes(a) : x-y < ggml_nbytes(b);
}

static int ggml_cuda_t2307_conv_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    const ggml_tensor * conv = graph->nodes[i];
    if (conv->op != GGML_OP_SSM_CONV) return 0;
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_SSM_CONV_L2"); return e && atoi(e) == 1; }();
    if (!enabled || conv->ne[1] <= 32) return 0;

    if (!(ctx.stream_context().concurrent_events.empty())) return 0;

    int seq[3], n = 0;
    for (int j = i+1; j < graph->n_nodes && j < i+20 && n < 3; ++j) {
        if (ggml_cuda_is_view_or_noop(graph->nodes[j])) continue;
        seq[n++] = j;
    }
    if (n != 3) return 0;
    const ggml_tensor * silu = graph->nodes[seq[0]], * qs = graph->nodes[seq[1]], * ks = graph->nodes[seq[2]];

    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
            qs->op != GGML_OP_L2_NORM || ks->op != GGML_OP_L2_NORM || ks->src[1] != conv->src[0]) return 0;
    const ggml_tensor * qv = qs->src[0], * kv = ks->src[0], * x = conv->src[0], * w = conv->src[1];
    if (!qv || !kv || qv->type != GGML_TYPE_F32 || kv->type != GGML_TYPE_F32) return 0;
    if (!(qv && qv->view_src == silu)) return 0;
    if (!(kv && kv->view_src == silu)) return 0;
    if (!(qv->ne[0] == 128)) return 0;
    if (!(qv->ne[1] > 0)) return 0;
    if (!(ggml_are_same_shape(qv, kv))) return 0;
    if (!(ggml_are_same_shape(qv, qs))) return 0;
    if (!(ggml_are_same_shape(kv, ks))) return 0;
    if (!(ggml_are_same_stride(qv, kv))) return 0;
    if (!(qv->nb[0] == 4 && qv->nb[1] == 512)) return 0;
    if (!(qv->data == silu->data)) return 0;
    if (!((char *) kv->data == (char *) silu->data + qv->ne[1]*512)) return 0;
    if (!(t2307_device_f32(silu, ctx.device))) return 0;
    if (!(t2307_device_f32(qs, ctx.device))) return 0;
    if (!(t2307_device_f32(ks, ctx.device))) return 0;
    if (!(x && w)) return 0;
    if (!(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32)) return 0;
    if (!(x->data && w->data && x->buffer && w->buffer)) return 0;
    if (!(ggml_backend_buffer_get_type(x->buffer) == ggml_backend_cuda_buffer_type(ctx.device))) return 0;
    if (!(ggml_backend_buffer_get_type(w->buffer) == ggml_backend_cuda_buffer_type(ctx.device))) return 0;
    if (!(x->nb[0] == 4 && w->nb[0] == 4)) return 0;
    if (!(x->nb[1] % 4 == 0)) return 0;
    if (!(x->nb[2] % 4 == 0)) return 0;
    if (!(w->nb[1] % 4 == 0)) return 0;
    if (!(w->ne[0] == 4)) return 0;
    if (!(silu->ne[0] % 128 == 0)) return 0;
    // t2321: real Swift-27B has 80 channels-heads (q16 + k16 + v48); the old
    // bound (channels <= 2*q_heads*128) rejected every GDN layer of the model.
    if (!(silu->ne[0] >= (qv->ne[1] + kv->ne[1])*128 + 128)) return 0;
    if (!(silu->ne[3] == 1)) return 0;
    if (!(qv->ne[2] == silu->ne[1])) return 0;
    if (!(qv->ne[3] == silu->ne[2])) return 0;
    if (!(qv->nb[2] == silu->nb[1])) return 0;
    if (!(qv->nb[3] == silu->nb[2])) return 0;
    if (!(x->ne[0] == silu->ne[1]+3)) return 0;
    if (!(x->ne[1] == silu->ne[0])) return 0;
    if (!(x->ne[2] == silu->ne[2])) return 0;
    if (!(w->ne[1] == silu->ne[0])) return 0;
    if (!(silu->ne[1] <= 65535 && silu->ne[2] <= 65535)) return 0;
    if (!(!(silu->flags & GGML_TENSOR_FLAG_OUTPUT))) return 0;

    const int last = seq[2];
    // The only raw consumers allowed outside the group are views of V. In
    // particular, exporting Q/K or an alternate view makes SKIP_QK unsafe.
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (t == qv || t == kv) {
            if (!(!(t->flags & GGML_TENSOR_FLAG_OUTPUT))) return 0;
            for (int z = last+1; z < graph->n_nodes; ++z) {
                for (const ggml_tensor * s : graph->nodes[z]->src) {
                    if (!(s != t)) return 0;
                }
            }
        } else if (t->view_src == silu || t->src[0] == silu) {
            if (!(ggml_cuda_is_view_or_noop(t) && t->view_src == silu)) return 0;
            if (!(t->type == GGML_TYPE_F32)) return 0;
            if (!(t->ne[0] == 128)) return 0;
            if (!(t->ne[1] == (silu->ne[0]/128-qv->ne[1]-kv->ne[1]))) return 0;
            if (!(t->ne[2] == silu->ne[1])) return 0;
            if (!(t->ne[3] == silu->ne[2])) return 0;
            if (!((char *) t->data == (char *) silu->data+qv->ne[1]*256*4)) return 0;
            if (!(t->nb[0] == 4)) return 0;
            if (!(t->nb[1] == 512)) return 0;
            if (!(t->nb[2] == silu->nb[1])) return 0;
            if (!(t->nb[3] == silu->nb[2])) return 0;
        }
        if (j > last) {
            for (const ggml_tensor * s : t->src) {
                if (!(!(s == silu && !ggml_cuda_is_view_or_noop(t)))) return 0;
            }
        }
    }
    // t2321: name the aliasing pair; the allocator reuses the conv input for one
    // of the L2 outputs in this model, and the fused kernel reads x while writing them.
    const ggml_tensor * outs[3] = {silu, qs, ks};
    const ggml_tensor * ins[2]  = {x, w};
    for (int o = 0; o < 3; ++o) {
        for (int n = 0; n < 2; ++n) {
            if (t2307_overlap(outs[o], ins[n])) {
                return 0;
            }
        }
    }
    if (!(!t2307_overlap(silu, qs))) return 0;
    if (!(!t2307_overlap(silu, ks))) return 0;
    if (!(!t2307_overlap(qs, ks))) return 0;

    std::vector<ggml_op> ops;
    for (int j = i; j <= last; ++j) ops.push_back(graph->nodes[j]->op);
    const int outputs[3] = {seq[0], seq[1], seq[2]};
    if (!(ggml_can_fuse_subgraph(graph, i, int(ops.size()), ops.data(), outputs, 3))) return 0;

    ggml_cuda_t2307_conv_args a{};
    a.x=(const float *)x->data; a.w=(const float *)w->data; a.out=(float *)silu->data; a.q=(float *)qs->data; a.k=(float *)ks->data;
    a.x1=x->nb[1]/4; a.x2=x->nb[2]/4; a.w1=w->nb[1]/4; a.o1=silu->nb[1]/4; a.o2=silu->nb[2]/4;
    a.channels=silu->ne[0]; a.kh=qv->ne[1]; a.tokens=silu->ne[1]; a.seqs=silu->ne[2];
    a.qeps=ggml_get_op_params_f32(qs,0); a.keps=ggml_get_op_params_f32(ks,0);
    static std::atomic<bool> noted{false};
    if (getenv("GGML_CUDA_T2307_TRACE") && !noted.exchange(true)) GGML_LOG_INFO("t2307: A5 conv skips raw Q/K and writes fused L2\n");
    ggml_cuda_t2307_conv_l2(ctx,a);
    return last-i;
}
