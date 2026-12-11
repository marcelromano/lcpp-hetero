#include "glue-extra.cuh"
#include "binbcast.cuh"
#include "fusion.cuh"
#include "ggml-backend-impl.h"
#include "ggml-glue.h"

// t2692: the decode-time glue fusions the production 35B runs (t2362 fork, 8289d29cb) that the
// unified tree did not have, ported one commit per lever:
//   1. state chain: conv-state (ikcs-cf) + the three q8_1-producing norm/activation fusions (COLA
//      bits 2/8/16/64) that let mul_mat_vec_q skip its own quantize kernel;
//   2. SK (norm.cu/sk-fusao) and FUSE2 (binbcast.cu/unary.cu) elementwise fusions.
// The unified tree keeps its own equivalents (fusion.cu: glue gates/ikcs replay; ggml-glue.h maps the
// production GGML_COLA bits), so this file only adds what was missing. Defaults follow production
// (t2694): the bits production leaves on by default (`GGML_COLA` default 0xff) are on here too, and
// the unified `GGML_CUDA_GLUE_*` names stay as the per-fusion A/B switch.
#ifdef GGML_EXP_COLA
#include "cola-q8.cuh"
#include "ikcs-cf.cuh"
#include "mmf.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "norm.cuh"
#include "unary.cuh"

#define GX_FAIL() return 0

// Exactly "1" turns the fusion on (same rule as the unified glue helpers in fusion.cu).
static bool gx_env_one(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && strcmp(v, "1") == 0;
}

// The declared unified name wins; with it unset, the production bit decides with the production
// default of the mask (0xff), so the fusions the 35B runs by default run here by default (t2694).
static bool gx_switch(const char * name, int legacy_bit) {
    return ggml_glue_switch(name, legacy_bit) != 0;
}

static bool gx_cola_normq_enabled() { static const bool on = gx_switch("GGML_CUDA_GLUE_COLA_NORMQ",  GGML_GLUE_LEGACY_COLA_NORMQ); return on; }
static bool gx_cola_addn_enabled()  { static const bool on = gx_switch("GGML_CUDA_GLUE_COLA_ADDN",   GGML_GLUE_LEGACY_COLA_ADDN);  return on; }
static bool gx_cola_gnorm_enabled() { static const bool on = gx_switch("GGML_CUDA_GLUE_COLA_GNORM",  GGML_GLUE_LEGACY_COLA_GNORM); return on; }
static bool gx_cola_gluq_enabled()  { static const bool on = gx_switch("GGML_CUDA_GLUE_COLA_GLUQ",   GGML_GLUE_LEGACY_COLA_GLUQ);  return on; }
static bool gx_ikcs_cf_enabled()    { static const bool on = gx_switch("GGML_CUDA_GLUE_IKCS_CF",     GGML_GLUE_LEGACY_COLA_CONV);  return on; }
static bool gx_ikcs_cf_rb_enabled(){ static const bool on = gx_switch("GGML_CUDA_GLUE_IKCS_CF_RB",  GGML_GLUE_LEGACY_COLA_RB);    return on; }

// mirror of the picks_mmvq predicate of the Q8_SHARE group (a MUL_MAT that will run through mul_mat_vec_q)
static bool ggml_cuda_cola_picks_mmvq(const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const ggml_tensor * s0 = t->src[0];
    const ggml_tensor * s1 = t->src[1];
    if (!s0 || !s1 || t->src[2] || t->src[3] || s1->type != GGML_TYPE_F32 || (s1->ne[2] != 1 && t->ne[2] != s1->ne[2])) {
        return false;
    }
    const bool bad_padding_clear = s0->ne[0] % MATRIX_ROW_PADDING != 0 && ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    return !bad_padding_clear &&
        !ggml_cuda_should_use_mmvf(s0, s1->type, cc, warp_size, s1->ne[1], false) &&
        !ggml_cuda_should_use_mmf(s0->type, cc, warp_size, s0->ne, s0->nb, s1->ne[1], /*mul_mat_id =*/ false) &&
        ggml_cuda_should_use_mmvq(s0->type, cc, s1->ne[1]);
}

// destination/operand memory rules shared by the SK and COLA matchers: a destination may only alias a
// source element for element (every kernel reads each element into registers before writing it).
static bool ggml_cuda_sk_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

static bool ggml_cuda_sk_alias_ok(const ggml_tensor * dst, const ggml_tensor * src) {
    if (ggml_cuda_sk_disjoint(dst, src)) {
        return true;
    }
    return dst->data == src->data && ggml_are_same_shape(dst, src) &&
           dst->nb[1] == src->nb[1] && dst->nb[2] == src->nb[2] && dst->nb[3] == src->nb[3];
}

// ik-style conv-state fusion. Matches, starting at the CONCAT node of build_conv_state (decode only):
//   CONCAT(state, x^T), K x (VIEW, CPY into the conv cache), SSM_CONV, UNARY(SILU)      (views/no-ops may sit in between)
// and runs them as one kernel (ssm-conv.cu) that reads the state, writes the K snapshots and the activated output.
// Returns the number of nodes to skip (index of the SILU node minus i), or 0 when anything is off.
static int ggml_cuda_try_ikcs_cf(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool ikcs_dbg = getenv("GGML_IKCS_DEBUG") != nullptr;
#define IKCS_BAIL(n) do { if (ikcs_dbg) { fprintf(stderr, "ikcs: bail %d at node %d%c", (n), (i), 10); } return 0; } while (0)

    if (!gx_ikcs_cf_enabled()) {
        IKCS_BAIL(1);
    }

    const ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_get_op_params_i32(cat, 0) != 0 || !ggml_is_contiguous(cat) || cat->ne[3] != 1) {
        IKCS_BAIL(3);
    }

    const ggml_tensor * st  = cat->src[0];  // [3, C, n_s]
    const ggml_tensor * qkv = cat->src[1];  // [n_t, C, n_s]
    if (!st || !qkv || st->type != GGML_TYPE_F32 || qkv->type != GGML_TYPE_F32) {
        IKCS_BAIL(4);
    }
    const int64_t C   = cat->ne[1];
    const int64_t n_s = cat->ne[2];
    const int64_t n_t = qkv->ne[0];
    if (st->ne[0] != 3 || st->ne[1] != C || st->ne[2] != n_s || st->ne[3] != 1 ||
        qkv->ne[1] != C || qkv->ne[2] != n_s || qkv->ne[3] != 1 || n_t < 1 || n_t > GGML_IKCS_MAX_T ||
        cat->ne[0] != 3 + n_t || n_s > 65535) {
        IKCS_BAIL(5);
    }
    const size_t f = sizeof(float);
    if (st->nb[0] != f || st->nb[1] % f || st->nb[2] % f || qkv->nb[0] % f || qkv->nb[1] % f || qkv->nb[2] % f ||
        !st->data || !qkv->data) {
        IKCS_BAIL(6);
    }

    // walk the chain. two store shapes are fused, both ending in SSM_CONV, UNARY(SILU):
    //   simple   : (VIEW, CPY) x K                      -- cparams.n_rs_seq == 0
    //   rollback : ARANGE, SCALE, CAST(I32), SET_ROWS    -- cparams.n_rs_seq > 0 (build_conv_state_store,
    //              [TAG_RECURRENT_ROLLBACK_SPLITS]); t2025
    const ggml_tensor * cpys[GGML_IKCS_MAX_SNAP];
    const ggml_tensor * views[GGML_IKCS_MAX_SNAP];
    int                 view_idx[GGML_IKCS_MAX_SNAP];
    int                 n_views  = 0;
    int                 n_snap   = 0;
    int                 n_other  = 0;
    int                 ssm_idx  = -1;
    int                 act_idx  = -1;
    const ggml_tensor * ssm      = nullptr;
    const ggml_tensor * act      = nullptr;
    const ggml_tensor * set_rows = nullptr;

    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->op == GGML_OP_VIEW && n->view_src == cat) {
                if (n_views == GGML_IKCS_MAX_SNAP) {
                    IKCS_BAIL(7);
                }
                views[n_views]    = n;
                view_idx[n_views] = j;
                ++n_views;
            }
            continue;
        }
        if (ssm == nullptr) {
            if (n->op == GGML_OP_CPY && n->src[0] && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == cat &&
                !(n->flags & GGML_TENSOR_FLAG_OUTPUT) && n_snap < GGML_IKCS_MAX_SNAP) {
                cpys[n_snap++] = n;
                continue;
            }
            if (n->op == GGML_OP_SET_ROWS && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                if (set_rows != nullptr) {
                    IKCS_BAIL(8);
                }
                set_rows = n;
                continue;
            }
            if (n->op == GGML_OP_ARANGE || n->op == GGML_OP_SCALE ||
                (n->op == GGML_OP_CPY && n->src[0] && n->src[0]->op == GGML_OP_SCALE)) {
                ++n_other;      // rollback slot order; validated through set_rows->src[2] below
                continue;
            }
            if (n->op == GGML_OP_SSM_CONV && n->src[0] == cat && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                ssm     = n;
                ssm_idx = j;
                continue;
            }
            IKCS_BAIL(9);
        }
        if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU && n->src[0] == ssm) {
            act     = n;
            act_idx = j;
        }
        break;
    }
    if (!ssm || !act || (n_snap > 0) == (set_rows != nullptr)) {
        IKCS_BAIL(10);   // exactly one store shape
    }

    const auto range = [](const ggml_tensor * t, int64_t & b, int64_t & e) {
        b = (int64_t) t->data;
        e = b + (int64_t) ggml_backend_buft_get_alloc_size(t->buffer->buft, t);
    };
    const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        int64_t a0, a1, b0, b1;
        range(a, a0, a1);
        range(b, b0, b1);
        return a0 < b1 && b0 < a1;
    };

    // ssm_conv / silu: d_conv 4, F32, channel-contiguous
    const ggml_tensor * w = ssm->src[1];
    if (!w || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || w->nb[0] != f || w->nb[1] % f || !w->data ||
        ssm->type != GGML_TYPE_F32 || ssm->ne[0] != C || ssm->ne[1] != n_t || ssm->ne[2] != n_s ||
        act->type != GGML_TYPE_F32 || act->ne[0] != C || act->ne[1] != n_t || act->ne[2] != n_s || act->ne[3] != 1 ||
        act->nb[0] != f || act->nb[1] % f || act->nb[2] % f || !act->data) {
        IKCS_BAIL(11);
    }

    ggml_ikcs_rollback rb    = {};
    const bool         rb_on = set_rows != nullptr;

    if (rb_on && !gx_ikcs_cf_rb_enabled()) {
        IKCS_BAIL(12);   // the rollback store has its own switch (GGML_CUDA_GLUE_IKCS_CF_RB or GGML_COLA bit 128)
    }

    // uses: concat -> {K views | windows view} + ssm_conv; ssm_conv -> silu only
    if (ggml_node_get_use_count(cgraph, i) != (rb_on ? 2 : n_snap + 1) ||
        !ggml_node_has_n_uses(cgraph, ssm_idx, 1)) {
        IKCS_BAIL(13);
    }

    if (rb_on) {
        // ---- rollback store: SET_ROWS(slots, windows, slot_order) --------------------------------
        // ggml_set_rows keeps the legacy operand order: src[0] = values, src[1] = ids, src[2] = destination
        const ggml_tensor * wins  = set_rows->src[0];   // [3, Kw, C, n_s] view of the concat
        const ggml_tensor * order = set_rows->src[1];   // Kw x i32: window w -> slot Kw - 1 - w
        const ggml_tensor * slots = set_rows->src[2];   // [3, K, C, n_s] view of the conv cache
        if (!slots || !wins || !order || slots->op != GGML_OP_VIEW || wins->view_src != cat ||
            order->op != GGML_OP_VIEW || n_views != 1 || n_other != 3) {
            IKCS_BAIL(14);
        }
        const ggml_tensor * cast = order->view_src;
        const ggml_tensor * scl  = cast ? cast->src[0] : nullptr;
        const ggml_tensor * arn  = scl ? scl->src[0] : nullptr;
        if (!cast || cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_I32 ||
            !scl || scl->op != GGML_OP_SCALE || !arn || arn->op != GGML_OP_ARANGE) {
            IKCS_BAIL(15);
        }
        const int64_t K = arn->ne[0];
        if (K < 1 || ggml_get_op_params_f32(arn, 0) != 0.0f || ggml_get_op_params_f32(arn, 1) != (float) K ||
            ggml_get_op_params_f32(arn, 2) != 1.0f ||
            ggml_get_op_params_f32(scl, 0) != -1.0f || ggml_get_op_params_f32(scl, 1) != (float) (K - 1)) {
            IKCS_BAIL(16);
        }
        const int64_t Kw = std::min<int64_t>(n_t, K);
        if (order->ne[0] != Kw || order->ne[1] != 1 || order->ne[2] != 1 || order->ne[3] != 1 ||
            order->nb[0] != sizeof(int32_t) || order->view_offs != (size_t) ggml_row_size(GGML_TYPE_I32, K - Kw)) {
            IKCS_BAIL(17);
        }
        // windows: the Kw axis advances one element (overlapping windows), the channel/seq strides are the concat's
        if (wins->ne[0] != 3 || wins->ne[1] != Kw || wins->ne[2] != C || wins->ne[3] != n_s ||
            wins->nb[0] != f || wins->nb[1] != f || wins->nb[2] != cat->nb[1] ||
            wins->nb[3] != cat->nb[2] || wins->view_offs != (size_t) ggml_row_size(cat->type, n_t - (Kw - 1))) {
            IKCS_BAIL(18);
        }
        if (slots->type != GGML_TYPE_F32 || slots->ne[0] != 3 || slots->ne[1] != K || slots->ne[2] != C ||
            slots->ne[3] != n_s || slots->nb[0] != f || slots->nb[1] % f || slots->nb[2] != 3*f ||
            slots->nb[3] % f || !slots->data || !slots->view_src) {
            IKCS_BAIL(19);
        }
        // every node of the store keeps exactly the single consumer this fusion removes
        const ggml_tensor * chain[6] = { slots, wins, order, cast, scl, arn };
        for (int q = 0; q < 6; ++q) {
            int idx = -1;
            for (int j = i + 1; j < ssm_idx; ++j) {
                if (cgraph->nodes[j] == chain[q]) {
                    idx = j;
                    break;
                }
            }
            // the cast node references itself (ggml_cast keeps the destination in src[1]), so it is used twice
            const int want_uses = (chain[q] == cast) ? 2 : 1;
            if (idx < 0 || ggml_node_get_use_count(cgraph, idx) != want_uses) {
                if (ikcs_dbg) {
                    std::fprintf(stderr, "ikcs: chain q=%d idx=%d uses=%d%c", q, idx,
                                 idx < 0 ? -1 : ggml_node_get_use_count(cgraph, idx), 10);
                }
                IKCS_BAIL(20);
            }
        }
        // the cache written here must not be an input of the fused kernel
        const ggml_tensor * cache = slots->view_src;
        if (overlap(cache, st) || overlap(cache, qkv) || overlap(cache, w) || overlap(cache, act)) {
            IKCS_BAIL(21);
        }
        rb.dst     = (float *) slots->data;
        rb.dst_nb1 = slots->nb[1] / f;
        rb.dst_nb2 = slots->nb[2] / f;
        rb.dst_nb3 = slots->nb[3] / f;
        rb.K       = (int) K;
        rb.Kw      = (int) Kw;
    } else {
        // ---- simple store: (VIEW, CPY) x K ------------------------------------------------------
        if (n_views != n_snap) {
            IKCS_BAIL(22);
        }
        // snapshots: src = [3, C, n_s] window of the concat, dst = [3*C, n_s] rows of the conv cache
        for (int k = 0; k < n_snap; ++k) {
            const ggml_tensor * v = cpys[k]->src[0];
            const ggml_tensor * d = cpys[k]->src[1];
            int vi = -1;
            for (int q = 0; q < n_views; ++q) {
                if (views[q] == v) {
                    vi = view_idx[q];
                }
            }
            if (vi < 0 || ggml_node_get_use_count(cgraph, vi) != 1) {
                IKCS_BAIL(23);
            }
            if (v->type != GGML_TYPE_F32 || v->ne[0] != 3 || v->ne[1] != C || v->ne[2] != n_s || v->ne[3] != 1 ||
                v->nb[0] != f || v->nb[1] != cat->nb[1] || v->nb[2] != cat->nb[2] ||
                v->view_offs % f != 0 || v->view_offs / f > (size_t) n_t) {
                IKCS_BAIL(24);
            }
            if (!d || d->type != GGML_TYPE_F32 || !d->data || d->ne[0] != 3 * C || d->ne[1] != n_s || d->ne[2] != 1 ||
                d->ne[3] != 1 || d->nb[0] != f || d->nb[1] % f) {
                IKCS_BAIL(25);
            }
        }
    }

    // memory: the fused kernel writes act + the store while the state/x/weights are the only inputs.
    // act may alias x element for element (all of a thread's inputs are loaded before its first store); any other
    // overlap, and any overlap of a store with an input, disables the fusion.
    static const bool ikcs_tmp_enabled = getenv("GGML_IKCS_TMP") == nullptr || std::atoi(getenv("GGML_IKCS_TMP")) != 0;
    bool ikcs_tmp = false;
    if (overlap(act, st) || overlap(act, w)) {
        if (!ikcs_tmp_enabled || !ggml_is_contiguous(act)) {
            IKCS_BAIL(26);
        }
        ikcs_tmp = true;
    }
    if (overlap(act, qkv)) {
        // x^T is a transposed view of the projection: x(t, c, s) at data + t*nb0 + c*nb1 + s*nb2
        const bool same_map = act->data == qkv->data && act->nb[0] == qkv->nb[1] && act->nb[1] == qkv->nb[0] &&
                              (n_s == 1 || act->nb[2] == qkv->nb[2]);
        if (!same_map) {
            if (!ikcs_tmp_enabled || !ggml_is_contiguous(act)) {
                IKCS_BAIL(27);
            }
            ikcs_tmp = true;
        }
    }
    for (int k = 0; k < n_snap; ++k) {
        const ggml_tensor * d = cpys[k]->src[1];
        if (overlap(d, st) || overlap(d, qkv) || overlap(d, w) || overlap(d, act)) {
            IKCS_BAIL(28);
        }
        for (int q = 0; q < k; ++q) {
            if (overlap(d, cpys[q]->src[1])) {
                IKCS_BAIL(29);
            }
        }
    }

    if (ikcs_dbg) {
        fprintf(stderr, "ikcs: fused at node %d (n_t=%d n_snap=%d rb=%d K=%d Kw=%d tmp=%d skip=%d)\n",
                (i), (int) n_t, n_snap, (int) rb_on, rb.K, rb.Kw, (int) ikcs_tmp, act_idx - i);
    }
    ggml_cuda_ikcs_cf_launch(*cuda_ctx, cat, cpys, n_snap, ssm, act, rb_on ? &rb : nullptr, ikcs_tmp);
    return act_idx - i;
}

#undef IKCS_BAIL

// RMS_NORM, MUL(w) followed (views aside) by a mul_mat_vec_q on the product: normalize + quantize in one kernel


static int ggml_cuda_try_cola_normq(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rms = cgraph->nodes[i];
    if (!(gx_cola_normq_enabled()) || rms->op != GGML_OP_RMS_NORM || i + 2 >= cgraph->n_nodes) {
        GX_FAIL();
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        GX_FAIL();
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    if (!ggml_cuda_cola_rms_q8_supported(rms, mul)) {
        GX_FAIL();
    }
    const ggml_tensor * consumer = nullptr;
    for (int j = i + 2; j < cgraph->n_nodes && j <= i + 8; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        consumer = t;
        break;
    }
    if (consumer == nullptr || consumer->src[1] != mul || !ggml_cuda_cola_picks_mmvq(consumer)) {
        GX_FAIL();
    }
    // the destination may only alias the input element for element (each row is read before it is written)
    {
        const ggml_tensor * x = rms->src[0];
        const char * x0 = (const char *) x->data;
        const char * d0 = (const char *) mul->data;
        const bool disjoint = x0 + ggml_nbytes(x) <= d0 || d0 + ggml_nbytes(mul) <= x0;
        if (!disjoint && !(x0 == d0 && x->nb[1] == mul->nb[1])) {
            GX_FAIL();
        }
        const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
        const char * w0 = (const char *) w->data;
        if (!(d0 + ggml_nbytes(mul) <= w0 || w0 + ggml_nbytes(w) <= d0)) {
            GX_FAIL();
        }
    }
    ggml_cuda_cola_rms_q8(*ctx, rms, mul);
    return 1;
}

static int ggml_cuda_try_cola_gnorm(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rms = cgraph->nodes[i];
    if (!(gx_cola_gnorm_enabled()) || rms->op != GGML_OP_RMS_NORM) {
        GX_FAIL();
    }
    static const ggml_op want[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT };
    int seq[5];
    int n = 0;
    seq[n++] = i;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 12 && n < 5; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != want[n]) {
            GX_FAIL();
        }
        seq[n++] = j;
    }
    if (n < 5) {
        GX_FAIL();
    }
    const ggml_tensor * mul  = cgraph->nodes[seq[1]];
    const ggml_tensor * silu = cgraph->nodes[seq[2]];
    const ggml_tensor * mul2 = cgraph->nodes[seq[3]];
    const ggml_tensor * mm   = cgraph->nodes[seq[4]];
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        GX_FAIL();
    }
    if (!(mul->src[0] == rms || mul->src[1] == rms)) {
        GX_FAIL();
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * z = silu->src[0];
    if (mul2->src[0] == mul2->src[1] || !((mul2->src[0] == mul && mul2->src[1] == silu) || (mul2->src[1] == mul && mul2->src[0] == silu))) {
        GX_FAIL();
    }
    const ggml_tensor * x = rms->src[0];
    if (x->ne[2] * x->ne[3] > 8 || !ggml_are_same_shape(mul, x) || !ggml_are_same_shape(silu, x) || !ggml_are_same_shape(mul2, x)) {
        GX_FAIL();
    }
    const ggml_tensor * c1 = mm->src[1];
    if (!(c1 == mul2 || c1->view_src == mul2) || c1->data != mul2->data || !ggml_cuda_cola_picks_mmvq(mm)) {
        GX_FAIL();
    }
    if (!ggml_cuda_cola_gnorm_q8_supported(rms, w, z, mul2)) {
        GX_FAIL();
    }
    const int idxs[4] = { seq[0], seq[1], seq[2], seq[3] };
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int outs[1] = { seq[3] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 1)) {
        GX_FAIL();
    }
    // the destination may only alias x / z element for element (each element is read before it is written); w must be disjoint
    if (!ggml_cuda_sk_disjoint(mul2, w) || !ggml_cuda_sk_alias_ok(mul2, x) || !ggml_cuda_sk_alias_ok(mul2, z)) {
        GX_FAIL();
    }
    ggml_cuda_cola_gnorm_q8(*ctx, rms, w, z, mul2, c1);
    return seq[3] - i;
}

// GLU(swiglu, split) followed by a mul_mat_vec_q on its result (ffn_down): activation + quantization in one kernel
static int ggml_cuda_try_cola_gluq(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * glu = cgraph->nodes[i];
    if (!(gx_cola_gluq_enabled()) || glu->op != GGML_OP_GLU || i + 1 >= cgraph->n_nodes) {
        GX_FAIL();
    }
    if (!ggml_cuda_cola_swiglu_q8_supported(glu)) {
        GX_FAIL();
    }
    const ggml_tensor * consumer = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 6; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        consumer = t;
        break;
    }
    if (consumer == nullptr || consumer->src[1] != glu || !ggml_cuda_cola_picks_mmvq(consumer)) {
        GX_FAIL();
    }
    // dst may only alias gate / up element for element
    if (!ggml_cuda_sk_alias_ok(glu, glu->src[0]) || !ggml_cuda_sk_alias_ok(glu, glu->src[1])) {
        GX_FAIL();
    }
    ggml_cuda_cola_swiglu_q8(*ctx, glu);
    return -1;   // executed in place: nothing to skip (the main loop treats a negative value as "node done")
}

// ADD(a, b), RMS_NORM, MUL(w) followed by a mul_mat_vec_q on the product (residual add + next norm + quantization): one kernel
static int ggml_cuda_try_cola_addnorm(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * add = cgraph->nodes[i];
    if (!(gx_cola_addn_enabled()) || add->op != GGML_OP_ADD || i + 3 >= cgraph->n_nodes) {
        GX_FAIL();
    }
    const ggml_tensor * rms = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != add || !(mul->src[0] == rms || mul->src[1] == rms)) {
        GX_FAIL();
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (a == b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add) || !ggml_cuda_cola_rms_q8_supported(rms, mul)) {
        GX_FAIL();
    }
    const int idxs[3] = { i, i + 1, i + 2 };
    const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outs[2] = { i, i + 2 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2)) {
        GX_FAIL();
    }
    const ggml_tensor * consumer = nullptr;
    for (int j = i + 3; j < cgraph->n_nodes && j <= i + 9; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        consumer = t;
        break;
    }
    if (consumer == nullptr || consumer->src[1] != mul || !ggml_cuda_cola_picks_mmvq(consumer)) {
        GX_FAIL();
    }
    // sum and product are written element for element after the inputs of that element were read by the same thread
    if (!ggml_cuda_sk_alias_ok(add, a) || !ggml_cuda_sk_alias_ok(add, b) || !ggml_cuda_sk_alias_ok(mul, a) || !ggml_cuda_sk_alias_ok(mul, b) ||
        !ggml_cuda_sk_disjoint(mul, add) || !ggml_cuda_sk_disjoint(add, w) || !ggml_cuda_sk_disjoint(mul, w)) {
        GX_FAIL();
    }
    ggml_cuda_cola_add_rms_q8(*ctx, add, rms, mul);
    return 2;
}
// state chain (lever 1): CONCAT-anchored conv chain of the production regime (n_rs_seq == 0), the
// q8_1-producing norm/activation fusions and their mul_mat_vec_q consumers.

// ---------------------------------------------------------------------------------------------
// lever 2 (t2692): SK (norm.cu) and FUSE2 (binbcast.cu / unary.cu) elementwise fusions of the
// production 35B. Same matchers as the production fork (8289d29cb), only the entry names differ.
// ---------------------------------------------------------------------------------------------
#ifdef GGML_EXP_SK_NORM_FUSE
// F32, contiguous, same shape as ref
static bool ggml_cuda_sk_like(const ggml_tensor * t, const ggml_tensor * ref) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, ref);
}

// F32 contiguous weight row [ncols,1,1,1]
static bool ggml_cuda_sk_weight(const ggml_tensor * w, int64_t ncols) {
    return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == ncols && ggml_nelements(w) == ncols;
}

static const ggml_tensor * ggml_cuda_sk_other(const ggml_tensor * n, const ggml_tensor * s) {
    if (n->src[0] == s && n->src[1] != s) {
        return n->src[1];
    }
    if (n->src[1] == s && n->src[0] != s) {
        return n->src[0];
    }
    return nullptr;
}

static int ggml_cuda_try_sk_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];

#ifdef GGML_EXP_SK_FFN_TAIL
    // SIGMOID(g) -> MUL(x, .) -> ADD(moe, .) -> ADD(., res) -> RMS_NORM -> MUL(., w)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 6 <= cgraph->n_nodes) {
        static const ggml_op ops[6] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outs[2] = { i + 3, i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops, outs, 2)) {
            const ggml_tensor * sig  = node;
            const ggml_tensor * mul  = cgraph->nodes[i + 1];
            const ggml_tensor * add1 = cgraph->nodes[i + 2];
            const ggml_tensor * add2 = cgraph->nodes[i + 3];
            const ggml_tensor * rms  = cgraph->nodes[i + 4];
            const ggml_tensor * mul2 = cgraph->nodes[i + 5];

            const ggml_tensor * g   = sig->src[0];
            const ggml_tensor * x   = ggml_cuda_sk_other(mul, sig);
            const ggml_tensor * moe = ggml_cuda_sk_other(add1, mul);
            const ggml_tensor * res = ggml_cuda_sk_other(add2, add1);
            const ggml_tensor * w   = ggml_cuda_sk_other(mul2, rms);

            if (x && moe && res && w && rms->src[0] == add2 && x != moe && moe != res && x != res &&
                add2->ne[2] == 1 && add2->ne[3] == 1 && add2->ne[1] <= GGML_EXP_SK_MAX_TOKENS &&
                add2->ne[0] >= 2 && add2->ne[0] <= 4096 &&
                ggml_cuda_sk_like(x, add2) && ggml_cuda_sk_like(moe, add2) && ggml_cuda_sk_like(res, add2) &&
                ggml_cuda_sk_like(mul, add2) && ggml_cuda_sk_like(add1, add2) && ggml_cuda_sk_like(add2, add2) &&
                ggml_cuda_sk_like(rms, add2) && ggml_cuda_sk_like(mul2, add2) &&
                g->type == GGML_TYPE_F32 && g->ne[0] == 1 && g->ne[1] == add2->ne[1] && g->ne[2] == 1 && g->ne[3] == 1 &&
                g->nb[0] == sizeof(float) && ggml_cuda_sk_weight(w, add2->ne[0])) {
                bool ok = ggml_cuda_sk_disjoint(add2, g) && ggml_cuda_sk_disjoint(add2, w) &&
                          ggml_cuda_sk_disjoint(mul2, g) && ggml_cuda_sk_disjoint(mul2, w) &&
                          ggml_cuda_sk_disjoint(add2, mul2);
                for (const ggml_tensor * s : { x, moe, res }) {
                    ok = ok && ggml_cuda_sk_alias_ok(add2, s) && ggml_cuda_sk_alias_ok(mul2, s);
                }
                if (ok) {
                    ggml_cuda_op_sk_ffn_tail(*cuda_ctx, sig, mul, add1, add2, rms, mul2);
                    return 5;
                }
            }
        }
    }
#endif // GGML_EXP_SK_FFN_TAIL

#ifdef GGML_EXP_SK_ADD_RMS
    // ADD(a, b) -> RMS_NORM -> MUL(., w); the sum stays live (residual stream)
    if (node->op == GGML_OP_ADD && i + 3 <= cgraph->n_nodes) {
        static const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outs[2] = { i, i + 2 };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outs, 2)) {
            const ggml_tensor * add = node;
            const ggml_tensor * rms = cgraph->nodes[i + 1];
            const ggml_tensor * mul = cgraph->nodes[i + 2];
            const ggml_tensor * w   = ggml_cuda_sk_other(mul, rms);
            const ggml_tensor * a   = add->src[0];
            const ggml_tensor * b   = add->src[1];

            if (w && rms->src[0] == add && a != b &&
                add->ne[2] == 1 && add->ne[3] == 1 && add->ne[1] <= GGML_EXP_SK_MAX_TOKENS &&
                add->ne[0] >= 2 && add->ne[0] <= 4096 &&
                ggml_cuda_sk_like(a, add) && ggml_cuda_sk_like(b, add) && ggml_cuda_sk_like(add, add) &&
                ggml_cuda_sk_like(rms, add) && ggml_cuda_sk_like(mul, add) && ggml_cuda_sk_weight(w, add->ne[0])) {
                bool ok = ggml_cuda_sk_disjoint(add, w) && ggml_cuda_sk_disjoint(mul, w) && ggml_cuda_sk_disjoint(add, mul);
                for (const ggml_tensor * s : { a, b }) {
                    ok = ok && ggml_cuda_sk_alias_ok(add, s) && ggml_cuda_sk_alias_ok(mul, s);
                }
                if (ok) {
                    ggml_cuda_op_sk_add_rms(*cuda_ctx, add, rms, mul);
                    return 2;
                }
            }
        }
    }
#endif // GGML_EXP_SK_ADD_RMS

#ifdef GGML_EXP_SK_RMS_GATE
    // RMS_NORM(x) -> MUL(., w) -> UNARY(SILU)(z) -> MUL(., .): gated norm of the GDN output
    if (node->op == GGML_OP_RMS_NORM && i + 4 <= cgraph->n_nodes) {
        static const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
        const int outs[1] = { i + 3 };
        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, outs, 1)) {
            const ggml_tensor * rms  = node;
            const ggml_tensor * mul  = cgraph->nodes[i + 1];
            const ggml_tensor * silu = cgraph->nodes[i + 2];
            const ggml_tensor * mul2 = cgraph->nodes[i + 3];
            const ggml_tensor * w    = ggml_cuda_sk_other(mul, rms);
            const ggml_tensor * x    = rms->src[0];
            const ggml_tensor * z    = silu->src[0];

            if (w && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && mul2->src[0] != mul2->src[1] &&
                ((mul2->src[0] == mul && mul2->src[1] == silu) || (mul2->src[1] == mul && mul2->src[0] == silu)) &&
                x->ne[2] * x->ne[3] <= GGML_EXP_SK_MAX_TOKENS && x->ne[0] >= 2 && x->ne[0] <= 4096 &&
                ggml_cuda_sk_like(x, x) && ggml_cuda_sk_like(z, x) && ggml_cuda_sk_like(rms, x) &&
                ggml_cuda_sk_like(mul, x) && ggml_cuda_sk_like(silu, x) && ggml_cuda_sk_like(mul2, x) &&
                ggml_cuda_sk_weight(w, x->ne[0]) &&
                ggml_cuda_sk_disjoint(mul2, w) && ggml_cuda_sk_alias_ok(mul2, x) && ggml_cuda_sk_alias_ok(mul2, z)) {
                ggml_cuda_op_sk_rms_gate(*cuda_ctx, rms, mul, silu, mul2);
                return 3;
            }
        }
    }
#endif // GGML_EXP_SK_RMS_GATE

    return 0;
}
#endif // GGML_EXP_SK_NORM_FUSE

#ifdef GGML_EXP_FUSE2
// Experimental decode-time elementwise fusions (macro GGML_EXP_FUSE2). Every pattern is matched exactly
// (consecutive nodes, single-use intermediates, F32, small token count) and the fused kernels reproduce
// the unfused rounding, so results are bit-identical.
#define GGML_EXP_FUSE2_MAX_TOKENS 16

static bool ggml_cuda_exp_fuse2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// UNARY(SIGMOID)(g[1,n]) -> MUL(x[nc,n], sigmoid): shared-expert gate, broadcast along dim 0
static bool ggml_cuda_exp_fuse2_sigmoid_mul(const ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sig = cgraph->nodes[i];
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
        (mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || mul->src[0] == mul->src[1] ||
        (mul->src[0] != sig && mul->src[1] != sig) || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const ggml_tensor * x = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
    const ggml_tensor * g = sig->src[0];
    if (g->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32) {
        return false;
    }
    if (g->ne[0] != 1 || g->nb[0] != sizeof(float) || g->ne[2] != 1 || g->ne[3] != 1 ||
        x->ne[2] != 1 || x->ne[3] != 1 || g->ne[1] != x->ne[1] || x->nb[0] != sizeof(float) ||
        x->ne[1] > GGML_EXP_FUSE2_MAX_TOKENS) {
        return false;
    }
    if (!ggml_are_same_shape(mul, x) || !ggml_is_contiguous(mul)) {
        return false;
    }
    // dst may only alias x exactly (same-index read/write); it must not touch the gate
    if (ggml_cuda_exp_fuse2_overlap(mul, g)) {
        return false;
    }
    if (ggml_cuda_exp_fuse2_overlap(mul, x) && (mul->data != x->data || mul->nb[1] != x->nb[1])) {
        return false;
    }
    return true;
}

// ADD(alpha, dt) -> UNARY(SOFTPLUS) -> MUL(., a): GDN gate, all the same shape (decode: [n_v_heads,1,1,1])
static bool ggml_cuda_exp_fuse2_add_softplus_mul(const ggml_cgraph * cgraph, int i) {
    static const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
    if (!ggml_can_fuse(cgraph, i, ops, 3)) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[i];
    const ggml_tensor * sp  = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || mul->src[0] == mul->src[1]) {
        return false;
    }
    const ggml_tensor * m = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
    const ggml_tensor * ts[] = { add->src[0], add->src[1], m, add, sp, mul };
    for (const ggml_tensor * t : ts) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, add)) {
            return false;
        }
    }
    return ggml_nelements(add) <= GGML_EXP_FUSE2_MAX_TOKENS * 1024;
}

// MUL(experts[n_embd,n_used,n_tok], weights[1,n_used,n_tok]) -> n_used VIEWs -> (n_used-1) chained ADDs.
// Returns n_used (>0) when the whole 2*n_used node window matches, else 0.
static int ggml_cuda_exp_fuse2_moe_wsum(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mul = cgraph->nodes[i];
    if (mul->op != GGML_OP_MUL || (mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    const ggml_tensor * e = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    if (!e || !w || e->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return 0;
    }
    const int n_used = (int) e->ne[1];
    if (n_used < 2 || n_used > 8 || e->ne[3] != 1 || e->ne[2] > GGML_EXP_FUSE2_MAX_TOKENS ||
        !ggml_are_same_shape(e, mul) || w->ne[0] != 1 || w->ne[1] != n_used || w->ne[2] != e->ne[2] || w->ne[3] != 1 ||
        e->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
        e->nb[1] != mul->nb[1] || e->nb[2] != mul->nb[2]) {
        return 0;
    }
    if (i + 2*n_used > cgraph->n_nodes || !ggml_node_has_n_uses(cgraph, i, n_used)) {
        return 0;
    }
    const ggml_tensor * views[8];
    for (int k = 0; k < n_used; ++k) {
        const ggml_tensor * v = cgraph->nodes[i + 1 + k];
        if (v->op != GGML_OP_VIEW || v->view_src != mul || v->src[0] != mul || v->view_offs != (size_t) k*mul->nb[1] ||
            v->ne[0] != e->ne[0] || v->ne[1] != e->ne[2] || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != mul->nb[2] || ggml_node_get_use_count(cgraph, i + 1 + k) != 1) {
            return 0;
        }
        views[k] = v;
    }
    const ggml_tensor * prev = nullptr;
    for (int k = 0; k < n_used - 1; ++k) {
        const int idx = i + 1 + n_used + k;
        const ggml_tensor * add = cgraph->nodes[idx];
        if (add->op != GGML_OP_ADD || (add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || add->type != GGML_TYPE_F32 ||
            add->ne[0] != e->ne[0] || add->ne[1] != e->ne[2] || add->ne[2] != 1 || add->ne[3] != 1) {
            return 0;
        }
        if (k == 0 ? (add->src[0] != views[0] || add->src[1] != views[1])
                   : (add->src[0] != prev || add->src[1] != views[k + 1])) {
            return 0;
        }
        if (k < n_used - 2 && !ggml_node_has_n_uses(cgraph, idx, 1)) {
            return 0;
        }
        prev = add;
    }
    if (!ggml_is_contiguous(prev)) {
        return 0;
    }
    const int out_node = i + 2*n_used - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2*n_used, &out_node, 1)) {
        return 0;
    }
    return n_used;
}

#endif // GGML_EXP_FUSE2

// lever 2 entry: SK around RMS_NORM (3 patterns) and the FUSE2 elementwise trio.
static int ggml_cuda_try_glue_elem(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
#ifdef GGML_EXP_SK_NORM_FUSE
    if (int n = ggml_cuda_try_sk_fuse(cuda_ctx, cgraph, i)) {
        return n;
    }
#endif
#ifdef GGML_EXP_FUSE2
    // MUL(weights) + chained expert ADDs -> 1 kernel (-1 per MoE layer vs. the existing multi-add fusion)
    if (node->op == GGML_OP_MUL) {
        const int n_used = ggml_cuda_exp_fuse2_moe_wsum(cgraph, i);
        if (n_used > 0) {
            ggml_cuda_op_moe_weighted_sum(*cuda_ctx, node, cgraph->nodes[i + 2*n_used - 1], n_used);
            return 2*n_used - 1;
        }
    }
    // SIGMOID(gate) + broadcast MUL (shared-expert gate) -> 1 kernel
    if (node->op == GGML_OP_UNARY && ggml_cuda_exp_fuse2_sigmoid_mul(cgraph, i)) {
        ggml_cuda_op_sigmoid_mul_bcast(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }
    // ADD(alpha, dt) + SOFTPLUS + MUL(a) (GDN decay gate) -> 1 kernel
    if (node->op == GGML_OP_ADD && ggml_cuda_exp_fuse2_add_softplus_mul(cgraph, i)) {
        ggml_cuda_op_add_softplus_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }
#endif
    return 0;
}

int ggml_cuda_try_glue_state_chain(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_CONCAT && gx_ikcs_cf_enabled()) {
        if (int n = ggml_cuda_try_ikcs_cf(ctx, cgraph, i)) {
            return n;
        }
    }
    if (int n = ggml_cuda_try_cola_normq(ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_cola_addnorm(ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_cola_gnorm(ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_cola_gluq(ctx, cgraph, i)) {
        return n;
    }
    return ggml_cuda_try_glue_elem(ctx, cgraph, i);
}

#endif // GGML_EXP_COLA
