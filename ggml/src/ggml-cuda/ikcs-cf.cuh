#pragma once

// t2692: conv-state chain of the production 35B (ik_llama.cpp style), ported from the t2362 fork
// (8289d29cb, ssm-conv.cu/cuh under GGML_EXP_COLA). The unified tree already fuses the *replay*
// layout (CPY-anchored, GGML_CUDA_GLUE_IKCS, fusion.cu); this one is the CONCAT-anchored layout that
// the production regime (cparams.n_rs_seq == 0, MTP with n_rs_seq 0) actually builds.
// Enabled by GGML_CUDA_GLUE_IKCS_CF=1 or by the production bit GGML_COLA & 4; the rollback store is
// its own switch (GGML_CUDA_GLUE_IKCS_CF_RB=1 or GGML_COLA & 128).
#ifdef GGML_EXP_COLA
#include "common.cuh"

#define GGML_IKCS_MAX_SNAP 8
#define GGML_IKCS_MAX_T    8

// t2025: rollback store of the conv state (cparams.n_rs_seq > 0, see build_conv_state_store).
//   SET_ROWS(slots, windows, slot_order) writes the Kw = min(n_t, K) overlapping 3-wide windows of
//   concat(state, x) into slots Kw-1 .. 0 of the conv cache ([TAG_RECURRENT_ROLLBACK_SPLITS]); the
//   fused kernel writes the same cells from its registers, so arange/scale/cast/views/set_rows cost nothing.
struct ggml_ikcs_rollback {
    float *       dst;     // cache view [3, K, C, n_s]
    int64_t       dst_nb1; // slot stride (elements)
    int64_t       dst_nb2; // channel stride (3 floats)
    int64_t       dst_nb3; // sequence stride
    int           K;       // n_rs_seq + 1 reserved slots
    int           Kw;      // windows written by this ubatch
};

// ik_llama.cpp-style conv-state step for decode (1 <= n_t <= 8, d_conv == 4):
//   concat(state, x) -> {K x (view, cpy into the cache) | SET_ROWS rollback store} -> ssm_conv -> silu
// as ONE kernel.
// cat: the CONCAT node (never materialized), cpys: the CPY nodes of the K snapshots (simple store),
// rb: the rollback store (nullptr on the simple one), act: the SILU node (output).
// The caller (ggml_cuda_try_ikcs_cf) has validated shapes, strides, use counts and memory ranges.
void ggml_cuda_ikcs_cf_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * cat, const ggml_tensor * const * cpys,
                              int n_snap, const ggml_tensor * ssm, const ggml_tensor * act,
                              const ggml_ikcs_rollback * rb = nullptr, bool tmp_out = false);
#endif // GGML_EXP_COLA
