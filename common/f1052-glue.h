#pragma once

#include <algorithm>
#include <cstring>
#include <string>

#include "common.h"

// F-1052 (t3246): env-only glue for the cheap N1 levers.
//
// Nothing here changes a default. The lookup profile is applied only when
// LLAMA_F1052_NGRAM names a known profile; the adaptive controller keeps its
// existing opt-in variables (LLAMA_MTP_ADAPTIVE / LLAMA_MTP_ADAPTIVE_UP).
// The "mod3" profile keeps the draft width at the production n_max so the
// verifier graph and slot geometry are not changed by adding lookup.
namespace f1052 {

struct lookup_config {
    bool                   enabled = false;
    common_speculative_type type    = COMMON_SPECULATIVE_TYPE_NONE;
    int                    n_match = 0;
    int                    n_min   = 0;
    int                    n_max   = 0;
};

inline bool lookup_mode_known(const char * value) {
    return value && *value && std::strcmp(value, "mod3") == 0;
}

template <typename Env>
inline lookup_config lookup_from_env(Env env) {
    lookup_config result;
    if (env == nullptr) {
        return result;
    }

    const char * value = env("LLAMA_F1052_NGRAM");
    if (!lookup_mode_known(value)) {
        return result;
    }

    result.enabled = true;
    result.type    = COMMON_SPECULATIVE_TYPE_NGRAM_MOD;
    result.n_match = 16;
    result.n_min   = 1;
    result.n_max   = 3;
    return result;
}

inline void lookup_apply(const lookup_config & config, common_params_speculative & params) {
    if (!config.enabled) {
        return;
    }

    if (std::find(params.types.begin(), params.types.end(), config.type) == params.types.end()) {
        params.types.push_back(config.type);
    }

    params.ngram_mod.n_match = config.n_match;
    params.ngram_mod.n_min   = config.n_min;
    params.ngram_mod.n_max   = config.n_max;
}

// The MTP hysteresis learns from MTP verifies only. With a lookup drafter in
// front of draft-mtp, common_speculative_draft() may fill a round from ngram;
// feeding that round to the MTP controller would move its depth from a policy
// it never tested.
inline bool adaptive_update_allowed(common_speculative_type last_type, bool is_replay, bool has_synth_probs) {
    return !is_replay && !has_synth_probs && last_type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
}

} // namespace f1052
