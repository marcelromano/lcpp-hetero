#include "common.h"
#include "f1052-glue.h"

#include <cassert>
#include <cstdio>
#include <string>

namespace {

struct env_map {
    std::string value;

    static const char * get(const char * name) {
        (void) name;
        return instance().value.empty() ? nullptr : instance().value.c_str();
    }

    static env_map & instance() {
        static env_map map;
        return map;
    }
};

} // namespace

int main() {
    printf("test-f1052-glue: lookup profile is opt-in and bounded\n");

    // 1. no LLAMA_F1052_NGRAM: no type, no parameter change.
    env_map::instance().value.clear();
    common_params_speculative params;
    const auto before = params.ngram_mod;
    const auto off = f1052::lookup_from_env(env_map::get);
    assert(!off.enabled);
    f1052::lookup_apply(off, params);
    assert(params.types == std::vector<common_speculative_type>({ COMMON_SPECULATIVE_TYPE_NONE }));
    assert(params.ngram_mod.n_match == before.n_match);
    assert(params.ngram_mod.n_min   == before.n_min);
    assert(params.ngram_mod.n_max   == before.n_max);

    // 2. unknown value fails closed.
    env_map::instance().value = "mod64";
    const auto bad = f1052::lookup_from_env(env_map::get);
    assert(!bad.enabled);
    assert(!f1052::lookup_mode_known(env_map::instance().value.c_str()));

    // 3. the only known profile appends ngram-mod once and keeps draft width <= 3.
    env_map::instance().value = "mod3";
    const auto cfg = f1052::lookup_from_env(env_map::get);
    assert(cfg.enabled);
    assert(cfg.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
    assert(cfg.n_match == 16 && cfg.n_min == 1 && cfg.n_max == 3);
    assert(f1052::lookup_mode_known(env_map::instance().value.c_str()));

    params.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    f1052::lookup_apply(cfg, params);
    f1052::lookup_apply(cfg, params); // idempotent
    int n_ngram = 0;
    for (const auto type : params.types) {
        n_ngram += type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ? 1 : 0;
    }
    assert(n_ngram == 1);
    assert(params.ngram_mod.n_match == 16);
    assert(params.ngram_mod.n_min   == 1);
    assert(params.ngram_mod.n_max   == 3);

    // 4. MTP hysteresis must not learn from a lookup draft, replay or synthetic verify.
    assert(f1052::adaptive_update_allowed(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, false, false));
    assert(!f1052::adaptive_update_allowed(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, false, false));
    assert(!f1052::adaptive_update_allowed(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, true, false));
    assert(!f1052::adaptive_update_allowed(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, false, true));

    printf("test-f1052-glue: OK\n");
    return 0;
}
