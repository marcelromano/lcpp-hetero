#pragma once

// Runtime knobs of the unified "glue" fusions (unif/g4 HIP, unif/g4-ring CUDA).
//
// The production forks (<= t2362) expressed the same levers under other names: the decode-time
// glue fusions were a bitmask in `GGML_COLA` (cola.cuh: 1 = gates, 2 = norm+q8_1, 4 = conv-state
// chain, 8 = gated norm, 16 = swiglu, 32 = sigmoid, 64 = add+norm, 128 = rollback store) and the
// A5 conv+L2 fuse was `GGML_CUDA_SSM_CONV_L2=1`. The unified build keeps one name per ported
// fusion.
//
// Defaults (t2694): a lever that the production binary turns on **by default** has to be on by
// default here too — a default-on fusion ported as opt-in is the silent regression that cost the
// t2692 round (the state chain was already fused and stayed disabled, because the production
// `GGML_COLA` defaults to 0xff while the unified build only read it when the env was declared).
// So `GGML_COLA` keeps the production default here: unset = 0xff = every ported bit on, and
// `GGML_COLA=0` is the kill switch. An explicitly declared unified name (`GGML_CUDA_GLUE_*`)
// always wins over the bitmask, so the same build yields the A/B arm without rebuilding.
//
// Header-only and free of backend dependencies so the CPU test (tests/test-glue-env.cpp) can pin
// the mapping without a GPU.

#include <stdlib.h>
#include <string.h>

// Bit of the production `GGML_COLA` bitmask that gated the same fusion.
#define GGML_GLUE_LEGACY_COLA_GATES 1   // alpha/beta projections + softplus (+ sigmoid)
#define GGML_GLUE_LEGACY_COLA_SIGK  32  // sigmoid of the beta projection inside the gates kernel
#define GGML_GLUE_LEGACY_COLA_NORMQ 2   // RMS_NORM -> MUL(w) + quantize_q8_1
#define GGML_GLUE_LEGACY_COLA_CONV  4   // conv-state chain (what the unified build calls IKCS)
#define GGML_GLUE_LEGACY_COLA_GNORM 8   // GDN gated norm + quantize_q8_1
#define GGML_GLUE_LEGACY_COLA_GLUQ  16  // SWIGLU + quantize_q8_1
#define GGML_GLUE_LEGACY_COLA_ADDN  64  // residual ADD -> RMS_NORM -> MUL(w) + quantize_q8_1
#define GGML_GLUE_LEGACY_COLA_RB    128 // conv-state rollback store inside the ikcs kernel

// Opt-in flag: exactly "1" turns the fusion on (same rule as the unified glue helpers).
static inline int ggml_glue_env_flag(const char * name) {
    const char * v = getenv(name);
    return v != NULL && strcmp(v, "1") == 0;
}

// Runtime mask of the production `GGML_COLA`, with the production default: unset = 0xff (all
// fusions on), declared = its value (`GGML_COLA=0` is the kill switch, `GGML_COLA=5` is the
// gates|conv A/B arm). Mirrors `ggml_cuda_cola_mask()` of the production fork.
static inline int ggml_glue_cola_mask(void) {
    const char * v = getenv("GGML_COLA");
    return v == NULL ? 0xff : atoi(v);
}

// Legacy GGML_COLA bit test, with the production default of the mask (see above).
static inline int ggml_glue_legacy_cola_bit(int bit) {
    return bit != 0 && (ggml_glue_cola_mask() & bit) != 0;
}

// Switch of a fusion that the production binary compiles in unconditionally (the 35B recipe's
// `GGML_EXP_FUSE2` block, not a `GGML_COLA` bit): unset = on, and an explicitly declared unified
// name still wins ("1" on, anything else off) so the same build gives the A/B arm. `GGML_COLA=0`
// does not turn it off, exactly like the production binary.
static inline int ggml_glue_switch_compiled_in(const char * name) {
    const char * v = getenv(name);
    if (v != NULL) {
        return strcmp(v, "1") == 0;
    }
    return 1;
}

// Switch of a ported fusion: an explicitly declared unified name wins ("1" on, anything else off);
// with the name unset, the production bit of the mask decides. This is the single rule shared by
// the dispatch matchers and by tests/test-glue-env.cpp.
static inline int ggml_glue_switch(const char * name, int bit) {
    const char * v = getenv(name);
    if (v != NULL) {
        return strcmp(v, "1") == 0;
    }
    return ggml_glue_legacy_cola_bit(bit);
}
