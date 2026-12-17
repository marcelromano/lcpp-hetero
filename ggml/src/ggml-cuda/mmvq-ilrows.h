#pragma once

#include "ggml.h"

#include <cstdlib>

enum class mmvq_ilrows_mode { baseline, table, one, four };

inline mmvq_ilrows_mode mmvq_ilrows_parse(const char * value) {
    switch (value && value[0] && !value[1] ? value[0] : '\0') {
        case '1': return mmvq_ilrows_mode::one;
        case '4': return mmvq_ilrows_mode::four;
        case 'B': return mmvq_ilrows_mode::table;
        default:  return mmvq_ilrows_mode::baseline;
    }
}

inline mmvq_ilrows_mode mmvq_ilrows_runtime_mode() {
    static const auto mode = mmvq_ilrows_parse(std::getenv("LLAMA_CUDA_MMVQ_ILROWS"));
    return mode;
}

struct mmvq_ilrows_entry {
    ggml_type type;
    int rows[7]; // output columns 2 through 8
};

inline int mmvq_ilrows_select(mmvq_ilrows_mode mode, ggml_type type, int cols, int rows, bool eligible) {
    // Experimental seeds, not measurements. 0 means use the existing kernel.
    constexpr mmvq_ilrows_entry table[] = {
        { GGML_TYPE_IQ3_S, { 4, 4, 4, 4, 4, 4, 4 } },
    };
    if (!eligible || mode == mmvq_ilrows_mode::baseline || cols < 2 || cols > 8 || rows <= 0) {
        return 0;
    }
    for (const auto & entry : table) {
        if (entry.type == type) {
            const int r = mode == mmvq_ilrows_mode::one ? 1 : mode == mmvq_ilrows_mode::four ? 4 : entry.rows[cols - 2];
            // Only launch full tiles; padded/tail handling stays with the existing kernel.
            return r && rows % r == 0 ? r : 0;
        }
    }
    return 0;
}
