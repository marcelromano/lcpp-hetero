// Standalone host test; no CUDA headers, runtime or device required.
// From repo root:
// c++ -std=c++17 -O2 -Iggml/include -Iggml/src/ggml-cuda ggml/tests/test-mmvq-ilrows.cpp -o test-mmvq-ilrows
#include "mmvq-ilrows.h"

#include <cstdio>
#include <initializer_list>

int main() {
    using mode = mmvq_ilrows_mode;
    if (mmvq_ilrows_parse(nullptr) != mode::baseline || mmvq_ilrows_parse("") != mode::baseline ||
        mmvq_ilrows_parse("0") != mode::baseline || mmvq_ilrows_parse("A") != mode::baseline ||
        mmvq_ilrows_parse("4junk") != mode::baseline || mmvq_ilrows_parse("B") != mode::table ||
        mmvq_ilrows_parse("1") != mode::one || mmvq_ilrows_parse("4") != mode::four ||
        mmvq_ilrows_runtime_mode() != mmvq_ilrows_parse(std::getenv("LLAMA_CUDA_MMVQ_ILROWS"))) {
        return 1;
    }
    int cases = 0;
    for (const auto m : {mode::baseline, mode::table, mode::one, mode::four}) {
        for (const auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_F16}) {
            for (int cols = 1; cols <= 9; ++cols) {
                for (const int rows : {0, 2, 3, 4, 5, 4096, 4098}) {
                    for (const bool eligible : {false, true}) {
                        const int actual = mmvq_ilrows_select(m, type, cols, rows, eligible);
                        const bool active = eligible && type == GGML_TYPE_IQ3_S && cols >= 2 && cols <= 8 && rows > 0;
                        const int expected = !active || m == mode::baseline ? 0 :
                            m == mode::one ? 1 : rows % 4 == 0 ? 4 : 0;
                        if (actual != expected || (actual != 0 && (rows / actual) * actual != rows)) {
                            std::fprintf(stderr, "mode=%d type=%d cols=%d rows=%d eligible=%d: got %d, want %d\n",
                                         int(m), int(type), cols, rows, eligible, actual, expected);
                            return 1;
                        }
                        ++cases;
                    }
                }
            }
        }
    }
    std::printf("PASS: %d dispatch/tiling cases (CPU only)\n", cases);
}
