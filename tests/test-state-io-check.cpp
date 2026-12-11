// t2696: teste de CPU da validação de geometria do state-IO (`src/llama-state-io-check.h`).
//
// Não precisa de modelo, GPU nem checkpoint: monta tensores com `no_alloc` e aponta `data` para um
// buffer do próprio teste, e verifica que
//   * toda transferência que cabe na geometria do tensor é ACEITA (inclusive tamanho 0 no fim);
//   * offset+tamanho fora da alocação, tamanho que não é múltiplo de bloco, tensor sem alocação e
//     tensor nulo são RECUSADOS com mensagem que nomeia o tensor e a geometria.
// É a metade negativa do round-trip de estado: o caminho positivo (get_data -> set_data) continua
// coberto pelos testes do llama-context (`tests/llama-context/cases-rs.cpp`), que exigem modelo.

#include "llama-state-io-check.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;

static void expect_ok(const char * what, const ggml_tensor * t, size_t offset, size_t size) {
    try {
        llama_state_io_check_tensor(t, offset, size, "test");
        printf("  ok    %s\n", what);
    } catch (const std::exception & err) {
        printf("  FALHA %s: recusou (%s)\n", what, err.what());
        ++g_fail;
    }
}

static void expect_refuse(const char * what, const ggml_tensor * t, size_t offset, size_t size, const char * needle) {
    try {
        llama_state_io_check_tensor(t, offset, size, "test");
        printf("  FALHA %s: aceitou uma transferência inválida\n", what);
        ++g_fail;
    } catch (const std::exception & err) {
        if (needle && strstr(err.what(), needle) == nullptr) {
            printf("  FALHA %s: mensagem sem '%s': %s\n", what, needle, err.what());
            ++g_fail;
            return;
        }
        printf("  ok    %s -> %s\n", what, err.what());
    }
}

int main() {
    ggml_init_params params = {
        /*.mem_size   =*/ 4*1024*1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        printf("FALHA: ggml_init\n");
        return 1;
    }

    std::vector<float>  buf_f32(256, 0.0f);
    std::vector<uint8_t> buf_q8(544, 0); // 1 linha Q8_0 de 512 elementos = 16 blocos de 34 bytes

    ggml_tensor * f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    strcpy(f32->name, "cache_k_l0");
    f32->data = buf_f32.data();

    ggml_tensor * q8 = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 512);
    strcpy(q8->name, "cache_v_q8");
    q8->data = buf_q8.data();

    ggml_tensor * empty = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    strcpy(empty->name, "sem_alocacao");

    printf("state-io geometry (nbytes f32=%zu q8=%zu)\n", ggml_nbytes(f32), ggml_nbytes(q8));

    expect_ok    ("f32 inteiro",                       f32, 0, ggml_nbytes(f32));
    expect_ok    ("f32 metade final",                  f32, ggml_nbytes(f32)/2, ggml_nbytes(f32)/2);
    expect_ok    ("f32 tamanho 0 no fim",              f32, ggml_nbytes(f32), 0);
    expect_refuse("f32 offset+size > nbytes",          f32, ggml_nbytes(f32)/2, ggml_nbytes(f32), "geometry refused");
    expect_refuse("f32 offset > nbytes",               f32, ggml_nbytes(f32) + 4, 0, "geometry refused");
    expect_refuse("f32 tamanho não múltiplo de bloco", f32, 0, 3, "whole number of");
    expect_ok    ("q8 linha inteira",                  q8, 0, ggml_nbytes(q8));
    expect_refuse("q8 tamanho não múltiplo de bloco",  q8, 0, 512, "whole number of");
    expect_refuse("tensor sem alocação",               empty, 0, 0, "no allocation");
    expect_refuse("tensor nulo",                       nullptr, 0, 0, "null tensor");

    ggml_free(ctx);

    if (g_fail != 0) {
        printf("STATE_IO_CHECK_FAIL %d\n", g_fail);
        return 1;
    }
    printf("STATE_IO_CHECK_OK\n");
    return 0;
}
