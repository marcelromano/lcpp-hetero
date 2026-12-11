#pragma once
// t2696: validação de geometria das transferências de tensor do state-IO (checkpoints de contexto).
//
// Cada `io.write_tensor()/io.read_tensor()` do state-IO vira uma cópia assíncrona
// (ggml_backend_tensor_set_n / get_n) enfileirada e só executada no destrutor do leitor/escritor.
// Até a t2695 nada conferia se `offset + size` cabia no tensor: um blob de checkpoint inconsistente
// (tamanho de linha de outra geometria, cell_count de outra linhagem, tensor sem alocação) virava
// hipMemcpyAsync/cudaMemcpyAsync fora da alocação, e o runtime reporta o erro na CHAMADA SEGUINTE —
// na t2694 §7.2 o "ROCm error: an illegal memory access" apareceu no hipMemcpyAsync do restore,
// depois de `common_prompt_checkpoint::load_tgt` → `llama_context::state_seq_set_data`, sem nome de
// tensor nem geometria que permitissem diagnosticar.
//
// Esta checagem roda ANTES do enfileiramento, no lado de gravação e no de leitura, host/arquivo/device.
// Em caso de inconsistência ela lança `std::runtime_error`, que os chamadores (`state_seq_get_data` /
// `state_seq_set_data`) transformam em "sem checkpoint" — o slot reprocessa o prompt em vez de o
// processo morrer, e o log diz exatamente qual tensor, tipo e geometria recusaram.
//
// `T2696_TRACE=1` imprime cada transferência aceita (nome, tipo, offset, size, nbytes).
#include "ggml.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static inline void llama_state_io_check_tensor(
        const ggml_tensor * tensor,
        size_t offset,
        size_t size,
        const char * what) {
    if (tensor == nullptr) {
        throw std::runtime_error(std::string(what) + ": null tensor in state payload");
    }

    if (tensor->data == nullptr) {
        throw std::runtime_error(std::string(what) + ": tensor '" + tensor->name + "' has no allocation");
    }

    const size_t nbytes    = ggml_nbytes(tensor);
    const size_t type_size = ggml_type_size(tensor->type);

    if (offset > nbytes || size > nbytes - offset) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                "%s: tensor '%s' (%s, ne=[%" PRId64 ", %" PRId64 "]) geometry refused: offset %zu + size %zu > %zu bytes",
                what, tensor->name, ggml_type_name(tensor->type),
                (int64_t) tensor->ne[0], (int64_t) tensor->ne[1], offset, size, nbytes);
        throw std::runtime_error(buf);
    }

    if (type_size == 0 || size % type_size != 0) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                "%s: tensor '%s' (%s) size %zu is not a whole number of %zu-byte blocks",
                what, tensor->name, ggml_type_name(tensor->type), size, type_size);
        throw std::runtime_error(buf);
    }

    if (getenv("T2696_TRACE") != nullptr) {
        fprintf(stderr, "[t2696-io] %s '%s' %s off=%zu size=%zu / %zu\n",
                what, tensor->name, ggml_type_name(tensor->type), offset, size, nbytes);
    }
}
