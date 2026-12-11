#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

// t2442 (F-041 recorte) — QaSplit adaptativo no scheduler do fork do par AMD.
//
// Em produção o scheduler coloca todas as linhas de decode (sampled/drafted) no batch antes dos
// prompts e só amostra/emite depois que o `llama_decode` inteiro volta. Um decoder ativo espera,
// portanto, o prompt inteiro do `n_batch` (até 8 192 tok) para emitir UM token. Este cabeçalho
// escolhe quanto de prompt cabe por iteração quando há decode concorrente:
//
//   * sem linhas de decode, ou sem prompt pendente, ou prompt que já cabe num chunk pipelined
//     (<= 2 ubatches) -> 0, o limite NÃO atua e o caminho é exatamente o de produção;
//   * caso contrário o orçamento é um número de ubatches que depende do tamanho do lote (linhas de
//     decode em voo) e do contexto/prompt restante: chunk menor onde cada token custa mais tempo.
//
// Opt-in: U_HIP_QASPLIT_ADAPT = 1 (adaptativo) | 2 (fixo em U_HIP_QASPLIT_UB ubatches, controle).
// Ausente/zero/inválido = produção. Estrito decimal, como decode-prio.h.

inline int32_t server_qasplit_decimal(const char * value) {
    if (!value || !*value) {
        return 0;
    }
    int64_t result = 0;
    for (const char * p = value; *p; ++p) {
        if (*p < '0' || *p > '9') {
            return 0;
        }
        result = result * 10 + (*p - '0');
        if (result > std::numeric_limits<int32_t>::max()) {
            return 0;
        }
    }
    return (int32_t) result;
}

inline int32_t server_qasplit_adapt_mode(const char * value) {
    const int32_t mode = server_qasplit_decimal(value);
    return (mode == 1 || mode == 2) ? mode : 0;
}

inline int32_t server_qasplit_fixed_units(const char * value) {
    const int32_t units = server_qasplit_decimal(value);
    return units > 0 ? std::min(units, 1024) : 0;
}

// Derived inputs for the pre-scan. `prompt.n_tokens()` of a slot in SLOT_STATE_STARTED is NOT the
// pending prompt: the scheduler only recomputes `n_past`/`keep_first` inside the main loop, so it
// still carries the previous request's length (t2442-m1 measured the consequence: the cap silently
// did not bind on the first iteration). A newly started slot is treated as cold (whole prompt
// pending, context 0); from PROCESSING_PROMPT on the counters are live.
inline int64_t server_qasplit_prompt_left(bool started, int64_t task_tokens, int64_t prompt_tokens) {
    const int64_t have = started ? 0 : std::max<int64_t>(0, prompt_tokens);
    return std::max<int64_t>(0, task_tokens - have);
}

inline int64_t server_qasplit_ctx(bool started, int64_t prompt_tokens) {
    return started ? 0 : std::max<int64_t>(0, prompt_tokens);
}

// Ubatch-sized prompt chunks an iteration may take while a decode is in flight; 0 = no limit.
// The pipeline depth of C1 is 2 (`LLAMA_C1_PP_DEPTH=2`), so 2 ubatches is the smallest chunk that
// keeps both stages busy; 4 is the short-context default.
inline int32_t server_qasplit_ub_units(int32_t n_ubatch, int32_t n_decode, int64_t prompt_left,
                                      int64_t ctx) {
    if (n_ubatch <= 0 || n_decode <= 0 || prompt_left <= 0) {
        return 0;
    }
    // nothing to split: the remaining prompt already fits in one pipelined chunk
    if (prompt_left <= 2 * (int64_t) n_ubatch) {
        return 0;
    }
    // context axis: a token of prefill costs more at long context, so take fewer per iteration
    int32_t units = (ctx >= 16384 || prompt_left >= 16384) ? 2 : 4;
    // batch axis: with several decode rows in flight every iteration matters more
    if (n_decode >= 3) {
        units = std::max(2, units - 2);
    }
    return units;
}

// New prompt-token allowance per iteration. Never touches context, KV, slots or the decode rows.
inline int32_t server_qasplit_adapt_limit(int32_t n_batch, int32_t n_ubatch, int32_t n_decode,
                                          int64_t prompt_left, int64_t ctx,
                                          int32_t mode, int32_t fixed_units) {
    if (mode <= 0 || n_batch <= 0 || n_ubatch <= 0 || n_decode <= 0 || prompt_left <= 0) {
        return n_batch;
    }
    if (n_decode >= n_batch) {
        return n_batch;
    }
    int64_t cap = 0;
    if (mode == 2) {
        if (fixed_units <= 0) {
            return n_batch;
        }
        cap = (int64_t) fixed_units * (int64_t) n_ubatch;
    } else {
        const int32_t units = server_qasplit_ub_units(n_ubatch, n_decode, prompt_left, ctx);
        if (units <= 0) {
            return n_batch;
        }
        cap = (int64_t) units * (int64_t) n_ubatch;
    }
    const int64_t room = (int64_t) n_batch - (int64_t) n_decode;
    if (cap >= room) {
        return n_batch; // the cap would not bind this iteration
    }
    const int64_t limit = (int64_t) n_decode + cap;
    return (int32_t) std::min<int64_t>(limit, std::numeric_limits<int32_t>::max());
}
