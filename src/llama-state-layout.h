#pragma once

// F-055/t2405: identificador do layout do estado serializado por `llama_state_seq_*`.
//
// O rebase da t2391 mudou os bytes de `llama_state_seq_*` (722 829 372 -> 765 521 352 B,
// restore recusada com "mismatched layer count") sem mudar `LLAMA_STATE_SEQ_VERSION` nem o
// `kv_layout` anunciado -- o `select()` do pool-proxy autorizava uma restore que o engine
// recusava e o turno caia num cold prefill silencioso.
//
// O identificador e derivado daquilo que de fato vai para o arquivo: versao do container,
// revisao do esquema (sobe a cada mudanca de layout que a versao nao capture), arquitetura,
// tipos e tamanhos de K/V/S por camada, transposicao de V, rotacao de atencao e numero de
// streams. Nao depende do nome do build/rebase, entao dois builds do mesmo codigo produzem o
// mesmo identificador e um rebase que mude o layout muda o identificador mesmo que ninguem
// lembre de subir `LLAMA_STATE_SEQ_VERSION` (foi exatamente o incidente da t2391).
//
// Regra de manutencao: qualquer edicao em `state_seq_write_data`/`state_seq_read_data`
// (src/llama-context.cpp), `llama_kv_cache::state_write*`, `llama_memory_recurrent::state_write*`
// ou nos `state_layout_describe` correspondentes exige subir `LLAMA_STATE_SEQ_SCHEMA_REV`
// (include/llama.h). `tests/test-state-layout-id.cpp` cobre o caminho.

//
// t2586: o v4 legado nao carrega este identificador. A variante v4 replay (F-512) usa
// magic dedicado e grava/publica o identificador como no v5. Sem essa discriminacao, duas
// engines v4 anunciam o mesmo contrato e gravam secoes recorrentes incompativeis quando o rollback
// difere: o replay de entradas pendentes (`cparams.rs_replay`, upstream d35dc4d9e) grava
// `cell.rs_pend` no meta e os planos spk/spv/spgb depois dos tensores S, enquanto o rollback por
// snapshots (linhagem de producao do 35B, upstream anterior a d35dc4d9e) nao grava nenhum dos
// dois. A restauracao cruzada so e segura quando as duas pontas usam a mesma estrategia: um blob
// v4 do 35B com checkpoint+draft nao cruza entre as duas linhagens. O discriminante permite
// rejeitar antes de ler o payload; interop exigiria unificar o rollback, nao so o envelope.

#include <cstdint>
#include <cstdio>
#include <string>

#include "ggml.h"

// FNV-1a 64 bits: barato, deterministico e sem dependencia (roda no caminho de /props).
#define LLAMA_STATE_LAYOUT_FNV_OFFSET 0xcbf29ce484222325ULL
#define LLAMA_STATE_LAYOUT_FNV_PRIME  0x00000100000001b3ULL

struct llama_state_layout {
    static uint64_t hash(const std::string & desc) {
        uint64_t h = LLAMA_STATE_LAYOUT_FNV_OFFSET;
        for (unsigned char c : desc) {
            h ^= (uint64_t) c;
            h *= LLAMA_STATE_LAYOUT_FNV_PRIME;
        }
        return h;
    }

    // "ss-<16 hex>" -- mesma string publicada em `state_contract` e derivada do cabecalho do blob
    static std::string id(uint64_t h) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "ss-%016llx", (unsigned long long) h);
        return std::string(buf);
    }

    static std::string id(const std::string & desc) {
        return id(hash(desc));
    }

    // prefixo do layout base; o pool compara o base (config) e o id derivado separadamente
    static constexpr const char * BASE = "upstream-v1.0.0-rotation";

    // nome estavel do tipo (inclusive para "ausente", que tambem muda o layout)
    static std::string type_name(ggml_type type) {
        if (type < 0 || type >= GGML_TYPE_COUNT) {
            return "undefined";
        }
        return ggml_type_name(type);
    }
};
