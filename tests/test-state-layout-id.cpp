// F-055/t2405 -- identificador de layout do estado sequencial.
//
// Prova, sem GPU, que:
//  1. o identificador publicado (`state_contract.state_layout`, "ss-<16 hex>") e derivado do
//     layout efetivo: dois contextos do MESMO modelo com tipos de K/V diferentes tem ids
//     diferentes, e dois contextos com o mesmo layout tem o mesmo id (deterministico);
//  2. o blob salvo leva o mesmo valor no cabecalho (5 palavras: magic, versao, hash hi, hash
//     lo, n_tokens) e o loader recusa um blob de layout diferente ANTES de tocar no destino;
//  3. o layout muda com a rotacao de atencao (n_rot_k/n_rot_v), que e justamente o eixo que
//     muda sem mudar de arquitetura/tipos -- o caso que a t2391 viu passar silencioso.
//
// Uso: test-state-layout-id <modelo.gguf>   (fixture sintetica pequena, CPU)
#include "llama.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-state-layout.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <unistd.h>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

static bool digest_ok(const char * id) {
    if (id == nullptr || std::strlen(id) != 19 || std::strncmp(id, "ss-", 3) != 0) {
        return false;
    }
    for (int i = 3; i < 19; ++i) {
        if (!std::isxdigit((unsigned char) id[i])) {
            return false;
        }
    }
    return true;
}

static llama_context * make_ctx(llama_model * model, ggml_type type_k, ggml_type type_v) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 256;
    cp.n_seq_max = 2;
    cp.n_batch   = 32;
    cp.n_ubatch  = 32;
    cp.n_threads = 2;
    cp.type_k    = type_k;
    cp.type_v    = type_v;
    return llama_init_from_model(model, cp);
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token   [i] = tokens[i];
        batch.pos     [i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id  [i][0] = 0;
        batch.logits  [i] = i + 1 == tokens.size();
    }
    batch.n_tokens = (int32_t) tokens.size();
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

// layout do cache de atencao isolado: permite alternar SO a rotacao (mesmo modelo, mesmos tipos)
static std::string kv_descriptor(llama_model * model, bool rot_disabled) {
    setenv("LLAMA_ATTN_ROT_DISABLE", rot_disabled ? "1" : "0", 1);
    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
            true, false, true, 64, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
    std::string desc;
    kv.state_layout_describe(desc);
    return desc;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    // --- 1/2: contexto real, id publicado x cabecalho do blob x recusa do loader
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "FAIL: nao carregou %s\n", argv[1]);
        llama_backend_free();
        return 1;
    }

    llama_context * ctx_a = make_ctx(model, GGML_TYPE_F16, GGML_TYPE_F16);
    // f32 x f16 no MESMO modelo: so o layout do cache muda (q8_0 nao e divisivel por head 16)
    llama_context * ctx_b = make_ctx(model, GGML_TYPE_F32, GGML_TYPE_F32);
    llama_context * ctx_c = make_ctx(model, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx_a && ctx_b && ctx_c, "contextos nao criados");
    if (!ctx_a || !ctx_b || !ctx_c) {
        llama_backend_free();
        return 1;
    }

    const char * id_a = llama_state_seq_layout_id(ctx_a);
    const char * id_b = llama_state_seq_layout_id(ctx_b);
    const char * id_c = llama_state_seq_layout_id(ctx_c);
    const uint64_t hash_a = llama_state_seq_layout_hash(ctx_a);

    CHECK(digest_ok(id_a), "id A fora do formato: %s", id_a ? id_a : "(null)");
    CHECK(digest_ok(id_b), "id B fora do formato: %s", id_b ? id_b : "(null)");
    CHECK(std::strcmp(id_a, id_c) == 0, "mesmo layout, ids diferentes: %s x %s", id_a, id_c);
    CHECK(hash_a == llama_state_seq_layout_hash(ctx_c), "mesmo layout, hashes diferentes");
    CHECK(std::strcmp(id_a, id_b) != 0, "layout diferente com o MESMO id (%s)", id_a);
    CHECK(llama_state_seq_layout_descriptor(ctx_a) != nullptr, "descritor nulo");
    std::printf("id_f16=%s\nid_f32=%s\n", id_a, id_b);
    std::printf("desc_f16=%s\ndesc_f32=%s\n",
            llama_state_seq_layout_descriptor(ctx_a), llama_state_seq_layout_descriptor(ctx_b));

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> prompt;
    for (int32_t i = 0; i < 8; ++i) {
        prompt.push_back((llama_token) (4 + (i * 7) % (n_vocab - 8)));
    }
    CHECK(decode_tokens(ctx_a, prompt), "decode no ctx A falhou");

    char path[512];
    std::snprintf(path, sizeof(path), "%s/state-layout-%ld.bin",
            std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp", (long) getpid());
    const size_t written = llama_state_seq_save_file(ctx_a, path, 0, prompt.data(), prompt.size());
    CHECK(written > 0, "save falhou");

    {
        std::FILE * f = std::fopen(path, "rb");
        CHECK(f != nullptr, "blob nao abriu");
        if (f) {
            uint32_t header[5] = {0, 0, 0, 0, 0};
            const size_t n = std::fread(header, sizeof(uint32_t), 5, f);
            std::fclose(f);
            CHECK(n == 5, "cabecalho curto (%zu palavras)", n);
            CHECK(header[0] == (uint32_t) LLAMA_STATE_SEQ_MAGIC, "magic errado");
            CHECK(header[1] == (uint32_t) LLAMA_STATE_SEQ_VERSION, "versao do container errada");
            const uint64_t hash_file = ((uint64_t) header[2] << 32) | (uint64_t) header[3];
            CHECK(hash_file == hash_a, "hash no cabecalho (%016llx) != id publicado (%016llx)",
                    (unsigned long long) hash_file, (unsigned long long) hash_a);
            CHECK(header[4] == (uint32_t) prompt.size(), "n_tokens no cabecalho errado");
        }
    }
    CHECK(llama_state_seq_restore_file_capacity(ctx_c, 0) >= written,
            "bound derivado (%llu) < blob real (%zu): o cabecalho de 5 palavras nao foi contado",
            (unsigned long long) llama_state_seq_restore_file_capacity(ctx_c, 0), written);

    {
        std::vector<llama_token> out(prompt.size() + 8, 0);
        size_t count = 0;
        const size_t n_b = llama_state_seq_load_file(ctx_b, path, 0, out.data(), out.size(), &count);
        CHECK(n_b == 0, "loader ACEITOU blob de layout diferente (%zu bytes)", n_b);

        count = 0;
        const size_t n_c = llama_state_seq_load_file(ctx_c, path, 0, out.data(), out.size(), &count);
        CHECK(n_c > 0, "loader recusou blob do MESMO layout");
        CHECK(count == prompt.size(), "tokens restaurados (%zu) != salvos (%zu)", count, prompt.size());
        if (count == prompt.size()) {
            CHECK(std::memcmp(out.data(), prompt.data(), prompt.size() * sizeof(llama_token)) == 0,
                    "tokens restaurados diferentes");
        }
    }
    std::remove(path);

    llama_free(ctx_a);
    llama_free(ctx_b);
    llama_free(ctx_c);
    llama_model_free(model);

    // --- 3: a rotacao deixa de ser invisivel (mesmo modelo, mesmos tipos, so n_rot muda)
    {
        std::unique_ptr<llama_model> probe(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        probe->hparams = {};
        probe->hparams.n_layer_all        = 1;
        probe->hparams.n_embd_head_k_full = 64;   // 64 % 64 == 0 habilita a rotacao com K quantizado
        probe->hparams.n_embd_head_v_full = 64;
        probe->hparams.n_head_arr.fill(1);
        probe->hparams.n_head_kv_arr.fill(1);
        std::iota(probe->hparams.kv_source_impl.begin(), probe->hparams.kv_source_impl.end(), 0);
        probe->layers.resize(1);

        const std::string desc_rot  = kv_descriptor(probe.get(), false);
        const std::string desc_flat = kv_descriptor(probe.get(), true);
        CHECK(desc_rot.find("rot_k=64") != std::string::npos, "rotacao de K nao entrou no descritor: %s", desc_rot.c_str());
        CHECK(desc_flat.find("rot_k=0") != std::string::npos, "rotacao desligada nao zerou rot_k: %s", desc_flat.c_str());
        CHECK(llama_state_layout::hash(desc_rot) != llama_state_layout::hash(desc_flat),
                "rotacao diferente com o MESMO identificador de layout");
        CHECK(kv_descriptor(probe.get(), false) == desc_rot, "descritor nao deterministico");
        std::printf("id_rot=%s\nid_sem_rot=%s\n",
                llama_state_layout::id(desc_rot).c_str(), llama_state_layout::id(desc_flat).c_str());
        unsetenv("LLAMA_ATTN_ROT_DISABLE");
    }

    std::printf("container=%d schema=%d\n", LLAMA_STATE_SEQ_VERSION, LLAMA_STATE_SEQ_SCHEMA_REV);
    std::printf("%s (%d falhas)\n", g_fail == 0 ? "PASS t2405 state layout id" : "FAIL t2405 state layout id", g_fail);

    llama_backend_free();
    return g_fail == 0 ? 0 : 1;
}
