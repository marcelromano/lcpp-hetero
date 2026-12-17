// t2813/t2820 — teste dirigido do MUL_MAT_ID (MoE) e do MUL_MAT denso MULTI-COLUNA por tipo x
// n_tokens: e' o "test-backend-ops dirigido por tipo x ncols_dst 1..4" do item 2 da t2813, agora
// dentro do `ctest` (t2820) como gate de casco ANTES da janela de GPU.
//
// O que ele mede e por que existe: o verify do MTP roda o modelo ALVO com n_tokens = n_max + 1 (3 com
// o preset do pacote), e o decode normal (plain) roda com n_tokens = 1. No par, com n_tokens > 1 e ids
// (MUL_MAT_ID), o backend do gfx906 (MI50) troca o kernel upstream `mul_mat_vec_q_moe` pelos kernels
// do fork (`mul_mat_vec_q_moe_gcn2`, e o caminho exp15/gcn2v2 com tabelas em LDS) — caminho que o plain
// NUNCA exercita. Este teste compara o resultado do backend com a referencia da CPU para as mesmas
// entradas, por tipo e por n_tokens, e publica o erro relativo L2.
//
// Formas (as do modelo; fonte: censo do GGUF em work/t2808/censo-*.json):
//   as  = [k=2048, n=512, n_exp]     (ffn_{gate,up}_exps.weight de um expert) — n_exp = 256, o do RCO
//   b   = [k, 1, n_tokens]           (o layout que o ggml_mul_mat_id usa no MoE do decode)
//   ids = [n_used, n_tokens]  I32
//   out = [n, n_used, n_tokens]
// n_tokens = 1 e' o caminho do plain; 2..4 sao o verify do MTP (n_max 1..3). O modo `dense` cobre
// `attn_*`/`ssm_out`/`shexp`, que tambem rodam com nt colunas no verify.
//
// Veredito: rel_l2 = ||gpu - cpu||_2 / ||cpu||_2 <= --tol (default 5e-2). A quantizacao das ativacoes
// em q8_1 ja' custa ~1e-2 sozinha (test-backend-ops usa NMSE 5e-4 = rel_l2 ~2,2e-2 para MUL_MAT_ID), e
// uma leitura LDS errada custa O(1) — a faixa e' larga o bastante para separar as duas coisas.
//
// NO CTEST (t2820) — gate de casco, sem GPU, antes de pedir janela:
//   ctest -R mmvq-moe-multi-parity --output-on-failure        # preset `casco` (formas do modelo)
//   ctest -R mmvq-moe-multi-parity -V                        # mostra DEV/CASE
// Sem device GPU o binario imprime TEST_VERDICT SKIP e devolve 77; o CMake declara
// SKIP_RETURN_CODE 77, entao numa maquina de build sem ROCm o teste fica SKIP (nao falso-verde e nao
// reprovacao). Com GPU: `-DMMVQ_MOE_MULTI_DEV=ROCm1` no configure, ou a env `MMVQ_MOE_MULTI_DEV`, ou
// `--dev ROCm1` na linha de comando. No par os dois devices sao `ROCm0` (RX 7900 XT, gfx1100) e
// `ROCm1` (MI50, gfx906) — o caminho do fork so' existe no gfx906.
//
// Uso direto (no host AMD de teste, dentro do diretorio do artefato):
//   ./mmvq-moe-multi-parity --dev ROCm1 --preset full --dump /tmp/t2820/out/parity/base
//   GGML_MMVQ_GCN2=0 ./mmvq-moe-multi-parity --dev ROCm1 --preset full --dump .../nofork  # A/B no MESMO binario
//
// Presets (flags explicitas vencem o preset):
//   smoke  tipos iq3_xxs,iq2_s / nt 1,3 / id,dense / n_exp 8     (~2 s, fumaça de ligacao)
//   casco  tipos iq3_xxs,iq2_s,iq2_xs,iq2_xxs,iq4_xs / nt 1,3 / id,dense / n_exp 256   (default)
//   full   10 tipos (inclui q4_k/q5_k/q6_k/iq1_m) / nt 1,2,3,4 / id,dense / n_exp 256  (janela)
//
// `--allow-cpu` roda dos dois lados no CPU device: serve para medir o custo e a REPRODUTIBILIDADE da
// quantizacao sem GPU (dois `--dump` com --threads 1 e 8 tem de sair byte a byte iguais); a paridade
// CPU x CPU e' zero por construcao e nao prova nada sobre o kernel.
//
// Custo: a quantizacao dos pesos e' o gargalo (n_exp=256 x n=512 = 131072 linhas de 2048). Ela roda
// UMA vez por (tipo, modo) — fora do laco de n_tokens — e em paralelo por faixa de linhas (cada
// faixa e' independente: o RNG e' por linha e o `ggml_quantize_chunk` recebe `start` em elementos e
// grava em `dst + start/n_per_row*row_size`). Com --threads 8 o caso de 256 experts cai de ~65 s para
// ~10 s, e os n_tokens extras sao baratos (so' ativacoes + matvec dos experts usados).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// RNG deterministico POR LINHA (t2820): o dado de entrada nao pode depender da
// ordem dos lacos nem do numero de threads, senao duas execucoes do teste nao
// sao comparaveis e um --dump perde sentido.
static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30))*0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27))*0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct row_rng {
    uint64_t s;
    explicit row_rng(uint64_t seed) : s(seed) {}
    float next() {
        s = splitmix64(s);
        // [0,1) -> [-1,1) sem perder bits: usa 24 bits da mantissa
        const uint32_t u = (uint32_t) (s >> 40);
        return ((float) u/(float) 0xFFFFFFu)*2.0f - 1.0f;
    }
};

static uint64_t seed_of(const char * tag, int type_id, bool dense) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const char * p = tag; *p; ++p) {
        h = (h ^ (uint64_t) (unsigned char) *p)*0x100000001B3ull;
    }
    h = (h ^ (uint64_t) (uint32_t) type_id)*0x100000001B3ull;
    h = (h ^ (uint64_t) (dense ? 1u : 0u))*0x100000001B3ull;
    return splitmix64(h);
}

static bool write_raw(const std::string & path, const void * data, size_t nbytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "sem arquivo %s\n", path.c_str());
        return false;
    }
    const bool ok = fwrite(data, 1, nbytes, f) == nbytes;
    fclose(f);
    return ok;
}

// ggml nao tem nome->tipo publico (`ggml_type_name` so' vai na outra direcao): tabela dos tipos que
// este teste cobre. A comparacao ignora caixa porque o ggml batiza os K-quants como `q4_K`/`q6_K`.
static bool name_eq_ci(const char * a, const char * b) {
    for (; *a && *b; ++a, ++b) {
        const int ca = (*a >= 'A' && *a <= 'Z') ? *a + 32 : *a;
        const int cb = (*b >= 'A' && *b <= 'Z') ? *b + 32 : *b;
        if (ca != cb) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

static ggml_type type_by_name(const char * n) {
    static const ggml_type all[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    };
    for (ggml_type t : all) {
        if (name_eq_ci(ggml_type_name(t), n)) {
            return t;
        }
    }
    return GGML_TYPE_COUNT;
}

struct case_cfg {
    int64_t k      = 2048;
    int64_t n      = 512;   // rows of each expert
    int64_t n_exp  = 256;   // experts do modelo (RCO/35B); 8 era o da t2813 e NAO reproduzia o modelo
    int64_t n_used = 8;
    double  tol    = 5e-2;
    int     n_threads = 0;  // 0 = min(8, hardware_concurrency)
};

// pesos quantizados de um (tipo, modo); gerado e quantizado UMA vez por combinacao
struct weights {
    ggml_type            type  = GGML_TYPE_COUNT;
    std::vector<uint8_t> qb;
    size_t               bytes = 0;
};

// gera e quantiza as linhas [row_begin, row_end) em paralelo. Cada faixa e' independente: o RNG e'
// por linha e o `ggml_quantize_chunk` grava em `dst + row_begin*row_size`.
// ATENCAO (t2820): `start` do ggml_quantize_chunk e' offset em ELEMENTOS do array de origem COMPLETO
// (`src + start`), nao do pedaco da thread — por isso o buffer de floats e' unico e compartilhado, e
// cada thread escreve so' na faixa dela (fatias disjuntas, sem corrida).
static bool prepare_weights(ggml_type type, int64_t k, int64_t nrows, uint64_t seed, int n_threads,
                            weights & w, std::string & why) {
    ggml_quantize_init(type);   // idempotente; feito FORA das threads (tabelas dos i-quant)

    const size_t row_size = ggml_row_size(type, k);
    w.type  = type;
    w.bytes = row_size*(size_t) nrows;
    w.qb.assign(w.bytes, 0);

    const bool need_imatrix = ggml_quantize_requires_imatrix(type);
    // IQ2_XS/IQ2_XXS exigem importance matrix; aqui basta 1.0 — o teste e' de PARIDADE entre
    // caminhos, nao de qualidade de quantizacao.
    std::vector<float> imat;
    if (need_imatrix) {
        imat.assign((size_t) k, 1.0f);
    }

    std::vector<float> wf((size_t) (k*nrows));

    const int nt = std::max(1, n_threads);
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    std::vector<size_t> got((size_t) nt, 0);
    const int64_t per = (nrows + nt - 1)/nt;
    for (int t = 0; t < nt; ++t) {
        const int64_t r0 = std::min(nrows, per*t);
        const int64_t r1 = std::min(nrows, r0 + per);
        th.emplace_back([&, t, r0, r1]() {
            if (r0 >= r1) {
                return;
            }
            for (int64_t r = r0; r < r1; ++r) {
                row_rng rng(splitmix64(seed ^ (uint64_t) r));
                float * dst = wf.data() + (size_t) (r*k);
                for (int64_t c = 0; c < k; ++c) {
                    dst[c] = rng.next();
                }
            }
            got[t] = ggml_quantize_chunk(type, wf.data(), w.qb.data(), r0*k, r1 - r0, k,
                                        imat.empty() ? nullptr : imat.data());
        });
    }
    for (auto & x : th) {
        x.join();
    }
    size_t total = 0;
    for (size_t g : got) {
        total += g;
    }
    if (total != w.bytes) {
        char buf[128];
        snprintf(buf, sizeof(buf), "quantize_chunk(%zu!=%zu)", total, w.bytes);
        why = buf;
        return false;
    }
    return true;
}

// monta o grafo no contexto e devolve `out` (dono: ctx).
//   dense=false -> MUL_MAT_ID (MoE): as [k, n, n_exp], b [k, 1, nt], ids [n_used, nt]
//   dense=true  -> MUL_MAT       (denso): as [k, n],       b [k, nt]
static ggml_tensor * build_case(ggml_context * ctx, ggml_type type_a, int64_t nt, const case_cfg & c,
                                bool dense) {
    if (dense) {
        ggml_tensor * as = ggml_new_tensor_2d(ctx, type_a, c.k, c.n);
        ggml_set_name(as, "as");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, nt);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, as, b);
        ggml_set_name(out, "out");
        return out;
    }
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, type_a,        c.k, c.n, c.n_exp);
    ggml_set_name(as, "as");
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1,   nt);
    ggml_set_name(b, "b");
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, nt);
    ggml_set_name(ids, "ids");
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_set_name(out, "out");
    return out;
}

struct host_data {
    std::vector<float>   hv;      // ativacoes k*nt
    std::vector<int32_t> ids;     // n_used*nt
};

// ativacoes e ids do caso: deterministicos e independentes do n_tokens vizinho (mesma semente)
static void make_host_data(int64_t k, int64_t n_used, int64_t n_exp, int64_t nt, uint64_t seed,
                           host_data & hd) {
    hd.hv.assign((size_t) (k*nt), 0.0f);
    for (int64_t t = 0; t < nt; ++t) {
        row_rng rng(splitmix64(seed ^ (0xB0B0ull + (uint64_t) t)));
        float * dst = hd.hv.data() + (size_t) (t*k);
        for (int64_t c = 0; c < k; ++c) {
            dst[c] = rng.next();
        }
    }
    hd.ids.assign((size_t) (n_used*nt), 0);
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            // ids[token][slot]: permutacao deterministica dos experts (sem repeticao na linha)
            hd.ids[(size_t) (t*n_used + s)] = (int32_t) ((s + 2*t) % n_exp);
        }
    }
}

static bool run_side(ggml_backend_t backend, ggml_type type_a, int64_t nt, const case_cfg & c,
                     const weights & w, const host_data & hd, bool dense, std::vector<float> & out,
                     const char ** err) {
    ggml_init_params ip = { /*mem_size*/ 64u*1024u*1024u, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { *err = "ggml_init"; return false; }

    ggml_tensor * o = build_case(ctx, type_a, nt, c, dense);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { *err = "alloc_ctx_tensors"; ggml_free(ctx); return false; }

    ggml_tensor * as_t  = ggml_get_tensor(ctx, "as");
    ggml_tensor * b_t   = ggml_get_tensor(ctx, "b");

    ggml_backend_tensor_set(as_t,  w.qb.data(),  0, w.bytes);
    ggml_backend_tensor_set(b_t,   hd.hv.data(), 0, hd.hv.size()*sizeof(float));
    if (!dense) {
        ggml_tensor * ids_t = ggml_get_tensor(ctx, "ids");
        ggml_backend_tensor_set(ids_t, hd.ids.data(), 0, hd.ids.size()*sizeof(int32_t));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) { *err = "graph_compute"; ggml_backend_buffer_free(buf); ggml_free(ctx); return false; }

    out.assign((size_t) ggml_nelements(o), 0.0f);
    ggml_backend_tensor_get(o, out.data(), 0, out.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static void split_csv(const std::string & csv, std::vector<std::string> & out) {
    size_t p = 0;
    while (p < csv.size()) {
        size_t q = csv.find(',', p);
        if (q == std::string::npos) { q = csv.size(); }
        const std::string t = csv.substr(p, q - p);
        if (!t.empty()) { out.push_back(t); }
        p = q + 1;
    }
}

struct preset {
    const char * types;
    const char * ntokens;
    const char * modes;
    int64_t      n_exp;
};

static preset preset_of(const std::string & name) {
    if (name == "smoke") { return { "iq3_xxs,iq2_s", "1,3", "id,dense", 8 }; }
    if (name == "full")  { return { "iq2_s,iq2_xs,iq2_xxs,iq3_xxs,iq3_s,iq4_xs,q4_k,q5_k,q6_k,iq1_m",
                                    "1,2,3,4", "id,dense", 256 }; }
    return { "iq3_xxs,iq2_s,iq2_xs,iq2_xxs,iq4_xs", "1,3", "id,dense", 256 };   // casco (default)
}

int main(int argc, char ** argv) {
    std::string dev_name;                 // substring do nome do device; vazio = 1o GPU
    std::string preset_name = "casco";
    std::string types_csv, nt_csv, mode_csv;
    bool        types_set = false, nt_set = false, modes_set = false, nexp_set = false;
    std::string dump;
    case_cfg    c;
    bool        quiet = false;
    bool        allow_cpu = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--dev")     { dev_name = next(); }
        else if (a == "--preset")  { preset_name = next(); }
        else if (a == "--types")   { types_csv = next(); types_set = true; }
        else if (a == "--ntokens") { nt_csv = next(); nt_set = true; }
        else if (a == "--modes")   { mode_csv = next(); modes_set = true; }
        else if (a == "--k")       { c.k = atoll(next()); }
        else if (a == "--n")       { c.n = atoll(next()); }
        else if (a == "--n-exp")   { c.n_exp = atoll(next()); nexp_set = true; }
        else if (a == "--n-used")  { c.n_used = atoll(next()); }
        else if (a == "--tol")     { c.tol = atof(next()); }
        else if (a == "--threads") { c.n_threads = atoi(next()); }
        else if (a == "--dump")    { dump = next(); }
        else if (a == "--quiet")   { quiet = true; }
        else if (a == "--allow-cpu") { allow_cpu = true; }
        else { fprintf(stderr, "argumento desconhecido: %s\n", a.c_str()); return 2; }
    }

    // dev: --dev > env MMVQ_MOE_MULTI_DEV > 1o GPU (o ctest nao passa argumento, mas passa ambiente)
    if (dev_name.empty()) {
        const char * e = getenv("MMVQ_MOE_MULTI_DEV");
        if (e != nullptr) { dev_name = e; }
    }
    if (c.n_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        c.n_threads = (int) std::max(1u, std::min(8u, hw ? hw : 1u));
    }

    const preset ps = preset_of(preset_name);
    if (!types_set) { types_csv = ps.types; }
    if (!nt_set)    { nt_csv    = ps.ntokens; }
    if (!modes_set) { mode_csv  = ps.modes; }
    if (!nexp_set)  { c.n_exp   = ps.n_exp; }

    std::vector<ggml_type> types;
    {
        std::vector<std::string> names;
        split_csv(types_csv, names);
        for (const auto & t : names) {
            const ggml_type ty = type_by_name(t.c_str());
            if (ty == GGML_TYPE_COUNT) { fprintf(stderr, "tipo desconhecido: %s\n", t.c_str()); return 2; }
            types.push_back(ty);
        }
    }
    std::vector<int64_t> nts;
    {
        std::vector<std::string> toks;
        split_csv(nt_csv, toks);
        for (const auto & t : toks) { nts.push_back(atoll(t.c_str())); }
    }
    std::vector<bool> modes;
    {
        std::vector<std::string> toks;
        split_csv(mode_csv, toks);
        for (const auto & t : toks) { modes.push_back(t == "dense"); }
    }

    ggml_backend_load_all();

    // ---- device alvo --------------------------------------------------------
    ggml_backend_dev_t dev = nullptr;
    if (dev_name.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { dev = d; break; }
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (strstr(ggml_backend_dev_name(d), dev_name.c_str()) != nullptr) { dev = d; break; }
        }
    }
    if (!dev) {
        // Sem GPU: SKIP explicito (rc 77 + SKIP_RETURN_CODE no ctest). Nao e' verde falso nem falha:
        // a maquina de build (o host de build) não tem placa e o gate de casco roda la'.
        printf("TEST_VERDICT SKIP motivo=sem-device-gpu dev=%s preset=%s\n",
               dev_name.empty() ? "<1o GPU>" : dev_name.c_str(), preset_name.c_str());
        return 77;
    }
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU && !allow_cpu) {
        printf("TEST_VERDICT SKIP motivo=device-nao-e-gpu dev=%s preset=%s\n",
               ggml_backend_dev_name(dev), preset_name.c_str());
        return 77;
    }
    ggml_backend_t be_gpu = ggml_backend_dev_init(dev, nullptr);
    if (!be_gpu) { fprintf(stderr, "backend_init falhou\n"); return 3; }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) { fprintf(stderr, "sem device CPU\n"); return 3; }
    ggml_backend_t be_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!be_cpu) { fprintf(stderr, "backend_init CPU falhou\n"); return 3; }

    printf("DEV gpu=%s (%s) cpu=%s k=%" PRId64 " n=%" PRId64 " n_exp=%" PRId64 " n_used=%" PRId64
           " tol=%g threads=%d preset=%s\n",
           ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), ggml_backend_dev_name(cpu_dev),
           c.k, c.n, c.n_exp, c.n_used, c.tol, c.n_threads, preset_name.c_str());
    if (!dump.empty()) {
        printf("DUMP %s\n", dump.c_str());
    }
    fflush(stdout);

    int n_fail = 0;
    int n_pass = 0;
    int n_skip = 0;

    for (ggml_type type : types) {
        for (bool dense : modes) {
            // ---- pesos: gerados + quantizados UMA vez por (tipo, modo) ---------
            const int64_t nrows = dense ? c.n : c.n*c.n_exp;
            weights w;
            std::string why;
            const uint64_t wseed = seed_of("mmvq-moe-multi-parity/t2820", (int) type, dense);
            if (!prepare_weights(type, c.k, nrows, wseed, c.n_threads, w, why)) {
                printf("CASE mode=%s type=%-8s nt=- rel_l2=nan verdict=SKIP motivo=%s\n",
                       dense ? "dense" : "id", ggml_type_name(type), why.c_str());
                ++n_skip;
                continue;
            }

            for (int64_t nt : nts) {
                host_data hd;
                make_host_data(c.k, c.n_used, c.n_exp, nt, seed_of("hv/t2820", (int) type, dense), hd);

                std::vector<float> out_gpu, out_cpu;
                const char * err = "";
                if (!run_side(be_gpu, type, nt, c, w, hd, dense, out_gpu, &err)) {
                    printf("CASE mode=%s type=%-8s nt=%" PRId64 " rel_l2=nan verdict=ERROR motivo=gpu:%s\n",
                           dense ? "dense" : "id", ggml_type_name(type), nt, err);
                    ++n_fail;
                    continue;
                }
                if (!run_side(be_cpu, type, nt, c, w, hd, dense, out_cpu, &err)) {
                    printf("CASE mode=%s type=%-8s nt=%" PRId64 " rel_l2=nan verdict=ERROR motivo=cpu:%s\n",
                           dense ? "dense" : "id", ggml_type_name(type), nt, err);
                    ++n_fail;
                    continue;
                }

                double num = 0.0, den = 0.0, amax = 0.0, dmax = 0.0;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    const double d = (double) out_gpu[i] - (double) out_cpu[i];
                    num += d*d;
                    den += (double) out_cpu[i]*(double) out_cpu[i];
                    amax = fmax(amax, fabs((double) out_cpu[i]));
                    dmax = fmax(dmax, fabs(d));
                }
                const double rel_l2 = (den > 0.0) ? sqrt(num/den) : sqrt(num);
                const bool ok = rel_l2 <= c.tol;
                ok ? ++n_pass : ++n_fail;

                printf("CASE mode=%s type=%-8s nt=%" PRId64 " rel_l2=%.6e rel_max=%.6e cpu_amax=%.6e ne=%zu verdict=%s\n",
                       dense ? "dense" : "id", ggml_type_name(type), nt, rel_l2, dmax, amax, out_cpu.size(),
                       ok ? "PASS" : "FAIL");
                fflush(stdout);

                if (!dump.empty()) {
                    char nm[512];
                    snprintf(nm, sizeof(nm), "%s/%s.%s.nt%d.gpu.bin", dump.c_str(),
                             dense ? "dense" : "id", ggml_type_name(type), (int) nt);
                    write_raw(nm, out_gpu.data(), out_gpu.size()*sizeof(float));
                    snprintf(nm, sizeof(nm), "%s/%s.%s.nt%d.cpu.bin", dump.c_str(),
                             dense ? "dense" : "id", ggml_type_name(type), (int) nt);
                    write_raw(nm, out_cpu.data(), out_cpu.size()*sizeof(float));
                }
            }
        }
    }

    ggml_backend_free(be_gpu);
    ggml_backend_free(be_cpu);

    if (!quiet) {
        printf("RESUMO tipos=%zu nt=%zu modos=%zu n_exp=%" PRId64 " threads=%d\n",
               types.size(), nts.size(), modes.size(), c.n_exp, c.n_threads);
    }
    printf("TEST_VERDICT %s n_pass=%d n_fail=%d n_skip=%d tol=%g dev=%s preset=%s\n",
           n_fail == 0 ? "PASS" : "FAIL", n_pass, n_fail, n_skip, c.tol,
           ggml_backend_dev_name(dev), preset_name.c_str());
    return n_fail == 0 ? 0 : 1;
}
