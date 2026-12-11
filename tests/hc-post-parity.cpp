// t2794 — teste dirigido de paridade do DSV4_HC_POST do qwen4exp (o "test-backend-ops dirigido" do
// item 1 do brief). Monta o MESMO grafo que o `build_hc_combine` monta, com o gate no layout REAL do
// modelo (VIEW [hc, nt] de um gate cru row-padded com nb[1] = (n_lo + hc)*4) e despeja os tensores:
//
//   inject = VIEW_2D(base[260, nt], ne=[hc, nt], nb1=base->nb[1], off=n_lo*4)   <- layout do qwen4exp
//   sig    = SIGMOID(inject)
//   w      = SCALE(sig, 2.0)
//   out    = DSV4_HC_POST(x, residual, w, NULL)
//
// O backend CUDA funde SIGMOID+SCALE dentro do op quando GGML_CUDA_GLUE_HC_POST=1 (kill switch lido
// uma vez por processo: por isso o A/B e' por execucao, nao por flag de linha de comando).
//
//   hc-post-parity --dev cuda --nt 1 --out /tmp/p_nofuse          # GGML_CUDA_GLUE_HC_POST ausente/0
//   GGML_CUDA_GLUE_HC_POST=1 hc-post-parity --dev cuda --nt 1 --out /tmp/p_fuse
//   hc-post-parity --dev cpu  --nt 1 --out /tmp/p_cpu             # referencia (ops na CPU)
//
// Grava `<out>.out.bin`, `<out>.w.bin`, `<out>.inject.bin` (float32 cru, ordem de memoria do tensor)
// e imprime um resumo + o erro contra uma referencia host em double.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static float rnd(void) {
    g_rng = g_rng*6364136223846793005ull + 1442695040888963407ull;
    const uint32_t u = (uint32_t) (g_rng >> 33);
    return ((float) u / (float) 0x7FFFFFFFu)*2.0f - 1.0f;
}

static bool write_raw(const char * path, const void * data, size_t nbytes) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "sem arquivo %s\n", path);
        return false;
    }
    const bool ok = fwrite(data, 1, nbytes, f) == nbytes;
    fclose(f);
    return ok;
}

static void stats(const char * tag, const std::vector<float> & v) {
    double sum = 0.0, amax = 0.0;
    size_t nz = 0;
    for (float x : v) {
        sum += x;
        amax = fmax(amax, fabs((double) x));
        nz += x != 0.0f;
    }
    printf("%s n=%zu sum=%.9e amax=%.9e nz=%zu v0=%.9e v1=%.9e\n",
           tag, v.size(), sum, amax, nz, v.empty() ? 0.0 : (double) v[0], v.size() < 2 ? 0.0 : (double) v[1]);
}

int main(int argc, char ** argv) {
    const char * out = "/tmp/hc_post";
    const char * dev_name = "cuda";
    int64_t nt     = 1;
    int64_t n_embd = 256;   // pequeno: o teste e' de paridade, nao de desempenho
    int64_t hc     = 4;
    int64_t n_lo   = 256;   // hc_down rows; o gate fica depois delas na MESMA linha do matvec

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--out")    { out = next(); }
        else if (a == "--dev")    { dev_name = next(); }
        else if (a == "--nt")     { nt = atoll(next()); }
        else if (a == "--n-embd") { n_embd = atoll(next()); }
        else if (a == "--hc")     { hc = atoll(next()); }
        else if (a == "--n-lo")   { n_lo = atoll(next()); }
        else { fprintf(stderr, "argumento desconhecido: %s\n", a.c_str()); return 2; }
    }

    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    if (strcmp(dev_name, "cpu") == 0) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (dev == nullptr) {
            fprintf(stderr, "sem device GPU\n");
            return 3;
        }
    }
    if (dev == nullptr) {
        fprintf(stderr, "sem device %s\n", dev_name);
        return 3;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        fprintf(stderr, "backend_init falhou\n");
        return 3;
    }
    printf("dev=%s (%s) nt=%" PRId64 " n_embd=%" PRId64 " hc=%" PRId64 " n_lo=%" PRId64 "\n",
           ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), nt, n_embd, hc, n_lo);

    ggml_init_params ip = { /*mem_size*/ 32u*1024u*1024u, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        fprintf(stderr, "ggml_init falhou\n");
        return 3;
    }

    // o gate cru: uma linha de (n_lo + hc) floats por token, como a saida do matvec hc_down_inject
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_lo + hc, nt);
    ggml_set_name(base, "gate_raw");
    ggml_tensor * inject = ggml_view_2d(ctx, base, hc, nt, base->nb[1], n_lo*sizeof(float));
    ggml_set_name(inject, "inject");
    ggml_tensor * x        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_set_name(x, "block_out");
    ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
    ggml_set_name(residual, "residual");

    ggml_tensor * sig = ggml_sigmoid(ctx, inject);
    ggml_set_name(sig, "gate_sig");
    ggml_tensor * w = ggml_scale(ctx, sig, 2.0f);
    ggml_set_name(w, "gate_w");
    ggml_tensor * post = ggml_dsv4_hc_post(ctx, x, residual, w, nullptr);
    ggml_set_name(post, "hc_post");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, post);   // marca COMPUTE em todos os nos visitados

    // ---- dados de entrada (deterministicos e identicos em todas as execucoes) ---------------
    std::vector<float> h_base((size_t) (n_lo + hc)*nt);
    for (auto & v : h_base) {
        v = rnd()*3.0f;
    }
    std::vector<float> h_x((size_t) n_embd*nt);
    for (auto & v : h_x) {
        v = rnd();
    }
    std::vector<float> h_res((size_t) n_embd*hc*nt);
    for (auto & v : h_res) {
        v = rnd();
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "alloc_ctx_tensors falhou\n");
        return 3;
    }
    ggml_backend_tensor_set(base,     h_base.data(), 0, h_base.size()*sizeof(float));
    ggml_backend_tensor_set(x,        h_x.data(),    0, h_x.size()*sizeof(float));
    ggml_backend_tensor_set(residual, h_res.data(),  0, h_res.size()*sizeof(float));

    const int rc = ggml_backend_graph_compute(backend, gf);
    if (rc != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph_compute rc=%d\n", rc);
        return 4;
    }

    std::vector<float> h_out((size_t) ggml_nelements(post));
    std::vector<float> h_w((size_t) ggml_nelements(w));
    std::vector<float> h_inj((size_t) ggml_nelements(inject));
    ggml_backend_tensor_get(post,    h_out.data(), 0, h_out.size()*sizeof(float));
    ggml_backend_tensor_get(w,       h_w.data(),   0, h_w.size()*sizeof(float));
    ggml_backend_tensor_get(inject,  h_inj.data(), 0, h_inj.size()*sizeof(float));

    // ---- referencia host em double (a formula do op, com o gate 2*sigmoid) ------------------
    double amax_err = 0.0;
    for (int64_t it = 0; it < nt; ++it) {
        for (int64_t idst = 0; idst < hc; ++idst) {
            const double gate = (double) h_base[(size_t) (n_lo + idst + it*(n_lo + hc))];
            const double p = 2.0/(1.0 + exp(-gate));
            for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                const double xv = (double) h_x[(size_t) (i0 + it*n_embd)];
                const double rv = (double) h_res[(size_t) (i0 + idst*n_embd + it*n_embd*hc)];
                const double ref = xv*p + rv;
                const double got = (double) h_out[(size_t) (i0 + idst*n_embd + it*n_embd*hc)];
                amax_err = fmax(amax_err, fabs(ref - got));
            }
        }
    }
    printf("ref_host amax_err=%.9e\n", amax_err);
    stats("inject", h_inj);
    stats("gate_w", h_w);
    stats("out",    h_out);

    const std::string o = out;
    bool ok = write_raw((o + ".out.bin").c_str(),    h_out.data(), h_out.size()*sizeof(float)) &&
              write_raw((o + ".w.bin").c_str(),      h_w.data(),   h_w.size()*sizeof(float)) &&
              write_raw((o + ".inject.bin").c_str(), h_inj.data(), h_inj.size()*sizeof(float)) &&
              write_raw((o + ".in.bin").c_str(),     h_base.data(), h_base.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    if (ok) {
        printf("PARITY_DUMP_OK %s\n", out);
    } else {
        printf("PARITY_DUMP_FAIL\n");
    }
    return ok ? 0 : 5;
}
