// Isolate GDN/MoE from server/MTP: compare fixed known tokens, verify, then reject.
// Run with the 35B IQ3_S model and CPU-only G2 libraries. Set PROBE_TAPS=1 for
// per-layer relative errors and expert set overlap, PROBE_UNCUT=1 for unspecialized
// prompt chunking, or PROBE_F16_KV=1 for the FA-on unquantized KV control.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <cstdlib>
#include <string>
#include <vector>

static void require(bool ok, const char * what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); exit(2); }
}

using scores = std::vector<float>;

static void dump_rows(const char * shape, const std::vector<scores> & rows) {
    const auto * dir = std::getenv("PROBE_LOGITS_DIR");
    if (!dir) {
        return;
    }
    const auto path = std::string(dir) + "/" + shape + ".f32";
    auto * f = std::fopen(path.c_str(), "wb");
    require(f != nullptr, "open logits output");
    for (const auto & row : rows) {
        require(std::fwrite(row.data(), sizeof(float), row.size(), f) == row.size(), "write logits");
    }
    require(std::fclose(f) == 0, "close logits output");
    printf("shape=%s rows=%zu vocab=%zu\n", shape, rows.size(), rows.front().size());
}

struct taps {
    int kind = -1, row = -1;
    std::map<std::string, std::vector<float>> floats[3];
    std::map<std::string, std::set<int32_t>> experts[3];
};

static bool tap_eval(ggml_tensor * t, bool ask, void * opaque) {
    auto & s = *static_cast<taps *>(opaque);
    if (s.row < 0 || s.row >= t->ne[1] || t->ne[2] != 1 || t->ne[3] != 1) return false;
    const auto named = [&](const char * prefix) { return std::strncmp(t->name, prefix, std::strlen(prefix)) == 0; };
    const bool topk = t->type == GGML_TYPE_I32 && named("ffn_moe_topk-");
    const bool floats = t->type == GGML_TYPE_F32 && (named("attn_residual-") || named("ffn_moe_logits-") || named("l_out-"));
    if (!topk && !floats) return false;
    if (!ask) {
        if (topk) {
            std::vector<int32_t> v(t->ne[0]);
            ggml_backend_tensor_get(t, v.data(), s.row*t->nb[1], v.size()*sizeof(v[0]));
            s.experts[s.kind][t->name] = std::set<int32_t>(v.begin(), v.end());
        } else {
            auto & v = s.floats[s.kind][t->name];
            v.resize(t->ne[0]);
            ggml_backend_tensor_get(t, v.data(), s.row*t->nb[1], v.size()*sizeof(v[0]));
        }
    }
    return true;
}
static void compare(const char * label, const scores & a, const scores & b) {
    double d2 = 0, a2 = 0;
    float max_d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = a[i]-b[i];
        d2 += double(d)*d;
        a2 += double(a[i])*a[i];
        max_d = std::max(max_d, std::abs(d));
    }
    auto ia = std::max_element(a.begin(), a.end()) - a.begin();
    auto ib = std::max_element(b.begin(), b.end()) - b.begin();
    printf("%s top=%td/%td logit delta max=%.8g nmse=%.8g margins=%.8g/%.8g\n",
        label, ia, ib, max_d, d2/a2, a[ia]-a[ib], b[ib]-b[ia]);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    require(argc >= 2, "model path");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], mp);
    require(model, "load model");
    const auto * vocab = llama_model_get_vocab(model);
    const auto nv = llama_vocab_n_tokens(vocab);
    const int stations = argc > 2 ? std::atoi(argv[2]) : 28;
    std::string text;
    for (int i = 0; i < stations; ++i) {
        if (i) text += ' ';
        text += "The reading for station " + std::to_string(i) + " equals " + std::to_string(i*37%101) + " units.";
    }
    std::vector<llama_token> prompt(2048);
    auto p = llama_tokenize(vocab, text.data(), text.size(), prompt.data(), prompt.size(), true, true);
    require(p > 0, "tokenize");
    prompt.resize(p);
    auto cp = llama_context_default_params();
    cp.n_ctx = 6144; cp.n_seq_max = 3; cp.n_batch = 256; cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = std::getenv("PROBE_F16_KV") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = false;
    taps probes;
    if (std::getenv("PROBE_TAPS")) {
        cp.cb_eval = tap_eval;
        cp.cb_eval_user_data = &probes;
    }
    const llama_seq_id seq = 2;
    auto batch = llama_batch_init(512, 0, 1);
    auto run = [&](llama_context * ctx, const std::vector<llama_token> & ids, llama_pos pos, bool all) {
        batch.n_tokens = ids.size();
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = ids[i]; batch.pos[i] = pos+i; batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq; batch.logits[i] = all || i == batch.n_tokens-1;
        }
        require(llama_decode(ctx, batch) == 0, "decode");
        std::vector<scores> out;
        for (int i = all ? 0 : batch.n_tokens-1; i < batch.n_tokens; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            require(l, "logits"); out.emplace_back(l, l+nv);
        }
        return out;
    };
    const auto go = [&](int depth, int kind) {
        cp.n_rs_seq = depth;
        probes.kind = kind;
        auto * ctx = llama_init_from_model(model, cp);
        require(ctx, "context");
        require(llama_n_rs_seq(ctx) == uint32_t(depth), "requested recurrent depth");
        // Reproduce the server's checkpoints at n_tokens=219 and 347. In particular,
        // the final 4 prompt tokens are pending when n_rs_seq=3 and the verify begins.
        std::vector<scores> out;
        std::vector<int> cuts = (p == 351 && !std::getenv("PROBE_UNCUT"))
            ? std::vector<int>{219, 347, 351}
            : std::vector<int>{std::min<int>(p, cp.n_batch), p};
        int beg = 0;
        for (const int end : cuts) {
            if (end == beg) continue;
            out = run(ctx, {prompt.begin()+beg, prompt.begin()+end}, beg, false);
            beg = end;
        }
        auto greedy = [](const scores & a) { return (llama_token) (std::max_element(a.begin(), a.end())-a.begin()); };
        printf("kind=%d n_rs_seq=%u prompt=%d next=%d\n", kind, llama_n_rs_seq(ctx), p, greedy(out.back()));
        if (kind == 0) {
            for (int i = 0; i < 4; ++i) {
                probes.row = i == 2 ? 0 : -1;
                out.push_back(run(ctx, {greedy(out.back())}, p+i, true)[0]);
            }
            probes.row = -1;
        } else {
            const auto a = greedy(out[0]);
            probes.row = 2;
            const auto v = run(ctx, {a, 5122, 364, 17}, p, true);
            probes.row = -1;
            out.insert(out.end(), v.begin(), v.begin()+3);
            if (kind == 2) {
                auto mem = llama_get_memory(ctx);
                require(llama_memory_seq_rm(mem, seq, p+2, -1), "reject two draft tokens");
                require(llama_memory_seq_pos_max(mem, seq) == p+1, "max position after reject");
                out.push_back(run(ctx, {364}, p+2, true)[0]);
                out.push_back(run(ctx, {7803}, p+3, true)[0]);
            }
        }
        llama_free(ctx);
        return out;
    };
    auto plain = go(0, 0);
    auto grouped = go(0, 1);
    auto replay = go(3, 2);
    if (std::getenv("PROBE_LOGITS_DIR")) {
        require(p == 351 && !std::getenv("PROBE_UNCUT") && !std::getenv("PROBE_F16_KV"), "F-512 gate fixture");
        dump_rows("singleton", plain);
        dump_rows("verify-no-rollback", grouped);
        dump_rows("verify-rollback", {replay.begin(), replay.begin()+4});
        dump_rows("after-reject", {replay.begin()+4, replay.end()});
    }
    for (int i = 0; i < 4; ++i) {
        compare(("grouped-nors-vs-plain i="+std::to_string(i)).c_str(), grouped[i], plain[i]);
        compare(("replay-vs-grouped-nors i="+std::to_string(i)).c_str(), replay[i], grouped[i]);
    }
    compare("replay after reject", replay[4], plain[3]);
    if (std::max_element(plain[3].begin(), plain[3].end()) - plain[3].begin() == 7803) {
        compare("replay after another token", replay[5], plain[4]);
    }
    for (int layer = 0; layer < 40; ++layer) {
        const std::string suffix = '-' + std::to_string(layer);
        const auto key = "ffn_moe_topk" + suffix;
        for (int kind = 1; kind <= 2; ++kind) {
            if (probes.experts[0].count(key) && probes.experts[kind].count(key)) {
                const auto & a = probes.experts[0][key];
                const auto & b = probes.experts[kind][key];
                int common = 0;
                for (int id : a) common += b.count(id);
                printf("tap kind=%d layer=%d experts=%d/%zu", kind, layer, common, a.size());
                for (const char * label : {"attn_residual", "ffn_moe_logits", "l_out"}) {
                    auto name = label + suffix;
                    if (!probes.floats[0].count(name) || !probes.floats[kind].count(name)) continue;
                    const auto & x = probes.floats[0][name];
                    const auto & y = probes.floats[kind][name];
                    double e = 0, norm = 0;
                    for (size_t j = 0; j < x.size(); ++j) {
                        const double d = double(x[j])-y[j];
                        e += d*d;
                        norm += double(x[j])*x[j];
                    }
                    printf(" %s:nrmse=%.8g", label, std::sqrt(e/norm));
                }
                puts("");
            }
        }
    }
    llama_batch_free(batch);
    llama_model_free(model);
    llama_backend_free();
}
