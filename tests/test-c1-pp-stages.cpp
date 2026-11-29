#include "llama-pp-stages.h"
#include "llama-context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using runner = llama_pp_stages;
constexpr int n = 8;

void check(bool b, const char * msg) { if (!b) throw std::runtime_error(msg); }
void equal(const runner::logits & a, const runner::logits & b) {
    check(a.size() == b.size(), "logits shape");
    check(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }), "nonfinite reference");
    check(std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0, "bitwise logits differ");
    check(std::max_element(a.begin(),a.end())-a.begin() == std::max_element(b.begin(),b.end())-b.begin(), "greedy token differs");
}

auto normal(llama_model & model, llama_context_params cp) {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(&model, cp), llama_free);
    check(bool(ctx), "normal init");
    return ctx;
}

runner::ubatch ids(int start, int count, int vocab, int salt = 0) {
    runner::ubatch out;
    for (int p = start; p < start+count; ++p) out.push_back(3+(p*(7*p+19)+salt)%(vocab-3));
    return out;
}

runner::logits decode(llama_context & ctx, runner::ubatch ids, llama_pos start, int vocab) {
    std::vector<llama_pos> pos(ids.size());
    std::vector<int8_t> selected(ids.size(), 1);
    for (unsigned i = 0; i < ids.size(); ++i) pos[i] = start+i;
    llama_batch b{int(ids.size()), ids.data(), nullptr, pos.data(), nullptr, nullptr, selected.data()};
    check(llama_decode(&ctx, b) == 0, "normal decode");
    llama_synchronize(&ctx);
    const float * p = llama_get_logits(&ctx);
    check(p != nullptr, "normal logits");
    return {p, p + ids.size()*vocab};
}

std::vector<uint8_t> state(llama_context & ctx) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size(&ctx, 0));
    check(!bytes.empty() && llama_state_seq_get_data(&ctx, bytes.data(), bytes.size(), 0) == bytes.size(), "capture normal state");
    return bytes;
}

template<class F> void rejects(F fn, const char * msg) {
    try { fn(); } catch (const std::exception &) { return; }
    throw std::runtime_error(msg);
}

void test(llama_model & model, unsigned cut, llama_flash_attn_type fa, unsigned depth, const char * file) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = n;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.offload_kqv = false;
    cp.flash_attn_type = fa;
    auto ref = normal(model, cp), tg = normal(model, cp);
    runner test(model, cp, cut, depth, true), other(model, cp, cut, depth, true);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(&model));
    std::vector<runner::ubatch> batches{ids(0,n,vocab), ids(n,n,vocab), ids(2*n,n,vocab)};
    std::atomic<bool> cancel{false};
    runner::result out;
    check(test.prefill(batches, cancel, out), "PP returned cancelled");
    check(out.size() == batches.size() && test.position() == 3*n, "PP shape/position");
    for (unsigned i = 0; i < out.size(); ++i) equal(decode(*ref, batches[i], i*n, vocab), out[i]);
    auto ref_bytes = state(*ref);
    test.to_normal(*tg); // no decode of the prompt in tg
    check(state(*tg) == ref_bytes, "stage -> normal state bytes differ");
    test.save();
    std::printf("PASS cut=%u fa=%d depth=%u PP=%d logits; stage->normal canonical state=%zu bytes\n", cut, int(fa), depth, 3*n*vocab, ref_bytes.size());

    std::vector<llama_token> tokens;
    for (const auto & u : batches) tokens.insert(tokens.end(), u.begin(), u.end());
    check(llama_state_seq_save_file(tg.get(), file, 0, tokens.data(), tokens.size()) > 0, "v4 file save");
    auto restored = normal(model, cp);
    std::vector<llama_token> tokens_out(tokens.size());
    size_t count = 0;
    check(llama_state_seq_load_file(restored.get(), file, 0, tokens_out.data(), tokens_out.size(), &count) > 0 &&
          count == tokens.size() && tokens_out == tokens && state(*restored) == ref_bytes, "v4 file restore");
    std::filesystem::remove(file);
    other.from_normal(*restored);
    check(other.position() == 3*n, "normal -> stage position");
    auto branch = normal(model, cp);
    other.to_normal(*branch);
    check(state(*branch) == ref_bytes, "normal -> stage -> normal state differs");

    // Compare first plus three subsequent TG steps, feeding the shared greedy token from the previous step.
    llama_token next = ids(3*n,1,vocab).front();
    for (int i = 0; i < 4; ++i) {
        auto expected = decode(*ref, {next}, 3*n+i, vocab);
        equal(expected, decode(*tg, {next}, 3*n+i, vocab));
        equal(expected, decode(*restored, {next}, 3*n+i, vocab));
        next = std::max_element(expected.begin(), expected.end()) - expected.begin();
    }
    std::printf("PASS native v4 file round-trip, TG without replay: %d logits + 4 greedy steps\n", 4*vocab);

    auto bad = cp;
    bad.type_k = GGML_TYPE_F32; // default is F16
    auto incompatible = normal(model, bad);
    auto cold = state(*incompatible);
    rejects([&] { test.to_normal(*incompatible); }, "different K type accepted");
    rejects([&] { test.from_normal(*incompatible); }, "different K type accepted for import");
    check(state(*incompatible) == cold && test.position() == 3*n, "incompatible handoff mutated state");
    bad = cp;
    bad.n_ctx = 512;
    auto wrong_ctx = normal(model, bad);
    auto wrong_before = state(*wrong_ctx);
    rejects([&] { test.to_normal(*wrong_ctx); }, "different context capacity accepted");
    rejects([&] { test.from_normal(*wrong_ctx); }, "different context capacity accepted for import");
    check(state(*wrong_ctx) == wrong_before && test.position() == 3*n, "ctx mismatch mutated state");
    llama_set_embeddings_nextn(tg.get(), true, false);
    rejects([&] { test.to_normal(*tg); }, "MTP context accepted");
    rejects([&] { runner denied(model, cp, cut, depth, false); }, "missing --no-mtp accepted");
    llama_set_embeddings_nextn(tg.get(), false, false);

    auto more = std::vector<runner::ubatch>{ids(3*n,n,vocab,11),ids(4*n,n,vocab,13)};
    auto before = out;
    for (unsigned at : {0u, 1u}) {
        check(!test.prefill(more, cancel, out, [&](unsigned i) {
            if (i != at) return;
            rejects([&] { test.to_normal(*tg); }, "published partial state");
            cancel = true;
        }), "lost cancellation");
        check(out == before && test.position() == 3*n, "cancel published partial state/outputs");
        cancel = false;
        test.to_normal(*tg);
        other.to_normal(*branch);
        check(state(*tg) == ref_bytes && state(*branch) == ref_bytes, "cancel corrupted KV/GDN or neighbor slot");
    }
    check(test.prefill(more, cancel, out), "resume failed");
    for (unsigned i = 0; i < more.size(); ++i) equal(decode(*branch, more[i], (3+i)*n, vocab), out[i]);
    test.rewind();
    test.to_normal(*tg);
    check(state(*tg) == ref_bytes, "rewind state differs");
    check(other.prefill(more, cancel, out), "PP after normal->stage restore");
    other.to_normal(*tg);
    check(state(*tg) == state(*branch), "continued PP state differs");
    test.reset();
    auto previous = out;
    check(!test.prefill(batches, cancel, out, [&](unsigned) { cancel = true; }) && test.position() == 0 && out == previous,
          "cold cancel published outputs");
    cancel = false;
    rejects([&] { test.prefill(batches, cancel, out, [](unsigned i) { if (i == 1) throw std::runtime_error("injected error"); }); },
            "error between stages was lost");
    test.to_normal(*tg);
    auto fresh = normal(model, cp);
    check(state(*tg) == state(*fresh) && out == previous, "cold rollback leaked stage data");
    check(test.position() == 0 && test.prefill(batches, cancel, out), "reset/reuse failed");
    test.to_normal(*tg);
    check(state(*tg) == ref_bytes && other.position() == 5*n, "reset leaks across slots");
    std::puts("PASS cancellation after fill/overlap, rewind, slot isolation, incompatibility, MTP opt-out");
}
}

int main(int argc, char ** argv) {
    if (argc != 5 || std::string(argv[3]) != "--no-mtp") {
        std::fprintf(stderr, "usage: %s model.gguf cut --no-mtp checkpoint-path\n", argv[0]);
        return 2;
    }
    try {
        char * end;
        auto cut = std::strtoul(argv[2], &end, 10);
        check(!*end && cut > 0 && cut <= INT32_MAX, "invalid cut");
        check(!std::filesystem::exists(argv[4]) && !std::filesystem::exists(std::string(argv[4])+".tmp"), "checkpoint path already exists");
        static_assert(LLAMA_STATE_SEQ_VERSION == 4, "revalidate canonical layout for another version");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        {
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
            check(bool(model), "model load");
            for (auto fa : {LLAMA_FLASH_ATTN_TYPE_DISABLED, LLAMA_FLASH_ATTN_TYPE_ENABLED}) {
                for (unsigned depth : {1, 2}) test(*model, cut, fa, depth, argv[4]);
            }
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
