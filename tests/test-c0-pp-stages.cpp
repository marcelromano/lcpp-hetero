#include "llama-context.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;
const auto t0 = clock_type::now();
constexpr int n = 8;
constexpr int jobs = 3;
using rows = std::vector<float>;

void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-t0).count();
}

// Control-plane model, NOT llama's v4 serializer or a cache implementation.
// All mutations here are made by the coordinator after joining the workers.
struct slot_mock {
    struct ticket { int epoch, batch; };
    struct checkpoint { int version, epoch, head, tail; };
    int epoch = 1;
    int head = 0, tail = 0;
    checkpoint published{4, 1, 0, 0};
    bool cache_key(ticket t, int cut, int cached_cut, int shape, int cached_shape) const {
        return t.epoch == epoch && cut == cached_cut && shape == cached_shape;
    }
    bool advance(bool is_tail, ticket t) {
        int & next = is_tail ? tail : head;
        if (t.epoch != epoch || t.batch != next || (is_tail && tail >= head)) return false;
        ++next;
        return true;
    }
    bool publish() {
        if (head != tail) return false;
        published = {4, epoch, head, tail};
        return true;
    }
    bool restore(checkpoint c) {
        if (head != tail || c.version != 4 || c.epoch != epoch || c.head < 0 || c.head != c.tail || c.head > head) return false;
        ++epoch; // invalidate all tickets and arena keys from the former generation
        head = tail = c.head;
        published = {4, epoch, head, tail};
        return true;
    }
    void cancel_and_reuse() {
        ++epoch;
        head = tail = 0;
        published = {4, epoch, 0, 0};
    }
};

void test_mock() {
    slot_mock a, another;
    const slot_mock::ticket t{1, 0};
    check(!a.advance(true, t), "tail before head");
    check(!a.advance(false, {1, 1}), "out of order head");
    check(a.advance(false, t), "head write");
    check(!a.publish() && a.published.head == 0, "partial publish");
    check(!a.restore(a.published) && a.head == 1 && a.tail == 0, "restore while busy");
    check(another.head == 0 && another.tail == 0, "slot isolation");
    check(a.advance(true, t) && a.publish(), "commit both stages");
    check(!a.restore({3, 1, 0, 0}) && !a.restore({4, 1, 1, 0}) && a.tail == 1, "invalid restore");
    check(a.cache_key(t, 2, 2, n, n) && !a.cache_key(t, 3, 2, n, n) &&
          !a.cache_key(t, 2, 2, n, n+1), "shape / cut cache miss");
    check(a.restore({4, 1, 0, 0}) && a.head == 0 && a.tail == 0, "mock rollback");
    check(!a.cache_key(t, 2, 2, n, n) && !a.advance(true, t), "old graph / ticket after rollback");
    const slot_mock::ticket cancelled{a.epoch, 0};
    check(a.advance(false, cancelled) && !a.publish(), "cancel before tail commit");
    a.cancel_and_reuse();
    check(!a.advance(true, cancelled) && !a.cache_key(cancelled, 2, 2, n, n) && a.published.tail == 0,
          "late completion in reused slot");
    std::puts("PASS mocks kv/gdn slots checkpoint graph-cache cancel rewind");
}

struct rendezvous {
    std::condition_variable cv;
    std::mutex m;
    int arrivals = 0;
    void enter() {
        std::unique_lock<std::mutex> lock(m);
        if (++arrivals == 2) cv.notify_all();
        else cv.wait(lock, [&]{ return arrivals == 2; });
    }
};

struct span { long long begin = 0, end = 0; };
struct result { rows data; span wall; };

result eval(llama_context & ctx, const llama_model & model, int job, int count,
            bool head, rows * boundary = nullptr, rendezvous * wave = nullptr) {
    // Foreground token positions map to the same MRoPE axes on both graphs.
    const int dim = llama_model_n_embd(&model);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(&model));
    std::array<llama_token, n> ids{};
    std::array<llama_pos, 4*n> pos{};
    std::array<int8_t, n> outputs{};
    const bool flip = model.hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_ZYXT;
    for (int i = 0; i < count; ++i) {
        int p = job*n+i;
        ids[i] = 3 + (7*p*p + 19*p) % (vocab-3);
        pos[i] = p;
        if (boundary) {
            pos[i + count] = pos[i + 2*count] = p;
            pos[i + 3*count] = flip ? p : 0;
            if (flip) pos[i] = 0;
        }
        outputs[i] = 1;
    }
    const llama_batch b{count, boundary ? nullptr : ids.data(), boundary ? boundary->data() : nullptr,
                        pos.data(), nullptr, nullptr, outputs.data()};
    result r;
    if (wave) wave->enter();
    r.wall.begin = now();
    // In normal TG the caller uses the same unmodified public decode entry point.
    check(llama_decode(&ctx, b) == 0, "decode");
    llama_synchronize(&ctx);
    r.wall.end = now();
    const float * src = head ? llama_get_embeddings(&ctx) : llama_get_logits(&ctx);
    check(src != nullptr, "missing output");
    r.data.assign(src, src + count*(head ? dim : vocab));
    for (float f : r.data) check(std::isfinite(f), "nonfinite output");
    return r;
}

void trace(int wave, const char * stage, int job, const span & t) {
    std::printf("TRACE wave=%d stage=%s ubatch=%d begin_ns=%lld end_ns=%lld\n", wave, stage, job, t.begin, t.end);
}
void exact(const rows & a, const rows & b, const char * why) {
    check(a.size() == b.size(), "output shape mismatch");
    if (std::memcmp(a.data(), b.data(), a.size()*sizeof(float))) {
        float max_diff = 0;
        size_t mismatches = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            max_diff = std::max(max_diff, std::abs(a[j]-b[j]));
            mismatches += std::memcmp(&a[j], &b[j], sizeof(float)) != 0;
        }
        std::fprintf(stderr, "%s: %zu/%zu different, max_abs=%g\n", why, mismatches, a.size(), max_diff);
        throw std::runtime_error(why);
    }
}

auto normal(llama_model & model, llama_context_params cp) {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(&model, cp), llama_free);
    check(bool(ctx), "normal context");
    return ctx;
}

void test(llama_model & model, unsigned cut) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = n;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.offload_kqv = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto sync = normal(model, cp);
    auto tg = normal(model, cp);
    auto hp = cp;
    hp.embeddings = true;
    llama_context head(model, hp, cut, false);
    llama_context tail(model, cp, cut, true);

    std::printf("CUT %u\n", cut);
    std::array<rows, jobs> expected;
    for (int i = 0; i < jobs; ++i) expected[i] = eval(*sync, model, i, n, false).data;
    slot_mock slot;
    result h = eval(head, model, 0, n, true);
    trace(0, "A", 0, h.wall);
    check(slot.advance(false, {slot.epoch, 0}) && !slot.publish(), "fill state");
    for (int i = 1; i < jobs; ++i) {
        rendezvous wave;
        auto previous = std::async(std::launch::async, [&]{ return eval(tail, model, i-1, n, false, &h.data, &wave); });
        result next = eval(head, model, i, n, true, nullptr, &wave);
        result out = previous.get();
        trace(i, "A", i, next.wall);
        trace(i, "B", i-1, out.wall);
        const auto overlap = std::min(next.wall.end, out.wall.end) - std::max(next.wall.begin, out.wall.begin);
        std::printf("OVERLAP wave=%d ns=%lld\n", i, overlap);
        check(overlap > 0, "no concurrent decode interval");
        exact(out.data, expected[i-1], "PP logits not bit-identical");
        check(slot.advance(false, {slot.epoch, i}) && slot.advance(true, {slot.epoch, i-1}) && !slot.publish(),
              "overlap state");
        h = std::move(next);
    }
    result out = eval(tail, model, jobs-1, n, false, &h.data);
    trace(jobs, "B", jobs-1, out.wall);
    exact(out.data, expected.back(), "PP final logits not bit-identical");
    check(slot.advance(true, {slot.epoch, jobs-1}) && slot.publish() && slot.published.tail == jobs,
          "drain state");
    std::printf("PASS PP bitwise %zu floats, %d waves\n", out.data.size()*jobs, jobs-1);

    // C0 does not import the mock checkpoint into a live context. Re-prefill the
    // ordinary path independently, then execute a single-token TG step there.
    for (int i = 0; i < jobs; ++i) eval(*tg, model, i, n, false);
    const auto ref = eval(*sync, model, jobs, 1, false);
    const auto normal_tg = eval(*tg, model, jobs, 1, false);
    trace(jobs+1, "TG-normal", jobs, normal_tg.wall);
    exact(ref.data, normal_tg.data, "TG logits not bit-identical");
    std::printf("PASS TG normal bitwise %zu floats\n", ref.data.size());
}
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s fixture.gguf cut\n", argv[0]);
        return 2;
    }
    try {
        char * end = nullptr;
        const long cut = std::strtol(argv[2], &end, 10);
        check(end != argv[2] && !*end && cut > 0 && cut <= INT32_MAX, "invalid cut");
        test_mock();
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        {
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], params), llama_model_free);
            check(bool(model), "could not load fixture");
            test(*model, static_cast<unsigned>(cut));
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
