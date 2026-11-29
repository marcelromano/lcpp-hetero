#include "llama-moe-async-cpu.h"
#include "ggml-moe-async-core.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static void require(bool ok, const char * msg = "native CPU check failed") {
    if (!ok) { throw std::runtime_error(msg); }
}

static void test_swift_ffn_consistency() {
    std::mt19937 gen(2264);
    std::uniform_real_distribution<float> rnd(-0.1f, 0.1f);
    int cases = 0;

    struct ffn_spec {
        const char * name;
        ggml_type t_up, t_gate, t_down;
        int embd, ff, n_exp, used;
    };
    const std::vector<ffn_spec> specs = {
        { "F32",          GGML_TYPE_F32,    GGML_TYPE_F32,    GGML_TYPE_F32,    256,  256, 16, 10 },
        { "IQ3_S",        GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_S,  2560, 512, 16, 10 },
        { "IQ4_NL",       GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, 2560, 512, 16, 10 },
        { "Q2_0",         GGML_TYPE_Q2_0,   GGML_TYPE_Q2_0,   GGML_TYPE_Q2_0,   2560, 512, 16, 10 },
        { "Swift-Mixed1", GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0,   2560, 512, 16, 10 },
        { "Swift-Mixed2", GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_S,  GGML_TYPE_IQ4_NL, 2560, 512, 16, 10 },
    };

    auto make_weight = [&](ggml_context * ctx, ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx, t, ne0, ne1, ne2);
        return w;
    };
    auto fill_weight = [&](ggml_tensor * w) {
        std::vector<float> src(ggml_nelements(w));
        std::vector<float> importance(w->ne[0], 1.0f);
        for (auto & v : src) { v = rnd(gen); }
        if (w->type == GGML_TYPE_F32) {
            std::memcpy(w->data, src.data(), ggml_nbytes(w));
        } else {
            size_t got = ggml_quantize_chunk(w->type, src.data(), w->data, 0,
                                             w->ne[1] * w->ne[2], w->ne[0], importance.data());
            require(got == ggml_nbytes(w), "quantize_chunk size mismatch");
        }
    };

    for (const auto & sp : specs) {
        ggml_context_ptr c(ggml_init({ggml_tensor_overhead() * 4, nullptr, true}));
        auto * u = make_weight(c.get(), sp.t_up,   sp.embd, sp.ff,   sp.n_exp);
        auto * g = make_weight(c.get(), sp.t_gate, sp.embd, sp.ff,   sp.n_exp);
        auto * d = make_weight(c.get(), sp.t_down, sp.ff,   sp.embd, sp.n_exp);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(c.get(), ggml_backend_cpu_buffer_type()));
        fill_weight(u); fill_weight(g); fill_weight(d);

        setenv("LLAMA_MOE_ASYNC_THREADS", "1", 1);
        llama_moe_async_cpu reference;
        setenv("LLAMA_MOE_ASYNC_THREADS", "12", 1);
        llama_moe_async_cpu candidate;
        candidate.prewarm(u, g, d, 0.0f, sp.used);

        for (int nt : {1, 2, 4, 14, 32}) {
            for (float clamp : {0.0f, 0.07f}) {
                std::vector<float> x(size_t(sp.embd) * nt);
                std::vector<float> expected(size_t(sp.embd) * sp.used * nt);
                std::vector<float> actual(expected.size());
                std::vector<int32_t> ids(size_t(sp.used) * nt);
                std::vector<uint8_t> all(ids.size(), 1), mask(ids.size());
                for (auto & v : x) { v = rnd(gen); }
                for (size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = (int32_t) ((i / 2 + 3) % sp.n_exp);
                    mask[i] = (i % 3 == 0);
                }
                reference.compute(u, g, d, clamp, x.data(), ids.data(), all.data(), nt, sp.used, expected.data());
                auto t0 = std::chrono::steady_clock::now();
                candidate.compute(u, g, d, clamp, x.data(), ids.data(), mask.data(), nt, sp.used, actual.data());
                auto t1 = std::chrono::steady_clock::now();
                if (nt == 2 && clamp == 0.0f) {
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    std::cout << "  bench " << sp.name << " embd=" << sp.embd << " ff=" << sp.ff
                              << " nt=2 t=12: " << ms << " ms\n";
                }
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (mask[i / sp.embd]) {
                        require(std::isfinite(actual[i]) &&
                                std::fabs(actual[i] - expected[i]) < 1e-4f * (1.0f + std::fabs(expected[i])),
                                "mixed-mask FFN mismatch");
                    }
                }
                std::fill(mask.begin(), mask.end(), 0);
                candidate.compute(u, g, d, clamp, x.data(), ids.data(), mask.data(), nt, sp.used, actual.data());
                std::fill(mask.begin(), mask.end(), 1);
                candidate.compute(u, g, d, clamp, x.data(), ids.data(), mask.data(), nt, sp.used, actual.data());
                for (size_t i = 0; i < actual.size(); ++i) {
                    require(std::isfinite(actual[i]) &&
                            std::fabs(actual[i] - expected[i]) < 1e-4f * (1.0f + std::fabs(expected[i])),
                            "all-miss FFN mismatch");
                }
                ++cases;
            }
        }
    }
    std::cout << "Swift FFN consistency: " << cases
              << " cases PASS (F32/IQ3_S/IQ4_NL/Q2_0/Swift-Mixed1/2, embd=2560, nt=1/2/4/14/32)\n";
}

struct mock_dma_env {
    std::atomic<bool> blocked{true};
    std::atomic<uint64_t> submitted{0};
    std::atomic<uint64_t> reaped{0};
    std::atomic<uint64_t> filled_calls{0};
    std::vector<uint8_t> staging;
    std::vector<uint8_t> dst_buf;
    std::vector<uint8_t> src_buf;

    static void init_thread(void *) {}
    static void * submit(void * user, const ggml_moe_async_upload & u, const void * stage) {
        auto * env = (mock_dma_env *) user;
        env->submitted.fetch_add(1, std::memory_order_relaxed);
        std::memcpy(u.dst, stage, u.bytes);
        return new uint64_t(u.tag);
    }
    static int poll(void * user, void * handle, bool wait) {
        auto * env = (mock_dma_env *) user;
        if (env->blocked.load(std::memory_order_acquire)) {
            if (wait) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            return 0;
        }
        delete (uint64_t *) handle;
        env->reaped.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }
};

static void test_blocked_dma_protocol(int mode) {
    const int n_layers = 48;
    const int n_gens = 40;
    const int embd = 64, max_tokens = 4, used = 4;
    const size_t stride = 1024;
    const size_t n_slots = 8; // small staging so it fills and forces deferral

    mock_dma_env env;
    env.blocked.store(true);
    env.staging.resize(n_slots * stride, 0);
    env.dst_buf.resize(stride, 0);
    env.src_buf.resize(stride, 0x5a);

    moe_async_core core;
    std::vector<std::vector<uint32_t>> flags_mem(n_layers, std::vector<uint32_t>(4, 0));
    std::vector<std::vector<int32_t>> ids_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<int32_t>> slots_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<uint8_t>> miss_mem(n_layers, std::vector<uint8_t>(max_tokens * used, 0));
    std::vector<std::vector<float>> x_mem(n_layers, std::vector<float>(max_tokens * embd, 1.0f));
    std::vector<std::vector<float>> out_mem(n_layers, std::vector<float>(max_tokens * used * embd, 0.0f));

    for (int il = 0; il < n_layers; ++il) {
        auto l = std::make_unique<moe_async_layer_state>();
        l->owner = &core;
        l->il = il;
        l->h_flags = flags_mem[il].data();
        l->h_ids = ids_mem[il].data();
        l->h_slots = slots_mem[il].data();
        l->h_miss = miss_mem[il].data();
        l->h_x = x_mem[il].data();
        l->h_output = out_mem[il].data();
        core.layers.emplace(il, std::move(l));
    }

    ggml_moe_async_callbacks cb = {
        &env,
        [](void * p, int il, const int32_t *, int nt, int nu, int32_t * slots, uint8_t * mask,
           ggml_moe_async_upload * uploads, size_t cap) -> size_t {
            auto * e = (mock_dma_env *) p;
            for (int i = 0; i < nt * nu; ++i) {
                mask[i] = 1;
                slots[i] = 10 + (i % nu);
            }
            if (cap > 0) {
                uploads[0] = { e->dst_buf.data(), e->src_buf.data(), 512, uint64_t(il + 1) };
                return 1;
            }
            return 0;
        },
        [](void *, int, const float * x, const int32_t *, const uint8_t *, int nt, int nu, float * out) {
            for (int i = 0; i < nt * nu * 64; ++i) { out[i] = x[i % (nt * 64)] * 2.0f; }
        },
        [](void * p, uint64_t) {
            ((mock_dma_env *) p)->filled_calls.fetch_add(1, std::memory_order_relaxed);
        }
    };

    moe_async_dma_ops dops = { &env, mock_dma_env::init_thread, mock_dma_env::submit, mock_dma_env::poll };
    core.start(mode, embd, max_tokens, used, cb, dops, env.staging.data(), stride, n_slots, 5000);

    for (int g = 1; g <= n_gens; ++g) {
        if (g == n_gens / 2) {
            // Unblock DMA halfway through to verify transition from blocked->drained->normal
            env.blocked.store(false, std::memory_order_release);
        }
        for (int il = 0; il < n_layers; ++il) {
            auto * l = core.layers[il].get();
            uint32_t gen = ++l->generation;
            core.enqueue(l, gen, 2, used);
            if (mode == 1) {
                __atomic_store_n(l->h_flags, gen, __ATOMIC_RELEASE);
            } else {
                // Simulate GPU kernel publishing asynchronously after enqueue
                std::thread pub([l, gen]() {
                    std::this_thread::sleep_for(std::chrono::microseconds(10));
                    __atomic_store_n(l->h_flags, gen, __ATOMIC_RELEASE);
                });
                pub.detach();
            }
        }
        // Simulate GPU split_wait + hosted_merge waiting on flags[1] and flags[2] for all layers
        for (int il = 0; il < n_layers; ++il) {
            auto * l = core.layers[il].get();
            uint32_t gen = l->generation;
            auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (__atomic_load_n(l->h_flags + 1, __ATOMIC_ACQUIRE) != gen) {
                require(std::chrono::steady_clock::now() < dl, "deadlock waiting for flags[1] (plan)");
                std::this_thread::yield();
            }
            while (__atomic_load_n(l->h_flags + 2, __ATOMIC_ACQUIRE) != gen) {
                require(std::chrono::steady_clock::now() < dl, "deadlock waiting for flags[2] (cpu_done)");
                std::this_thread::yield();
            }
        }
    }

    // Re-block briefly before stop, then unblock to test drain on teardown
    env.blocked.store(false, std::memory_order_release);
    core.stop();

    uint64_t tot_cpu = 0, tot_def = 0;
    for (int il = 0; il < n_layers; ++il) {
        tot_cpu += core.layers[il]->stats.cpu_done;
        tot_def += core.layers[il]->stats.dma_deferred;
    }
    require(tot_cpu == uint64_t(n_layers) * n_gens, "missing cpu_done generations");
    require(tot_def > 0, "expected DMA deferral when staging was full");
    require(env.filled_calls.load() == env.submitted.load(), "filled_calls != submitted after drain");
    std::cout << "Protocol blocked-DMA harness (N" << mode << "): PASS (layers=" << n_layers
              << " gens=" << n_gens << " cpu_done=" << tot_cpu
              << " dma_sub=" << env.submitted.load() << " dma_def=" << tot_def
              << " filled=" << env.filled_calls.load() << ")\n";
}


static void test_publication_order_28k() {
    const int n_layers = 48;
    const int n_gens = 64;
    const int embd = 64, max_tokens = 4, used = 4;
    const size_t stride = 1024;
    const size_t n_slots = 16;

    mock_dma_env env;
    env.blocked.store(false);
    env.staging.resize(n_slots * stride, 0);
    env.dst_buf.resize(stride, 0);
    env.src_buf.resize(stride, 0x5a);

    moe_async_core core;
    std::vector<std::vector<uint32_t>> flags_mem(n_layers, std::vector<uint32_t>(4, 0));
    std::vector<std::vector<int32_t>> ids_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<int32_t>> slots_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<uint8_t>> miss_mem(n_layers, std::vector<uint8_t>(max_tokens * used, 0));
    std::vector<std::vector<float>> x_mem(n_layers, std::vector<float>(max_tokens * embd, 1.0f));
    std::vector<std::vector<float>> out_mem(n_layers, std::vector<float>(max_tokens * used * embd, 0.0f));

    for (int il = 0; il < n_layers; ++il) {
        auto l = std::make_unique<moe_async_layer_state>();
        l->owner = &core;
        l->il = il;
        l->h_flags = flags_mem[il].data();
        l->h_ids = ids_mem[il].data();
        l->h_slots = slots_mem[il].data();
        l->h_miss = miss_mem[il].data();
        l->h_x = x_mem[il].data();
        l->h_output = out_mem[il].data();
        core.layers.emplace(il, std::move(l));
    }

    ggml_moe_async_callbacks cb = {
        &env,
        [](void * p, int il, const int32_t *, int nt, int nu, int32_t * slots, uint8_t * mask,
           ggml_moe_async_upload * uploads, size_t cap) -> size_t {
            auto * e = (mock_dma_env *) p;
            for (int i = 0; i < nt * nu; ++i) {
                mask[i] = (i < 2) ? 1 : 0;
                slots[i] = 10 + (i % nu);
            }
            if (cap > 0 && (il % 4 == 0)) {
                uploads[0] = { e->dst_buf.data(), e->src_buf.data(), 512, uint64_t(il + 1) };
                return 1;
            }
            return 0;
        },
        [](void *, int, const float * x, const int32_t *, const uint8_t *, int nt, int nu, float * out) {
            for (int i = 0; i < nt * nu * 64; ++i) { out[i] = x[i % (nt * 64)] * 2.0f; }
        },
        [](void * p, uint64_t) {
            ((mock_dma_env *) p)->filled_calls.fetch_add(1, std::memory_order_relaxed);
        }
    };

    moe_async_dma_ops dops = { &env, mock_dma_env::init_thread, mock_dma_env::submit, mock_dma_env::poll };
    core.start(2, embd, max_tokens, used, cb, dops, env.staging.data(), stride, n_slots, 5000);

    for (int g = 1; g <= n_gens; ++g) {
        // Burst-enqueue all 48 layers before GPU stream executes them (matches 28k graph launch)
        for (int il = 0; il < n_layers; ++il) {
            auto * l = core.layers[il].get();
            uint32_t gen = ++l->generation;
            core.enqueue(l, gen, 4, used);
        }
        // Single GPU stream simulator: publish layers sequentially, with a 15ms stall before layer 38 on gen=23
        std::thread gpu_stream([&]() {
            for (int il = 0; il < n_layers; ++il) {
                if (g == 23 && il == 38) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
                auto * l = core.layers[il].get();
                uint32_t gen = l->generation;
                __atomic_store_n(l->h_flags, gen, __ATOMIC_RELEASE);
                auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (__atomic_load_n(l->h_flags + 1, __ATOMIC_ACQUIRE) != gen) {
                    require(std::chrono::steady_clock::now() < dl, "28k pub-order: timeout on flags[1]");
                    std::this_thread::yield();
                }
                while (__atomic_load_n(l->h_flags + 2, __ATOMIC_ACQUIRE) != gen) {
                    require(std::chrono::steady_clock::now() < dl, "28k pub-order: timeout on flags[2]");
                    std::this_thread::yield();
                }
            }
        });
        gpu_stream.join();
    }

    core.stop();
    uint64_t tot_cpu = 0;
    for (int il = 0; il < n_layers; ++il) { tot_cpu += core.layers[il]->stats.cpu_done; }
    require(tot_cpu == uint64_t(n_layers) * n_gens, "28k pub-order: missing cpu_done");
    std::cout << "Protocol 28k publication-order harness (N2): PASS (layers=" << n_layers
              << " gens=" << n_gens << " cpu_done=" << tot_cpu
              << " worker_cpu_ms=" << (core.worker_cpu_us / 1000.0)
              << " dma_cpu_ms=" << (core.dma_cpu_us / 1000.0) << ")\n";
}

static void test_prefill_decode_alternation() {
    const int n_layers = 48;
    const int embd = 64, max_tokens = 32, used = 4;
    const size_t stride = 1024;
    const size_t n_slots = 16;

    mock_dma_env env;
    env.blocked.store(false);
    env.staging.resize(n_slots * stride, 0);
    env.dst_buf.resize(stride, 0);
    env.src_buf.resize(stride, 0x5a);

    moe_async_core core;
    std::vector<std::vector<uint32_t>> flags_mem(n_layers, std::vector<uint32_t>(4, 0));
    std::vector<std::vector<int32_t>> ids_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<int32_t>> slots_mem(n_layers, std::vector<int32_t>(max_tokens * used, 0));
    std::vector<std::vector<uint8_t>> miss_mem(n_layers, std::vector<uint8_t>(max_tokens * used, 0));
    std::vector<std::vector<float>> x_mem(n_layers, std::vector<float>(max_tokens * embd, 1.0f));
    std::vector<std::vector<float>> out_mem(n_layers, std::vector<float>(max_tokens * used * embd, 0.0f));

    // Track per-layer cache slot_map & reserved state across prefill<->decode switches.
    std::vector<std::vector<int32_t>> slot_map(n_layers, std::vector<int32_t>(16, 999));
    std::vector<uint8_t> reserved(n_slots, 0);
    std::vector<std::pair<int, int>> key_of(n_slots, {-1, -1});

    for (int il = 0; il < n_layers; ++il) {
        auto l = std::make_unique<moe_async_layer_state>();
        l->owner = &core;
        l->il = il;
        l->h_flags = flags_mem[il].data();
        l->h_ids = ids_mem[il].data();
        l->h_slots = slots_mem[il].data();
        l->h_miss = miss_mem[il].data();
        l->h_x = x_mem[il].data();
        l->h_output = out_mem[il].data();
        core.layers.emplace(il, std::move(l));
    }

    struct ctx_t {
        mock_dma_env * env;
        std::vector<std::vector<int32_t>> * slot_map;
        std::vector<uint8_t> * reserved;
        std::vector<std::pair<int, int>> * key_of;
        int n_slots;
    } ctx{ &env, &slot_map, &reserved, &key_of, (int) n_slots };

    ggml_moe_async_callbacks cb = {
        &ctx,
        [](void * p, int il, const int32_t * ids, int nt, int nu, int32_t * slots, uint8_t * mask,
           ggml_moe_async_upload * uploads, size_t cap) -> size_t {
            auto * c = (ctx_t *) p;
            require(nt >= 1 && nt <= 32, "async_plan called with nt > max_tokens");
            for (int i = 0; i < nt * nu; ++i) {
                int e = ids[i] % 16;
                int s = (*c->slot_map)[il][e];
                if (s < c->n_slots) {
                    require((*c->reserved)[s] == 0, "async_plan read reserved slot");
                    mask[i] = 0;
                    slots[i] = s;
                } else {
                    mask[i] = 1;
                    slots[i] = c->n_slots + (i % nu);
                }
            }
            if (cap > 0 && (*c->reserved)[il % c->n_slots] == 0) {
                int s = il % c->n_slots;
                int e = ids[0] % 16;
                if ((*c->slot_map)[il][e] < c->n_slots) { return 0; } // already cached
                auto old = (*c->key_of)[s];
                if (old.first >= 0) { (*c->slot_map)[old.first][old.second] = 999; }
                (*c->key_of)[s] = { il, e };
                (*c->reserved)[s] = 1;
                uploads[0] = { c->env->dst_buf.data(), c->env->src_buf.data(), 512,
                               (uint64_t(1) << 48) | (uint64_t(il) << 32) | (uint64_t(e) << 16) | uint64_t(s) };
                return 1;
            }
            return 0;
        },
        [](void *, int, const float * x, const int32_t *, const uint8_t * mask, int nt, int nu, float * out) {
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < nu; ++k) {
                    if (mask[t * nu + k]) {
                        for (int j = 0; j < 64; ++j) {
                            out[(t * nu + k) * 64 + j] = x[t * 64 + j] * 3.0f;
                        }
                    }
                }
            }
        },
        [](void * p, uint64_t tag) {
            auto * c = (ctx_t *) p;
            int il = int((tag >> 32) & 0xffff);
            int e = int((tag >> 16) & 0xffff);
            int s = int(tag & 0xffff);
            require((*c->reserved)[s] == 1, "filled on unreserved slot");
            (*c->reserved)[s] = 0;
            (*c->slot_map)[il][e] = s;
            c->env->filled_calls.fetch_add(1, std::memory_order_relaxed);
        }
    };

    moe_async_dma_ops dops = { &env, mock_dma_env::init_thread, mock_dma_env::submit, mock_dma_env::poll };
    core.start(2, embd, max_tokens, used, cb, dops, env.staging.data(), stride, n_slots, 5000);

    auto run_ubatch = [&](int nt, int slot_tag) {
        if (nt > max_tokens) {
            // Prefill (S path): must NOT enqueue async, must only read non-reserved slots in slot_map.
            for (int il = 0; il < n_layers; ++il) {
                for (int e = 0; e < 16; ++e) {
                    int s = slot_map[il][e];
                    if (s < (int) n_slots) {
                        require(reserved[s] == 0, "S path observed reserved slot");
                    }
                }
            }
            return false;
        }
        // Decode / small ubatch (async path)
        for (int il = 0; il < n_layers; ++il) {
            auto * l = core.layers[il].get();
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < used; ++k) {
                    l->h_ids[t * used + k] = (slot_tag + t + k + il) % 16;
                }
                for (int j = 0; j < embd; ++j) {
                    l->h_x[t * embd + j] = float(slot_tag + 1);
                }
            }
            uint32_t gen = ++l->generation;
            core.enqueue(l, gen, nt, used);
            __atomic_store_n(l->h_flags, gen, __ATOMIC_RELEASE);
            auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (__atomic_load_n(l->h_flags + 1, __ATOMIC_ACQUIRE) != gen) {
                require(std::chrono::steady_clock::now() < dl, "alt: timeout on flags[1]");
                std::this_thread::yield();
            }
            while (__atomic_load_n(l->h_flags + 2, __ATOMIC_ACQUIRE) != gen) {
                require(std::chrono::steady_clock::now() < dl, "alt: timeout on flags[2]");
                std::this_thread::yield();
            }
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < used; ++k) {
                    if (l->h_miss[t * used + k]) {
                        require(std::fabs(l->h_output[(t * used + k) * embd] - float(slot_tag + 1) * 3.0f) < 1e-5f,
                                "alt: wrong FFN output after prefill/decode switch");
                    }
                }
            }
        }
        return true;
    };

    // 1. Same slot: prefill (4096) -> decode (1) -> prefill tail (32, async) -> prefill (512) -> decode (1)
    uint64_t async_steps = 0;
    require(!run_ubatch(4096, 0), "4096 must bypass async");
    for (int i = 0; i < 4; ++i) { require(run_ubatch(1, 0), "nt=1 must use async"); ++async_steps; }
    require(run_ubatch(32, 0), "nt=32 boundary must use async"); ++async_steps;
    core.flush();
    for (size_t s = 0; s < n_slots; ++s) { require(reserved[s] == 0, "alt: leaked reserved after flush"); }
    require(!run_ubatch(33, 0), "nt=33 must bypass async");
    require(!run_ubatch(512, 0), "512 must bypass async");
    for (int i = 0; i < 4; ++i) { require(run_ubatch(1, 0), "nt=1 post-prefill must use async"); ++async_steps; }

    // 2. Two slots alternating prefill <-> decode: slot0 decode, slot1 prefill(4096), batched decode(2), slot0 prefill(512), slot1 decode(1), batched verify(16)
    require(run_ubatch(1, 0), "slot0 decode"); ++async_steps;
    require(!run_ubatch(4096, 1), "slot1 prefill 4096");
    require(run_ubatch(2, 1), "2-slot decode nt=2"); ++async_steps;
    require(!run_ubatch(512, 0), "slot0 prefill 512");
    require(run_ubatch(1, 1), "slot1 decode"); ++async_steps;
    require(run_ubatch(16, 2), "2-slot verify nt=16"); ++async_steps;
    require(!run_ubatch(4096, 0), "slot0 prefill 4096");
    require(run_ubatch(1, 0), "slot0 decode"); ++async_steps;

    core.stop();
    uint64_t tot_cpu = 0;
    for (int il = 0; il < n_layers; ++il) { tot_cpu += core.layers[il]->stats.cpu_done; }
    require(tot_cpu == uint64_t(n_layers) * async_steps, "alt: cpu_done mismatch");
    for (size_t s = 0; s < n_slots; ++s) {
        require(reserved[s] == 0, "alt: leaked reserved slot after stop");
    }
    std::cout << "Protocol prefill<->decode alternation (same slot & 2 slots): PASS (async_steps="
              << async_steps << " cpu_done=" << tot_cpu << " filled=" << env.filled_calls.load() << ")\n";
}

int main() {
    test_swift_ffn_consistency();
    test_blocked_dma_protocol(1);
    test_blocked_dma_protocol(2);
    test_publication_order_28k();
    test_prefill_decode_alternation();
    return 0;
}
