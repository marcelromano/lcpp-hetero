#pragma once
#include "ggml-moe-async.h"
#ifndef GGML_LOG_INFO
#define GGML_LOG_INFO(...) std::fprintf(stderr, __VA_ARGS__)
#define GGML_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <time.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

struct moe_async_layer_stats {
    uint64_t enqueued = 0;
    uint64_t publish_seen = 0;
    uint64_t plan_done = 0;
    uint64_t cpu_done = 0;
    uint64_t dma_submitted = 0;
    uint64_t dma_done = 0;
    uint64_t dma_deferred = 0;
    uint64_t wait_publish_us = 0;
    uint64_t plan_us = 0;
    uint64_t cpu_us = 0;
    uint64_t last_t_enqueue_us = 0;
    uint64_t last_t_publish_us = 0;
    uint64_t last_t_plan_us = 0;
    uint64_t last_t_cpu_us = 0;
    uint64_t last_t_dma_submit_us = 0;
    uint64_t last_t_dma_done_us = 0;
};

struct moe_async_layer_state {
    void * owner = nullptr;
    int il = 0;
    uint32_t generation = 0;
    void * allocation = nullptr;
    uint32_t * h_flags = nullptr, * d_flags = nullptr;
    int32_t * h_ids = nullptr, * d_ids = nullptr, * h_slots = nullptr, * d_slots = nullptr;
    float * h_x = nullptr, * d_x = nullptr, * h_output = nullptr, * d_output = nullptr;
    uint8_t * h_miss = nullptr, * d_miss = nullptr;
    ggml_moe_async_op ops[2] = {};
    moe_async_layer_stats stats;
};

struct moe_async_job {
    moe_async_layer_state * layer;
    uint32_t generation;
    int tokens, used;
    uint64_t t_enqueue_us;
};

struct moe_async_dma_ops {
    void * user = nullptr;
    void (*init_thread)(void * user) = nullptr;
    void * (*submit)(void * user, const ggml_moe_async_upload & u, const void * stage) = nullptr;
    int (*poll)(void * user, void * handle, bool wait) = nullptr;
};

struct moe_async_core {
    int mode = 0, embd = 0, max_tokens = 0, used = 0;
    ggml_moe_async_callbacks cb = {};
    moe_async_dma_ops dma_ops = {};
    bool telemetry = false;
    uint32_t publish_timeout_ms = 30000;
    std::chrono::steady_clock::time_point t0;

    std::map<int, std::unique_ptr<moe_async_layer_state>> layers;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle_wake;
    std::deque<moe_async_job> queue;
    bool stopping = false;
    bool worker_busy = false;
    std::thread worker;

    std::thread dma_worker;
    std::mutex dma_mutex;
    std::condition_variable dma_wake;
    std::condition_variable dma_idle_wake;
    bool dma_stopping = false;
    bool dma_busy = false;
    struct dma_job { ggml_moe_async_upload upload; size_t staging_slot; int il; };
    std::deque<dma_job> dma_queue;
    struct dma_done_item { uint64_t tag; int il; uint64_t t_done_us; };
    std::deque<dma_done_item> completed;
    void * staging = nullptr;
    size_t staging_stride = 0;
    std::vector<uint8_t> staging_busy;
    struct pending { void * handle; uint64_t tag; size_t staging_slot; int il; };
    std::vector<pending> uploads; // dma_worker only

    static uint64_t thread_cpu_us() {
#if defined(__linux__)
        struct timespec ts;
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
            return (uint64_t) ts.tv_sec * 1000000ULL + (uint64_t) ts.tv_nsec / 1000ULL;
        }
#endif
        return 0;
    }
    uint64_t worker_cpu_us = 0;
    uint64_t dma_cpu_us = 0;

    uint64_t now_us() const {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
    }

    void start(int m, int e, int mt, int u, ggml_moe_async_callbacks callbacks,
               moe_async_dma_ops dops, void * staging_ptr, size_t stride, size_t n_slots,
               uint32_t pub_timeout_ms = 30000) {
        mode = m; embd = e; max_tokens = mt; used = u; cb = callbacks; dma_ops = dops;
        staging = staging_ptr; staging_stride = stride;
        staging_busy.assign(n_slots, 0);
        publish_timeout_ms = pub_timeout_ms;
        telemetry = std::getenv("LLAMA_MOE_CACHE_MEM") != nullptr;
        t0 = std::chrono::steady_clock::now();
        dma_worker = std::thread([this] { dma_run(); });
        worker = std::thread([this] { run(); });
    }

    void flush() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            idle_wake.wait(lock, [&] { return !worker_busy && queue.empty(); });
        }
        std::deque<dma_done_item> publish;
        {
            std::unique_lock<std::mutex> lock(dma_mutex);
            dma_idle_wake.wait(lock, [&] { return !dma_busy && dma_queue.empty() && uploads.empty(); });
            publish.swap(completed);
        }
        for (const auto & item : publish) {
            cb.filled(cb.user, item.tag);
            auto it = layers.find(item.il);
            if (it != layers.end()) {
                it->second->stats.dma_done++;
                it->second->stats.last_t_dma_done_us = item.t_done_us;
            }
        }
    }

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        wake.notify_one();
        if (worker.joinable()) { worker.join(); }
        { std::lock_guard<std::mutex> lock(dma_mutex); dma_stopping = true; }
        dma_wake.notify_one();
        if (dma_worker.joinable()) { dma_worker.join(); }
        for (const auto & item : completed) { cb.filled(cb.user, item.tag); }
        completed.clear();
        if (telemetry) {
            uint64_t tot_enq = 0, tot_pub = 0, tot_plan = 0, tot_cpu = 0, tot_dsub = 0, tot_ddone = 0, tot_ddef = 0;
            for (const auto & kv : layers) {
                const auto & st = kv.second->stats;
                tot_enq += st.enqueued; tot_pub += st.publish_seen; tot_plan += st.plan_done;
                tot_cpu += st.cpu_done; tot_dsub += st.dma_submitted; tot_ddone += st.dma_done;
                tot_ddef += st.dma_deferred;
            }
            GGML_LOG_INFO("[mem] async_summary layers=%zu enq=%llu pub=%llu plan=%llu cpu=%llu dma_sub=%llu dma_done=%llu dma_def=%llu worker_cpu_ms=%.2f dma_cpu_ms=%.2f\n",
                layers.size(), (unsigned long long) tot_enq, (unsigned long long) tot_pub,
                (unsigned long long) tot_plan, (unsigned long long) tot_cpu,
                (unsigned long long) tot_dsub, (unsigned long long) tot_ddone,
                (unsigned long long) tot_ddef, worker_cpu_us / 1000.0, dma_cpu_us / 1000.0);
        }
    }

    void enqueue(moe_async_layer_state * l, uint32_t gen, int tokens, int nu) {
        const uint64_t t = now_us();
        l->stats.enqueued++;
        l->stats.last_t_enqueue_us = t;
        {
            std::lock_guard<std::mutex> lock(mutex);
            queue.push_back({l, gen, tokens, nu, t});
        }
        wake.notify_one();
    }

    void dump_layer_diag(const moe_async_layer_state & l, const char * reason) const {
        const auto & st = l.stats;
        GGML_LOG_ERROR("[mem] async_diag reason=%s layer=%d gen=%u flags=[%u,%u,%u,%u] "
            "gpu_clk=[%08x%08x,%08x%08x,which=%u,blk=%u] "
            "enq=%llu pub=%llu plan=%llu cpu=%llu dma_sub=%llu dma_done=%llu dma_def=%llu "
            "t_enq=%llu t_pub=%llu t_plan=%llu t_cpu=%llu\n",
            reason, l.il, l.generation,
            __atomic_load_n(l.h_flags, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 1, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 2, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 3, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 5, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 4, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 7, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 6, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 8, __ATOMIC_ACQUIRE),
            __atomic_load_n(l.h_flags + 9, __ATOMIC_ACQUIRE),
            (unsigned long long) st.enqueued, (unsigned long long) st.publish_seen,
            (unsigned long long) st.plan_done, (unsigned long long) st.cpu_done,
            (unsigned long long) st.dma_submitted, (unsigned long long) st.dma_done,
            (unsigned long long) st.dma_deferred,
            (unsigned long long) st.last_t_enqueue_us, (unsigned long long) st.last_t_publish_us,
            (unsigned long long) st.last_t_plan_us, (unsigned long long) st.last_t_cpu_us);
    }

    void reap(bool wait) {
        for (size_t i = 0; i < uploads.size();) {
            auto & p = uploads[i];
            int rc = dma_ops.poll(dma_ops.user, p.handle, wait);
            if (rc == 0) { ++i; continue; }
            if (rc < 0) { GGML_ABORT("MoE async DMA poll failed layer=%d", p.il); }
            const uint64_t t = now_us();
            {
                std::lock_guard<std::mutex> lock(dma_mutex);
                if (p.tag) { completed.push_back({p.tag, p.il, t}); }
                staging_busy[p.staging_slot] = 0;
            }
            uploads.erase(uploads.begin() + i);
        }
    }

    void dma_run() {
        const uint64_t cpu_t0 = thread_cpu_us();
        if (dma_ops.init_thread) { dma_ops.init_thread(dma_ops.user); }
        for (;;) {
            dma_job j; bool have = false, stop = false;
            {
                std::unique_lock<std::mutex> lock(dma_mutex);
                dma_busy = !dma_queue.empty() || !uploads.empty();
                if (!dma_busy) { dma_idle_wake.notify_all(); }
                if (uploads.empty()) {
                    dma_wake.wait(lock, [&] { return dma_stopping || !dma_queue.empty(); });
                } else {
                    dma_wake.wait_for(lock, std::chrono::microseconds(200), [&] { return dma_stopping || !dma_queue.empty(); });
                }
                if (!dma_queue.empty()) { j = dma_queue.front(); dma_queue.pop_front(); have = true; dma_busy = true; }
                stop = dma_stopping && dma_queue.empty();
            }
            if (have) {
                const auto & u = j.upload;
                const void * stage = (const char *) staging + j.staging_slot * staging_stride;
                void * handle = dma_ops.submit(dma_ops.user, u, stage);
                if (!handle) { GGML_ABORT("MoE async DMA submit failed layer=%d", j.il); }
                uploads.push_back({handle, u.tag, j.staging_slot, j.il});
            }
            reap(stop);
            if (stop) { break; }
        }
        dma_cpu_us = thread_cpu_us() - cpu_t0;
    }

    void run() {
        const uint64_t cpu_t0 = thread_cpu_us();
        try {
            for (;;) {
                moe_async_job j;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    worker_busy = false;
                    if (queue.empty()) { idle_wake.notify_all(); }
                    wake.wait(lock, [&] { return stopping || !queue.empty(); });
                    if (queue.empty()) { worker_cpu_us = thread_cpu_us() - cpu_t0; break; }
                    j = queue.front(); queue.pop_front();
                    worker_busy = true;
                }
                auto & l = *j.layer;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(publish_timeout_ms);
                for (int spin = 0; spin < 128 && __atomic_load_n(l.h_flags, __ATOMIC_ACQUIRE) != j.generation; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                }
                int backoff_us = 10;
                while (__atomic_load_n(l.h_flags, __ATOMIC_ACQUIRE) != j.generation) {
                    if (__atomic_load_n(l.h_flags + 3, __ATOMIC_ACQUIRE) ||
                        std::chrono::steady_clock::now() > deadline) {
                        dump_layer_diag(l, "input_publication_timeout");
                        GGML_ABORT("MoE async input publication timeout layer=%d", l.il);
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(backoff_us));
                    if (backoff_us < 50) { backoff_us = std::min(50, backoff_us * 2); }
                }
                const uint64_t t_pub = now_us();
                l.stats.publish_seen++;
                l.stats.last_t_publish_us = t_pub;
                if (t_pub >= j.t_enqueue_us) { l.stats.wait_publish_us += (t_pub - j.t_enqueue_us); }

                if (__atomic_load_n(l.h_flags + 3, __ATOMIC_ACQUIRE)) {
                    dump_layer_diag(l, "gpu_wait_failed");
                    GGML_ABORT("MoE GPU wait failed");
                }
                std::deque<dma_done_item> publish;
                size_t free_slots = 0;
                {
                    std::lock_guard<std::mutex> lock(dma_mutex);
                    publish.swap(completed);
                    free_slots = std::count(staging_busy.begin(), staging_busy.end(), uint8_t(0));
                }
                for (const auto & item : publish) {
                    cb.filled(cb.user, item.tag);
                    auto it = layers.find(item.il);
                    if (it != layers.end()) {
                        it->second->stats.dma_done++;
                        it->second->stats.last_t_dma_done_us = item.t_done_us;
                    }
                }
                std::vector<ggml_moe_async_upload> work(free_slots);
                size_t n = cb.plan(cb.user, l.il, l.h_ids, j.tokens, j.used,
                                   l.h_slots, l.h_miss, work.data(), work.size());
                GGML_ASSERT(n <= work.size());
                if (n == 0 && free_slots == 0) { l.stats.dma_deferred++; }
                const uint64_t t_plan = now_us();
                l.stats.plan_done++;
                l.stats.last_t_plan_us = t_plan;
                l.stats.plan_us += (t_plan - t_pub);
                __atomic_store_n(l.h_flags + 1, j.generation, __ATOMIC_RELEASE);

                cb.compute(cb.user, l.il, l.h_x, l.h_ids, l.h_miss,
                           j.tokens, j.used, l.h_output);
                const uint64_t t_cpu = now_us();
                l.stats.cpu_done++;
                l.stats.last_t_cpu_us = t_cpu;
                l.stats.cpu_us += (t_cpu - t_plan);
                if (__atomic_load_n(l.h_flags + 3, __ATOMIC_ACQUIRE)) {
                    dump_layer_diag(l, "gpu_merge_timed_out");
                    GGML_ABORT("MoE GPU merge timed out");
                }
                __atomic_store_n(l.h_flags + 2, j.generation, __ATOMIC_RELEASE);

                if (telemetry && (l.il == 0 || l.stats.cpu_done <= 2 || (t_cpu - j.t_enqueue_us) > 10000)) {
                    GGML_LOG_INFO("[mem] async_trace layer=%d gen=%u tokens=%d wait_pub_us=%llu plan_us=%llu cpu_us=%llu dma_sub=%llu dma_done=%llu free_stage=%zu\n",
                        l.il, j.generation, j.tokens,
                        (unsigned long long) (t_pub >= j.t_enqueue_us ? t_pub - j.t_enqueue_us : 0),
                        (unsigned long long) (t_plan - t_pub),
                        (unsigned long long) (t_cpu - t_plan),
                        (unsigned long long) l.stats.dma_submitted,
                        (unsigned long long) l.stats.dma_done,
                        free_slots);
                }

                for (size_t i = 0; i < n; ++i) {
                    const auto & u = work[i]; size_t slot = 0;
                    {
                        std::lock_guard<std::mutex> lock(dma_mutex);
                        auto it = std::find(staging_busy.begin(), staging_busy.end(), uint8_t(0));
                        GGML_ASSERT(it != staging_busy.end() && u.bytes <= staging_stride);
                        slot = (size_t) (it - staging_busy.begin());
                        *it = 1;
                    }
                    std::memcpy((char *) staging + slot * staging_stride, u.src, u.bytes);
                    const uint64_t t_dsub = now_us();
                    l.stats.dma_submitted++;
                    l.stats.last_t_dma_submit_us = t_dsub;
                    {
                        std::lock_guard<std::mutex> lock(dma_mutex);
                        dma_queue.push_back({u, slot, l.il});
                    }
                    dma_wake.notify_one();
                }
            }
        } catch (...) {
            GGML_ABORT("MoE async worker failed (fail closed)");
        }
    }
};
