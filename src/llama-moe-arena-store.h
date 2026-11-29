#pragma once

#include "llama-moe-arena.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

// Serialized by the scheduler copy callback. A reader must finish before the next get().
class llama_moe_arena_store {
public:
    static size_t parse_mb(const char * value) {
        if (!value || !*value) {
            return 0;
        }
        size_t mb = 0;
        const size_t limit = std::numeric_limits<size_t>::max() / (1024*1024);
        for (const char * p = value; *p; ++p) {
            if (*p < '0' || *p > '9' || mb > limit / 10 ||
                    (mb == limit / 10 && (size_t) (*p - '0') > limit % 10)) {
                throw std::runtime_error("invalid LLAMA_MOE_ARENA_MB");
            }
            mb = mb*10 + (*p - '0');
        }
        return mb*1024*1024;
    }

    void init(size_t budget, size_t stride, size_t max_slots, bool page_aligned = false) {
        if (storage) {
            throw std::logic_error("MoE arena already initialized");
        }
        if (!stride || !max_slots || budget < stride) {
            throw std::runtime_error("MoE arena cannot hold one complete expert");
        }
        if (stride > std::numeric_limits<size_t>::max() - 4095) { throw std::overflow_error("MoE arena alignment"); }
        if (page_aligned) { stride = (stride + 4095) & ~size_t(4095); }
        if (budget < stride) { throw std::runtime_error("MoE arena cannot hold one aligned expert"); }
        const size_t n = std::min({budget / stride, max_slots, (size_t) INT_MAX});
        const size_t bytes = n*stride; // n <= budget / stride, including alignment
        void * p = nullptr;
#if defined(_WIN32)
        p = _aligned_malloc(bytes, 4096);
#else
        if (posix_memalign(&p, 4096, bytes)) { p = nullptr; }
#endif
        if (!p) { throw std::bad_alloc(); }
        storage.reset(static_cast<char *>(p));
        arena.init(storage.get(), stride, (int) n);
        allocated = bytes;
    }

    // The fill callback must write every role before returning. Failed fills are never published.
    template<class Fill>
    const char * get(uint64_t key, Fill && fill) {
        int s = arena.acquire(key);
        if (s >= 0) {
            arena.release(s);
            ++hits;
            return arena.ptr(s);
        }
        s = arena.take(key, 0);
        if (s < 0) {
            throw std::runtime_error("MoE arena has no free slot");
        }
        try {
            fill(arena.ptr(s));
        } catch (...) {
            arena.abort(s);
            throw;
        }
        arena.commit(s);
        ++loads;
        return arena.ptr(s);
    }

    template<class Fill, class Copy, class Sync>
    void upload(uint64_t key, Fill && fill, Copy && copy, Sync && sync) {
        const char * data = get(key, std::forward<Fill>(fill));
        try {
            copy(data);
        } catch (...) {
            sync(); // Drain any copies already submitted before the source can be reused.
            throw;
        }
        sync();
    }

    void * data() const { return storage.get(); }
    size_t bytes() const { return allocated; }
    uint64_t hits = 0;
    uint64_t loads = 0;

private:
    struct aligned_free {
        void operator()(char * p) const {
#if defined(_WIN32)
            _aligned_free(p);
#else
            free(p);
#endif
        }
    };
    std::unique_ptr<char, aligned_free> storage;
    moe_arena<uint64_t, std::hash<uint64_t>> arena;
    size_t allocated = 0;
};
