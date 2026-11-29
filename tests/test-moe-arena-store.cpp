#include "../src/llama-moe-arena-store.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_map>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

template<class F> static void must_throw(F && f) {
    bool caught = false;
    try { f(); } catch (const std::exception &) { caught = true; }
    CHECK(caught);
}

int main() {
    CHECK(llama_moe_arena_store::parse_mb(nullptr) == 0);
    CHECK(llama_moe_arena_store::parse_mb("0") == 0);
    CHECK(llama_moe_arena_store::parse_mb("2") == 2*1024*1024);
    for (const char * s : {"-1", "+1", "1x", " 1", "18446744073709551615", "999999999999999999999999999"}) {
        must_throw([&] { llama_moe_arena_store::parse_mb(s); });
    }
    llama_moe_arena_store a;
    must_throw([&] { a.init(8, 9, 1); });
    must_throw([&] { a.init(8, 0, 1); });
    must_throw([&] { a.init(8, 8, 0); });
    a.init(25, 12, 100);
    CHECK(a.bytes() == 24);
    must_throw([&] { a.init(25, 12, 100); });
    int calls = 0;
    auto fill = [&](char * p) { ++calls; std::memset(p, calls, 12); };
    CHECK(a.get(1, fill)[11] == 1);
    CHECK(a.get(2, fill)[11] == 2);
    CHECK(a.get(1, fill)[0] == 1);
    CHECK(a.get(3, fill)[11] == 3); // evicts 2, not the touched 1
    CHECK(a.get(1, fill)[11] == 1);
    CHECK(a.get(2, fill)[11] == 4);
    CHECK(calls == 4);
    must_throw([&] { a.get(9, [](char * p) { p[0] = 99; throw std::runtime_error("short read"); }); });
    CHECK(a.get(9, fill)[11] == 5);

    // Mixed role lengths, one complete expert per slot, distinct layer keys and repeated evictions.
    llama_moe_arena_store b;
    b.init(3*37, 37, 3);
    std::mt19937 rng(2245);
    std::vector<uint64_t> lru;
    uint64_t expected_hits = 0;
    for (int i = 0; i < 10000; ++i) {
        const uint64_t key = (uint64_t) (rng()%3) << 32 | (rng()%7);
        const auto found = std::find(lru.begin(), lru.end(), key);
        const bool hit = found != lru.end();
        if (hit) { ++expected_hits; lru.erase(found); }
        else if (lru.size() == 3) { lru.erase(lru.begin()); }
        lru.push_back(key);
        bool called = false;
        const char * p = b.get(key, [&](char * out) {
            called = true;
            for (size_t j = 0; j < 37; ++j) { out[j] = (char) ((key + (key >> 32) + j) & 127); }
        });
        CHECK(called != hit);
        for (size_t j = 0; j < 37; ++j) { CHECK(p[j] == (char) ((key + (key >> 32) + j) & 127)); }
        CHECK(b.bytes() <= 111);
    }
    CHECK(b.hits == expected_hits);
    CHECK(b.loads + b.hits == 10000);
    // One slot, delayed DMA: the sync callback reads the source before eviction/reuse.
    llama_moe_arena_store c;
    c.init(37, 37, 1);
    const char * pending = nullptr;
    int syncs = 0;
    for (int value = 1; value < 127; ++value) {
        c.upload(value, [&](char * p) { std::memset(p, value, 37); },
            [&](const char * p) { CHECK(pending == nullptr); pending = p; },
            [&] {
                CHECK(pending != nullptr);
                for (int j = 0; j < 37; ++j) { CHECK(pending[j] == value); }
                pending = nullptr;
                ++syncs;
            });
        CHECK(pending == nullptr);
    }
    must_throw([&] {
        c.upload(1000, [](char * p) { std::memset(p, 42, 37); },
            [&](const char * p) { pending = p; throw std::runtime_error("cancel after submit"); },
            [&] { CHECK(pending[36] == 42); pending = nullptr; ++syncs; });
    });
    CHECK(pending == nullptr && syncs == 127);
    std::puts("PASS arena store: bounds, parsing, complete expert bytes, LRU, layers, failed fills, 10000 randomized accesses, delayed DMA and cancellation drain");
}
