#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// Synchronous transport: the scheduler owns CPU work and device copies. No
// pointer escapes a graph execution. begin/finish/cancel require a drained
// scheduler; this is intentionally not a device-coherent mapped mailbox.
class llama_moe_mailbox {
public:
    struct key {
        uint64_t epoch, ubatch;
        int32_t layer;
        std::vector<std::vector<int32_t>> seq;
    };
    void begin(uint64_t epoch, uint64_t ubatch, int32_t layer,
               const std::vector<std::vector<int32_t>> & seq) {
        if (active) { throw std::logic_error("MoE mailbox still active"); }
        request = {epoch, ubatch, layer, seq};
        routes.clear(); published = false; active = true;
    }
    void publish(const std::vector<int32_t> & selected, const int32_t * map, size_t experts, size_t ranks) {
        if (!active || published || !ranks || selected.size() / ranks != request.seq.size() || selected.size() % ranks) {
            throw std::logic_error("invalid MoE mailbox publication");
        }
        std::vector<int32_t> next;
        next.reserve(selected.size());
        for (auto id : selected) {
            if (id < 0 || size_t(id) >= experts) { throw std::out_of_range("MoE mailbox expert"); }
            next.push_back(map[id]);
        }
        routes = std::move(next); published = true;
    }
    bool matches(const int32_t * ids, size_t count) const {
        if (!active || !published || count != routes.size()) { return false; }
        for (size_t i = 0; i < count; ++i) { if (ids[i] != routes[i]) { return false; } }
        return true;
    }
    const key & identity() const { return request; }
    void finish() { active = false; published = false; routes.clear(); }
private:
    key request = {};
    bool active = false, published = false;
    std::vector<int32_t> routes;
};
