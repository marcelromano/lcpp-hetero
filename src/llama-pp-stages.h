#pragma once

#include "llama.h"

#include <atomic>
#include <functional>
#include <memory>
#include <vector>

// Internal CPU runner. One instance owns one logical slot. Call from one coordinator;
// only the cancellation flag may be changed concurrently. The model outlives the slot.
class llama_pp_stages {
public:
    using logits = std::vector<float>;
    using ubatch = std::vector<llama_token>;
    using result = std::vector<logits>;

    llama_pp_stages(llama_model &, llama_context_params, unsigned cut, unsigned depth, bool disable_mtp);
    ~llama_pp_stages();

    // Transactional: returns false on cancellation; no outputs published until drain.
    // after_head is a coordinator-side observation hook (not run on the tail worker).
    bool prefill(const std::vector<ubatch> &, const std::atomic<bool> & cancel,
                 result &, const std::function<void(unsigned)> & after_head = {});
    void from_normal(llama_context &);
    void to_normal(llama_context &);
    void save();   // private rewind point
    void rewind(); // restore private rewind point, or an empty slot if none
    void reset();  // discard all history, including the rewind point
    llama_pos position() const;

private:
    struct impl;
    std::unique_ptr<impl> p;
};
