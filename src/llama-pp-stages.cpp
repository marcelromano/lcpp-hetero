#include "llama-pp-stages.h"
#include "llama-context.h"
#include "llama-model.h"
#include "llama-memory-hybrid.h"
#include "llama-io.h"

#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using bytes = std::vector<uint8_t>;
using section = llama_state_section;

void require(bool cond, const char * msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct writer final : llama_io_write_i {
    struct mark { llama_state_section kind; unsigned layer; size_t offset; };
    bytes payload;
    std::vector<mark> marks;
    void write(const void * src, size_t n) override {
        auto b = static_cast<const uint8_t *>(src);
        payload.insert(payload.end(), b, b + n);
    }
    void write_tensor(ggml_tensor * t, size_t offset, size_t n) override {
        size_t pos = payload.size();
        payload.resize(pos+n);
        ggml_backend_tensor_get(t, payload.data()+pos, offset, n);
    }
    size_t n_bytes() override { return payload.size(); }
    void section(llama_state_section s, uint32_t l) override { marks.push_back({s, l, payload.size()}); }
};

struct reader final : llama_io_read_i {
    const bytes & data;
    size_t offset = 0;
    const bool dry;
    reader(const bytes & data, bool dry) : data(data), dry(dry) {}
    bool validation_only() const override { return dry; }
    const uint8_t * take(size_t n) {
        require(n <= data.size() - offset, "truncated hybrid state");
        const auto * ptr = data.data() + offset;
        offset += n;
        return ptr;
    }
    void read(void * dst, size_t n) override { std::memcpy(dst, take(n), n); }
    void read_tensor(ggml_tensor * t, size_t off, size_t n) override {
        auto ptr = take(n);
        if (!dry) ggml_backend_tensor_set(t, ptr, off, n);
    }
    size_t n_bytes() override { return offset; }
};

struct layout {
    bytes kv_header, recurrent_header;
    struct layer { section kind; unsigned id; bytes data; };
    std::vector<layer> layers;
    std::vector<size_t> token_offsets;
    size_t count_offset = std::numeric_limits<size_t>::max();
};

layout read_layout(llama_context & ctx) {
    llama_synchronize(&ctx);
    writer io;
    ctx.get_memory()->state_write(io, 0, 0);
    io.section(section::end, 0);
    layout out;
    size_t kv_streams = 0;
    auto slice = [&](size_t a, size_t b) { return bytes(io.payload.begin()+a, io.payload.begin()+b); };
    for (size_t i = 0; i < io.marks.size(); ++i) {
        const auto m = io.marks[i];
        if (m.kind == section::kv) ++kv_streams;
        if (m.kind == section::kv_text_token) {
            out.token_offsets.push_back(m.offset + m.layer);
            continue;
        }
        if (m.kind == section::k && m.layer == UINT32_MAX) out.count_offset = m.offset;
        if (m.kind == section::k && m.layer == 0) out.kv_header = slice(0, m.offset);
        if (m.kind == section::recurrent && out.kv_header.empty()) out.kv_header = slice(0, m.offset);
        if (m.kind == section::r && m.layer == 0) {
            for (size_t j = i; j > 0; --j) {
                if (io.marks[j-1].kind != section::recurrent) continue;
                out.recurrent_header = slice(io.marks[j-1].offset, m.offset);
                break;
            }
        }
        if (m.layer && m.layer != UINT32_MAX) out.layers.push_back({m.kind, m.layer-1, slice(m.offset, io.marks.at(i+1).offset)});
    }
    uint32_t streams = 0;
    require(out.kv_header.size() >= sizeof(streams) && !out.recurrent_header.empty() && kv_streams == 1,
            "C1 needs canonical hybrid state");
    std::memcpy(&streams, out.kv_header.data(), sizeof(streams));
    require(streams == 1, "C1 needs one KV stream per slot");
    return out;
}

// Preserve metadata and exact serializer order: all K, all V, all R, all S.
// Only the local KV layer count differs between split and contiguous layouts.
bytes encode(const layout & a, const layout * b, unsigned first, unsigned end) {
    auto out = a.kv_header;
    auto selected = [=](const layout::layer & l) { return l.id >= first && l.id < end; };
    uint32_t keys = 0;
    auto count = [&](const layout & x) {
        for (const auto & l : x.layers) if (l.kind == section::k && selected(l)) ++keys;
    };
    count(a);
    if (b) {
        count(*b);
        auto other = b->kv_header;
        require(a.count_offset == b->count_offset && out.size() == other.size(), "KV shape differs between stages");
        if (a.count_offset != std::numeric_limits<size_t>::max()) {
            std::memcpy(other.data()+a.count_offset, out.data()+a.count_offset, sizeof(keys));
        }
        // B receives embeddings, so newly added B cells have no original text token ID.
        // Keep A's IDs in the canonical blob; still compare positions and other metadata.
        require(a.token_offsets == b->token_offsets, "KV cell layout differs between stages");
        for (auto offset : a.token_offsets) {
            require(offset <= other.size() && sizeof(llama_token) <= other.size()-offset, "invalid token offset");
            std::memcpy(other.data()+offset, out.data()+offset, sizeof(llama_token));
        }
        require(out == other && a.recurrent_header == b->recurrent_header, "positions or layouts differ between stages");
    }
    if (a.count_offset != std::numeric_limits<size_t>::max()) std::memcpy(out.data()+a.count_offset, &keys, sizeof(keys));
    for (auto kind : {section::k, section::v, section::r, section::s}) {
        if (kind == section::r) out.insert(out.end(), a.recurrent_header.begin(), a.recurrent_header.end());
        auto append = [&](const layout & x) {
            for (const auto & l : x.layers) if (l.kind == kind && selected(l)) out.insert(out.end(), l.data.begin(), l.data.end());
        };
        append(a);
        if (b) append(*b);
    }
    return out;
}

void apply(llama_context & ctx, const bytes & payload, bool dry) {
    reader io(payload, dry);
    ctx.get_memory()->state_read(io, 0, 0);
    require(io.offset == payload.size(), "state has trailing bytes");
}

void clear(llama_context & ctx) {
    llama_synchronize(&ctx);
    require(ctx.get_memory()->seq_rm(0, -1, -1), "slot could not be cleared");
}

void compatible(const llama_context & expected, const llama_context & normal) {
    const auto & a = expected.get_cparams();
    const auto & b = normal.get_cparams();
    require(&expected.get_model() == &normal.get_model() && !b.c0_pp_cut && b.n_seq_max == 1 &&
            b.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !b.embeddings_nextn && !b.embeddings_nextn_dev &&
            b.n_ctx == a.n_ctx && b.n_ctx_seq == a.n_ctx_seq && b.flash_attn == a.flash_attn &&
            b.kv_unified == a.kv_unified && b.causal_attn == a.causal_attn && !b.n_rs_seq &&
            b.rope_scaling_type == a.rope_scaling_type && b.rope_freq_base == a.rope_freq_base &&
            b.rope_freq_scale == a.rope_freq_scale && b.n_ctx_orig_yarn == a.n_ctx_orig_yarn &&
            b.yarn_ext_factor == a.yarn_ext_factor && b.yarn_attn_factor == a.yarn_attn_factor &&
            b.yarn_beta_fast == a.yarn_beta_fast && b.yarn_beta_slow == a.yarn_beta_slow,
            "incompatible normal context or MTP enabled");
    auto * ma = dynamic_cast<llama_memory_hybrid *>(expected.get_memory());
    auto * mb = dynamic_cast<llama_memory_hybrid *>(normal.get_memory());
    require(ma && mb && ma->get_mem_attn()->type_k() == mb->get_mem_attn()->type_k() &&
            ma->get_mem_attn()->type_v() == mb->get_mem_attn()->type_v(), "incompatible hybrid KV types");
}
} // namespace

struct llama_pp_stages::impl {
    struct snapshot { bytes a, b; llama_pos pos = 0; };
    llama_model & model;
    unsigned cut, depth;
    std::unique_ptr<llama_context> a, b;
    snapshot saved;
    llama_pos pos = 0;
    bool busy = false;

    impl(llama_model & model, llama_context_params cp, unsigned cut, unsigned depth, bool disable_mtp)
        : model(model), cut(cut), depth(depth) {
        require(disable_mtp, "C1 requires explicit --no-mtp");
        require(cut && (depth == 1 || depth == 2), "invalid C1 cut/depth");
        require(cp.n_seq_max == 1 && !cp.n_rs_seq && !cp.abort_callback && !cp.cb_eval &&
                !cp.embeddings && !cp.moe_cache_size, "unsupported C1 slot configuration");
        b = std::make_unique<llama_context>(model, cp, cut, true);
        cp.embeddings = true;
        a = std::make_unique<llama_context>(model, cp, cut, false);
    }

    void idle() const { require(!busy, "C1 slot busy"); }
    snapshot capture() {
        if (!pos) return {};
        auto x = read_layout(*a), y = read_layout(*b);
        return {encode(x, nullptr, 0, cut), encode(y, nullptr, cut, model.hparams.n_layer()), pos};
    }

    void load(const snapshot & s) {
        if (s.pos) {
            apply(*a, s.a, true);
            apply(*b, s.b, true);
        }
        clear(*a);
        clear(*b);
        pos = 0;
        try {
            if (s.pos) {
                apply(*a, s.a, false);
                apply(*b, s.b, false);
            }
            pos = s.pos;
        } catch (...) {
            clear(*a);
            clear(*b);
            throw;
        }
    }

    logits eval(const ubatch & input, llama_pos start, const logits * boundary = nullptr) {
        std::vector<llama_token> ids(input);
        const int n = ids.size();
        std::vector<llama_pos> pos(4*n);
        std::vector<int8_t> out(n, 1);
        const bool flip = model.hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_ZYXT;
        for (int i = 0; i < n; ++i) {
            auto p = start + i;
            pos[i] = boundary && flip ? 0 : p;
            if (boundary) {
                pos[n+i] = pos[2*n+i] = p;
                pos[3*n+i] = flip ? p : 0;
            }
        }
        // batch embd is non-const in the C API; decode reads but does not mutate it.
        llama_batch batch{n, boundary ? nullptr : ids.data(), boundary ? const_cast<float *>(boundary->data()) : nullptr,
                          pos.data(), nullptr, nullptr, out.data()};
        auto * ctx = boundary ? b.get() : a.get();
        const int rc = llama_decode(ctx, batch);
        llama_synchronize(ctx); // fence the producer/consumer before any unwind or reuse
        require(rc == 0, "stage decode failed");
        const float * data = boundary ? llama_get_logits(ctx) : llama_get_embeddings(ctx);
        require(data != nullptr, "stage output missing");
        const int width = boundary ? llama_vocab_n_tokens(llama_model_get_vocab(&model)) : llama_model_n_embd(&model);
        return logits(data, data + n*size_t(width));
    }
};

llama_pp_stages::llama_pp_stages(llama_model & m, llama_context_params cp, unsigned cut, unsigned depth, bool no_mtp)
    : p(new impl(m, cp, cut, depth, no_mtp)) {}
llama_pp_stages::~llama_pp_stages() = default;

llama_pos llama_pp_stages::position() const { return p->pos; }
void llama_pp_stages::save() { p->idle(); p->saved = p->capture(); }
void llama_pp_stages::rewind() { p->idle(); p->load(p->saved); }
void llama_pp_stages::reset() { p->idle(); p->load({}); p->saved = {}; }

void llama_pp_stages::from_normal(llama_context & ctx) {
    p->idle();
    compatible(*p->b, ctx);
    auto state = read_layout(ctx);
    auto max = ctx.get_memory()->seq_pos_max(0);
    p->load({encode(state, nullptr, 0, p->cut), encode(state, nullptr, p->cut, p->model.hparams.n_layer()), max+1});
    p->saved = {};
}

void llama_pp_stages::to_normal(llama_context & ctx) {
    p->idle();
    compatible(*p->b, ctx);
    llama_synchronize(&ctx);
    if (!p->pos) { clear(ctx); return; }
    auto a = read_layout(*p->a), b = read_layout(*p->b);
    auto state = encode(a, &b, 0, p->model.hparams.n_layer());
    apply(ctx, state, true);
    clear(ctx);
    try { apply(ctx, state, false); } catch (...) { clear(ctx); throw; }
}

bool llama_pp_stages::prefill(const std::vector<ubatch> & batches, const std::atomic<bool> & cancel,
                            result & outputs, const std::function<void(unsigned)> & after_head) {
    p->idle();
    if (cancel.load()) return false;
    std::vector<llama_pos> starts;
    auto next = p->pos;
    const auto & cp = p->b->get_cparams();
    for (const auto & u : batches) {
        require(next >= 0 && unsigned(next) <= cp.n_ctx_seq && u.size() <= cp.n_ctx_seq - unsigned(next) &&
                u.size() > 1 && u.size() <= cp.n_ubatch && u.size() <= cp.n_batch, "invalid PP ubatch");
        starts.push_back(next);
        next += u.size();
    }
    auto prior = p->capture();
    p->busy = true;
    struct release { bool & busy; ~release() { busy = false; } } unlock{p->busy};
    struct cancelled {};
    auto check = [&] { if (cancel.load()) throw cancelled{}; };
    try {
        result pending;
        logits previous;
        for (size_t i = 0; i < batches.size(); ++i) {
            check();
            std::future<logits> tail;
            if (p->depth == 2 && i) {
                tail = std::async(std::launch::async, [&] { return p->eval(batches[i-1], starts[i-1], &previous); });
            }
            auto h = p->eval(batches[i], starts[i]);
            if (after_head) after_head(i);
            check();
            if (tail.valid()) pending.push_back(tail.get());
            previous = std::move(h);
            if (p->depth == 1) pending.push_back(p->eval(batches[i], starts[i], &previous));
        }
        if (p->depth == 2 && !batches.empty()) {
            pending.push_back(p->eval(batches.back(), starts.back(), &previous));
        }
        check();
        // No work or outstanding transfers survive publication.
        outputs.swap(pending);
        p->pos = next;
        return true;
    } catch (const cancelled &) {
        p->load(prior);
        return false;
    } catch (...) {
        p->load(prior);
        throw;
    }
}
