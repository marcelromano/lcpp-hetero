#pragma once
#include "../src/llama-moe-merge.h"

// Whole routed FFN, with an independent unmasked graph as numerical oracle.
struct test_moe_hosted : public test_case {
    ggml_type type;
    int tokens, misses;
    bool fused_gate_up;
    llama_moe_mailbox mailbox;
    test_moe_hosted(ggml_type type, int tokens, int misses, bool fused)
        : type(type), tokens(tokens), misses(misses), fused_gate_up(fused) {}
    std::string vars() override { return VARS_TO_STR4(type, tokens, misses, fused_gate_up); }
    std::string op_desc(ggml_tensor *) override { return "MOE_HOSTED"; }
    static void oracle(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void *) {
        GGML_ASSERT(ith == 0 && nth == 1 && ggml_is_contiguous(a) && ggml_is_contiguous(b));
        const auto * x = static_cast<const float *>(a->data);
        const auto * y = static_cast<const float *>(b->data);
        for (int64_t i = 0; i < ggml_nelements(a); ++i) {
            GGML_ASSERT(std::isfinite(x[i]) && std::isfinite(y[i]));
            GGML_ASSERT(std::fabs(x[i] - y[i]) <= 1e-4f*(1.0f + std::fabs(y[i])));
        }
        memcpy(dst->data, a->data, ggml_nbytes(a));
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, tokens);
        auto * gate = ggml_new_tensor_3d(ctx, type, 256, fused_gate_up ? 512 : 256, 4);
        auto * up = fused_gate_up ? nullptr : ggml_new_tensor_3d(ctx, type, 256, 256, 4);
        auto * down = ggml_new_tensor_3d(ctx, type, 256, 256, 4);
        auto * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fused_gate_up ? 512 : 256, 4);
        auto * selected = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, tokens);
        auto * hit_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, tokens);
        auto * cpu_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, tokens);
        ggml_set_name(selected, "hosted_selected"); ggml_set_name(hit_ids, "hosted_hits"); ggml_set_name(cpu_ids, "hosted_cpu");
        auto branch = [&](ggml_tensor * ids) {
            auto * g = ggml_add_id(ctx, ggml_mul_mat_id(ctx, gate, input, ids), bias, selected);
            ggml_tensor * u;
            if (fused_gate_up) {
                u = ggml_view_3d(ctx, g, 256, 4, tokens, g->nb[1], g->nb[2], 256*sizeof(float));
                g = ggml_view_3d(ctx, g, 256, 4, tokens, g->nb[1], g->nb[2], 0);
            } else {
                u = ggml_mul_mat_id(ctx, up, input, ids);
            }
            return ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, g, u), ids);
        };
        auto * merged = ggml_map_custom3(ctx, branch(hit_ids), branch(cpu_ids), cpu_ids, llama_moe_merge_rows, 1, &mailbox);
        auto * full = branch(selected);
        merged = ggml_map_custom2(ctx, merged, full, oracle, 1, nullptr);
        auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, tokens);
        auto reduce = [&](ggml_tensor * x) {
            x = ggml_mul(ctx, x, weights);
            auto * sum = ggml_view_2d(ctx, x, 256, tokens, x->nb[2], 0);
            for (int rank = 1; rank < 4; ++rank) {
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, x, 256, tokens, x->nb[2], rank*x->nb[1]));
            }
            return ggml_cont(ctx, sum);
        };
        return ggml_map_custom2(ctx, reduce(merged), reduce(full), oracle, 1, nullptr);
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        std::vector<int32_t> ids(4*tokens), hits(ids.size()), cpu(ids.size());
        int32_t map[4];
        for (int e = 0; e < 4; ++e) { map[e] = e < misses ? e : -1; }
        for (int token = 0; token < tokens; ++token) {
            for (int rank = 0; rank < 4; ++rank) {
                const int i = token*4 + rank, e = (token + rank/2) % 4;
                ids[i] = e; hits[i] = e < misses ? -1 : e; cpu[i] = map[e];
            }
        }
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            const auto * data = name == "hosted_selected" ? &ids : name == "hosted_hits" ? &hits : name == "hosted_cpu" ? &cpu : nullptr;
            if (data) { ggml_backend_tensor_set(t, data->data(), 0, data->size()*sizeof(int32_t)); }
        }
        mailbox.finish();
        mailbox.begin(1, 1, 0, std::vector<std::vector<int32_t>>(tokens, {7, 11}));
        mailbox.publish(ids, map, 4, 4);
    }
};
