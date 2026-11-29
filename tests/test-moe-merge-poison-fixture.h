#pragma once
// The inactive branch can contain NaNs; a routed merge must not evaluate
// hit + miss, and must honor non-contiguous source row strides.
struct test_moe_merge_poison : public test_case {
    llama_moe_mailbox mailbox;
    std::string vars() override { return "poison=1,strided=1"; }
    std::string op_desc(ggml_tensor *) override { return "MOE_HOSTED"; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 272, 4, 3);
        auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 272, 4, 3);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 3);
        auto * expected = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 3);
        ggml_set_name(a, "poison_hit"); ggml_set_name(b, "poison_cpu");
        ggml_set_name(ids, "poison_ids"); ggml_set_name(expected, "poison_expected");
        a = ggml_view_3d(ctx, a, 256, 4, 3, a->nb[1], a->nb[2], 0);
        b = ggml_view_3d(ctx, b, 256, 4, 3, b->nb[1], b->nb[2], 0);
        return ggml_map_custom2(ctx,
            ggml_map_custom3(ctx, a, b, ids, llama_moe_merge_rows, 1, &mailbox),
            expected, test_moe_hosted::oracle, 1, nullptr);
    }
    void initialize_tensors(ggml_context * ctx) override {
        std::vector<int32_t> selected(12), routes(12);
        for (int i = 0; i < 12; ++i) { selected[i] = i%4; routes[i] = i%2 ? i%4 : -1; }
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "poison_ids") { ggml_backend_tensor_set(t, routes.data(), 0, routes.size()*sizeof(int32_t)); }
            if (name == "poison_hit" || name == "poison_cpu" || name == "poison_expected") {
                const int stride = name == "poison_expected" ? 256 : 272;
                std::vector<float> data(12*stride, 987654.0f);
                for (int i = 0; i < 12; ++i) {
                    const bool inactive = (name == "poison_hit" && routes[i] >= 0) || (name == "poison_cpu" && routes[i] < 0);
                    for (int j = 0; j < 256; ++j) { data[i*stride+j] = inactive ? NAN : float(i*256+j); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            }
        }
        const int32_t map[] = {-1, 1, -1, 3};
        mailbox.finish(); mailbox.begin(5, 6, 7, std::vector<std::vector<int32_t>>(3, {9}));
        mailbox.publish(selected, map, 4, 4);
    }
};
