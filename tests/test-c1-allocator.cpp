#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>
static void check(bool b, const char * m) { if (!b) throw std::runtime_error(m); }
struct graph {
    ggml_context * ctx;
    ggml_cgraph * gf;
    ggml_tensor * input;
    graph(int n) {
        ggml_init_params p = {1 << 20, nullptr, true};
        ctx = ggml_init(p); check(ctx, "context");
        input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_input(input);
        gf = ggml_new_graph(ctx);
        auto out = ggml_add(ctx, input, input);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
    }
    ~graph() { ggml_free(ctx); }
};
static void bind(ggml_gallocr_t a, graph & g) {
    check(ggml_gallocr_reserve(a, g.gf), "reserve");
    check(ggml_gallocr_alloc_graph(a, g.gf), "allocate");
}
static void bytes(graph & g) {
    std::vector<float> in(ggml_nelements(g.input), 123.25f), out(in.size());
    ggml_backend_tensor_set(g.input, in.data(), 0, in.size()*sizeof(float));
    ggml_backend_tensor_get(g.input, out.data(), 0, out.size()*sizeof(float));
    check(in == out, "rebound tensor data");
}
int main() {
  try {
    for (bool owner_first : {false, true}) {
        auto owner = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        graph small(16), large(4096), larger(16384);
        bind(owner, small);
        auto child = ggml_gallocr_new_shared_buffer(owner, 0);
        const auto epoch = ggml_gallocr_get_buffer_epoch(owner);
        bind(child, large);
        check(ggml_gallocr_get_buffer_epoch(owner) > epoch, "owner epoch after borrower growth");
        check(ggml_gallocr_get_buffer_size(owner,0) == ggml_gallocr_get_buffer_size(child,0), "shared producer size");
        check(ggml_gallocr_rebind_graph(owner,small.gf), "owner rebind"); bytes(small);
        const auto child_epoch = ggml_gallocr_get_buffer_epoch(child);
        bind(owner, larger);
        check(ggml_gallocr_get_buffer_epoch(child) > child_epoch, "borrower epoch after owner growth");
        check(ggml_gallocr_rebind_graph(child,large.gf), "borrower rebind"); bytes(large);
        if (owner_first) {
            ggml_gallocr_free(owner);
            check(ggml_gallocr_rebind_graph(child,large.gf), "borrower outlives owner"); bytes(large);
            ggml_gallocr_free(child);
        } else {
            ggml_gallocr_free(child);
            check(ggml_gallocr_rebind_graph(owner,larger.gf), "owner outlives borrower"); bytes(larger);
            ggml_gallocr_free(owner);
        }
        std::printf("PASS C1 producer allocator growth/epochs/rebind/free owner_first=%d\n", int(owner_first));
    }
    return 0;
  } catch (const std::exception & e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
