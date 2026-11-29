#pragma once
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

// One worker owns this interpreter. It uses the existing CPU kernels/quant
// traits rather than an approximate dequantizer. Only a single shape is cached,
// bounding scratch RAM independently of the number of layers/verify shapes.
struct llama_moe_async_cpu {
    ggml_backend_t backend = nullptr;
    ggml_threadpool_t threadpool = nullptr;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * x = nullptr, * ids = nullptr, * up = nullptr, * gate = nullptr, * down = nullptr, * out = nullptr;
    ggml_cgraph * graph = nullptr;
    int tokens = 0, used = 0;
    int n_threads_active = 0;
    float clamp = 0;
    ~llama_moe_async_cpu() {
        buffer.reset(); ctx.reset();
        if (backend) { ggml_backend_free(backend); }
        if (threadpool) { ggml_threadpool_free(threadpool); }
    }
    static bool layout(const ggml_tensor * a, const ggml_tensor * b) {
        return a && b && a->type == b->type && ggml_are_same_shape(a,b) &&
               !memcmp(a->nb,b->nb,sizeof(a->nb));
    }
    // Match Avalon c8c2fe64 moe_hosted_default_threads(): count physical cores in
    // the process affinity mask (SMT siblings counted once), cap by cgroup quota,
    // and populate cpumask with one logical CPU per physical core.
    static int default_threads_and_affinity(bool * cpumask_out, size_t cpumask_len, bool & have_mask, int & max_phys_out) {
        have_mask = false;
        const int hw = std::max(1, (int) std::thread::hardware_concurrency());
        max_phys_out = std::max(1, hw / 2);
#if defined(__linux__)
        cpu_set_t mask;
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            std::set<std::string> seen_groups;
            std::vector<int> phys_cpus;
            for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                if (!CPU_ISSET(cpu, &mask)) { continue; }
                std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
                std::string siblings;
                if (std::getline(f, siblings) && !siblings.empty()) {
                    if (seen_groups.insert(siblings).second) {
                        phys_cpus.push_back(cpu);
                    }
                } else {
                    phys_cpus.push_back(cpu);
                }
            }
            if (!phys_cpus.empty()) {
                int n = (int) phys_cpus.size();
                long long quota = -1, period = 0;
                std::ifstream q2("/sys/fs/cgroup/cpu.max");
                std::string q2s;
                if (q2 >> q2s >> period && q2s != "max") {
                    quota = std::atoll(q2s.c_str());
                } else {
                    std::ifstream q1("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), p1("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
                    if (!(q1 >> quota && p1 >> period)) { quota = -1; }
                }
                if (quota > 0 && period > 0) {
                    n = std::min(n, std::max(1, (int) (quota / period)));
                }
                std::memset(cpumask_out, 0, cpumask_len);
                for (int cpu : phys_cpus) {
                    if (cpu >= 0 && (size_t) cpu < cpumask_len) {
                        cpumask_out[cpu] = true;
                        have_mask = true;
                    }
                }
                max_phys_out = n;
                // Default to up to 8 physical cores on node 1, leaving cores for main/DMA/OS.
                return std::min(n, 8);
            }
        }
#endif
        (void) cpumask_out;
        (void) cpumask_len;
        return std::min(max_phys_out, 8);
    }
    void init_backend_if_needed() {
        if (backend) { return; }
        backend = ggml_backend_cpu_init();
        GGML_ASSERT(backend);
        bool cpumask[GGML_MAX_N_THREADS] = {};
        bool have_mask = false;
        int max_phys = 1;
        int def_t = default_threads_and_affinity(cpumask, GGML_MAX_N_THREADS, have_mask, max_phys);
        const char * threads = getenv("LLAMA_MOE_ASYNC_THREADS");
        n_threads_active = threads ? std::max(1, atoi(threads)) : def_t;
        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads_active);
        tpp.poll = 0; // Futex/condvar sleep between layers: zero idle spin
        tpp.paused = false;
        if (have_mask && n_threads_active <= max_phys) {
            std::memcpy(tpp.cpumask, cpumask, sizeof(tpp.cpumask));
            tpp.strict_cpu = true;
        }
        threadpool = ggml_threadpool_new(&tpp);
        GGML_ASSERT(threadpool);
        ggml_backend_cpu_set_n_threads(backend, n_threads_active);
        ggml_backend_cpu_set_threadpool(backend, threadpool);
    }
    void prewarm(const ggml_tensor * wu, const ggml_tensor * wg, const ggml_tensor * wd, float limit, int nu) {
        init_backend_if_needed();
        if (!wu || !wg || !wd || nu <= 0) { return; }
        std::vector<float> zero_x((size_t) wu->ne[0], 0.0f);
        std::vector<int32_t> routes((size_t) nu, 0);
        std::vector<uint8_t> mask((size_t) nu, 0);
        mask[0] = 1; // touch one expert with zero input to wake threadpool and allocate nt=1 graph
        compute_graph(wu, wg, wd, limit, zero_x.data(), routes.data(), mask.data(), 1, nu);
    }
    std::vector<float> x_compact;
    std::vector<int32_t> r_compact;
    std::vector<uint8_t> m_compact;
    std::vector<int> tok_map;
    void compute_graph(const ggml_tensor * wu, const ggml_tensor * wg, const ggml_tensor * wd,
                       float limit, const float * input, const int32_t * routes, const uint8_t * mask,
                       int nt, int nu) {
        if (!ctx || tokens != nt || used != nu || clamp != limit ||
            !layout(up,wu) || !layout(gate,wg) || !layout(down,wd)) {
            buffer.reset(); ctx.reset();
            ggml_init_params params = { ggml_tensor_overhead()*64 + ggml_graph_overhead_custom(128,false), nullptr, true };
            ctx.reset(ggml_init(params)); GGML_ASSERT(ctx);
            auto weight = [&](const ggml_tensor * w) {
                ggml_tensor * t = ggml_dup_tensor(ctx.get(),w);
                memcpy(t->nb,w->nb,sizeof(t->nb)); t->data=w->data; t->buffer=w->buffer;
                return t;
            };
            up=weight(wu); gate=weight(wg); down=weight(wd);
            x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,wu->ne[0],1,nt);
            ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,nu,nt);
            auto * u=ggml_mul_mat_id(ctx.get(),up,x,ids);
            auto * g=ggml_mul_mat_id(ctx.get(),gate,x,ids);
            ggml_tensor * act;
            if (limit > 1e-6f) {
                u=ggml_clamp(ctx.get(),u,-limit,limit);
                g=ggml_clamp(ctx.get(),ggml_silu(ctx.get(),g),-INFINITY,limit);
                act=ggml_mul(ctx.get(),g,u);
            } else { act=ggml_swiglu_split(ctx.get(),g,u); }
            out=ggml_mul_mat_id(ctx.get(),down,act,ids);
            graph=ggml_new_graph_custom(ctx.get(),128,false);
            ggml_build_forward_expand(graph,out);
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));
            GGML_ASSERT(buffer);
            tokens=nt; used=nu; clamp=limit;
        }
        up->data=wu->data; up->buffer=wu->buffer;
        gate->data=wg->data; gate->buffer=wg->buffer;
        down->data=wd->data; down->buffer=wd->buffer;
        std::memcpy(x->data,input,ggml_nbytes(x));
        auto * selected = (int32_t *) ids->data;
        for (int i=0; i<nt*nu; ++i) { selected[i]=mask[i] ? routes[i] : -1; }
        GGML_ASSERT(ggml_backend_graph_compute(backend,graph) == GGML_STATUS_SUCCESS);
    }
    void compute(const ggml_tensor * wu, const ggml_tensor * wg, const ggml_tensor * wd,
                 float limit, const float * input, const int32_t * routes, const uint8_t * mask,
                 int nt, int nu, float * output) {
        init_backend_if_needed();
        const int embd = (int) wu->ne[0];
        tok_map.assign(nt, -1);
        int nt_act = 0;
        int max_m = 0;
        for (int t = 0; t < nt; ++t) {
            int c = 0;
            for (int k = 0; k < nu; ++k) {
                if (mask[t * nu + k]) { ++c; }
            }
            if (c > 0) {
                tok_map[t] = nt_act++;
                if (c > max_m) { max_m = c; }
            }
        }
        if (nt_act == 0) { return; } // merge never reads inactive rows
        if (nt_act == nt && max_m == nu) {
            compute_graph(wu, wg, wd, limit, input, routes, mask, nt, nu);
            const float * src_out = (const float *) out->data;
            for (int i = 0; i < nt * nu; ++i) {
                if (mask[i]) {
                    std::memcpy(output + (size_t) i * embd, src_out + (size_t) i * embd, (size_t) embd * sizeof(float));
                }
            }
            return;
        }
        x_compact.resize((size_t) nt_act * embd);
        r_compact.assign((size_t) nt_act * max_m, 0);
        m_compact.assign((size_t) nt_act * max_m, 0);
        for (int t = 0; t < nt; ++t) {
            const int ta = tok_map[t];
            if (ta < 0) { continue; }
            std::memcpy(x_compact.data() + (size_t) ta * embd, input + (size_t) t * embd, (size_t) embd * sizeof(float));
            int idx = 0;
            for (int k = 0; k < nu; ++k) {
                if (mask[t * nu + k]) {
                    r_compact[ta * max_m + idx] = routes[t * nu + k];
                    m_compact[ta * max_m + idx] = 1;
                    ++idx;
                }
            }
        }
        compute_graph(wu, wg, wd, limit, x_compact.data(), r_compact.data(), m_compact.data(), nt_act, max_m);
        const float * src_out = (const float *) out->data;
        for (int t = 0; t < nt; ++t) {
            const int ta = tok_map[t];
            if (ta < 0) { continue; }
            int idx = 0;
            for (int k = 0; k < nu; ++k) {
                if (mask[t * nu + k]) {
                    std::memcpy(output + (size_t) (t * nu + k) * embd,
                                src_out + (size_t) (ta * max_m + idx) * embd,
                                (size_t) embd * sizeof(float));
                    ++idx;
                }
            }
        }
    }
};
