// f847: FLASH_ATTN_EXT must not depend on V (or K) of KV cells whose mask is -inf for every query.
// For each GPU device and shape: run the same op twice, the second time with the fully masked cells of
// V (and optionally K) replaced by other finite data (what a freed KV cell holds), and compare bitwise.
// Usage: test-fa-maskv [-d DEV] [-v]   exit 0 = all invariant
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static float dead_scale() { const char * e = getenv("MASKV_SCALE"); return e ? (float) atof(e) : 4.0f; }
static int dead_mode() { const char * e = getenv("MASKV_MODE"); return e ? atoi(e) : 0; } // 0 hole+tail, 1 tail only, 2 hole only

struct cfg {
    int nq; int nkv; int hole; int tail; int n_kv_max; ggml_type tk; ggml_type tv; int mpad; bool kperm;
};

static std::vector<uint8_t> quant(ggml_type t, const std::vector<float> & x, int64_t nrows, int64_t ncols) {
    std::vector<uint8_t> out(ggml_row_size(t, ncols)*nrows);
    if (t == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(x.data(), (ggml_fp16_t *) out.data(), nrows*ncols);
    } else {
        ggml_quantize_chunk(t, x.data(), out.data(), 0, nrows, ncols, nullptr);
    }
    return out;
}

// returns max |a-b| and number of differing floats; -1 on failure
static int run_case(ggml_backend_t be, const cfg & c, bool verbose, int seed) {
    const int D = 256, H = 16, HKV = 2;
    const int nkv = c.nkv;
    // visible cells: [0, nkv - tail) except a hole of size c.hole in the middle; causal over the last nq
    const int n_vis_end = nkv - c.tail;
    const int hole0 = n_vis_end/3, hole1 = hole0 + c.hole;
    std::vector<char> dead(nkv, 0);
    for (int i = 0; i < nkv; ++i) dead[i] = (dead_mode() != 2 && i >= n_vis_end) || (dead_mode() != 1 && i >= hole0 && i < hole1);

    const int mrows = c.mpad ? ((c.nq + c.mpad - 1)/c.mpad)*c.mpad : c.nq;
    std::vector<ggml_fp16_t> mask((size_t) nkv*mrows);
    int max_finite = 0;
    for (int q = 0; q < mrows; ++q) {
        int nf = 0;
        for (int i = 0; i < nkv; ++i) {
            // query q (of nq) is at position n_vis_end - nq + q: it sees live cells up to itself
            const bool vis = !dead[i] && q < c.nq && i <= n_vis_end - c.nq + q;
            mask[(size_t) q*nkv + i] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            nf += vis;
        }
        max_finite = std::max(max_finite, nf);
    }
    const int n_kv_max = c.n_kv_max > 0 ? std::max(c.n_kv_max, max_finite) : 0;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> qf((size_t) D*c.nq*H), kf((size_t) D*nkv*HKV), vf((size_t) D*nkv*HKV);
    for (auto & x : qf) x = nd(rng);
    for (auto & x : kf) x = nd(rng);
    for (auto & x : vf) x = nd(rng);
    std::vector<float> kf2 = kf, vf2 = vf;
    for (int h = 0; h < HKV; ++h) for (int i = 0; i < nkv; ++i) if (dead[i]) {
        for (int d = 0; d < D; ++d) {
            vf2[((size_t) h*nkv + i)*D + d] = dead_scale()*nd(rng);
            kf2[((size_t) h*nkv + i)*D + d] = 4.0f*nd(rng);
        }
    }

    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.nq, H, 1);
    // cache-like layout: [D, HKV, nkv] then permuted to [D, nkv, HKV] (as llama's get_k/get_v views)
    ggml_tensor * kc = c.kperm ? ggml_new_tensor_3d(ctx, c.tk, D, HKV, nkv) : ggml_new_tensor_3d(ctx, c.tk, D, nkv, HKV);
    ggml_tensor * vc = c.kperm ? ggml_new_tensor_3d(ctx, c.tv, D, HKV, nkv) : ggml_new_tensor_3d(ctx, c.tv, D, nkv, HKV);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, mrows, 1, 1);
    ggml_tensor * k = c.kperm ? ggml_permute(ctx, kc, 0, 2, 1, 3) : kc;
    ggml_tensor * v = c.kperm ? ggml_permute(ctx, vc, 0, 2, 1, 3) : vc;
    ggml_tensor * qp = ggml_permute(ctx, ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)), 0, 2, 1, 3);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, qp, k, v, m, 1.0f/16.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return -1; }
    if (!ggml_backend_supports_op(be, out)) { ggml_backend_buffer_free(buf); ggml_free(ctx); return -2; }

    // re-layout [HKV][nkv][D] floats into the cache layout
    auto lay = [&](const std::vector<float> & src) {
        if (!c.kperm) return src;
        std::vector<float> o(src.size());
        for (int h = 0; h < HKV; ++h) for (int i = 0; i < nkv; ++i)
            memcpy(&o[((size_t) i*HKV + h)*D], &src[((size_t) h*nkv + i)*D], D*sizeof(float));
        return o;
    };
    const int64_t krows = (int64_t) nkv*HKV;
    auto kq1 = quant(c.tk, lay(kf), krows, D), kq2 = quant(c.tk, lay(kf2), krows, D);
    auto vq1 = quant(c.tv, lay(vf), krows, D), vq2 = quant(c.tv, lay(vf2), krows, D);
    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));

    const size_t no = ggml_nelements(out);
    std::vector<float> o[4];
    const char * lbl[4] = {"base", "base2", "freedV", "freedKV"};
    for (int r = 0; r < 4; ++r) {
        ggml_backend_tensor_set(kc, (r == 3 ? kq2 : kq1).data(), 0, ggml_nbytes(kc));
        ggml_backend_tensor_set(vc, (r >= 2 ? vq2 : vq1).data(), 0, ggml_nbytes(vc));
        // dirty the output so a skipped write cannot look identical
        std::vector<float> junk(no, (float) (r + 1)*1234.5f);
        ggml_backend_tensor_set(out, junk.data(), 0, no*sizeof(float));
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(buf); ggml_free(ctx); return -3; }
        o[r].resize(no);
        ggml_backend_tensor_get(out, o[r].data(), 0, no*sizeof(float));
    }
    int bad = 0;
    for (int r = 1; r < 4; ++r) {
        size_t ndiff = 0, nnan = 0; double mx = 0;
        for (size_t i = 0; i < no; ++i) {
            if (std::isnan(o[r][i]) != std::isnan(o[0][i])) ++nnan;
            if (memcmp(&o[r][i], &o[0][i], 4) != 0) { ++ndiff; mx = std::max(mx, (double) fabsf(o[r][i] - o[0][i])); }
        }
        if (ndiff || verbose) {
            printf("  %-7s nq=%4d nkv=%5d hole=%3d tail=%4d nkvmax=%4d K=%s V=%s mpad=%d perm=%d : %s ndiff=%zu nan=%zu maxabs=%.3g\n",
                lbl[r], c.nq, nkv, c.hole, c.tail, n_kv_max, ggml_type_name(c.tk), ggml_type_name(c.tv), c.mpad, (int) c.kperm,
                ndiff ? "DIFF" : "ok", ndiff, nnan, mx);
        }
        if (ndiff) bad |= 1 << r;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    int only = -1; bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-d") && i + 1 < argc) only = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) verbose = true;
    }
    ggml_backend_load_all();
    std::vector<cfg> cs;
    const int nqs[]  = {1, 2, 3, 4, 5, 8, 16, 32, 64, 512, 1024};
    const int nkvs[] = {256, 768, 4096, 8448};
    for (int kp = 0; kp < 2; ++kp)
    for (int nq : nqs) for (int nkv : nkvs) {
        if (nq > nkv/2) continue;
        for (int sp = 0; sp < 2; ++sp) {
            const int tail = nkv >= 768 ? 200 : 40;
            cs.push_back({nq, nkv, 37, tail, sp ? 64 : 0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 0, (bool) kp});
        }
        cs.push_back({nq, nkv, 0, 0,   0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 0, (bool) kp});    // dead only in nothing: sanity
        cs.push_back({nq, nkv, 100, 64, 0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 64, (bool) kp});  // padded mask rows
        cs.push_back({nq, nkv, 37, 200 < nkv/2 ? 200 : 40, 0, GGML_TYPE_F16, GGML_TYPE_F16, 0, (bool) kp});
    }
    int total_bad = 0, total = 0, skipped = 0;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (only >= 0 && (int) di != only) continue;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        printf("== device %zu: %s (%s)\n", di, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        int dbad = 0;
        for (size_t i = 0; i < cs.size(); ++i) {
            const int r = run_case(be, cs[i], verbose, 1000 + (int) i);
            if (r < 0) { ++skipped; if (verbose) printf("  skip rc=%d\n", r); continue; }
            ++total;
            if (r) { ++dbad; ++total_bad; }
        }
        printf("== device %zu: %d/%zu cases depend on fully masked cells\n", di, dbad, cs.size());
        ggml_backend_free(be);
    }
    printf("MASKV total=%d bad=%d skipped=%d -> %s\n", total, total_bad, skipped, total_bad ? "FAIL" : "OK");
    return total_bad ? 1 : 0;
}
