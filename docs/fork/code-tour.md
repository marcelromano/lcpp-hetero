# Code tour: where the delta lives

A guided walk through the fork's changes, with pointers. All paths and line
numbers refer to the `series/qwen4-hip` snapshot `550dc768f`; the upstream base
is `7a7142b20`. The delta is 158 files, +24533/-683 (102 modified, 56 added) -
`git diff --numstat/--name-status 7a7142b20 550dc768f`.

The tour is ordered from the GPU upward: kernels, then the backend/dispatch
layer, then the context and memory, then the server and common code, then tests
and scripts.

## 1. Where the rules are

| What | Pointer | What you see |
|---|---|---|
| One switch rule for all glue fusions | `ggml/include/ggml-glue.h:34-75` | `ggml_glue_env_flag`, `ggml_glue_cola_mask`, `ggml_glue_switch`, `ggml_glue_switch_compiled_in` |
| Legacy bit values | `ggml/include/ggml-glue.h:25-33` | 1 gates, 2 norm+q8_1, 4 conv/IKCS, 8 gnorm, 16 swiglu, 32 sigmoid, 64 add+norm, 128 rollback |
| Production default `0xff` | `ggml/include/ggml-glue.h:44-47` | unset mask = all bits on; `0` = kill switch |
| Which `GGML_EXP_*` macros exist | `ggml/src/ggml-cuda/` and `ggml/include/` | 19 `#define`s for 50 complete names (51 regex tokens, 2 concatenation prefixes; see [build.md](build.md) and section 11) |

## 2. MMVQ / MoE / quantization

Start at the architecture table, then follow the GCN2 block.

| What | Pointer | What you see |
|---|---|---|
| Per-architecture MMVQ parameters | `ggml/src/ggml-cuda/mmvq.cu:117-158` | `RDNA*`/`GCN`/`CDNA`/`__gfx906__` selection; gfx906 maps to VEGA20 |
| GCN2 block (wave64, gfx906) | `ggml/src/ggml-cuda/mmvq.cu:1199-2700` | guarded by `#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)`; nothing compiles without the macro |
| Design comment | `mmvq.cu:1201-1209` | lane packing `64/lanes_per_row`, DPP row ops, `ds_swizzle xor16`, `v_readlane`; states that the reduction order changes |
| `lanes_per_row` log2 with fallback | `mmvq.cu:1237-1247` | non-power-of-two returns 6 |
| DPP reduction | `mmvq.cu:1282-1286` (default order; `:1275-1279` for `upstream_order`) | `quad_perm` (`0xB1`, `0x4E`), `row_half_mirror` (`0x141`), `row_mirror` (`0x140`) |
| `ds_swizzle` xor16 | `mmvq.cu:1289` (default order; `:1272` for `upstream_order`) | `0x401F` swizzle |
| `v_readlane` | `mmvq.cu:1292-1293` | `__builtin_amdgcn_readlane`, reads lanes 0 and 32 |
| V2 variant mask | `mmvq.cu:2263-2268` | `GGML_MMVQ_GCN2_V2`, default `0xFF` |
| V2 blocks per column | `mmvq.cu:2271-2276` | default `GGML_EXP_MMVQ_GCN2_V2_BPC`, defined `0` at `:1351` |
| V2 defined macros | `mmvq.cu:1348,1351,1354` | `_RPL` 2, `_BPC` 0, `_WPE` 0 |
| GCN2 main switch | `mmvq.cu:2426-2430` | on unless `0` |
| i-quant multi-column lock | `mmvq.cu:2387-2391`, `2447-2452` | `GGML_MMVQ_GCN2_MULTI`; `=0` selects the upstream multi-column |
| Q6_K switch and multi | `mmvq.cu:2517-2525` | `_Q6K` on by default, `_Q6K_MULTI` off |
| Q6_K exclusions | `mmvq.cu:2466-2505` | `COLSxROWS` list, `2048x32` always excluded |
| Debug trace | `mmvq.cu:2531-2535` | one line per type/shape, cap 64 |
| IQ3_S / MoE multi re-open | `mmvq.cu:2936-2940`, `2968-2972` | opt-in |

Ring (CUDA only):

| What | Pointer | What you see |
|---|---|---|
| Ring guard | `ggml/src/ggml-cuda/mmvq.cu:2702` | `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` |
| Contiguous ring switch | `mmvq.cu:2703-2709` | `GGML_CUDA_MMVQ_CONTIG_RING`, on unless `0`; requires NVIDIA + Ampere |
| Padded ring switch | `mmvq.cu:3404-3411` | `GGML_CUDA_MMVQ_RING_PADDED`, on unless `0` |
| Ring kernel | `ggml/src/ggml-cuda/mmvq-ring.cuh` | device-side ring copy |
| Shared policy and tail size | `ggml/src/ggml-cuda/mmvq-ring-policy.h:3-15` | `GGML_CUDA_MMVQ_RING_TAIL = 15` bytes |
| Tail reservation in the allocator | `ggml/src/ggml-cuda/ggml-cuda.cu:1589-1597` | the ring copies the last 16 B chunk whole, so the allocation reserves the tail |

MMQ:

| What | Pointer | What you see |
|---|---|---|
| MoE J knob | `ggml/src/ggml-cuda/mmq.cu:266-276` | HIP only, default 16, `cc == VEGA20`, `0 < J <= 64` |
| GCN MMQ selector | `mmq.cu:278-296` | `GGML_HIP_MMQ_P906`, J=48 / 256 threads; the comment explains the [24,48] range |
| Vector dot products | `ggml/src/ggml-cuda/vecdotq.cuh` (+909 lines) | new quantized dot implementations used by the paths above |

## 3. Flash Attention

| What | Pointer | What you see |
|---|---|---|
| Low-cost vec kernel | `ggml/src/ggml-cuda/fattn-vec-lc.cuh` (new) | HIP-only body: `#if defined(GGML_EXP_FA_LC) && defined(GGML_USE_HIP)` at `:15` |
| Its knobs | `fattn-vec-lc.cuh:519-534` | `GGML_FA_LC` on by default; `MIN_KV` 512, `MAX_TOK` 8, `BPC` 2 |
| gfx906 kernel | `ggml/src/ggml-cuda/fattn-p906k.cu` (new) | `GGML_HIP_FA_P906` at `:398`; HIP guard `:20-392` |
| B4 dispatcher | `ggml/src/ggml-cuda/fattn-b4.cu` (new) | `GGML_FA_B4` exactly `1` at `:28`; it includes vec-lc on HIP and pi8v2/KVQ on CUDA at `:7-16` |
| pi8v2 kernel | `ggml/src/ggml-cuda/fattn-pi8v2.cuh` (new) | tuning knobs `:954-957`, `978`, `1053-1054`, `1083-1091`, `1141` |
| KVQ/GQA kernel | `ggml/src/ggml-cuda/fattn-kvq-gqa.cuh` (new) | tuning knobs `:450-452`, `486`, `537`, `549`, `592`; CUDA-only, sm80+ (`__CUDA_ARCH__ >= 800`) `#if` at `:31` |
| Dispatch | `ggml/src/ggml-cuda/fattn.cu` | `GGML_CUDA_FA_TRACE` at `:940-944` |

## 4. Glue fusions, GDN and convolution state

| What | Pointer | What you see |
|---|---|---|
| Gates matcher | `ggml/src/ggml-cuda/fusion.cu:2061-2168` | `GGML_CUDA_GLUE_COLA` (`:2068`), `GGML_COLA_GATES_SLOTS2` (`:2112`) |
| IKCS replay matcher | `fusion.cu:2170-2284` | `GGML_CUDA_GLUE_IKCS` (`:2185`), debug (`:2172`) |
| IKCS replay2 matcher | `fusion.cu:2286-2416` | `GGML_CUDA_GLUE_IKCS2` (`:2291`) |
| L2-pair matcher | `fusion.cu:2418-2463` | compiled-in switch and `GGML_CUDA_SSM_CONV_L2` (`:2429-2430`) |
| Guarded glue call site | `fusion.cu:2465-2473` | call to `ggml_cuda_try_glue_state_chain` only under `GGML_EXP_COLA` |
| State-chain kernels | `ggml/src/ggml-cuda/glue-extra.cu` (new, +1229) | kernel body under `#ifdef GGML_EXP_COLA` (`:16-1229`) |
| Unified glue switches | `glue-extra.cu:82-87` | `GGML_CUDA_GLUE_COLA_*` / `_IKCS_CF*` mapped to legacy bits |
| Temporary-activation fusion | `glue-extra.cu:381` | `GGML_IKCS_TMP`, on unless `0` |
| IKCS debug | `glue-extra.cu:129` | `GGML_IKCS_DEBUG` |
| COLA q8 kernels | `ggml/src/ggml-cuda/cola-q8.cu` (new) | body under `#ifdef GGML_EXP_COLA` (`:9-405`); `GGML_COLA_RMSBS` at `:144` |
| Gates kernel | `ggml/src/ggml-cuda/cola-gates.cu` (new) | always compiled |
| Channel-first conv kernel | `ggml/src/ggml-cuda/ikcs-cf.cu` (new) | `#ifdef GGML_EXP_COLA` at `:8-189` |
| GDN tensor-core v2 | `ggml/src/ggml-cuda/a7.cu:656-673` | CUDA-only; `GGML_CUDA_GDN_TC2` exactly `1`; `#else` fallback at `:670-673` |
| GDN decode column-thread | `ggml/src/ggml-cuda/gated_delta_net.cu:782-803` | HIP-only, `GGML_GDN_COLTHREAD` exactly `1`, gfx906 checks |

## 5. Dispatch, backend, scheduler and allocator

| What | Pointer | What you see |
|---|---|---|
| Blocking wait modes | `ggml/src/ggml-cuda/common.cuh:51-56` | `GGML_CUDA_SCHED_BLOCKING`; modes implemented in `ggml-cuda.cu:224,253,272` |
| Context staging fields | `common.cuh:1473` | `cola_q8_buf` / `ikcs_scratch` exist only under `#ifdef GGML_EXP_COLA` |
| Checkpoint staging | `ggml/src/ggml-cuda/ggml-cuda.cu:131-191` | HIP-only, 1 MiB pinned buffer per thread/device |
| Pinned state IO | `ggml-cuda.cu:1343-1401` | HIP-only, 8 MiB cap |
| Graph chunk ramp | `ggml-cuda.cu:3556-3569` | `GGML_CUDA_GRAPH_CHUNK_RAMP`, `GGML_CUDA_GRAPH_CHUNK_SIZE` |
| C1 HIP handoff | `ggml/src/ggml-cuda/c1-hip-handoff.cuh` (new) | peer/bounce transport; option at `ggml/CMakeLists.txt:217` |
| Meta backend (rank split) | `ggml/src/ggml-backend-meta.cpp` (+797 lines) | split state, copy routing, token graph, pinned input arena (`:2730`) |
| Scheduler changes | `ggml/src/ggml-backend.cpp` (+475/-16) | input batching (`:2530`), graph pool (`:2917`), C1 handoff trace (`:2408`) |
| Allocator | `ggml/src/ggml-alloc.c` (+140/-19) | per-token graph allocation |

## 6. Context, state and pipeline parallelism (`src/`)

| What | Pointer | What you see |
|---|---|---|
| Wire version selection | `src/llama-context.cpp:200-210` | QWEN35 -> 5, else 4; env override; throw otherwise |
| Version constants | `include/llama.h:49-51` | 4, 5, schema rev 1 |
| Layout identity | `src/llama-state-layout.h` (new) | descriptor, FNV-1a, `ss-%016llx`; missing test reference at `:20` |
| Save/restore header checks | `src/llama-context.cpp:5249-5289` | replay magic, file kind, layout hash |
| Graph slots | `src/llama-context.cpp:1925-1948` | `LLAMA_GRAPH_SLOTS` (12), `LLAMA_GRAPH_CACHE_MAX_TOKENS` (16) |
| C1 plan selection | `llama-context.cpp:1958-2045` | `LLAMA_C1_PP_DEPTH`, `LLAMA_C1_PLAN_PROBE`, `LLAMA_C1_SHARE_PRODUCER` |
| MTP batch padding | `llama-context.cpp:2657-2664` | `LLAMA_MTP_BATCH_PAD` |
| Async state wait | `llama-context.cpp:2915-2925` | `LLAMA_STATE_WAIT_ASYNC` |
| Checkpoint pool ceiling | `llama-context.cpp:4276-4300` | `LLAMA_CKPT_POOL_MIB`, default 704 |
| Ceiling refusals (with warnings) | `llama-context.cpp:4509-4510`, `4600-4601` | `LLAMA_LOG_WARN("checkpoint device pool ceiling: refusing allocation on %s")` |
| Async checkpoint stream | `llama-context.cpp:6462-6470` | `LLAMA_CTX_CKPT_ASYNC_STREAM` |
| Checkpoint physical plan | `src/llama-checkpoint-plan.h` (new) | pure function, per-rank contiguous pieces |
| State-IO geometry check | `src/llama-state-io-check.h` (new) | validates offset+size before queueing; `T2696_TRACE` at `:61` |
| PP stages runner | `src/llama-pp-stages.cpp` (new) | only built into `test-c1-pp-stages` |
| Log redaction | `src/log-redact.h` (new) | `LLAMA_LOG_NO_CONTENT` at `:13`; `<len= hash=>` at `:34-42` |
| Public API additions | `include/llama.h:871-887` | resource capacity struct and getter |

## 7. Memory, KV and models (`src/`)

| What | Pointer | What you see |
|---|---|---|
| KV restore runs | `src/llama-kv-cache.cpp:2933-2940` | `GGML_KV_RESTORE_RUNS` |
| Recurrent memory | `src/llama-memory-recurrent.cpp` (+209/-10) | per-resource capacity, restore |
| Hybrid SWA cache | `src/llama-kv-cache-iswa.cpp:260-270` | `get_resource_capacity` |
| Resource capacity API | `src/llama-memory.h`, `src/llama-context.cpp:6300-6318` | per-stream cells, per-group rows |
| Model-specific paths | `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp` | +74/-10 together |

## 8. Server (`tools/server/`)

| What | Pointer | What you see |
|---|---|---|
| New routes | `tools/server/server.cpp:240-242` | `GET /slot-operations`, `GET /slot-operations/:op_id`, `POST /slot-operations/:op_id/ack` |
| Slot-operation ledger | `tools/server/server-slot-operation.h` (new) | `op_id`, `engine_id`, `engine_epoch`, `owner`, `action`, state |
| KV admission planner | `tools/server/kv_planner.cpp` (new, +253), `kv_planner.hpp` | resource reservation before dispatch |
| Physical view / invariants | `tools/server/kv_resource_view.hpp` | `normalize_resources` fails closed |
| Restore mapping | `tools/server/kv_restore_map.hpp` | `(kind, stream)` consumption |
| Admission scope | `common/kv-admission-scope.h` | `all` / `restore` |
| CLI flags | `common/arg.cpp:1720-1735`, `3601-3620` | 5 flags, one env alias |
| `/slots` contract fields | `tools/server/server-context.cpp:7226-7242` | `state_version`, `state_layout`, `state_contract`, `kv_layout` |
| `state_version` per slot | `server-context.cpp:4387-4389` | read from the context |
| `/props` capabilities | `server-context.cpp:7496-7497` | `state_contract`, `b3_restore` |
| `/metrics` top-k series | `server-context.cpp:7329-7356` | `host_topk_*` counters and gauges |
| Device checkpoints | `server-context.cpp:3250-3266` | `LLAMA_CTX_CHECKPOINTS_DEVICE` |
| Speculative max slots | `server-context.cpp:5303-5308` | `LLAMA_SPEC_MAX_SLOTS` |
| Decode priority | `server-context.cpp:5455-5457` | `NVIDIA_IK_DECODE_PRIO_PROMPT_TOKENS`; parser `tools/server/decode-prio.h` |
| QaSplit adaptive | `server-context.cpp:5461-5463`, `5494-5499` | `U_HIP_QASPLIT_*`; parser `tools/server/qasplit-adapt.h` |
| Warmup | `server-context.cpp:1944-1952` | `LLAMA_DECODE_WARMUP`, `_PREFILL`, 0 steps on ROCm |
| Request cap | `tools/server/server-schema.cpp:201-213` | `speculative.n_max` only lowers the draft depth |
| 401 log line | `tools/server/server-http.cpp:407-416` | `key_sha256[:12]`, peer, method/target |
| 204 response | `server-http.cpp:797-812` | bodyless, no chunk terminator, no `Content-Length: 0` |

## 9. Common (`common/`)

| What | Pointer | What you see |
|---|---|---|
| Host top-k prefilter | `common/sampling.cpp:687-702` | `LLAMA_HOST_TOPK_FAST`, on unless `0` |
| Prefilter stats / verify | `sampling.cpp:932`, `945` | `LLAMA_HOST_TOPK_STATS`, `LLAMA_HOST_TOPK_VERIFY` |
| Device top-k | `sampling.cpp:634-637` | `LLAMA_SPEC_DEVICE_TOPK` |
| MTP device rows | `common/speculative.cpp:2093-2100` | `LLAMA_MTP_DEV_ROWS` |
| Adaptive draft depth | `common/speculative-adaptive.h` | hysteresis: climb 2,4,10,6,3,2 (`:16-26`), drop `max(depth*5,20)` (`:28-30`) |
| Server integration of the adaptive depth | `tools/server/server-context.cpp:1590-1600`, `6498` | `LLAMA_MTP_ADAPTIVE*`; `update(n_draft, accepted)` |
| Log line cap | `common/log.h:65`, `common/log.cpp:601-611` | `COMMON_LOG_MAX_LINE_BYTES` 8192, `LLAMA_LOG_MAX_LINE_BYTES` |
| Decode warmup | `common/common.cpp:1653-1659` | default 8 |

## 10. Tests and scripts

| What | Pointer | What it covers |
|---|---|---|
| Glue env mapping | `tests/test-glue-env.cpp` | `GGML_COLA` bits and the `0xff` default |
| Checkpoint plan | `tests/test-checkpoint-plan.cpp` | exact coverage, no overlap, per-rank split |
| State-IO geometry | `tests/test-state-io-check.cpp` | accepts what fits, rejects the rest |
| MoE / multi-column MMVQ parity | `tests/mmvq-moe-multi-parity.cpp` | per type and token count; skips without GPU (`:355-357` for the device knob) |
| HC post parity | `tests/hc-post-parity.cpp` | `DSV4_HC_POST` layout |
| C0/C1 PP stages | `tests/test-c0-pp-stages.cpp`, `test-c1-pp-stages.cpp`, `test-c1-owner.cpp`, `test-c1-allocator.cpp` | CPU runners; need OFF-by-default options |
| Backend ops | `tests/test-backend-ops.cpp` (+260) | new ops/cases |
| GDN probes | `scripts/repro-gdn-verify.cpp`, `repro-gdn-logits.py` | `PROBE_*` diagnostics |
| Slot replay matrix | `scripts/slot-v4-replay-matrix.py` | v4 replay combinations |
| Speculative parity | `scripts/spec-parity-hybrid.py` | hybrid parity |
| KV cardinality | `scripts/kv-cardinality-hybrid.py` | resource counting |

## 11. What is *not* reachable in a build from this tree

Follow the `#if` and you will hit dead ends on purpose:

- `ggml/src/ggml-cuda/mmvq.cu:1199-2700` needs `GGML_EXP_MMVQ_GCN2` (no `#define`
  in the tree).
- `ggml/src/ggml-cuda/glue-extra.cu:16-1229`, `cola-q8.cu:9-405`,
  `ikcs-cf.cu:8-189`, `norm.cuh:25-37`, `binbcast.cu:601-675` need
  `GGML_EXP_COLA` or `GGML_EXP_FUSE2`.
- `src/llama-pp-stages.cpp` is only compiled into `test-c1-pp-stages`
  (`src/CMakeLists.txt:84`).
- `tools/server/server-context.cpp:4699-4712` needs `LLAMA_G1_TEST_LATE_WRITE`
  (CMake option, OFF).
- `tools/server/server-context.cpp:4587-4595` needs `LLAMA_B3_CPU_FIXTURES`,
  which no CMake file defines.

The practical consequence: a default build of this snapshot exercises a subset
of the fork. Reading the guard of every block is the only reliable way to know
what your binary contains.
