# Runtime options of the fork

This page is the reference for every knob the fork adds: environment variables,
CMake options and CLI flags. It applies to the `series/qwen4-hip` snapshot
`550dc768f`.

## How to read this page (and how the count was made)

Environment names are read in three different ways in the source:

1. **Directly**, as `getenv("NAME")` in the code. A diff of these literals
   against upstream gives **78** new names; one of them
   (`MMVQ_MOE_MULTI_DEV`) exists only in a test, so the runtime count is **77**.
   That is the headline "77 environment variables" of the previous analysis.
2. **Through a helper** that receives the name as an argument, e.g.
   `ggml_glue_switch("GGML_CUDA_GLUE_IKCS", ...)`, `kvq_env_int(...)`,
   `server_spec_nmax_env(...)`. A sweep of these call sites finds **47** further
   runtime names that do not exist upstream.
3. **Through a CLI alias**, `set_env(...)`: `LLAMA_ARG_KV_ADMISSION_SCOPE`.

So the complete runtime surface is larger than 77: this page documents the 77
in the main table (every row is marked with a dagger, †) and the 47 helper-read
names in [the appendix](#appendix-environment-names-read-through-helpers), plus
test-only and script-only knobs.

The `Active` column describes a build **from this tree**:

| Code | Meaning |
|---|---|
| `all` | compiled and read in every build |
| `hip` | only in HIP (AMD) builds |
| `cuda` | only in CUDA (NVIDIA) builds; the guard also excludes MUSA |
| `cuda + hip` | compiled for both CUDA and HIP; MUSA is excluded |
| `macro:X` | no-op unless the build defines `X`; this tree does not define it |
| `opt:X` | only when CMake option `X` is enabled (OFF by default) |
| `script` | diagnostic script only, never in the server binary |

"Published binary" caveat: the production binary is built by a profile that is
not part of this snapshot (see [build.md](build.md#profiles)). If your binary
came from that profile, `macro:` rows may be active for you. This page can only
state what a build from this tree contains.

## The 77 environment variables

### Glue / decode fusions

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `GGML_COLA` † | `0xff` (all ported bits on) | Legacy bitmask of the decode glue fusions: 1 gates, 2 norm+q8_1, 4 conv-state/IKCS, 8 gated norm, 16 swiglu, 32 sigmoid, 64 add+norm, 128 rollback. `0` is the kill switch for the mask-driven fusions (the compiled-in L2-pair switch is separate). | `all` | `ggml/include/ggml-glue.h:26-33,44-47` |
| `GGML_COLA_GATES_SLOTS2` † | off | Only `1` enables the two-slot flat gate layout in the gates matcher. | `all` | `ggml/src/ggml-cuda/fusion.cu:2112` |
| `GGML_COLA_RMSBS` † | `1024` | Block size of the RMS_NORM+q8_1 fusion; accepts 256, 512 or 1024, anything else falls back to 1024. | `macro:GGML_EXP_COLA` | `ggml/src/ggml-cuda/cola-q8.cu:144-150` |
| `GGML_CUDA_GLUE_DEBUG` † | off | `1` logs fusion-matcher bail-outs in `fusion.cu`; mere presence logs IKS3 bail-outs in `glue-extra.cu`. | `all` (the `glue-extra.cu` part: `macro:GGML_EXP_COLA`) | `ggml/src/ggml-cuda/fusion.cu:2172,2288`; `glue-extra.cu:1058` |
| `GGML_IKCS_DEBUG` † | off | Presence logs the reason the IKCS matcher bailed out. | `macro:GGML_EXP_COLA` | `ggml/src/ggml-cuda/glue-extra.cu:129` |
| `GGML_IKCS_TMP` † | on | Allows the IKCS fusion when the activation aliases a temporary contiguous tensor; `0` disables. | `macro:GGML_EXP_COLA` | `ggml/src/ggml-cuda/glue-extra.cu:381` |

### Flash Attention

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `GGML_FA_LC` † | on | Enables the low-cost FA vector kernel; `0` disables. | `hip` | `ggml/src/ggml-cuda/fattn-vec-lc.cuh:519-522` |
| `GGML_FA_LC_MIN_KV` † | `512` | Minimum KV length for the kernel. | `hip` | `fattn-vec-lc.cuh:523-526` |
| `GGML_FA_LC_MAX_TOK` † | `8` | Maximum number of query tokens. | `hip` | `fattn-vec-lc.cuh:527-530` |
| `GGML_FA_LC_BPC` † | `2` | Blocks per column. | `hip` | `fattn-vec-lc.cuh:531-534` |
| `GGML_FA_B4` † | off | Only `1` enables the B4 FA dispatcher. | `cuda + hip` (not MUSA / `GGML_CUDA_NO_FA`) | `ggml/src/ggml-cuda/fattn-b4.cu:19-29` |
| `GGML_FA_B4_VERBOSE` † | off | Non-zero logs the first 4 and every 2000th dispatch of FA-B4 / p906k / pi8v2 / KVQ. | `all` | `fattn-b4.cu:46`; `fattn-p906k.cu:448`; `fattn-pi8v2.cuh:1083`; `fattn-kvq-gqa.cuh:563` |
| `GGML_CUDA_FA_TRACE` † | off | Non-zero prints one line per distinct FA signature explaining the kernel choice. | `all` | `ggml/src/ggml-cuda/fattn.cu:940-944` |
| `GGML_HIP_FA_P906` † | `0` | `0` production; `100`/`101` select the gfx906 kernel with two Q layouts. | `hip` | `ggml/src/ggml-cuda/fattn-p906k.cu:20,396-410` |

### MMVQ / MoE / quantization

All `GGML_MMVQ_GCN2*` reads live inside the block that starts at
`mmvq.cu:1199`, guarded by `#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)`.
`GGML_EXP_MMVQ_GCN2` is not defined anywhere in this tree, so in a build from
this tree they are no-ops (the stock MMVQ path is used instead).

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `GGML_MMVQ_GCN2` † | on | Enables the GCN2 wave64 path; `0` disables. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2426-2430` |
| `GGML_MMVQ_GCN2_V2` † | `0xFF` | Bitmask selecting the V2 variant. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2263-2268` |
| `GGML_MMVQ_GCN2_V2_BPC` † | `GGML_EXP_MMVQ_GCN2_V2_BPC` (`0`) | Blocks per column of V2. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2271-2276`, `1351` |
| `GGML_MMVQ_GCN2_MULTI` † | on | Multi-column destination per wave; `0` also enables the i-quant "lock" (upstream path). | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2387-2391`, `2447-2452` |
| `GGML_MMVQ_GCN2_Q6K` † | on | Enables Q6_K in GCN2; `0` is the kill switch. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2517-2520` |
| `GGML_MMVQ_GCN2_Q6K_MULTI` † | off | Non-zero allows multi-column Q6_K. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2404-2408`, `2521-2525` |
| `GGML_MMVQ_GCN2_Q6K_EXCL` † | empty | Comma-separated `COLSxROWS` exclusions for Q6_K, up to 16 pairs. `2048x32` is always excluded. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2466-2505` |
| `GGML_MMVQ_GCN2_IQ3S_MULTI` † | off | Non-zero re-opens multi-column IQ3_S. | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2936-2940` |
| `GGML_MMVQ_GCN2_MOE_MULTI` † | off | Non-zero re-opens multi-column MUL_MAT_ID (MoE). | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2968-2972` |
| `GGML_MMVQ_GCN2_DEBUG` † | off | Presence logs one line per type/shape that took the GCN2 path (cap 64). | `macro:GGML_EXP_MMVQ_GCN2` | `mmvq.cu:2531-2535` |
| `GGML_MMQ_MOE_J` † | `16` | MoE J tiles of MMQ on gfx906; only applies with `cc == VEGA20` and `0 < J <= 64`. | `hip` | `ggml/src/ggml-cuda/mmq.cu:266-276` |
| `GGML_HIP_MMQ_P906` † | `0` | Non-zero enables the J=48 / 256-thread GCN MMQ selector for MoE on gfx906. | `hip` | `mmq.cu:278-296` |

### Graphs, scheduler and memory

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `GGML_CUDA_GRAPH_CHUNK_RAMP` † | on | `0` returns to the fixed 512-node chunk; `GGML_CUDA_GRAPH_CHUNK_SIZE >= 0` overrides the size. | `all` | `ggml/src/ggml-cuda/ggml-cuda.cu:3560-3569` |
| `GGML_CUDA_GRAPH_POOL` † | off | Non-empty and not `0` enables the scheduler identity cache for the graph pool. | `all` | `ggml/src/ggml-backend.cpp:2917-2920` |
| `GGML_CUDA_SCHED_BLOCKING` † | `0` | Stream wait mode: 0 `cudaStreamSynchronize`, 1 runtime wait, 2 query + 50 us sleep. Must be read before the primary context. | `all` | `ggml/src/ggml-cuda/common.cuh:51-56`; `ggml-cuda.cu:224,253,272` |
| `GGML_CUDA_CKPT_STAGE` † | on | Stages checkpoint H2D copies through a 1 MiB pinned buffer per thread and device (workaround for `hipErrorIllegalAddress` on gfx906); `0` keeps the old path. | `hip` | `ggml/src/ggml-cuda/ggml-cuda.cu:131-142,176` |
| `GGML_HIP_IO_PINNED` † | off | Non-zero routes state-IO D2H through a registered buffer (8 MiB cap). | `hip` | `ggml-cuda.cu:1343-1352`; `ggml/src/ggml-backend-meta.cpp:2730-2733` |
| `GGML_CUDA_SSM_CONV_L2` † | off | Only `1`, and only with `ne1 > 32`, fuses SSM_CONV with the L2 norm. It also
re-enables the L2-pair matcher when `GGML_CUDA_GLUE_L2_PAIR=0` (`fusion.cu:2429-2430`). | `all` | `ggml/src/ggml-cuda/a5-conv-match.cuh:14-19`; `fusion.cu:2429-2431` |
| `GGML_CUDA_T2307_TRACE` † | off | Presence logs once per process which A5/A7 path was taken. | `all` | `a5-conv-match.cuh:131`; `a7.cu:687` |
| `GGML_META_EVENTS` † | off | Non-zero enables events/timeline of the Meta backend. | `all` | `ggml/src/ggml-backend-meta.cpp:119-122` |
| `GGML_SCHED_INPUT_BATCH` † | off | Non-zero batches scheduler input copies for the Meta backend. | `all` | `ggml/src/ggml-backend.cpp:2527-2533` |
| `GGML_SCHED_INPUT_BATCH_LOG` † | off | Presence traces the input batching. | `all` | `ggml/src/ggml-backend-meta.cpp:2694-2696` |
| `T2012_TRACE` † | off | Presence traces per-token graph capture/launch and Meta copies. | `all` | `ggml/src/ggml-backend-meta.cpp:2207,2321,2413,2568,2649,2654,2676`; `ggml/src/ggml-backend.cpp:866,986` |
| `GGML_CUDA_GET_ROWS_TRACE` † | off | Non-zero traces why a gather took (or not) the vector kernel. | `all` | `ggml/src/ggml-cuda/getrows.cu:263-267` |
| `GGML_CUDA_RS_REPLAY_TRACE` † | off | Exactly `1` logs the fused 5-way GET_ROWS replay. | `all` | `getrows.cu:593-597` |

### Kernel-specific: GDN, and the MMVQ ring

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `GGML_CUDA_GDN_TC2` † | off | Exactly `1` enables the GDN tensor-core v2 path (prefix >= 128, shape and device checks). | `cuda` | `ggml/src/ggml-cuda/a7.cu:656-673` |
| `GGML_GDN_COLTHREAD` † | off | Exactly `1` enables the column-thread + DPP GDN decode kernel for gfx906. | `hip` | `ggml/src/ggml-cuda/gated_delta_net.cu:782-803` |
| `GGML_CUDA_MMVQ_CONTIG_RING` † | on | `0` disables the contiguous weight ring. Also requires an NVIDIA device with Ampere or newer. | `cuda` | `ggml/src/ggml-cuda/mmvq.cu:2702-2711` |
| `GGML_CUDA_MMVQ_RING_PADDED` † | on | `0` disables the padded-tail ring variant. | `cuda` | `mmvq.cu:3404-3412` |

### Sequence state, checkpoints and KV

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `LLAMA_STATE_SEQ_FILE_VERSION` † | `5` if the model is `QWEN35`, else `4` | Pins the state-file wire contract: `4` = base version, `5` = layout version; any other value throws. | `all` | `src/llama-context.cpp:200-210`; `include/llama.h:49-50` |
| `LLAMA_STATE_WAIT_ASYNC` † | on | Asynchronous wait of `h_nextn` handed to the scheduler; `0` disables. Only applies when the backend name starts with `CUDA` and PP is off. | `all` | `src/llama-context.cpp:2915-2925` |
| `LLAMA_CTX_CKPT_ASYNC_STREAM` † | on | Uses a second (copy-backend) stream for the async device checkpoint save; `0` disables. | `all` | `src/llama-context.cpp:6462-6470` |
| `LLAMA_CKPT_POOL_MIB` † | `704` | VRAM ceiling of the resident checkpoint pool, in MiB. Above it, allocations are refused (the snapshot is dropped, never an abort). Invalid value means ceiling 0. | `all` | `src/llama-context.cpp:4276-4300`; refusals at `4507-4510`, `4598-4601` |
| `LLAMA_CTX_CHECKPOINTS_DEVICE` † | `0` | Number of live device checkpoints per sequence; valid 0..2, anything else logs a warning and disables. | `all` | `tools/server/server-context.cpp:3250-3266` |
| `GGML_KV_RESTORE_RUNS` † | on | Groups KV restore into contiguous runs; `0` restores the per-cell loop. | `all` | `src/llama-kv-cache.cpp:2933-2940` |
| `LLAMA_GRAPH_SLOTS` † | `12` | Graph slots parked for reuse; a value <= 0 becomes 1. | `all` | `src/llama-context.cpp:1925-1935` |
| `LLAMA_GRAPH_CACHE_MAX_TOKENS` † | `16` | Ubatch size above which graphs are rebuilt instead of parked; `0` means no limit. | `all` | `src/llama-context.cpp:1937-1948` |
| `LLAMA_MTP_BATCH_PAD` † | on | Bucket-pads MTP verify/process ubatches; `0` disables. | `all` | `src/llama-context.cpp:2657-2664` |
| `LLAMA_MTP_DEV_ROWS` † | on | Allows `h_nextn` rows to stay on the device; `0` forces host rows. | `all` | `common/speculative.cpp:2093-2100` |
| `LLAMA_SPEC_MAX_SLOTS` † | `0` (no limit) | Skips speculative drafting when more than N generation slots are active. | `all` | `tools/server/server-context.cpp:5303-5308` |
| `LLAMA_SPEC_DEVICE_TOPK` † | off | Non-empty and not `0` enables device top-k for speculative sampling. | `all` | `common/sampling.cpp:634-637`; `src/llama-context.cpp:3136-3141` |
| `LLAMA_HOST_TOPK_FAST` † | on | Host top-k prefilter; only exactly `0` disables it. | `all` | `common/sampling.cpp:687-695` |
| `LLAMA_HOST_TOPK_STATS` † | off | Presence collects prefilter counters, exported in `/metrics`. | `all` | `common/sampling.cpp:932` |
| `LLAMA_HOST_TOPK_VERIFY` † | off | Presence checks the prefilter against the original path. | `all` | `common/sampling.cpp:945` |

### Logging

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `LLAMA_LOG_NO_CONTENT` † | on | Never echoes client/model content; logs `<len=... hash=...>` instead. `0`/`false`/`off`/`no` (case-insensitive) restore legacy logging. | `all` | `src/log-redact.h:11-24` |
| `LLAMA_LOG_MAX_LINE_BYTES` † | `8192` | Per-line cap; `0` removes the cap (diagnostic), an invalid value keeps the default. | `all` | `common/log.h:65`; `common/log.cpp:601-611` |
| `T2696_TRACE` † | off | Presence traces state-IO geometry checks. | `all` | `src/llama-state-io-check.h:58-63` |

### Warmup / decode

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `LLAMA_DECODE_WARMUP` † | `8`; in the server `0` when a ROCm device is present | Decode warmup steps; `0` is the kill switch. | `all` | `common/common.cpp:1653-1659`; `tools/server/server-context.cpp:1944-1952` |
| `LLAMA_DECODE_WARMUP_PREFILL` † | `512` | Prompt tokens used by the server warmup. | `all` | `tools/server/server-context.cpp:1949` |

### Pipeline parallelism / C1

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `LLAMA_C1_PP_DEPTH` † | off | C1 plan depth (1 or 2) for the default context type. At runtime it requires `QWEN35MOE` and two HIP stages, otherwise it throws. | `all` (runtime-gated) | `src/llama-context.cpp:1958-1982` |
| `LLAMA_C1_PLAN_PROBE` † | off | Uses a CPU C1 plan. Read only under `LLAMA_C1_PLAN_PROBE_ALLOWED`. | `opt:LLAMA_BUILD_C1_PP` | `src/llama-context.cpp:1963-1968` |
| `LLAMA_C1_SHARE_PRODUCER` † | empty | `1` reuses the producer scratch in TG; an invalid non-empty value throws only when a second C1 plan is selected (`src/llama-context.cpp:2035-2037`). The first-plan branch at `:2015-2016` ignores invalid values. | `all` (only when C1 is active) | `src/llama-context.cpp:2015-2016,2035-2037` |
| `LLAMA_C1_TRACE` † | off | Presence traces C1 handoff/plan lines. | `all` | `ggml/src/ggml-backend.cpp:2408`; `c1-hip-handoff.cuh:69`; `src/llama-context.cpp:2063` |
| `LLAMA_B3_CPU_REFUSE_PLAN_ONCE` † | off | `1` injects one CPU plan refusal. Read only under `LLAMA_B3_CPU_FIXTURES`. | `macro:LLAMA_B3_CPU_FIXTURES` (undefined) | `tools/server/server-context.cpp:4587-4595` |
| `LLAMA_G1_TEST_LATE_WRITE` † | off | Presence installs a hook that fails the second tensor write. Read only under `LLAMA_G1_TEST_LATE_WRITE`. | `opt:LLAMA_G1_TEST_LATE_WRITE` | `tools/server/server-context.cpp:4699-4712` |

### Server scheduler

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `U_HIP_QASPLIT_ADAPT` † | `0` | `1` = adaptive QaSplit, `2` = fixed at `U_HIP_QASPLIT_UB` ubatches. Absent, `0` or invalid = production path. | `all` | `tools/server/server-context.cpp:5461-5463`; `tools/server/qasplit-adapt.h:39-42` |
| `U_HIP_QASPLIT_UB` † | `0` | Fixed number of ubatches for mode 2 (clamped to 1024). | `all` | `server-context.cpp:5462`; `qasplit-adapt.h:44-47` |
| `U_HIP_QASPLIT_TRACE` † | off | Presence logs the QaSplit decision. | `all` | `server-context.cpp:5494-5499` |
| `NVIDIA_IK_DECODE_PRIO_PROMPT_TOKENS` † | `0` | Global prompt-token budget when decode rows share the batch (0 = production). | `all` | `server-context.cpp:5455-5457`; `tools/server/decode-prio.h` |

### Diagnostic scripts (not part of the binary)

| Name | Default | Effect | Active | Pointer |
|---|---|---|---|---|
| `PROBE_F16_KV` † | off | Uses F16 KV instead of Q8_0 in the GDN probe. | `script` | `scripts/repro-gdn-verify.cpp:103,174` |
| `PROBE_LOGITS_DIR` † | off | Dumps logits to disk. | `script` | `repro-gdn-verify.cpp:24,173` |
| `PROBE_TAPS` † | off | Installs a capture callback. | `script` | `repro-gdn-verify.cpp:107` |
| `PROBE_UNCUT` † | off | Keeps the full batch instead of the 219/347/351 cuts. | `script` | `repro-gdn-verify.cpp:136,174` |

## Appendix: environment names read through helpers

These names are not in the 77 above (the `getenv("...")` literal sweep does not
see them), but they are read at runtime by a helper. Defaults are the helper
arguments at the call site.

### Flash Attention KVQ/GQA - `fattn-kvq-gqa.cuh` (CUDA sm80+)

The block is guarded by `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
&& (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)` (`fattn-kvq-gqa.cuh:31`).

| Name | Default | Pointer |
|---|---|---|
| `GGML_CUDA_FA_KVQ_GQA` | `1` (on) | `fattn-kvq-gqa.cuh:450` |
| `GGML_CUDA_FA_KVQ_GQA_MIN_KV` | `512` | `:451` |
| `GGML_CUDA_FA_KVQ_GQA_MAX_NB` | `4` | `:452` |
| `GGML_CUDA_FA_KVQ_GQA_SLOTS2` | `0` | `:486,591` |
| `GGML_CUDA_FA_KVQ_GQA_BPS` | `2` | `:537` |
| `GGML_CUDA_FA_KVQ_ROWS_FAST` | `1` | `:549` |
| `GGML_CUDA_FA_KVQ_GQA_SLOTS2_VERBOSE` | `0` | `:592` |

### Flash Attention pi8v2 - `fattn-pi8v2.cuh` (`cuda`)

| Name | Default | Pointer |
|---|---|---|
| `GGML_CUDA_FA_PI8V2` | `0` | `fattn-pi8v2.cuh:954` |
| `GGML_CUDA_FA_PI8V2_MIN_Q` | `32` | `:955` |
| `GGML_CUDA_FA_PI8V2_MAX_Q` | `4096` | `:956` |
| `GGML_CUDA_FA_PI8V2_MIN_KV` | `0` | `:957` |
| `GGML_CUDA_FA_PI8V2_MASKALL` | `0` | `:978,1087` |
| `GGML_CUDA_FA_PI8V2_KVMAX` | `1` | `:978,1088` |
| `GGML_CUDA_FA_PI8V2_SPLIT` | `0` (auto) | `:1053` |
| `GGML_CUDA_FA_PI8V2_SPLIT_MIN_TILES` | `8` | `:1054` |
| `GGML_CUDA_FA_PI8V2_VERBOSE` | `0` | `:1083` |
| `GGML_CUDA_FA_PI8V2_ACC16` | `0` | `:1089` |
| `GGML_CUDA_FA_PI8V2_OFF3` | `0` | `:1090` |
| `GGML_CUDA_FA_PI8V2_P32` | `0` | `:1091` |
| `GGML_CUDA_FA_PI8V2_ROWS_FAST` | `0` | `:1141` |

### Glue switches

Active in `fusion.cu` (default comes from the `GGML_COLA` bit, so with no
`GGML_COLA` all of them are on):

| Name | Legacy bit | Pointer |
|---|---|---|
| `GGML_CUDA_GLUE_COLA` | 1 gates | `fusion.cu:2068` |
| `GGML_CUDA_GLUE_IKCS` | 4 conv-state | `fusion.cu:2185` |
| `GGML_CUDA_GLUE_IKCS2` | 4 conv-state | `fusion.cu:2291` |
| `GGML_CUDA_GLUE_L2_PAIR` | compiled-in (default on) | `fusion.cu:2429` |
| `GGML_CUDA_GLUE_TRACE` | off (exactly `1`) | `fusion.cu:2055` |

Only with `GGML_EXP_COLA` (`glue-extra.cu`, all default to the `GGML_COLA` bit):

| Name | Legacy bit | Pointer |
|---|---|---|
| `GGML_CUDA_GLUE_COLA_NORMQ` | 2 | `glue-extra.cu:82` |
| `GGML_CUDA_GLUE_COLA_ADDN` | 64 | `:83` |
| `GGML_CUDA_GLUE_COLA_GNORM` | 8 | `:84` |
| `GGML_CUDA_GLUE_COLA_GLUQ` | 16 | `:85` |
| `GGML_CUDA_GLUE_IKCS_CF` | 4 | `:86` |
| `GGML_CUDA_GLUE_IKCS_CF_RB` | 128 | `:87` |
| `GGML_CUDA_GLUE_HC_LO` | off (exactly `1`) | `:920` |
| `GGML_CUDA_GLUE_HC_POST` | off (exactly `1`) | `:956` |
| `GGML_CUDA_GLUE_IKS3` | off (exactly `1`) | `:1060` |

### Shared-Q8 matchers (`fusion.cu`, opt-in)

| Name | Default | Pointer |
|---|---|---|
| `GGML_CUDA_MMQ_SHARE` | off (exactly `1`) | `fusion.cu:1968-1972` |
| `GGML_CUDA_Q8_SHARE` | off (exactly `1`) | `fusion.cu:1968-1972` |

### Meta backend graph cache

| Name | Default | Pointer |
|---|---|---|
| `GGML_HIP_AR_TG` | off (non-empty, not `0`) | `ggml/src/ggml-backend-meta.cpp:2398` |
| `GGML_META_TOKEN_GRAPH` | inherits `GGML_HIP_AR_TG` | `:2399` |
| `GGML_META_TG_WARM` | `2` (range 2..16) | `:2401` |
| `GGML_META_TG_MIN_SUBGRAPHS` | `8` (range 2..1024) | `:2402` |

### Speculative draft depth (server)

| Name | Default | Pointer |
|---|---|---|
| `LLAMA_SPEC_NMAX_SOLO` | `0` | `tools/server/server-context.cpp:1584` |
| `LLAMA_SPEC_NMAX_MULTI` | `0` | `:1585` |
| `LLAMA_MTP_ADAPTIVE_UP` | off | `:1590-1595` |
| `LLAMA_MTP_ADAPTIVE_UP_NMAX` | cap 8 when unset | `:1591-1594` |
| `LLAMA_MTP_ADAPTIVE_UP_NMIN` | floor 3 when unset | `:1592-1594` |
| `LLAMA_MTP_ADAPTIVE` | off | `:1597-1600` |
| `LLAMA_SPEC_REQUIRE_P_MIN_ZERO` | off | `:1603-1606` |

## CMake options (4)

| Option | Default | Effect | Pointer |
|---|---|---|---|
| `GGML_HIP_C1_HANDOFF` | `OFF` | Compiles the C1 HIP transport into `ggml-hip`. | `ggml/CMakeLists.txt:217`; `ggml/src/ggml-hip/CMakeLists.txt:96-97` |
| `LLAMA_BUILD_C1_PP` | `OFF` | Defines `LLAMA_C1_PLAN_PROBE_ALLOWED` and builds the C1 PP runners and tests. | `src/CMakeLists.txt:81-90` |
| `LLAMA_BUILD_C0_PP_FIXTURE` | `OFF` | Builds `test-c0-pp-stages`. | `src/CMakeLists.txt:93-97` |
| `LLAMA_G1_TEST_LATE_WRITE` | `OFF` | Compiles the G1 late-write test hook into the server. | `tools/server/CMakeLists.txt:35-38` |

`master` additionally has `LLAMA_FORK_TARGET` and `GGML_CUDA_GDN_MMA_FOUR_TERM`
in `cmake/fork-target.cmake`; neither exists in this snapshot.

## CLI flags (5, plus one env alias)

| Flag | Env alias | Default | Effect | Pointer |
|---|---|---|---|---|
| `--kv-admission` | - | off | Reserves known Transformer attention KV before dispatch. | `common/arg.cpp:1730-1735` |
| `--kv-admission-scope {all,restore}` | `LLAMA_ARG_KV_ADMISSION_SCOPE` | `all` | Scope of admission; only takes effect with `--kv-admission`. | `common/arg.cpp:1720-1726` |
| `--kv-admission-restore` | - | off | Allows native KV restore under admission. | `common/arg.cpp:1727-1729` |
| `--slot-operation-engine-id ENGINE_ID` | - | empty | Stable identity of the endpoint for the slot-operation ledger; required for slot operations, empty throws. | `common/arg.cpp:3601-3610` |
| `--slot-operation-owner OWNER` | - | `proxy` | Configured remote proxy principal; empty throws. | `common/arg.cpp:3611-3620`; `common/common.h:666` |

## Test-only knobs (not part of the runtime surface)

| Name | Where | Purpose / active in this tree |
|---|---|---|
| `MMVQ_MOE_MULTI_DEV` | `tests/mmvq-moe-multi-parity.cpp:355-357` | Selects the device of the MoE parity test (test binary only). |
| `LLAMA_KV_ADMISSION_TEST_TRACE` | `tools/server/server-context.cpp:3594,3898,4008,4032,4040,4184` | Would trace the KV admission planner. In this snapshot it is passed to a stub that always returns `nullptr` (`server-context.cpp:9-13`): **no-op**. |
| `LLAMA_KV_ADMISSION_TEST_FAULT` | `server-context.cpp:3631,3688` | Would inject a planning fault. Same stub: **no-op**. |
| `LLAMA_KV_ADMISSION_TEST_DRIVER` | `server-context.cpp:4352-4353` | Would drive the admission test. Same stub: **no-op**. |
| `LLAMA_KV_ADMISSION_TEST_OBSERVE` | `server-context.cpp:4352-4353` | Would observe the admission test. Same stub: **no-op**. |
| `LLAMA_B3_FIXTURE_RESTORE_LIMIT` | `server-context.cpp:4608-4615` | Caps attention-cell restore in the B3 fixture. Under `#ifdef LLAMA_B3_LIMIT_FIXTURE`, never defined in production: **no-op** here. |
| `LLAMA_B3_FIXTURE_RESTORE_LIMIT_REC` | `server-context.cpp:4608-4615` | Caps recurrent-row restore in the B3 fixture. Same guard: **no-op** here. |
| `G1_CPU_FAIL_SECOND_TENSOR_WRITE` | `server-context.cpp:4705` | Log marker of the G1 hook (emitted, not read). |
