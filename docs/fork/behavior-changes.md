# What changes by default (and how to turn it off)

The fork is **not** upstream llama.cpp with a few opt-in extras. Many changes
are enabled without asking. This page lists them, grouped by what you actually
observe, with the kill switch for each. Pointers are to the
`series/qwen4-hip` snapshot `550dc768f`.

Two definitions used below:

- **Default** is what a build from this tree does with no environment
  variable, no CLI flag and no CMake option.
- **Kill switch** is the value that restores the upstream-style path. "None"
  means the code has no way back to the old behaviour.

## 1. Changes that can change the output

| # | Behaviour | Default | Evidence | Kill switch |
|---|---|---|---|---|
| B1 | Glue decode fusions (gates, IKCS replay, IKCS2) engage | on: `GGML_COLA` unset means mask `0xff` | `ggml/include/ggml-glue.h:44-47`; `fusion.cu:2068,2185,2291` | `GGML_COLA=0` (for the mask-driven ones) |
| B2 | L2-pair fusion engages | on (compiled-in switch) | `fusion.cu:2429-2431` | `GGML_CUDA_GLUE_L2_PAIR=0`; leave `GGML_CUDA_SSM_CONV_L2` unset, otherwise `fusion.cu:2429-2430` re-enables it; `GGML_COLA=0` does **not** disable it |
| B3 | Low-cost FA vector kernel on HIP | on | `fattn-vec-lc.cuh:519-534` | `GGML_FA_LC=0` |
| B4 | FA KVQ/GQA kernel on CUDA sm80+ when eligible | on | `fattn-kvq-gqa.cuh:31,450` | `GGML_CUDA_FA_KVQ_GQA=0` |
| B5 | MMVQ GCN2 wave64 path | on **if the block is compiled** | `mmvq.cu:2426` | `GGML_MMVQ_GCN2=0` |
| B6 | MMVQ multi-column for i-quants | on if compiled | `mmvq.cu:2447` | `GGML_MMVQ_GCN2_MULTI=0` |
| B7 | Q6_K in GCN2 | on if compiled | `mmvq.cu:2517` | `GGML_MMVQ_GCN2_Q6K=0` |
| B8 | GCN2 V2 variant | mask `0xFF` if compiled | `mmvq.cu:2263-2268` | `GGML_MMVQ_GCN2_V2=0` |
| B9 | Host top-k prefilter in speculative sampling | on | `common/sampling.cpp:687-695` | `LLAMA_HOST_TOPK_FAST=0` |
| B10 | MTP device rows for `h_nextn` | on | `common/speculative.cpp:2093-2100` | `LLAMA_MTP_DEV_ROWS=0` |
| B11 | MTP bucket padding of verify batches | on | `src/llama-context.cpp:2657-2664` | `LLAMA_MTP_BATCH_PAD=0` |
| B12 | MMQ MoE J = 16 on gfx906 | `16` | `mmq.cu:266-276` | `GGML_MMQ_MOE_J=0` (only under HIP and `cc == VEGA20`) |
| B13 | State wire version depends on the model | `5` for QWEN35, `4` otherwise | `src/llama-context.cpp:200-210` | `LLAMA_STATE_SEQ_FILE_VERSION=4` (pins the base version) |

Notes:

- **B1/B2**: the "mask" default is the production behaviour carried over
  (`ggml-glue.h` comment at lines 11-17). `GGML_COLA=0` turns off the fusions
  that test a legacy bit; the compiled-in switches (`GGML_CUDA_GLUE_L2_PAIR`,
  and on the `master` profile the `GGML_EXP_FUSE2` block) are independent.
- **B4/B5-B8**: see the caveat below. B5-B8 only exist if the build defines
  `GGML_EXP_MMVQ_GCN2`; this tree does not.
- **B13**: a Qwen35 state file written by the fork uses version 5 (layout
  hash). A stock reader expecting version 4 rejects it; the reverse is also
  guarded. This is the main interoperability break of the fork.

### The GCN2 caveat

`GGML_MMVQ_GCN2`, `_MULTI`, `_Q6K`, `_V2`, `_V2_BPC` and the other GCN2 knobs
are read inside `#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)`
(`mmvq.cu:1199-2700`). `GGML_EXP_MMVQ_GCN2` has no `#define` in this tree. In a
build from this snapshot those variables are therefore **no-ops**: setting them
changes nothing, because the code that reads them is not compiled. They become
meaningful only with a build recipe that defines the macro (the `master`
profile does for its `mi50` target; see [build.md](build.md#profiles)).

## 2. Changes that change resources, scheduling or state handling

These usually do not change the sampled tokens, but they change memory use,
timing or the file contract. All pointers are `src/...` or `ggml/...` of the
snapshot.

| # | Behaviour | Default | Evidence | Kill switch |
|---|---|---|---|---|
| B14 | Checkpoint H2D copies staged through a 1 MiB pinned buffer (HIP) | on | `ggml-cuda.cu:131-142,176` | `GGML_CUDA_CKPT_STAGE=0` |
| B15 | CUDA graph chunk size ramps instead of a fixed 512 | on | `ggml-cuda.cu:3556-3569` | `GGML_CUDA_GRAPH_CHUNK_RAMP=0` (or `GGML_CUDA_GRAPH_CHUNK_SIZE=<n>`) |
| B16 | KV restore grouped into contiguous runs | on | `src/llama-kv-cache.cpp:2933-2940` | `GGML_KV_RESTORE_RUNS=0` |
| B17 | Decode warmup | `8` steps (`common.cpp:1653-1659`); server warmup is `8` steps / `512` prefill tokens, but `0` steps when a ROCm device is present (`server-context.cpp:1944-1952`) | same | `LLAMA_DECODE_WARMUP=0` |
| B18 | Async wait of `h_nextn` state | on (CUDA backend, PP off) | `src/llama-context.cpp:2915-2925` | `LLAMA_STATE_WAIT_ASYNC=0` |
| B19 | Second stream for async checkpoint save | on | `src/llama-context.cpp:6462-6470` | `LLAMA_CTX_CKPT_ASYNC_STREAM=0` |
| B20 | Graph slots parked for reuse | `12` slots, ubatches up to `16` tokens | `src/llama-context.cpp:1925-1948` | `LLAMA_GRAPH_SLOTS=1` (minimum; `0` becomes 1); `LLAMA_GRAPH_CACHE_MAX_TOKENS=0` means *no* limit, not off |
| B21 | Checkpoint device pool ceiling | `704` MiB | `src/llama-context.cpp:4276-4300` | `LLAMA_CKPT_POOL_MIB=<large>`; there is no "unlimited" value. An invalid value means ceiling `0` (refuses everything) |
| B22 | IKCS fusion with a temporary activation | on **if the block is compiled** | `glue-extra.cu:381` | `GGML_IKCS_TMP=0` |
| B23 | Weight ring (CUDA) | on | `mmvq.cu:2702-2709`; padded at `3404-3411` | `GGML_CUDA_MMVQ_CONTIG_RING=0`, `GGML_CUDA_MMVQ_RING_PADDED=0` |

**B21 is not silent.** When the ceiling refuses an allocation, the code logs

```
checkpoint device pool ceiling: refusing allocation on <buffer type>
```

(`src/llama-context.cpp:4509-4510` and `4600-4601`) and the caller drops the
snapshot (`write_failed`). It never aborts. An earlier analysis described this as
a silent refusal; the warning is present. What is missing is an explicit
"unlimited" setting.

**B23** (weight ring) is compiled only for CUDA (`mmvq.cu:2702,3404` exclude
`GGML_USE_HIP` and `GGML_USE_MUSA`) and additionally requires an NVIDIA device
with Ampere or newer (`mmvq.cu:2708`). On the MI50/gfx906 pair it is not active
at all.

## 3. Changes that change observability

| # | Behaviour | Default | Evidence | Kill switch |
|---|---|---|---|---|
| B24 | Client/model content is redacted from logs (`<len=... hash=...>`) | on | `src/log-redact.h:11-24` | `LLAMA_LOG_NO_CONTENT=0` (also `false`, `off`, `no`) |
| B25 | Log lines are capped at 8 KiB | on | `common/log.h:65`; `common/log.cpp:601-611` | `LLAMA_LOG_MAX_LINE_BYTES=0` |
| B26 | 401 log line includes peer IP, method/target and `key_sha256[:12]` | on | `tools/server/server-http.cpp:407-416` | None (always logged) |
| B27 | 204 responses are bodyless without `Content-Length: 0` | on | `server-http.cpp:797-812` | None |

## 4. What is *not* on by default

For completeness, these fork features are opt-in: KV admission
(`--kv-admission*`), slot-operation endpoints (need `--slot-operation-engine-id`),
QaSplit adaptive (`U_HIP_QASPLIT_ADAPT`), decode priority
(`NVIDIA_IK_DECODE_PRIO_PROMPT_TOKENS`), FA B4 (`GGML_FA_B4`), gfx906 FA and MMQ
(`GGML_HIP_FA_P906`, `GGML_HIP_MMQ_P906`), GDN tensor-core (`GGML_CUDA_GDN_TC2`),
GDN column-thread (`GGML_GDN_COLTHREAD`), C1 PP transport
(`GGML_HIP_C1_HANDOFF`), the CPU PP runners (`LLAMA_BUILD_C1_PP`,
`LLAMA_BUILD_C0_PP_FIXTURE`), the G1 test hook, pinned IO
(`GGML_HIP_IO_PINNED`), input batching (`GGML_SCHED_INPUT_BATCH`), the Meta token
graph (`GGML_HIP_AR_TG` / `GGML_META_TOKEN_GRAPH`), shared-Q8 matchers
(`GGML_CUDA_MMQ_SHARE`, `GGML_CUDA_Q8_SHARE`), MTP adaptive depth
(`LLAMA_MTP_ADAPTIVE*`), and the FA pi8v2 tuning knobs on CUDA.
