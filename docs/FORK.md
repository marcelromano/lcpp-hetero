# lcpp-hetero: a llama.cpp fork for heterogeneous AMD GPUs

lcpp-hetero is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT). It keeps the upstream engine, API and model format, and adds GPU
kernels, memory-management changes and server features aimed at machines that
mix AMD GPU generations - in particular an RDNA3 card next to a gfx906/MI50 -
and at MoE models such as Qwen4.

This document describes the `series/qwen4-hip` source snapshot
`550dc768fea8a5108a040cdd1e93dbeede984351`, whose upstream base is
`7a7142b20f012d06e9a351e3ab0bc9b6553b9475`. Other refs (`series/*`, `prod/*`,
`master`, `eval/*`) are not identical to this tree; where a feature exists
elsewhere but not here, this document says so. The `master` line is curated
over upstream `de699957b92f490efebad149665b0dccf127eaff`, and `prod/*` refs are
personal production snapshots over their own upstream bases. This is not a
supported release or a claim about a deployed executable. The 17 December 2026
refresh is recorded under [December production lineage](#december-production-lineage).

## Who this is for

- People running **AMD GPUs of different generations in the same process**,
  e.g. RX 7900 XT (gfx1100) + MI50 (gfx906). The fork adds per-architecture
  dispatch, a rank-splitting "Meta" backend and a C1 HIP handoff for that setup.
- People running **gfx906 (MI50/Vega 20)** at wave64. The fork carries a
  lane-packed MMVQ path, gfx906 Flash Attention variants and GCN MMQ tables.
- People serving **MoE / Qwen4-style models**, where the fork adds
  multi-column MMVQ, MTP/speculative tuning and a KV admission planner.
- People on **NVIDIA (sm_86 and newer)** who want the CUDA-only parts
  (weight ring, GDN tensor-core variant) and the same server features.

## The three things to know before reading further

1. **The fork is not stock by default.** Several changes are on without an
   opt-in: the glue-fusion mask defaults to "all ported bits on"
   (`ggml/include/ggml-glue.h:44-47`), the low-cost Flash Attention kernel is on
   for HIP (`ggml/src/ggml-cuda/fattn-vec-lc.cuh:519-534`), content is redacted
   from logs (`src/log-redact.h:11-24`), and the state file wire version depends
   on the model architecture (`src/llama-context.cpp:200-210`). See
   [behavior-changes.md](docs/fork/behavior-changes.md).
2. **Some features documented by the fork are not in this snapshot.** The
   MMVQ GCN2 block only compiles when the build defines `GGML_EXP_MMVQ_GCN2`
   (`ggml/src/ggml-cuda/mmvq.cu:1199`), and this tree never defines it. The
   same is true of the glue state-chain fusions that need `GGML_EXP_COLA`
   (`ggml/src/ggml-cuda/glue-extra.cu:16`). The `master` branch carries a
   profile file (`cmake/fork-target.cmake`) that defines those macros for its
   own tree, but that file is not part of this snapshot.
3. **Repository content is LF; a Windows checkout with `core.autocrlf=true`
   is CRLF.** Four vendored UI files are committed as CRLF. A checkout of this
   snapshot has 4970 CRLF files (2 mixed, 4 without line endings), including
   all 221 tracked `.cu` files. No executable statement changes with the
   checkout conversion; see [build.md](docs/fork/build.md#profiles) for the
   `git ls-files --eol` method.

## What the fork changes

The delta against upstream is 158 files, +24533/-683 (102 modified, 56 added).
It groups into these areas.

### GPU kernels (`ggml/src/ggml-cuda`)

- **MMVQ / MoE / quantization.** A wave64 MMVQ path with lane packing,
  DPP/`ds_swizzle`/`v_readlane` reduction and multi-column handling for MTP and
  MoE (`mmvq.cu:1199-2700`). A contiguous weight ring for CUDA
  (`mmvq.cu:2702-3406`). GCN MMQ tables and a MoE tile knob (`mmq.cu:266-296`).
- **Flash Attention.** New kernels: `fattn-vec-lc.cuh` (low-cost vector path,
  HIP), `fattn-p906k.cu` (gfx906), `fattn-b4.cu`, `fattn-pi8v2.cuh`,
  `fattn-kvq-gqa.cuh` (quantized K/V + GQA; CUDA sm80+, `__CUDA_ARCH__ >= 800`,
  `fattn-kvq-gqa.cuh:31`).
- **Fusions ("glue") / GDN / conv state.** A single switch rule for the decode
  fusions (`ggml/include/ggml-glue.h`), fusion matchers in `fusion.cu`, the
  state-chain kernels in `glue-extra.cu` and `ikcs-cf.cu`, a column-thread GDN
  decode kernel (`gated_delta_net.cu:782-803`) and a GDN tensor-core variant
  that is CUDA-only (`a7.cu:656-673`).
- **Dispatch / backend / allocator.** Per-architecture dispatch, checkpoint
  H2D staging, blocking-stream wait modes, a token graph cache, pinned IO and a
  "Meta" backend that splits a tensor range across ranks
  (`ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-alloc.c`).

### Context, state and memory (`src/`)

- Per-device checkpoints with a VRAM ceiling (`src/llama-context.cpp:4281-4300`).
- A layout identity (`ss-<16 hex>`) for serialized sequence state
  (`src/llama-state-layout.h:39-65`) and two wire versions, 4 and 5
  (`include/llama.h:49-50`, `src/llama-context.cpp:200-210`).
- A graph-slot cache (`src/llama-context.cpp:1925-1948`) and a state-IO
  geometry checker (`src/llama-state-io-check.h`).
- A per-resource capacity API (`include/llama.h:871-887`, `src/llama-memory.h`)
  used by all KV/recurrent caches and by the server's KV admission planner.

### Server and common (`tools/server`, `common`)

- KV admission (`--kv-admission*`), transactional slot operations with a ledger
  (`/slot-operations*`), QaSplit adaptive batching and decode priority.
- MTP/speculative changes: device rows, batch padding, an adaptive draft-depth
  controller, a host top-k prefilter with metrics.
- Log content redaction and a per-line cap; an attributable 401 log line; a
  bodyless 204 response.

## What does not change

- **The GGUF model format.** No file under `gguf-py/` or the GGUF writers is in
  the delta.
- **The public C API is additive.** `include/llama.h` gains 93 lines and removes
  none. Existing declarations keep their meaning.
- **The OpenAI-compatible routes.** The fork adds native llama.cpp routes
  (`/slot-operations*`), not `/v1/*` routes.
- **The upstream documentation.** No file under `docs/` of the upstream tree is
  modified by the delta; this document and `docs/fork/` are the fork
  documentation.
- **Upstream CLI behaviour.** Five CLI options are added
  (`common/arg.cpp:1720-1735`, `3602-3618`); none is removed.

## Feature status

Statuses describe the state of a feature in **this snapshot**, not its quality:

- **Stable** - compiled in this tree and enabled by default.
- **Experimental** - compiled in this tree but off by default (env var, CLI
  flag or OFF-by-default CMake option).
- **Compiled out** - behind a macro this tree does not define, or not present in
  this snapshot at all. A default build does not contain it.

| Feature | Where | Status |
|---|---|---|
| Glue decode fusions driven by `GGML_COLA` (gates, IKCS replay, IKCS2, L2 pair) | `ggml/include/ggml-glue.h:44-47`, `ggml/src/ggml-cuda/fusion.cu:2068,2185,2291` | Stable (mask defaults to `0xff`; `GGML_COLA=0` disables the mask-driven ones) |
| L2 pair matcher (`GGML_CUDA_GLUE_L2_PAIR`) | `ggml/src/ggml-cuda/fusion.cu:2429-2431` | Stable (compiled-in default on; `GGML_CUDA_SSM_CONV_L2=1` also enables it) |
| Extra state-chain / SK / FUSE2 fusions | `ggml/src/ggml-cuda/glue-extra.cu:16` | Compiled out (needs `GGML_EXP_COLA`) |
| Low-cost FA vector kernel (`GGML_FA_LC`) | `ggml/src/ggml-cuda/fattn-vec-lc.cuh:15,519-534` | Stable on HIP (on by default) |
| gfx906 FA (`GGML_HIP_FA_P906`) | `ggml/src/ggml-cuda/fattn-p906k.cu:398` | Experimental (HIP, default 0) |
| FA B4 (`GGML_FA_B4`) | `ggml/src/ggml-cuda/fattn-b4.cu:28` | Experimental |
| FA pi8v2 (`GGML_CUDA_FA_PI8V2`) | `ggml/src/ggml-cuda/fattn-pi8v2.cuh:954` | Experimental on CUDA (macro defined there) |
| FA KVQ/GQA (`GGML_CUDA_FA_KVQ_GQA`) | `ggml/src/ggml-cuda/fattn-kvq-gqa.cuh:450` | Stable on CUDA sm80+ when applicable (`__CUDA_ARCH__ >= 800`, `fattn-kvq-gqa.cuh:31`; default 1) |
| MMVQ wave64 GCN2 | `ggml/src/ggml-cuda/mmvq.cu:1199-2700` | Compiled out (needs `GGML_EXP_MMVQ_GCN2`) |
| MMVQ weight ring | `ggml/src/ggml-cuda/mmvq.cu:2702-3406` | Stable on CUDA only (NVIDIA Ampere+) |
| GCN MMQ table (`GGML_HIP_MMQ_P906`) | `ggml/src/ggml-cuda/mmq.cu:278-296` | Experimental (HIP, default 0) |
| GDN tensor-core v2 (`GGML_CUDA_GDN_TC2`) | `ggml/src/ggml-cuda/a7.cu:656-673` | Experimental, CUDA only |
| GDN column-thread decode (`GGML_GDN_COLTHREAD`) | `ggml/src/ggml-cuda/gated_delta_net.cu:782-803` | Experimental, HIP gfx906 |
| GDN MMA (documented by older fork docs) | not in this snapshot; `master` uses it at `ggml/src/ggml-cuda/gated-delta-net-mma.cu:107` and `gated_delta_net.cu:527` | Compiled out / absent |
| State layout identity and wire versions 4/5 | `src/llama-state-layout.h`, `src/llama-context.cpp:200-210` | Stable |
| Checkpoint device pool with 704 MiB ceiling | `src/llama-context.cpp:4281-4300`, `4509-4510`, `4600-4601` | Stable |
| Graph-slot cache | `src/llama-context.cpp:1925-1948` | Stable |
| MTP device rows / batch padding | `common/speculative.cpp:2097`, `src/llama-context.cpp:2660-2663` | Stable (kill switches) |
| Adaptive draft depth (`LLAMA_MTP_ADAPTIVE*`) | `common/speculative-adaptive.h`, `tools/server/server-context.cpp:1590-1597` | Experimental |
| Host top-k prefilter (`LLAMA_HOST_TOPK_FAST`) | `common/sampling.cpp:687-702` | Stable (on by default) |
| Log content redaction / 8 KiB line cap | `src/log-redact.h:11-24`, `common/log.h:65` | Stable |
| KV admission (`--kv-admission*`) | `common/arg.cpp:1720-1735` | Experimental |
| Slot operations (`--slot-operation-*`) | `common/arg.cpp:3602-3618` | Experimental |
| QaSplit adaptive / decode priority | `tools/server/server-context.cpp:5455,5461-5462` | Experimental |
| C1 PP transport (`GGML_HIP_C1_HANDOFF`) | `ggml/CMakeLists.txt:217` | Experimental (CMake OFF) |
| CPU PP stage runners | `src/CMakeLists.txt:81,93` | Experimental (CMake OFF) |
| Meta backend and token graph | `ggml/src/ggml-backend-meta.cpp:2398-2402` | Stable for split backends; token graph opt-in |

## Provenance and patch origins

The upstream MIT license and third-party notices are preserved. No exclusivity
is claimed over upstream code or over the ideas cited below; part of the kernels
was developed with assistance from AI agents.

| Area | Origin and adaptation |
|---|---|
| Memory, bounded checkpoints, hybrid restore | Original work on upstream serialization and memory; read limits before writes, per-resource accounting, recurrent snapshots. |
| Speculative state and slot operations | Original: MTP/Eagle3 hidden-line state preservation and cleanup in slot operations; transactional ledger with fencing and admission scope. |
| Sparse sampling, fast greedy, host top-k prefilter, `/metrics` series | Original on top of upstream samplers, with a fallback for non-eligible chains. |
| GPU decode fusions and shared quantization | Original on upstream primitives; guarded by macros. In this snapshot the ported mask-driven fusions default on (`GGML_COLA` unset = `0xff`); shared-Q8 matchers are opt-in. |
| MMQ GCN table | Backport of upstream PR #27841, commit `2df4b9551bbc2e1a4600fb85cf180c91aa3d7a2f`. |
| gfx906 extensions | Local work over upstream MMQ/vecdot and the GCN table: wave64 geometry, MMVQ/IQ, LDS/SWAR, load reuse and prefill tables. A related HIP runtime project, ML-gfx906, is cited in the code; no packaging from it is imported here. |
| COLA and convolution-state fusions, including channel-first (ikcs) | Local implementation. The code names the ik_llama.cpp project as inspiration for keeping convolution state outside the graph; this is not an import of its backend. |
| Flash Attention KVQ/GQA | Original: Q8_0 K, Q4_0 V, 256 dimensions, quantized queries and GQA tile reuse. PR #30792 and issue #29935 are related work, not code donors. |
| GDN MMA | Backport of upstream PR #29353, commit `62df1815bc053066761f4eac58e288f23778e164`, with earlier provenance in qvac-fabric PR257, commit `53f0027d8070715fe9ad2131f3201bb0001d4eed`. Isolated swizzle/ldmatrix helpers, local state-id adaptation, scalar replay of trailing snapshots and optional BF16 low-low product. The upstream copyright notice is preserved. |
| AllReduce HIP BF16 | Original pinned two-device copy-only staging with F32 tensors and BF16 transport. Upstream HIP support PR #27825 is related context; the CUDA pipeline is unchanged. Partial-rounding is not bit-exact in F32. |
| Build profiles and regression tests | Original integration work in this fork. |

Internal provenance labels in comments and log prefixes (`tNNNN`, `F-###`,
`GGML_EXP_*`) are kept so a published source tree corresponds to the tree the
release was built from. They have no public support meaning. Renaming them
would require a rebuild and a new validation of the recipe.

## Compatibility: the state contract

Sequence-state files are not simply "a llama.cpp state". A file carries a wire
version (4 or 5) and, from version 5 (and the tagged v4 replay variant), a
layout hash `ss-<16 hex>`. The version is chosen by model architecture:
`QWEN35` writes version 5 by default, every other architecture version 4
(`src/llama-context.cpp:201`), and `LLAMA_STATE_SEQ_FILE_VERSION=4|5` can pin it.
A checkpoint written by this fork for a Qwen35 model will not be accepted by a
stock build. See [state-and-checkpoints.md](docs/fork/state-and-checkpoints.md).

## Building

There is no `LLAMA_FORK_TARGET` in this snapshot. You configure the backend
directly (`-DGGML_HIP=ON -DAMDGPU_TARGETS=...` or `-DGGML_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=...`) and, if you need the experimental blocks,
define their macros yourself. The four fork CMake options are listed in
[build.md](docs/fork/build.md).

The `master` branch adds `cmake/fork-target.cmake` with `LLAMA_FORK_TARGET`
(`rtx3090` or `mi50`) and `GGML_CUDA_GDN_MMA_FOUR_TERM`. Its recipes are kept
here for provenance; they apply to that branch, not verbatim to this snapshot:

```sh
# master, RTX 3090 / CUDA 12.8
cmake -S . -B build-3090 -DLLAMA_FORK_TARGET=rtx3090 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_GDN_MMA_FOUR_TERM=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-3090 --target llama-server test-backend-ops -j3

# master, MI50 / ROCm 7.2.4
cmake -S . -B build-mi50 -DLLAMA_FORK_TARGET=mi50 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-mi50 --target llama-server test-backend-ops -j3

# master, 35B pair (2x MI50 + RX 7900 XT)
cmake -S . -B build-pair -DGGML_HIP=ON "-DAMDGPU_TARGETS=gfx906;gfx1100" \
  -DGGML_CUDA_FA_QUANTS=q4_0-q4_0,q8_0-q4_0,q8_0-q8_0,f16-f16 \
  -DGGML_HIP_C1_HANDOFF=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-pair --target llama-server test-backend-ops -j3

# master, 27B / RTX 3090, CUDA 12.8
cmake -S . -B build-27b -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-27b --target llama-server -j3
```

On `master` the profile selects sm_86 or gfx906, all-quants FA and the macros
of the historical stack. `-D` alone does not define a C/C++ macro unless the
CMake file wires it; those profiles do so explicitly. In this snapshot,
eleven of the profile's macros do not occur in the code at all and the profile
is not present. Do not mix libraries built from different trees or profiles:
state and resource layouts are part of the binary contract. NCCL/RCCL are
optional and their communication and performance are not tested by an
integration build that disables them. See [build.md](docs/fork/build.md) for
candidate commands against this snapshot; none was executed for this document.

## December production lineage

The 35B HIP build on RX 7900 XT + MI50 moved to the unified engine lineage,
with checkpoint memory limits, per-slot capacity accounting in unified KV,
shared prefixes and a fix for byte strides in the gfx906 quantized-V attention
path. The recorded shared-prefix test with a common system prompt reduced TTFT
by 60% for the second and third clients and VRAM by 1 GiB per board, with
identical output in that test. This is not a general decode speedup.

Qwen4 runs on RTX 3090 (CUDA) and on the RX 7900 XT + MI50 pair (HIP). The HIP
lineage includes masked-V handling on RDNA3 and HIP graph re-instantiation
rather than updating an existing executable graph. The 27B RTX 3090 deployment
remains on the `prod/27b-t2443` lineage. These are source descriptions, not a
release of the deployed executables.

| Source snapshot | Accelerator | What it captures |
|---|---|---|
| `series/hip-35b` | RX 7900 XT (gfx1100) + MI50 (gfx906) | Unified 35B build with the quantized-V byte-stride correction. |
| `series/qwen4-hip` | RX 7900 XT + MI50 | Qwen4 HIP build with masked-V and executable-graph corrections. |
| `series/qwen4-cuda` | RTX 3090 (sm_86) | Qwen4 CUDA build with portable slot state across KV stream counts. |
| `series/inkling-cuda` | RTX 3090 | Inkling CUDA build with odd-K MMQ and warp-based Q8_0 `set_rows`; recorded gains were +5.2% dec512 and +12.5% dec32k for that build comparison. |

Each branch is a curated source snapshot against its upstream base, not a
mirror of internal commit history. Internal reproduction notes and build-host
references were removed; no binary is bundled. The older `prod/*` branches and
tags are not replaced by these refs.

The 17 December 2026 refresh publishes current engine source trees as one
snapshot commit on top of each branch's previous public tip. Provenance is
named for verification only; the private development commits are not part of
the published history. All production snapshots remain rooted in upstream
`7a7142b20f012d06e9a351e3ab0bc9b6553b9475`, the same upstream base used by the
11 December `series/*` export.

| Public branch | Previous public tip | Provenance (private fork) | New snapshot commit | Tree | Scope |
|---|---|---|---|---|---|
| `series/hip-35b` | `0f9a4012bf0e39b3679088a05ea8f1514f158dcb` | `60fea1ed109bf609fe6c64adf62b35ea102a6170`, the 35B unified-KV lineage (its ancestor `9e6369c7c64ee17299c9cb51ac126daa77a257d0` plus the gfx906 quantized-V stride correction) | `13b41d3fb647d54f188e0561c60faba988702405` | `040d2cef8e1a29b84468a905864279946b4674e0` | RX 7900 XT + MI50 production source |
| `series/qwen4-hip` | `c77af798a09d58fec08534e3cc3d1d7950baeb5c` | `e07a7be9f6e35f2f3fa6d9fabbaf2bc35517df85`, the Qwen4 AMD source deployed in the pair's on-demand service | `550dc768fea8a5108a040cdd1e93dbeede984351` | `d128e14c0270ead7abc802d75b480b2488ac2793` | RX 7900 XT + MI50 production source |
| `series/qwen4-cuda` | `8c019898b74e7b51c57d27f29aaf4e80e91a0b59` | `6531dc137f6af325f75e6286b12aacd082a3830c`, the portable slot-state variant deployed on the RTX 3090 | `68ff7905829d4045c6881532430418dc01d5dcce` | `4f230730c5e728e424c8263adf121ca34636aed5` | RTX 3090 production source |
| `eval/f1052-alavancas-n1` | `550dc768fea8a5108a040cdd1e93dbeede984351` (the refreshed `series/qwen4-hip`) | `168c90d318202b42093b1295903212dd877fc85e`, an opt-in change that separates MTP lookup from hysteresis | `7c95f5e1dd87d685748e6834238fcd3c1971d453` | `76613b0142cc22776db33a729f4dc699328adbfa` | **Evaluation only**, RX 7900 XT + MI50 |

The annotated tag `prod/35b-t2781` points at the refreshed `series/hip-35b`
snapshot. It labels the source lineage only: no binary is bundled and no binary
hash was re-measured by the documentation refresh.

`eval/f1052-alavancas-n1` is published so the experiment can be inspected; it
was **not promoted to production** because its fidelity comparison was
inconclusive. It must not be read as a deployed source tree or as a claim about
the current service. `series/inkling-cuda`, `eval/c1-q8-load32`,
`eval/c2-moe-halfwave`, `eval/c3-two-rows-b1` and all `prod/*` branches and tags
are unchanged by this refresh. The earlier `eval/c2-moe-halfwave` branch already
carries the half-wave dispatch change that is now also present in the refreshed
`series/qwen4-hip` production snapshot; that branch is not rewritten.

Publication transformations: internal-only reproduction notes are omitted;
line endings in the index are LF except for four vendored UI files; comments and documentation strings that
named test hosts or container identifiers were rewritten to functional
descriptions without changing executable statements; internal task labels and
build macro names remain as in the existing public refs. No binary, environment
file or service unit is included. No build or GPU measurement was performed for
this documentation refresh; the gates recorded for the underlying engine
lineages still apply.

## gfx906 decode and small-batch MTP (llama.cpp #31772)

The lane-packed MMVQ design packs `64 / lanes_per_row` rows into each wave64,
with quant-specific compile-time geometry and, where applicable, multiple
serial rows per lane. Inside a lane group the default reduction uses DPP row
operations - `quad_perm` (`0xB1`, `0x4E`), `row_half_mirror` (`0x141`) and
`row_mirror` (`0x140`) at `mmvq.cu:1282-1286`; the `upstream_order` variant
uses the mirrored sequence at `mmvq.cu:1275-1279`. The `ds_swizzle xor16`
step is at `mmvq.cu:1289` (and `:1272` in the `upstream_order` branch); the
`v_readlane` step, which reads lanes 0 and 32, is at `mmvq.cu:1292-1293`.
Upstream HIP already reduces with DPP and swizzle
(`7a7142b20:ggml/src/ggml-cuda/common.cuh:529-565`), so these instructions are
not new in themselves: what differs here is the lane packing and the float
summation order. The `__launch_bounds__` waves-per-EU parameter and the
optional GCN2 V2 waves-per-EU setting constrain the compiler's VGPR allocation;
some variants also trade occupancy against LDS use. These are controls, not
proof of unchanged occupancy: no per-kernel occupancy or VGPR measurements were
recorded. Changing reduction order can change greedy output.

There is no promoted wave64 GDN/MoE speedup to claim for `n_tokens = 2-3`
with MTP. The chunked WY GDN kernel was a prefill experiment (PP8192 -90.72%,
PP32768 -78.91%) and was rejected. The separate colthread+DPP decode kernel
showed +9.41% TG c2 in a follow-up, but failed the quality gate (top-1 0.9094
against a 0.915 threshold). TG c2 is not a direct measurement for two draft
tokens. The dedicated MoE decode port regressed TG c1 by 0.97%; production
keeps the multi-column i-quant MMVQ path on the upstream dispatch for MTP
verification because model-level quality regressed even though the isolated
kernel passed. The per-shape graph experiment (`LLAMA_MTP_LAUNCH`) was not
promoted: an ABBA measurement on the RTX 3090 was +0.05%, and the launch
timeline already showed overlap. That experiment is separate from MTP itself
and from the opt-in adaptive draft-depth controller documented in
[runtime-options.md](docs/fork/runtime-options.md).

## Validation and limits

- No build, no test and no GPU run was performed for this document. Every
  statement is a source reading; performance figures above are quoted from the
  existing published fork notes, not measured for this refresh.
- The publication review of a binary requires a full `llama-server` and
  `test-backend-ops` build for the matching profile, plus the CPU resource and
  admission tests without external models. Restore cases with a model need a
  test GGUF; example paths are not real installations. Synthetic generators in
  `tests/b3` produce weights, not trained models.
- A build on a machine without a GPU does not prove kernel execution,
  numerical fidelity, serving, two-device AllReduce or checkpoint safety.
  Numerical behaviour, snapshots, concurrency and performance must be
  revalidated against the exact tree before promotion.
- The snapshot is not a complete build recipe. Some code paths need macros that
  only the `master` profile defines (see above).
- The fork's new FA kernels, the MMVQ GCN2 wave64 path, the glue fusions and
  the C1 HIP handoff have no targeted numerical test in this tree. Absence of a
  test is not evidence of a bug, and presence of a kernel is not evidence of
  numerical equivalence with upstream.
- The state blob layout is versioned but not documented byte by byte; the
  identifier tells you whether two builds agree, not how to parse the payload.
- Two sanitization changes in one old 27B snapshot separated the published tree
  from its declared tree: a test's default directory was made portable and a
  test-host label was replaced by a functional description. No binary source
  file was changed by that cleanup.

Snapshots are personal and unsupported.

## Documentation map

| If you want to know... | Read... |
|---|---|
| what changes by default and how to turn it off | [behavior-changes.md](docs/fork/behavior-changes.md) |
| every environment variable, CMake option and CLI flag | [runtime-options.md](docs/fork/runtime-options.md) |
| how to build for gfx906, RDNA3, the pair, or sm_86 | [build.md](docs/fork/build.md) |
| how state files, wire versions and checkpoints work | [state-and-checkpoints.md](docs/fork/state-and-checkpoints.md) |
| where a feature lives in the source | [code-tour.md](docs/fork/code-tour.md) |
| which source snapshot and production lineage this describes | the sections "What the fork changes", "December production lineage" and "gfx906 decode and small-batch MTP" above |
