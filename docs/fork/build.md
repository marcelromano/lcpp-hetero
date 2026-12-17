# Building lcpp-hetero

This page covers the build surface **of the fork**: the backends and targets it
supports, the CMake options it adds, and the macros that decide which kernels
exist. It does not repeat the upstream build guide.

Scope note: this page describes the `series/qwen4-hip` snapshot `550dc768f`.
The fork's `master` branch carries an extra profile file
(`cmake/fork-target.cmake`) that is **not** part of this snapshot; see
[Profiles](#profiles) below.

## Backends and targets

| Backend | CMake | Target | What it exercises |
|---|---|---|---|
| HIP / ROCm | `-DGGML_HIP=ON` (`ggml/CMakeLists.txt:216`) | `-DAMDGPU_TARGETS=gfx906` (`ggml/src/ggml-hip/CMakeLists.txt:36-37`) | MI50 / Vega 20, wave64 |
| HIP / ROCm | `-DGGML_HIP=ON` | `-DAMDGPU_TARGETS=gfx1100` | RX 7900 XT, RDNA3 |
| HIP / ROCm | `-DGGML_HIP=ON` | `-DAMDGPU_TARGETS=gfx906;gfx1100` | the heterogeneous pair (one binary, two architectures) |
| CUDA | `-DGGML_CUDA=ON` (`ggml/CMakeLists.txt:199`) | `-DCMAKE_CUDA_ARCHITECTURES=86` | RTX 3090 (sm_86) |

The HIP backend compiles the same `ggml/src/ggml-cuda/*.cu` sources
(`ggml/src/ggml-hip/CMakeLists.txt:63`), with `GGML_USE_HIP` defined
(`:82`) and the CUDA-to-HIP compatibility layer in
`ggml/src/ggml-cuda/vendors/hip.h`. Architecture decisions inside those sources
are made with `#if defined(GGML_USE_HIP)` and with the device compute capability
(`ggml/src/ggml-cuda/common.cuh`, `GGML_CUDA_CC_IS_*`), for example the MMVQ
parameter table by architecture (`ggml/src/ggml-cuda/mmvq.cu:117-158`).

### What compiles on which backend

The delta is not symmetric between HIP and CUDA. A knob can exist in the source
and still be a no-op on your backend:

| Code | HIP | CUDA | Pointer |
|---|---|---|---|
| MMVQ GCN2 wave64 block | only if `GGML_EXP_MMVQ_GCN2` | never | `ggml/src/ggml-cuda/mmvq.cu:1199` |
| MMVQ weight ring (contiguous / padded) | never | yes (NVIDIA Ampere+) | `ggml/src/ggml-cuda/mmvq.cu:2702,3404` |
| Low-cost FA vector kernel | yes (on by default) | never | `ggml/src/ggml-cuda/fattn-vec-lc.cuh:15` |
| gfx906 FA (`GGML_HIP_FA_P906`) | yes | never | `ggml/src/ggml-cuda/fattn-p906k.cu:20,398` |
| GDN tensor-core v2 | never | yes | `ggml/src/ggml-cuda/a7.cu:656` |
| GDN column-thread decode | yes | never | `ggml/src/ggml-cuda/gated_delta_net.cu:782` |
| Checkpoint H2D staging | yes | never | `ggml/src/ggml-cuda/ggml-cuda.cu:131` |
| Pinned state IO | yes | never | `ggml/src/ggml-cuda/ggml-cuda.cu:1343` |
| GCN MMQ table, MMQ MoE J | yes | never | `ggml/src/ggml-cuda/mmq.cu:266,278` |
| FA KVQ/GQA | never | yes, sm80+ (`__CUDA_ARCH__ >= 800`) | `ggml/src/ggml-cuda/fattn-kvq-gqa.cuh:31` |

Read the guards as "the code is compiled only there", not as "the feature is
tested there".

## Fork CMake options

Four options are added by the delta. All default to `OFF`.

| Option | Default | Defined at | What it enables |
|---|---|---|---|
| `GGML_HIP_C1_HANDOFF` | `OFF` | `ggml/CMakeLists.txt:217` | Adds `GGML_HIP_C1_HANDOFF` to `ggml-hip` (`ggml/src/ggml-hip/CMakeLists.txt:96-97`), compiling the C1 HIP transport (`ggml/src/ggml-cuda/c1-hip-handoff.cuh`). The fork documentation describes it as the handoff used by the heterogeneous pair (see the "December production lineage" section of `docs/FORK.md`); no test covers it. |
| `LLAMA_BUILD_C1_PP` | `OFF` | `src/CMakeLists.txt:81` | Defines `LLAMA_C1_PLAN_PROBE_ALLOWED` for the `llama` library and builds `test-c1-pp-stages`, `test-c1-owner` and `test-c1-allocator` (`src/CMakeLists.txt:81-90`). `src/llama-pp-stages.cpp` is compiled only into `test-c1-pp-stages`. |
| `LLAMA_BUILD_C0_PP_FIXTURE` | `OFF` | `src/CMakeLists.txt:93` | Builds the CPU-only `test-c0-pp-stages` fixture. |
| `LLAMA_G1_TEST_LATE_WRITE` | `OFF` | `tools/server/CMakeLists.txt:35` | Compiles `server-context.cpp` with `LLAMA_G1_TEST_LATE_WRITE`, which enables the late tensor-write test hook (`tools/server/server-context.cpp:4699-4712`). |

Nothing else in the fork is a new CMake option: the macro-gated kernels are
switched with `add_compile_definitions` from a profile, not with `option()`.

## Profiles

`cmake/fork-target.cmake` exists on the fork's `master` branch, not in this
snapshot. It declares:

- `LLAMA_FORK_TARGET` (`rtx3090` or `mi50`, empty by default);
- `GGML_CUDA_GDN_MMA_FOUR_TERM` (`OFF` by default) for the CUDA GDN MMA product;
- a list of `GGML_EXP_*` macros per target.

For `mi50` it defines, among others, `GGML_EXP_MMVQ_GCN2`, `GGML_EXP_COLA`,
`GGML_EXP_FA_LC` and `GGML_EXP_MMVQ_GCN2_IQ2S_LDS`; for `rtx3090`,
`GGML_EXP_CUDA_FA_KVQ_GQA`. Those names are exactly what the guards in this
snapshot test for.

Two cautions when reusing that profile against this snapshot:

1. Eleven of the profile's macros do not occur in this snapshot's code
   (for example `GGML_EXP_GDN_DEC2`, `GGML_EXP_CKPT_FAST`, `GGML_EXP_MMVQ_V5`,
   `LLAMA_EXP_SLOT_DFT`), and it does not define every macro this snapshot uses.
   It was written for a different tree lineage (`master` vs `series/*`).
2. `GGML_EXP_MMVQ_GCN2` and `GGML_EXP_COLA` are the two that decide whether the
   largest blocks of this snapshot exist at all. Without them, `mmvq.cu` after
   line 1199 and `glue-extra.cu` are not compiled (see
   [runtime-options.md](runtime-options.md)).

## Build targets

| Target | Why |
|---|---|
| `llama-server` | the serving binary; most fork features are server-side |
| `test-backend-ops` | kernel/op coverage, including the GDN cases (`tests/test-backend-ops.cpp`) |
| `mmvq-moe-multi-parity` | MoE / multi-column MMVQ parity; skips without a GPU (`SKIP_RETURN_CODE 77`) |
| `test-glue-env`, `test-checkpoint-plan`, `test-state-io-check`, `hc-post-parity` | CPU-only tests of the fork's own code paths |
| `test-c0-pp-stages`, `test-c1-*` | only with the OFF-by-default options above |

Candidate commands for this snapshot (no profile available):

```sh
# gfx906 + gfx1100 pair
cmake -S . -B build-pair -DGGML_HIP=ON "-DAMDGPU_TARGETS=gfx906;gfx1100" \
  -DGGML_HIP_C1_HANDOFF=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-pair --target llama-server test-backend-ops -j3

# RTX 3090
cmake -S . -B build-3090 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-3090 --target llama-server test-backend-ops -j3
```

These are not verified commands: no build was run for this document. They only
name the options that exist in this snapshot.

## Macros and the "published binary"

A literal sweep matches 51 `GGML_EXP_*` tokens, of which two are concatenation
prefixes (`GGML_EXP_MMVQ_DEC_`, `GGML_EXP_SK_`), leaving 50 complete names; 19
of those are `#define`d somewhere in this tree. Most are tuning defaults inside already
guarded blocks (for example `mmvq.cu:1348-1354`, `1372-1374`). The ones that
gate a kernel file body are defined at the point of use: `fattn-b4.cu` defines
`GGML_EXP_FA_LC` (HIP) or `GGML_EXP_CUDA_FA_PI8V2`/`GGML_EXP_CUDA_FA_KVQ_GQA`
(CUDA) before including the kernel headers (`ggml/src/ggml-cuda/fattn-b4.cu:7-16`). On HIP,
`fattn.cu:14-15` also defines `GGML_EXP_FA_LC` before including
`fattn-vec-lc.cuh`, so the vec-lc path is reachable from the main dispatcher as
well.
The macros that gate the largest blocks - `GGML_EXP_MMVQ_GCN2`,
`GGML_EXP_COLA`, `GGML_EXP_FUSE2` - have no definition in the tree.

A build from this tree therefore contains:

- the FA vec-lc kernel on HIP, FA pi8v2 and KVQ/GQA on CUDA (from
  `fattn-b4.cu`), plus the always-compiled matchers in `fusion.cu`;
- no MMVQ GCN2 block, no `glue-extra.cu`, no COLA q8 kernels, no SK/FUSE2
  fusions;
- no GDN MMA file (it does not exist in this snapshot).

If your binary came from the unpublished production profile, it may contain
some of those. This document cannot verify that: the profile is not part of the
snapshot.
