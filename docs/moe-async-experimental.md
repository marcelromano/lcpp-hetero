# Native HIP MoE miss dispatch (experimental, t2262)

**NO-GO, do not enable.** R1 aborted N1/N2 at warm-up and the following arms
had two VRAM allocation OOMs. R2 separates DMA from CPU results, but its authorized
N2-only smoke did not reach health within150s (warm-up began at114.36s; no native
layer-plan log or c2b was captured). That smoke had no OOM. No performance or
quality gain is established; the conditional full screening was NOT opened.
Keep this OFF until a native end-to-end gate passes.

Off by default. `LLAMA_MOE_ASYNC=1` (N1) keeps a host routing barrier but
computes misses on a separate CPU worker while GPU kernels compute hits.
`LLAMA_MOE_ASYNC=2` (N2) additionally publishes router IDs and FFN inputs from
a GPU kernel to coherent mapped mailboxes: the host does not synchronize the
compute stream to read IDs. GPU split-wait/merge kernels wait for CPU planning
and CPU miss results. Neither mode inserts a compute-stream dependency on fills.
`LLAMA_MOE_ASYNC=0` or unset preserves the original path.

## Protocol and lifetime

- A backend registry extension (`ggml_backend_moe_async_api`) creates one CPU
  dispatcher plus a SEPARATE DMA worker per cache, an independent nonblocking fill
  stream and bounded pinned staging
  (at most16MiB). The model/cache owns immutable host expert weights and LRU.
- Per-layer coherent mapped mailboxes hold IDs, input activations, output slots,
  miss masks and miss results for up to32 tokens. Generation counters are never
  reset by the host. Every publishing GPU writer uses a system fence before the
  ready flag. Host publishes plan/results with release stores; device waits use
  volatile generation reads and system fences.
- The CPU worker is the sole mutator of native cache plans and completion publication.
  It makes NO HIP API calls, not even event queries: HIP's asynchronous APIs can
  block behind the SDMA/compute queues. The DMA worker posts completed tags back
  through a short-held mutex; HIP APIs never run while holding that mutex.
  The GPU cannot publish the next layer's inputs until the previous layer's
  merge has consumed its results. Generation ordering preserves repeated graph
  use without host per-layer synchronization.
- All current misses are CPU routes, including experts being promoted. Promotion
  invalidates its victim immediately, reserves the destination against eviction,
  and stays invisible to readers until the last bank's DMA event completes.
  Completion publishes the expert->slot mapping. Current hit/slot snapshots do
  not change. No reserved slot is a valid hit.
- Empty slots are seeded opportunistically within available staging capacity.
  Once full, at most one expert/layer/eighth lookup is promoted, prioritizing
  higher CRF misses. A full staging queue defers promotion, never the CPU miss.
  Sources are copied to pinned staging before H2D; stages are recycled only after
  their DMA events complete. No pageable asynchronous-DMA assumption is made.
- Teardown drains worker jobs and fill events, then synchronizes the device before
  freeing mailbox/staging allocations. These waits are teardown-only. GPU waits
  and worker publication waits are bounded; protocol failures abort the process
  rather than accepting fabricated results.

## Supported scope / caveats

HIP only; Swift/Qwen4Exp only; a single GPU; separate host-resident gate/up/down
experts; SwiGLU; no expert projection scales, up/gate biases, LoRA, rotated experts
or weight-before-FFN.
Unsupported combinations fail closed. Large batches retain the original cache
read/prefill path. This is not a port of the Avalon arena or O_DIRECT path.

CPU misses reuse existing CPU MUL_MAT_ID/SwiGLU kernels with masked IDs, including
IQ3_S and duplicate router ranks. Router weighting, post-expert normalization,
down bias and canonical rank reduction remain in the original GPU graph after
merge. The CPU interpreter caches only one scratch shape to bound RAM independently
of layers/verify shapes. `LLAMA_MOE_ASYNC_THREADS` defaults to12.

GPU graph capture is disabled in both native modes because host submissions and
generations are not capture-safe. The off path is unaffected. This can impose a
launch overhead independent of miss savings; measure it, do not assume a speedup.
The legacy `LLAMA_MOE_HOSTED` path is separate and its historical multithread
MAP_CUSTOM3 issue is not fixed or used by these modes.

`LLAMA_MOE_CACHE_MEM=1` enables per-lookup counters. Use server `-lv 4` to see
LLAMA_LOG_INFO telemetry. Hits/misses are DISTINCT experts per layer/lookup, not
router occurrences. Expert H2D excludes slot-map transfers and ordinary prefill
weight uploads. The native `routing_host_barrier` counter is1 in N1 and0 in N2.

## CPU validation

`test-moe-async-cpu` (CTest) covers F32/IQ3_S, 1/4/14/32-token shapes, threads1 vs12,
duplicate ranks, all/mixed/no misses, clamping and interpreter reuse. Standard
`test-backend-ops test -b CPU -o MUL_MAT_ID` must also pass. These tests do NOT
replace a native HIP end-to-end screening and a model-quality gate.

For the AMD test host (RX 7900 XT) use `numactl --cpunodebind=1 --preferred=1` (not `--membind=1`),
and monitor node1 MemFree in addition to cgroup anon+file/events. A global NUMA OOM
can happen below the cgroup limit and with memory.events oom/max unchanged.
No production NUMA policy, profile, arena or binary is changed by this feature.
