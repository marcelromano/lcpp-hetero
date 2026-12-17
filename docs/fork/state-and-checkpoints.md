# Sequence state, wire versions and checkpoints

This page explains the part of the fork that decides whether a saved sequence
state can be restored: the file contract (`ss-<hex>`, wire versions 4 and 5),
the device-checkpoint pool, and the geometry checks around them. Pointers are
to the `series/qwen4-hip` snapshot `550dc768f`.

## Why there is a contract at all

`llama_state_seq_*` writes the KV cache and the recurrent state of a sequence
plus the draft/MTP state. Upstream versions that blob with a single number
(`LLAMA_STATE_SEQ_VERSION`, 4). A rebase can change the bytes without changing
that number: the fork's header records exactly such an incident, where a rebase
changed the state from 722,829,372 to 765,521,352 bytes and the restore failed
with "mismatched layer count" while the version and the advertised `kv_layout`
stayed the same (`src/llama-state-layout.h:5-8`). The fork therefore adds a
**layout identity** derived from what actually goes into the file.

## Wire versions

| Constant | Value | Meaning | Pointer |
|---|---|---|---|
| `LLAMA_STATE_SEQ_VERSION` | `4` | base wire version, upstream-compatible header | `include/llama.h:49` |
| `LLAMA_STATE_SEQ_VERSION_LAYOUT` | `5` | version that carries the layout hash | `include/llama.h:50` |
| `LLAMA_STATE_SEQ_SCHEMA_REV` | `1` | schema revision folded into the layout hash | `include/llama.h:51` |
| `LLAMA_STATE_SEQ_MAGIC_REPLAY` | `0x67677372` (`'ggsr'`) | tag for v4 replay files that carry the layout hash | `src/llama-context.cpp:5249-5252` |

Version selection at context creation:

```c
state_seq_version = model.arch == LLM_ARCH_QWEN35
                  ? LLAMA_STATE_SEQ_VERSION_LAYOUT   // 5
                  : LLAMA_STATE_SEQ_VERSION;         // 4
if (LLAMA_STATE_SEQ_FILE_VERSION == "4") state_seq_version = 4;
else if (== "5") state_seq_version = 5;
else throw "LLAMA_STATE_SEQ_FILE_VERSION must be 4 or 5";
```

(`src/llama-context.cpp:200-210`)

So by default a **Qwen35** model writes version 5 and every other model writes
version 4. `LLAMA_STATE_SEQ_FILE_VERSION` pins either value; any other value
aborts context creation.

## The layout hash `ss-<16 hex>`

`src/llama-state-layout.h` builds a descriptor from the container version, the
schema revision, the architecture, the K/V/S types and sizes per layer, the V
transpose, the attention rotation and the number of streams
(`src/llama-state-layout.h:10-15`). The descriptor is hashed with FNV-1a 64 and
formatted as `ss-%016llx` (`src/llama-state-layout.h:39-62`). The same identifier is published in
`/slots` (`state_layout`, `state_contract`) and in the slot-operation envelope,
so a client can compare two engines before trying a restore
(`tools/server/server-context.cpp:7226-7242`).

The base layout string is `upstream-v1.0.0-rotation`
(`src/llama-state-layout.h:65`), and the full `kv_layout` advertised by the
server is `upstream-v1.0.0-rotation+<ss-id>` (`server-context.cpp:7239`).

## Save and restore

Save writes the magic and version, then - for version 5 or a tagged v4 replay
file - the 64-bit layout hash (`src/llama-context.cpp:5249-5252,5282-5289`). Restore
checks in this order:

1. magic and version against the context (`state_seq_check_file_kind`,
   `src/llama-context.cpp:5264-5272`);
2. if the file has a layout, the hash (`:5282-5289`).

On failure the restore returns 0 and sets an error string:
`state_version_mismatch` when the version or magic is wrong,
`state_layout_mismatch` when the hash is wrong - including a base-v4 file with
the replay magic against a v5 context (`src/llama-context.cpp:5268-5270`).
Header comments say that the caller reprocesses the prompt; that path was not
traced end to end to the server (`src/llama-state-layout.h:14-16`,
`src/llama-state-io-check.h:14-16`).

Compatibility inferred from the checks above, not from a cross-engine run:

| File | Reader | Result |
|---|---|---|
| v5 (layout) | stock v4 reader | rejected at the header (version mismatch) |
| v4 base | stock v4 reader | accepted structurally; content may still not match if the rollback strategy differs |
| tagged v4 replay (`'ggsr'`) | stock v4 reader | rejected (magic differs), by design (`llama-context.cpp:5249-5252`) |
| v4 base | fork | accepted if the context's version is 4 |
| v5 | fork with the same layout | accepted |
| v5 with another `ss-<hex>` | fork | rejected with `state_layout_mismatch` |

This table is inferred from header checks; no fork/stock restore round trip was
run for this document.

The rollback-strategy warning is in `src/llama-state-layout.h:22-31`: two v4
engines can announce the same contract while writing incompatible recurrent
sections (replay of pending entries vs. snapshot rollback).

## Device checkpoints and their pool

Checkpoints can live in VRAM instead of host memory. The pieces:

- **Plan**: `src/llama-checkpoint-plan.h` decomposes a logical byte range of a
  split tensor into the contiguous pieces each device really owns, so the save
  becomes local D2D copies instead of peer copies. It is a pure function and is
  tested on CPU (`tests/test-checkpoint-plan.cpp`).
- **Ceiling**: `LLAMA_CKPT_POOL_MIB` (default `704`) caps the resident VRAM of
  the checkpoint pool. Allocations above it are refused, with
  `LLAMA_LOG_WARN("checkpoint device pool ceiling: refusing allocation on %s")`
  at `src/llama-context.cpp:4509-4510` and `4600-4601`; the snapshot is dropped
  (`write_failed`), the process continues. An invalid value means a ceiling of
  `0`, i.e. every allocation is refused.
- **Per-sequence limit**: `LLAMA_CTX_CHECKPOINTS_DEVICE` (0..2, server side)
  caps live device snapshots per sequence; a refusal falls back to host memory
  (`tools/server/server-context.cpp:3250-3266`).
- **Async save**: `LLAMA_CTX_CKPT_ASYNC_STREAM` (default on) uses a copy stream
  (`src/llama-context.cpp:6462-6470`).
- **Geometry check**: before any state-IO copy is queued,
  `src/llama-state-io-check.h` validates that `offset + size` fits the tensor,
  on both the write and read sides. An inconsistency throws
  `std::runtime_error`, which the callers turn into "no checkpoint"; the
  header comment says the slot reprocesses the prompt, but that path was not
  traced to the server (`src/llama-state-io-check.h:3-21`).
  `T2696_TRACE` prints every accepted transfer.

`LLAMA_CKPT_POOL_MIB` has no "unlimited" value: the only way to effectively
remove the ceiling is to set a very large number.

## Restore limits and the resource API

`llama_state_seq_limits` (`include/llama.h`, used by the server bridge at
`tools/server/server-context.cpp:4694-4714`) describes restore limits and lets
the caller observe/consume the resources a restore touches, including a
`before_tensor_write` hook. The capacities it checks come from
`llama_memory_get_resource_capacity` (`include/llama.h:871-887`), which reports
attention cells and recurrent rows per sequence, with a stream id and a
rollback-group count. This is also what the server's KV admission planner uses.

## Practical checklist

- Comparing two engines: compare `state_contract` / `ss-<hex>` first; equal ids
  mean the layout descriptor matched.
- Moving a Qwen35 state between fork and stock: expect it to fail. Set
  `LLAMA_STATE_SEQ_FILE_VERSION=4` only if you know both sides write the base
  format.
- Debugging a refused restore: look for `state_version_mismatch` /
  `state_layout_mismatch`; `T2696_TRACE=1` shows the tensor-level transfers.
- Tuning VRAM: `LLAMA_CKPT_POOL_MIB` and `LLAMA_CTX_CHECKPOINTS_DEVICE` are the
  two knobs; the first caps the process-wide pool, the second the per-sequence
  device snapshots.

## Known gaps

- The byte layout of the state blob is versioned but not documented field by
  field.
- `src/llama-state-layout.h:20` says `tests/test-state-layout-id.cpp` covers the
  layout identifier. That file does not exist in this snapshot; the statement is
  a pending reference.
- Cross-engine restore (fork file read by stock, or the reverse) has not been
  tested; the table above is derived from the header checks, not from a run.
