# Working on SCALA

SCALA keeps streamed context state in pinned host memory and moves each
layer's active state through reusable GPU buffers. SGLang still owns prefix
matching, page and recurrent slot identities, and request scheduling.
SCALA adds constraints on when freed pages are safe to reuse.

Without `--enable-scala`, [`get_kv_cache_configurator_class`](../mem_cache/kv_cache_configurator.py)
selects native pools and [`_init_scala_runtime`](../model_executor/model_runner.py)
returns without installing hooks. Native admission and graph replay must not
require a SCALA ledger, pinned SCALA buffers or JIT compilation of transfer ops.

## Dependency notices

SCALA uses existing dependencies without vendoring code. Retain the
[repository license](../../../../LICENSE) and per-file SGLang, vLLM and
NVIDIA notices. When redistributing builds, preserve the applicable notices
for PyTorch, NumPy and msgspec (BSD-style), TVM FFI and DLPack (Apache-2.0),
libnuma (LGPL-2.1), pytest (MIT), and any bundled components. CUDA and
optional NIXL remain subject to their own terms.

## Follow one forward pass

Paths below are relative to this directory unless marked as repo-root paths.
A scheduling unit is one decode step or one prefill batch (possibly a chunk
of a longer prompt). It can include multiple requests.

1. `../managers/schedule_batch.py` calls `MembershipLedger.extend_snapshot` or
   `decode_snapshot`. The immutable snapshot travels with the batch through
   `../model_executor/forward_batch_info.py`. Use that snapshot, not the
   scheduler's live request list: overlap scheduling can already be preparing
   the next batch.
2. `../model_executor/model_runner.py` calls `ScalaEngine.begin_unit_checked`
   in `engine.py`. It checks the execution path before submitting transfers.
   `begin_unit` updates copy ranges for each state family and prepares either
   the decode program or the first prefill copies.
3. `../layers/radix_attention.py` and `../layers/radix_linear_attention.py`
   bracket access to state. Check `../models/deepseek_v2.py` for a model-level
   wrapper around multiple attention calls. Each streamed layer needs one
   matching pair of hooks around **all** uses, including early KV writes.
4. `finish_unit` ends submission. It does not generally mean that host memory
   is ready for an external reader. See the write-back rules below.

## What occupies memory

A state family groups streamed layers with compatible per-rank tensor
geometry (layout, dtype, row count and stride), ownership and write-back
rules. See `families.py`, `dense_pool.py`, `hybrid_pool.py` and `canonical.py`.

| State | What to load from pinned host memory | What to write back |
| --- | --- | --- |
| Paged KV (GQA or MLA) | Active history pages for this layer | Exact newly written token rows, excluding the reserved page |
| Recurrent (GDN or KDA) | Active request slots, initialized as described below | Full updated slots, including checkpoints written this unit |

Each family has its own set of reusable HBM layer buffers (arenas in code).
The host copy is authoritative after write-back. Resident layers keep their
state in HBM and bypass both the copies and the transfer handshake.

**Fewer transfers do not imply a smaller allocation.** The buffers preserve
SGLang's physical page and slot IDs. Skipping an inactive page saves traffic,
but its row positions still exist in the HBM buffer. A fixed buffer count
does not imply a fixed byte footprint as pool capacity grows.

### Hybrid models: independent buffer schedules

`build.py` orders consumers by model layer. Within each family, remove
resident layers, then assign streamed layer number `i` (starting at zero)
to buffer `i % arena_count`. Never use the global layer ID for this modulo.
`slot_base + buffer` selects a copy stream and a state word, not a request slot.

For example, the first eight layers of fully streamed Kimi Linear use:

```text
Model layer     0   1   2   3   4   5   6   7
Family         KDA KDA KDA MLA KDA KDA KDA MLA
Family buffer   0   1   0   0   1   0   1   1
```

Loading layer 2 must wait for layer 0's write-back. Layer 3's MLA prefetch
can start independently, even though its job is submitted later.
Independent streams still share physical copy engines and link bandwidth.

| Model | Streamed buffers per family |
| --- | --- |
| Dense Qwen3 | 2 GQA by default (`SGLANG_SCALA_ARENA_COUNT` must divide the layer count) |
| Qwen3.8-27B | 2 GQA + 6 GDN, fixed by the adapter |
| Kimi Linear 48B-A3B / K3 | 2 KDA + 2 MLA by default; `SGLANG_SCALA_MLA_ARENA_COUNT` changes only streamed MLA |

A fully resident family needs no streaming buffers. With only one streamed
MLA layer left, set its count to 1 explicitly. When changing counts, keep
pool sizing, layer bindings, stream indices and graph capture consistent.

## CPU mirror and page lifetime

`allocator.py` mirrors the order of the device free list. Keep allocation,
grouped frees and sorting in sync on both sides. `tree_cache.py` records host
page IDs on Radix nodes. After a prefix insertion deduplicates pages, adopt
the tree's actual IDs, not the request's original allocation.

For example, A uses pages [2, 3, 8] and B uses [2, 5]. Decode needs [2, 3, 5, 8].
`membership.py` counts references and edits the sorted union only when a
count crosses zero. If A exits, B still needs page 2. Prefill builds its own
prefix union without changing the running decode counts. Do not introduce a
GPU page-table readback or rescan every request's history on each token.

Leaving the active union, eviction from the tree and safe physical reuse
are three different events. A queued copy can still name a freed page.
`retire_scala_pages` advances a two-epoch quarantine at scheduler boundaries.
If quarantined pages cover a decode shortfall, the [scheduler](../managers/scheduler.py)
can skip a step instead of retracting. Retirement must still run when no
forward runs, or decode could wait forever. The waiting decode gets first
use of the released pages before new prefills. Base admission decisions in
`prefill_budget.py` on immediately usable capacity, not eventual free space.

Recurrent slots need more than a list of IDs. A recycled slot may need zeros
for a fresh request or a donor checkpoint for copy-on-write (COW). In
`_FamilyBlocks._update_request_slots`, multiple destinations seeded from the
same donor require separate batches for repeated source ranges. Preserve the
tracked checkpoint destinations even when they are not active request slots.

## Transfer construction and synchronization

`program.py` coalesces consecutive IDs into runs. In the example above,
[2, 3] is one run; [5] and [8] are two more. Each direction packs three
arrays of uint64 values: source addresses, destination addresses and byte
lengths. Keep this layout in sync with the host-side C++ code in
`python/sglang/kernels/jit/csrc/kvcacheio/scala_transfer.cuh` (repo root).
`python/sglang/kernels/ops/kvcache/scala_transfer.py` JIT-loads it (CUDA 12.8+).

Reuse host-to-device (H2D) descriptors when the inputs are unchanged. The
paged key includes **mode and page version**: prefill and decode can have
equal version numbers but different pages. The recurrent key also includes
fresh, COW and tracked slots. Device-to-host (D2H) append rows can change on
every token even if no new page was allocated.

### Decode: one program, one graph replay

The [decode runner](../model_executor/runner/decode_cuda_graph_runner.py)
calls `ScalaEngine.launch_unit` via `pre_launch_hooks` after loading the batch
and immediately before replay. This is **one Python-to-native call**, not
one CUDA copy. Native code walks one job per streamed layer and issues
one `cudaMemcpyBatchAsync` per nonempty direction per job, outside the graph.
`cudaMemcpySrcAccessOrderStream` orders source access on the buffer's stream.
`cudaMemcpyFlagPreferOverlapWithCompute` is a hint, not a guarantee. Keep
ranges independent within a batch. Even an empty copy list must preserve
the layer's handshake.

Capture fixes buffer addresses and consumer order, not the active page list.
A second replay would wait for READY without a matching load. Skipping a
consumer would leave the copy stream waiting for CONSUMED.

```text
Per-buffer copy stream: load -> set READY -> wait CONSUMED -> write back -> next load
Captured graph:                 wait READY -> use state -> set CONSUMED
```

In `arena.py` and `decode_state_machine.py`, each buffer has a FIFO copy
stream and a graph-side synchronization stream. They use `cuStreamBatchMemOp`
to signal and wait on one reusable 32-bit device word (READY=1, CONSUMED=0).
Events connect the graph-side stream to compute. Signal CONSUMED after the
last state access, not necessarily the end of the transformer layer. FIFO
ordering protects pending write-back. Do not add a host or device-wide wait.

### Prefill: the same buffers, different synchronization

Prefill normally uses breakable CUDA graphs. Kimi with decode context
parallelism (`dcp_size > 1`) uses eager prefill. Both use CUDA events.

`begin_prefill_unit` primes the first layer of each buffer. At the layer
boundary, `prefill_wait_ready` waits for that buffer's event. After use,
`prefill_mark_consumed` records completion and queues write-back followed
by the next load on the same stream. The next user need not be layer i+2
on a hybrid model. Use the actual per-buffer layer order.

Keep event recording before waiting. Eager code between graph segments may
load kernels lazily. A device wait for a future host submission can deadlock
that load. Do not substitute the decode state-word protocol here.

### Completion and failure

CONSUMED means the **GPU consumer** finished, not that D2H finished. For
disaggregated serving, inspect `_join_canonical_writeback`,
`drain_canonical_writeback` and `nixl.py` before changing when a peer can
read host state or when pages can be released. A stream join orders GPU
work; a host reader may need an explicit drain.

If a unit fails after submission, `abort_unit` marks the engine unusable.
Do not clear that flag or retry the graph: a copy stream may be waiting
for a signal the failed unit will never issue.

## Extending model support

Start with `build.py` and the closest adapter: `qwen.py`, `qwen38.py`,
`kimi.py` or `kimi_k3.py`. Describe the layout, layer order and state
ownership there. Reuse the shared transfer and membership logic. For a new
layout, verify the actual per-rank storage, including scales and padding,
against pool sizing in `kv_cache_configurator.py`. Reject unsupported
combinations in `../scala_server_args.py` before graph capture.

## Tuning: earlier prefetch or fewer bytes?

If compute stalls waiting for READY, check the previous use of that buffer.
If reuse or write-back delayed the load while the link had spare bandwidth,
try another buffer **in that family** where supported. This buys prefetch
time at the cost of a full layer buffer. It does not reduce transfer volume.

If the link is saturated, test residency instead. `--scala-resident-layers`
takes zero-based global layer IDs at launch on Kimi Linear 48B-A3B and K3.
KDA and MLA IDs can be mixed; leave at least one family streaming. Omit the
flag for all-streamed operation (required for disaggregated serving). See
[resident layers](../../../../docs/docs/advanced_features/scala.mdx#resident-layers).

There is no automatic placement. For an offline sweep at fixed workload
and pool capacities, compare **transfer time saved per extra GB of HBM**:

1. Per rank, estimate the full-duplex transfer floor per step as
   `max(H2D_bytes / H2D_BW, D2H_bytes / D2H_BW)` using effective directional
   bandwidths. This is a bandwidth bound, not a prediction of stalls.
2. Rank candidate sets by the reduction in that time divided by the **net**
   increase in allocated state HBM. With one limiting direction, this is
   equivalent to ranking by bytes avoided in that direction per GB. Test
   traffic reductions with zero or negative memory cost first.
3. Measure the best candidates. Equal byte counts can hide different waits
   depending on layer spacing. Stop adding residents once the latency target
   is met; the same HBM might serve more concurrent requests instead.

MLA reads grow with unique active context; only new rows go back. Each
resident MLA layer needs its own full buffer. KDA moves whole states both
ways, but residency pays for the entire slot pool, including checkpoints.
Count buffers that disappear: on Kimi Linear, keeping 19 KDA layers resident
can cost **more** HBM than keeping all 20 (19 + 2 buffers versus 20 + 0).

## Validate the change

Quick CPU checks from the repository root with SGLang's test dependencies:

```sh
python -m pytest -q test/registered/unit/scala/test_scala_runtime_selection.py \
  test/registered/unit/scala/test_scala_scheduler_hooks.py \
  test/registered/unit/scala/test_membership.py \
  test/registered/unit/scala/test_decode_state_machine.py
```

For shared hooks, also check native tests with SCALA disabled. Pick further
tests in [the SCALA suite](../../../../test/registered/unit/scala/) by risk:

- Shared pages and checkpoint reuse: `test_membership_property.py`,
  `test_radix_eviction_quarantine.py`, `test_recurrent_checkpoint.py`.
- Progress after retraction: `test_scala_decode_bubble_admission.py`.
- Descriptors and launch order: `test_engine_blocks.py`, `test_program.py`,
  `test_scala_runner_wiring.py`.
- Buffers and residency: `test_kimi_pool_binding.py`, `test_resident_layers.py`,
  `test_scala_configurator.py`.
- External readers: `test_scala_canonical_drain.py`, `test_scala_pd.py`.

CPU tests check the expected graph structure, not actual CUDA ordering.
On GPU, `test_engine_cuda.py` exercises prefill followed by two decode
replays; `test_qwen38_engine_cuda.py` stresses reuse across 128 queued
replays. Neither proves model output parity. For a serving smoke test,
start from [the launch example](../../../../docs/docs/advanced_features/scala.mdx#serving).

For hot-path changes, compare against the prior SCALA revision on the same
GPU and workload. Include a dense and a hybrid model when changing shared
logic. Check outputs against native SGLang and exercise shared prefixes and
request turnover when touching ownership. Report prefill time, decode
throughput, context-state HBM and bytes transferred per step in each
direction. State which layers were resident and what you could not test.

In `/server_info`, read `scala_transfer_stats` before and after measurement.
Divide the changes in `decode_h2d_bytes` and `decode_d2h_bytes` by the change
in `decode_programs` for bytes per decode step.
`build_ns` and `enqueue_ns` measure host work, not GPU copy duration.

### Equal-HBM comparison (iso-HBM)

This asks how much work each system can serve under the same per-rank
memory cap, not whether the same batch fits. Say whether the cap covers
**allocated context state** or **total peak GPU memory**. Report both.
`scala_transfer_stats.device_bytes` counts all streamed buffers, resident
pools (including unused capacity, padding and checkpoints) and control
words. It is not peak HBM. Account for host DRAM separately.

Replay the same requests, arrivals, prefix sharing and output lengths with
matched precision, kernels, parallelism and checkpoint policy. Let native
SGLang, HiCache and SCALA tune pools and admission under the cap. Size
HiCache's host tier independently. Report achieved batch size, queueing,
retractions or failures, throughput, TTFT and inter-token latency through
drain. Offered concurrency is not the number of requests actually running.
