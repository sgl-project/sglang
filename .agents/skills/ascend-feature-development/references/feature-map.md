# Feature development map

Select the workflow for the affected component. Paths were inspected at
`e3af697c241e34fcadde2e6bd162f7ce21809b03` on 2026-12-22. Resolve them and their
callers again in the target checkout. Use the [support evidence guide](../../ascend-model-develop/references/environment-and-support.md)
to check the target configuration.

| Feature | Source starting points relative to repository root | First discriminating checks |
| --- | --- | --- |
| Graph execution | `python/sglang/srt/hardware_backend/npu/graph_runner/`, `python/sglang/srt/compilation/npu_piecewise_backend.py`, `python/sglang/srt/model_executor/` | Eager vs capture/replay; padded vs real batch; stable addresses and stream ownership. |
| Attention | `python/sglang/srt/hardware_backend/npu/attention/`, `python/sglang/srt/layers/attention/attention_registry.py` | Selected backend and forward mode; masks, positions, lengths and KV layout. |
| KV cache | `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py`, `python/sglang/srt/hardware_backend/npu/allocator_npu.py`, `python/sglang/srt/mem_cache/` | Cold vs reused prefix, page boundaries, retraction/eviction and index ownership. |
| Quantization | `python/sglang/srt/hardware_backend/npu/quantization/`, `python/sglang/srt/layers/quantization/`, `python/sglang/srt/model_loader/` | Checkpoint format vs loaded layout, scales and accumulation dtype; dispatch and operator availability. |
| MoE / HCCL communication | `python/sglang/srt/hardware_backend/npu/moe/`, `python/sglang/srt/layers/moe/moe_runner/ascend.py`, `python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py`, `python/sglang/srt/distributed/` | Single-rank oracle vs multi-rank route/dispatch/combine; collective ordering and per-rank token counts. |
| Prefill/decode disaggregation | `python/sglang/srt/disaggregation/ascend/`, `python/sglang/srt/disaggregation/` | Producer/consumer KV metadata and transfer completion; timeout, cancellation and reuse. |
| Speculative decoding | `python/sglang/srt/speculative/`, NPU attention and graph paths | Draft/verify state, accepted/rejected token paths, KV rollback, output distribution and iteration cost. |
| Context parallelism | `python/sglang/srt/hardware_backend/npu/attention/dcp.py`, `python/sglang/srt/hardware_backend/npu/attention/dcp_metadata.py`, shared attention/distributed code | Sequence partition vs absolute positions, gathered metadata and ownership; compare the actual configured CP mode with a non-CP oracle. |
| LoRA | `python/sglang/srt/lora/backend/ascend_backend.py`, `python/sglang/srt/lora/` | Base vs adapted weights, mixed adapters per batch, rank/scaling, adapter lifetime under replay. |

## Graph workflow

Follow the [graph walkthrough](graph-workflow.md) for eager/replay isolation,
capture boundaries, metadata and lifetime checks, and evidence requirements.

## Attention and cache workflow

Identify prefill, decode, mixed, or verification mode and the selected kernel.
Compare against a justified reference at boundaries: uneven lengths, page/tile
edges, empty work where supported, prefix reuse, and position/mask transitions.
For cache defects, follow allocate -> write -> read -> retain/free; track logical
token indices separately from physical pages. Check retraction/eviction when
the affected cache implements them.

For prefill/decode logprob drift, reuse the [KL workflow](../../kl-consistency-test/SKILL.md)
for token alignment and cold, prefill-hit and decode-hit comparisons.
NCCL settings do not control HCCL. Before expecting near-zero KL, check that
the selected NPU kernels and HCCL collectives are batch-invariant across the
actual shapes and that both paths see equivalent state. Calibrate tolerance
with a known-good run on the same NPU configuration. Shape-dependent drift
can mimic a cache bug. Follow [Ascend KL diagnosis](../../ascend-model-develop/references/model-debug.md#prefill-and-decode-kl-on-ascend)
to separate these effects.

## Quantization workflow

Inspect checkpoint metadata and the actual tensors after loading/repacking.
Confirm scale axes, block sizes, zero points, packing, output and accumulation
dtypes against the invoked operator contract. Compare layer outputs and then
model/task behavior; distinguish loader corruption from kernel error and
expected quantization loss. Check shape/device restrictions and released symbol
availability before enabling a fast path. Benchmark the shapes it really sees.

## MoE and communication workflow

Trace routing weights/indices -> dispatch -> expert compute -> combine.
Record every rank's input/output counts, group membership, collective sequence,
and completion events for one failing step. Isolate topology/transport failure
from rank divergence before tuning HCCL or extending a timeout. Test skewed and
zero-token ranks when valid, ordering after overlap, and restoration of the
original token order. Compare outputs and latency with overlap disabled using
the current configuration mechanism. CUDA/NCCL diagnostic commands are not
Ascend/HCCL instructions.

## Disaggregation workflow

First verify the model without disaggregation. Then trace a request's prefill
KV production, registration, metadata exchange, transfer, decode readiness, and
release. Correlate the same request across producer and consumer logs. Verify
layout/quantization compatibility, completion visibility, cancellation/timeout
cleanup, and repeated request reuse. Treat router, transport, and backend
problems as separate hypotheses; do not assume one transport fits every tuple.

## Speculation workflow

Read [speculative naming](../../speculative-naming/SKILL.md). Establish the
non-speculative baseline, then inspect draft generation, verification, accepted
lengths, rejection, and cache commit/rollback for the chosen algorithm. Check
graph and batch transitions the change touches. Acceptance rate alone is not
accuracy or speed evidence: compare output/task behavior and actual end-to-end
cost at equal load, including draft and verification work.

## Context parallelism workflow

Name the actual implementation and mode (for example, an identified DCP path),
not just the acronym CP. Trace sequence ownership, positions/masks, local KV,
metadata collectives, and result aggregation. Compare with an equivalent
non-partitioned reference using uneven lengths and relevant boundary cases.
Exercise only supported TP/DP/EP interactions, and mark untested combinations
unknown. Measure communication cost as well as per-rank compute and memory.

## LoRA workflow

Verify a single adapter against a trusted adapted-weight reference, then mixed
adapter batches and adapter changes across requests. Inspect rank, scale,
dtype, model modules, indexing, and buffer lifetime. Exercise loading/unloading
and graph replay only where implemented. Confirm adapter identity and result
isolation; benchmark base-only and adapted workloads at the same load.

## Evidence for each completed guide

Use the [feature guide template](../assets/feature-guide-template.md). Each
coverage row needs SoC/architecture, full component versions, model/dtype,
parallel topology, execution mode, feature interactions, command, result and
artifact. Distinguish verified, unsupported (with a cited reason), and unknown.
Use current tests under `test/registered/npu/` and
`test/registered/unit/npu/` as starting points, not exhaustive proof. Add focused
behavioral coverage where a concrete regression is demonstrated.
