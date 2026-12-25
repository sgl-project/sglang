# Feature development map

Select the workflow for the affected component. Paths were inspected at
`8369b0eca4a24e4a9b08708831a3ca2fd784a94f` on 2026-12-25. Resolve them and their
callers again in the target checkout. Use the [support evidence guide](../../ascend-model-develop/references/environment-and-support.md)
to check the target configuration.

| Feature | Source from repository root | First check and example test |
| --- | --- | --- |
| Graph execution | `python/sglang/srt/hardware_backend/npu/graph_runner/`, `python/sglang/srt/compilation/npu_piecewise_backend.py`, `python/sglang/srt/model_executor/` | [Eager vs replay](graph-workflow.md), real vs padded batch, addresses and streams. |
| Attention | `python/sglang/srt/hardware_backend/npu/attention/`, `python/sglang/srt/layers/attention/attention_registry.py` | [Selected backend](../../../../test/registered/unit/npu/attention/test_npu_ascend_backend.py), mode, masks, positions, lengths and KV layout. |
| KV cache | `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py`, `python/sglang/srt/hardware_backend/npu/allocator_npu.py`, `python/sglang/srt/mem_cache/` | [Cold vs reused prefix](prefix-reuse.md), page boundaries, eviction and index ownership. |
| Quantization | `python/sglang/srt/hardware_backend/npu/quantization/`, `python/sglang/srt/layers/quantization/`, `python/sglang/srt/model_loader/` | Checkpoint vs [loaded layout](../../../../test/registered/unit/npu/quantization/test_npu_linear_method_npu.py), scales and accumulation dtype. |
| MoE / HCCL communication | `python/sglang/srt/hardware_backend/npu/moe/`, `python/sglang/srt/layers/moe/moe_runner/ascend.py`, `python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py`, `python/sglang/srt/distributed/` | Single-rank reference vs multi-rank [dispatch and combine](../../../../test/registered/unit/npu/moe/test_ascend_ops.py), collective order and token counts. |
| Prefill/decode disaggregation | `python/sglang/srt/disaggregation/ascend/`, `python/sglang/srt/disaggregation/` | Producer/consumer KV metadata, [transfer completion](../../../../test/registered/unit/npu/disaggregation/test_npu_ascend_transfer_engine.py), cancellation and reuse. |
| Speculative decoding | `python/sglang/srt/speculative/`, NPU attention and graph paths | Draft and verify state, KV rollback, accepted lengths and iteration cost. [DSpark examples](../../../../test/registered/unit/npu/spec/) apply to that algorithm only. |
| Context parallelism | `python/sglang/srt/hardware_backend/npu/attention/dcp.py`, `python/sglang/srt/hardware_backend/npu/attention/dcp_metadata.py`, shared attention/distributed code | [DCP](../../../../test/registered/unit/npu/attention/test_npu_dcp.py) sequence partition vs absolute positions, gathered metadata and ownership. |
| LoRA | `python/sglang/srt/lora/backend/ascend_backend.py`, `python/sglang/srt/lora/` | Base vs [adapted weights](../../../../test/registered/unit/npu/lora/test_ascend_backend.py), mixed adapters, rank, scaling and lifetime under replay. |

Find the tests that actually cover the current symbol from the repository
root. Check test registration, mocks and skip conditions before interpreting
coverage.

```bash
git grep -n -e 'AscendOpsDispatcher' -- python/sglang/srt test/registered/unit/npu test/registered/npu
```

## Attention and cache workflow

Identify prefill, decode, mixed, or verification mode and the selected kernel.
Check against a trusted reference across uneven lengths, page/tile
edges, empty work where supported, prefix reuse, and position/mask transitions.
For cache defects, follow allocate -> write -> read -> retain/free. Track logical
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
model/task behavior. Distinguish loader corruption from kernel error and
expected quantization loss. Check shape/device restrictions and released symbol
availability before enabling a fast path. Benchmark the shapes it really sees.

## MoE and communication workflow

Trace routing weights/indices -> dispatch -> expert compute -> combine.
Record every rank's input/output counts, group membership, collective sequence,
and completion events for one failing step. Isolate topology/transport failure
from rank divergence before tuning HCCL or extending a timeout. Test skewed and
zero-token ranks when valid, ordering after overlap, and restoration of the
original token order. Compare outputs and latency with overlap disabled using
the current configuration mechanism. Use HCCL diagnostics for Ascend collectives.

## Disaggregation workflow

First verify the model without disaggregation. Then trace a request's prefill
KV production, registration, metadata exchange, transfer, decode readiness, and
release. Correlate the same request across producer and consumer logs. Verify
layout/quantization compatibility, completion visibility, cancellation/timeout
cleanup, and repeated request reuse. Treat router, transport, and backend
problems as separate hypotheses. Inspect the configured transport.

## Speculation workflow

Read [speculative naming](../../speculative-naming/SKILL.md). Establish the
non-speculative baseline, then inspect draft generation, verification, accepted
lengths, rejection, and cache commit/rollback for the chosen algorithm. Check
graph and batch transitions the change touches. Record acceptance rate, task
quality and end-to-end cost at equal load, including draft and verification work.

## Context parallelism workflow

Identify the configured CP mode and its implementation. Trace sequence
ownership, positions/masks, local KV, metadata collectives, and result
aggregation. Compare with an equivalent
non-partitioned reference using uneven lengths and relevant boundary cases.
Exercise only supported TP/DP/EP interactions, and mark untested combinations
unknown. Measure communication cost as well as per-rank compute and memory.

## LoRA workflow

Verify a single adapter against a trusted adapted-weight reference, then mixed
adapter batches and adapter changes across requests. Inspect rank, scale,
dtype, model modules, indexing, and buffer lifetime. Exercise loading/unloading
and graph replay only where implemented. Confirm adapter identity and result
isolation. Benchmark base-only and adapted workloads at the same load.
