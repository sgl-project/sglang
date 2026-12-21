# SGLang Live CUDA Graph Kernel Hotpatch Plugin

An opt-in SGLang general plugin (`sglang.srt.plugins`) for sub-millisecond,
zero-recapture in-place Triton kernel hotpatching inside live CUDA graphs using
the CUDA Driver API (`cuGraphExecKernelNodeSetParams`).

## Why

When iterating on Triton decode kernels inside a running SGLang server, warm
restarts and full CUDA graph recaptures dominate iteration time. When a
candidate kernel preserves the ABI of a captured Triton kernel (same parameter
layout, dynamic shared memory, and launch bounds), `cuGraphExecKernelNodeSetParams`
can update `CUfunction`, `gridDim`, `blockDim`, and `sharedMemBytes` across all
matching live graph nodes in place in under 1 ms, with atomic bit-exact
rollback on mismatch or regression.

## Activation (Strictly Opt-In)

Disabled by default with zero runtime overhead. Enable only for trusted local
kernel-development jobs:

```bash
export SGLANG_LIVE_GRAPH_HOTPATCH=1
export RSI_LIVE_HOTPATCH=1
export RSI_HOTPATCH_AUTODISCOVER=1
```

Install the plugin alongside SGLang:

```bash
pip install --no-build-isolation -e examples/plugins/live_graph_hotpatch
```

## Control RPCs

When enabled, the plugin registers an `AROUND` hook on
`Scheduler.handle_rpc_request` for five namespaced control RPCs:

- `plugin_hotpatch_discover`: lists all captured Triton kernel families across
  standard decode and speculative (target + draft) CUDA graphs.
- `plugin_hotpatch_inspect`: reports node counts, `gridDim`, `blockDim`, and
  `sharedMemBytes` per target.
- `plugin_hotpatch_apply`: compiles a candidate `.py` file, enforces ABI
  compatibility, and patches all matching live graph nodes in place.
- `plugin_hotpatch_bench`: runs paired ABBA CUDA-event timing over live
  `graph.replay()` across captured batch-size buckets.
- `plugin_hotpatch_rollback`: atomically restores saved original
  `CUDA_KERNEL_NODE_PARAMS` on every patched node.

## Resident Trial Harness

`sglang_live_graph_hotpatch.resident_harness` provides:

- `preflight_candidate_ast(...)`: fast CPU AST + signature preflight before
  touching any GPU.
- `HashChainedLedger`: tamper-evident SHA256-chained JSONL trial log.
- `ResidentHotpatchDaemon` / `ResidentHotpatchClient`: atomic file-queue RPC
  protocol for iterative agent/developer optimization loops against one live
  server.

## Running Unit Tests (CPU-Only)

```bash
pytest examples/plugins/live_graph_hotpatch/tests
```
