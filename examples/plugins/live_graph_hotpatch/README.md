# SGLang Live CUDA Graph Kernel Hotpatch Plugin

An opt-in SGLang general plugin (`sglang.srt.plugins`) for sub-millisecond,
zero-recapture in-place Triton kernel hotpatching inside retained CUDA graphs
using the CUDA Driver API (`cuGraphExecKernelNodeSetParams`).

## Why

When iterating on Triton decode kernels inside a running SGLang server, warm
restarts and full CUDA graph recaptures dominate iteration time. When a
candidate kernel preserves the ABI of a captured Triton kernel (compiled
parameter signature, constexpr parameter positions, scratch sizes, and shared
memory limits), `cuGraphExecKernelNodeSetParams` updates `CUfunction`,
`blockDimX`, and `sharedMemBytes` across all matching live graph nodes in place
with sub-millisecond atomic rollback on mismatch or regression.

## Activation (Strictly Opt-In)

Disabled by default with zero runtime overhead. Enable only for trusted local
kernel-development jobs:

```bash
export SGLANG_LIVE_GRAPH_HOTPATCH=1
# Optional overrides:
# export SGLANG_LIVE_GRAPH_HOTPATCH_AUTODISCOVER=1
# export SGLANG_LIVE_GRAPH_HOTPATCH_TARGETS="module.path:kernel_fn"
```

Install the plugin alongside SGLang:

```bash
pip install --no-build-isolation -e examples/plugins/live_graph_hotpatch
```

## Control RPCs

When enabled, the plugin registers a single `AROUND` hook on
`Scheduler.handle_rpc_request` via `HookRegistry` for five namespaced control
RPCs:

- `plugin_hotpatch_discover`: lists captured Triton kernel families across
  target decode and speculative (`DFlashWorkerV2` / `EAGLEWorkerV2`) CUDA
  graphs.
- `plugin_hotpatch_inspect`: reports node counts, `gridDim`, `blockDim`, and
  `sharedMemBytes` per target.
- `plugin_hotpatch_apply`: runs AST preflight, compiles a candidate `.py` file,
  verifies ABI and compiled signature compatibility, and patches all matching
  live graph nodes in place.
- `plugin_hotpatch_bench`: runs paired ABBA CUDA-event timing over live
  `graph.replay()` across captured graph buckets. **Requires an idle scheduler**
  (`scheduler.is_fully_idle()`); because replaying captured graphs writes to
  static KV/recurrent state buffers in place, the RPC refuses to run while any
  request is running or waiting.
- `plugin_hotpatch_commit`: checkpoints the currently active candidate map as
  the kept winner for subsequent rollbacks and ABBA comparisons.
- `plugin_hotpatch_rollback`: atomically restores each target to its last
  committed winner (or saved original `CUDA_KERNEL_NODE_PARAMS` when nothing
  was committed or `to_baseline=True`).

## Resident Trial Harness

`sglang_live_graph_hotpatch.resident_harness` provides:

- `make_engine_rpc_fn(engine, reply_dir)`: bridges `ResidentHotpatchDaemon` to
  `Engine.collective_rpc(...)` via temporary JSON reply files.
- `HashChainedLedger` / `verify_ledger`: tamper-evident SHA256-chained JSONL
  trial log.
- `ResidentHotpatchDaemon` / `ResidentHotpatchClient`: atomic file-queue RPC
  protocol for iterative optimization loops against one resident server.

## Running Unit Tests (CPU-Only)

```bash
pytest test/registered/unit/plugins/test_live_graph_hotpatch_plugin.py -v
pytest examples/plugins/live_graph_hotpatch/tests -v
```
