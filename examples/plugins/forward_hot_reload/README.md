# Forward Hot Reload — Plugin-first implementation

This is an opt-in SGLang plugin that replaces a **trusted** candidate's model `forward` in an **idle** warm engine, recaptures the decode GPU graphs, measures the candidate, and restores the original implementation without restarting or reloading the model weights.

The plugin is primarily for **kernel-agent development and full-model evaluation**. It does **not** accelerate the inference kernels or permit arbitrary untrusted GPU code to run in a production server.

## What's changed versus the original plugin branch

The earlier plugin monkey-patched new methods onto `Scheduler` and assumed `Scheduler.handle_rpc_request` dynamically looked them up. That stopped working after upstream SGLang moved to an allowlisted `RPC_METHODS` routed through `weight_updater`.

The refactored plugin uses SGLang's existing `HookRegistry` (`HookType.AROUND`) to intercept **only** the two namespaced control RPCs `plugin_forward_hot_reload` and `plugin_restore_forward`. All other RPC requests are immediately delegated to the original Scheduler handler. No normal scheduling or model-forward hot path is hooked, and **no SGLang Core file is modified**.

The plugin uses `ModelRunner.recapture_decode_cuda_graph()` for the target. The optional DSpark path calls `init_decode_cuda_graph()` inside the draft placement scopes so rollback can rebuild a graph cleared by a failed capture. The candidate loader, TP checks, state guard, and rollback remain in the existing `forward_hot_reload.py` module.

## Installation and usage

```bash
pip install -e examples/plugins/forward_hot_reload
export SGLANG_FORWARD_HOT_RELOAD=1
# Optionally restrict to this plugin with SGLANG_PLUGINS, if your deployment supports it.
```

```python
import sglang as sgl
from sglang_forward_hot_reload import hot_reload_forward, restore_forward

engine = sgl.Engine(model_path="...", disable_prefill_cuda_graph=True)
try:
    hot_reload_forward(engine, "/path/to/candidate.py")
    # Run a controlled kernel-agent E2E evaluation here.
finally:
    restore_forward(engine)
    engine.shutdown()
```

The candidate file must implement `make_forward(original_forward)` returning a callable with the same effective signature and semantics. Source bytes are pinned by SHA256; loading a candidate is an explicitly trusted-code operation.

## Experimental DSpark draft recapture

A trusted candidate can also define `make_draft_forward(original_draft_forward)`.
It must return a callable with the same signature as the draft forward. Keep
`make_forward` for the target, returning the original if only the draft changes.
Omitting the draft factory leaves the draft untouched.

Both runners must already own decode graphs on every TP rank. Start from the
original forwards, leave eager fallback off, and call `restore_forward` before
loading another candidate. A swap recaptures the target first and then the draft
in its placement context. A rejected capture restores both forwards and
recaptures both graphs. A failed rollback stops the engine.

Check `draft_calls` in the swap result for per-rank capture calls. Also compare
the first replay and later requests with a fresh engine running the candidate.
Capture counts alone do not establish output equivalence or safe replay.
This mode is for isolated evaluation. The registered CPU test checks rollback after a draft graph is lost. Validate replay and memory on the intended GPU configuration before use.

## Safety and limitations

- Opt-in only (`SGLANG_FORWARD_HOT_RELOAD=1`). **Never** expose this as an unauthenticated public HTTP endpoint.
- Tested baseline and supported scope: one engine, TP-only on the same node, eager prefill, fully idle Scheduler. Ranks agree within their TP group only, so more than one DP rank (`--dp-size` replicas or DP attention) and PP are refused; other parallel modes require explicit validation.
- Per-rank preflight and rollback remain. A failure of rollback may terminate the process; evaluate untrusted or unstable candidate kernels in an isolated child engine, not on live customer workloads.
- Prefill CUDA graphs are not reloaded. Draft graphs stay unchanged unless the candidate explicitly opts into DSpark recapture. Decode graph recapture uses the upstream API; do not assume all future SGLang versions retain identical graph lifetime semantics.
- This plugin's existing TP result path writes rank files under a temporary directory, so every participating rank must be able to access it. It is not a distributed control plane for arbitrary multi-host placement.
- Some models do not repeat their greedy tokens between two runs of the unmodified engine (DeepSeek-V4.1-Flash at TP2 with DSpark does not); `test_e2e.py` then reports it and skips the token comparison, keeping its other checks.
- **Restore scope.** `restore_forward` rebinds `model.forward` and checks the process state `ProcessStateGuard` covers. Anything else a candidate changes (a patched function or class, a tuned config table, a compiled-kernel cache) survives the restore unless the candidate module defines `teardown()`. It runs on every rank before an earlier forward is captured again: first thing in `restore_forward`, and when the candidate is refused at build or its capture is rejected, so it must also undo a `make_forward` that stopped partway. A teardown that raises on any rank stops the engine, and once a restore's teardown has run, a failed capture of the original forward stops it too. While such a candidate is active, loading another one is refused: restore first.
- **Build deadline.** Loading the candidate module and calling `make_forward` must finish within `build_timeout_s` (default 60 s, or `SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S`) on every rank, or every rank refuses it. The deadline is a signal in the scheduler's main thread: it does not cover graph capture or collectives, and a call stuck in native code is not interrupted until it returns to Python.
- **A capture that fails on one rank.** A capture issues TP collectives, so a rank whose capture raised can leave a peer blocked on a collective it never joins. Before the ranks compare their captures, each waits up to `SGLANG_FORWARD_HOT_RELOAD_CAPTURE_EXIT_TIMEOUT_S` (default 300 s) for every rank to finish capturing. If a rank has not finished by then, the waiting ranks stop the engine instead of hanging; captures that finish on every rank, failed or not, are compared and rolled back as before. The wait is a Gloo monitored barrier, so a TP CPU group on another backend is refused.
- **Eager failures.** By default an exception in an eager call of the candidate (prefill, or a batch without a captured graph) propagates and stops the scheduler, as the original forward would. `hot_reload_forward(..., eager_fallback=True)` serves the original forward for such calls instead and counts them; calls under capture stay strict. If the candidate fails on some ranks and not others, the ranks issue different collectives and can wait on each other until the watchdog fires, so enable it only for candidates that fail the same way on every rank.
- **Did the candidate run?** Both results carry `calls`, each rank's capture and eager calls of the candidate (and eager fallbacks): the swap's after its recapture, the restore's for the time it served. A candidate off the measured path shows 0.
- **Custom all-reduce.** A capture that binds the graph's own buffers (SGLang's default) takes a row of custom all-reduce's fixed-size rank-data table for every captured collective that reads its peers through it, and nothing frees a row (aiter's `register_graph_buffers` only advances it), so an engine that recaptures often would fail a swap, and its rollback, with `Rank data buffer is overflowed`. A recapture therefore sets `enable_register_for_capturing = False` on every custom all-reduce communicator while it runs: captured collectives copy their input into the buffer exchanged at init, which takes no row and registers no IPC handle. Both results report it as `custom_ar_capture`; `SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1` keeps the registered capture.

## Evaluation

- DeepSeek-V4.1-Flash, 2 × AMD MI355X, TP2, production serving shape (DSpark, shared expert fused), on SGLang upstream `5e5e0d79` with no compatibility shim: `test_e2e.py` passes. A swap or restore takes 5.9–6.5 s across 60 switches in 20 cycles, free memory stays at 79.36 GiB on both GPUs from the first cycle to the last, and a candidate that raises during graph capture is rolled back in 7.0 s, after which the engine serves and swaps again.
- Kernel-agent study with this plugin (MoE stage 1, `aiter.moe-stage1-fp8xfp4`, FlyDSL): an end-to-end measurement cycle costs 18–24 s hot against 228–344 s cold (9.5–19×, TP2 and TP4). The final kernels of the hot and cold arms are equal; the plugin makes evaluation cheaper, not kernels better.
- Earlier Core prototype: candidate setup 185–271 s cold against 7–10 s hot, and a 1.46× improvement in optimization efficiency over three paired FlyBench trials (mean times 2.05 h → 1.26 h).

## Tests

```bash
python -m pytest examples/plugins/forward_hot_reload/tests/test_plugin.py -v
python -m pytest examples/plugins/forward_hot_reload/tests/test_forward_hot_reload.py -v
python -m pytest examples/plugins/forward_hot_reload/tests/test_process_state_guard.py -v
python -m pytest examples/plugins/forward_hot_reload/tests/test_custom_allreduce.py -v
# Requires a working SGLang environment and GPU:
python -m pytest examples/plugins/forward_hot_reload/tests/test_e2e.py -v -s
# Another model and engine settings (prefill must stay eager), and more repeated swaps:
SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL=deepseek-ai/DeepSeek-V4.1-Flash \
SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS='["--tp", "2", "--cuda-graph-backend-prefill", "disabled"]' \
SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES=20 \
python -m pytest examples/plugins/forward_hot_reload/tests/test_e2e.py -v -s
```

## Upstream status

This plugin replaces the Core modifications of [#53817](https://github.com/sgl-project/sglang/pull/53817), keeping its candidate logic from the earlier [plugin prototype](https://github.com/Monstertail/sglang/tree/forward-hot-reload-plugin). It is rebased on upstream `main`; its CPU tests pass there, and its GPU tests on upstream `5e5e0d79` (see Evaluation).
