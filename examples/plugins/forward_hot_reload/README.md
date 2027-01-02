# Forward Hot Reload — Plugin-first implementation

This is an opt-in SGLang plugin that replaces a **trusted** candidate's model `forward` in an **idle** warm engine, recaptures the decode GPU graphs, measures the candidate, and restores the original implementation without restarting or reloading the model weights.

The plugin is primarily for **kernel-agent development and full-model evaluation**. It does **not** accelerate the inference kernels or permit arbitrary untrusted GPU code to run in a production server.

## What's changed versus the original plugin branch

The earlier plugin monkey-patched new methods onto `Scheduler` and assumed `Scheduler.handle_rpc_request` dynamically looked them up. That stopped working after upstream SGLang moved to an allowlisted `RPC_METHODS` routed through `weight_updater`.

The plugin uses SGLang's `HookRegistry` to intercept only `plugin_forward_hot_reload`, `plugin_restore_forward`, and `plugin_set_recapture_shapes`. All other RPC requests go to the original Scheduler handler. The optional local socket hooks Python HTTP server initialization. Neither hook touches the scheduling or model-forward hot path.

The plugin reuses upstream `ModelRunner.recapture_decode_cuda_graph()`; it does not introduce its own graph capture algorithm. The candidate loader, TP checks, state guard, and rollback remain in the existing `forward_hot_reload.py` module.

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

### Control a local `launch_server`

Start the Python server in an isolated evaluation environment with a single
tokenizer worker (the default). With multiple tokenizer workers the plugin
logs a warning and leaves the socket disabled because it cannot drain RPCs
before worker shutdown. Use a dedicated, owner-only directory (mode `0700`)
and a unique socket per server.

```bash
export SGLANG_FORWARD_HOT_RELOAD=1
export SGLANG_FORWARD_HOT_RELOAD_SOCKET="$(mktemp -d)/reload.sock"
echo "$SGLANG_FORWARD_HOT_RELOAD_SOCKET"
python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 \
    --tokenizer-worker-num 1 --cuda-graph-backend-prefill disabled
```

In another shell on the same host, set `sock` to the printed path. Use shapes
from the launch configuration, or omit the `shapes` command to keep all sizes.

```bash
python -m sglang_forward_hot_reload shapes --socket "$sock" --decode-bs 1,8,32
python -m sglang_forward_hot_reload reload --socket "$sock" candidate.py --build-timeout-s 60
python -m sglang_forward_hot_reload restore --socket "$sock"
```

Each command prints the rank-0 JSON report. Use `--sha256 HEX` to pin a known
digest. For FULL or BREAKABLE prefill, use `reload --prefill-graphs` and optionally
`shapes --prefill-tokens 64,128`. Python callers can pass
`HotReloadClient.from_socket(sock, timeout_s=600.0)` in place of `engine` to all
three helpers. The socket I/O timeout defaults to 600 seconds. Set it with
`--timeout-s` on any command. A timeout stops the client waiting and **does
not cancel a dispatched RPC**. Check the server state before retrying.

**Anyone with socket access can run code as the server user.** The listener
requires both environment variables, accepts only the three plugin methods,
uses a same-user Unix socket (mode `0600`), and adds no HTTP routes. The client
and all ranks must share the candidate and temporary status paths. Keep this
account private and run one controller at a time.

### Retract before a swap

By default a busy scheduler refuses the operation. To retract running requests,
configure the server's admin key and give the CLI the matching HTTP base URL.
Use `SGLANG_ADMIN_API_KEY` or pass `--admin-api-key` explicitly.

```bash
python -m sglang_forward_hot_reload reload --socket "$sock" candidate.py \
    --pause-retract http://127.0.0.1:30000
```

`--pause-retract HTTP_BASE_URL` uses the same server's admin HTTP API for
pause and resume only. It posts `{"mode":"retract"}` to `/pause_generation`,
runs the requested operation over the local socket, then calls
`/continue_generation` even if the operation fails. If the pause reply is lost,
the client attempts to resume and reports the original error. An explicit
HTTP rejection skips both the operation and resume. Check the server if
the client cannot confirm that generation resumed.
In Python, use `with pause_retract(engine):` or
`with pause_retract(base_url, admin_api_key=key):` around the operation.
Use this only when you own the pause. Retracted requests resume on the new
forward and rebuild their KV. Active batches, in-flight steps and queued
requests holding KV still block a swap.

## Safety and limitations

- Opt-in only (`SGLANG_FORWARD_HOT_RELOAD=1`). **Never** expose this as an unauthenticated public HTTP endpoint.
- Tested baseline and supported scope: one engine, TP-only on the same node, eager prefill, fully idle Scheduler. Ranks agree within their TP group only, so more than one DP rank (`--dp-size` replicas or DP attention) and PP are refused; other parallel modes require explicit validation. A call made while the Scheduler still counts a request that has just returned waits up to 10 s for it to go idle.
- Per-rank preflight and rollback remain. A failure of rollback may terminate the process; evaluate untrusted or unstable candidate kernels in an isolated child engine, not on live customer workloads.
- Prefill CUDA graphs are recaptured only with `prefill_graphs=True` (experimental, see below), and speculative draft graphs are not reloaded. Graph recapture uses the upstream APIs; do not assume all future SGLang versions retain identical graph lifetime semantics.
- This plugin's existing TP result path writes rank files under a temporary directory, so every participating rank must be able to access it. It is not a distributed control plane for arbitrary multi-host placement.
- Some models do not repeat their greedy tokens between two runs of the unmodified engine (DeepSeek-V4.1-Flash at TP2 with DSpark does not); `test_e2e.py` then reports it and skips the token comparison, keeping its other checks.
- **Restore scope.** `restore_forward` rebinds `model.forward` and checks the process state `ProcessStateGuard` covers. Anything else a candidate changes (a patched function or class, a tuned config table, a compiled-kernel cache) survives the restore unless the candidate module defines `teardown()`. It runs on every rank before an earlier forward is captured again: first thing in `restore_forward`, and when the candidate is refused at build or its capture is rejected, so it must also undo a `make_forward` that stopped partway. A teardown that raises on any rank stops the engine, and once a restore's teardown has run, a failed capture of the original forward stops it too. While such a candidate is active, loading another one is refused: restore first.
- **Build deadline.** Loading the candidate module and calling `make_forward` must finish within `build_timeout_s` (default 60 s, or `SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S`) on every rank, or every rank refuses it. The deadline is a signal in the scheduler's main thread: it does not cover graph capture or collectives, and a call stuck in native code is not interrupted until it returns to Python.
- **A capture that fails on one rank.** A capture issues TP collectives, so a rank whose capture raised can leave a peer blocked on a collective it never joins. Before the ranks compare their captures, each waits up to `SGLANG_FORWARD_HOT_RELOAD_CAPTURE_EXIT_TIMEOUT_S` (default 300 s) for every rank to finish capturing. If a rank has not finished by then, the waiting ranks stop the engine instead of hanging; captures that finish on every rank, failed or not, are compared and rolled back as before. The wait is a Gloo monitored barrier, so a TP CPU group on another backend is refused.
- **Eager failures.** By default an exception in an eager call of the candidate (prefill, or a batch without a captured graph) propagates and stops the scheduler, as the original forward would. `hot_reload_forward(..., eager_fallback=True)` serves the original forward for such calls instead and counts them; calls under capture stay strict. If the candidate fails on some ranks and not others, the ranks issue different collectives and can wait on each other until the watchdog fires, so enable it only for candidates that fail the same way on every rank. It cannot be combined with `prefill_graphs=True`: the original forward it falls back to calls the candidate's layer forward again.
- **Did the candidate run?** Both results carry `calls`, each rank's capture and eager calls of the candidate (and eager fallbacks): the swap's after its recapture, the restore's for the time it served. A candidate off the measured path shows 0. With `prefill_graphs=True` they also count the layer candidate's calls (`layer_capture`, `layer_eager`), which the outer forward makes too, also while decode graphs are captured.
- **Recapture shapes.** A swap or restore recaptures every decode batch size the engine launched with, and its time grows with their number. `set_recapture_shapes(engine, decode_bs=[1, 8])` recaptures the original forward at some of them at once, and every later swap, rollback and restore at them; `set_recapture_shapes(engine)` goes back to the launch configuration. A batch replays the next larger captured size, or runs eager above the largest, so cover the batch sizes you measure, and set the shapes before measuring the original so that both sides of a comparison replay the same sizes. Both results report the captured sizes as `decode_bs`. With prefill graphs, `prefill_tokens=[...]` limits their token counts the same way, reported as `prefill_tokens`; SGLang replays a prefill graph only while it pads the batch to at most twice its token count, so keep the counts next to the ones you measure, or those prefills run eager.
- **Custom all-reduce.** A capture that binds the graph's own buffers (SGLang's default) takes a row of custom all-reduce's fixed-size rank-data table for every captured collective that reads its peers through it, and nothing frees a row (aiter's `register_graph_buffers` only advances it), so an engine that recaptures often would fail a swap, and its rollback, with `Rank data buffer is overflowed`. A recapture therefore sets `enable_register_for_capturing = False` on every custom all-reduce communicator while it runs: captured collectives copy their input into the buffer exchanged at init, which takes no row and registers no IPC handle. Both results report it as `custom_ar_capture`; `SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1` keeps the registered capture.

## Evaluation

- DeepSeek-V4.1-Flash, 2 × AMD MI355X, TP2, production serving shape (DSpark, shared expert fused), on SGLang upstream `5e5e0d79` with no compatibility shim: `test_e2e.py` passes. A swap or restore takes 5.9–6.5 s across 60 switches in 20 cycles, free memory stays at 79.36 GiB on both GPUs from the first cycle to the last, and a candidate that raises during graph capture is rolled back in 7.0 s, after which the engine serves and swaps again.
- Kernel-agent study with this plugin (MoE stage 1, `aiter.moe-stage1-fp8xfp4`, FlyDSL): an end-to-end measurement cycle costs 18–24 s hot against 228–344 s cold (9.5–19×, TP2 and TP4). The final kernels of the hot and cold arms are equal; the plugin makes evaluation cheaper, not kernels better.
- Earlier Core prototype: candidate setup 185–271 s cold against 7–10 s hot, and a 1.46× improvement in optimization efficiency over three paired FlyBench trials (mean times 2.05 h → 1.26 h).

## Tests

```bash
python -m pytest examples/plugins/forward_hot_reload/tests/test_plugin.py -v
# Requires SGLang, CPU only:
python -m pytest examples/plugins/forward_hot_reload/tests/test_server_bridge.py -v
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

## Experimental follow-up: Prefill graph recapture

This experimental, opt-in extension follows up
[#53817](https://github.com/sgl-project/sglang/pull/53817). It is a draft, tested on GPU only with
BREAKABLE prefill graphs at TP2 on 2 × MI355X, with Qwen2.5-0.5B-Instruct and with
DeepSeek-V4.1-Flash and DSpark, and NOT suitable for production serving. FULL
prefill recapture has not run on a GPU.

```python
# Candidate module:
import functools

def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        return original(*args, **kwargs)
    return forward

# FULL and BREAKABLE prefill capture an INNER transformer body forward.
def make_layer_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        # Replace an internal kernel call here; this example is a no-op.
        return original(*args, **kwargs)
    return forward

# Engine controller:
# hot_reload_forward(engine, "/path/to/candidate.py", prefill_graphs=True)
```

- `full`: recapture via existing graph cleanup and
  `ModelRunner.init_prefill_cuda_graph()` plus decode recapture; untested on a
  GPU (see below).
- `breakable`: recapture through the breakable backend's own `cleanup()`, which
  resets the graph segments
  ([#56483](https://github.com/sgl-project/sglang/pull/56483)).
- `prefill_graphs=True` is refused on an engine that runs prefill eagerly,
  together with `eager_fallback=True`, when the prefill runner's layer model is
  the model itself, and under custom all-reduce's registered capture (see
  **Graph release and the graph pool** below).
- `disabled`: use existing eager-prefill behavior, no prefill recapture needed.
- `tc_piecewise`: legacy/internal path; not supported by this draft.
- Speculative **draft** graphs, distributed/DP/PP graph pools, and runtime
  replacement of arbitrary new GPU binaries are out of scope. Target verification
  uses the existing decode graph path.
- The complete model, prefill backend and Candidate binding must remain stable
  across repeated calls; failed recapture requires full rollback or fail-stop.
  FULL prefill graphs are untested on GPU: on MI355X the aiter and triton
  attention backends of SGLang `5e5e0d79` refuse `EXTEND` when they set up
  CUDA graph metadata, so an engine with `--cuda-graph-backend-prefill full`
  stops while capturing its first prefill graph, before any reload.


### Graph release and the graph pool

Recapture releases the Decode graphs, then the old Prefill graphs, through their
backends' `cleanup()`, and captures Prefill and Decode again. Once no backend
holds graphs in the shared graph pool, the next capture starts a **fresh graph
pool** ([#56483](https://github.com/sgl-project/sglang/pull/56483)): PyTorch
asserts when a capture revives a pool whose graphs were all reset while
something allocated from it is alive (`use_count > 0`,
[#44284](https://github.com/sgl-project/sglang/issues/44284)). Graphs that stay
in the pool, such as a speculative draft's, keep it from being released.

Before capturing, recapture collects the released runners with the heap
unfrozen, and keeps it unfrozen until the captures end. A runner and its backend
reference each other, and the Scheduler's heap is frozen, so a plain
`gc.collect()` would leave them to the collection that ends the next capture;
that capture would allocate beside them and leave split segments the allocator
cannot return.

A fresh pool leaks under custom all-reduce's registered capture: custom
all-reduce registers every recapture's new buffer addresses as IPC handles,
which the other ranks keep mapped after the pool is freed. Prefill recapture is
therefore refused under the registered capture, and captures custom all-reduce
through its input buffer like any recapture (see **Custom all-reduce** above).

MI355X is capable of running BREAKABLE graphs, but HIP/ROCm prefill Graphs
are not enabled by default on all setups. Explicitly select the backend:

```bash
# In an isolated MI355X test process; never enable on public serving.
export SGLANG_FORWARD_HOT_RELOAD=1
export SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL=1
export SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL=Qwen/Qwen2.5-0.5B-Instruct
export SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS='["--cuda-graph-backend-prefill","breakable"]'
python -m pytest examples/plugins/forward_hot_reload/tests/test_e2e_prefill.py -v -s
```

Each cycle, the GPU test swaps the outer and inner forwards and checks that
every rank's prefill graph captured the layer candidate, that prefill replays
the recaptured graph, and that restore removes it; free memory must not decline
across cycles. Replay is read from latency: the test candidate adds valid
matmuls on prefill only and logs, with its rank, only when it runs eagerly or
is being captured, so a replayed candidate graph makes prefill slower by about
that work without logging. The test also swaps at a subset of the prefill token
counts and back, and loads a layer candidate that raises a Python exception
while one prefill shape is captured, which every rank must roll back. Greedy
tokens are compared with the baseline only if four baseline runs agree, which
they do for Qwen2.5-0.5B-Instruct at TP2. The test does **not** prove that an
optimized kernel was captured (profile a candidate separately), and does not
guarantee graph pool or allocator robustness on other models or GPUs.

For **DeepSeek-V4.1-Flash + DSpark + decoder SWA bounded replay**, verify
the runtime carefully: [#48148](https://github.com/sgl-project/sglang/pull/48148)
and [#48641](https://github.com/sgl-project/sglang/pull/48641) document
HIP-specific prefill BREAKABLE incompatibilities and optimizations. Do not
enable this combination blindly on upstream main.

```bash
python -m pytest -q examples/plugins/forward_hot_reload/tests/test_prefill_recapture.py
```

`test_prefill_recapture.py` covers the release and capture order and the
refusals, and `test_forward_hot_reload.py` drives prefill swaps, rollbacks and
restores across two ranks. `test_e2e_prefill.py` checks the backend its server
args name.
