# `sglang.srt.live_update` — Live Code Update (`#55337`)

Development and fast-iteration facility behind `--enable-live-update` (disabled by default in production).

> **Stack Integration Note**: The core modules (`source_tree`, `recorder`, `differ`, `plan`, `swap`, `stages`, `kernels`, `manager`, `warm_restart`) are split into modular draft PRs; full `launch_server` wiring (instantiating `LiveUpdateManager` on `TokenizerManager` and invoking `recorder.finish_warmup()` after built-in warmup) lands in the final integration step on top of these modules.

## Design Summary (v2 Final Consensus)

1. **Always-On Monitoring (`Mode A`) + 4-Step Bounded Warmup**:
   - Python 3.12 `sys.monitoring` (`PY_START`) is armed across `HTTP`, `Detokenizer`, all `TP Ranks`, and `WeightCacheDaemon` from process start.
   - After `/health` 200, a 4-step bounded warmup (greedy + chunked prefill, streamed prefix hit + sampling/logprobs/stop_regex, streamed OpenAI chat `n=2`, non-streaming chat/grammar) plus `/flush_cache` runs and seals startup coverage (`recorder.finish_warmup()`), while keeping monitoring armed so every developer test automatically records new paths for subsequent iterations.
   - Call `recorder.disarm()` explicitly when running pure throughput benchmarks (restores `0.0%` overhead); calling `recorder.arm()` resumes the same process record cleanly.
2. **Observed-Only Live Swap + Conservative Escalation**:
   - In-process `swap.apply()` runs **only on rank processes** and **only** for compatible function-body / literal-default edits with recorded rank observations (`obs != {}`) and zero startup/weight/HTTP conflicts.
   - Unobserved cold worker functions (`obs == {}`), structural changes, dictionary-cache writers, and newly added `.py` files conservatively escalate to `WARM_RESTART` (HTTP stays up, workers respawn and zero-copy reuse `WeightCacheDaemon` when `reload_weights=False`).
   - True HTTP/parent edits escalate to `FULL_RESTART`; weight/quantization/LoRA/RoPE producer changes set `reload_weights=True` independently of restart level.

## Explicit Boundaries & Usage Rules

The following dynamic Python / CUDA edge cases are deliberately handled by explicit developer rules rather than brittle static heuristics:

1. **Supported Configurations**: Single-node TP (`dp_size == 1`), Python 3.12+, development/debugging only. Unsupported modes (e.g., speculative decoding) are rejected at launch validation.
2. **Cross-Module Plain-Dict / Closure Caches**:
   - `@functools.lru_cache` / `@functools.cache` wrappers in loaded `sglang.*` modules are cleared automatically on swap/rebuild (`stages.clear_sglang_lru_caches()`).
   - Functions that write to a same-file module-level `= {}` dict or `self.*cache*` attribute are conservatively escalated to `WARM_RESTART` by `differ.py`.
   - If a function's return value is stored **cross-module** in an unregistered plain `dict`, global, or closure, register a callback via `ResetRegistry.register_reset()` or trigger a manual worker restart:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>"}` (or pass `"files": {...}`).
3. **Source Inspected as Data / Dynamic Assembly**:
   - `@triton.jit` updates automatically clear compiled specializations across all loaded `sglang.*` Triton JIT objects before CUDA Graph recapture.
   - If an edit changes code read via `inspect.getsource()` or dynamically assembled across packages, trigger `phase="restart"`.
4. **Custom Precomputed Buffers Preserving Shape & Dtype**:
   - If you edit a custom tensor-computation formula outside `Stage.WEIGHTS` and outside weight/quant/LoRA/config directories, force a fresh weight generation via:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>", "force_reload_weights": true}`.
5. **Newly Added `.py` Files**:
   - Adding a new worker `.py` file always triggers at least `WARM_RESTART` on the first commit (or `FULL_RESTART` for HTTP packages; `reload_weights=True` for weight/model-registry paths) so `pkgutil` / dynamic registries discover it cleanly.
   - Once the fresh worker executes the new functions during your test request, subsequent body edits qualify for in-process `RUNTIME` / `MODEL_FORWARD` live updates automatically.
