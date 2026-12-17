# `sglang.srt.live_update` -- Live Code Update (`#55337`)

Development and fast-iteration facility behind `--enable-live-update` (disabled by default in production).

## PR Stack & Dependencies

The Live Code Update implementation is split into a strictly linear PR stack (merge in order from top to bottom):

| Order | PR | Depends On | Scope |
| --- | --- | --- | --- |
| 0 (Base) | `#56515` (merged) | `main` | Pure `live_update` interfaces (`recorder`, `source_tree`, `plan`, `swap`, `stages`, `kernels`, `scheduler`, `manager`, `stage_checks`) |
| 1 | `#57166` | `main` (`#56515`) | `SourceTree`, `StageRecorder`, AST `Differ`, 6-level `Planner`, and `README.md` |
| 2 | `#57167` | `#57166` | In-process `swap`, CUDA Graph rebuild `stages`, and `TritonKernelAdapter` |
| 3 | `#57168` | `#57167` | Multi-rank `LiveUpdateManager`, `RankUpdater`, `/live_update` HTTP/control-plane wiring, and CLI |
| 4 | `#57169` | `#57168` | Surviving-HTTP `WarmRestartCoordinator` and `WeightCacheDaemon` digest guard (optional zero-copy weight reuse with `#56512`) |
| 5 | `#57880` | `#57169` | End-to-end `launch_server` wiring (`--enable-live-update` across HTTP, TP Scheduler, Detokenizer, and `WeightCacheDaemon`) |
| 6 (Optional) | `#57885` | `#57880` | `CudaJitKernelAdapter` plugin for native `sglang.kernels.jit` `.cu`/`.cuh` hot-swaps |

Linear dependency chain: `main -> #56515 -> #57166 -> #57167 -> #57168 -> #57169 -> #57880 -> #57885`.

## Design Summary (v3 Hardened Architecture)

1. **Always-On Monitoring (`Mode A`) + Triton Runtime Provenance + Permanent `disarm()` Gap Latch**:
   - Python 3.12 `sys.monitoring` (`PY_START | PY_UNWIND`) is armed across `HTTP`, `Detokenizer`, all `TP Ranks`, and `WeightCacheDaemon` from process start, alongside an idempotent lazy `JITFunction.run` hook recording live Triton kernel launches and reachable cross-file `@triton.jit` device helpers into `StageRecord.functions` / `loaded_kernels`.
   - After `/health` 200, a 4-step bounded warmup plus `/flush_cache` seals startup coverage (`recorder.finish_warmup()`) while keeping monitoring armed so every developer test automatically records new paths for subsequent iterations.
   - Calling `recorder.disarm()` restores `0.0%` benchmark overhead and **permanently latches `StageRecord.monitoring_gap = True`** on that process: any subsequent `/live_update` automatically falls back to conservative restart (`WARM_RESTART` for Rank/Detokenizer, `FULL_RESTART` for HTTP, `WEIGHT` + `reload_weights=True` for WeightCacheDaemon) until the process is replaced.
2. **Observed-Only Live Swap + Live Object Validation + Fail-Fast Daemon Refresh**:
   - In-process `swap.apply()` runs **only on rank processes** and **only** for compatible edits with recorded rank observations (`obs != {}`), after live pre-mutation validation of actual `fn.__defaults__`, `fn.__kwdefaults__` (rejecting mutable containers while allowing `Enum`, `torch.dtype`, `type`, `object()` sentinels), and `fn.__closure__` cells.
   - `WarmRestartCoordinator` validates daemon refresh requirements **before stopping the watchdog or killing workers**, failing fast if `reload_weights=True` (or a weight digest mismatch) lacks `refresh_weight_daemon_fn`.
   - Unobserved cold worker functions (`obs == {}`), structural changes, container-cache writers, and newly added `.py` files conservatively escalate to `WARM_RESTART` (HTTP stays up, workers respawn and zero-copy reuse `WeightCacheDaemon` when `reload_weights=False`).
   - Source files registered via `recorder.record_code_as_data(path)` invalidate on **raw-byte changes before the AST no-op shortcut**.
   - True HTTP/parent edits escalate to `FULL_RESTART`; weight/quantization/LoRA/RoPE producer changes set `reload_weights=True` independently of restart level.

## Explicit Boundaries & Usage Rules

The following remaining dynamic Python / CUDA edge cases are handled by explicit developer rules rather than speculative static heuristics:

1. **Supported Configurations**: Single-node TP (`dp_size == 1`), Python 3.12+, development/debugging only, with canonical `typing.TYPE_CHECKING` kept `False` at runtime. Unsupported modes (e.g., speculative decoding) are rejected at launch validation.
2. **Cross-Module Plain-Dict / Closure Caches**:
   - `@functools.lru_cache` / `@functools.cache` wrappers in loaded `sglang.*` modules are cleared automatically on swap/rebuild (`stages.clear_sglang_lru_caches()`).
   - Functions that mutate same-file module-level mutable containers (`dict`/`defaultdict`/`set`/`list`) or `self.*cache*` attributes are conservatively escalated to `WARM_RESTART` by `differ.py`.
   - If a function's return value is stored **cross-module** in an unregistered plain `dict`, global, or closure, register a callback via `ResetRegistry.register_reset()` or trigger a manual worker restart:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>"}` (or pass `"files": {...}`).
3. **Uninstrumented Source-as-Data Readers**:
   - Explicit source consumers should call `recorder.record_code_as_data(path)` (raw-byte changes then automatically force restart).
   - If an edit changes code read by an uninstrumented `inspect.getsource()` or `Path.read_bytes()` consumer, trigger `phase="restart"`.
4. **Custom Precomputed Buffers Outside `Stage.WEIGHTS`**:
   - If you edit a custom tensor-computation formula outside `Stage.WEIGHTS` and outside weight/quant/LoRA/config directories, force a fresh weight generation via:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>", "force_reload_weights": true}`.
5. **Newly Added `.py` Files**:
   - Adding a new worker `.py` file always triggers at least `WARM_RESTART` on the first commit (or `FULL_RESTART` for HTTP packages; `reload_weights=True` for weight/model-registry paths) so `pkgutil` / dynamic registries discover it cleanly.
   - Once the fresh worker executes the new functions during your test request, subsequent body edits qualify for in-process `RUNTIME` / `MODEL_FORWARD` live updates automatically.
6. **Bounded Source History**:
   - The parent retains the launch version, the current version, and up to 8 additional source versions (`_TREE_LIMIT = 10`, `_ROLLBACK_LIMIT = 8`), sharing immutable file `bytes` for unchanged files. Check `status.rollback_depth` and `status.retained_versions` in `/server_info`; if an older digest has been evicted, re-submit the desired files or restart on the launch digest.

