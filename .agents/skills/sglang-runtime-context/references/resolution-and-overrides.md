# Resolution Pipeline, Declaration Stash, and Model Overrides

Companion reference to [sglang-runtime-context](../SKILL.md).

## Mid-resolution reads (inside the pipeline only)

Resolution runs in `ServerArgs.resolve_once` and **writes nothing onto the record**: a handler calls `declare_resolution`, the declaration lands in the stash on the instance, and the `ServerArgs` struct fields keep the caller's raw input. Every reader inside the pipeline goes through a view instead of direct attribute reads:

- `resolving_view(server_args)` -- live view (walks the stash per read). Handlers and hooks bind `cfg = resolving_view(server_args)` at the top of the handler.
- `resolved_view(server_args)` -- snapshots the overlay when built; used by post-process passes so a pass reads the state at its own slot.

Resolution hooks and the helpers they call (`ModelConfig`, platform defaults, speculative-algorithm hooks) must read through these views as well. Keep coverage in `test/registered/unit/server_args/test_resolution_declarations.py`, `test_resolution_is_reproducible.py`, and `test_record_holds_the_raw_input.py` focused on the values callers observe.

### Never copy-and-edit a resolved `ServerArgs`

`ServerArgs` is a `msgspec.Struct` (built with `msgspec.defstruct(..., dict=True)`). Because its fields hold raw input while resolved values live in the stash, copying a resolved record with `msgspec.structs.replace` (or `copy`) drops the stash or forces re-resolution from raw input.

- A caller that needs one field changed for a child process (e.g. Ray paths setting `dist_init_addr`) declares it on the record it holds via `declare_resolution(...)` and passes that object. The declaration travels inside the pickled object (`__reduce__` preserves `__dict__` bookkeeping), and the child projects its own bags from it.
- Late launcher-stage rules that cannot run inside `resolve_once` (LoRA normalization, chat-template auto-parser detection) also call `arg_groups.overrides.declare_resolution(server_args, source, **fields)` pre-publish. Returning a new variant instead of declaring on the shared object leaves other holders (HTTP server, multi-tokenizer workers, forked schedulers) with the unresolved object.
- **Why a bag `override` cannot substitute for pre-publish resolution**: bags are projected at `publish` from the declarations over raw fields and do not cross process boundaries. A post-publish `override` updates only the local process's bags, so whole-object readers and child processes never see it.
- Test doubles that need a modified `ServerArgs` copy use `sglang.test.test_utils.server_args_variant`.

## The declaration stash has one writer

Everything that decides configuration during resolution goes through `arg_groups.overrides.declare_resolution(server_args, source, **fields)`. It validates field names against the `Arg(..., resolvable=True)` whitelist, rejects declarations against an already-published config (the stash is projected at publish and never re-projected), and appends to the stash.

| Helper (`arg_groups/overrides.py`) | Role |
|---|---|
| `declare_resolution(sa, source, **fields)` | Single writer into the declaration stash. |
| `run_post_process_pass(sa, fn)` | Runs a pass at its slot, validates its return dict, and declares via `declare_resolution`. Returning `{}` is a pure validation (legal even on a published instance, e.g. `check_server_args` on engine restart). |
| `record_foreign_defaults(sa, ...)` | Wraps external resolvers (out-of-tree platform plugins, registered speculative algorithms) whose interface assigns attributes. Hands them a stand-in backed by `resolving_view` and declares what they assigned so the record stays sealed. In-tree code calls `declare_resolution` directly. |
| `resolution_result(sa, field, default=None)` | Reads what resolution decided for `field` (or raw input if undeclared). |

For whole-object readback (e.g. `/server_info`, gRPC, and in-process `Engine`), call `ServerArgs.resolved_dict()`.

## Adding a model-specific config adjustment

Never assign `server_args` fields from model code. Declare adjustments under `python/sglang/srt/arg_groups/model_overrides/` using helpers in `python/sglang/srt/arg_groups/model_override_base.py`:

- **Constant per-architecture values**: `MODEL_OVERRIDES["MyArchForCausalLM"] = {...}`.
- **Derived values**: `@register_model_override("MyArchForCausalLM")` returning a dict; the callable receives pristine `server_args` + `hf_config` and must not mutate either.
- **Normalization depending on earlier declarations**: a post-process pass invoked via `run_post_process_pass` at its slot (reads a view, returns a declaration dict).
- **Load-time per-model values**: do not declare into the stash. Model-family checkpoint decisions (such as shared-experts fusion) belong on the model class as classmethods queried without an instance: `shared_experts_fusion_disable_reason(hf_config, quant_config)` and `num_fusable_shared_experts(hf_config)`. The scheduler resolves one immutable `ModelExecutionConfig` per model role (target, draft) before workers exist, and `ModelRunner.model_context()` / `model_role_scope()` selects it via `get_model()` (`shared_experts`, `moe_backends`, `linear_attn_backends`, `quantization`). Callers building a model without a runner bind `resolve_model_shared_experts` directly. `TopK`/`HashTopK` retain that config (`top_k` counts routed experts only; `num_shared_topk_slots` derives from the fused count and frozen Waterfill policy).
- **Process-level load-time facts** (device-driven and identical for every runner, e.g. SM80 dtype fallback): record via `get_context().override(source, **fields)`.

Declarable fields are whitelisted by `Arg(..., resolvable=True)` in the namespace classes under `python/sglang/srt/arg_groups/fields/`. Declaring a non-whitelisted field fails at its slot.

## Load-time vs resolution-time (critical)

`ServerArgs.resolve_once` runs in the launcher process before model or platform imports. Any logic that consults an **extensible registry** (for example, out-of-tree platforms registering attention backends in `init_backend()` when `model_runner` is imported) must stay at load time (`ModelRunner` init) and write via `get_context().override()`. Before moving load-time logic into resolution, verify every registry and input it reads is already complete at resolution time.
