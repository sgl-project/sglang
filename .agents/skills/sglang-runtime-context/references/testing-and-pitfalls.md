# Testing Idioms, Guardrails, and Config-Sweep Pitfalls

Companion reference to [sglang-runtime-context](../SKILL.md).

## Five ways a config sweep breaks untested paths

Check all five before landing a config or signature cleanup:

1. **External implementations of an interface**: Dropping a parameter requires auditing plugin bases, not just in-tree callers (e.g. `CustomSpecAlgo` receives the built-in dispatch argument list). Guard: `test/registered/unit/spec/test_plugin_hook_signatures.py`.
2. **Publish order inside each process entry**: Having `publish()` somewhere in a file does not guarantee reads run after it. Spawned workers (`MMEncoder` for encoder DP/TP, Ray `SchedulerActor`) start with an empty context. Launch-path guard: `test/registered/unit/test_pre_publish_readers.py`; check other spawned entries by review.
3. **Role namespace restrictions**: `ROLE_NAMESPACE_SETS` limits which namespaces audited roles may read (e.g. DP controller reads `exec` only). A cross-namespace helper passes default-mode tests but aborts startup under `SGLANG_ROLE_NAMESPACES=enforce`. Prefer answering from the caller's own namespaces over widening the set.
4. **Sibling readback surfaces**: Changing server-info or model-info reporting requires updating HTTP, both gRPC roles, the Rust frontend, and in-process `Engine`. Guard for server info: `TestServerInfoTransportParity` in `test/registered/unit/entrypoints/test_server_info.py`; check `Engine.get_server_info` and model info by review.
5. **Accessor name collisions and member calls**: Each bag getter (`get_model()`, `get_disagg()`, ...) is a zero-arg module function bound once per module. Shadowing it with a same-named import (`from model_loader import get_model`) or calling it as an object member (`manager.get_disagg()`) imports cleanly and fails only at runtime. `ruff --select F811` catches import shadowing; `RuntimeContext` deliberately has no bag-named members and no delegating `__getattr__` so member-call bugs raise `AttributeError`.

Write guardrail tests over **derived** sets, never hand-kept lists that silently drift from live entry points or field sets.

## Testing idioms

- **Override causes, not effects**: Compose transactional scoped overrides instead of hand-building and publishing config objects:
  - `get_context().override_server_args(**fields)` -- builds a fresh dummy-boundary `ServerArgs` and projects bags. The bare call only constructs the override; use `with get_context().override_server_args(...):` or `ov = ...; ov.install(); self.addCleanup(ov.restore)`.
  - `get_<ns>().override(**fields)` -- scoped override on one bag's leaves (use when a constructed `ServerArgs` cannot carry the value, e.g. `get_device().override(device="meta")`).
  - `get_parallel().override(...)`, `get_flags().<group>.override(...)`, `get_forward().scoped(...)`.
- **Never fake config with `SimpleNamespace` or monkeypatched import bindings**: Production reads published bags, so `server_args=SimpleNamespace(...)` or `module.get_x = lambda: ...` stops intercepting once readers use bags. Only stub a single named accessor as a last resort when isolating a branch unreachable via published config, and document why in the test.
- **State topologies by publishing or naming widths**: Derived parallel quotients (`attn_tp_size`, `attn_dp_size`, `attn_dcp_size`, `moe_ep_size`, `moe_tp_size`, `dcp_enabled`) are computed once at publish; overriding a raw parallel leaf does not recompute them. Publish a config or override the derived width directly.
- **Per-runner attributes on mocks**: Set runner-owned attributes (`kv_cache_dtype_str`, `server_args` for whole-object passes) explicitly on mocks. `MagicMock(spec=...)` surfaces missing post-`__init__` attributes immediately.
- **Standalone `GrammarManager` vs `MMEncoder`**: `GrammarManager.__init__` calls `create_grammar_backend` (reads `get_exec().kernel.grammar_backend`) when `skip_tokenizer_init` is false, so standalone tests must publish or patch that factory. `MMEncoder.__init__` calls `publish(server_args, role="encoder")` itself.
- **Lightweight fixtures & teardown**: `ServerArgs(model_path="dummy")` resolves through the fast early-return path and still enforces the post-resolution write seal. Call `reset_context()` in teardown whenever a test publishes outside a scoped override.
- **Asserting resolution output**: Assert `resolution_result(sa, "field")`, not `sa.field` (which holds raw input). Assert `sa.field` only when testing that the raw record stayed untouched.
- **Run changed test files per-file (separate processes)**: A monolithic local pytest run can hide a missing `publish()` when an earlier file published into the shared process singleton.

## Guardrails and review rules

1. **Strict mutation guard**: `ServerArgs.__setattr__` raises unconditionally on any field write once resolution finishes. Projected `_ConfigBag` instances are sealed the same way.
2. **No-copy contract** (review rule): Do not copy-and-edit a resolved `ServerArgs` in production code. When rerouting a writer to `get_context().override`, flip all its readers to bags in the same commit (no transitional dual-write).
3. **Retired legacy accessor**: `get_global_server_args()` raises unconditionally (`test/registered/unit/test_runtime_context.py`). Use bag leaves, `get_model()` leaves for per-model values, named accessors, or the owning runner. Keep `get_server_args()` strictly for whole-object dumps, provenance, and whole-object hand-offs.
4. **Global config read ratchet** (`test/registered/unit/test_global_config_read_ratchet.py`): `TestGlobalConfigReads` enforces zero business-code attribute reads off `get_server_args()` (direct, aliased local/module/instance, or `getattr`), exempting only `runtime_context.py`, `server_args.py`, and `arg_groups/`. `TestNoRenamedAccessorImports` bans `import ... as` aliases of `get_server_args`.
5. **Module-state rule** (review rule): Put new process-wide mutable runtime globals on a `Flags` group or `Resources` slot (and per-model values in `get_model()`), never bare module globals.
6. **Two-way namespace coverage** (`test/registered/unit/test_server_args_namespaces.py`, `test_runtime_context_config_bags.py`): Every `ServerArgs` field must map to a namespace via its `arg_groups/fields/` class, and projected bags must match fields exactly.

Never module-skip a test to work around an unpublished context; seed the context instead.

## Hard-won pitfalls

- **Moving code drops draft early-return guards**: Draft workers share the target's published config (no draft config copy). Relocating a method body out of a draft-aware call site loses `if self.is_draft_worker: return` guards while still reading target bags. Select draft per-model values via `draft_model_scope()` / `ModelRunner.model_context()`.
- **Registry-completeness timing**: Gates consulting extensible registries (e.g. platform `init_backend()` registered at import) must run at load time, not inside `resolve_once`.
- **Late function-scope imports shadow module names** for the entire function (`UnboundLocalError` on earlier lines). Audit moves with AST, not grep.
- **Stream lease names are per-role**, not per-API-shape; sharing a stream name across independent roles serializes overlap.
- **`torch.compile` storage matrix** (piecewise CUDA graph compiles model forwards):
  - `ContextVar`: untraceable (hard error).
  - Dict slots: guarded per value (a varying int triggers recompiles until `torch._dynamo hit config.recompile_limit`; bools with <=2 values are tolerable -- see `ForwardFlags._GRAPH_VISIBLE`).
  - **Instance attributes**: compile-friendly (automatic-dynamic for ints). Config-bag leaves are real instance attributes for this reason; `ParallelContext.__getattr__` is verified traceable under `torch.compile(fullgraph=True)`.
  - Test changes with a piecewise-prefill boot of a small model to catch recompile storms.
- **Launcher e2e crashes**: Child crashes tear down the process tree and can kill pytest silently; run with `PYTHONUNBUFFERED=1` and inspect child logs.
- **Device-side async asserts**: CI enables `SGLANG_ENABLE_ASYNC_ASSERT=1` (`torch._assert_async` probes). A failed device assert kills the process without a Python traceback (silent corruption locally when off). Enable it when reproducing CI crashes.
- **Fastest config-divergence diff**: CI startup logs print the full `server_args=ServerArgs(...)`; diff that line between runs.
