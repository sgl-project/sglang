---
name: sglang-runtime-context
description: RuntimeContext tiers, ServerArgs overrides, leases, per-forward state; load before editing runtime_context.
---

# SGLang Runtime-Context Architecture

`sglang.srt.runtime_context.RuntimeContext` (process singleton via `get_context()`) owns all process-static runtime state across six tiers:

| Tier | Accessor | Holds | Lifecycle |
|---|---|---|---|
| raw config seed | `get_server_args()` | Published `ServerArgs` (`msgspec.Struct`): raw user input for debugging, dumps, and provenance. **Off limits for business-code field reads** (enforced at zero by `test_global_config_read_ratchet.py`). | Published at process entry; re-publish is last-publish-wins (re-projects bags); read-only after resolution. |
| resolved config | `get_exec()`, `get_memory()`, `get_schedule()`, `get_model()`, `get_spec()`, `get_serving()`, `get_observability()`, `get_disagg()`, `get_lora()`, `get_mm()`, `get_device()` | Namespace `_ConfigBag`s: single source of truth for resolved config. Leaves are real instance attributes (Dynamo-traceable). Zero-arg module functions bound once per module. | Projected at `publish()` from declarations over raw fields; mutated only via `get_context().override()`. |
| runtime flags | `get_flags()` | Init-derived mutable state (`msgspec.Struct` groups): `capture`, `moe`, `dp`, `sp`. | Materialized at subsystem init; groups provide transactional `override()` for tests. |
| resources | `get_resources()`, `get_stream(name)`, `get_buffer(name, factory)` | Process handles: graph memory pool, EPLB/LPLB state, TCPStore, named side streams, persistent buffers. | Lazy; cleared by `reset_context()`. |
| per-forward | `get_forward()` | Forward-scoped flags (`multi_stream`, `moe_output_buffer`, `attn_inputs`, `is_extend_in_batch`, `sp_active`, etc.). | ContextVar-backed (or plain dict slots for `_GRAPH_VISIBLE` compiled flags); `scoped(**kw)` restores on exit. |
| parallel | `get_parallel()` | One spelling per name: scoped override -> permanent stamp -> published `parallel` bag leaf. | Ranks stamped at `publish()`; group handles stamped at dist init; widths from published bag. |

`reset_context()` (unit-test teardown) clears published config and installs fresh `flags`, `resources`, and `forward` tiers.

## Reading & Mutating Config

`ServerArgs` is a `msgspec.Struct` assembled from namespace classes under `python/sglang/srt/arg_groups/fields/` (each declaring `_NS_PATH`). Resolution (`ServerArgs.resolve_once`) never writes fields on the instance: it records decisions in a declaration stash, and `publish(server_args, role=...)` projects the namespace bags from that stash.

### Publishing & roles

- Every process entry calls `publish(server_args, role=...)` (`run_scheduler_process`, Ray `SchedulerActor`, DP controller, tokenizer/launcher as `role="tokenizer"`, detokenizer, encoder, weight-cache daemon, multi-tokenizer worker, encoder TP/DP workers, benchmarks). Constructors (`ModelRunner`, `TokenizerManager`, `MMEncoder`) call `assert_published` instead of publishing (except `MMEncoder`, which publishes its handed config as `role="encoder"`). `run_multi_detokenizer_router_process` does not publish yet; add `publish` before adding any bag read under it.
- `role` keys `ROLE_NAMESPACE_SETS`: `SGLANG_ROLE_NAMESPACES=record` audits per-role reads (disable `torch.compile` while auditing, since traced reads are not observed; persist via `SGLANG_ROLE_NAMESPACES_OUT`), and `=enforce` fails closed outside the role's allowed set (`None` = unrestricted).

### Where to read each kind of value

Never read `get_server_args().field` in business code. Choose the right source:

- **Resolved config leaf**: `get_<ns>()[.sub].field` (e.g. `get_exec().moe.moe_a2a_backend`, `get_schedule().max_running_requests`). Sees post-publish overrides and traces cleanly under `torch.compile`.
- **Runtime-named leaf** (control-plane / readback): `get_context().config_leaf(name)`. Resolves through the same `NS` map as `override` and raises on non-leaves.
- **Derived leaf (`Derived(fn=...)` in `arg_groups/fields/`)**: computed once at publish into a plain bag leaf (e.g. `get_exec().mamba.enable_mamba_extra_buffer`, `get_exec().moe.is_ep_joiner`, `get_model().is_startup_weight_load_overlap`), or via bag-derived accessors in `runtime_context.py` (`attention_backends()`, `max_speculative_num_draft_tokens()`, `cutedsl_moe_max_num_tokens()`).
- **Instance-derived value** (combines HF config or fields with no leaf): use the named accessor in `runtime_context.py` (`mamba_cache_chunk_size()`, `mamba_checkpoint_grid()`, `mamba_track_grid()`, `uses_mla_backend()`, `process_model_config()`, `requested_model_path()`, `published_quantization()`). Add a new accessor here only when a bag-derived leaf cannot express it.
- **Per-model value** (differs between target and draft in one process): resolved once per model role into an immutable `ModelExecutionConfig` (`get_model().linear_attn_backends`, `shared_experts`, `moe_backends`, `quantization`, `load_format`). Selected via `ModelRunner.model_context()`, `model_role_scope(role)` / `draft_model_scope()`, `@in_draft_model_scope`, or `get_model().override(...)`; read through `current_moe_backends()`, `current_shared_experts()`, `bound_linear_attn_backends()`, or `target_model_quantization()`. Layers read once at construction and retain it; never store per-model state in `get_flags()` or overwrite a shared bag leaf.
- **Runner-instance fact** (device, process groups, pools, peers): pass as a constructor argument (e.g. `MMEncoder(gpu_id=...)`) and read from the runner. Never copy-and-edit `ServerArgs`.
- **Legitimate `ServerArgs` parameter/instance reads**: whole-object factories (`ModelConfig.from_server_args`, `build_load_config`, `DllmConfig.from_server_args`), resolution helpers taking `resolved_view`, and residual construction-path reads on `GrammarManager` / `MMEncoder`. Do not read resolution-filled or runtime-mutated fields off a handed `server_args` inside a published process (read the bag, `get_model()`, or constructor arg instead). Tokenizer managers, `entrypoints/`, and multimodal processors read the bags (one live config per process; concurrent multi-Engine is unsupported, sequential rebuild is legal).

### Mutating config after publish

- **Only entry point**: `get_context().override(source, **fields)`. Updates bag leaves in place and appends to `get_context().overrides_log()`; never writes through to `ServerArgs` (which stays read-only).
- **Control-plane updates** (weight reload, HiCache mirror attach, chat-template parser): call `TokenizerManager.record_config_updates(source, **fields)` (wraps `override`). Exception: tokenizer-side weight reload records `load_format` in the bag but keeps `model_path` and `served_model_name` on `TokenizerManager` (`_MANAGER_OWNED_FIELDS`, overlaid by `config_value` / `resolved_config_dict`) because bags do not cross process boundaries; the scheduler overrides its own copy in `ModelRunner.update_model_fields`.
- **Pre-publish / cross-process changes**: declare with `declare_resolution(...)` before publish; see [references/resolution-and-overrides.md](references/resolution-and-overrides.md).

## Parallel topology (`get_parallel()`)

`ParallelContext._read` resolves every name in strict order: scoped `override()` -> permanent `override_permanently()` stamp -> published `parallel` bag leaf (no `.config` hop). Reading an unpublished config leaf raises `ValueError`; reading an unstamped rank/group handle raises `RuntimeError`; unknown names raise `AttributeError`. Bare reads trace under `torch.compile(fullgraph=True)`.

- Groups are built at configured widths (validated on stamp/override in `_validate_parallel`). Six derived quotients (`attn_tp_size`, `attn_dp_size`, `attn_dcp_size`, `moe_ep_size`, `moe_tp_size`, `dcp_enabled`) are computed once at publish into bag leaves (`dcp_enabled` means `dcp_size > 1`, not that `_DCP` is initialized; only `_DCP` is optional after init).
- **Three special spellings**:
  1. MoE communicator width: call `get_moe_cp_size()`, not `get_parallel().moe_dp_size` (`initialize_model_parallel` aliases `_MOE_DP` to `_ATTN_CP` when `attn_cp_size > moe_dp_size`).
  2. Draft TP scope: `patch_tensor_parallel_group` overrides `tp_size`, `tp_rank`, and `tp_group` for its scope; readers inside use normal names.
  3. Elastic EP: scales `ep_size` / `dp_size` on the published bag while existing group coordinators keep their construction widths.

## Runtime flags (`get_flags()`)

Use `get_flags()` for init-derived process-wide state (parsed enums, platform probes, capture state) -- never config mirrors or per-model values.

- `Flags` and its four groups inherit `_FlagGroupBase(msgspec.Struct)` (typo-safe `__setattr__` against `__struct_fields__`, plus transactional test-only `override(**kw)`):
  - `capture` (`CaptureFlags`): `enable_torch_compile`, `disable_dispose_tensor`.
  - `moe` (`MoeFlags`): seeded by `initialize_moe_config()` at scheduler init; fallback only when no `ModelExecutionConfig`s are installed (active per-model choices live on `get_model().moe_backends`).
  - `dp` (`DpFlags`): materialized by `initialize_dp_attention` (`is_dp_attention_enabled()` shims `flags.dp.enabled`).
  - `sp` (`SpFlags`): LayerNorm sequence-parallelism `enabled` flag, materialized by `initialize_layernorm_sp` after distributed setup.
- To add a leaf: declare a `msgspec.Struct` field with a default matching pre-init behavior, materialize it at the owning subsystem's init, and keep any public accessor as a shim.

## Resources (`get_resources()`)

`Resources(_FlagGroupBase)` holds named slots and two lazy registries:

- `get_stream(name)` / `set_stream(name, stream)`: **name leases by subsystem role** (`"alt"` for model alternate streams, `"offload"` for offloader copy, `"dp_tbo_comm"` for DP-TBO comm, `"lora_side"` for LoRA). Share a name only when work belongs on the same stream.
- `get_buffer(name, factory)`: persistent named buffers; grow-only or per-device buffers manage `resources.buffers` entries directly.
- Manager singletons (`graph_memory_pool`, `expert_distribution_recorder`, `expert_location_metadata`, `tcp_store`, `tbo_event_pool`, etc.) keep owning module accessors as facade shims preserving lazy defaults (e.g. Noop EPLB recorder, not `None`) and publish-once contracts.
- Stream and buffer creation are driver calls: lease at init/warmup time, never inside CUDA-graph capture.

## Per-forward flags (`get_forward()`)

`ForwardFlags` separates eager-only flags (ContextVar-backed; thread-isolated; new threads see defaults) from `_GRAPH_VISIBLE` flags (plain dict slots because Dynamo cannot trace ContextVars; single-threaded on the model forward thread -- TBO interleaves ubatches on one thread).

- Write with `get_forward().scoped(**kw)` (transactional, exception-safe restore). Use `set(name, value)` only for intentionally sticky legacy setters like `is_extend_in_batch`.
- Do not assume ContextVars propagate to already-running or newly spawned threads.

## References

- [references/resolution-and-overrides.md](references/resolution-and-overrides.md) -- mid-resolution views, declaration stash (`declare_resolution`, `run_post_process_pass`, `record_foreign_defaults`), `model_overrides/`, load-time vs resolution-time
- [references/testing-and-pitfalls.md](references/testing-and-pitfalls.md) -- config-sweep breakage patterns, testing idioms, guardrails/ratchets, `torch.compile` storage matrix, and debugging pitfalls
- Source: `python/sglang/srt/runtime_context.py`, `python/sglang/srt/server_args.py`, `python/sglang/srt/arg_groups/overrides.py`, `python/sglang/srt/arg_groups/fields/`
- Executable spec: `test/registered/unit/test_runtime_context.py`, `test_runtime_context_config_bags.py`, `test_server_args_namespaces.py`, `test_global_config_read_ratchet.py`
