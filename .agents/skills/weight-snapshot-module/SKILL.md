---
name: weight-snapshot-module
description: Model and layer authoring rules for weight caching and snapshot loading (#50943) — what belongs in load_weights / post-load hooks vs __init__, meta-device construction, and _process_local_fields declarations. Use when writing or reviewing any model, layer, quantization method, load_weights, post_load_weights, or process_weights_after_loading hook.
---

# Weight Cache & Snapshot Module Rules

Apply these rules whenever you write, modify, or review a model constructor (`__init__`), quantization method, `load_weights()`, `post_load_weights()`, or `process_weights_after_loading()`.

Full reference: `python/sglang/srt/weight_cache/README.md` (roadmap `#50943`).

Why these rules exist: weight-cache and snapshot readers construct the model skeleton under `torch.device("meta")`, **skip `load_weights()` and weight post-processing**, and install the owner's tensors (parameters and buffers on today's `ipc_loader.py`; full tensor and plain-attribute replay under `#50943`). Shared weights must be treated as immutable after loading.

## Rule 1 — What belongs in loading hooks vs. what does NOT

Keep the three loading hooks separated:
- `load_weights()`: ingest checkpoint tensors (may be called per bucket during online weight updates).
- `post_load_weights()`: model-specific post-load derivations.
- `process_weights_after_loading()`: quantization-method packing and layout transforms.

**Allowed in loading hooks:**
- Loading checkpoint tensors into parameters and registered buffers.
- Creating derived tensors (e.g., MLA `w_kc`/`w_vc`, packed weights) and plain Python data attributes (`int`, `float`, `bool`, `str`, plain containers) attached to modules or quantization objects (replayed generically under `#50943`; legacy IPC installs parameters/buffers only unless explicitly handled).
- Finishing load-time weight transforms (scale folding, packing, layout conversion) before `forward()`.
- Dropping temporary staging containers once all paired weights are complete (while preserving pending halves across incremental bucket calls until load / session completion).

**Disallowed in loading hooks:**
- **Leaving a newly created callable, lambda, closure, or `LazyValue` attached to the model** (e.g., `routed_experts_weights_of_layer`). Local helper functions not stored on the model are fine. Put model-attached descriptors in `__init__` (as `Qwen3MoeForCausalLM.__init__`, `DeepseekV2ForCausalLM.__init__`, and `GptOssForCausalLM.__init__` do) or as a `@property` backed by a plain `None` cache field reset in `load_weights()`.
- **Adding, replacing, re-classing, or renaming `nn.Module` instances**, or adding/removing/reordering PyTorch hooks. Build submodules deterministically in `__init__`.
- **Storing post-load state in module globals, class variables, or external C++ singletons**, or mutating module-level shared objects. Keep state on the model object tree walked by `weight_cache/load_diff_format.py:walk_model()`.
- **Storing raw device addresses into weight storages** in Python `int` attributes (`encode_value()` rejects them) or 64-bit integer tensors (rejected by `#50943` load-diff export).
- **Deferring in-place weight mutations to the first `forward()` call.** Today shared weights are mapped read-write (a write silently corrupts co-attached engines), and under `#50943` `vmm_fd` maps weights read-only. Fold transforms during loading instead.

## Rule 2 — Constructors must build cleanly on the `meta` device

- Follow the active default device (`torch.get_default_device()` or `device=None`) for parameters, buffers, RoPE caches, and workspaces inside `__init__`.
- Never hardcode `device="cuda"`, `current_platform.device_type`, or `torch.cuda.current_device()` during `__init__`.
- Ensure unregistered private scratch buffers (e.g., cuDNN workspaces) reach the reader's execution device before first kernel use — either via `_process_local_fields` reconstruction (`#50943`) or lazy allocation on the execution device — rather than remaining on `meta` or `cpu` after IPC attach.
- Keep the module tree deterministic so owner and reader produce the same `structure_digest()` (`weight_cache/load_diff_format.py`).

## Rule 3 — Declare per-process kernel scratch with `_process_local_fields`

For unregistered tensors that kernels overwrite on every forward call (CUTLASS scratch/pointer tables, Marlin workspaces, cuDNN workspaces), declare them on the owning class (`weight_cache/load_diff_format.py:process_local_fields()`):

```python
class MyQuantMethod:
    _process_local_fields: ClassVar[frozenset[str]] = frozenset(
        {"workspace", "problem_sizes"}
    )
```

- Must be plain (unregistered) tensor attributes (`walk_model()` rejects declared `nn.Parameter` or registered buffers).
- Declarations accumulate across the class MRO.
- Must not share storage with any published weight tensor (enforced by `#50943` load-diff export).
- Must be safe to recreate on the reader's execution device as zeros of the same shape and dtype.

## Review checklist

1. Does `__init__` succeed under `with torch.device("meta"):` with zero accelerator allocations, and do private workspaces reach the execution device before first kernel use?
2. Does `load_weights` avoid attaching newly created functions, lambdas, closures, or `LazyValue` wrappers to the model?
3. Do loading hooks leave the module tree and hook registries unchanged and avoid mutating module globals?
4. Are all in-place weight transforms finished in `post_load_weights()` / `process_weights_after_loading()` (none deferred to first `forward()`), with temporary staging holders dropped once loading completes?
5. Are unregistered per-process kernel scratch tensors declared in `_process_local_fields`?
