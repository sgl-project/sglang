# Weight Cache & Load-Diff Design (`#50943`)

This package provides SGLang's unified weight snapshot loading interface (`#50943`) for the local weight-cache daemon, persistent snapshot stores, and peer-instance loaders (R-Fork).

A **snapshot** captures the already post-processed state of one rank after raw checkpoint loading and quantization `process_weights_after_loading()`. A snapshot reader constructs the model skeleton on `meta` (`_build_skeleton()`), attaches the owner's storages without re-running weight loading or post-processing, and verifies the result.

## Core Load-Diff Pipeline (Part D1)

`load_diff` drives snapshot export on the owner and zero-post-processing installation on the reader using a single generic model walk (`load_diff.format.walk_model`) with no per-model code:

```text
Owner (raw load)                                  Reader (snapshot hit)
────────────────                                  ─────────────────────
1. _initialize_model()
2. record_construction(model) -> Baseline
   - structure_digest (modules + registrations)
   - ordered child module keys & hook tables
   - initial plain attributes & module-level ids
3. DefaultModelLoader.load_weights() (incl. postprocess)
4. export(model, constructed, spec)               1. _build_skeleton() on meta device
   - walk_model() after post-processing           2. check_install(skeleton, manifest, spec)
   - reject unsupported module edits, hook edits,    - decode & validate manifest format
     global mutations, address keys, pointer         - check storage names/sizes & structure_digest
     tables, scratch/tensor overlaps                 - dry-run reachability, writability & ref guards
   - pack unique storages (preserving aliases,       - leaves skeleton & process state untouched
     offsets, dtypes, shapes, strides)            3. transport.fetch() -> uint8 storages
   - compute per-storage BLAKE3 digests           4. install(skeleton, manifest, storages, spec)
   - emit msgpack Manifest (FORMAT_VERSION)          - rebuild tensor views & swap_tensors() when possible
                                                     - update parameter/buffer registries
                                                     - allocate zeroed reader-owned process-local tensors
                                                     - replay attribute ops (set / fill / del)
                                                     - _verify_install() self-check (views, ops, BLAKE3)
```

### Where to read the code

Start with the four entry points in [`load_diff/`](load_diff/__init__.py).
The [model walk and manifest format](load_diff/format.py) are shared by the owner and reader.

- **Owner.** [`construction.py`](load_diff/construction.py) records the baseline.
  [`exporter.py`](load_diff/exporter.py) builds the storage and tensor tables and
  calls [`diff.py`](load_diff/diff.py) to encode Python state changes.
- **Reader.** [`installer.py`](load_diff/installer.py) runs the
  [compatibility checks](load_diff/checks.py) before fetch, then rebuilds tensor
  views and registries after fetch. [`replay.py`](load_diff/replay.py) binds the
  remaining paths and applies the operations. [`verify.py`](load_diff/verify.py)
  checks the installed model against the manifest.
- **Shared rules.** [`memory.py`](load_diff/memory.py) handles scratch storage
  and process-specific pointers. [`guards.py`](load_diff/guards.py) checks
  references and writes during both preflight and replay.

### Key Design Invariants

1. **Storage-level capture preserves aliases and strides.**
   `build_storage_table()` groups all model tensors by underlying allocation (`untyped_storage`), exporting each non-empty allocation once as a contiguous `uint8` tensor and recording every tensor as `(sid, byte_offset, dtype, shape, stride, cls, requires_grad, home)`. Derived non-parameter attributes (e.g., MLA `w_kc` / `w_vc`) and tensor-attached flags (e.g., FP8 scale metadata) are captured automatically alongside registered parameters and buffers.
2. **Identity preservation via `torch.utils.swap_tensors()` (best-effort).**
   When a tensor already existed at its `home` path on the meta skeleton (and is not a non-registered module-level global), `_build_tensors()` attempts to swap its underlying data in place so existing Python references keep pointing at the same `Parameter` / `Tensor` object, logging a warning if a tensor must be replaced instead.
3. **Process-local scratch tensors are never shipped.**
   Fields declared via `_process_local_fields` (e.g., mutable kernel workspaces) contribute no storage bytes. `_localize()` rejects any overlap between scratch byte ranges and exported storages (including zero-element views, sliced storages, and distinct storage wrappers over overlapping bytes). Each reader allocates its own zeroed tensor of the recorded dtype/shape/device and binds all of its alias places.
4. **Write and reference guards.**
   - `_writable()` and `validate_manifest()` forbid modifying PyTorch bookkeeping (`_parameters`, `_buffers`, `_modules`, hook tables, reserved `MODULE_FIELDS` names), boundaries, or process-global module-level objects (`is_module_level_object`).
   - `_valid_ref_path()` and `_protected_ids()` prevent `["ref", path]` operations from aliasing a protected bookkeeping dict or global object under a new attribute.
   - `_address_keys()`, `_local_address_keys()`, and `_address_tensors()` reject raw pointer addresses stored as dict keys (including inside tuple keys) or 64-bit integer pointer tables.
5. **Self-test vs. independent validation.**
   `_verify_install()` re-walks the installed model to verify that `install()` faithfully replayed `export()` (exact view geometry, registrations, replayed values, and per-storage BLAKE3 digests). It is a self-test, not independent validation; independent raw-vs-snapshot verification is designed for `validator.py` (Part E1, currently a stub), which shares no code with `load_diff`.

## Expert Map Carrying & Adoption (Part D2 — `FORMAT_VERSION = 2`)

In MoE models with EPLB / custom `--init-expert-location`, an owner's physical expert rows are ordered according to its `physical_to_logical_map`. If a reader installs those weights without adopting the owner's map, tokens route to the wrong experts.

- **Manifest & validation (`load_diff/format.py`)**: `Manifest.expert_map` carries `ExpertMap(num_logical_experts, ep_size, rows, digest)`. `validate_manifest()` verifies shape divisibility by `ep_size`, that every layer holds all logical experts, and the SHA-256 `expert_map_digest(rows)`.
- **Pre-fetch cross-rank agreement (`snapshot_loader.py`)**: `_lookup_manifest()` carries `load_diff.owner_expert_map_digest(manifest)` in `LookupResult.expert_map` alongside `_lookup_agree_extra()`, so ranks that see the same snapshot version with mismatched expert maps fail before any byte moves.
- **Refuse before attach, adopt after verify (`load_diff/installer.py`, `expert_map.py`, `expert_location.py`)**: `check_expert_map()` runs in both `check_install()` and `install()` before attaching tensors; once `_verify_install()` passes, `adopt_expert_map()` calls `ExpertLocationMetadata.adopt_layout()` (updating dispatch tensors in place without moving weight rows, preserving `physical_capacity` and CUDA Graph tensor pointers) and rebuilds LPLB solvers via `moe_ep_setup.rebuild_lplb_solvers()` when `"lp"` dispatch is active.
- **Draft isolation**: `spec.role == "draft"` never exports or adopts the target's expert map, and refuses any draft manifest carrying `expert_map != None` in both `check_install()` and `install()`.
