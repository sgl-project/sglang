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

## Added Modules & Moved Built Objects (Part D1 Extension — `FORMAT_VERSION = 2`)

Some models construct allowlisted helper submodules (e.g. MiniMax-M3 `_FusedQKVIndexProj`, Muse-Spark `FusedPostExpertNormWeightedSumTRTLLM`) or relocate unchanged construction-time objects (e.g. a layer's `quant_method`) during weight loading/post-processing:

- **Added modules (`NewModule`)**: Export records newly added allowlisted `nn.Module` instances (still refusing replaced, re-classed, or relocated built modules) with their alias names, class identity, and `training` flag. `validate_manifest()` and `_validate_new_modules()` reject duplicate names, reserved `MODULE_FIELDS` segments, collisions with existing skeleton modules, and cyclic parent/alias graphs across module identities before mutation. `_add_modules()` uses two-phase replay: instantiate each allowlisted `nn.Module` via `object.__new__` (never running `__init__`), then attach all alias names in topological parent-before-child order.
- **Moved construction-time objects (`["built", n]`)**: `record_construction()` snapshots `object_state()` (including internal mutable-container aliasing) for plain objects on the skeleton. If loading moves an unchanged construction-time object to another attribute, export emits `["built", n]` pointing to its original skeleton path and `_moved_problems()` refuses any mutated object or leaked internal container. `_built_objects()` resolves these before mutation, rejecting `None`, tensors, modules, protected/global paths, and non-dict objects.

## Coordinating weight loads (Part C)

### Motivation

If one rank maps cached weights while another starts a checkpoint load, the two
can enter different collectives and hang. A barrier at the end of loading cannot
prevent that split or tell a healthy rank which peer rejected a shard.

[Part C of the weight snapshot roadmap](https://github.com/sgl-project/sglang/issues/50943)
coordinates three decisions during startup.

| When | What every rank must establish |
| --- | --- |
| Before loading | The ranks agree on the load settings. Snapshot readers check the shared part of the load spec and select one publication before fetching weights. |
| After loading | All ranks finished loading and passed their checks. With startup overlap, readiness waits for the real weights to replace the capture sentinels. |
| Before publication | Every owner successfully exported its shard. A snapshot becomes visible only after all owners have staged their manifests. A cache daemon also waits for its peers to release their loading communicators before serving. |

### Failure and fallback

Each call to `sync_ranks` uses the load group's CPU barrier and one object gather.
The message contains a local error, a value that must agree, and an optional
per-rank payload. All participants receive the same rank-ordered report on a
disagreement. If a process never reaches the barrier, Gloo reports the missing
ranks to the group leader.

In IPC client mode, every rank must find the same daemon publication or every
rank must miss. Only a unanimous miss permits a disk load. Daemon mode requires
a hit. Multi-rank clients require daemons that advertise a publication ID and
check that ID again on the fetch connection. Restart older daemons before
attaching a multi-rank client.

A snapshot source can veto a raw fallback before any weight transfer. Once a
fetch starts, a failure stops the load. Errors inside a raw loader or NCCL
teardown propagate immediately because peers may already be waiting in those
operations. The coordinator adds no collectives to inference.
