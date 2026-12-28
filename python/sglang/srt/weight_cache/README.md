# Weight Cache & Load-Diff Design (`#50943`)

This package provides SGLang's unified weight snapshot loading interface (`#50943`) for the local weight-cache daemon, persistent snapshot stores, and peer-instance loaders (R-Fork).

A **snapshot** captures the already post-processed state of one rank after raw checkpoint loading and quantization `process_weights_after_loading()`. A snapshot reader constructs the model skeleton on `meta` (`_build_skeleton()`), attaches the owner's storages without re-running weight loading or post-processing, and verifies the result.

## Snapshot sources, publishers and transports

[`SnapshotLoader`](snapshot_loader.py) tries snapshot sources in order and
coordinates the choice across ranks. For example, given a peer source and
a persistent backend that implements both source and publisher interfaces:

```python
loader = SnapshotLoader(load_config, sources=[peer, store], publisher=store)
model = loader.load_model(model_config=model_config, device_config=device_config)
# Before any mutation, persist the validated weights if needed.
manifest = loader.publish_snapshot()
```

Every source and publisher must return the same canonical `checkpoint_id()`
for a request, even when used alone. Derive it locally from the request.
The default uses the model path and revision. Use an immutable revision for
mutable paths. A publisher-only load uses the publisher's ID, so a later
store-only reader can find the publication. A mismatch aborts the load
across ranks before lookup. All ranks agree on the ordered source IDs and
which source, if any, is also the publisher.
Use distinct, rank-independent `backend_id` values for multiple instances of
the same backend.

1. The leader calls `get_committed_version()` on the current source. Each
   rank calls `lookup()` for its shard at that exact version. The manifest
   and reader transport in `SnapshotLookupResult` stay local to the rank.
   Ranks verify the version and compare the `agreement_key` of every hit
   before construction or transfer. Put group-wide protocol requirements in
   the key. Device UUIDs, addresses and handles stay local.
2. A clean miss on any rank releases all partial hits. The rejected source's
   `validate_fallback()` can veto the next source or raw checkpoint load.
   `max_pending_wait` budgets retries on `Pending` separately for each marker
   read and manifest lookup. An in-flight call may finish after the deadline.
   Backends must set their own I/O timeouts. Errors stop the load on every rank.
3. After a collective hit, ranks prepare the skeleton, fetch, install and
   validate. If all sources miss, the configured raw checkpoint loader runs
   its normal weight processing. A publisher with no sources starts there.
   After either path, ranks exchange `LoadStatus(maps_shared=...)` so every
   rank knows whether any rank has shared mappings.
4. A hit from the publisher object itself needs no new publication. On a
   hit elsewhere, `publish_snapshot()` reuses the validated bytes, load-diff
   and attestation. The destination supplies its own transport metadata and
   receives a fresh version. Each rank stages its manifest before the leader
   commits. Each attempt needs a dedicated export transport to protect the
   previous version's bytes. If the final collective fails after commit,
   `discard()` restores the preceding valid version unless a newer commit
   has superseded it. A discarded version cannot be committed later.

Both raw exports and write-backs check the model's parameter and buffer
storages. A registered buffer makes the entire underlying allocation private,
even when its view is disjoint from a parameter. Write-back preserves private
source storage. If a zero-copy source has already exposed a buffer through
a read-only mapping, the loader rejects the snapshot.

[`WeightTransport.fetch()`](transport.py) receives caller-owned
`VmmWeightStorage`. Closing the reader session leaves installed mappings
alive. [`VmmTransport`](vmm_transport.py) imports read-only shared CUDA
allocations by file descriptor and receives private bytes separately.
On the owner, `get_export_transport()` provides the transport that prepares
the weights for later pulls. Drop the model before publishing when the
export transport consumes and repacks its storages.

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
4. validator.attest(model, spec)
5. export(model, constructed, spec)               1. _build_skeleton() on meta device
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
                                                  5. validator.validate(model, storages, attestation, spec)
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
   `_verify_install()` checks replay against the export manifest.
   [The validator](validator.py) compares the installed model against a
   separate observation of the raw model, including fields export may miss.

## Final-state validation (Part E1, draft)

Only unquantized `Qwen3ForCausalLM` targets are eligible for snapshots.
Legacy ModelOpt requests and other model classes load raw. Before enabling
another model, exercise its checkpoint loader and post-processing, then
check export, installation on meta, and validation against the raw model.
An object can be readable by the validator but impossible to replay.

The owner calls `attest` after post-processing and before export. Only the
exporter records construction state. The reader checks the format before
fetching bytes, then calls `validate` after install and evaluation setup.
The two processes never need simultaneous access to the reference model.
The manifest binds the reference to a load specification and rank.

The 100-byte attestation contains a four-byte versioned header and three
BLAKE3 digests. Mismatches identify the affected categories.

- **Python state** includes typed final values, class names, ordered registries,
  object references, tensor attributes and the target's global expert map.
  A flag set only by the constructor still participates in comparison.
- **Tensor layout** includes logical storage groups, byte offsets, strides,
  shapes, dtypes, device kinds and gradient flags. A tied parameter stays
  one object. Two views can share storage and remain separate objects.
  Contained wrappers use the outer range plus a displacement. First visits
  determine the group order, so moving the VMM base preserves the digest.
- **Storage bytes** covers each logical allocation once, including padding
  inside it. CUDA hashing runs on the current stream. The caller must finish
  writes on other streams before observation. Scratch declared through
  `_process_local_fields` keeps its layout and aliases. Reader scratch must
  start zeroed and must not overlap fetched storage.

The Python fingerprint assumes trusted, identical code in both processes.
It preserves instance field order because a forward pass can iterate
`vars(self)`. Supported helpers include enums, ranges, named tuples,
`msgspec.Struct` records, partial functions, dictionary-backed dataclasses
and the explicit helper types in `validator.py`. Function references include
their identity in that build, defaults and captured state. Validation never
calls a model function to discover its value.

As in the load specification, HF config fields and nested plain dictionaries
are compared in sorted key order. Checkpoint paths and the top-level serving
limit (`context_len`) stay local to the reader. Derived fields on model layers
still participate in validation, including the order of ordinary mappings.

`_Walk.visit` compares immutable values by content before tracking references.
The dispatcher starts with common `_HANDLERS` and looks up a lazy handler
factory in `_MODEL_HANDLERS` by `LoadSpec.model_class`. Register an exact
class with `_fields` when all its state lives in `vars(obj)`. Otherwise give
it a dedicated handler and call `visit` on its children to preserve aliases
and cycles. Modules, dataclasses, HF configs and `msgspec.Struct` records
have generic handlers. Unknown types raise `ValidationError` with the field
path.

Transformers can set `_is_hf_initialized` on modules during ordinary
construction and leave it absent on meta. The exporter replays the owner's
boolean marker even if it predates checkpoint loading. The validator still
compares it as an ordinary field.

Communication groups are compared by ordered membership, rank within the
group and world size. Coordinators also compare logical name and device kind.
Raw PyTorch process groups compare description and backend. These checks use
local metadata only. The multimem gatherer keeps its own token capacity,
which depends on scheduling. Validation still distinguishes lazy setup from
a disabled gatherer and checks the synchronization policy.

CUDA streams must be local and match priority and default-stream status.
Locks must be unlocked. These objects still participate in reference tracking.
Active hooks, unknown native objects and unsupported tensor types refuse the
snapshot.

The validator cannot infer whether a declared scratch field is actually
written before use. Check those declarations and compare raw and installed
inference outputs in CI. Transport checks own mapping permissions and
provenance. A matching digest alone cannot prove zero-copy sharing.

## Rebuildable NamedTuples & Shared Scratch Storage (Part D1 Extension)

The load-diff format stays at version 1. Readers accept existing snapshots, and
writers keep the original four-field `Local` array unless an entry shares
storage with an earlier one. Older readers reject snapshots that use the fifth
`same_as` field or the new `ntuple` tag.

The model walk rejects NamedTuples with an instance `__dict__`, even when
loading retains the original tuple. Otherwise changes to attributes outside
the tuple items would be lost. Readers also reject such classes before rebuilding them.

- **Rebuildable NamedTuples (`["ntuple", mod, qual, items]`)**: Some models (e.g. DeepSeek-V4.1 `HcSubLayer`) rebuild lightweight `NamedTuple` holders after weight loading. Reconstruction is restricted strictly to `REBUILDABLE_CLASSES` already loaded in `sys.modules` via `tuple.__new__` (never running custom constructors, rejecting instances with `__dict__`). `check_install()` validates allowlist membership, exact `_fields` arity, and any nested `["ref", ...]` / `["module", ...]` targets before bytes move; during `install()`, allowlist membership, `_fields` arity, and nested `["ref", ...]` paths are re-checked before decoding each operation (nested `["module", ...]` targets resolve during decoding). Shared rebuilt `NamedTuple` instances preserve identity via `["ref", ...]`.
- **Process-local `same_as` sharing**: `Local.same_as` preserves distinct tensor objects (e.g. `workspace` and `workspace.detach()`) backed by a single reader-owned scratch storage, enforcing canonical root references and matching `(dtype, shape, where)` in `validate_manifest()` and verifying storage sharing in `_verify_install()`.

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

For local VMM loads every rank must find the same publication or every
rank must miss. A client can start without a local daemon. In daemon mode
a missing process is an error, but an owner that explicitly skipped
publication holds no weights and permits checkpoint loading. Readers check
the publication ID again on the fetch connection. Upgrade clients and daemons
together for version 3 of the socket protocol.

The load spec also pins the worker's multimodal layout (`skip_vision_tower`):
a pure PD decode server (`--disaggregation-mode decode` without
`--enable-pd-role-switch`) skips its vision tower, so its spec never matches a
snapshot published under a prefill, unified, or role-switching configuration of
the same VLM — and vice versa. Launch a standalone daemon with the same
disaggregation role flags as the engines it serves; a spec mismatch is not a
miss, so mismatched engines refuse to start rather than silently reloading
from disk.

A snapshot source can veto a raw fallback before any weight transfer. Once a
fetch starts, a failure stops the load. Errors inside a raw loader or NCCL
teardown propagate immediately because peers may already be waiting in those
operations. The coordinator adds no collectives to inference.

## Identifying the weights (`LoadSpec`)

### Contract

An engine attaches only when it and the daemon compute an equal `LoadSpec`
(`schema.py`), built by `build_load_spec` (`config.py`). `LoadSpec` holds
everything that decides the weights one rank loads. Equal specs must mean equal
weights, and the engine and the daemon must compute the spec from the same
state. When either fails:

| What went wrong | Result |
|---|---|
| The two sides compute the spec from different configs | The engine rejects the daemon's snapshot |
| An input that shapes the weights is missing from the spec | Specs are equal but the weights differ: wrong results, no error |
| The model keeps state the cache does not carry | The engine attaches with incomplete weights |

A spec mismatch stops startup. The other two failures can silently produce
wrong results, so when in doubt, put the input in the spec.

### Rules

1. **Change the model config the same way on both sides.** If you write to
   `model_config`, `hf_config` or `hf_text_config` before the model is built
   (launch settings the model reads at construction, for example), do it in
   `prepare_model_config_for_construction` (`load_model_utils.py`). The engine
   and the daemon both call it before `build_load_spec`. Never change the
   config inline in `load_model_with_memory_saver` or in the daemon alone.

2. **Every input that shapes the weights goes in the spec.** The checkpoint ID,
   the HF config and the fields of `LoadSpec` are all the cache compares. If
   construction or loading reads anything else (a tokenizer, a side file, an
   environment variable, a server arg), record it: add a `LoadSpec` field, or
   write the value into the HF config in rule 1's helper so `hf_config_hash`
   covers it. Normalize local paths with `os.path.realpath`, as
   `path_checkpoint_id` does.

3. **Publish only verified layouts.** If required state cannot be exported,
   installed and validated, keep that configuration on its checkpoint
   loader. The daemon must skip it before allocating weights.

4. **Compute the spec before the model is built.** Construction and
   `process_weights_after_loading` rewrite the HF and quantization configs.
   Both sides call `build_load_spec` after the parallel groups, the GEMM
   backends and the expert placement are set up, and before loading. Keep it
   there.

### Examples

- Qwen4-Exp PLE offload (rule 1): the engine wrote `--ple-offload-*` into
  `hf_text_config` before building the model and the daemon did not, so their
  `hf_config_hash` never matched.
- Engram tokenizer (rule 2): an Engram layer builds its token map from the
  tokenizer, which neither the checkpoint ID nor the HF config names. The
  tokenizer is now written into the HF config as `engram_tokenizer`.
- Host-memory PLE tables (rule 3) stay on the checkpoint path.

### Tests

`test/registered/unit/model_loader/test_weight_cache_protocol.py` covers
configuration differences, collective discovery, failed preflight, and
reconnection to a replaced daemon. Add a case when introducing a new input
that changes the loaded weights.

## Local daemon loading

The local provider lives in [sources/local_daemon.py](sources/local_daemon.py).
It pairs `LocalDaemonSource` with `LocalDaemonPublisher`. Add future providers
under `sources/`, keeping each source and its publisher together. The
transport handles the bytes independently of how the provider discovers a
version.

With `--weight-cache-transport auto` or `vmm_fd`, eligible unquantized CUDA
BF16 Qwen3 loads use `SnapshotLoader` with the local daemon as a source.
VMM is the only implemented snapshot transport. Other model layouts,
unsupported checkpoint formats, and the legacy `torch_ipc` setting use
the normal loader for the requested checkpoint format. The daemon leaves
these weights unloaded. Named-tensor IPC is no longer served.

The rank-local `probe()` checks the socket and advertised version when
the loader reaches this source. A unanimous miss advances to the next
source or, if none remains, to the checkpoint. A local miss alone needs
no checkpoint scan. Conflicting publications, invalid metadata and failed
transfers abort the load.

The daemon records construction, loads once, exports the load diff and the
independent attestation, then drops the model before packing shared GPU
storages. Private buffers are staged on the host and copied into each engine.
The daemon starts listening only after all shards have committed and released
their loading communicators.

The client checks the served spec and receives a manifest without descriptors.
Each rank closes that connection before collective preflight. Only after
preflight succeeds does it reconnect for `fetch_snapshot`, naming the same
publication and rank digest. Shared CUDA allocations are mapped read-only.
The engine retains the mappings before installation, so views and captured
graphs remain valid after the daemon exits. A failed snapshot load stops
startup, including a publication change between lookup and fetch.

For a smoke test, launch the daemon and engine on the same GPUs in two shells.
Use the same model path and parallel configuration in each.

```sh
python -m sglang.srt.weight_cache.daemon --model-path Qwen/Qwen3-0.6B \
    --tp-size 2 --weight-cache-transport vmm_fd
python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --tp-size 2 \
    --weight-cache-mode client --weight-cache-transport vmm_fd
```

Check that every rank logs `Loaded model via IPC using VMM snapshot` with the
same version. The registered TP1 and TP2 tests compare greedy token IDs
against a disk load and repeat the comparison after daemon exit.
