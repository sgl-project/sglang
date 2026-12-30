# Weight Cache & Load-Diff Design (`#50943`)

This package provides SGLang's unified weight snapshot loading interface (`#50943`) for the local weight-cache daemon, persistent snapshot stores, and peer-instance loaders (R-Fork).

A **snapshot** captures the already post-processed state of one rank after raw checkpoint loading and quantization `process_weights_after_loading()`. A snapshot reader constructs the model skeleton on `meta` (`_build_skeleton()`), attaches the owner's storages without re-running weight loading or post-processing, and verifies the result.

## Snapshot sources, publishers and transports

[`WeightSnapshotLoader`](snapshot_loader.py) coordinates source selection, installation,
validation and optional publication across ranks. Each source discovers a
committed snapshot and supplies the transport for that read. The publisher
chooses its own export transport. Adding a source or transport should not
require a new model loader.

```text
WeightSnapshotLoader
├── SnapshotSource
│   ├── LocalDaemonSource
│   ├── PeerSource
│   ├── StorageSource        (future)
│   └── ModelExpressSource   (future)
├── SnapshotPublisher
├── WeightTransport
│   ├── VmmTransport
│   ├── MooncakeTransport
│   └── NixlTransport
└── Checkpoint loader fallback
```

The engine reads from [its local daemon](sources/local_daemon.py) or a
[peer seed](sources/peer.py). The daemon
can publish after a raw checkpoint load with no read sources. For example,
a future owner with a peer and a persistent store could also write back a
validated peer hit to the store.

```python
loader = WeightSnapshotLoader(load_config, sources=[peer, store], publisher=store)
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

1. The caller sets source priority by ordering `sources`. The loader tries one
   source at a time. Each rank calls `discover_publication()` and agrees on
   the source's discovery key, including any group-wide protocol requirements.
   For a snapshot, the leader calls `get_committed_version()` and each rank
   calls `lookup()` for its shard at that version. Ranks compare the selected
   version and report whether they found their shard. Manifests, transport
   objects and device handles stay local.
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

[`WeightTransport.fetch()`](transports/base.py) receives caller-owned
`VmmWeightStorage`. Closing the reader session leaves installed mappings
alive. [`VmmTransport`](transports/vmm.py) imports read-only shared CUDA
allocations by file descriptor and receives private bytes separately.
On the owner, `get_export_transport()` provides the transport that prepares
the weights for later pulls. Drop the model before publishing when the
export transport consumes and repacks its storages.

## Core Load-Diff Pipeline (Part D1)

The owner builds a replay plan from the changes between construction and
checkpoint loading. After post-processing, it also observes the raw model
before export. The reader replays the plan and then validates the installed
model against that observation. Only the validator hashes weight bytes.

```text
Owner (raw load)                                  Reader (snapshot hit)
────────────────                                  ─────────────────────
1. _initialize_model()
2. record_construction(model) -> Baseline
   - structure_digest (modules + registrations)
   - ordered child module keys & hook tables
   - initial plain attributes & module-level ids
3. DefaultModelLoader.load_weights() (incl. postprocess)
4. validator.observe(model, spec)
5. export(model, constructed, spec)               1. _build_skeleton() on meta device
   - walk_model() after post-processing           2. check_install(skeleton, manifest, spec)
   - reject unsupported module edits, hook edits,    - decode & validate manifest format
     global mutations, address keys, pointer         - check storage names/sizes & structure_digest
     tables, scratch/tensor overlaps                 - dry-run reachability, writability & ref guards
   - pack unique storages (preserving aliases,       - leaves skeleton & process state untouched
     offsets, dtypes, shapes, strides)            3. transport.fetch() -> uint8 storages
   - emit msgpack Manifest (FORMAT_VERSION)       4. install(skeleton, manifest, storages, spec)
                                                     - rebuild tensor views & swap_tensors() when possible
                                                     - update parameter/buffer registries
                                                     - allocate zeroed reader-owned process-local tensors
                                                     - replay attribute ops (set / fill / del)
                                                     - verify tensor bindings after replay
                                                  5. validator.validate(model, storages, attestation, spec)
```

### Where to read the code

Start with the four entry points in [`load_diff/`](load_diff/__init__.py).
[`walk.py`](walk.py) contains `ModelWalker` and the common and model-specific
handlers. Each pass creates a fresh walker and one visitor.

- [`ExportVisitor`](load_diff/format.py) gives registered tensors their
  canonical paths first. It revisits shared containers so that replay can
  bind every path to each tensor. It stops at cycles and module-level objects.
- [`ValidationVisitor`](validator.py) fingerprints the live graph in field
  order. It records a reference on every repeat, so two paths to one list
  are distinguishable from two lists containing the same tensor. It never
  consumes the exporter's paths, IDs or change list.

The visitors share traversal code, so a bug in child enumeration could affect
both. Roundtrip tests also check the tensor bindings and alias relationships
directly.

### Snapshot construction and replay

- **Owner.** [`construction.py`](load_diff/construction.py) records the baseline.
  [`exporter.py`](load_diff/exporter.py) builds the storage and tensor tables and
  calls [`diff.py`](load_diff/diff.py) to encode Python state changes.
- **Reader.** [`installer.py`](load_diff/installer.py) runs the
  [compatibility checks](load_diff/checks.py) before fetch, then rebuilds tensor
  views and registries after fetch. [`replay.py`](load_diff/replay.py) binds the
  remaining paths, applies the operations and checks that later operations
  have preserved each tensor binding.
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
   - `_writable()` and `validate_manifest()` forbid modifying PyTorch bookkeeping (`_parameters`, `_buffers`, `_modules`, hook tables, reserved `MODULE_FIELDS` names), boundaries, or process-global objects. Preflight and replay each build a fresh `ModuleLevel` index on the first lookup that needs it. Direct parameter and buffer registrations skip that lookup. The owner still records globals before loading weights.
   - `_valid_ref_path()` and `_protected_ids()` prevent `["ref", path]` operations from aliasing a protected bookkeeping dict or global object under a new attribute.
   - `_address_keys()`, `_local_address_keys()`, and `_address_tensors()` reject raw pointer addresses stored as dict keys (including inside tuple keys) or 64-bit integer pointer tables.
5. **Final-state validation.**
   `load_diff.install()` checks that rebuilt tensors use the supplied storage
   and that each replayed path still points to its intended tensor. Callers
   must run [the validator](validator.py) after `eval()` and before inference
   or write-back. Validation compares the live model with the raw observation,
   including fields that the exporter may have missed.

## Final-state validation (Part E1, draft)

Only unquantized `Qwen3ForCausalLM` targets are eligible for snapshots.
Legacy ModelOpt requests and other model classes load raw. Before enabling
another model, exercise its checkpoint loader and post-processing, then
check export, installation on meta, and validation against the raw model.
An object can be readable by the validator but impossible to replay.

The owner calls `observe` after post-processing and before export. It
checks each exported allocation against the ranges covered by the
observation. Addresses stay local to the owner. The reader checks the format before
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
  start zeroed and must not overlap fetched storage. Every fetched allocation
  must match a distinct live non-scratch range, since a write-back can
  republish the entire set. The model may own additional allocations.

The Python fingerprint assumes trusted, identical code in both processes.
It preserves instance field order because a forward pass can iterate
`vars(self)`. Supported helpers include enums, ranges, named tuples,
`msgspec.Struct` records, partial functions, dictionary-backed dataclasses
and the explicit helper types in `walk.py`. Function references include
their identity in that build, defaults and captured state. Validation never
calls a model function to discover its value.

As in the load specification, HF config fields and nested plain dictionaries
are compared in sorted key order. Checkpoint paths and the top-level serving
limit (`context_len`) stay local to the reader. Derived fields on model layers
still participate in validation, including the order of ordinary mappings.

The validation visitor compares immutable values by content and collects
distinct tensors in graph order. A later tensor can contain an earlier view,
so the layout pass resolves storage ranges after the walk. The visitor batches
MessagePack records without changing their byte order and tracks references
before reusing the encoding of empty hook dictionaries.

### Adding handlers

Keep handlers in [`walk.py`](walk.py). Both visitors use `COMMON_HANDLERS`.
Validation also uses `_STATE_HANDLERS` and a lazy factory selected from
`_MODEL_HANDLERS` by `LoadSpec.model_class`. Map an exact helper class to
`ModelWalker.fields` if `vars(obj)` fully describes it. For runtime objects,
write a handler that emits their logical state and calls `walk.visit` for
children. A validation handler alone cannot make a value replayable.
Export only follows paths it can reconstruct and keeps callable objects
opaque. Unknown validation types raise `ValidationError` with the field path.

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

Load-diff format 2 stores only size and device placement per storage. The
attestation covers the bytes once per side. Snapshot revision 6 gives older
entries a different lookup key. The fifth field of each `Local` entry is
the index of the scratch allocation it shares, or `None` for the root.

The model walk rejects NamedTuples with an instance `__dict__`, even when
loading retains the original tuple. Otherwise changes to attributes outside
the tuple items would be lost. Readers also reject such classes before rebuilding them.

- **Rebuildable NamedTuples (`["ntuple", mod, qual, items]`)**: Some models (e.g. DeepSeek-V4.1 `HcSubLayer`) rebuild lightweight `NamedTuple` holders after weight loading. Reconstruction is restricted strictly to `REBUILDABLE_CLASSES` already loaded in `sys.modules` via `tuple.__new__` (never running custom constructors, rejecting instances with `__dict__`). `check_install()` validates allowlist membership, exact `_fields` arity, and any nested `["ref", ...]` / `["module", ...]` targets before bytes move; during `install()`, allowlist membership, `_fields` arity, and nested `["ref", ...]` paths are re-checked before decoding each operation (nested `["module", ...]` targets resolve during decoding). Shared rebuilt `NamedTuple` instances preserve identity via `["ref", ...]`.
- **Process-local `same_as` sharing**: `Local.same_as` preserves distinct tensor objects (e.g. `workspace` and `workspace.detach()`) backed by a single reader-owned scratch storage, enforcing canonical root references and matching `(dtype, shape, where)` in `validate_manifest()` and verifying storage sharing in the validator's layout digest.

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

3. **The IPC daemon shares device tensors only.** If the model keeps load-time
   state outside its parameters and buffers (host or pinned memory, a file on
   disk), the daemon must refuse that configuration at startup with an error
   that names the flag to change. See `_builds_host_ple_table` in `daemon.py`.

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
- Host-memory PLE table (rule 3): with `--ple-offload-embedding` (the default
  for BF16 Qwen4-Exp on CUDA), the PLE table lives in host memory. The daemon
  refuses; launch it with `--no-ple-offload-embedding`.

### Tests

CPU unit tests live in
`test/registered/unit/model_loader/test_weight_cache_protocol.py`.
`TestTheEngineAndTheDaemonComputeOneSpec` starts a daemon and an engine from
the same server args and fetches over a real socket; it fails when the two
specs differ. Add a case there when you add a config step under rule 1, and a
case that changes the new input under rule 2 and expects a different spec.

## Qwen3 peer loading

Use `--load-format remote_instance` to read from a seed through
[`PeerSource`](sources/peer.py). The seed and reader share
[`WeightSnapshotLoader`](snapshot_loader.py). Select the same transport on
both instances with `--remote-instance-weight-loader-backend`. Choose
`transfer_engine` for [Mooncake](transports/mooncake.py) or `nixl` for
[NIXL with UCX](transports/nixl.py). Install the selected library on both
hosts and use a trusted network.
The seed runs on one node and loads the checkpoint with `auto`. Both sides
require dense unquantized CUDA BF16 `Qwen3ForCausalLM`, matching TP sizes
and compatible load specs. For a local checkpoint, the reader also needs
the same canonical directory and weight file names and sizes for the
fingerprint. A shared model ID with a pinned revision avoids that dependency.

For a two-GPU smoke test, start the seed, wait for HTTP readiness, then
start the reader in another shell. For NIXL, substitute `nixl` for
`transfer_engine` in both commands. For Mooncake, set `MC_FORCE_TCP=1` and
`MOONCAKE_PROTOCOL=tcp` on both sides for a TCP-only test.

```sh
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
    --model-path Qwen/Qwen3-0.6B --dtype bfloat16 --port 30000 \
    --remote-instance-weight-loader-backend transfer_engine \
    --remote-instance-weight-loader-start-seed

CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server \
    --model-path Qwen/Qwen3-0.6B --dtype bfloat16 --port 30001 \
    --load-format remote_instance --remote-instance-weight-loader-backend transfer_engine \
    --remote-instance-weight-loader-seed-instance-ip 127.0.0.1 \
    --remote-instance-weight-loader-seed-instance-service-port 30000
```

The seed registers parameter storage and takes private copies of mutable
buffers before warmup. Its schedulers pass manifests and the leader's commit
through the startup pipes. The HTTP process builds a read-only registry only
when all TP shards share the committed version. The metadata endpoint
`/remote_instance_snapshot` uses the same admin authentication policy as
R-Fork. Configure matching keys on both servers. With a key, remote hosts
require HTTPS and a trusted seed certificate.

The reader checks the advertised transport and version before lookup.
After skeleton preflight it rechecks the version and copies full storages
through the configured transport. Each reader owns
its weights and can continue after the seed exits. Check for the same version
in `Published peer snapshot` and `Loaded model from peer snapshot` on all
ranks. A snapshot mismatch or transfer failure stops startup. Both
instances reject live weight updates.

Only a 404 on initial discovery allows a TransferEngine reader to use the
older named-parameter protocol served by
`--remote-instance-weight-loader-start-seed-via-transfer-engine`. NIXL
requires a snapshot. NCCL and ModelExpress keep their original paths.
A programmatic `PeerSource(load_config)` permits the next source on a
clean miss.

## Local daemon loading

For `IPC_CACHE`, the engine creates
`WeightSnapshotLoader(load_config, sources=(LocalDaemonSource(load_config),))`.
The engine tries only its local daemon. A future owner can supply a list of
peer, storage or ModelExpress sources in its preferred order. The loader
selects the first publication available to all ranks. The publisher can
write back a validated hit from another source.

Each rank has its own local daemon. When the loader reaches this source,
`discover_publication()` checks the local socket and protocol. The first
version vote also compares presence, format, backend and publication across
ranks. In client mode, unanimous absence allows the next source, or the
original checkpoint loader if the list is exhausted. An absent daemon alone
requires no checkpoint fingerprint. Required-daemon absence, partial hits,
configuration mismatches and failures after selection stop the load.

[`create_daemon_publisher()`](sources/local_daemon.py) selects a
`LocalDaemonPublisher` for eligible VMM snapshots. For other configurations,
`LegacyIpcPublisher` owns the existing named-tensor transport and
[`LegacyIpcReader`](legacy_ipc.py) binds those tensors to the model. These publications
lack a load-diff and attestation and cannot be written back as snapshots.

### Local VMM snapshots

With `--weight-cache-transport vmm_fd`, the daemon uses the snapshot path for
unquantized CUDA BF16 `Qwen3ForCausalLM` with tensor parallelism and an eligible
checkpoint format. The daemon default (`auto`) still selects `torch_ipc`.
Torch IPC, HIP VMM and other supported layouts retain named-tensor IPC.
Protocol v2 distinguishes the two formats independently of the transport.
An older client cannot consume a snapshot publication. Use a matching
client and daemon to exercise the snapshot path.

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
same version. The registered dense Qwen3 VMM tests compare greedy completions
with torch IPC and repeat them after daemon exit. TP2 also checks a disk load.
