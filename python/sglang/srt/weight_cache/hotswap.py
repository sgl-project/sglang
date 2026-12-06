# SPDX-License-Identifier: Apache-2.0
"""Runtime weight hot-swap core for the Weight Cache Daemon (RL Phase 1).

Provides:
- ``compute_manifest_layout_digest`` and ``diff_manifest_hotswap``: structural
  layout verification independent of tensor byte digests, plus detection of
  plain Python attribute changes (e.g. static FP8 KV ``k_scale``/``v_scale``)
  that require CUDA Graph recapture.
- ``apply_manifest_plain_ops`` and ``check_hotswap_derived_caches`` /
  ``refresh_hotswap_derived_caches``: graph-replay safety gates.
- ``StreamingWeightReceiver``: single-pass streaming weight iterator with
  explicit ``BUCKET_ACK`` synchronization and ``END_OF_STREAM`` completeness
  checking for ``DefaultModelLoader.load_weights_and_postprocess``.
- ``IngestWorker``: single ordered background worker thread so daemon reload /
  ingest / collective votes never block the ``selectors`` I/O + lease loop.
- ``run_three_phase_hotswap``: 3-phase ``world_group`` transaction driver
  (Vote 1 preflight -> local VMM remap -> Vote 2 before any cross-rank
  collective -> derived refresh / optional recapture / verify -> Vote 3 commit
  and old lease release).
"""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import hashlib
import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import msgspec
import torch
from torch import nn

from .load_diff_format import (
    DecodeContext,
    Manifest,
    decode_manifest,
    decode_path,
    decode_value,
    resolve_path,
    walk_model,
)
from .schema import SnapshotManifest

logger = logging.getLogger(__name__)


class HotswapIncompatibleError(RuntimeError):
    """Raised when a target snapshot cannot be hot-swapped in place onto the
    running model's pinned VMM layout."""


class StreamingIngestError(RuntimeError):
    """Raised when a streaming weight ingest terminates incomplete or invalid."""


@dataclasses.dataclass(frozen=True)
class HotswapDiff:
    """Comparison between the currently installed manifest and a candidate."""

    layout_digest: str
    ops_changed: bool
    need_graph_recapture: bool
    expert_map_changed: bool
    changed_storage_names: Tuple[str, ...]


def compute_manifest_layout_digest(manifest: SnapshotManifest) -> str:
    """Canonical SHA-256 of ``manifest``'s full structural & view layout.

    Covers model construction structure, storage sizes & sharing classes,
    tensor view geometry (``sid``, ``offset``, ``dtype``, ``shape``, ``stride``,
    ``cls``, ``requires_grad``, ``home``), module registrations, tensor places,
    boundaries, removed/new modules, and process-local tensors.

    Deliberately excludes:
    - Tensor byte digests (``StorageEntry.digest`` and ``StorageMeta.digest``)
    - Snapshot version identifier
    - Plain Python attribute ops (``Manifest.ops``) and ``expert_map`` values,
      which are compared separately in ``diff_manifest_hotswap``.
    """
    m = decode_manifest(manifest.load_diff)
    storages_struct = []
    for sid, entry in enumerate(m.storages):
        meta = manifest.storages.get(str(sid))
        sharing = meta.sharing if meta is not None else "empty"
        meta_nbytes = meta.nbytes if meta is not None else 0
        storages_struct.append([sid, entry.nbytes, entry.where, sharing, meta_nbytes])

    canonical = {
        "format_version": m.version,
        "structure": [
            m.structure.digest.hex(),
            m.structure.modules,
            m.structure.registrations,
        ],
        "storages": storages_struct,
        "tensors": [
            [
                t.sid,
                t.offset,
                t.dtype,
                list(t.shape),
                list(t.stride),
                t.cls,
                bool(t.requires_grad),
                t.home,
            ]
            for t in m.tensors
        ],
        "registered": [
            [
                r.module,
                [[e.name, e.kind, e.tid, bool(e.persistent)] for e in r.entries],
            ]
            for r in m.registered
        ],
        "places": [[p.path, p.tid] for p in m.places],
        "boundaries": m.boundaries,
        "removed_modules": m.removed_modules,
        "local": [
            [loc.dtype, list(loc.shape), loc.where, loc.places, loc.same_as]
            for loc in m.local
        ],
        "new_modules": [
            [nm.names, nm.module, nm.qualname, bool(nm.training)]
            for nm in m.new_modules
        ],
        "built": m.built,
    }
    blob = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _ops_contain_tensor_or_module_ref(ops: Sequence[list]) -> bool:
    """True if any op value encodes a tensor/module/built reference rather than plain data."""
    _STRUCTURAL_TAGS = {"tensor", "module", "ref", "built"}

    def _scan(node: Any) -> bool:
        if isinstance(node, list) and node:
            tag = node[0]
            if isinstance(tag, str) and tag in _STRUCTURAL_TAGS:
                return True
            return any(_scan(child) for child in node[1:])
        return False

    for op in ops:
        if len(op) >= 3 and _scan(op[2]):
            return True
    return False


def diff_manifest_hotswap(
    old_manifest: SnapshotManifest,
    new_manifest: SnapshotManifest,
) -> HotswapDiff:
    """Validate that ``new_manifest`` can replace ``old_manifest`` at the same VA.

    Raises ``HotswapIncompatibleError`` if the structural/view layout changed
    or if plain ops changed in a structural way.
    """
    old_digest = compute_manifest_layout_digest(old_manifest)
    new_digest = compute_manifest_layout_digest(new_manifest)
    if old_digest != new_digest:
        raise HotswapIncompatibleError(
            f"hot-swap layout_digest mismatch: installed={old_digest[:12]}, "
            f"incoming={new_digest[:12]}"
        )

    old_m = decode_manifest(old_manifest.load_diff)
    new_m = decode_manifest(new_manifest.load_diff)

    old_ops_bytes = msgspec.msgpack.encode(old_m.ops)
    new_ops_bytes = msgspec.msgpack.encode(new_m.ops)
    ops_changed = old_ops_bytes != new_ops_bytes
    if ops_changed and _ops_contain_tensor_or_module_ref(new_m.ops):
        raise HotswapIncompatibleError(
            "hot-swap refused: plain ops changed with structural tensor/module references"
        )

    old_emap = old_m.expert_map.digest if old_m.expert_map is not None else None
    new_emap = new_m.expert_map.digest if new_m.expert_map is not None else None
    expert_map_changed = old_emap != new_emap

    changed_storages = tuple(
        sorted(
            name
            for name, meta in new_manifest.storages.items()
            if (
                name not in old_manifest.storages
                or old_manifest.storages[name].digest is None
                or meta.digest is None
                or old_manifest.storages[name].digest != meta.digest
            )
        )
    )

    # Plain Python scalar attributes (e.g. static FP8 KV k_scale/v_scale) can be
    # baked into CUDA Graph kernel arguments during capture: any change requires
    # graph recapture.
    need_graph_recapture = bool(ops_changed)
    return HotswapDiff(
        layout_digest=new_digest,
        ops_changed=ops_changed,
        need_graph_recapture=need_graph_recapture,
        expert_map_changed=expert_map_changed,
        changed_storage_names=changed_storages,
    )


_MISSING_BASELINE = object()


def _set_path_value(modules: Dict[str, nn.Module], path: tuple, value: Any) -> None:
    if len(path) < 2:
        raise HotswapIncompatibleError(f"cannot set value at root path {path!r}")
    parent = resolve_path(modules, path[:-1])
    step = path[-1]
    step_kind, key = step
    if value is _MISSING_BASELINE:
        if step_kind == "a":
            if hasattr(parent, key):
                delattr(parent, key)
        elif step_kind == "k":
            parent.pop(key, None)
        else:
            raise HotswapIncompatibleError(f"cannot delete at step {step!r}")
        return
    if step_kind == "a":
        setattr(parent, key, value)
    elif step_kind in ("k", "i"):
        parent[key] = value
    else:
        raise HotswapIncompatibleError(f"cannot set at step {step!r}")


def capture_baseline_plain_values(
    skeleton: nn.Module, manifest: SnapshotManifest
) -> Dict[tuple, Any]:
    """Snapshot the construction-default plain values of paths touched by
    ``manifest.ops`` BEFORE ``load_diff.install`` overwrites them, so a future
    hot-swap version that reverts a plain attribute back to its construction
    default can restore it accurately."""
    if not manifest.load_diff:
        return {}
    m: Manifest = decode_manifest(manifest.load_diff)
    if not m.ops:
        return {}
    modules: Dict[str, nn.Module] = {}
    for name, mod in skeleton.named_modules(remove_duplicate=False):
        modules.setdefault(name, mod)
    baseline: Dict[tuple, Any] = {}
    for op in m.ops:
        path = decode_path(op[1])
        if path in baseline:
            continue
        try:
            val = resolve_path(modules, path)
            baseline[path] = copy.deepcopy(val)
        except (KeyError, IndexError, AttributeError, TypeError):
            baseline[path] = _MISSING_BASELINE
    return baseline


def _apply_single_op(
    modules: Dict[str, nn.Module],
    op: list,
    ctx: DecodeContext,
) -> None:
    kind = op[0]
    path = decode_path(op[1])
    if len(path) < 2:
        raise HotswapIncompatibleError(f"cannot apply op {kind!r} to root path {path!r}")
    if kind == "del":
        _set_path_value(modules, path, _MISSING_BASELINE)
        return

    # Note exact load_diff_format.decode_value(encoded, path, ctx) order.
    value = decode_value(op[2], path, ctx)
    if kind == "set":
        _set_path_value(modules, path, value)
    elif kind == "fill":
        target = resolve_path(modules, path)
        if isinstance(target, dict) and isinstance(value, dict):
            target.clear()
            target.update(value)
        elif isinstance(target, list) and isinstance(value, list):
            target[:] = value
        elif isinstance(target, set) and isinstance(value, set):
            target.clear()
            target.update(value)
        else:
            raise HotswapIncompatibleError(
                f"cannot fill {type(target).__name__} with {type(value).__name__}"
            )
    else:
        raise HotswapIncompatibleError(f"unknown load_diff op {kind!r}")


def apply_manifest_plain_ops(
    model: nn.Module,
    new_manifest: SnapshotManifest,
    *,
    device: torch.device,
    old_manifest: Optional[SnapshotManifest] = None,
    baseline_values: Optional[Dict[tuple, Any]] = None,
) -> None:
    """Apply ``new_manifest``'s plain Python attribute ops onto ``model`` in place.

    Also restores any path that ``old_manifest.ops`` modified but ``new_manifest.ops``
    omits (meaning the attribute reverted to its construction default), using
    ``baseline_values`` captured on the skeleton before initial install.
    """
    new_m: Manifest = decode_manifest(new_manifest.load_diff)
    if _ops_contain_tensor_or_module_ref(new_m.ops):
        raise HotswapIncompatibleError(
            "apply_manifest_plain_ops refuses structural tensor/module ops"
        )
    modules: Dict[str, nn.Module] = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        modules.setdefault(name, mod)

    # First revert every path modified by old_manifest.ops back to its
    # construction baseline so that (a) attributes reverted to construction
    # defaults are restored, and (b) ["keep"] references inside new_manifest.ops
    # resolve to true construction-time values rather than stale v0 values.
    if old_manifest is not None and old_manifest.load_diff:
        old_m: Manifest = decode_manifest(old_manifest.load_diff)
        reverted: Set[tuple] = set()
        for op in reversed(old_m.ops):
            path = decode_path(op[1])
            if path in reverted:
                continue
            reverted.add(path)
            if baseline_values is None or path not in baseline_values:
                raise HotswapIncompatibleError(
                    f"hot-swap needs construction baseline for plain attribute {path!r}, "
                    "but no baseline value was recorded"
                )
            restored = baseline_values[path]
            if restored is not _MISSING_BASELINE:
                restored = copy.deepcopy(restored)
            _set_path_value(modules, path, restored)

    if not new_m.ops:
        return
    # Capture baseline for any path newly introduced in v_{t+1} before overwriting
    if baseline_values is not None:
        for op in new_m.ops:
            path = decode_path(op[1])
            if path not in baseline_values:
                try:
                    baseline_values[path] = copy.deepcopy(resolve_path(modules, path))
                except (KeyError, IndexError, AttributeError, TypeError):
                    baseline_values[path] = _MISSING_BASELINE
    ctx = DecodeContext(modules=modules, tensors=[], device=device, built=[])
    for op in new_m.ops:
        _apply_single_op(modules, op, ctx)


def preflight_hotswap_expert_map(
    manifest: SnapshotManifest,
    *,
    include_expert_map: bool = True,
) -> Optional[torch.Tensor]:
    """Validate ``manifest``'s expert map before Vote 1 (zero side effects).

    Returns ``None`` when no expert-map update is required (either no expert map
    or identical to the running process's layout), or the CPU ``int64`` tensor
    to pass to ``adopt_expert_map()`` during local apply.
    """
    if not include_expert_map or not manifest.load_diff:
        return None
    m = decode_manifest(manifest.load_diff)
    if m.expert_map is None:
        return None
    from .expert_map import check_expert_map

    return check_expert_map(m.expert_map)


def check_hotswap_derived_caches(
    model: nn.Module, *, runner: Optional[Any] = None
) -> Optional[str]:
    """Return an error string if ``model`` or ``runner`` holds derived weight
    caches / rebound weight clones that cannot yet be safely refreshed in place
    by Phase 1 VMM hot-swap, or ``None``."""
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    base_err = _unsupported_derived_weight_cache_error(model)
    if base_err is not None:
        return base_err

    # EAGLE hot-token cloned lm_head is cloned outside snapshot storages in
    # eagle_worker_v2 after load_diff.install(); reject in Phase 1 Vote 1.
    if getattr(runner, "is_draft_worker", False) and (
        getattr(model, "hot_token_id", None) is not None
    ):
        return (
            "EAGLE draft model with hot_token_id cloned lm_head is not yet "
            "supported for in-place VMM hot-swap"
        )

    # Check modules for derived caches / rebound projections without an explicit
    # in-place refresh hook (e.g. DCP replicated Q proj or FlashInfer CuTe-DSL
    # precomputed FP4/FP8 MoE alpha scales).
    for name, module in model.named_modules():
        if callable(getattr(module, "refresh_weights_after_hotswap", None)):
            continue
        cls_name = f"{type(module).__module__}.{type(module).__qualname__}"
        if "cutedsl" in cls_name.lower() or getattr(
            module, "use_flashinfer_cutedsl_moe", False
        ):
            return (
                f"module {name!r} ({cls_name}) uses CuTe-DSL derived weight scales "
                "without an in-place hot-swap refresh hook"
            )
        if getattr(module, "dcp_replicated_q_proj", False) or (
            getattr(runner, "dcp_size", 1) > 1
            and callable(getattr(module, "dcp_replicate_q_proj", None))
        ):
            return (
                f"module {name!r} uses DCP replicated Q projection rebinding, "
                "which is not yet supported for in-place VMM hot-swap"
            )
    return None


def refresh_hotswap_derived_caches(model: nn.Module) -> None:
    """Refresh modules that explicitly implement ``refresh_weights_after_hotswap``
    AFTER Vote 2 (safe for cross-rank collectives)."""
    for _, module in model.named_modules():
        refresh_fn = getattr(module, "refresh_weights_after_hotswap", None)
        if callable(refresh_fn):
            refresh_fn()


def validate_post_hotswap(
    model: nn.Module,
    storages: Dict[str, torch.Tensor],
    manifest: SnapshotManifest,
    *,
    constructed: Optional[Any] = None,
    expert_map_tensor: Optional[torch.Tensor] = None,
    include_expert_map: bool = True,
) -> None:
    """Rank-local post-remap validation (runs BEFORE Vote 2 so a single rank's
    digest/attestation failure never stalls peers in a post-Vote-2 collective).

    When ``constructed`` and ``manifest.attestation`` are present (every real
    production snapshot load), calls ``validator.validate()`` directly so every
    tensor reachable from the live ``model`` is checked against the new
    version's attestation and storage digests.
    """
    from . import validator
    from .load_diff_format import storage_digests

    if constructed is not None and manifest.attestation:
        validator.validate(
            model=model,
            storages=storages,
            attestation=manifest.attestation,
            constructed=constructed,
            include_expert_map=include_expert_map,
        )
    else:
        if manifest.load_diff:
            m = decode_manifest(manifest.load_diff)
            boundaries = {decode_path(p) for p in m.boundaries}
            walk = walk_model(model, boundaries=boundaries)
            if walk.problems:
                raise HotswapIncompatibleError(
                    f"post-hotswap model walk failed: {walk.problems[:5]}"
                )
        digested: List[Tuple[str, torch.Tensor, str]] = []
        for name, meta in manifest.storages.items():
            if meta.digest is None:
                continue
            tensor = storages.get(name)
            if tensor is None:
                raise HotswapIncompatibleError(
                    f"post-hotswap validation missing storage {name!r}"
                )
            digested.append((name, tensor, meta.digest))
        if digested:
            algorithms = {want.partition(":")[0] for _, _, want in digested}
            if algorithms != {"blake3"}:
                raise HotswapIncompatibleError(
                    f"unsupported digest algorithm(s): {sorted(algorithms)}"
                )
            found = storage_digests([t for _, t, _ in digested])
            wrong = [
                name
                for (name, _, want), got in zip(digested, found)
                if want != f"blake3:{got.hex()}"
            ]
            if wrong:
                raise HotswapIncompatibleError(
                    f"post-hotswap storage digest mismatch on {wrong[:5]}"
                )

    # Only adopt when check_expert_map() returned a new Tensor (None = unchanged).
    if include_expert_map and expert_map_tensor is not None:
        from .expert_map import adopt_expert_map

        adopt_expert_map(expert_map_tensor)


# ---------------------------------------------------------------------------
# Streaming weight receiver (single-pass iterator for load_weights_and_postprocess)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StreamBucket:
    """One producer-sent batch of weights in a streaming RL weight push."""

    bucket_id: int
    weights: Sequence[Tuple[str, torch.Tensor]]
    is_end: bool = False
    expected_keys: Optional[Sequence[str]] = None


class StreamingWeightReceiver:
    """Single-pass weight iterator for ``DefaultModelLoader.load_weights_and_postprocess``.

    Protocol invariants:
    - Never splits ingestion across multiple ``load_weights()`` calls (preserving
      cross-bucket weight fusion such as Qwen3 QKV / DeepSeek MLA and avoiding
      double ``post_load_weights()`` calls).
    - Producer buffer fence:
      - When ``clone_to_daemon=True`` (default): every tensor is cloned into
        daemon-owned memory and stream-synced BEFORE ``ack_fn(bucket_id)``, so
        the producer may reuse its staging buffer immediately upon ACK.
      - When ``clone_to_daemon=False``: every tensor in the bucket is yielded
        to the consumer FIRST, then stream-synced, and ``ack_fn(bucket_id)``
        fires ONLY AFTER the consumer finishes the bucket.
    - Publication is accepted ONLY if an explicit ``END_OF_STREAM`` marker
      arrives with ``expected_keys`` (mandatory when ``require_expected_keys=True``)
      and every expected key was received exactly once.
    """

    def __init__(
        self,
        source: Iterable[StreamBucket],
        *,
        ack_fn: Optional[Callable[[int], None]] = None,
        clone_to_daemon: bool = True,
        sync_fn: Optional[Callable[[], None]] = None,
        require_unique_keys: bool = True,
        require_expected_keys: bool = True,
    ) -> None:
        self._source = source
        self._ack_fn = ack_fn
        self._clone_to_daemon = clone_to_daemon
        self._sync_fn = sync_fn
        self._require_unique_keys = require_unique_keys
        self._require_expected_keys = require_expected_keys
        self.received_keys: List[str] = []
        self.completed: bool = False
        self.buckets_acked: List[int] = []

    def _sync_bucket(self, pairs: Sequence[Tuple[str, torch.Tensor]]) -> None:
        if self._sync_fn is not None:
            self._sync_fn()
        elif pairs and pairs[0][1].device.type == "cuda":
            torch.cuda.synchronize(pairs[0][1].device)

    def __iter__(self) -> Iterator[Tuple[str, torch.Tensor]]:
        seen: Set[str] = set()
        saw_end = False
        expected_keys: Optional[Set[str]] = None

        for bucket in self._source:
            if bucket.is_end:
                saw_end = True
                if bucket.expected_keys is not None:
                    expected_keys = set(bucket.expected_keys)
                if self._ack_fn is not None:
                    self._ack_fn(bucket.bucket_id)
                self.buckets_acked.append(bucket.bucket_id)
                break

            pairs: List[Tuple[str, torch.Tensor]] = []
            for name, tensor in bucket.weights:
                if self._require_unique_keys and name in seen:
                    raise StreamingIngestError(
                        f"duplicate weight key {name!r} in streaming ingest"
                    )
                seen.add(name)
                self.received_keys.append(name)
                if self._clone_to_daemon:
                    pairs.append((name, tensor.detach().clone()))
                else:
                    pairs.append((name, tensor))

            if self._clone_to_daemon:
                # Daemon owns cloned tensors: sync + ACK before yielding.
                self._sync_bucket(pairs)
                if self._ack_fn is not None:
                    self._ack_fn(bucket.bucket_id)
                self.buckets_acked.append(bucket.bucket_id)
                for pair in pairs:
                    yield pair
            else:
                # Zero-clone streaming: consumer must finish consuming this
                # bucket before producer may overwrite its staging buffer.
                for pair in pairs:
                    yield pair
                self._sync_bucket(pairs)
                if self._ack_fn is not None:
                    self._ack_fn(bucket.bucket_id)
                self.buckets_acked.append(bucket.bucket_id)

        if not saw_end:
            raise StreamingIngestError(
                "streaming weight ingest ended without explicit END_OF_STREAM marker"
            )
        if self._require_expected_keys and expected_keys is None:
            raise StreamingIngestError(
                "END_OF_STREAM marker omitted required expected_keys list"
            )
        if expected_keys is not None and seen != expected_keys:
            missing = sorted(expected_keys - seen)[:5]
            extra = sorted(seen - expected_keys)[:5]
            raise StreamingIngestError(
                f"streaming weight ingest key mismatch: missing={missing}, extra={extra}"
            )
        self.completed = True


# ---------------------------------------------------------------------------
# Single ordered daemon ingest worker
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _IngestJob:
    op_id: str
    parent_version: Optional[str]
    fn: Callable[[], Any]
    future: concurrent.futures.Future
    on_error_ballot: Optional[Callable[[BaseException], None]] = None


class IngestWorker:
    """Single ordered background worker for heavy daemon reload/ingest tasks.

    Keeps the daemon's ``selectors`` I/O loop free to answer ``lookup``,
    ``fetch``, ``fetch_delta``, ``evict``, ``status``, and lease EOF events
    while a new weight version is being loaded, VMM-packed, or voted on.
    """

    def __init__(self, *, name: str = "WeightCacheIngestWorker") -> None:
        self._queue: queue.Queue[Optional[_IngestJob]] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._in_flight_op_id: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    @property
    def in_flight_op_id(self) -> Optional[str]:
        with self._lock:
            return self._in_flight_op_id

    def submit(
        self,
        *,
        op_id: str,
        parent_version: Optional[str],
        fn: Callable[[], Any],
        on_error_ballot: Optional[Callable[[BaseException], None]] = None,
    ) -> concurrent.futures.Future:
        with self._lock:
            if self._closed:
                raise RuntimeError("IngestWorker is shut down")
            fut: concurrent.futures.Future = concurrent.futures.Future()
            self._queue.put(
                _IngestJob(
                    op_id=op_id,
                    parent_version=parent_version,
                    fn=fn,
                    future=fut,
                    on_error_ballot=on_error_ballot,
                )
            )
            return fut

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            with self._lock:
                self._in_flight_op_id = job.op_id
            try:
                result = job.fn()
            except BaseException as exc:
                if job.on_error_ballot is not None:
                    try:
                        job.on_error_ballot(exc)
                    except BaseException:
                        logger.exception(
                            "[IngestWorker] error ballot failed for op_id=%s",
                            job.op_id,
                        )
                if not job.future.done():
                    job.future.set_exception(exc)
            else:
                if not job.future.done():
                    job.future.set_result(result)
            finally:
                with self._lock:
                    self._in_flight_op_id = None
                self._queue.task_done()

    def close(self, *, timeout: float = 10.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout)


# ---------------------------------------------------------------------------
# Engine-side 3-phase world_group hot-swap transaction
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class HotswapTransactionResult:
    success: bool
    message: str
    op_id: str
    recaptured_graphs: bool = False
    weights_corrupted: bool = False
    elapsed_s: float = 0.0


def run_three_phase_hotswap(
    *,
    op_id: str,
    target_versions: Dict[str, str],
    need_graph_recapture: bool,
    preflight_error: Optional[str],
    vote_fn: Callable[[str, Any, Optional[str]], Tuple[bool, List[Any], str]],
    apply_local_fn: Callable[[], None],
    post_remap_sync_fn: Callable[[bool], None],
    commit_local_fn: Callable[[], None],
    abort_local_fn: Callable[[], None],
) -> HotswapTransactionResult:
    """Execute the 3-phase world-group hot-swap protocol.

    ``vote_fn(phase, proposal, local_error)`` gathers every rank's
    ``(proposal, local_error)`` across ``world_group.cpu_group`` and returns
    ``(all_ok, proposals, error_summary)``.

    Phase order (deadlock-free on single-rank failure):
    1. **Vote 1 (preflight, zero side effects)**: verify every rank is idle,
       staged FDs + layout_digest passed locally, and all ranks agree on
       ``(op_id, target_versions)``. Computes ``any_recapture = OR(need_graph_recapture)``.
       On failure -> ``abort_local_fn()`` and return cleanly with old weights intact.
    2. **Local remap (no cross-rank collectives!)**: ``apply_local_fn()`` runs
       ``cuMemUnmap`` / ``cuMemMap`` + in-place private/host ``.copy_()`` +
       local KV/Mamba/draft cache flush.
    3. **Vote 2 (post-local-remap gate, BEFORE any cross-rank collective)**:
       confirms EVERY rank remapped cleanly before ANY rank enters DCP refresh
       or CUDA Graph recapture warmup barriers. If any rank failed here, no
       rank enters a collective; scheduling is locked (``weights_corrupted=True``).
    4. **Post-remap collective & verification**: ``post_remap_sync_fn(any_recapture)``
       applies plain scalar ops, refreshes cross-rank derived caches, recaptures
       CUDA Graphs if ``any_recapture``, and validates post-swap digests.
    5. **Vote 3 (final commit)**: confirms post-remap sync/verify succeeded on
       all ranks; on consensus calls ``commit_local_fn()`` to close old leases.
    """
    tic = time.perf_counter()

    # -- Vote 1: pre-swap consensus (zero side effects) -----------------------
    v1_proposal = (op_id, tuple(sorted(target_versions.items())), bool(need_graph_recapture))
    v1_ok, v1_proposals, v1_err = vote_fn("hotswap_v1", v1_proposal, preflight_error)
    if v1_ok:
        # Check all ranks agreed on exact (op_id, target_versions); recapture is OR'd.
        keys = {(p[0], p[1]) for p in v1_proposals}
        if len(keys) != 1:
            v1_ok = False
            v1_err = f"ranks disagreed on hot-swap target versions: {sorted(keys)}"
    if not v1_ok:
        try:
            abort_local_fn()
        except BaseException:
            logger.exception("[hotswap] abort_local_fn failed after Vote 1 rejection")
        return HotswapTransactionResult(
            success=False,
            message=v1_err or "Vote 1 rejected",
            op_id=op_id,
            recaptured_graphs=False,
            weights_corrupted=False,
            elapsed_s=time.perf_counter() - tic,
        )

    any_recapture = any(bool(p[2]) for p in v1_proposals)

    # -- Local remap (strictly rank-local; NO cross-rank collective) ----------
    remap_error: Optional[str] = None
    try:
        apply_local_fn()
    except BaseException as exc:
        remap_error = f"local VMM remap failed: {exc}"
        logger.exception("[hotswap] %s", remap_error)

    # -- Vote 2: post-local-remap gate BEFORE any cross-rank collective -------
    v2_ok, _, v2_err = vote_fn("hotswap_v2", op_id, remap_error)
    if not v2_ok:
        # At least one rank already unmapped/remapped; lock scheduling so no
        # rank serves mixed/unmapped weights, and skip all post-remap collectives.
        try:
            abort_local_fn()
        except BaseException:
            logger.exception("[hotswap] abort_local_fn failed after Vote 2 failure")
        return HotswapTransactionResult(
            success=False,
            message=v2_err or "Vote 2 failed after local remap",
            op_id=op_id,
            recaptured_graphs=False,
            weights_corrupted=True,
            elapsed_s=time.perf_counter() - tic,
        )

    # -- Post-Vote-2: plain ops, derived caches, optional graph recapture -----
    sync_error: Optional[str] = None
    try:
        post_remap_sync_fn(any_recapture)
    except BaseException as exc:
        sync_error = f"post-remap sync/recapture failed: {exc}"
        logger.exception("[hotswap] %s", sync_error)

    # -- Vote 3: final commit & old lease release -----------------------------
    v3_ok, _, v3_err = vote_fn("hotswap_v3", op_id, sync_error)
    if not v3_ok:
        try:
            abort_local_fn()
        except BaseException:
            logger.exception("[hotswap] abort_local_fn failed after Vote 3 failure")
        return HotswapTransactionResult(
            success=False,
            message=v3_err or "Vote 3 commit failed",
            op_id=op_id,
            recaptured_graphs=any_recapture,
            weights_corrupted=True,
            elapsed_s=time.perf_counter() - tic,
        )

    commit_local_fn()
    return HotswapTransactionResult(
        success=True,
        message="Success",
        op_id=op_id,
        recaptured_graphs=any_recapture,
        weights_corrupted=False,
        elapsed_s=time.perf_counter() - tic,
    )
