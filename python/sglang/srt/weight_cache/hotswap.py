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


def _apply_single_op(
    modules: Dict[str, nn.Module],
    op: list,
    ctx: DecodeContext,
) -> None:
    kind = op[0]
    path = decode_path(op[1])
    if len(path) < 2:
        raise HotswapIncompatibleError(f"cannot apply op {kind!r} to root path {path!r}")
    parent = resolve_path(modules, path[:-1])
    step = path[-1]
    step_kind, key = step
    if kind == "del":
        if step_kind == "a":
            if hasattr(parent, key):
                delattr(parent, key)
        elif step_kind == "k":
            parent.pop(key, None)
        else:
            raise HotswapIncompatibleError(f"cannot delete at step {step!r}")
        return

    value = decode_value(op[2], ctx, path)
    if kind == "set":
        if step_kind == "a":
            setattr(parent, key, value)
        elif step_kind in ("k", "i"):
            parent[key] = value
        else:
            raise HotswapIncompatibleError(f"cannot set at step {step!r}")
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
) -> None:
    """Apply ``new_manifest``'s plain Python attribute ops onto ``model`` in place."""
    m: Manifest = decode_manifest(new_manifest.load_diff)
    if not m.ops:
        return
    if _ops_contain_tensor_or_module_ref(m.ops):
        raise HotswapIncompatibleError(
            "apply_manifest_plain_ops refuses structural tensor/module ops"
        )
    modules: Dict[str, nn.Module] = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        modules.setdefault(name, mod)
    ctx = DecodeContext(modules=modules, tensors=[], device=device, built=[])
    for op in m.ops:
        _apply_single_op(modules, op, ctx)


def check_hotswap_derived_caches(model: nn.Module) -> Optional[str]:
    """Return an error string if ``model`` holds derived weight caches that
    cannot be refreshed in place after a VMM hot-swap, or ``None``."""
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    return _unsupported_derived_weight_cache_error(model)


def refresh_hotswap_derived_caches(model: nn.Module) -> None:
    """Refresh known in-place-updatable derived caches AFTER Vote 2.

    Called only after every rank has completed local VMM remap and agreed in
    Vote 2, so cross-rank collectives (e.g. DCP ``dcp_replicate_q_proj``)
    cannot deadlock due to a single rank's remap failure.
    """
    for _, module in model.named_modules():
        refresh_fn = getattr(module, "refresh_weights_after_hotswap", None)
        if callable(refresh_fn):
            refresh_fn()
            continue
        # DeepSeek / MLA context-parallel Q projection replication helper
        replicate_q = getattr(module, "dcp_replicate_q_proj", None)
        if callable(replicate_q):
            replicate_q()


def collect_active_storages_for_validation(
    model: nn.Module,
    storages: Dict[str, torch.Tensor],
    manifest: SnapshotManifest,
    *,
    include_expert_map: bool = True,
) -> None:
    """Re-validate installed tensors and storage digests after hot-swap."""
    from . import validator

    m = decode_manifest(manifest.load_diff)
    boundaries = {decode_path(p) for p in m.boundaries}
    walk = walk_model(model, boundaries=boundaries)
    if walk.problems:
        raise HotswapIncompatibleError(
            f"post-hotswap model walk failed: {walk.problems[:5]}"
        )
    # Reuse validator storage digest checks against the updated manifest.
    from .load_diff_format import storage_digests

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
    if include_expert_map and m.expert_map is not None:
        from .expert_map import adopt_expert_map, check_expert_map

        check_expert_map(m.expert_map)
        adopt_expert_map(m.expert_map)
    # Keep reference to validator module for parity with initial install.
    _ = validator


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
    - Every received bucket is copied into daemon-owned memory (or stream-synced
      when ``clone_to_daemon=True``) BEFORE invoking ``ack_fn(bucket_id)``, so
      the producer may safely reuse its staging buffer only after ``BUCKET_ACK``.
    - Publication is accepted ONLY if an explicit ``END_OF_STREAM`` marker
      arrives AND every expected key (when specified) was received; unexpected
      EOF or missing/duplicate keys raise ``StreamingIngestError``.
    """

    def __init__(
        self,
        source: Iterable[StreamBucket],
        *,
        ack_fn: Optional[Callable[[int], None]] = None,
        clone_to_daemon: bool = True,
        sync_fn: Optional[Callable[[], None]] = None,
        require_unique_keys: bool = True,
    ) -> None:
        self._source = source
        self._ack_fn = ack_fn
        self._clone_to_daemon = clone_to_daemon
        self._sync_fn = sync_fn
        self._require_unique_keys = require_unique_keys
        self.received_keys: List[str] = []
        self.completed: bool = False
        self.buckets_acked: List[int] = []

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

            owned_pairs: List[Tuple[str, torch.Tensor]] = []
            for name, tensor in bucket.weights:
                if self._require_unique_keys and name in seen:
                    raise StreamingIngestError(
                        f"duplicate weight key {name!r} in streaming ingest"
                    )
                seen.add(name)
                self.received_keys.append(name)
                if self._clone_to_daemon:
                    owned = tensor.detach().clone()
                else:
                    owned = tensor
                owned_pairs.append((name, owned))

            # Fence: ensure consumer copies complete before producer reuses its buffer.
            if self._sync_fn is not None:
                self._sync_fn()
            elif owned_pairs and owned_pairs[0][1].device.type == "cuda":
                torch.cuda.synchronize(owned_pairs[0][1].device)

            if self._ack_fn is not None:
                self._ack_fn(bucket.bucket_id)
            self.buckets_acked.append(bucket.bucket_id)

            for pair in owned_pairs:
                yield pair

        if not saw_end:
            raise StreamingIngestError(
                "streaming weight ingest ended without explicit END_OF_STREAM marker"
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
