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
    is_eplb_only_swap: bool = False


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


def _iter_encoded_values(node: Any):
    """Yield every encoded ``load_diff_format`` value node inside ``node`` strictly
    following ``decode_value()`` grammar — never confusing dict keys with value
    tags and never skipping element 0 of containers."""
    if not (isinstance(node, list) and node and isinstance(node[0], str)):
        return
    tag = node[0]
    args = node[1:]
    yield tag, args
    if tag in ("tuple", "list", "set", "fset"):
        if args and isinstance(args[0], list):
            for item in args[0]:
                yield from _iter_encoded_values(item)
    elif tag == "ntuple":
        if len(args) >= 3 and isinstance(args[2], list):
            for item in args[2]:
                yield from _iter_encoded_values(item)
    elif tag in ("dict", "odict", "ddict"):
        if args and isinstance(args[-1], list):
            for pair in args[-1]:
                if isinstance(pair, list) and len(pair) == 2:
                    # pair[0] is an encoded dict key (decode_key), pair[1] is the encoded value!
                    yield from _iter_encoded_values(pair[1])


def _ops_contain_tensor_or_module_ref(ops: Sequence[list]) -> bool:
    """True if any op value encodes a tensor/module/ref/built reference rather than plain data."""
    _STRUCTURAL_TAGS = {"tensor", "module", "ref", "built"}

    for op in ops:
        if len(op) < 3:
            continue
        for tag, _ in _iter_encoded_values(op[2]):
            if tag in _STRUCTURAL_TAGS:
                return True
    return False


def _collect_ref_targets(ops: Sequence[list]) -> Set[tuple]:
    """Return every decoded path targeted by a ``["ref", encoded_path]`` inside ``ops``."""
    targets: Set[tuple] = set()
    for op in ops:
        if len(op) < 3:
            continue
        for tag, args in _iter_encoded_values(op[2]):
            if tag == "ref" and args and isinstance(args[0], list):
                try:
                    targets.add(decode_path(args[0]))
                except Exception:
                    pass
    return targets


def _ops_contain_keep(ops: Sequence[list]) -> bool:
    for op in ops:
        if len(op) < 3:
            continue
        for tag, _ in _iter_encoded_values(op[2]):
            if tag == "keep":
                return True
    return False


def _paths_overlap(a: tuple, b: tuple) -> bool:
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def _changed_op_paths(
    old_ops: Sequence[list], new_ops: Sequence[list]
) -> Tuple[Set[tuple], List[list], bool]:
    """Return ``(changed_paths, changed_ops, unsafe_change)``.

    ``changed_paths`` / ``changed_ops`` contain ONLY ops whose encoded sequence
    for a path differs between ``old_ops`` and ``new_ops``.
    ``unsafe_change`` is True when:
    - an unchanged op holds a ``["ref", target]`` overlapping a changed path, OR
    - an unchanged op's path overlaps (ancestor/descendant of) a changed path
      (e.g. a parent container ``fill`` changed while a child ``set`` did not), OR
    - per-path ops are identical yet the global op order changed.
    """
    old_by_path: Dict[tuple, List[list]] = {}
    for op in old_ops:
        old_by_path.setdefault(decode_path(op[1]), []).append(op)
    new_by_path: Dict[tuple, List[list]] = {}
    for op in new_ops:
        new_by_path.setdefault(decode_path(op[1]), []).append(op)

    changed_paths: Set[tuple] = set()
    unchanged_paths: Set[tuple] = set()
    changed_ops: List[list] = []
    unchanged_ops: List[list] = []
    for path in old_by_path.keys() | new_by_path.keys():
        o_list = old_by_path.get(path, [])
        n_list = new_by_path.get(path, [])
        if msgspec.msgpack.encode(o_list) != msgspec.msgpack.encode(n_list):
            changed_paths.add(path)
            changed_ops.extend(o_list)
            changed_ops.extend(n_list)
        else:
            unchanged_paths.add(path)
            unchanged_ops.extend(n_list)

    unsafe_change = False
    # Check dict-key op sequence per parent container (even when values also change)
    # so key-order changes (e.g. [q=1, k=2] -> [k=2, q=3]) never silently diverge
    # from cold-start insertion order.
    old_dict_orders: Dict[tuple, List[tuple]] = {}
    for op in old_ops:
        p = decode_path(op[1])
        if len(p) >= 2 and isinstance(p[-1], tuple) and p[-1][0] == "k":
            old_dict_orders.setdefault(p[:-1], []).append(p)
    new_dict_orders: Dict[tuple, List[tuple]] = {}
    for op in new_ops:
        p = decode_path(op[1])
        if len(p) >= 2 and isinstance(p[-1], tuple) and p[-1][0] == "k":
            new_dict_orders.setdefault(p[:-1], []).append(p)
    if old_dict_orders != new_dict_orders:
        unsafe_change = True

    if not unsafe_change and changed_paths:
        # 1. Parent/child overlap between a changed path and any unchanged op
        for up in unchanged_paths:
            if any(_paths_overlap(up, cp) for cp in changed_paths):
                unsafe_change = True
                break
        # 2. Any unchanged ["ref", target] overlapping a changed path
        if not unsafe_change:
            ref_targets = _collect_ref_targets(unchanged_ops)
            for target in ref_targets:
                if any(_paths_overlap(target, cp) for cp in changed_paths):
                    unsafe_change = True
                    break
    elif not unsafe_change and msgspec.msgpack.encode(list(old_ops)) != msgspec.msgpack.encode(list(new_ops)):
        # Identical per-path ops in a different global sequence
        unsafe_change = True

    return changed_paths, changed_ops, unsafe_change


def diff_manifest_hotswap(
    old_manifest: SnapshotManifest,
    new_manifest: SnapshotManifest,
    *,
    pinned_layout: Optional[Any] = None,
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

    changed_paths, changed_ops, unsafe_ops_change = _changed_op_paths(
        old_m.ops, new_m.ops
    )
    ops_changed = bool(changed_paths) or unsafe_ops_change
    if unsafe_ops_change:
        raise HotswapIncompatibleError(
            "hot-swap refused: plain ops change affects cross-path alias references or op ordering"
        )
    if ops_changed and _ops_contain_tensor_or_module_ref(changed_ops):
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

    # Pure dynamic EPLB rebalance certification: KV cache may be preserved ONLY
    # when:
    # 1. daemon explicitly produced an expert-permutation manifest,
    # 2. rebalance_parent_version matches old_manifest.version (cannot skip an
    #    intermediate RL weight update!),
    # 3. no plain scalar ops changed,
    # 4. expert_map changed, and
    # 5. EVERY locally changed storage (possibly empty on a rank whose own slots
    #    did not move!) resides strictly in a "moe_routed" VMM allocation.
    is_eplb_only = False
    if (
        bool(new_manifest.source.get("eplb_rebalance", False))
        and new_manifest.source.get("rebalance_parent_version") == old_manifest.version
        and not ops_changed
        and expert_map_changed
        and pinned_layout is not None
    ):
        all_routed = all(
            name in pinned_layout.entries
            and pinned_layout.alloc_roles[pinned_layout.entries[name]["alloc_index"]]
            == "moe_routed"
            for name in changed_storages
        )
        is_eplb_only = all_routed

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
        is_eplb_only_swap=is_eplb_only,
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
    old_ops: List[list] = []
    if old_manifest is not None and old_manifest.load_diff:
        old_ops = decode_manifest(old_manifest.load_diff).ops
        changed_paths, changed_ops, unsafe_ops_change = _changed_op_paths(
            old_ops, new_m.ops
        )
        if unsafe_ops_change:
            raise HotswapIncompatibleError(
                "apply_manifest_plain_ops refuses cross-path alias or op-ordering change"
            )
        if not changed_paths:
            return
        if _ops_contain_tensor_or_module_ref(changed_ops):
            raise HotswapIncompatibleError(
                "apply_manifest_plain_ops refuses structural tensor/module ops"
            )
    else:
        changed_paths = {decode_path(op[1]) for op in new_m.ops}
        if _ops_contain_tensor_or_module_ref(new_m.ops):
            raise HotswapIncompatibleError(
                "apply_manifest_plain_ops refuses structural tensor/module ops"
            )

    modules: Dict[str, nn.Module] = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        modules.setdefault(name, mod)

    # First revert ONLY changed paths that are removed in new_m.ops OR whose
    # new ops contain ["keep"] (so direct in-place "set" updates on dict keys
    # overwrite without pop+reinsert, preserving Python dict insertion order).
    new_ops_by_path: Dict[tuple, List[list]] = {}
    for op in new_m.ops:
        new_ops_by_path.setdefault(decode_path(op[1]), []).append(op)
    if old_ops:
        reverted: Set[tuple] = set()
        for op in reversed(old_ops):
            path = decode_path(op[1])
            if path not in changed_paths or path in reverted:
                continue
            n_ops = new_ops_by_path.get(path, [])
            if (
                len(n_ops) == 1
                and n_ops[0][0] == "set"
                and not _ops_contain_keep(n_ops)
            ):
                # Direct overwrite in ops_to_apply below preserves dict key order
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

    ops_to_apply = [op for op in new_m.ops if decode_path(op[1]) in changed_paths]
    if not ops_to_apply:
        return
    # Capture baseline for any path newly introduced in v_{t+1} before overwriting
    if baseline_values is not None:
        for op in ops_to_apply:
            path = decode_path(op[1])
            if path not in baseline_values:
                try:
                    baseline_values[path] = copy.deepcopy(resolve_path(modules, path))
                except (KeyError, IndexError, AttributeError, TypeError):
                    baseline_values[path] = _MISSING_BASELINE
    ctx = DecodeContext(modules=modules, tensors=[], device=device, built=[])
    for op in ops_to_apply:
        _apply_single_op(modules, op, ctx)


def preflight_hotswap_expert_map(
    manifest: SnapshotManifest,
    *,
    include_expert_map: bool = True,
    allow_expert_map_change: bool = True,
) -> Optional[torch.Tensor]:
    """Validate ``manifest``'s expert map before Vote 1 (zero side effects).

    Returns ``None`` when no expert-map update is required (either no expert map
    or identical to the running process's layout), or the CPU ``int64`` tensor
    to adopt in place via ``adopt_expert_map()`` under ``static`` / ``dynamic``
    EP dispatch. Rejects ``lp`` (LPLB) dispatch because ``rebuild_lplb_solvers``
    reallocates solver buffers bound to captured graphs.
    """
    if not include_expert_map or not manifest.load_diff:
        return None
    m = decode_manifest(manifest.load_diff)
    if m.expert_map is None:
        return None
    from .expert_map import check_expert_map

    theirs = check_expert_map(m.expert_map)
    if theirs is not None:
        if not allow_expert_map_change:
            raise HotswapIncompatibleError(
                "hot-swap rejected: target snapshot changes physical expert_map layout"
            )
        try:
            from sglang.srt.runtime_context import get_exec

            algo = get_exec().moe.ep_dispatch_algorithm
        except (ValueError, RuntimeError):
            algo = None
        if algo == "lp":
            raise HotswapIncompatibleError(
                "dynamic EPLB VMM hot-swap does not yet support ep_dispatch_algorithm='lp' "
                "(LPLB solver rebuild reallocates captured graph buffers); use 'static' or 'dynamic'"
            )
    return theirs


def check_hotswap_derived_caches(
    model: nn.Module,
    *,
    runner: Optional[Any] = None,
    draft_worker: Optional[Any] = None,
) -> Optional[str]:
    """Return an error string if ``model``, ``runner``, or ``draft_worker``
    holds derived weight caches / rebound weight clones that cannot yet be
    safely refreshed in place by Phase 1 VMM hot-swap, or ``None``."""
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    base_err = _unsupported_derived_weight_cache_error(model)
    if base_err is not None:
        return base_err

    # EAGLE V2 keeps its inner EagleDraftWorker at draft_worker._draft_worker,
    # where hot_token_id and shared target embed/lm_head live. Inspect both
    # outer and inner workers even when selector == "target".
    for dw in (draft_worker, getattr(draft_worker, "_draft_worker", None)):
        if dw is None:
            continue
        if getattr(dw, "hot_token_id", None) is not None:
            return (
                "EAGLE draft_worker holds a cloned hot_token_id lm_head outside "
                "snapshot storages; not yet supported for in-place VMM hot-swap"
            )
        inner_runner = getattr(dw, "draft_runner", None)
        inner_model = getattr(inner_runner, "model", None) if inner_runner is not None else None
        if inner_model is not None and getattr(inner_model, "hot_token_id", None) is not None:
            return (
                "EAGLE inner draft model holds hot_token_id cloned lm_head; "
                "not yet supported for in-place VMM hot-swap"
            )
        if (
            "eagle" in type(dw).__name__.lower()
            and getattr(dw, "target_worker", None) is not None
            and inner_runner is not None
        ):
            return (
                "EAGLE draft worker shares target embedding/lm_head across role "
                "snapshots; not yet supported for Phase 1 VMM hot-swap"
            )
    if getattr(runner, "is_draft_worker", False) and (
        getattr(model, "hot_token_id", None) is not None
    ):
        return (
            "EAGLE draft model with hot_token_id cloned lm_head is not yet "
            "supported for in-place VMM hot-swap"
        )

    # Check actual runtime attributes set by FlashInfer CuTe-DSL MoE and
    # ModelRunner._prepare_replicated_q_proj().
    # - CuTe-DSL modules with an initialized _cutedsl_wrapper are refreshed in
    #   place via refresh_cutedsl_standard_scales_for_weight_update() after Vote 2.
    # - Unquantized DCP q_rep modules (holding q_b_proj_qrep_weight alongside
    #   q_b_proj or q_proj) are refreshed in place via dcp_group.all_gather()
    #   after Vote 2. Block-FP8 q_b_proj_qrep wrappers or standalone unknown
    #   derived buffers without refresh hooks remain rejected cleanly in Vote 1.
    _DCP_REBOUND_ATTRS = (
        "q_b_proj_qrep_weight",
        "q_b_proj_qrep",
        "w_kc_qrep",
        "w_vc_qrep",
    )
    for name, module in model.named_modules():
        if callable(getattr(module, "refresh_weights_after_hotswap", None)):
            continue
        cutedsl_wrapper = getattr(module, "_cutedsl_wrapper", None)
        cutedsl_scales = getattr(module, "_cutedsl_scales", None)
        cutedsl_input_scale = getattr(module, "_cutedsl_input_scale", None)
        has_any_cutedsl_state = (
            cutedsl_wrapper is not None
            or cutedsl_scales is not None
            or cutedsl_input_scale is not None
        )
        if has_any_cutedsl_state:
            scales_ready = (
                isinstance(cutedsl_scales, tuple)
                and len(cutedsl_scales) == 3
                and all(isinstance(t, torch.Tensor) for t in cutedsl_scales)
            )
            if not (
                cutedsl_wrapper is not None
                and scales_ready
                and isinstance(cutedsl_input_scale, torch.Tensor)
            ):
                return (
                    f"module {name!r} holds partially initialized CuTe-DSL state "
                    "(_cutedsl_wrapper / _cutedsl_scales / _cutedsl_input_scale); "
                    "only fully lazy or fully initialized CuTe-DSL modules can hot-swap"
                )

        if getattr(module, "q_b_proj_qrep", None) is not None:
            return (
                f"module {name!r} holds block-FP8 DCP replicated projection "
                "'q_b_proj_qrep', which is not yet supported for in-place VMM hot-swap"
            )
        has_qrep_weight = getattr(module, "q_b_proj_qrep_weight", None) is not None
        has_q_proj = (
            getattr(module, "q_b_proj", None) is not None
            or getattr(module, "q_proj", None) is not None
        )
        for attr in _DCP_REBOUND_ATTRS:
            if attr == "q_b_proj_qrep":
                continue
            if getattr(module, attr, None) is not None:
                if not (has_qrep_weight and has_q_proj):
                    return (
                        f"module {name!r} holds DCP replicated projection {attr!r}, "
                        "which is not yet supported for in-place VMM hot-swap"
                    )
    return None


def _is_dcp_rebound_q_proj_weight(
    modules: Dict[str, nn.Module],
    path: tuple,
    live_t: torch.Tensor,
    entry: Any,
    *,
    dcp_group: Optional[Any] = None,
) -> bool:
    """True when ``path`` is ``<parent>.(q_b_proj|q_proj).weight`` whose tensor
    view matches the EXACT rank-local slice of ``parent.q_b_proj_qrep_weight``
    created by ``ModelRunner._prepare_replicated_q_proj()``."""
    if len(path) != 2 or tuple(path[1]) != ("p", "weight"):
        return False
    mod_name = path[0]
    if "." not in mod_name:
        return False
    parent_name, leaf = mod_name.rsplit(".", 1)
    if leaf not in ("q_b_proj", "q_proj"):
        return False
    parent = modules.get(parent_name)
    if parent is None:
        return False
    qrep = getattr(parent, "q_b_proj_qrep_weight", None)
    if not isinstance(qrep, torch.Tensor) or qrep.ndim < 1:
        return False
    from .load_diff_format import dtype_name

    if dtype_name(live_t.dtype) != entry.dtype or list(live_t.shape) != list(entry.shape):
        return False
    if not entry.shape:
        return False
    rows = int(entry.shape[0])
    if dcp_group is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            dcp_group = get_parallel().dcp_group
        except Exception:
            dcp_group = None
    rank = getattr(dcp_group, "rank_in_group", 0) if dcp_group is not None else 0
    world = getattr(dcp_group, "world_size", 1) if dcp_group is not None else 1
    if world > 1 and qrep.shape[0] != rows * world:
        return False
    start = rank * rows
    end = (rank + 1) * rows
    if end > qrep.shape[0]:
        return False
    expected_slice = qrep[start:end]
    return (
        live_t.data_ptr() == expected_slice.data_ptr()
        and list(live_t.shape) == list(expected_slice.shape)
        and live_t.dtype == expected_slice.dtype
        and list(live_t.stride()) == list(expected_slice.stride())
    )


def _dcp_absorb_16bit(w: Optional[torch.Tensor], w_scale) -> Optional[torch.Tensor]:
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    if w is None:
        return None
    if w.dtype in (torch.bfloat16, torch.float16):
        return w.contiguous()
    if w.dtype in fp8_dtypes and (
        isinstance(w_scale, (int, float))
        or (isinstance(w_scale, torch.Tensor) and w_scale.numel() == 1)
    ):
        return (w.to(torch.bfloat16) * w_scale).contiguous()
    return None


def _collect_dcp_refresh_plan(
    model: nn.Module,
    *,
    storages: Optional[Dict[str, torch.Tensor]],
    manifest: Optional[SnapshotManifest],
    dcp_group: Optional[Any],
) -> Tuple[Optional[Any], List[Tuple[str, nn.Module, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]]:
    """Pre-validate all DCP q_rep modules, manifest entries, storages, and target
    replica buffer shapes/dtypes BEFORE entering any collective."""
    dcp_modules: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if callable(getattr(module, "refresh_weights_after_hotswap", None)):
            continue
        if getattr(module, "q_b_proj_qrep_weight", None) is not None and (
            getattr(module, "q_b_proj", None) is not None
            or getattr(module, "q_proj", None) is not None
        ):
            dcp_modules.append((name, module))
    if not dcp_modules:
        return None, []

    if dcp_group is None:
        from sglang.srt.runtime_context import get_parallel

        dcp_group = get_parallel().dcp_group
    world = getattr(dcp_group, "world_size", 1) if dcp_group is not None else 1
    if dcp_group is None or world <= 1:
        return None, []
    if storages is None or manifest is None or not manifest.load_diff:
        raise RuntimeError(
            "[hotswap] DCP q_rep refresh requires active storages and manifest.load_diff"
        )

    from .load_diff_format import decode_path, parse_dtype

    decoded = decode_manifest(manifest.load_diff)
    entry_by_path: Dict[tuple, Any] = {}
    for entry in decoded.tensors:
        entry_by_path[decode_path(entry.home)] = entry
    for reg in decoded.registered:
        for item in reg.entries:
            if item.tid is not None:
                entry_by_path[(reg.module, ("p", item.name))] = decoded.tensors[item.tid]
    for place in decoded.places:
        entry_by_path[decode_path(place.path)] = decoded.tensors[place.tid]

    plan = []
    for mod_name, m in dcp_modules:
        q_leaf = (
            "q_b_proj"
            if getattr(m, "has_q_b_proj", False)
            or getattr(m, "q_b_proj", None) is not None
            else "q_proj"
        )
        q_mod_path = f"{mod_name}.{q_leaf}" if mod_name else q_leaf
        entry = entry_by_path.get((q_mod_path, ("p", "weight")))
        if entry is None:
            raise RuntimeError(
                f"[hotswap] DCP q_rep refresh cannot locate {q_mod_path}.weight "
                "in snapshot manifest"
            )
        st_t = storages.get(str(entry.sid))
        if st_t is None:
            raise RuntimeError(
                f"[hotswap] DCP q_rep refresh missing remapped storage {entry.sid}"
            )
        dt = parse_dtype(entry.dtype)
        fresh_local = torch.empty(0, dtype=dt, device=st_t.device).set_(
            st_t.untyped_storage(),
            entry.offset // dt.itemsize,
            list(entry.shape),
            list(entry.stride),
        ).contiguous()
        qrep = m.q_b_proj_qrep_weight
        expected_q_shape = (fresh_local.shape[0] * world, *fresh_local.shape[1:])
        if not qrep.is_contiguous() or tuple(qrep.shape) != expected_q_shape or qrep.dtype != fresh_local.dtype:
            raise RuntimeError(
                f"[hotswap] DCP q_rep buffer mismatch on {mod_name!r}: "
                f"got {tuple(qrep.shape)} {qrep.dtype}, want {expected_q_shape} {fresh_local.dtype}"
            )

        w_kc_local = None
        if getattr(m, "w_kc_qrep", None) is not None:
            w_kc_local = _dcp_absorb_16bit(getattr(m, "w_kc", None), getattr(m, "w_scale", 1.0))
            if w_kc_local is None:
                raise RuntimeError(
                    f"[hotswap] DCP q_rep refresh: unsupported w_kc on {mod_name!r}"
                )
            wkc_dst = m.w_kc_qrep
            exp_kc = (w_kc_local.shape[0] * world, *w_kc_local.shape[1:])
            if not wkc_dst.is_contiguous() or tuple(wkc_dst.shape) != exp_kc or wkc_dst.dtype != w_kc_local.dtype:
                raise RuntimeError(
                    f"[hotswap] DCP w_kc_qrep mismatch on {mod_name!r}: "
                    f"got {tuple(wkc_dst.shape)} {wkc_dst.dtype}, want {exp_kc} {w_kc_local.dtype}"
                )

        w_vc_local = None
        if getattr(m, "w_vc_qrep", None) is not None:
            w_vc_local = _dcp_absorb_16bit(getattr(m, "w_vc", None), getattr(m, "w_scale", 1.0))
            if w_vc_local is None:
                raise RuntimeError(
                    f"[hotswap] DCP q_rep refresh: unsupported w_vc on {mod_name!r}"
                )
            wvc_dst = m.w_vc_qrep
            exp_vc = (w_vc_local.shape[0] * world, *w_vc_local.shape[1:])
            if not wvc_dst.is_contiguous() or tuple(wvc_dst.shape) != exp_vc or wvc_dst.dtype != w_vc_local.dtype:
                raise RuntimeError(
                    f"[hotswap] DCP w_vc_qrep mismatch on {mod_name!r}: "
                    f"got {tuple(wvc_dst.shape)} {wvc_dst.dtype}, want {exp_vc} {w_vc_local.dtype}"
                )
        plan.append((mod_name, m, fresh_local, w_kc_local, w_vc_local))
    return dcp_group, plan


def refresh_hotswap_local_derived_caches(
    model: nn.Module,
    *,
    storages: Optional[Dict[str, torch.Tensor]] = None,
    manifest: Optional[SnapshotManifest] = None,
    dcp_group: Optional[Any] = None,
    return_dcp_plan: bool = False,
) -> Any:
    """Rank-local derived cache refresh & collective pre-validation (runs BEFORE
    Vote 2 so any single-rank error or OOM votes NO cleanly without stranding
    peers in post-Vote-2 collectives):

    1. FlashInfer CuTe-DSL MoE ``_cutedsl_scales`` / ``_cutedsl_input_scale``
       in-place refresh via ``refresh_cutedsl_standard_scales_for_weight_update``.
    2. Pre-validate and pre-materialize contiguous Q/K/V inputs for all DCP
       ``q_rep`` layers BEFORE Vote 2 so post-Vote-2 gathers do zero allocation.
    """
    counts = {"cutedsl": 0, "dcp_qrep_checked": 0}
    cutedsl_modules: List[nn.Module] = []
    for _, module in model.named_modules():
        if callable(getattr(module, "refresh_weights_after_hotswap", None)):
            continue
        if (
            getattr(module, "_cutedsl_scales", None) is not None
            and getattr(module, "_cutedsl_wrapper", None) is not None
        ):
            cutedsl_modules.append(module)

    if cutedsl_modules:
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
            refresh_cutedsl_standard_scales_for_weight_update,
        )

        for mod in cutedsl_modules:
            refresh_cutedsl_standard_scales_for_weight_update(mod)
            counts["cutedsl"] += 1
        logger.info(
            "[hotswap] refreshed CuTe-DSL derived scales in place for %d MoE layer(s)",
            counts["cutedsl"],
        )

    resolved_group, dcp_plan = _collect_dcp_refresh_plan(
        model, storages=storages, manifest=manifest, dcp_group=dcp_group
    )
    counts["dcp_qrep_checked"] = len(dcp_plan)
    if return_dcp_plan:
        return counts, (resolved_group, dcp_plan)
    return counts


def _gather_into_inplace(dcp_group: Any, dst: torch.Tensor, local_contig: torch.Tensor) -> None:
    """Gather pre-materialized contiguous ``local_contig`` across ``dcp_group``
    directly into pre-allocated ``dst`` using ``all_gather_into_tensor`` (ZERO
    post-Vote-2 GPU allocation), falling back to ``dcp_group.all_gather`` only
    for lightweight CPU test mocks."""
    dev_group = getattr(dcp_group, "device_group", None)
    if dev_group is not None:
        torch.distributed.all_gather_into_tensor(dst, local_contig, group=dev_group)
    else:
        dst.copy_(dcp_group.all_gather(local_contig, dim=0))


def refresh_hotswap_derived_caches(
    model: nn.Module,
    *,
    storages: Optional[Dict[str, torch.Tensor]] = None,
    manifest: Optional[SnapshotManifest] = None,
    dcp_group: Optional[Any] = None,
    include_local: bool = True,
    prepared_dcp_plan: Optional[Any] = None,
) -> Dict[str, int]:
    """Refresh derived weight caches IN PLACE (preserves captured CUDA Graph
    tensor pointers).

    When ``include_local=False`` and ``prepared_dcp_plan`` is provided (production
    ``post_remap_sync`` path after Vote 2), rank-local CuTe-DSL refresh and all
    contiguous DCP Q/K/V inputs were already materialized BEFORE Vote 2, so post-
    Vote-2 execution performs zero GPU allocations before entering NCCL.
    """
    counts = {"custom": 0, "cutedsl": 0, "dcp_qrep": 0}

    if include_local:
        local_counts, dcp_tuple = refresh_hotswap_local_derived_caches(
            model,
            storages=storages,
            manifest=manifest,
            dcp_group=dcp_group,
            return_dcp_plan=True,
        )
        counts["cutedsl"] = local_counts["cutedsl"]
        if prepared_dcp_plan is None:
            prepared_dcp_plan = dcp_tuple

    for _, module in model.named_modules():
        refresh_fn = getattr(module, "refresh_weights_after_hotswap", None)
        if callable(refresh_fn):
            refresh_fn()
            counts["custom"] += 1

    # Cross-rank DCP --dcp-replicate-q-proj in-place gather into pre-allocated buffers
    if prepared_dcp_plan is not None:
        resolved_group, dcp_plan = prepared_dcp_plan
    else:
        resolved_group, dcp_plan = _collect_dcp_refresh_plan(
            model, storages=storages, manifest=manifest, dcp_group=dcp_group
        )
    if resolved_group is not None and dcp_plan:
        with torch.no_grad():
            for _, m, fresh_local, w_kc_local, w_vc_local in dcp_plan:
                _gather_into_inplace(resolved_group, m.q_b_proj_qrep_weight, fresh_local)
                if w_kc_local is not None:
                    _gather_into_inplace(resolved_group, m.w_kc_qrep, w_kc_local)
                if w_vc_local is not None:
                    _gather_into_inplace(resolved_group, m.w_vc_qrep, w_vc_local)
                counts["dcp_qrep"] += 1

        logger.info(
            "[hotswap] refreshed DCP q_rep full-head weights in place for %d MLA layer(s)",
            counts["dcp_qrep"],
        )

    return counts


def _is_runtime_expanded_rotary_buffer(module: nn.Module, buf_name: str) -> bool:
    """True for rotary cos_sin_cache buffers legitimately expanded in place by
    ``reserve_rope_cache_for_long_sequences`` after initial snapshot install."""
    if buf_name != "cos_sin_cache":
        return False
    cls_mod = type(module).__module__
    return "rotary_embedding" in cls_mod


def _is_lora_wrapper_tensor(param_or_buf_name: str) -> bool:
    """True for LoRA adapter-owned tensors layered on top of a shared base model."""
    return "lora_" in param_or_buf_name


def _is_lora_wrapper_module(module: Optional[nn.Module]) -> bool:
    if module is None:
        return False
    return "lora" in type(module).__module__.lower()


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
    digest/binding failure never stalls peers in a post-Vote-2 collective).

    1. Adopts ``expert_map_tensor`` first (if non-None) so routing metadata
       matches the new snapshot before validation.
    2. Verifies every non-empty storage in ``manifest.storages`` matches its
       BLAKE3-256 digest in ``storages`` (live VMM + in-place private/host).
    3. Per-path verification across EVERY ``TensorEntry`` in ``manifest.load_diff``
       (including both registered parameters/buffers AND plain tensor attributes
       such as DeepSeek MLA ``w_kc`` / ``w_vc``): confirms each live tensor
       resolves to the exact expected ``storages[str(entry.sid)]`` at
       ``entry.offset`` with matching ``dtype``, ``shape``, and ``stride``
       (skipping only known post-load runtime transforms: expanded rotary
       ``cos_sin_cache`` and LoRA wrapper modules).
    """
    from .load_diff_format import dtype_name, path_str, storage_digests

    # 1. Reset any buffered expert_distribution physical-slot counts BEFORE
    #    switching physical->logical routing so old-layout counts are never
    #    attributed to new logical experts, then adopt the new expert map.
    if include_expert_map and expert_map_tensor is not None:
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        recorder = get_global_expert_distribution_recorder()
        if recorder is not None:
            if hasattr(recorder, "reset"):
                recorder.reset()
            elif hasattr(recorder, "_reset"):
                recorder._reset()
        from .expert_map import adopt_expert_map

        adopt_expert_map(expert_map_tensor)

    # 2. Verify BLAKE3 digests on every active storage in the new manifest.
    digested: List[Tuple[str, torch.Tensor, str]] = []
    for name, meta in manifest.storages.items():
        tensor = storages.get(name)
        if tensor is None:
            raise HotswapIncompatibleError(
                f"post-hotswap validation missing storage {name!r}"
            )
        st = tensor.untyped_storage()
        if st.nbytes() != meta.nbytes:
            raise HotswapIncompatibleError(
                f"post-hotswap storage {name!r} nbytes={st.nbytes()} != {meta.nbytes}"
            )
        if meta.digest is not None:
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

    # 3. Per-path slot/offset/view verification across ALL manifest tensors
    #    (registered params/buffers + plain attributes like MLA w_kc/w_vc).
    if manifest.load_diff:
        m = decode_manifest(manifest.load_diff)
        modules: Dict[str, nn.Module] = {}
        for name, mod in model.named_modules(remove_duplicate=False):
            modules.setdefault(name, mod)

        def _check_tensor_at(path: tuple, entry) -> None:
            mod = modules.get(path[0])
            if (
                len(path) == 2
                and path[1][0] == "p"
                and mod is not None
                and _is_runtime_expanded_rotary_buffer(mod, path[1][1])
            ):
                return
            if len(path) >= 2 and isinstance(path[-1][1], str) and _is_lora_wrapper_tensor(
                path[-1][1]
            ):
                return
            # For LoRA-wrapped linear modules, the shared base weight lives on
            # mod.base_layer if the module itself was wrapped after install.
            try:
                live_t = resolve_path(modules, path)
            except (KeyError, IndexError, AttributeError, TypeError):
                if (
                    _is_lora_wrapper_module(mod)
                    and hasattr(mod, "base_layer")
                    and len(path) == 2
                ):
                    base_mod = getattr(mod, "base_layer")
                    base_name = path[0] + ".base_layer"
                    modules.setdefault(base_name, base_mod)
                    try:
                        live_t = resolve_path(modules, (base_name, path[1]))
                    except (KeyError, IndexError, AttributeError, TypeError):
                        mismatches.append(f"{path_str(path)}: missing on live model")
                        return
                else:
                    mismatches.append(f"{path_str(path)}: missing on live model")
                    return
            if not isinstance(live_t, torch.Tensor):
                mismatches.append(
                    f"{path_str(path)}: not a Tensor ({type(live_t).__name__})"
                )
                return
            if _is_dcp_rebound_q_proj_weight(modules, path, live_t, entry):
                return
            if (
                dtype_name(live_t.dtype) != entry.dtype
                or list(live_t.shape) != list(entry.shape)
                or list(live_t.stride()) != list(entry.stride)
            ):
                mismatches.append(
                    f"{path_str(path)}: view drift "
                    f"(got {dtype_name(live_t.dtype)} {list(live_t.shape)} {list(live_t.stride())}, "
                    f"want {entry.dtype} {entry.shape} {entry.stride})"
                )
                return
            storage_entry = m.storages[entry.sid]
            if storage_entry.nbytes == 0:
                return
            expected_t = storages.get(str(entry.sid))
            if expected_t is None:
                mismatches.append(f"{path_str(path)}: missing storage {entry.sid}")
                return
            expected_ptr = expected_t.untyped_storage().data_ptr() + entry.offset
            actual_ptr = (
                live_t.untyped_storage().data_ptr()
                + live_t.storage_offset() * live_t.element_size()
            )
            if actual_ptr != expected_ptr:
                mismatches.append(
                    f"{path_str(path)}: pointer/slot mismatch "
                    f"(got 0x{actual_ptr:x}, expected storage {entry.sid}+0x{entry.offset:x} = 0x{expected_ptr:x})"
                )

        mismatches: List[str] = []
        checked_paths: Set[tuple] = set()
        for entry in m.tensors:
            path = decode_path(entry.home)
            checked_paths.add(path)
            _check_tensor_at(path, entry)
        # Also verify every secondary registered alias and plain-attr place
        # so rebinding a second alias to a stale tensor cannot slip past home.
        for reg in m.registered:
            for item in reg.entries:
                if item.tid is None:
                    continue
                path = (reg.module, ("p", item.name))
                if path not in checked_paths:
                    checked_paths.add(path)
                    _check_tensor_at(path, m.tensors[item.tid])
        for place in m.places:
            path = decode_path(place.path)
            if path not in checked_paths:
                checked_paths.add(path)
                _check_tensor_at(path, m.tensors[place.tid])
        if mismatches:
            raise HotswapIncompatibleError(
                f"post-hotswap live model tensor binding check failed: {mismatches[:5]}"
            )
    _ = constructed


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
    - Always clones every received tensor into daemon-owned memory and
      synchronizes BEFORE invoking ``ack_fn(bucket_id)``, so deferred-read
      loaders (e.g. DeepSeek ``dict(weights)`` / async CPU pools) never observe
      a producer overwriting its staging buffer.
    - Completeness check: requires an explicit ``END_OF_STREAM`` marker AND an
      expected key set (either supplied independently at construction from the
      daemon's v0 checkpoint inventory, or on the EOS frame when no independent
      set was supplied).
    """

    def __init__(
        self,
        source: Iterable[StreamBucket],
        *,
        ack_fn: Optional[Callable[[int], None]] = None,
        clone_to_daemon: bool = True,
        defer_ack_until_eos: bool = False,
        sync_fn: Optional[Callable[[], None]] = None,
        require_unique_keys: bool = True,
        require_expected_keys: bool = True,
        expected_keys: Optional[Sequence[str]] = None,
    ) -> None:
        if not clone_to_daemon and not defer_ack_until_eos:
            raise ValueError(
                "StreamingWeightReceiver requires clone_to_daemon=True or "
                "defer_ack_until_eos=True so deferred-read model loaders "
                "(e.g. dict(weights)) cannot read reused producer staging "
                "buffers after BUCKET_ACK"
            )
        self._source = source
        self._ack_fn = ack_fn
        self._clone_to_daemon = bool(clone_to_daemon)
        self._defer_ack_until_eos = bool(defer_ack_until_eos)
        self._sync_fn = sync_fn
        self._require_unique_keys = require_unique_keys
        self._require_expected_keys = require_expected_keys
        self._expected_keys: Optional[Set[str]] = (
            set(expected_keys) if expected_keys is not None else None
        )
        self.received_keys: List[str] = []
        self.completed: bool = False
        self.buckets_acked: List[int] = []
        self._deferred_ack_ids: List[int] = []
        self._deferred_tensors: List[Tuple[str, torch.Tensor]] = []

    def flush_deferred_acks(self) -> None:
        """Synchronize all CUDA reads from zero-copy IPC buckets and send any
        deferred ``BUCKET_ACK`` frames AFTER ``model.load_weights()`` returns."""
        if not self._deferred_ack_ids:
            return
        self._sync_bucket(self._deferred_tensors)
        for bid in self._deferred_ack_ids:
            if self._ack_fn is not None:
                self._ack_fn(bid)
            self.buckets_acked.append(bid)
        self._deferred_ack_ids.clear()
        self._deferred_tensors.clear()

    def _sync_bucket(self, pairs: Sequence[Tuple[str, torch.Tensor]]) -> None:
        if self._sync_fn is not None:
            self._sync_fn()
            return
        cuda_devices = {
            tensor.device for _, tensor in pairs if tensor.device.type == "cuda"
        }
        for dev in cuda_devices:
            torch.cuda.synchronize(dev)

    def __iter__(self) -> Iterator[Tuple[str, torch.Tensor]]:
        seen: Set[str] = set()
        saw_end = False
        eos_expected: Optional[Set[str]] = None

        for bucket in self._source:
            if bucket.is_end:
                saw_end = True
                if bucket.expected_keys is not None:
                    eos_expected = set(bucket.expected_keys)
                if self._defer_ack_until_eos:
                    self._deferred_ack_ids.append(bucket.bucket_id)
                else:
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
                    owned_pairs.append((name, tensor.detach().clone()))
                else:
                    # Zero-copy IPC path: yield the raw CUDA IPC tensor directly
                    # into model.load_weights() and defer BUCKET_ACK until AFTER
                    # load_weights() finishes and CUDA syncs.
                    owned_pairs.append((name, tensor.detach()))

            if self._defer_ack_until_eos:
                self._deferred_ack_ids.append(bucket.bucket_id)
                self._deferred_tensors.extend(owned_pairs)
            else:
                # Daemon now owns cloned tensors: sync + ACK before yielding so the
                # producer may safely reuse its staging buffer immediately.
                self._sync_bucket(owned_pairs)
                if self._ack_fn is not None:
                    self._ack_fn(bucket.bucket_id)
                self.buckets_acked.append(bucket.bucket_id)
            for pair in owned_pairs:
                yield pair

        if not saw_end:
            raise StreamingIngestError(
                "streaming weight ingest ended without explicit END_OF_STREAM marker"
            )
        target_expected = (
            self._expected_keys if self._expected_keys is not None else eos_expected
        )
        if self._require_expected_keys and target_expected is None:
            raise StreamingIngestError(
                "streaming weight ingest missing required expected_keys inventory"
            )
        if target_expected is not None and seen != target_expected:
            missing = sorted(target_expected - seen)[:5]
            extra = sorted(seen - target_expected)[:5]
            raise StreamingIngestError(
                f"streaming weight ingest key mismatch: missing={missing}, extra={extra}"
            )
        if (
            self._expected_keys is not None
            and eos_expected is not None
            and eos_expected != self._expected_keys
        ):
            raise StreamingIngestError(
                "producer END_OF_STREAM expected_keys disagreed with daemon inventory"
            )
        self.completed = True


def snapshot_model_plain_scalars(model: nn.Module) -> Dict[Tuple[str, str], Any]:
    """Snapshot every plain scalar attribute (int/float/bool/str/None) across
    all modules on ``model`` BEFORE ``load_weights_and_postprocess()`` so
    ``build_direct_vmm_manifest()`` detects any scalar mutated from its
    construction default (even when absent from ``v0.ops``). Excludes PyTorch
    internal/mode fields such as ``training``."""
    _SKIP_FIELDS = {"training"}
    snap: Dict[Tuple[str, str], Any] = {}
    for mod_name, mod in model.named_modules(remove_duplicate=False):
        for k, v in vars(mod).items():
            if k.startswith("_") or k in _SKIP_FIELDS:
                continue
            if isinstance(v, (int, float, bool, str)) or v is None:
                snap[(mod_name, k)] = v
    return snap


def build_direct_vmm_manifest(
    template_manifest: SnapshotManifest,
    rw_storages: Dict[str, torch.Tensor],
    model: nn.Module,
    *,
    new_version: str,
    built_objects: Sequence[Any] = (),
    pre_load_scalars: Optional[Dict[Tuple[str, str], Any]] = None,
) -> SnapshotManifest:
    """Verify via full ``load_diff.check_install(..., verify_digests=False)`` +
    exact RW VMM pointer checks that ``model`` retained EVERY view, shape,
    stride, registration, alias place, local tensor, and plain op after
    direct-to-VMM ``load_weights_and_postprocess()``, recompute BLAKE3-256
    digests directly over the populated VMM pages, and emit an updated
    ``SnapshotManifest`` with identical ``layout_digest`` and ZERO repack copy."""
    from .load_diff import check_install, storage_digests
    from .load_diff_format import StorageEntry, dtype_name, encode_manifest
    from .schema import StorageMeta
    from .validator import update_attestation_for_eplb

    if not template_manifest.load_diff:
        raise HotswapIncompatibleError(
            "direct-VMM ingest requires a template manifest with load_diff"
        )
    old_m: Manifest = decode_manifest(template_manifest.load_diff)

    device = torch.device("cpu")
    for st_t in rw_storages.values():
        if st_t.device.type != "cpu":
            device = st_t.device
            break

    # 1. Verify EVERY TensorEntry at entry.home matches exact dtype, shape,
    #    stride, AND exact RW VMM storage base + byte offset!
    modules: Dict[str, nn.Module] = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        modules.setdefault(name, mod)
    live_home_tensors: List[torch.Tensor] = []
    for entry in old_m.tensors:
        path = decode_path(entry.home)
        try:
            live_t = resolve_path(modules, path)
        except (KeyError, IndexError, AttributeError, TypeError) as exc:
            raise HotswapIncompatibleError(
                f"direct-VMM missing tensor at {path!r}: {exc}"
            ) from exc
        if not isinstance(live_t, torch.Tensor):
            raise HotswapIncompatibleError(
                f"direct-VMM path {path!r} is not a Tensor"
            )
        if (
            dtype_name(live_t.dtype) != entry.dtype
            or list(live_t.shape) != list(entry.shape)
            or list(live_t.stride()) != list(entry.stride)
        ):
            raise HotswapIncompatibleError(
                f"direct-VMM view drift at {path!r}: "
                f"got {dtype_name(live_t.dtype)} {list(live_t.shape)} {list(live_t.stride())}, "
                f"want {entry.dtype} {entry.shape} {entry.stride}"
            )
        st_entry = old_m.storages[entry.sid]
        if st_entry.nbytes > 0:
            expected_t = rw_storages.get(str(entry.sid))
            if expected_t is None:
                raise HotswapIncompatibleError(
                    f"direct-VMM missing RW storage {entry.sid}"
                )
            expected_ptr = expected_t.untyped_storage().data_ptr() + entry.offset
            actual_ptr = (
                live_t.untyped_storage().data_ptr()
                + live_t.storage_offset() * live_t.element_size()
            )
            if actual_ptr != expected_ptr:
                raise HotswapIncompatibleError(
                    f"direct-VMM path {path!r} reallocated outside VMM VA "
                    f"(actual={hex(actual_ptr)}, expected={hex(expected_ptr)})"
                )
        live_home_tensors.append(live_t)

    # 2. Run full load_diff.check_install(..., verify_digests=False) to prove
    #    EVERY registration, places alias, local tensor, and plain op in model
    #    matches old_m with zero drift!
    try:
        check_install(
            model,
            old_m,
            live_home_tensors,
            device,
            built_objects,
            verify_digests=False,
        )
    except Exception as exc:
        raise HotswapIncompatibleError(
            f"direct-VMM post-load structural/view verification failed: {exc}"
        ) from exc

    # 2b. Verify no plain scalar attribute drifted from its v0/construction
    #     value during load_weights_and_postprocess() (catches e.g. k_scale
    #     mutating from construction default 1.0 -> 0.25 when absent in v0.ops).
    if pre_load_scalars is not None:
        post_scalars = snapshot_model_plain_scalars(model)
        if post_scalars != pre_load_scalars:
            changed_keys = sorted(
                k
                for k in (pre_load_scalars.keys() | post_scalars.keys())
                if pre_load_scalars.get(k) != post_scalars.get(k)
            )[:5]
            raise HotswapIncompatibleError(
                f"direct-VMM plain scalar attribute(s) changed during load: {changed_keys}"
            )

    # 3. Recompute BLAKE3-256 digests directly over the populated RW VMM pages.
    ordered_names = [
        str(sid)
        for sid, st_e in enumerate(old_m.storages)
        if st_e.nbytes > 0 and str(sid) in rw_storages
    ]
    raw_digests = storage_digests([rw_storages[n] for n in ordered_names])
    digest_by_name = dict(zip(ordered_names, raw_digests))

    new_m_storages: List[StorageEntry] = []
    for sid, st_e in enumerate(old_m.storages):
        s_name = str(sid)
        if s_name in digest_by_name:
            new_m_storages.append(
                StorageEntry(
                    nbytes=st_e.nbytes,
                    where=st_e.where,
                    digest=digest_by_name[s_name],
                )
            )
        else:
            new_m_storages.append(st_e)

    new_m = msgspec.structs.replace(old_m, storages=new_m_storages)
    new_load_diff = encode_manifest(new_m)
    decode_manifest(new_load_diff)

    new_metas: Dict[str, StorageMeta] = {}
    for name, meta in template_manifest.storages.items():
        if name in digest_by_name:
            new_metas[name] = msgspec.structs.replace(
                meta, digest=f"blake3:{digest_by_name[name].hex()}"
            )
        else:
            new_metas[name] = meta

    new_source = dict(template_manifest.source)
    new_source.pop("eplb_rebalance", None)
    new_source.pop("rebalance_parent_version", None)
    new_source["direct_vmm_ingest"] = True

    new_attestation = update_attestation_for_eplb(
        attestation=template_manifest.attestation,
        updated_digests=digest_by_name,
        new_expert_map_metadata=None,
    )
    return SnapshotManifest(
        version=new_version,
        spec_digest=template_manifest.spec_digest,
        policy_digest=template_manifest.policy_digest,
        source=new_source,
        storages=new_metas,
        load_diff=new_load_diff,
        attestation=new_attestation,
    )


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
                    # Store a detached summary exception (no live traceback frames)
                    # so failed jobs never retain GPU tensor/storage references in
                    # _ingest_futures across retries.
                    summary = RuntimeError(f"{type(exc).__name__}: {exc}")
                    job.future.set_exception(summary)
            else:
                if not job.future.done():
                    job.future.set_result(result)
            finally:
                with self._lock:
                    self._in_flight_op_id = None
                job = None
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
    preserve_kv_eplb: bool = False,
    on_v1_consensus: Optional[Callable[[bool], None]] = None,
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
    v1_proposal = (
        op_id,
        tuple(sorted(target_versions.items())),
        bool(need_graph_recapture),
        bool(preserve_kv_eplb),
    )
    v1_ok, v1_proposals, v1_err = vote_fn("hotswap_v1", v1_proposal, preflight_error)
    if v1_ok:
        # Check all ranks agreed on exact (op_id, target_versions);
        # recapture is OR'd; KV preservation is AND'd so every rank makes the
        # exact same KV flush vs preserve decision!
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
    all_preserve_kv = all(
        bool(p[3]) if len(p) >= 4 else False for p in v1_proposals
    )
    if on_v1_consensus is not None:
        on_v1_consensus(all_preserve_kv)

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
