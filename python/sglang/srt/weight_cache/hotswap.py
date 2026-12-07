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


def _changed_op_paths(
    old_ops: Sequence[list], new_ops: Sequence[list]
) -> Tuple[Set[tuple], List[list]]:
    """Return ``(changed_paths, changed_ops)`` containing ONLY ops whose
    encoded sequence for a path differs between ``old_ops`` and ``new_ops``.
    Unchanged structural ops (e.g. Mamba/hybrid module refs) are never touched."""
    old_by_path: Dict[tuple, List[list]] = {}
    for op in old_ops:
        old_by_path.setdefault(decode_path(op[1]), []).append(op)
    new_by_path: Dict[tuple, List[list]] = {}
    for op in new_ops:
        new_by_path.setdefault(decode_path(op[1]), []).append(op)

    changed_paths: Set[tuple] = set()
    changed_ops: List[list] = []
    for path in old_by_path.keys() | new_by_path.keys():
        o_list = old_by_path.get(path, [])
        n_list = new_by_path.get(path, [])
        if msgspec.msgpack.encode(o_list) != msgspec.msgpack.encode(n_list):
            changed_paths.add(path)
            changed_ops.extend(o_list)
            changed_ops.extend(n_list)
    return changed_paths, changed_ops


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

    changed_paths, changed_ops = _changed_op_paths(old_m.ops, new_m.ops)
    ops_changed = bool(changed_paths)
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
        changed_paths, changed_ops = _changed_op_paths(old_ops, new_m.ops)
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

    # First revert ONLY changed paths modified by old_manifest.ops back to their
    # construction baseline so unchanged structural ops are never disturbed.
    if old_ops:
        reverted: Set[tuple] = set()
        for op in reversed(old_ops):
            path = decode_path(op[1])
            if path not in changed_paths or path in reverted:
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
        has_cutedsl_scales = (
            getattr(module, "_cutedsl_scales", None) is not None
            or getattr(module, "_cutedsl_input_scale", None) is not None
        )
        if has_cutedsl_scales:
            if getattr(module, "_cutedsl_wrapper", None) is None:
                return (
                    f"module {name!r} holds CuTe-DSL derived weight scales "
                    "(_cutedsl_scales) without an initialized _cutedsl_wrapper "
                    "or refresh hook"
                )
        elif getattr(module, "use_flashinfer_cutedsl_moe", False) and (
            getattr(module, "_cutedsl_wrapper", None) is None
        ):
            # Lazy CuTe-DSL wrapper not yet initialized: no derived scales exist yet,
            # safe to hot-swap because first forward will derive scales from new weights.
            pass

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
    modules: Dict[str, nn.Module], path: tuple, live_t: torch.Tensor
) -> bool:
    """True when ``path`` is ``<parent>.(q_b_proj|q_proj).weight`` whose storage
    was intentionally aliased onto ``parent.q_b_proj_qrep_weight`` by
    ``ModelRunner._prepare_replicated_q_proj()``."""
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
    if not isinstance(qrep, torch.Tensor):
        return False
    return live_t.untyped_storage().data_ptr() == qrep.untyped_storage().data_ptr()


def refresh_hotswap_derived_caches(
    model: nn.Module,
    *,
    storages: Optional[Dict[str, torch.Tensor]] = None,
    manifest: Optional[SnapshotManifest] = None,
    dcp_group: Optional[Any] = None,
) -> Dict[str, int]:
    """Refresh derived weight caches IN PLACE after Vote 2 (safe for cross-rank
    collectives; preserves all captured CUDA Graph tensor pointers):

    1. Custom ``module.refresh_weights_after_hotswap()`` hooks.
    2. FlashInfer CuTe-DSL MoE ``_cutedsl_scales`` / ``_cutedsl_input_scale``
       via ``refresh_cutedsl_standard_scales_for_weight_update(module)``.
    3. DeepSeek MLA DCP ``--dcp-replicate-q-proj`` full-head buffers
       (``q_b_proj_qrep_weight``, ``w_kc_qrep``, ``w_vc_qrep``) via
       ``dcp_group.all_gather`` reading fresh rank-local ``qp.weight`` bytes
       directly from the remapped VMM ``storages`` and copying in place.
    """
    counts = {"custom": 0, "cutedsl": 0, "dcp_qrep": 0}

    # 1. Custom module hooks + 2. CuTe-DSL in-place scale refresh
    cutedsl_modules: List[nn.Module] = []
    dcp_modules: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        refresh_fn = getattr(module, "refresh_weights_after_hotswap", None)
        if callable(refresh_fn):
            refresh_fn()
            counts["custom"] += 1
            continue
        if (
            getattr(module, "_cutedsl_scales", None) is not None
            and getattr(module, "_cutedsl_wrapper", None) is not None
        ):
            cutedsl_modules.append(module)
        if getattr(module, "q_b_proj_qrep_weight", None) is not None and (
            getattr(module, "q_b_proj", None) is not None
            or getattr(module, "q_proj", None) is not None
        ):
            dcp_modules.append((name, module))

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

    # 3. DCP --dcp-replicate-q-proj cross-rank in-place refresh
    if dcp_modules:
        if dcp_group is None:
            from sglang.srt.runtime_context import get_parallel

            dcp_group = get_parallel().dcp_group
        if dcp_group is None or getattr(dcp_group, "world_size", 1) <= 1:
            return counts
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
                    entry_by_path[(reg.module, ("p", item.name))] = decoded.tensors[
                        item.tid
                    ]
        for place in decoded.places:
            entry_by_path[decode_path(place.path)] = decoded.tensors[place.tid]

        fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)

        def _absorb_16bit(w: Optional[torch.Tensor], w_scale) -> Optional[torch.Tensor]:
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

        with torch.no_grad():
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
                )
                gathered_q = dcp_group.all_gather(fresh_local.contiguous(), dim=0)
                m.q_b_proj_qrep_weight.copy_(gathered_q)

                if getattr(m, "w_kc_qrep", None) is not None:
                    w_kc = _absorb_16bit(getattr(m, "w_kc", None), getattr(m, "w_scale", 1.0))
                    if w_kc is None:
                        raise RuntimeError(
                            f"[hotswap] DCP q_rep refresh: unsupported w_kc on {mod_name!r}"
                        )
                    m.w_kc_qrep.copy_(dcp_group.all_gather(w_kc, dim=0))

                if getattr(m, "w_vc_qrep", None) is not None:
                    w_vc = _absorb_16bit(getattr(m, "w_vc", None), getattr(m, "w_scale", 1.0))
                    if w_vc is None:
                        raise RuntimeError(
                            f"[hotswap] DCP q_rep refresh: unsupported w_vc on {mod_name!r}"
                        )
                    m.w_vc_qrep.copy_(dcp_group.all_gather(w_vc, dim=0))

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
                if _is_dcp_rebound_q_proj_weight(modules, path, live_t):
                    return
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
        sync_fn: Optional[Callable[[], None]] = None,
        require_unique_keys: bool = True,
        require_expected_keys: bool = True,
        expected_keys: Optional[Sequence[str]] = None,
    ) -> None:
        if not clone_to_daemon:
            raise ValueError(
                "StreamingWeightReceiver requires clone_to_daemon=True so "
                "deferred-read model loaders (e.g. dict(weights)) cannot read "
                "reused producer staging buffers after BUCKET_ACK"
            )
        self._source = source
        self._ack_fn = ack_fn
        self._sync_fn = sync_fn
        self._require_unique_keys = require_unique_keys
        self._require_expected_keys = require_expected_keys
        self._expected_keys: Optional[Set[str]] = (
            set(expected_keys) if expected_keys is not None else None
        )
        self.received_keys: List[str] = []
        self.completed: bool = False
        self.buckets_acked: List[int] = []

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
                owned_pairs.append((name, tensor.detach().clone()))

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
