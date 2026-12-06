# SPDX-License-Identifier: Apache-2.0
"""Dynamic EPLB chunk-isolated VMM hot-swap (Phase 2).

Provides:
- ``classify_routed_expert_storages``: identifies routed MoE expert storages
  from ``model.routed_experts_weights_of_layer`` so ``plan_vmm_pack`` strictly
  isolates ``"moe_routed"`` and ``"static"`` weights into disjoint VMM blocks.
- ``compute_eplb_rebalance_plan``: deterministic, globally consistent EP row
  migration plan (local copies + cross-EP P2P send/recv ops) touching ONLY
  changed layers' ``"moe_routed"`` allocations.
- ``execute_eplb_row_exchange``: executes local copies and cross-EP exchanges
  using explicit ``ep_rank -> global_rank`` mapping (never assuming EP == WORLD).
- ``build_rebalanced_manifest``: constructs a new ``SnapshotManifest`` updating
  only modified routed-storage BLAKE3 digests and ``Manifest.expert_map``,
  marking ``source["eplb_rebalance"] = True`` so engines can safely preserve
  KV caches and CUDA Graphs during pure expert permutation swaps.
- ``rebalance_vmm_version``: Copy-on-Write VMM rebalance reusing all unchanged
  ``"static"`` and unchanged-layer ``"moe_routed"`` physical handles zero-copy.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import msgspec
import torch
from torch import nn

from .load_diff_format import (
    ExpertMap,
    Manifest,
    StorageEntry,
    decode_manifest,
    dtype_name,
    encode_manifest,
    expert_map_digest,
    parse_dtype,
    storage_digests,
)
from .schema import SnapshotManifest, StorageMeta
from .vmm_layout import PinnedVmmLayout

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class RoutedTensorDesc:
    """View of one routed-expert weight tensor inside an exported storage."""

    storage_name: str
    byte_offset: int
    dtype: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class RoutedExpertIndex:
    """Daemon-side index of routed MoE expert storages per global layer."""

    storage_roles: Dict[str, str]  # storage_name -> "static" | "moe_routed"
    tensors_by_layer: Dict[int, Tuple[RoutedTensorDesc, ...]]

    def layer_alloc_indices(
        self, pinned: PinnedVmmLayout
    ) -> Dict[int, Tuple[int, ...]]:
        """Map ``layer_id -> sorted tuple of moe_routed VMM alloc_indices``."""
        out: Dict[int, Tuple[int, ...]] = {}
        for layer_id, descs in self.tensors_by_layer.items():
            allocs = sorted(
                {
                    int(pinned.entries[d.storage_name]["alloc_index"])
                    for d in descs
                    if d.storage_name in pinned.entries
                }
            )
            out[layer_id] = tuple(allocs)
        return out

    def alloc_storage_names(
        self, pinned: PinnedVmmLayout, alloc_indices: Sequence[int]
    ) -> List[str]:
        wanted = set(int(i) for i in alloc_indices)
        return sorted(
            name
            for name, entry in pinned.entries.items()
            if int(entry["alloc_index"]) in wanted
        )


def classify_routed_expert_storages(
    model: nn.Module,
    storages: Mapping[str, torch.Tensor],
) -> Optional[RoutedExpertIndex]:
    """Identify routed MoE expert storages on ``model`` before ``_release_model()``.

    Uses SGLang's native ``model.routed_experts_weights_of_layer`` mapping
    (which already excludes fused shared experts and router ``correction_bias``).
    Returns ``None`` if ``model`` has no routed MoE experts.
    """
    routed_map = getattr(model, "routed_experts_weights_of_layer", None)
    if not isinstance(routed_map, Mapping) or not routed_map:
        return None

    # Build lookup from (device_str, start_ptr, end_ptr) -> storage_name
    spans: List[Tuple[str, int, int, str]] = []
    for name, st_tensor in storages.items():
        st = st_tensor.untyped_storage()
        if st.nbytes() == 0:
            continue
        start = st.data_ptr()
        spans.append((str(st.device), start, start + st.nbytes(), name))

    routed_storage_names: Set[str] = set()
    tensors_by_layer: Dict[int, Tuple[RoutedTensorDesc, ...]] = {}

    for layer_id, weight_list in sorted(routed_map.items()):
        descs: List[RoutedTensorDesc] = []
        for tensor in weight_list:
            if not isinstance(tensor, torch.Tensor) or tensor.dim() < 1:
                continue
            st = tensor.untyped_storage()
            if st.nbytes() == 0:
                continue
            t_dev = str(st.device)
            t_ptr = st.data_ptr() + tensor.storage_offset() * tensor.element_size()
            matched_name: Optional[str] = None
            matched_start = 0
            for s_dev, s_start, s_end, s_name in spans:
                if s_dev == t_dev and s_start <= t_ptr < s_end:
                    matched_name = s_name
                    matched_start = s_start
                    break
            if matched_name is None:
                logger.warning(
                    "[eplb_hotswap] routed expert tensor on layer %s not found in exported storages; "
                    "disabling moe_routed VMM isolation for this model",
                    layer_id,
                )
                return None
            routed_storage_names.add(matched_name)
            descs.append(
                RoutedTensorDesc(
                    storage_name=matched_name,
                    byte_offset=t_ptr - matched_start,
                    dtype=dtype_name(tensor.dtype),
                    shape=tuple(int(v) for v in tensor.shape),
                    stride=tuple(int(v) for v in tensor.stride()),
                )
            )
        if descs:
            tensors_by_layer[int(layer_id)] = tuple(descs)

    if not routed_storage_names:
        return None

    storage_roles = {
        name: ("moe_routed" if name in routed_storage_names else "static")
        for name in storages
    }
    return RoutedExpertIndex(
        storage_roles=storage_roles,
        tensors_by_layer=tensors_by_layer,
    )


# ---------------------------------------------------------------------------
# Deterministic global EP row migration planner
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class EplbTransferOp:
    """One expert row copy/transfer for a single layer."""

    layer_id: int
    src_ep_rank: int
    src_local_slot: int
    dst_ep_rank: int
    dst_local_slot: int
    logical_expert_id: int


@dataclasses.dataclass(frozen=True)
class EplbRebalancePlan:
    """Rank-local view of a globally consistent dynamic EPLB rebalance."""

    ep_size: int
    ep_rank: int
    num_local_physical_experts: int
    changed_layers: Tuple[int, ...]
    changed_alloc_indices: Tuple[int, ...]
    local_copies: Tuple[EplbTransferOp, ...]
    send_ops: Tuple[EplbTransferOp, ...]
    recv_ops: Tuple[EplbTransferOp, ...]


def compute_eplb_rebalance_plan(
    old_rows: Sequence[Sequence[int]],
    new_rows: Sequence[Sequence[int]],
    *,
    ep_size: int,
    ep_rank: int,
    layer_to_alloc_indices: Optional[Mapping[int, Sequence[int]]] = None,
) -> EplbRebalancePlan:
    """Compute a globally consistent expert-row migration plan for ``ep_rank``.

    Every rank calls this with identical ``(old_rows, new_rows, ep_size)`` and
    independently derives the exact same source rank/slot for every destination
    slot, guaranteeing matching P2P send/recv pairs with zero extra handshake.
    """
    if ep_size <= 0 or not (0 <= ep_rank < ep_size):
        raise ValueError(f"invalid ep_rank={ep_rank} for ep_size={ep_size}")
    if len(old_rows) != len(new_rows) or not old_rows:
        raise ValueError(
            f"expert_map layer count mismatch: old={len(old_rows)}, new={len(new_rows)}"
        )
    num_phys = len(old_rows[0])
    if num_phys == 0 or num_phys % ep_size != 0:
        raise ValueError(
            f"num_physical_experts={num_phys} must be a positive multiple of ep_size={ep_size}"
        )
    local_slots = num_phys // ep_size

    changed_layers: List[int] = []
    local_copies: List[EplbTransferOp] = []
    send_ops: List[EplbTransferOp] = []
    recv_ops: List[EplbTransferOp] = []

    for layer_id, (o_row, n_row) in enumerate(zip(old_rows, new_rows)):
        if len(o_row) != num_phys or len(n_row) != num_phys:
            raise ValueError(
                f"layer {layer_id} physical slot count mismatch "
                f"(old={len(o_row)}, new={len(n_row)}, expected={num_phys})"
            )
        if list(o_row) == list(n_row):
            continue
        changed_layers.append(layer_id)

        # Index all old physical locations holding each logical expert.
        old_holders: Dict[int, List[Tuple[int, int]]] = {}
        for phys_idx, logical_id in enumerate(o_row):
            src_r = phys_idx // local_slots
            src_s = phys_idx % local_slots
            old_holders.setdefault(int(logical_id), []).append((src_r, src_s))

        # Deterministically assign a source for every destination slot globally.
        for dst_phys_idx, logical_id in enumerate(n_row):
            lid = int(logical_id)
            holders = old_holders.get(lid)
            if not holders:
                raise ValueError(
                    f"layer {layer_id}: logical expert {lid} requested in new_rows "
                    "does not exist in old_rows"
                )
            dst_r = dst_phys_idx // local_slots
            dst_s = dst_phys_idx % local_slots

            # Prefer an identical-rank local copy (exact same slot first, then any local slot)
            local_match = next(
                ((r, s) for (r, s) in holders if r == dst_r and s == dst_s), None
            )
            if local_match is None:
                local_match = next(((r, s) for (r, s) in holders if r == dst_r), None)
            src_r, src_s = local_match if local_match is not None else holders[0]

            op = EplbTransferOp(
                layer_id=layer_id,
                src_ep_rank=src_r,
                src_local_slot=src_s,
                dst_ep_rank=dst_r,
                dst_local_slot=dst_s,
                logical_expert_id=lid,
            )
            if src_r == dst_r:
                if dst_r == ep_rank:
                    local_copies.append(op)
            else:
                if src_r == ep_rank:
                    send_ops.append(op)
                if dst_r == ep_rank:
                    recv_ops.append(op)

    changed_allocs: Set[int] = set()
    if layer_to_alloc_indices is not None:
        for lid in changed_layers:
            for aidx in layer_to_alloc_indices.get(lid, ()):
                changed_allocs.add(int(aidx))

    return EplbRebalancePlan(
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_local_physical_experts=local_slots,
        changed_layers=tuple(changed_layers),
        changed_alloc_indices=tuple(sorted(changed_allocs)),
        local_copies=tuple(local_copies),
        send_ops=tuple(send_ops),
        recv_ops=tuple(recv_ops),
    )


def _tensor_view_from_storage(
    storage_u8: torch.Tensor, desc: RoutedTensorDesc
) -> torch.Tensor:
    dtype = parse_dtype(desc.dtype)
    itemsize = dtype.itemsize
    if desc.byte_offset % itemsize != 0:
        raise ValueError(
            f"routed tensor byte_offset={desc.byte_offset} not aligned to {itemsize}"
        )
    return torch.empty(0, dtype=dtype, device=storage_u8.device).set_(
        storage_u8.untyped_storage(),
        desc.byte_offset // itemsize,
        list(desc.shape),
        list(desc.stride),
    )


def _default_dist_exchange(
    sends: List[Tuple[int, torch.Tensor]],
    recvs: List[Tuple[int, torch.Tensor]],
    *,
    ep_group: Any,
    ep_rank_to_global_rank: Optional[Mapping[int, int]] = None,
) -> None:
    """Exchange contiguous expert row slices across EP ranks via batch_isend_irecv."""
    if not sends and not recvs:
        return
    import torch.distributed as dist

    def _to_global(ep_r: int) -> int:
        if ep_rank_to_global_rank is not None:
            return int(ep_rank_to_global_rank[ep_r])
        return int(ep_r)

    p2p_ops = []
    for dst_ep, tensor in sends:
        p2p_ops.append(
            dist.P2POp(dist.isend, tensor, _to_global(dst_ep), group=ep_group)
        )
    for src_ep, tensor in recvs:
        p2p_ops.append(
            dist.P2POp(dist.irecv, tensor, _to_global(src_ep), group=ep_group)
        )
    reqs = dist.batch_isend_irecv(p2p_ops)
    for req in reqs:
        req.wait()


def execute_eplb_row_exchange(
    *,
    plan: EplbRebalancePlan,
    routed_index: RoutedExpertIndex,
    src_storages: Mapping[str, torch.Tensor],
    dst_storages: Mapping[str, torch.Tensor],
    ep_group: Any = None,
    ep_rank_to_global_rank: Optional[Mapping[int, int]] = None,
    exchange_fn: Optional[
        Callable[[List[Tuple[int, torch.Tensor]], List[Tuple[int, torch.Tensor]]], None]
    ] = None,
) -> None:
    """Apply ``plan`` by copying local expert rows and exchanging cross-EP rows
    into writable ``dst_storages`` (leaving ``src_storages`` read-only)."""
    # Build views per layer
    src_views: Dict[int, List[torch.Tensor]] = {}
    dst_views: Dict[int, List[torch.Tensor]] = {}
    for layer_id in plan.changed_layers:
        descs = routed_index.tensors_by_layer.get(layer_id, ())
        src_views[layer_id] = [
            _tensor_view_from_storage(src_storages[d.storage_name], d) for d in descs
        ]
        dst_views[layer_id] = [
            _tensor_view_from_storage(dst_storages[d.storage_name], d) for d in descs
        ]

    with torch.inference_mode():
        # 1. Local copies (same rank)
        for op in plan.local_copies:
            for src_t, dst_t in zip(src_views[op.layer_id], dst_views[op.layer_id]):
                dst_t[op.dst_local_slot].copy_(src_t[op.src_local_slot])

        # 2. Cross-EP transfers (pack contiguous row slices, exchange, write into dst)
        send_bufs: List[Tuple[int, torch.Tensor]] = []
        for op in plan.send_ops:
            for src_t in src_views[op.layer_id]:
                send_bufs.append(
                    (op.dst_ep_rank, src_t[op.src_local_slot].contiguous())
                )

        recv_targets: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
        recv_bufs: List[Tuple[int, torch.Tensor]] = []
        for op in plan.recv_ops:
            for dst_t in dst_views[op.layer_id]:
                buf = torch.empty_like(dst_t[op.dst_local_slot]).contiguous()
                recv_bufs.append((op.src_ep_rank, buf))
                recv_targets.append((dst_t, op.dst_local_slot, buf))

        if send_bufs or recv_bufs:
            if exchange_fn is not None:
                exchange_fn(send_bufs, recv_bufs)
            else:
                _default_dist_exchange(
                    send_bufs,
                    recv_bufs,
                    ep_group=ep_group,
                    ep_rank_to_global_rank=ep_rank_to_global_rank,
                )
            for dst_t, dst_slot, buf in recv_targets:
                dst_t[dst_slot].copy_(buf)


def build_rebalanced_manifest(
    *,
    parent_manifest: SnapshotManifest,
    new_version: str,
    new_rows: Sequence[Sequence[int]],
    num_logical_experts: int,
    ep_size: int,
    updated_storages: Mapping[str, torch.Tensor],
) -> SnapshotManifest:
    """Build a new ``SnapshotManifest`` after Copy-on-Write EPLB row exchange.

    Reuses the exact ``load_diff`` structure/views/ops from ``parent_manifest``,
    updating ONLY:
    - ``Manifest.expert_map`` -> ``new_rows``
    - ``StorageEntry.digest`` & ``StorageMeta.digest`` for ``updated_storages``
    - ``source["eplb_rebalance"] = True``
    """
    old_m: Manifest = decode_manifest(parent_manifest.load_diff)
    names = sorted(updated_storages.keys())
    raw_digests = storage_digests([updated_storages[n] for n in names]) if names else []
    digest_by_name = dict(zip(names, raw_digests))

    new_m_storages: List[StorageEntry] = []
    for sid, entry in enumerate(old_m.storages):
        s_name = str(sid)
        if s_name in digest_by_name:
            new_m_storages.append(
                StorageEntry(
                    nbytes=entry.nbytes,
                    where=entry.where,
                    digest=digest_by_name[s_name],
                )
            )
        else:
            new_m_storages.append(entry)

    rows_list = [[int(v) for v in row] for row in new_rows]
    new_emap = ExpertMap(
        num_logical_experts=int(num_logical_experts),
        ep_size=int(ep_size),
        rows=rows_list,
        digest=expert_map_digest(rows_list),
    )
    new_m = Manifest(
        version=old_m.version,
        structure=old_m.structure,
        storages=new_m_storages,
        tensors=old_m.tensors,
        registered=old_m.registered,
        places=old_m.places,
        ops=old_m.ops,
        boundaries=old_m.boundaries,
        removed_modules=old_m.removed_modules,
        local=old_m.local,
        new_modules=old_m.new_modules,
        built=old_m.built,
        expert_map=new_emap,
    )
    new_load_diff = encode_manifest(new_m)

    new_metas: Dict[str, StorageMeta] = {}
    for name, meta in parent_manifest.storages.items():
        if name in digest_by_name:
            new_metas[name] = msgspec.structs.replace(
                meta, digest=f"blake3:{digest_by_name[name].hex()}"
            )
        else:
            new_metas[name] = meta

    new_source = dict(parent_manifest.source)
    new_source["eplb_rebalance"] = True

    return SnapshotManifest(
        version=new_version,
        spec_digest=parent_manifest.spec_digest,
        policy_digest=parent_manifest.policy_digest,
        source=new_source,
        storages=new_metas,
        load_diff=new_load_diff,
        attestation=parent_manifest.attestation,
    )
