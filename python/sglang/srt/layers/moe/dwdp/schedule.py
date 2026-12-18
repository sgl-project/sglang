"""Contention-free rotated round-robin prefetch scheduling for sparse MoE DWDP.

Without peer rotation, every DWDP rank copies remote expert weights in ascending
expert-ID order, causing ranks 1..N-1 to pull from rank 0's copy engine simultaneously
(N-to-1 incast contention), then from rank 1, and so on.

This module precomputes deterministic per-layer copy schedules that:
1. Rotate each rank's peer visitation order as ``(dwdp_rank + step) % dwdp_size`` for
   ``step = 1 .. dwdp_size - 1`` so that across all ranks in any synchronized round,
   each source peer serves at most one reader (fan-in == 1).
2. Optionally split peer transfers into fixed-size expert slices and interleave them
   round-robin across the rotated peer ring to spread NVLink egress load smoothly even
   when DP-attention ranks enter layers at skewed times.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

DEFAULT_PREFETCH_DEPTH = 2

PeerRanges = Sequence[Tuple[int, int]]


class PrefetchCopyOp(NamedTuple):
    """One contiguous remote expert slice copy for a single (layer, weight)."""

    peer_rank: int
    layer_idx: int
    weight_name: str
    src_expert_offset: int
    dst_expert_start: int
    num_experts: int


def compute_slice_experts(
    *,
    expert_bytes: int,
    slice_bytes: int = 0,
    slice_experts: int = 0,
) -> int:
    """Resolve the per-slice expert count (0 means unchunked per peer segment).

    ``slice_experts`` takes precedence when positive; otherwise ``slice_bytes`` is
    converted using ``expert_bytes`` with a minimum of 1 expert per slice.
    """
    if slice_experts < 0:
        raise ValueError(f"slice_experts must be >= 0, got {slice_experts}")
    if slice_bytes < 0:
        raise ValueError(f"slice_bytes must be >= 0, got {slice_bytes}")
    if slice_experts > 0:
        return slice_experts
    if slice_bytes > 0:
        if expert_bytes <= 0:
            raise ValueError(f"expert_bytes must be > 0, got {expert_bytes}")
        return max(1, slice_bytes // expert_bytes)
    return 0


def rotated_peer_order(dwdp_rank: int, dwdp_size: int) -> List[int]:
    """Return the contention-free rotated order of remote peers for ``dwdp_rank``."""
    if dwdp_size < 2:
        raise ValueError(f"dwdp_size must be >= 2, got {dwdp_size}")
    if not 0 <= dwdp_rank < dwdp_size:
        raise ValueError(f"dwdp_rank ({dwdp_rank}) must be in [0, {dwdp_size})")
    return [(dwdp_rank + step) % dwdp_size for step in range(1, dwdp_size)]


def _lookup_remote_owner(
    expert_id: int,
    peer_ranges: PeerRanges,
    dwdp_rank: int,
) -> int:
    """Return a remote peer owning ``expert_id`` (preferring rotated peer order)."""
    n = len(peer_ranges)
    for step in range(1, n):
        peer = (dwdp_rank + step) % n
        start, end = peer_ranges[peer]
        if start <= expert_id < end:
            return peer
    raise ValueError(
        f"expert_id={expert_id} not owned by any remote peer of rank={dwdp_rank} "
        f"in peer_ranges={list(peer_ranges)}"
    )


def build_layer_prefetch_plan(
    *,
    layer_idx: int,
    dwdp_rank: int,
    dwdp_size: int,
    weight_names: Sequence[str],
    remote_expert_ranges: Sequence[Tuple[int, int]],
    peer_ranges: PeerRanges,
    slice_experts_by_weight: Optional[Mapping[str, int]] = None,
) -> List[PrefetchCopyOp]:
    """Build a deterministic, contention-free copy schedule for one MoE layer.

    Every expert in ``remote_expert_ranges`` is scheduled exactly once per weight in
    ``weight_names``. Peers are visited in rotated ring order
    ``(dwdp_rank + 1) % dwdp_size, ..., (dwdp_rank + dwdp_size - 1) % dwdp_size``.
    When any weight specifies a positive slice size in ``slice_experts_by_weight``,
    chunks are interleaved round-robin across the rotated peers.
    """
    if len(peer_ranges) != dwdp_size:
        raise ValueError(
            f"len(peer_ranges) ({len(peer_ranges)}) must equal dwdp_size ({dwdp_size})"
        )

    peer_order = rotated_peer_order(dwdp_rank, dwdp_size)
    segments_by_peer: Dict[int, List[Tuple[int, int, int]]] = {
        p: [] for p in peer_order
    }

    validated_ranges: List[Tuple[int, int]] = []
    for seg_start, seg_end in remote_expert_ranges:
        if seg_start < 0 or seg_start > seg_end:
            raise ValueError(f"Invalid remote expert range [{seg_start}, {seg_end})")
        if seg_start < seg_end:
            validated_ranges.append((seg_start, seg_end))

    validated_ranges.sort()
    for prev, curr in zip(validated_ranges, validated_ranges[1:]):
        if prev[1] > curr[0]:
            raise ValueError(f"Overlapping remote expert ranges {prev} and {curr}")

    for seg_start, seg_end in validated_ranges:
        cursor = seg_start
        while cursor < seg_end:
            peer_rank = _lookup_remote_owner(cursor, peer_ranges, dwdp_rank)
            peer_start, peer_end = peer_ranges[peer_rank]
            chunk_end = min(seg_end, peer_end)
            count = chunk_end - cursor
            segments_by_peer[peer_rank].append((cursor - peer_start, cursor, count))
            cursor = chunk_end

    slice_map = slice_experts_by_weight or {}
    any_sliced = any(slice_map.get(name, 0) > 0 for name in weight_names)

    peer_queues: List[deque[PrefetchCopyOp]] = []
    for peer_rank in peer_order:
        segs = segments_by_peer[peer_rank]
        if not segs:
            continue
        q: deque[PrefetchCopyOp] = deque()
        for weight_name in weight_names:
            chunk_limit = slice_map.get(weight_name, 0)
            if chunk_limit < 0:
                raise ValueError(
                    f"slice_experts for {weight_name!r} must be >= 0, got {chunk_limit}"
                )
            for src_off, dst_start, total_count in segs:
                if chunk_limit > 0:
                    pos = 0
                    while pos < total_count:
                        n = min(chunk_limit, total_count - pos)
                        q.append(
                            PrefetchCopyOp(
                                peer_rank=peer_rank,
                                layer_idx=layer_idx,
                                weight_name=weight_name,
                                src_expert_offset=src_off + pos,
                                dst_expert_start=dst_start + pos,
                                num_experts=n,
                            )
                        )
                        pos += n
                else:
                    q.append(
                        PrefetchCopyOp(
                            peer_rank=peer_rank,
                            layer_idx=layer_idx,
                            weight_name=weight_name,
                            src_expert_offset=src_off,
                            dst_expert_start=dst_start,
                            num_experts=total_count,
                        )
                    )
        if q:
            peer_queues.append(q)

    plan: List[PrefetchCopyOp] = []
    if any_sliced:
        # Round-robin across rotated peers one fixed-size slice per turn.
        while peer_queues:
            next_queues: List[deque[PrefetchCopyOp]] = []
            for q in peer_queues:
                plan.append(q.popleft())
                if q:
                    next_queues.append(q)
            peer_queues = next_queues
    else:
        # Unchunked: emit each peer's weights in rotated peer order (1-to-1 permutation).
        for q in peer_queues:
            plan.extend(q)

    return plan
