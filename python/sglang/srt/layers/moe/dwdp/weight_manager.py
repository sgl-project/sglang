# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""N-slot buffered async prefetch of peer expert weights into the composite VA."""

from __future__ import annotations

import bisect
import logging
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.moe.dwdp.layout import PeerRanges
from sglang.srt.layers.moe.dwdp.schedule import (
    DEFAULT_PREFETCH_DEPTH,
    PrefetchCopyOp,
    build_layer_prefetch_plan,
    compute_slice_experts,
)
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)


class DWDPWeightManager:
    def __init__(
        self,
        weight_buffer: WeightBuffer,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        peer_ranges: PeerRanges,
        moe_layer_indices: List[int],
        weight_names: List[str],
        dwdp_rank: int,
        dwdp_size: int,
        transport=None,
        *,
        prefetch_depth: Optional[int] = None,
        prefetch_slice_bytes: int = 0,
        prefetch_slice_experts: int = 0,
    ) -> None:
        self._weight_buffer = weight_buffer
        self._peer_views = peer_views
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._layer_to_pos: Dict[int, int] = {
            li: idx for idx, li in enumerate(self._moe_layer_indices)
        }
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        # transport handles underpin the VA mappings; must outlive this manager
        self._transport = transport

        buf_slots = getattr(weight_buffer, "num_slots", DEFAULT_PREFETCH_DEPTH)
        depth = buf_slots if prefetch_depth is None else prefetch_depth
        if depth < 2 or depth > buf_slots:
            raise ValueError(
                f"prefetch_depth ({depth}) must satisfy 2 <= prefetch_depth <= num_slots ({buf_slots})"
            )
        if prefetch_slice_bytes < 0:
            raise ValueError(
                f"prefetch_slice_bytes must be >= 0, got {prefetch_slice_bytes}"
            )
        if prefetch_slice_experts < 0:
            raise ValueError(
                f"prefetch_slice_experts must be >= 0, got {prefetch_slice_experts}"
            )
        self._num_slots = buf_slots
        self._prefetch_depth = depth
        self._prefetch_slice_bytes = prefetch_slice_bytes
        self._prefetch_slice_experts = prefetch_slice_experts

        device = torch.device("cuda", weight_buffer.device_id)
        self._copy_stream = torch.cuda.Stream(device=device)

        self._prefetch_events: List[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(self._num_slots)
        ]
        self._consume_events: List[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(self._num_slots)
        ]
        # Track which layer is currently loaded in each rotating buffer slot.
        self._slot_resident_layer: List[Optional[int]] = [None] * self._num_slots

        # pre-record consume events so the first prefetch doesn't stall
        current = torch.cuda.current_stream(device)
        for ev in self._consume_events:
            ev.record(current)

        # Precompute rotated, optionally sliced copy plans and bind tensor views once.
        self._copy_ops: Dict[int, List[PrefetchCopyOp]] = {}
        self._copy_plans: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self._build_copy_plans()

        logger.debug(
            "WeightManager rank=%d/%d, %d MoE layers, depth=%d, weights=%s",
            dwdp_rank,
            dwdp_size,
            len(self._moe_layer_indices),
            self._prefetch_depth,
            self._weight_names,
        )

    def _build_copy_plans(self) -> None:
        for layer_idx in self._moe_layer_indices:
            remote_slices_by_weight: Dict[str, List[Tuple[torch.Tensor, int, int]]] = {}
            slice_experts_by_weight: Dict[str, int] = {}
            remote_expert_ranges: Optional[List[Tuple[int, int]]] = None
            first_weight_name: Optional[str] = None

            for name in self._weight_names:
                slices = self._weight_buffer.get_remote_slices(layer_idx, name)
                remote_slices_by_weight[name] = slices
                weight_ranges = [(s, e) for _, s, e in slices]
                if remote_expert_ranges is None:
                    remote_expert_ranges = weight_ranges
                    first_weight_name = name
                elif sorted(weight_ranges) != sorted(remote_expert_ranges):
                    raise ValueError(
                        f"Mismatched remote expert ranges for layer {layer_idx}: "
                        f"weight {first_weight_name!r} has {remote_expert_ranges}, "
                        f"weight {name!r} has {weight_ranges}"
                    )

                if self._prefetch_slice_experts > 0 or self._prefetch_slice_bytes > 0:
                    expert_bytes = self._expert_bytes_for(layer_idx, name)
                    slice_experts_by_weight[name] = compute_slice_experts(
                        expert_bytes=expert_bytes,
                        slice_bytes=self._prefetch_slice_bytes,
                        slice_experts=self._prefetch_slice_experts,
                    )

            ops = build_layer_prefetch_plan(
                layer_idx=layer_idx,
                dwdp_rank=self._dwdp_rank,
                dwdp_size=self._dwdp_size,
                weight_names=self._weight_names,
                remote_expert_ranges=remote_expert_ranges or [],
                peer_ranges=self._peer_ranges,
                slice_experts_by_weight=slice_experts_by_weight,
            )
            self._copy_ops[layer_idx] = ops
            self._copy_plans[layer_idx] = self._bind_copy_ops(
                ops, remote_slices_by_weight
            )

    def _expert_bytes_for(self, layer_idx: int, name: str) -> int:
        get_layout = getattr(self._weight_buffer, "get_layout", None)
        if get_layout is not None:
            layout = get_layout(layer_idx, name)
            if layout is not None and layout.expert_bytes > 0:
                return int(layout.expert_bytes)
        for peer_rank in range(self._dwdp_size):
            if peer_rank == self._dwdp_rank:
                continue
            view = self._peer_views.get((peer_rank, layer_idx, name))
            if view is not None and view.shape[0] > 0:
                return int(view[0].numel() * view.element_size())
        return 1

    def _bind_copy_ops(
        self,
        ops: List[PrefetchCopyOp],
        remote_slices_by_weight: Dict[str, List[Tuple[torch.Tensor, int, int]]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        bound: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for op in ops:
            dst_view = None
            op_end = op.dst_expert_start + op.num_experts
            for dst_slice, seg_start, seg_end in remote_slices_by_weight[
                op.weight_name
            ]:
                if seg_start <= op.dst_expert_start and op_end <= seg_end:
                    off = op.dst_expert_start - seg_start
                    dst_view = dst_slice[off : off + op.num_experts]
                    break
            if dst_view is None:
                raise RuntimeError(
                    f"DWDP copy op {op} falls outside WeightBuffer remote slices"
                )
            src = self._peer_views[(op.peer_rank, op.layer_idx, op.weight_name)]
            src_view = src[op.src_expert_offset : op.src_expert_offset + op.num_experts]
            bound.append((dst_view, src_view))
        return bound

    @property
    def weight_buffer(self) -> WeightBuffer:
        return self._weight_buffer

    @property
    def prefetch_depth(self) -> int:
        return self._prefetch_depth

    def get_copy_ops(self, layer_idx: int) -> List[PrefetchCopyOp]:
        return list(self._copy_ops[layer_idx])

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._moe_layer_set

    def next_moe_layer(self, layer_idx: int) -> Optional[int]:
        pos = self._layer_to_pos.get(layer_idx)
        if pos is not None:
            nxt = pos + 1
            return (
                self._moe_layer_indices[nxt]
                if nxt < len(self._moe_layer_indices)
                else None
            )
        pos = bisect.bisect_right(self._moe_layer_indices, layer_idx)
        if pos < len(self._moe_layer_indices):
            return self._moe_layer_indices[pos]
        return None

    def prefetch_layer(self, layer_idx: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DWDP expert weight prefetches cannot be issued during CUDA graph capture."
            )
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        if self._slot_resident_layer[buf_idx] == layer_idx:
            # Already resident in this slot (invalidated on online weight updates).
            return

        # Invalidate before overwriting so a failed copy never leaves a stale resident tag.
        self._slot_resident_layer[buf_idx] = None
        with torch.cuda.stream(self._copy_stream):
            # WAR: wait for compute to finish reading this slot before overwriting
            self._copy_stream.wait_event(self._consume_events[buf_idx])

            for dst_view, src_view in self._copy_plans[layer_idx]:
                dst_view.copy_(src_view, non_blocking=True)

            self._prefetch_events[buf_idx].record(self._copy_stream)
        self._slot_resident_layer[buf_idx] = layer_idx

    def wait_prefetch(self, layer_idx: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DWDP expert weight prefetch synchronization cannot run during CUDA graph capture."
            )
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        if self._slot_resident_layer[buf_idx] != layer_idx:
            self.prefetch_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        compute_stream.wait_event(self._prefetch_events[buf_idx])

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DWDP expert weight prefetch synchronization cannot run during CUDA graph capture."
            )
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        self._consume_events[buf_idx].record(compute_stream)

        # Prefetch the layer `prefetch_depth` ahead; its target slot
        # `(pos + prefetch_depth) % num_slots` was already consumed at or before `pos`.
        pos = self._layer_to_pos.get(layer_idx)
        if pos is not None:
            next_pos = pos + self._prefetch_depth
            if next_pos < len(self._moe_layer_indices):
                self.prefetch_layer(self._moe_layer_indices[next_pos])

    def prefetch_first_layers(self) -> None:
        for layer_idx in self._moe_layer_indices[: self._prefetch_depth]:
            self.prefetch_layer(layer_idx)

    def _sync_streams(self) -> None:
        """Wait for any in-flight async copy (and compute) before invalidation or teardown."""
        copy_sync = getattr(self._copy_stream, "synchronize", None)
        if copy_sync is not None:
            copy_sync()
        if self._weight_buffer is not None:
            device = torch.device("cuda", self._weight_buffer.device_id)
            current = torch.cuda.current_stream(device)
            cur_sync = getattr(current, "synchronize", None)
            if cur_sync is not None:
                cur_sync()

    def invalidate_resident_slots(self) -> None:
        """Clear cached slot residency tags so subsequent prefetches reload from peers.

        Drains any in-flight prefetch copies and re-records consume fences so an
        interrupted forward pass or in-place online weight update never races with
        rotating prefetch slots.
        """
        copy_sync = getattr(self._copy_stream, "synchronize", None)
        if copy_sync is not None:
            copy_sync()
        self._slot_resident_layer = [None] * self._num_slots
        if self._weight_buffer is not None:
            device = torch.device("cuda", self._weight_buffer.device_id)
            current = torch.cuda.current_stream(device)
            for ev in self._consume_events:
                ev.record(current)

    def release(self) -> None:
        # Synchronize copy and compute streams before unmapping CUDA VMM allocations
        # so no in-flight DMA or GEMM kernel accesses freed virtual addresses.
        self._sync_streams()
        self._copy_plans.clear()
        self._copy_ops.clear()
        self._slot_resident_layer = [None] * self._num_slots
        if self._weight_buffer is not None:
            self._weight_buffer.release()
            self._weight_buffer = None
        if self._transport is not None:
            self._transport.release()
            self._transport = None
        self._peer_views.clear()
