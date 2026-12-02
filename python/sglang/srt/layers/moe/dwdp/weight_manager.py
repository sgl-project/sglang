# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Double-buffered async prefetch of peer expert weights into the composite VA."""

from __future__ import annotations

import bisect
import logging
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.dwdp.layout import PeerRanges
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)

_MAX_GATHER_OPS = 128
# Matches kDwdpTmaStages (4) * kDwdpTmaTileBytes (48 KiB) in dwdp_fabric_gather.cuh.
_TMA_SMEM_BYTES = 4 * 48 * 1024


def _resolve_gather_config(num_ops: int, all_16b_aligned: bool):
    """Pick DWDP transfer backend: SM TMA gather (default on SM90+), vector, or CE."""
    req = envs.SGLANG_DWDP_COPY_MODE.get().strip().lower()
    ctas = envs.SGLANG_DWDP_GATHER_CTAS.get()
    if req == "ce" or num_ops == 0 or num_ops > _MAX_GATHER_OPS or not all_16b_aligned:
        return None, ctas
    try:
        from sglang.kernels.arch import current_arch
        from sglang.kernels.ops.communication.dwdp_fabric_gather import DwdpGatherMode

        arch = current_arch()
        if (
            req == "tma"
            and arch.is_sm_at_least(9)
            and arch.smem_per_block_optin >= _TMA_SMEM_BYTES
        ):
            return DwdpGatherMode.TMA, ctas
        if req in ("vector", "tma"):
            return DwdpGatherMode.VECTOR, ctas
    except Exception as exc:
        logger.warning(
            "DWDP SM fabric gather unavailable (%s); falling back to CE", exc
        )
    return None, ctas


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
    ) -> None:
        self._weight_buffer = weight_buffer
        self._peer_views = peer_views
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        # transport handles underpin the VA mappings; must outlive this manager
        self._transport = transport

        device = torch.device("cuda", weight_buffer.device_id)
        num_streams = 2 if dwdp_size >= 4 else 1
        self._copy_streams: List[torch.cuda.Stream] = [
            torch.cuda.Stream(device=device) for _ in range(num_streams)
        ]

        self._prefetch_events: List[List[torch.cuda.Event]] = [
            [torch.cuda.Event() for _ in range(num_streams)] for _ in range(2)
        ]
        self._consume_events: List[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(2)
        ]

        # pre-record consume events so the first prefetch doesn't stall
        current = torch.cuda.current_stream(device)
        for ev in self._consume_events:
            ev.record(current)

        # Precompute rotated per-peer direct CUDA driver copy descriptors per layer
        # AND flat CPU int64 descriptor tensors for the SM fabric gather kernel.
        self._rotated_peers = [
            (dwdp_rank + step) % dwdp_size for step in range(1, dwdp_size)
        ]
        self._copy_ops: Dict[int, List[List[Tuple[int, int, int]]]] = {}
        self._gather_tensors: Dict[
            int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        all_16b = True
        for li in self._moe_layer_indices:
            per_peer: List[List[Tuple[int, int, int]]] = []
            dst_list: List[int] = []
            src_list: List[int] = []
            len_list: List[int] = []
            for peer_rank in self._rotated_peers:
                ps, pe = peer_ranges[peer_rank]
                ops: List[Tuple[int, int, int]] = []
                for name in self._weight_names:
                    full_t = weight_buffer.get_full_tensor(li, name)
                    src_t = peer_views[(peer_rank, li, name)]
                    dst_slice = full_t[ps:pe]
                    nbytes = dst_slice.numel() * dst_slice.element_size()
                    dp = dst_slice.data_ptr()
                    sp = src_t.data_ptr()
                    ops.append((dp, sp, nbytes))
                    if (dp | sp | nbytes) & 15:
                        all_16b = False
                per_peer.append(ops)
            # Order gather ops by (rotated_peer, weight) so each peer is an exact
            # 1/(N-1) contiguous slice of total_tiles across the CTA grid.
            for peer_ops in per_peer:
                for dp, sp, nb in peer_ops:
                    dst_list.append(dp)
                    src_list.append(sp)
                    len_list.append(nb)
            self._copy_ops[li] = per_peer
            self._gather_tensors[li] = (
                torch.tensor(dst_list, dtype=torch.int64, device="cpu"),
                torch.tensor(src_list, dtype=torch.int64, device="cpu"),
                torch.tensor(len_list, dtype=torch.int64, device="cpu"),
            )

        num_ops = len(self._rotated_peers) * len(self._weight_names)
        self._gather_mode, self._gather_ctas = _resolve_gather_config(num_ops, all_16b)
        if self._gather_mode is not None:
            # SM fabric gather runs as one kernel launch on a single stream.
            self._copy_streams = self._copy_streams[:1]
            self._prefetch_events = [[ev[0]] for ev in self._prefetch_events]

        logger.info(
            f"DWDP WeightManager rank={dwdp_rank}/{dwdp_size}, "
            f"{len(moe_layer_indices)} MoE layers, weights={weight_names}, "
            f"mode={self._gather_mode.name if self._gather_mode is not None else 'CE'}, "
            f"ctas={self._gather_ctas if self._gather_mode is not None else 0}, "
            f"copy_streams={len(self._copy_streams)}"
        )

    @property
    def weight_buffer(self) -> WeightBuffer:
        return self._weight_buffer

    @property
    def copy_stream(self) -> torch.cuda.Stream:
        return self._copy_streams[0]

    @property
    def gather_mode(self):
        return self._gather_mode

    @property
    def gather_ctas(self) -> int:
        return self._gather_ctas

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._moe_layer_set

    def next_moe_layer(self, layer_idx: int) -> Optional[int]:
        pos = bisect.bisect_right(self._moe_layer_indices, layer_idx)
        if pos < len(self._moe_layer_indices):
            return self._moe_layer_indices[pos]
        return None

    def first_moe_layer(self) -> int:
        return self._moe_layer_indices[0]

    def prefetch_layer(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        consume_ev = self._consume_events[buf_idx]
        streams = self._copy_streams

        if self._gather_mode is not None:
            from sglang.kernels.ops.communication.dwdp_fabric_gather import (
                dwdp_fabric_gather,
            )

            s = streams[0]
            s.wait_event(consume_ev)
            dst_ptrs, src_ptrs, nbytes = self._gather_tensors[layer_idx]
            dwdp_fabric_gather(
                dst_ptrs,
                src_ptrs,
                nbytes,
                num_ctas=self._gather_ctas,
                device_id=self._weight_buffer.device_id,
                stream=s,
                mode=self._gather_mode,
            )
            self._prefetch_events[buf_idx][0].record(s)
            return

        from cuda.bindings import driver as drv

        from sglang.srt.utils.cuda_vmm_utils import check_drv

        n_streams = len(streams)
        for s in streams:
            s.wait_event(consume_ev)

        handles = tuple(s.cuda_stream for s in streams)
        for peer_idx, ops in enumerate(self._copy_ops[layer_idx]):
            h = handles[peer_idx % n_streams]
            for dst_ptr, src_ptr, nbytes in ops:
                check_drv(
                    drv.cuMemcpyDtoDAsync(dst_ptr, src_ptr, nbytes, h),
                    "cuMemcpyDtoDAsync",
                )

        for s, ev in zip(streams, self._prefetch_events[buf_idx]):
            ev.record(s)

    def wait_prefetch(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        for ev in self._prefetch_events[buf_idx]:
            compute_stream.wait_event(ev)

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        self._consume_events[buf_idx].record(compute_stream)

        # prefetch the layer 2 ahead — it reuses the same buffer slot
        next_layer = self.next_moe_layer(layer_idx)
        if next_layer is not None:
            next_next = self.next_moe_layer(next_layer)
            if next_next is not None:
                self.prefetch_layer(next_next)

    def prefetch_first_layers(self) -> None:
        if len(self._moe_layer_indices) >= 1:
            self.prefetch_layer(self._moe_layer_indices[0])
        if len(self._moe_layer_indices) >= 2:
            self.prefetch_layer(self._moe_layer_indices[1])

    def release(self) -> None:
        if self._weight_buffer is not None:
            self._weight_buffer.release()
            self._weight_buffer = None
        if self._transport is not None:
            self._transport.release()
            self._transport = None
        self._peer_views.clear()
