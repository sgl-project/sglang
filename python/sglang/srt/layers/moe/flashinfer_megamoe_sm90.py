# SPDX-License-Identifier: Apache-2.0
"""SM90 (Hopper) FlashInfer MegaMoE adapter for SGLang + EvenMoE.

Bridges SGLang's ``--moe-a2a-backend flashinfer_megamoe`` (and EvenMoE L2
pipelines: ``waterfill``, ``ultraep``, ``lplb``, ``metro``) to FlashInfer's
SM90 fused all-to-all + GEMM + SwiGLU + combine kernels
(``flashinfer.megamoe``, PR #7698), supporting:

- Native FP8 128x128 block-scaled weights (``FP8_BLOCK_TILE_BYTES=16512``)
  and MXFP4 weights on single-node EP4/8 and cross-node EP16 (NCCL GIN).
- EvenMoE shared-expert routing (``waterfill``) via ``num_experts = E + ep``
  and ``num_topk = topk + 1``.
- Zero-host-sync, CUDA-Graph-safe in-kernel Dynamic EPLB weight migration via
  ``MegaMoEExpertSlots.update_slot_placement(physical_to_logical_map)`` for
  EvenMoE ``ultraep`` / ``LayerPlacementRefresher``.
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_SM90_TRANSPORTS: dict[tuple[Any, ...], Any] = {}
_SM90_SYMM_BUFFERS: dict[tuple[Any, ...], Any] = {}


@triton.jit
def _per_token_group_quant_fp8_128_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    num_groups,
    stride_x_row,
    stride_y_row,
    stride_s_row,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    grp = tl.program_id(1)
    offs = grp * BLOCK_K + tl.arange(0, BLOCK_K)
    vals = tl.load(x_ptr + row * stride_x_row + offs).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(vals / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(y_ptr + row * stride_y_row + offs, q)
    tl.store(s_ptr + row * stride_s_row + grp, scale)


def quantize_bf16_to_fp8_128(
    x: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token 128-element FP8 E4M3 quantization (CUDA-Graph-safe)."""
    assert x.ndim == 2 and x.shape[1] % 128 == 0
    m, k = x.shape
    num_groups = k // 128
    if out_q is None:
        out_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    if out_s is None:
        out_s = torch.empty((m, num_groups), dtype=torch.float32, device=x.device)
    if m == 0:
        return out_q, out_s
    x_c = x.contiguous()
    _per_token_group_quant_fp8_128_kernel[(m, num_groups)](
        x_c,
        out_q,
        out_s,
        num_groups,
        x_c.stride(0),
        out_q.stride(0),
        out_s.stride(0),
        BLOCK_K=128,
        num_warps=4,
    )
    return out_q, out_s


def is_sm90_flashinfer_megamoe_available() -> bool:
    try:
        from flashinfer.megamoe import (  # noqa: F401
            FP8_BLOCK_TILE_BYTES,
            MegaMoENcclTransport,
            MegaMoESymmBuffer,
            mxfp4_mega_moe,
            transform_fp8_block_weights_for_mega_moe,
        )

        return True
    except ImportError:
        return False


def _get_sm90_transport(ep_group: dist.ProcessGroup, num_nodes: int, has_eplb: bool):
    from flashinfer.megamoe import MegaMoENcclTransport

    if num_nodes <= 1:
        return None
    key = (id(ep_group), num_nodes, has_eplb)
    transport = _SM90_TRANSPORTS.get(key)
    if transport is None:
        gin_contexts = 4 if has_eplb else 2
        gin_signals = 16 if has_eplb else 8
        transport = MegaMoENcclTransport(
            ep_group,
            gin_contexts=gin_contexts,
            gin_signals=gin_signals,
            gin_barriers=2,
        )
        _SM90_TRANSPORTS[key] = transport
    return transport


def _get_sm90_symm_buffer(
    ep_group: dist.ProcessGroup,
    *,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation_clamp: float,
    fast_math: bool,
    num_nodes: int,
    has_eplb: bool,
):
    from flashinfer.megamoe import MegaMoESymmBuffer

    key = (
        id(ep_group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation_clamp,
        fast_math,
        num_nodes,
        has_eplb,
    )
    buf = _SM90_SYMM_BUFFERS.get(key)
    if buf is None:
        transport = _get_sm90_transport(ep_group, num_nodes, has_eplb)
        buf = MegaMoESymmBuffer(
            ep_group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            activation_clamp=activation_clamp,
            fast_math=fast_math,
            transport=transport,
            num_nodes=num_nodes,
        )
        _SM90_SYMM_BUFFERS[key] = buf
    return buf


class Sm90FlashInferMegaMoeLayer:
    """Per-layer SM90 FlashInfer MegaMoE runner with optional in-kernel EPLB slots."""

    def __init__(
        self,
        *,
        ep_group: dist.ProcessGroup,
        w1_tiles: torch.Tensor,
        w2_tiles: torch.Tensor,
        l1_global_scales: torch.Tensor,
        l2_global_scales: torch.Tensor,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_topk: int,
        max_tokens_per_rank: int,
        activation_clamp: float = 10.0,
        fast_math: bool = True,
        num_nodes: int = 1,
        num_logical_experts: Optional[int] = None,
        num_fused_shared_experts: int = 0,
        enable_in_kernel_eplb: bool = False,
        initial_physical_to_logical: Optional[torch.Tensor] = None,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group)
        self.ep_rank = dist.get_rank(ep_group)
        self.w1_tiles = w1_tiles
        self.w2_tiles = w2_tiles
        self.l1_global_scales = l1_global_scales
        self.l2_global_scales = l2_global_scales
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.max_tokens_per_rank = max_tokens_per_rank
        self.activation_clamp = activation_clamp
        self.fast_math = fast_math
        self.num_nodes = num_nodes
        self.num_fused_shared_experts = num_fused_shared_experts
        self.num_local_experts = num_experts // self.ep_size
        self.num_local_routed = self.num_local_experts - num_fused_shared_experts
        self.num_routed_physical_experts = self.num_local_routed * self.ep_size
        self.num_logical_experts = (
            num_logical_experts
            if num_logical_experts is not None
            else self.num_routed_physical_experts
        )
        self.num_resident_experts = self.num_logical_experts // self.ep_size
        self.num_redundant_routed_slots = (
            self.num_local_routed - self.num_resident_experts
        )
        self.num_redundant_experts = self.num_redundant_routed_slots * self.ep_size

        use_slots = enable_in_kernel_eplb and self.num_redundant_routed_slots > 0
        self.buf = _get_sm90_symm_buffer(
            ep_group,
            num_experts=num_experts,
            num_max_tokens_per_rank=max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden_size,
            intermediate_hidden=intermediate_size,
            activation_clamp=activation_clamp,
            fast_math=fast_math,
            num_nodes=num_nodes,
            has_eplb=use_slots,
        )
        self.expert_slots = None
        self._slot_placement_buf: Optional[torch.Tensor] = None
        if use_slots:
            from flashinfer.megamoe import MegaMoEExpertSlots

            num_resident = self.num_resident_experts
            arena_slots = self.num_redundant_routed_slots + num_fused_shared_experts
            assert arena_slots > 0
            self.expert_slots = MegaMoEExpertSlots(
                self.buf,
                num_experts=self.num_logical_experts,
                num_redundant_slots=arena_slots,
                weight_tile_bytes=int(w1_tiles.shape[-1]),
            )
            self.expert_slots.set_resident_weights(
                w1_tiles[:num_resident],
                w2_tiles[:num_resident],
                l1_global_scales[:num_resident],
                l2_global_scales[:num_resident],
            )
            if num_fused_shared_experts > 0:
                # Copy fixed per-rank fused shared expert weights into the trailing
                # local arena slots [H + R, H + R + S_shared); update_slot_placement
                # leaves those trailing columns at -1 so in-kernel EPLB never copies
                # over or waits on them.
                shared_start = self.num_local_routed
                self.expert_slots.l1_weights[shared_start:].copy_(
                    w1_tiles[shared_start:]
                )
                self.expert_slots.l2_weights[shared_start:].copy_(
                    w2_tiles[shared_start:]
                )
                self.expert_slots.l1_global_scales[shared_start:].copy_(
                    l1_global_scales[shared_start:]
                )
                self.expert_slots.l2_global_scales[shared_start:].copy_(
                    l2_global_scales[shared_start:]
                )
                if w1_tiles.is_cuda:
                    torch.cuda.synchronize()
                dist.barrier(ep_group)
            self._slot_placement_buf = torch.full(
                (self.ep_size, arena_slots),
                -1,
                dtype=torch.int32,
                device=w1_tiles.device,
            )
            if initial_physical_to_logical is not None:
                self.update_slot_placement(initial_physical_to_logical)

        # Pre-allocated scratch for zero-allocation CUDA Graph replay.
        dev = w1_tiles.device
        self._x_q = torch.empty(
            (max_tokens_per_rank, hidden_size), dtype=torch.float8_e4m3fn, device=dev
        )
        self._x_sf = torch.empty(
            (max_tokens_per_rank, hidden_size // 128), dtype=torch.float32, device=dev
        )
        self._idle_idx = torch.full((1, num_topk), -1, dtype=torch.int64, device=dev)
        self._idle_w = torch.zeros((1, num_topk), dtype=torch.float32, device=dev)

    def update_slot_placement(self, physical_to_logical_layer: torch.Tensor) -> None:
        """Zero-host-sync GPU placement update for EvenMoE LayerPlacementRefresher.

        Accepts routed ``physical_to_logical_map`` in any of:
        - ``[ep_size * (H + R)]`` (flat SGLang/EvenMoE routed map, excluding fused shared)
        - ``[ep_size, H + R]``
        - ``[ep_size, R]``
        """
        if self.expert_slots is None or self._slot_placement_buf is None:
            raise RuntimeError(
                "update_slot_placement requires enable_in_kernel_eplb=True with redundant slots."
            )
        ep = self.ep_size
        h = self.num_resident_experts
        r = self.num_redundant_routed_slots
        routed_per_rank = self.num_local_routed
        p2l = physical_to_logical_layer
        if p2l.ndim == 2 and tuple(p2l.shape) == (ep, r):
            redundant = p2l
        elif p2l.ndim == 2 and tuple(p2l.shape) == (ep, routed_per_rank):
            redundant = p2l[:, h:]
        elif p2l.ndim == 1 and p2l.numel() == ep * routed_per_rank:
            redundant = p2l.view(ep, routed_per_rank)[:, h:]
        else:
            raise ValueError(
                f"physical_to_logical_layer shape {tuple(p2l.shape)} must be "
                f"({ep}, {r}), ({ep}, {routed_per_rank}), or ({ep * routed_per_rank},)"
            )
        self._slot_placement_buf[:, :r].copy_(redundant.to(dtype=torch.int32))
        self.expert_slots.update_slot_placement(self._slot_placement_buf)

    def forward(self, t: Any) -> torch.Tensor:
        from flashinfer.megamoe import mxfp4_mega_moe

        x = t.hidden_states
        topk_ids = t.topk_ids
        topk_weights = t.topk_weights
        num_tokens = x.shape[0]
        if num_tokens > self.max_tokens_per_rank:
            raise ValueError(
                f"SM90 FlashInfer MegaMoE received num_tokens={num_tokens} > "
                f"max_tokens_per_rank={self.max_tokens_per_rank}."
            )

        if num_tokens == 0:
            self._x_q[:1].zero_()
            self._x_sf[:1].fill_(1.0)
            self.buf.stage(self._x_q[:1], self._x_sf[:1], self._idle_idx, self._idle_w)
            y_tmp = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=x.device)
            run_tokens = 1
        else:
            x_q = self._x_q[:num_tokens]
            x_sf = self._x_sf[:num_tokens]
            if x.dtype == torch.float8_e4m3fn and getattr(t, "input_scales", None) is not None:
                x_q.copy_(x)
                x_sf.copy_(t.input_scales)
            else:
                quantize_bf16_to_fp8_128(x, x_q, x_sf)
            ids_i64 = topk_ids if topk_ids.dtype == torch.int64 else topk_ids.to(torch.int64)
            w_f32 = (
                topk_weights
                if topk_weights.dtype == torch.float32
                else topk_weights.to(torch.float32)
            )
            self.buf.stage(x_q, x_sf, ids_i64, w_f32)
            y_tmp = torch.empty(
                (num_tokens, self.hidden_size), dtype=torch.bfloat16, device=x.device
            )
            run_tokens = num_tokens

        if self.expert_slots is not None:
            mxfp4_mega_moe(
                y_tmp,
                self.expert_slots.l1_weights,
                self.expert_slots.l2_weights,
                self.buf,
                num_tokens=run_tokens,
                l1_global_scales=self.expert_slots.l1_global_scales,
                l2_global_scales=self.expert_slots.l2_global_scales,
                expert_slots=self.expert_slots,
            )
        else:
            mxfp4_mega_moe(
                y_tmp,
                self.w1_tiles,
                self.w2_tiles,
                self.buf,
                num_tokens=run_tokens,
                l1_global_scales=self.l1_global_scales,
                l2_global_scales=self.l2_global_scales,
            )
        return y_tmp[:num_tokens]


def prepare_sm90_fp8_block_weights_for_flashinfer_megamoe(layer: Any) -> None:
    """Transform FP8 128x128 block-scaled expert weights into FlashInfer SM90 tiles."""
    from flashinfer.megamoe import transform_fp8_block_weights_for_mega_moe

    w13 = layer.w13_weight.data
    s13 = layer.w13_weight_scale_inv.data
    w2 = layer.w2_weight.data
    s2 = layer.w2_weight_scale_inv.data
    w1_t, w2_t = transform_fp8_block_weights_for_mega_moe((w13, s13), (w2, s2))
    local_e = w1_t.shape[0]
    layer._sm90_fi_megamoe_w1 = w1_t
    layer._sm90_fi_megamoe_w2 = w2_t
    layer._sm90_fi_megamoe_g1 = torch.ones(local_e, dtype=torch.float32, device=w1_t.device)
    layer._sm90_fi_megamoe_g2 = torch.ones(local_e, dtype=torch.float32, device=w1_t.device)
    layer._sm90_fi_megamoe_hidden = w13.shape[2]
    layer._sm90_fi_megamoe_intermediate = w2.shape[2]
    layer._flashinfer_megamoe_layer = None
    layer._flashinfer_megamoe_forward = None


def prepare_sm90_mxfp4_weights_for_flashinfer_megamoe(layer: Any) -> None:
    """Transform MXFP4 expert weights into FlashInfer SM90 tiles."""
    from flashinfer.megamoe import transform_mxfp4_weights_for_mega_moe

    w13 = layer.w13_weight.data
    s13 = layer.w13_weight_scale_inv.data
    w2 = layer.w2_weight.data
    s2 = layer.w2_weight_scale_inv.data
    w1_t, w2_t = transform_mxfp4_weights_for_mega_moe((w13, s13), (w2, s2))
    local_e = w1_t.shape[0]
    layer._sm90_fi_megamoe_w1 = w1_t
    layer._sm90_fi_megamoe_w2 = w2_t
    layer._sm90_fi_megamoe_g1 = torch.ones(local_e, dtype=torch.float32, device=w1_t.device)
    layer._sm90_fi_megamoe_g2 = torch.ones(local_e, dtype=torch.float32, device=w1_t.device)
    layer._sm90_fi_megamoe_hidden = w13.shape[2] * 2
    layer._sm90_fi_megamoe_intermediate = w2.shape[2] * 2
    layer._flashinfer_megamoe_layer = None
    layer._flashinfer_megamoe_forward = None


def ensure_sm90_moe_layer_for_flashinfer_megamoe(layer: Any) -> Sm90FlashInferMegaMoeLayer:
    """Lazily instantiate Sm90FlashInferMegaMoeLayer for a prepared FusedMoE layer."""
    mega = getattr(layer, "_flashinfer_megamoe_layer", None)
    if mega is not None:
        return mega

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.flashinfer_megamoe import _resolve_max_tokens_per_rank
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_group = parallel.moe_ep_group.device_group
    ep_size = dist.get_world_size(ep_group)
    num_local_e = layer._sm90_fi_megamoe_w1.shape[0]
    num_experts = num_local_e * ep_size
    num_fused_shared = getattr(layer, "num_fused_shared_experts", 0)
    num_local_routed = num_local_e - num_fused_shared
    num_routed_physical = num_local_routed * ep_size

    meta = get_global_expert_location_metadata()
    num_logical = (
        getattr(meta, "num_logical_experts", num_routed_physical)
        if meta is not None
        else num_routed_physical
    )
    layer_id = getattr(layer, "layer_id", None)
    init_p2l = None
    if (
        meta is not None
        and layer_id is not None
        and getattr(meta, "physical_to_logical_map", None) is not None
    ):
        if meta.physical_to_logical_map.shape[1] == num_routed_physical:
            init_p2l = meta.physical_to_logical_map[layer_id]

    # layer.top_k / moe_runner_config.top_k already includes fused shared experts.
    num_topk = getattr(layer.moe_runner_config, "top_k", None) or getattr(layer, "top_k")

    enable_eplb = os.environ.get("SGLANG_FLASHINFER_MEGAMOE_SM90_IN_KERNEL_EPLB", "1") == "1"
    mega = Sm90FlashInferMegaMoeLayer(
        ep_group=ep_group,
        w1_tiles=layer._sm90_fi_megamoe_w1,
        w2_tiles=layer._sm90_fi_megamoe_w2,
        l1_global_scales=layer._sm90_fi_megamoe_g1,
        l2_global_scales=layer._sm90_fi_megamoe_g2,
        hidden_size=layer._sm90_fi_megamoe_hidden,
        intermediate_size=layer._sm90_fi_megamoe_intermediate,
        num_experts=num_experts,
        num_topk=num_topk,
        max_tokens_per_rank=_resolve_max_tokens_per_rank(),
        activation_clamp=10.0,
        fast_math=True,
        num_nodes=getattr(parallel, "nnodes", 1),
        num_logical_experts=num_logical,
        num_fused_shared_experts=num_fused_shared,
        enable_in_kernel_eplb=enable_eplb and (num_routed_physical > num_logical),
        initial_physical_to_logical=init_p2l,
    )
    layer._flashinfer_megamoe_layer = mega
    layer._flashinfer_megamoe_forward = lambda m, t: m.forward(t)
    return mega


def make_sm90_megamoe_tensors(hidden_states, topk_ids, topk_weights):
    return SimpleNamespace(
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
