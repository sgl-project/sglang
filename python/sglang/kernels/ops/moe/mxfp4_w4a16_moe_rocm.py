"""MXFP4-weight MoE for non-gated experts on ROCm (gfx950).

The experts keep the checkpoint's MXFP4 layout: packed E2M1 ``[E, N, K / 2]`` uint8
(element 2j in the low nibble of byte j) and UE8M0 scales ``[E, N, K / 32]`` uint8.
Batches of 1 to ``M_SPLIT`` tokens (decode, target verify and extends alike) sort the
routes by expert in blocks of 16 (``moe_align_block_size``) and run each projection as a
FlyDSL expert kernel (``ergo_decode_experts_gfx950``) on BF16 activations, so a
projection equals the BF16 GEMM of the dequantized weights up to accumulation order.
Larger batches run the large-M module: BF16 activations, or with
``SGLANG_ERGO_MOE_W4A8=1`` MXFP8 activations at Ergo's shapes (lossy; see
``mxfp4_w4a16_moe_large_m_rocm``).

  * up: reads each route's token row (``route // top_k``) and applies the activation
    to the BF16-rounded product in fp32, one BF16 row per route;
  * down: one unweighted BF16 row per route, ``[T, top_k, H]``.

Routes to experts this rank does not hold (id -1) get zero rows. Without
``no_combine`` the routes are weighted and summed in fp32. With ``no_combine_rows``
the large-M module's rows of this rank's routes are returned as they are, with
each route's row index.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import ergo_decode_experts
from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
    fused_experts_mxfp4_w4a16_large_m,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

# Batches of 1 to M_SPLIT tokens (any forward mode) run the FlyDSL expert kernels on
# BF16 activations; larger ones run the large-M module.
M_SPLIT = 512


def fused_experts_mxfp4_w4a16(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    is_gated: bool,
    no_combine: bool,
    no_combine_rows: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Non-gated MXFP4 experts on ``hidden_states`` ``[T, K]`` (BF16).

    ``w1`` ``[E, I, K / 2]``, ``w2`` ``[E, H, I / 2]`` with their UE8M0 scales;
    ``topk_ids`` are this rank's local expert ids, anything outside ``[0, E)``
    belongs to another rank. Returns the unweighted ``[T, top_k, H]`` route rows
    with ``no_combine``, else their ``topk_weights``-weighted sum ``[T, H]``.
    With ``no_combine_rows`` it returns ``(rows, route_index)``: above ``M_SPLIT``
    tokens the large-M module's rows of this rank's routes and the int32
    ``[T, top_k]`` row of each route (-1 for another rank's expert), else the
    ``[T, top_k, H]`` route rows and None.
    """
    if is_gated or activation != "relu2":
        raise NotImplementedError(
            f"MXFP4 w4a16 MoE supports non-gated relu2 experts; got {activation=} "
            f"{is_gated=}"
        )
    num_tokens, top_k = topk_ids.shape
    num_local_experts = w1.shape[0]
    topk_ids = topk_ids.to(torch.int32, copy=True)
    other_rank = (topk_ids < 0) | (topk_ids >= num_local_experts)
    if num_tokens > M_SPLIT:
        rows, route_index = fused_experts_mxfp4_w4a16_large_m(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids.masked_fill_(other_rank, num_local_experts),
        )
        if no_combine_rows:
            return rows, route_index
        down = rows[route_index.clamp_min(0)]
        down.masked_fill_((route_index < 0).unsqueeze(-1), 0)
        if no_combine:
            return down
        weighted = down.float() * topk_weights.float().unsqueeze(-1)
        return weighted.sum(dim=1).to(hidden_states.dtype)
    topk_ids.masked_fill_(other_rank, -1)
    hidden_states = hidden_states.contiguous()
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, 16, num_local_experts
    )
    down, _ = ergo_decode_experts(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        sorted_ids,
        expert_ids,
        num_post,
    )
    down = down.view(num_tokens, top_k, -1)
    if no_combine_rows:
        return down, None
    if no_combine:
        return down
    weighted = down.float() * topk_weights.float().unsqueeze(-1)
    return weighted.sum(dim=1).to(hidden_states.dtype)
