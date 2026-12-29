"""AITER shared-expert routing and DP padding on gfx950."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.srt.layers.dp_attention import dp_pad_layout, mask_dp_pad_moe_topk_ids
from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import TopKConfig


def shared_append_options(
    config: TopKConfig, num_token_non_padded, dispatch_info, routing_overridden
) -> dict:
    """Prefill shared columns only when later routing cannot mask or remap them."""
    num_shared = config.num_shared_topk_slots
    if (
        not num_shared
        or num_token_non_padded is not None
        or dispatch_info is not None
        or routing_overridden
        or has_per_rank_fused_shared_slots(num_shared)
    ):
        return {}
    from sglang.srt.layers.moe.topk import is_expert_remapping_enabled

    if is_expert_remapping_enabled():
        return {}
    scale = config.fused_shared_experts_scaling_factor
    return {
        "num_shared_append": num_shared,
        "shared_append_weight": 1.0 if scale is None else scale,
    }


# process-wide device buffers, (device, top_k, num_shared, shared_base_id, shared_weight)
# -> (weights, ids); filled outside graph capture only
_AITER_SHARED_APPEND_BUFFERS: dict = {}
_AITER_SHARED_APPEND_MAX_ROWS = 4096


def shared_append_buffers(
    rows: int,
    topk: int,
    num_shared: int,
    shared_base_id: int,
    shared_weight: float,
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Row slices of persistent fp32 weights / int32 ids of width topk + num_shared
    whose shared columns already hold (shared_base_id + s, shared_weight).

    One buffer serves every MoE layer, since each layer's experts consume it before
    the next layer routes; so nothing downstream may write it in place (no padding
    mask, EPLB remap or routing override). Never allocated during graph capture.
    """
    if rows == 0 or rows > _AITER_SHARED_APPEND_MAX_ROWS:
        return None
    key = (device, topk, num_shared, shared_base_id, float(shared_weight))
    bufs = _AITER_SHARED_APPEND_BUFFERS.get(key)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        width = topk + num_shared
        weights = torch.empty(
            (_AITER_SHARED_APPEND_MAX_ROWS, width), dtype=torch.float32, device=device
        )
        ids = torch.empty(
            (_AITER_SHARED_APPEND_MAX_ROWS, width), dtype=torch.int32, device=device
        )
        weights[:, topk:] = shared_weight
        ids[:, topk:] = torch.arange(
            shared_base_id,
            shared_base_id + num_shared,
            dtype=torch.int32,
            device=device,
        )
        bufs = _AITER_SHARED_APPEND_BUFFERS[key] = (weights, ids)
    return bufs[0][:rows], bufs[1][:rows]


def mask_dp_pad_aiter(topk_ids: torch.Tensor, fill_value: int) -> None:
    """Drop MAX_LEN pad rows from the aiter EP MoE: the gfx950 one-launch EP sort
    drops them itself, every other path masks them in place before aiter sorts."""
    from sglang.kernels.ops.moe.moe_sorting_small import defer_dp_pad_mask

    layout = dp_pad_layout(topk_ids.shape[0])
    if layout is None:
        return
    if not defer_dp_pad_mask(
        topk_ids,
        layout,
        lambda: mask_dp_pad_moe_topk_ids(topk_ids, fill_value=fill_value),
    ):
        mask_dp_pad_moe_topk_ids(topk_ids, fill_value=fill_value)
