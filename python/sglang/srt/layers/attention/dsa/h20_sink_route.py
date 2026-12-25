# SPDX-License-Identifier: Apache-2.0
"""Small-head attention-sink routing to Triton sparse-MLA kernels on NVIDIA H20."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

logger = logging.getLogger(__name__)

# Exact device names for the 78-SM Hopper H20 SKUs (96 GB HBM3 and 141 GB HBM3e);
# exact matching excludes "NVIDIA H200".
_H20_SINK_DEVICE_NAMES = frozenset({"NVIDIA H20", "NVIDIA H20-3e"})
_H20_SINK_MODEL_ARCHS = frozenset(
    {"HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM"}
)
_H20_SINK_MAX_HEADS = 16
_H20_SINK_HEAD_DIM = 576
_H20_SINK_V_HEAD_DIM = 512
# Extend and verify calls up to these rows and rows x width run split-K decode;
# larger ones run prefill, whose union path shares KV across a request's rows.
_H20_SINK_DECODE_MAX_ROWS = 256
_H20_SINK_DECODE_MAX_WORK = 512 * 1024
_H20_SINK_DECODE_MAX_SPLITS = 16


def h20_sink_route_enabled(
    *,
    hf_config,
    device_name: str,
    device_sm_major: int,
    deterministic: bool,
) -> bool:
    """Whether Hy4-Flash small-head sink layers take the Triton route on H20."""
    if deterministic or not envs.SGLANG_DSA_H20_SINK_TRITON.get():
        return False
    if device_sm_major != 9 or device_name not in _H20_SINK_DEVICE_NAMES:
        return False
    archs = set(getattr(hf_config, "architectures", None) or ())
    return bool(archs & _H20_SINK_MODEL_ARCHS)


def h20_sink_decode_kv_splits(rows: int, width: int, num_sms: int, block_k: int) -> int:
    """Split-K count for small-head H20 sink decode.

    With at most 16 local heads each row occupies one head block, so a 6-row
    speculative verify would use only 6 of H20's 78 SMs without split-K. Short
    batches queue up to 5 workgroups per SM; at most 16 splits bound reduction.
    """
    max_splits = min(_H20_SINK_DECODE_MAX_SPLITS, max(1, width // block_k))
    if rows <= 32:
        wg_per_sm = 5
    elif width >= 1024 and rows <= num_sms:
        wg_per_sm = 2
    else:
        wg_per_sm = 1
    target = wg_per_sm * num_sms
    if rows >= target or rows <= 0:
        return 1
    splits = min(target // rows, max_splits)
    return 1 << (splits.bit_length() - 1)


def h20_sink_prefill_union(num_heads: int, width: int) -> int:
    """Union group size G in {0, 2, 4} for H20 small-head sink prefill.

    Union dedup requires a power-of-two width >= 512 and G * H in {16, 32, 64};
    non-power-of-two DFly draft widths (2112/2176) return 0 and run per-token.
    Sliding-window layers (width == 512, >99% neighbour overlap) use G=4 up to
    the 64-row WGMMA tile; wider sparse selections (width >= 1024) use the
    smallest G >= 2 reaching a 16-row WGMMA tile (G=4 at H=4, G=2 at H>=8).
    """
    if width < 512 or (width & (width - 1)) != 0:
        return 0
    if num_heads <= 0 or (num_heads & (num_heads - 1)) != 0:
        return 0
    g = 4 if (width == 512 or num_heads <= 4) else 2
    rows = g * num_heads
    if rows < 16 or rows > 64:
        return 0
    return g


def use_h20_sink_decode(rows: int, width: int) -> bool:
    """Whether extend and verify rows on the H20 route run split-K decode rather
    than prefill. Plain decode always runs split-K decode."""
    return (
        rows <= _H20_SINK_DECODE_MAX_ROWS and rows * width <= _H20_SINK_DECODE_MAX_WORK
    )


def use_h20_sink_route(
    *,
    num_heads: int,
    head_dim: int,
    v_head_dim: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    attn_sink: Optional[torch.Tensor],
) -> bool:
    return (
        attn_sink is not None
        and 0 < num_heads <= _H20_SINK_MAX_HEADS
        and head_dim == _H20_SINK_HEAD_DIM
        and v_head_dim == _H20_SINK_V_HEAD_DIM
        and q_dtype == torch.bfloat16
        and kv_dtype == torch.bfloat16
    )


def forward_h20_sink_small_heads(
    backend: DeepseekSparseAttnBackend,
    *,
    q_all: Optional[torch.Tensor],
    q_parts: Optional[Tuple[torch.Tensor, torch.Tensor]],
    kv_cache: torch.Tensor,
    v_head_dim: int,
    page_table_1: torch.Tensor,
    sm_scale: float,
    topk_length: Optional[torch.Tensor],
    attn_sink: torch.Tensor,
) -> torch.Tensor:
    q_ref = q_parts[0] if q_parts is not None else q_all
    num_tokens, num_heads = q_ref.shape[:2]
    if num_tokens == 0:
        return q_ref.new_empty((0, num_heads, v_head_dim))

    width = page_table_1.shape[-1]
    if topk_length is not None and topk_length.shape[0] != num_tokens:
        topk_length = None
    if (
        topk_length is not None
        and backend.dsa_index_topk is not None
        and width < backend.dsa_index_topk
    ):
        topk_length = topk_length.clamp(max=width)

    if use_h20_sink_decode(num_tokens, width):
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            _PREFERRED_BLOCK_K,
        )

        if q_parts is not None:
            q_nope, q_rope = q_parts
        else:
            q_nope, q_rope = q_all[..., :v_head_dim], q_all[..., v_head_dim:]
        kv_splits = (
            h20_sink_decode_kv_splits(
                num_tokens, width, backend._h20_num_sms, _PREFERRED_BLOCK_K
            )
            if backend._h20_num_sms > 0
            else None
        )
        return backend._forward_triton_sink_decode(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_cache=kv_cache,
            page_table_1=page_table_1,
            sm_scale=sm_scale,
            v_head_dim=v_head_dim,
            topk_length=topk_length,
            attn_sink=attn_sink,
            kv_splits=kv_splits,
            lengths_tail_invalid=False,
        )

    if q_parts is not None:
        q_all = concat_mla_absorb_q_general(*q_parts)
    # Hy4-Flash's window, IndexPool and DFly draft producers write -1 past each
    # bound, so union prefill skips a ~3 GiB-per-8k-chunk pre-dedup mask pass.
    return backend._forward_triton_sparse_mla(
        q_all=q_all,
        kv_cache=kv_cache,
        v_head_dim=v_head_dim,
        page_table_1=page_table_1,
        sm_scale=sm_scale,
        topk_length=topk_length,
        attn_sink=attn_sink,
        union=h20_sink_prefill_union(num_heads, width),
        max_union_rows=64,
        lengths_tail_invalid=True,
    )
