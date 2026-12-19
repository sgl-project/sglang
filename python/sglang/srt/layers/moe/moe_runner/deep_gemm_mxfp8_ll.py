"""Repack DeepEP's in-kernel MXFP8 dispatch scales into DeepGEMM's packed layout.

DeepEP PR #823 (`low_latency_dispatch(use_mxfp8=True)`) returns UE8M0 scale
bytes in a 6-D swizzled tensor with logical shape
``[32, 4, rm, 4, rk, E]`` (physical ``[E, rm, rk, 32, 4, 4]``, permuted by
DeepEP before returning). The row index decomposes as
``token = rm_idx * 128 + group_idx * 32 + row_idx``; the column index as
``column_block = rk_idx * 4 + byte_idx``.

DeepGEMM's masked grouped GEMM with recipe ``(1, 32)`` wants SFA as int32
packs of 4 UE8M0 bytes, shaped ``[E, m, ceil(k / 128)]``, MN-major (token
stride 1) and TMA-aligned (row stride a multiple of 4). The two agree on the
4-byte pack (byte ``c % 4`` of the pack, little-endian) but disagree on the
token order, so this module reorders and re-packs with plain tensor ops.
"""

from __future__ import annotations

import torch

_ROWS_PER_GROUP = 32
_GROUPS_PER_TILE = 4  # 4 groups of 32 rows per 128-row tile
_PACK_BYTES = 4


def is_pr823_mxfp8_scale(scale: torch.Tensor) -> bool:
    """Whether ``scale`` is DeepEP's swizzled uint8 MXFP8 dispatch output.

    The FP8-g128 dispatch path instead returns a 3-D float/int tensor, so a
    6-D uint8 tensor is unambiguous.
    """
    return scale.dim() == 6 and scale.dtype == torch.uint8


def repack_pr823_mxfp8_scale(scale: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Repack DeepEP's swizzled MXFP8 scales into DeepGEMM's packed-int layout.

    Args:
        scale: DeepEP ``low_latency_dispatch(use_mxfp8=True)`` scale output,
            logical ``[32, 4, rm, 4, rk, E]`` uint8; only received rows are
            initialized.
        num_tokens: the row capacity ``m`` of the paired value tensor
            (``num_ranks * num_max_dispatch_tokens_per_rank``); the GEMM reads
            exactly this many rows.
    Returns:
        ``[E, num_tokens, rk]`` int32, MN-major with TMA-aligned row stride:
        4 UE8M0 bytes little-endian per pack, one pack per 128-value column
        group.
    """
    rows_per_group, groups, rm, bytes_per_pack, rk, num_local_experts = scale.shape
    if (
        rows_per_group != _ROWS_PER_GROUP
        or groups != _GROUPS_PER_TILE
        or bytes_per_pack != _PACK_BYTES
    ):
        raise ValueError(
            "Not a DeepEP MXFP8 swizzled scale tensor: expected leading dims "
            f"[32, 4, ., 4] (rows/group, groups/tile, bytes/pack), got "
            f"{[rows_per_group, groups, rm, bytes_per_pack, rk, num_local_experts]}"
        )
    padded_tokens = rm * _ROWS_PER_GROUP * _GROUPS_PER_TILE
    if num_tokens > padded_tokens:
        raise ValueError(
            f"num_tokens {num_tokens} exceeds the scale tensor's padded "
            f"capacity {padded_tokens}"
        )

    # [32, 4, rm, 4, rk, E] -> [E, rm, rk, group, row, byte]: undo DeepEP's
    # return permutation back to the physical layout.
    physical = scale.permute(5, 2, 4, 1, 0, 3)
    # Merge (group, row) into the within-tile token index and keep the pack's
    # 4 bytes as the fastest dim: [E, rm, rk, 128, 4].
    rows = physical.reshape(
        num_local_experts, rm, rk, _ROWS_PER_GROUP * _GROUPS_PER_TILE, _PACK_BYTES
    )
    # Move the column pack between the token dims and the bytes, merge the
    # token dims, then pack 4 bytes per int32:
    # [E, rm, 128, rk, 4] -> [E, rm * 128, rk, 4] -> [E, padded, rk] int32.
    packs = (
        rows.permute(0, 1, 3, 2, 4)
        .reshape(num_local_experts, padded_tokens, rk, _PACK_BYTES)
        .view(torch.int32)
        .squeeze(-1)
    )
    # MN-major, row stride TMA-aligned (multiple of 4). The padding rows stay
    # zero in the underlying storage: DeepGEMM requires the scale's M to equal
    # the activation rows exactly and carries the alignment in the stride.
    aligned_rows = (num_tokens + _PACK_BYTES - 1) // _PACK_BYTES * _PACK_BYTES
    out = torch.zeros(
        (num_local_experts, aligned_rows, rk),
        dtype=torch.int32,
        device=scale.device,
    )
    out = out.transpose(1, 2).contiguous().transpose(1, 2)
    out[:, :num_tokens] = packs[:, :num_tokens]
    return out[:, :num_tokens]
