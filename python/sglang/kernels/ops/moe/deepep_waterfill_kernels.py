# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""DeepEP Waterfill dispatch kernels (RFC #29630, Phase 2.5).

Triton kernels and the fused dispatch materializer migrated from
``sglang.srt.layers.moe.deepep_waterfill``; the balancer policy stays in srt.
"""

from typing import NamedTuple, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

LOCAL_SHARED_MARKER = -1  # Invalid expert ID; DeepEP ignores expert_id < 0.
_LOCAL_PREF_NUMER = 11  # local-rank preference = 11/10
_LOCAL_PREF_DENOM = 10


class WaterfillDispatchPlan(NamedTuple):
    """Inputs needed by the fused DeepEP Waterfill expansion path."""

    # Effective rank load consumed by the fused kernel.
    rank_load: Tensor
    allow_all_ranks: bool
    target_total: int


def _empty_expanded(topk_ids: Tensor, topk_weights: Tensor):
    """Return empty expanded tensors for zero-token batches."""
    topk, d = topk_ids.shape[1], topk_ids.device
    return (
        torch.empty(0, topk + 1, dtype=topk_ids.dtype, device=d),
        torch.empty(0, topk + 1, dtype=topk_weights.dtype, device=d),
    )


@triton.jit
def _count_routed_per_rank_kernel(
    topk_ids_ptr,  # [num_tokens, topk]
    counts_ptr,  # [world_size] output (atomic add)
    num_tokens,
    stride_ids_t,
    stride_ids_k,
    topk: tl.constexpr,
    experts_per_rank,
    world_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Count routed tokens per rank using block-level histogram."""
    pid = tl.program_id(0).to(tl.int64)
    token_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = token_idx < num_tokens
    ids_row_ptr = topk_ids_ptr + token_idx * stride_ids_t

    for r in range(world_size):
        rank_count = tl.zeros([BLOCK_SIZE], dtype=tl.int64)

        for k in range(topk):
            expert_id = tl.load(
                ids_row_ptr + k.to(tl.int64) * stride_ids_k, mask=mask, other=-1
            ).to(tl.int64)
            valid = expert_id >= 0
            target_rank = expert_id // experts_per_rank
            target_rank = tl.minimum(tl.maximum(target_rank, 0), world_size - 1)
            rank_count += tl.where(
                mask & valid & (target_rank == r),
                tl.full([BLOCK_SIZE], 1, dtype=tl.int64),
                tl.zeros([BLOCK_SIZE], dtype=tl.int64),
            )

        block_total = tl.sum(rank_count)
        if block_total > 0:
            tl.atomic_add(counts_ptr + r, block_total)


@triton.jit
def _waterfill_expand_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    rank_load_ptr,
    expanded_ids_ptr,
    expanded_weights_ptr,
    num_tokens,
    stride_ids_t,
    stride_ids_k,
    stride_weights_t,
    stride_weights_k,
    stride_rank_load,
    topk: tl.constexpr,
    old_experts_per_rank,
    new_experts_per_rank,
    world_size: tl.constexpr,
    WORLD_SIZE_P2: tl.constexpr,
    source_rank,
    shared_weight,
    local_marker,
    local_pref_numer,
    local_pref_denom,
    precomputed_target_total,
    ALLOW_ALL_RANKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused waterfill + expand. ID remap: old_id -> old_id + old_id // old_epr."""
    pid = tl.program_id(0).to(tl.int64)
    token_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = token_idx < num_tokens
    ids_row_ptr = topk_ids_ptr + token_idx * stride_ids_t
    weights_row_ptr = topk_weights_ptr + token_idx * stride_weights_t

    r_idx = tl.arange(0, WORLD_SIZE_P2).to(tl.int64)
    rank_load_vec = tl.load(
        rank_load_ptr + r_idx * stride_rank_load, mask=r_idx < world_size, other=0
    ).to(tl.int64)
    total_effective_k = tl.sum(rank_load_vec)
    total_tokens_global_k = total_effective_k // topk
    derived_target_total = (
        total_effective_k + total_tokens_global_k + world_size - 1
    ) // world_size
    target_total = tl.where(
        precomputed_target_total > 0,
        precomputed_target_total,
        derived_target_total,
    )

    # Step 1: Select destination rank for shared expert (waterfill sampling).
    source_count = tl.load(rank_load_ptr + source_rank * stride_rank_load).to(tl.int64)
    best_count = tl.full([BLOCK_SIZE], source_count, dtype=tl.int64)
    best_rank = tl.full([BLOCK_SIZE], source_rank, dtype=tl.int32)
    has_valid = tl.zeros([BLOCK_SIZE], dtype=tl.int1)

    if ALLOW_ALL_RANKS:
        best_count_scalar = source_count
        best_rank_scalar = source_rank
        for r in range(world_size):
            target_count = tl.load(
                rank_load_ptr + r.to(tl.int64) * stride_rank_load
            ).to(tl.int64)
            better = target_count * local_pref_numer < best_count_scalar * local_pref_denom
            best_count_scalar = tl.where(better, target_count, best_count_scalar)
            best_rank_scalar = tl.where(better, r, best_rank_scalar)
        best_rank = tl.full([BLOCK_SIZE], best_rank_scalar, dtype=tl.int32)
    elif world_size <= 64:
        candidate_mask_lo = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << (
            tl.full([BLOCK_SIZE], source_rank, dtype=tl.uint64)
        )
    elif world_size <= 128:
        src_is_lo = source_rank < 64
        src_bit = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << (
            tl.full([BLOCK_SIZE], source_rank & 63, dtype=tl.uint64)
        )
        candidate_mask_lo = tl.where(
            src_is_lo, src_bit, tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
        )
        candidate_mask_hi = tl.where(
            src_is_lo, tl.zeros([BLOCK_SIZE], dtype=tl.uint64), src_bit
        )

    for k in range(topk):
        expert_id = tl.load(
            ids_row_ptr + k.to(tl.int64) * stride_ids_k, mask=mask, other=-1
        ).to(tl.int32)
        valid = expert_id >= 0
        has_valid = has_valid | valid

        if not ALLOW_ALL_RANKS:
            target_rank = expert_id // old_experts_per_rank
            target_rank = tl.minimum(tl.maximum(target_rank, 0), world_size - 1)
            if world_size <= 64:
                shift_amt = tl.where(valid, target_rank, 0).to(tl.uint64)
                bit = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << shift_amt
                candidate_mask_lo = tl.where(
                    valid & mask, candidate_mask_lo | bit, candidate_mask_lo
                )
            elif world_size <= 128:
                is_lo = target_rank < 64
                shift_amt = tl.where(valid, target_rank & 63, 0).to(tl.uint64)
                bit = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << shift_amt
                candidate_mask_lo = tl.where(
                    valid & mask & is_lo, candidate_mask_lo | bit, candidate_mask_lo
                )
                candidate_mask_hi = tl.where(
                    valid & mask & (~is_lo), candidate_mask_hi | bit, candidate_mask_hi
                )

            target_count = tl.load(
                rank_load_ptr + target_rank.to(tl.int64) * stride_rank_load,
                mask=mask & valid,
                other=0,
            ).to(tl.int64)

            better = (
                (target_count * local_pref_numer < best_count * local_pref_denom)
                & valid
                & mask
            )
            best_count = tl.where(better, target_count, best_count)
            best_rank = tl.where(better, target_rank, best_rank)

    if ALLOW_ALL_RANKS:
        total_w_scalar = tl.zeros([], dtype=tl.int64)
        for r in range(world_size):
            rank_load_r = tl.load(
                rank_load_ptr + r.to(tl.int64) * stride_rank_load
            ).to(tl.int64)
            w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
                tl.int64
            )
            w_eff = tl.where(
                source_rank == r,
                w,
                (w * local_pref_denom) // local_pref_numer,
            )
            total_w_scalar += w_eff
        total_w = tl.full([BLOCK_SIZE], total_w_scalar, dtype=tl.int64)
    else:
        total_w = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        for r in range(world_size):
            rank_load_r = tl.load(
                rank_load_ptr + r.to(tl.int64) * stride_rank_load
            ).to(tl.int64)
            w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
                tl.int64
            )
            w_eff = tl.where(
                source_rank == r,
                w,
                (w * local_pref_denom) // local_pref_numer,
            )
            if world_size <= 64:
                present = ((candidate_mask_lo >> r.to(tl.uint64)) & 1) == 1
            elif world_size <= 128:
                if r < 64:
                    present = ((candidate_mask_lo >> r.to(tl.uint64)) & 1) == 1
                else:
                    present = ((candidate_mask_hi >> (r - 64).to(tl.uint64)) & 1) == 1
            else:
                present = tl.full([BLOCK_SIZE], source_rank == r, dtype=tl.int1)
                for k in range(topk):
                    k_eid = tl.load(
                        ids_row_ptr + k.to(tl.int64) * stride_ids_k,
                        mask=mask,
                        other=-1,
                    ).to(tl.int32)
                    k_valid = k_eid >= 0
                    k_rank = tl.minimum(
                        tl.maximum(k_eid // old_experts_per_rank, 0),
                        world_size - 1,
                    )
                    present = present | (k_valid & (k_rank == r))
            total_w += tl.where(present, w_eff, 0)

    token_seed = token_idx.to(tl.uint32) ^ (
        tl.full([BLOCK_SIZE], source_rank, dtype=tl.uint32)
        * tl.full([BLOCK_SIZE], 0x9E3779B9, dtype=tl.uint32)
    )
    token_seed = token_seed * tl.full([BLOCK_SIZE], 1664525, dtype=tl.uint32) + tl.full(
        [BLOCK_SIZE], 1013904223, dtype=tl.uint32
    )
    fits_u32 = (total_w > 0) & (total_w <= 0xFFFFFFFF)
    safe_tw_u32 = tl.where(fits_u32, total_w, 1).to(tl.uint32)
    u = tl.where(
        total_w > 0,
        tl.where(fits_u32, token_seed % safe_tw_u32, token_seed).to(tl.int64),
        0,
    )

    chosen = tl.full([BLOCK_SIZE], source_rank, dtype=tl.int32)
    if ALLOW_ALL_RANKS:
        cum_scalar = tl.zeros([], dtype=tl.int64)
        for r in range(world_size):
            rank_load_r = tl.load(
                rank_load_ptr + r.to(tl.int64) * stride_rank_load
            ).to(tl.int64)
            w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
                tl.int64
            )
            w_eff = tl.where(
                source_rank == r,
                w,
                (w * local_pref_denom) // local_pref_numer,
            )
            pick = (total_w > 0) & (u >= cum_scalar) & (u < (cum_scalar + w_eff))
            chosen = tl.where(pick, r, chosen)
            cum_scalar += w_eff
    else:
        cum = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        for r in range(world_size):
            rank_load_r = tl.load(
                rank_load_ptr + r.to(tl.int64) * stride_rank_load
            ).to(tl.int64)
            w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
                tl.int64
            )
            w_eff = tl.where(
                source_rank == r,
                w,
                (w * local_pref_denom) // local_pref_numer,
            )
            if world_size <= 64:
                present = ((candidate_mask_lo >> r.to(tl.uint64)) & 1) == 1
            elif world_size <= 128:
                if r < 64:
                    present = ((candidate_mask_lo >> r.to(tl.uint64)) & 1) == 1
                else:
                    present = ((candidate_mask_hi >> (r - 64).to(tl.uint64)) & 1) == 1
            else:
                present = tl.full([BLOCK_SIZE], source_rank == r, dtype=tl.int1)
                for k in range(topk):
                    k_eid = tl.load(
                        ids_row_ptr + k.to(tl.int64) * stride_ids_k,
                        mask=mask,
                        other=-1,
                    ).to(tl.int32)
                    k_valid = k_eid >= 0
                    k_rank = tl.minimum(
                        tl.maximum(k_eid // old_experts_per_rank, 0),
                        world_size - 1,
                    )
                    present = present | (k_valid & (k_rank == r))
            w_present = tl.where(present, w_eff, 0)
            pick = (total_w > 0) & present & (u >= cum) & (u < (cum + w_present))
            chosen = tl.where(pick, r, chosen)
            cum += w_present

    best_rank = tl.where(total_w > 0, chosen, best_rank)

    # Step 2: Compute shared expert ID and local mask.
    shared_expert_id = best_rank.to(tl.int64) * new_experts_per_rank + old_experts_per_rank
    shared_expert_id = tl.where(
        has_valid,
        shared_expert_id,
        tl.full([BLOCK_SIZE], local_marker, dtype=tl.int64),
    )

    # Step 3: Copy and remap topk_ids, copy weights.
    out_row_offset = token_idx * (topk + 1)
    out_ids_row_ptr = expanded_ids_ptr + out_row_offset
    out_weights_row_ptr = expanded_weights_ptr + out_row_offset
    for k in range(topk):
        k_i64 = k.to(tl.int64)
        old_id = tl.load(
            ids_row_ptr + k_i64 * stride_ids_k, mask=mask, other=-1
        ).to(tl.int64)
        valid_id = old_id >= 0
        new_id = tl.where(valid_id, old_id + (old_id // old_experts_per_rank), old_id)
        tl.store(out_ids_row_ptr + k_i64, new_id, mask=mask)

        val = tl.load(
            weights_row_ptr + k_i64 * stride_weights_k, mask=mask, other=0.0
        )
        val = tl.where(valid_id, val, 0.0)
        tl.store(out_weights_row_ptr + k_i64, val, mask=mask)

    # Step 4: Write shared expert column.
    tl.store(
        out_ids_row_ptr + topk,
        shared_expert_id,
        mask=mask,
    )
    tl.store(
        out_weights_row_ptr + topk,
        tl.where(has_valid, shared_weight, 0.0),
        mask=mask,
    )


def materialize_waterfill_dispatch_fused(
    topk_ids: Tensor,
    topk_weights: Tensor,
    rank_load: Tensor,
    num_routed_experts: int,
    world_size: int,
    source_rank: int,
    shared_weight: float,
    allow_all_ranks: bool = False,
    target_total: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Run fused Waterfill rank selection and DeepEP TopK expansion.

    The Triton kernel intentionally selects each token's shared-expert rank and
    writes the expanded DeepEP TopK layout in one pass.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if num_routed_experts <= 0 or num_routed_experts % world_size != 0:
        raise ValueError(
            f"num_routed_experts ({num_routed_experts}) must be positive and "
            f"divisible by world_size ({world_size})"
        )
    if not (0 <= source_rank < world_size):
        raise ValueError(
            f"source_rank must be in [0, {world_size}), got {source_rank}"
        )
    if topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError(
            f"topk_ids and topk_weights must be 2D tensors, got "
            f"{topk_ids.ndim}D and {topk_weights.ndim}D"
        )
    if topk_ids.shape != topk_weights.shape:
        raise ValueError(
            f"topk_ids shape {tuple(topk_ids.shape)} does not match "
            f"topk_weights shape {tuple(topk_weights.shape)}"
        )
    if topk_ids.shape[1] <= 0:
        raise ValueError(f"topk must be positive, got {topk_ids.shape[1]}")
    if rank_load.ndim != 1 or rank_load.shape[0] != world_size:
        raise ValueError(
            f"rank_load must be 1D with shape ({world_size},), got {tuple(rank_load.shape)}"
        )
    if topk_ids.device != topk_weights.device or topk_ids.device != rank_load.device:
        raise ValueError(
            f"topk_ids ({topk_ids.device}), topk_weights ({topk_weights.device}), "
            f"and rank_load ({rank_load.device}) must be on the same device"
        )

    num_tokens = topk_ids.shape[0]
    topk = topk_ids.shape[1]
    old_experts_per_rank = num_routed_experts // world_size
    new_experts_per_rank = old_experts_per_rank + 1
    device = topk_ids.device

    if num_tokens == 0:
        return _empty_expanded(topk_ids, topk_weights)

    expanded_topk_ids = torch.empty(
        num_tokens, topk + 1, dtype=topk_ids.dtype, device=device
    )
    expanded_topk_weights = torch.empty(
        num_tokens, topk + 1, dtype=topk_weights.dtype, device=device
    )
    BLOCK_SIZE = 256
    WORLD_SIZE_P2 = triton.next_power_of_2(world_size)
    grid = ((num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    _waterfill_expand_kernel[grid](
        topk_ids,
        topk_weights,
        rank_load,
        expanded_topk_ids,
        expanded_topk_weights,
        num_tokens,
        topk_ids.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        rank_load.stride(0),
        topk,
        old_experts_per_rank,
        new_experts_per_rank,
        world_size,
        WORLD_SIZE_P2,
        source_rank,
        shared_weight,
        LOCAL_SHARED_MARKER,
        _LOCAL_PREF_NUMER,
        _LOCAL_PREF_DENOM,
        target_total,
        allow_all_ranks,
        BLOCK_SIZE,
    )

    return expanded_topk_ids, expanded_topk_weights
