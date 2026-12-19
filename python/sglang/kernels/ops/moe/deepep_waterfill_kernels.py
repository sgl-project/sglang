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
    topk: tl.constexpr,
    experts_per_rank,
    world_size: tl.constexpr,
    stride_ids_t,
    stride_ids_k,
    BLOCK_SIZE: tl.constexpr,
):
    """Count routed tokens per rank using block-level histogram."""
    pid = tl.program_id(0).to(tl.int64)
    token_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = token_idx < num_tokens
    row_base = token_idx * stride_ids_t

    for r in range(world_size):
        rank_count = tl.zeros([BLOCK_SIZE], dtype=tl.int64)

        for k in range(topk):
            expert_id = tl.load(
                topk_ids_ptr + row_base + k * stride_ids_k, mask=mask, other=-1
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
    stride_w_t,
    stride_w_k,
    topk: tl.constexpr,
    old_experts_per_rank,
    new_experts_per_rank,
    world_size: tl.constexpr,
    WORLD_SIZE_POW2: tl.constexpr,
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

    ids_row_base = token_idx * stride_ids_t
    w_row_base = token_idx * stride_w_t
    exp_row_base = token_idx * (topk + 1)

    r_idx = tl.arange(0, WORLD_SIZE_POW2)
    rank_load_vec = tl.load(rank_load_ptr + r_idx, mask=r_idx < world_size, other=0).to(
        tl.int64
    )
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
    inf_count = tl.full([BLOCK_SIZE], 1 << 62, dtype=tl.int64)
    source_count = tl.load(rank_load_ptr + source_rank).to(tl.int64)
    best_count = tl.where(mask, source_count, inf_count)
    best_rank = tl.full([BLOCK_SIZE], source_rank, dtype=tl.int64)
    has_valid = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    src_rank_i64 = tl.full([BLOCK_SIZE], source_rank, dtype=tl.int64)
    src_rank_u32 = tl.full([BLOCK_SIZE], source_rank, dtype=tl.uint32)

    # 128-bit candidate mask (two uint64 limbs) covers up to 128 EP ranks in
    # registers with zero extra global loads; larger worlds scan topk directly.
    USE_MASK64: tl.constexpr = (not ALLOW_ALL_RANKS) and (world_size <= 64)
    USE_MASK128: tl.constexpr = ((not ALLOW_ALL_RANKS) and (world_size > 64)) and (
        world_size <= 128
    )
    if USE_MASK64 or USE_MASK128:
        src_u64 = src_rank_i64.to(tl.uint64)
        one_u64 = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64)
        zero_u64 = tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
        cand_mask_lo = tl.where(source_rank < 64, one_u64 << (src_u64 & 63), zero_u64)
        cand_mask_hi = tl.where(source_rank >= 64, one_u64 << (src_u64 & 63), zero_u64)
    else:
        cand_mask_lo = tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
        cand_mask_hi = tl.zeros([BLOCK_SIZE], dtype=tl.uint64)

    if ALLOW_ALL_RANKS:
        for r in range(world_size):
            target_count = tl.load(rank_load_ptr + r).to(tl.int64)
            better = (
                target_count * local_pref_numer < best_count * local_pref_denom
            ) & mask
            best_count = tl.where(better, target_count, best_count)
            best_rank = tl.where(
                better, tl.full([BLOCK_SIZE], r, dtype=tl.int64), best_rank
            )

    for k in range(topk):
        expert_id = tl.load(
            topk_ids_ptr + ids_row_base + k * stride_ids_k, mask=mask, other=-1
        ).to(tl.int64)
        valid = expert_id >= 0
        has_valid = has_valid | valid

        if not ALLOW_ALL_RANKS:
            target_rank = expert_id // old_experts_per_rank
            target_rank = tl.minimum(tl.maximum(target_rank, 0), world_size - 1)
            if USE_MASK64:
                shift_amt = tl.where(valid, target_rank.to(tl.uint64), 0)
                bit = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << shift_amt
                cand_mask_lo = tl.where(valid & mask, cand_mask_lo | bit, cand_mask_lo)
            elif USE_MASK128:
                tr_u64 = tl.where(valid, target_rank.to(tl.uint64), 0)
                bit = tl.full([BLOCK_SIZE], 1, dtype=tl.uint64) << (tr_u64 & 63)
                is_hi = target_rank >= 64
                cand_mask_lo = tl.where(
                    valid & mask & (~is_hi), cand_mask_lo | bit, cand_mask_lo
                )
                cand_mask_hi = tl.where(
                    valid & mask & is_hi, cand_mask_hi | bit, cand_mask_hi
                )

            target_count = tl.load(
                rank_load_ptr + target_rank, mask=mask & valid, other=1 << 62
            ).to(tl.int64)

            better = (
                (target_count * local_pref_numer < best_count * local_pref_denom)
                & valid
                & mask
            )
            best_count = tl.where(better, target_count, best_count)
            best_rank = tl.where(better, target_rank, best_rank)

    # Compute effective waterfill weight per rank as a scalar (avoiding
    # per-lane 64-bit integer division across BLOCK_SIZE tokens).
    total_w = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    for r in range(world_size):
        rank_load_r = tl.load(rank_load_ptr + r).to(tl.int64)
        w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
            tl.int64
        )
        w_eff = tl.where(
            source_rank == r, w, (w * local_pref_denom) // local_pref_numer
        )
        if ALLOW_ALL_RANKS:
            total_w += w_eff
        elif USE_MASK64:
            present = (
                (cand_mask_lo >> tl.full([BLOCK_SIZE], r, dtype=tl.uint64)) & 1
            ) == 1
            total_w += tl.where(present, w_eff, 0)
        elif USE_MASK128:
            if r < 64:
                present = (
                    (cand_mask_lo >> tl.full([BLOCK_SIZE], r, dtype=tl.uint64)) & 1
                ) == 1
            else:
                present = (
                    (cand_mask_hi >> tl.full([BLOCK_SIZE], r - 64, dtype=tl.uint64)) & 1
                ) == 1
            total_w += tl.where(present, w_eff, 0)
        else:
            present = src_rank_i64 == r
            for k in range(topk):
                eid = tl.load(
                    topk_ids_ptr + ids_row_base + k * stride_ids_k, mask=mask, other=-1
                ).to(tl.int64)
                valid_k = eid >= 0
                tr = tl.minimum(
                    tl.maximum(eid // old_experts_per_rank, 0), world_size - 1
                )
                present = present | (valid_k & (tr == r))
            total_w += tl.where(present, w_eff, 0)

    token_seed = token_idx.to(tl.uint32) ^ (
        src_rank_u32 * tl.full([BLOCK_SIZE], 0x9E3779B9, dtype=tl.uint32)
    )
    token_seed = token_seed * tl.full([BLOCK_SIZE], 1664525, dtype=tl.uint32) + tl.full(
        [BLOCK_SIZE], 1013904223, dtype=tl.uint32
    )
    # Guard divisor against 0 before modulo since tl.where evaluates both arms.
    # token_seed is uint32 (<= 2^32 - 1), so if total_w > 2^32 - 1 then
    # token_seed % total_w == token_seed; otherwise fast 32-bit uint32 modulo is exact.
    fits_u32 = (total_w > 0) & (total_w <= 0xFFFFFFFF)
    safe_w_u32 = tl.where(fits_u32, total_w, 1).to(tl.uint32)
    u_u32 = (token_seed % safe_w_u32).to(tl.int64)
    u = tl.where(
        total_w > 0,
        tl.where(fits_u32, u_u32, token_seed.to(tl.int64)),
        0,
    )

    chosen = src_rank_i64
    cum = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    for r in range(world_size):
        rank_load_r = tl.load(rank_load_ptr + r).to(tl.int64)
        w = tl.where(target_total > rank_load_r, target_total - rank_load_r, 0).to(
            tl.int64
        )
        w_eff = tl.where(
            source_rank == r, w, (w * local_pref_denom) // local_pref_numer
        )
        if ALLOW_ALL_RANKS:
            present = tl.full([BLOCK_SIZE], 1, dtype=tl.int1)
            w_vec = w_eff
        elif USE_MASK64:
            present = (
                (cand_mask_lo >> tl.full([BLOCK_SIZE], r, dtype=tl.uint64)) & 1
            ) == 1
            w_vec = tl.where(present, w_eff, 0)
        elif USE_MASK128:
            if r < 64:
                present = (
                    (cand_mask_lo >> tl.full([BLOCK_SIZE], r, dtype=tl.uint64)) & 1
                ) == 1
            else:
                present = (
                    (cand_mask_hi >> tl.full([BLOCK_SIZE], r - 64, dtype=tl.uint64)) & 1
                ) == 1
            w_vec = tl.where(present, w_eff, 0)
        else:
            present = src_rank_i64 == r
            for k in range(topk):
                eid = tl.load(
                    topk_ids_ptr + ids_row_base + k * stride_ids_k, mask=mask, other=-1
                ).to(tl.int64)
                valid_k = eid >= 0
                tr = tl.minimum(
                    tl.maximum(eid // old_experts_per_rank, 0), world_size - 1
                )
                present = present | (valid_k & (tr == r))
            w_vec = tl.where(present, w_eff, 0)

        pick = (total_w > 0) & present & (u >= cum) & (u < (cum + w_vec))
        chosen = tl.where(pick, r, chosen)
        cum += w_vec

    best_rank = tl.where(total_w > 0, chosen, best_rank)

    # Step 2: Compute shared expert ID and local mask.
    is_local = best_rank == source_rank
    local_shared_id = source_rank * new_experts_per_rank + old_experts_per_rank
    remote_shared_id = best_rank * new_experts_per_rank + old_experts_per_rank
    shared_expert_id = tl.where(
        is_local,
        tl.full([BLOCK_SIZE], local_shared_id, dtype=tl.int64),
        remote_shared_id,
    ).to(tl.int64)
    shared_expert_id = tl.where(
        has_valid,
        shared_expert_id,
        tl.full([BLOCK_SIZE], local_marker, dtype=tl.int64),
    )

    # Step 3: Copy and remap topk_ids, copy weights.
    for k in range(topk):
        old_id = tl.load(
            topk_ids_ptr + ids_row_base + k * stride_ids_k, mask=mask, other=-1
        ).to(tl.int64)
        valid_id = old_id >= 0
        new_id = tl.where(valid_id, old_id + (old_id // old_experts_per_rank), old_id)
        tl.store(expanded_ids_ptr + exp_row_base + k, new_id, mask=mask)

    for k in range(topk):
        val = tl.load(
            topk_weights_ptr + w_row_base + k * stride_w_k, mask=mask, other=0.0
        )
        expert_id = tl.load(
            topk_ids_ptr + ids_row_base + k * stride_ids_k, mask=mask, other=-1
        ).to(tl.int64)
        val = tl.where(expert_id >= 0, val, 0.0)
        tl.store(expanded_weights_ptr + exp_row_base + k, val, mask=mask)

    # Step 4: Write shared expert column.
    tl.store(
        expanded_ids_ptr + exp_row_base + topk,
        shared_expert_id,
        mask=mask,
    )
    tl.store(
        expanded_weights_ptr + exp_row_base + topk,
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
    if not (0 <= source_rank < world_size):
        raise ValueError(f"source_rank ({source_rank}) must be in [0, {world_size})")
    if num_routed_experts <= 0 or num_routed_experts % world_size != 0:
        raise ValueError(
            f"num_routed_experts ({num_routed_experts}) must be a positive "
            f"multiple of world_size ({world_size})"
        )
    if rank_load.numel() < world_size:
        raise ValueError(
            f"rank_load has {rank_load.numel()} elements, need >= {world_size}"
        )

    num_tokens = topk_ids.shape[0]
    topk = topk_ids.shape[1]
    old_experts_per_rank = num_routed_experts // world_size
    new_experts_per_rank = old_experts_per_rank + 1
    device = topk_ids.device

    if num_tokens == 0:
        return _empty_expanded(topk_ids, topk_weights)

    if not rank_load.is_contiguous():
        rank_load = rank_load.contiguous()

    expanded_topk_ids = torch.empty(
        num_tokens, topk + 1, dtype=topk_ids.dtype, device=device
    )
    expanded_topk_weights = torch.empty(
        num_tokens, topk + 1, dtype=topk_weights.dtype, device=device
    )
    BLOCK_SIZE = 256
    WORLD_SIZE_POW2 = triton.next_power_of_2(world_size)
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
        topk,
        old_experts_per_rank,
        new_experts_per_rank,
        world_size,
        WORLD_SIZE_POW2,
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
