from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kv_canary.consts import TOKEN_TO_KV_SLOT_PADDING
from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.srt.kv_canary.radix_cache_walker import walk_radix_cache_for_canary
from sglang.srt.kv_canary.storage.api import PoolKind

if TYPE_CHECKING:
    from sglang.srt.kv_canary.storage.api import CanaryBand
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


def build_verify_plan_radix_sweep(
    *,
    radix_cache: BasePrefixCache,
    band: CanaryBand,
    unlocked_only: bool = False,
) -> VerifyPlan:
    """Verify every resident slot and its predecessor in the same band."""
    device = radix_cache.req_to_token_pool.req_to_token.device

    walk_result = walk_radix_cache_for_canary(
        radix_cache=radix_cache,
        unlocked_only=unlocked_only,
        swa_resident_only=band.kind is PoolKind.SWA,
    )
    slot_indices = walk_result.slot_indices.to(device)
    positions = walk_result.positions.to(device)
    prev_slot_indices = walk_result.prev_slot_indices.to(device)

    # The walker emits -1 at both the root and an evicted SWA parent.
    # Only the root uses the chain anchor. Skip just the link across eviction.
    boundary = -1
    if band.kind is PoolKind.SWA:
        boundary = torch.where(positions == 0, -1, TOKEN_TO_KV_SLOT_PADDING)
    slot_indices = band.resolve_rows(slot_indices)
    prev_slot_indices = torch.where(
        prev_slot_indices == -1, boundary, band.resolve_rows(prev_slot_indices)
    )

    num_valid = int(slot_indices.shape[0])
    verify_plan = VerifyPlan.allocate(verify_capacity=max(1, num_valid), device=device)

    verify_plan.verify_slot_indices[:num_valid].copy_(slot_indices)
    verify_plan.verify_expected_positions[:num_valid].copy_(positions)
    verify_plan.verify_prev_slot_indices[:num_valid].copy_(prev_slot_indices)
    verify_plan.verify_num_valid.fill_(num_valid)
    verify_plan.enable.fill_(1)

    return verify_plan
