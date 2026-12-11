# SPDX-License-Identifier: Apache-2.0
"""NVLink subgroup collectives for vocab-parallel LM head."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


def _restore_lamport_zero(bits: torch.Tensor) -> torch.Tensor:
    return torch.where(bits == -2147483648, 0, bits)


def pack_and_gather_draft_meta(
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    anchor: torch.Tensor,
    step_temperatures: torch.Tensor,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [bs] anchor + temp into 16B-aligned [bs, 4] int32 and strip Lamport bit."""
    meta = torch.empty((bs, 4), dtype=torch.int32, device=anchor.device)
    meta[:, 0].copy_(anchor[:bs].to(torch.int32))
    meta[:, 1].copy_(
        step_temperatures[:bs].to(torch.float32).contiguous().view(torch.int32)
    )
    meta[:, 2:].zero_()
    gathered = gather_stacked(meta.view(torch.float32)).view(torch.int32)
    vp_anchors = _restore_lamport_zero(gathered[:, 0]).to(torch.int64)
    vp_temps = gathered[:, 1].view(torch.float32).abs()
    return vp_anchors, vp_temps


def vp_group_verify_plan(
    group: GroupCoordinator,
    *,
    can_vp_sharded: bool,
    need_draft_fallback: bool,
    has_target_shard: bool,
    has_draft_shard: bool,
) -> tuple[bool, bool]:
    """Agree across VP ranks on ``(use_vp_sharded, gather_draft_fallback)`` on CPU."""
    if group.world_size <= 1:
        use_sharded = bool(can_vp_sharded)
        return use_sharded, (not use_sharded and bool(need_draft_fallback))
    buf = torch.tensor(
        [
            0 if can_vp_sharded else 1,
            int(need_draft_fallback),
            int(has_target_shard),
            int(has_draft_shard),
        ],
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(
        buf, op=torch.distributed.ReduceOp.SUM, group=group.cpu_group
    )
    if any(count not in (0, group.world_size) for count in buf[2:].tolist()):
        raise RuntimeError(
            "LM-head VP peers produced inconsistent verify or draft layouts."
        )
    use_sharded = int(buf[0].item()) == 0
    return use_sharded, (not use_sharded and int(buf[1].item()) > 0)


def pack_and_gather_verify_meta(
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    *,
    bsg: int,
    slots: int,
    device: torch.device,
    candidates: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    has_sim_len: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Pack [bs, slots] candidates + [bs] temp (+ optional sim_len) into 16B-aligned int32."""
    include_sim = has_sim_len or simulated_num_correct_drafts is not None
    needed_cols = slots + (2 if include_sim else 1)
    packed_cols = ((needed_cols + 3) // 4) * 4
    pack = torch.zeros((bsg, packed_cols), dtype=torch.int32, device=device)
    if candidates is not None and temperatures is not None:
        bs = candidates.shape[0]
        pack[:bs, :slots].copy_(candidates.to(torch.int32))
        pack[:bs, slots].copy_(
            temperatures[:bs].to(torch.float32).contiguous().view(torch.int32)
        )
        if simulated_num_correct_drafts is not None and bs > 0:
            sim_col = simulated_num_correct_drafts.to(torch.int32).reshape(-1)
            if sim_col.numel() == 1:
                pack[:bs, slots + 1].fill_(sim_col[0])
            else:
                pack[:bs, slots + 1].copy_(sim_col[:bs])
    gathered = gather_stacked(pack.view(torch.float32)).view(torch.int32)
    vp_cands = _restore_lamport_zero(gathered[:, :slots]).to(torch.int64).contiguous()
    vp_temps = gathered[:, slots].view(torch.float32).abs().contiguous()
    vp_sim_lens = (
        _restore_lamport_zero(gathered[:, slots + 1]).contiguous()
        if include_sim
        else None
    )
    return vp_cands, vp_temps, vp_sim_lens
