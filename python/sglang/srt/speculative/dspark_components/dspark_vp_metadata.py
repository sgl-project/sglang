# SPDX-License-Identifier: Apache-2.0
"""Metadata packing and collective decisions for DSpark vocabulary parallelism."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.runtime_context import get_stream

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


_PLAN_CUDA_BUFS: dict[
    tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_plan_cuda_bufs(
    group: GroupCoordinator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (id(group), group.device)
    bufs = _PLAN_CUDA_BUFS.get(key)
    if bufs is None:
        gpu_buf = torch.empty((4,), dtype=torch.int32, device=group.device)
        pin_in = torch.empty((4,), dtype=torch.int32, pin_memory=True)
        pin_out = torch.empty((4,), dtype=torch.int32, pin_memory=True)
        bufs = (gpu_buf, pin_in, pin_out)
        _PLAN_CUDA_BUFS[key] = bufs
    return bufs


def vp_group_verify_plan(
    group: GroupCoordinator,
    *,
    can_vp_sharded: bool,
    need_draft_fallback: bool,
    has_target_shard: bool,
    has_draft_shard: bool,
    spans_replicas: bool = True,
) -> tuple[bool, bool]:
    """Agree across VP ranks on ``(use_vp_sharded, gather_draft_fallback)``."""
    if group.world_size <= 1 or not spans_replicas:
        use_sharded = bool(can_vp_sharded)
        return use_sharded, (not use_sharded and bool(need_draft_fallback))
    # These flags are host metadata. A dedicated stream can exchange them
    # without waiting for unrelated kernels queued on the forward stream.
    use_cuda = group.device.type == "cuda"
    if use_cuda:
        plan_stream = get_stream("dspark_verify_plan")
        pynccl = group.get_available_pynccl_comm()
        with torch.cuda.stream(plan_stream):
            # Keep first allocation and use on the same stream.
            gpu_buf, pin_in, pin_out = _get_plan_cuda_bufs(group)
            pin_in[0] = int(not can_vp_sharded)
            pin_in[1] = int(need_draft_fallback)
            pin_in[2] = int(has_target_shard)
            pin_in[3] = int(has_draft_shard)
            gpu_buf.copy_(pin_in, non_blocking=True)
            if pynccl is not None:
                with pynccl.change_state(enable=True):
                    pynccl.all_reduce(
                        gpu_buf,
                        op=torch.distributed.ReduceOp.SUM,
                        stream=plan_stream,
                    )
            else:
                torch.distributed.all_reduce(
                    gpu_buf,
                    op=torch.distributed.ReduceOp.SUM,
                    group=group.device_group,
                )
            pin_out.copy_(gpu_buf, non_blocking=True)
        plan_stream.synchronize()
        vetoes, fallbacks, targets, drafts = pin_out.tolist()
    else:
        flags = torch.tensor(
            [
                int(not can_vp_sharded),
                int(need_draft_fallback),
                int(has_target_shard),
                int(has_draft_shard),
            ],
            dtype=torch.int32,
            device="cpu",
        )
        torch.distributed.all_reduce(
            flags,
            op=torch.distributed.ReduceOp.SUM,
            group=group.cpu_group,
        )
        vetoes, fallbacks, targets, drafts = flags.tolist()
    if any(count not in (0, group.world_size) for count in (targets, drafts)):
        raise RuntimeError(
            "LM-head VP peers produced inconsistent verify or draft layouts."
        )
    return vetoes == 0, vetoes != 0 and fallbacks > 0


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
