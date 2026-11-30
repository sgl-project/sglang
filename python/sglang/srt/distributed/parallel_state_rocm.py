"""ROCm policy for reusing the TP coordinator as the DCP group."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


def dcp_can_reuse_tp(
    *,
    dcp_size: int,
    tp_size: int,
    tp_group: GroupCoordinator,
    world_group: GroupCoordinator,
) -> bool:
    if dcp_size != tp_size:
        return False
    # DCP must not reach an enabled TP QuickAllReduce.
    # A quantized QR regime would round DCP's bf16 MHA-merge all-reduce.
    # A disabled QR never dispatches.
    qr_runs = tp_group.qr_comm is not None and not tp_group.qr_comm.disabled
    return not _any_rank(flag=qr_runs, world_group=world_group)


def _any_rank(*, flag: bool, world_group: GroupCoordinator) -> bool:
    # Every rank must agree: the fallback builds the DCP groups collectively.
    if world_group.world_size == 1:
        return flag
    value = torch.tensor([int(flag)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        tensor=value, op=torch.distributed.ReduceOp.MAX, group=world_group.cpu_group
    )
    return bool(value.item())
