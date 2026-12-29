"""ROCm collective dispatch and process group policies."""

from __future__ import annotations

import math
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
    elastic_ep: bool,
) -> bool:
    # Elastic EP joiners initialize only part of the world,
    # so the world vote below could hang.
    if elastic_ep or dcp_size != tp_size:
        return False
    # An enabled TP QR must not serve DCP (see use_quick_allreduce=False on its group).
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


_LAMPORT_AR_RMS_MAX_ROWS = 16


def maybe_lamport_fused_allreduce_rmsnorm(
    ca_comm,
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Small decode batches on gfx950: aiter's
    barrier-free Lamport all-reduce followed by aiter's fused add + RMSNorm,
    which beats the barrier-based allreduce_fusion kernels at these sizes
    and gives the same bits (the fusion also rounds the sum to BF16 before
    the residual add). None when it does not take the call."""
    if (
        not getattr(ca_comm, "lamport_enabled", False)
        or input_.dim() != 2
        or input_.dtype != torch.bfloat16
        or not input_.is_contiguous()
        or residual_inp_.shape != input_.shape
        or residual_inp_.dtype != input_.dtype
        or not residual_inp_.is_contiguous()
        or weight_.dtype != input_.dtype
        or weight_.numel() != input_.shape[-1]
        or not 0 < input_.shape[0] <= _LAMPORT_AR_RMS_MAX_ROWS
        or not ca_comm.should_custom_ar(input_)
        # Warmup and piecewise split ops keep the existing handling.
        or (
            getattr(ca_comm, "_IS_CAPTURING", False)
            and not torch.cuda.is_current_stream_capturing()
        )
    ):
        return None
    from aiter import rmsnorm2d_fwd_with_add

    reduced = ca_comm.custom_all_reduce(input_)
    if reduced is None:
        return None
    out = torch.empty_like(input_)
    residual_out = torch.empty_like(input_)
    rmsnorm2d_fwd_with_add(out, reduced, residual_inp_, residual_out, weight_, eps)
    return out, residual_out


def _aiter_input_pool(ca_comm):
    if ca_comm is None or getattr(ca_comm, "disabled", True):
        return None
    pool = getattr(ca_comm, "_pool", None)
    if pool is None:
        return None
    try:
        return pool["input"]
    except KeyError:  # a pool built without an input buffer
        return None


def aiter_input_pool_view(
    ca_comm, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor | None:
    """A tensor at the start of aiter's registered input pool, for a producer
    whose output goes straight into this group's next aiter collective; None
    when unavailable. The view is valid only until the next aiter collective
    of this group stages an input."""
    buf = _aiter_input_pool(ca_comm)
    if buf is None:
        return None
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes == 0 or nbytes > buf.max_size:
        return None
    try:
        backing = buf.tensor
    except RuntimeError:
        return None  # raw pool without a torch tensor
    return backing[:nbytes].view(dtype).view(shape)


def is_aiter_input_pool(ca_comm, t: torch.Tensor) -> bool:
    buf = _aiter_input_pool(ca_comm)
    return buf is not None and t.data_ptr() == buf.data_ptr and t.is_contiguous()
