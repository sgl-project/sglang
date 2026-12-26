from __future__ import annotations

import torch

from sglang.kernels.arch.cuda_guard import is_cuda_sm
from sglang.kernels.ops.communication import sp_collective
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    v2_push_slot_bytes,
)


def _prepare(group, source, output, local, *, gather):
    if (
        group.world_size not in (4, 8)
        or local.ndim != 2
        or local.shape[1] != 6144
        or local.dtype != torch.bfloat16
        or source.dtype != output.dtype
        or not local.is_cuda
        or source.device != output.device
        or not source.is_contiguous()
        or not output.is_contiguous()
        or not 0 < local.shape[0] <= 128
        or source.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
    ):
        return None
    comm = group.ca_comm
    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or not is_cuda_sm(10, local.device)
    ):
        return None
    rows = local.shape[0]
    if gather:
        blocks = 32 if rows == 1 else 64 if rows <= 4 else 128
        tuning = sp_collective.Tuning(blocks, 512)
    else:
        tuning = sp_collective.Tuning(64 if rows <= 16 else 128, 256)
    push_slot_bytes = v2_push_slot_bytes(comm.group)
    if (
        push_slot_bytes is None
        or local.numel() * local.element_size() > push_slot_bytes
    ):
        return None
    if group._dp_collective_key is None:
        sp_collective.register_comm(
            lambda: comm.obj, world_size=group.world_size, key=group.unique_name
        )
        group._dp_collective_key = group.unique_name
    return tuning


def try_dp_all_gather(group, output, source) -> bool:
    if output.numel() != source.numel() * group.world_size:
        return False
    tuning = _prepare(group, source, output, source, gather=True)
    if tuning is None:
        return False
    sp_collective.all_gather(
        group.world_size,
        source,
        output,
        tuning=tuning,
        comm_key=group._dp_collective_key,
    )
    return True


def try_dp_reduce_scatter(group, output, source, sizes) -> bool:
    if source.numel() != output.numel() * group.world_size:
        return False
    if sizes is not None and (
        len(sizes) != group.world_size or any(size != output.shape[0] for size in sizes)
    ):
        return False
    tuning = _prepare(group, source, output, output, gather=False)
    if tuning is None:
        return False
    sp_collective.reduce_scatter_res(
        group.world_size,
        source,
        output,
        tuning=tuning,
        comm_key=group._dp_collective_key,
    )
    return True
