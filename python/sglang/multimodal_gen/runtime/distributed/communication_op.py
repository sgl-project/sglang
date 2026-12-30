# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/communication_op.py

from collections.abc import Sequence

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    GroupCoordinator,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_cfg_group,
    get_sp_group,
    get_tp_group,
)


def _resolve_process_group(
    group: GroupCoordinator | dist.ProcessGroup | None,
) -> dist.ProcessGroup | None:
    if isinstance(group, GroupCoordinator):
        return group.device_group
    return group


def _normalize_dim(tensor: torch.Tensor, dim: int) -> int:
    if not (-tensor.dim() <= dim < tensor.dim()):
        raise IndexError(
            f"Invalid dim ({dim}) for tensor with shape {tuple(tensor.shape)}"
        )
    return dim if dim >= 0 else dim + tensor.dim()


def sequence_counts(
    total: int, group: GroupCoordinator | dist.ProcessGroup | None
) -> tuple[int, ...]:
    pg = _resolve_process_group(group)
    size = dist.get_world_size(pg) if pg is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(
    value: torch.Tensor,
    group: GroupCoordinator | dist.ProcessGroup | None,
    dim: int = 0,
) -> torch.Tensor:
    pg = _resolve_process_group(group)
    if pg is None:
        return value
    dim = _normalize_dim(value, dim)
    counts = sequence_counts(value.shape[dim], pg)
    rank = dist.get_rank(pg)
    return value.narrow(dim, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(
    value: torch.Tensor,
    counts: Sequence[int],
    group: GroupCoordinator | dist.ProcessGroup | None,
    dim: int = 0,
) -> torch.Tensor:
    pg = _resolve_process_group(group)
    if pg is None or sum(counts) == 0:
        return value
    dim = _normalize_dim(value, dim)
    world_size = len(counts)
    if world_size == 1:
        return value
    width = max(counts)
    if dim != 0:
        value = value.movedim(dim, 0)
    if min(counts) == width:
        gathered = value.new_empty((world_size * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=pg)
    else:
        padded = value.new_zeros((width, *value.shape[1:]))
        if value.shape[0] > 0:
            padded[: value.shape[0]] = value
        raw = value.new_empty((world_size * width, *value.shape[1:]))
        dist.all_gather_into_tensor(raw, padded, group=pg)
        gathered = torch.cat(
            [
                raw[rank * width : rank * width + count]
                for rank, count in enumerate(counts)
            ],
            dim=0,
        )
    return gathered if dim == 0 else gathered.movedim(0, dim).contiguous()


def reduce_scatter_sequence(
    value: torch.Tensor,
    counts: Sequence[int],
    group: GroupCoordinator | dist.ProcessGroup | None,
    dim: int = 0,
) -> torch.Tensor:
    pg = _resolve_process_group(group)
    if pg is None or sum(counts) == 0:
        return value
    dim = _normalize_dim(value, dim)
    world_size = len(counts)
    if world_size == 1:
        return value
    width = max(counts)
    if dim != 0:
        value = value.movedim(dim, 0)
    if min(counts) == width:
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, value.contiguous(), group=pg)
    else:
        padded = value.new_zeros((world_size, width, *value.shape[1:]))
        start = 0
        for rank, count in enumerate(counts):
            if count > 0:
                padded[rank, :count] = value[start : start + count]
            start += count
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, padded.flatten(0, 1).contiguous(), group=pg)
        output = output[: counts[dist.get_rank(pg)]]
    return output if dim == 0 else output.movedim(0, dim).contiguous()


def tensor_model_parallel_all_reduce(
    input_: torch.Tensor, tp_group: GroupCoordinator | dist.ProcessGroup | None = None
) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    tp_group = tp_group or get_tp_group()
    return tp_group.all_reduce(input_)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor,
    dim: int = -1,
    tp_group: GroupCoordinator | dist.ProcessGroup | None = None,
    counts: Sequence[int] | None = None,
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    tp_group = tp_group or get_tp_group()
    if counts is not None:
        return gather_sequence(input_, counts, tp_group, dim=dim)
    return tp_group.all_gather(input_, dim)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor,
    dim: int = 0,
    tp_group: GroupCoordinator | dist.ProcessGroup | None = None,
    counts: Sequence[int] | None = None,
) -> torch.Tensor:
    """Reduce-scatter the input tensor across model parallel group."""
    tp_group = tp_group or get_tp_group()
    if counts is not None:
        return reduce_scatter_sequence(input_, counts, tp_group, dim=dim)
    return tp_group.reduce_scatter(input_, dim)


# TODO: remove model, make it sequence_parallel
def sequence_model_parallel_all_to_all_4D(
    input_: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1
) -> torch.Tensor:
    """All-to-all communication of 4D tensors (e.g. QKV matrices) across sequence parallel group."""
    return get_sp_group().all_to_all_4D(input_, scatter_dim, gather_dim)


def sequence_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_sp_group().all_gather(input_, dim)


def sequence_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across sequence parallel group."""
    return get_sp_group().all_reduce(input_)


def cfg_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1, separate_tensors: bool = False
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_cfg_group().all_gather(input_, dim, separate_tensors)


def cfg_model_parallel_all_reduce(
    input_: torch.Tensor,
    op: torch._C._distributed_c10d.ReduceOp = torch._C._distributed_c10d.ReduceOp.SUM,
) -> torch.Tensor:
    """All-reduce the input tensor across CFG parallel group."""
    if not input_.is_contiguous():
        input_ = input_.contiguous()
    return get_cfg_group().all_reduce(input_, op=op)
