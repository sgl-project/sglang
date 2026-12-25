"""HCCL workarounds for Ascend collectives."""

import math
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Leave headroom below the observed ~260 MiB HCCL AllGather hang on Ascend 950DT.
_ATTN_TP_ALLGATHER_MAX_BYTES = 256 * 1024 * 1024


def reduce_scatter_as_all_reduce(
    group: "GroupCoordinator",
    output: torch.Tensor,
    input: torch.Tensor,
    sizes: list[int] | None = None,
) -> bool:
    """Work around HCCL EI0006 for Arch35 ReduceScatter."""
    if group.world_size <= 1:
        return False

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return False

    if sizes is None:
        if input.numel() != output.numel() * group.world_size:
            return False
        # reduce_scatter_single also accepts an explicit leading rank dimension.
        rows = output.numel()
        offset = rows * group.rank_in_group
    else:
        rows = output.shape[0]
        if (
            len(sizes) != group.world_size
            or rows != sizes[group.rank_in_group]
            or any(size < 0 for size in sizes)
            or sum(sizes) != input.shape[0]
            or output.shape[1:] != input.shape[1:]
        ):
            return False
        offset = sum(sizes[: group.rank_in_group])

    if (
        envs.SGLANG_NPU_DSA_OPTIMIZE_REDUCE_SCATTER.get()
        and sizes is None
        and group.world_size == 8
        and input.dtype == output.dtype == torch.bfloat16
        and output.ndim == 2
        and 0 < input.nbytes <= 1024**3
        and group is get_parallel().attn_tp_group
        and get_parallel().moe_ep_size == 8
    ):
        send = input.contiguous().view(-1, output.shape[1])
        # Eight 950DT ranks passed at 20 MiB and hit EI0006 at 22 MiB.
        if input.nbytes <= 20 * 1024**2:
            from sglang.srt.distributed.utils import reduce_scatter_single

            print_info_once("Arch35 attention uses native ReduceScatter")
            # The attention boundary passes a view of input as output.
            shard = torch.empty_like(output, memory_format=torch.contiguous_format)
            reduce_scatter_single(shard, send, group=group.device_group)
            output.copy_(shard)
            return True

        # Finish the exchange before writing a potentially aliased output.
        print_info_once("Arch35 attention ReduceScatter uses AllToAll + sum")
        received = input.new_empty((group.world_size, *output.shape))
        group.all_to_all_single(received.flatten(0, 1), send)
        torch.sum(received, dim=0, out=output)
        return True

    print_info_once("Arch35 ReduceScatter uses AllReduce + slice")
    # all_reduce sums in place; the caller still owns ``input``.
    reduced = group.all_reduce(input.clone(memory_format=torch.contiguous_format))
    if sizes is None:
        reduced = reduced.view(-1)
    output.copy_(reduced.narrow(0, offset, rows).view_as(output))
    return True


def attn_tp_all_gather(output: torch.Tensor, input: torch.Tensor):
    parallel = get_parallel()
    group = parallel.attn_tp_group

    if parallel.moe_ep_size <= 1:
        return group.all_gather_into_tensor(output, input)

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return group.all_gather_into_tensor(output, input)

    original = output
    tp_size = parallel.attn_tp_size
    local_rows = input.shape[0] if input.ndim else 0

    if tp_size <= 1 or local_rows == 0 or input.numel() == 0:
        group.all_gather_into_tensor(output, input)
        return output

    expected_rows = local_rows * tp_size

    # The collective only checks element counts, and callers may preallocate
    # the leading TP dim explicitly, e.g. [tp, rows, width]. That buffer is the
    # same rank-major layout as [tp * rows, width], so view it as rows.
    row_shape = (expected_rows, *input.shape[1:])
    if (
        output.is_contiguous()
        and output.ndim > input.ndim
        and output.numel() == math.prod(row_shape)
    ):
        output = output.view(row_shape)

    if (
        output.shape != row_shape
        or output.dtype != input.dtype
        or output.device != input.device
    ):
        raise ValueError(
            "Invalid Attention-TP AllGather buffers: "
            f"input={tuple(input.shape)} {input.dtype} {input.device}, "
            f"output={tuple(output.shape)} {output.dtype} {output.device}, "
            f"tp_size={tp_size}"
        )

    aggregate_row_bytes = tp_size * math.prod(input.shape[1:]) * input.element_size()
    chunk_rows = max(1, _ATTN_TP_ALLGATHER_MAX_BYTES // aggregate_row_bytes)

    if chunk_rows >= local_rows:
        group.all_gather_into_tensor(output, input)
        return original

    # One reusable scratch allocation for all chunks of this call.
    scratch = torch.empty(
        (tp_size * chunk_rows, *input.shape[1:]),
        dtype=input.dtype,
        device=input.device,
    )

    target = output.unflatten(0, (tp_size, local_rows))
    for start in range(0, local_rows, chunk_rows):
        n_rows = min(chunk_rows, local_rows - start)
        local_chunk = input.narrow(0, start, n_rows).contiguous()
        gathered = scratch.narrow(0, 0, tp_size * n_rows)
        group.all_gather_into_tensor(gathered, local_chunk)
        target[:, start : start + n_rows].copy_(
            gathered.unflatten(0, (tp_size, n_rows))
        )

    return original
