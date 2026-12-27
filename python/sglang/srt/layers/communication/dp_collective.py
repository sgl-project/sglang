from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm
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


class Mxfp8FinalizeTarget(NamedTuple):
    output: torch.Tensor
    comm_key: str

    def finalize(self, deferred, shared: torch.Tensor) -> torch.Tensor:
        rows = deferred.gemm2_out
        indices = deferred.expanded_idx_to_permuted_idx
        weights = deferred.expert_weights
        if not (
            rows.dtype == shared.dtype == torch.bfloat16
            and indices.dtype == torch.int32
            and weights.dtype == torch.float32
            and rows.shape[-1] == 6144
            and shared.shape == (384, 6144)
            and indices.numel() >= 384 * 8
            and weights.numel() >= 384 * 8
            and all(
                t.device == self.output.device and t.is_contiguous()
                for t in (rows, indices, weights, shared)
            )
        ):
            # Restore the ordinary two-round partial. The FFN exit sees a
            # different buffer and performs its original reduce-scatter.
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                finalize_flashinfer_trtllm_deferred_output,
            )

            return finalize_flashinfer_trtllm_deferred_output(deferred, None) + shared
        from sglang.srt.utils.log_utils import print_info_once

        print_info_once("Running fused MXFP8 decode finalize and DP reduce-scatter.")
        sp_collective.mxfp8_finalize_reduce_scatter(
            rows.view(-1, rows.shape[-1]),
            indices.view(-1)[: 384 * 8],
            weights.view(-1, 8)[:384],
            shared,
            self.output,
            self.comm_key,
        )
        return self.output


def prepare_mxfp8_finalize_target(group, source, sizes):
    """Match the same equal-shard push decision as ordinary dp_reduce_scatterv."""
    from sglang.srt.layers.dp_attention import (
        get_local_dp_buffer,
        get_local_dp_buffer_len,
    )

    if (
        group.world_size != 8
        or source.shape != (384, 6144)
        or get_local_dp_buffer_len() != 48
        or (sizes is not None and (len(sizes) != 8 or any(n != 48 for n in sizes)))
    ):
        return None
    output = get_local_dp_buffer(group)
    if _prepare(group, source, output, output, gather=False) is None:
        return None
    return Mxfp8FinalizeTarget(output, group._dp_collective_key)
