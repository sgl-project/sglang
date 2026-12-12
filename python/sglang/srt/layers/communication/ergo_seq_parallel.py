from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)

_RS_BLOCKS = 192
_AG_BLOCKS = 32
_BLOCK_SIZE = 1024


class MultimemPlane:
    def __init__(
        self,
        *,
        world_size: int,
        partial: torch.Tensor,
        partial_mc: int,
        gathered: torch.Tensor,
        gathered_mc: int,
        owner: object,
    ) -> None:
        self.world_size = world_size
        self.partial = partial
        self.partial_mc = partial_mc
        self.gathered = gathered
        self.gathered_mc = gathered_mc
        self._owner = owner

    @property
    def max_rows(self) -> int:
        return self.partial.shape[0]

    def fits(self, padded_rows: int, width: int) -> bool:
        return padded_rows <= self.max_rows and width == self.partial.shape[1]

    def partial_rows(self, padded_rows: int) -> torch.Tensor:
        return self.partial[:padded_rows]

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import sp_collective

        padded_rows = partial.shape[0]
        if not (partial.data_ptr() == self.partial.data_ptr()):
            raise ValueError(
                "Invalid tensor contract: partial.data_ptr() == self.partial.data_ptr()"
            )
        return sp_collective.reduce_scatter_pull(
            self.world_size,
            partial,
            partial.new_empty((padded_rows // self.world_size, partial.shape[1])),
            None,
            input_mc_ptr=self.partial_mc,
            tuning=sp_collective.Tuning(_RS_BLOCKS, _BLOCK_SIZE),
        )

    def all_gather(self, local_rows: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import sp_collective

        output = self.gathered[: local_rows.shape[0] * self.world_size]
        sp_collective.all_gather_direct(
            self.world_size,
            local_rows.contiguous(),
            output,
            output_mc_ptr=self.gathered_mc,
            tuning=sp_collective.Tuning(_AG_BLOCKS, _BLOCK_SIZE),
        )
        return output


def _max_pass_rows(world_size: int) -> int:
    schedule = get_schedule()
    chunked = schedule.chunked_prefill_size or 0
    rows = max(chunked, schedule.max_prefill_tokens or 0)
    return -(-rows // world_size) * world_size


@cache_once
def get_multimem_plane(hidden_size: int) -> Optional[MultimemPlane]:
    if (
        not envs.SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM.get()
        or torch.version.hip
        or not torch.cuda.is_available()
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        SymmetricBuffer,
        WorkspaceRequest,
        request_group_workspace,
    )

    coordinator = get_parallel().attn_tp_group
    world_size = coordinator.world_size
    rows = _max_pass_rows(world_size)
    if world_size == 1 or rows == 0:
        return None
    lease = request_group_workspace(
        coordinator, WorkspaceRequest(owner="ergo_seq_parallel", semaphores=1)
    )
    if lease is None or not lease.has_multicast:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: the attention TP group has no "
            "multicast symmetric workspace; the sequence-parallel extend keeps NCCL."
        )
        return None
    try:
        sp_collective.register_comm(lease.get_communicator, world_size=world_size)
    except AssertionError:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: another TP%d communicator owns the "
            "sp_collective kernels; the sequence-parallel extend keeps NCCL.",
            world_size,
        )
        return None
    buffer_bytes = rows * hidden_size * torch.bfloat16.itemsize
    symmetric = SymmetricBuffer(
        coordinator.cpu_group, coordinator.device, 2 * buffer_bytes
    )
    if symmetric.multicast_ptr == 0:
        raise RuntimeError("Ergo multimem buffers got no multicast mapping")
    local = symmetric.slabs[coordinator.rank_in_group]
    plane = MultimemPlane(
        world_size=world_size,
        partial=local[:buffer_bytes].view(torch.bfloat16).view(rows, hidden_size),
        partial_mc=symmetric.multicast_ptr,
        gathered=local[buffer_bytes:].view(torch.bfloat16).view(rows, hidden_size),
        gathered_mc=symmetric.multicast_ptr + buffer_bytes,
        owner=symmetric,
    )
    if coordinator.rank_in_group == 0:
        logger.info(
            "Ergo sequence-parallel multimem collectives: TP%d, 2 x %d rows x %d, "
            "%.0f MB symmetric",
            world_size,
            rows,
            hidden_size,
            2 * buffer_bytes / (1 << 20),
        )
    return plane
