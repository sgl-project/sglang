"""Push all-gather for the TP group on SM100 and SM103 GPUs.

It keeps a symmetric buffer of its own rather than a lease on the group's shared
workspace: the shared push slots must stay armed with the Lamport empty marker,
while this kernel writes raw data and its own epoch flags. Calls are counted on
this rank, so they must run in order on one stream; the path depends on sizes and
dtypes only, so every rank takes the same one, eager or in a CUDA graph.
"""

from __future__ import annotations

import logging
from typing import Final, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.communication.push_all_gather import (
    max_resident_blocks,
    num_blocks_for,
    push_all_gather,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_hip

from .symm_workspace import SymmetricBuffer, is_symm_workspace_supported

logger = logging.getLogger(__name__)

# Largest gathered output per world size, keyed by the PushAllGather<kWorldSize>
# instantiations; picked for decode-sized gathers, larger ones go to NCCL.
MAX_GATHERED_BYTES: Final = {4: 32 << 20, 8: 24 << 20, 16: 32 << 20}
# Launch cap carried over from GB300 tuning; not re-tuned on other SM100 parts.
MAX_BLOCKS: Final = 132
# kPushAllGatherMaxBlocks in push_all_gather.cuh: flag slots per source rank.
FLAG_SLOTS: Final = 264
_FLAG_BYTES: Final = 8
# Slot granularity; arbitrary, keeps every slot and the flag plane page-aligned.
_SLOT_ALIGN: Final = 4096
_PHASES: Final = 2


def _group_reason(
    *, world_size: int, device: torch.device, backend: str, symm_mem_enabled: bool
) -> Optional[str]:
    # the same on every rank of the group, so no vote is needed
    # NCCL's symmetric-memory all-gather was not benchmarked against this kernel
    if symm_mem_enabled:
        return "--enable-symm-mem is set"
    if world_size not in MAX_GATHERED_BYTES:
        return f"world size {world_size} is not one of {tuple(MAX_GATHERED_BYTES)}"
    if device.type != "cuda" or is_hip():
        return f"device {device} is not a CUDA GPU"
    # elastic EP regrows mooncake groups in place; a symmetric buffer cannot follow
    if "mooncake" in backend:
        return f"process group backend {backend} has dynamic membership"
    return None


def _rank_reason() -> Optional[str]:
    if envs.SGLANG_DISABLE_PUSH_ALL_GATHER.get():
        return "SGLANG_DISABLE_PUSH_ALL_GATHER=1"
    arch = current_arch()
    # SM107 has more SMs and a newer NVLink; its cap and grid are not tuned
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        return f"{arch.name} is not an SM100 or SM103 GPU"
    return None


def slot_bytes_for(world_size: int) -> int:
    shard = -(-MAX_GATHERED_BYTES[world_size] // world_size)
    return -(-shard // _SLOT_ALIGN) * _SLOT_ALIGN


class PushAllGather:
    """The push all-gather of one group: its symmetric buffer, epoch and launch cap."""

    def __init__(
        self,
        *,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        max_blocks: int,
    ) -> None:
        # tvm_ffi is absent on some platforms (XPU) that import this module
        import tvm_ffi

        self.rank: Final = rank
        self.world_size: Final = world_size
        self.max_blocks: Final = max_blocks
        self.slot_bytes: Final = slot_bytes_for(world_size)
        self.max_shard_bytes: Final = MAX_GATHERED_BYTES[world_size] // world_size
        data_bytes = _PHASES * world_size * self.slot_bytes
        # per rank: [2][world_size][slot_bytes] data, [2][world_size][FLAG_SLOTS] u64
        flag_bytes = _PHASES * world_size * FLAG_SLOTS * _FLAG_BYTES
        self._buffer = SymmetricBuffer(group, device, data_bytes + flag_bytes)
        bases = [slab.data_ptr() for slab in self._buffer.slabs]
        self._data = tvm_ffi.convert(bases)
        self._flags = tvm_ffi.convert([base + data_bytes for base in bases])
        self._epoch = torch.zeros(2, dtype=torch.int64, device=device)

    @staticmethod
    def create(
        *,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        backend: str,
        symm_mem_enabled: bool,
        group_name: str,
    ) -> Optional[PushAllGather]:
        """None unless every rank can run it; collective on ``group`` (a CPU group)."""
        reason = _group_reason(
            world_size=world_size,
            device=device,
            backend=backend,
            symm_mem_enabled=symm_mem_enabled,
        )
        comm = None
        if reason is None:
            comm, reason = _build_on_every_rank(
                group=group, device=device, rank=rank, world_size=world_size
            )
        if rank == 0 and comm is not None:
            logger.info(
                "%s: push all-gather enabled, up to %d MB gathered, %d blocks",
                group_name,
                MAX_GATHERED_BYTES[world_size] >> 20,
                comm.max_blocks,
            )
        elif rank == 0:
            logger.info("%s: push all-gather not used: %s", group_name, reason)
        return comm

    def fits(self, output: torch.Tensor, input: torch.Tensor) -> bool:
        # only what every rank shares; a rank-local layout or placement is staged below
        nbytes = input.numel() * input.element_size()
        return (
            0 < nbytes <= self.max_shard_bytes
            and nbytes % 16 == 0
            and output.dtype == input.dtype
            and output.numel() == self.world_size * input.numel()
        )

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor) -> None:
        device = self._epoch.device
        if not _is_flat_16b(input, device):
            input = _flat_16b_like(input, device).copy_(input)
        result = output
        if not _is_flat_16b(output, device):
            result = _flat_16b_like(output, device)
        push_all_gather(
            result,
            input,
            epoch=self._epoch,
            data=self._data,
            flags=self._flags,
            slot_bytes=self.slot_bytes,
            rank=self.rank,
            world_size=self.world_size,
            num_blocks=num_blocks_for(
                input.numel() * input.element_size(), self.max_blocks
            ),
        )
        if result is not output:
            output.copy_(result)

    def close(self) -> None:
        self._data = self._flags = None  # the addresses go before the memory
        self._buffer.close()


def _build_on_every_rank(
    *, group: ProcessGroup, device: torch.device, rank: int, world_size: int
) -> Tuple[Optional[PushAllGather], Optional[str]]:
    reason, _ = _agree(group, _rank_reason(), 0)
    if reason is not None:
        return None, reason
    if not is_symm_workspace_supported(group, device):
        reason = "the group cannot host symmetric memory (NVLink peers required)"
    max_blocks = 0
    if reason is None:
        try:
            max_blocks = _launch_cap(world_size, device)
        except Exception as e:
            reason = f"building the kernel failed: {e}"
    # every rank must launch the same grid: block b waits on block b of its peers
    reason, max_blocks = _agree(group, reason, max_blocks)
    if reason is not None:
        return None, reason
    comm = PushAllGather(
        group=group,
        device=device,
        rank=rank,
        world_size=world_size,
        max_blocks=max_blocks,
    )
    return comm, None


def _launch_cap(world_size: int, device: torch.device) -> int:
    return min(MAX_BLOCKS, max_resident_blocks(world_size, device))


def _agree(
    group: ProcessGroup, reason: Optional[str], max_blocks: int
) -> Tuple[Optional[str], int]:
    # every rank gets the first failing rank's reason and the narrowest launch cap
    votes: List[Optional[Tuple[Optional[str], int]]] = [None] * dist.get_world_size(
        group=group
    )
    dist.all_gather_object(votes, (reason, max_blocks), group=group)
    for rank, (r, _) in enumerate(votes):
        if r is not None:
            return f"rank {rank}: {r}", 0
    return None, min(cap for _, cap in votes)


def _is_flat_16b(t: torch.Tensor, device: torch.device) -> bool:
    return t.device == device and t.is_contiguous() and t.data_ptr() % 16 == 0


def _flat_16b_like(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    # the caching allocator hands out blocks aligned far beyond 16 bytes
    return torch.empty(t.shape, dtype=t.dtype, device=device)
