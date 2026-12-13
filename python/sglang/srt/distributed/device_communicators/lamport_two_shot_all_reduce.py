"""lamport_two_shot for CustomAllReduceV2: a bf16 two-shot push all-reduce with
no barrier, over a symmetric buffer of its own.

The shared push slots cannot host it: they are zero-filled and keyed on +0, and
their phase word is shared by every push kernel, while this kernel keys its
slots on bf16 -0 and keeps an epoch counter of its own. Kernels outside this
class may join the same rounds through :meth:`LamportTwoShotAllReduce.view`.
"""

import logging
from typing import Optional, Sequence, Tuple

import msgspec
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication.lamport_two_shot import (
    SUPPORTED_WORLD_SIZES,
    get_lamport_two_shot_module,
    lamport_two_shot_all_reduce,
)

from .configs.custom_all_reduce_v2 import AllReduceConfig, Range
from .symm_workspace import SymmetricBuffer

logger = logging.getLogger(__name__)

# Launch widths by size, measured on GB300 NVL72 (TP16); re-tune with the kernel.
_BLOCKS_BY_SIZE = ((64 * 1024, 16), (256 * 1024, 64))
_MAX_BLOCKS = 132
_SLOT_ALIGN = 4096
# bf16 -0 as int16: the empty marker of every slot (kEmptyWord in lamport_two_shot.cuh)
_EMPTY = -32768


class LamportTwoShotView(msgspec.Struct, frozen=True, kw_only=True):
    """Read-only handle on the lamport_two_shot buffer, for kernels that share it.

    Each rank's buffer at ``peer_ptrs[rank]`` is laid out ``[2 phases][2 stages
    (reduce-scatter, all-gather)][world_size sources][slot_bytes]``; a 16 B
    vector is empty while it holds bf16 -0, so writers turn -0 into +0, and a
    reader puts -0 back once it has read. ``epoch_counter`` (int64 [2], on
    this rank; element 1 unused) picks the phase: bit 32 of element 0. Every launch must add
    exactly ``1 << 32`` to element 0 once all its blocks are done, and must run
    in the same order on every rank, on the stream of the all-reduces.
    """

    peer_ptrs: Tuple[int, ...]
    slot_bytes: int
    epoch_counter: torch.Tensor
    min_bytes: int
    max_bytes: int


def lamport_slot_bytes(*, max_bytes: int, world_size: int) -> int:
    """One source's chunk of the largest served tensor, page aligned."""
    chunk = -(-max_bytes // world_size)
    return -(-chunk // _SLOT_ALIGN) * _SLOT_ALIGN


def build_lamport_two_shot(
    *, world_size: int, device: torch.device
) -> Tuple[int, Optional[str]]:
    """Builds the kernel (JIT) on this rank: ``(launch-width limit, None)``, or
    ``(0, why it failed)``. Never raises, so every rank reaches the agreement."""
    try:
        module = get_lamport_two_shot_module(world_size)
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        return min(_MAX_BLOCKS, int(module.max_blocks(index))), None
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def agree_on_build(
    results: Sequence[Tuple[int, Optional[str]]],
) -> Tuple[int, Optional[str]]:
    """Every rank's ``build_lamport_two_shot`` result, in rank order, folded into
    ``(launch width every rank uses, None)``, or ``(0, why no rank may run it)``:
    a rank that runs it waits on peers that do not."""
    failed = [(rank, error) for rank, (_, error) in enumerate(results) if error]
    if failed:
        rank, error = failed[0]
        return 0, (
            f"kernel build failed on {len(failed)} of {len(results)} ranks "
            f"(rank {rank}: {error})"
        )
    return min(blocks for blocks, _ in results), None


def clear_lamport_ranges(config: AllReduceConfig) -> AllReduceConfig:
    """``config`` with no size selecting lamport_two_shot; every other range kept."""
    return config._replace(
        graph=config.graph._replace(lamport_two_shot=Range(0, 0)),
        eager=config.eager._replace(lamport_two_shot=Range(0, 0)),
    )


def _launch_blocks(nbytes: int, max_blocks: int) -> int:
    for limit, blocks in _BLOCKS_BY_SIZE:
        if nbytes <= limit:
            return min(blocks, max_blocks)
    return min(_MAX_BLOCKS, max_blocks)


class LamportTwoShotAllReduce:
    """lamport_two_shot: each rank pushes chunk q of its input to rank q, rank q
    sums the partials in fp32 in rank order and pushes the bf16 result back to
    every rank, all within one launch (``csrc/distributed/lamport_two_shot.cuh``).
    """

    @staticmethod
    def plan(
        config: AllReduceConfig, world_size: int
    ) -> Tuple[AllReduceConfig, Range, Optional[str]]:
        """``(config, served range, why the tuned range is not served)``.

        Where the tuned table has no range, or the kernel cannot run here, the
        ranges are cleared so no size selects it; the reason is None when the
        table has no range at all.
        """
        ranges = [
            h.lamport_two_shot
            for h in (config.graph, config.eager)
            if h.lamport_two_shot.max_bytes > 0
        ]
        if not ranges:
            return config, Range(0, 0), None
        reason = None
        if torch.version.hip:
            reason = "ROCm"
        elif world_size not in SUPPORTED_WORLD_SIZES:
            reason = f"world size {world_size} not in {SUPPORTED_WORLD_SIZES}"
        if reason is None:
            served = Range(
                min(r.min_bytes for r in ranges), max(r.max_bytes for r in ranges)
            )
            return config, served, None
        return clear_lamport_ranges(config), Range(0, 0), reason

    def __init__(
        self,
        *,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        served: Range,
        max_blocks: int,
    ) -> None:
        """``max_blocks`` comes from ``agree_on_build``, so every rank launches the
        same grid of a kernel every rank has built."""
        self.max_blocks = max_blocks
        self.rank = rank
        self.served = served
        self.slot_bytes = lamport_slot_bytes(
            max_bytes=served.max_bytes, world_size=world_size
        )
        self._buffer = SymmetricBuffer(group, device, 4 * world_size * self.slot_bytes)
        self._buffer.slabs[rank].view(torch.int16).fill_(_EMPTY)
        self.peer_ptrs = tuple(slab.data_ptr() for slab in self._buffer.slabs)
        self.epoch = torch.zeros(2, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        if rank == 0:
            logger.info(
                "Custom all-reduce v2 lamport_two_shot: bf16 %d..%d B, world %d, "
                "%.2f MB per rank, max blocks %d",
                served.min_bytes,
                served.max_bytes,
                world_size,
                4 * world_size * self.slot_bytes / (1 << 20),
                self.max_blocks,
            )

    def all_reduce(self, input: torch.Tensor) -> torch.Tensor:
        # the kernel moves 16 B vectors; the choice ignored the address, so that
        # every rank takes the same kernel
        if not input.is_contiguous() or input.data_ptr() % 16:
            input = input.clone(memory_format=torch.contiguous_format)
        nbytes = input.numel() * input.element_size()
        return lamport_two_shot_all_reduce(
            input,
            workspaces=self.peer_ptrs,
            slot_bytes=self.slot_bytes,
            rank=self.rank,
            epoch=self.epoch,
            num_blocks=_launch_blocks(nbytes, self.max_blocks),
        )

    def view(self) -> LamportTwoShotView:
        return LamportTwoShotView(
            peer_ptrs=self.peer_ptrs,
            slot_bytes=self.slot_bytes,
            epoch_counter=self.epoch,
            min_bytes=self.served.min_bytes,
            max_bytes=self.served.max_bytes,
        )

    def close(self) -> None:
        self._buffer.close()
