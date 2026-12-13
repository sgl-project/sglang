"""One-shot push all-gather along dim 0 over symmetric memory (raw 16-byte copies).

Coverage: CUDA, 4 / 8 / 16 ranks, any dtype, contiguous tensors whose per-rank
bytes are a multiple of 16 and 16-byte aligned. The result is bitwise the same
as any other all-gather: the kernel copies bytes. The buffers, the epoch counter
and the launch width are owned by
``sglang.srt.distributed.device_communicators.push_all_gather.PushAllGather``.

Unlike ``nvlink_comm.all_gather_push`` (Lamport markers: float payloads only,
-0.0 canonicalized), this gathers integer ids and keeps every bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi import Array, Module

WORLD_SIZES = (4, 8, 16)  # PushAllGather<kWorldSize> instantiations
VECS_PER_BLOCK = 64  # 16-byte vectors a block moves before the grid grows


@cache_once
def _jit_push_all_gather_module(world_size: int) -> Module:
    if world_size not in WORLD_SIZES:
        raise RuntimeError(
            f"push all-gather is built for {WORLD_SIZES} ranks, got {world_size}"
        )
    args = make_cpp_args(world_size, is_arch_support_pdl())
    return load_jit(
        "push_all_gather",
        *args,
        cuda_files=["distributed/push_all_gather.cuh"],
        cuda_wrappers=[
            ("run", f"PushAllGather<{args}>::run"),
            ("max_resident_blocks", f"PushAllGather<{args}>::max_resident_blocks"),
        ],
    )


def max_resident_blocks(world_size: int, device: torch.device) -> int:
    """The widest grid that is fully co-resident on ``device`` (block b of every
    rank waits on block b of its peers, so a call must never be partly queued)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return int(_jit_push_all_gather_module(world_size).max_resident_blocks(index))


def num_blocks_for(nbytes: int, max_blocks: int) -> int:
    """One block per ``VECS_PER_BLOCK`` vectors of the shard, at most ``max_blocks``."""
    return max(1, min(max_blocks, -(-(nbytes // 16) // VECS_PER_BLOCK)))


def push_all_gather(
    output: torch.Tensor,
    input: torch.Tensor,
    *,
    epoch: torch.Tensor,
    data: Array,
    flags: Array,
    slot_bytes: int,
    rank: int,
    world_size: int,
    num_blocks: int,
) -> None:
    """``output[r * n : (r + 1) * n] = input`` of rank r, flattened; every rank calls
    it with the same shapes and in the same order on one stream."""
    _jit_push_all_gather_module(world_size).run(
        input.view(-1),
        output.view(-1),
        epoch,
        data,
        flags,
        slot_bytes,
        rank,
        num_blocks,
    )
