"""CustomAllReduceV2's ``lamport_two_shot``: a bf16 two-shot push all-reduce over
a symmetric buffer of its own (``csrc/distributed/lamport_two_shot.cuh``).

Each rank pushes its partial of chunk q to rank q, the owner reduces the partials
in fp32 in rank order and pushes the bf16 result back to every rank, all in one
launch without a barrier: slots are full once they hold no bf16 -0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi import Module

# kWorldSize instantiations of LamportTwoShotKernel
SUPPORTED_WORLD_SIZES = (8, 16)


@cache_once
def get_lamport_two_shot_module(world_size: int) -> Module:
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise RuntimeError(
            f"lamport_two_shot is built for {SUPPORTED_WORLD_SIZES} ranks, "
            f"got {world_size}"
        )
    args = make_cpp_args(world_size, is_arch_support_pdl())
    return load_jit(
        "lamport_two_shot",
        *args,
        cuda_files=["distributed/lamport_two_shot.cuh"],
        cuda_wrappers=[
            ("all_reduce", f"LamportTwoShotKernel<{args}>::run"),
            ("max_blocks", f"LamportTwoShotKernel<{args}>::max_blocks"),
        ],
    )


@debug_kernel_api
def lamport_two_shot_all_reduce(
    input: torch.Tensor,
    *,
    workspaces: Sequence[int],
    slot_bytes: int,
    rank: int,
    epoch: torch.Tensor,
    num_blocks: int,
) -> torch.Tensor:
    """All-reduce a contiguous bf16 ``input`` (any shape) into a new tensor.

    ``workspaces`` holds every rank's buffer address in rank order, laid out
    ``[2 phases][2 stages][world_size][slot_bytes]`` and filled with bf16 -0
    before first use; ``epoch`` is this rank's zero-filled int64 [2] counter.
    Every rank calls with the same size, in the same order on one stream.
    """
    out = torch.empty_like(input)
    get_lamport_two_shot_module(len(workspaces)).all_reduce(
        input.view(-1),
        out.view(-1),
        list(workspaces),
        slot_bytes,
        rank,
        epoch,
        num_blocks,
    )
    return out
