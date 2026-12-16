from __future__ import annotations

from typing import TYPE_CHECKING, Final, Sequence

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator


_PRIMITIVES: Final = ["all_gather", "all_reduce"]


def get_multicast_ptr(tensor: torch.Tensor) -> int:
    """Multicast alias of a symmetric-memory tensor. Collective on first call;
    torch caches the handle per allocation, so repeats stay cheap.
    """
    from torch._C._distributed_c10d import _SymmetricMemory

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Pass a multicast pointer obtained before CUDA graph capture")
    ptr = _SymmetricMemory.rendezvous(tensor).multicast_ptr
    if not ptr:
        raise ValueError("tensor has no multicast alias; was it allocated p2p?")
    return ptr + tensor.storage_offset() * tensor.element_size()


@cache_once
def _jit_pull_module(dtype: torch.dtype, num_unroll: int) -> Module:
    if type(num_unroll) is not int or num_unroll <= 0:
        raise ValueError("num_unroll must be a positive integer")
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "nvlink_comm_pull",
        *args,
        f"unroll{num_unroll}",
        cuda_files=["distributed/nvlink_comm.cuh"],
        cuda_wrappers=[
            *(
                (n, f"NVLinkComm<{args}>::{n}<{num_unroll}>")
                for n in (
                    "all_gather_pull",
                    "all_gather_pull_1bar",
                    "reduce_scatter_pull",
                )
            ),
            ("all_reduce", f"NVLinkComm<{args}>::all_reduce_pull<{num_unroll}>"),
        ],
    )


def prepare_pull(dtype: torch.dtype, num_unroll: int) -> None:
    """Load the multicast kernels for this specialization before graph capture."""
    _jit_pull_module(dtype, num_unroll)


@cache_once
def _jit_live_prefix_module(num_unroll: int) -> Module:
    args = make_cpp_args(torch.bfloat16, is_arch_support_pdl())
    return load_jit(
        "nvlink_comm_live_prefix",
        *args,
        f"unroll{num_unroll}",
        cuda_files=["distributed/nvlink_comm.cuh"],
        cuda_wrappers=[
            (name, f"NVLinkComm<{args}>::all_gather_live_prefix<{num_unroll}, {skip}>")
            for name, skip in (("gather", "false"), ("gather_1bar", "true"))
        ],
    )


def prepare_live_prefix_pull(num_unroll: int) -> None:
    _jit_live_prefix_module(num_unroll)


def all_gather_live_prefix(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    out_mc_ptr: int,
    num_unroll: int,
    num_blocks_hint: int,
    skip_entry_barrier: bool,
) -> None:
    """Multicast BF16 live prefixes into fixed slots, leaving initialized tails alone.

    Skipping the entry barrier requires the same release guarantee as
    all_gather_pull_1bar. Even a completely idle rank issues every barrier.
    """
    module = _jit_live_prefix_module(num_unroll)
    launch = module.gather_1bar if skip_entry_barrier else module.gather
    launch(comm, input, output, live_rows, out_mc_ptr, num_blocks_hint)


@cache_once
def _jit_planes_module(num_unroll: int) -> Module:
    if type(num_unroll) is not int or num_unroll <= 0:
        raise ValueError("num_unroll must be a positive integer")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "nvlink_comm_planes",
        *args,
        f"unroll{num_unroll}",
        cuda_files=["distributed/nvlink_comm_planes.cuh"],
        cuda_wrappers=[
            (
                "all_gather_planes_pull_1bar",
                f"NVLinkPlanes<{args}>::all_gather_planes_pull_1bar<{num_unroll}>",
            )
        ],
    )


def prepare_planes_pull(num_unroll: int) -> None:
    """Load the multi-plane gather before graph capture."""
    _jit_planes_module(num_unroll)


def all_gather_planes_pull_1bar(
    comm: Communicator,
    inputs: Sequence[torch.Tensor],
    outputs: Sequence[torch.Tensor],
    out_mc_ptrs: Sequence[int],
    *,
    num_unroll: int = 2,
    num_blocks_hint: int = 0,
    plane0_live_rows: torch.Tensor | None = None,
) -> None:
    """Gather two or three planes in one single-exit-barrier launch.

    Plane ``i`` gathers this rank's contiguous ``inputs[i]`` ([rows, ...]) into
    rank-major ``outputs[i]`` ([world * rows, ...], contiguous) of a ping-pong
    symmetric slot whose previous readers already synchronized via a group
    collective. ``out_mc_ptrs[i]`` is the multicast alias of ``outputs[i][0]``.
    Planes are byte copies: any dtype, 16B vectors where the slice allows, else 4B.
    When ``plane0_live_rows`` ([world], int32) is provided, ONLY plane 0 truncates
    its multicast copy to ``plane0_live_rows[rank]`` rows (leaving initialized
    tails untouched) while planes 1..2 always copy all rows and the grid width
    remains world-uniform for McBarrier safety.
    """
    if not 2 <= len(inputs) == len(outputs) == len(out_mc_ptrs) <= 3:
        raise ValueError("expected two or three planes")
    third = len(inputs) == 3
    _jit_planes_module(num_unroll).all_gather_planes_pull_1bar(
        comm,
        inputs[0],
        outputs[0],
        out_mc_ptrs[0],
        inputs[1],
        outputs[1],
        out_mc_ptrs[1],
        inputs[2] if third else None,
        outputs[2] if third else None,
        out_mc_ptrs[2] if third else 0,
        num_blocks_hint,
        plane0_live_rows,
    )


@cache_once
def _jit_push_module(dtype: torch.dtype, world_size: int) -> Module:
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "nvlink_comm_push",
        *args,
        f"world{world_size}",
        cuda_files=["distributed/nvlink_comm.cuh"],
        cuda_wrappers=[
            (n, f"NVLinkComm<{args}>::{n}_push<{world_size}>") for n in _PRIMITIVES
        ],
    )


# `residual` on any of these is folded into the reduction; it may be shaped like
# this rank's shard or like the whole tensor, of which this rank's slice is taken.
def all_gather_push(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> None:
    _jit_push_module(input.dtype, comm.world_size).all_gather(
        comm, input, output, residual
    )


def all_gather_pull(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    out_mc_ptr: int = 0,
    num_unroll: int = 4,
    num_blocks_hint: int = 0,
) -> None:
    """Gather into symmetric output. An explicit alias points to its first element."""
    _jit_pull_module(input.dtype, num_unroll).all_gather_pull(
        comm,
        input,
        output,
        residual,
        out_mc_ptr or get_multicast_ptr(output),
        num_blocks_hint,
    )


def all_gather_pull_1bar(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    out_mc_ptr: int = 0,
    num_unroll: int = 2,
    num_blocks_hint: int = 0,
) -> None:
    """Single-exit-barrier multicast all-gather into a ping-pong symmetric slot
    whose previous readers already synchronized via a group collective."""
    _jit_pull_module(input.dtype, num_unroll).all_gather_pull_1bar(
        comm,
        input,
        output,
        residual,
        out_mc_ptr or get_multicast_ptr(output),
        num_blocks_hint,
    )


def reduce_scatter_pull(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    in_mc_ptr: int = 0,
    num_unroll: int = 4,
    num_blocks_hint: int = 0,
) -> None:
    """Reduce symmetric input into this shard. An explicit alias addresses input[0]."""
    _jit_pull_module(input.dtype, num_unroll).reduce_scatter_pull(
        comm,
        input,
        output,
        residual,
        in_mc_ptr or get_multicast_ptr(input),
        num_blocks_hint,
    )


def all_reduce_push(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> None:
    """``output = allreduce(input) [+ residual]``; ``output`` may be ``input``. The
    whole ``[T, H]`` tensor must fit one push slot."""
    _jit_push_module(input.dtype, comm.world_size).all_reduce(
        comm, input, output, residual
    )


def all_reduce_pull(
    comm: Communicator,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    in_mc_ptr: int = 0,
    out_mc_ptr: int = 0,
    num_unroll: int = 4,
    num_blocks_hint: int = 0,
) -> None:
    """``output = allreduce(input) [+ residual]`` over symmetric ``input`` / ``output``
    (may be the same tensor), reduce-scattered in the switch and multicast back."""
    _jit_pull_module(input.dtype, num_unroll).all_reduce(
        comm,
        input,
        output,
        residual,
        in_mc_ptr or get_multicast_ptr(input),
        out_mc_ptr or get_multicast_ptr(output),
        num_blocks_hint,
    )
