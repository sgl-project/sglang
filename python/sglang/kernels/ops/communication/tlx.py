"""SGLang wrappers over the vendored gfx950 ``tlx.ops`` collectives.

* ``all_reduce``: the one-stage all-reduce of ``tlx_allreduce`` on bf16 messages, reading the caller's tensor in
  place (no copy into the registered input). ``AllReduceState`` holds the peer-mapped buffers; the communicator in
  ``srt/distributed/device_communicators/tlx_all_reduce.py`` owns it and decides which messages come here.
* ``all_gather``, ``reduce_scatter``, ``all_to_all``: the pull-based collectives of ``tlx_collectives_*``, which read
  every peer's copy of ``x`` from a symmetric ``Workspace`` (``make_workspace``); ``x`` must be a view of that
  workspace's input (``Workspace.offset(x)`` is not None). ``srt/rocm_muse_spark/sequence_parallel.py`` owns the
  workspace.

All of them are collective over the group: every rank calls them with the same shapes, in the same order.
Gfx950 only, on a Triton that keeps their barriers' volatile spin loops: callers check ``collectives_supported``
first.
"""

import torch

ALL_REDUCE_WORLD_SIZES = (2, 4, 8)


def collectives_supported(device: torch.device) -> bool:
    """Whether ``all_reduce`` / ``all_gather`` / ``reduce_scatter`` / ``all_to_all`` run correctly here: gfx950, TLX
    present, and a Triton that keeps their barriers' volatile spin loops (uTLX 3.9.0.post8 or later, or fbtriton).
    Identical on every rank of one installation, so ranks agree without communicating."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        tlx_missing,
        volatile_spin_loops_kept,
    )

    if "gfx950" not in torch.cuda.get_device_properties(device).gcnArchName:
        return False
    try:
        return volatile_spin_loops_kept()
    except ImportError as e:
        if not tlx_missing(e):
            raise
        return False


def make_all_reduce_state(group, max_bytes: int):
    """Peer-mapped staging buffers for ``all_reduce`` of up to ``max_bytes`` per call. Collective over ``group``."""
    from sglang.kernels.ops.communication.tlx_allreduce import CustomAllReduce

    return CustomAllReduce(group, max_bytes=max_bytes)


def all_reduce_supported(x: torch.Tensor, max_bytes: int) -> bool:
    """Whether ``all_reduce`` takes ``x``: contiguous bf16, a multiple of 8 elements, 1 to ``max_bytes`` bytes."""
    n = x.numel()
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and n % 8 == 0
        and 0 < n * 2 <= max_bytes
    )


def all_reduce(state, x: torch.Tensor) -> torch.Tensor:
    """The sum of ``x`` over the ranks of ``state``'s group, into a new tensor (fp32 sum in rank order, so every
    rank's result is bitwise equal)."""
    out = torch.empty_like(x)
    state.one_stage(x.numel(), out.view(-1), inp=x.view(-1))
    return out


def make_workspace(max_numel: int, group):
    """The symmetric workspace of the pulled collectives, ``max_numel`` bf16 elements of input per rank. Collective
    over ``group``; allocate it at load time, never inside a forward or a graph capture."""
    from sglang.kernels.ops.communication.tlx_collectives_all_reduce import Workspace

    return Workspace(max_numel, group)


def all_gather(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out [world * rows, ...]`` = every rank's ``x [rows, ...]`` in rank order."""
    from sglang.kernels.ops.communication.tlx_collectives_all_gather import (
        all_gather as _all_gather,
    )

    _all_gather(x, workspace, out)


def reduce_scatter(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out`` = this rank's ``1 / world`` slice of the sum of every rank's bf16 ``x``."""
    from sglang.kernels.ops.communication.tlx_collectives_reduce_scatter import (
        reduce_scatter as _reduce_scatter,
    )

    _reduce_scatter(x, workspace, out)


def all_to_all(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out[r]`` = rank ``r``'s ``x[rank]``, for ``x`` and ``out`` of shape ``[world, ...]``."""
    from sglang.kernels.ops.communication.tlx_collectives_all_to_all import (
        all_to_all as _all_to_all,
    )

    _all_to_all(x, workspace, out)
