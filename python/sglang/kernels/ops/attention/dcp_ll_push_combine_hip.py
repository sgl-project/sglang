"""DCP decode reduce as one push + combine launch on gfx950 (see
csrc/dsa/dcp_ll_push_combine_hip.cuh), over LL lines in the meta buffer tail of
a dedicated aiter CustomAllreduce.

Every DCP rank holds the attention partials of all heads over its KV shard and
owns ``H / N`` heads of the result: the launch pushes each peer's heads into the
peer's scratch and combines its own heads by LSE weight, bitwise as the pack +
all-to-all + ``dcp_lse_combine_triton`` sequence does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from tvm_ffi.module import Module

HEAD_DIM = 128
# Must match the kernel: 16-byte lines a row (14 payload bytes each), failure flag lines.
_ROW_LINES = (2 * HEAD_DIM + 4 + 13) // 14
_FLAG_LINES = 16
WORLD_SIZES = (2, 4, 6, 8)
# the kernel's realtime clock
_CLOCK_HZ = 100_000_000
ERR_DEADLINE = 1
ERR_PEER = 2


class DcpLLComm(NamedTuple):
    comm: CustomAllreduce
    world_size: int
    # rows (batch x a rank's heads) a call may take
    max_rows: int
    # rank-local: [max_rows], each row's flag
    epochs: torch.Tensor
    # rank-local: [1], the first failed wait (ERR_*), sticky
    status: torch.Tensor
    deadline_ticks: int
    # False keeps a launch running after a failed wait (tests read ``status``)
    stop: bool


def scratch_bytes(world_size: int, max_rows: int) -> int:
    return (_FLAG_LINES + 2 * world_size * max_rows * _ROW_LINES) * 16


def create_dcp_ll_comm(
    cpu_group,
    device: torch.device,
    max_rows: int,
    *,
    deadline_s: float = 30.0,
    stop: bool = True,
) -> Optional[DcpLLComm]:
    """Collective over ``cpu_group`` (a non-NCCL group): every rank calls it,
    outside graph capture. ``max_rows`` bounds batch x a rank's heads; a wait
    on a peer fails after ``deadline_s``."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    world_size = torch.distributed.get_world_size(group=cpu_group)
    # aiter sizes the meta buffer as Signal + 2 * max_size.
    comm = CustomAllreduce(
        cpu_group, device, max_size=(scratch_bytes(world_size, max_rows) + 1) // 2
    )
    if comm.disabled or comm.world_size not in WORLD_SIZES:
        return None
    return DcpLLComm(
        comm=comm,
        world_size=comm.world_size,
        max_rows=max_rows,
        epochs=torch.zeros(max_rows, dtype=torch.int32, device=device),
        status=torch.zeros(1, dtype=torch.int32, device=device),
        deadline_ticks=int(deadline_s * _CLOCK_HZ),
        stop=stop,
    )


@cache_once
def _module(world_size: int, stop: bool) -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    args = make_cpp_args(world_size, stop)
    return load_jit(
        "dcp_ll_push_combine_hip",
        *args,
        cuda_files=["dsa/dcp_ll_push_combine_hip.cuh"],
        cuda_wrappers=[
            ("run", f"dcp_ll_push_combine::DcpLLPushCombineKernel<{args}>::run"),
            (
                "run_gated",
                f"dcp_ll_push_combine::DcpLLPushCombineKernel<{args}>::run_gated",
            ),
        ],
        # AITER's CustomAllreduce, whose meta buffers hold the scratch
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def covers(
    comm: Optional[DcpLLComm],
    v: torch.Tensor,
    lse: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
) -> bool:
    """Whether ``dcp_ll_push_combine`` takes partials ``v`` with LSE ``lse``
    (and optional output ``gate``)."""
    if not (
        comm is not None
        and v.dim() == 3
        and v.dtype == torch.bfloat16
        and v.shape[2] == HEAD_DIM
        and v.shape[1] % comm.world_size == 0
        and 0 < v.shape[0] * (v.shape[1] // comm.world_size) <= comm.max_rows
        and v.stride(-1) == 1
        and lse.dim() == 2
        and lse.dtype == torch.float32
        and lse.shape == v.shape[:2]
    ):
        return False
    if gate is not None:
        hpr = v.shape[1] // comm.world_size
        if not (gate.dtype == torch.bfloat16 and gate.stride(-1) == 1):
            return False
        if gate.dim() == 2:
            return gate.shape == (v.shape[0], hpr * HEAD_DIM)
        if gate.dim() == 3:
            return gate.shape == (v.shape[0], hpr, HEAD_DIM)
        return False
    return True


def dcp_ll_push_combine(
    comm: DcpLLComm,
    v: torch.Tensor,
    lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool = True,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Combine DCP partials ``v`` [B, H, 128] bf16 with LSE ``lse`` [B, H] fp32
    across the ranks of ``comm``; returns this rank's heads [B, H / N, 128] bf16.
    With ``gate`` ([B, H/N * 128] or [B, H/N, 128] bf16, unit last stride), fuses
    the K3 MLA output gate bit-identically into the combine write.
    Every rank calls it with the same B and H, in the same order."""
    batch, num_heads, _ = v.shape
    hpr = num_heads // comm.world_size
    out = v.new_empty((batch, hpr, HEAD_DIM))
    mod = _module(comm.world_size, comm.stop)
    if gate is not None:
        gate_3d = gate.view(batch, hpr, HEAD_DIM) if gate.dim() == 2 else gate
        mod.run_gated(
            comm.comm._ptr,
            v,
            lse,
            gate_3d,
            out,
            comm.epochs,
            comm.status,
            comm.deadline_ticks,
            is_lse_base_on_e,
        )
    else:
        mod.run(
            comm.comm._ptr,
            v,
            lse,
            out,
            comm.epochs,
            comm.status,
            comm.deadline_ticks,
            is_lse_base_on_e,
        )
    return out
