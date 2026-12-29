"""Multicast all-gather of bf16 column slices through the TP symmetric workspace.

``out[:, rank slice] = local`` (+ b) (+ c) for every rank's ``[M, N / world]``
slice: one kernel multicast-stores the slice into every peer's push slots
and Lamport-spins the full rows together. Any TP world size; needs the plane's
multicast mapping. The column-parallel projection that produces the slices
lives in ``sglang.srt.layers.communication.muse_spark_gemm_ag``.

Unlike ``communication.gemm_ag`` (Kimi-K3), whose producer fuses the GEMV for
one fixed TP8 shape, this gathers slices an external GEMM already computed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )

SMALL_PROJECTION_MAX_TOKENS = 8
B200_PROJECTION_MAX_TOKENS = 128
MAX_TOKENS = 512
_VEC = 8


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError("muse_spark_all_gather requires CUDA SM90+")
    args = make_cpp_args(n, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
    )


# TP4 gathers up to the 8 MB push slot (m * n * 2 bytes), across SM100/SM103/SM107.
TP4_MAX_TOKENS = 1024


def _is_sm10x_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(10, 7)


def gemm_ag_supported(
    comm: Optional[WorkspaceLease],
    x: torch.Tensor,
    weight: torch.Tensor,
    pooler: bool = False,
    hopper_kernels: bool = True,
) -> bool:
    """``pooler`` selects the pre-expert projection's rule across SM100/103/107, where TP4
    gathers up to TP4_MAX_TOKENS. The unpooler covers SM103, SM107 TP8, and SM100 TP8."""
    if comm is None or not comm.has_multicast or comm.world_size < 2:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    pooler_arch = pooler and _is_sm10x_arch()
    max_tokens = TP4_MAX_TOKENS if pooler_arch and comm.world_size == 4 else MAX_TOKENS
    return (
        1 <= m <= max_tokens
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and (current_arch().is_sm(10, 3) or pooler_arch)
            )
            or (
                comm.world_size == 8
                and n in (4096, 8192)
                and current_arch().is_sm(10, 7)
            )
            or (
                comm.world_size == 16
                and n in (4096, 8192)
                and current_arch().is_sm(10, 3)
            )
            or (
                comm.world_size in (4, 8)
                and n in (2048, 4096, 8192)
                and current_arch().is_sm(9, 0)
                and hopper_kernels
            )
            or (
                comm.world_size == 8
                and n in (4096, 8192)
                and m <= B200_PROJECTION_MAX_TOKENS
                and current_arch().is_sm(10, 0)
            )
        )
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and m * n * 2 <= comm.request.push_slot_bytes
        and weight.is_contiguous()
    )


def all_gather_supported(
    comm: Optional[WorkspaceLease], num_tokens: int, hidden_size: int
) -> bool:
    """Whether :func:`all_gather` can gather ``num_tokens`` bf16 rows of ``hidden_size``."""
    return (
        comm is not None
        and comm.has_multicast
        and comm.world_size >= 2
        and 1 <= num_tokens <= MAX_TOKENS
        and hidden_size % (comm.world_size * _VEC) == 0
        and num_tokens * hidden_size * 2 <= comm.request.push_slot_bytes
    )


def all_gather(
    comm: WorkspaceLease,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c)."""
    _jit_module(out.shape[1], comm.world_size).run(
        comm.get_communicator(), local, b, c, out
    )
    return out
