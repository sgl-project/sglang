"""Hopper BF16 GEMM for 1 to 64 activation rows (csrc/gemm/hopper_small_m_gemm.cuh).

At this width the weight bytes bound the time, so the schedule gives each SM one CTA
and an equal share of the weight. Shapes without such a schedule, and other
architectures, are rejected by ``can_use_hopper_small_m_gemm``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 64
_BLOCK_K = 64
_SMEM_BUDGET = 200 * 1024
_MAX_STAGES = 16


class SmallMSchedule(NamedTuple):
    tile_n: int  # weight rows per CTA, gate and up together for SwiGLU
    splits: int  # K slices, one per CTA of a cluster
    stages: int


@cache_once
def _schedule(n: int, k: int, gated: bool) -> SmallMSchedule | None:
    # Most CTAs that fit one wave, then the fewest bytes per CTA.
    cuda = current_arch().cuda
    if cuda is None or cuda.major != 9:
        return None
    best = None
    for splits in (1, 2, 4):
        if k % (splits * _BLOCK_K):
            continue
        clusters = (
            current_arch().num_sms
            if splits == 1
            else get_max_active_clusters(splits, 1)
        )
        for tile_n in (16, 32, 64, 80, 128):
            tiles, rest = divmod(n, tile_n)
            if rest or tiles > clusters or (gated and tile_n < 32):
                continue
            stage_bytes = (MAX_ROWS + tile_n) * _BLOCK_K * 2
            inbox_bytes = 4 * tile_n * 64 if splits > 1 else 0
            stages = min(_MAX_STAGES, (_SMEM_BUDGET - inbox_bytes) // stage_bytes)
            key = (tiles * splits, -(MAX_ROWS + tile_n) * k // splits, -splits)
            if best is None or key > best[0]:
                best = (key, SmallMSchedule(tile_n, splits, stages))
    return None if best is None else best[1]


@cache_once
def _jit_module(n: int, k: int, gated: bool, schedule: SmallMSchedule) -> Module:
    epilogue = "SmallMEpilogue::kSwiGLU" if gated else "SmallMEpilogue::kIdentity"
    args = f"{make_cpp_args(n, k, *schedule)}, {epilogue}, {make_cpp_args(is_arch_support_pdl())}"
    return load_jit(
        "hopper_small_m_gemm",
        *(str(a) for a in (n, k, *schedule, int(gated), int(is_arch_support_pdl()))),
        cuda_files=["gemm/hopper_small_m_gemm.cuh"],
        cuda_wrappers=[("run", f"HopperSmallMGemm<{args}>::run")],
        cuda_arch_policy="specific",
    )


@cache_once
def can_use_hopper_small_m_gemm(n: int, k: int, *, gated: bool = False) -> bool:
    """Whether an ``[n, k]`` weight has a one-wave schedule on this device."""
    return _schedule(n, k, gated) is not None


@cache_once
def build_hopper_small_m_gemm(n: int, k: int, gated: bool = False) -> Module:
    schedule = _schedule(n, k, gated)
    if schedule is None:
        raise ValueError(f"hopper_small_m_gemm: unsupported weight shape [{n}, {k}]")
    return _jit_module(n, k, gated, schedule)


def _run(x: torch.Tensor, w: torch.Tensor, gated: bool) -> torch.Tensor:
    n, k = w.shape
    out = x.new_empty((x.shape[0], n // 2 if gated else n))
    build_hopper_small_m_gemm(n, k, gated).run(x, w, out)
    return out


def hopper_small_m_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x[M, K] @ w[N, K].T`` in BF16 with FP32 accumulation, 1 <= M <= 64."""
    return _run(x, w, gated=False)


def hopper_small_m_swiglu_gemm(x: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    """``silu(x @ gate.T) * (x @ up.T)`` with gate rows before up rows, rounded to BF16 once."""
    return _run(x, gate_up, gated=True)
