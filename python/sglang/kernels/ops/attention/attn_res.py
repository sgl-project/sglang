"""CUDA JIT wrapper for the Kimi-K3 SM100 attention-residual kernel."""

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

_DIM: int = 7168  # K3 hidden size, template parameter of the TMA kernel
_MAX_BANK_ROWS: int = 8  # K3 has <= 8 snapshots, upper bound of the nvb dispatch tables


def _make_name(*args):
    return "kimi_k3_attn_res_" + "_".join(str(a) for a in args)


def _require_sm100(op_name: str) -> None:
    cuda = current_arch().cuda
    major, minor = cuda.capability if cuda is not None else (0, 0)
    if major < 10 or major == 12:
        raise RuntimeError(
            f"{op_name} requires SM100+ excluding SM12x; SM{major}{minor} is unsupported"
        )


@cache_once
def _jit_fused_tma_module(
    chunk_rows: int, occupancy: int, consumer_regs: int
) -> Module:
    """Compile and cache the warp-specialized TMA aggregation kernel (per-row
    bulk copies into chunk slots; chunk_rows / occupancy / consumer_regs are
    tuning knobs). The smem ring is frozen at 2 chunk slots and PDL is always
    on: the kernel targets SM100+ except SM12x."""
    _require_sm100("attn_res_fused_tma")
    args = make_cpp_args(
        _DIM,
        _MAX_BANK_ROWS,
        chunk_rows,
        occupancy,
        consumer_regs,
    )
    return load_jit(
        _make_name("fused_tma"),
        *args,
        cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
        cuda_wrappers=[
            ("run", f"AttnResFusedTmaKernel<{args}>::run"),
            ("run_pull_rs", f"AttnResFusedTmaKernel<{args}>::run_pull_rs"),
            ("run_direct_ag", f"AttnResFusedTmaKernel<{args}>::run_direct_ag"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


@cache_once
def _jit_fused_lamport_module(
    world_size: int,
    two_shot: bool,
    cluster_size: int,
) -> Module:
    """Compile and cache the cluster-per-token Lamport-AR + attn_res + RMSNorm kernel."""
    _require_sm100("attn_res_fused_lamport")
    args = make_cpp_args(
        _DIM,
        _MAX_BANK_ROWS,
        cluster_size,
        world_size,
        two_shot,
    )
    return load_jit(
        _make_name("fused_lamport"),
        *args,
        cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
        cuda_wrappers=[("run", f"AttnResFusedLamportKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


# Benchmarked-best (chunk_rows, occupancy, consumer_regs) per nvb
# (GB200/GB300-class, H=7168). nvb=1 is latency-bound per token, so 2 CTAs/SM
# (occupancy=2, which excludes setmaxnreg: 4*Nc + 2*Np > 512) wins large T by
# ~17%; nvb=4/8 fill 5-row chunks exactly ((nvb+1) % 5 == 0 or covers it in
# 1-2 chunks); everything else is fastest on the balanced 4-row chunk. All
# entries use the setmaxnreg producer/consumer split. consumer_regs sits on
# the 200..232 performance plateau (below 200 the consumer loop starves); we
# take 200, not the 232 budget cap, so each SMSP keeps 2K registers free for
# PDL-overlapped neighbor kernels instead of allocating them idle.
_TMA_BEST_CONFIG: dict[int, tuple[int, int, int]] = {
    1: (2, 2, 0),
    2: (4, 1, 200),
    3: (4, 1, 200),
    4: (5, 1, 200),
    5: (3, 1, 200),
    6: (4, 1, 200),
    7: (4, 1, 200),
    8: (5, 1, 200),
}


def _tuning(nvb: int, num_tokens: int) -> tuple[int, int, int]:
    """(chunk_rows, occupancy, consumer_regs) for this aggregation point.

    Shared by attn_res_fused_tma and its collective variants in
    communication.attn_res_collective: they run the same kernel template and
    differ only in the collective fused onto it."""
    if not 1 <= nvb <= _MAX_BANK_ROWS:
        raise ValueError(f"attn_res: nvb must be in [1, {_MAX_BANK_ROWS}], got {nvb}")
    best = _TMA_BEST_CONFIG[nvb]
    if best[1] > 1 and num_tokens < 128:
        # occupancy=2 only pays off once there are enough tokens to fill both
        # CTAs per SM; below that its tighter register budget just costs ~10%.
        best = (4, 1, 200)
    return best


def attn_res_fused_tma(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> None:
    """Warp-specialized TMA aggregation (score -> online softmax -> weighted
    combine -> fused output RMSNorm), one persistent CTA per SM: a producer
    warp (group) fetches rows with one bulk copy each into chunk slots of
    `chunk_rows` rows (one barrier pair per chunk, double-buffered ring of 2
    slots); the 8 consumer warps score and fold one chunk per rendezvous,
    with cw / ow staged in TMEM.

    Restrictions: H == 7168, nvb in [1, 8], SM100a+. The launch config comes
    from _TMA_BEST_CONFIG via _tuning() (each combination compiles its own
    module).

    Parameters
    ----------
    prefix_sum : [T, H] bf16
    bank       : [T, NB, H] bf16 (rows 0..nvb-1 are aggregated)
    cw         : [H] bf16 — precomputed score_norm_weight * proj_weight
    ow         : [H] bf16 — output RMSNorm weight
    out        : [T, H] bf16 output buffer
    nvb        : number of valid bank rows (1..8)
    eps        : RMSNorm epsilon (shared by score and output norms)
    write_prefix : also snapshot the prefix row into bank[:, nvb, :]
                 (bit-exact copy, fused into the score pass which already
                 has the row in registers); requires NB > nvb
    """
    _jit_fused_tma_module(*_tuning(nvb, prefix_sum.shape[0])).run(
        prefix_sum, bank, cw, ow, out, nvb, eps, write_prefix
    )


@cache_once
def _jit_fused_sm90_module() -> Module:
    """Compile and cache the single-pass Hopper SM90 attention-residual kernel."""
    args = make_cpp_args(_DIM, is_arch_support_pdl())
    return load_jit(
        _make_name("fused_sm90"),
        *args,
        cuda_files=["kimi_k3/attn_res/fused_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"AttnResFusedSM90Kernel<{args}>::run"),
            ("run_add", f"AttnResFusedSM90Kernel<{args}>::run_add"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def attn_res_fused_sm90(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    addend: Optional[torch.Tensor] = None,
    prefix_out: Optional[torch.Tensor] = None,
    write_prefix: bool = False,
) -> None:
    """Single-pass Hopper SM90 attention residual (score -> online softmax ->
    weighted combine -> fused output RMSNorm), with optional fused residual add
    and optional fused bank snapshot write."""
    mod = _jit_fused_sm90_module()
    if addend is None:
        mod.run(prefix_sum, bank, cw, ow, out, int(nvb), float(eps), bool(write_prefix))
    else:
        assert prefix_out is not None
        mod.run_add(
            prefix_sum,
            addend,
            prefix_out,
            bank,
            cw,
            ow,
            out,
            int(nvb),
            float(eps),
            bool(write_prefix),
        )
