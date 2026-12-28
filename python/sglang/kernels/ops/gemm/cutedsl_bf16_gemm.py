# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2026 by FlashInfer team.
# Copyright 2026 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
"""CuTe DSL low-latency BF16 GEMM dispatch.

Computes ``out[M, N] = x[M, K] @ weight[N, K].T (+ bias[N])`` for bf16 inputs,
fp32 accumulation, bf16 or fp32 output. SGLang picks the tactic per shape
(``_pick_tactic``, model M ranges); FlashInfer's ``mm_bf16(backend="tgv")``
runs it.

``tgv_push_build`` / ``tgv_push_gemm`` run the same GEMM with an epilogue that
pushes each output row into its owner rank's reduce-scatter slot instead of
storing it (``tgv_row_push_kernel``).
"""

from __future__ import annotations

import bisect
from typing import Optional

import torch
from flashinfer import mm_bf16
from flashinfer.gemm.kernels import tgv_gemm_cute_ext
from flashinfer.gemm.kernels.tgv_gemm_cute_ext import get_tgv_cute_ext_valid_tactics

from sglang.kernels.arch import current_arch
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils import is_sm100_supported
from sglang.srt.utils.custom_op import direct_register_custom_op


def _run_tgv(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    pdl: bool,
    tactic: int,
) -> torch.Tensor:
    """Dispatch one GEMM: a (M, K) @ b (K, N) -> out (M, N), bias (N,).
    skip_check=True skips FlashInfer's checks, so inputs are trusted: bf16
    K-major a and b, out of shape (M, N) in bf16 or fp32, K % 8 == 0, a bf16
    bias of N elements, all on one device, and a valid tactic."""
    if bias is not None:
        bias = bias.detach()  # DLPack rejects tensors that require grad
    return mm_bf16(
        a,
        b,
        bias,
        pdl,
        out=out,
        out_dtype=out.dtype,
        backend="tgv",
        tactic=tactic,
        skip_check=True,
    )


# (tactic, cta_m, cta_n, num_mma_ctas), smallest cta_n first.
_TGV_TACTIC_LADDER = (
    (18, 64, 16, 2),
    (21, 64, 32, 2),
    (23, 64, 64, 2),
    (24, 64, 128, 2),
    (12, 128, 16, 1),
    (26, 128, 32, 2),
    (27, 128, 64, 2),
)


def _grid_ctas(m: int, n: int, cta_m: int, cta_n: int, num_mma_ctas: int) -> int:
    # Kernel axes are swapped: kernel-M = pytorch N, kernel-N = pytorch M.
    cluster_m = cta_m * num_mma_ctas
    return num_mma_ctas * -(n // -cluster_m) * -(m // -cta_n)


def _pick_tactic(m: int, n: int, k: int) -> int:
    """The tactic a model registered for this m (register_tgv_m_ranges), else
    the first ladder tactic whose grid fits one wave of the SMs."""
    tactic = _model_tgv_tactic(m, n, k)
    if tactic is not None:
        return tactic
    num_sms = current_arch().num_sms
    best, best_ctas = None, None
    for tactic, cta_m, cta_n, num_mma_ctas in _TGV_TACTIC_LADDER:
        ctas = _grid_ctas(m, n, cta_m, cta_n, num_mma_ctas)
        if ctas <= num_sms:
            return tactic
        if best_ctas is None or ctas < best_ctas:
            best, best_ctas = tactic, ctas
    return best


def cutedsl_bf16_gemm_tactic(m: int, n: int, k: int) -> int:
    """The tactic cutedsl_bf16_gemm runs for [m, k] x [n, k]^T when none is given."""
    return _pick_tactic(m, n, k)


# Kimi-K3 per-rank dense-GEMM shapes (TP8). They sit in this heuristic's
# unmeasured region (hidden=7168 inputs fail k > 6144; o_proj-style k=1536
# fails k < 2048), but TGV wins 1.04-2.43x on every one of them on GB300
# (L2-defeating weight rotation + CUDA-graph timing; serving A/B confirmed
# e2e with GSM8K parity). kv_a (n=576) loses (0.84x) and stays out. Gated to
# small decode batches; larger m stays on the measured heuristic below.
_K3_TGV_WIN_SHAPES = frozenset(
    {
        (6144, 7168),  # KDA fused qkvg
        (6016, 7168),  # merged MoE front (gate_up | router | latent down)
        (7168, 1536),  # KDA / MLA o_proj
        (1536, 7168),  # MLA q_a / shared gate_up
        (2304, 1536),  # MLA q_b
        (3584, 7168),  # MoE latent down (unfused fallback)
        (7168, 3584),  # MoE latent up
        (7168, 768),  # shared down
        (7168, 1792),  # DSpark draft down
        (7168, 512),  # DSpark draft o_proj
        (8448, 7168),  # dense MLP gate_up
    }
)

_K3_FRONT_WARP_SPLITK = {
    8: (8, 11),
    16: (16, 9),
    32: (32, 6),
}


class TGVMRanges:
    """Sorted, disjoint m ranges of one dense-GEMM shape that take TGV, each
    with a tactic (None: the ladder pick). ``m in ranges`` says whether m takes
    TGV; ``ranges(m)`` returns its tactic."""

    def __init__(self) -> None:
        self._m_lo: list[int] = []
        self._m_hi: list[int] = []
        self._tactic: list[Optional[int]] = []

    def append(self, m_lo: int, m_hi: int, tactic: Optional[int]) -> None:
        """Insert in m order; re-adding an existing range is a no-op, any other
        overlap raises."""
        i = bisect.bisect_left(self._m_lo, m_lo)
        n = len(self._m_lo)
        if i < n and (self._m_lo[i], self._m_hi[i], self._tactic[i]) == (
            m_lo,
            m_hi,
            tactic,
        ):
            return
        if (
            not 0 < m_lo <= m_hi
            or (i > 0 and self._m_hi[i - 1] >= m_lo)
            or (i < n and self._m_lo[i] <= m_hi)
        ):
            raise ValueError(
                f"TGV m range [{m_lo}, {m_hi}] overlaps "
                f"{list(zip(self._m_lo, self._m_hi))}"
            )
        if tactic is not None and tactic not in get_tgv_cute_ext_valid_tactics(
            torch.device("cuda")
        ):
            raise ValueError(f"tactic {tactic} is not valid on this GPU")
        self._m_lo.insert(i, m_lo)
        self._m_hi.insert(i, m_hi)
        self._tactic.insert(i, tactic)

    def _index(self, m: int) -> int:
        """The index of the range holding m, or -1."""
        i = bisect.bisect_right(self._m_lo, m) - 1
        return i if i >= 0 and m <= self._m_hi[i] else -1

    def __contains__(self, m: int) -> bool:
        return self._index(m) >= 0

    def __call__(self, m: int) -> Optional[int]:
        i = self._index(m)
        return self._tactic[i] if i >= 0 else None


# (n, k) -> the m ranges a model measured; filled by register_tgv_m_ranges.
_MODEL_TGV_M_RANGES: dict[tuple[int, int], TGVMRanges] = {}


def register_tgv_m_ranges(
    shapes: dict[tuple[int, int], tuple[tuple[int, int, Optional[int]], ...]],
) -> None:
    """Route a model's dense-GEMM shapes ``(n, k)`` to TGV for the given
    ``(m_lo, m_hi, tactic)`` ranges, for every caller of the shape."""
    for shape, ranges in shapes.items():
        m_ranges = _MODEL_TGV_M_RANGES.setdefault(shape, TGVMRanges())
        for m_lo, m_hi, tactic in ranges:
            m_ranges.append(m_lo=m_lo, m_hi=m_hi, tactic=tactic)


def _model_takes_tgv(m: int, n: int, k: int) -> bool:
    m_ranges = _MODEL_TGV_M_RANGES.get((n, k))
    return m_ranges is not None and m in m_ranges


def _model_tgv_tactic(m: int, n: int, k: int) -> Optional[int]:
    m_ranges = _MODEL_TGV_M_RANGES.get((n, k))
    return None if m_ranges is None else m_ranges(m)


# MuseSpark TP4/TP8 projections using TGV on GB300; other M use cuBLAS.
_MUSE_SPARK_TGV_M_RANGES = {
    (4096, 8192): (1, 16),  # replicated pooler
    (8192, 4096): (1, 128),  # replicated unpooler
    (4608, 8192): (1, 256),  # TP4 qkvg
    (8192, 2048): (1, 128),  # TP4 o_proj
    (1024, 8192): (1, 256),  # TP4 pooler slice
    (2048, 4096): (1, 256),  # TP4 unpooler slice
    (2304, 8192): (40, 512),  # TP8 qkvg
    (8192, 1024): (1, 64),  # TP8 o_proj
    (512, 8192): (256, 512),  # TP8 pooler slice
    (1024, 4096): (1, 512),  # TP8 unpooler slice
    (14336, 8192): (24, 32),  # hidden 8192 / inter 28672 TP4 gate_up (DFLASH draft)
    (50512, 8192): (17, 32),  # DFLASH draft TP4 candidate head
    (7168, 8192): (24, 32),  # hidden 8192 / inter 28672 TP8 gate_up (DFLASH draft)
}


def use_cutedsl_bf16_gemm(m: int, n: int, k: int) -> bool:
    """TGV-vs-cuBLAS (``F.linear``) decision, CUPTI-measured on B300 under CUDA
    graph capture (cold L2). Conservative: ties and unmeasured regions fall
    back to cuBLAS."""
    if m <= 0:
        # Empty batch: DP-attention idle groups run a 0-token dummy forward to
        # keep the mlp-sync lockstep. A 0-CTA TGV grid is a driver-level
        # CUDA_ERROR_INVALID_VALUE, so leave empty inputs to cuBLAS.
        return False
    if k % 8 != 0:  # TMA requires 16B-aligned rows
        return False
    m_range = _MUSE_SPARK_TGV_M_RANGES.get((n, k))
    if m_range is not None:
        return m_range[0] <= m <= m_range[1]
    if (
        current_arch().is_sm(10, 7)
        and m in _K3_FRONT_WARP_SPLITK
        and (n, k)
        == (
            6016,
            7168,
        )
    ):
        return True
    if m <= 8 and (n, k) in _K3_TGV_WIN_SHAPES:
        return True
    if _model_takes_tgv(m, n, k):
        return True
    if n < 1024 or k < 2048 or k > 6144:
        return False
    ragged = m % 16 != 0
    if n <= 1024:
        return m <= 512 and (m >= 48 or m % 16 >= 9)
    if n <= 2624:
        return m <= 128 and k >= 4096
    if n <= 4096:
        return m <= 64
    if k < 4096:
        return k >= 3072 and 25 <= m <= 48 and ragged
    if n <= 6144:
        if m <= 64:
            return m <= 32 or k >= 6144 or ragged
        return m <= 72 and k >= 6144 and ragged
    if n <= 8192:
        return m <= 48 or (m <= 63 and ragged)
    return n <= 12288 and k >= 6144 and (m <= 32 or (m <= 48 and ragged))


def _tgv_bf16_gemm_run(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    tactic: Optional[int] = None,
) -> torch.Tensor:
    if not is_sm100_supported():
        raise RuntimeError("cutedsl_bf16_gemm requires an SM10x GPU")
    assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    assert x.stride(-1) == 1, "x must be K-major [M, K]"
    assert weight.stride(-1) == 1, "weight must be K-major [N, K]"
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    if x.shape[0] == 0:
        # Match cuBLAS/F.linear semantics for empty batches; a 0-CTA launch
        # would fail with CUDA_ERROR_INVALID_VALUE.
        return out
    if tactic is None:
        tactic = _pick_tactic(x.shape[0], weight.shape[0], weight.shape[1])
    return _run_tgv(x, weight.t(), bias, out, pdl=True, tactic=tactic)


def _tgv_bf16_gemm_out_run(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> None:
    if not is_sm100_supported():
        raise RuntimeError("cutedsl_bf16_gemm requires an SM10x GPU")
    assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    assert out.dtype in (torch.bfloat16, torch.float32) and out.device == x.device
    assert x.ndim == 2 and weight.ndim == 2 and out.ndim == 2
    assert x.stride(-1) == 1, "x must be K-major [M, K]"
    assert weight.stride(-1) == 1, "weight must be K-major [N, K]"
    assert out.is_contiguous() and out.shape == (x.shape[0], weight.shape[0])
    if x.shape[0] == 0:
        return None
    if (
        current_arch().is_sm(10, 7)
        and x.shape[0] in _K3_FRONT_WARP_SPLITK
        and x.shape[1] == 7168
        and weight.shape == (6016, 7168)
        and out.dtype == torch.float32
        and bias is None
    ):
        # Temporary vendored copy of FlashInfer's warp split-K kernel with an
        # FP32 output path; switch to flashinfer.gemm once it accepts FP32 out.
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense,
        )

        token_tile, stages = _K3_FRONT_WARP_SPLITK[x.shape[0]]
        run_warp_splitk_dense(
            x,
            weight.t(),
            out,
            pdl=True,
            tactic=WarpSplitKTactic(
                output_tile=32,
                token_tile=token_tile,
                k_tile=256,
                stages=stages,
                b_loader_warps=2,
            ),
        )
        return None
    _run_tgv(
        x,
        weight.t(),
        bias,
        out,
        pdl=True,
        tactic=_pick_tactic(x.shape[0], weight.shape[0], weight.shape[1]),
    )
    return None


def _tgv_bf16_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    tactic: Optional[int] = None,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _tgv_bf16_gemm_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> None:
    return None


direct_register_custom_op(
    op_name="cutedsl_tgv_bf16_gemm",
    op_func=_tgv_bf16_gemm_run,
    mutates_args=[],
    fake_impl=_tgv_bf16_gemm_fake,
)

direct_register_custom_op(
    op_name="cutedsl_tgv_bf16_gemm_out",
    op_func=_tgv_bf16_gemm_out_run,
    mutates_args=["out"],
    fake_impl=_tgv_bf16_gemm_out_fake,
)


@debug_kernel_api
def cutedsl_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    tactic: int | None = None,
) -> torch.Tensor:
    """out[M, N] = x[M, K] @ weight[N, K].T (+ bias[N]), all bf16, fp32 accum;
    ``tactic`` (a FlashInfer ``mm_bf16(backend="tgv")`` tactic id) overrides _pick_tactic."""
    return torch.ops.sglang.cutedsl_tgv_bf16_gemm(x, weight, bias, tactic)


@debug_kernel_api
def cutedsl_bf16_gemm_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write the BF16 GEMM directly into a caller-owned contiguous tensor."""
    torch.ops.sglang.cutedsl_tgv_bf16_gemm_out(x, weight, out, bias)
    return out


# =====================================================================
# Row push: the GEMM's epilogue pushes each output row into its owner rank's
# reduce-scatter slot (TgvRowPushKernel); the receive (a fused reduce-scatter
# that only sums the slots) is the caller's.
# =====================================================================
# (device index, tactic, use_pdl, (a, b, c)_leading, world_size) -> compiled
_TGV_PUSH_COMPILE_CACHE: dict = {}


def tgv_push_tactic(tactic: int) -> Optional[int]:
    """``tactic`` (a FlashInfer ``mm_bf16(backend="tgv")`` tactic id) when the row push
    runs it, else None: every tactic sized for SM100 shared memory. The deeper
    SM107-only ones are untested and left out."""
    tgv_gemm_cute_ext._resolve_tactic(tactic)  # raises for an unknown id
    sm107_only = tactic >= tgv_gemm_cute_ext._TGV_CUTE_EXT_FIRST_SM107_TACTIC
    return None if sm107_only else tactic


def _push_operand_layout(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int]:
    """The (a, b, c)_leading tuple _to_cute_swap detects for x @ weight.T -> out,
    from the strides alone."""
    a_pt, b_pt, out_pt = x.unsqueeze(0), weight.t().unsqueeze(0), out.unsqueeze(0)
    return tuple(
        tgv_gemm_cute_ext._detect_leading_dim(t.transpose(-2, -1))
        for t in (b_pt, a_pt, out_pt)
    )


def tgv_push_build(
    weight: torch.Tensor,
    m: int,
    tactic: int,
    world_size: int,
    *,
    use_pdl: bool = True,
) -> None:
    """Compile (once) the row-push TGV GEMM for a contiguous BF16 call
    ``x[m, k] @ weight.T`` (``weight`` [n, k] row-major) at ``tactic``, pushing to
    the slots of ``world_size`` owner ranks. A launch (``tgv_push_gemm``) never
    compiles, so build before CUDA graph capture; raises during capture, for a
    tactic ``tgv_push_tactic`` rejects, and for a non-BF16 or non-row-major
    weight."""
    if tgv_push_tactic(tactic) is None:
        raise ValueError(f"the row-push TGV GEMM cannot run tactic {tactic}")
    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"tgv_push_build takes a 2-D BF16 weight, got {weight.dtype} "
            f"of shape {tuple(weight.shape)}"
        )
    n, k = weight.shape
    if weight.stride() != (k, 1):
        raise ValueError(
            f"tgv_push_build takes a row-major weight, got stride {weight.stride()}"
        )
    if m <= 0 or world_size <= 0:
        raise ValueError(f"tgv_push_build: m={m} and world_size={world_size}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "tgv_push_build compiles a kernel; call it before CUDA graph capture"
        )
    leading = _push_operand_layout(
        weight.new_empty((m, k)), weight, weight.new_empty((m, n))
    )
    device_index = weight.device.index
    key = (device_index, tactic, bool(use_pdl), leading, world_size)
    if key in _TGV_PUSH_COMPILE_CACHE:
        return
    import cutlass
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from sglang.kernels.ops.gemm.tgv_row_push_kernel import TgvRowPushKernel

    cta_m, cta_n, num_ab_stage, use_2cta = tgv_gemm_cute_ext._resolve_tactic(tactic)
    with torch.cuda.device(device_index):
        gemm = TgvRowPushKernel(
            cta_m=cta_m,
            cta_n=cta_n,
            num_ab_stage=num_ab_stage,
            use_2cta=use_2cta,
            use_pdl=bool(use_pdl),
        )
        a_, b_, c_, _ = tgv_gemm_cute_ext._make_compile_repr_tensors(
            torch.bfloat16, torch.bfloat16, False, *leading
        )
        bases_ = from_dlpack(
            torch.zeros(world_size, dtype=torch.int64, device="cuda"),
            assumed_align=16,
        )
        _TGV_PUSH_COMPILE_CACHE[key] = cute_ext.compile(
            tgv_gemm_cute_ext._bmm_no_bias,
            gemm,
            a_,
            b_,
            c_,
            make_fake_stream(),
            (bases_, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int32(1)),
        )


@debug_kernel_api
def tgv_push_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    tactic: int,
    owner_bases: torch.Tensor,
    epoch_ptr: int,
    phase_stride: int,
    shard_rows: int,
    use_pdl: bool = True,
) -> None:
    """Push ``x @ weight.T`` (x [m, k], weight [n, k], BF16, contiguous) row by row
    on the current stream, through the kernel ``tgv_push_build`` compiled: token
    row r goes to owner ``r // shard_rows``, at ``owner_bases[owner] + phase *
    phase_stride + (r % shard_rows) * n * 2``, the phase being bit 0 of the high
    32-bit half of the int64 epoch word at ``epoch_ptr``, read after the PDL wait.
    Each 32-bit word of 0 is stored as 0x00008000 (BF16 -0.0, +0.0), every store
    ``st.relaxed.sys``. The values are ``cutedsl_bf16_gemm(x, weight)`` at
    ``tactic`` bit for bit.

    ``owner_bases``: int64 [world] device addresses of this rank's phase-0 slot in
    each owner's workspace; ``phase_stride``: bytes between a slot's phase 0 and 1
    (world * slot bytes). ``out`` [m, n] only fixes the layout and is never
    written. Never commits the phase or clears a slot. Raises when the call was
    not built."""
    if x.dim() != 2 or weight.dim() != 2 or out.dim() != 2:
        raise ValueError("tgv_push_gemm takes 2-D x, weight and out")
    m, k = x.shape
    n = weight.shape[0]
    if not x.dtype == weight.dtype == out.dtype == torch.bfloat16:
        raise ValueError("tgv_push_gemm takes BF16 x, weight and out")
    if weight.shape[1] != k or tuple(out.shape) != (m, n) or n % 8:
        raise ValueError(
            f"tgv_push_gemm: x {tuple(x.shape)}, weight {tuple(weight.shape)}, "
            f"out {tuple(out.shape)} (n must be a multiple of 8)"
        )
    if x.stride() != (k, 1) or weight.stride() != (k, 1) or not out.is_contiguous():
        raise ValueError("tgv_push_gemm takes row-major x, weight and out")
    if (
        owner_bases.dtype != torch.int64
        or owner_bases.dim() != 1
        or owner_bases.device != x.device
    ):
        raise ValueError("owner_bases is a 1-D int64 tensor on x's device")
    world = owner_bases.numel()
    if shard_rows <= 0 or m != shard_rows * world:
        raise ValueError(
            f"tgv_push_gemm: {m} rows are not {world} owners x {shard_rows} rows"
        )
    if phase_stride % world or shard_rows * n * 2 > phase_stride // world:
        raise ValueError(
            f"a slot of {phase_stride // world} B does not hold {shard_rows} "
            f"rows of {n} BF16 values"
        )
    leading = _push_operand_layout(x, weight, out)
    compiled = _TGV_PUSH_COMPILE_CACHE.get(
        (x.device.index, tactic, bool(use_pdl), leading, world)
    )
    if compiled is None:
        raise RuntimeError(
            f"the row-push TGV GEMM was not built for tactic {tactic}, "
            f"use_pdl={bool(use_pdl)}, layout {leading} and {world} owners "
            "(tgv_push_build)"
        )
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    a_, b_, c_, _, _ = tgv_gemm_cute_ext._to_cute_swap(x, weight.t(), out, None)
    with torch.cuda.device(x.device):
        compiled(
            a_,
            b_,
            c_,
            cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
            (
                from_dlpack(owner_bases, assumed_align=16),
                cutlass.Int64(epoch_ptr),
                cutlass.Int64(phase_stride),
                cutlass.Int32(shard_rows),
            ),
        )
