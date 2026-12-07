# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused AdaRMSNorm + modulation and gated-residual kernels for Pi0.5.

Pi0.5's Action Expert (`gemma_300m`, width=1024; `gemma_2b`, width=2048) runs
weightless FP32-statistics RMSNorm followed by adaRMS scale/shift/gate
modulation, preceded at every post-attention, inter-layer, and final norm site
by `gated_residual(residual, update, prev_gate)`:

- Standalone `fused_adarms_norm_modulate(x, modulation, eps) -> (normed, gate)`:
  replaces `variance = mean(square(x.float()))`, `normed = x * rsqrt(variance + eps)`,
  `scale, shift, gate = modulation.chunk(3, dim=-1)`,
  `normed = normed * (1.0 + scale.float()) + shift.float()`,
  and `(normed.to(dtype), gate.to(dtype))`.
- Bridged `fused_gated_residual_adarms_norm(residual, update, prev_gate, modulation, eps)`
  `-> (residual_out, normed, gate)`:
  fuses `residual_out = residual + update * prev_gate` (preserving eager BF16
  rounding after the product and after the sum) directly into the same
  single-pass register-resident AdaRMSNorm kernel.

For `M >= 16` rows and `numel < 2**29`, ATen's CUDA `Reduce.cuh` reduces FP32
squares over 32 lanes x 4 vectorized accumulators per 128-element chunk, folds
the 4 lane components sequentially `((a + b) + c) + d`, and shuffles down at
offsets 16/8/4/2/1. Replaying that exact order with `mul_rn_f32`, `cuda_rsqrtf`,
and `enable_fp_fusion=False` makes every finite output bit-exact (`torch.equal`)
against the eager chain across `(bf16, fp32)`, `(bf16, bf16)`, and `(fp32, fp32)`
input/modulation pairs, so callers can mount both fast paths unconditionally
behind `BitExactFusionGate`.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32, round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_SUPPORTED_WIDTHS = (1024, 2048)
_MIN_ORDERED_ROWS = 16
_MAX_ORDERED_NUMEL = 1 << 29
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    """Match ATen warp shfl-down: add first half and second half, largest offset first."""
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _sum_sq_chunks_8(sq_chunks, ROWS: tl.constexpr):
    """Sequentially sum 8 chunks of shape (ROWS, 8, 32, 4) in chunk order 0..7."""
    p03, p47 = tl.split(
        tl.permute(tl.reshape(sq_chunks, (ROWS, 2, 4, 32, 4)), (0, 2, 3, 4, 1))
    )
    p01, p23 = tl.split(
        tl.permute(tl.reshape(p03, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    p45, p67 = tl.split(
        tl.permute(tl.reshape(p47, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    c0, c1 = tl.split(tl.permute(p01, (0, 2, 3, 1)))
    c2, c3 = tl.split(tl.permute(p23, (0, 2, 3, 1)))
    c4, c5 = tl.split(tl.permute(p45, (0, 2, 3, 1)))
    c6, c7 = tl.split(tl.permute(p67, (0, 2, 3, 1)))
    acc = c0 + c1
    acc = acc + c2
    acc = acc + c3
    acc = acc + c4
    acc = acc + c5
    acc = acc + c6
    return acc + c7


@triton.jit
def _sum_sq_chunks_16(sq_chunks, ROWS: tl.constexpr):
    """Sequentially sum 16 chunks of shape (ROWS, 16, 32, 4) in chunk order 0..15."""
    lo8, hi8 = tl.split(
        tl.permute(tl.reshape(sq_chunks, (ROWS, 2, 8, 32, 4)), (0, 2, 3, 4, 1))
    )
    p03, p47 = tl.split(
        tl.permute(tl.reshape(lo8, (ROWS, 2, 4, 32, 4)), (0, 2, 3, 4, 1))
    )
    p01, p23 = tl.split(
        tl.permute(tl.reshape(p03, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    p45, p67 = tl.split(
        tl.permute(tl.reshape(p47, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    c0, c1 = tl.split(tl.permute(p01, (0, 2, 3, 1)))
    c2, c3 = tl.split(tl.permute(p23, (0, 2, 3, 1)))
    c4, c5 = tl.split(tl.permute(p45, (0, 2, 3, 1)))
    c6, c7 = tl.split(tl.permute(p67, (0, 2, 3, 1)))

    q03, q47 = tl.split(
        tl.permute(tl.reshape(hi8, (ROWS, 2, 4, 32, 4)), (0, 2, 3, 4, 1))
    )
    q01, q23 = tl.split(
        tl.permute(tl.reshape(q03, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    q45, q67 = tl.split(
        tl.permute(tl.reshape(q47, (ROWS, 2, 2, 32, 4)), (0, 2, 3, 4, 1))
    )
    d0, d1 = tl.split(tl.permute(q01, (0, 2, 3, 1)))
    d2, d3 = tl.split(tl.permute(q23, (0, 2, 3, 1)))
    d4, d5 = tl.split(tl.permute(q45, (0, 2, 3, 1)))
    d6, d7 = tl.split(tl.permute(q67, (0, 2, 3, 1)))

    acc = c0 + c1
    acc = acc + c2
    acc = acc + c3
    acc = acc + c4
    acc = acc + c5
    acc = acc + c6
    acc = acc + c7
    acc = acc + d0
    acc = acc + d1
    acc = acc + d2
    acc = acc + d3
    acc = acc + d4
    acc = acc + d5
    acc = acc + d6
    return acc + d7


@triton.jit
def _pi05_adarms_norm_kernel(
    X_ptr,
    Res_ptr,
    PrevGate_ptr,
    Mod_ptr,
    ResOut_ptr,
    Out_ptr,
    GateOut_ptr,
    M,
    S,
    prev_gate_row_stride,
    mod_batch_stride,
    eps,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ROUND_RES_BF16: tl.constexpr,
    PREV_GATE_PER_TOKEN: tl.constexpr,
):
    tl.static_assert(D == 1024 or D == 2048)
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    b_idx = rows // S
    cols = tl.arange(0, D)
    offs = rows[:, None] * D + cols[None, :]
    rmask = row_mask[:, None]

    if HAS_RESIDUAL:
        r = tl.load(Res_ptr + offs, rmask, 0.0).to(tl.float32)
        u = tl.load(X_ptr + offs, rmask, 0.0).to(tl.float32)
        if PREV_GATE_PER_TOKEN:
            pg_offs = rows[:, None] * prev_gate_row_stride + cols[None, :]
        else:
            pg_offs = b_idx[:, None] * prev_gate_row_stride + cols[None, :]
        pg = tl.load(PrevGate_ptr + pg_offs, rmask, 0.0).to(tl.float32)
        if ROUND_RES_BF16:
            prod = round_bf16_to_fp32(mul_rn_f32(u, pg))
            xv = round_bf16_to_fp32(r + prod)
        else:
            xv = r + mul_rn_f32(u, pg)
        tl.store(ResOut_ptr + offs, xv, rmask)
    else:
        xv = tl.load(X_ptr + offs, rmask, 0.0).to(tl.float32)

    # ATen Reduce.cuh vectorized FP32 sum-of-squares for M >= 16:
    # 32 lanes x 4 elements per 128-wide chunk, sequential across chunks,
    # sequential across the 4 lane components, then shfl-down 16/8/4/2/1.
    sq = mul_rn_f32(xv, xv)
    sq_reshaped = tl.reshape(sq, (ROWS, D // 128, 32, 4))
    if D == 1024:
        acc = _sum_sq_chunks_8(sq_reshaped, ROWS)
    else:
        acc = _sum_sq_chunks_16(sq_reshaped, ROWS)

    even, odd = tl.split(tl.reshape(acc, (ROWS, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    total = _fold_halves(total, ROWS, 16)
    total = _fold_halves(total, ROWS, 8)
    total = _fold_halves(total, ROWS, 4)
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    mean = mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / D)
    rstd = cuda_rsqrtf(mean + eps)

    mod_base = b_idx[:, None] * mod_batch_stride
    sc = tl.load(Mod_ptr + mod_base + cols[None, :], rmask, 0.0).to(tl.float32)
    sh = tl.load(Mod_ptr + mod_base + D + cols[None, :], rmask, 0.0).to(tl.float32)

    normed = mul_rn_f32(xv, rstd[:, None])
    out = mul_rn_f32(normed, 1.0 + sc) + sh
    tl.store(Out_ptr + offs, out, rmask)

    is_first_row = (rows % S) == 0
    gmask = rmask & is_first_row[:, None]
    gt = tl.load(Mod_ptr + mod_base + 2 * D + cols[None, :], gmask, 0.0).to(tl.float32)
    tl.store(GateOut_ptr + b_idx[:, None] * D + cols[None, :], gt, gmask)


def _select_launch_config(m: int, width: int) -> tuple[int, int]:
    if width == 1024:
        return (2 if m <= 256 else 4), 8
    return 1, (8 if m <= 128 else 4)


def _valid_base_tensors(x: torch.Tensor, modulation: torch.Tensor) -> bool:
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or x.dtype not in _SUPPORTED_DTYPES
        or modulation.dtype not in _SUPPORTED_DTYPES
        or modulation.device != x.device
        or x.ndim not in (2, 3)
        or x.numel() == 0
        or x.numel() >= _MAX_ORDERED_NUMEL
        or not x.is_contiguous()
        or not modulation.is_contiguous()
    ):
        return False
    width = x.shape[-1]
    if width not in _SUPPORTED_WIDTHS:
        return False
    rows = x.numel() // width
    if rows < _MIN_ORDERED_ROWS:
        return False
    batch = x.shape[0]
    if x.ndim == 3:
        if modulation.shape not in ((batch, 1, 3 * width), (batch, 3 * width)):
            return False
    elif modulation.shape != (batch, 3 * width):
        return False
    return True


def can_use_pi05_adarms_norm(
    x: torch.Tensor,
    modulation: torch.Tensor,
) -> bool:
    """Return whether ``fused_adarms_norm_modulate`` can serve ``(x, modulation)``."""
    if not _valid_base_tensors(x, modulation):
        return False
    return not (
        torch.is_grad_enabled() and (x.requires_grad or modulation.requires_grad)
    )


def can_use_pi05_gated_residual_adarms_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    prev_gate: torch.Tensor,
    modulation: torch.Tensor,
) -> bool:
    """Return whether ``fused_gated_residual_adarms_norm`` can serve these inputs."""
    if not _valid_base_tensors(residual, modulation):
        return False
    if (
        update.device != residual.device
        or prev_gate.device != residual.device
        or update.dtype != residual.dtype
        or prev_gate.dtype != residual.dtype
        or update.shape != residual.shape
        or not update.is_contiguous()
        or prev_gate.stride(-1) != 1
    ):
        return False
    if residual.ndim == 3:
        batch, seq, width = residual.shape
        if prev_gate.shape == (batch, 1, width):
            pass
        elif prev_gate.shape == (batch, seq, width):
            if not prev_gate.is_contiguous():
                return False
        else:
            return False
    else:
        if prev_gate.shape != residual.shape:
            return False
    return not (
        torch.is_grad_enabled()
        and (
            residual.requires_grad
            or update.requires_grad
            or prev_gate.requires_grad
            or modulation.requires_grad
        )
    )


def _gate_output_shape(x: torch.Tensor) -> tuple[int, ...]:
    if x.ndim == 3:
        return (x.shape[0], 1, x.shape[2])
    return (x.shape[0], x.shape[1])


def _fake_adarms_norm_modulate(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del modulation, eps
    return (
        torch.empty_like(x),
        torch.empty(_gate_output_shape(x), device=x.device, dtype=x.dtype),
    )


@register_custom_op(
    op_name="diffusion_pi05_adarms_norm_modulate",
    mutates_args=[],
    fake_impl=_fake_adarms_norm_modulate,
)
@replay_launches
def fused_adarms_norm_modulate(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact Pi0.5 AdaRMSNorm + scale/shift/gate modulation.

    Covers NVIDIA CUDA (not ROCm): contiguous BF16 or FP32 ``x`` of shape
    ``(B, S, D)`` or ``(B, D)`` with ``D in {1024, 2048}``, at least 16 rows
    and fewer than ``2**29`` elements, and contiguous FP32 or BF16
    ``modulation`` of shape ``(B, 1, 3*D)`` or ``(B, 3*D)``.
    """
    if not can_use_pi05_adarms_norm(x, modulation):
        raise ValueError("unsupported Pi0.5 AdaRMSNorm + modulation input")
    width = x.shape[-1]
    seq = x.shape[1] if x.ndim == 3 else 1
    rows = x.numel() // width
    rows_per_cta, num_warps = _select_launch_config(rows, width)
    out = torch.empty_like(x)
    gate_out = torch.empty(_gate_output_shape(x), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        _pi05_adarms_norm_kernel[(triton.cdiv(rows, rows_per_cta),)](
            x,
            x,
            x,
            modulation,
            x,
            out,
            gate_out,
            rows,
            seq,
            width,
            3 * width,
            eps,
            D=width,
            ROWS=rows_per_cta,
            HAS_RESIDUAL=False,
            ROUND_RES_BF16=(x.dtype is torch.bfloat16),
            PREV_GATE_PER_TOKEN=False,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return out, gate_out


def _fake_gated_residual_adarms_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    prev_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del update, prev_gate, modulation, eps
    return (
        torch.empty_like(residual),
        torch.empty_like(residual),
        torch.empty(
            _gate_output_shape(residual), device=residual.device, dtype=residual.dtype
        ),
    )


@register_custom_op(
    op_name="diffusion_pi05_gated_residual_adarms_norm",
    mutates_args=[],
    fake_impl=_fake_gated_residual_adarms_norm,
)
@replay_launches
def fused_gated_residual_adarms_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    prev_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact bridged ``gated_residual`` + Pi0.5 AdaRMSNorm + modulation.

    Computes ``residual_out = residual + update * prev_gate`` and feeds it
    directly from registers into the ATen-ordered FP32 AdaRMSNorm + modulation
    epilogue, returning ``(residual_out, normed, gate)``.
    """
    if not can_use_pi05_gated_residual_adarms_norm(
        residual, update, prev_gate, modulation
    ):
        raise ValueError("unsupported Pi0.5 bridged gated_residual + AdaRMSNorm input")
    width = residual.shape[-1]
    seq = residual.shape[1] if residual.ndim == 3 else 1
    rows = residual.numel() // width
    rows_per_cta, num_warps = _select_launch_config(rows, width)
    per_token_gate = residual.ndim == 3 and prev_gate.shape[1] != 1
    prev_gate_row_stride = width if per_token_gate else prev_gate.stride(0)
    residual_out = torch.empty_like(residual)
    out = torch.empty_like(residual)
    gate_out = torch.empty(
        _gate_output_shape(residual), device=residual.device, dtype=residual.dtype
    )
    with torch.cuda.device(residual.device):
        _pi05_adarms_norm_kernel[(triton.cdiv(rows, rows_per_cta),)](
            update,
            residual,
            prev_gate,
            modulation,
            residual_out,
            out,
            gate_out,
            rows,
            seq,
            prev_gate_row_stride,
            3 * width,
            eps,
            D=width,
            ROWS=rows_per_cta,
            HAS_RESIDUAL=True,
            ROUND_RES_BF16=(residual.dtype is torch.bfloat16),
            PREV_GATE_PER_TOKEN=per_token_gate,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return residual_out, out, gate_out


__all__ = [
    "can_use_pi05_adarms_norm",
    "can_use_pi05_gated_residual_adarms_norm",
    "fused_adarms_norm_modulate",
    "fused_gated_residual_adarms_norm",
]
