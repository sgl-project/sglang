# SPDX-License-Identifier: Apache-2.0
"""RMSNorm with FP32 statistics and BF16 rounding before learned scale.

For widths 128/3072/3840 and SM120 width 4096 with at least 16 rows,
reproduce ATen's vectorized FP32 mean reduction in one kernel. CUDA Reduce.cuh uses 32 lanes, four accumulators
per lane, sequential fragment accumulation, then descending shuffle offsets.
Other shapes retain ATen's mean with fused pointwise operations around it.
Callers must verify against the live eager chain for each reduction regime.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.platform import is_cuda
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Match shfl_down: first half + second half, largest offset first.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _ordered_mean_from_partials(acc, ROWS: tl.constexpr, DIM: tl.constexpr):
    even, odd = tl.split(tl.reshape(acc, (ROWS, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    total = _fold_halves(total, ROWS, 16)
    total = _fold_halves(total, ROWS, 8)
    total = _fold_halves(total, ROWS, 4)
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    return mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / DIM)


@triton.jit
def _ordered_mean_square(
    X,
    M,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    if TOKEN_STRIDE == 0 or TOKEN_STRIDE == HEADS * DIM:
        offsets = rows * DIM
    else:
        offsets = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * DIM
    lanes = tl.arange(0, 32)
    parts = tl.arange(0, 4)
    acc = tl.full((ROWS, 32, 4), 0, tl.float32)
    # ATen vectorizes the already-rounded FP32 squares, four per lane.
    # Unroll to schedule loads ahead of the dependent accumulation chain.
    for chunk in tl.static_range(DIM // 128):
        cols = chunk * 128 + lanes[:, None] * 4 + parts[None, :]
        x = tl.load(
            X + offsets[:, None, None] + cols[None, :, :], rows[:, None, None] < M, 0
        ).to(tl.float32)
        acc = acc + mul_rn_f32(x, x)
    return _ordered_mean_from_partials(acc, ROWS, DIM)


@triton.jit
def _ordered_rstd(
    X,
    M,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
    EPS: tl.constexpr = 1e-6,
):
    mean = _ordered_mean_square(X, M, DIM, ROWS, HEADS, TOKEN_STRIDE)
    return cuda_rsqrtf(mean + EPS)


@triton.jit
def _mean_square_kernel(
    X,
    Out,
    M: tl.constexpr,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    if DIM == 64:
        offsets = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * HEAD_STRIDE
        x = tl.load(
            X + offsets[:, None] + tl.arange(0, 64)[None, :], rows[:, None] < M, 0
        ).to(tl.float32)
        # ATen does not vectorize width 64: each lane adds columns i and i+32.
        total = _fold_halves(mul_rn_f32(x, x), 16, 32)
        total = _fold_halves(total, 16, 16)
        total = _fold_halves(total, 16, 8)
        total = _fold_halves(total, 16, 4)
        total = _fold_halves(total, 16, 2)
        total = _fold_halves(total, 16, 1)
        mean = mul_rn_f32(tl.reshape(total, (16,)), 1.0 / 64)
    else:
        mean = _ordered_mean_square(X, M, DIM, 16, HEADS, TOKEN_STRIDE)
    tl.store(Out + rows, mean, rows < M)


def _fake_mean_square(x):
    return torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)


def can_use_rmsnorm_mean_square(x: torch.Tensor) -> bool:
    if not (
        is_cuda()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] in (64, 128, 4096)
        and 16 <= x.numel() // x.shape[-1]
        and x.numel() < 2**29
    ):
        return False
    if x.shape[-1] == 4096:
        return x.is_contiguous()
    return (
        x.ndim == 4
        and x.stride(-1) == 1
        and x.stride(-2) in (x.shape[-1], 128)
        and x.stride(1) >= x.shape[2] * x.stride(-2)
        and (x.shape[0] == 1 or x.stride(0) == x.shape[1] * x.stride(1))
    )


@register_custom_op(
    op_name="rmsnorm_mean_square_bitexact", mutates_args=[], fake_impl=_fake_mean_square
)
@replay_launches
def rmsnorm_mean_square_bitexact(x: torch.Tensor) -> torch.Tensor:
    """ATen-ordered BF16 mean-square for head-64/128 views or contiguous width 4096.

    At least 16 rows keeps the reduction at 32 lanes. Head-64 views may select
    either half of a head-128 allocation; token strides and storage offsets
    are preserved. Larger workspaces and other layouts require the reference.
    """
    if not can_use_rmsnorm_mean_square(x):
        raise ValueError("Unsupported ordered mean-square inputs")
    with torch.cuda.device(x.device):
        out = _fake_mean_square(x)
        dim = x.shape[-1]
        rows = x.numel() // dim
        _mean_square_kernel[(triton.cdiv(rows, 16),)](
            x,
            out,
            rows,
            dim,
            x.shape[2] if dim != 4096 else 1,
            x.stride(1) if dim != 4096 else 0,
            x.stride(-2),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _ordered_norm_kernel(
    X,
    Weight,
    Out,
    M: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    Scale=None,
    Residual=None,
    SEQ: tl.constexpr = 1,
    SCALE_STRIDE: tl.constexpr = 0,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rstd = _ordered_rstd(X, M, DIM, ROWS, EPS=EPS)

    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < M) & (cols[None, :] < DIM)
    x = tl.load(X + rows[:, None] * DIM + cols[None, :], mask, 0).to(tl.float32)
    weight = tl.load(Weight + cols, cols < DIM, 0).to(tl.float32)
    normalized = mul_rn_f32(x, rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    result = mul_rn_f32(normalized, weight[None, :])
    if Scale is not None:
        scale = tl.load(
            Scale + (rows // SEQ)[:, None] * SCALE_STRIDE + cols[None, :], mask, 0
        ).to(tl.float32)
        result = mul_rn_f32(result.to(tl.bfloat16).to(tl.float32), scale)
        if Residual is not None:
            residual = tl.load(
                Residual + rows[:, None] * DIM + cols[None, :], mask, 0
            ).to(tl.float32)
            result = residual + result.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + rows[:, None] * DIM + cols[None, :], result, mask)


@triton.jit
def _norm_modulate_kernel(
    X,
    Weight,
    Scale,
    Shift,
    Out,
    M: tl.constexpr,
    SEQ: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    SHIFT_STRIDE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 4096)
    mask = cols < 3072
    rstd = _ordered_rstd(X, M, 3072, 1)
    x = tl.load(X + row * 3072 + cols, mask, 0).to(tl.float32)
    weight = tl.load(Weight + cols, mask, 0).to(tl.float32)
    norm = mul_rn_f32(x, tl.sum(rstd, 0)).to(tl.bfloat16).to(tl.float32)
    norm = mul_rn_f32(norm, weight).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(Scale + (row // SEQ) * SCALE_STRIDE + cols, mask, 0).to(tl.float32)
    shift = tl.load(Shift + (row // SEQ) * SHIFT_STRIDE + cols, mask, 0).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    scaled = mul_rn_f32(norm, factor).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * 3072 + cols, scaled + shift, mask)


@triton.jit
def _norm_rope_kernel(
    X,
    Weight,
    Cos,
    Sin,
    Out,
    M: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    cols = tl.arange(0, 128)
    mask = rows[:, None] < M
    rstd = _ordered_rstd(X, M, 128, 16, HEADS, TOKEN_STRIDE)
    if TOKEN_STRIDE == HEADS * 128:
        offsets = rows * 128
    else:
        offsets = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * 128
    x = tl.load(X + offsets[:, None] + cols[None, :], mask, 0).to(tl.float32)
    weight = tl.load(Weight + cols).to(tl.float32)
    norm = mul_rn_f32(x, rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    norm = mul_rn_f32(norm, weight[None, :]).to(tl.bfloat16).to(tl.float32)
    lo, hi = tl.split(tl.permute(tl.reshape(norm, (16, 2, 64)), (0, 2, 1)))
    half_cols = tl.arange(0, 64)[None, :]
    rope_offsets = (rows // HEADS)[:, None] * 128 + half_cols
    cos_lo = tl.load(Cos + rope_offsets, mask, 0).to(tl.float32)
    cos_hi = tl.load(Cos + rope_offsets + 64, mask, 0).to(tl.float32)
    sin_lo = tl.load(Sin + rope_offsets, mask, 0).to(tl.float32)
    sin_hi = tl.load(Sin + rope_offsets + 64, mask, 0).to(tl.float32)
    out_lo = mul_rn_f32(lo, cos_lo).to(tl.bfloat16).to(tl.float32) + mul_rn_f32(
        -hi, sin_lo
    ).to(tl.bfloat16).to(tl.float32)
    out_hi = mul_rn_f32(hi, cos_hi).to(tl.bfloat16).to(tl.float32) + mul_rn_f32(
        lo, sin_hi
    ).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + rows[:, None] * 128 + half_cols, out_lo, mask)
    tl.store(Out + rows[:, None] * 128 + half_cols + 64, out_hi, mask)


@triton.jit
def _square_kernel(X, Squared, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, 0).to(tl.float32)
    tl.store(Squared + offsets, mul_rn_f32(x, x), offsets < N)


@triton.jit
def _normalize_kernel(
    X,
    Mean,
    Weight,
    Out,
    N: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FROM_RSTD: tl.constexpr = False,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask, 0).to(tl.float32)
    stat = tl.load(Mean + offsets // DIM, mask, 0)
    weight = tl.load(Weight + offsets % DIM, mask, 0).to(tl.float32)
    if FROM_RSTD:
        # SANA-WM supplies ATen's reciprocal RMS and rounds only after gamma.
        normalized = mul_rn_f32(x, stat)
    else:
        normalized = mul_rn_f32(x, cuda_rsqrtf(stat + EPS))
        # MOSSImage and Ming-Image round the normalized activation before gamma.
        normalized = normalized.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offsets, mul_rn_f32(normalized, weight), mask)


def _fake_apply_rms_weight_bf16(x, rstd, weight):
    return torch.empty_like(x, dtype=torch.bfloat16)


@register_custom_op(
    op_name="apply_rms_weight_bf16",
    mutates_args=[],
    fake_impl=_fake_apply_rms_weight_bf16,
)
@replay_launches
def apply_rms_weight_bf16(
    x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Apply an existing FP32 reciprocal RMS and weight, then round to BF16."""
    if not (
        is_cuda()
        and x.is_cuda
        and x.device == rstd.device == weight.device
        and x.dtype == rstd.dtype == torch.float32
        and weight.dtype in (torch.float32, torch.bfloat16)
        and x.ndim == 3
        and x.numel() > 0
        and rstd.shape == (*x.shape[:-1], 1)
        and weight.shape == (x.shape[-1],)
        and x.is_contiguous()
        and rstd.is_contiguous()
        and weight.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous CUDA FP32 activations and reciprocal RMS, "
            "with one FP32 or BF16 weight per channel."
        )
    with torch.cuda.device(x.device):
        out = torch.empty_like(x, dtype=torch.bfloat16)
        size = x.numel()
        block = 1024
        _normalize_kernel[(triton.cdiv(size, block),)](
            x,
            rstd,
            weight,
            out,
            size,
            x.shape[-1],
            block,
            0.0,
            FROM_RSTD=True,
            enable_fp_fusion=False,
        )
    return out


def can_use_rmsnorm_cast_before_weight(
    *,
    device: torch.device,
    dtype: torch.dtype,
    contiguous: bool = True,
    eps: float = 1e-6,
) -> bool:
    return (
        is_cuda()
        and device.type == "cuda"
        and dtype == torch.bfloat16
        and eps in (1e-6, 1e-5)
        and contiguous
    )


def can_use_rmsnorm_cast_before_weight_modulate(
    *, device: torch.device, dtype: torch.dtype, dim: int, rows: int
) -> bool:
    return (
        can_use_rmsnorm_cast_before_weight(device=device, dtype=dtype)
        and dim == 3072
        and rows >= 16
        and rows * dim < 2**29
    )


def can_use_rmsnorm_cast_before_weight_rope(
    *, device: torch.device, dtype: torch.dtype, dim: int, rows: int
) -> bool:
    return (
        can_use_rmsnorm_cast_before_weight(device=device, dtype=dtype)
        and dim == 128
        and rows >= 16
        and rows * dim < 2**29
    )


def _valid_rmsnorm_cast_before_weight(
    x: torch.Tensor, weight: torch.Tensor, *, require_contiguous: bool = True
) -> bool:
    return (
        is_cuda()
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim >= 2
        and weight.shape == (x.shape[-1],)
        and (not require_contiguous or x.is_contiguous())
        and weight.is_contiguous()
        and x.numel() > 0
    )


def _fake_rmsnorm_cast_before_weight(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return torch.empty_like(x)


def _valid_rmsnorm_cast_before_weight_modulate(x, weight, scale, shift):
    return (
        _valid_rmsnorm_cast_before_weight(x, weight)
        and x.ndim == 3
        and x.shape[-1] == 3072
        and 16 <= x.numel() // 3072
        and x.numel() < 2**29
        and scale.shape == shift.shape == (x.shape[0], 3072)
        and scale.dtype == shift.dtype == x.dtype
        and scale.device == shift.device == x.device
        and scale.stride(-1) == shift.stride(-1) == 1
    )


def _valid_rmsnorm_cast_before_weight_rope(x, weight, cos, sin):
    return (
        _valid_rmsnorm_cast_before_weight(x, weight, require_contiguous=False)
        and x.ndim == 4
        and x.shape[-1] == 128
        and x.stride(-1) == 1
        and x.stride(-2) == 128
        and x.stride(1) >= x.shape[2] * 128
        and (x.shape[0] == 1 or x.stride(0) == x.shape[1] * x.stride(1))
        and 16 <= x.numel() // 128
        and x.numel() < 2**29
        and cos.shape == sin.shape == (x.shape[0] * x.shape[1], 128)
        and cos.dtype == sin.dtype == x.dtype
        and cos.device == sin.device == x.device
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


def _fake_rmsnorm_epilogue(x, weight, first, second):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@register_custom_op(
    op_name="rmsnorm_cast_before_weight_modulate_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_epilogue,
)
@replay_launches
def rmsnorm_cast_before_weight_modulate_bitexact(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    if not _valid_rmsnorm_cast_before_weight_modulate(x, weight, scale, shift):
        raise ValueError("Unsupported MOSSImage RMSNorm + modulation inputs.")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        rows = x.numel() // 3072
        _norm_modulate_kernel[(rows,)](
            x,
            weight,
            scale,
            shift,
            out,
            rows,
            x.shape[1],
            scale.stride(0),
            shift.stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@register_custom_op(
    op_name="rmsnorm_cast_before_weight_rope_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_epilogue,
)
@replay_launches
def rmsnorm_cast_before_weight_rope_bitexact(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    if not _valid_rmsnorm_cast_before_weight_rope(x, weight, cos, sin):
        raise ValueError("Unsupported MOSSImage RMSNorm + RoPE inputs.")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        rows = x.numel() // 128
        _norm_rope_kernel[(triton.cdiv(rows, 16),)](
            x,
            weight,
            cos,
            sin,
            out,
            rows,
            x.shape[2],
            x.stride(1),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@register_custom_op(
    op_name="rmsnorm_cast_before_weight_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_cast_before_weight,
)
def rmsnorm_cast_before_weight_bitexact(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Match ``(x.float() * rsqrt(mean(x.float()**2) + eps)).bf16() * w``."""
    if not _valid_rmsnorm_cast_before_weight(x, weight) or eps not in (1e-6, 1e-5):
        raise ValueError(
            "RMSNorm requires contiguous CUDA BF16 inputs and weight, "
            "with eps=1e-6 or eps=1e-5."
        )
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        dim = x.shape[-1]
        rows = x.numel() // dim
        # At least 16 rows keeps ATen's reduction width at 32 lanes for
        # these dimensions. Smaller row counts can select a different tree.
        # Larger FP32 workspaces can make TensorIterator split the reduction.
        ordered_dim = dim in (128, 3072, 3840) or (
            dim == 4096 and current_arch().is_sm(12, 0)
        )
        if ordered_dim and rows >= 16 and x.numel() < 2**29:
            rows_per_cta = 2 if dim == 4096 else 4
            _ordered_norm_kernel[(triton.cdiv(rows, rows_per_cta),)](
                x,
                weight,
                out,
                rows,
                dim,
                rows_per_cta,
                triton.next_power_of_2(dim),
                eps,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return out
        squared = torch.empty_like(x, dtype=torch.float32)
        grid = (triton.cdiv(x.numel(), 1024),)
        _square_kernel[grid](x, squared, x.numel(), 1024, enable_fp_fusion=False)
        mean = squared.mean(-1, keepdim=True)
        _normalize_kernel[grid](
            x,
            mean,
            weight,
            out,
            x.numel(),
            x.shape[-1],
            1024,
            eps,
            enable_fp_fusion=False,
        )
    return out


def can_use_rmsnorm_cast_before_weight_scale(x, weight, scale, residual=None):
    return (
        _valid_rmsnorm_cast_before_weight(x, weight)
        and x.ndim == 3
        and x.shape[-1] == 3840
        and 16 <= x.numel() // 3840
        and x.numel() < 2**29
        and scale.shape == (x.shape[0], 1, 3840)
        and scale.dtype == x.dtype
        and scale.device == x.device
        and scale.stride(-1) == 1
        and (
            residual is None
            or (
                residual.shape == x.shape
                and residual.dtype == x.dtype
                and residual.device == x.device
                and residual.is_contiguous()
            )
        )
    )


def _fake_rmsnorm_scale(x, weight, scale, residual=None, eps=1e-5):
    return torch.empty_like(x)


@register_custom_op(
    op_name="rmsnorm_cast_before_weight_scale_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_scale,
)
@replay_launches
def rmsnorm_cast_before_weight_scale_bitexact(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Ming norm + scale, optionally adding a residual after BF16 rounding."""
    if not can_use_rmsnorm_cast_before_weight_scale(
        x, weight, scale, residual
    ) or eps not in (1e-6, 1e-5):
        raise ValueError("Unsupported Ming RMSNorm + scale inputs.")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        rows = x.numel() // 3840
        _ordered_norm_kernel[(triton.cdiv(rows, 4),)](
            x,
            weight,
            out,
            rows,
            3840,
            4,
            4096,
            eps,
            scale,
            residual,
            x.shape[1],
            scale.stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _ordered_norm_cast_after_weight_kernel(
    X,
    Weight,
    Out,
    M,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rstd = _ordered_rstd(X, M, DIM, ROWS, EPS=EPS)
    in_bounds = rows < M
    for chunk in tl.static_range(DIM // 128):
        cols = chunk * 128 + tl.arange(0, 128)
        offsets = rows[:, None] * DIM + cols[None, :]
        x = tl.load(X + offsets, in_bounds[:, None], 0).to(tl.float32)
        weight = tl.load(Weight + cols).to(tl.float32)
        result = mul_rn_f32(mul_rn_f32(x, rstd[:, None]), weight[None, :])
        tl.store(Out + offsets, result, in_bounds[:, None])


def _valid_rmsnorm_cast_after_weight(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> bool:
    return (
        is_cuda()
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and x.ndim == 3
        and x.shape[-1] == 2560
        and weight.shape == (2560,)
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.numel() >= 16 * 2560
        and x.numel() < 2**29
        and eps in (1e-6, 1e-5)
    )


@register_custom_op(
    op_name="rmsnorm_cast_after_weight_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_cast_before_weight,
)
@replay_launches
def rmsnorm_cast_after_weight_bitexact(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Match ``(x.float() * rsqrt(mean(x.float()**2) + eps) * w.float()).bf16()``.

    SANA-Video 2.0 rounds only after the weight multiply, so the ordered
    mean-square reduction and both FP32 multiplies run in a single pass.
    """
    if not _valid_rmsnorm_cast_after_weight(x, weight, eps):
        raise ValueError(
            "RMSNorm requires contiguous CUDA BF16 activations of width 2560 "
            "and a BF16 or FP32 weight, with eps=1e-6 or eps=1e-5."
        )
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        rows = x.numel() // 2560
        _ordered_norm_cast_after_weight_kernel[(triton.cdiv(rows, 4),)](
            x,
            weight,
            out,
            rows,
            2560,
            4,
            eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
