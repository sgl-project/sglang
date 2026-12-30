"""
Triton fused diffusion normalization kernels.

Two fused operators are provided here:

  1. fused_norm_tanh_mul_add_triton
       y = norm(x) * tanh(scale) + shift

  2. fused_norm_tanh_mul_add_norm_scale_triton
       y  = norm(x) * tanh(scale) + shift
       y2 = norm(y) * (1 + scale2)

LayerNorm and RMSNorm use fp32 reductions and intermediate arithmetic.

Op names are suffixed with `_triton` so they can coexist with the
CuTeDSL ops registered under the same module names.
"""

from typing import Optional, Tuple

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from torch import Tensor
from triton.language.extra import libdevice  # type: ignore

from sglang.srt.utils.custom_op import register_custom_op

# ---------------------------------------------------------------------------
# Validation (kept aligned with the CuTeDSL module so existing callers and
# tests can swap the two implementations without changing input contracts).
# ---------------------------------------------------------------------------


def validate_3d(t: Tensor, B: int, S: int, D: int) -> None:
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Validate failed: unsupported dtype: {t.dtype}")
    if (
        t.ndim != 3
        or (t.shape[0] not in (1, B))
        or (t.shape[1] not in (1, S) or t.shape[2] != D)
    ):
        raise ValueError(f"Validate failed: unsupported 3d-tensor: {t.shape}.")
    if t.stride()[-1] != 1:
        raise ValueError("Validate failed: not contiguous on dim D.")


def validate_weight_bias(t: Optional[Tensor], D: int) -> None:
    if t is None:
        return
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Validate failed: unsupported dtype: {t.dtype}")
    if t.shape != (D,):
        raise ValueError(f"Validate failed: unsupported tensor shape: {t.shape}.")
    if t.stride()[-1] != 1:
        raise ValueError("Validate failed: not contiguous on dim D.")


# ---------------------------------------------------------------------------
# Triton kernel
# ---------------------------------------------------------------------------


_AUTOTUNE_CONFIGS_NORM_TANH = [
    triton.Config({}, num_warps=nw, num_stages=ns)
    for nw in (2, 4, 8)
    for ns in (2, 3, 4)
]


@triton.autotune(configs=_AUTOTUNE_CONFIGS_NORM_TANH, key=["N"])
@triton.jit
def _fused_norm_tanh_mul_add_kernel(
    Y_ptr,
    Y2_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    SC_ptr,
    SH_ptr,
    W2_ptr,
    B2_ptr,
    SC2_ptr,
    # Strides for the per-row inputs.
    x_stride_row,
    y_stride_row,
    y2_stride_row,
    # scale/shift live as broadcastable views over (B, S, D); we walk them
    # with (stride_b, stride_s) so [1,1,D] / [1,S,D] / [B,1,D] / [B,S,D] all
    # work as zero-stride expanded views.
    sc_stride_b,
    sc_stride_s,
    sh_stride_b,
    sh_stride_s,
    sc2_stride_b,
    sc2_stride_s,
    # Layout shape.
    S,
    N,  # = D (hidden dim)
    eps,
    IS_RMS_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_NORM2: tl.constexpr,
    HAS_WEIGHT2: tl.constexpr,
    HAS_BIAS2: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    batch_id = row // S
    seq_id = row % S

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = X_ptr + row * x_stride_row
    y_row = Y_ptr + row * y_stride_row

    # ---- norm1: y = norm(x) * tanh(scale) + shift ----
    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)

    if IS_RMS_NORM:
        var = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / N
        rstd = tl.rsqrt(var + eps)
        x_hat = x * rstd
    else:
        mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / N
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        x_hat = (x - mean) * rstd

    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat * w
    if HAS_BIAS:
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat + b

    sc_row = SC_ptr + batch_id * sc_stride_b + seq_id * sc_stride_s
    sh_row = SH_ptr + batch_id * sh_stride_b + seq_id * sh_stride_s
    scale = tl.load(sc_row + cols, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(sh_row + cols, mask=mask, other=0.0).to(tl.float32)

    y = x_hat * libdevice.tanh(scale) + shift

    # Cast to the storage dtype of Y by storing through Y_ptr (Triton handles
    # the conversion at store-time based on the pointer element type).
    tl.store(y_row + cols, y, mask=mask)

    if IS_NORM2:
        # ---- norm2: y2 = norm(y) * (1 + scale2) ----
        # Match CuTeDSL semantics: it stores y in storage dtype before norm2,
        # so the second norm sees the lossy-cast value for fp16/bf16 (and the
        # exact value for fp32). We do the downcast-upcast in registers — the
        # gmem store-then-load same-address pattern is not reliably coherent
        # for fp32 within a single Triton kernel.
        y_storage = y.to(Y_ptr.dtype.element_ty).to(tl.float32)

        if IS_RMS_NORM:
            var2 = tl.sum(tl.where(mask, y_storage * y_storage, 0.0), axis=0) / N
            rstd2 = tl.rsqrt(var2 + eps)
            y_hat = y_storage * rstd2
        else:
            mean2 = tl.sum(tl.where(mask, y_storage, 0.0), axis=0) / N
            ybar = tl.where(mask, y_storage - mean2, 0.0)
            var2 = tl.sum(ybar * ybar, axis=0) / N
            rstd2 = tl.rsqrt(var2 + eps)
            y_hat = (y_storage - mean2) * rstd2

        if HAS_WEIGHT2:
            w2 = tl.load(W2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y_hat = y_hat * w2
        if HAS_BIAS2:
            b2 = tl.load(B2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y_hat = y_hat + b2

        sc2_row = SC2_ptr + batch_id * sc2_stride_b + seq_id * sc2_stride_s
        scale2 = tl.load(sc2_row + cols, mask=mask, other=0.0).to(tl.float32)
        y2 = y_hat * (1.0 + scale2)

        y2_row = Y2_ptr + row * y2_stride_row
        tl.store(y2_row + cols, y2, mask=mask)


# ---------------------------------------------------------------------------
# Tiled kernel for non-power-of-2 D.
#
# Same motivation as the tiled variant in scale_residual_norm_scale_shift:
# walk D in fully-active TILE_N-wide tiles to eliminate the 25-37% lane
# waste the single-pass kernel pays when next_power_of_2(D) > D. Used only
# when D is not a power of 2; pow2 D keeps the single-pass path.
#

# Pass count by mode:
#   RMSNorm, no norm2:  2 passes (stats1, apply1).
#   RMSNorm, norm2:     3 passes (stats1, apply1+stats2, load-y-from-gmem+apply2).
#   LayerNorm, no norm2: 3 passes (sum1, sum_sq1 with mean, apply1).
#   LayerNorm, norm2:   4 passes (sum1, sum_sq1 with mean1, apply1+stats2 via E[x^2]-mean^2, load-y-from-gmem+apply2).
# ---------------------------------------------------------------------------


@triton.autotune(configs=_AUTOTUNE_CONFIGS_NORM_TANH, key=["N"])
@triton.jit
def _fused_norm_tanh_mul_add_kernel_tiled(
    Y_ptr,
    Y2_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    SC_ptr,
    SH_ptr,
    W2_ptr,
    B2_ptr,
    SC2_ptr,
    x_stride_row,
    y_stride_row,
    y2_stride_row,
    sc_stride_b,
    sc_stride_s,
    sh_stride_b,
    sh_stride_s,
    sc2_stride_b,
    sc2_stride_s,
    S,
    N,  # = D
    eps,
    IS_RMS_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_NORM2: tl.constexpr,
    HAS_WEIGHT2: tl.constexpr,
    HAS_BIAS2: tl.constexpr,
    TILE_N: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    batch_id = row // S
    seq_id = row % S

    x_row = X_ptr + row * x_stride_row
    y_row = Y_ptr + row * y_stride_row
    sc_row = SC_ptr + batch_id * sc_stride_b + seq_id * sc_stride_s
    sh_row = SH_ptr + batch_id * sh_stride_b + seq_id * sh_stride_s
    if IS_NORM2:
        y2_row = Y2_ptr + row * y2_stride_row
        sc2_row = SC2_ptr + batch_id * sc2_stride_b + seq_id * sc2_stride_s

    # ---- Pass 1: norm1 stats over x ----
    sum_val = 0.0
    sum_sq = 0.0
    for i in tl.static_range(NUM_TILES):
        cols = i * TILE_N + tl.arange(0, TILE_N)
        x = tl.load(x_row + cols).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
        if not IS_RMS_NORM:
            sum_val += tl.sum(x, axis=0)

    if IS_RMS_NORM:
        mean = 0.0
        var = sum_sq / N
    else:
        mean = sum_val / N
        # LN: recompute (x - mean)^2 in a separate pass for numerical stability.
        sum_sq = 0.0
        for i in tl.static_range(NUM_TILES):
            cols = i * TILE_N + tl.arange(0, TILE_N)
            x = tl.load(x_row + cols).to(tl.float32)
            diff = x - mean
            sum_sq += tl.sum(diff * diff, axis=0)
        var = sum_sq / N
    rstd = tl.rsqrt(var + eps)

    # ---- Pass 2: compute y = norm(x)*tanh(scale)+shift, store y, accumulate norm2 stats ----
    sum_val2 = 0.0
    sum_sq2 = 0.0
    for i in tl.static_range(NUM_TILES):
        cols = i * TILE_N + tl.arange(0, TILE_N)
        x = tl.load(x_row + cols).to(tl.float32)
        x_hat = (x - mean) * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols).to(tl.float32)
            x_hat = x_hat * w
        if HAS_BIAS:
            b = tl.load(B_ptr + cols).to(tl.float32)
            x_hat = x_hat + b
        scale = tl.load(sc_row + cols).to(tl.float32)
        shift = tl.load(sh_row + cols).to(tl.float32)
        y = x_hat * libdevice.tanh(scale) + shift
        tl.store(y_row + cols, y)

        if IS_NORM2:
            # In-register dtype roundtrip — match CuTeDSL semantics where the
            # second norm sees the storage-dtype-cast value (lossy for fp16/bf16).
            y_storage = y.to(Y_ptr.dtype.element_ty).to(tl.float32)
            sum_sq2 += tl.sum(y_storage * y_storage, axis=0)
            if not IS_RMS_NORM:
                sum_val2 += tl.sum(y_storage, axis=0)

    if IS_NORM2:
        if IS_RMS_NORM:
            mean2 = 0.0
            var2 = sum_sq2 / N
        else:
            mean2 = sum_val2 / N
            # E[x^2] - mean^2 (cheaper than another full pass; tolerance for LN
            # bf16 path is 5e-2 which absorbs the cancellation error here).
            var2 = sum_sq2 / N - mean2 * mean2
        rstd2 = tl.rsqrt(var2 + eps)

        # ---- Pass 3: load y from gmem (stored in Pass 2), apply norm2, store y2 ----
        for i in tl.static_range(NUM_TILES):
            cols = i * TILE_N + tl.arange(0, TILE_N)
            y_storage = tl.load(y_row + cols).to(tl.float32)

            y_hat = (y_storage - mean2) * rstd2
            if HAS_WEIGHT2:
                w2 = tl.load(W2_ptr + cols).to(tl.float32)
                y_hat = y_hat * w2
            if HAS_BIAS2:
                b2 = tl.load(B2_ptr + cols).to(tl.float32)
                y_hat = y_hat + b2
            scale2 = tl.load(sc2_row + cols).to(tl.float32)
            y2 = y_hat * (1.0 + scale2)
            tl.store(y2_row + cols, y2)


# ---------------------------------------------------------------------------
# Host wrappers
# ---------------------------------------------------------------------------


def _bsd_strides(t: Tensor) -> Tuple[int, int]:
    # `t` is a [B, S, D] (possibly expanded) view; D-stride is always 1, we
    # only need (stride_b, stride_s) to walk the per-row offset.
    return t.stride(0), t.stride(1)


def _launch(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    weight2: Optional[Tensor],
    bias2: Optional[Tensor],
    scale2: Optional[Tensor],
    norm_type: str,
    eps: float,
    y: Tensor,
    y2: Optional[Tensor],
) -> None:
    B, S, D = x.shape
    M = B * S

    x2d = x.reshape(M, D)
    y2d = y.reshape(M, D)

    scale_bsd = scale.expand(B, S, D)
    shift_bsd = shift.expand(B, S, D)
    sc_sb, sc_ss = _bsd_strides(scale_bsd)
    sh_sb, sh_ss = _bsd_strides(shift_bsd)

    is_norm2 = y2 is not None
    if is_norm2:
        scale2_bsd = scale2.expand(B, S, D)
        sc2_sb, sc2_ss = _bsd_strides(scale2_bsd)
        y22d = y2.reshape(M, D)
    else:
        scale2_bsd = x  # dummy; not read in kernel
        sc2_sb = sc2_ss = 0
        y22d = x  # dummy

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BLOCK_N:
        raise RuntimeError("Feature dim too large for fused norm kernel (>= 64KB).")

    grid = (M,)
    common_args = (
        y2d,
        y22d,
        x2d,
        weight if weight is not None else x2d,
        bias if bias is not None else x2d,
        scale_bsd,
        shift_bsd,
        weight2 if (is_norm2 and weight2 is not None) else x2d,
        bias2 if (is_norm2 and bias2 is not None) else x2d,
        scale2_bsd,
        x2d.stride(0),
        y2d.stride(0),
        y22d.stride(0) if is_norm2 else 0,
        sc_sb,
        sc_ss,
        sh_sb,
        sh_ss,
        sc2_sb,
        sc2_ss,
        S,
        D,
        eps,
    )
    common_kwargs = dict(
        IS_RMS_NORM=(norm_type == "rms"),
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        IS_NORM2=is_norm2,
        HAS_WEIGHT2=(is_norm2 and weight2 is not None),
        HAS_BIAS2=(is_norm2 and bias2 is not None),
    )

    if _is_pow2(D):
        _fused_norm_tanh_mul_add_kernel[grid](
            *common_args,
            **common_kwargs,
            BLOCK_N=BLOCK_N,
        )
    else:
        TILE_N = _pick_tile_n(D)
        NUM_TILES = D // TILE_N
        _fused_norm_tanh_mul_add_kernel_tiled[grid](
            *common_args,
            **common_kwargs,
            TILE_N=TILE_N,
            NUM_TILES=NUM_TILES,
        )


def _check_D(D: int) -> None:
    # Kept aligned with CuTeDSL constraints so existing callers can swap.
    if D % 256 != 0 or D > 8192:
        raise ValueError(f"D={D} not supported, must be multiple of 256 and <= 8192")


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _pick_tile_n(D: int) -> int:
    if D % 1024 == 0:
        return 1024
    if D % 512 == 0:
        return 512
    return 256


def _fused_norm_tanh_mul_add_impl(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float = 1e-5,
) -> Tensor:
    BSD = x.shape
    validate_3d(x, *BSD)
    validate_weight_bias(weight, BSD[2])
    validate_weight_bias(bias, BSD[2])
    validate_3d(scale, *BSD)
    validate_3d(shift, *BSD)

    if norm_type not in ("layer", "rms"):
        raise ValueError('norm_type must be one of "layer" and "rms"')

    # rmsnorm has no bias term; drop it to match torch.rms_norm / cutedsl ref.
    if norm_type == "rms":
        bias = None

    _check_D(x.shape[-1])
    y = torch.empty_like(x)
    _launch(
        x,
        weight,
        bias,
        scale,
        shift,
        weight2=None,
        bias2=None,
        scale2=None,
        norm_type=norm_type,
        eps=eps,
        y=y,
        y2=None,
    )
    return y


def _fused_norm_tanh_mul_add_norm_scale_impl(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    weight2: Optional[Tensor],
    bias2: Optional[Tensor],
    scale2: Tensor,
    norm_type: str,
    eps: float = 1e-5,
) -> Tuple[Tensor, Tensor]:
    BSD = x.shape
    validate_3d(x, *BSD)
    validate_weight_bias(weight, BSD[2])
    validate_weight_bias(bias, BSD[2])
    validate_3d(scale, *BSD)
    validate_3d(shift, *BSD)
    validate_weight_bias(weight2, BSD[2])
    validate_weight_bias(bias2, BSD[2])
    validate_3d(scale2, *BSD)

    if norm_type not in ("layer", "rms"):
        raise ValueError('norm_type must be one of "layer" and "rms"')

    # rmsnorm has no bias term; drop bias/bias2 to match torch.rms_norm.
    if norm_type == "rms":
        bias = None
        bias2 = None

    _check_D(x.shape[-1])
    y = torch.empty_like(x)
    y2 = torch.empty_like(x)
    _launch(
        x,
        weight,
        bias,
        scale,
        shift,
        weight2=weight2,
        bias2=bias2,
        scale2=scale2,
        norm_type=norm_type,
        eps=eps,
        y=y,
        y2=y2,
    )
    return y, y2


# ---------------------------------------------------------------------------
# Custom op registration
# ---------------------------------------------------------------------------


def _fake_norm_tanh_mul_add(x, weight, bias, scale, shift, norm_type, eps=1e-5):
    return torch.empty_like(x)


def _fake_norm_tanh_mul_add_norm_scale(
    x, weight, bias, scale, shift, weight2, bias2, scale2, norm_type, eps=1e-5
):
    return torch.empty_like(x), torch.empty_like(x)


fused_norm_tanh_mul_add_triton = register_custom_op(
    _fused_norm_tanh_mul_add_impl,
    op_name="fused_norm_tanh_mul_add_triton",
    mutates_args=[],
    fake_impl=_fake_norm_tanh_mul_add,
)


fused_norm_tanh_mul_add_norm_scale_triton = register_custom_op(
    _fused_norm_tanh_mul_add_norm_scale_impl,
    op_name="fused_norm_tanh_mul_add_norm_scale_triton",
    mutates_args=[],
    fake_impl=_fake_norm_tanh_mul_add_norm_scale,
)
