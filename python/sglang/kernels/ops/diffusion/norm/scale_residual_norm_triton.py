"""
Triton fused diffusion normalization kernels.

Two fused operators are provided here:

  1. fused_norm_scale_shift_triton
       y = norm(x) * (1 + scale) + shift

  2. fused_gated_residual_norm_scale_shift_triton
       residual_out = residual + gate * x
       y            = norm(residual_out) * (1 + scale) + shift

LayerNorm and RMSNorm use fp32 reductions and intermediate arithmetic.

scale / shift / gate accept all the same broadcastable shapes as the
CuTeDSL version: [1], [D], [1/B, D], [1/B, 1/S, D], or [B, F, 1, D].
The frame-broadcast case ([B, F, 1, D]) is handled by passing the
frame length to the kernel and computing `frame_id = seq_id // frame_len`.

Op names are suffixed with `_triton` so they can coexist with the
CuTeDSL ops registered under the same module names.
"""

from typing import Optional, Tuple, Union

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from torch import Tensor

from sglang.srt.utils.custom_op import register_custom_op

# ---------------------------------------------------------------------------
# Validation (kept aligned with the CuTeDSL module).
# ---------------------------------------------------------------------------


def validate_x(t: Tensor, B: int, S: int, D: int) -> None:
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Validate failed: unsupported dtype: {t.dtype}")
    if t.shape != (B, S, D):
        raise ValueError(f"Validate failed: unsupported tensor shape: {t.shape}.")
    if t.stride()[-1] != 1:
        raise ValueError("Validate failed: not contiguous on dim D.")


def validate_weight_bias(t: Optional[Tensor], B: int, S: int, D: int) -> None:
    if t is None:
        return
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Validate failed: unsupported dtype: {t.dtype}")
    if t.shape != (D,):
        raise ValueError(f"Validate failed: unsupported tensor shape: {t.shape}.")
    if t.stride()[-1] != 1:
        raise ValueError("Validate failed: not contiguous on dim D.")


def validate_scale_shift(t: Tensor, B: int, S: int, D: int) -> None:
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Validate failed: unsupported dtype: {t.dtype}")
    failed = False
    if t.ndim == 1 and (t.shape[0] not in (1, D)):
        failed = True
    elif t.ndim == 2 and ((t.shape[0] not in (1, B)) or t.shape[1] != D):
        failed = True
    elif t.ndim == 3 and (
        (t.shape[0] not in (1, B)) or (t.shape[1] not in (1, S) or t.shape[2] != D)
    ):
        failed = True
    elif t.ndim == 4:
        F = t.shape[1]
        if F == 0 or t.shape[0] != B or t.shape[2] != 1 or t.shape[3] != D:
            failed = True
        elif S % F != 0:
            raise ValueError(f"Validate failed: S({S}) must be divisible by F({F}).")
    if failed or t.ndim not in (1, 2, 3, 4):
        raise ValueError(f"Validate failed: unsupported tensor shape: {t.shape}.")
    if t.stride()[-1] != 1:
        raise ValueError("Validate failed: not contiguous on dim D.")


def validate_gate(t: Union[Tensor, int, None], B: int, S: int, D: int) -> None:
    if not isinstance(t, Tensor):
        return
    validate_scale_shift(t, B, S, D)


# ---------------------------------------------------------------------------
# Broadcast helpers
# ---------------------------------------------------------------------------


def _to_kernel_view(
    t: Optional[Tensor], B: int, S: int, D: int
) -> Tuple[Optional[Tensor], int, int, int]:
    """
    Normalize a broadcastable [scale/shift/gate] tensor so the kernel can index
    it with (batch_id, seq_id_eff = seq_id // frame_len, col).

    Returns: (tensor_view, stride_outer, stride_inner, frame_len).
      - For < 4D inputs we re-broadcast to [B, S, D] (possibly with zero
        strides) and report frame_len = 1.
      - For 4D inputs [B, F, 1, D] we keep the original layout and report
        frame_len = S // F so the kernel computes the frame index itself.
    """
    if t is None:
        return None, 0, 0, 1

    if t.ndim <= 3:
        # The kernel assumes a unit stride along D, including scalar inputs.
        if t.ndim == 1 and t.numel() == 1:
            t = t.expand(D).contiguous()
        if t.ndim == 2:
            t = t.unsqueeze(1)
        view = t.expand(B, S, D)
        return view, view.stride(0), view.stride(1), 1

    if t.ndim == 4:
        F = t.shape[1]
        return t, t.stride(0), t.stride(1), S // F

    raise ValueError(f"Unsupported tensor ndim: {t.ndim}")


# ---------------------------------------------------------------------------
# Triton kernel
# ---------------------------------------------------------------------------


_AUTOTUNE_CONFIGS_SCALE_RESIDUAL = [
    triton.Config({}, num_warps=nw, num_stages=ns)
    for nw in (2, 4, 8)
    for ns in (2, 3, 4)
]


@triton.autotune(configs=_AUTOTUNE_CONFIGS_SCALE_RESIDUAL, key=["N"])
@triton.jit
def _fused_scale_residual_norm_scale_shift_kernel(
    Y_ptr,
    RES_OUT_ptr,
    RES_ptr,
    X_ptr,
    G_ptr,
    W_ptr,
    B_ptr,
    SC_ptr,
    SH_ptr,
    # per-row strides for the contiguous [B, S, D] tensors
    x_stride_row,
    res_stride_row,
    res_out_stride_row,
    y_stride_row,
    # (stride_outer, stride_inner, frame_len) for each broadcastable tensor
    g_stride_b,
    g_stride_s,
    g_frame_len: tl.constexpr,
    sc_stride_b,
    sc_stride_s,
    sc_frame_len: tl.constexpr,
    sh_stride_b,
    sh_stride_s,
    sh_frame_len: tl.constexpr,
    S,
    N,  # = D
    eps,
    IS_RMS_NORM: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SHIFT: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    batch_id = row // S
    seq_id = row % S

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = X_ptr + row * x_stride_row
    y_row = Y_ptr + row * y_stride_row

    # ---- value = (gate * x) + residual ----
    value = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_GATE:
        seq_eff_g = seq_id // g_frame_len
        g_row = G_ptr + batch_id * g_stride_b + seq_eff_g * g_stride_s
        gate = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
        value = value * gate

    if HAS_RESIDUAL:
        res_row = RES_ptr + row * res_stride_row
        residual = tl.load(res_row + cols, mask=mask, other=0.0).to(tl.float32)
        value = value + residual

    if STORE_RESIDUAL_OUT:
        res_out_row = RES_OUT_ptr + row * res_out_stride_row
        tl.store(res_out_row + cols, value, mask=mask)

    # ---- norm + (1 + scale) + shift ----
    if IS_RMS_NORM:
        var = tl.sum(tl.where(mask, value * value, 0.0), axis=0) / N
        rstd = tl.rsqrt(var + eps)
        x_hat = value * rstd
    else:
        mean = tl.sum(tl.where(mask, value, 0.0), axis=0) / N
        xbar = tl.where(mask, value - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        x_hat = (value - mean) * rstd

    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat * w
    if HAS_BIAS:
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat + b

    if HAS_SCALE:
        seq_eff_sc = seq_id // sc_frame_len
        sc_row = SC_ptr + batch_id * sc_stride_b + seq_eff_sc * sc_stride_s
        scale = tl.load(sc_row + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat * (1.0 + scale)

    if HAS_SHIFT:
        seq_eff_sh = seq_id // sh_frame_len
        sh_row = SH_ptr + batch_id * sh_stride_b + seq_eff_sh * sh_stride_s
        shift = tl.load(sh_row + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat + shift

    tl.store(y_row + cols, x_hat, mask=mask)


# ---------------------------------------------------------------------------
# Tiled kernel for non-power-of-2 D.
#
# The single-pass kernel above pads D up to next_power_of_2(D), wasting
# 25-37% of the lanes for D in {2560, 3072, 5120, 6144, 7168}. The tiled
# variant walks D in fully-active TILE_N-wide tiles (no mask), trading
# one extra pass over per-row inputs (which all hit L1) for zero padding.
# Used only when D is not a power of 2; pow2 D keeps the single-pass path.
# ---------------------------------------------------------------------------


@triton.autotune(configs=_AUTOTUNE_CONFIGS_SCALE_RESIDUAL, key=["N"])
@triton.jit
def _fused_scale_residual_norm_scale_shift_kernel_tiled(
    Y_ptr,
    RES_OUT_ptr,
    RES_ptr,
    X_ptr,
    G_ptr,
    W_ptr,
    B_ptr,
    SC_ptr,
    SH_ptr,
    x_stride_row,
    res_stride_row,
    res_out_stride_row,
    y_stride_row,
    g_stride_b,
    g_stride_s,
    g_frame_len: tl.constexpr,
    sc_stride_b,
    sc_stride_s,
    sc_frame_len: tl.constexpr,
    sh_stride_b,
    sh_stride_s,
    sh_frame_len: tl.constexpr,
    S,
    N,  # = D
    eps,
    IS_RMS_NORM: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SHIFT: tl.constexpr,
    TILE_N: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    batch_id = row // S
    seq_id = row % S

    x_row = X_ptr + row * x_stride_row
    y_row = Y_ptr + row * y_stride_row
    if HAS_RESIDUAL:
        res_row = RES_ptr + row * res_stride_row
    res_out_row = (
        RES_OUT_ptr + row * res_out_stride_row
    )  # valid when HAS_GATE|HAS_RESIDUAL, else dummy
    if HAS_GATE:
        seq_eff_g = seq_id // g_frame_len
        g_row = G_ptr + batch_id * g_stride_b + seq_eff_g * g_stride_s
    if HAS_SCALE:
        seq_eff_sc = seq_id // sc_frame_len
        sc_row = SC_ptr + batch_id * sc_stride_b + seq_eff_sc * sc_stride_s
    if HAS_SHIFT:
        seq_eff_sh = seq_id // sh_frame_len
        sh_row = SH_ptr + batch_id * sh_stride_b + seq_eff_sh * sh_stride_s

    # ---- Pass 1: compute value = gate*x + residual; accumulate stats; store res_out ----
    sum_val = 0.0
    sum_sq = 0.0
    for i in tl.static_range(NUM_TILES):
        cols = i * TILE_N + tl.arange(0, TILE_N)
        value = tl.load(x_row + cols).to(tl.float32)
        if HAS_GATE:
            gate = tl.load(g_row + cols).to(tl.float32)
            value = value * gate
        if HAS_RESIDUAL:
            residual = tl.load(res_row + cols).to(tl.float32)
            value = value + residual
        # Only cache merged value when there is an actual merge (gate or residual).
        # For K1 (pure x->norm), reloading x_row is cheaper than a GMEM roundtrip.
        if HAS_GATE or HAS_RESIDUAL:
            tl.store(res_out_row + cols, value)
        sum_sq += tl.sum(value * value, axis=0)
        if not IS_RMS_NORM:
            sum_val += tl.sum(value, axis=0)

    if IS_RMS_NORM:
        mean = 0.0
        var = sum_sq / N
    else:
        mean = sum_val / N
        # Pass 2 (LN only): recompute (value - mean)^2 for numerical stability.
        # Avoids the E[x^2] - mean^2 cancellation issue when var is small.
        sum_sq = 0.0
        for i in tl.static_range(NUM_TILES):
            cols = i * TILE_N + tl.arange(0, TILE_N)
            if HAS_GATE or HAS_RESIDUAL:
                value = tl.load(res_out_row + cols).to(tl.float32)
            else:
                value = tl.load(x_row + cols).to(tl.float32)
            diff = value - mean
            sum_sq += tl.sum(diff * diff, axis=0)
        var = sum_sq / N
    rstd = tl.rsqrt(var + eps)

    # ---- Final pass: normalize, apply weight/bias/scale/shift, store y ----
    for i in tl.static_range(NUM_TILES):
        cols = i * TILE_N + tl.arange(0, TILE_N)
        if HAS_GATE or HAS_RESIDUAL:
            value = tl.load(res_out_row + cols).to(tl.float32)
        else:
            value = tl.load(x_row + cols).to(tl.float32)
        x_hat = (value - mean) * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols).to(tl.float32)
            x_hat = x_hat * w
        if HAS_BIAS:
            b = tl.load(B_ptr + cols).to(tl.float32)
            x_hat = x_hat + b
        if HAS_SCALE:
            scale = tl.load(sc_row + cols).to(tl.float32)
            x_hat = x_hat * (1.0 + scale)
        if HAS_SHIFT:
            shift = tl.load(sh_row + cols).to(tl.float32)
            x_hat = x_hat + shift
        tl.store(y_row + cols, x_hat)


# ---------------------------------------------------------------------------
# Host launcher
# ---------------------------------------------------------------------------


def _check_D(D: int) -> None:
    if D % 256 != 0 or D > 8192:
        raise ValueError(f"D={D} not supported, must be multiple of 256 and <= 8192")


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _pick_tile_n(D: int) -> int:
    # D % 256 == 0 is guaranteed by _check_D. Prefer larger tiles for
    # higher per-tile parallelism, fall back to 256 when D doesn't divide.
    if D % 1024 == 0:
        return 1024
    if D % 512 == 0:
        return 512
    return 256


def _launch(
    x: Tensor,
    residual: Optional[Tensor],
    gate: Union[Tensor, int, None],
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Optional[Tensor],
    shift: Optional[Tensor],
    norm_type: str,
    eps: float,
    y: Tensor,
    residual_out: Optional[Tensor],
) -> None:
    B, S, D = x.shape
    M = B * S

    has_residual = residual is not None
    has_gate = isinstance(gate, Tensor)
    has_weight = weight is not None
    has_bias = bias is not None
    has_scale = scale is not None
    has_shift = shift is not None
    store_res_out = residual_out is not None

    x2d = x.reshape(M, D)
    y2d = y.reshape(M, D)
    res2d = residual.reshape(M, D) if has_residual else x2d
    if store_res_out:
        res_out2d = residual_out.reshape(M, D)
    elif has_gate or has_residual:
        res_out2d = torch.empty(M, D, dtype=x.dtype, device=x.device)
    else:
        res_out2d = x2d  # K1: no merge, scratch unused

    g_view, g_sb, g_ss, g_fl = _to_kernel_view(gate if has_gate else None, B, S, D)
    sc_view, sc_sb, sc_ss, sc_fl = _to_kernel_view(
        scale if has_scale else None, B, S, D
    )
    sh_view, sh_sb, sh_ss, sh_fl = _to_kernel_view(
        shift if has_shift else None, B, S, D
    )

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BLOCK_N:
        raise RuntimeError("Feature dim too large for fused norm kernel (>= 64KB).")

    grid = (M,)
    common_args = (
        y2d,
        res_out2d,
        res2d,
        x2d,
        g_view if has_gate else x2d,
        weight if has_weight else x2d,
        bias if has_bias else x2d,
        sc_view if has_scale else x2d,
        sh_view if has_shift else x2d,
        x2d.stride(0),
        res2d.stride(0),
        res_out2d.stride(0),
        y2d.stride(0),
        g_sb,
        g_ss,
        g_fl,
        sc_sb,
        sc_ss,
        sc_fl,
        sh_sb,
        sh_ss,
        sh_fl,
        S,
        D,
        eps,
    )
    common_kwargs = dict(
        IS_RMS_NORM=(norm_type == "rms"),
        HAS_RESIDUAL=has_residual,
        HAS_GATE=has_gate,
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        HAS_SCALE=has_scale,
        HAS_SHIFT=has_shift,
        STORE_RESIDUAL_OUT=store_res_out,
    )

    if _is_pow2(D):
        _fused_scale_residual_norm_scale_shift_kernel[grid](
            *common_args,
            **common_kwargs,
            BLOCK_N=BLOCK_N,
        )
    else:
        # Non-pow2 D: tile along N to avoid wasted lanes from padding.
        TILE_N = _pick_tile_n(D)
        NUM_TILES = D // TILE_N
        _fused_scale_residual_norm_scale_shift_kernel_tiled[grid](
            *common_args,
            **{k: v for k, v in common_kwargs.items() if k != "STORE_RESIDUAL_OUT"},
            TILE_N=TILE_N,
            NUM_TILES=NUM_TILES,
        )


def _fused_norm_scale_shift_impl(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float = 1e-5,
) -> Tensor:
    BSD = x.shape
    validate_x(x, *BSD)
    validate_weight_bias(weight, *BSD)
    validate_weight_bias(bias, *BSD)
    validate_scale_shift(scale, *BSD)
    validate_scale_shift(shift, *BSD)

    if norm_type not in ("layer", "rms"):
        raise ValueError('norm_type must be one of "layer" and "rms"')

    # rmsnorm has no bias term; drop it to match torch.rms_norm / cutedsl ref.
    if norm_type == "rms":
        bias = None

    _check_D(x.shape[-1])
    y = torch.empty_like(x)
    _launch(
        x,
        residual=None,
        gate=None,
        weight=weight,
        bias=bias,
        scale=scale,
        shift=shift,
        norm_type=norm_type,
        eps=eps,
        y=y,
        residual_out=None,
    )
    return y


def _fused_scale_residual_norm_scale_shift_impl(
    residual: Tensor,
    x: Tensor,
    gate: Optional[Tensor],
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float = 1e-5,
) -> Tuple[Tensor, Tensor]:
    BSD = x.shape
    validate_x(x, *BSD)
    validate_x(residual, *BSD)
    validate_gate(gate, *BSD)
    validate_weight_bias(weight, *BSD)
    validate_weight_bias(bias, *BSD)
    validate_scale_shift(scale, *BSD)
    validate_scale_shift(shift, *BSD)

    if norm_type not in ("layer", "rms"):
        raise ValueError('norm_type must be one of "layer" and "rms"')

    # rmsnorm has no bias term; drop it to match torch.rms_norm / cutedsl ref.
    if norm_type == "rms":
        bias = None

    _check_D(x.shape[-1])
    y = torch.empty_like(x)
    res_out = torch.empty_like(x)
    _launch(
        x,
        residual=residual,
        gate=gate,
        weight=weight,
        bias=bias,
        scale=scale,
        shift=shift,
        norm_type=norm_type,
        eps=eps,
        y=y,
        residual_out=res_out,
    )
    return y, res_out


# ---------------------------------------------------------------------------
# Custom op registration
# ---------------------------------------------------------------------------


def _fake_norm_scale_shift(x, weight, bias, scale, shift, norm_type, eps=1e-5):
    return torch.empty_like(x)


def _fake_scale_residual_norm_scale_shift(
    residual, x, gate, weight, bias, scale, shift, norm_type, eps=1e-5
):
    return torch.empty_like(x), torch.empty_like(x)


fused_norm_scale_shift_triton = register_custom_op(
    _fused_norm_scale_shift_impl,
    op_name="fused_norm_scale_shift_triton",
    mutates_args=[],
    fake_impl=_fake_norm_scale_shift,
)


fused_gated_residual_norm_scale_shift_triton = register_custom_op(
    _fused_scale_residual_norm_scale_shift_impl,
    op_name="fused_gated_residual_norm_scale_shift_triton",
    mutates_args=[],
    fake_impl=_fake_scale_residual_norm_scale_shift,
)
