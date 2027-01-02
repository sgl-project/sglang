# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel for ``Magi2ModalityRMSNorm``.

Replaces the eager chain (``x.float()``, ``pow(2)``, ``mean``, ``rsqrt``,
``weight.index_select(0, modality_ids)`` materializing a full ``[T, C]`` FP32
weight copy, multiply, and cast) with a single-pass (``width <= 8192``) or
two-pass tiled (``width > 8192``) kernel using 64-bit row base pointers + 32-bit
column offsets for optimal CDNA4/CUDA register occupancy.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import torch
import triton
import triton.language as tl

_IS_HIP = torch.version.hip is not None
_PRENORM_BYPASS = threading.local()
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ACL_FORMAT_ND = 2


def _ensure_npu_nd(t: torch.Tensor, *, allow_strided_nd: bool = False) -> torch.Tensor:
    import torch_npu

    if int(torch_npu.get_npu_format(t)) != _ACL_FORMAT_ND:
        return torch_npu.npu_format_cast(t, _ACL_FORMAT_ND).contiguous()
    if allow_strided_nd and t.stride(-1) == 1:
        return t
    return t if t.is_contiguous() else t.contiguous()


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 48)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except Exception:
        return 48


@triton.jit(
    do_not_specialize=[
        "T",
        "H",
        "C",
        "x_stride_t",
        "x_stride_h",
        "out_stride_t",
        "out_stride_h",
        "num_programs",
    ]
)
def _magi2_modality_rmsnorm_small_npu_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    num_programs,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Persistent-grid Ascend NPU kernel for small widths (``C <= 256``).

    Each tile owns ``BLOCK_H`` heads of a single token ``t`` so ``ids_ptr[t]`` is
    a scalar load and ``w_ptr + mod * C`` is a single contiguous 1D vector load,
    avoiding 2D indirect gathers and int64 vector div/mod on Ascend vector cores.
    """
    pid = tl.program_id(0).to(tl.int64)
    T64 = T.to(tl.int64)
    H64 = H.to(tl.int64)
    C64 = C.to(tl.int64)
    num_h_tiles = tl.cdiv(H64, BLOCK_H)
    total_tiles = T64 * num_h_tiles
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    h_step = tl.arange(0, BLOCK_H)

    if NUM_MODALITY == 1:
        w_vec = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    elif IDS_SCALAR:
        mod0 = tl.load(ids_ptr).to(tl.int64)
        w_vec = tl.load(w_ptr + mod0 * C64 + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )

    tile = pid
    while tile < total_tiles:
        t = tile // num_h_tiles
        h_tile = (tile % num_h_tiles).to(tl.int32)
        h_offs = h_tile * BLOCK_H + h_step
        h_mask = h_offs < H
        mask = h_mask[:, None] & c_mask[None, :]
        x_base = x_ptr + t * x_stride_t
        x = tl.load(
            x_base + h_offs[:, None] * x_stride_h + c_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=1)
        rstd = tl.rsqrt(sum_sq / C.to(tl.float32) + eps)
        if NUM_MODALITY == 1 or IDS_SCALAR:
            y = (x * rstd[:, None]) * w_vec[None, :]
        else:
            mod = tl.load(ids_ptr + t).to(tl.int64)
            w = tl.load(w_ptr + mod * C64 + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            y = (x * rstd[:, None]) * w[None, :]
        out_base = out_ptr + t * out_stride_t
        tl.store(
            out_base + h_offs[:, None] * out_stride_h + c_offs[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        tile += num_programs


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "H",
        "C",
        "x_stride_t",
        "x_stride_h",
        "out_stride_t",
        "out_stride_h",
        "num_programs",
    ]
)
def _magi2_modality_rmsnorm_small_2d_npu_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    n_rows,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    num_programs,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Persistent-grid Ascend NPU kernel for 2D small widths (``H == 1, C <= 256``)."""
    pid = tl.program_id(0).to(tl.int64)
    n_rows64 = n_rows.to(tl.int64)
    n_tiles = tl.cdiv(n_rows64, BLOCK_R)
    C64 = C.to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    if NUM_MODALITY == 1:
        w_vec = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    elif IDS_SCALAR:
        mod0 = tl.load(ids_ptr).to(tl.int64)
        w_vec = tl.load(w_ptr + mod0 * C64 + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )

    tile = pid
    while tile < n_tiles:
        rows = tile * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = rows < n_rows64
        mask = r_mask[:, None] & c_mask[None, :]
        x = tl.load(
            x_ptr + rows[:, None] * x_stride_t + c_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=1)
        rstd = tl.rsqrt(sum_sq / C.to(tl.float32) + eps)
        y = (x * rstd[:, None]) * w_vec[None, :]
        tl.store(
            out_ptr + rows[:, None] * out_stride_t + c_offs[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        tile += num_programs


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "H",
        "C",
        "x_stride_t",
        "x_stride_h",
        "out_stride_t",
        "out_stride_h",
        "num_programs",
    ]
)
def _magi2_modality_rmsnorm_2pass_npu_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    n_rows,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    num_programs,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Persistent-grid Ascend NPU kernel (1-pass if ``C <= BLOCK_C``, else 2-pass)."""
    pid = tl.program_id(0).to(tl.int64)
    n_rows64 = n_rows.to(tl.int64)
    C64 = C.to(tl.int64)
    c_step = tl.arange(0, BLOCK_C)
    row = pid
    while row < n_rows64:
        t = row // H
        h = row % H
        x_row = x_ptr + t * x_stride_t + h * x_stride_h
        out_row = out_ptr + t * out_stride_t + h * out_stride_h
        if NUM_MODALITY == 1:
            w_base = w_ptr
        elif IDS_SCALAR:
            w_base = w_ptr + tl.load(ids_ptr).to(tl.int64) * C64
        else:
            w_base = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C64

        if C <= BLOCK_C:
            c_mask = c_step < C
            x = tl.load(x_row + c_step, mask=c_mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / C.to(tl.float32) + eps)
            w = tl.load(w_base + c_step, mask=c_mask, other=0.0).to(tl.float32)
            tl.store(
                out_row + c_step,
                ((x * rstd) * w).to(out_ptr.dtype.element_ty),
                mask=c_mask,
            )
        else:
            sum_sq = 0.0
            c_cur = 0
            while c_cur < C:
                c_offs = c_cur + c_step
                c_mask = c_offs < C
                x = tl.load(x_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                sum_sq += tl.sum(x * x, axis=0)
                c_cur += BLOCK_C

            rstd = tl.rsqrt(sum_sq / C.to(tl.float32) + eps)

            c_cur = 0
            while c_cur < C:
                c_offs = c_cur + c_step
                c_mask = c_offs < C
                x = tl.load(x_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                w = tl.load(w_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                tl.store(
                    out_row + c_offs,
                    ((x * rstd) * w).to(out_ptr.dtype.element_ty),
                    mask=c_mask,
                )
                c_cur += BLOCK_C
        row += num_programs


@contextmanager
def magi2_prenorm_bypass(
    x_norm: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
):
    """One-shot handoff allowing fused mHC+pre_norm output to skip redundant RMSNorm."""
    prev = getattr(_PRENORM_BYPASS, "entry", None)
    _PRENORM_BYPASS.entry = (x_norm, weight, float(eps))
    try:
        yield
    finally:
        _PRENORM_BYPASS.entry = prev


def _consume_prenorm_bypass(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    entry = getattr(_PRENORM_BYPASS, "entry", None)
    if (
        entry is not None
        and x is entry[0]
        and weight is entry[1]
        and float(eps) == entry[2]
        and (out_dtype is None or out_dtype == x.dtype)
    ):
        _PRENORM_BYPASS.entry = None
        return x
    return None


@triton.jit
def _magi2_base_rms_kernel(
    X,
    W,
    Ids,
    Out,
    eps,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
):
    # Reproduce CUDA torch.mean's FP32 reduction tree for contiguous rows.
    # A lane accumulates four independent columns, folds them left to right,
    # then reduces within its warp and finally across warps.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, STRIDE)
    offsets = row * WIDTH + cols
    acc = tl.zeros((STRIDE,), tl.float32)
    for k in tl.static_range(WIDTH // STRIDE):
        x = tl.load(X + offsets + k * STRIDE).to(tl.float32)
        acc += x * x
    ac, bd = tl.split(tl.reshape(acc, (STRIDE // 128, 32, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    partial = tl.sum(((a + b) + c) + d, axis=1)
    inv = tl.rsqrt(tl.sum(partial, axis=0) * (1.0 / WIDTH) + eps)
    if Ids is not None:
        W += tl.load(Ids + row).to(tl.int64) * WIDTH
    for k in tl.static_range(WIDTH // STRIDE):
        y = tl.load(X + offsets + k * STRIDE).to(tl.float32) * inv
        if W is not None:
            y *= tl.load(W + cols + k * STRIDE).to(tl.float32)
        tl.store(Out + offsets + k * STRIDE, y)


def magi2_base_rmsnorm(x, weight=None, ids=None, eps=1e-6):
    """MAGI-2 BF16 pre-norm or unweighted four-stream FP32 projection input."""
    bypass = _consume_prenorm_bypass(x, weight, eps)
    if bypass is not None:
        return bypass
    rows, width = x.shape
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and rows >= 16
    assert width in (6144, 24576)
    if ids is not None:
        assert ids.numel() == rows and ids.is_contiguous()
        assert weight is not None and weight.numel() == 3 * width
    elif weight is not None:
        assert weight.numel() == width
    if _IS_HIP and width == 6144 and weight is not None:
        return magi2_modality_rmsnorm(
            x, weight, ids, num_modality=3 if ids is not None else 1, eps=eps
        )
    stride = 128 if width == 6144 else 2048
    out = torch.empty_like(x, dtype=x.dtype if weight is not None else torch.float32)
    _magi2_base_rms_kernel[(rows,)](
        x,
        weight.contiguous() if weight is not None else None,
        ids,
        out,
        eps,
        width,
        stride,
        num_warps=stride // 128,
        enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["T", "H", "C"])
def _magi2_modality_rmsnorm_1pass_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass per-modality RMSNorm for ``C <= 8192``."""
    row = tl.program_id(0).to(tl.int64)
    t = row // H
    h = row % H
    C64 = C.to(tl.int64)

    x_row = x_ptr + t * x_stride_t + h * x_stride_h
    out_row = out_ptr + t * out_stride_t + h * out_stride_h
    if NUM_MODALITY == 1:
        w_row = w_ptr
    elif IDS_SCALAR:
        w_row = w_ptr + tl.load(ids_ptr).to(tl.int64) * C64
    else:
        w_row = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C64

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    x = tl.load(x_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / C.to(tl.float32) + eps)
    w = tl.load(w_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    tl.store(
        out_row + c_offs, ((x * rstd) * w).to(out_ptr.dtype.element_ty), mask=c_mask
    )


@triton.jit(do_not_specialize=["T", "H"])
def _magi2_modality_rmsnorm_1pass_3x_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    H,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    C: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-padding 1-pass kernel for ``C == 3 * BLOCK_C`` (e.g. ``C=6144 = 3*2048``)."""
    row = tl.program_id(0).to(tl.int64)
    t = row // H
    h = row % H

    x_row = x_ptr + t * x_stride_t + h * x_stride_h
    out_row = out_ptr + t * out_stride_t + h * out_stride_h
    if NUM_MODALITY == 1:
        w_row = w_ptr
    elif IDS_SCALAR:
        w_row = w_ptr + tl.load(ids_ptr).to(tl.int64) * C
    else:
        w_row = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C

    c0 = tl.arange(0, BLOCK_C)
    c1 = BLOCK_C + c0
    c2 = 2 * BLOCK_C + c0

    x0 = tl.load(x_row + c0).to(tl.float32)
    x1 = tl.load(x_row + c1).to(tl.float32)
    x2 = tl.load(x_row + c2).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
    rstd = tl.rsqrt(sum_sq * (1.0 / C) + eps)

    w0 = tl.load(w_row + c0).to(tl.float32)
    w1 = tl.load(w_row + c1).to(tl.float32)
    w2 = tl.load(w_row + c2).to(tl.float32)
    tl.store(out_row + c0, ((x0 * rstd) * w0).to(out_ptr.dtype.element_ty))
    tl.store(out_row + c1, ((x1 * rstd) * w1).to(out_ptr.dtype.element_ty))
    tl.store(out_row + c2, ((x2 * rstd) * w2).to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["n_rows", "H", "C"])
def _magi2_modality_rmsnorm_small_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    n_rows,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Multi-row single-pass per-modality RMSNorm for short rows (e.g. head_dim=128)."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = rows < n_rows
    rows_i64 = rows.to(tl.int64)
    t = rows_i64 // H
    h = rows_i64 % H

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    mask = r_mask[:, None] & c_mask[None, :]

    x = tl.load(
        x_ptr + t[:, None] * x_stride_t + h[:, None] * x_stride_h + c_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=1) / C.to(tl.float32)
    rstd = tl.rsqrt(mean_sq + eps)

    if NUM_MODALITY == 1:
        w = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
    elif IDS_SCALAR:
        mod = tl.load(ids_ptr).to(tl.int64)
        w = tl.load(w_ptr + mod * C.to(tl.int64) + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )[None, :]
    else:
        mod = tl.load(ids_ptr + t, mask=r_mask, other=0).to(tl.int64)
        w = tl.load(
            w_ptr + mod[:, None] * C.to(tl.int64) + c_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

    y = (x * rstd[:, None]) * w
    tl.store(
        out_ptr
        + t[:, None] * out_stride_t
        + h[:, None] * out_stride_h
        + c_offs[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["T", "H", "C"])
def _magi2_modality_rmsnorm_2pass_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    H,
    C,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    eps,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Two-pass tiled per-modality RMSNorm for wide rows (``C > 8192``)."""
    row = tl.program_id(0).to(tl.int64)
    t = row // H
    h = row % H
    C64 = C.to(tl.int64)
    x_row = x_ptr + t * x_stride_t + h * x_stride_h
    out_row = out_ptr + t * out_stride_t + h * out_stride_h
    if NUM_MODALITY == 1:
        w_base = w_ptr
    elif IDS_SCALAR:
        w_base = w_ptr + tl.load(ids_ptr).to(tl.int64) * C64
    else:
        w_base = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C64

    c_step = tl.arange(0, BLOCK_C)
    sum_sq = 0.0
    c_cur = 0
    while c_cur < C:
        c_offs = c_cur + c_step
        c_mask = c_offs < C
        x = tl.load(x_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
        c_cur += BLOCK_C

    rstd = tl.rsqrt(sum_sq / C.to(tl.float32) + eps)

    c_cur = 0
    while c_cur < C:
        c_offs = c_cur + c_step
        c_mask = c_offs < C
        x = tl.load(x_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        w = tl.load(w_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(
            out_row + c_offs,
            ((x * rstd) * w).to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )
        c_cur += BLOCK_C


def magi2_modality_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    num_modality: int = 1,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused ``Magi2ModalityRMSNorm`` for 2D ``[T, C]`` or 3D ``[T, H, D]`` inputs."""
    dtype = out_dtype or x.dtype
    bypass = _consume_prenorm_bypass(x, weight, eps, out_dtype=dtype)
    if bypass is not None:
        return bypass
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D input, got shape {tuple(x.shape)}")
    if x.stride(-1) != 1:
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    width = x.shape[-1]
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    if x.numel() == 0:
        return out

    tokens = x.shape[0]
    heads = 1 if x.ndim == 2 else x.shape[1]
    x_stride_t = x.stride(0)
    x_stride_h = 0 if x.ndim == 2 else x.stride(1)
    out_stride_t = out.stride(0)
    out_stride_h = 0 if x.ndim == 2 else out.stride(1)

    eff_mod = num_modality
    eff_weight = weight
    eff_ids = modality_ids
    ids_scalar = False
    if eff_mod > 1:
        if eff_ids is None:
            raise ValueError("modality_ids is required when num_modality > 1")
        if eff_ids.numel() == 1:
            ids_scalar = True
            if not eff_ids.is_contiguous():
                eff_ids = eff_ids.contiguous()
        else:
            if eff_ids.numel() != tokens:
                raise ValueError(
                    f"Expected modality_ids with 1 or {tokens} elements, "
                    f"got {eff_ids.numel()}"
                )
            if not eff_ids.is_contiguous():
                eff_ids = eff_ids.contiguous()

    n_rows = tokens * heads
    if x.device.type == "npu":
        x = _ensure_npu_nd(x, allow_strided_nd=True)
        x_stride_t = x.stride(0)
        x_stride_h = 0 if x.ndim == 2 else x.stride(1)
        eff_weight = _ensure_npu_nd(eff_weight)
        if eff_mod > 1 and eff_ids is not None:
            eff_ids = _ensure_npu_nd(eff_ids)
        dev_idx = (
            x.device.index if x.device.index is not None else torch.npu.current_device()
        )
        num_vec = _npu_num_vectorcore(dev_idx)
        with torch.npu.device(dev_idx):
            if width <= 256 and heads > 1:
                block_c = max(16, triton.next_power_of_2(width))
                block_h = max(
                    1, min(16, 2048 // block_c, triton.next_power_of_2(heads))
                )
                total_tiles = tokens * triton.cdiv(heads, block_h)
                num_programs = min(num_vec * 8, total_tiles, 65535)
                _magi2_modality_rmsnorm_small_npu_kernel[(num_programs,)](
                    x,
                    eff_weight,
                    eff_ids if eff_mod > 1 else x,
                    out,
                    tokens,
                    heads,
                    width,
                    x_stride_t,
                    x_stride_h,
                    out_stride_t,
                    out_stride_h,
                    float(eps),
                    num_programs,
                    NUM_MODALITY=eff_mod,
                    IDS_SCALAR=ids_scalar,
                    BLOCK_H=block_h,
                    BLOCK_C=block_c,
                )
            elif width <= 256 and (eff_mod == 1 or ids_scalar):
                block_c = max(16, triton.next_power_of_2(width))
                block_r = max(1, min(32, 4096 // block_c))
                num_programs = min(num_vec * 8, triton.cdiv(n_rows, block_r), 65535)
                _magi2_modality_rmsnorm_small_2d_npu_kernel[(num_programs,)](
                    x,
                    eff_weight,
                    eff_ids if eff_mod > 1 else x,
                    out,
                    n_rows,
                    heads,
                    width,
                    x_stride_t,
                    x_stride_h,
                    out_stride_t,
                    out_stride_h,
                    float(eps),
                    num_programs,
                    NUM_MODALITY=eff_mod,
                    IDS_SCALAR=ids_scalar,
                    BLOCK_R=block_r,
                    BLOCK_C=block_c,
                )
            else:
                block_c = (
                    max(16, triton.next_power_of_2(width)) if width <= 2048 else 2048
                )
                num_programs = min(num_vec * 8, n_rows, 65535)
                _magi2_modality_rmsnorm_2pass_npu_kernel[(num_programs,)](
                    x,
                    eff_weight,
                    eff_ids if eff_mod > 1 else x,
                    out,
                    n_rows,
                    heads,
                    width,
                    x_stride_t,
                    x_stride_h,
                    out_stride_t,
                    out_stride_h,
                    float(eps),
                    num_programs,
                    NUM_MODALITY=eff_mod,
                    IDS_SCALAR=ids_scalar,
                    BLOCK_C=block_c,
                )
        return out

    if width <= 256:
        block_c = triton.next_power_of_2(width)
        block_r = max(1, min(16, 1024 // block_c))
        _magi2_modality_rmsnorm_small_kernel[(triton.cdiv(n_rows, block_r),)](
            x,
            eff_weight,
            eff_ids if eff_mod > 1 else x,
            out,
            n_rows,
            heads,
            width,
            x_stride_t,
            x_stride_h,
            out_stride_t,
            out_stride_h,
            float(eps),
            NUM_MODALITY=eff_mod,
            IDS_SCALAR=ids_scalar,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=4,
        )
    elif width in (3072, 6144):
        block_c = width // 3
        _magi2_modality_rmsnorm_1pass_3x_kernel[(n_rows,)](
            x,
            eff_weight,
            eff_ids if eff_mod > 1 else x,
            out,
            tokens,
            heads,
            x_stride_t,
            x_stride_h,
            out_stride_t,
            out_stride_h,
            float(eps),
            C=width,
            NUM_MODALITY=eff_mod,
            IDS_SCALAR=ids_scalar,
            BLOCK_C=block_c,
            num_warps=4,
        )
    elif width <= 8192:
        block_c = triton.next_power_of_2(width)
        _magi2_modality_rmsnorm_1pass_kernel[(n_rows,)](
            x,
            eff_weight,
            eff_ids if eff_mod > 1 else x,
            out,
            tokens,
            heads,
            width,
            x_stride_t,
            x_stride_h,
            out_stride_t,
            out_stride_h,
            float(eps),
            NUM_MODALITY=eff_mod,
            IDS_SCALAR=ids_scalar,
            BLOCK_C=block_c,
            num_warps=8 if block_c >= 4096 else 4,
        )
    else:
        _magi2_modality_rmsnorm_2pass_kernel[(n_rows,)](
            x,
            eff_weight,
            eff_ids if eff_mod > 1 else x,
            out,
            tokens,
            heads,
            width,
            x_stride_t,
            x_stride_h,
            out_stride_t,
            out_stride_h,
            float(eps),
            NUM_MODALITY=eff_mod,
            IDS_SCALAR=ids_scalar,
            BLOCK_C=2048,
            num_warps=4,
        )
    return out


__all__ = ["magi2_modality_rmsnorm", "magi2_base_rmsnorm", "magi2_prenorm_bypass"]
