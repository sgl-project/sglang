from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)
_SUPPORTED_OUT_DTYPES = (torch.bfloat16, torch.float16)
_GROUP_SIZE = 16


@cache_once
def _jit_nvfp4_embedding_module(
    id_dtype: torch.dtype, out_dtype: torch.dtype
) -> Module:
    if id_dtype not in _SUPPORTED_ID_DTYPES:
        raise RuntimeError(f"Unsupported ids dtype {id_dtype}. Supported: int32, int64")
    if out_dtype not in _SUPPORTED_OUT_DTYPES:
        raise RuntimeError(
            f"Unsupported out dtype {out_dtype}. Supported: bfloat16, float16"
        )
    args = make_cpp_args(id_dtype, out_dtype, is_arch_support_pdl())
    return load_jit(
        "nvfp4_embedding",
        *args,
        cuda_files=["embeddings/nvfp4_embedding.cuh"],
        cuda_wrappers=[("nvfp4_embedding", f"nvfp4_embedding<{args}>")],
    )


def _coalesce_byte_layout(
    t: torch.Tensor,
) -> tuple[int, int, tuple[tuple[int, int], ...], int]:
    base = t.data_ptr()
    elem = t.element_size()
    pairs: list[tuple[int, int]] = []
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1 or stride == 0:
            continue
        sb = stride * elem
        if sb < 0:
            base += sb * (size - 1)
            sb = -sb
        pairs.append((size, sb))
    pairs.sort(key=lambda item: item[1])
    block = elem
    outer: list[tuple[int, int]] = []
    for size, sb in pairs:
        if not outer and sb == block:
            block *= size
        elif outer and sb == outer[-1][0] * outer[-1][1]:
            prev_size, prev_sb = outer[-1]
            outer[-1] = (prev_size * size, prev_sb)
        else:
            outer.append((size, sb))
    outer.reverse()
    dims = tuple(outer)
    span = block + sum((size - 1) * sb for size, sb in dims)
    return base, block, dims, span


def _contiguous_overlaps_1d_strided(
    lo_c: int, hi_c: int, base_s: int, block_s: int, count_s: int, stride_s: int
) -> bool:
    if stride_s <= block_s:
        return True
    j = max(0, (lo_c - base_s - block_s) // stride_s + 1)
    return j < count_s and base_s + j * stride_s < hi_c


def _min_x_in_mod_range(step: int, mod: int, lo: int, hi: int) -> int | None:
    """Smallest integer x >= 0 such that lo <= (step * x) % mod <= hi."""
    step %= mod
    if lo == 0:
        return 0
    if step == 0:
        return None
    k = (lo + step - 1) // step
    if k * step <= hi:
        return k
    y = _min_x_in_mod_range(mod, step, (-hi) % step, (-lo) % step)
    if y is None:
        return None
    return (mod * y + lo + step - 1) // step


def _strided_1d_overlaps_1d(
    base_a: int,
    block_a: int,
    count_a: int,
    stride_a: int,
    base_b: int,
    block_b: int,
    count_b: int,
    stride_b: int,
) -> bool:
    a_end = base_a + (count_a - 1) * stride_a + block_a
    b_end = base_b + (count_b - 1) * stride_b + block_b
    if a_end <= base_b or b_end <= base_a:
        return False
    if stride_a <= block_a and stride_b <= block_b:
        return True
    if stride_a <= block_a:
        return _contiguous_overlaps_1d_strided(
            base_a, a_end, base_b, block_b, count_b, stride_b
        )
    if stride_b <= block_b:
        return _contiguous_overlaps_1d_strided(
            base_b, b_end, base_a, block_a, count_a, stride_a
        )
    j_lo = max(0, (base_a - base_b - block_b) // stride_b + 1)
    j_hi = min(count_b, (a_end - base_b + stride_b - 1) // stride_b)
    if j_lo >= j_hi:
        return False
    pos_lo = base_b + j_lo * stride_b
    if _contiguous_overlaps_1d_strided(
        pos_lo, pos_lo + block_b, base_a, block_a, count_a, stride_a
    ):
        return True
    if j_hi - 1 > j_lo:
        pos_hi = base_b + (j_hi - 1) * stride_b
        if _contiguous_overlaps_1d_strided(
            pos_hi, pos_hi + block_b, base_a, block_a, count_a, stride_a
        ):
            return True
    n_interior = (j_hi - 1) - (j_lo + 1)
    if n_interior <= 0:
        return False
    width = block_a + block_b - 1
    if width >= stride_a:
        return True
    u = (base_b + (j_lo + 1) * stride_b - base_a + block_b - 1) % stride_a
    if u < width:
        return True
    lo = stride_a - u
    hi = lo + width - 1
    x = _min_x_in_mod_range(stride_b, stride_a, lo, hi)
    return x is not None and x < n_interior


def _layouts_overlap(
    base_a: int,
    block_a: int,
    dims_a: tuple[tuple[int, int], ...],
    span_a: int,
    base_b: int,
    block_b: int,
    dims_b: tuple[tuple[int, int], ...],
    span_b: int,
) -> bool:
    if base_a + span_a <= base_b or base_b + span_b <= base_a:
        return False
    if not dims_a and not dims_b:
        return True
    if not dims_a and len(dims_b) == 1:
        return _contiguous_overlaps_1d_strided(
            base_a, base_a + block_a, base_b, block_b, dims_b[0][0], dims_b[0][1]
        )
    if not dims_b and len(dims_a) == 1:
        return _contiguous_overlaps_1d_strided(
            base_b, base_b + block_b, base_a, block_a, dims_a[0][0], dims_a[0][1]
        )
    if len(dims_a) == 1 and len(dims_b) == 1:
        return _strided_1d_overlaps_1d(
            base_a,
            block_a,
            dims_a[0][0],
            dims_a[0][1],
            base_b,
            block_b,
            dims_b[0][0],
            dims_b[0][1],
        )
    g = math.gcd(*(s for _, s in dims_a), *(s for _, s in dims_b))
    if g > 0:
        r = (base_b - base_a) % g
        if r >= block_a and g - r >= block_b:
            return False
    expand_a = bool(dims_a) and (not dims_b or dims_a[0][1] >= dims_b[0][1])
    if expand_a:
        n, s = dims_a[0]
        inner_span = span_a - (n - 1) * s
        i_lo = max(0, (base_b - base_a - inner_span) // s + 1)
        i_hi = min(n, (base_b + span_b - base_a + s - 1) // s)
        rest_a = dims_a[1:]
        for i in range(i_lo, i_hi):
            if _layouts_overlap(
                base_a + i * s,
                block_a,
                rest_a,
                inner_span,
                base_b,
                block_b,
                dims_b,
                span_b,
            ):
                return True
        return False
    n, s = dims_b[0]
    inner_span = span_b - (n - 1) * s
    i_lo = max(0, (base_a - base_b - inner_span) // s + 1)
    i_hi = min(n, (base_a + span_a - base_b + s - 1) // s)
    rest_b = dims_b[1:]
    for i in range(i_lo, i_hi):
        if _layouts_overlap(
            base_a,
            block_a,
            dims_a,
            span_a,
            base_b + i * s,
            block_b,
            rest_b,
            inner_span,
        ):
            return True
    return False


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    base_a, block_a, dims_a, span_a = _coalesce_byte_layout(a)
    base_b, block_b, dims_b, span_b = _coalesce_byte_layout(b)
    return _layouts_overlap(
        base_a, block_a, dims_a, span_a, base_b, block_b, dims_b, span_b
    )


def can_use_nvfp4_embedding_weights(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = _GROUP_SIZE,
) -> bool:
    return (
        torch.version.hip is None
        and group_size == _GROUP_SIZE
        and out_dtype in _SUPPORTED_OUT_DTYPES
        and weight.is_cuda
        and weight_scale.is_cuda
        and weight_scale_2.is_cuda
        and weight.device == weight_scale.device == weight_scale_2.device
        and weight.dtype == torch.uint8
        and weight_scale.dtype == torch.float8_e4m3fn
        and weight_scale_2.dtype == torch.float32
        and weight.ndim == 2
        and weight_scale.ndim == 2
        and weight.shape[0] == weight_scale.shape[0]
        and weight.shape[1] > 0
        and weight.shape[1] % 8 == 0
        and weight_scale.shape[1] == weight.shape[1] // 8
        and weight_scale_2.numel() == 1
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
        and weight_scale_2.is_contiguous()
        and weight.data_ptr() % 8 == 0
    )


def can_use_nvfp4_embedding(
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = _GROUP_SIZE,
) -> bool:
    return (
        not torch.compiler.is_dynamo_compiling()
        and ids.is_cuda
        and ids.dtype in _SUPPORTED_ID_DTYPES
        and ids.device == weight.device
        and can_use_nvfp4_embedding_weights(
            weight, weight_scale, weight_scale_2, out_dtype, group_size=group_size
        )
    )


def nvfp4_embedding(
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather and dequantize NVFP4 (E2M1, group_size=16) embedding rows on CUDA.

    Supported dtypes: ``ids`` in ``{int32, int64}``, output in
    ``{bfloat16, float16}``, ``weight`` ``uint8`` ``[vocab, hidden // 2]``
    (8B-aligned, ``hidden % 16 == 0``), ``weight_scale`` ``float8_e4m3fn``
    ``[vocab, hidden // 16]``, ``weight_scale_2`` ``float32`` ``[1]``.
    """
    index_shape = ids.shape
    flat_ids = ids.reshape(-1)
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()

    hidden_size = weight.shape[1] * 2
    if out is None:
        dtype = torch.bfloat16 if out_dtype is None else out_dtype
        out = torch.empty(
            (*index_shape, hidden_size), dtype=dtype, device=weight.device
        )
        out_2d = out.view(flat_ids.numel(), hidden_size)
    else:
        expected_shape = (*index_shape, hidden_size)
        if out.shape != expected_shape:
            raise ValueError(
                f"nvfp4_embedding: out must have shape {expected_shape}, got {tuple(out.shape)}"
            )
        if out_dtype is not None and out_dtype != out.dtype:
            raise ValueError(
                f"nvfp4_embedding: out_dtype {out_dtype} does not match out.dtype {out.dtype}"
            )
        for name, operand in (
            ("ids", ids),
            ("weight", weight),
            ("weight_scale", weight_scale),
            ("weight_scale_2", weight_scale_2),
        ):
            if _tensors_overlap(out, operand):
                raise ValueError(
                    f"nvfp4_embedding: out must not overlap read operand {name}"
                )
        out_2d = out if out.ndim == 2 else out.view(flat_ids.numel(), hidden_size)

    scale_2 = weight_scale_2 if weight_scale_2.ndim == 1 else weight_scale_2.reshape(1)
    module = _jit_nvfp4_embedding_module(flat_ids.dtype, out_2d.dtype)
    module.nvfp4_embedding(flat_ids, weight, weight_scale, scale_2, out_2d)
    return out
