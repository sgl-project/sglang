from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_quantize import fp8_quantize
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DEFAULT_SUPPORTED_HEAD_DIMS = frozenset((32, 64, 128, 256))
_DEFAULT_SUPPORTED_PAGE_SIZES = frozenset((16, 32, 64, 128))
_FP8_E4M3_MAX = 448.0
_MIN_DYNAMIC_Q_SCALE = 1e-12
INVALID_PRIMS_SCALE = object()

_warned_probe_failure = False


def probe_sm120_fp8_prims_capabilities(
    device: torch.device | str | None,
) -> tuple[bool, frozenset[int], frozenset[int]]:
    """Query whether FlashInfer cute-dsl-prims SM120 FP8 FMHA is runnable.

    Checks ``SGLANG_FLASHINFER_SM120_FP8_PRIMS``, exact SM120 (12.0) compute
    capability, ``nvidia-cutlass-dsl`` + ``cutlass.experimental``, and the
    installed FlashInfer SM120 FMHA head-dim / page-size support sets.
    """
    global _warned_probe_failure

    if not envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.get():
        return False, frozenset(), frozenset()

    if not torch.cuda.is_available():
        return False, frozenset(), frozenset()

    torch_device = torch.device(device) if device is not None else torch.device("cuda")
    if torch_device.type != "cuda":
        return False, frozenset(), frozenset()

    if torch.cuda.get_device_capability(torch_device) != (12, 0):
        return False, frozenset(), frozenset()

    try:
        import cutlass.experimental  # noqa: F401
        from flashinfer.attention.cute_dsl import sm120_fmha
        from flashinfer.cute_dsl.attention.fmha.sm120 import (
            SM120FusedMultiHeadAttentionFP8ForwardTMA,
        )

        sm120_fmha._check_cutlass_dsl_version()
        if not hasattr(sm120_fmha, "SM120PrimsBatchPrefillBackend"):
            return False, frozenset(), frozenset()
        head_dims = frozenset(
            int(d)
            for d in getattr(
                SM120FusedMultiHeadAttentionFP8ForwardTMA,
                "SUPPORTED_HEAD_TILES",
                _DEFAULT_SUPPORTED_HEAD_DIMS,
            )
        )
        page_sizes = frozenset(
            int(p)
            for p in getattr(
                SM120FusedMultiHeadAttentionFP8ForwardTMA,
                "SUPPORTED_PAGE_SIZES",
                _DEFAULT_SUPPORTED_PAGE_SIZES,
            )
        )
        return True, head_dims, page_sizes
    except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
        if not _warned_probe_failure:
            _warned_probe_failure = True
            logger.warning(
                "FlashInfer SM120 cute-dsl-prims FP8 prefill unavailable; "
                "falling back to FA2 (%s: %s).",
                type(exc).__name__,
                exc,
            )
        return False, frozenset(), frozenset()


def resolve_prims_scalar_scale(
    scale_float: object,
    raw_scale: object,
    *,
    allow_none: bool = False,
) -> Optional[float] | object:
    """Return a positive finite host float scale, ``None`` if unset+allowed, or
    ``INVALID_PRIMS_SCALE`` when the scale is a device tensor or invalid.
    """
    if isinstance(scale_float, torch.Tensor):
        return INVALID_PRIMS_SCALE
    if scale_float is None:
        if isinstance(raw_scale, torch.Tensor):
            return INVALID_PRIMS_SCALE
        if raw_scale is None:
            return None if allow_none else 1.0
        candidate = raw_scale
    else:
        candidate = scale_float

    if isinstance(candidate, bool):
        return INVALID_PRIMS_SCALE
    try:
        value = float(candidate)
    except (TypeError, ValueError):
        return INVALID_PRIMS_SCALE
    if not math.isfinite(value) or value <= 0.0:
        return INVALID_PRIMS_SCALE
    return value


def _is_packable_for_fp8_quantize(x: torch.Tensor) -> bool:
    if x.stride(-1) != 1:
        return False
    dim = x.shape[-1]
    if dim <= 0 or (dim & (dim - 1)) != 0:
        return False
    for d in range(x.ndim - 2):
        if x.stride(d) != x.shape[d + 1] * x.stride(d + 1):
            return False
    return True


def quantize_fp8_e4m3_for_prims(
    x: torch.Tensor,
    scale: Optional[float] = None,
) -> tuple[torch.Tensor, float]:
    """Out-of-place FP8 E4M3 quantization for FlashInfer cute-dsl-prims.

    Never mutates ``x``. When ``scale is None``, computes a per-tensor dynamic
    scale from ``abs(x).max() / 448.0``. Returns ``(x_fp8, resolved_scale)``.
    """
    if x.dtype == torch.float8_e4m3fn:
        x_contig = x if x.is_contiguous() else x.contiguous()
        return x_contig, 1.0 if scale is None else float(scale)

    if x.numel() == 0:
        empty_fp8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
        return empty_fp8, 1.0 if scale is None else float(scale)

    if scale is None:
        amax = float(x.abs().max().item())
        resolved_scale = max(amax / _FP8_E4M3_MAX, _MIN_DYNAMIC_Q_SCALE)
    else:
        resolved_scale = float(scale)

    scale_inv = 1.0 / resolved_scale
    if x.is_cuda and _is_packable_for_fp8_quantize(x):
        return fp8_quantize(x, scale_inv=scale_inv), resolved_scale

    x_contig = x if x.is_contiguous() else x.contiguous()
    if x.is_cuda and _is_packable_for_fp8_quantize(x_contig):
        return fp8_quantize(x_contig, scale_inv=scale_inv), resolved_scale

    scaled = x_contig * scale_inv if scale_inv != 1.0 else x_contig
    return (
        scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn),
        resolved_scale,
    )


def is_hnd_paged_kv_pool(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_kv_heads: int,
    page_size: int,
    head_dim: int,
) -> bool:
    """Return whether ``(k_cache, v_cache)`` match FlashInfer SM120 HND layout."""
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        return False
    if (
        k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or not k_cache.is_cuda
        or v_cache.device != k_cache.device
    ):
        return False
    if tuple(k_cache.shape[1:]) != (num_kv_heads, page_size, head_dim):
        return False
    expected_inner = (page_size * head_dim, head_dim, 1)
    min_page_stride = num_kv_heads * page_size * head_dim
    return (
        tuple(k_cache.stride()[1:]) == expected_inner
        and tuple(v_cache.stride()[1:]) == expected_inner
        and k_cache.stride(0) >= min_page_stride
        and v_cache.stride(0) >= min_page_stride
    )


@triton.jit
def _gather_nhd_kv_to_hnd_kernel(
    k_ptr,
    v_ptr,
    kv_indices_ptr,
    page_tok_start_ptr,
    page_valid_len_ptr,
    k_out_ptr,
    v_out_ptr,
    k_stride_row: tl.int64,
    k_stride_head: tl.int64,
    v_stride_row: tl.int64,
    v_stride_head: tl.int64,
    out_stride_page: tl.int64,
    out_stride_head: tl.int64,
    out_stride_tok: tl.int64,
    PAGE_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    SUB_BLOCKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_blk = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_page = pid_blk // SUB_BLOCKS
    sub_id = pid_blk % SUB_BLOCKS

    tok_start = tl.load(page_tok_start_ptr + pid_page)
    valid_len = tl.load(page_valid_len_ptr + pid_page)

    off = sub_id * BLOCK_P + tl.arange(0, BLOCK_P)
    d = tl.arange(0, HEAD_DIM)
    in_bounds = off < valid_len

    slots = tl.load(kv_indices_ptr + tok_start + off, mask=in_bounds, other=0).to(
        tl.int64
    )
    out_off = (
        pid_page.to(tl.int64) * out_stride_page
        + pid_h.to(tl.int64) * out_stride_head
        + off[:, None].to(tl.int64) * out_stride_tok
        + d[None, :]
    )

    k_in_off = (
        slots[:, None] * k_stride_row + pid_h.to(tl.int64) * k_stride_head + d[None, :]
    )
    k_vals = tl.load(k_ptr + k_in_off, mask=in_bounds[:, None], other=0)
    tl.store(k_out_ptr + out_off, k_vals)

    v_in_off = (
        slots[:, None] * v_stride_row + pid_h.to(tl.int64) * v_stride_head + d[None, :]
    )
    v_vals = tl.load(v_ptr + v_in_off, mask=in_bounds[:, None], other=0)
    tl.store(v_out_ptr + out_off, v_vals)


def gather_nhd_kv_to_hnd_pages(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    page_tok_start: torch.Tensor,
    page_valid_len: torch.Tensor,
    total_pages: int,
    page_size: int,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> bool:
    """Gather token-level NHD FP8 KV slots into contiguous HND page buffers.

    Returns ``False`` when cache layout is incompatible so the caller can fall
    back to FA2.
    """
    if total_pages <= 0:
        return True
    if (
        k_cache.ndim != 3
        or v_cache.shape != k_cache.shape
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or k_cache.stride(-1) != 1
        or v_cache.stride(-1) != 1
    ):
        return False

    _, num_kv_heads, head_dim = k_cache.shape
    if (
        head_dim not in _DEFAULT_SUPPORTED_HEAD_DIMS
        or page_size not in _DEFAULT_SUPPORTED_PAGE_SIZES
    ):
        return False

    k_view = k_out[:total_pages]
    v_view = v_out[:total_pages]
    assert k_view.shape == (total_pages, num_kv_heads, page_size, head_dim)
    assert v_view.shape == k_view.shape

    block_p = min(page_size, 32)
    sub_blocks = page_size // block_p
    grid = (total_pages * sub_blocks, num_kv_heads)
    _gather_nhd_kv_to_hnd_kernel[grid](
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        kv_indices,
        page_tok_start,
        page_valid_len,
        k_view.view(torch.uint8),
        v_view.view(torch.uint8),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        k_view.stride(0),
        k_view.stride(1),
        k_view.stride(2),
        PAGE_SIZE=page_size,
        BLOCK_P=block_p,
        SUB_BLOCKS=sub_blocks,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return True
