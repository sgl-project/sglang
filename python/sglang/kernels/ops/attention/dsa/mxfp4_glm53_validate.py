"""Host-side input checks for the GLM-5.3 MXFP4 attention entry points.

The checks run before the HIP kernels in ``mxfp4_glm53_hip`` and reject any layout,
dtype, shape or device the kernels do not serve, so an unsupported call fails closed
instead of reading the cache with the wrong geometry.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch

GLM53_SUPPORTED_HEADS = (16, 32)
GLM53_TOPK = 2048
GLM53_NOPE_WIDTH = 512
GLM53_ROPE_WIDTH = 64
# One ``mxfp4_ds_mla`` cache row: [0, 256) packed E2M1, [256, 272) E8M0 block32 scales,
# [272, 400) BF16 RoPE.
MXFP4_DS_MLA_ROW_BYTES = 400
_PAYLOAD_END = GLM53_NOPE_WIDTH // 2
_SCALES_END = _PAYLOAD_END + GLM53_NOPE_WIDTH // 32


@lru_cache(maxsize=None)
def _gcn_arch_name(device_index: int) -> str:
    return (
        torch.cuda.get_device_properties(device_index)
        .gcnArchName.split(":", 1)[0]
        .lower()
    )


def require_gfx950_rocm(device: torch.device, *, phase: str) -> None:
    if device.type != "cuda" or torch.version.hip is None:
        raise RuntimeError(f"GLM-5.3 MXFP4 {phase} requires a gfx950 ROCm device.")
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    if _gcn_arch_name(device_index) != "gfx950":
        raise RuntimeError(f"GLM-5.3 MXFP4 {phase} requires gfx950.")


def validate_cache(kv_cache: torch.Tensor, *, phase: str) -> None:
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 3
        or kv_cache.shape[1:] != (1, MXFP4_DS_MLA_ROW_BYTES)
        or not kv_cache.is_contiguous()
    ):
        raise ValueError(
            f"GLM-5.3 MXFP4 {phase} requires a contiguous uint8 [slots, 1, 400] KV cache."
        )
    if kv_cache.shape[0] == 0:
        raise ValueError(f"GLM-5.3 MXFP4 {phase} requires a nonempty cache capacity.")
    if kv_cache.shape[0] * MXFP4_DS_MLA_ROW_BYTES >= 2**32:
        raise ValueError(f"GLM-5.3 MXFP4 {phase} cache exceeds 32-bit row offsets.")


def split_kv_cache(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strided (payload [slots, 256], scales [slots, 16], rope BF16 [slots, 64]) views."""
    rows = kv_cache.view(kv_cache.shape[0], MXFP4_DS_MLA_ROW_BYTES)
    return (
        rows[:, :_PAYLOAD_END],
        rows[:, _PAYLOAD_END:_SCALES_END],
        rows[:, _SCALES_END:].view(torch.bfloat16),
    )


def _validate_queries(q_nope: torch.Tensor, q_rope: torch.Tensor, *, phase: str) -> int:
    if q_nope.ndim != 3 or q_rope.ndim != 3:
        raise ValueError(
            f"GLM-5.3 MXFP4 {phase} expects rank-3 [tokens, heads, width] queries."
        )
    if q_nope.dtype != torch.bfloat16 or q_rope.dtype != torch.bfloat16:
        raise TypeError(f"GLM-5.3 MXFP4 {phase} requires bfloat16 queries.")
    tokens, num_heads, value_dim = q_nope.shape
    if (
        num_heads not in GLM53_SUPPORTED_HEADS
        or value_dim != GLM53_NOPE_WIDTH
        or q_rope.shape != (tokens, num_heads, GLM53_ROPE_WIDTH)
    ):
        raise ValueError(
            f"GLM-5.3 MXFP4 {phase} supports only [tokens, heads=16 or 32, nope=512, rope=64]."
        )
    if q_nope.device != q_rope.device:
        raise ValueError(f"GLM-5.3 MXFP4 {phase} queries must share a device.")
    for name, tensor in (("q_nope", q_nope), ("q_rope", q_rope)):
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"GLM-5.3 MXFP4 {phase} requires {name} to have stride-one rows."
            )
        if tensor.stride(0) <= 0 or tensor.stride(1) <= 0:
            raise ValueError(f"GLM-5.3 MXFP4 {phase} requires positive {name} strides.")
    return tokens


def validate_out(
    q_nope: torch.Tensor, out: Optional[torch.Tensor], *, phase: str
) -> None:
    """A caller-owned output must be pointer-stable BF16 [tokens, heads, 512] on the query device."""
    if out is None:
        return
    if out.ndim != 3 or out.shape != q_nope.shape:
        raise ValueError(
            f"GLM-5.3 MXFP4 {phase} output workspace must have shape "
            f"{tuple(q_nope.shape)}, got {tuple(out.shape)}"
        )
    if out.dtype != torch.bfloat16:
        raise TypeError(f"GLM-5.3 MXFP4 {phase} output workspace must use bfloat16")
    if out.device != q_nope.device:
        raise ValueError(
            f"GLM-5.3 MXFP4 {phase} output workspace must share the query device"
        )
    if not out.is_contiguous():
        raise ValueError(f"GLM-5.3 MXFP4 {phase} output workspace must be contiguous")


def validate_prefill_inputs(
    *,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> None:
    """Prefill / extend / verify: ``indices`` is the int32 [seq, topk] physical slot table."""
    tokens = _validate_queries(q_nope, q_rope, phase="prefill")
    if tokens < 1:
        raise ValueError("GLM-5.3 MXFP4 prefill requires at least one token.")
    validate_cache(kv_cache, phase="prefill")
    if indices.device != q_nope.device:
        raise ValueError(
            "GLM-5.3 MXFP4 prefill indices and queries must share a device."
        )
    if indices.dtype != torch.int32:
        raise ValueError("GLM-5.3 MXFP4 prefill indices must be torch.int32.")
    if indices.shape != (tokens, GLM53_TOPK) or indices.stride(-1) != 1:
        raise ValueError(
            f"GLM-5.3 MXFP4 prefill indices must be stride-one [seq, {GLM53_TOPK}]."
        )
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("GLM-5.3 MXFP4 prefill sm_scale must be finite and positive.")


def validate_decode_inputs(
    *,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    capture_safe: bool = False,
) -> None:
    """Decode / verify / draft: a flat uniform ``[0, topk, 2*topk, ...]`` index stream.

    ``capture_safe`` skips the checks that read device values (they would sync inside a
    graph capture); the shape, dtype and device checks still run.
    """
    tokens = _validate_queries(q_nope, q_rope, phase="decode")
    if tokens == 0:
        raise ValueError("GLM-5.3 MXFP4 decode requires at least one token.")
    num_heads = q_nope.shape[1]
    validate_cache(kv_cache, phase="decode")
    if (
        kv_indices.ndim != 1
        or kv_indptr.ndim != 1
        or kv_indices.dtype != torch.int32
        or kv_indptr.dtype != torch.int32
        or not kv_indices.is_contiguous()
        or not kv_indptr.is_contiguous()
        or kv_indptr.shape[0] != tokens + 1
        or kv_indices.numel() < tokens * GLM53_TOPK
        or kv_indices.device != q_nope.device
        or kv_indptr.device != q_nope.device
    ):
        raise ValueError(
            "GLM-5.3 MXFP4 decode needs contiguous int32 kv_indices (>= tokens * topk) "
            "and kv_indptr of tokens + 1 on the query device."
        )
    if (
        attn_sink.ndim != 1
        or attn_sink.shape[0] != num_heads
        or attn_sink.dtype != torch.float32
        or attn_sink.stride(-1) != 1
        or attn_sink.device != q_nope.device
    ):
        raise ValueError(
            "GLM-5.3 MXFP4 attn_sink must be a float32 [heads] tensor on the query device."
        )
    if not math.isfinite(float(softmax_scale)) or float(softmax_scale) <= 0:
        raise ValueError("softmax_scale must be finite and positive.")
    if capture_safe:
        return
    expected = torch.arange(
        0,
        (tokens + 1) * GLM53_TOPK,
        GLM53_TOPK,
        dtype=torch.int32,
        device=kv_indptr.device,
    )
    if not bool(torch.equal(kv_indptr, expected)):
        raise ValueError(
            "GLM-5.3 MXFP4 decode expects the uniform [0, topk, 2*topk, ...] indptr."
        )
    if not bool(torch.all(torch.isfinite(attn_sink) | (attn_sink == float("-inf")))):
        raise ValueError("attn_sink must contain only finite values or -inf.")
