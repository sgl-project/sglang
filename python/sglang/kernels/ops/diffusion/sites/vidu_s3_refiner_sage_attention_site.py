"""Vidu S3 refiner self-attention through SageAttention2, gated by request quality.

For ``quality="high"`` the refiner's self-attention runs SageAttention2's
INT8-QK / FP8-PV kernel (per-warp Q/K scales, K mean subtracted, FP32
accumulation) instead of BF16 flash attention.  The backbone attention is
left alone: its output feeds the next chunk's history, so any change there
moves every later chunk.

Checked on SM120 only (RTX PRO 6000).  Other devices, a missing
``sageattention`` package or unexpected inputs keep the reference SDPA path.
"""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

_HEAD_DIM = 128


@functools.cache
def _sage_kernel():
    try:
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
        from sageattention.core import SM89_ENABLED
    except (ImportError, OSError):
        return None
    return sageattn_qk_int8_pv_fp8_cuda if SM89_ENABLED else None


def _site_reject_reason(_site: nn.Module) -> str | None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return "CUDA is unavailable"
    if torch.cuda.get_device_capability() != (12, 0):
        return "only checked on SM120"
    if _sage_kernel() is None:
        return "the SageAttention FP8 CUDA extension is unavailable"
    return None


VIDU_S3_REFINER_SAGE_ATTENTION = QualityGatedFusion(
    name="Vidu S3 refiner SageAttention2",
    marker_attr="_sgl_vidu_s3_refiner_sage_attention_site",
    enabled_attr="_sgl_vidu_s3_refiner_sage_attention_enabled",
    reject_reason=_site_reject_reason,
)


def try_vidu_s3_refiner_sage_attention(
    site: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor | None:
    """Self-attention on [B, H, S, D] inputs, or ``None`` to fall back."""
    if not (
        VIDU_S3_REFINER_SAGE_ATTENTION.is_enabled(site)
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and query.device == key.device == value.device
        and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.dim() == 4
        and query.shape == key.shape == value.shape
        and query.shape[-1] == _HEAD_DIM
    ):
        return None
    # fp32+fp32 matches the default fp32+fp16 error and is faster on SM120
    return _sage_kernel()(
        query,
        key,
        value,
        tensor_layout="HND",
        is_causal=False,
        qk_quant_gran="per_warp",
        sm_scale=softmax_scale,
        pv_accum_dtype="fp32+fp32",
    )
