"""SANA-Video 2.0 quality-gated DiT fusions and Hopper SM90 FA3 attention.

Two quality tiers are separated cleanly:

* ``SANA_VIDEO2_DIT_FUSIONS`` (``quality="lossless"``):
  Fuses memory-bound / layout-overhead ops across ``BlockAttentionResidual``,
  ``GatedLinearAttention``, ``GatedSoftmaxAttention`` QKV prep & output gating,
  ``CrossAttention`` RMSNorm & SM90 FA3 varlen attention, ``SwiGLU``, and
  AdaLN modulation/residual updates while keeping full FP32 attention
  accumulation (and exact FP32-input softmax attention for anchor blocks).
* ``SANA_VIDEO2_SOFTMAX_ATTENTION`` (``quality="high"``):
  Hands BF16 Q/K/V directly to Hopper SM90 FlashAttention-3 (or BF16 SDPA on
  other CUDA architectures) on the anchor softmax blocks instead of promoting
  Q/K/V to FP32.

The default ``quality="exact"`` path remains the original reference chain
bit-for-bit.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _site_reject_reason(_site: nn.Module) -> str | None:
    if torch.version.cuda is None:
        return "CUDA is unavailable"
    return None


SANA_VIDEO2_SOFTMAX_ATTENTION = QualityGatedFusion(
    name="SANA-Video 2.0 BF16-input softmax attention",
    marker_attr="_sgl_sana_video2_softmax_attention_site",
    enabled_attr="_sgl_sana_video2_softmax_attention_enabled",
    reject_reason=_site_reject_reason,
)

SANA_VIDEO2_DIT_FUSIONS = QualityGatedFusion(
    name="SANA-Video 2.0 fused DiT ops and SM90 FA3 cross-attention",
    marker_attr="_sgl_sana_video2_dit_fusions_site",
    enabled_attr="_sgl_sana_video2_dit_fusions_enabled",
    reject_reason=_site_reject_reason,
)


@lru_cache(maxsize=8)
def _hopper_sm90_fa3_fn(device_index: int):
    """Return ``flash_attn_varlen_func`` on Hopper SM90 devices, else ``None``."""
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return None
    major, _ = torch.cuda.get_device_capability(device_index)
    if major != 9:
        return None
    try:
        from sglang.kernels.ops.attention.flash_attention import (
            flash_attn_varlen_func,
        )
    except (ImportError, OSError, RuntimeError):
        return None
    return flash_attn_varlen_func


_CU_SEQLENS_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def get_sana_video2_cu_seqlens(
    batch: int, seqlen: int, device: torch.device
) -> torch.Tensor:
    """Return cached ``[0, seqlen, 2*seqlen, ..., batch*seqlen]`` on ``device``."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (batch, seqlen, dev_idx)
    cached = _CU_SEQLENS_CACHE.get(key)
    if cached is not None:
        return cached
    cu = torch.arange(0, (batch + 1) * seqlen, seqlen, device=device, dtype=torch.int32)
    if not torch.cuda.is_current_stream_capturing():
        _CU_SEQLENS_CACHE[key] = cu
    return cu


def is_sana_video2_sm90_fa3_eligible(
    device: torch.device, dtype: torch.dtype, head_dim: int
) -> bool:
    """Return True when Hopper SM90 FA3 varlen can run on this shape/dtype."""
    if device.type != "cuda" or dtype != torch.bfloat16:
        return False
    if head_dim <= 0 or head_dim > 256 or head_dim % 8 != 0:
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _hopper_sm90_fa3_fn(dev_idx) is not None


def try_sana_video2_softmax_attention(
    site: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_bshd: bool = False,
) -> torch.Tensor | None:
    """Return the quality-gated attention result, or ``None`` to fall back.

    When ``is_bshd=False`` (default), inputs and output have shape
    ``[B, H, S, D]``.  When ``is_bshd=True``, inputs and output have shape
    ``[B, S, H, D]``.
    """
    if not (
        SANA_VIDEO2_SOFTMAX_ATTENTION.is_enabled(site)
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.dim() == 4
        and key.dim() == 4
        and value.dim() == 4
        and key.shape == value.shape
    ):
        return None

    if is_bshd:
        batch, sq, heads, head_dim = query.shape
        bk, sk, hk, dk = key.shape
        if batch != bk or heads != hk or head_dim != dk:
            return None
        if is_sana_video2_sm90_fa3_eligible(query.device, query.dtype, head_dim):
            dev_idx = (
                query.device.index
                if query.device.index is not None
                else torch.cuda.current_device()
            )
            fa3 = _hopper_sm90_fa3_fn(dev_idx)
            cu_q = get_sana_video2_cu_seqlens(batch, sq, query.device)
            cu_k = (
                cu_q
                if sk == sq
                else get_sana_video2_cu_seqlens(batch, sk, query.device)
            )
            out = fa3(
                query.contiguous().view(batch * sq, heads, head_dim),
                key.contiguous().view(batch * sk, heads, head_dim),
                value.contiguous().view(batch * sk, heads, head_dim),
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=sq,
                max_seqlen_k=sk,
                ver=3,
            )
            return out.view(batch, sq, heads, head_dim)
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
        ).transpose(1, 2)

    batch, heads, sq, head_dim = query.shape
    bk, hk, sk, dk = key.shape
    if batch != bk or heads != hk or head_dim != dk:
        return None
    if is_sana_video2_sm90_fa3_eligible(query.device, query.dtype, head_dim):
        dev_idx = (
            query.device.index
            if query.device.index is not None
            else torch.cuda.current_device()
        )
        fa3 = _hopper_sm90_fa3_fn(dev_idx)
        cu_q = get_sana_video2_cu_seqlens(batch, sq, query.device)
        cu_k = cu_q if sk == sq else get_sana_video2_cu_seqlens(batch, sk, query.device)
        out = fa3(
            query.transpose(1, 2).contiguous().view(batch * sq, heads, head_dim),
            key.transpose(1, 2).contiguous().view(batch * sk, heads, head_dim),
            value.transpose(1, 2).contiguous().view(batch * sk, heads, head_dim),
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=sq,
            max_seqlen_k=sk,
            ver=3,
        )
        return out.view(batch, sq, heads, head_dim).transpose(1, 2)
    return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)


def try_sana_video2_cross_attention_fa3(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    seqused_k: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run Hopper SM90 FA3 varlen cross-attention on ``[B, S, H, D]`` tensors."""
    batch, sq, heads, head_dim = q_bshd.shape
    sk = k_bshd.shape[1]
    if not is_sana_video2_sm90_fa3_eligible(q_bshd.device, q_bshd.dtype, head_dim):
        return None
    dev_idx = (
        q_bshd.device.index
        if q_bshd.device.index is not None
        else torch.cuda.current_device()
    )
    fa3 = _hopper_sm90_fa3_fn(dev_idx)
    out = fa3(
        q_bshd.contiguous().view(batch * sq, heads, head_dim),
        k_bshd.contiguous().view(batch * sk, heads, head_dim),
        v_bshd.contiguous().view(batch * sk, heads, head_dim),
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=sq,
        max_seqlen_k=sk,
        seqused_k=seqused_k,
        ver=3,
    )
    return out.view(batch, sq, heads, head_dim)
