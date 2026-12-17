# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# The kernel puts every query head that shares a KV head in one CTA and masks
# the unused rows of its 16-row tile, so any GQA group of at most 16 heads over
# one or two KV heads per rank is served by the same code path. Qwen3.8 has
# 24Q/2KV: TP1 runs 24Q/2KV and TP2 12Q/1KV (the KDA-qualified shapes); TP4 and
# TP8 replicate the single KV head and run 6Q/1KV and 3Q/1KV.
_MAX_QUERIES_PER_KV = 16
_MAX_KV_HEADS = 2
# Largest batch qualified by the extended GB10 baseline sweep.
_MAX_BATCH = 128
_MAX_SELECTED_KV = 2055
_logged_fast_path = False


def is_supported_head_topology(num_q_heads: int, num_kv_heads: int) -> bool:
    """Return whether the per-rank head layout fits the kernel's GQA tile."""
    if not 0 < num_kv_heads <= _MAX_KV_HEADS or num_q_heads % num_kv_heads:
        return False
    return 0 < num_q_heads // num_kv_heads <= _MAX_QUERIES_PER_KV


def can_use_qwen38_qsa_sm121(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
) -> bool:
    """Return whether this call matches the captured Qwen3.8 SM121 contract."""
    if not q.is_cuda or q.ndim != 3 or q.dtype != torch.bfloat16:
        return False
    batch, num_q_heads, head_dim = q.shape
    if not (0 < batch <= _MAX_BATCH) or head_dim != 256:
        return False
    if k.ndim != 3 or v.shape != k.shape or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    num_kv_heads = k.shape[1]
    if not is_supported_head_topology(num_q_heads, num_kv_heads):
        return False
    if k.shape[2] != head_dim or not (0 < max_seqlen_k <= _MAX_SELECTED_KV):
        return False
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        return False
    if q.device != k.device or q.device != v.device:
        return False
    if cu_seqlens_q.device != q.device or cu_seqlens_k.device != q.device:
        return False
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        return False
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        return False
    if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
        return False
    if cu_seqlens_q.numel() != batch + 1 or cu_seqlens_k.numel() != batch + 1:
        return False
    properties = torch.cuda.get_device_properties(q.device)
    return (properties.major, properties.minor) == (12, 1)


def qwen38_qsa_sm121(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Run the KDA-generated Qwen3.8 packed QSA decode kernel."""
    global _logged_fast_path
    if not can_use_qwen38_qsa_sm121(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k):
        raise ValueError(
            "unsupported SM121 QSA call: expected BF16 D=256, at most 16 query "
            "heads per KV head over 1 or 2 KV heads, bs<=128, and selected KV<=2055"
        )

    from .kernel import qwen38_qsa_sm121 as run_kernel

    if not _logged_fast_path:
        logger.info("Using the Codex/Kimi K3 KDA Qwen3.8 QSA kernel on SM121")
        _logged_fast_path = True
    return run_kernel(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)


__all__ = [
    "can_use_qwen38_qsa_sm121",
    "is_supported_head_topology",
    "qwen38_qsa_sm121",
]
