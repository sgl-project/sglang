"""Fused QK norm / RoPE / FP8 KV-cache write for Muse Spark attention on ROCm (decode and target verify).

``MuseSpark1xAttention`` hands K/V to the cache itself when one of these kernels applies and then calls the
attention layer with ``save_kv_cache=False``, the usual SGLang pattern for producers that fuse the cache store
(bailing_moe, gemma4):

* ``qkv_proj_norm_rope_kv_write``: up to 32 rows, the QKV + output-gate
  projection's split-K partials feed the QK-norm / RoPE / cache-store epilogue directly.
* ``qk_norm_rope_kv_write``: up to ``SGLANG_ROCM_MUSE_QK_ROPE_CACHE_MAX_ROWS``
  rows, from the projected Q/K/V; with ``SGLANG_USE_TLX_QK_NORM_ROPE``, any row count on the vendored
  ``tlx.ops.qk_norm_rope_kv_cache``.

Both write exactly where and what the backend's own store would (FP8 with the layer's per-tensor scales, through
the full -> SWA slot mapping on sliding layers), so they only engage when the backend reads K/V from the
16-token NHD FP8 pages of the aiter unified-attention backend.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from sglang.kernels.ops.attention.qk_norm_rope_cache import (
    fp8_qkv_proj_qk_norm_rope_cache,
    qk_norm_rope_cache,
    qkv_proj_qk_norm_rope_cache,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend

logger = logging.getLogger(__name__)

QK_ROPE_CACHE_MAX_ROWS = envs.SGLANG_ROCM_MUSE_QK_ROPE_CACHE_MAX_ROWS.get()
_USE_TLX_QK_NORM_ROPE = envs.SGLANG_USE_TLX_QK_NORM_ROPE.get()
_logged: set = set()


class _KVWriteTarget(NamedTuple):
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    locations: torch.Tensor
    swa_mapping: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    cos_sin: torch.Tensor | None


def _attention_shape_ok(attention, forward_batch: ForwardBatch) -> bool:
    return (
        attention.head_dim == 64
        and attention.num_kv_heads in (2, 4)
        and attention.num_heads == 8 * attention.num_kv_heads
        and attention.use_qk_norm
        and not attention.use_attn_temperature_tuning
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        and not forward_batch.attn_attend_prefix_cache
        and forward_batch.dcp_kv_mask is None
    )


def _kv_write_target(attention, forward_batch: ForwardBatch) -> _KVWriteTarget | None:
    """Where the backend reads this layer's K/V from, if the fused kernels can write it there."""
    backend = get_attn_backend()
    layer = attention.attn
    if not (
        isinstance(backend, AiterAttnBackend)
        and not backend.use_mla
        and backend.page_size in (16, 32, 64, 128)
        and not backend.kv_cache_is_vectorized_5d
        and backend.use_triton_unified_attention
        and not layer.is_cross_attention
        and backend.kv_cache_dtype == torch.float8_e4m3fn
    ):
        return None
    rope = attention.rotary_emb
    if rope is not None and not (
        type(rope).__name__ == "RotaryEmbedding"
        and not rope.is_neox_style
        and rope.rotary_dim == 64
        and rope.position_start == 0
        and rope.cos_sin_cache.dtype == torch.float32
    ):
        return None
    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if not (
        k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
    ):
        return None
    # The same per-tensor scales the backend's own store would divide by.
    k_scale = layer.k_scale if layer.k_scale is not None else backend.k_scale
    v_scale = layer.v_scale if layer.v_scale is not None else backend.v_scale
    if not (
        k_scale is not None
        and v_scale is not None
        and k_scale.numel() == v_scale.numel() == 1
    ):
        return None
    swa_mapping = (
        backend.swa_kv_pool.full_to_swa_index_mapping
        if backend.use_sliding_window_kv_pool and layer.sliding_window_size > 0
        else None
    )
    return _KVWriteTarget(
        k_cache,
        v_cache,
        forward_batch.out_cache_loc,
        swa_mapping,
        k_scale,
        v_scale,
        rope.cos_sin_cache if rope is not None else None,
    )


def _note(name: str, rows: int) -> None:
    if name not in _logged:
        _logged.add(name)
        logger.info("Muse fast path: %s, rows=%d", name, rows)


def qkv_proj_norm_rope_kv_write_applies(
    attention, x: torch.Tensor, forward_batch: ForwardBatch
) -> bool:
    """Whether ``qkv_proj_norm_rope_kv_write`` will run for ``x`` (consuming BF16 and ignoring ``x_fp8``)."""
    projection = attention.qkv_proj
    if not (
        x.ndim == 2
        and 0 < x.shape[0] <= 32
        and x.shape[1] == 8192
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and projection.weight.shape
        == ((2 * attention.num_heads + 2 * attention.num_kv_heads) * 64, 8192)
        and projection.weight.dtype == torch.bfloat16
        and projection.weight.is_contiguous()
        and projection.bias is None
        and not projection.gather_output
        and attention.use_o_gate
        and _attention_shape_ok(attention, forward_batch)
    ):
        return False
    return _kv_write_target(attention, forward_batch) is not None


def qkv_proj_norm_rope_kv_write(
    attention, positions: torch.Tensor, x: torch.Tensor, forward_batch: ForwardBatch
):
    """(q, k, v, o_gate) with K/V already in the cache, or None when the fused projection does not apply."""
    projection = attention.qkv_proj
    if not (
        x.ndim == 2
        and 0 < x.shape[0] <= 32
        and x.shape[1] == 8192
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and projection.weight.shape
        == ((2 * attention.num_heads + 2 * attention.num_kv_heads) * 64, 8192)
        and projection.weight.dtype == torch.bfloat16
        and projection.weight.is_contiguous()
        and projection.bias is None
        and not projection.gather_output
        and attention.use_o_gate
        and _attention_shape_ok(attention, forward_batch)
    ):
        return None
    target = _kv_write_target(attention, forward_batch)
    if target is None:
        return None
    _note("QKV projection/QK norm/RoPE/FP8 cache", x.shape[0])
    return qkv_proj_qk_norm_rope_cache(
        x,
        projection.weight,
        positions,
        target.cos_sin,
        target.k_cache,
        target.v_cache,
        target.locations,
        target.swa_mapping,
        attention.norm_eps,
        attention.scale_query_by,
        target.k_scale,
        target.v_scale,
        num_heads=attention.num_heads,
        num_kv_heads=attention.num_kv_heads,
    )


def qk_norm_rope_kv_write(
    attention,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """(q, k) normalized and rotated with K/V already in the cache, or None when the kernel does not apply."""
    if _USE_TLX_QK_NORM_ROPE:
        tlx_q = _tlx_qk_norm_rope_kv_write(attention, positions, q, k, v, forward_batch)
        if tlx_q is not None:
            # The attention layer reads K/V from the cache (save_kv_cache=False); k is passed through unread.
            return tlx_q, k
    if not (
        0 < q.shape[0] <= QK_ROPE_CACHE_MAX_ROWS
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.stride(1) == k.stride(1) == v.stride(1) == 1
        and _attention_shape_ok(attention, forward_batch)
    ):
        return None
    target = _kv_write_target(attention, forward_batch)
    if target is None:
        return None
    _note("QK norm/RoPE/FP8 cache", q.shape[0])
    return qk_norm_rope_cache(
        q,
        k,
        v,
        positions,
        target.cos_sin,
        target.k_cache,
        target.v_cache,
        target.locations,
        target.swa_mapping,
        attention.norm_eps,
        attention.scale_query_by,
        target.k_scale,
        target.v_scale,
    )


def fp8_qkv_proj_norm_rope_kv_write(
    attention,
    positions: torch.Tensor,
    x_fp8: tuple[torch.Tensor, torch.Tensor],
    qkv_fp8,
    forward_batch: ForwardBatch,
):
    """(q, k, v, o_gate) with K/V already in cache via fused FP8 QKV partials + epilogue, or None."""
    xq, xs = x_fp8
    if not (
        not _USE_TLX_QK_NORM_ROPE
        and 0 < xq.shape[0] <= QK_ROPE_CACHE_MAX_ROWS
        and attention.use_o_gate
        and qkv_fp8[0].shape[0]
        == (2 * attention.num_heads + 2 * attention.num_kv_heads) * 64
        and attention.qkv_proj.bias is None
        and not attention.qkv_proj.gather_output
        and _attention_shape_ok(attention, forward_batch)
    ):
        return None
    target = _kv_write_target(attention, forward_batch)
    if target is None:
        return None
    _note("FP8 QKV projection/QK norm/RoPE/FP8 cache", xq.shape[0])
    return fp8_qkv_proj_qk_norm_rope_cache(
        xq,
        xs,
        qkv_fp8,
        positions,
        target.cos_sin,
        target.k_cache,
        target.v_cache,
        target.locations,
        target.swa_mapping,
        attention.norm_eps,
        attention.scale_query_by,
        target.k_scale,
        target.v_scale,
        num_heads=attention.num_heads,
        num_kv_heads=attention.num_kv_heads,
    )


def _tlx_qk_norm_rope_kv_write(
    attention,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor | None:
    from sglang.kernels.ops.attention.tlx import (
        qk_norm_rope_kv_cache,
        qk_norm_rope_kv_cache_supported,
    )

    if not (q.shape[0] > 0 and _attention_shape_ok(attention, forward_batch)):
        return None
    target = _kv_write_target(attention, forward_batch)
    if target is None or not (
        target.k_scale.dtype == target.v_scale.dtype == torch.float32
    ):
        return None
    backend = get_attn_backend()
    # The kernel returns only q. Target verify without unified_attention runs extend_attention_fwd, which also
    # reads this step's normed, rotated k from the call.
    if (
        forward_batch.forward_mode.is_target_verify()
        and not backend._use_unified_verify
    ):
        return None
    page_size = backend.page_size
    k_cache = target.k_cache.view(
        -1, page_size, attention.num_kv_heads, attention.head_dim
    )
    v_cache = target.v_cache.view(
        -1, page_size, attention.num_kv_heads, attention.head_dim
    )
    if not qk_norm_rope_kv_cache_supported(q, k, v, k_cache):
        return None
    _note("QK norm/RoPE/FP8 cache (TLX)", q.shape[0])
    return qk_norm_rope_kv_cache(
        q,
        k,
        v,
        k_cache,
        v_cache,
        target.locations,
        target.swa_mapping,
        positions if target.cos_sin is not None else None,
        target.cos_sin,
        attention.norm_eps,
        float(attention.scale_query_by),
        target.k_scale,
        target.v_scale,
    )
