"""Fused QK norm / RoPE / FP8 KV-cache write for Muse Spark attention on ROCm (decode and target verify).

``MuseSpark1xAttention`` hands K/V to the cache itself when one of these kernels applies and then calls the
attention layer with ``save_kv_cache=False``, the usual SGLang pattern for producers that fuse the cache store
(bailing_moe, gemma4):

* ``qkv_proj_norm_rope_kv_write`` (``SGLANG_ROCM_MUSE_FUSED_QKV_CACHE``): up to 32 rows, the QKV + output-gate
  projection's split-K partials feed the QK-norm / RoPE / cache-store epilogue directly.
* ``qk_norm_rope_kv_write`` (``SGLANG_ROCM_MUSE_QK_ROPE_CACHE``): up to 64 rows, from the projected Q/K/V.

Both write exactly where and what the backend's own store would (FP8 with the layer's per-tensor scales, through
the full -> SWA slot mapping on sliding layers), so they only engage when the backend reads K/V from the
16-token NHD FP8 pages of the aiter unified-attention backend.

* ``prefill_qk_norm_rope_kv_write`` (``SGLANG_ROCM_MUSE_PREFILL_QK_FUSED``, gfx1250): the prefill form for any row
  count (plain TP and the Ulysses head-major rows alike). ``fused_qk_norm_kv_store`` does the norm / RoPE, the
  FP8 K/V store, the per-block |q| maxima and, when the FlyDSL extend serves the batch, that kernel's
  contiguous FP8 K/V copies in one launch; maxima and copies are handed to the backend
  (``MUSE_PREFILL_Q_ABSMAX``) so its FP8 Q quantization for the extend kernel is one launch instead of two.
"""

from __future__ import annotations

import contextlib
import logging
from typing import NamedTuple

import torch

from sglang.kernels.ops.attention.qk_norm_rope_cache import (
    qk_norm_rope_cache,
    qkv_proj_qk_norm_rope_cache,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.aiter_backend import (
    MUSE_PREFILL_Q_ABSMAX,
    AiterAttnBackend,
)
from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.rocm_muse_spark.muse_qk_norm import fused_qk_norm_kv_store
from sglang.srt.utils.device import is_gfx1250_supported

logger = logging.getLogger(__name__)

QK_ROPE_CACHE = envs.SGLANG_ROCM_MUSE_QK_ROPE_CACHE.get()
FUSED_QKV_CACHE = envs.SGLANG_ROCM_MUSE_FUSED_QKV_CACHE.get()
QK_ROPE_CACHE_MAX_ROWS = envs.SGLANG_ROCM_MUSE_QK_ROPE_CACHE_MAX_ROWS.get()
PREFILL_QK_FUSED = envs.SGLANG_ROCM_MUSE_PREFILL_QK_FUSED.get()
_logged: set = set()
_gfx1250: bool | None = None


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


def _is_gfx1250() -> bool:
    global _gfx1250
    if _gfx1250 is None:
        _gfx1250 = torch.version.hip is not None and is_gfx1250_supported()
    return _gfx1250


def _prefill_shape_ok(attention, forward_batch: ForwardBatch, rows: int) -> bool:
    # The backend's own extend store (forward_extend -> launch_reshape_and_cache_flash at out_cache_loc) and the
    # FP8 Q extend kernels (head_dim 64, EXTEND / MIXED without spec rows) are what this replaces.
    mode = forward_batch.forward_mode
    return (
        attention.head_dim == 64
        and attention.use_qk_norm
        and not attention.use_attn_temperature_tuning
        and mode.is_extend_or_draft_extend_or_mixed()
        and forward_batch.spec_info is None
        and not forward_batch.attn_attend_prefix_cache
        and forward_batch.dcp_kv_mask is None
        and forward_batch.out_cache_loc is not None
        and forward_batch.out_cache_loc.numel() == rows
        and not is_in_prefill_graph_scope()
        and padded_extend_real_tokens(rows, forward_batch) is None
    )


def prefill_qk_norm_rope_kv_write(
    attention,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """(q, k, |q| block maxima, FP8 K/V copies or None) with K/V already in the FP8 cache, or None when the fused
    prefill kernel does not apply (then the caller runs the unfused sequence). ``q`` / ``k`` / ``v``
    [rows, heads * 64] may be strided row views of one buffer (the QKV projection or the Ulysses all-to-all
    result). The copies (k8, v8) [rows, KV heads * 64] are written when the backend's FlyDSL extend serves this
    batch (``fly_serves_extend``): they are that kernel's operands, so it keeps serving the batch instead of
    giving way to the Triton extend because the K/V store it fuses has already happened."""
    rows = q.shape[0]
    if not (
        PREFILL_QK_FUSED
        and _is_gfx1250()
        and rows > 0
        and q.dim() == k.dim() == v.dim() == 2
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.stride(1) == k.stride(1) == v.stride(1) == 1
        and k.shape == v.shape
        and k.shape[0] == rows
        and q.shape[1] == attention.num_heads * 64
        and k.shape[1] == attention.num_kv_heads * 64
        and positions.dim() == 1
        and positions.shape[0] == rows
        and _prefill_shape_ok(attention, forward_batch, rows)
    ):
        return None
    rope = None
    if attention.rotary_emb is not None:
        rope = attention._fused_rope(positions)
        if rope is None:
            return None
    target = _kv_write_target(attention, forward_batch)
    if target is None:
        return None
    fly = getattr(get_attn_backend(), "fly_serves_extend", None)
    fp8_copies = fly is not None and bool(fly(attention.attn, forward_batch, rows))
    _note(
        "prefill QK norm/RoPE/FP8 cache/|q| max"
        + (" + FP8 K/V copies for the FlyDSL extend" if fp8_copies else ""),
        rows,
    )
    return fused_qk_norm_kv_store(
        q,
        k,
        v,
        attention.head_dim,
        attention.norm_eps,
        attention.scale_query_by,
        rope,
        target.k_cache,
        target.v_cache,
        target.locations,
        target.swa_mapping,
        target.k_scale,
        target.v_scale,
        fp8_copies=fp8_copies,
    )


@contextlib.contextmanager
def offered_q_absmax(
    q: torch.Tensor,
    partials: torch.Tensor | None,
    fp8_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """While active, the backend's extend may quantize this ``q`` from ``partials`` and, with ``fp8_kv`` (the
    producer's FP8 K/V copies), run the FlyDSL extend on them (``MUSE_PREFILL_Q_ABSMAX``); a no-op without
    partials."""
    if partials is None:
        yield
        return
    MUSE_PREFILL_Q_ABSMAX.offer(q, partials, fp8_kv)
    try:
        yield
    finally:
        MUSE_PREFILL_Q_ABSMAX.clear()
