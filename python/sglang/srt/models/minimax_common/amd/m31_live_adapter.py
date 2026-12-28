# SPDX-License-Identifier: Apache-2.0
"""Insert TP4 verification QKV and index keys into the MiniMax NVFP4 pools."""

from functools import lru_cache

import torch

from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled
from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
    MiniMaxROCmSparseAttnBackend,
)
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.model_executor.forward_context import get_forward_context

from .m31_qkv import MXFP8QKVInput
from .minimax_m3_hip import nvfp4_layer_caches


@lru_cache(maxsize=64)
def prepare(cos_sin):
    """Share the prepared insert across layers with the same rotary table."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MiniMax verification requires rotary warmup before capture")
    op = mono.prepare("qkv_insert", cos_sin)
    op.warm_up()
    return op


def try_prepare(attn, x, pos, batch):
    """Return prepared Q and FP8 index Q, or decline before any cache write."""
    if not batch.forward_mode.is_target_verify() or not tp4_enabled():
        return None
    if isinstance(x, MXFP8QKVInput):
        n = x.rows
    elif isinstance(x, torch.Tensor) and x.ndim == 2 and x.dtype == torch.bfloat16:
        n = x.shape[0]
    else:
        return None
    lid = attn.attn.layer_id
    if not (
        n > 0
        and 0 <= lid < 60
        and attn._can_use_rocm_sparse_qk_index_norm_rope_static
        and attn.disable_index_value
        and not attn._enable_hisparse
        and not attn._combined_qknorm_ok
        and not attn._use_fused_qknorm_rope
        and (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads) == (16, 1, 1)
        and attn.head_dim == attn.idx_head_dim == 128
        and attn.rotary_dim == 64
        and attn.rotary_emb.is_neox_style
        and all(
            s in (None, 1.0)
            for s in (
                attn.attn.k_scale_float,
                attn.attn.v_scale_float,
                attn.attn.idx_k_scale_float,
            )
        )
    ):
        return None
    pool = attn._get_sparse_kv_pool()
    if not isinstance(pool, MiniMaxM3Nvfp4KVPool):
        return None
    backend = get_forward_context().attn_backend.sparse
    if not isinstance(
        backend, MiniMaxROCmSparseAttnBackend
    ) or not backend.uses_fp8_index_query(batch):
        return None
    proj = attn._fused_qkv_index
    weights = (
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
    )
    if tuple(proj.logical_widths) != (2304, 256):
        return None
    op = prepare(attn.rotary_emb.cos_sin_cache)
    result = op(
        proj._m31_linear,
        x,
        pos,
        batch.out_cache_loc,
        weights,
        attn.q_norm.variance_epsilon,
        nvfp4_layer_caches(pool, lid),
    )
    if result is not None:
        attn._mark_sparse_kv_cached_by_fusion(batch, lid)
    return result
