# SPDX-License-Identifier: Apache-2.0
"""Insert TP4 verification QKV and index keys into the MiniMax NVFP4 pools."""

from functools import lru_cache

import torch

from sglang.kernels.ops.attention.minimax_sparse.prefill.m31_batch_packed import _slab
from sglang.kernels.plugin_kernels.amd.ops import require_op
from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled
from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
    MiniMaxROCmSparseAttnBackend,
)
from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import _index_pages
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.model_executor.forward_context import get_forward_context

from .m31_akr_qkv import AkrQkvInput
from .minimax_m3_hip import nvfp4_layer_caches


def pages(k, v):
    slab = _slab(k, v)
    if slab is None or not slab.is_cuda:
        return None
    return slab.view(-1, 2, 128, 72)


def index_pages(index, main):
    if (
        index.payload.size(0) != main.size(0)
        or index.payload.device != main.device
        or index.payload.data_ptr() % 16
        or index.payload.untyped_storage().data_ptr()
        != index.scales.untyped_storage().data_ptr()
    ):
        return None
    try:
        return _index_pages(index)
    except ValueError:
        return None


@lru_cache(maxsize=64)
def constants(cs):
    """Warm up once per rotary cache before graph capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MiniMax verification requires rotary warmup before capture")
    writer = require_op("attention.minimax_m31.nvfp4.wr3_qkv_insert")
    fused = require_op(
        "attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128"
    ).host
    fused.warmup_sglang(cs.device)
    writer.compile_writer(q_hpw=2, nw=2, vec_kv_store=True, kv_first=True)
    unit = torch.ones(1, device=cs.device, dtype=torch.float32)
    return fused, writer, cs.to(torch.bfloat16), unit


def _can_fuse(x, proj, n, eps):
    return (
        isinstance(x, AkrQkvInput)
        and 1 <= n <= 1152
        and x.codes.shape[0] >= 16
        and x.codes.is_contiguous()
        and x.scales.is_contiguous()
        and proj.weight.shape == (2560, 6144)
        and proj.weight_scale_inv.shape == (2560, 192)
        and proj.weight.is_contiguous()
        and proj.weight_scale_inv.is_contiguous()
        and proj.weight.dtype == torch.float8_e4m3fn
        and proj.weight_scale_inv.dtype == torch.uint8
        and proj.weight.device
        == proj.weight_scale_inv.device
        == x.codes.device
        == x.scales.device
        and eps >= 2.0**-126
    )


def try_prepare(attn, x, pos, batch):
    """Return prepared Q and FP8 index Q, or decline before any cache write."""
    if not batch.forward_mode.is_target_verify() or not tp4_enabled():
        return None
    if isinstance(x, AkrQkvInput):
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
    device = proj.weight.device
    slots = batch.out_cache_loc
    weights = (
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
    )
    cs = attn.rotary_emb.cos_sin_cache
    if not (
        slots is not None
        and pos.shape == slots.shape == (n,)
        and pos.dtype in (torch.int32, torch.int64)
        and slots.dtype in (torch.int32, torch.int64)
        and cs.ndim == 2
        and cs.shape[1] == 64
        and cs.dtype in (torch.float32, torch.bfloat16)
        and all(w.shape == (128,) and w.dtype == torch.bfloat16 for w in weights)
        and all(
            t.device == device and t.is_contiguous() for t in (*weights, cs, pos, slots)
        )
        and tuple(proj.logical_widths) == (2304, 256)
    ):
        return None
    ck, cv, ci = nvfp4_layer_caches(pool, lid)
    main = pages(ck, cv)
    if main is None or main.device != device:
        return None
    index = index_pages(ci, main)
    if index is None:
        return None
    fused, writer, trig, unit = constants(cs)
    slots = slots.long()
    targets = (*weights, trig, pos.long(), slots, slots, main, index, unit, unit)
    eps = attn.q_norm.variance_epsilon
    if _can_fuse(x, proj, n, eps):
        q = torch.empty((n, 2048), device=device, dtype=torch.bfloat16)
        iq = torch.empty((n, 128), device=device, dtype=torch.float8_e4m3fn)
        if fused.mxfp8_qkv_norm_rope_nvfp4_insert_sglang(
            x.codes,
            x.scales,
            proj.weight,
            proj.weight_scale_inv,
            n,
            (*targets, q, iq),
            eps,
        ):
            attn._mark_sparse_kv_cached_by_fusion(batch, lid)
            # Only the fused projection may omit the three BF16 side outputs.
            placeholder = q.new_empty((n, 128))
            return q, placeholder, placeholder, iq, placeholder

    raw = attn.fused_qkv_index_proj(x)
    if raw.shape != (n, 2560) or raw.dtype != torch.bfloat16 or not raw.is_contiguous():
        raise RuntimeError("Expected contiguous BF16 projection")
    outputs = writer.run_writer(
        raw, targets, eps, q_hpw=2, nw=2, vec_kv_store=True, kv_first=True
    )
    attn._mark_sparse_kv_cached_by_fusion(batch, lid)
    return outputs
