# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V1 BF16-input bit-exact ordered QKV + NVFP4 KV writer (ALL M >= 1, layers 1..59)."""
import functools
import logging
import os

import torch
from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
gemm = _require_amd_op("gemm.common.mxfp8")
from sglang.srt.environ import envs
from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
m31_live_kernel = _require_amd_op("attention.minimax_m31.nvfp4.live_qkv_insert")
m31_wr3_kernel = _require_amd_op("attention.minimax_m31.nvfp4.wr3_qkv_insert")
m31_qkv_fused_pkg = _require_amd_op(
    "attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128"
)
from sglang.srt.models.minimax_common.amd.m31_akr_qkv import AkrQkvInput
from sglang.srt.models.minimax_common.amd.minimax_m3_hip import (
    MiniMaxM3Nvfp4KVPool, get_forward_context, nvfp4_layer_caches,
)

_ENABLE = os.getenv("M31_V1_ORDERED_QKV", "1") != "0"
BF = torch.bfloat16
ROW = 18432
logger = logging.getLogger(__name__)
_LOGGED = set()


def pages(k, v):
    first = k.payload
    n = first.shape[0]
    if not first.is_cuda or n < 1 or first.data_ptr() % 16:
        raise ValueError("Invalid page base")
    expected = ((k.payload, 0, 64), (k.scales, 8192, 8),
                (v.payload, 9216, 64), (v.scales, 17408, 8))
    for t, offset, dim in expected:
        if (t.dtype != torch.uint8 or t.device != first.device or
                t.shape != (n, 1, 128, dim) or t.stride(0) != ROW or
                t.stride(2) != dim or t.stride(3) != 1 or
                t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr() or
                t.data_ptr() != first.data_ptr() + offset):
            raise ValueError("Expected contiguous SGLang NVFP4 cache components")
    return first.as_strided((n, 2, 128, 72), (ROW, 9216, 72, 1))


def index_pages(index, main):
    first = index.payload
    n = main.shape[0]
    if first.data_ptr() % 16:
        raise ValueError("Misaligned index K")
    for t, offset, width in ((first, 0, 64), (index.scales, 8192, 8)):
        if (t.dtype != torch.uint8 or t.device != main.device or
                t.shape != (n, 128, width) or t.stride() != (9216, width, 1) or
                t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr() or
                t.data_ptr() != first.data_ptr() + offset):
            raise ValueError("Unexpected index K layout")
    return first.as_strided((n, 128, 72), (9216, 72, 1))


@functools.cache
def constants(cs):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Missing BF16 rotary warmup")
    if os.getenv("M31_V23_FUSED_QKV_INSERT", "1") != "0":
        m31_qkv_fused_pkg.host.warmup_sglang(cs.device)
    if os.getenv("M31_V7_WR3", "1") != "0":
        m31_wr3_kernel.get_scratch(cs.device)
        m31_wr3_kernel.compile_ks4_qkv()
        m31_wr3_kernel.compile_neon_writer_v3(q_hpw=2, nw=2, vec_kv_store=True, kv_first=True)
    return cs.to(BF), torch.ones(1, device=cs.device, dtype=torch.float32)


def try_prepare(attn, x, pos, batch):
    if not _ENABLE:
        return None
    if isinstance(x, AkrQkvInput):
        n = x.rows
    elif isinstance(x, torch.Tensor) and x.ndim == 2 and x.dtype == BF:
        n = x.shape[0]
    else:
        return None
    if n < 1:
        return None
    lid = attn.attn.layer_id
    if lid not in range(0, 60):
        return None
    if not (
        batch.forward_mode.is_target_verify()
        and attn._can_use_rocm_sparse_qk_index_norm_rope_static
        and attn.disable_index_value and not attn._enable_hisparse
        and not attn._combined_qknorm_ok and not attn._use_fused_qknorm_rope
        and (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads) == (16, 1, 1)
        and attn.head_dim == attn.idx_head_dim == 128 and attn.rotary_dim == 64
        and attn.rotary_emb.is_neox_style
        and all(s in (None, 1.0) for s in (
            attn.attn.k_scale_float, attn.attn.v_scale_float, attn.attn.idx_k_scale_float
        ))
        and envs.SGLANG_MINIMAX_M3_AMD_AKR_NORM_ROPE.get()
    ):
        return None
    pool = attn._get_sparse_kv_pool()
    if not isinstance(pool, MiniMaxM3Nvfp4KVPool):
        return None
    backend = get_forward_context().attn_backend.sparse
    if getattr(backend, "_verify_indexer", None) is None or backend.use_dense_sparse_decode:
        return None
    proj = attn._fused_qkv_index
    device = proj.weight.device
    slots = batch.out_cache_loc
    weights = (attn.q_norm.weight, attn.k_norm.weight, attn.index_q_norm.weight, attn.index_k_norm.weight)
    cs = attn.rotary_emb.cos_sin_cache
    if not (
        slots is not None and pos.shape == slots.shape == (n,)
        and pos.dtype in (torch.int32, torch.int64) and slots.dtype in (torch.int32, torch.int64)
        and cs.ndim == 2 and cs.shape[1] == 64 and cs.dtype in (torch.float32, BF)
        and all(w.shape == (128,) and w.dtype == BF for w in weights)
        and all(t.device == device and t.is_contiguous() for t in (*weights, cs, pos, slots))
        and tuple(proj.logical_widths) == (2304, 256)
    ):
        return None
    ck, cv, ci = nvfp4_layer_caches(pool, lid)
    main = pages(ck, cv)
    if main.device != device:
        return None
    index = index_pages(ci, main)
    trig, unit = constants(cs)
    slots64 = slots if slots.dtype == torch.int64 else slots.to(torch.int64)
    pos64 = pos if pos.dtype == torch.int64 else pos.to(torch.int64)
    iq = torch.empty((n, 128), device=device, dtype=torch.float8_e4m3fn)
    if (
        os.getenv("M31_V23_FUSED_QKV_INSERT", "1") != "0"
        and isinstance(x, AkrQkvInput)
        and 1 <= n <= 1152
        and x.codes.shape[0] >= 16
        and x.codes.is_contiguous() and x.scales.is_contiguous()
        and proj.weight.shape == (2560, 6144)
        and proj.weight_scale_inv.shape == (2560, 192)
        and proj.weight.is_contiguous() and proj.weight_scale_inv.is_contiguous()
        and proj.weight.dtype == torch.float8_e4m3fn
        and proj.weight_scale_inv.dtype == torch.uint8
        and proj.weight.device == proj.weight_scale_inv.device == device
        and attn.q_norm.variance_epsilon >= 2.0**-126
    ):
        q = torch.empty((n, 2048), dtype=BF, device=device)
        ins_fused = (*weights, trig, pos64, slots64, slots64, main, index, unit, unit, q, iq)
        if m31_qkv_fused_pkg.host.mxfp8_qkv_norm_rope_nvfp4_insert_sglang(
            x.codes, x.scales, proj.weight, proj.weight_scale_inv, n, ins_fused, attn.q_norm.variance_epsilon
        ):
            attn._mark_sparse_kv_cached_by_fusion(batch, lid)
            if lid == 1 and ("fused", n) not in _LOGGED:
                _LOGGED.add(("fused", n))
                logger.info("M31_V23_FUSED_QKV_INSERT active rows=%d", n)
            dummy = torch.empty((n, 128), dtype=BF, device=device)
            return q, dummy, dummy, iq, dummy
    slab = torch.empty(n * 2432, dtype=BF, device=device)
    q = slab[:n * 2048].view(n, 2048)
    k, v, ik = slab[n * 2048:].view(3, n, 128).unbind(0)
    use_wr3 = os.getenv("M31_V7_WR3", "1") != "0"
    _ks4_min_rows = ((n + 63) // 64) * 64
    _used_ks4 = False
    if (
        use_wr3
        and os.getenv("M31_V8_WR3_KS4", "0") != "0"
        and isinstance(x, AkrQkvInput)
        and n in (240, 256)
        and x.codes.shape[0] >= _ks4_min_rows
        and x.codes.is_contiguous() and x.scales.is_contiguous()
        and proj.weight.shape == (2560, 6144)
        and proj.weight_scale_inv.shape == (2560, 192)
        and proj.weight.is_contiguous() and proj.weight_scale_inv.is_contiguous()
        and proj.weight.element_size() == 1 and proj.weight_scale_inv.element_size() == 1
        and proj.weight.device == proj.weight_scale_inv.device == device
        and device in m31_wr3_kernel._CNT_CACHE
    ):
        raw = m31_wr3_kernel.run_ks4_qkv(x.codes, x.scales, proj.weight, proj.weight_scale_inv, n)
        _used_ks4 = True
    else:
        raw = attn.fused_qkv_index_proj(x)
    if raw.shape != (n, 2560) or raw.dtype != BF or not raw.is_contiguous():
        raise RuntimeError("Expected contiguous BF16 projection")
    if use_wr3:
        m31_wr3_kernel.run_neon_writer_v3(
            raw, (*weights, trig, pos64, slots64, slots64, main, index, unit, unit, q, iq),
            attn.q_norm.variance_epsilon,
            q_hpw=2, nw=2, vec_kv_store=True, kv_first=True,
        )
    else:
        m31_live_kernel._reduce(
            raw, (*weights, trig, pos64, slots64, slots64, main, index, unit, unit, q, iq),
            attn.q_norm.variance_epsilon,
        )
    attn._mark_sparse_kv_cached_by_fusion(batch, lid)
    if lid == 1 and n not in _LOGGED:
        _LOGGED.add(n)
        logger.info("M31_V8_QKV_WRITER active rows=%d wr3=%s ks4=%s", n, use_wr3, _used_ks4)
    return q, k, v, iq, ik
