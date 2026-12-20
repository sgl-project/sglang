# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V6 Neon FlyDSL sparse decode adapter (single-chunk frozen + multi-chunk hardened fused)."""
import os
import torch
from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
fast = _require_amd_op("attention.minimax_m31.nvfp4.sparse_decode_frozen")

_ENABLE = os.getenv("M31_V1_SPARSE", "1") != "0"
_ENABLE_MULTI = os.getenv("M31_V5B_SPARSE_MULTI", "1") != "0"
_CLAMP16 = os.getenv("M31_V5B_SPARSE_MULTI_CLAMP16", "1") != "0"
_S2_384 = os.getenv("M31_V17_SPARSE_S2_384", "0") != "0"
_ENABLE_Q2 = os.getenv("M31_V168_SPARSE_Q2", "0") != "0"
_Q2_MIN = int(os.getenv("M31_V168_SPARSE_Q2_MIN", "256"))
_ENABLE_FP8 = os.getenv("M31_V26_SPARSE_FP8", "1") != "0"
_FP8_MIN = int(os.getenv("M31_V26_SPARSE_FP8_MIN", "257"))
_FP8_MOD = None
_ENABLE_PROLOGUE = os.getenv("M31_V19_PROLOGUE_SELECT16", "1") != "0"
_CACHE = None    # (orig_lens, orig_ids, lens_i32, ids_i32) during a single graph capture
_SCRATCH_CACHE: dict = {}  # ((n, splits, device), (part, cnt)) reused across all 60 layers of one capture


def can_use_prologue_select(q, k_cache, v_cache, block_size: int, out_quant: str = "") -> bool:
    if not (_ENABLE and _ENABLE_MULTI and _ENABLE_PROLOGUE):
        return False
    n = q.shape[0]
    if n not in (8, 16) or block_size != 128 or not fast.is_contiguous_slab(k_cache, v_cache):
        return False
    return (
        q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[1] == 16
        and q.shape[2] == 128
        and q.stride(2) == 1
        and q.stride(0) % 2 == 0
        and q.stride(1) % 2 == 0
        and q.data_ptr() % 4 == 0
        and k_cache.num_heads == 1
        and v_cache.num_heads == 1
        and k_cache.page_size % 128 == 0
        and k_cache.payload.stride() == v_cache.payload.stride()
        and k_cache.scales.stride() == v_cache.scales.stride()
        and out_quant in ("", "mxfp8_o")
    )


def reset_cache():
    global _CACHE, _SCRATCH
    _CACHE = None
    _SCRATCH_CACHE: dict = {}


def _int32_meta(lens, ids):
    global _CACHE
    if torch.cuda.is_current_stream_capturing():
        if _CACHE is not None and _CACHE[0] is lens and _CACHE[1] is ids:
            return _CACHE[2], _CACHE[3]
        li = lens if (lens.dtype == torch.int32 and lens.is_contiguous()) else lens.int().contiguous()
        ii = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.int().contiguous()
        _CACHE = (lens, ids, li, ii)
        return li, ii
    li = lens if (lens.dtype == torch.int32 and lens.is_contiguous()) else lens.int().contiguous()
    ii = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.int().contiguous()
    return li, ii


def try_launch(q, k_cache, v_cache, req_to_token, seq_lens, slot_ids, block_size,
               topk_idx, sm_scale, v_scale, out_quant, num_topk_chunks):
    global _SCRATCH_CACHE
    if not _ENABLE:
        return None
    if num_topk_chunks != 1:
        if not _ENABLE_MULTI:
            return None
        if num_topk_chunks not in (2, 4, 8) and not (_CLAMP16 and num_topk_chunks == 16):
            return None
    n = q.shape[0]
    if not (
        fast.is_contiguous_slab(k_cache, v_cache)
        and fast.can_use_neon_sparse_decode(q, k_cache, v_cache, topk_idx, block_size, out_quant)
        and req_to_token.dtype == topk_idx.dtype == torch.int32
        and req_to_token.stride(1) == 1
        and topk_idx.shape[:2] == (1, n)
        and seq_lens.numel() == slot_ids.numel() == n
        and seq_lens.dtype in (torch.int32, torch.int64)
        and slot_ids.dtype in (torch.int32, torch.int64)
        and req_to_token.device == q.device == topk_idx.device == seq_lens.device == slot_ids.device
    ):
        return None
    li, ii = _int32_meta(seq_lens, slot_ids)
    if num_topk_chunks == 1 and _ENABLE_FP8 and n >= _FP8_MIN:
        global _FP8_MOD
        if _FP8_MOD is None:
            _FP8_MOD = _require_amd_op("attention.minimax_m31.nvfp4.sparse_decode_fp8")
        return _FP8_MOD.flash_decode_nvfp4_fp8(
            q, k_cache, v_cache, req_to_token, li, ii, block_size, topk_idx, sm_scale, v_scale, out_quant
        )
    if num_topk_chunks == 1 and _ENABLE_Q2 and n >= _Q2_MIN and topk_idx.shape[2] <= 32 and fast.is_contiguous_slab(k_cache, v_cache):
        return fast.flash_decode_nvfp4_neon_q2(
            q, k_cache, v_cache, req_to_token, li, ii, block_size, topk_idx, sm_scale, v_scale, out_quant
        )
    if num_topk_chunks == 1 and not (_S2_384 and _ENABLE_MULTI and n in (256, 384)):
        return fast.flash_decode_nvfp4_neon(
            q, k_cache, v_cache, req_to_token, li, ii, block_size, topk_idx, sm_scale, v_scale, out_quant
        )
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    fused = _require_amd_op("attention.minimax_m31.nvfp4.sparse_decode_fused")
    splits = 2 if num_topk_chunks == 1 else min(8, num_topk_chunks)
    key = (n, splits, q.device)
    sb = _SCRATCH_CACHE.get(key)
    if sb is None:
        sb = fused.alloc_fused_scratch(n, splits, q.device)
        _SCRATCH_CACHE[key] = sb
    prologue = getattr(topk_idx, "_m31_prologue", None)
    if prologue is not None:
        index_score, final_seq_lens, index_max_seq_len = prologue
        return fused.flash_decode_nvfp4_fused(
            q, k_cache, v_cache, req_to_token, li, ii, block_size, topk_idx,
            sm_scale, v_scale, out_quant, scratch_bufs=sb, splits=splits,
            index_score=index_score, final_seq_lens=final_seq_lens,
            index_max_seq_len=index_max_seq_len,
        )
    return fused.flash_decode_nvfp4_fused(
        q, k_cache, v_cache, req_to_token, li, ii, block_size, topk_idx,
        sm_scale, v_scale, out_quant, scratch_bufs=sb, splits=splits,
    )
