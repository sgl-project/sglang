"""Standalone Fused MLA qkv_a RMSNorm + k_pe RoPE + Unscaled FP8 KV Store for DEP/EP decode.

Opt-in environment variable (default OFF):
  - SGLANG_MLA_COMM_FUSION_DEP_KVSTORE : Standalone fused `q_a_norm` + `kv_a_norm` + `k_pe` RoPE +
                                         direct unscaled FP8 KV cache scatter, eliminating separate
                                         norm and `set_mla_kv_buffer` launches while preserving
                                         lossless BF16/FP32 activations and pure-BF16 draft layers.
"""
from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_LOGGED_KEYS: set = set()


def kvstore_fuse_enabled() -> bool:
    return os.environ.get("SGLANG_MLA_COMM_FUSION_DEP_KVSTORE", "0") == "1"


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED_KEYS:
        _LOGGED_KEYS.add(key)
        logger.info("[MLA-KVSTORE] " + msg, *args)


@triton.jit
def _dep_mla_qkv_a_rmsnorm_kvstore_kernel(
    src_ptr,
    src_row_stride,
    q_out_ptr,          # [M, 2048] bf16
    k_nope_out_ptr,     # [M, 512] bf16 (still returned for mla_quantize_and_rope_for_fp8 shape)
    q_w_ptr,
    kv_w_ptr,
    q_eps,
    kv_eps,
    pos_ptr,            # [M] int64/int32
    cos_sin_ptr,        # [max_pos, 64] (first 32 cos, next 32 sin)
    cos_sin_stride,
    max_pos,
    loc_ptr,            # [M] int64/int32 (token_to_kv_pool slot)
    kv_buf_ptr,         # [num_slots, 576] fp8_e4m3fn
    kv_buf_stride,
    num_kv_slots,
    reserved_skip_index,
    Q_DIM: tl.constexpr,          # 2048
    KV_DIM: tl.constexpr,         # 512
    KPE_DIM: tl.constexpr,        # 64
    IS_NEOX: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    row_base = src_ptr + row * src_row_stride

    if pid == 0:
        q_offs = tl.arange(0, Q_DIM)
        q_w = tl.load(q_w_ptr + q_offs).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        q_val = tl.load(row_base + q_offs)
        qf = q_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(qf * qf, axis=0) / Q_DIM + q_eps)
        tl.store(q_out_ptr + row * Q_DIM + q_offs, (qf * q_w * rstd).to(tl.bfloat16))
    else:
        kv_offs = tl.arange(0, KV_DIM)
        kv_w = tl.load(kv_w_ptr + kv_offs).to(tl.float32)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        safe_pos = tl.where((pos >= 0) & (pos < max_pos), pos, 0)
        loc = tl.load(loc_ptr + row).to(tl.int64)
        half_offs = tl.arange(0, KPE_DIM // 2)
        cos = tl.load(cos_sin_ptr + safe_pos * cos_sin_stride + half_offs).to(tl.float32)
        sin = tl.load(cos_sin_ptr + safe_pos * cos_sin_stride + (KPE_DIM // 2) + half_offs).to(tl.float32)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        kv_val = tl.load(row_base + Q_DIM + kv_offs)
        kvf = kv_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(kvf * kvf, axis=0) / KV_DIM + kv_eps)
        kv_norm_bf16 = (kvf * kv_w * rstd).to(tl.bfloat16)
        tl.store(k_nope_out_ptr + row * KV_DIM + kv_offs, kv_norm_bf16)

        kpe_base = row_base + Q_DIM + KV_DIM
        if IS_NEOX:
            x1 = tl.load(kpe_base + half_offs).to(tl.float32)
            x2 = tl.load(kpe_base + (KPE_DIM // 2) + half_offs).to(tl.float32)
        else:
            x1 = tl.load(kpe_base + half_offs * 2).to(tl.float32)
            x2 = tl.load(kpe_base + half_offs * 2 + 1).to(tl.float32)
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin

        is_valid = (loc != reserved_skip_index) & (loc >= 0) & (loc < num_kv_slots)
        safe_loc = tl.where(is_valid, loc, 0)
        dst_row = kv_buf_ptr + safe_loc * kv_buf_stride
        tl.store(dst_row + kv_offs, kv_norm_bf16.to(tl.float8e4nv), mask=is_valid)
        if IS_NEOX:
            tl.store(dst_row + KV_DIM + half_offs, r1.to(tl.float8e4nv), mask=is_valid)
            tl.store(dst_row + KV_DIM + (KPE_DIM // 2) + half_offs, r2.to(tl.float8e4nv), mask=is_valid)
        else:
            tl.store(dst_row + KV_DIM + half_offs * 2, r1.to(tl.float8e4nv), mask=is_valid)
            tl.store(dst_row + KV_DIM + half_offs * 2 + 1, r2.to(tl.float8e4nv), mask=is_valid)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def run_dep_standalone_norm_kvstore(
    src: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
    kv_weight: torch.Tensor,
    kv_eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    reserved_skip_index: int = 0,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone fused q_a_norm + kv_a_norm + k_pe RoPE + direct FP8 KV cache scatter."""
    num_tokens = src.shape[0]
    q_out = torch.empty((num_tokens, 2048), dtype=torch.bfloat16, device=src.device)
    k_nope_out = torch.empty((num_tokens, 512), dtype=torch.bfloat16, device=src.device)
    _dep_mla_qkv_a_rmsnorm_kvstore_kernel[(num_tokens, 2)](
        src,
        src.stride(0),
        q_out,
        k_nope_out,
        q_weight,
        kv_weight,
        float(q_eps),
        float(kv_eps),
        positions,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        cos_sin_cache.shape[0],
        loc,
        kv_buffer,
        kv_buffer.stride(0),
        kv_buffer.shape[0],
        int(reserved_skip_index),
        Q_DIM=2048,
        KV_DIM=512,
        KPE_DIM=64,
        IS_NEOX=is_neox,
        USE_PDL=use_pdl,
        num_warps=8,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return q_out, k_nope_out


def _get_kv_store_params(attn, forward_batch):
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = getattr(forward_batch, "attn_backend", None) or get_attn_backend()
    if getattr(backend, "kv_layers", None) is None:
        return None
    kv_buf = backend.kv_layers.read(attn.attn_mqa.layer_id).key()
    if kv_buf is None:
        return None
    if kv_buf.dtype == torch.uint8:
        kv_buf = kv_buf.view(torch.float8_e4m3fn)
    if kv_buf.dtype != torch.float8_e4m3fn:
        return None
    if kv_buf.shape[-1] != 576 or not kv_buf.is_contiguous():
        return None
    kv_2d = kv_buf.view(-1, 576)
    write_loc = KVWriteLoc.for_layer(forward_batch, attn.attn_mqa)
    loc = getattr(write_loc, "full_loc", None)
    if loc is None:
        loc = getattr(write_loc, "loc", None)
    if loc is None:
        return None
    return kv_2d, loc, 0


def try_standalone_dep_norm_kvstore(attn, src: torch.Tensor, forward_batch, positions: torch.Tensor):
    """Fuse q_a_norm + kv_a_norm + k_pe RoPE + unscaled FP8 KV store on DEP MLA layers."""
    if (
        not kvstore_fuse_enabled()
        or src.dtype != torch.bfloat16
        or src.ndim != 2
        or src.shape[1] != 2624
        or src.shape[0] <= 0
        or src.shape[0] > 512
        or attn.rotary_emb is None
        or not attn._fuse_rope_for_trtllm_mla(forward_batch)
        or forward_batch.attn_cp_metadata is not None
        or getattr(attn, "kv_lora_rank", 0) != 512
        or getattr(attn, "qk_rope_head_dim", 0) != 64
    ):
        return None
    kv_params = _get_kv_store_params(attn, forward_batch)
    if kv_params is None:
        return None
    kv_2d, loc, skip_idx = kv_params
    if positions.shape[0] < src.shape[0] or loc.shape[0] < src.shape[0] or kv_2d.shape[0] <= 0:
        return None

    q_norm, k_nope = run_dep_standalone_norm_kvstore(
        src,
        attn.q_a_layernorm.weight,
        float(attn.q_a_layernorm.variance_epsilon),
        attn.kv_a_layernorm.weight,
        float(attn.kv_a_layernorm.variance_epsilon),
        positions=positions,
        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
        is_neox=bool(attn.rotary_emb.is_neox_style),
        kv_buffer=kv_2d,
        loc=loc,
        reserved_skip_index=skip_idx,
        use_pdl=True,
    )
    attn._kv_cache_saved_early = True
    _log_once("dep_kvstore", "Standalone fused mla_qkv_a_rmsnorm + FP8 KV store engaged (M=%d)", src.shape[0])
    return q_norm, k_nope, src[..., 2048:]
