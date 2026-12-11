"""Wave 3A DEP16 K2: Fused MLA q_a/kv_a RMSNorm + k_pe RoPE + Direct FP8 KV Scatter.

Pure-Triton kernel (zero inline PTX, SM90/SM100/SM107 portable) gated by
``SGLANG_DEP16_K2_KVSTORE_FUSE=1``.

Replaces the separate ``mla_qkv_a_rmsnorm`` + ``store_mla`` (`set_mla_kv_buffer_triton`)
launches on every Full-FP8 TRT-LLM MLA layer (all 78 main + 7 draft = 85 layers per step):
  - Program (row, 0): Q_a RMSNorm (2048 cols) -> ``q_out[row, :]`` (BF16).
  - Program (row, 1): KV_a RMSNorm (512 cols) -> ``k_nope_out[row, :]`` (BF16)
                      + FP8 scatter to ``kv_buf[loc[row], 0:512]``,
                      AND k_pe RoPE (64 cols, NeoX or interleaved)
                      + FP8 scatter to ``kv_buf[loc[row], 512:576]``.

Supports BOTH:
  - 2D BF16 projection output ``[M, 2624]`` (``SPLIT_K == 0``), and
  - 3D FP32 TGV split-K partials ``[SPLIT_K, M, 2624]`` (``SPLIT_K >= 1``), summing
    partials in index order and rounding once to BF16 identically to stock
    ``mla_qkv_a_rmsnorm``, so K2 engages for BOTH low-M warp routes (M <= 32)
    AND wide-M TGV split-K verify batches (M > 32, e.g. cap=5..15).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from sglang.kernels.jit.utils import is_arch_support_pdl
except Exception:  # pragma: no cover - CPU-only import fallback

    def is_arch_support_pdl() -> bool:
        return False


logger = logging.getLogger(__name__)

_KVSTORE_FUSE_ENABLED: Optional[bool] = None
_LOGGED_ENGAGED: set[str] = set()


def kvstore_fuse_enabled() -> bool:
    """Return True when SGLANG_DEP16_K2_KVSTORE_FUSE is enabled."""
    global _KVSTORE_FUSE_ENABLED
    if _KVSTORE_FUSE_ENABLED is None:
        val = os.environ.get("SGLANG_DEP16_K2_KVSTORE_FUSE", "0").strip().lower()
        _KVSTORE_FUSE_ENABLED = val in ("1", "true", "yes", "on")
    return _KVSTORE_FUSE_ENABLED


def _reset_env_cache_for_test() -> None:
    """Reset cached env flag (for unit tests only)."""
    global _KVSTORE_FUSE_ENABLED
    _KVSTORE_FUSE_ENABLED = None


@triton.jit
def _dep16_mla_qkv_a_rmsnorm_kvstore_kernel(
    src_ptr,            # [M, 2624] bf16 (SPLIT_K==0) or [SPLIT_K, M, 2624] fp32 (SPLIT_K>0)
    latent_kv_out_ptr,  # [M, 576] bf16 (written only when SPLIT_K > 0)
    q_out_ptr,          # [M, 2048] bf16
    k_nope_out_ptr,     # [M, 512] bf16
    kv_buf_ptr,         # [N_slots, 1, 576] float8_e4m3fn
    loc_ptr,            # [M] int32/int64
    pos_ptr,            # [M] int32/int64
    cos_sin_ptr,        # [max_pos, 64] fp32 (cos=[0:32], sin=[32:64])
    q_weight_ptr,       # [2048] bf16
    kv_weight_ptr,      # [512] bf16
    src_row_stride,
    src_split_stride,
    kv_buf_row_stride,
    cos_sin_row_stride,
    q_eps,
    kv_eps,
    IS_NEOX: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)  # 0 = Q (2048), 1 = KV (512) + KPE RoPE (64) + FP8 KV scatter

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if part == 0:
        q_offs = tl.arange(0, 2048)
        base = src_ptr + row * src_row_stride + q_offs
        if SPLIT_K == 0:
            q_bf16 = tl.load(base)
        else:
            acc = tl.load(base).to(tl.float32)
            for s in tl.static_range(1, SPLIT_K):
                acc += tl.load(base + s * src_split_stride).to(tl.float32)
            q_bf16 = acc.to(tl.bfloat16)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

        q_f32 = q_bf16.to(tl.float32)
        q_rstd = tl.math.rsqrt(tl.sum(q_f32 * q_f32, axis=0) / 2048.0 + q_eps)
        q_w = tl.load(q_weight_ptr + q_offs).to(tl.float32)
        # Match stock mla_qkv_a_rmsnorm.py: (xf * w * rstd) rounds once.
        tl.store(q_out_ptr + row * 2048 + q_offs, (q_f32 * q_w * q_rstd).to(tl.bfloat16))
    else:
        kv_offs = tl.arange(0, 512)
        half = tl.arange(0, 32)
        kv_base = src_ptr + row * src_row_stride + 2048 + kv_offs
        if IS_NEOX:
            kpe1_offs = 2560 + half
            kpe2_offs = 2560 + 32 + half
        else:
            kpe1_offs = 2560 + 2 * half
            kpe2_offs = 2560 + 2 * half + 1

        kpe1_base = src_ptr + row * src_row_stride + kpe1_offs
        kpe2_base = src_ptr + row * src_row_stride + kpe2_offs

        if SPLIT_K == 0:
            kv_bf16 = tl.load(kv_base)
            kpe1_bf16 = tl.load(kpe1_base)
            kpe2_bf16 = tl.load(kpe2_base)
        else:
            kv_acc = tl.load(kv_base).to(tl.float32)
            kpe1_acc = tl.load(kpe1_base).to(tl.float32)
            kpe2_acc = tl.load(kpe2_base).to(tl.float32)
            for s in tl.static_range(1, SPLIT_K):
                kv_acc += tl.load(kv_base + s * src_split_stride).to(tl.float32)
                kpe1_acc += tl.load(kpe1_base + s * src_split_stride).to(tl.float32)
                kpe2_acc += tl.load(kpe2_base + s * src_split_stride).to(tl.float32)
            kv_bf16 = kv_acc.to(tl.bfloat16)
            kpe1_bf16 = kpe1_acc.to(tl.bfloat16)
            kpe2_bf16 = kpe2_acc.to(tl.bfloat16)
            # Materialize latent[:, 2048:2624] for downstream consumers expecting kv_a.
            lkv_base = latent_kv_out_ptr + row * 576
            tl.store(lkv_base + kv_offs, kv_bf16)
            tl.store(lkv_base + (kpe1_offs - 2048), kpe1_bf16)
            tl.store(lkv_base + (kpe2_offs - 2048), kpe2_bf16)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

        # 1. KV_a RMSNorm (512 cols) -> BF16 k_nope_out + direct FP8 KV cache scatter.
        kv_f32 = kv_bf16.to(tl.float32)
        kv_rstd = tl.math.rsqrt(tl.sum(kv_f32 * kv_f32, axis=0) / 512.0 + kv_eps)
        kv_w = tl.load(kv_weight_ptr + kv_offs).to(tl.float32)
        kv_norm_bf16 = (kv_f32 * kv_w * kv_rstd).to(tl.bfloat16)
        tl.store(k_nope_out_ptr + row * 512 + kv_offs, kv_norm_bf16)

        slot = tl.load(loc_ptr + row).to(tl.int64)
        slot_valid = slot >= 0
        kv_dst_base = kv_buf_ptr + slot * kv_buf_row_stride
        tl.store(
            kv_dst_base + kv_offs,
            kv_norm_bf16.to(tl.float8e4nv),
            mask=slot_valid,
        )

        # 2. k_pe RoPE (64 cols) -> direct FP8 KV cache scatter.
        pos = tl.load(pos_ptr + row).to(tl.int64)
        cs_base = cos_sin_ptr + pos * cos_sin_row_stride
        c = tl.load(cs_base + half).to(tl.float32)
        s = tl.load(cs_base + 32 + half).to(tl.float32)

        x1 = kpe1_bf16.to(tl.float32)
        x2 = kpe2_bf16.to(tl.float32)
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s

        tl.store(
            kv_dst_base + 512 + (kpe1_offs - 2560),
            r1.to(tl.float8e4nv),
            mask=slot_valid,
        )
        tl.store(
            kv_dst_base + 512 + (kpe2_offs - 2560),
            r2.to(tl.float8e4nv),
            mask=slot_valid,
        )


def fused_mla_qkv_a_rmsnorm_kvstore(
    src: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
    kv_weight: torch.Tensor,
    kv_eps: float,
    kv_buf: torch.Tensor,
    loc: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    *,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused q_a_norm + kv_a_norm + k_pe RoPE + direct FP8 KV scatter.

    Args:
        src: Either 2D BF16 ``[M, 2624]`` (unit column stride) or 3D FP32 contiguous
            split-K partials ``[SPLIT_K, M, 2624]``.
        q_weight: ``[2048]`` BF16 RMSNorm weight for Q_a.
        q_eps: RMSNorm epsilon for Q_a.
        kv_weight: ``[512]`` BF16 RMSNorm weight for KV_a.
        kv_eps: RMSNorm epsilon for KV_a.
        kv_buf: Layer FP8 KV buffer with ``shape[-1] == 576``, ``dtype == float8_e4m3fn``.
        loc: ``[>=M]`` contiguous KV slot indices.
        positions: ``[>=M]`` contiguous token positions.
        cos_sin_cache: ``[max_pos, 64]`` FP32 cos/sin cache.
        is_neox: True for NeoX half-split RoPE, False for interleaved RoPE.
        pdl: Optional explicit PDL toggle (defaults to ``is_arch_support_pdl()``).

    Returns:
        ``(q_out, k_nope_out, kv_a_latent)`` matching ``fused_qkv_a_rmsnorm``.
    """
    if src.ndim == 3:
        split_k, num_tokens, width = src.shape
        assert src.dtype == torch.float32 and src.is_contiguous() and width == 2624
        src_row_stride = width
        src_split_stride = num_tokens * width
        latent_kv_out = torch.empty(
            (num_tokens, 576), dtype=torch.bfloat16, device=src.device
        )
        kv_a_ret = latent_kv_out
    else:
        split_k = 0
        num_tokens, width = src.shape
        assert src.dtype == torch.bfloat16 and src.stride(1) == 1 and width == 2624
        src_row_stride = src.stride(0)
        src_split_stride = 0
        latent_kv_out = src  # unused when SPLIT_K == 0
        kv_a_ret = src[:, 2048:]

    q_out = torch.empty((num_tokens, 2048), dtype=torch.bfloat16, device=src.device)
    k_nope_out = torch.empty((num_tokens, 512), dtype=torch.bfloat16, device=src.device)
    if num_tokens == 0:
        return q_out, k_nope_out, kv_a_ret

    use_pdl = is_arch_support_pdl() if pdl is None else bool(pdl)
    _dep16_mla_qkv_a_rmsnorm_kvstore_kernel[(num_tokens, 2)](
        src,
        latent_kv_out,
        q_out,
        k_nope_out,
        kv_buf,
        loc,
        positions,
        cos_sin_cache,
        q_weight,
        kv_weight,
        src_row_stride,
        src_split_stride,
        kv_buf.stride(0),
        cos_sin_cache.stride(0),
        q_eps,
        kv_eps,
        IS_NEOX=is_neox,
        SPLIT_K=split_k,
        USE_PDL=use_pdl,
        num_warps=4,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return q_out, k_nope_out, kv_a_ret


def _get_kv_store_params(
    attn, forward_batch, num_tokens: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]]:
    """Extract (kv_buf, loc, cos_sin_cache, is_neox) if safe for direct FP8 KV scatter."""
    if not kvstore_fuse_enabled():
        return None
    if not (0 < num_tokens <= 512):
        return None
    if getattr(attn, "rotary_emb", None) is None:
        return None
    if not attn._fuse_rope_for_trtllm_mla(forward_batch):
        return None
    if getattr(forward_batch, "attn_cp_metadata", None) is not None:
        return None
    if getattr(attn, "is_cross_attention", False):
        return None
    if (
        getattr(attn, "q_lora_rank", 0) != 2048
        or getattr(attn, "kv_lora_rank", 0) != 512
        or getattr(attn, "qk_rope_head_dim", 0) != 64
    ):
        return None

    attn_mqa = getattr(attn, "attn_mqa", None)
    if attn_mqa is None or getattr(attn_mqa, "is_cross_attention", False):
        return None

    backend = getattr(forward_batch, "attn_backend", None)
    if backend is None:
        return None
    if getattr(backend, "d_nvfp4_trtrow", False):
        return None
    if getattr(backend, "kv_cache_dtype", None) != torch.float8_e4m3fn:
        return None

    layer_id = attn_mqa.layer_id
    kv_layers = getattr(backend, "kv_layers", None)
    kv_buf = None
    if kv_layers is not None:
        layer_route = kv_layers.layer(layer_id)
        if not getattr(layer_route, "plain", False):
            # Non-plain routed pools (e.g. unified/SWA/translated loc) fall back cleanly.
            return None
        pool = getattr(layer_route, "view", None)
        if pool is not None:
            if getattr(pool, "dsa_kv_cache_store_fp8", False):
                return None
            if getattr(pool, "_write_loc_dcp_span", 1) != 1:
                return None
        kv_buf = kv_layers.read(layer_id).key()
    else:
        pool = getattr(forward_batch, "token_to_kv_pool", None)
        if pool is None:
            return None
        if getattr(pool, "dsa_kv_cache_store_fp8", False):
            return None
        if getattr(pool, "_write_loc_dcp_span", 1) != 1:
            return None
        kv_buf = pool.get_key_buffer(layer_id)

    if (
        not isinstance(kv_buf, torch.Tensor)
        or kv_buf.dtype != torch.float8_e4m3fn
        or kv_buf.shape[-1] != 576
        or kv_buf.stride(-1) != 1
    ):
        return None

    loc = getattr(forward_batch, "out_cache_loc", None)
    if loc is None or not loc.is_contiguous() or loc.shape[0] < num_tokens:
        return None

    cos_sin_cache = getattr(attn.rotary_emb, "cos_sin_cache", None)
    if (
        cos_sin_cache is None
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.shape[-1] != 64
        or cos_sin_cache.stride(-1) != 1
    ):
        return None

    is_neox = bool(getattr(attn.rotary_emb, "is_neox_style", False))
    return kv_buf, loc, cos_sin_cache, is_neox


def try_dep16_standalone_norm_kvstore(
    attn,
    src: torch.Tensor,
    forward_batch,
    positions: Optional[torch.Tensor],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Standalone K2 fused q_a/kv_a RMSNorm + k_pe RoPE + direct FP8 KV scatter.

    Called from ``fused_qkv_a_norm.fused_qkv_a_rmsnorm`` for both 2D BF16
    ``[M, 2624]`` and 3D FP32 split-K partials ``[SPLIT_K, M, 2624]``.
    Sets ``attn._kv_cache_saved_early = True`` on success so downstream
    ``forward_absorb_core`` and ``_verify_qprep_on_side_stream`` skip ``store_mla``.
    """
    if not kvstore_fuse_enabled():
        return None
    if positions is None or not positions.is_contiguous():
        return None

    if src.ndim == 2:
        if src.dtype != torch.bfloat16 or src.shape[1] != 2624 or src.stride(1) != 1:
            return None
        num_tokens = src.shape[0]
        mode_tag = "2d_bf16"
    elif src.ndim == 3:
        if (
            src.dtype != torch.float32
            or not src.is_contiguous()
            or src.shape[2] != 2624
            or not (1 <= src.shape[0] <= 16)
        ):
            return None
        num_tokens = src.shape[1]
        mode_tag = f"3d_splitk{src.shape[0]}"
    else:
        return None

    if positions.shape[0] < num_tokens:
        return None

    params = _get_kv_store_params(attn, forward_batch, num_tokens)
    if params is None:
        return None

    kv_buf, loc, cos_sin_cache, is_neox = params

    q_out, k_nope_out, kv_a_ret = fused_mla_qkv_a_rmsnorm_kvstore(
        src=src,
        q_weight=attn.q_a_layernorm.weight,
        q_eps=attn.q_a_layernorm.variance_epsilon,
        kv_weight=attn.kv_a_layernorm.weight,
        kv_eps=attn.kv_a_layernorm.variance_epsilon,
        kv_buf=kv_buf,
        loc=loc,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        is_neox=is_neox,
    )

    attn._kv_cache_saved_early = True
    if mode_tag not in _LOGGED_ENGAGED:
        _LOGGED_ENGAGED.add(mode_tag)
        logger.info(
            "DEP16_K2_KVSTORE_FUSE engaged mode=%s M=%d is_neox=%s",
            mode_tag,
            num_tokens,
            is_neox,
        )
    return q_out, k_nope_out, kv_a_ret
