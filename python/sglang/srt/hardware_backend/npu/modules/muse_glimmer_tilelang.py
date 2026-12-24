# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 (arch35) TileLang-Ascend Muse Glimmer & DFlash dispatch shim.

Thin lazy dispatch wrapper over ``sgl_kernel_npu.operators.speculative.muse_glimmer``.
On non-arch35 NPUs (Atlas A2/A3 / 910B), CUDA, ROCm, CPU, or when
``sgl_kernel_npu`` does not ship the Muse Glimmer TileLang operators (or
``SGL_NPU_DISABLE_TILELANG=1``), every entrypoint is an immediate no-op
returning ``None`` (or ``False`` for ``fused_draft_kv_knorm_rope_store``) with
zero TileLang import side effects so callers transparently fall back to native
PyTorch / CANN paths.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch


def _is_arch35_npu() -> bool:
    try:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return bool(is_npu_arch35())
    except Exception:
        return False


def _load_muse_glimmer_ops():
    """Return ``sgl_kernel_npu.operators.speculative.muse_glimmer`` or ``None``."""
    try:
        from sgl_kernel_npu.operators.speculative import muse_glimmer as ops

        return ops
    except Exception:
        return None


@lru_cache(None)
def is_tilelang_available() -> bool:
    """Return True on Ascend 950 (arch35) when sgl-kernel-npu TileLang ops are ready."""
    if not _is_arch35_npu():
        return False
    ops = _load_muse_glimmer_ops()
    if ops is None:
        return False
    try:
        return bool(ops.is_muse_glimmer_tilelang_available())
    except Exception:
        return False


def _get_ops_if_available():
    if not is_tilelang_available():
        return None
    return _load_muse_glimmer_ops()


def fused_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE + paged KV scatter."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_split_qkv_qknorm_rope_kvcache(
        qkv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        k_cache,
        v_cache,
        kv_loc,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        q_chunks=q_chunks,
        impl="tilelang",
    )


def fused_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE -> ``(Q, K, V)``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_split_qkv_qknorm_rope(
        qkv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        q_chunks=q_chunks,
        impl="tilelang",
    )


def fused_sigmoid_mul_mx_quant(
    x: torch.Tensor,
    gate_src: torch.Tensor,
    gate_offset: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_sigmoid_mul_mx_quant(
        x, gate_src, gate_offset=gate_offset, impl="tilelang"
    )


def fused_postnorm_add_prenorm_mxquant(
    delta: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Fused ``res_new = res + rmsnorm(delta, w_post)`` + ``mx_quant(rmsnorm(res_new, w_pre))``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_postnorm_add_prenorm_mxquant(
        delta, residual, w_post, w_pre, eps_post, eps_pre, impl="tilelang"
    )


def tilelang_dflash_grouped_conv(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side: int,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[torch.Tensor]:
    """TileLang T.SimdVF 2-tap grouped conv reading contiguous ``coef_all [R, 4, G]``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.tilelang_dflash_grouped_conv(
        hidden_states,
        coef_all,
        base,
        side,
        block_size,
        group_size,
        taps,
        impl="tilelang",
    )


def fused_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float],
    softcap: float,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused BF16-rounded logit scale + FP32 tanh softcap over ``logits[:, :valid_vocab]``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_scale_softcap_to_fp32(
        logits, valid_vocab, logit_scale, softcap, out=out, impl="tilelang"
    )


def fused_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Direct BF16 row argmax over ``logits[:, :valid_vocab]`` returning int64 ``[R]``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_bf16_argmax(
        logits,
        valid_vocab,
        logit_scale=logit_scale,
        softcap=softcap,
        impl="tilelang",
    )


def fused_bf16_topk16(
    logits: torch.Tensor,
    k: int,
    valid_vocab: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass NaN-safe BF16 exact top-16 over ``logits[:, :valid_vocab]``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_bf16_topk16(logits, k, valid_vocab, impl="tilelang")


def fused_draft_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE -> ``(Q, K, V)``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_draft_split_qkv_qknorm_rope(
        qkv,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        impl="tilelang",
    )


def fused_draft_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[torch.Tensor]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE + direct KV cache scatter."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_draft_split_qkv_qknorm_rope_kvcache(
        qkv,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        k_cache,
        v_cache,
        kv_loc,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        impl="tilelang",
    )


def fused_dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused DFlash grouped-conv finish + residual add + RMSNorm -> ``(norm_out, res_out)``."""
    ops = _get_ops_if_available()
    if ops is None:
        return None
    return ops.fused_dflash_conv_finish_add_rmsnorm(
        hidden_states,
        coef_all,
        base,
        residual,
        norm_weight,
        eps,
        block_size,
        group_size,
        taps,
        impl="tilelang",
    )


def fused_draft_kv_knorm_rope_store(
    kv_all: torch.Tensor,
    col_offset: int,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Fused draft KV slice + weighted K-RMSNorm + NeoX RoPE + direct KV cache store."""
    ops = _get_ops_if_available()
    if ops is None:
        return False
    return bool(
        ops.fused_draft_kv_knorm_rope_store(
            kv_all,
            col_offset,
            positions,
            cos_sin_cache,
            k_weight,
            k_cache,
            v_cache,
            cache_loc,
            num_kv_heads,
            head_dim,
            eps,
            commit_lens=commit_lens,
            block_size=block_size,
            impl="tilelang",
        )
    )


def fused_draft_kv_knorm_rope_store_all_layers(
    kv_all: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weights_stacked: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Single-launch fused 5-layer draft KV inject (K-RMSNorm + NeoX RoPE + KV Store)."""
    ops = _get_ops_if_available()
    fn = getattr(ops, "fused_draft_kv_knorm_rope_store_all_layers", None)
    if fn is None:
        return False
    return bool(
        fn(
            kv_all,
            positions,
            cos_sin_cache,
            k_weights_stacked,
            k_caches,
            v_caches,
            cache_loc,
            num_kv_heads,
            head_dim,
            eps,
            commit_lens=commit_lens,
            block_size=block_size,
            impl="tilelang",
        )
    )


def fused_dflash_selector_walk_and_confidence(
    *,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    hidden_proj: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    tokens_out: torch.Tensor,
    candidate_out: torch.Tensor,
    q_out: torch.Tensor,
    slope: Optional[torch.Tensor] = None,
    intercepts: Optional[torch.Tensor] = None,
    features_out: Optional[torch.Tensor] = None,
    confidence_out: Optional[torch.Tensor] = None,
) -> bool:
    """On-the-fly single-path CandidateSelector walk + online acceptance prediction."""
    ops = _get_ops_if_available()
    fn = getattr(ops, "fused_dflash_selector_walk_and_confidence", None)
    if fn is None:
        return False
    return bool(
        fn(
            predecessor_codebook=predecessor_codebook,
            successor_codebook=successor_codebook,
            hidden_proj=hidden_proj,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            anchor_token_ids=anchor_token_ids,
            uniforms=uniforms,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            tokens_out=tokens_out,
            candidate_out=candidate_out,
            q_out=q_out,
            slope=slope,
            intercepts=intercepts,
            features_out=features_out,
            confidence_out=confidence_out,
            impl="tilelang",
        )
    )


def fused_bf16_softcap_lse(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    row_max: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Single-pass streaming ``logsumexp(softcap(logits * scale) / temp)`` on BF16."""
    ops = _get_ops_if_available()
    fn = getattr(ops, "fused_bf16_softcap_lse", None)
    if fn is None:
        return None
    return fn(
        logits,
        temperatures,
        valid_vocab,
        logit_scale=logit_scale,
        softcap=softcap,
        row_max=row_max,
        impl="tilelang",
    )


def fused_dflash_sparse_chain_accept(
    *,
    topk_vals: torch.Tensor,
    topk_ids: torch.Tensor,
    full_lse: Optional[torch.Tensor],
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    coins: torch.Tensor,
    coins_final: torch.Tensor,
    starts: torch.Tensor,
    vlens: torch.Tensor,
    compact_mode: bool,
    need_top_p: bool,
    need_min_p: bool,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-launch fused sparse chain rejection sampling + residual bonus on NPU."""
    ops = _get_ops_if_available()
    fn = getattr(ops, "fused_dflash_sparse_chain_accept", None)
    if fn is None:
        return None
    return fn(
        topk_vals=topk_vals,
        topk_ids=topk_ids,
        full_lse=full_lse,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        coins=coins,
        coins_final=coins_final,
        starts=starts,
        vlens=vlens,
        compact_mode=compact_mode,
        need_top_p=need_top_p,
        need_min_p=need_min_p,
        logit_scale=logit_scale,
        softcap=softcap,
        impl="tilelang",
    )


__all__ = [
    "fused_bf16_argmax",
    "fused_bf16_softcap_lse",
    "fused_bf16_topk16",
    "fused_dflash_conv_finish_add_rmsnorm",
    "fused_dflash_selector_walk_and_confidence",
    "fused_dflash_sparse_chain_accept",
    "fused_draft_kv_knorm_rope_store",
    "fused_draft_kv_knorm_rope_store_all_layers",
    "fused_draft_split_qkv_qknorm_rope",
    "fused_draft_split_qkv_qknorm_rope_kvcache",
    "fused_postnorm_add_prenorm_mxquant",
    "fused_scale_softcap_to_fp32",
    "fused_sigmoid_mul_mx_quant",
    "fused_split_qkv_qknorm_rope",
    "fused_split_qkv_qknorm_rope_kvcache",
    "is_tilelang_available",
    "tilelang_dflash_grouped_conv",
]
