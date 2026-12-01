"""SAIL-specific FlashMLA ops.

Wraps the ``flash_mla`` library (SAIL) with the same signatures
expected by :mod:`sglang.srt.layers.attention.flashmla_backend`.

Exported symbols
----------------
get_mla_metadata
flash_mla_with_kvcache
flash_mla_sparse_fwd
flash_mla_sparse_quantized_fwd
flash_mla_sparse_quantized_decode_fwd
validate_sail_flashmla_sparse_q8
forward_sail_flashmla_sparse_q8_prefill
forward_sail_flashmla_sparse_q8_decode
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_nvtx import flashmla_kv_leaf_nvtx, in_sparse_range

try:
    import flash_mla as _flashmla
    from flash_mla import FlashMLASchedMeta

    _import_error = None
except Exception as _e:
    _flashmla = None
    _import_error = _e

_IMPORT_ERROR = ImportError(
    "Failed to import flash_mla for SAIL. "
    "Ensure the flash_mla package is installed in your SAIL environment."
)


# Add for nvtx profiling
SGLANG_PROFILE_NVTX = envs.SGLANG_PROFILE_NVTX.get()
SGLANG_PROFILE_NVTX_PRINT_SEQLEN = envs.SGLANG_PROFILE_NVTX_PRINT_SEQLEN.get()
if SGLANG_PROFILE_NVTX:
    try:
        from torch.cuda.nvtx import range_pop as th_nvtx_range_pop
        from torch.cuda.nvtx import range_push as th_nvtx_range_push
    except ImportError as e:
        SGLANG_PROFILE_NVTX = False
        SGLANG_PROFILE_NVTX_PRINT_SEQLEN = False


def get_mla_metadata(
    cache_seqlens: Optional[torch.Tensor] = None,
    num_q_tokens_per_head_k: Optional[int] = None,
    num_heads_k: Optional[int] = None,
    num_heads_q: Optional[int] = None,
    is_fp8_kvcache: bool = False,
    topk: Optional[int] = None,
    # Per-item kpool lengths for the scheduler metadata.
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return MLA tile scheduler metadata for SAIL.

    Delegates to ``flash_mla.get_mla_metadata``.

    Arguments mirror the framework FlashMLA interface. The SAIL vendor build
    returns a lazy scheduler object: actual per-query lengths reach the scheduler
    through the first flash_mla_with_kvcache call (topk_length).
    """
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error

    if cache_seqlens is None:
        return FlashMLASchedMeta(), None

    assert num_q_tokens_per_head_k is not None
    assert num_heads_k is not None

    if is_fp8_kvcache and topk is None:
        raise NotImplementedError(
            "FlashMLA dense FP8 get_mla_metadata is not supported on SAIL."
        )

    return _flashmla.get_mla_metadata(
        cache_seqlens,
        num_q_tokens_per_head_k,
        num_heads_k,
        num_heads_q=num_heads_q,
        is_fp8_kvcache=is_fp8_kvcache,
        topk=topk,
        topk_length=topk_length,
    )


@flashmla_kv_leaf_nvtx
def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor | FlashMLASchedMeta,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    descale_q: Optional[torch.Tensor] = None,
    descale_k: Optional[torch.Tensor] = None,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    kv_format: Optional[str] = None,
    *,
    use_legacy: bool = True,
    heads_per_group: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run FlashMLA decode attention on SAIL.

    Dense FP8 (``indices is None and q.element_size() == 1``) is not
    supported on SAIL and will raise ``NotImplementedError``.

    All other cases delegate to ``flash_mla.flash_mla_with_kvcache``.
    """
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error

    # The framework uses V32_NO_ROPE for zero-RoPE KV. The PPU library
    # derives its supported layout from the tensors, not this framework hint.
    if kv_format not in (None, "V32", "V32_NO_ROPE"):
        raise NotImplementedError(
            f"SAIL FlashMLA does not support explicit KV layout {kv_format!r}."
        )

    if heads_per_group:
        raise NotImplementedError(
            "SAIL FlashMLA does not support token packing (heads_per_group)."
        )

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    if indices is None and q.element_size() == 1:
        raise NotImplementedError(
            "FlashMLA dense FP8 with kvcache is not supported on SAIL."
        )

    nvtx_pushed = SGLANG_PROFILE_NVTX and not in_sparse_range()
    if nvtx_pushed:
        batch_size = len(cache_seqlens) if cache_seqlens is not None else q.shape[0]
        if q.dim() == 4:
            max_seqlen_q = q.shape[-3]
        else:
            max_seqlen_q = 1

        if torch.cuda.is_current_stream_capturing():
            nvtx_message = f"[FW_FMHA] --format=MLA,Forward,type:D,seqlen_q:{max_seqlen_q},head_dim:{q.shape[-1]},head_dim_v:{head_dim_v},num_heads_kv:{k_cache.shape[-2]},num_heads:{q.shape[-2]},batch_size:{batch_size},data_type:{q.dtype},causal:{causal}"
        else:
            if SGLANG_PROFILE_NVTX_PRINT_SEQLEN:
                cu_seqlens_k_list = (
                    cache_seqlens.flatten().cpu().tolist()
                    if cache_seqlens is not None
                    else "[]"
                )
                nvtx_message = f"[FW_FMHA] --format=MLA,Forward,type:P,seqlen_q:{max_seqlen_q},head_dim:{q.shape[-1]},head_dim_v:{head_dim_v},num_heads_kv:{k_cache.shape[-2]},num_heads:{q.shape[-2]},batch_size:{batch_size},data_type:{q.dtype},causal:{causal},num_blocks:{k_cache.shape[-4]},page_block_size:{k_cache.shape[-3]},cu_seqlens_k:{cu_seqlens_k_list}"
            else:
                nvtx_message = f"[FW_FMHA] --format=MLA,Forward,type:P,seqlen_q:{max_seqlen_q},head_dim:{q.shape[-1]},head_dim_v:{head_dim_v},num_heads_kv:{k_cache.shape[-2]},num_heads:{q.shape[-2]},batch_size:{batch_size},data_type:{q.dtype},causal:{causal}"
        th_nvtx_range_push(nvtx_message)

    try:
        out, softmax_lse = _flashmla.flash_mla_with_kvcache(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale=softmax_scale,
            causal=causal,
            is_fp8_kvcache=is_fp8_kvcache,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
        )
    finally:
        if nvtx_pushed:
            th_nvtx_range_pop()
    return out, softmax_lse


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    use_legacy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse prefill attention on SAIL.

    Delegates to ``flash_mla.flash_mla_sparse_fwd``.
    """
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error

    return _flashmla.flash_mla_sparse_fwd(
        q,
        kv,
        indices,
        sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )


# PPU emits one FP32 scale per token / WV group, not packed per-32 UE8M0.
_SAIL_MEGA_FIXED_PARAMS = dict(
    is_rope_neox_style=False,
    rope_dim=64,
    num_per_channels=4096,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
)


def _load_mega():
    try:
        from flash_mla import fused_norm_rope_attn_rope_cast
    except ImportError as error:
        raise ImportError(
            "SAIL FlashMLA MegaAttention requires a wheel providing "
            "fused_norm_rope_attn_rope_cast."
        ) from error
    return fused_norm_rope_attn_rope_cast


def flash_mla_mega_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    softmax_scale: float,
    *,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
    use_legacy: bool = True,
) -> Tuple[torch.Tensor, ...]:
    """MegaAttention prefill over a bf16 ``kv``: (out_fp8, out_sf, max_logits, lse)."""
    _mega = _load_mega()
    # The SAIL wheel has one interleaved-cache kernel set, no use_legacy kwarg.
    return _mega.prefill(
        token_positions=positions,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=q.shape[1] // 8,
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=softmax_scale,
        attn_sink=attn_sink,
        topk_length=topk_length,
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        **_SAIL_MEGA_FIXED_PARAMS,
    )


def flash_mla_mega_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    softmax_scale: float,
    *,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_kv: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
    use_legacy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MegaAttention decode over a paged cache: (out_fp8, out_sf, lse)."""
    _mega = _load_mega()
    # The SAIL wheel has one interleaved-cache kernel set, no use_legacy kwarg.
    return _mega.decode(
        token_positions=positions,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=q.shape[1] // 8,
        q=q,
        k_cache=kv,
        indices_in_kvcache=indices,
        sm_scale=softmax_scale,
        attn_sink=attn_sink,
        topk_length=topk_length,
        extra_k_cache=extra_kv,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_length,
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        **_SAIL_MEGA_FIXED_PARAMS,
    )


def flash_mla_sparse_quantized_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    compute_aux: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native PPU quantized sparse attention (E4M3 Q/KV/P, base-2 LSE)."""
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error
    return _flashmla.flash_mla_sparse_quantized_fwd(
        q,
        kv,
        indices,
        sm_scale,
        quantization=_flashmla.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        out=None,
        compute_aux=compute_aux,
    )


def flash_mla_sparse_quantized_decode_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native PPU split-KV quantized sparse decode (width <= 2048, base-2 LSE)."""
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error
    return _flashmla.flash_mla_sparse_quantized_decode_fwd(
        q,
        kv,
        indices,
        sm_scale,
        quantization=_flashmla.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        out=None,
    )


def validate_sail_flashmla_sparse_q8(
    *,
    prefill_impl: str,
    decode_impl: str,
    kv_cache_dtype: torch.dtype,
    kv_cache_store_fp8: bool,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    device_capability: tuple[int, int],
    dsa_index_topk: int = 2048,
    dsa_index_kpool: int = 1,
    replicated_dcp: bool = False,
    hisparse_enabled: bool = False,
    mixed_chunk_enabled: bool = False,
) -> None:
    """Validate SAIL PPU SM89 flashmla_sparse_q8 prefill and decode configs."""
    if device_capability != (8, 9):
        raise ValueError(
            f"PPU flashmla_sparse_q8 requires SM89, got {device_capability}."
        )
    if kv_lora_rank != 512 or qk_rope_head_dim not in (0, 64):
        raise ValueError(
            "PPU flashmla_sparse_q8 requires kv_lora_rank=512 and "
            f"qk_rope_head_dim in (0, 64); got ({kv_lora_rank}, {qk_rope_head_dim})."
        )
    if replicated_dcp:
        raise ValueError(
            "PPU flashmla_sparse_q8 does not support replicated-index DCP."
        )
    if hisparse_enabled:
        raise ValueError("PPU flashmla_sparse_q8 does not support HiSparse.")
    if dsa_index_topk <= 0 or dsa_index_topk % 64 != 0:
        raise ValueError(
            "PPU flashmla_sparse_q8 requires dsa_index_topk to be a positive "
            f"multiple of 64; got {dsa_index_topk}."
        )
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error
    required = ["flash_mla_sparse_quantized_fwd", "QuantizedAttentionConfig"]
    if decode_impl == "flashmla_sparse_q8":
        required.append("flash_mla_sparse_quantized_decode_fwd")
    missing = [n for n in required if not callable(getattr(_flashmla, n, None))]
    if missing:
        raise RuntimeError(
            f"PPU flashmla_sparse_q8 requires flash_mla exports: {', '.join(missing)}."
        )

    if prefill_impl == "flashmla_sparse_q8":
        if kv_cache_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "PPU --dsa-prefill-backend flashmla_sparse_q8 requires bfloat16 or "
                f"fp8_e4m3 KV cache; got {kv_cache_dtype}."
            )
        if mixed_chunk_enabled:
            raise ValueError(
                "PPU --dsa-prefill-backend flashmla_sparse_q8 does not support "
                "--enable-mixed-chunk."
            )

    if decode_impl == "flashmla_sparse_q8":
        if kv_cache_dtype != torch.float8_e4m3fn or kv_cache_store_fp8:
            raise ValueError(
                "PPU --dsa-decode-backend flashmla_sparse_q8 requires a raw fp8_e4m3 "
                f"KV cache; got dtype={kv_cache_dtype}, packed={kv_cache_store_fp8}."
            )
        if dsa_index_kpool > 1 or dsa_index_topk > 2048:
            raise ValueError(
                "PPU --dsa-decode-backend flashmla_sparse_q8 requires "
                f"dsa_index_kpool=1 and dsa_index_topk<=2048; got kpool={dsa_index_kpool}, "
                f"topk={dsa_index_topk}."
            )


def forward_sail_flashmla_sparse_q8_prefill(
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    *,
    kv_dim: int,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run native PPU SM89 quantized sparse prefill over BF16 or raw FP8 KV."""
    o, _, _ = flash_mla_sparse_quantized_fwd(
        q=q_all.to(torch.float8_e4m3fn).contiguous(),
        kv=kv_cache.view(-1, 1, kv_dim).contiguous(),
        indices=page_table_1.contiguous().unsqueeze(1),
        sm_scale=sm_scale,
        d_v=v_head_dim,
        attn_sink=attn_sink,
        topk_length=topk_length,
        compute_aux=False,
    )
    return o


def forward_sail_flashmla_sparse_q8_decode(
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    *,
    kv_dim: int,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor] = None,
    q_graph_buf: Optional[torch.Tensor] = None,
    dcp_partial: bool = False,
    attn_sink: Optional[torch.Tensor] = None,
):
    """Run native PPU SM89 split-KV quantized sparse decode/verify over raw FP8 KV."""
    rows = q_all.shape[0]
    if (
        q_graph_buf is not None
        and rows <= q_graph_buf.shape[0]
        and q_all.shape[1:] == q_graph_buf.shape[1:]
    ):
        q_fp8 = q_graph_buf[:rows]
        q_fp8.copy_(q_all)
    else:
        q_fp8 = q_all.to(torch.float8_e4m3fn).contiguous()

    o, lse = flash_mla_sparse_quantized_decode_fwd(
        q=q_fp8,
        kv=kv_cache.view(-1, 1, kv_dim),
        indices=page_table_1.contiguous().unsqueeze(1),
        sm_scale=sm_scale,
        d_v=v_head_dim,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )
    return (o, lse) if dcp_partial else o
