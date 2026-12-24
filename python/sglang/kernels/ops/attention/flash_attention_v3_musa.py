"""MUSA-specific FlashAttention compatibility helpers."""

import torch
from flash_attn_interface import flash_attn_varlen_func as _musa_fa3


def flash_attn_varlen_func_musa_fp32(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_q,
    seqused_k,
    page_table,
    softmax_scale,
    causal,
    qv,
    q_descale,
    k_descale,
    v_descale,
    window_size,
    attention_chunk,
    softcap,
    pack_gqa,
    only_qv,
    return_softmax_lse,
    sinks,
    out,
):
    if (
        any(
            value is not None
            for value in (
                seqused_q,
                seqused_k,
                page_table,
                qv,
                q_descale,
                k_descale,
                v_descale,
                sinks,
            )
        )
        or attention_chunk not in (None, 0)
        or softcap not in (None, 0.0)
    ):
        raise NotImplementedError(
            "MUSA float32 FlashAttention fallback does not support paged or "
            "quantized attention"
        )
    if window_size not in (None, (-1, -1)):
        raise NotImplementedError(
            "MUSA float32 FlashAttention fallback does not support sliding windows"
        )
    if pack_gqa or only_qv or return_softmax_lse:
        raise NotImplementedError(
            "MUSA float32 FlashAttention fallback does not support packed GQA, "
            "only_qv, or LSE output"
        )

    result = _musa_fa3(
        q.to(torch.bfloat16),
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size or (-1, -1),
        attention_chunk=attention_chunk or 0,
        softcap=softcap or 0.0,
        pack_gqa=pack_gqa,
    ).to(q.dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result
