"""MUSA-specific FlashAttention compatibility helpers."""

import torch
from flash_attn_interface import flash_attn_varlen_func as _flash_attn_varlen_func
from flash_attn_interface import flash_attn_with_kvcache as _flash_attn_with_kvcache


def _materialize_out(result, out):
    if out is None:
        return result
    if isinstance(result, tuple):
        out.copy_(result[0])
        return (out, *result[1:])
    out.copy_(result)
    return out


def flash_attn_varlen_func(*args, only_qv=False, out=None, **kwargs):
    if only_qv:
        raise NotImplementedError("MATE FlashAttention3 does not expose only_qv")
    return _materialize_out(_flash_attn_varlen_func(*args, **kwargs), out)


def flash_attn_with_kvcache(*args, out=None, **kwargs):
    return _materialize_out(_flash_attn_with_kvcache(*args, **kwargs), out)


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

    if q.ndim == 4 and cu_seqlens_q is None and cu_seqlens_k is None:
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=causal,
            scale=softmax_scale,
        ).transpose(1, 2)
    if q.ndim != 3:
        raise ValueError(f"Unsupported MUSA float32 attention input rank: {q.ndim}")

    q_offsets = [0, q.shape[0]] if cu_seqlens_q is None else cu_seqlens_q.tolist()
    k_offsets = [0, k.shape[0]] if cu_seqlens_k is None else cu_seqlens_k.tolist()
    if len(q_offsets) != len(k_offsets):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have the same batch size")

    outputs = []
    for q_start, q_end, k_start, k_end in zip(
        q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]
    ):
        if q_start == q_end:
            continue
        q_i = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
        k_i = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
        v_i = v[k_start:k_end].transpose(0, 1).unsqueeze(0)
        outputs.append(
            torch.nn.functional.scaled_dot_product_attention(
                q_i,
                k_i,
                v_i,
                dropout_p=0.0,
                is_causal=causal,
                scale=softmax_scale,
            )
            .squeeze(0)
            .transpose(0, 1)
        )

    result = torch.cat(outputs, dim=0)
    if out is not None:
        out.copy_(result)
        return out
    return result
