"""FP32 causal GQA over paged KV, independent of native attention and quantizers."""

import torch


def paged_gqa_fp32(
    *,
    q,
    k,
    v,
    lengths,
    prefix_lengths,
    block_table,
    num_query_heads,
    k_scale,
    v_scale,
    scaling,
    softcap,
    window_size,
):
    result, offset = [], 0
    num_kv_heads, head_dim = k.shape[-2:]
    for request, q_len in enumerate(lengths):
        kv_len = prefix_lengths[request] + q_len
        pages = block_table[request].long()
        keys = k[pages].float().reshape(-1, num_kv_heads, head_dim)[:kv_len] * k_scale
        values = v[pages].float().reshape(-1, num_kv_heads, head_dim)[:kv_len] * v_scale
        keys = keys.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
        values = values.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
        queries = (
            q[offset : offset + q_len].float().reshape(q_len, num_query_heads, head_dim)
        )
        scores = torch.einsum("qhd,khd->hqk", queries, keys) * scaling
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        q_positions = kv_len - q_len + torch.arange(q_len, device=q.device)
        k_positions = torch.arange(kv_len, device=q.device)
        allowed = k_positions[None, :] <= q_positions[:, None]
        if window_size > 0:
            allowed &= k_positions[None, :] >= q_positions[:, None] - window_size + 1
        scores.masked_fill_(~allowed[None, :, :], float("-inf"))
        result.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), values))
        offset += q_len
    return torch.cat(result).reshape_as(q)
