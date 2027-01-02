"""ROCm CSA index storage, scoring and sparse MLA over physical token slots."""

import torch


def store_index_keys(buffer, token_slots, keys, scales, active_mask, pool):
    """Store compressed keys in the same preshuffled layout as ROCm DSA."""
    from sglang.kernels.ops.kvcache import dsa_index_k_cache

    loc = torch.where(active_mask, token_slots, 0).contiguous()
    dsa_index_k_cache.SetKAndS.triton(
        pool=pool,
        buf=buffer,
        loc=loc,
        index_k=keys.contiguous(),
        index_k_scale=scales.reshape(-1).contiguous(),
    )


def gather_index_keys(buffer, count, page_table_row):
    """Gather row-major compressed keys from AITER's 16x16 tiled pages."""
    page_size = buffer.shape[1] // 132
    if page_size % 16:
        raise ValueError("ROCm CSA requires 16-token aligned index pages")
    pages = page_table_row[: (count + page_size - 1) // page_size].long()
    packed = buffer[pages]
    keys = packed[:, : page_size * 128].view(-1, page_size // 16, 8, 16, 16)
    keys = keys.permute(0, 1, 3, 2, 4).reshape(-1, 128)[:count]
    scales = packed[:, page_size * 128 :].view(torch.float32).reshape(-1)[:count]
    return keys.contiguous(), scales.contiguous()


def dense_mqa_logits(query, key, scale, weights, start, end):
    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

    return fp8_mqa_logits(query, key, scale, weights, start, end, clean_logits=False)


def paged_mqa_logits(query, weights, buffer, page_table, counts):
    from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
        aiter_paged_mqa_logits,
    )

    page_size = buffer.shape[1] // 132
    max_blocks = page_table.shape[1] * page_size
    kv = buffer.view(buffer.shape[0], page_size, 1, buffer.shape[1] // page_size)
    return aiter_paged_mqa_logits(
        query,
        kv,
        weights,
        counts.to(torch.int32),
        page_table,
        max_blocks,
        preshuffle=True,
        kv_block_size=page_size,
    )


def select_pooled_tokens(logits, counts, visible, out, ratio, page_table, page_size):
    from sglang.kernels.ops.attention.dsv4.topk import (
        topk_transform_kpool_ragged_v2,
    )

    topk_transform_kpool_ragged_v2(
        scores=logits,
        pool_lens=counts,
        out=out,
        pool_size=ratio,
        token_seq_lens=visible,
        page_table=page_table,
        page_size=page_size,
    )


def sparse_mla(q_nope, q_rope, kv, indices, scale):
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
        triton_sparse_mla_fwd,
    )

    return triton_sparse_mla_fwd(
        q_nope=q_nope,
        q_rope=q_rope,
        kv=kv,
        indices=indices.unsqueeze(1),
        sm_scale=scale,
        d_v=q_nope.shape[-1],
    ).squeeze(0)
