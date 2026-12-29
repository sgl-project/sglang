from __future__ import annotations

import torch


class PagedMQAMetadata:
    def __init__(self, tensor, config, indices=None):
        self.tensor = tensor
        self.config = config
        self.indices = indices

    def can_copy_from(self, other):
        if (
            not isinstance(other, PagedMQAMetadata)
            or self.config != other.config
            or (self.indices is None) != (other.indices is None)
        ):
            return False
        buffers = [(self.tensor, other.tensor)]
        if self.indices is not None:
            buffers.append((self.indices, other.indices))
        return all(
            dst.shape == src.shape
            and dst.stride() == src.stride()
            and dst.dtype == src.dtype
            and dst.device == src.device
            for dst, src in buffers
        )

    def copy_(self, other):
        if (
            not isinstance(other, PagedMQAMetadata)
            or self.config != other.config
            or (self.indices is None) != (other.indices is None)
        ):
            raise ValueError("SAIL schedule configuration changed during graph replay")
        if not self.can_copy_from(other):
            raise ValueError("SAIL schedule buffer layout changed during graph replay")
        self.tensor.copy_(other.tensor)
        if self.indices is not None:
            self.indices.copy_(other.indices)


def mqa_logits(q, kv, weights, starts, ends, *, max_seqlen_k=0):
    """SAIL weighted logits with request-local MXFP4 columns and gate-selected INT8 output dtype."""
    import deep_gemm

    if isinstance(q, tuple):
        if max_seqlen_k <= 0:
            raise ValueError("MXFP4 indexer requires a positive max_seqlen_k")
        return deep_gemm.fp8_fp4_mqa_logits(
            (q[0].contiguous().view(torch.int8), q[1].contiguous()),
            (kv[0].contiguous().view(torch.int8), kv[1].contiguous()),
            weights.to(torch.bfloat16).contiguous(),
            starts,
            ends,
            max_seqlen_k,
        )
    if q.dtype == torch.bfloat16:
        return deep_gemm.bf16_mqa_logits(
            q, kv[0], weights.float().contiguous(), starts, ends, clean_logits=False
        )
    fn = (
        deep_gemm.int8_mqa_logits if q.dtype == torch.int8 else deep_gemm.fp8_mqa_logits
    )
    dtype = weights.dtype if q.dtype == torch.int8 else torch.float32
    return fn(
        q,
        kv,
        weights.to(dtype).contiguous(),
        starts,
        ends,
        clean_logits=False,
        max_seqlen_k=max_seqlen_k,
    )


def paged_mqa_metadata(
    context_lens, page_size, heads, head_dim, qk_dtype, indices=None
):
    """Schedule hints use logical head_dim, torch.dtype and real request owners, with next_n=1."""
    import deep_gemm

    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    if indices is not None:
        indices = indices.to(device=context_lens.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != context_lens.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        dummy_ids = torch.arange(
            -1,
            -context_lens.shape[0] - 1,
            -1,
            device=context_lens.device,
            dtype=torch.int32,
        )
        indices = torch.where(context_lens[:, 0] == 0, dummy_ids, indices)
    num_sms = deep_gemm.get_num_sms()
    tensor = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens,
        page_size,
        num_sms,
        indices=indices,
        metadata_extra=(1, heads, head_dim, qk_dtype),
    )
    return PagedMQAMetadata(
        tensor,
        (context_lens.shape[0], page_size, heads, head_dim, qk_dtype, num_sms),
        indices,
    )


def paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    schedule_meta,
    max_context_len,
    *,
    indices=None,
):
    """Reuse SAIL schedules only when dtype, row count, layout, SM count and owner form match."""
    import deep_gemm

    packed = isinstance(q, tuple)
    values = q[0] if packed else q
    if values.ndim != 4 or values.shape[1] != 1:
        raise ValueError("SAIL weighted paged indexer requires [Q, 1, H, Dstorage]")
    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    block_table = block_table.to(torch.int32).contiguous()
    if (
        context_lens.shape[0] != values.shape[0]
        or block_table.ndim != 2
        or block_table.shape[0] != values.shape[0]
    ):
        raise ValueError("context lengths and block table must have one row per query")
    if not packed and values.dtype == torch.bfloat16:
        if indices is not None:
            raise ValueError("BF16 paged indexer does not accept request indices")
        metadata = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens, kv_cache.shape[1], deep_gemm.get_num_sms()
        )
        return deep_gemm.bf16_paged_mqa_logits(
            q,
            kv_cache,
            weights.float().contiguous(),
            context_lens,
            block_table,
            metadata,
            max_context_len,
            clean_logits=False,
        )
    if packed:
        if indices is None:
            raise ValueError("MXFP4 paged indexer requires real request indices")
        indices = indices.to(device=values.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != values.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        q = (values.contiguous().view(torch.int8), q[1].contiguous())
        dtype, head_dim = torch.int8, values.shape[-1] * 2
        weights = weights.to(torch.bfloat16).contiguous()
        fn = deep_gemm.fp8_fp4_paged_mqa_logits
    else:
        if indices is not None:
            raise ValueError(
                "FP8/INT8/BF16 paged indexer does not accept request indices"
            )
        dtype, head_dim = values.dtype, values.shape[-1]
        weights = weights.to(
            weights.dtype if dtype == torch.int8 else torch.float32
        ).contiguous()
        fn = (
            deep_gemm.bf16_paged_mqa_logits
            if dtype == torch.bfloat16
            else deep_gemm.int8_paged_mqa_logits
            if dtype == torch.int8
            else deep_gemm.fp8_paged_mqa_logits
        )
    config = (
        values.shape[0],
        kv_cache.shape[1],
        values.shape[2],
        head_dim,
        dtype,
        deep_gemm.get_num_sms(),
    )
    if (
        not isinstance(schedule_meta, PagedMQAMetadata)
        or schedule_meta.config != config
        or (schedule_meta.indices is None) != (indices is None)
    ):
        schedule_meta = paged_mqa_metadata(
            context_lens, kv_cache.shape[1], values.shape[2], head_dim, dtype, indices
        )
    return fn(
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta.tensor,
        max_context_len,
        indices=schedule_meta.indices,
    )
