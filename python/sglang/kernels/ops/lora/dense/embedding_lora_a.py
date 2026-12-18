from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.lora.utils import LoRABatchInfo

_MAX_GRID_Y = 65535


@triton.jit
def _embedding_lora_a_kernel(
    # Pointers to tensors
    input_ids,
    weights,
    output,
    extra_embeddings,
    # Dimensions
    num_tokens,
    bs,
    vocab_size,
    base_vocab_size,
    rank,
    num_loras,
    num_lora_ranks,
    num_extra_loras,
    num_extra_tokens,
    extra_rank,
    # Strides
    w_stride_0,  # stride for lora index
    w_stride_1,  # stride for rank
    w_stride_2,  # stride for vocab
    output_stride_0,
    output_stride_1,
    extra_emb_stride_0,  # stride for lora index
    extra_emb_stride_1,  # stride for token
    extra_emb_stride_2,  # stride for hidden dim (= rank for extra embeddings)
    # Batch info
    seg_lens,
    seg_indptr,
    weight_indices,
    lora_ranks,
    # Meta-parameters
    BLOCK_RANK: tl.constexpr,
    HAS_EXTRA_EMBEDDINGS: tl.constexpr,
):
    """
    Embedding lookup for LoRA A weights with support for extra tokens.

    Each program handles one token offset across one or more batch segments.
    Grid: (max_len, min(bs, 65535))
    """
    token_idx = tl.program_id(axis=0).to(tl.int64)
    batch_start = tl.program_id(axis=1)
    batch_step = tl.num_programs(axis=1)
    num_tokens_i64 = tl.cast(num_tokens, tl.int64)
    vocab_size_i64 = tl.cast(vocab_size, tl.int64)
    base_vocab_size_i64 = tl.cast(base_vocab_size, tl.int64)
    num_loras_i64 = tl.cast(num_loras, tl.int64)
    num_lora_ranks_i64 = tl.cast(num_lora_ranks, tl.int64)
    num_extra_loras_i64 = tl.cast(num_extra_loras, tl.int64)
    num_extra_tokens_i64 = tl.cast(num_extra_tokens, tl.int64)
    extra_rank_i64 = tl.cast(extra_rank, tl.int64)

    for batch_id in range(batch_start, bs, batch_step):
        batch_id_i64 = tl.cast(batch_id, tl.int64)
        w_index = tl.load(weight_indices + batch_id_i64).to(tl.int64)
        valid_adapter = (
            (w_index >= 0) & (w_index < num_loras_i64) & (w_index < num_lora_ranks_i64)
        )
        safe_w = tl.where(valid_adapter, w_index, 0)
        raw_rank = tl.load(lora_ranks + safe_w, mask=valid_adapter, other=0)
        effective_rank = tl.minimum(tl.maximum(raw_rank, 0), rank)

        seg_start = tl.load(seg_indptr + batch_id_i64).to(tl.int64)
        seg_len = tl.load(seg_lens + batch_id_i64).to(tl.int64)
        out_row = seg_start + token_idx
        valid_token = (
            (effective_rank > 0)
            & (token_idx < seg_len)
            & (out_row >= 0)
            & (out_row < num_tokens_i64)
        )

        if valid_token:
            token_id = tl.load(input_ids + out_row).to(tl.int64)
            is_extra_token = (token_id >= 0) & (token_id >= vocab_size_i64)
            valid_base = (token_id >= 0) & (base_vocab_size_i64 > 0)
            token_id_clamped = tl.minimum(
                tl.maximum(token_id, 0), tl.maximum(base_vocab_size_i64 - 1, 0)
            )
            extra_token_id = token_id - vocab_size_i64
            valid_extra = (
                (extra_token_id >= 0)
                & (extra_token_id < num_extra_tokens_i64)
                & (safe_w < num_extra_loras_i64)
            )
            safe_extra_token_id = tl.where(valid_extra, extra_token_id, 0)

            num_blocks = tl.cdiv(effective_rank, BLOCK_RANK)
            for block_id in range(num_blocks):
                rank_offset = (tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK).to(
                    tl.int64
                )
                rank_mask = rank_offset < effective_rank

                if HAS_EXTRA_EMBEDDINGS and is_extra_token:
                    extra_emb_ptr = (
                        extra_embeddings
                        + safe_w * extra_emb_stride_0
                        + safe_extra_token_id * extra_emb_stride_1
                        + rank_offset * extra_emb_stride_2
                    )
                    emb_values = tl.load(
                        extra_emb_ptr,
                        mask=rank_mask & valid_extra & (rank_offset < extra_rank_i64),
                        other=0.0,
                    )
                else:
                    weight_ptr = (
                        weights
                        + safe_w * w_stride_0
                        + rank_offset * w_stride_1
                        + token_id_clamped * w_stride_2
                    )
                    emb_values = tl.load(
                        weight_ptr, mask=rank_mask & valid_base, other=0.0
                    )

                output_ptr = (
                    output + out_row * output_stride_0 + rank_offset * output_stride_1
                )
                tl.store(output_ptr, emb_values, mask=rank_mask)


def embedding_lora_a_fwd(
    input_ids: torch.Tensor,
    weights: torch.Tensor,
    batch_info: LoRABatchInfo,
    vocab_size: int,
    extra_embeddings: torch.Tensor = None,
) -> torch.Tensor:
    """
    Forward pass for LoRA A embedding lookup.

    Args:
        input_ids: (s,) token IDs
        weights: (num_loras, rank, vocab_size) LoRA A embedding weights
        batch_info: LoRABatchInfo containing batch information
        vocab_size: base vocabulary size
        extra_embeddings: (num_loras, num_extra_tokens, rank) extra token embeddings

    Returns:
        output: (s, rank) embedded features
    """
    assert input_ids.is_contiguous()
    assert weights.is_contiguous()
    assert len(input_ids.shape) == 1
    assert len(weights.shape) == 3

    S = input_ids.shape[0]
    num_loras = weights.shape[0]
    rank = weights.shape[1]
    base_vocab_size = min(vocab_size, weights.shape[2])

    output = torch.zeros((S, rank), device=input_ids.device, dtype=weights.dtype)
    if (
        S == 0
        or rank == 0
        or num_loras == 0
        or batch_info.bs <= 0
        or batch_info.max_len <= 0
    ):
        return output

    seg_lens = batch_info.seg_lens.contiguous()
    seg_indptr = batch_info.seg_indptr.contiguous()
    weight_indices = batch_info.weight_indices.contiguous()
    lora_ranks = batch_info.lora_ranks.contiguous()
    num_lora_ranks = lora_ranks.shape[0]
    if num_lora_ranks == 0:
        return output

    # Block size for rank dimension
    BLOCK_RANK = 128

    has_extra_embeddings = extra_embeddings is not None

    if has_extra_embeddings:
        assert extra_embeddings.is_contiguous()
        assert extra_embeddings.dim() == 3
        num_extra_loras, num_extra_tokens, extra_rank = extra_embeddings.shape
        extra_emb_stride = (
            extra_embeddings.stride(0),
            extra_embeddings.stride(1),
            extra_embeddings.stride(2),
        )
    else:
        num_extra_loras, num_extra_tokens, extra_rank = 0, 0, 0
        # Create dummy tensor to satisfy Triton
        extra_embeddings = torch.empty(
            (1, 1, 1), device=input_ids.device, dtype=weights.dtype
        )
        extra_emb_stride = (1, 1, 1)

    grid = (
        batch_info.max_len,
        min(batch_info.bs, _MAX_GRID_Y),
    )

    _embedding_lora_a_kernel[grid](
        input_ids,
        weights,
        output,
        extra_embeddings,
        S,
        batch_info.bs,
        vocab_size,
        base_vocab_size,
        rank,
        num_loras,
        num_lora_ranks,
        num_extra_loras,
        num_extra_tokens,
        extra_rank,
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output.stride(0),
        output.stride(1),
        extra_emb_stride[0],
        extra_emb_stride[1],
        extra_emb_stride[2],
        seg_lens,
        seg_indptr,
        weight_indices,
        lora_ranks,
        BLOCK_RANK,
        has_extra_embeddings,
    )

    return output


@triton.jit
def _embedding_lora_a_tokens_kernel(
    input_ids,
    weights,
    output,
    extra_embeddings,
    token_lora_mapping,  # int32 [S]: adapter slot per token, -1 = none
    lora_ranks,
    vocab_size,
    base_vocab_size,
    rank,
    num_loras,
    num_lora_ranks,
    num_extra_loras,
    num_extra_tokens,
    extra_rank,
    w_stride_0,
    w_stride_1,
    w_stride_2,
    output_stride_0,
    output_stride_1,
    extra_emb_stride_0,
    extra_emb_stride_1,
    extra_emb_stride_2,
    BLOCK_RANK: tl.constexpr,
    HAS_EXTRA_EMBEDDINGS: tl.constexpr,
):
    """One program per token; zero inactive rows and columns beyond live rank."""
    token = tl.program_id(axis=0).to(tl.int64)
    vocab_size_i64 = tl.cast(vocab_size, tl.int64)
    base_vocab_size_i64 = tl.cast(base_vocab_size, tl.int64)
    num_loras_i64 = tl.cast(num_loras, tl.int64)
    num_lora_ranks_i64 = tl.cast(num_lora_ranks, tl.int64)
    num_extra_loras_i64 = tl.cast(num_extra_loras, tl.int64)
    num_extra_tokens_i64 = tl.cast(num_extra_tokens, tl.int64)
    extra_rank_i64 = tl.cast(extra_rank, tl.int64)

    slot = tl.load(token_lora_mapping + token).to(tl.int64)
    has_adapter = (slot >= 0) & (slot < num_loras_i64) & (slot < num_lora_ranks_i64)
    safe_w = tl.where(has_adapter, slot, 0)
    raw_rank = tl.load(lora_ranks + safe_w, mask=has_adapter, other=0)
    effective_rank = tl.minimum(tl.maximum(raw_rank, 0), rank)

    token_id = tl.load(input_ids + token).to(tl.int64)
    is_extra_token = (token_id >= 0) & (token_id >= vocab_size_i64)
    valid_base = (token_id >= 0) & (base_vocab_size_i64 > 0)
    token_id_clamped = tl.minimum(
        tl.maximum(token_id, 0), tl.maximum(base_vocab_size_i64 - 1, 0)
    )
    extra_token_id = token_id - vocab_size_i64
    valid_extra = (
        (extra_token_id >= 0)
        & (extra_token_id < num_extra_tokens_i64)
        & (safe_w < num_extra_loras_i64)
    )
    safe_extra_token_id = tl.where(valid_extra, extra_token_id, 0)

    for block_id in range(tl.cdiv(rank, BLOCK_RANK)):
        rank_offset = (tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK).to(tl.int64)
        live = rank_offset < effective_rank
        if HAS_EXTRA_EMBEDDINGS and is_extra_token:
            emb_values = tl.load(
                extra_embeddings
                + safe_w * extra_emb_stride_0
                + safe_extra_token_id * extra_emb_stride_1
                + rank_offset * extra_emb_stride_2,
                mask=live & valid_extra & (rank_offset < extra_rank_i64),
                other=0.0,
            )
        else:
            emb_values = tl.load(
                weights
                + safe_w * w_stride_0
                + rank_offset * w_stride_1
                + token_id_clamped * w_stride_2,
                mask=live & valid_base,
                other=0.0,
            )
        tl.store(
            output + token * output_stride_0 + rank_offset * output_stride_1,
            emb_values,
            mask=rank_offset < rank,
        )


def embedding_lora_a_tokens_fwd(
    input_ids: torch.Tensor,
    weights: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    lora_ranks: torch.Tensor,
    vocab_size: int,
    extra_embeddings: torch.Tensor = None,
) -> torch.Tensor:
    """Look up LoRA A by token slot (-1 = inactive), respecting per-slot ranks.

    The grid follows token count, not request count, including graph padding.
    """
    assert input_ids.is_contiguous() and weights.is_contiguous()
    assert input_ids.dim() == 1 and weights.dim() == 3
    S = input_ids.shape[0]
    assert token_lora_mapping.shape[0] >= S, (token_lora_mapping.shape, S)
    num_loras = weights.shape[0]
    rank = weights.shape[1]
    base_vocab_size = min(vocab_size, weights.shape[2])

    if S == 0 or rank == 0:
        return torch.empty((S, rank), device=input_ids.device, dtype=weights.dtype)

    token_lora_mapping = token_lora_mapping.contiguous()
    lora_ranks = lora_ranks.contiguous()
    num_lora_ranks = lora_ranks.shape[0]
    if num_loras == 0 or num_lora_ranks == 0:
        return torch.zeros((S, rank), device=input_ids.device, dtype=weights.dtype)

    has_extra = extra_embeddings is not None
    if has_extra:
        assert extra_embeddings.is_contiguous()
        assert extra_embeddings.dim() == 3
        num_extra_loras, num_extra_tokens, extra_rank = extra_embeddings.shape
        extra_emb_stride = tuple(extra_embeddings.stride())
    else:
        num_extra_loras, num_extra_tokens, extra_rank = 0, 0, 0
        extra_embeddings = weights
        extra_emb_stride = (1, 1, 1)

    output = torch.empty((S, rank), device=input_ids.device, dtype=weights.dtype)
    _embedding_lora_a_tokens_kernel[(S,)](
        input_ids,
        weights,
        output,
        extra_embeddings,
        token_lora_mapping,
        lora_ranks,
        vocab_size,
        base_vocab_size,
        rank,
        num_loras,
        num_lora_ranks,
        num_extra_loras,
        num_extra_tokens,
        extra_rank,
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output.stride(0),
        output.stride(1),
        extra_emb_stride[0],
        extra_emb_stride[1],
        extra_emb_stride[2],
        BLOCK_RANK=128,
        HAS_EXTRA_EMBEDDINGS=has_extra,
    )
    return output
