import torch
import triton
import triton.language as tl
from sglang.srt.lora.utils import LoRABatchInfo


@triton.jit
def _embedding_lora_a_kernel(
    # Pointers to tensors
    input_ids,
    weights,
    output,
    extra_embeddings,
    # Dimensions
    vocab_size,
    rank,
    num_loras,
    num_extra_tokens,
    num_tokens,
    bs,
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

    Each program handles one token across a block of rank dimensions.
    Grid: (max_len, min(bs, 65535)) - grid-stride over batch segments when bs > 65535.
    """
    token_idx = tl.program_id(axis=0)
    batch_id = tl.program_id(axis=1)
    grid_y = tl.num_programs(axis=1)

    while batch_id < bs:
        w_index = tl.load(weight_indices + batch_id)
        valid_lora = (w_index >= 0) & (w_index < num_loras)
        rank_val = tl.load(lora_ranks + w_index, mask=valid_lora, other=0)
        effective_rank = tl.minimum(tl.maximum(rank_val, 0), rank)

        if effective_rank > 0:
            seg_start = tl.load(seg_indptr + batch_id)
            seg_len = tl.load(seg_lens + batch_id)
            out_token_idx = seg_start + token_idx

            if (
                (token_idx < seg_len)
                & (out_token_idx >= 0)
                & (out_token_idx < num_tokens)
            ):
                out_token_i64 = out_token_idx.to(tl.int64)
                w_index_i64 = w_index.to(tl.int64)
                token_id = tl.load(input_ids + out_token_i64)
                is_extra_token = token_id >= vocab_size

                num_blocks = tl.cdiv(effective_rank, BLOCK_RANK)
                for block_id in range(num_blocks):
                    rank_offset = tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK
                    rank_offset_i64 = rank_offset.to(tl.int64)
                    rank_mask = rank_offset < effective_rank

                    if HAS_EXTRA_EMBEDDINGS and is_extra_token:
                        extra_token_id = token_id - vocab_size
                        valid_extra = (extra_token_id >= 0) & (
                            extra_token_id < num_extra_tokens
                        )
                        extra_emb_ptr = (
                            extra_embeddings
                            + w_index_i64 * extra_emb_stride_0
                            + extra_token_id.to(tl.int64) * extra_emb_stride_1
                            + rank_offset_i64 * extra_emb_stride_2
                        )
                        emb_values = tl.load(
                            extra_emb_ptr, mask=rank_mask & valid_extra, other=0.0
                        )
                    else:
                        valid_tok = (token_id >= 0) & (vocab_size > 0)
                        token_id_clamped = tl.maximum(
                            tl.minimum(token_id, vocab_size - 1), 0
                        ).to(tl.int64)
                        weight_ptr = (
                            weights
                            + w_index_i64 * w_stride_0
                            + rank_offset_i64 * w_stride_1
                            + token_id_clamped * w_stride_2
                        )
                        emb_values = tl.load(
                            weight_ptr, mask=rank_mask & valid_tok, other=0.0
                        )

                    output_ptr = (
                        output
                        + out_token_i64 * output_stride_0
                        + rank_offset_i64 * output_stride_1
                    )
                    tl.store(output_ptr, emb_values, mask=rank_mask)
        batch_id += grid_y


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

    output = torch.zeros((S, rank), device=input_ids.device, dtype=weights.dtype)
    if S == 0 or batch_info.bs == 0 or batch_info.max_len == 0 or rank == 0:
        return output

    # Block size for rank dimension
    BLOCK_RANK = 128

    has_extra_embeddings = extra_embeddings is not None

    if has_extra_embeddings:
        assert extra_embeddings.is_contiguous()
        num_extra_tokens = extra_embeddings.shape[1]
        extra_emb_stride = (
            extra_embeddings.stride(0),
            extra_embeddings.stride(1),
            extra_embeddings.stride(2),
        )
    else:
        num_extra_tokens = 0
        extra_embeddings = weights
        extra_emb_stride = (1, 1, 1)

    # Grid: one program per token in each batch segment (gridDim.y capped at 65535).
    grid = (
        batch_info.max_len,
        min(batch_info.bs, 65535),
    )

    _embedding_lora_a_kernel[grid](
        input_ids,
        weights,
        output,
        extra_embeddings,
        vocab_size,
        rank,
        num_loras,
        num_extra_tokens,
        S,
        batch_info.bs,
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output.stride(0),
        output.stride(1),
        extra_emb_stride[0],
        extra_emb_stride[1],
        extra_emb_stride[2],
        batch_info.seg_lens.contiguous(),
        batch_info.seg_indptr.contiguous(),
        batch_info.weight_indices.contiguous(),
        batch_info.lora_ranks.contiguous(),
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
    rank,
    num_loras,
    num_extra_tokens,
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
    slot = tl.load(token_lora_mapping + token)
    has_adapter = (slot >= 0) & (slot < num_loras)
    w_index_i64 = tl.where(has_adapter, slot, 0).to(tl.int64)
    rank_val = tl.load(lora_ranks + w_index_i64, mask=has_adapter, other=0)
    effective_rank = tl.minimum(tl.maximum(rank_val, 0), rank)
    token_id = tl.load(input_ids + token)
    is_extra_token = token_id >= vocab_size
    valid_tok = (token_id >= 0) & (vocab_size > 0)
    token_id_clamped = tl.maximum(tl.minimum(token_id, vocab_size - 1), 0).to(tl.int64)
    extra_token_id = token_id - vocab_size
    valid_extra = (extra_token_id >= 0) & (extra_token_id < num_extra_tokens)
    extra_token_i64 = tl.maximum(extra_token_id, 0).to(tl.int64)

    for block_id in range(tl.cdiv(rank, BLOCK_RANK)):
        rank_offset = tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK
        rank_offset_i64 = rank_offset.to(tl.int64)
        live = rank_offset < effective_rank
        if HAS_EXTRA_EMBEDDINGS and is_extra_token:
            emb_values = tl.load(
                extra_embeddings
                + w_index_i64 * extra_emb_stride_0
                + extra_token_i64 * extra_emb_stride_1
                + rank_offset_i64 * extra_emb_stride_2,
                mask=live & valid_extra,
                other=0.0,
            )
        else:
            emb_values = tl.load(
                weights
                + w_index_i64 * w_stride_0
                + rank_offset_i64 * w_stride_1
                + token_id_clamped * w_stride_2,
                mask=live & valid_tok,
                other=0.0,
            )
        tl.store(
            output + token * output_stride_0 + rank_offset_i64 * output_stride_1,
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
    has_extra = extra_embeddings is not None
    if has_extra:
        assert extra_embeddings.is_contiguous()
        num_extra_tokens = extra_embeddings.shape[1]
        extra_emb_stride = tuple(extra_embeddings.stride())
    else:
        num_extra_tokens = 0
        extra_embeddings = weights
        extra_emb_stride = (1, 1, 1)
    output = torch.empty((S, rank), device=input_ids.device, dtype=weights.dtype)
    if S == 0 or rank == 0:
        return output
    _embedding_lora_a_tokens_kernel[(S,)](
        input_ids,
        weights,
        output,
        extra_embeddings,
        token_lora_mapping.contiguous(),
        lora_ranks.contiguous(),
        vocab_size,
        rank,
        num_loras,
        num_extra_tokens,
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
