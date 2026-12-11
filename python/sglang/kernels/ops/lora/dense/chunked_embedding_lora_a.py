import torch
import triton
import triton.language as tl

from sglang.srt.lora.utils import LoRABatchInfo, csgmv_segment_grid_size


@triton.jit(do_not_specialize=["num_segments"])
def _chunked_embedding_lora_a_kernel(
    # Pointers to tensors
    input_ids,
    weights,
    output,
    # Dimensions
    vocab_size,
    rank,
    num_loras,
    # Strides
    w_stride_0,  # stride for lora index
    w_stride_1,  # stride for rank
    w_stride_2,  # stride for vocab
    output_stride_0,
    output_stride_1,
    # Chunk info
    seg_indptr,
    weight_indices,
    lora_ranks,
    num_segments,
    permutation,
    # Meta-parameters
    BLOCK_RANK: tl.constexpr,
):
    """
    Embedding lookup for LoRA A weights without support for extra tokens.

    Each program handles one chunk of tokens across rank dimension
    """
    chunk_idx = tl.program_id(axis=0)
    # If chunk id is larger than actual number of chunks, skip
    if chunk_idx >= num_segments:
        return
    chunk_start = tl.load(seg_indptr + chunk_idx)
    chunk_end = tl.load(seg_indptr + chunk_idx + 1)
    if chunk_start == chunk_end:
        return
    # Load LoRA adapter index for this segment, then look up the rank.
    # int64 cast avoids wrapping negative/invalid indices onto valid adapters.
    lora_index = tl.load(weight_indices + chunk_idx).to(tl.int64)
    # Negative adapter slot means "no adapter" - leave output at zero.
    if lora_index < 0:
        return
    rank_val = tl.load(lora_ranks + lora_index)
    # If rank is 0, skip
    if rank_val == 0:
        return
    # for each token in chunk, load embedding across rank dimension
    for c in range(chunk_start, chunk_end):
        s_index = tl.load(permutation + c).to(tl.int64)
        # Load the token ID (int64: token ids can exceed int32 range)
        token_id = tl.load(input_ids + s_index).to(tl.int64)
        # OOV / multimodal placeholder (>= vocab_size) or sentinel (< 0) tokens
        # must never index the weight table; they contribute exact zeros,
        # matching the base VocabParallelEmbedding behaviour.
        valid_token = (token_id >= 0) & (token_id < vocab_size)
        safe_token_id = tl.where(valid_token, token_id, 0)
        # Process in chunks of BLOCK_RANK dimensions
        num_blocks = tl.cdiv(rank_val, BLOCK_RANK)

        for block_id in range(num_blocks):
            rank_offset = (tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK).to(
                tl.int64
            )
            rank_mask = rank_offset < rank_val

            # Use regular LoRA A weights
            # weights shape: (num_loras, rank, vocab_size)
            # We need to load weights[lora_index, rank_offset, token_id]
            weight_ptr = (
                weights
                + lora_index * w_stride_0
                + rank_offset * w_stride_1
                + safe_token_id * w_stride_2
            )
            emb_values = tl.load(weight_ptr, mask=rank_mask & valid_token, other=0.0)

            # Write to output
            output_ptr = (
                output + s_index * output_stride_0 + rank_offset * output_stride_1
            )
            tl.store(output_ptr, emb_values, mask=rank_mask)


def chunked_embedding_lora_a_forward(
    input_ids: torch.Tensor,
    weights: torch.Tensor,
    batch_info: LoRABatchInfo,
    vocab_size: int,
) -> torch.Tensor:
    """
    Chunked Forward pass for LoRA A embedding lookup; each program handles one chunk of embedding lookup work
    belonging to the same adapter

    Args:
        input_ids: (s,) token IDs
        weights: (num_loras, rank, vocab_size) LoRA A embedding weights
        batch_info: LoRABatchInfo containing batch information
        vocab_size: base vocabulary size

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

    # Block size for rank dimension
    BLOCK_RANK = 128
    output = torch.zeros((S, rank), device=input_ids.device, dtype=weights.dtype)
    if S == 0:
        return output
    segment_grid = csgmv_segment_grid_size(batch_info, num_tokens=S)
    # 1D Grid: one program per chunk of embedding lookup work
    grid = (segment_grid,)

    _chunked_embedding_lora_a_kernel[grid](
        input_ids,
        weights,
        output,
        vocab_size,
        rank,
        num_loras,
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output.stride(0),
        output.stride(1),
        batch_info.seg_indptr,
        batch_info.weight_indices,
        batch_info.lora_ranks,
        segment_grid,
        batch_info.permutation,
        BLOCK_RANK,
    )

    return output
