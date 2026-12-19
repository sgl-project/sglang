import torch
import triton
import triton.language as tl
from sglang.srt.lora.utils import LoRABatchInfo, csgmv_segment_grid_size


@triton.jit(do_not_specialize=["num_segments", "num_tokens", "vocab_size"])
def _chunked_embedding_lora_a_kernel(
    # Pointers to tensors
    input_ids,
    weights,
    output,
    # Dimensions
    num_tokens,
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
    if chunk_start >= chunk_end:
        return
    # Load LoRA adapter index for this segment, then look up the rank.
    # Base-model (non-LoRA) or padded segments may carry negative/out-of-range indices.
    lora_index = tl.load(weight_indices + chunk_idx)
    if lora_index < 0 or lora_index >= num_loras:
        return
    rank_val = tl.load(lora_ranks + lora_index)
    # If rank is <= 0, skip; clamp to weight/output rank bound to prevent OOB accesses.
    if rank_val <= 0:
        return
    rank_val = tl.minimum(rank_val, rank)
    lora_index_i64 = lora_index.to(tl.int64)
    # for each token in chunk, load embedding across rank dimension
    for c in range(chunk_start, chunk_end):
        s_index = tl.load(permutation + c)
        if s_index >= 0 and s_index < num_tokens:
            # Load the token ID
            token_id = tl.load(input_ids + s_index)
            if token_id >= 0 and token_id < vocab_size:
                s_index_i64 = s_index.to(tl.int64)
                token_id_i64 = token_id.to(tl.int64)
                # Process in chunks of BLOCK_RANK dimensions
                num_blocks = tl.cdiv(rank_val, BLOCK_RANK)

                for block_id in range(num_blocks):
                    rank_offset = tl.arange(0, BLOCK_RANK) + block_id * BLOCK_RANK
                    rank_mask = rank_offset < rank_val
                    rank_offset_i64 = rank_offset.to(tl.int64)

                    # Use regular LoRA A weights
                    # weights shape: (num_loras, rank, vocab_size)
                    # We need to load weights[lora_index, rank_offset, token_id]
                    weight_ptr = (
                        weights
                        + lora_index_i64 * w_stride_0
                        + rank_offset_i64 * w_stride_1
                        + token_id_i64 * w_stride_2
                    )
                    emb_values = tl.load(weight_ptr, mask=rank_mask, other=0.0)

                    # Write to output
                    output_ptr = (
                        output
                        + s_index_i64 * output_stride_0
                        + rank_offset_i64 * output_stride_1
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
    effective_vocab = min(vocab_size, weights.shape[2])

    output = torch.zeros((S, rank), device=input_ids.device, dtype=weights.dtype)
    segment_grid = csgmv_segment_grid_size(batch_info, num_tokens=S)
    if (
        S == 0
        or segment_grid <= 0
        or rank == 0
        or num_loras == 0
        or effective_vocab <= 0
    ):
        return output

    # Block size for rank dimension
    BLOCK_RANK = 128
    # 1D Grid: one program per chunk of embedding lookup work
    grid = (segment_grid,)

    _chunked_embedding_lora_a_kernel[grid](
        input_ids,
        weights,
        output,
        S,
        effective_vocab,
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
