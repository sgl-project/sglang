from __future__ import annotations

from typing import Tuple

import torch
import triton

from sglang.srt.environ import envs
from sglang.srt.utils import is_cuda, is_hip, is_mlu, is_musa, is_xpu

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_musa = is_musa()
_is_mlu = is_mlu()

if _is_cuda or _is_hip or _is_xpu or _is_musa:
    from sglang.kernels.ops.moe import moe_align_block_size as sgl_moe_align_block_size

if _is_cuda:
    from sglang.kernels.ops.moe.moe_align import (
        moe_align_single_cta,
        select_single_cta_threads,
    )
    from sglang.kernels.ops.moe.moe_align_small_numel import (
        SMALL_NUMEL_LIMIT,
        moe_align_small_numel,
    )

if _is_mlu:
    from sglang.kernels.ops.moe.moe_align_mlu import moe_align_block_size_mlu

# The default CUDA kernel scans its buckets with one block of 1024 threads; the JIT
# kernel handles up to 8192 buckets.
_CUDA_DEFAULT_MAX_BUCKETS = 1024
MOE_ALIGN_MAX_BUCKETS = 8192


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
    *,
    return_inactive_prefix_count: bool = False,
    pad_expert_ids: bool = False,
    allow_single_cta: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Parameters:
    - topk_ids: A tensor of shape [total_tokens, top_k] representing the
        top-k expert indices for each token.
    - block_size: The block size used in block matrix multiplication.
    - num_experts: The total number of experts.

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size. Opting into ``return_inactive_prefix_count``
        returns int32 ``[padded_tokens, inactive_blocks]`` from a supporting local
        producer; the second word counts negative physical blocks, not tokens.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.
    """
    if pad_expert_ids and (not _is_cuda or ignore_invalid_expert):
        raise ValueError(
            "Padding expert IDs requires CUDA and the invalid-expert bucket"
        )

    # A zero (or negative) block size divides by zero on the device: CUDA
    # integer division by zero does not trap, so the kernel spins forever
    # instead of failing. Reject it here, before any Triton or CUDA kernel
    # is launched.
    if block_size < 1:
        raise ValueError(
            f"moe_align_block_size: block_size must be at least 1, got {block_size}"
        )

    if return_inactive_prefix_count:
        if not _is_cuda or ignore_invalid_expert or num_experts > 8191:
            raise ValueError(
                "Inactive-prefix counts require CUDA alignment with at most 8191 experts and the +1 bucket convention"
            )
    # ===== TO BE REFACTORED ====
    use_lora_jit = False
    if (
        _SGLANG_EXPERIMENTAL_LORA_OPTI
        and not pad_expert_ids
        and not ignore_invalid_expert
    ):
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_lora_jit = lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()
        if use_lora_jit and num_experts <= 8191 and allow_single_cta:
            from sglang.kernels.ops.lora.moe.virtual_experts import (
                _align_block_size_jit,
            )

            return _align_block_size_jit(
                topk_ids,
                block_size,
                num_experts,
                return_inactive_prefix_count=return_inactive_prefix_count,
                map_invalid_experts_to_sentinel=False,
            )
    # ===== END TO BE REFACTORED ====

    if _is_mlu:
        return moe_align_block_size_mlu(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            ignore_invalid_expert=ignore_invalid_expert,
        )

    if topk_ids.numel() < num_experts + 1:
        max_num_tokens_padded = topk_ids.numel() * block_size
    else:
        max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)
    # Keep the output capacity aligned for vector stores.
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty(
        (2 if return_inactive_prefix_count else 1,),
        dtype=torch.int32,
        device=topk_ids.device,
    )

    pairwise_available = _is_cuda and not (ignore_invalid_expert or pad_expert_ids)
    if _is_cuda and allow_single_cta:
        threads = select_single_cta_threads(
            topk_ids.numel(),
            num_experts + 1,
            device_index=topk_ids.get_device(),
            sorted_ids_to_pad=max_num_tokens_padded,
            pairwise_available=pairwise_available,
        )
        if threads is not None:
            moe_align_single_cta(
                topk_ids,
                num_experts + 1,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                pad_sorted_token_ids=True,
                write_inactive_prefix_count=return_inactive_prefix_count,
                pad_expert_ids=pad_expert_ids,
                ignore_invalid_expert=ignore_invalid_expert,
                cta_threads=threads,
            )
            return sorted_ids, expert_ids, num_tokens_post_pad
    if pairwise_available and topk_ids.numel() <= SMALL_NUMEL_LIMIT:
        moe_align_small_numel(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            write_inactive_prefix_count=return_inactive_prefix_count,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad

    # ===== TO BE REFACTORED ====
    small_batch_no_cumsum = topk_ids.numel() < 1024 and num_experts + 1 <= 64
    use_jit_align = _is_cuda or use_lora_jit
    cumsum_buffer = (
        None
        if use_jit_align and small_batch_no_cumsum
        else torch.empty((num_experts + 2,), dtype=torch.int32, device=topk_ids.device)
    )
    if use_jit_align:
        from sglang.kernels.ops.moe.moe_align import (
            moe_align_block_size as jit_moe_align_block_size,
        )

        jit_moe_align_block_size(
            topk_ids.contiguous(),
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            write_inactive_prefix_count=return_inactive_prefix_count,
            pad_expert_ids=pad_expert_ids,
            ignore_invalid_expert=ignore_invalid_expert,
            # Skip single-CTA when disallowed or when buckets exceed one CTA.
            try_single_cta=(
                allow_single_cta and num_experts + 1 <= _CUDA_DEFAULT_MAX_BUCKETS
            ),
        )
    # ===== END TO BE REFACTORED ====
    else:
        sgl_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            ignore_invalid_expert,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad
