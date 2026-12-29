from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_SUPPORTED_TOPK_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


@cache_once
def _jit_module(
    dtype: torch.dtype,
    has_adapter_enabled: bool = False,
    write_inactive_prefix_count: bool = False,
) -> Module:
    if dtype not in _SUPPORTED_TOPK_DTYPES:
        raise ValueError(f"topk_ids must have an integer dtype, got {dtype}")
    args = make_cpp_args(
        dtype,
        has_adapter_enabled,
        write_inactive_prefix_count,
    )
    return load_jit(
        "moe_lora_merged_align",
        *args,
        cuda_files=["lora/trtllm_lora_temp/moe_lora_merged_align_kernel.cuh"],
        cuda_wrappers=[
            ("moe_lora_merged_align", f"MoeLoraMergedAlignKernel<{args}>::run"),
        ],
    )


def moe_lora_merged_align(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    shared_outer: bool,
    max_loras: int,
    block_size: int,
    local_expert_offset: int = 0,
    local_num_experts: Optional[int] = None,
    do_skip: bool = True,
    compact: bool = False,
    fuse_scatter: Optional[bool] = None,
    adapter_enabled: torch.Tensor | None = None,
    return_inactive_prefix_count: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fused replacement for (_fused_virtual_topk_ids + _align_block_size) on the
    merged-virtual-expert LoRA path.

    Reads raw topk_ids + token_lora_mapping, computes the merged virtual id
    inline (mirrors _fused_virtual_topk_ids), and aligns to block_size.

    Returns (sorted_token_ids, expert_ids, num_tokens_post_padded,
    token_lora_mask, virtual_num_experts).
    With ``return_inactive_prefix_count``, the count is an aligned int32 pair
    [total padded tokens, leading negative-expert blocks]; do_skip publishes zero.
    """
    device = topk_ids.device
    M, top_k = topk_ids.shape
    numel = M * top_k

    num_experts_for_weight = 1 if shared_outer else num_experts
    virtual_num_experts = num_experts_for_weight * max_loras
    ep_local = (
        (not shared_outer)
        and (local_num_experts is not None)
        and (local_num_experts < num_experts_for_weight)
    )

    # compact: histogram over only the rank's local experts (dense LOCAL ids)
    # instead of the full global virtual space. Valid only for the single-adapter
    # EP per-expert path (safe_lora shift is 0; owned ids are a contiguous window
    # remappable by a single -offset). expert_ids is restored to global in-kernel.
    compact_eff = compact and ep_local and max_loras == 1 and not shared_outer
    bucket_experts = local_num_experts if compact_eff else virtual_num_experts
    num_buckets = bucket_experts + 1

    # fuse_scatter: do the whole align+scatter in one threadblock (one launch).
    # Only for small numel (the scatter is single-block); large numel (prefill)
    # keeps the 2-kernel multi-block path. Default auto by numel.
    fuse_eff = (numel <= 2048) if fuse_scatter is None else fuse_scatter
    if fuse_eff:
        # Keep the fused path within the 48 KiB default shared-memory limit.
        # Layout matches the kernel: shared_counts + prefix + scan_buf +
        # warp_sums + cursor + svids.
        scan_size = 1 << (num_buckets - 1).bit_length() if num_buckets > 1 else 1
        fused_shmem = (num_buckets * 3 + 1 + scan_size + 32 + numel) * 4
        if fused_shmem > 47 * 1024:
            fuse_eff = False

    max_active_buckets = bucket_experts if do_skip else num_buckets
    active_buckets = min(numel, max_active_buckets)
    max_num_m_blocks = (
        0
        if active_buckets <= 0
        else (numel - active_buckets) // block_size + active_buckets
    )
    max_num_tokens_padded = max_num_m_blocks * block_size

    sorted_token_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=device
    )
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_pad = torch.empty(
        (2 if return_inactive_prefix_count else 1,), dtype=torch.int32, device=device
    )
    # No memset: the align kernel writes cumsum[0..num_buckets] before
    # count_and_sort reads it (same as moe_align_block_size.py's empty cumsum).
    cumsum_buffer = torch.empty((num_buckets + 1,), dtype=torch.int32, device=device)
    token_lora_mask = torch.empty((M,), dtype=torch.bool, device=device)

    module = _jit_module(
        topk_ids.dtype,
        adapter_enabled is not None,
        return_inactive_prefix_count,
    )
    module.moe_lora_merged_align(
        topk_ids,
        token_lora_mapping,
        token_lora_mask,
        num_buckets,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts if local_num_experts is not None else 0,
        ep_local,
        shared_outer,
        do_skip,
        compact_eff,
        fuse_eff,
        adapter_enabled,
        max_loras,
    )

    return (
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        token_lora_mask,
        virtual_num_experts,
    )
