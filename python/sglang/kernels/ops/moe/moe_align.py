from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _cta_limits(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.warp_size, props.max_threads_per_block


def select_single_cta_threads(
    num_assignments: int,
    num_buckets: int,
    *,
    device_index: int | None = None,
    sorted_ids_to_pad: int = 0,
    pairwise_available: bool = False,
) -> int | None:
    """Size one CUDA block for the histogram, scatter and optional padding fill."""
    if device_index is None:
        device_index = torch.cuda.current_device()
    warp, max_threads = _cta_limits(device_index)
    required = max(num_assignments, num_buckets)
    if num_buckets < 1 or required > max_threads:
        return None
    if pairwise_available and num_assignments > 0:
        # A tiny pairwise sort also beats scanning the buckets when its fill is short.
        half_warp = warp // 2
        short_sort = (
            num_assignments <= half_warp
            and sorted_ids_to_pad <= num_assignments * half_warp
        )
        if short_sort or num_assignments * num_assignments <= num_buckets:
            return None
    # Recruit extra warps when each lane would otherwise fill more than a warp of IDs.
    fill_threads = (sorted_ids_to_pad + warp - 1) // warp
    warps = (max(required, fill_threads) + warp - 1) // warp
    return min(warps * warp, max_threads)


@cache_once
def _jit_moe_align_module(
    dtype: torch.dtype,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
    ignore_invalid_expert: bool = False,
    single_cta: bool = False,
) -> Module:
    if map_invalid_experts_to_sentinel and dtype not in (torch.int32, torch.int64):
        raise ValueError("Checked alignment requires int32 or int64 expert IDs")
    if ignore_invalid_expert and map_invalid_experts_to_sentinel:
        raise ValueError(
            "Cannot both discard invalid experts and map them to the sentinel"
        )
    args = make_cpp_args(
        dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
        ignore_invalid_expert,
    )
    name, entry = "moe_align_block_size", "run"
    if single_cta:
        name, entry = "moe_align_single_cta", "run_single_cta"
    return load_jit(
        name,
        *args,
        cuda_files=["moe/moe_align_kernel.cu"],
        cuda_wrappers=[
            ("moe_align_block_size", f"MoeAlignBlockSizeKernel<{args}>::{entry}"),
        ],
    )


def moe_align_single_cta(
    topk_ids: torch.Tensor,
    num_buckets: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    pad_sorted_token_ids: bool,
    *,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
    ignore_invalid_expert: bool = False,
    cta_threads: int | None = None,
) -> None:
    """Align a fitting CUDA workload without global scratch.

    The default sizes whole warps for the assignments, buckets and padding fill.
    An explicit ``cta_threads`` can use a partial warp and must cover every
    assignment and bucket on the device.
    Negative routes are omitted when ``ignore_invalid_expert`` is set. Otherwise
    the -1 bucket is included in the padded order and optional prefix count.
    """
    if cta_threads is None:
        cta_threads = select_single_cta_threads(
            topk_ids.numel(),
            num_buckets,
            device_index=topk_ids.get_device(),
            sorted_ids_to_pad=sorted_token_ids.numel() if pad_sorted_token_ids else 0,
        )
        if cta_threads is None:
            raise ValueError(
                "Assignments and buckets must fit in one CUDA thread block"
            )
    else:
        cta_threads = index(cta_threads)
        _, limit = _cta_limits(topk_ids.get_device())
        required = max(1, topk_ids.numel(), num_buckets)
        if not required <= cta_threads <= limit:
            raise ValueError(f"CTA width must be between {required} and {limit}")
    module = _jit_moe_align_module(
        topk_ids.dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
        single_cta=True,
    )
    module.moe_align_block_size(
        topk_ids,
        num_buckets,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        pad_sorted_token_ids,
        ignore_invalid_expert,
        cta_threads,
    )


@register_custom_op(
    op_name="jit_moe_align_block_size",
    mutates_args=[
        "sorted_token_ids",
        "expert_ids",
        "num_tokens_post_pad",
        "cumsum_buffer",
    ],
)
def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor | None,
    pad_sorted_token_ids: bool = False,
    *,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
    ignore_invalid_expert: bool = False,
    try_single_cta: bool = True,
) -> None:
    """Align +1-offset buckets, optionally publishing a padded-token/block pair.

    ``write_inactive_prefix_count`` requires an aligned int32[2] count output.
    ``pad_expert_ids`` fills unused expert-map capacity with -1.
    ``cumsum_buffer`` may be ``None`` for single-CTA or small-batch shapes
    (``topk_ids.numel() < 1024`` and ``num_experts <= 64``).
    With ignore_invalid_expert, negative IDs are dropped before padding. Otherwise
    IDs must be in ``[-1, num_experts - 2]`` unless
    ``map_invalid_experts_to_sentinel`` maps other signed IDs into bucket zero.
    ``try_single_cta=False`` skips the single-CTA check when the caller has already
    ruled it out or requires legacy small-batch alignment.
    """
    # A zero (or negative) block size divides by zero on the device: CUDA
    # integer division by zero does not trap, so the kernel spins forever
    # instead of failing. Reject it before the single-CTA routing below
    # or the JIT module load.
    if block_size < 1:
        raise ValueError(
            f"moe_align_block_size: block_size must be at least 1, got {block_size}"
        )
    if try_single_cta and topk_ids.is_cuda and torch.version.hip is None:
        threads = select_single_cta_threads(
            topk_ids.numel(),
            num_experts,
            device_index=topk_ids.get_device(),
            sorted_ids_to_pad=sorted_token_ids.numel() if pad_sorted_token_ids else 0,
        )
        if threads is not None:
            return moe_align_single_cta(
                topk_ids,
                num_experts,
                block_size,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_pad,
                pad_sorted_token_ids,
                write_inactive_prefix_count=write_inactive_prefix_count,
                map_invalid_experts_to_sentinel=map_invalid_experts_to_sentinel,
                pad_expert_ids=pad_expert_ids,
                ignore_invalid_expert=ignore_invalid_expert,
                cta_threads=threads,
            )
    module = _jit_moe_align_module(
        topk_ids.dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
        ignore_invalid_expert,
    )
    module.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )
