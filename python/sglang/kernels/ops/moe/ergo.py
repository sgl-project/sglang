# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_shared_routed_kernel(
    output_ptr,
    shared_ptr,
    routed_ptr,
    shared_stride_m,
    shared_stride_h,
    routed_stride_m,
    routed_stride_h,
    num_tokens,
    first_token,
    num_routed,
    hidden_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = offsets // hidden_size, offsets % hidden_size
    valid = rows < num_tokens
    shared = tl.load(
        shared_ptr + rows * shared_stride_m + cols * shared_stride_h,
        mask=valid,
        other=0,
    )
    local_rows = rows - first_token
    routed = tl.load(
        routed_ptr + local_rows * routed_stride_m + cols * routed_stride_h,
        mask=valid & (local_rows >= 0) & (local_rows < num_routed),
        other=0,
    )
    tl.store(output_ptr + offsets, shared, mask=valid)
    tl.store(output_ptr + num_tokens * hidden_size + offsets, routed, mask=valid)


def pack_shared_routed(
    output: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    first_token: int,
) -> None:
    """Pack shared rows and a disjoint routed slice into two contiguous regions.

    The output must not alias either input; all other routed rows become zero.
    Inputs may be strided, and stores cast to the output dtype.
    """
    num_tokens, hidden_size = shared.shape
    if output.shape != (2 * num_tokens, hidden_size) or not output.is_contiguous():
        raise ValueError("output must be contiguous with twice the shared rows")
    if routed.ndim != 2 or routed.shape[1] != hidden_size or first_token < 0:
        raise ValueError("routed must have the shared width and a nonnegative offset")
    if not num_tokens:
        return
    _pack_shared_routed_kernel[(triton.cdiv(shared.numel(), 1024),)](
        output,
        shared,
        routed,
        *shared.stride(),
        *routed.stride(),
        num_tokens,
        first_token,
        routed.shape[0],
        hidden_size,
        BLOCK=1024,
    )
