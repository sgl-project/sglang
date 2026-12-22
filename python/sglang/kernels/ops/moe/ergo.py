# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


@triton.jit
def _ergo_finalize_local_kernel(
    rows,
    ids,
    weights,
    scales,
    out,
    first_expert,
    eps,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        route = token * TOP_K + slot
        expert = tl.load(ids + route).to(tl.int32) - first_expert
        weight = tl.load(weights + route).to(tl.float32)
        # Uniform across the workgroup: skip even the row loads for remote
        # experts. A token may have no local routes, in which case we store 0.
        if (expert >= 0) & (expert < LOCAL_EXPERTS):
            row = rows + route * H
            # Split only the output columns. Each workgroup computes the same
            # full-row RMS as the unsplit kernel, with no cross-CTA reduction.
            x = tl.load(row + tl.arange(0, H)).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
            if BLOCK_C < H:
                x = tl.load(row + cols).to(tl.float32)
            scale = tl.load(scales + expert * H + cols).to(tl.float32)
            # Match the BF16 store between norm and the ordered FP32 sum.
            value = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            acc += value * weight
    tl.store(out + token * H + cols, acc)


def finalize_local_routes(
    rows: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    first_expert: int,
    eps: float,
) -> torch.Tensor:
    """Combine token-major BF16 routes. Use first_expert=0 for local IDs."""
    tokens, top_k, hidden = rows.shape
    assert hidden == 8192 and top_k == 8 and rows.dtype == torch.bfloat16
    assert ids.shape == weights.shape == (tokens, top_k)
    assert scales.ndim == 2 and scales.shape[1] == hidden
    assert rows.is_contiguous() and scales.is_contiguous()
    out = rows.new_empty((tokens, hidden))
    if tokens:
        # Target one workgroup per gfx950 CU, keeping at least one output
        # element per lane (16 waves x 64 lanes). Large prefills read rows once.
        splits = min(8, triton.next_power_of_2(triton.cdiv(256, tokens)))
        _ergo_finalize_local_kernel[(tokens, splits)](
            rows,
            ids.contiguous(),
            weights.contiguous(),
            scales,
            out,
            first_expert,
            eps,
            hidden,
            top_k,
            scales.shape[0],
            hidden // splits,
            num_warps=16,
        )
    return out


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
