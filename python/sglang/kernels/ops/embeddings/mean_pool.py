"""Low-memory CUDA Triton kernel for packed-sequence MEAN pooling."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_SPLITS = 32
_TARGET_CTAS = 128


@triton.jit
def _packed_mean_pool_single_stage_kernel(
    hidden_ptr,
    seq_lens_ptr,
    end_indices_ptr,
    out_ptr,
    stride_t,
    stride_d,
    stride_out_b,
    stride_out_d,
    hidden_size,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req_id = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int64)
    end = tl.load(end_indices_ptr + req_id).to(tl.int64)
    start = end - seq_len

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = offs_d < hidden_size

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    t = tl.zeros((), dtype=tl.int64)
    while t < seq_len:
        offs_t = t + tl.arange(0, BLOCK_T).to(tl.int64)
        mask_t = offs_t < seq_len
        ptrs = (
            hidden_ptr
            + (start + offs_t[:, None]) * stride_t
            + offs_d[None, :] * stride_d
        )
        vals = tl.load(ptrs, mask=mask_t[:, None] & mask_d[None, :], other=0.0).to(
            tl.float32
        )
        acc += tl.sum(vals, axis=0)
        t += BLOCK_T

    denom = tl.where(seq_len > 0, seq_len.to(tl.float32), 1.0)
    mean = tl.where(seq_len > 0, acc / denom, 0.0)
    out_ptrs = out_ptr + req_id * stride_out_b + offs_d * stride_out_d
    tl.store(out_ptrs, mean.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _packed_mean_pool_split_stage1_kernel(
    hidden_ptr,
    seq_lens_ptr,
    end_indices_ptr,
    partials_ptr,
    stride_t,
    stride_d,
    stride_p_b,
    stride_p_s,
    stride_p_d,
    hidden_size,
    NUM_SPLITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req_id = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int64)
    end = tl.load(end_indices_ptr + req_id).to(tl.int64)
    start = end - seq_len

    chunk = tl.cdiv(seq_len, NUM_SPLITS)
    s_start = tl.minimum(pid_s * chunk, seq_len)
    s_end = tl.minimum(s_start + chunk, seq_len)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = offs_d < hidden_size

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    t = s_start
    while t < s_end:
        offs_t = t + tl.arange(0, BLOCK_T).to(tl.int64)
        mask_t = offs_t < s_end
        ptrs = (
            hidden_ptr
            + (start + offs_t[:, None]) * stride_t
            + offs_d[None, :] * stride_d
        )
        vals = tl.load(ptrs, mask=mask_t[:, None] & mask_d[None, :], other=0.0).to(
            tl.float32
        )
        acc += tl.sum(vals, axis=0)
        t += BLOCK_T

    p_ptrs = (
        partials_ptr + req_id * stride_p_b + pid_s * stride_p_s + offs_d * stride_p_d
    )
    tl.store(p_ptrs, acc, mask=mask_d)


@triton.jit
def _packed_mean_pool_split_stage2_kernel(
    partials_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_p_b,
    stride_p_s,
    stride_p_d,
    stride_out_b,
    stride_out_d,
    hidden_size,
    NUM_SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req_id = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int64)
    offs_s = tl.arange(0, SPLIT_BLOCK).to(tl.int64)
    mask_s = offs_s < NUM_SPLITS
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = offs_d < hidden_size

    p_ptrs = (
        partials_ptr
        + req_id * stride_p_b
        + offs_s[:, None] * stride_p_s
        + offs_d[None, :] * stride_p_d
    )
    partials = tl.load(p_ptrs, mask=mask_s[:, None] & mask_d[None, :], other=0.0)
    total = tl.sum(partials, axis=0)

    denom = tl.where(seq_len > 0, seq_len.to(tl.float32), 1.0)
    mean = tl.where(seq_len > 0, total / denom, 0.0)
    out_ptrs = out_ptr + req_id * stride_out_b + offs_d * stride_out_d
    tl.store(out_ptrs, mean.to(out_ptr.dtype.element_ty), mask=mask_d)


def can_use_packed_mean_pool(
    hidden_states: torch.Tensor,
    extend_seq_lens: torch.Tensor,
) -> bool:
    """Return True when packed_mean_pool supports the given tensors."""
    return (
        torch.version.hip is None
        and hidden_states.is_cuda
        and extend_seq_lens.is_cuda
        and hidden_states.device == extend_seq_lens.device
        and hidden_states.ndim == 2
        and extend_seq_lens.ndim == 1
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and not hidden_states.requires_grad
    )


def packed_mean_pool(
    hidden_states: torch.Tensor,
    extend_seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool packed 2-D hidden states per request in FP32 without O(N*H) temporaries.

    All launch parameters depend only on static tensor shapes, so the kernel
    captures and replays cleanly inside CUDA Graphs when ``extend_seq_lens``
    values change in place.
    """
    assert hidden_states.ndim == 2, (
        f"Expected 2-D hidden_states, got {hidden_states.ndim}-D"
    )
    assert extend_seq_lens.ndim == 1, (
        f"Expected 1-D extend_seq_lens, got {extend_seq_lens.ndim}-D"
    )

    total_tokens, hidden_size = hidden_states.shape
    batch_size = extend_seq_lens.shape[0]
    out = torch.empty(
        (batch_size, hidden_size),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    if batch_size == 0 or hidden_size == 0:
        return out

    end_indices = torch.cumsum(extend_seq_lens.to(torch.int64), dim=0)

    block_d = (
        128 if hidden_size >= 128 else max(16, triton.next_power_of_2(hidden_size))
    )
    block_t = 32
    num_d_blocks = triton.cdiv(hidden_size, block_d)

    num_splits = 1
    if total_tokens >= 512 and batch_size * num_d_blocks < _TARGET_CTAS:
        num_splits = min(
            _MAX_SPLITS,
            max(1, _TARGET_CTAS // max(1, batch_size * num_d_blocks)),
            max(1, total_tokens // 64),
        )

    with torch.cuda.device(hidden_states.device):
        if num_splits <= 1:
            _packed_mean_pool_single_stage_kernel[(batch_size, num_d_blocks)](
                hidden_states,
                extend_seq_lens,
                end_indices,
                out,
                hidden_states.stride(0),
                hidden_states.stride(1),
                out.stride(0),
                out.stride(1),
                hidden_size,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            partials = torch.empty(
                (batch_size, num_splits, hidden_size),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            _packed_mean_pool_split_stage1_kernel[
                (batch_size, num_splits, num_d_blocks)
            ](
                hidden_states,
                extend_seq_lens,
                end_indices,
                partials,
                hidden_states.stride(0),
                hidden_states.stride(1),
                partials.stride(0),
                partials.stride(1),
                partials.stride(2),
                hidden_size,
                NUM_SPLITS=num_splits,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
            _packed_mean_pool_split_stage2_kernel[(batch_size, num_d_blocks)](
                partials,
                extend_seq_lens,
                out,
                partials.stride(0),
                partials.stride(1),
                partials.stride(2),
                out.stride(0),
                out.stride(1),
                hidden_size,
                NUM_SPLITS=num_splits,
                SPLIT_BLOCK=triton.next_power_of_2(num_splits),
                BLOCK_D=block_d,
                num_warps=4,
            )
    return out
