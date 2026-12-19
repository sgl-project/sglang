from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32

_QWEN4_MAX_HIDDEN_SIZE = 8192


@triton.jit
def _qwen4_gate_value_kernel(
    gate_ptr,
    value_ptr,
    output_ptr,
    num_tokens,
    HC_COUNT: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_group = tl.program_id(0).to(tl.int64)
    token = token_group // HC_COUNT
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = (token < num_tokens) & (hidden < HIDDEN_SIZE)

    # `gate` arrives already rounded to bf16 by the eager multiply/reduce/divide;
    # every remaining eager bf16 rounding boundary is reproduced below.
    gate = tl.load(gate_ptr + token_group).to(tl.float32)
    magnitude = tl.maximum(tl.abs(gate), 1.0e-6)
    root = round_bf16_to_fp32(tl.sqrt(magnitude))
    sign = tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0))
    transformed = round_bf16_to_fp32(root * sign)
    activated = round_bf16_to_fp32(tl.sigmoid(transformed))

    value = tl.load(value_ptr + token * HIDDEN_SIZE + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    output_offset = token_group * HIDDEN_SIZE + hidden
    tl.store(output_ptr + output_offset, activated * value, mask=mask)


def can_fuse_qwen4_gate_value(gate: torch.Tensor, value: torch.Tensor) -> bool:
    """Return whether inputs match Qwen4's BF16 PLE gate/value contract."""

    return (
        gate.is_cuda
        and gate.dtype == torch.bfloat16
        and gate.dim() == 3
        and gate.shape[1] > 0
        and gate.shape[2] == 1
        and gate.is_contiguous()
        and value.is_cuda
        and value.dtype == gate.dtype
        and value.device == gate.device
        and value.dim() == 2
        and value.shape[0] == gate.shape[0]
        and 0 < value.shape[1] <= _QWEN4_MAX_HIDDEN_SIZE
        and value.is_contiguous()
    )


def fused_qwen4_gate_value(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Apply Qwen4's post-reduction gate and value broadcast in one kernel."""

    if not can_fuse_qwen4_gate_value(gate, value):
        raise ValueError("unsupported input for fused Qwen4 PLE gate/value")
    hc_count = gate.shape[1]
    hidden_size = value.shape[1]
    output = torch.empty(
        (gate.shape[0], hc_count, hidden_size),
        dtype=value.dtype,
        device=value.device,
    )
    if gate.shape[0]:
        block_size = triton.next_power_of_2(hidden_size)
        num_warps = 8 if block_size >= 4096 else 4
        _qwen4_gate_value_kernel[(gate.shape[0] * hc_count,)](
            gate,
            value,
            output,
            gate.shape[0],
            HC_COUNT=hc_count,
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return output


@triton.jit
def _qwen4_gate_reduce_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    output_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = hidden < HIDDEN_SIZE
    key = tl.load(key_ptr + group * HIDDEN_SIZE + hidden, mask, other=0).to(tl.float32)
    query = tl.load(query_ptr + group * HIDDEN_SIZE + hidden, mask, other=0).to(
        tl.float32
    )
    product = round_bf16_to_fp32(key * query)
    gate = round_bf16_to_fp32(tl.sum(product, 0))
    gate = round_bf16_to_fp32(gate * (HIDDEN_SIZE**-0.5))
    magnitude = round_bf16_to_fp32(tl.maximum(tl.abs(gate), 1.0e-6))
    root = round_bf16_to_fp32(tl.sqrt(magnitude))
    sign = tl.where(gate > 0, 1.0, tl.where(gate < 0, -1.0, 0.0))
    activated = round_bf16_to_fp32(tl.sigmoid(round_bf16_to_fp32(root * sign)))
    value = tl.load(
        value_ptr + (group // HC_COUNT) * HIDDEN_SIZE + hidden, mask, other=0
    ).to(tl.float32)
    tl.store(output_ptr + group * HIDDEN_SIZE + hidden, activated * value, mask)


def can_fuse_qwen4_gate_reduce(
    key: torch.Tensor, query: torch.Tensor, value: torch.Tensor
) -> bool:
    """Return whether inputs match Qwen4's BF16 PLE gate reduction contract."""

    return (
        key.is_cuda
        and key.dtype == torch.bfloat16
        and key.ndim == 3
        and key.shape[1] > 0
        and 0 < key.shape[2] <= _QWEN4_MAX_HIDDEN_SIZE
        and key.is_contiguous()
        and query.shape == key.shape
        and query.dtype == key.dtype
        and query.device == key.device
        and query.is_contiguous()
        and value.shape == (key.shape[0], key.shape[2])
        and value.dtype == key.dtype
        and value.device == key.device
        and value.is_contiguous()
    )


def fused_qwen4_gate_reduce(
    key: torch.Tensor, query: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """Fuse Qwen4's PLE key-query dot reduction, gate activation, and value multiply."""

    if not can_fuse_qwen4_gate_reduce(key, query, value):
        raise ValueError("unsupported input for Qwen4 PLE gate reduction")
    hc_count = key.shape[1]
    hidden_size = key.shape[2]
    output = torch.empty_like(key)
    if key.shape[0]:
        block_size = triton.next_power_of_2(hidden_size)
        num_warps = 8 if block_size >= 2048 else 4
        _qwen4_gate_reduce_kernel[(key.shape[0] * hc_count,)](
            key,
            query,
            value,
            output,
            HIDDEN_SIZE=hidden_size,
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
            enable_fp_fusion=False,
            num_warps=num_warps,
        )
    return output
