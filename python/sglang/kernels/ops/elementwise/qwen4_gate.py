from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32

_IS_NVIDIA_CUDA = torch.version.cuda is not None and torch.version.hip is None
_QWEN4_MAX_GATE_HIDDEN_SIZE = 8192


def _gate_num_warps(block_size: int) -> int:
    return 4 if block_size <= 1024 else 8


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


def can_fuse_qwen4_gate_reduce(key, query, value):
    return (
        _IS_NVIDIA_CUDA
        and key.is_cuda
        and key.dtype == torch.bfloat16
        and key.ndim == 3
        and key.shape[1] > 0
        and 0 < key.shape[2] <= _QWEN4_MAX_GATE_HIDDEN_SIZE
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


def fused_qwen4_gate_reduce(key, query, value):
    if not can_fuse_qwen4_gate_reduce(key, query, value):
        raise ValueError("unsupported input for Qwen4 PLE gate reduction")
    output = torch.empty_like(key)
    if key.shape[0]:
        hc_count, hidden_size = key.shape[1], key.shape[2]
        block_size = triton.next_power_of_2(hidden_size)
        _qwen4_gate_reduce_kernel[(key.shape[0] * hc_count,)](
            key,
            query,
            value,
            output,
            HIDDEN_SIZE=hidden_size,
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
            num_warps=_gate_num_warps(block_size),
            enable_fp_fusion=False,
        )
    return output


@triton.jit
def _qwen4_norm_gate_norm_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    key_weight_ptr,
    query_weight_ptr,
    conv_weight_ptr,
    gated_value_ptr,
    gated_value_normed_ptr,
    KEY_EPS: tl.constexpr,
    QUERY_EPS: tl.constexpr,
    CONV_EPS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    token = group // HC_COUNT
    hc = group % HC_COUNT
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = hidden < HIDDEN_SIZE
    group_offset = group * HIDDEN_SIZE + hidden
    weight_offset = hc * HIDDEN_SIZE + hidden

    # Stage loads so key, query, value, and three weight vectors do not all stay
    # live in registers simultaneously at large hidden_size (e.g. 4096..8192).
    key = tl.load(key_ptr + group_offset, mask=mask, other=0.0).to(tl.float32)
    w_key = tl.load(key_weight_ptr + weight_offset, mask=mask, other=0.0).to(tl.float32)
    key_var = tl.sum(key * key, axis=0) / HIDDEN_SIZE
    key_normed = round_bf16_to_fp32(key * tl.rsqrt(key_var + KEY_EPS) * (w_key + 1.0))

    query = tl.load(query_ptr + group_offset, mask=mask, other=0.0).to(tl.float32)
    w_query = tl.load(query_weight_ptr + weight_offset, mask=mask, other=0.0).to(
        tl.float32
    )
    query_var = tl.sum(query * query, axis=0) / HIDDEN_SIZE
    query_normed = round_bf16_to_fp32(
        query * tl.rsqrt(query_var + QUERY_EPS) * (w_query + 1.0)
    )

    product = round_bf16_to_fp32(key_normed * query_normed)
    gate = round_bf16_to_fp32(tl.sum(product, axis=0))
    gate = round_bf16_to_fp32(gate * (HIDDEN_SIZE**-0.5))
    magnitude = round_bf16_to_fp32(tl.maximum(tl.abs(gate), 1.0e-6))
    root = round_bf16_to_fp32(tl.sqrt(magnitude))
    sign = tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0))
    activated = round_bf16_to_fp32(tl.sigmoid(round_bf16_to_fp32(root * sign)))

    value = tl.load(value_ptr + token * HIDDEN_SIZE + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    gated_value = round_bf16_to_fp32(activated * value)
    tl.store(gated_value_ptr + group_offset, gated_value, mask=mask)

    w_conv = tl.load(conv_weight_ptr + weight_offset, mask=mask, other=0.0).to(
        tl.float32
    )
    conv_var = tl.sum(gated_value * gated_value, axis=0) / HIDDEN_SIZE
    gated_value_normed = gated_value * tl.rsqrt(conv_var + CONV_EPS) * (w_conv + 1.0)
    tl.store(gated_value_normed_ptr + group_offset, gated_value_normed, mask=mask)


def can_fuse_qwen4_norm_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
) -> bool:
    """Return whether ``norm_key + norm_query + gate_reduce + norm_conv`` can fuse."""

    if not (
        _IS_NVIDIA_CUDA
        and key.is_cuda
        and key.dtype == torch.bfloat16
        and key.ndim == 3
        and key.shape[1] > 0
        and 0 < key.shape[2] <= _QWEN4_MAX_GATE_HIDDEN_SIZE
        and key.is_contiguous()
        and query.shape == key.shape
        and query.dtype == key.dtype
        and query.device == key.device
        and query.is_contiguous()
        and value.shape == (key.shape[0], key.shape[2])
        and value.dtype == key.dtype
        and value.device == key.device
        and value.is_contiguous()
    ):
        return False
    weight_len = key.shape[1] * key.shape[2]
    for weight in (key_weight, query_weight, conv_weight):
        if not (
            weight.is_cuda
            and weight.device == key.device
            and weight.dtype in (torch.bfloat16, torch.float32)
            and weight.ndim == 1
            and weight.shape == (weight_len,)
            and weight.is_contiguous()
        ):
            return False
    return True


def fused_qwen4_norm_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    *,
    key_eps: float = 1e-6,
    query_eps: float = 1e-6,
    conv_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Qwen4 PLE ``norm_key``, ``norm_query``, ``gate_reduce``, and ``norm_conv``."""

    if not can_fuse_qwen4_norm_gate_norm(
        key, query, value, key_weight, query_weight, conv_weight
    ):
        raise ValueError("unsupported input for Qwen4 PLE norm_gate_norm")
    gated_value = torch.empty_like(key)
    gated_value_normed = torch.empty_like(key)
    if key.shape[0]:
        hc_count, hidden_size = key.shape[1], key.shape[2]
        block_size = triton.next_power_of_2(hidden_size)
        _qwen4_norm_gate_norm_kernel[(key.shape[0] * hc_count,)](
            key,
            query,
            value,
            key_weight,
            query_weight,
            conv_weight,
            gated_value,
            gated_value_normed,
            KEY_EPS=key_eps,
            QUERY_EPS=query_eps,
            CONV_EPS=conv_eps,
            HIDDEN_SIZE=hidden_size,
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
            num_warps=_gate_num_warps(block_size),
            enable_fp_fusion=False,
        )
    return gated_value, gated_value_normed
