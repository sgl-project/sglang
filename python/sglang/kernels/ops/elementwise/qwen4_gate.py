from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import (
    cuda_expf,
    cuda_rsqrtf,
    div_rn_f32,
    round_bf16_to_fp32,
)

# PTX primitives from sglang.kernels.numerics (cuda_rsqrtf, cuda_expf,
# div_rn_f32) are NVIDIA CUDA-only. Portable Triton paths remain enabled on HIP.
_IS_NVIDIA_CUDA = torch.version.cuda is not None and torch.version.hip is None
_QWEN4_HC_COUNT = 4
_QWEN4_HIDDEN_SIZE = 2560
_QWEN4_MAX_HIDDEN_SIZE = 8192


@triton.jit
def _round_bf16(x):
    """Hardware RNE round fp32 -> bf16 -> fp32 (preserves NaN, including 0x7FFFFFFF)."""
    return x.to(tl.bfloat16).to(tl.float32)


def _gate_num_warps(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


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
    token_group = tl.program_id(0)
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
    """Return whether inputs match Qwen4's fixed BF16 gate/value contract."""

    return (
        gate.is_cuda
        and gate.dtype == torch.bfloat16
        and gate.dim() == 3
        and gate.shape[1:] == (_QWEN4_HC_COUNT, 1)
        and gate.is_contiguous()
        and value.is_cuda
        and value.dtype == gate.dtype
        and value.device == gate.device
        and value.shape == (gate.shape[0], _QWEN4_HIDDEN_SIZE)
        and value.is_contiguous()
    )


def _launch_qwen4_gate_value(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    output = torch.empty(
        (gate.shape[0], _QWEN4_HC_COUNT, _QWEN4_HIDDEN_SIZE),
        dtype=value.dtype,
        device=value.device,
    )
    if gate.shape[0]:
        _qwen4_gate_value_kernel[(gate.shape[0] * _QWEN4_HC_COUNT,)](
            gate,
            value,
            output,
            gate.shape[0],
            HC_COUNT=_QWEN4_HC_COUNT,
            HIDDEN_SIZE=_QWEN4_HIDDEN_SIZE,
            BLOCK_SIZE=4096,
            num_warps=8,
        )
    return output


def fused_qwen4_gate_value(
    gate: torch.Tensor,
    value: torch.Tensor,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Apply Qwen4's post-reduction gate and value broadcast in one kernel."""

    if validate and not can_fuse_qwen4_gate_value(gate, value):
        raise ValueError("unsupported input for fused Qwen4 PLE gate/value")
    return _launch_qwen4_gate_value(gate, value)


@triton.jit
def _qwen4_gate_activate(
    gate,
    SQRT_HIDDEN_SIZE: tl.constexpr,
    USE_CUDA_PTX: tl.constexpr,
):
    if USE_CUDA_PTX:
        gate = _round_bf16(div_rn_f32(gate, SQRT_HIDDEN_SIZE))
        magnitude = _round_bf16(tl.maximum(tl.abs(gate), 1.0e-6))
        root = _round_bf16(tl.sqrt_rn(magnitude))
        sign = tl.where(
            gate != gate,
            gate,
            tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0)),
        )
        signed_root = _round_bf16(root * sign)
        activated = _round_bf16(div_rn_f32(1.0, 1.0 + cuda_expf(-signed_root)))
        # cuda_expf uses cvt.sat.f32.f32 which clamps NaN to 0; preserve NaN explicitly.
        return tl.where(gate != gate, gate, activated)
    gate = round_bf16_to_fp32(gate * (1.0 / SQRT_HIDDEN_SIZE))
    magnitude = round_bf16_to_fp32(tl.maximum(tl.abs(gate), 1.0e-6))
    root = round_bf16_to_fp32(tl.sqrt(magnitude))
    sign = tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0))
    return round_bf16_to_fp32(tl.sigmoid(round_bf16_to_fp32(root * sign)))


@triton.jit
def _qwen4_gate_reduce_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    output_ptr,
    HIDDEN_SIZE: tl.constexpr,
    SQRT_HIDDEN_SIZE: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_CUDA_PTX: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    group_base = group * HIDDEN_SIZE
    token_base = (group // HC_COUNT) * HIDDEN_SIZE
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = hidden < HIDDEN_SIZE
    key = tl.load(key_ptr + group_base + hidden, mask, other=0.0).to(tl.float32)
    query = tl.load(query_ptr + group_base + hidden, mask, other=0.0).to(tl.float32)
    if USE_CUDA_PTX:
        product = _round_bf16(key * query)
        gate = _round_bf16(tl.sum(product, 0))
    else:
        product = round_bf16_to_fp32(key * query)
        gate = round_bf16_to_fp32(tl.sum(product, 0))
    activated = _qwen4_gate_activate(gate, SQRT_HIDDEN_SIZE, USE_CUDA_PTX)
    value = tl.load(value_ptr + token_base + hidden, mask, other=0.0).to(tl.float32)
    tl.store(output_ptr + group_base + hidden, activated * value, mask)


def can_fuse_qwen4_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    """Return whether ``gate_reduce + value`` can run in one Triton kernel."""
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


def _launch_qwen4_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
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
            SQRT_HIDDEN_SIZE=math.sqrt(hidden_size),
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
            USE_CUDA_PTX=_IS_NVIDIA_CUDA,
            num_warps=_gate_num_warps(block_size),
            enable_fp_fusion=False,
        )
    return output


def fused_qwen4_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Fuse Qwen4 PLE gate dot-product, activation, and value scaling.

    On NVIDIA CUDA, matches PyTorch eager unary/division ops via
    ``sglang.kernels.numerics`` (at most 1 bf16 ULP from fp32 reduction
    summation tree order). On ROCm/HIP, uses portable Triton math.
    """
    if validate and not can_fuse_qwen4_gate_reduce(key, query, value):
        raise ValueError("unsupported input for Qwen4 PLE gate reduction")
    return _launch_qwen4_gate_reduce(key, query, value)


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
    SQRT_HIDDEN_SIZE: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    token = group // HC_COUNT
    hc = group % HC_COUNT
    group_base = group * HIDDEN_SIZE
    token_base = token * HIDDEN_SIZE
    weight_base = hc * HIDDEN_SIZE
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = hidden < HIDDEN_SIZE

    # Load and consume each norm's inputs before moving to the next phase so
    # w_key / key can be retired before loading query / w_query, and
    # key_normed / query_normed before loading value / w_conv.
    key = tl.load(key_ptr + group_base + hidden, mask=mask, other=0.0).to(tl.float32)
    w_key = tl.load(key_weight_ptr + weight_base + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    key_var = div_rn_f32(tl.sum(key * key, axis=0), float(HIDDEN_SIZE))
    key_normed = _round_bf16(key * cuda_rsqrtf(key_var + KEY_EPS) * (w_key + 1.0))

    query = tl.load(query_ptr + group_base + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    w_query = tl.load(query_weight_ptr + weight_base + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    query_var = div_rn_f32(tl.sum(query * query, axis=0), float(HIDDEN_SIZE))
    query_normed = _round_bf16(
        query * cuda_rsqrtf(query_var + QUERY_EPS) * (w_query + 1.0)
    )

    product = _round_bf16(key_normed * query_normed)
    gate = _round_bf16(tl.sum(product, axis=0))
    activated = _qwen4_gate_activate(gate, SQRT_HIDDEN_SIZE, True)

    value = tl.load(value_ptr + token_base + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    gated_value = _round_bf16(activated * value)
    tl.store(gated_value_ptr + group_base + hidden, gated_value, mask=mask)

    w_conv = tl.load(conv_weight_ptr + weight_base + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    conv_var = div_rn_f32(tl.sum(gated_value * gated_value, axis=0), float(HIDDEN_SIZE))
    gated_value_normed = gated_value * cuda_rsqrtf(conv_var + CONV_EPS) * (w_conv + 1.0)
    tl.store(
        gated_value_normed_ptr + group_base + hidden, gated_value_normed, mask=mask
    )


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


def _launch_qwen4_norm_gate_norm(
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
            SQRT_HIDDEN_SIZE=math.sqrt(hidden_size),
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
            num_warps=_gate_num_warps(block_size),
            enable_fp_fusion=False,
        )
    return gated_value, gated_value_normed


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
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Qwen4 PLE ``norm_key``, ``norm_query``, ``gate_reduce``, and ``norm_conv``.

    Matches the unfused CUDA eager / ``grouped_gemma_rmsnorm`` chain to within
    2 bf16 ULP (from fp32 reduction summation tree order amplified through
    ``sqrt(|gate|)``; unary/division ops match CUDA libdevice via
    ``sglang.kernels.numerics``).
    """

    if validate and not can_fuse_qwen4_norm_gate_norm(
        key, query, value, key_weight, query_weight, conv_weight
    ):
        raise ValueError("unsupported input for Qwen4 PLE norm_gate_norm")
    return _launch_qwen4_norm_gate_norm(
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        key_eps=key_eps,
        query_eps=query_eps,
        conv_eps=conv_eps,
    )
