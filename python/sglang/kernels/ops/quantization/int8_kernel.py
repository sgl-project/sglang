import logging
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_xpu

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
if _is_cuda:
    from sglang.kernels.ops.quantization.per_token_group_quant import (
        per_token_group_quant,
    )

logger = logging.getLogger(__name__)


@triton.jit
def _per_token_quant_int8(
    x_ptr,
    xq_ptr,
    scale_ptr,
    x_sum_ptr,
    stride_x,
    stride_xq,
    N,
    CAL_SUM: tl.constexpr,
    BLOCK: tl.constexpr,
    GENERIC_LIBDEVICE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr = False,
):
    # Adapted from https://github.com/InternLM/lmdeploy/blob/086481ed84b59bee3b8e4274e5fc69620040c048/lmdeploy/pytorch/kernels/cuda/w8a8_triton_kernels.py#L282
    row_id = tl.program_id(0)
    # int64 only when x has >= 2^31 elements; other shapes keep int32 offsets
    if USE_INT64_OFFSETS:
        row_id = row_id.to(tl.int64)

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(x_ptr + row_id * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    if GENERIC_LIBDEVICE:
        # `tl.extra.cuda.libdevice.round` lowers to `__nv_roundf`, which ROCm
        # Triton dropped and XPU cannot link; use the backend-agnostic libdevice.
        x_q = libdevice.round(x_q).to(tl.int8)
    else:
        x_q = tl.extra.cuda.libdevice.round(x_q).to(tl.int8)
    if CAL_SUM:
        x_sum = tl.sum(x, axis=0)
        tl.store(x_sum_ptr + row_id, x_sum.to(x_sum_ptr.dtype.element_ty))

    tl.store(xq_ptr + row_id * stride_xq + cols, x_q, mask=mask)
    tl.store(scale_ptr + row_id, scale_x.to(scale_ptr.dtype.element_ty))


def _per_token_quant_int8_cpu(x, scale_dtype, cal_sum):
    # Not on the CPU hot path (AMX GEMMs quantize activations internally).
    x_f = x.float()
    absmax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    x_q = torch.round(x_f * (127.0 / absmax)).to(torch.int8)
    scales = (absmax / 127.0).to(scale_dtype)
    if cal_sum:
        return x_q, scales, x_f.sum(dim=-1).to(x.dtype)
    return x_q, scales


def per_token_quant_int8(x, scale_dtype=torch.float32, cal_sum=False):
    if _is_cpu:
        return _per_token_quant_int8_cpu(x, scale_dtype, cal_sum)

    M = x.numel() // x.shape[-1]
    N = x.shape[-1]
    x_q = torch.empty_like(x, device=x.device, dtype=torch.int8)
    scales = torch.empty(x.shape[:-1] + (1,), device=x.device, dtype=scale_dtype)
    if cal_sum:
        x_sum = torch.empty(x.shape[:-1], device=x.device, dtype=x.dtype)
    else:
        x_sum = None
    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)

    assert x.is_contiguous()
    _per_token_quant_int8[(M,)](
        x,
        x_q,
        scales,
        x_sum,
        stride_x=x.stride(-2),
        stride_xq=x_q.stride(-2),
        N=N,
        CAL_SUM=cal_sum,
        BLOCK=BLOCK,
        GENERIC_LIBDEVICE=_is_hip or _is_xpu,
        USE_INT64_OFFSETS=x.numel() >= 2**31,
        num_warps=num_warps,
        num_stages=1,
    )
    if cal_sum:
        return x_q, scales, x_sum
    else:
        return x_q, scales


@triton.jit
def _per_token_quant_int8_with_weight_scales(
    x,
    xq,
    xs,
    weight_scale,
    scale_idx,
    expanded,
    M,
    K,
    N,
    NUM_SCALES,
    BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    GENERIC_LIBDEVICE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < M:
        _per_token_quant_int8(
            x, xq, xs, None, K, K, K, False, BLOCK, GENERIC_LIBDEVICE, USE_INT64_OFFSETS
        )
    else:
        rows = (pid - M) * SCALE_BLOCK + tl.arange(0, SCALE_BLOCK)
        mask = rows < N
        idx = tl.load(scale_idx + rows, mask=mask, other=0)
        valid = (idx >= 0) & (idx < NUM_SCALES)
        tl.device_assert(valid, "invalid weight scale index")
        scale = tl.load(weight_scale + idx, mask=mask & valid, other=float("nan"))
        tl.store(expanded + rows, scale, mask=mask)


def per_token_quant_int8_with_weight_scales(
    x: torch.Tensor, weight_scale: torch.Tensor, scale_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [M, K] and gather [N, 1] scales using indices in [0, num_scales)."""
    assert x.ndim == 2 and x.shape[1] > 0 and scale_idx.numel() < 2**31
    assert x.device == weight_scale.device == scale_idx.device
    assert scale_idx.dtype in (torch.int32, torch.int64)
    assert weight_scale.dtype == torch.float32 and weight_scale.numel() > 0
    assert (
        x.is_contiguous() and weight_scale.is_contiguous() and scale_idx.is_contiguous()
    )
    assert weight_scale.ndim == 1 and scale_idx.ndim == 2 and scale_idx.shape[1] == 1
    if x.is_cpu:
        expanded = weight_scale.index_select(0, scale_idx.flatten()).view(-1, 1)
        return (*_per_token_quant_int8_cpu(x, torch.float32, False), expanded)

    m, k = x.shape
    n = scale_idx.numel()
    xq = torch.empty_like(x, dtype=torch.int8)
    xs = x.new_empty((m, 1), dtype=torch.float32)
    expanded = weight_scale.new_empty((n, 1))
    if m == 0 and n == 0:
        return xq, xs, expanded

    block = triton.next_power_of_2(k)
    scale_block = 512
    # Extra programs read current checkpoint scales even on graph replay.
    grid = (m + triton.cdiv(n, scale_block),)
    _per_token_quant_int8_with_weight_scales[grid](
        x,
        xq,
        xs,
        weight_scale,
        scale_idx,
        expanded,
        m,
        k,
        n,
        weight_scale.numel(),
        BLOCK=block,
        SCALE_BLOCK=scale_block,
        GENERIC_LIBDEVICE=_is_hip or _is_xpu,
        USE_INT64_OFFSETS=x.numel() >= 2**31,
        num_warps=min(max(block // 256, 1), 8),
        num_stages=1,
    )
    return xq, xs, expanded


# Not fp8_kernel._per_token_group_quant_8bit: that kernel multiplies by 1 / scale and
# clamps int8 to -127 on ROCm, the non-CUDA platforms this path serves.
@triton.jit
def _per_token_group_quant_int8(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    # Stride of input
    y_stride,
    # Columns of input
    N,
    # Avoid to divide zero
    eps,
    # Information for int8
    int8_min,
    int8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr = False,
):
    """A Triton-accelerated function to perform per-token-group quantization on a
    tensor.

    This function converts the tensor values into int8 values.
    """
    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    # int64 only when x has >= 2^31 elements; other shapes keep int32 offsets
    if USE_INT64_OFFSETS:
        g_id = g_id.to(tl.int64)
    y_ptr += g_id * y_stride
    y_q_ptr += g_id * y_stride
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < N

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / int8_max
    y_q = tl.clamp(y / y_s, int8_min, int8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def per_token_group_quant_int8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Function to perform per-token-group quantization on an input tensor `x`.

    It converts the tensor values into signed int8 values and returns the
    quantized tensor along with the scaling factor used for quantization.

    Args:
        x: The input tensor with ndim >= 2.
        group_size: The group size used for quantization.
        eps: The minimum to avoid dividing zero.
        dtype: The dype of output tensor. Note that only `torch.int8` is supported for now.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The quantized tensor and the scaling factor for quantization.
    """
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    iinfo = torch.iinfo(dtype)
    int8_max = iinfo.max
    int8_min = iinfo.min

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    M = x.numel() // group_size
    N = group_size
    x_s = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )

    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    _per_token_group_quant_int8[(M,)](
        x,
        x_q,
        x_s,
        group_size,
        N,
        eps,
        int8_min=int8_min,
        int8_max=int8_max,
        BLOCK=BLOCK,
        USE_INT64_OFFSETS=x.numel() >= 2**31,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return x_q, x_s


def sglang_per_token_group_quant_int8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
):
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"
    assert dtype == torch.int8
    # per_token_group_quant bakes the int8 constants in ([-128, 127], eps 1e-10).
    assert eps == 1e-10, (
        f"per_token_group_quant bakes the absmax floor in at 1e-10, got {eps}"
    )

    return per_token_group_quant(x, group_size=group_size, out_dtype=dtype)
