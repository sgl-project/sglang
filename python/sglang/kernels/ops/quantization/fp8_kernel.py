# Copyright 2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import logging
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.quantization.fp8_utils import fp8_dtype_to_triton
from sglang.srt.environ import envs
from sglang.srt.utils import (
    ceil_align,
    is_cpu,
    is_cuda,
    is_gfx1250_supported,
    is_hip,
    is_musa,
    is_xpu,
)
from sglang.srt.utils.patch_torch import register_fake_if_exists

_is_hip = is_hip()
_is_gfx1250 = is_gfx1250_supported()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_xpu = is_xpu()
_is_cpu = is_cpu()
_use_aiter = envs.SGLANG_USE_AITER.get() and _is_hip

if _is_cuda:
    from sglang.kernels.ops.quantization.per_tensor_quant_fp8 import (
        per_tensor_quant_fp8 as sgl_per_tensor_quant_fp8,
    )
    from sglang.kernels.ops.quantization.per_token_group_quant import (
        per_token_group_quant,
    )
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8
elif _is_xpu:
    from sgl_kernel import sgl_per_tensor_quant_fp8
    from sgl_kernel import sgl_per_token_quant_fp8 as per_token_quant_fp8
elif _is_musa:
    import sgl_kernel  # noqa: F401 - load the MUSA operator registrations.

    from sglang.kernels.ops.quantization.per_tensor_quant_fp8 import (
        per_tensor_quant_fp8 as sgl_per_tensor_quant_fp8,
    )

    per_token_quant_fp8 = torch.ops.sgl_kernel._musa_per_token_quant_fp8.default
else:
    # define default functions
    def sgl_per_tensor_quant_fp8(
        input: torch.Tensor,
        output_q: torch.Tensor,
        output_s: torch.Tensor,
        is_static: bool = False,
    ) -> None:
        """Per-tensor FP8 quantization using native PyTorch operations."""
        x = input.float()
        if not is_static:
            scale = x.abs().amax().clamp(min=1e-12) / fp8_max
            output_s.copy_(scale.reshape_as(output_s))
        quantized = (x / output_s.reshape(())).clamp(fp8_min, fp8_max).to(fp8_dtype)
        output_q[: input.shape[0]].copy_(quantized)

    def per_token_quant_fp8(
        input: torch.Tensor,
        output_q: torch.Tensor,
        output_s: torch.Tensor,
    ) -> None:
        """Per-token FP8 quantization using native PyTorch operations."""
        x = input.float()
        num_tokens = input.shape[0]
        scale = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / fp8_max
        output_s[:num_tokens].view(num_tokens, 1).copy_(scale)
        quantized = (x / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
        output_q[:num_tokens].copy_(quantized)


if _is_musa:
    # per_token_group_quant is CUDA-only JIT; MUSA keeps the AOT v2 group-quant op.
    from sglang.kernels.ops.quantization import sgl_per_token_group_quant_8bit

if _is_hip and _use_aiter:
    try:
        from aiter import (  # v0.1.3
            dynamic_per_tensor_quant,
            dynamic_per_token_scaled_quant,
            static_per_tensor_quant,
        )
    except ImportError:
        raise ImportError("aiter is required when SGLANG_USE_AITER is set to True")

if _is_musa:

    @register_fake_if_exists("sgl_kernel::sgl_per_token_group_quant_8bit_v2")
    def _(
        input,
        output_q,
        output_s,
        group_size,
        eps,
        fp8_min,
        fp8_max,
        scale_ue8m0,
        fuse_silu_and_mul,
        masked_m,
    ):
        return


logger = logging.getLogger(__name__)


@lru_cache()
def is_fp8_fnuz() -> bool:
    if _is_hip:
        # only device 0 is checked, this assumes MI300 platforms are homogeneous
        return "gfx94" in torch.cuda.get_device_properties(0).gcnArchName
    return False


if is_fp8_fnuz():
    fp8_dtype = torch.float8_e4m3fnuz
    fp8_max = 224.0
else:
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
fp8_min = -fp8_max


def saturate_to_fp8_range(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Clamp to the representable range of ``dtype``, leaving NaN untouched.

    The two FP8 types disagree on overflow. ``float8_e4m3fn`` saturates to its
    max finite value, but ``float8_e4m3fnuz`` has no infinity, so its eager cast
    returns NaN (``0x80``) for every magnitude at or above 256.0. Clamping first
    gives both types the saturating behaviour, which keeps the fused Triton
    commit kernel and the eager fallback byte-identical on ROCm and avoids
    writing NaN into a committed KV slot.

    Note this is the *representable* limit from ``torch.finfo``, not the
    conservative ``fp8_max`` above: clamping at 224.0 would pull values that
    eager rounds to 240.0 down a step and lose precision.
    """
    limit = torch.finfo(dtype).max
    # clamp propagates NaN rather than folding it onto a bound: the CUDA/ROCm
    # kernel returns the input early for NaN, and the CPU one leaves it to
    # std::min/std::max, which return the NaN operand.
    return value.clamp(-limit, limit)


@triton.jit
def _block_quant_fp8_kernel(
    x_ptr,
    output_ptr,
    scale_ptr,
    num_rows,
    num_columns,
    stride_x_row,
    stride_x_column,
    stride_output_row,
    stride_output_column,
    stride_scale_row,
    stride_scale_column,
    eps,
    quant_min,
    quant_max,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    TILE_COLUMNS: tl.constexpr,
):
    """Quantize one logical 2D block per Triton program."""
    block_row = tl.program_id(0)
    block_column = tl.program_id(1)
    row_start = block_row * BLOCK_ROWS
    column_offsets = block_column * BLOCK_COLUMNS + tl.arange(0, TILE_COLUMNS)
    column_mask = (column_offsets < num_columns) & (
        column_offsets < (block_column + 1) * BLOCK_COLUMNS
    )

    block_amax = 0.0
    for row_offset in tl.range(0, BLOCK_ROWS):
        row = row_start + row_offset
        values = tl.load(
            x_ptr + row * stride_x_row + column_offsets * stride_x_column,
            mask=(row < num_rows) & column_mask,
            other=0.0,
        ).to(tl.float32)
        block_amax = tl.maximum(block_amax, tl.max(tl.abs(values)))

    scale = tl.maximum(block_amax, eps) / quant_max
    inverse_scale = 1.0 / scale
    for row_offset in tl.range(0, BLOCK_ROWS):
        row = row_start + row_offset
        mask = (row < num_rows) & column_mask
        values = tl.load(
            x_ptr + row * stride_x_row + column_offsets * stride_x_column,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        quantized = tl.clamp(values * inverse_scale, quant_min, quant_max).to(
            output_ptr.dtype.element_ty
        )
        tl.store(
            output_ptr
            + row * stride_output_row
            + column_offsets * stride_output_column,
            quantized,
            mask=mask,
        )

    tl.store(
        scale_ptr + block_row * stride_scale_row + block_column * stride_scale_column,
        scale,
    )


def _block_quant_fp8_torch(
    x: torch.Tensor,
    block_shape: Tuple[int, int],
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch reference and non-CUDA fallback for :func:`block_quant_fp8`."""
    block_rows, block_columns = block_shape
    num_rows, num_columns = x.shape
    padded_rows = triton.cdiv(num_rows, block_rows) * block_rows
    padded_columns = triton.cdiv(num_columns, block_columns) * block_columns
    padded = F.pad(x, (0, padded_columns - num_columns, 0, padded_rows - num_rows))
    blocks = padded.view(
        padded_rows // block_rows,
        block_rows,
        padded_columns // block_columns,
        block_columns,
    )
    scales = blocks.abs().float().amax(dim=(1, 3)).clamp(min=eps) / fp8_max
    quantized = (
        (blocks.float() / scales[:, None, :, None])
        .clamp(min=fp8_min, max=fp8_max)
        .to(fp8_dtype)
        .reshape(padded_rows, padded_columns)
    )
    return quantized[:num_rows, :num_columns].contiguous(), scales.contiguous()


def block_quant_fp8(
    x: torch.Tensor,
    block_shape: Tuple[int, int],
    eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D tensor into FP8 blocks.

    The quantized tensor retains its logical shape, including partial row or
    column blocks. The returned scale tensor has shape
    ``(ceil(M / block_rows), ceil(K / block_columns))``.
    """
    if x.ndim != 2:
        raise ValueError(f"block_quant_fp8 expects a 2D tensor, got shape {x.shape}.")
    if len(block_shape) != 2 or min(block_shape) <= 0:
        raise ValueError(
            f"block_shape must contain two positive values, got {block_shape}."
        )
    if not x.is_floating_point():
        raise TypeError(f"block_quant_fp8 expects floating-point input, got {x.dtype}.")
    if 0 in x.shape:
        raise ValueError(f"block_quant_fp8 expects a non-empty tensor, got {x.shape}.")

    block_rows, block_columns = int(block_shape[0]), int(block_shape[1])
    normalized_block_shape = (block_rows, block_columns)
    if not x.is_cuda:
        return _block_quant_fp8_torch(x, normalized_block_shape, eps)

    num_rows, num_columns = x.shape
    output = torch.empty(x.shape, dtype=fp8_dtype, device=x.device)
    scales = torch.empty(
        (triton.cdiv(num_rows, block_rows), triton.cdiv(num_columns, block_columns)),
        dtype=torch.float32,
        device=x.device,
    )
    tile_columns = triton.next_power_of_2(block_columns)
    _block_quant_fp8_kernel[scales.shape](
        x,
        output,
        scales,
        num_rows,
        num_columns,
        x.stride(0),
        x.stride(1),
        output.stride(0),
        output.stride(1),
        scales.stride(0),
        scales.stride(1),
        eps,
        fp8_min,
        fp8_max,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
        TILE_COLUMNS=tile_columns,
        num_warps=min(max(tile_columns // 32, 1), 8),
        num_stages=1,
    )
    return output, scales


@triton.jit
def _per_token_group_quant_8bit(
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
    # Information for float8
    bit8_min,
    bit8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group quantization on a
    tensor.

    This function converts the tensor values into float8 values.
    """
    # Map the program id to the row of X and Y it should compute. Row offsets
    # pass int32 once numel > 2^31.
    g_id = tl.program_id(0).to(tl.int64)
    y_ptr += g_id * y_stride
    y_q_ptr += g_id * y_stride
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < N

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / bit8_max
    y_s_inv = 1.0 / y_s
    y_q = tl.clamp(y * y_s_inv, bit8_min, bit8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


@triton.jit
def _per_token_group_quant_8bit_rows(
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    M,
    N,
    eps,
    bit8_min,
    bit8_max,
    ROWS: tl.constexpr,
    TILE_A: tl.constexpr,
    TILE_B: tl.constexpr,
):
    """_per_token_group_quant_8bit for ROWS groups a program. TILE_A + TILE_B columns cover
    a group; where N is their sum no lane works on padding."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    cols = tl.arange(0, TILE_A)
    offs_a = rows[:, None] * N + cols[None, :]
    mask_a = row_mask[:, None]
    y_a = tl.load(y_ptr + offs_a, mask=mask_a, other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(y_a), axis=1)
    if TILE_B > 0:
        cols_b = TILE_A + tl.arange(0, TILE_B)
        offs_b = rows[:, None] * N + cols_b[None, :]
        mask_b = row_mask[:, None] & (cols_b < N)[None, :]
        y_b = tl.load(y_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
        absmax = tl.maximum(absmax, tl.max(tl.abs(y_b), axis=1))
    y_s = tl.maximum(absmax, eps) / bit8_max
    y_s_inv = (1.0 / y_s)[:, None]
    dtype = y_q_ptr.dtype.element_ty
    y_q = tl.clamp(y_a * y_s_inv, bit8_min, bit8_max).to(dtype)
    tl.store(y_q_ptr + offs_a, y_q, mask=mask_a)
    if TILE_B > 0:
        y_q = tl.clamp(y_b * y_s_inv, bit8_min, bit8_max).to(dtype)
        tl.store(y_q_ptr + offs_b, y_q, mask=mask_b)
    tl.store(y_s_ptr + rows, y_s, mask=row_mask)


# Groups from which gfx1250 runs _per_token_group_quant_8bit_rows. Measured; with fewer
# groups a program each finds a free CU and is as fast.
_GFX1250_ROWS_MIN_GROUPS = 2048
# The widest group for which its one warp needs at most 512 registers a lane. Measured, as
# is the multiple of 64: with other widths most rows start inside a cache line.
_GFX1250_ROWS_MAX_GROUP = 6144


@triton.jit
def _per_token_group_quant_8bit_colmajor(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    # Stride from one column to the next of y_s
    y_s_col_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    bit8_min,
    bit8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group
    quantization on a tensor.
    This function converts the tensor values into float8 values.
    """
    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    y_ptr += g_id.to(tl.int64) * group_size
    y_q_ptr += g_id.to(tl.int64) * group_size

    # Convert g_id the flattened block coordinate to 2D so we can index
    # into the output y_scales matrix
    blocks_per_row = y_num_columns // group_size
    scale_col = g_id % blocks_per_row
    scale_row = g_id // blocks_per_row
    y_s_ptr += scale_col * y_s_col_stride + scale_row

    cols = tl.arange(0, BLOCK)  # group_size <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / bit8_max
    if SCALE_UE8M0:
        y_s = tl.exp2(tl.ceil(tl.log2(tl.abs(y_s))))
    y_q = tl.clamp(y / y_s, bit8_min, bit8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def _per_token_group_quant_8bit_raw(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = fp8_dtype,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    *,
    output_q: Optional[torch.Tensor] = None,
    output_s: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Function to perform per-token-group quantization on an input tensor `x`.

    It converts the tensor values into signed float8 values and returns the
    quantized tensor along with the scaling factor used for quantization.

    Args:
        x: The input tensor with ndim >= 2.
        group_size: The group size used for quantization.
        eps: The minimum to avoid dividing zero.
        dtype: The dype of output tensor.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The quantized tensor and the scaling factor for quantization.
    """
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    if _is_hip:
        if dtype == torch.int8:
            bit8_max = 127.0
        else:
            # fp8 range is device-dependent on ROCm: e4m3fnuz (max 224.0) on
            # gfx94x vs e4m3fn (max 448.0) on gfx95x. Use the device-resolved
            # module constant instead of hardcoding the gfx94x value.
            bit8_max = fp8_max
        bit8_min = -bit8_max  # TODO incorrect for int8
    else:
        if dtype == torch.int8:
            info = torch.iinfo(dtype)
        else:
            info = torch.finfo(dtype)
        bit8_max = info.max
        bit8_min = info.min

    x_q = (
        output_q
        if output_q is not None
        else torch.empty_like(x, device=x.device, dtype=dtype)
    )
    x_s = (
        output_s
        if output_s is not None
        else create_per_token_group_quant_fp8_output_scale(
            x_shape=x.shape,
            device=x.device,
            group_size=group_size,
            column_major_scales=column_major_scales,
            scale_tma_aligned=scale_tma_aligned,
            scale_ue8m0=False,
        )
    )

    M = x.numel() // group_size
    N = group_size

    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    if column_major_scales:
        _per_token_group_quant_8bit_colmajor[(M,)](
            x,
            x_q,
            x_s,
            group_size,
            x.shape[1],
            x_s.stride(1),
            eps,
            bit8_min=bit8_min,
            bit8_max=bit8_max,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
            SCALE_UE8M0=scale_ue8m0,
        )
    elif (
        _is_gfx1250
        and M >= _GFX1250_ROWS_MIN_GROUPS
        and N <= _GFX1250_ROWS_MAX_GROUP
        and N % 64 == 0
    ):
        assert not scale_ue8m0
        tile_a = triton.next_power_of_2(N + 1) // 2
        rest = N - tile_a
        _per_token_group_quant_8bit_rows[(triton.cdiv(M, 2),)](
            x,
            x_q,
            x_s,
            M,
            N,
            eps,
            bit8_min=bit8_min,
            bit8_max=bit8_max,
            ROWS=2,
            TILE_A=tile_a,
            TILE_B=triton.next_power_of_2(rest) if rest else 0,
            num_warps=1,
            num_stages=1,
        )
    else:
        assert not scale_ue8m0
        _per_token_group_quant_8bit[(M,)](
            x,
            x_q,
            x_s,
            group_size,
            N,
            eps,
            bit8_min=bit8_min,
            bit8_max=bit8_max,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    if scale_ue8m0:
        from deep_gemm import transform_sf_into_required_layout

        x_s = transform_sf_into_required_layout(
            x_s,
            num_groups=None,
            mn=x_q.shape[0],
            k=x_q.shape[1],
            recipe=(1, group_size, group_size),
            is_sfa=True,
        )

    return x_q, x_s


def create_per_token_group_quant_fp8_output_scale(
    x_shape,
    device,
    group_size,
    column_major_scales: bool,
    scale_tma_aligned: bool,
    scale_ue8m0: bool,
):
    if scale_ue8m0:
        if column_major_scales and scale_tma_aligned:
            *x_batch, x_q_mn, x_q_k = x_shape
            x_s_mn, x_s_k = x_q_mn, x_q_k // group_size
            aligned_mn = ceil_align(x_s_mn, 4)
            aligned_k = ceil_align(x_s_k, 4)
            # TODO(FIXME): Fix cuda kernel and recover here to empty.
            return torch.empty(
                (*x_batch, aligned_k // 4, aligned_mn),
                device=device,
                dtype=torch.int,
            ).transpose(-1, -2)[..., :x_s_mn, :]
        else:
            assert not column_major_scales, (
                "column_major_scales requires scale_tma_aligned=True "
                "when scale_ue8m0 is enabled"
            )
            # Row-major UE8M0 keeps the scale as float32 power-of-two values,
            # matching deep_gemm.ceil_to_ue8m0 and deep_gemm.fp8_einsum.
            return torch.empty(
                x_shape[:-1] + (x_shape[-1] // group_size,),
                device=device,
                dtype=torch.float32,
            )
    elif column_major_scales:
        if scale_tma_aligned:
            # TODO extract "align" function
            # aligned to 4 * sizeof(float)
            aligned_size = (x_shape[-2] + 3) // 4 * 4
            # `...` so batched (e.g. masked [E, T, H]) shapes slice the token
            # axis, not dim 0.
            return torch.empty(
                x_shape[:-2] + (x_shape[-1] // group_size, aligned_size),
                device=device,
                dtype=torch.float32,
            ).transpose(-1, -2)[..., : x_shape[-2], :]
        else:
            return torch.empty(
                (x_shape[-1] // group_size,) + x_shape[:-1],
                device=device,
                dtype=torch.float32,
            ).permute(-1, -2)
    else:
        return torch.empty(
            x_shape[:-1] + (x_shape[-1] // group_size,),
            device=device,
            dtype=torch.float32,
        )


# AOT v2 (the MUSA path) runtime-switches on these; the JIT
# per_token_group_quant kernel also templates on 256.
_MUSA_KERNEL_SUPPORTED_GROUP_SIZES = (16, 32, 64, 128)
_V3_KERNEL_SUPPORTED_GROUP_SIZES = (16, 32, 64, 128, 256)


def _run_per_token_group_quant_8bit_kernel(
    x: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    scale_ue8m0: bool,
    fuse_silu_and_mul: bool,
    masked_m: Optional[torch.Tensor],
) -> None:
    """Quantize into caller-owned ``x_q`` / ``x_s``.

    CUDA uses JIT kernels with a fixed absmax floor and dtype-derived range.
    The trait kernel handles FP32 power-of-two scales for flat BF16 group32
    on Hopper; other FP32 power-of-two cases use v2. MUSA keeps the AOT op.
    """
    if _is_musa:
        sgl_per_token_group_quant_8bit(
            x,
            x_q,
            x_s,
            group_size,
            eps,
            fp8_min,
            fp8_max,
            scale_ue8m0,
            fuse_silu_and_mul,
            masked_m,
            enable_v2=True,
        )
        return

    if (
        scale_ue8m0
        and x_s.dtype == torch.float32
        and not (
            x.dtype == torch.bfloat16
            and x.ndim == 2
            and (x_s.is_contiguous() or x_s.stride(0) == 1)
            and x_q.dtype == fp8_dtype
            and group_size == 32
            and eps == 1e-10
            and not fuse_silu_and_mul
            and masked_m is None
        )
    ):
        from sglang.kernels.ops.quantization.per_token_group_quant_8bit_v2 import (
            per_token_group_quant_8bit_v2,
        )

        per_token_group_quant_8bit_v2(
            input=x,
            output_q=x_q,
            output_s=x_s,
            group_size=group_size,
            scale_ue8m0=scale_ue8m0,
            fuse_silu_and_mul=fuse_silu_and_mul,
            masked_m=masked_m,
        )
        return

    assert eps == 1e-10, (
        f"per_token_group_quant bakes the absmax floor in at 1e-10, got {eps}"
    )
    per_token_group_quant(
        x,
        x_q,
        x_s,
        group_size,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
    )


def sglang_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    *,
    output_q: Optional[torch.Tensor] = None,
    output_s: Optional[torch.Tensor] = None,
):
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    if (
        group_size == x.shape[-1]
        and x.dim() == 2
        and not (column_major_scales or scale_ue8m0 or fuse_silu_and_mul)
        and masked_m is None
    ):
        # Whole-row group quant is per-token quant; route to the dedicated
        # kernel (same [T, 1] scale shape) instead of a group kernel that
        # would need arbitrary group sizes.
        if output_q is not None and output_q.dtype != fp8_dtype:
            return _per_token_group_quant_8bit_raw(
                x,
                group_size,
                dtype=output_q.dtype,
                output_q=output_q,
                output_s=output_s,
            )
        return sglang_per_token_quant_fp8(x, output_q=output_q, output_s=output_s)

    out_shape = (*x.shape[:-1], x.shape[-1] // (2 if fuse_silu_and_mul else 1))

    x_q = (
        output_q
        if output_q is not None
        else torch.empty(out_shape, device=x.device, dtype=fp8_dtype)
    )
    x_s = (
        output_s
        if output_s is not None
        else create_per_token_group_quant_fp8_output_scale(
            x_shape=out_shape,
            device=x.device,
            group_size=group_size,
            column_major_scales=column_major_scales,
            scale_tma_aligned=scale_tma_aligned,
            scale_ue8m0=scale_ue8m0,
        )
    )

    if x.shape[0] > 0:
        _run_per_token_group_quant_8bit_kernel(
            x,
            x_q,
            x_s,
            group_size,
            eps,
            scale_ue8m0=scale_ue8m0,
            fuse_silu_and_mul=fuse_silu_and_mul,
            masked_m=masked_m,
        )

    return x_q, x_s


def sglang_per_token_group_quant_fp8_row_padded(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    row_alignment: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token-group quant writing into row-padded buffers (col-major scales).

    The cutlass fp8_blockwise_scaled_mm wrapper pads mat_a / scales_a to a
    multiple of 4 rows on every call (a zeros fill + a cat for each of mat_a
    and scales_a). Allocating the quant outputs with rows already aligned to
    ``row_alignment`` makes the wrapper's pad_tensor() short-circuit (pad_rows
    == 0), removing 2x fill + 2x cat kernels per GEMM. Rows in [m, m_pad) are
    zero-filled to match the legacy pad_tensor contract so the padded GEMM is
    bit-exact; the caller still slices the GEMM output back to m.
    """
    assert x.dim() == 2, "row-padded quant expects a 2D input"
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` must be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    supported_group_sizes = (
        _MUSA_KERNEL_SUPPORTED_GROUP_SIZES
        if _is_musa
        else _V3_KERNEL_SUPPORTED_GROUP_SIZES
    )
    if group_size not in supported_group_sizes:
        # Keep the legacy unpadded path and let the GEMM wrapper do the padding.
        return sglang_per_token_group_quant_fp8(
            x, group_size, eps, column_major_scales=True
        )

    m, k = x.shape
    m_pad = ceil_align(m, row_alignment)
    # mat_a buffer: (m_pad, k) row-major fp8
    x_q = torch.empty((m_pad, k), device=x.device, dtype=fp8_dtype)
    # scales_a buffer: column-major (stride(0) == 1), shape (m_pad, k // group)
    x_s = torch.empty(
        (k // group_size, m_pad), device=x.device, dtype=torch.float32
    ).transpose(0, 1)
    if m > 0:
        _run_per_token_group_quant_8bit_kernel(
            x,
            x_q[:m],
            x_s[:m],
            group_size,
            eps,
            scale_ue8m0=False,
            fuse_silu_and_mul=False,
            masked_m=None,
        )
    if m_pad != m:
        # Tail rows feed the cutlass GEMM's padded region; zero them so the padded
        # GEMM stays bit-exact with the legacy pad_tensor path (torch.empty is garbage).
        x_q[m:].zero_()
        x_s[m:].zero_()
    return x_q, x_s


def sglang_per_token_quant_fp8(
    x: torch.Tensor,
    dtype: torch.dtype = fp8_dtype,
    *,
    output_q: Optional[torch.Tensor] = None,
    output_s: Optional[torch.Tensor] = None,
):
    assert x.is_contiguous(), "`x` is not contiguous"

    x_q = (
        output_q
        if output_q is not None
        else torch.empty_like(x, device=x.device, dtype=dtype)
    )
    x_s = (
        output_s
        if output_s is not None
        else torch.empty(
            x.shape[0],
            1,
            device=x.device,
            dtype=torch.float32,
        )
    )

    per_token_quant_fp8(x, x_q, x_s)

    return x_q, x_s


if _is_cuda:
    per_token_group_quant_fp8 = sglang_per_token_group_quant_fp8
elif _is_cpu:

    def per_token_group_quant_fp8(
        x: torch.Tensor,
        group_size: int,
        eps: float = 1e-10,
        dtype: torch.dtype = fp8_dtype,
        column_major_scales: bool = False,
        scale_tma_aligned: bool = False,
        scale_ue8m0: bool = False,
        fuse_silu_and_mul: bool = False,
        masked_m: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert dtype == torch.float8_e4m3fn
        assert not column_major_scales
        assert not scale_tma_aligned
        assert not scale_ue8m0
        assert not fuse_silu_and_mul
        assert masked_m is None
        return torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_cpu(
            x, group_size, eps
        )
else:
    per_token_group_quant_fp8 = _per_token_group_quant_8bit_raw


@triton.jit
def _static_quant_fp8(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    y_s_repeat_ptr,
    # Stride of input
    y_stride,
    # Columns of input
    N,
    # Information for float8
    fp8_min,
    fp8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
    FP8_DTYPE: tl.constexpr,
    REPEAT_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """A Triton-accelerated function to perform quantization using the given scale on a
    tensor

    This function converts the tensor values into float8 values.
    """
    # Map the program id to the row of X and Y it should compute. Row offsets
    # pass int32 once numel > 2^31 (e.g. 85k tokens x 25600 features).
    g_id = tl.program_id(0).to(tl.int64)
    y_ptr += g_id * y_stride
    y_q_ptr += g_id * y_stride
    if REPEAT_SCALE:
        y_s_repeat_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < N

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_s = tl.load(y_s_ptr).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    y_s_inv = 1.0 / y_s
    y_q = tl.clamp(y * y_s_inv, fp8_min, fp8_max).to(FP8_DTYPE)

    tl.store(y_q_ptr + cols, y_q.to(tl.uint8, bitcast=True), mask=mask)
    if REPEAT_SCALE:
        tl.store(y_s_repeat_ptr, y_s)


def static_quant_fp8(
    x: torch.Tensor,
    x_s: torch.Tensor,
    repeat_scale: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Function to perform static quantization using the given scale on an input tensor `x`.

    It converts the tensor values into signed float8 values and returns the
    quantized tensor along with the scaling factor used for quantization.

    Args:
        x: The input tensor with ndim >= 2.
        x_s: The quantization scale.
        repeat_scale: Whether to broadcast per-tensor scale to per-channel scale.
        dtype: The dype of output tensor.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The quantized tensor and the scaling factor for quantization.
    """
    assert x.is_contiguous(), "`x` is not contiguous"
    assert x_s.numel() == 1, "only supports per-tensor scale"

    if _is_cpu:
        x_q_2d, _ = torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8_cpu(
            x.reshape(-1, x.shape[-1]), x_s
        )
        x_q = x_q_2d.reshape(x.shape)
        if repeat_scale:
            return x_q, x_s.repeat(x.numel() // x.shape[-1]).view(-1, 1)
        return x_q, x_s

    x_q = torch.empty_like(x, device=x.device, dtype=fp8_dtype)
    M = x.numel() // x.shape[-1]
    N = x.shape[-1]
    if repeat_scale:
        x_s_repeat = torch.empty(
            (M, 1),
            device=x.device,
            dtype=torch.float32,
        )
    else:
        x_s_repeat = None

    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    pdl_kwargs = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _static_quant_fp8[(M,)](
        x,
        x_q.view(torch.uint8),
        x_s,
        x_s_repeat,
        N,
        N,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        BLOCK=BLOCK,
        FP8_DTYPE=fp8_dtype_to_triton(fp8_dtype),
        REPEAT_SCALE=repeat_scale,
        num_warps=num_warps,
        num_stages=num_stages,
        **pdl_kwargs,
    )
    x_s = x_s_repeat if repeat_scale else x_s
    return x_q, x_s


# universal entry point, for testing purposes


@triton.jit
def _per_tensor_quant_mla_fp8_stage1(
    x_ptr,
    x_s_ptr,
    head_size,
    x_stride_h,
    x_stride_s,
    eps,
    fp8_max,
    BLOCK_SIZE: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < head_size

    x_ptr += head_id * x_stride_h + seq_id * x_stride_s
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    _absmax = tl.maximum(tl.max(tl.abs(x)), eps)

    tl.atomic_max(x_s_ptr, _absmax / fp8_max)


@triton.jit
def _per_tensor_quant_mla_fp8_stage2(
    x_ptr,
    x_s_ptr,
    x_q_ptr,
    num_seq,
    head_size,
    x_stride_h,
    x_stride_s,
    fp8_min,
    fp8_max,
    FP8_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < head_size

    x_s = tl.load(x_s_ptr)
    x_s_inv = 1.0 / x_s

    x_ptr += head_id * x_stride_h + seq_id * x_stride_s
    x_q_ptr += head_id * num_seq * head_size + seq_id * head_size

    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    x_q = tl.clamp(x * x_s_inv, fp8_min, fp8_max).to(FP8_DTYPE)
    tl.store(x_q_ptr + offset, x_q.to(tl.uint8, bitcast=True), mask=mask)


def per_tensor_quant_mla_fp8(
    x: torch.Tensor, x_s_out: torch.Tensor, eps: float = 1e-12
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    This function quantizes input values to float8 values with tensor-wise quantization
    and specialized for mla absorbed case.
    """
    assert x.dim() == 3, "`x` is not a 3d-tensor"
    assert (
        x_s_out.shape == (1,)
        and x_s_out.dtype == torch.float32
        and x_s_out.device == x.device
    )

    x_q = x.new_empty(x.size(), dtype=fp8_dtype)

    num_head, num_seq, head_size = x.shape
    BLOCK_SIZE = triton.next_power_of_2(head_size)
    grid = (num_seq, num_head)

    _per_tensor_quant_mla_fp8_stage1[grid](
        x,
        x_s_out,
        head_size,
        x.stride(0),
        x.stride(1),
        eps,
        fp8_max,
        BLOCK_SIZE,
    )
    _per_tensor_quant_mla_fp8_stage2[grid](
        x,
        x_s_out,
        x_q.view(torch.uint8),
        num_seq,
        head_size,
        x.stride(0),
        x.stride(1),
        fp8_min,
        fp8_max,
        fp8_dtype_to_triton(fp8_dtype),
        BLOCK_SIZE,
    )

    return x_q, x_s_out


@triton.jit
def _per_token_group_quant_mla_deep_gemm_masked_fp8(
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    masked_m_ptr,
    group_size,
    y_stride_b,
    y_stride_t,
    y_q_stride_b,
    y_q_stride_t,
    y_s_stride_b,
    y_s_stride_g,
    eps,
    fp8_min,
    fp8_max,
    FP8_DTYPE: tl.constexpr,
    NUM_GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group
    quantization on a tensor for deep_gemm grouped_gemm_masked.
    This function converts the tensor values into float8 values.
    y and y_q: (b, t, k)
    y_s: (b, k//group_size, t)
    """
    t_id = tl.program_id(0)
    b_id = tl.program_id(1)

    y_ptr += b_id * y_stride_b + t_id * y_stride_t
    y_q_ptr += b_id * y_q_stride_b + t_id * y_q_stride_t
    y_s_ptr += b_id * y_s_stride_b + t_id

    if t_id == 0:
        tl.store(masked_m_ptr + b_id, tl.num_programs(0))

    cols = tl.arange(0, BLOCK)  # group_size <= BLOCK
    mask = cols < group_size

    for gid in range(NUM_GROUP):
        y = tl.load(y_ptr + gid * group_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
        y_s = _absmax / fp8_max
        y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(FP8_DTYPE)

        tl.store(
            y_q_ptr + gid * group_size + cols,
            y_q.to(tl.uint8, bitcast=True),
            mask=mask,
        )
        tl.store(y_s_ptr + gid * y_s_stride_g, y_s)


def per_token_group_quant_mla_deep_gemm_masked_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-12,
    dtype: torch.dtype = fp8_dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    This function quantizes input values to float8 values with per-token-group-quantization
    for deep_gemm grouped_gemm_masked and specialized for mla absorbed case.
    """
    assert x.dim() == 3, "`x` is not a 3d-tensor"

    b, m, k = x.shape
    aligned_m = (m + 255) // 256 * 256  # 256 is the max block_m of the gemm kernel
    num_tiles_k = k // group_size
    assert num_tiles_k * group_size == k, f"k % {group_size} must be zero"

    x_q = x.new_empty((b, aligned_m, k), dtype=dtype)
    x_s = x.new_empty((b, num_tiles_k, aligned_m), dtype=torch.float32)
    masked_m = x.new_empty((b,), dtype=torch.int32)

    BLOCK_SIZE = triton.next_power_of_2(group_size)
    grid = (m, b)

    _per_token_group_quant_mla_deep_gemm_masked_fp8[grid](
        x,
        x_q.view(torch.uint8),
        x_s,
        masked_m,
        group_size,
        x.stride(0),
        x.stride(1),
        x_q.stride(0),
        x_q.stride(1),
        x_s.stride(0),
        x_s.stride(1),
        eps,
        -fp8_max,
        fp8_max,
        fp8_dtype_to_triton(dtype),
        num_tiles_k,
        BLOCK_SIZE,
    )

    return x_q, x_s.transpose(1, 2), masked_m, m, aligned_m


"""
Quantize input tensor to FP8 (8-bit floating point) format.

Args:
    input (torch.Tensor): Input tensor to be quantized
    scale (Optional[torch.Tensor]): Pre-computed scaling factor for static quantization.
        If None, scales will be computed dynamically.
    num_token_padding (Optional[int]): If specified, pad the first dimension
        of the output to at least this value.
    use_per_token_if_dynamic (bool): When using dynamic scaling (scale=None),
        determines the quantization granularity:
        - True: compute scale per token
        - False: compute single scale per tensor

Returns:
    Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
        - quantized_tensor: The FP8 quantized version of input
        - scale_tensor: The scaling factors used for quantization

Raises:
    AssertionError: If input is not 2D or if static scale's numel != 1
"""
if _is_hip:

    def _native_dynamic_per_token_quant_fp8(output, input, scale):
        """Native PyTorch fallback for dynamic per-token FP8 quantization when AITER is disabled."""
        M, N = input.shape
        eps = 1e-12
        # Compute per-token scale
        absmax = input.abs().amax(dim=1, keepdim=True)
        absmax = torch.clamp(absmax, min=eps)
        scale_val = absmax / fp8_max
        scale.copy_(scale_val)
        # Quantize
        output_data = torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype)
        output.copy_(output_data)

    def _native_dynamic_per_tensor_quant_fp8(output, input, scale):
        """Native PyTorch fallback for dynamic per-tensor FP8 quantization when AITER is disabled."""
        eps = 1e-12
        absmax = input.abs().max()
        absmax = torch.clamp(absmax, min=eps)
        scale_val = absmax / fp8_max
        # Use copy_ instead of fill_ with .item() to avoid CPU-GPU sync
        scale.view(-1).copy_(scale_val.view(-1))
        # Quantize
        output_data = torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype)
        output.copy_(output_data)

    def _native_static_quant_fp8(output, input, scale):
        """Native PyTorch fallback for static FP8 quantization when AITER is disabled."""
        # Use tensor directly instead of .item() to avoid CPU-GPU sync
        output_data = torch.clamp(input / scale, fp8_min, fp8_max).to(fp8_dtype)
        output.copy_(output_data)

    def scaled_fp8_quant(
        input: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        num_token_padding: Optional[int] = None,
        use_per_token_if_dynamic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert input.ndim == 2, f"Expected 2D input tensor, got {input.ndim}D"
        shape = input.shape
        if num_token_padding:
            shape = (max(num_token_padding, input.shape[0]), shape[1])
        output = torch.empty(shape, device=input.device, dtype=fp8_dtype)

        if scale is None:
            # Dynamic scaling
            if use_per_token_if_dynamic:
                scale = torch.empty(
                    (shape[0], 1), device=input.device, dtype=torch.float32
                )
                if _use_aiter:
                    dynamic_per_token_scaled_quant(output, input, scale)
                else:
                    _native_dynamic_per_token_quant_fp8(output, input, scale)
            else:
                scale = torch.empty(1, device=input.device, dtype=torch.float32)
                if _use_aiter:
                    dynamic_per_tensor_quant(output, input, scale)
                else:
                    _native_dynamic_per_tensor_quant_fp8(output, input, scale)
        else:
            # Static scaling
            assert scale.numel() == 1, (
                f"Expected scalar scale, got numel={scale.numel()}"
            )
            if _use_aiter:
                static_per_tensor_quant(output, input, scale)
            else:
                _native_static_quant_fp8(output, input, scale)

        return output, scale

elif _is_cpu:

    def scaled_fp8_quant(
        input: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        num_token_padding: Optional[int] = None,
        use_per_token_if_dynamic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert input.ndim == 2, f"Expected 2D input tensor, got {input.ndim}D"
        per_token = scale is None and use_per_token_if_dynamic
        if per_token:
            output, scale = torch.ops.sgl_kernel.sgl_per_token_quant_fp8_cpu(input)
        else:
            output, computed_scale = torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8_cpu(
                input, scale
            )
            if scale is None:
                scale = computed_scale

        num_rows = input.shape[0]
        if num_token_padding and num_token_padding > num_rows:
            padded = output.new_zeros((num_token_padding, input.shape[1]))
            padded[:num_rows] = output
            output = padded
            if per_token:
                padded_scale = scale.new_zeros((num_token_padding, 1))
                padded_scale[:num_rows] = scale
                scale = padded_scale
        return output, scale

else:

    def scaled_fp8_quant(
        input: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        num_token_padding: Optional[int] = None,
        use_per_token_if_dynamic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert input.ndim == 2, f"Expected 2D input tensor, got {input.ndim}D"
        shape = input.shape
        if num_token_padding:
            shape = (max(num_token_padding, input.shape[0]), shape[1])
        output = torch.empty(shape, device=input.device, dtype=fp8_dtype)

        if scale is None:
            # Dynamic scaling
            if use_per_token_if_dynamic:
                scale = torch.empty(
                    (shape[0], 1), device=input.device, dtype=torch.float32
                )
                per_token_quant_fp8(input, output, scale)
            else:
                scale = torch.zeros(1, device=input.device, dtype=torch.float32)
                sgl_per_tensor_quant_fp8(
                    input, output, scale, is_static=False
                )  # False for dynamic
        else:
            # Static scaling
            assert scale.numel() == 1, (
                f"Expected scalar scale, got numel={scale.numel()}"
            )
            sgl_per_tensor_quant_fp8(
                input, output, scale, is_static=True
            )  # True for static

        return output, scale


@triton.jit
def _dequant_group_fp8_kernel(
    X, S, Y, M, K: tl.constexpr, SS: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = offsets // K, offsets % K
    value = tl.load(X + offsets, offsets < M * K, 0.0).to(tl.float32)
    scale = tl.load(S + rows * SS + cols // 32, rows < M, 0.0)
    tl.store(Y + offsets, value * scale, offsets < M * K)


def dequant_group_fp8_to_bf16(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Expand row-wise group32 FP8 values; UE8M0 scaling is exact in BF16."""
    m, k = x.shape
    assert x.is_contiguous() and k % 32 == 0
    assert scale.shape == (m, k // 32) and scale.stride(1) == 1
    out = torch.empty_like(x, dtype=torch.bfloat16)
    if m:
        _dequant_group_fp8_kernel[(triton.cdiv(m * k, 1024),)](
            x, scale, out, m, k, scale.stride(0), 1024
        )
    return out
