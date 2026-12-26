# SPDX-License-Identifier: Apache-2.0
"""Read the interleaved V slice in SANA-Video's FP32 attention path."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit
def _unpack_sana_value_kernel(X, Out, width: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    valid = col < width
    v = tl.load(X + token * 3 * width + col, valid, other=0)
    tl.store(Out + token * width + col, v.to(tl.float32), valid)


@replay_launches
def _unpack(value: torch.Tensor) -> torch.Tensor:
    _, heads, dim, tokens = value.shape
    width = heads * dim
    # Keep the layout of the original value.float() for the FP32 matmul.
    out = torch.empty_strided(
        value.shape,
        (tokens * width, dim, 1, width),
        device=value.device,
        dtype=torch.float32,
    )
    block = 1024
    grid = (tokens, triton.cdiv(width, block))
    _unpack_sana_value_kernel[grid](value, out, width, block, num_warps=4)
    return out


def try_unpack_sana_value(value: torch.Tensor) -> torch.Tensor | None:
    """Match value.float() on the [1, 20, 112, tokens] view of packed QKV."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not value.is_cuda
        or torch.version.cuda is None
        or value.dtype != torch.bfloat16
        or value.shape[:-1] != (1, 20, 112)
        or value.is_neg()
        or torch.cuda.get_device_capability(value.device) != (10, 3)
    ):
        return None
    tokens = value.size(-1)
    pitch = 3 * 20 * 112
    if (
        # Restrict this path to long sequences with int32 input offsets.
        not 8192 <= tokens < 2**31 // pitch
        or value.stride() != (tokens * pitch, 112, 1, pitch)
    ):
        return None
    with torch.cuda.device(value.device):
        return _unpack(value)
