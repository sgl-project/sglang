# SPDX-License-Identifier: Apache-2.0
"""Apply one channels-last projected field to a contiguous Kandinsky 6 SR residual."""

import torch
import triton
import triton.language as tl


@triton.jit
def _spatial_affine_kernel(
    x,
    field,
    channels: tl.constexpr,
    positions,
    ADD: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    s = tl.program_id(0).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
    field_mask = (s[:, None] < positions) & (c[None, :] < channels)
    spatial = tl.load(field + s[:, None] * channels + c[None, :], field_mask, other=0)
    offset = c[:, None] * positions + s[None, :]
    mask = (c[:, None] < channels) & (s[None, :] < positions)
    value = tl.load(x + offset, mask, other=0).to(tl.float32)
    operand = tl.trans(spatial).to(tl.float32)
    if ADD:
        value = value + operand
    else:
        value = value * operand
    tl.store(x + offset, value.to(tl.bfloat16), mask)


def spatial_affine_(x: torch.Tensor, field: torch.Tensor, *, add: bool) -> None:
    if (
        x.ndim != 5
        or x.shape[0] != 1
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.is_cuda
        or x.numel() == 0
        or x.shape != field.shape
        or x.device != field.device
        or field.dtype != torch.bfloat16
        or not field.is_contiguous(memory_format=torch.channels_last_3d)
        or field.is_contiguous()
    ):
        if add:
            x.add_(field)
        else:
            x.mul_(field)
        return
    channels = x.shape[1]
    positions = x.numel() // channels
    grid = (triton.cdiv(positions, 32), triton.cdiv(channels, 32))
    _spatial_affine_kernel[grid](
        x, field, channels, positions, ADD=add, BLOCK_C=32, BLOCK_S=32
    )
    # Match ATen mutation tracking for tensors allocated outside inference mode.
    torch.autograd.graph.increment_version(x)
