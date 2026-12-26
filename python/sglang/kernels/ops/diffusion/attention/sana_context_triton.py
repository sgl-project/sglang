# SPDX-License-Identifier: Apache-2.0
"""Normalize a contiguous SANA-Video context, keeping the FP32 multiply."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit(do_not_specialize=["tokens"])
def _sana_context_scale_kernel(
    x, normalizer, out, tokens, D: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr
):
    # A tile stays within one head. All rows share the same vector of scales.
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1) // (D // ROWS)
    offsets = row[:, None] * tokens + col[None, :]
    mask = col < tokens
    scale = tl.load(normalizer + head * tokens + col, mask, other=0.0).to(tl.float32)
    context = tl.load(x + offsets, mask[None, :], other=0.0)
    tl.store(out + offsets, context * scale[None, :], mask[None, :])


@replay_launches
def _normalize(context: torch.Tensor, normalizer: torch.Tensor):
    _, heads, size, tokens = context.shape
    out = torch.empty_like(context, dtype=torch.bfloat16)
    rows, tile = 16, 128
    grid = (triton.cdiv(tokens, tile), heads * (size // rows))
    _sana_context_scale_kernel[grid](context, normalizer, out, tokens, size, rows, tile)
    return out


def try_sana_context_scale(
    context: torch.Tensor, normalizer: torch.Tensor
) -> torch.Tensor | None:
    """Scale [1, 20, 112, T] by [1, 20, 1, T] and round only on the BF16 store."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not context.is_cuda
        or torch.version.cuda is None
        or context.dtype != torch.float32
        or normalizer.dtype != torch.bfloat16
        or normalizer.device != context.device
        or context.shape[:-1] != (1, 20, 112)
        or normalizer.shape != (1, 20, 1, context.size(-1))
        # A long sequence amortizes launch overhead. Bound the int32 offsets.
        or not 8192 <= context.size(-1) < 2**19
        or not context.is_contiguous()
        or not normalizer.is_contiguous()
        or context.is_neg()
        or normalizer.is_neg()
        or torch.cuda.get_device_capability(context.device) != (10, 3)
    ):
        return None
    with torch.cuda.device(context.device):
        return _normalize(context, normalizer)
