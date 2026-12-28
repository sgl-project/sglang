"""Small replicated embedding lookup as one Triton row gather.

``weight[ids]`` for at most ``MAX_ROWS`` int32/int64 ids, read directly (no int64 cast); rows are copied as raw
bits. Stock: an int64 cast + torch's indexSelectSmallIndex, two launches at a few rows.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

MAX_ROWS = 64


@triton.jit
def _embed_rows_kernel(ids, weight, out, H, w_stride, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(ids + r).to(tl.int64)
    m = c < H
    tl.store(
        out + r.to(tl.int64) * H + c,
        tl.load(weight + tok * w_stride + c, mask=m),
        mask=m,
    )


def small_embedding_gather_supported(weight: torch.Tensor, ids: torch.Tensor) -> bool:
    return (
        ids.dim() == 1
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_cuda
        and ids.is_contiguous()
        and 0 < ids.numel() <= MAX_ROWS
        and weight.dim() == 2
        and weight.stride(1) == 1
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.device == ids.device
    )


def small_embedding_gather(
    weight: torch.Tensor, ids: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``F.embedding(ids.long(), weight)`` bit for bit; see small_embedding_gather_supported."""
    n, H = ids.numel(), weight.shape[1]
    if out is None:
        out = torch.empty((n, H), dtype=weight.dtype, device=weight.device)
    bits = torch.int32 if weight.dtype == torch.float32 else torch.int16
    block = 1024
    _embed_rows_kernel[(n, triton.cdiv(H, block))](
        ids,
        weight.view(bits),
        out.view(bits),
        H,
        weight.stride(0),
        BLOCK=block,
        num_warps=4,
    )
    return out
