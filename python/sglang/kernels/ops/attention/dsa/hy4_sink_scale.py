"""Apply FP32 attention sink factors without materializing two FP32 output tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_sink(x, factor, dst, rows, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = r[:, None] * 512 + tl.arange(0, 512)[None, :]
    valid = r < rows
    scale = tl.load(factor + r, mask=valid, other=0.0)
    data = tl.load(x + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    tl.store(
        dst + offsets, (data * scale[:, None]).to(tl.bfloat16), mask=valid[:, None]
    )


def apply_sink(x, factor, block=16):
    if (
        x.ndim != 3
        or x.shape[-1] != 512
        or x.dtype != torch.bfloat16
        or x.shape[:2] != factor.shape
        or factor.dtype != torch.float32
        or not x.is_contiguous()
        or x.numel() == 0
        or x.numel() >= 2**31
    ):
        return (x.float() * factor.unsqueeze(-1)).to(x.dtype)
    dst = torch.empty_like(x)
    rows = factor.numel()
    _apply_sink[(triton.cdiv(rows, block),)](
        x, factor.contiguous(), dst, rows, BLOCK=block
    )
    return dst
