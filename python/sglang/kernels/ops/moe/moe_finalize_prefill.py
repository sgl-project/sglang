"""Large-token TRT-LLM MXFP8 finalize, retaining the routed BF16 rounding point."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rounded_finalize_kernel(
    gemm2,
    index,
    weight,
    shared,
    out,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(TOP_K):
        route = token * TOP_K + slot
        row = tl.load(index + route)
        score = tl.load(weight + route).to(tl.float32)
        if row >= 0:
            expert = tl.load(
                gemm2 + row.to(tl.int64) * HIDDEN + cols,
                mask=cols < HIDDEN,
                other=0,
            ).to(tl.float32)
            acc = tl.fma(expert, score, acc)
    pos = token.to(tl.int64) * HIDDEN + cols
    contribution = tl.load(shared + pos, mask=cols < HIDDEN, other=0).to(tl.float32)
    # Native finalize writes BF16 before the separate shared-expert add.
    result = acc.to(tl.bfloat16).to(tl.float32) + contribution
    tl.store(out + pos, result.to(tl.bfloat16), mask=cols < HIDDEN)


def rounded_finalize_add(gemm2, indices, weights, shared):
    rows, hidden = shared.shape
    assert shared.dtype == torch.bfloat16 and gemm2.shape[-1] == hidden == 6144
    assert all(t.is_contiguous() for t in (gemm2, indices, weights, shared))
    assert indices.numel() >= 8 * rows and weights.numel() >= 8 * rows
    out = torch.empty_like(shared)
    block, warps = (8192, 8) if rows >= 32768 else (1024, 4)
    _rounded_finalize_kernel[(rows, triton.cdiv(hidden, block))](
        gemm2, indices, weights, shared, out, hidden, 8, block, num_warps=warps
    )
    return out
