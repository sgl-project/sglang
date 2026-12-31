"""One-launch base-2 partial merge for GLM DCP, safe for empty owner banks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(
    A,
    LA,
    B,
    LB,
    O,
    L,
    H: tl.constexpr,
    D: tl.constexpr,
    AR: tl.constexpr,
    AH: tl.constexpr,
    AD: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    LAR: tl.constexpr,
    LAH: tl.constexpr,
    LBR: tl.constexpr,
    LBH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    la = tl.load(LA + row * LAR + head * LAH)
    lb = tl.load(LB + row * LBR + head * LBH)
    maximum = tl.maximum(la, lb)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    wa, wb = tl.exp2(la - maximum), tl.exp2(lb - maximum)
    total = wa + wb
    denominator = tl.where(total > 0, total, 1.0)
    dim = tl.arange(0, BLOCK)
    a = tl.load(A + row * AR + head * AH + dim * AD, dim < D, 0).to(tl.float32)
    b = tl.load(B + row * BR + head * BH + dim * BD, dim < D, 0).to(tl.float32)
    a, b = tl.where(wa > 0, a, 0.0), tl.where(wb > 0, b, 0.0)
    result = (a * wa + b * wb) / denominator
    lse = tl.where(total > 0, maximum + tl.log2(total), -float("inf"))
    tl.store(O + (row * H + head) * D + dim, result, dim < D)
    tl.store(L + row * H + head, lse)


def merge_glm_loop_dcp(a, b):
    """Merge [rows, heads, dim] CUDA states with base-2 LSE; empty banks are zero."""
    oa, la = a
    ob, lb = b
    rows, heads, dim = oa.shape
    output = torch.empty((rows, heads, dim), dtype=oa.dtype, device=oa.device)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=oa.device)
    if rows:
        _merge[(rows, heads)](
            oa,
            la,
            ob,
            lb,
            output,
            lse,
            heads,
            dim,
            *oa.stride(),
            *ob.stride(),
            *la.stride(),
            *lb.stride(),
            triton.next_power_of_2(dim),
            num_warps=4,
        )
    return output, lse
