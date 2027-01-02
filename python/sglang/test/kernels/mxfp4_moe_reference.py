"""Torch oracles for the MXFP4 Triton kernels.

``fp4_weight`` decodes e2m1 bytes and ue8m0 scale codes exactly, as the
``fp4_bytes`` decoders must. ``mxfp4_moe_reference`` is the result of
``sglang.kernels.ops.moe.mxfp4_triton_moe``, with the same arithmetic as the
kernels: e4m3 activation quant per 32 values, exact MXFP4 weights, BF16 GEMM
outputs, clamped SwiGLU, and the sum over a token's experts in fixed point
(int64 at 2**30). The GEMMs run in float64, so their results match the kernels
bit for bit whenever every sum is exact in float32, which ``exact_case``
arranges. The SwiGLU reuses the kernels' ``swiglu``: its ``tl.sigmoid`` is not
correctly rounded, so torch's can differ by an ulp.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.mxfp4_triton_moe import FIXED_ONE, swiglu

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def fake_quant(x: torch.Tensor) -> torch.Tensor:
    """e4m3 quant + dequant per 32 values with a ue8m0 scale, as BF16."""
    v = x.float().unflatten(-1, (-1, 32))
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    bits = (amax * torch.tensor(1 / 448.0, dtype=torch.float32)).view(torch.int32)
    e = (bits >> 23) - 127 + ((bits & 0x7FFFFF) != 0).int()
    s = ((e + 127) << 23).view(torch.float32)
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.flatten(-2).to(torch.bfloat16)


def fp4_weight(packed: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """e2m1 bytes [..., K // 2] and ue8m0 codes [..., K // 32] -> float32 [..., K]."""
    b = packed.view(torch.uint8).long()
    nibbles = torch.stack([b & 15, b >> 4], -1).flatten(-2)
    values = torch.tensor(E2M1, device=b.device)[nibbles]
    scale = torch.ldexp(
        torch.ones(codes.shape, device=b.device), codes.view(torch.uint8).int() - 127
    )
    return values * scale.repeat_interleave(32, -1)


@triton.jit
def _swiglu_kernel(g_ptr, u_ptr, r_ptr, out_ptr, size, limit, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < size
    g = tl.load(g_ptr + i, mask=ok, other=0.0)
    u = tl.load(u_ptr + i, mask=ok, other=0.0)
    r = tl.load(r_ptr + i, mask=ok, other=0.0)
    tl.store(out_ptr + i, swiglu(g, u, r, limit), mask=ok)


def _swiglu(g, u, route, limit):
    g, u = g.contiguous(), u.contiguous()
    r = route[:, None].expand_as(g).contiguous()
    out = torch.empty(g.shape, dtype=torch.bfloat16, device=g.device)
    _swiglu_kernel[(triton.cdiv(g.numel(), 1024),)](
        g, u, r, out, g.numel(), float(limit), BLOCK=1024
    )
    return out


def mxfp4_moe_reference(
    x, w13, s13, w2, s2, topk_weights, topk_ids, swiglu_limit, out_dtype=torch.bfloat16
):
    """The kernels' result; experts with a negative id are skipped."""
    tokens, hidden = x.shape
    a = fake_quant(x).double()
    fixed = torch.zeros(tokens, hidden, dtype=torch.int64, device=x.device)
    for e in topk_ids[topk_ids >= 0].unique().tolist():
        t, p = torch.where(topk_ids == e)
        both = (a[t] @ fp4_weight(w13[e], s13[e]).double().T).float()
        g, u = both.to(torch.bfloat16).float().chunk(2, -1)
        y = _swiglu(g, u, topk_weights[t, p].float(), swiglu_limit)
        z = fake_quant(y).double() @ fp4_weight(w2[e], s2[e]).double().T
        part = (z.float().to(torch.bfloat16).float() * FIXED_ONE).to(torch.int64)
        fixed.index_add_(0, t, part)
    return (fixed.float() * (1.0 / FIXED_ONE)).to(out_dtype)


def exact_case(tokens, experts, hidden, inter, topk, generator, device="cuda"):
    """Inputs whose GEMM sums are all exact in float32, so any summation order
    gives the same bits. Activations are -1, 0 or 1 (fake quant leaves them
    unchanged); gate/up scales span 2**-9..2**-3, so a sum over ``hidden`` stays
    under 2**24 units of 2**-10. Each down-projection row has nonzero weights
    (+-0.5, +-1) in one group of 32 only: a quantized group is a multiple of
    2**-9 its scale below 448 times it, so 32 such products stay under 2**24
    units too. The row scales (2**-12..2**1) multiply whole sums.
    """

    def ints(lo, hi, *shape):
        return torch.randint(
            lo, hi, shape, generator=generator, device=device, dtype=torch.int32
        )

    x = ints(-1, 2, tokens, hidden).to(torch.bfloat16)
    w13 = ints(0, 256, experts, 2 * inter, hidden // 2).to(torch.uint8)
    s13 = ints(118, 125, experts, 2 * inter, hidden // 32).to(torch.uint8)
    nibble = torch.tensor([0, 1, 2, 8, 9, 10], device=device)
    lo = nibble[ints(0, 6, experts, hidden, inter // 2).long()]
    hi = nibble[ints(0, 6, experts, hidden, inter // 2).long()]
    w2 = (lo | hi << 4).to(torch.uint8).unflatten(-1, (inter // 32, 16))
    group = ints(0, inter // 32, experts, hidden, 1).long()
    keep = torch.arange(inter // 32, device=device) == group
    w2 = (w2 * keep[..., None]).flatten(-2)
    s2 = ints(115, 129, experts, hidden, inter // 32).to(torch.uint8)
    scores = torch.rand(tokens, experts, generator=generator, device=device)
    ids = scores.topk(topk).indices.int()
    route = torch.rand(tokens, topk, generator=generator, device=device)
    return x, w13, s13, w2, s2, route, ids
