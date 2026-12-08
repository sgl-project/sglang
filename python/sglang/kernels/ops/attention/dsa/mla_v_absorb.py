"""MLA's v absorb (``attn_output @ w_vc``, a head at a time) for a decode-sized
batch: one program a (head, 16-column block) over every token, fp32 accumulate,
bf16 out into [tokens, heads, v_head_dim] -- what ``torch.bmm`` writes there,
without hipBLASLt's tile for a 6-row problem."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

MAX_TOKENS = 64


@triton.jit
def _v_absorb_kernel(
    X, W, Y, T,
    sx_t, sx_h,
    sw_h, sw_k, sw_n,
    sy_t, sy_h,
    G, sg_t,
    K: tl.constexpr, N: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, GATED: tl.constexpr = False,
):  # fmt: skip
    h = tl.program_id(0)
    nb = tl.program_id(1)
    t = tl.arange(0, BLOCK_T)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            X + t[:, None] * sx_t + h * sx_h + k[None, :],
            mask=t[:, None] < T,
            other=0.0,
        )
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    y = acc.to(tl.bfloat16)
    if GATED:
        # kimi_k3_mla_output_gate's roundings: fp32 sigmoid by div_rn, rounded to
        # bf16 before the multiply
        g = tl.load(
            G + t[:, None] * sg_t + h * N + n[None, :], mask=t[:, None] < T, other=0.0
        ).to(tl.float32)
        sg = tl.math.div_rn(tl.full(g.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-g))
        y = (y.to(tl.float32) * sg.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + t[:, None] * sy_t + h * sy_h + n[None, :],
        y,
        mask=t[:, None] < T,
    )


def covered(attn_output: torch.Tensor, w_vc: torch.Tensor) -> bool:
    return (
        attn_output.dim() == 3
        and attn_output.dtype == torch.bfloat16
        and attn_output.stride(-1) == 1
        and 0 < attn_output.shape[0] <= MAX_TOKENS
        and w_vc.dtype == torch.bfloat16
        # a unit-stride K or N axis keeps the weight loads coalesced; DeepSeek-style
        # loaders keep w_vc as a transpose, with K unit-stride
        and (w_vc.stride(1) == 1 or w_vc.stride(2) == 1)
        and w_vc.shape[0] == attn_output.shape[1]
        and w_vc.shape[1] == attn_output.shape[2]
        and w_vc.shape[1] % 64 == 0
        and w_vc.shape[2] % 32 == 0
    )


def mla_v_absorb(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """attn_output [T, H, K] bf16 (last dim contiguous), w_vc [H, K, N] bf16 (K or N
    unit-stride), out [T, H, N] bf16 (last dim contiguous). With ``gate`` ([T, H * N]
    bf16, contiguous), out is then gated as kimi_k3_mla_output_gate gates it."""
    T, H, K = attn_output.shape
    N = w_vc.shape[2]
    if gate is not None:
        assert gate.dtype == torch.bfloat16 and gate.is_contiguous()
        assert tuple(gate.shape) == (T, H * N)
    block_t = max(16, triton.next_power_of_2(T))
    block_k = 512 if K % 512 == 0 else 64
    _v_absorb_kernel[(H, N // 16)](
        attn_output, w_vc, out, T,
        attn_output.stride(0), attn_output.stride(1),
        w_vc.stride(0), w_vc.stride(1), w_vc.stride(2),
        out.stride(0), out.stride(1),
        out if gate is None else gate, 0 if gate is None else gate.stride(0),
        K=K, N=N, BLOCK_T=block_t, BLOCK_N=16, BLOCK_K=block_k,
        GATED=gate is not None,
        num_warps=2,
    )  # fmt: skip
    return out
