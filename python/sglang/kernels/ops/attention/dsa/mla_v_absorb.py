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


_QREP_BMM_MAX_TOKENS_VC = 160
_QREP_BMM_MAX_TOKENS_KC = 128


@triton.jit
def _qrep_bmm_kernel(
    X,
    W,
    Y,
    M,
    sx_m,
    sx_h,
    sw_h,
    sw_k,
    sw_n,
    sy_m,
    sy_h,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    h = tl.program_id(0)
    mb = tl.program_id(1)
    nb = tl.program_id(2)
    m = mb * BM + tl.arange(0, BM)
    n = nb * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(
            X + m[:, None] * sx_m + h * sx_h + k[None, :],
            mask=m[:, None] < M,
            other=0.0,
        )
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    tl.store(
        Y + m[:, None] * sy_m + h * sy_h + n[None, :],
        acc.to(tl.bfloat16),
        mask=m[:, None] < M,
    )


def qrep_bmm_covered(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether the gfx950 decode Triton BMM covers ``x [M, H, K] @ w [H, K, N]``."""
    if (
        x.dim() != 3
        or w.dim() != 3
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or not (w.stride(1) == 1 or w.stride(2) == 1)
        or w.shape[0] != x.shape[1]
        or w.shape[1] != x.shape[2]
    ):
        return False
    M, H, K = x.shape
    N = w.shape[2]
    if M <= 0 or H < 32:
        return False
    if K == 512 and N == 128:
        return M <= _QREP_BMM_MAX_TOKENS_VC
    if K == 128 and N == 512:
        # On MI355X cold weights (2004841): Triton beats torch.bmm across
        # B13..B28 (M=78..168, e.g. 11.84 vs 12.16 at M=96, 13.74 vs 14.26 at
        # M=132, 15.02 vs 15.34 at M=168); torch.bmm edges at M>=204.
        return M <= 192
    return False


def mla_qrep_bmm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """gfx950 decode Triton BMM for replicated-head MLA w_vc_qrep / w_kc_qrep:
    ``x [M, H, K] @ w [H, K, N] -> out [M, H, N]`` (bf16, fp32 accumulate).
    """
    M, H, K = x.shape
    N = w.shape[2]
    if K == 512 and N == 128:
        if M <= 56:
            bm, bn, bk, nw = 32, 32, 128, 2
        elif M <= 80:
            bm, bn, bk, nw = 32, 64, 128, 2
        elif M <= 128:
            bm, bn, bk, nw = 64, 64, 128, 4
        else:
            bm, bn, bk, nw = 64, 128, 64, 4
    else:  # K == 128, N == 512
        if M <= 56:
            bm, bn, bk, nw = 32, 128, 128, 2
        elif M <= 80:
            bm, bn, bk, nw = 32, 128, 128, 4
        else:
            bm, bn, bk, nw = 64, 128, 128, 4
    grid = (H, triton.cdiv(M, bm), triton.cdiv(N, bn))
    _qrep_bmm_kernel[grid](
        x,
        w,
        out,
        M,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        out.stride(0),
        out.stride(1),
        K=K,
        N=N,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=2,
        waves_per_eu=2,
        matrix_instr_nonkdim=16,
    )
    return out
