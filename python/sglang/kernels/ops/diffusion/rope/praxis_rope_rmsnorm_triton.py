# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused RoPE + RMSNorm + head-transpose kernels for Praxis-1.

Praxis-1 applies split-half FP32 RoPE *before* per-head RMSNorm and transposes
``(B, S, H * D)`` projections into ``(B, H, S, D)`` attention inputs:

- ``GatedAttention`` (``D = 128``): shared ``rope`` table ``(B_rope, S, 64, 2)``
  followed by ``Fp32RMSNorm`` with zero-centred weights ``(1 + weight.float())``
  and ATen's vectorized FP32 ``F.rms_norm`` reduction order (32 lanes x 4 elems
  with serial FMA accumulation and warp shuffle-down 16/8/4/2/1).
- ``ActionExpertBlock`` (``D = 64``): weightless ``rms_norm`` (square in BF16,
  ``torch.mean(..., dtype=float32)`` via ATen's 32-lane x 2 strided reduction
  and warp shuffle-down 16/8/4/2/1, then ``x.float() * rsqrt(mean + eps)``),
  accepting strided ``to_kv(...).chunk(2, dim=-1)`` views without copying.

For finite inputs every FP32 product and BF16 rounding boundary matches the
eager chain bit for bit (``torch.equal``), so callers can mount both fast paths
unconditionally behind a ``BitExactFusionGate``. Non-finite inputs are the
exception: ``round_bf16_to_fp32`` turns NaN into -0.0, so a NaN that eager spreads
over its head, including the ``Inf * 0`` of an Inf at a zero sine, comes out as
finite values here.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32, round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_GATED_HEAD_DIM = 128
_GATED_HALF_DIM = 64
_EXPERT_HEAD_DIM = 64
_EXPERT_HALF_DIM = 32
_BLOCK_H = 8


@triton.jit
def _fold_sum(x, rows: tl.constexpr, width: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(x, (rows, 2, width)), (0, 2, 1)))
    return a + b


@triton.jit
def _sum_sq_half64_fp32_aten(r, rows: tl.constexpr):
    """Per-lane serial FMA sum of squares for 64 fp32 elements (16 lanes x 4)."""
    vec = tl.reshape(r, (rows, 16, 2, 2))
    a02, a13 = tl.split(vec)
    a0, a2 = tl.split(a02)
    a1, a3 = tl.split(a13)
    # Multiplies go through mul_rn_f32 so the compiler emits scalar mul.rn.f32
    # rather than packed f32x2 forms (Triton 3.9 on sm_120).
    s = mul_rn_f32(a0, a0)
    s = tl.fma(a1, a1, s)
    s = tl.fma(a2, a2, s)
    s = tl.fma(a3, a3, s)
    return s


@triton.jit
def _praxis_qk_rope_fp32_rmsnorm128_kernel(
    Q_in,
    K_in,
    Rope,
    Qw,
    Kw,
    Q_out,
    K_out,
    eps,
    S,
    Hq,
    Hkv,
    rope_batch_stride,
    q_hblocks,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # The lane layout below replays ATen's reduction for 128-wide rows only.
    tl.static_assert(HEAD_DIM == 128)
    HALF: tl.constexpr = HEAD_DIM // 2
    tok = tl.program_id(0).to(tl.int64)
    hblk = tl.program_id(1)
    b = tok // S
    s = tok % S

    is_k = hblk >= q_hblocks
    h_start = tl.where(is_k, (hblk - q_hblocks) * BLOCK_H, hblk * BLOCK_H)
    H = tl.where(is_k, Hkv, Hq)

    hs = h_start + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    half_offs = tl.arange(0, HALF)
    mask = h_mask[:, None]

    # Coalesced load of HEAD_DIM interleaved (cos, sin) entries per token.
    rope_base = (b * rope_batch_stride + s) * HEAD_DIM
    cs = tl.load(Rope + rope_base + tl.arange(0, HEAD_DIM)).to(tl.float32)
    cos, sin = tl.split(tl.reshape(cs, (HALF, 2)))

    if is_k:
        in_base = (tok * Hkv + hs.to(tl.int64)) * HEAD_DIM
        x0 = tl.load(K_in + in_base[:, None] + half_offs[None, :], mask, 0.0).to(
            tl.float32
        )
        x1 = tl.load(K_in + in_base[:, None] + HALF + half_offs[None, :], mask, 0.0).to(
            tl.float32
        )
        w0 = 1.0 + tl.load(Kw + half_offs).to(tl.float32)
        w1 = 1.0 + tl.load(Kw + HALF + half_offs).to(tl.float32)
    else:
        in_base = (tok * Hq + hs.to(tl.int64)) * HEAD_DIM
        x0 = tl.load(Q_in + in_base[:, None] + half_offs[None, :], mask, 0.0).to(
            tl.float32
        )
        x1 = tl.load(Q_in + in_base[:, None] + HALF + half_offs[None, :], mask, 0.0).to(
            tl.float32
        )
        w0 = 1.0 + tl.load(Qw + half_offs).to(tl.float32)
        w1 = 1.0 + tl.load(Qw + HALF + half_offs).to(tl.float32)

    # Keep both FP32 products rounded separately before add/sub, then match the
    # BF16 boundary between apply_rope and Fp32RMSNorm.
    r0 = round_bf16_to_fp32(mul_rn_f32(x0, cos[None, :]) - mul_rn_f32(x1, sin[None, :]))
    r1 = round_bf16_to_fp32(mul_rn_f32(x1, cos[None, :]) + mul_rn_f32(x0, sin[None, :]))

    # ATen vectorized FP32 RMSNorm (D=128): lanes 0..15 hold r0, lanes 16..31
    # hold r1; s0 + s1 is the exact offset-16 warp shuffle-down stage.
    s0 = _sum_sq_half64_fp32_aten(r0, BLOCK_H)
    s1 = _sum_sq_half64_fp32_aten(r1, BLOCK_H)
    acc = s0 + s1
    acc = _fold_sum(acc, BLOCK_H, 8)
    acc = _fold_sum(acc, BLOCK_H, 4)
    acc = _fold_sum(acc, BLOCK_H, 2)
    acc = _fold_sum(acc, BLOCK_H, 1)
    rstd = cuda_rsqrtf(
        mul_rn_f32(acc, tl.full(acc.shape, 1.0 / HEAD_DIM, tl.float32)) + eps
    )

    rstd_b = tl.broadcast_to(rstd, r0.shape)
    y0 = mul_rn_f32(mul_rn_f32(r0, rstd_b), tl.broadcast_to(w0[None, :], r0.shape))
    y1 = mul_rn_f32(mul_rn_f32(r1, rstd_b), tl.broadcast_to(w1[None, :], r1.shape))

    if is_k:
        out_base = ((b * Hkv + hs.to(tl.int64)) * S + s) * HEAD_DIM
        tl.store(K_out + out_base[:, None] + half_offs[None, :], y0, mask)
        tl.store(K_out + out_base[:, None] + HALF + half_offs[None, :], y1, mask)
    else:
        out_base = ((b * Hq + hs.to(tl.int64)) * S + s) * HEAD_DIM
        tl.store(Q_out + out_base[:, None] + half_offs[None, :], y0, mask)
        tl.store(Q_out + out_base[:, None] + HALF + half_offs[None, :], y1, mask)


@triton.jit
def _praxis_rope_action_rmsnorm64_kernel(
    X_in,
    Rope,
    X_out,
    eps,
    S,
    H,
    in_b_stride,
    in_s_stride,
    rope_batch_stride,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # The lane layout below replays ATen's reduction for 64-wide rows only.
    tl.static_assert(HEAD_DIM == 64)
    HALF: tl.constexpr = HEAD_DIM // 2
    tok = tl.program_id(0).to(tl.int64)
    hblk = tl.program_id(1)
    b = tok // S
    s = tok % S

    hs = hblk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    half_offs = tl.arange(0, HALF)
    mask = h_mask[:, None]

    rope_base = (b * rope_batch_stride + s) * HEAD_DIM
    cs = tl.load(Rope + rope_base + tl.arange(0, HEAD_DIM)).to(tl.float32)
    cos, sin = tl.split(tl.reshape(cs, (HALF, 2)))

    in_base = b * in_b_stride + s * in_s_stride + hs.to(tl.int64) * HEAD_DIM
    x0 = tl.load(X_in + in_base[:, None] + half_offs[None, :], mask, 0.0).to(tl.float32)
    x1 = tl.load(X_in + in_base[:, None] + HALF + half_offs[None, :], mask, 0.0).to(
        tl.float32
    )

    r0 = round_bf16_to_fp32(mul_rn_f32(x0, cos[None, :]) - mul_rn_f32(x1, sin[None, :]))
    r1 = round_bf16_to_fp32(mul_rn_f32(x1, cos[None, :]) + mul_rn_f32(x0, sin[None, :]))

    # ActionExpert rms_norm squares in BF16, then ATen reduce_kernel reduces 64
    # elements across 32 lanes (lane t sums sq[t] + sq[t + 32], then shfl-down).
    sq0 = round_bf16_to_fp32(mul_rn_f32(r0, r0))
    sq1 = round_bf16_to_fp32(mul_rn_f32(r1, r1))
    acc = sq0 + sq1
    acc = _fold_sum(acc, BLOCK_H, 16)
    acc = _fold_sum(acc, BLOCK_H, 8)
    acc = _fold_sum(acc, BLOCK_H, 4)
    acc = _fold_sum(acc, BLOCK_H, 2)
    acc = _fold_sum(acc, BLOCK_H, 1)
    rstd = cuda_rsqrtf(
        mul_rn_f32(acc, tl.full(acc.shape, 1.0 / HEAD_DIM, tl.float32)) + eps
    )

    rstd_b = tl.broadcast_to(rstd, r0.shape)
    out_base = ((b * H + hs.to(tl.int64)) * S + s) * HEAD_DIM
    tl.store(
        X_out + out_base[:, None] + half_offs[None, :],
        mul_rn_f32(r0, rstd_b),
        mask,
    )
    tl.store(
        X_out + out_base[:, None] + HALF + half_offs[None, :],
        mul_rn_f32(r1, rstd_b),
        mask,
    )


def can_use_praxis_qk_rope_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
) -> bool:
    if (
        not q.is_cuda
        or torch.version.hip is not None
        or q.dtype is not torch.bfloat16
        or k.dtype is not torch.bfloat16
        or q.ndim != 3
        or k.ndim != 3
        or q.numel() == 0
        or k.numel() == 0
        or q.shape[:2] != k.shape[:2]
        or q.shape[2] % _GATED_HEAD_DIM != 0
        or k.shape[2] % _GATED_HEAD_DIM != 0
        or not q.is_contiguous()
        or not k.is_contiguous()
    ):
        return False
    b, s = q.shape[:2]
    if (
        rope.ndim != 4
        or rope.shape[0] not in (1, b)
        or rope.shape[1:] != (s, _GATED_HALF_DIM, 2)
        or rope.dtype not in (torch.float32, torch.bfloat16)
        or not rope.is_contiguous()
    ):
        return False
    for w in (q_weight, k_weight):
        if (
            w.ndim != 1
            or w.shape != (_GATED_HEAD_DIM,)
            or w.dtype not in (torch.bfloat16, torch.float32)
            or not w.is_contiguous()
        ):
            return False
    device = q.device
    return all(
        t.device == device and not (torch.is_grad_enabled() and t.requires_grad)
        for t in (q, k, rope, q_weight, k_weight)
    )


def _fake_qk_rope_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del rope, q_weight, k_weight, eps
    b, s, q_dim = q.shape
    k_dim = k.shape[2]
    return (
        torch.empty(
            (b, q_dim // _GATED_HEAD_DIM, s, _GATED_HEAD_DIM),
            device=q.device,
            dtype=q.dtype,
        ),
        torch.empty(
            (b, k_dim // _GATED_HEAD_DIM, s, _GATED_HEAD_DIM),
            device=k.device,
            dtype=k.dtype,
        ),
    )


@register_custom_op(
    op_name="diffusion_praxis_qk_rope_rmsnorm",
    mutates_args=[],
    fake_impl=_fake_qk_rope_rmsnorm,
)
def praxis_qk_rope_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused split-half FP32 RoPE + ``Fp32RMSNorm`` + ``(B, S, H*D) -> (B, H, S, D)``.

    Covers CUDA (not ROCm): contiguous bf16 ``q``/``k`` of shape ``(B, S, H * 128)``,
    ``rope`` of shape ``(1 or B, S, 64, 2)`` in fp32 or bf16, and ``(128,)`` fp32 or
    bf16 weights. ``can_use_praxis_qk_rope_rmsnorm`` rejects anything else, including
    inputs that need grad while grad mode is on.
    """
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, rope, q_weight, k_weight)
    ):
        raise ValueError("Praxis QK RoPE + Fp32RMSNorm has no backward")
    return _launch_qk_rope_rmsnorm(q, k, rope, q_weight, k_weight, eps)


# Grad mode is not part of a launch signature, so the public op checks it first.
@replay_launches
def _launch_qk_rope_rmsnorm(q, k, rope, q_weight, k_weight, eps):
    if not can_use_praxis_qk_rope_rmsnorm(q, k, rope, q_weight, k_weight):
        raise ValueError(
            "unsupported Praxis GatedAttention QK RoPE + Fp32RMSNorm input"
        )
    b, s, q_dim = q.shape
    hq = q_dim // _GATED_HEAD_DIM
    hkv = k.shape[2] // _GATED_HEAD_DIM
    q_out = torch.empty((b, hq, s, _GATED_HEAD_DIM), device=q.device, dtype=q.dtype)
    k_out = torch.empty((b, hkv, s, _GATED_HEAD_DIM), device=k.device, dtype=k.dtype)
    q_hblocks = triton.cdiv(hq, _BLOCK_H)
    k_hblocks = triton.cdiv(hkv, _BLOCK_H)
    rope_batch_stride = s if rope.shape[0] > 1 else 0
    with torch.cuda.device(q.device):
        _praxis_qk_rope_fp32_rmsnorm128_kernel[(b * s, q_hblocks + k_hblocks)](
            q,
            k,
            rope,
            q_weight,
            k_weight,
            q_out,
            k_out,
            eps,
            s,
            hq,
            hkv,
            rope_batch_stride,
            q_hblocks,
            HEAD_DIM=_GATED_HEAD_DIM,
            BLOCK_H=_BLOCK_H,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return q_out, k_out


def can_use_praxis_rope_rmsnorm(x: torch.Tensor, rope: torch.Tensor) -> bool:
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or x.dtype is not torch.bfloat16
        or x.ndim != 3
        or x.numel() == 0
        or x.shape[2] % _EXPERT_HEAD_DIM != 0
        or x.stride(2) != 1
    ):
        return False
    b, s = x.shape[:2]
    if (
        rope.ndim != 4
        or rope.shape[0] not in (1, b)
        or rope.shape[1:] != (s, _EXPERT_HALF_DIM, 2)
        or rope.dtype not in (torch.float32, torch.bfloat16)
        or not rope.is_contiguous()
    ):
        return False
    return rope.device == x.device and not (
        torch.is_grad_enabled() and (x.requires_grad or rope.requires_grad)
    )


def _fake_rope_rmsnorm(
    x: torch.Tensor, rope: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    del rope, eps
    b, s, dim = x.shape
    return torch.empty(
        (b, dim // _EXPERT_HEAD_DIM, s, _EXPERT_HEAD_DIM),
        device=x.device,
        dtype=x.dtype,
    )


@register_custom_op(
    op_name="diffusion_praxis_rope_rmsnorm",
    mutates_args=[],
    fake_impl=_fake_rope_rmsnorm,
)
def praxis_rope_rmsnorm(
    x: torch.Tensor, rope: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    """Fused split-half FP32 RoPE + weightless ``rms_norm`` + ``(B, S, H*D) -> (B, H, S, D)``.

    Covers CUDA (not ROCm): bf16 ``x`` of shape ``(B, S, H * 64)`` with a unit last-dim
    stride (any batch and token strides, so ``to_kv(...).chunk(2, dim=-1)`` views work)
    and ``rope`` of shape ``(1 or B, S, 32, 2)`` in fp32 or bf16.
    ``can_use_praxis_rope_rmsnorm`` rejects anything else, including inputs that need
    grad while grad mode is on.
    """
    if torch.is_grad_enabled() and (x.requires_grad or rope.requires_grad):
        raise ValueError("Praxis RoPE + RMSNorm has no backward")
    return _launch_rope_rmsnorm(x, rope, eps)


@replay_launches
def _launch_rope_rmsnorm(x, rope, eps):
    if not can_use_praxis_rope_rmsnorm(x, rope):
        raise ValueError("unsupported Praxis ActionExpert RoPE + RMSNorm input")
    b, s, dim = x.shape
    heads = dim // _EXPERT_HEAD_DIM
    out = torch.empty((b, heads, s, _EXPERT_HEAD_DIM), device=x.device, dtype=x.dtype)
    rope_batch_stride = s if rope.shape[0] > 1 else 0
    with torch.cuda.device(x.device):
        _praxis_rope_action_rmsnorm64_kernel[(b * s, triton.cdiv(heads, _BLOCK_H))](
            x,
            rope,
            out,
            eps,
            s,
            heads,
            x.stride(0),
            x.stride(1),
            rope_batch_stride,
            HEAD_DIM=_EXPERT_HEAD_DIM,
            BLOCK_H=_BLOCK_H,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out
