# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused Q/K RMSNorm, interleaved RoPE, and QKV stream pack for Nomas DiT.

Reproduces ATen's exact FP32 mean-square reduction order (``_ordered_mean_from_partials``),
``cuda_rsqrtf``, BF16 cast-before-weight rounding, and FP32 interleaved RoPE products
(``enable_fp_fusion=False``) so every output bit matches the eager reference chain
(``rms_norm_rotate`` + text ``RMSNorm`` + ``torch.cat``) while collapsing 9 kernel
launches per double-stream block into 1.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _ordered_mean_from_partials,
)


@triton.jit(do_not_specialize=["V_TOK", "T_TOK"])
def _nomas_qkv_norm_rope_pack_bitexact_kernel(
    QI_PTR,
    KI_PTR,
    VI_PTR,
    QT_PTR,
    KT_PTR,
    VT_PTR,
    WQI_PTR,
    WKI_PTR,
    WQT_PTR,
    WKT_PTR,
    COS_PTR,
    SIN_PTR,
    QOUT_PTR,
    KOUT_PTR,
    VOUT_PTR,
    V_TOK,
    T_TOK,
    QI_S1,
    KI_S1,
    VI_S1,
    QT_S1,
    KT_S1,
    VT_S1,
    OUT_S1,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_base = tl.program_id(1) * BLOCK_H
    hs = h_base + tl.arange(0, BLOCK_H)[:, None]
    cols = tl.arange(0, 128)[None, :]
    out_off = tok * OUT_S1 + hs * 128 + cols

    if tok < V_TOK:
        q_off = tok * QI_S1 + hs * 128 + cols
        k_off = tok * KI_S1 + hs * 128 + cols
        v_off = tok * VI_S1 + hs * 128 + cols
        q = tl.load(QI_PTR + q_off).to(tl.float32)
        k = tl.load(KI_PTR + k_off).to(tl.float32)
        v = tl.load(VI_PTR + v_off)
        tl.store(VOUT_PTR + out_off, v)

        q_sq = tl.reshape(mul_rn_f32(q, q), (BLOCK_H, 32, 4))
        k_sq = tl.reshape(mul_rn_f32(k, k), (BLOCK_H, 32, 4))
        q_rstd = cuda_rsqrtf(_ordered_mean_from_partials(q_sq, BLOCK_H, 128) + EPS)[
            :, None
        ]
        k_rstd = cuda_rsqrtf(_ordered_mean_from_partials(k_sq, BLOCK_H, 128) + EPS)[
            :, None
        ]

        wq = tl.load(WQI_PTR + cols).to(tl.float32)
        wk = tl.load(WKI_PTR + cols).to(tl.float32)
        qn = (
            mul_rn_f32(mul_rn_f32(q, q_rstd).to(tl.bfloat16).to(tl.float32), wq)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        kn = (
            mul_rn_f32(mul_rn_f32(k, k_rstd).to(tl.bfloat16).to(tl.float32), wk)
            .to(tl.bfloat16)
            .to(tl.float32)
        )

        qn_e, qn_o = tl.split(tl.reshape(qn, (BLOCK_H, 64, 2)))
        qrot = tl.reshape(tl.join(-qn_o, qn_e), (BLOCK_H, 128))
        kn_e, kn_o = tl.split(tl.reshape(kn, (BLOCK_H, 64, 2)))
        krot = tl.reshape(tl.join(-kn_o, kn_e), (BLOCK_H, 128))

        cos = tl.load(COS_PTR + tok * 128 + cols)
        sin = tl.load(SIN_PTR + tok * 128 + cols)
        tl.store(
            QOUT_PTR + out_off,
            (mul_rn_f32(qn, cos) + mul_rn_f32(qrot, sin)).to(tl.bfloat16),
        )
        tl.store(
            KOUT_PTR + out_off,
            (mul_rn_f32(kn, cos) + mul_rn_f32(krot, sin)).to(tl.bfloat16),
        )
    else:
        tt = tok - V_TOK
        q_off = tt * QT_S1 + hs * 128 + cols
        k_off = tt * KT_S1 + hs * 128 + cols
        v_off = tt * VT_S1 + hs * 128 + cols
        q = tl.load(QT_PTR + q_off).to(tl.float32)
        k = tl.load(KT_PTR + k_off).to(tl.float32)
        v = tl.load(VT_PTR + v_off)
        tl.store(VOUT_PTR + out_off, v)

        q_sq = tl.reshape(mul_rn_f32(q, q), (BLOCK_H, 32, 4))
        k_sq = tl.reshape(mul_rn_f32(k, k), (BLOCK_H, 32, 4))
        q_rstd = cuda_rsqrtf(_ordered_mean_from_partials(q_sq, BLOCK_H, 128) + EPS)[
            :, None
        ]
        k_rstd = cuda_rsqrtf(_ordered_mean_from_partials(k_sq, BLOCK_H, 128) + EPS)[
            :, None
        ]
        wq = tl.load(WQT_PTR + cols).to(tl.float32)
        wk = tl.load(WKT_PTR + cols).to(tl.float32)
        qn_t = mul_rn_f32(mul_rn_f32(q, q_rstd).to(tl.bfloat16).to(tl.float32), wq).to(
            tl.bfloat16
        )
        kn_t = mul_rn_f32(mul_rn_f32(k, k_rstd).to(tl.bfloat16).to(tl.float32), wk).to(
            tl.bfloat16
        )
        tl.store(QOUT_PTR + out_off, qn_t)
        tl.store(KOUT_PTR + out_off, kn_t)


@triton.jit(do_not_specialize=["TOKENS"])
def _nomas_img_qk_norm_rope_bitexact_kernel(
    QI_PTR,
    KI_PTR,
    WQI_PTR,
    WKI_PTR,
    COS_PTR,
    SIN_PTR,
    QOUT_PTR,
    KOUT_PTR,
    TOKENS,
    QI_S1,
    KI_S1,
    OUT_S1,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_base = tl.program_id(1) * BLOCK_H
    hs = h_base + tl.arange(0, BLOCK_H)[:, None]
    cols = tl.arange(0, 128)[None, :]
    q_off = tok * QI_S1 + hs * 128 + cols
    k_off = tok * KI_S1 + hs * 128 + cols
    out_off = tok * OUT_S1 + hs * 128 + cols

    q = tl.load(QI_PTR + q_off).to(tl.float32)
    k = tl.load(KI_PTR + k_off).to(tl.float32)
    q_sq = tl.reshape(mul_rn_f32(q, q), (BLOCK_H, 32, 4))
    k_sq = tl.reshape(mul_rn_f32(k, k), (BLOCK_H, 32, 4))
    q_rstd = cuda_rsqrtf(_ordered_mean_from_partials(q_sq, BLOCK_H, 128) + EPS)[:, None]
    k_rstd = cuda_rsqrtf(_ordered_mean_from_partials(k_sq, BLOCK_H, 128) + EPS)[:, None]

    wq = tl.load(WQI_PTR + cols).to(tl.float32)
    wk = tl.load(WKI_PTR + cols).to(tl.float32)
    qn = (
        mul_rn_f32(mul_rn_f32(q, q_rstd).to(tl.bfloat16).to(tl.float32), wq)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    kn = (
        mul_rn_f32(mul_rn_f32(k, k_rstd).to(tl.bfloat16).to(tl.float32), wk)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    qn_e, qn_o = tl.split(tl.reshape(qn, (BLOCK_H, 64, 2)))
    qrot = tl.reshape(tl.join(-qn_o, qn_e), (BLOCK_H, 128))
    kn_e, kn_o = tl.split(tl.reshape(kn, (BLOCK_H, 64, 2)))
    krot = tl.reshape(tl.join(-kn_o, kn_e), (BLOCK_H, 128))

    cos = tl.load(COS_PTR + tok * 128 + cols)
    sin = tl.load(SIN_PTR + tok * 128 + cols)
    tl.store(
        QOUT_PTR + out_off,
        (mul_rn_f32(qn, cos) + mul_rn_f32(qrot, sin)).to(tl.bfloat16),
    )
    tl.store(
        KOUT_PTR + out_off,
        (mul_rn_f32(kn, cos) + mul_rn_f32(krot, sin)).to(tl.bfloat16),
    )


@triton.jit(do_not_specialize=["TOKENS"])
def _nomas_txt_qk_norm_bitexact_kernel(
    QT_PTR,
    KT_PTR,
    WQT_PTR,
    WKT_PTR,
    QOUT_PTR,
    KOUT_PTR,
    TOKENS,
    QT_S1,
    KT_S1,
    OUT_S1,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_base = tl.program_id(1) * BLOCK_H
    hs = h_base + tl.arange(0, BLOCK_H)[:, None]
    cols = tl.arange(0, 128)[None, :]
    q_off = tok * QT_S1 + hs * 128 + cols
    k_off = tok * KT_S1 + hs * 128 + cols
    out_off = tok * OUT_S1 + hs * 128 + cols

    q = tl.load(QT_PTR + q_off).to(tl.float32)
    k = tl.load(KT_PTR + k_off).to(tl.float32)
    q_sq = tl.reshape(mul_rn_f32(q, q), (BLOCK_H, 32, 4))
    k_sq = tl.reshape(mul_rn_f32(k, k), (BLOCK_H, 32, 4))
    q_rstd = cuda_rsqrtf(_ordered_mean_from_partials(q_sq, BLOCK_H, 128) + EPS)[:, None]
    k_rstd = cuda_rsqrtf(_ordered_mean_from_partials(k_sq, BLOCK_H, 128) + EPS)[:, None]

    wq = tl.load(WQT_PTR + cols).to(tl.float32)
    wk = tl.load(WKT_PTR + cols).to(tl.float32)
    qn = mul_rn_f32(mul_rn_f32(q, q_rstd).to(tl.bfloat16).to(tl.float32), wq).to(
        tl.bfloat16
    )
    kn = mul_rn_f32(mul_rn_f32(k, k_rstd).to(tl.bfloat16).to(tl.float32), wk).to(
        tl.bfloat16
    )
    tl.store(QOUT_PTR + out_off, qn)
    tl.store(KOUT_PTR + out_off, kn)


def _block_h_for(heads: int) -> int:
    if heads % 4 == 0:
        return 4
    if heads % 2 == 0:
        return 2
    return 1


def _is_valid_head128(t: torch.Tensor, heads: int) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.ndim == 4
        and t.shape[0] == 1
        and t.shape[1] > 0
        and t.shape[2] == heads
        and t.shape[3] == 128
        and t.stride(3) == 1
        and t.stride(2) == 128
    )


def can_use_nomas_qkv_norm_rope_pack_bitexact(
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if (
        not qi.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or qi.ndim != 4
    ):
        return False
    _, v_tok, heads, dim = qi.shape
    if dim != 128 or heads <= 0 or v_tok * heads < 16:
        return False
    if not all(_is_valid_head128(t, heads) for t in (qi, ki, vi, qt, kt, vt)):
        return False
    t_tok = qt.shape[1]
    if t_tok * heads < 16:
        return False
    if ki.shape[1] != v_tok or vi.shape[1] != v_tok:
        return False
    if kt.shape[1] != t_tok or vt.shape[1] != t_tok:
        return False
    if not all(
        w.device == qi.device
        and w.dtype == torch.bfloat16
        and w.shape == (128,)
        and w.is_contiguous()
        for w in (w_qi, w_ki, w_qt, w_kt)
    ):
        return False
    return (
        cos.device == qi.device
        and sin.device == qi.device
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and cos.shape == (v_tok, 128)
        and sin.shape == (v_tok, 128)
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


@replay_launches
def nomas_qkv_norm_rope_pack_bitexact(
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact single-pass Q/K RMSNorm + RoPE + direct pack to ``[1, V+T, H, 128]``."""
    _, v_tok, heads, _ = qi.shape
    t_tok = qt.shape[1]
    total = v_tok + t_tok
    block_h = _block_h_for(heads)
    q_out = torch.empty((1, total, heads, 128), device=qi.device, dtype=torch.bfloat16)
    k_out = torch.empty((1, total, heads, 128), device=qi.device, dtype=torch.bfloat16)
    v_out = torch.empty((1, total, heads, 128), device=qi.device, dtype=torch.bfloat16)
    with torch.cuda.device(qi.device):
        _nomas_qkv_norm_rope_pack_bitexact_kernel[(total, heads // block_h)](
            qi,
            ki,
            vi,
            qt,
            kt,
            vt,
            w_qi,
            w_ki,
            w_qt,
            w_kt,
            cos,
            sin,
            q_out,
            k_out,
            v_out,
            v_tok,
            t_tok,
            qi.stride(1),
            ki.stride(1),
            vi.stride(1),
            qt.stride(1),
            kt.stride(1),
            vt.stride(1),
            q_out.stride(1),
            EPS=eps,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


def can_use_nomas_img_qk_norm_rope_bitexact(
    qi: torch.Tensor,
    ki: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if (
        not qi.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or qi.ndim != 4
    ):
        return False
    _, v_tok, heads, dim = qi.shape
    if dim != 128 or heads <= 0 or v_tok * heads < 16:
        return False
    if not (_is_valid_head128(qi, heads) and _is_valid_head128(ki, heads)):
        return False
    if ki.shape[1] != v_tok:
        return False
    if not all(
        w.device == qi.device
        and w.dtype == torch.bfloat16
        and w.shape == (128,)
        and w.is_contiguous()
        for w in (w_qi, w_ki)
    ):
        return False
    return (
        cos.device == qi.device
        and sin.device == qi.device
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and cos.shape == (v_tok, 128)
        and sin.shape == (v_tok, 128)
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


@replay_launches
def nomas_img_qk_norm_rope_bitexact(
    qi: torch.Tensor,
    ki: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact single-pass video Q/K RMSNorm + RoPE (used when ``sp_size > 1``)."""
    _, tokens, heads, _ = qi.shape
    block_h = _block_h_for(heads)
    q_out = torch.empty((1, tokens, heads, 128), device=qi.device, dtype=torch.bfloat16)
    k_out = torch.empty((1, tokens, heads, 128), device=qi.device, dtype=torch.bfloat16)
    with torch.cuda.device(qi.device):
        _nomas_img_qk_norm_rope_bitexact_kernel[(tokens, heads // block_h)](
            qi,
            ki,
            w_qi,
            w_ki,
            cos,
            sin,
            q_out,
            k_out,
            tokens,
            qi.stride(1),
            ki.stride(1),
            q_out.stride(1),
            EPS=eps,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out


def can_use_nomas_txt_qk_norm_bitexact(
    qt: torch.Tensor,
    kt: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
) -> bool:
    if (
        not qt.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or qt.ndim != 4
    ):
        return False
    _, tokens, heads, dim = qt.shape
    if dim != 128 or heads <= 0 or tokens * heads < 16:
        return False
    if not (_is_valid_head128(qt, heads) and _is_valid_head128(kt, heads)):
        return False
    if kt.shape[1] != tokens:
        return False
    return all(
        w.device == qt.device
        and w.dtype == torch.bfloat16
        and w.shape == (128,)
        and w.is_contiguous()
        for w in (w_qt, w_kt)
    )


@replay_launches
def nomas_txt_qk_norm_bitexact(
    qt: torch.Tensor,
    kt: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact single-pass text Q/K RMSNorm (used when ``sp_size > 1``)."""
    _, tokens, heads, _ = qt.shape
    block_h = _block_h_for(heads)
    q_out = torch.empty((1, tokens, heads, 128), device=qt.device, dtype=torch.bfloat16)
    k_out = torch.empty((1, tokens, heads, 128), device=qt.device, dtype=torch.bfloat16)
    with torch.cuda.device(qt.device):
        _nomas_txt_qk_norm_bitexact_kernel[(tokens, heads // block_h)](
            qt,
            kt,
            w_qt,
            w_kt,
            q_out,
            k_out,
            tokens,
            qt.stride(1),
            kt.stride(1),
            q_out.stride(1),
            EPS=eps,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out
