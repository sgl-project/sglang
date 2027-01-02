# SPDX-License-Identifier: Apache-2.0
"""Persistent, gather-free Ascend NPU Triton kernels for Vidu S3 QKV+RMSNorm+RoPE.

Replaces the CUDA kernel's 2D ``(tokens, ceil(heads/block_h))`` grid and
``partner`` indirect gather loads with persistent token-looped, contiguous
split-half 2D head-tiled loads/stores (1-axis and 3-axis, full or partial RoPE).
"""

from __future__ import annotations

import torch
from torch import Tensor

from sglang.kernels.ops.diffusion.norm.vidu_s3_fused_npu_triton import (
    _check_common_npu_tensors,
    _npu_device_index,
    _npu_vector_core_count,
)

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_ROPE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def can_use_vidu_qkv_qk_rmsnorm_rope_npu_args(
    sample: Tensor,
    head_dim: int,
    tokens: int,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    widths: tuple[int, ...],
    *,
    round_norm_before_rope: bool,
    identity: Tensor | None = None,
    return_raw_k: bool = False,
) -> bool:
    """Pre-projection NPU eligibility check (avoids double QKV projection on fallback)."""
    tensors: list[Tensor] = [sample, q_weight, k_weight, cos, sin]
    if identity is not None:
        tensors.append(identity)
    if not _check_common_npu_tensors(tuple(tensors)):
        return False
    if sample.dtype != torch.bfloat16:
        return False
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    if len(widths) not in (1, 3):
        return False
    if any(w <= 0 or (w % 2) != 0 for w in widths) or sum(widths) > head_dim:
        return False
    if q_weight.numel() != head_dim or k_weight.numel() != head_dim:
        return False
    if q_weight.dtype not in _ROPE_DTYPES or k_weight.dtype not in _ROPE_DTYPES:
        return False
    if (
        cos.shape != sin.shape
        or cos.ndim != 2
        or cos.shape[0] not in (1, tokens)
        or cos.shape[1] < sum(widths) // 2
        or cos.dtype not in _ROPE_DTYPES
        or sin.dtype not in _ROPE_DTYPES
    ):
        return False
    if identity is not None and (
        identity.numel() != head_dim or identity.dtype not in _ROPE_DTYPES
    ):
        return False
    if return_raw_k and not round_norm_before_rope:
        return False
    return True


def can_use_vidu_qkv_qk_rmsnorm_rope_npu(
    qkv: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    widths: tuple[int, ...],
    *,
    round_norm_before_rope: bool,
    identity: Tensor | None = None,
    out_q: Tensor | None = None,
    out_k: Tensor | None = None,
    out_v: Tensor | None = None,
    return_raw_k: bool = False,
) -> bool:
    tensors: list[Tensor] = [qkv, q_weight, k_weight, cos, sin]
    for opt in (identity, out_q, out_k, out_v):
        if opt is not None:
            tensors.append(opt)
    if not _check_common_npu_tensors(tuple(tensors)):
        return False
    if (
        qkv.dtype != torch.bfloat16
        or qkv.ndim != 4
        or qkv.shape[2] != 3
        or qkv.stride(-1) != 1
    ):
        return False
    tokens, heads, _, dim = qkv.shape
    if dim not in _SUPPORTED_HEAD_DIMS:
        return False
    if len(widths) not in (1, 3):
        return False
    if any(w <= 0 or (w % 2) != 0 for w in widths) or sum(widths) > dim:
        return False
    if q_weight.numel() != dim or k_weight.numel() != dim:
        return False
    if q_weight.dtype not in _ROPE_DTYPES or k_weight.dtype not in _ROPE_DTYPES:
        return False
    if (
        cos.shape != sin.shape
        or cos.ndim != 2
        or cos.shape[0] not in (1, tokens)
        or cos.shape[1] < sum(widths) // 2
        or cos.dtype not in _ROPE_DTYPES
        or sin.dtype not in _ROPE_DTYPES
    ):
        return False
    if identity is not None and (
        identity.numel() != dim or identity.dtype not in _ROPE_DTYPES
    ):
        return False
    if return_raw_k and not round_norm_before_rope:
        return False
    shape_thd = (tokens, heads, dim)
    for out_t in (out_q, out_k, out_v):
        if out_t is not None and (
            out_t.dtype != torch.bfloat16
            or out_t.shape != shape_thd
            or out_t.stride(-1) != 1
        ):
            return False
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "TOKENS",
            "QKV_S0",
            "QKV_S1",
            "QKV_S2",
            "COS_S0",
            "SIN_S0",
            "OQ_S0",
            "OQ_S1",
            "OK_S0",
            "OK_S1",
            "OV_S0",
            "OV_S1",
            "ORAW_S0",
            "ORAW_S1",
            "num_programs",
        ]
    )
    def _vidu_qkv_rope_1axis_npu_kernel(
        QKV_ptr,
        QW_ptr,
        KW_ptr,
        COS_ptr,
        SIN_ptr,
        ID_ptr,
        OQ_ptr,
        OK_ptr,
        OV_ptr,
        ORAW_ptr,
        TOKENS,
        QKV_S0,
        QKV_S1,
        QKV_S2,
        COS_S0,
        SIN_S0,
        OQ_S0,
        OQ_S1,
        OK_S0,
        OK_S1,
        OV_S0,
        OV_S1,
        ORAW_S0,
        ORAW_S1,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        W0: tl.constexpr,
        B0: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BROADCAST_ROPE: tl.constexpr,
        ROUND_NORM_BEFORE_ROPE: tl.constexpr,
        HAS_IDENTITY: tl.constexpr,
        WRITE_RAW_K: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        EPS: tl.constexpr,
        num_programs,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tokens64 = TOKENS.to(tl.int64)
        qkv_s0 = QKV_S0.to(tl.int64)
        qkv_s1 = QKV_S1.to(tl.int64)
        qkv_s2 = QKV_S2.to(tl.int64)
        cos_s0 = COS_S0.to(tl.int64)
        sin_s0 = SIN_S0.to(tl.int64)
        oq_s0 = OQ_S0.to(tl.int64)
        oq_s1 = OQ_S1.to(tl.int64)
        ok_s0 = OK_S0.to(tl.int64)
        ok_s1 = OK_S1.to(tl.int64)
        ov_s0 = OV_S0.to(tl.int64)
        ov_s1 = OV_S1.to(tl.int64)
        oraw_s0 = ORAW_S0.to(tl.int64)
        oraw_s1 = ORAW_S1.to(tl.int64)

        H0: tl.constexpr = W0 // 2
        TAIL: tl.constexpr = DIM - W0
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, DIM)
        o0 = tl.arange(0, B0)
        m0 = o0 < H0
        ot = tl.arange(0, BT)
        mt = ot < TAIL

        qw_a = tl.load(QW_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        qw_b = tl.load(QW_ptr + H0 + o0, mask=m0, other=0.0).to(tl.float32)
        kw_a = tl.load(KW_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        kw_b = tl.load(KW_ptr + H0 + o0, mask=m0, other=0.0).to(tl.float32)
        if HAS_TAIL:
            qw_t = tl.load(QW_ptr + W0 + ot, mask=mt, other=0.0).to(tl.float32)
            kw_t = tl.load(KW_ptr + W0 + ot, mask=mt, other=0.0).to(tl.float32)
        if HAS_IDENTITY:
            id_a = (
                tl.load(ID_ptr + o0, mask=m0, other=0.0).to(tl.bfloat16).to(tl.float32)
            )
            id_b = (
                tl.load(ID_ptr + H0 + o0, mask=m0, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            if HAS_TAIL:
                id_t = (
                    tl.load(ID_ptr + W0 + ot, mask=mt, other=0.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )

        tok = pid
        while tok < tokens64:
            rope_row = 0 if BROADCAST_ROPE else tok
            c0 = tl.load(COS_ptr + rope_row * cos_s0 + o0, mask=m0, other=1.0).to(
                tl.float32
            )
            s0 = tl.load(SIN_ptr + rope_row * sin_s0 + o0, mask=m0, other=0.0).to(
                tl.float32
            )

            for hb in tl.static_range(0, HEADS, BLOCK_H):
                h = hb + offs_h
                h64 = h[:, None].to(tl.int64)
                hm2 = (h < HEADS)[:, None]
                hm0 = hm2 & m0[None, :]
                hmt = hm2 & mt[None, :]
                base = tok * qkv_s0 + h64 * qkv_s1

                # Q
                qa = tl.load(QKV_ptr + base + o0[None, :], mask=hm0, other=0.0).to(
                    tl.float32
                )
                qb = tl.load(QKV_ptr + base + H0 + o0[None, :], mask=hm0, other=0.0).to(
                    tl.float32
                )
                q_ss = tl.sum(qa * qa, axis=1) + tl.sum(qb * qb, axis=1)
                if HAS_TAIL:
                    qt = tl.load(
                        QKV_ptr + base + W0 + ot[None, :], mask=hmt, other=0.0
                    ).to(tl.float32)
                    q_ss += tl.sum(qt * qt, axis=1)
                q_inv = tl.rsqrt(q_ss * (1.0 / DIM) + EPS)[:, None]
                qa = (qa * q_inv) * qw_a[None, :]
                qb = (qb * q_inv) * qw_b[None, :]
                if ROUND_NORM_BEFORE_ROPE:
                    qa = qa.to(tl.bfloat16).to(tl.float32)
                    qb = qb.to(tl.bfloat16).to(tl.float32)
                qa_out = (qa * c0[None, :] - qb * s0[None, :]).to(tl.bfloat16)
                qb_out = (qb * c0[None, :] + qa * s0[None, :]).to(tl.bfloat16)
                if HAS_IDENTITY:
                    qa_out = (qa_out.to(tl.float32) + id_a[None, :]).to(tl.bfloat16)
                    qb_out = (qb_out.to(tl.float32) + id_b[None, :]).to(tl.bfloat16)
                oq_base = tok * oq_s0 + h64 * oq_s1
                tl.store(OQ_ptr + oq_base + o0[None, :], qa_out, mask=hm0)
                tl.store(OQ_ptr + oq_base + H0 + o0[None, :], qb_out, mask=hm0)
                if HAS_TAIL:
                    qt_out = ((qt * q_inv) * qw_t[None, :]).to(tl.bfloat16)
                    if HAS_IDENTITY:
                        qt_out = (qt_out.to(tl.float32) + id_t[None, :]).to(tl.bfloat16)
                    tl.store(OQ_ptr + oq_base + W0 + ot[None, :], qt_out, mask=hmt)

                # K
                k_base = base + qkv_s2
                ka = tl.load(QKV_ptr + k_base + o0[None, :], mask=hm0, other=0.0).to(
                    tl.float32
                )
                kb = tl.load(
                    QKV_ptr + k_base + H0 + o0[None, :], mask=hm0, other=0.0
                ).to(tl.float32)
                k_ss = tl.sum(ka * ka, axis=1) + tl.sum(kb * kb, axis=1)
                if HAS_TAIL:
                    kt = tl.load(
                        QKV_ptr + k_base + W0 + ot[None, :], mask=hmt, other=0.0
                    ).to(tl.float32)
                    k_ss += tl.sum(kt * kt, axis=1)
                k_inv = tl.rsqrt(k_ss * (1.0 / DIM) + EPS)[:, None]
                ka = (ka * k_inv) * kw_a[None, :]
                kb = (kb * k_inv) * kw_b[None, :]
                if ROUND_NORM_BEFORE_ROPE:
                    ka_bf16 = ka.to(tl.bfloat16)
                    kb_bf16 = kb.to(tl.bfloat16)
                    if WRITE_RAW_K:
                        oraw_base = tok * oraw_s0 + h64 * oraw_s1
                        tl.store(ORAW_ptr + oraw_base + o0[None, :], ka_bf16, mask=hm0)
                        tl.store(
                            ORAW_ptr + oraw_base + H0 + o0[None, :], kb_bf16, mask=hm0
                        )
                    ka = ka_bf16.to(tl.float32)
                    kb = kb_bf16.to(tl.float32)
                ka_out = (ka * c0[None, :] - kb * s0[None, :]).to(tl.bfloat16)
                kb_out = (kb * c0[None, :] + ka * s0[None, :]).to(tl.bfloat16)
                if HAS_IDENTITY:
                    ka_out = (ka_out.to(tl.float32) + id_a[None, :]).to(tl.bfloat16)
                    kb_out = (kb_out.to(tl.float32) + id_b[None, :]).to(tl.bfloat16)
                ok_base = tok * ok_s0 + h64 * ok_s1
                tl.store(OK_ptr + ok_base + o0[None, :], ka_out, mask=hm0)
                tl.store(OK_ptr + ok_base + H0 + o0[None, :], kb_out, mask=hm0)
                if HAS_TAIL:
                    kt_bf16 = ((kt * k_inv) * kw_t[None, :]).to(tl.bfloat16)
                    if ROUND_NORM_BEFORE_ROPE and WRITE_RAW_K:
                        oraw_base = tok * oraw_s0 + h64 * oraw_s1
                        tl.store(
                            ORAW_ptr + oraw_base + W0 + ot[None, :], kt_bf16, mask=hmt
                        )
                    kt_out = kt_bf16
                    if HAS_IDENTITY:
                        kt_out = (kt_out.to(tl.float32) + id_t[None, :]).to(tl.bfloat16)
                    tl.store(OK_ptr + ok_base + W0 + ot[None, :], kt_out, mask=hmt)

                # V: direct coalesced copy
                v_val = tl.load(
                    QKV_ptr + base + 2 * qkv_s2 + offs_d[None, :], mask=hm2, other=0.0
                ).to(tl.bfloat16)
                tl.store(
                    OV_ptr + tok * ov_s0 + h64 * ov_s1 + offs_d[None, :],
                    v_val,
                    mask=hm2,
                )

            tok += num_programs

    @triton.jit(
        do_not_specialize=[
            "TOKENS",
            "QKV_S0",
            "QKV_S1",
            "QKV_S2",
            "COS_S0",
            "SIN_S0",
            "OQ_S0",
            "OQ_S1",
            "OK_S0",
            "OK_S1",
            "OV_S0",
            "OV_S1",
            "ORAW_S0",
            "ORAW_S1",
            "num_programs",
        ]
    )
    def _vidu_qkv_rope_3axis_npu_kernel(
        QKV_ptr,
        QW_ptr,
        KW_ptr,
        COS_ptr,
        SIN_ptr,
        ID_ptr,
        OQ_ptr,
        OK_ptr,
        OV_ptr,
        ORAW_ptr,
        TOKENS,
        QKV_S0,
        QKV_S1,
        QKV_S2,
        COS_S0,
        SIN_S0,
        OQ_S0,
        OQ_S1,
        OK_S0,
        OK_S1,
        OV_S0,
        OV_S1,
        ORAW_S0,
        ORAW_S1,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        W0: tl.constexpr,
        W1: tl.constexpr,
        W2: tl.constexpr,
        B0: tl.constexpr,
        B1: tl.constexpr,
        B2: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BROADCAST_ROPE: tl.constexpr,
        ROUND_NORM_BEFORE_ROPE: tl.constexpr,
        HAS_IDENTITY: tl.constexpr,
        WRITE_RAW_K: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        EPS: tl.constexpr,
        num_programs,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tokens64 = TOKENS.to(tl.int64)
        qkv_s0 = QKV_S0.to(tl.int64)
        qkv_s1 = QKV_S1.to(tl.int64)
        qkv_s2 = QKV_S2.to(tl.int64)
        cos_s0 = COS_S0.to(tl.int64)
        sin_s0 = SIN_S0.to(tl.int64)
        oq_s0 = OQ_S0.to(tl.int64)
        oq_s1 = OQ_S1.to(tl.int64)
        ok_s0 = OK_S0.to(tl.int64)
        ok_s1 = OK_S1.to(tl.int64)
        ov_s0 = OV_S0.to(tl.int64)
        ov_s1 = OV_S1.to(tl.int64)
        oraw_s0 = ORAW_S0.to(tl.int64)
        oraw_s1 = ORAW_S1.to(tl.int64)

        H0: tl.constexpr = W0 // 2
        H1: tl.constexpr = W1 // 2
        H2: tl.constexpr = W2 // 2
        ROT_W: tl.constexpr = W0 + W1 + W2
        TAIL: tl.constexpr = DIM - ROT_W

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, DIM)
        o0 = tl.arange(0, B0)
        o1 = tl.arange(0, B1)
        o2 = tl.arange(0, B2)
        ot = tl.arange(0, BT)
        m0 = o0 < H0
        m1 = o1 < H1
        m2 = o2 < H2
        mt = ot < TAIL

        qw_0a = tl.load(QW_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        qw_0b = tl.load(QW_ptr + H0 + o0, mask=m0, other=0.0).to(tl.float32)
        qw_1a = tl.load(QW_ptr + W0 + o1, mask=m1, other=0.0).to(tl.float32)
        qw_1b = tl.load(QW_ptr + W0 + H1 + o1, mask=m1, other=0.0).to(tl.float32)
        qw_2a = tl.load(QW_ptr + W0 + W1 + o2, mask=m2, other=0.0).to(tl.float32)
        qw_2b = tl.load(QW_ptr + W0 + W1 + H2 + o2, mask=m2, other=0.0).to(tl.float32)

        kw_0a = tl.load(KW_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        kw_0b = tl.load(KW_ptr + H0 + o0, mask=m0, other=0.0).to(tl.float32)
        kw_1a = tl.load(KW_ptr + W0 + o1, mask=m1, other=0.0).to(tl.float32)
        kw_1b = tl.load(KW_ptr + W0 + H1 + o1, mask=m1, other=0.0).to(tl.float32)
        kw_2a = tl.load(KW_ptr + W0 + W1 + o2, mask=m2, other=0.0).to(tl.float32)
        kw_2b = tl.load(KW_ptr + W0 + W1 + H2 + o2, mask=m2, other=0.0).to(tl.float32)

        if HAS_TAIL:
            qw_t = tl.load(QW_ptr + ROT_W + ot, mask=mt, other=0.0).to(tl.float32)
            kw_t = tl.load(KW_ptr + ROT_W + ot, mask=mt, other=0.0).to(tl.float32)

        if HAS_IDENTITY:
            id_0a = (
                tl.load(ID_ptr + o0, mask=m0, other=0.0).to(tl.bfloat16).to(tl.float32)
            )
            id_0b = (
                tl.load(ID_ptr + H0 + o0, mask=m0, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            id_1a = (
                tl.load(ID_ptr + W0 + o1, mask=m1, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            id_1b = (
                tl.load(ID_ptr + W0 + H1 + o1, mask=m1, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            id_2a = (
                tl.load(ID_ptr + W0 + W1 + o2, mask=m2, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            id_2b = (
                tl.load(ID_ptr + W0 + W1 + H2 + o2, mask=m2, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            if HAS_TAIL:
                id_t = (
                    tl.load(ID_ptr + ROT_W + ot, mask=mt, other=0.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )

        tok = pid
        while tok < tokens64:
            rope_row = 0 if BROADCAST_ROPE else tok
            c0 = tl.load(COS_ptr + rope_row * cos_s0 + o0, mask=m0, other=1.0).to(
                tl.float32
            )
            s0 = tl.load(SIN_ptr + rope_row * sin_s0 + o0, mask=m0, other=0.0).to(
                tl.float32
            )
            c1 = tl.load(COS_ptr + rope_row * cos_s0 + H0 + o1, mask=m1, other=1.0).to(
                tl.float32
            )
            s1 = tl.load(SIN_ptr + rope_row * sin_s0 + H0 + o1, mask=m1, other=0.0).to(
                tl.float32
            )
            c2 = tl.load(
                COS_ptr + rope_row * cos_s0 + H0 + H1 + o2, mask=m2, other=1.0
            ).to(tl.float32)
            s2 = tl.load(
                SIN_ptr + rope_row * sin_s0 + H0 + H1 + o2, mask=m2, other=0.0
            ).to(tl.float32)

            for hb in tl.static_range(0, HEADS, BLOCK_H):
                h = hb + offs_h
                h64 = h[:, None].to(tl.int64)
                hm2 = (h < HEADS)[:, None]
                hm0 = hm2 & m0[None, :]
                hm1 = hm2 & m1[None, :]
                hm2_ = hm2 & m2[None, :]
                hmt = hm2 & mt[None, :]
                base = tok * qkv_s0 + h64 * qkv_s1

                # Q
                qa0 = tl.load(QKV_ptr + base + o0[None, :], mask=hm0, other=0.0).to(
                    tl.float32
                )
                qb0 = tl.load(
                    QKV_ptr + base + H0 + o0[None, :], mask=hm0, other=0.0
                ).to(tl.float32)
                qa1 = tl.load(
                    QKV_ptr + base + W0 + o1[None, :], mask=hm1, other=0.0
                ).to(tl.float32)
                qb1 = tl.load(
                    QKV_ptr + base + W0 + H1 + o1[None, :], mask=hm1, other=0.0
                ).to(tl.float32)
                qa2 = tl.load(
                    QKV_ptr + base + W0 + W1 + o2[None, :], mask=hm2_, other=0.0
                ).to(tl.float32)
                qb2 = tl.load(
                    QKV_ptr + base + W0 + W1 + H2 + o2[None, :], mask=hm2_, other=0.0
                ).to(tl.float32)
                q_ss = (
                    tl.sum(qa0 * qa0, axis=1)
                    + tl.sum(qb0 * qb0, axis=1)
                    + tl.sum(qa1 * qa1, axis=1)
                    + tl.sum(qb1 * qb1, axis=1)
                    + tl.sum(qa2 * qa2, axis=1)
                    + tl.sum(qb2 * qb2, axis=1)
                )
                if HAS_TAIL:
                    qt = tl.load(
                        QKV_ptr + base + ROT_W + ot[None, :], mask=hmt, other=0.0
                    ).to(tl.float32)
                    q_ss += tl.sum(qt * qt, axis=1)
                q_inv = tl.rsqrt(q_ss * (1.0 / DIM) + EPS)[:, None]
                qa0 = (qa0 * q_inv) * qw_0a[None, :]
                qb0 = (qb0 * q_inv) * qw_0b[None, :]
                qa1 = (qa1 * q_inv) * qw_1a[None, :]
                qb1 = (qb1 * q_inv) * qw_1b[None, :]
                qa2 = (qa2 * q_inv) * qw_2a[None, :]
                qb2 = (qb2 * q_inv) * qw_2b[None, :]
                if ROUND_NORM_BEFORE_ROPE:
                    qa0 = qa0.to(tl.bfloat16).to(tl.float32)
                    qb0 = qb0.to(tl.bfloat16).to(tl.float32)
                    qa1 = qa1.to(tl.bfloat16).to(tl.float32)
                    qb1 = qb1.to(tl.bfloat16).to(tl.float32)
                    qa2 = qa2.to(tl.bfloat16).to(tl.float32)
                    qb2 = qb2.to(tl.bfloat16).to(tl.float32)

                qa0_o = (qa0 * c0[None, :] - qb0 * s0[None, :]).to(tl.bfloat16)
                qb0_o = (qb0 * c0[None, :] + qa0 * s0[None, :]).to(tl.bfloat16)
                qa1_o = (qa1 * c1[None, :] - qb1 * s1[None, :]).to(tl.bfloat16)
                qb1_o = (qb1 * c1[None, :] + qa1 * s1[None, :]).to(tl.bfloat16)
                qa2_o = (qa2 * c2[None, :] - qb2 * s2[None, :]).to(tl.bfloat16)
                qb2_o = (qb2 * c2[None, :] + qa2 * s2[None, :]).to(tl.bfloat16)
                if HAS_IDENTITY:
                    qa0_o = (qa0_o.to(tl.float32) + id_0a[None, :]).to(tl.bfloat16)
                    qb0_o = (qb0_o.to(tl.float32) + id_0b[None, :]).to(tl.bfloat16)
                    qa1_o = (qa1_o.to(tl.float32) + id_1a[None, :]).to(tl.bfloat16)
                    qb1_o = (qb1_o.to(tl.float32) + id_1b[None, :]).to(tl.bfloat16)
                    qa2_o = (qa2_o.to(tl.float32) + id_2a[None, :]).to(tl.bfloat16)
                    qb2_o = (qb2_o.to(tl.float32) + id_2b[None, :]).to(tl.bfloat16)

                oq_base = tok * oq_s0 + h64 * oq_s1
                tl.store(OQ_ptr + oq_base + o0[None, :], qa0_o, mask=hm0)
                tl.store(OQ_ptr + oq_base + H0 + o0[None, :], qb0_o, mask=hm0)
                tl.store(OQ_ptr + oq_base + W0 + o1[None, :], qa1_o, mask=hm1)
                tl.store(OQ_ptr + oq_base + W0 + H1 + o1[None, :], qb1_o, mask=hm1)
                tl.store(OQ_ptr + oq_base + W0 + W1 + o2[None, :], qa2_o, mask=hm2_)
                tl.store(
                    OQ_ptr + oq_base + W0 + W1 + H2 + o2[None, :], qb2_o, mask=hm2_
                )
                if HAS_TAIL:
                    qt_o = ((qt * q_inv) * qw_t[None, :]).to(tl.bfloat16)
                    if HAS_IDENTITY:
                        qt_o = (qt_o.to(tl.float32) + id_t[None, :]).to(tl.bfloat16)
                    tl.store(OQ_ptr + oq_base + ROT_W + ot[None, :], qt_o, mask=hmt)

                # K
                k_base = base + qkv_s2
                ka0 = tl.load(QKV_ptr + k_base + o0[None, :], mask=hm0, other=0.0).to(
                    tl.float32
                )
                kb0 = tl.load(
                    QKV_ptr + k_base + H0 + o0[None, :], mask=hm0, other=0.0
                ).to(tl.float32)
                ka1 = tl.load(
                    QKV_ptr + k_base + W0 + o1[None, :], mask=hm1, other=0.0
                ).to(tl.float32)
                kb1 = tl.load(
                    QKV_ptr + k_base + W0 + H1 + o1[None, :], mask=hm1, other=0.0
                ).to(tl.float32)
                ka2 = tl.load(
                    QKV_ptr + k_base + W0 + W1 + o2[None, :], mask=hm2_, other=0.0
                ).to(tl.float32)
                kb2 = tl.load(
                    QKV_ptr + k_base + W0 + W1 + H2 + o2[None, :], mask=hm2_, other=0.0
                ).to(tl.float32)
                k_ss = (
                    tl.sum(ka0 * ka0, axis=1)
                    + tl.sum(kb0 * kb0, axis=1)
                    + tl.sum(ka1 * ka1, axis=1)
                    + tl.sum(kb1 * kb1, axis=1)
                    + tl.sum(ka2 * ka2, axis=1)
                    + tl.sum(kb2 * kb2, axis=1)
                )
                if HAS_TAIL:
                    kt = tl.load(
                        QKV_ptr + k_base + ROT_W + ot[None, :], mask=hmt, other=0.0
                    ).to(tl.float32)
                    k_ss += tl.sum(kt * kt, axis=1)
                k_inv = tl.rsqrt(k_ss * (1.0 / DIM) + EPS)[:, None]
                ka0 = (ka0 * k_inv) * kw_0a[None, :]
                kb0 = (kb0 * k_inv) * kw_0b[None, :]
                ka1 = (ka1 * k_inv) * kw_1a[None, :]
                kb1 = (kb1 * k_inv) * kw_1b[None, :]
                ka2 = (ka2 * k_inv) * kw_2a[None, :]
                kb2 = (kb2 * k_inv) * kw_2b[None, :]
                if ROUND_NORM_BEFORE_ROPE:
                    ka0_b = ka0.to(tl.bfloat16)
                    kb0_b = kb0.to(tl.bfloat16)
                    ka1_b = ka1.to(tl.bfloat16)
                    kb1_b = kb1.to(tl.bfloat16)
                    ka2_b = ka2.to(tl.bfloat16)
                    kb2_b = kb2.to(tl.bfloat16)
                    if WRITE_RAW_K:
                        oraw_base = tok * oraw_s0 + h64 * oraw_s1
                        tl.store(ORAW_ptr + oraw_base + o0[None, :], ka0_b, mask=hm0)
                        tl.store(
                            ORAW_ptr + oraw_base + H0 + o0[None, :], kb0_b, mask=hm0
                        )
                        tl.store(
                            ORAW_ptr + oraw_base + W0 + o1[None, :], ka1_b, mask=hm1
                        )
                        tl.store(
                            ORAW_ptr + oraw_base + W0 + H1 + o1[None, :],
                            kb1_b,
                            mask=hm1,
                        )
                        tl.store(
                            ORAW_ptr + oraw_base + W0 + W1 + o2[None, :],
                            ka2_b,
                            mask=hm2_,
                        )
                        tl.store(
                            ORAW_ptr + oraw_base + W0 + W1 + H2 + o2[None, :],
                            kb2_b,
                            mask=hm2_,
                        )
                    ka0 = ka0_b.to(tl.float32)
                    kb0 = kb0_b.to(tl.float32)
                    ka1 = ka1_b.to(tl.float32)
                    kb1 = kb1_b.to(tl.float32)
                    ka2 = ka2_b.to(tl.float32)
                    kb2 = kb2_b.to(tl.float32)

                ka0_o = (ka0 * c0[None, :] - kb0 * s0[None, :]).to(tl.bfloat16)
                kb0_o = (kb0 * c0[None, :] + ka0 * s0[None, :]).to(tl.bfloat16)
                ka1_o = (ka1 * c1[None, :] - kb1 * s1[None, :]).to(tl.bfloat16)
                kb1_o = (kb1 * c1[None, :] + ka1 * s1[None, :]).to(tl.bfloat16)
                ka2_o = (ka2 * c2[None, :] - kb2 * s2[None, :]).to(tl.bfloat16)
                kb2_o = (kb2 * c2[None, :] + ka2 * s2[None, :]).to(tl.bfloat16)
                if HAS_IDENTITY:
                    ka0_o = (ka0_o.to(tl.float32) + id_0a[None, :]).to(tl.bfloat16)
                    kb0_o = (kb0_o.to(tl.float32) + id_0b[None, :]).to(tl.bfloat16)
                    ka1_o = (ka1_o.to(tl.float32) + id_1a[None, :]).to(tl.bfloat16)
                    kb1_o = (kb1_o.to(tl.float32) + id_1b[None, :]).to(tl.bfloat16)
                    ka2_o = (ka2_o.to(tl.float32) + id_2a[None, :]).to(tl.bfloat16)
                    kb2_o = (kb2_o.to(tl.float32) + id_2b[None, :]).to(tl.bfloat16)

                ok_base = tok * ok_s0 + h64 * ok_s1
                tl.store(OK_ptr + ok_base + o0[None, :], ka0_o, mask=hm0)
                tl.store(OK_ptr + ok_base + H0 + o0[None, :], kb0_o, mask=hm0)
                tl.store(OK_ptr + ok_base + W0 + o1[None, :], ka1_o, mask=hm1)
                tl.store(OK_ptr + ok_base + W0 + H1 + o1[None, :], kb1_o, mask=hm1)
                tl.store(OK_ptr + ok_base + W0 + W1 + o2[None, :], ka2_o, mask=hm2_)
                tl.store(
                    OK_ptr + ok_base + W0 + W1 + H2 + o2[None, :], kb2_o, mask=hm2_
                )
                if HAS_TAIL:
                    kt_b = ((kt * k_inv) * kw_t[None, :]).to(tl.bfloat16)
                    if ROUND_NORM_BEFORE_ROPE and WRITE_RAW_K:
                        oraw_base = tok * oraw_s0 + h64 * oraw_s1
                        tl.store(
                            ORAW_ptr + oraw_base + ROT_W + ot[None, :], kt_b, mask=hmt
                        )
                    kt_o = kt_b
                    if HAS_IDENTITY:
                        kt_o = (kt_o.to(tl.float32) + id_t[None, :]).to(tl.bfloat16)
                    tl.store(OK_ptr + ok_base + ROT_W + ot[None, :], kt_o, mask=hmt)

                # V: direct coalesced copy
                v_val = tl.load(
                    QKV_ptr + base + 2 * qkv_s2 + offs_d[None, :], mask=hm2, other=0.0
                ).to(tl.bfloat16)
                tl.store(
                    OV_ptr + tok * ov_s0 + h64 * ov_s1 + offs_d[None, :],
                    v_val,
                    mask=hm2,
                )

            tok += num_programs


def vidu_qkv_qk_rmsnorm_rope_npu(
    qkv: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    widths: tuple[int, ...],
    *,
    round_norm_before_rope: bool,
    identity: Tensor | None = None,
    out_q: Tensor | None = None,
    out_k: Tensor | None = None,
    out_v: Tensor | None = None,
    return_raw_k: bool = False,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    if not can_use_vidu_qkv_qk_rmsnorm_rope_npu(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        widths,
        round_norm_before_rope=round_norm_before_rope,
        identity=identity,
        out_q=out_q,
        out_k=out_k,
        out_v=out_v,
        return_raw_k=return_raw_k,
    ):
        raise ValueError("Unsupported inputs for Ascend NPU vidu_qkv_qk_rmsnorm_rope")

    tokens, heads, _, dim = qkv.shape
    shape_thd = (tokens, heads, dim)
    if out_q is None:
        out_q = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    if out_k is None:
        out_k = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    if out_v is None:
        out_v = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    out_raw_k = (
        torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
        if return_raw_k
        else out_k
    )

    if tokens > 0 and heads > 0:
        if cos.stride(-1) != 1 or sin.stride(-1) != 1:
            cos, sin = cos.contiguous(), sin.contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        id_c = qw_c if identity is None else identity.contiguous()

        block_h = min(8, max(4, triton.next_power_of_2(heads)))
        num_cores = _npu_vector_core_count(_npu_device_index(qkv.device))
        grid = min(num_cores, tokens)
        broadcast_rope = cos.shape[0] == 1
        tail = dim - sum(widths)
        has_tail = tail > 0
        bt = max(16, triton.next_power_of_2(tail)) if has_tail else 16

        with torch.npu.device(qkv.device):
            if len(widths) == 1:
                w0 = widths[0]
                b0 = max(16, triton.next_power_of_2(w0 // 2))
                _vidu_qkv_rope_1axis_npu_kernel[(grid,)](
                    qkv,
                    qw_c,
                    kw_c,
                    cos,
                    sin,
                    id_c,
                    out_q,
                    out_k,
                    out_v,
                    out_raw_k,
                    tokens,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos.stride(0),
                    sin.stride(0),
                    out_q.stride(0),
                    out_q.stride(1),
                    out_k.stride(0),
                    out_k.stride(1),
                    out_v.stride(0),
                    out_v.stride(1),
                    out_raw_k.stride(0),
                    out_raw_k.stride(1),
                    HEADS=heads,
                    DIM=dim,
                    W0=w0,
                    B0=b0,
                    BT=bt,
                    BLOCK_H=block_h,
                    BROADCAST_ROPE=broadcast_rope,
                    ROUND_NORM_BEFORE_ROPE=round_norm_before_rope,
                    HAS_IDENTITY=identity is not None,
                    WRITE_RAW_K=return_raw_k,
                    HAS_TAIL=has_tail,
                    EPS=float(eps),
                    num_programs=grid,
                )
            else:
                w0, w1, w2 = widths
                b0 = max(16, triton.next_power_of_2(w0 // 2))
                b1 = max(16, triton.next_power_of_2(w1 // 2))
                b2 = max(16, triton.next_power_of_2(w2 // 2))
                _vidu_qkv_rope_3axis_npu_kernel[(grid,)](
                    qkv,
                    qw_c,
                    kw_c,
                    cos,
                    sin,
                    id_c,
                    out_q,
                    out_k,
                    out_v,
                    out_raw_k,
                    tokens,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos.stride(0),
                    sin.stride(0),
                    out_q.stride(0),
                    out_q.stride(1),
                    out_k.stride(0),
                    out_k.stride(1),
                    out_v.stride(0),
                    out_v.stride(1),
                    out_raw_k.stride(0),
                    out_raw_k.stride(1),
                    HEADS=heads,
                    DIM=dim,
                    W0=w0,
                    W1=w1,
                    W2=w2,
                    B0=b0,
                    B1=b1,
                    B2=b2,
                    BT=bt,
                    BLOCK_H=block_h,
                    BROADCAST_ROPE=broadcast_rope,
                    ROUND_NORM_BEFORE_ROPE=round_norm_before_rope,
                    HAS_IDENTITY=identity is not None,
                    WRITE_RAW_K=return_raw_k,
                    HAS_TAIL=has_tail,
                    EPS=float(eps),
                    num_programs=grid,
                )

    if return_raw_k:
        return out_q, out_k, out_v, out_raw_k
    return out_q, out_k, out_v
