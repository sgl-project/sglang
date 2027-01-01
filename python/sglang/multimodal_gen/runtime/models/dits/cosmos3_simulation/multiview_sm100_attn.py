# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100/SM103 fast path for Cosmos3 multiview block-sparse attention.

Why two-stream execution?
    On SM100/SM103 (B200/B300), FlashAttention-4 executes ``(256, 128)`` FULL
    block-sparse tiles at peak ``tcgen05`` throughput when ``mask_mod is None``
    and ``aux_tensors is None``. Passing a general ``mask_mod`` and truth-table
    ``aux_tensors`` to resolve the ~7% PARTIAL boundary tiles slows *all* tiles
    (including the FULL tiles) by ~4x.

    This module splits the exact same ``MultiviewBlockSparsity`` truth table
    into two mathematically exact streams:
    1. **Stream 1 (FA4 FULL-only)**: runs all coarse ``(256, 128)`` FULL tiles
       through FA4 with ``mask_mod=None, aux_tensors=None, return_lse=True``.
    2. **Stream 2 (Single-loop refined ``(128, 64)`` Triton + epilogue LSE
       merge)**: refines only the coarse PARTIAL tiles into ``(128, 64)``
       sub-tiles once per request, drops empty sub-tiles, packs newly-FULL and
       remaining PARTIAL sub-tiles into one unified LPT-ordered CSR schedule
       with a zero-initialized accumulator, and merges Stream 1's ``(O, LSE)``
       once in the epilogue in FP32. Because real multiview semantic runs
       (frames/captions) are longer than ``max(BM, BN) = 128``, every partial
       sub-tile has at most one Q-run transition and one K-run transition,
       compressing its entire ``128x64`` binary mask into a single packed
       ``int32`` (``quad_mask``, with ``-1`` denoting an unmasked FULL
       sub-tile). Layouts with shorter runs automatically fall back to an exact
       bit-table Stream 2 kernel using the same single-loop epilogue structure.

    In addition, for single-rank multiview cross-attention, a fused Triton
    kernel combines QK RMSNorm + NeoX RoPE + padded BSHD Q/K/V packing (and UND
    prefix copy) into one pass directly into the request-local packing buffers.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch

from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_attention import (
    MultiviewBlockSparsity,
    _packing_buffer,
    get_multiview_attention_plan,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_layout import (
    MultiviewAttentionContext,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_LOG2E = 1.4426950408889634
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_SM100_MINORS = frozenset({0, 3})  # SM100 (B200/GB200), SM103 (B300/GB300)
_REFINED_BM = 128
_REFINED_BN = 64
_OP_NAMESPACE = "sglang_cosmos3"
_FULL_ONLY_OP_NAME = "multiview_fa4_full_only"

_device_sm100_cache: dict[int, bool] = {}
_fa4_full_only_entry: _Fa4FullOnlyEntry | None = None
_triton_kernels: _TritonKernelBundle | None = None


@dataclasses.dataclass(frozen=True)
class _Fa4FullOnlyEntry:
    flash_attn_func: Any
    block_sparse_cls: Any


@dataclasses.dataclass(frozen=True)
class _TritonKernelBundle:
    stream2_quadmask: Any
    stream2_bittable: Any
    qknorm_rope_pack: Any
    next_power_of_2: Any


@dataclasses.dataclass(frozen=True)
class _MultiviewTwoStreamPlan:
    """Request-local refined schedule derived from ``MultiviewBlockSparsity``."""

    q_block_size: int
    kv_block_size: int
    bm: int
    bn: int
    has_full: bool
    has_partial: bool
    use_quad_mask: bool
    n_active_sq: int
    # Coarse FA4 full-only descriptors
    full_counts: torch.Tensor
    full_indices: torch.Tensor
    zero_counts: torch.Tensor
    zero_indices: torch.Tensor
    # Unified Stream 2 CSR schedule (u_qm == -1 marks an unmasked FULL sub-tile)
    active_sq: torch.Tensor
    u_off: torch.Tensor
    u_cnt: torch.Tensor
    u_idx: torch.Tensor
    u_qm: torch.Tensor
    # Bit-table tensors (used only when use_quad_mask is False)
    q_word_base: torch.Tensor
    k_group_ids: torch.Tensor
    allowed_words: torch.Tensor


def _is_sm100_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _device_sm100_cache.get(idx)
    if cached is not None:
        return cached
    try:
        major, minor = torch.cuda.get_device_capability(idx)
        ok = major == 10 and minor in _SM100_MINORS
    except Exception:  # noqa: BLE001
        ok = False
    _device_sm100_cache[idx] = ok
    return ok


def _load_fa4_full_only() -> _Fa4FullOnlyEntry:
    global _fa4_full_only_entry
    if _fa4_full_only_entry is not None:
        return _fa4_full_only_entry
    from sglang.kernels.ops.attention.flash_attn.cute import flash_attn_func
    from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import (
        BlockSparseTensorsTorch,
    )

    _fa4_full_only_entry = _Fa4FullOnlyEntry(
        flash_attn_func=flash_attn_func,
        block_sparse_cls=BlockSparseTensorsTorch,
    )
    return _fa4_full_only_entry


if not hasattr(getattr(torch.ops, _OP_NAMESPACE), _FULL_ONLY_OP_NAME):

    @torch.library.custom_op(f"{_OP_NAMESPACE}::{_FULL_ONLY_OP_NAME}", mutates_args=())
    def _cosmos3_multiview_fa4_full_only_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        zero_counts: torch.Tensor,
        zero_indices: torch.Tensor,
        full_counts: torch.Tensor,
        full_indices: torch.Tensor,
        q_block_size: int,
        kv_block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entry = _load_fa4_full_only()
        block_sparse = entry.block_sparse_cls(
            mask_block_cnt=zero_counts[None, None],
            mask_block_idx=zero_indices[None, None],
            full_block_cnt=full_counts[None, None],
            full_block_idx=full_indices[None, None],
            block_size=(q_block_size, kv_block_size),
        )
        out, lse = entry.flash_attn_func(
            q,
            k,
            v,
            block_sparse_tensors=block_sparse,
            return_lse=True,
        )
        return out, lse

    @_cosmos3_multiview_fa4_full_only_op.register_fake
    def _cosmos3_multiview_fa4_full_only_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        zero_counts: torch.Tensor,
        zero_indices: torch.Tensor,
        full_counts: torch.Tensor,
        full_indices: torch.Tensor,
        q_block_size: int,
        kv_block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del k, v, zero_counts, zero_indices, full_counts, full_indices
        del q_block_size, kv_block_size
        lse = torch.empty(
            (q.shape[0], q.shape[2], q.shape[1]),
            device=q.device,
            dtype=torch.float32,
        )
        return torch.empty_like(q), lse


def _load_triton_kernels() -> _TritonKernelBundle:
    global _triton_kernels
    if _triton_kernels is not None:
        return _triton_kernels
    import triton
    import triton.language as tl

    @triton.jit
    def _multiview_stream2_quadmask_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        LSE_ptr,
        ACTIVE_SQ,
        U_OFF,
        U_CNT,
        U_IDX,
        U_QM,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ob,
        stride_lb,
        stride_lh,
        sm_scale_log2: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        D: tl.constexpr,
        HAS_STREAM1: tl.constexpr,
    ):
        # GQA-first grid: (H_Q, n_active_sq, B) so all GQA heads sharing a KV
        # head co-schedule on nearby SMs and share K/V tiles in L2.
        hq = tl.program_id(0)
        t_idx = tl.program_id(1)
        b = tl.program_id(2)
        hkv = hq // GQA

        sq = tl.load(ACTIVE_SQ + t_idx)
        q_start = sq * BM
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        rd = tl.arange(0, D)
        offs_m = q_start + rm

        STRIDE_QS: tl.constexpr = H_Q * D
        STRIDE_KS: tl.constexpr = H_KV * D

        q = tl.load(
            Q_ptr + b * stride_qb + offs_m[:, None] * STRIDE_QS + hq * D + rd[None, :]
        )
        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + hkv * D
        v_base = V_ptr + b * stride_vb + hkv * D

        uo = tl.load(U_OFF + sq)
        uc = tl.load(U_CNT + sq)
        for i in range(uc):
            sk = tl.load(U_IDX + uo + i)
            qm = tl.load(U_QM + uo + i)
            offs_n = sk * BN + rn

            k = tl.load(k_base + offs_n[:, None] * STRIDE_KS + rd[None, :])
            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            if qm >= 0:
                q_sp = qm >> 12
                k_sp = (qm >> 4) & 255
                b00 = (qm & 1) != 0
                b01 = (qm & 2) != 0
                b10 = (qm & 4) != 0
                b11 = (qm & 8) != 0
                mask = tl.where(
                    rm[:, None] < q_sp,
                    tl.where(rn[None, :] < k_sp, b00, b01),
                    tl.where(rn[None, :] < k_sp, b10, b11),
                )
                qk = tl.where(mask, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            safe_m = tl.where(m_ij > -1e30, m_ij, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - safe_m), 0.0)
            p = tl.math.exp2(qk - safe_m[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * STRIDE_KS + rd[None, :])
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

        o_ptrs = (
            O_ptr + b * stride_ob + offs_m[:, None] * STRIDE_QS + hq * D + rd[None, :]
        )
        if HAS_STREAM1:
            lse1 = tl.load(LSE_ptr + b * stride_lb + hq * stride_lh + offs_m)
            has1 = (lse1 == lse1) & (lse1 > -1e30) & (lse1 < 1e30)
            lse1_log2 = tl.where(has1, lse1 * 1.4426950408889634, -float("inf"))
            o1 = tl.load(o_ptrs).to(tl.float32)
            m_tot = tl.maximum(lse1_log2, m_i)
            safe_tot = tl.where(m_tot > -1e30, m_tot, 0.0)
            w1 = tl.where(has1, tl.math.exp2(lse1_log2 - safe_tot), 0.0)
            w2 = tl.where(l_i > 0.0, tl.math.exp2(m_i - safe_tot), 0.0)
            denom = w1 + w2 * l_i
            inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            out = (w1[:, None] * o1 + w2[:, None] * acc) * inv_d[:, None]
        else:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = acc * inv_l[:, None]
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty))

    @triton.jit
    def _multiview_stream2_bittable_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        LSE_ptr,
        ACTIVE_SQ,
        U_OFF,
        U_CNT,
        U_IDX,
        U_QM,
        Q_WORD_BASE,
        K_GROUP_IDS,
        ALLOWED_WORDS,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ob,
        stride_lb,
        stride_lh,
        sm_scale_log2: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        D: tl.constexpr,
        HAS_STREAM1: tl.constexpr,
    ):
        hq = tl.program_id(0)
        t_idx = tl.program_id(1)
        b = tl.program_id(2)
        hkv = hq // GQA

        sq = tl.load(ACTIVE_SQ + t_idx)
        q_start = sq * BM
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        rd = tl.arange(0, D)
        offs_m = q_start + rm

        STRIDE_QS: tl.constexpr = H_Q * D
        STRIDE_KS: tl.constexpr = H_KV * D

        q = tl.load(
            Q_ptr + b * stride_qb + offs_m[:, None] * STRIDE_QS + hq * D + rd[None, :]
        )
        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + hkv * D
        v_base = V_ptr + b * stride_vb + hkv * D

        q_wb = tl.load(Q_WORD_BASE + offs_m)
        q_valid = q_wb >= 0
        q_wb_safe = tl.where(q_valid, q_wb, 0)

        uo = tl.load(U_OFF + sq)
        uc = tl.load(U_CNT + sq)
        for i in range(uc):
            sk = tl.load(U_IDX + uo + i)
            qm = tl.load(U_QM + uo + i)
            offs_n = sk * BN + rn

            k = tl.load(k_base + offs_n[:, None] * STRIDE_KS + rd[None, :])
            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            if qm >= 0:
                k_gid = tl.load(K_GROUP_IDS + offs_n)
                k_valid = k_gid >= 0
                k_gid_safe = tl.where(k_valid, k_gid, 0)
                word_idx = q_wb_safe[:, None] + (k_gid_safe[None, :] >> 5)
                word = tl.load(ALLOWED_WORDS + word_idx)
                bit = (word >> (k_gid_safe[None, :] & 31)) & 1
                mask = q_valid[:, None] & k_valid[None, :] & (bit != 0)
                qk = tl.where(mask, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            safe_m = tl.where(m_ij > -1e30, m_ij, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - safe_m), 0.0)
            p = tl.math.exp2(qk - safe_m[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * STRIDE_KS + rd[None, :])
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

        o_ptrs = (
            O_ptr + b * stride_ob + offs_m[:, None] * STRIDE_QS + hq * D + rd[None, :]
        )
        if HAS_STREAM1:
            lse1 = tl.load(LSE_ptr + b * stride_lb + hq * stride_lh + offs_m)
            has1 = (lse1 == lse1) & (lse1 > -1e30) & (lse1 < 1e30)
            lse1_log2 = tl.where(has1, lse1 * 1.4426950408889634, -float("inf"))
            o1 = tl.load(o_ptrs).to(tl.float32)
            m_tot = tl.maximum(lse1_log2, m_i)
            safe_tot = tl.where(m_tot > -1e30, m_tot, 0.0)
            w1 = tl.where(has1, tl.math.exp2(lse1_log2 - safe_tot), 0.0)
            w2 = tl.where(l_i > 0.0, tl.math.exp2(m_i - safe_tot), 0.0)
            denom = w1 + w2 * l_i
            inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            out = (w1[:, None] * o1 + w2[:, None] * acc) * inv_d[:, None]
        else:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = acc * inv_l[:, None]
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty))

    @triton.jit
    def _multiview_qknorm_rope_pack_qkv_kernel(
        QKV_ptr,
        K_UND_ptr,
        V_UND_ptr,
        Q_OUT_ptr,
        K_OUT_ptr,
        V_OUT_ptr,
        QW_ptr,
        KW_ptr,
        COS_SIN_ptr,
        POS_ptr,
        stride_qkv_b,
        stride_qkv_s,
        stride_qkv_h,
        stride_ku_b,
        stride_ku_s,
        stride_ku_h,
        stride_vu_b,
        stride_vu_s,
        stride_vu_h,
        stride_qo_b,
        stride_qo_s,
        stride_qo_h,
        stride_ko_b,
        stride_ko_s,
        stride_ko_h,
        stride_vo_b,
        stride_vo_s,
        stride_vo_h,
        stride_cs_row,
        S_GEN,
        S_UND,
        PADDED_UND,
        MAX_S,
        eps: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        H_Q_PAD: tl.constexpr,
        H_KV_PAD: tl.constexpr,
        HALF: tl.constexpr,
    ):
        # 1 CTA per (b, s) token: loads cos/sin and norm weights once, transforms
        # all H_Q + H_KV heads in FP32, copies V, and writes directly into the
        # padded BSHD attention buffers (plus UND prefix copy when s < S_UND).
        pid = tl.program_id(0)
        b = pid // MAX_S
        s = pid - b * MAX_S

        rd = tl.arange(0, HALF)
        rhk = tl.arange(0, H_KV_PAD)
        hk_mask = rhk < H_KV

        if s < S_GEN:
            pos = tl.load(POS_ptr + b * S_GEN + s)
            cs_row = COS_SIN_ptr + pos * stride_cs_row
            cos = tl.load(cs_row + rd).to(tl.float32)
            sin = tl.load(cs_row + HALF + rd).to(tl.float32)

            qw0 = tl.load(QW_ptr + rd).to(tl.float32)
            qw1 = tl.load(QW_ptr + HALF + rd).to(tl.float32)

            rhq = tl.arange(0, H_Q_PAD)
            hq_mask = rhq < H_Q
            qkv_tok = QKV_ptr + b * stride_qkv_b + s * stride_qkv_s

            # Q: RMSNorm + NeoX RoPE -> Q_OUT[b, s, :H_Q, :]
            q1 = tl.load(
                qkv_tok + rhq[:, None] * stride_qkv_h + rd[None, :],
                mask=hq_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q2 = tl.load(
                qkv_tok + rhq[:, None] * stride_qkv_h + (HALF + rd[None, :]),
                mask=hq_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q_ms = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (
                1.0 / (2.0 * HALF)
            )
            q_inv = tl.math.rsqrt(q_ms + eps)
            nq1 = q1 * q_inv[:, None] * qw0[None, :]
            nq2 = q2 * q_inv[:, None] * qw1[None, :]
            rq1 = nq1 * cos[None, :] - nq2 * sin[None, :]
            rq2 = nq2 * cos[None, :] + nq1 * sin[None, :]
            qo_tok = Q_OUT_ptr + b * stride_qo_b + s * stride_qo_s
            tl.store(
                qo_tok + rhq[:, None] * stride_qo_h + rd[None, :],
                rq1.to(Q_OUT_ptr.dtype.element_ty),
                mask=hq_mask[:, None],
            )
            tl.store(
                qo_tok + rhq[:, None] * stride_qo_h + (HALF + rd[None, :]),
                rq2.to(Q_OUT_ptr.dtype.element_ty),
                mask=hq_mask[:, None],
            )

            # K: RMSNorm + NeoX RoPE -> K_OUT[b, PADDED_UND + s, :H_KV, :]
            kw0 = tl.load(KW_ptr + rd).to(tl.float32)
            kw1 = tl.load(KW_ptr + HALF + rd).to(tl.float32)
            k_in_off = (H_Q + rhk[:, None]) * stride_qkv_h
            k1 = tl.load(
                qkv_tok + k_in_off + rd[None, :],
                mask=hk_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            k2 = tl.load(
                qkv_tok + k_in_off + (HALF + rd[None, :]),
                mask=hk_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            k_ms = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (
                1.0 / (2.0 * HALF)
            )
            k_inv = tl.math.rsqrt(k_ms + eps)
            nk1 = k1 * k_inv[:, None] * kw0[None, :]
            nk2 = k2 * k_inv[:, None] * kw1[None, :]
            rk1 = nk1 * cos[None, :] - nk2 * sin[None, :]
            rk2 = nk2 * cos[None, :] + nk1 * sin[None, :]
            ko_tok = K_OUT_ptr + b * stride_ko_b + (PADDED_UND + s) * stride_ko_s
            tl.store(
                ko_tok + rhk[:, None] * stride_ko_h + rd[None, :],
                rk1.to(K_OUT_ptr.dtype.element_ty),
                mask=hk_mask[:, None],
            )
            tl.store(
                ko_tok + rhk[:, None] * stride_ko_h + (HALF + rd[None, :]),
                rk2.to(K_OUT_ptr.dtype.element_ty),
                mask=hk_mask[:, None],
            )

            # V: direct copy -> V_OUT[b, PADDED_UND + s, :H_KV, :]
            v_in_off = (H_Q + H_KV + rhk[:, None]) * stride_qkv_h
            v1 = tl.load(
                qkv_tok + v_in_off + rd[None, :],
                mask=hk_mask[:, None],
                other=0.0,
            )
            v2 = tl.load(
                qkv_tok + v_in_off + (HALF + rd[None, :]),
                mask=hk_mask[:, None],
                other=0.0,
            )
            vo_tok = V_OUT_ptr + b * stride_vo_b + (PADDED_UND + s) * stride_vo_s
            tl.store(
                vo_tok + rhk[:, None] * stride_vo_h + rd[None, :],
                v1,
                mask=hk_mask[:, None],
            )
            tl.store(
                vo_tok + rhk[:, None] * stride_vo_h + (HALF + rd[None, :]),
                v2,
                mask=hk_mask[:, None],
            )

        if s < S_UND:
            ku_tok = K_UND_ptr + b * stride_ku_b + s * stride_ku_s
            ko_u_tok = K_OUT_ptr + b * stride_ko_b + s * stride_ko_s
            ku1 = tl.load(
                ku_tok + rhk[:, None] * stride_ku_h + rd[None, :],
                mask=hk_mask[:, None],
                other=0.0,
            )
            ku2 = tl.load(
                ku_tok + rhk[:, None] * stride_ku_h + (HALF + rd[None, :]),
                mask=hk_mask[:, None],
                other=0.0,
            )
            tl.store(
                ko_u_tok + rhk[:, None] * stride_ko_h + rd[None, :],
                ku1,
                mask=hk_mask[:, None],
            )
            tl.store(
                ko_u_tok + rhk[:, None] * stride_ko_h + (HALF + rd[None, :]),
                ku2,
                mask=hk_mask[:, None],
            )

            vu_tok = V_UND_ptr + b * stride_vu_b + s * stride_vu_s
            vo_u_tok = V_OUT_ptr + b * stride_vo_b + s * stride_vo_s
            vu1 = tl.load(
                vu_tok + rhk[:, None] * stride_vu_h + rd[None, :],
                mask=hk_mask[:, None],
                other=0.0,
            )
            vu2 = tl.load(
                vu_tok + rhk[:, None] * stride_vu_h + (HALF + rd[None, :]),
                mask=hk_mask[:, None],
                other=0.0,
            )
            tl.store(
                vo_u_tok + rhk[:, None] * stride_vo_h + rd[None, :],
                vu1,
                mask=hk_mask[:, None],
            )
            tl.store(
                vo_u_tok + rhk[:, None] * stride_vo_h + (HALF + rd[None, :]),
                vu2,
                mask=hk_mask[:, None],
            )

    _triton_kernels = _TritonKernelBundle(
        stream2_quadmask=_multiview_stream2_quadmask_kernel,
        stream2_bittable=_multiview_stream2_bittable_kernel,
        qknorm_rope_pack=_multiview_qknorm_rope_pack_qkv_kernel,
        next_power_of_2=triton.next_power_of_2,
    )
    return _triton_kernels


def _pack_unified_csr(
    f_sq: torch.Tensor,
    f_sk: torch.Tensor,
    p_sq: torch.Tensor,
    p_sk: torch.Tensor,
    p_qm: torch.Tensor,
    n_sq: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = f_sq.device
    all_sq = torch.cat([f_sq, p_sq])
    if all_sq.numel() == 0:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        zeros = torch.zeros(n_sq, device=device, dtype=torch.int32)
        return zeros, zeros, empty, empty
    all_sk = torch.cat([f_sk, p_sk])
    all_qm = torch.cat(
        [
            torch.full((f_sq.numel(),), -1, device=device, dtype=torch.int32),
            p_qm.to(torch.int32),
        ]
    )
    order = torch.argsort(all_sq, stable=True)
    all_sq = all_sq[order]
    u_idx = all_sk[order].to(torch.int32).contiguous()
    u_qm = all_qm[order].to(torch.int32).contiguous()
    u_cnt = torch.bincount(all_sq, minlength=n_sq).to(torch.int32).contiguous()
    u_off = torch.zeros(n_sq + 1, device=device, dtype=torch.int32)
    torch.cumsum(u_cnt, dim=0, out=u_off[1:])
    return u_off[:-1].contiguous(), u_cnt, u_idx, u_qm


def _build_twostream_plan(
    sp: MultiviewBlockSparsity,
    *,
    bm: int = _REFINED_BM,
    bn: int = _REFINED_BN,
) -> _MultiviewTwoStreamPlan:
    device = sp.full_counts.device
    q_b, kv_b = sp.q_block_size, sp.kv_block_size
    if q_b % bm != 0 or kv_b % bn != 0:
        raise ValueError(
            f"Refined tile ({bm}, {bn}) must divide FA4 tile ({q_b}, {kv_b})."
        )
    rq = q_b // bm
    rk = kv_b // bn
    n_cq = sp.full_counts.shape[0]
    n_sq = sp.q_word_base.shape[0] // bm
    n_sk = sp.k_group_ids.shape[0] // bn

    has_full = bool(int(sp.full_counts.sum().item()) > 0)
    has_partial = bool(int(sp.partial_counts.sum().item()) > 0)

    zero_counts = torch.zeros(n_cq, device=device, dtype=torch.int32)
    zero_indices = torch.zeros((n_cq, 1), device=device, dtype=torch.int32)

    if not has_partial:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        zeros_sq = torch.zeros(n_sq, device=device, dtype=torch.int32)
        return _MultiviewTwoStreamPlan(
            q_block_size=q_b,
            kv_block_size=kv_b,
            bm=bm,
            bn=bn,
            has_full=has_full,
            has_partial=False,
            use_quad_mask=True,
            n_active_sq=0,
            full_counts=sp.full_counts.contiguous(),
            full_indices=sp.full_indices.contiguous(),
            zero_counts=zero_counts,
            zero_indices=zero_indices,
            active_sq=empty,
            u_off=zeros_sq,
            u_cnt=zeros_sq,
            u_idx=empty,
            u_qm=empty,
            q_word_base=sp.q_word_base.contiguous(),
            k_group_ids=sp.k_group_ids.contiguous(),
            allowed_words=sp.allowed_words.contiguous(),
        )

    # Expand coarse partial (cq, ck) pairs to refined (sq, sk) sub-tiles.
    p_cnt = sp.partial_counts
    cq_ids = torch.arange(n_cq, device=device, dtype=torch.int32).repeat_interleave(
        p_cnt
    )
    max_p = sp.partial_indices.shape[1]
    col = torch.arange(max_p, device=device, dtype=torch.int32)[None, :]
    ck_ids = sp.partial_indices[col < p_cnt[:, None]]

    dq = torch.arange(rq, device=device, dtype=torch.int32)
    dk = torch.arange(rk, device=device, dtype=torch.int32)
    ddq, ddk = torch.meshgrid(dq, dk, indexing="ij")
    sq = (cq_ids[:, None] * rq + ddq.reshape(1, -1)).reshape(-1)
    sk = (ck_ids[:, None] * rk + ddk.reshape(1, -1)).reshape(-1)

    q_wb = sp.q_word_base.view(n_sq, bm)
    k_gid = sp.k_group_ids.view(n_sk, bn)
    aw = sp.allowed_words

    q_chg = q_wb[:, 1:] != q_wb[:, :-1]
    k_chg = k_gid[:, 1:] != k_gid[:, :-1]
    q_chg_cnt = q_chg.sum(dim=1)
    k_chg_cnt = k_chg.sum(dim=1)
    max_q_chg = int(q_chg_cnt[sq].max().item())
    max_k_chg = int(k_chg_cnt[sk].max().item())
    use_quad_mask = max_q_chg <= 1 and max_k_chg <= 1

    if use_quad_mask:
        q_has = q_chg_cnt > 0
        q_split_all = torch.where(
            q_has,
            q_chg.to(torch.int32).argmax(dim=1) + 1,
            torch.full((n_sq,), bm, device=device, dtype=torch.int32),
        )
        k_has = k_chg_cnt > 0
        k_split_all = torch.where(
            k_has,
            k_chg.to(torch.int32).argmax(dim=1) + 1,
            torch.full((n_sk,), bn, device=device, dtype=torch.int32),
        )

        q_wb0 = q_wb[:, 0]
        q_wb1 = q_wb[:, -1]
        k_g0 = k_gid[:, 0]
        k_g1 = k_gid[:, -1]

        def _allowed(wb: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            ok = (wb >= 0) & (g >= 0)
            safe_wb = torch.where(ok, wb, 0)
            safe_g = torch.where(ok, g, 0)
            word = aw[safe_wb + (safe_g >> 5)]
            bit = (word >> (safe_g & 31)) & 1
            return ok & (bit != 0)

        a00 = _allowed(q_wb0[sq], k_g0[sk])
        a01 = _allowed(q_wb0[sq], k_g1[sk])
        a10 = _allowed(q_wb1[sq], k_g0[sk])
        a11 = _allowed(q_wb1[sq], k_g1[sk])

        q_sp = q_split_all[sq]
        k_sp = k_split_all[sk]
        has_q1 = q_sp < bm
        has_k1 = k_sp < bn
        e00 = a00
        e01 = torch.where(has_k1, a01, a00)
        e10 = torch.where(has_q1, a10, a00)
        e11 = torch.where(has_q1 & has_k1, a11, torch.where(has_q1, a10, e01))

        is_full = e00 & e01 & e10 & e11
        is_empty = ~(e00 | e01 | e10 | e11)
        is_part = (~is_full) & (~is_empty)

        quad_bits = (
            e00[is_part].to(torch.int32)
            | (e01[is_part].to(torch.int32) << 1)
            | (e10[is_part].to(torch.int32) << 2)
            | (e11[is_part].to(torch.int32) << 3)
        )
        p_qm = (
            (q_sp[is_part].to(torch.int32) << 12)
            | (k_sp[is_part].to(torch.int32) << 4)
            | quad_bits
        )
        u_off, u_cnt, u_idx, u_qm = _pack_unified_csr(
            sq[is_full], sk[is_full], sq[is_part], sk[is_part], p_qm, n_sq
        )
    else:
        # Exact general classification for layouts with short runs (< BM or < BN).
        n_sub = sq.shape[0]
        is_full = torch.empty(n_sub, device=device, dtype=torch.bool)
        is_empty = torch.empty(n_sub, device=device, dtype=torch.bool)
        chunk = 512
        for start in range(0, n_sub, chunk):
            end = min(start + chunk, n_sub)
            c_qwb = q_wb[sq[start:end]]
            c_kg = k_gid[sk[start:end]]
            q_ok = c_qwb >= 0
            k_ok = c_kg >= 0
            s_qwb = torch.where(q_ok, c_qwb, 0)
            s_kg = torch.where(k_ok, c_kg, 0)
            words = aw[s_qwb[:, :, None] + (s_kg[:, None, :] >> 5)]
            bits = (words >> (s_kg[:, None, :] & 31)) & 1
            allowed_tile = q_ok[:, :, None] & k_ok[:, None, :] & (bits != 0)
            allowed_flat = allowed_tile.flatten(1)
            is_full[start:end] = allowed_flat.all(dim=1)
            is_empty[start:end] = ~allowed_flat.any(dim=1)
        is_part = (~is_full) & (~is_empty)
        p_flag = torch.zeros(
            int(is_part.sum().item()), device=device, dtype=torch.int32
        )
        u_off, u_cnt, u_idx, u_qm = _pack_unified_csr(
            sq[is_full], sk[is_full], sq[is_part], sk[is_part], p_flag, n_sq
        )

    active = torch.nonzero(u_cnt > 0, as_tuple=False).squeeze(-1).to(torch.int32)
    if active.numel() > 1:
        lpt_order = torch.argsort(u_cnt[active], descending=True, stable=True)
        active = active[lpt_order]
    active = active.contiguous()

    return _MultiviewTwoStreamPlan(
        q_block_size=q_b,
        kv_block_size=kv_b,
        bm=bm,
        bn=bn,
        has_full=has_full,
        has_partial=active.numel() > 0,
        use_quad_mask=use_quad_mask,
        n_active_sq=int(active.numel()),
        full_counts=sp.full_counts.contiguous(),
        full_indices=sp.full_indices.contiguous(),
        zero_counts=zero_counts,
        zero_indices=zero_indices,
        active_sq=active,
        u_off=u_off,
        u_cnt=u_cnt,
        u_idx=u_idx,
        u_qm=u_qm,
        q_word_base=sp.q_word_base.contiguous(),
        k_group_ids=sp.k_group_ids.contiguous(),
        allowed_words=sp.allowed_words.contiguous(),
    )


def _get_twostream_plan(
    context: MultiviewAttentionContext,
    sparsity: MultiviewBlockSparsity,
    *,
    real_und_len: int,
    real_q_len: int,
    device: torch.device,
) -> _MultiviewTwoStreamPlan:
    cache_key = (
        "sm100_twostream",
        context.layout.cache_key(),
        real_und_len,
        real_q_len,
        sparsity.q_block_size,
        sparsity.kv_block_size,
        _REFINED_BM,
        _REFINED_BN,
        device.type,
        device.index,
    )
    cached = context.mask_cache.get(cache_key)
    if isinstance(cached, _MultiviewTwoStreamPlan):
        return cached
    plan = _build_twostream_plan(sparsity, bm=_REFINED_BM, bn=_REFINED_BN)
    context.mask_cache[cache_key] = plan
    return plan


def can_use_multiview_sm100_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    context: MultiviewAttentionContext,
) -> bool:
    """Return True when SM100 two-stream FA4 + Triton attention is eligible."""
    if context.layout.backend != "fa4":
        return False
    if not request_allows_lossless():
        return False
    if not _is_sm100_device(q.device):
        return False
    if q.dtype not in _SUPPORTED_DTYPES:
        return False
    if not (q.dtype == k.dtype == v.dtype == k_und.dtype == v_und.dtype):
        return False
    if q.ndim != 4 or q.shape[-1] != 128:
        return False
    if k.shape[2] <= 0 or q.shape[2] % k.shape[2] != 0:
        return False
    if k_und.shape[2] != k.shape[2] or v_und.shape[2] != k.shape[2]:
        return False
    return True


def can_use_multiview_sm100_fast_path(
    *,
    hidden_states: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    norm_q: Any,
    norm_k: Any,
    cos_sin_cache: torch.Tensor,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    context: MultiviewAttentionContext,
) -> bool:
    """Return True when fused QK-Norm+RoPE+Pack + SM100 two-stream is eligible."""
    if context.layout.backend != "fa4":
        return False
    if not request_allows_lossless():
        return False
    if not _is_sm100_device(hidden_states.device):
        return False
    if head_dim != 128 or cos_sin_cache.shape[-1] != head_dim:
        return False
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return False
    dtype = hidden_states.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    if k_und.dtype != dtype or v_und.dtype != dtype:
        return False
    if k_und.shape[2] != num_kv_heads or v_und.shape[2] != num_kv_heads:
        return False
    if norm_q.variance_epsilon != norm_k.variance_epsilon:
        return False
    return True


def _run_twostream_attention(
    q_padded: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    plan: _MultiviewTwoStreamPlan,
) -> torch.Tensor:
    batch_size, _, num_heads, head_dim = q_padded.shape
    num_kv_heads = k_all.shape[2]
    gqa = num_heads // num_kv_heads
    sm_scale_log2 = (1.0 / math.sqrt(head_dim)) * _LOG2E

    if plan.has_full:
        out, lse = torch.ops.sglang_cosmos3.multiview_fa4_full_only(
            q_padded,
            k_all,
            v_all,
            plan.zero_counts,
            plan.zero_indices,
            plan.full_counts,
            plan.full_indices,
            plan.q_block_size,
            plan.kv_block_size,
        )
    else:
        out = torch.zeros_like(q_padded)
        lse = torch.empty((1, 1, 1), device=q_padded.device, dtype=torch.float32)

    if plan.n_active_sq == 0:
        return out

    kernels = _load_triton_kernels()
    grid = (num_heads, plan.n_active_sq, batch_size)

    if plan.use_quad_mask:
        kernels.stream2_quadmask[grid](
            q_padded,
            k_all,
            v_all,
            out,
            lse,
            plan.active_sq,
            plan.u_off,
            plan.u_cnt,
            plan.u_idx,
            plan.u_qm,
            q_padded.stride(0),
            k_all.stride(0),
            v_all.stride(0),
            out.stride(0),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2=sm_scale_log2,
            H_Q=num_heads,
            H_KV=num_kv_heads,
            GQA=gqa,
            BM=plan.bm,
            BN=plan.bn,
            D=head_dim,
            HAS_STREAM1=plan.has_full,
            num_warps=4,
            num_stages=2,
        )
    else:
        kernels.stream2_bittable[grid](
            q_padded,
            k_all,
            v_all,
            out,
            lse,
            plan.active_sq,
            plan.u_off,
            plan.u_cnt,
            plan.u_idx,
            plan.u_qm,
            plan.q_word_base,
            plan.k_group_ids,
            plan.allowed_words,
            q_padded.stride(0),
            k_all.stride(0),
            v_all.stride(0),
            out.stride(0),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2=sm_scale_log2,
            H_Q=num_heads,
            H_KV=num_kv_heads,
            GQA=gqa,
            BM=plan.bm,
            BN=plan.bn,
            D=head_dim,
            HAS_STREAM1=plan.has_full,
            num_warps=4,
            num_stages=2,
        )

    return out


def padded_multiview_sm100_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    context: MultiviewAttentionContext,
) -> torch.Tensor:
    """Two-stream SM100 multiview attention on pre-normed/RoPEd ``[B, S, H, D]``."""
    sparsity, geometry = get_multiview_attention_plan(
        context,
        real_und_len=k_und.shape[1],
        real_q_len=q.shape[1],
        device=q.device,
    )
    assert isinstance(sparsity, MultiviewBlockSparsity)
    plan = _get_twostream_plan(
        context,
        sparsity,
        real_und_len=geometry.real_und_len,
        real_q_len=geometry.real_q_len,
        device=q.device,
    )
    batch_size, real_q_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    total_kv_len = geometry.padded_und_len + geometry.padded_q_len

    q_padded = _packing_buffer(
        context.buffer_cache,
        "q",
        q,
        (batch_size, geometry.padded_q_len, num_heads, head_dim),
    )
    k_all = _packing_buffer(
        context.buffer_cache,
        "k",
        k,
        (batch_size, total_kv_len, num_kv_heads, head_dim),
    )
    v_all = _packing_buffer(
        context.buffer_cache,
        "v",
        v,
        (batch_size, total_kv_len, num_kv_heads, head_dim),
    )
    q_padded[:, :real_q_len].copy_(q)
    if geometry.real_und_len > 0:
        k_all[:, : geometry.real_und_len].copy_(k_und)
        v_all[:, : geometry.real_und_len].copy_(v_und)
    k_all[:, geometry.padded_und_len : geometry.padded_und_len + real_q_len].copy_(k)
    v_all[:, geometry.padded_und_len : geometry.padded_und_len + real_q_len].copy_(v)

    out = _run_twostream_attention(q_padded, k_all, v_all, plan)
    return out[:, :real_q_len]


def multiview_sm100_qknorm_rope_pack_qkv(
    *,
    qkv: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    norm_q_weight: torch.Tensor,
    norm_k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    padded_q_len: int,
    padded_und_len: int,
    buffer_cache: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + NeoX RoPE + padded BSHD Q/K/V packing."""
    batch_size, real_q_len, total_heads, head_dim = qkv.shape
    if total_heads != num_heads + 2 * num_kv_heads:
        raise ValueError(
            f"Unexpected QKV head count: {total_heads} != {num_heads} + 2*{num_kv_heads}"
        )
    real_und_len = k_und.shape[1]
    total_kv_len = padded_und_len + padded_q_len

    q_padded = _packing_buffer(
        buffer_cache,
        "q",
        qkv,
        (batch_size, padded_q_len, num_heads, head_dim),
    )
    k_all = _packing_buffer(
        buffer_cache,
        "k",
        qkv,
        (batch_size, total_kv_len, num_kv_heads, head_dim),
    )
    v_all = _packing_buffer(
        buffer_cache,
        "v",
        qkv,
        (batch_size, total_kv_len, num_kv_heads, head_dim),
    )

    if qkv.stride(3) != 1:
        qkv = qkv.contiguous()
    if k_und.stride(3) != 1:
        k_und = k_und.contiguous()
    if v_und.stride(3) != 1:
        v_und = v_und.contiguous()
    if not cos_sin_cache.is_contiguous():
        cos_sin_cache = cos_sin_cache.contiguous()
    if not rope_cache_positions.is_contiguous():
        rope_cache_positions = rope_cache_positions.contiguous()
    if not norm_q_weight.is_contiguous():
        norm_q_weight = norm_q_weight.contiguous()
    if not norm_k_weight.is_contiguous():
        norm_k_weight = norm_k_weight.contiguous()

    kernels = _load_triton_kernels()
    max_s = max(real_q_len, real_und_len)
    if max_s > 0:
        kernels.qknorm_rope_pack[(batch_size * max_s,)](
            qkv,
            k_und,
            v_und,
            q_padded,
            k_all,
            v_all,
            norm_q_weight,
            norm_k_weight,
            cos_sin_cache,
            rope_cache_positions,
            qkv.stride(0),
            qkv.stride(1),
            qkv.stride(2),
            k_und.stride(0),
            k_und.stride(1),
            k_und.stride(2),
            v_und.stride(0),
            v_und.stride(1),
            v_und.stride(2),
            q_padded.stride(0),
            q_padded.stride(1),
            q_padded.stride(2),
            k_all.stride(0),
            k_all.stride(1),
            k_all.stride(2),
            v_all.stride(0),
            v_all.stride(1),
            v_all.stride(2),
            cos_sin_cache.stride(0),
            real_q_len,
            real_und_len,
            padded_und_len,
            max_s,
            eps=eps,
            H_Q=num_heads,
            H_KV=num_kv_heads,
            H_Q_PAD=kernels.next_power_of_2(num_heads),
            H_KV_PAD=kernels.next_power_of_2(num_kv_heads),
            HALF=head_dim // 2,
            num_warps=4,
            num_stages=2,
        )
    return q_padded, k_all, v_all


def multiview_sm100_fused_qknorm_rope_attention(
    *,
    qkv: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    norm_q_weight: torch.Tensor,
    norm_k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    context: MultiviewAttentionContext,
) -> torch.Tensor:
    """Single-rank fused QK-Norm+RoPE+Pack followed by SM100 two-stream attention."""
    real_q_len = qkv.shape[1]
    sparsity, geometry = get_multiview_attention_plan(
        context,
        real_und_len=k_und.shape[1],
        real_q_len=real_q_len,
        device=qkv.device,
    )
    assert isinstance(sparsity, MultiviewBlockSparsity)
    plan = _get_twostream_plan(
        context,
        sparsity,
        real_und_len=geometry.real_und_len,
        real_q_len=geometry.real_q_len,
        device=qkv.device,
    )
    q_padded, k_all, v_all = multiview_sm100_qknorm_rope_pack_qkv(
        qkv=qkv,
        k_und=k_und,
        v_und=v_und,
        norm_q_weight=norm_q_weight,
        norm_k_weight=norm_k_weight,
        eps=eps,
        cos_sin_cache=cos_sin_cache,
        rope_cache_positions=rope_cache_positions,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        padded_q_len=geometry.padded_q_len,
        padded_und_len=geometry.padded_und_len,
        buffer_cache=context.buffer_cache,
    )
    out = _run_twostream_attention(q_padded, k_all, v_all, plan)
    return out[:, :real_q_len]
