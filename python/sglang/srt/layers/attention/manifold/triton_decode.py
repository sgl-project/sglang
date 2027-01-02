# SPDX-License-Identifier: Apache-2.0
"""Fused planar head-major split-K FlashDecoding & direct compressed-history prefill
kernels for ManifoldKV v4/v5.

Features:
- Asymmetric & symmetric K/V bit-widths (`2, 4, 5` bit + `manifold_4b_s4d2b`)
- 16-shape SWAR sign-XOR `S4D-2b++` unpack (64 B FP8 / 128 B FP16 L1 cache line)
- Triton 3.8.0 `TILE_T=16` `_pv_dot_side_fp16` Tensor-Core safety fix
- APC-safe `P=16, M=4` Causal Anchor-Pages (`HAS_ANCHOR_DC`)
- FP64-reanchored Dual-Band DC logit add-back (`HAS_DUAL_BAND`)
- Native `sm_89+` (Ada/Hopper/Blackwell) asymmetric FP8-MMA Tensor Core decode
- Direct compressed-history prefill (`0 B` BF16 history scratch)
- Weight-absorbed `R_v` (`absorbed_rv=True` skips `out_rot @ R_v^T` GEMM)
- SGLang `PagedTailPool` (`HAS_PAGED_TAIL`) & BlockPool (`HAS_BP_TAIL`) tail support.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from sglang.srt.layers.attention.manifold.format import (
    ANCHOR_MACRO_PERIOD,
    NUM_EXACT_SINKS,
    ManifoldPreset,
    anchor_page_layout,
    cast_r,
    cast_r_t,
    dc_subblock_size,
    dual_band_carrier_logit_addback_heads,
    get_cb_fp8,
    get_cb_fp16,
    get_s4d_swar_fp8,
    get_s4d_swar_fp16,
    is_dual_band_active,
    prepare_dual_band_q_ab,
    rotate_kv_pair,
    subblock_layout,
    subtract_fast_carrier_post_rope,
)
from sglang.srt.layers.attention.manifold.tail_ring import compute_bp_tail_layout
from sglang.srt.layers.attention.manifold.triton_store import (
    as_planar_subblocks,
    manifold_anchor_page_dequant,
    manifold_dequant_kv,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


_SM_COUNT_CACHE: dict[int, int] = {}
_FP8_MMA_CAP_CACHE: dict[int, bool] = {}


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sms
    return sms


def _supports_fp8_mma(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if os.environ.get("SGLANG_MANIFOLD_DISABLE_FP8_MMA", "").strip() in (
        "1",
        "true",
        "yes",
    ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _FP8_MMA_CAP_CACHE.get(idx)
    if cap is None:
        major, minor = torch.cuda.get_device_capability(idx)
        cap = (major, minor) >= (8, 9) and hasattr(torch, "float8_e4m3fn")
        _FP8_MMA_CAP_CACHE[idx] = cap
    return cap


def _get_decode_cb_fp16(
    bits: int, is_s4d: bool, device: torch.device
) -> torch.Tensor:
    if is_s4d:
        return get_s4d_swar_fp16(device)
    return get_cb_fp16(bits, device)


def _get_decode_cb_fp8(
    bits: int, is_s4d: bool, device: torch.device
) -> torch.Tensor:
    if is_s4d:
        return get_s4d_swar_fp8(device)
    return get_cb_fp8(bits, device)


def _choose_num_splits(
    B: int,
    Hk: int,
    max_seq_len: int,
    tile_t: int,
    is_xpu: bool,
    num_sms: int = 0,
) -> int:
    total_tiles = max(1, (max_seq_len + tile_t - 1) // tile_t)
    if is_xpu:
        target = 128 if B <= 4 else 64
        max_ns = 32
    else:
        target = max(128, num_sms * 2) if num_sms > 0 else (128 if B <= 4 else 64)
        max_ns = 32 if (num_sms >= 64 and B <= 4) else 16
    raw = max(1, min(max_ns, (target + B * Hk - 1) // max(1, B * Hk)))
    raw = min(raw, total_tiles)
    ns = 1
    while ns * 2 <= raw:
        ns *= 2
    return ns


if HAVE_TRITON:
    from sglang.srt.layers.attention.manifold.triton_store import _decode_sc_gate_i16

    @triton.jit
    def _manifold_splitk_combine_kernel(
        mid_o_ptr,
        mid_lse_ptr,
        sinks_ptr,
        out_ptr,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        stride_ob,
        stride_oq,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)
        lse = tl.load(mid_lse_ptr + pid_q * stride_lq + pid_h * stride_lh + offs_s).to(
            tl.float32
        )
        m_max = tl.max(lse, axis=0)
        if HAS_SINKS:
            s_val = tl.load(sinks_ptr + pid_h).to(tl.float32)
            m_max = tl.maximum(m_max, s_val)
        finite = m_max > -1e30
        w = tl.where(finite, tl.exp(lse - m_max), 0.0)
        denom = tl.sum(w, axis=0)
        if HAS_SINKS:
            s_val = tl.load(sinks_ptr + pid_h).to(tl.float32)
            denom = denom + tl.where(finite, tl.exp(s_val - m_max), 0.0)
        probs = tl.where(denom > 0.0, w / tl.maximum(denom, 1e-30), 0.0)
        mo_base = mid_o_ptr + pid_q * stride_moq + pid_h * stride_moh
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            ps = tl.sum(tl.where(offs_s == s, probs, 0.0), axis=0)
            o_s = tl.load(mo_base + s * stride_mos + offs_d).to(tl.float32)
            acc += ps * o_s
        tl.store(out_ptr + pid_q * stride_oq + pid_h * stride_oh + offs_d, acc)

    @triton.jit
    def _unpack_2way(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        if BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
        b = tl.load(tbase + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        sb = tl.load(
            tbase + HALF_D + (offs_p >> 2)[None, :], mask=valid[:, None], other=0
        ).to(tl.int32)
        sbit0 = (offs_p & 3) * 2
        v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
        v1 = tl.load(
            cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
        )
        return v0, v1

    @triton.jit
    def _unpack_4way_2b(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        c0,
        c1,
        c2,
        c3,
        HEAD_DIM: tl.constexpr,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
        v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_4way_s4d_2b_swar_fp16(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        s4d_swar_fp16_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (128-B L1 line) SWAR sign-XOR S4D-2b unpack -> 4 x [TILE_T, D//4] fp16."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        s_idx = (b & 15) * 2
        w01 = tl.load(s4d_swar_fp16_ptr + s_idx + 0).to(tl.uint32)
        w23 = tl.load(s4d_swar_fp16_ptr + s_idx + 1).to(tl.uint32)
        s01 = ((((b >> 4) & 1).to(tl.uint32)) << 15) | (
            (((b >> 5) & 1).to(tl.uint32)) << 31
        )
        s23 = ((((b >> 6) & 1).to(tl.uint32)) << 15) | (
            (((b >> 7) & 1).to(tl.uint32)) << 31
        )
        v01 = w01 ^ s01
        v23 = w23 ^ s23
        v0 = (v01 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v1 = ((v01 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v2 = (v23 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v3 = ((v23 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_side_fp16_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Unified full-width `[TILE_T, HEAD_DIM]` fp16 unpack for 2/4/5-bit & SWAR S4D."""
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                op,
                valid,
                c0,
                c1,
                c2,
                c3,
                HEAD_DIM,
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            return tl.interleave(v0, v1)

    @triton.jit
    def _pv_dot_side_fp16(
        pv,
        acc,
        alpha,
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        TILE_T: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Compute `acc * alpha[:, None] + pv @ V_tile` safely across all Triton versions.

        Triton 3.8.0 miscompiles `tl.dot((BM, 16), tl.interleave(...))` when `TILE_T == 16`
        and RHS carries an interleaved MMA layout. For `TILE_T < 32`, run Tensor-Core
        `tl.dot` on the pre-interleaved slices and interleave the FP32 accumulators,
        which is bit-exact on Triton 3.8/3.9+ and all `HEAD_DIM in {64, 128, 256, 512}`.
        """
        if TILE_T >= 32:
            v_tile = _unpack_side_fp16_tile(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            )
            return tl.dot(pv, v_tile, acc * alpha[:, None], out_dtype=tl.float32)
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                op,
                valid,
                c0,
                c1,
                c2,
                c3,
                HEAD_DIM,
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            return acc * alpha[:, None] + tl.interleave(a0, a1)

    @triton.jit
    def _unpack_2b_alg_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        )
        c0, c1, c2, c3 = raw & 3, (raw >> 2) & 3, (raw >> 4) & 3, (raw >> 6) & 3
        codes = tl.reshape(
            tl.join(tl.join(c0, c2), tl.join(c1, c3)), (TILE_T, HEAD_DIM)
        )
        b1 = (codes >> 1) & 1
        b0 = codes & 1
        sign = tl.where(b1 == 1, 1.0, -1.0)
        large = tl.where(b1 == b0, 1.0, 0.0)
        return (sign * (0.45278003 + 1.05763758 * large)).to(tl.float8e4nv)

    @triton.jit
    def _unpack_4b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d4,
        valid,
        cb_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        PACK4: tl.constexpr = HEAD_DIM // 2
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK4
            + offs_d4[None, :],
            mask=valid[:, None],
            other=0,
        )
        codes = tl.reshape(tl.join(raw & 15, (raw >> 4) & 15), (TILE_T, HEAD_DIM))
        return tl.load(cb_fp8_ptr + codes.to(tl.int32))

    @triton.jit
    def _unpack_s4d_2b_swar_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        s4d_swar_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (64-B L1 line) SWAR sign-XOR S4D-2b unpack -> [TILE_T, D] fp8."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        shape_u32 = tl.load(s4d_swar_fp8_ptr + (raw & 15)).to(tl.uint32)
        sgn = ((raw >> 4) & 15).to(tl.uint32)
        sign_u32 = ((sgn * 0x00204081) & 0x01010101) << 7
        fp8x4 = shape_u32 ^ sign_u32
        b0 = (fp8x4 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b1 = ((fp8x4 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b2 = ((fp8x4 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b3 = ((fp8x4 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))

    @triton.jit
    def _online_softmax_exp2_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        Q_LEN: tl.constexpr,
        SW: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if Q_LEN > 1:
            pv = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
            if SW > 0:
                pv = pv & (pos[None, :] >= (past_len + q_step[:, None] - SW + 1))
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        p = tl.where(
            m_new[:, None] > -1e30,
            tl.math.exp2((logits - m_new[:, None]) * LOG2E),
            0.0,
        )
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _sink_softmax_exp2(
        dot_s, st, past_len, q_step, m_i, l_i, Q_LEN: tl.constexpr, SW: tl.constexpr
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if Q_LEN > 1:
            sv_m = st <= (past_len + q_step)
            if SW > 0:
                sv_m = sv_m & (st >= (past_len + q_step - SW + 1))
            dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        ps = tl.where(m_new > -1e30, tl.math.exp2((dot_s - m_new) * LOG2E), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _dual_band_tile_addback(a_m, b_m, omega_f64, pos_t, pos_offset):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_t.to(tl.int64) + pos_offset).to(tl.float64)[
            None, :
        ] * omega_f64[:, None]
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.dot(a_m, u, out_dtype=tl.float32, input_precision="ieee") + tl.dot(
            b_m, v, out_dtype=tl.float32, input_precision="ieee"
        )

    @triton.jit
    def _dual_band_pos_addback(a_m, b_m, omega_f64, pos_scalar, pos_offset):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_offset + pos_scalar).to(tl.float64) * omega_f64
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.sum(a_m * u[None, :] + b_m * v[None, :], axis=1)

    @triton.jit
    def _manifold_paged_decode_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        tail_slot_ids_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        num_sink_blks,
        num_sink_slots,
        num_kv_blks,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr,
        HAS_BP_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        """Unified asymmetric/symmetric FP16-LUT/SWAR split-K paged decode kernel."""
        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = (
            tl.maximum(0, past_len - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, 0, seq_len
        t_slot = tl.zeros((), dtype=tl.int64)
        if HAS_PAGED_TAIL:
            tk_slot_base = tl.zeros((), dtype=tl.uint64).to(
                tl.pointer_type(tl.bfloat16)
            )
            tv_slot_base = tl.zeros((), dtype=tl.uint64).to(
                tl.pointer_type(tl.bfloat16)
            )
        else:
            tk_slot_base = tail_k_ptr
            tv_slot_base = tail_v_ptr
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                cur_sub = (seq_len - 1) // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        t0 = tl.load(tail_v_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                        if t0 > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = cur_sub * 64
                    else:
                        blk_last = (seq_len - 1) // BLOCK_SIZE
                        t_phys_blk = tl.load(
                            block_table_ptr + pid_b * stride_btb + blk_last
                        )
                        if HAS_SLOT_IDS:
                            t_sl_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                            t_ok_s = (t_sl_i32 >= 0) & (t_sl_i32 < TAIL_SLOTS)
                            t_slot = tl.where(t_ok_s, t_sl_i32, 0).to(tl.int64)
                        else:
                            t_ok_s = t_phys_blk >= 0
                            t_slot = (
                                tl.where(t_ok_s, t_phys_blk, 0) % TAIL_SLOTS
                            ).to(tl.int64)
                        if t_ok_s:
                            owner = tl.load(tail_owner_blk_ptr + t_slot)
                            vsub = tl.load(tail_valid_sub_ptr + t_slot)
                            if (owner == t_phys_blk) and (vsub == cur_sub):
                                if HAS_PAGED_TAIL:
                                    tk_slab = tl.load(tail_k_ptr + (t_slot >> 3))
                                    tv_slab = tl.load(tail_v_ptr + (t_slot >> 3))
                                    if (tk_slab != 0) and (tv_slab != 0):
                                        tk_slot_base = (
                                            tk_slab.to(tl.pointer_type(tl.bfloat16))
                                            + (t_slot & 7) * stride_ts
                                        )
                                        tv_slot_base = (
                                            tv_slab.to(tl.pointer_type(tl.bfloat16))
                                            + (t_slot & 7) * stride_ts
                                        )
                                        use_tail = True
                                        tail_start = cur_sub * 64
                                        tail_rem = t_rem
                                        quant_end = cur_sub * 64
                                else:
                                    tk_slot_base = tail_k_ptr + t_slot * stride_ts
                                    tv_slot_base = tail_v_ptr + t_slot * stride_ts
                                    use_tail = True
                                    tail_start = cur_sub * 64
                                    tail_rem = t_rem
                                    quant_end = cur_sub * 64

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        offs_d = tl.arange(0, HEAD_DIM)
        mv2 = m_valid[:, None]

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q_f32 = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
        q_f16 = q_f32.to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base = (
                pid_b * stride_dbb
                + q_step[:, None] * stride_dbq
                + q_heads[:, None] * stride_dbh
            )
            db_a = tl.load(
                db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0
            ).to(tl.float32)
            db_b = tl.load(
                db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0
            ).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < num_sink_blks)
                sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
                has_seq_sink = (
                    (sink_slot >= 0)
                    and (sink_slot < num_sink_slots)
                    and (start_all < 4)
                )

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        so = (
                            sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_f32 * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        alpha, ps, m_i, l_i = _sink_softmax_exp2(
                            dot_s,
                            st,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < seq_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        vt2 = valid_t[:, None]
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(
                                tail_v_ptr + pid_b * STRIDE_TBT + tb_i,
                                mask=valid_t,
                                other=0,
                            ).to(tl.int64)
                            tk_b = (
                                tail_k_ptr
                                + t_phys[:, None] * stride_ts
                                + tb_off[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_b = tk_b + HK_CONST * HEAD_DIM
                        else:
                            tk_b = (
                                tk_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_b = (
                                tv_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                        tk_16 = tl.load(
                            tk_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        dt = scale * tl.dot(
                            q_f16, tl.trans(tk_16), out_dtype=tl.float32
                        )
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pt, alpha, m_i, l_i = _online_softmax_exp2_step(
                            dt,
                            valid_t,
                            pos_t,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        tv_16 = tl.load(
                            tv_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        acc = tl.dot(
                            pt.to(tl.float16),
                            tv_16,
                            acc * alpha[:, None],
                            out_dtype=tl.float32,
                        )

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < quant_end)
            if HAS_EXACT_SINKS:  # noqa: SIM102
                if has_seq_sink:
                    valid = valid & (pos >= 4)
            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(
                tl.int64
            )
            blk_ok = (phys_blk >= 0) & (phys_blk < num_kv_blks)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = (
                kv_sub_ptr
                + phys_blk_safe * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
                phys_anc = tl.load(
                    block_table_ptr + pid_b * stride_btb + anc_blk_idx
                ).to(tl.int64)
                anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mu_raw = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            k_mu = tl.where(k_mu_raw == k_mu_raw, k_mu_raw, 0.0)
            q_dot_kmu = tl.sum(q_f32 * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            k_tile = _unpack_side_fp16_tile(
                sub_base,
                K_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_k_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            )
            dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
            tile_logits = scale * (
                dz * k_sc[None, :]
                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                tile_logits = tile_logits + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            p, alpha, m_i, l_i = _online_softmax_exp2_step(
                tile_logits,
                valid,
                pos,
                past_len,
                q_step,
                m_i,
                l_i,
                Q_LEN,
                SLIDING_WINDOW,
            )
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc = _pv_dot_side_fp16(
                pv,
                acc,
                alpha,
                sub_base,
                V_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_v_ptr,
                HEAD_DIM,
                V_BITS,
                TILE_T,
                IS_S4D=IS_S4D_V,
            )
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            if HAS_ANCHOR_DC:
                v_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu_raw = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            v_mu = tl.where(v_mu_raw == v_mu_raw, v_mu_raw, 0.0)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_d[None, :], acc * inv_l, mask=mv2)
        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )

    @triton.jit
    def _manifold_paged_decode_fp8mma_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_fp8_ptr,
        cb_v_fp8_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        tail_slot_ids_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        num_sink_blks,
        num_sink_slots,
        num_kv_blks,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr,
        HAS_BP_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        """Native sm_89+ asymmetric FP8-MMA Tensor Core paged decode with 64-B SWAR S4D-2b."""
        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = (
            tl.maximum(0, past_len - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, 0, seq_len
        t_slot = tl.zeros((), dtype=tl.int64)
        if HAS_PAGED_TAIL:
            tk_slot_base = tl.zeros((), dtype=tl.uint64).to(
                tl.pointer_type(tl.bfloat16)
            )
            tv_slot_base = tl.zeros((), dtype=tl.uint64).to(
                tl.pointer_type(tl.bfloat16)
            )
        else:
            tk_slot_base = tail_k_ptr
            tv_slot_base = tail_v_ptr
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                cur_sub = (seq_len - 1) // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        t0 = tl.load(tail_v_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                        if t0 > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = cur_sub * 64
                    else:
                        blk_last = (seq_len - 1) // BLOCK_SIZE
                        t_phys_blk = tl.load(
                            block_table_ptr + pid_b * stride_btb + blk_last
                        )
                        if HAS_SLOT_IDS:
                            t_sl_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                            t_ok_s = (t_sl_i32 >= 0) & (t_sl_i32 < TAIL_SLOTS)
                            t_slot = tl.where(t_ok_s, t_sl_i32, 0).to(tl.int64)
                        else:
                            t_ok_s = t_phys_blk >= 0
                            t_slot = (
                                tl.where(t_ok_s, t_phys_blk, 0) % TAIL_SLOTS
                            ).to(tl.int64)
                        if t_ok_s:
                            owner = tl.load(tail_owner_blk_ptr + t_slot)
                            vsub = tl.load(tail_valid_sub_ptr + t_slot)
                            if (owner == t_phys_blk) and (vsub == cur_sub):
                                if HAS_PAGED_TAIL:
                                    tk_slab = tl.load(tail_k_ptr + (t_slot >> 3))
                                    tv_slab = tl.load(tail_v_ptr + (t_slot >> 3))
                                    if (tk_slab != 0) and (tv_slab != 0):
                                        tk_slot_base = (
                                            tk_slab.to(tl.pointer_type(tl.bfloat16))
                                            + (t_slot & 7) * stride_ts
                                        )
                                        tv_slot_base = (
                                            tv_slab.to(tl.pointer_type(tl.bfloat16))
                                            + (t_slot & 7) * stride_ts
                                        )
                                        use_tail = True
                                        tail_start = cur_sub * 64
                                        tail_rem = t_rem
                                        quant_end = cur_sub * 64
                                else:
                                    tk_slot_base = tail_k_ptr + t_slot * stride_ts
                                    tv_slot_base = tail_v_ptr + t_slot * stride_ts
                                    use_tail = True
                                    tail_start = cur_sub * 64
                                    tail_rem = t_rem
                                    quant_end = cur_sub * 64

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_d2 = tl.arange(0, HEAD_DIM // 4)
        offs_d4 = tl.arange(0, HEAD_DIM // 2)
        mv2 = m_valid[:, None]

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q_f32 = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
        q_amax = tl.max(tl.abs(q_f32), axis=1)
        q_sc = tl.maximum(q_amax / 448.0, 1e-8)
        q_fp8 = (q_f32 / q_sc[:, None]).to(tl.float8e4nv)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base = (
                pid_b * stride_dbb
                + q_step[:, None] * stride_dbq
                + q_heads[:, None] * stride_dbh
            )
            db_a = tl.load(
                db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0
            ).to(tl.float32)
            db_b = tl.load(
                db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0
            ).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < num_sink_blks)
                sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
                has_seq_sink = (
                    (sink_slot >= 0)
                    and (sink_slot < num_sink_slots)
                    and (start_all < 4)
                )

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        so = (
                            sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_f32 * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        alpha, ps, m_i, l_i = _sink_softmax_exp2(
                            dot_s,
                            st,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                q_f16 = q_f32.to(tl.float16)
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < seq_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        vt2 = valid_t[:, None]
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(
                                tail_v_ptr + pid_b * STRIDE_TBT + tb_i,
                                mask=valid_t,
                                other=0,
                            ).to(tl.int64)
                            tk_b = (
                                tail_k_ptr
                                + t_phys[:, None] * stride_ts
                                + tb_off[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_b = tk_b + HK_CONST * HEAD_DIM
                        else:
                            tk_b = (
                                tk_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_b = (
                                tv_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                        tk_16 = tl.load(
                            tk_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        dt = scale * tl.dot(
                            q_f16, tl.trans(tk_16), out_dtype=tl.float32
                        )
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pt, alpha, m_i, l_i = _online_softmax_exp2_step(
                            dt,
                            valid_t,
                            pos_t,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        tv_16 = tl.load(
                            tv_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        acc = tl.dot(
                            pt.to(tl.float16),
                            tv_16,
                            acc * alpha[:, None],
                            out_dtype=tl.float32,
                        )

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < quant_end)
            if HAS_EXACT_SINKS:  # noqa: SIM102
                if has_seq_sink:
                    valid = valid & (pos >= 4)
            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(
                tl.int64
            )
            blk_ok = (phys_blk >= 0) & (phys_blk < num_kv_blks)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = (
                kv_sub_ptr
                + phys_blk_safe * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
                phys_anc = tl.load(
                    block_table_ptr + pid_b * stride_btb + anc_blk_idx
                ).to(tl.int64)
                anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mu_raw = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            k_mu = tl.where(k_mu_raw == k_mu_raw, k_mu_raw, 0.0)
            q_dot_kmu = tl.sum(q_f32 * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D_K:
                k_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    K_OFF,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif K_BITS == 2:
                k_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, K_OFF, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            else:
                k_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    K_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            dz = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * q_sc[:, None]
            tile_logits_fp8 = scale * (
                dz * k_sc[None, :]
                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                tile_logits_fp8 = tile_logits_fp8 + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            p, alpha, m_i, l_i = _online_softmax_exp2_step(
                tile_logits_fp8,
                valid,
                pos,
                past_len,
                q_step,
                m_i,
                l_i,
                Q_LEN,
                SLIDING_WINDOW,
            )
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D_V:
                v_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif V_BITS == 2:
                v_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            else:
                v_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            acc = acc * alpha[:, None]
            pw = p * v_sc[None, :]
            pw_amax = tl.max(pw, axis=1)
            pw_sc = tl.maximum(pw_amax / 448.0, 1e-8)
            pw_fp8 = (pw / pw_sc[:, None]).to(tl.float8e4nv)
            acc += tl.dot(pw_fp8, v_fp8, out_dtype=tl.float32) * pw_sc[:, None]
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            if HAS_ANCHOR_DC:
                v_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu_raw = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            v_mu = tl.where(v_mu_raw == v_mu_raw, v_mu_raw, 0.0)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_d[None, :], acc * inv_l, mask=mv2)
        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )

    @triton.jit
    def _manifold_compressed_prefill_kernel(
        q_rot_ptr,
        k_cur_rot_ptr,
        v_cur_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        tail_k_slot_ptr,
        tail_v_slot_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        sinks_ptr,
        out_rot_ptr,
        scale,
        pos_offset,
        q_len,
        cached_len,
        num_sink_blks,
        num_sink_slots,
        num_kv_blks,
        stride_qq,
        stride_qh,
        stride_kq,
        stride_kh,
        stride_vq,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbq,
        stride_dbh,
        stride_oq,
        stride_oh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_TILE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_ATTN_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        """Direct compressed-history prefill/append attention (0 B BF16 history scratch)."""
        pid_q = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_kv = pid_hq // NUM_KV_GROUPS

        offs_q = pid_q * Q_TILE + tl.arange(0, Q_TILE)
        q_valid = offs_q < q_len
        q_pos = cached_len + offs_q
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, TILE_T)

        q_f16 = tl.load(
            q_rot_ptr
            + offs_q[:, None] * stride_qq
            + pid_hq * stride_qh
            + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.float16)
        q_f32 = q_f16.to(tl.float32)
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base_p = offs_q[:, None] * stride_dbq + pid_hq * stride_dbh
            db_a = tl.load(
                db_a_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0
            ).to(tl.float32)
            db_b = tl.load(
                db_b_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0
            ).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        if HAS_ATTN_SINKS:
            m_i = tl.zeros((Q_TILE,), dtype=tl.float32) + tl.load(
                sinks_ptr + pid_hq
            ).to(tl.float32)
            l_i = tl.full((Q_TILE,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((Q_TILE,), -float("inf"), dtype=tl.float32)
            l_i = tl.zeros((Q_TILE,), dtype=tl.float32)
        acc = tl.zeros((Q_TILE, HEAD_DIM), dtype=tl.float32)
        LOG2E: tl.constexpr = 1.4426950408889634

        min_q_pos = cached_len + pid_q * Q_TILE
        start_all = (
            tl.maximum(0, min_q_pos - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )

        use_tail, tail_start, tail_rem, quant_end = False, cached_len, 0, cached_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64) and (cached_len > 0):
            cur_sub = (cached_len - 1) // 64
            t_rem = cached_len - cur_sub * 64
            if t_rem < 64:
                use_tail = True
                tail_start = cur_sub * 64
                tail_rem = t_rem
                quant_end = cur_sub * 64

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS and (cached_len > 0):
            blk0 = tl.load(block_table_ptr).to(tl.int64)
            valid_b0 = (blk0 >= 0) & (blk0 < num_sink_blks)
            sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
            has_seq_sink = (
                (sink_slot >= 0)
                and (sink_slot < num_sink_slots)
                and (start_all < 4)
            )

        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < cached_len):
                        so = (
                            sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_f32 * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        sv_m = q_valid
                        if SLIDING_WINDOW > 0:
                            sv_m = sv_m & (st >= (q_pos - SLIDING_WINDOW + 1))
                        dot_s = tl.where(sv_m, dot_s, -float("inf"))
                        m_new = tl.maximum(m_i, dot_s)
                        alpha = tl.where(
                            m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0
                        )
                        ps = tl.where(
                            m_new > -1e30, tl.math.exp2((dot_s - m_new) * LOG2E), 0.0
                        )
                        m_i = m_new
                        l_i = l_i * alpha + ps
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        for tile_idx in range(t_start_all, t_end_all):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < quant_end)
            if HAS_EXACT_SINKS:  # noqa: SIM102
                if has_seq_sink:
                    valid = valid & (pos >= 4)
            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
            blk_ok = (phys_blk >= 0) & (phys_blk < num_kv_blks)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = (
                kv_sub_ptr
                + phys_blk_safe * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
                phys_anc = tl.load(block_table_ptr + anc_blk_idx).to(tl.int64)
                anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mu_raw = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            k_mu = tl.where(k_mu_raw == k_mu_raw, k_mu_raw, 0.0)
            q_dot_kmu = tl.sum(q_f32 * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            k_tile = _unpack_side_fp16_tile(
                sub_base,
                K_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_k_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            )
            dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
            raw_logits = scale * (
                dz * k_sc[None, :]
                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                raw_logits = raw_logits + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            pv_m = valid[None, :] & q_valid[:, None]
            if SLIDING_WINDOW > 0:
                pv_m = pv_m & (pos[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1))
            logits = tl.where(pv_m, raw_logits, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
            p = tl.where(
                m_new[:, None] > -1e30,
                tl.math.exp2((logits - m_new[:, None]) * LOG2E),
                0.0,
            )
            m_i = m_new
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc = _pv_dot_side_fp16(
                pv,
                acc,
                alpha,
                sub_base,
                V_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_v_ptr,
                HEAD_DIM,
                V_BITS,
                TILE_T,
                IS_S4D=IS_S4D_V,
            )
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            if HAS_ANCHOR_DC:
                v_mu_raw = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu_raw = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            v_mu = tl.where(v_mu_raw == v_mu_raw, v_mu_raw, 0.0)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if use_tail:
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < cached_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        vt2 = valid_t[:, None]
                        tk_16 = tl.load(
                            tail_k_slot_ptr
                            + t_idx[:, None] * stride_tt
                            + pid_kv * stride_th
                            + offs_d[None, :],
                            mask=vt2,
                            other=0.0,
                        ).to(tl.float16)
                        dt = scale * tl.dot(
                            q_f16, tl.trans(tk_16), out_dtype=tl.float32
                        )
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pv_m = valid_t[None, :] & q_valid[:, None]
                        if SLIDING_WINDOW > 0:
                            pv_m = pv_m & (
                                pos_t[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1)
                            )
                        logits = tl.where(pv_m, dt, -float("inf"))
                        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
                        alpha = tl.where(
                            m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0
                        )
                        pt = tl.where(
                            m_new[:, None] > -1e30,
                            tl.math.exp2((logits - m_new[:, None]) * LOG2E),
                            0.0,
                        )
                        m_i = m_new
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        tv_16 = tl.load(
                            tail_v_slot_ptr
                            + t_idx[:, None] * stride_tt
                            + pid_kv * stride_th
                            + offs_d[None, :],
                            mask=vt2,
                            other=0.0,
                        ).to(tl.float16)
                        acc = tl.dot(
                            pt.to(tl.float16),
                            tv_16,
                            acc * alpha[:, None],
                            out_dtype=tl.float32,
                        )

        cur_end = tl.minimum(q_len, (pid_q + 1) * Q_TILE)
        cur_start = (
            tl.maximum(0, min_q_pos - SLIDING_WINDOW + 1 - cached_len)
            if SLIDING_WINDOW > 0
            else 0
        )
        cur_t0 = (cur_start // TILE_T) * TILE_T
        for k_base in range(cur_t0, cur_end, TILE_T):
            k_loc = k_base + offs_t
            k_valid = k_loc < cur_end
            k_abs = cached_len + k_loc
            kc = tl.load(
                k_cur_rot_ptr
                + k_loc[:, None] * stride_kq
                + pid_kv * stride_kh
                + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float16)
            dc = scale * tl.dot(q_f16, tl.trans(kc), out_dtype=tl.float32)
            if HAS_DUAL_BAND:
                dc = dc + _dual_band_tile_addback(
                    db_a, db_b, db_w64, k_abs, pos_offset
                )
            pv_m = (
                k_valid[None, :] & q_valid[:, None] & (k_loc[None, :] <= offs_q[:, None])
            )
            if SLIDING_WINDOW > 0:
                pv_m = pv_m & (k_abs[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1))
            logits = tl.where(pv_m, dc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
            pc = tl.where(
                m_new[:, None] > -1e30,
                tl.math.exp2((logits - m_new[:, None]) * LOG2E),
                0.0,
            )
            m_i = m_new
            l_i = l_i * alpha + tl.sum(pc, axis=1)
            vc = tl.load(
                v_cur_rot_ptr
                + k_loc[:, None] * stride_vq
                + pid_kv * stride_vh
                + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float16)
            acc = tl.dot(
                pc.to(tl.float16), vc, acc * alpha[:, None], out_dtype=tl.float32
            )

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        tl.store(
            out_rot_ptr
            + offs_q[:, None] * stride_oq
            + pid_hq * stride_oh
            + offs_d[None, :],
            (acc * inv_l).to(out_rot_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )


def _launch_splitk(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sw: int,
    sinks: torch.Tensor | None,
    num_splits: int | None,
    max_seq_len: int | None,
    out_dtype: torch.dtype,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    exact_tail_k: torch.Tensor | None = None,
    exact_tail_v: torch.Tensor | None = None,
    tail_owner_blk: torch.Tensor | None = None,
    tail_valid_sub: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_q_ab: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    num_blocks, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    is_xpu = getattr(q_rot, "is_xpu", False)

    has_anchor_dc = anchor_dc_slab is not None
    sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = (
        anchor_page_layout(D, preset, page_size=sub_blk)
        if has_anchor_dc
        else subblock_layout(D, preset, sub_blk=sub_blk)
    )
    kmu_off = 0 if has_anchor_dc else layout["k_mu"][0]
    vmu_off = 0 if has_anchor_dc else layout["v_mu"][0]

    bt = (
        block_table
        if block_table.dtype == torch.int32 and block_table.is_contiguous()
        else block_table.to(torch.int32).contiguous()
    )
    sl = (
        seq_lens
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        else seq_lens.to(torch.int32).contiguous()
    )

    m_act = q_len * num_kv_groups
    force_fp8 = os.environ.get("SGLANG_MANIFOLD_FP8_MMA", "").strip() in (
        "1",
        "true",
        "yes",
    )
    can_fp8_hw = (
        _supports_fp8_mma(q_rot.device)
        and preset.k_bits in (2, 4)
        and preset.v_bits in (2, 4)
    )
    want_fp8_mma = can_fp8_hw and (force_fp8 or m_act >= 32)
    tile_t = (
        min(sub_blk, 32 if want_fp8_mma else 16)
        if D >= 512
        else (min(sub_blk, 32) if D >= 256 or is_xpu else min(sub_blk, 64))
    )
    if num_splits is not None:
        ns = num_splits
    elif max_seq_len is not None:
        ns = _choose_num_splits(
            B, Hk, max_seq_len, tile_t, is_xpu=is_xpu, num_sms=_get_num_sms(q_rot.device)
        )
    else:
        ns = 32 if is_xpu else 16

    block_m = 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    write_lse = (ns > 1) or (sinks is not None)
    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = (
        torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)
        if write_lse
        else mid_o
    )

    use_fp8_mma = want_fp8_mma and tile_t >= 32
    if use_fp8_mma:
        cb_k = _get_decode_cb_fp8(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp8(preset.v_bits, preset.is_s4d_v, q_rot.device)
        kernel = _manifold_paged_decode_fp8mma_kernel
    else:
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, q_rot.device)
        kernel = _manifold_paged_decode_splitk_kernel

    has_exact_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    sk_ptr = exact_sink_k if (has_exact_sinks and exact_sink_k is not None) else q_rot
    sv_ptr = exact_sink_v if (has_exact_sinks and exact_sink_v is not None) else q_rot
    b2s_ptr = blk_to_sink if (has_exact_sinks and blk_to_sink is not None) else sl

    has_bp_tail = (tail_blk_table is not None) and (sub_blk == 64)
    if has_bp_tail:
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_bp_tail = k_tail > 0 and toks_per_blk > 0
    else:
        k_tail, toks_per_blk = 0, 1

    has_paged_tail = (
        (not has_bp_tail)
        and exact_tail_k is not None
        and exact_tail_v is not None
        and exact_tail_k.ndim == 1
        and exact_tail_k.dtype == torch.uint64
    )
    has_exact_tail = has_bp_tail or (
        exact_tail_k is not None
        and exact_tail_v is not None
        and tail_owner_blk is not None
        and tail_valid_sub is not None
        and sub_blk == 64
        and (
            tail_owner_blk.shape[0] > 0 if has_paged_tail else exact_tail_k.shape[0] > 0
        )
    )
    if has_bp_tail and tail_blk_table is not None:
        tk_ptr = kv_cache.view(torch.bfloat16)
        tv_ptr = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        tob_ptr, tvs_ptr = sl, sl
        has_slot_ids, ts_ptr, tail_slots = False, sl, 1
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_ptr.stride(0)
        max_tbt_idx = max(0, k_tail - 1)
    elif (
        has_exact_tail
        and exact_tail_k is not None
        and exact_tail_v is not None
        and tail_owner_blk is not None
        and tail_valid_sub is not None
    ):
        tk_ptr, tv_ptr = exact_tail_k, exact_tail_v
        tob_ptr, tvs_ptr = tail_owner_blk, tail_valid_sub
        has_slot_ids = tail_slot_ids is not None
        ts_ptr = (
            tail_slot_ids
            if tail_slot_ids is not None
            and tail_slot_ids.dtype == torch.int32
            and tail_slot_ids.is_contiguous()
            else (
                tail_slot_ids.to(torch.int32).contiguous()
                if tail_slot_ids is not None
                else sl
            )
        )
        tail_slots = (
            tail_owner_blk.shape[0] if has_paged_tail else exact_tail_k.shape[0]
        )
        t_stride_s = (64 * Hk * D) if has_paged_tail else tk_ptr.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tk_ptr.stride(1)
        t_stride_h = D if has_paged_tail else tk_ptr.stride(2)
        stride_tbt, max_tbt_idx = 8, 7
    else:
        tk_ptr, tv_ptr = q_rot, q_rot
        tob_ptr, tvs_ptr = sl, sl
        has_slot_ids, ts_ptr, tail_slots = False, sl, 1
        t_stride_s = t_stride_t = t_stride_h = 0
        stride_tbt, max_tbt_idx = 8, 7

    adc_ptr = (
        anchor_dc_slab.contiguous()
        if (has_anchor_dc and anchor_dc_slab is not None)
        else q_rot
    )
    has_dual_band = dual_band_q_ab is not None
    if has_dual_band and dual_band_q_ab is not None:
        db_a_p, db_b_p, db_w_p = dual_band_q_ab
        stride_dbb, stride_dbq, stride_dbh = (
            db_a_p.stride(0),
            db_a_p.stride(1),
            db_a_p.stride(2),
        )
    else:
        db_a_p = db_b_p = db_w_p = q_rot
        stride_dbb = stride_dbq = stride_dbh = 0

    kernel[(B * num_m_tiles, Hk, ns)](
        q_rot,
        kv_sub4d,
        bt,
        sl,
        cb_k,
        cb_v,
        sk_ptr,
        sv_ptr,
        b2s_ptr,
        tk_ptr,
        tv_ptr,
        tob_ptr,
        tvs_ptr,
        ts_ptr,
        adc_ptr,
        db_a_p,
        db_b_p,
        db_w_p,
        mid_o,
        mid_lse,
        scale,
        int(pos_offset),
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        t_stride_s,
        t_stride_t,
        t_stride_h,
        adc_ptr.stride(0) if has_anchor_dc else 0,
        adc_ptr.stride(1) if has_anchor_dc else 0,
        adc_ptr.stride(2) if has_anchor_dc else 0,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0) if write_lse else 0,
        mid_lse.stride(1) if write_lse else 0,
        mid_lse.stride(2) if write_lse else 0,
        blk_to_sink.shape[0] if (has_exact_sinks and blk_to_sink is not None) else 0,
        exact_sink_k.shape[0] if (has_exact_sinks and exact_sink_k is not None) else 0,
        num_blocks,
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=kmu_off,
        VMU_OFF=vmu_off,
        NUM_KV_GROUPS=num_kv_groups,
        Q_LEN=q_len,
        NUM_M_TILES=num_m_tiles,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_EXACT_TAIL=has_exact_tail,
        TAIL_SLOTS=tail_slots,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
        MAX_TBT_IDX=max_tbt_idx,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        WRITE_LSE=write_lse,
        HAS_ANCHOR_DC=has_anchor_dc,
        ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
        HAS_DUAL_BAND=has_dual_band,
        num_warps=4,
    )

    if ns == 1 and sinks is None:
        out_rot = mid_o.squeeze(3)
    elif (ns & (ns - 1)) == 0 and ns <= 64:
        out_rot = torch.empty(
            (B, q_len, Hq, D), device=q_rot.device, dtype=torch.float32
        )
        mo_flat = mid_o.view(B * q_len, Hq, ns, D)
        ml_flat = mid_lse.view(B * q_len, Hq, ns)
        or_flat = out_rot.view(B * q_len, Hq, D)
        has_s = sinks is not None
        s_ptr = (
            sinks.to(device=q_rot.device, dtype=torch.float32).contiguous()
            if sinks is not None
            else ml_flat
        )
        _manifold_splitk_combine_kernel[(B * q_len, Hq)](
            mo_flat,
            ml_flat,
            s_ptr,
            or_flat,
            0,
            mo_flat.stride(0),
            mo_flat.stride(1),
            mo_flat.stride(2),
            0,
            ml_flat.stride(0),
            ml_flat.stride(1),
            0,
            or_flat.stride(0),
            or_flat.stride(1),
            NUM_SPLITS=ns,
            HEAD_DIM=D,
            HAS_SINKS=has_s,
            num_warps=4,
        )
    else:
        if sinks is not None:
            sink_lse = (
                sinks.to(device=q_rot.device, dtype=torch.float32)
                .view(1, 1, Hq, 1)
                .expand(B, q_len, Hq, 1)
            )
            probs = torch.softmax(torch.cat([mid_lse, sink_lse], dim=-1), dim=-1)[
                ..., :ns
            ]
        else:
            probs = torch.softmax(mid_lse, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out_rot = torch.sum(mid_o * probs.unsqueeze(-1), dim=3)
    if absorbed_rv:
        return out_rot.to(out_dtype)
    R_vT = cast_r_t(R_v, q_rot.device, torch.float32)
    return torch.matmul(out_rot, R_vT).to(out_dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    seq_len_tensor: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Single-pass split-K verify attention for `1 <= q_len <= 16`."""
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    R_v = cast_r(R_mat, query.device, torch.float32)
    R_q = cast_r(R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32)
    q_rot = torch.matmul(query.float(), R_q).unsqueeze(0).contiguous()
    bt = block_table_row.unsqueeze(0)
    sl = (
        seq_len_tensor
        if seq_len_tensor is not None
        else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
    )
    db_q_ab = (
        prepare_dual_band_q_ab(query.unsqueeze(0), dual_band_carrier, scale)
        if is_dual_band_active(dual_band_carrier)
        else None
    )
    out = _launch_splitk(
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table=bt,
        seq_lens=sl,
        R_v=R_v,
        preset=preset,
        scale=scale,
        sw=sw,
        sinks=sinks,
        num_splits=None,
        max_seq_len=kv_len,
        out_dtype=query.dtype,
        exact_sink_k=exact_sink_k,
        exact_sink_v=exact_sink_v,
        blk_to_sink=blk_to_sink,
        anchor_dc_slab=anchor_dc_slab,
        anchor_macro_period=anchor_macro_period,
        dual_band_q_ab=db_q_ab,
        pos_offset=pos_offset,
        absorbed_rv=absorbed_rv,
    )
    return out.squeeze(0)


def manifold_paged_decode_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    exact_tail_k: torch.Tensor | None = None,
    exact_tail_v: torch.Tensor | None = None,
    tail_owner_blk: torch.Tensor | None = None,
    tail_valid_sub: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Fused planar head-major split-K FlashDecoding for ManifoldKV v4/v5."""
    B, Hq, D = query.shape
    Hk = kv_cache.shape[2]
    num_kv_groups = Hq // Hk
    block_size = kv_cache.shape[1]
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
    )

    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and (D & (D - 1)) == 0
        and (block_size % 16 == 0)
        and D >= 64
    ):
        R_v = cast_r(R_mat, query.device, torch.float32)
        R_q = cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32
        )
        q_rot = torch.matmul(query.float(), R_q).unsqueeze(1).contiguous()
        db_q_ab = (
            prepare_dual_band_q_ab(query.unsqueeze(1), dual_band_carrier, scale)
            if db_active
            else None
        )
        res = _launch_splitk(
            q_rot=q_rot,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            R_v=R_v,
            preset=preset,
            scale=scale,
            sw=sw,
            sinks=sinks,
            num_splits=num_splits,
            max_seq_len=max_seq_len,
            out_dtype=query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            exact_tail_k=exact_tail_k,
            exact_tail_v=exact_tail_v,
            tail_owner_blk=tail_owner_blk,
            tail_valid_sub=tail_valid_sub,
            tail_slot_ids=tail_slot_ids,
            tail_blk_table=tail_blk_table,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=anchor_macro_period,
            dual_band_q_ab=db_q_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
        ).squeeze(1)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Exact PyTorch CPU / reference fallback
    R_v = cast_r(R_mat, query.device, torch.float32)
    R_q = cast_r(R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32)
    use_exact_sinks_cpu = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    if anchor_dc_slab is not None:
        ks = []
        vs = []
        for b in range(B):
            L = int(seq_lens[b].item())
            kb, vb = manifold_anchor_page_dequant(
                kv_cache,
                block_table[b],
                L,
                D,
                R_v,
                preset,
                anchor_dc_slab,
                out_dtype=torch.float32,
                sink_k=exact_sink_k if use_exact_sinks_cpu else None,
                sink_v=exact_sink_v if use_exact_sinks_cpu else None,
                blk_to_sink=blk_to_sink if use_exact_sinks_cpu else None,
                rotated_space=True,
                macro_period=anchor_macro_period,
            )
            ks.append(kb)
            vs.append(vb)
    else:
        ks, vs = manifold_dequant_kv(
            kv_cache,
            block_table,
            seq_lens,
            D,
            R_v,
            preset,
            out_dtype=torch.float32,
            sink_k=exact_sink_k if use_exact_sinks_cpu else None,
            sink_v=exact_sink_v if use_exact_sinks_cpu else None,
            blk_to_sink=blk_to_sink if use_exact_sinks_cpu else None,
            rotated_space=True,
        )
    has_tail_cpu = (
        exact_tail_k is not None
        and exact_tail_v is not None
        and exact_tail_k.ndim == 4
        and exact_tail_v.ndim == 4
        and tail_owner_blk is not None
        and tail_valid_sub is not None
        and dc_subblock_size(block_size) == 64
    )
    res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
    for b in range(B):
        kb, vb = ks[b], vs[b]
        L = kb.shape[0]
        if L == 0:
            continue
        if (
            has_tail_cpu
            and exact_tail_k is not None
            and exact_tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
            and (L & 63) != 0
        ):
            cur_sub = (L - 1) // 64
            t_phys_blk = int(block_table[b, (L - 1) // block_size].item())
            t_sl = (
                int(tail_slot_ids[b].item())
                if tail_slot_ids is not None
                else (t_phys_blk % exact_tail_k.shape[0])
            )
            if (
                0 <= t_sl < exact_tail_k.shape[0]
                and int(tail_owner_blk[t_sl].item()) == t_phys_blk
                and int(tail_valid_sub[t_sl].item()) == cur_sub
            ):
                t_start = cur_sub * 64
                t_rem = L - t_start
                kb = kb.clone()
                vb = vb.clone()
                has_b0_sink = False
                if cur_sub == 0 and use_exact_sinks_cpu and blk_to_sink is not None:
                    b0 = int(block_table[b, 0].item())
                    if 0 <= b0 < blk_to_sink.shape[0]:
                        has_b0_sink = int(blk_to_sink[b0].item()) >= 0
                c0 = 4 if has_b0_sink else 0
                if t_rem > c0:
                    kb[t_start + c0 : L] = exact_tail_k[t_sl, c0:t_rem].float()
                    vb[t_start + c0 : L] = exact_tail_v[t_sl, c0:t_rem].float()
        pos_start = int(pos_offset)
        if sw > 0 and sw < L:
            pos_start += L - sw
            kb = kb[-sw:]
            vb = vb[-sw:]
        kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        qb = torch.matmul(query[b].float(), R_q).unsqueeze(1)
        logits = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * scale
        if db_active and dual_band_carrier is not None:
            logits = (
                logits
                + dual_band_carrier_logit_addback_heads(
                    query[b], dual_band_carrier, pos_start, kb.shape[0]
                )
                * scale
            )
        if sinks is not None:
            sink_col = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
            probs = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[:, :-1]
        else:
            probs = F.softmax(logits, dim=-1)
        ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
        if absorbed_rv:
            res[b] = ob_rot.to(query.dtype)
        else:
            res[b] = torch.matmul(ob_rot, cast_r_t(R_v, query.device, torch.float32)).to(
                query.dtype
            )
    if out is not None:
        out.copy_(res)
        return out
    return res


def manifold_paged_compressed_prefill_attention(
    query: torch.Tensor,
    key_cur: torch.Tensor,
    value_cur: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    *,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    R_k_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_k_slot: torch.Tensor | None = None,
    tail_v_slot: torch.Tensor | None = None,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    prefill_rot: tuple[torch.Tensor, torch.Tensor] | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Direct compressed-history prefill/append attention (0 B BF16 history scratch)."""
    q_len, Hq, D = query.shape
    if q_len <= 0 or kv_len <= 0:
        return torch.zeros_like(query)
    cached_len = max(0, kv_len - q_len)
    _, block_size, Hk, _ = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    R_q = cast_r(R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32)
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat

    if prefill_rot is not None:
        k_cur_rot = (
            prefill_rot[0].to(device=query.device, dtype=torch.float16).contiguous()
        )
        v_cur_rot = (
            prefill_rot[1].to(device=query.device, dtype=torch.float16).contiguous()
        )
    else:
        key_cur_eff = key_cur
        if db_active and dual_band_carrier is not None:
            cur_pos = torch.arange(
                cached_len + int(pos_offset),
                cached_len + int(pos_offset) + q_len,
                device=key_cur.device,
                dtype=torch.int64,
            )
            key_cur_eff = subtract_fast_carrier_post_rope(
                key_cur, cur_pos, dual_band_carrier  # type: ignore[arg-type]
            ).to(key_cur.dtype)
        k_r, v_r = rotate_kv_pair(
            key_cur_eff, value_cur, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
        )
        k_cur_rot = k_r.to(torch.float16).contiguous()
        v_cur_rot = v_r.to(torch.float16).contiguous()

    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and block_size % 16 == 0
    ):
        has_anchor_dc = anchor_dc_slab is not None
        sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
        kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
        layout = (
            anchor_page_layout(D, preset, page_size=sub_blk)
            if has_anchor_dc
            else subblock_layout(D, preset, sub_blk=sub_blk)
        )
        kmu_off = 0 if has_anchor_dc else layout["k_mu"][0]
        vmu_off = 0 if has_anchor_dc else layout["v_mu"][0]
        bt = (
            block_table_row
            if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
            else block_table_row.to(torch.int32).contiguous()
        )
        q_rot = torch.matmul(query.float(), R_q).to(torch.float16).contiguous()
        out_rot = torch.empty((q_len, Hq, D), device=query.device, dtype=torch.float32)
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, query.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, query.device)
        has_exact_sinks = (
            exact_sink_k is not None
            and exact_sink_v is not None
            and blk_to_sink is not None
            and sinks is None
        )
        sk_p = exact_sink_k if (has_exact_sinks and exact_sink_k is not None) else q_rot
        sv_p = exact_sink_v if (has_exact_sinks and exact_sink_v is not None) else q_rot
        b2s_p = blk_to_sink if (has_exact_sinks and blk_to_sink is not None) else bt
        has_tail = (
            tail_k_slot is not None and tail_v_slot is not None and sub_blk == 64
        )
        tk_p = tail_k_slot if (has_tail and tail_k_slot is not None) else q_rot
        tv_p = tail_v_slot if (has_tail and tail_v_slot is not None) else q_rot
        adc_p = (
            anchor_dc_slab.contiguous()
            if (has_anchor_dc and anchor_dc_slab is not None)
            else q_rot
        )
        db_ab_p = (
            prepare_dual_band_q_ab(query, dual_band_carrier, scale)
            if db_active
            else None
        )
        has_dual_band_p = db_ab_p is not None
        if has_dual_band_p and db_ab_p is not None:
            db_a_p, db_b_p, db_w_p = db_ab_p
            stride_dbq, stride_dbh = db_a_p.stride(0), db_a_p.stride(1)
        else:
            db_a_p = db_b_p = db_w_p = q_rot
            stride_dbq = stride_dbh = 0
        s_ptr = (
            sinks.to(device=query.device, dtype=torch.float32).contiguous()
            if sinks is not None
            else out_rot
        )
        q_tile = 16
        tile_t = min(sub_blk, 16 if D >= 256 else 32)
        grid = ((q_len + q_tile - 1) // q_tile, Hq)
        _manifold_compressed_prefill_kernel[grid](
            q_rot,
            k_cur_rot,
            v_cur_rot,
            kv_sub4d,
            bt,
            cb_k,
            cb_v,
            sk_p,
            sv_p,
            b2s_p,
            tk_p,
            tv_p,
            adc_p,
            db_a_p,
            db_b_p,
            db_w_p,
            s_ptr,
            out_rot,
            scale,
            int(pos_offset),
            q_len,
            cached_len,
            blk_to_sink.shape[0]
            if (has_exact_sinks and blk_to_sink is not None)
            else 0,
            exact_sink_k.shape[0]
            if (has_exact_sinks and exact_sink_k is not None)
            else 0,
            kv_cache.shape[0],
            q_rot.stride(0),
            q_rot.stride(1),
            k_cur_rot.stride(0),
            k_cur_rot.stride(1),
            v_cur_rot.stride(0),
            v_cur_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            sk_p.stride(0) if has_exact_sinks else 0,
            sk_p.stride(1) if has_exact_sinks else 0,
            sk_p.stride(2) if has_exact_sinks else 0,
            tk_p.stride(0) if has_tail else 0,
            tk_p.stride(1) if has_tail else 0,
            adc_p.stride(0) if has_anchor_dc else 0,
            adc_p.stride(1) if has_anchor_dc else 0,
            adc_p.stride(2) if has_anchor_dc else 0,
            stride_dbq,
            stride_dbh,
            out_rot.stride(0),
            out_rot.stride(1),
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            KMU_OFF=kmu_off,
            VMU_OFF=vmu_off,
            NUM_KV_GROUPS=num_kv_groups,
            Q_TILE=q_tile,
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            SLIDING_WINDOW=sw,
            TILE_T=tile_t,
            HAS_EXACT_SINKS=has_exact_sinks,
            HAS_ATTN_SINKS=sinks is not None,
            HAS_EXACT_TAIL=has_tail,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            HAS_ANCHOR_DC=has_anchor_dc,
            ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
            HAS_DUAL_BAND=has_dual_band_p,
            num_warps=4,
        )
        if absorbed_rv:
            return out_rot.to(query.dtype)
        return torch.matmul(
            out_rot, cast_r_t(R_mat, query.device, torch.float32)
        ).to(query.dtype)

    # Exact PyTorch bounded-slab online-softmax fallback
    use_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    q_rot_f = torch.matmul(query.float(), R_q)
    if cached_len > 0:
        if anchor_dc_slab is not None:
            kp, vp = manifold_anchor_page_dequant(
                kv_cache,
                block_table_row,
                cached_len,
                D,
                R_mat,
                preset,
                anchor_dc_slab,
                out_dtype=torch.float32,
                sink_k=exact_sink_k if use_sinks else None,
                sink_v=exact_sink_v if use_sinks else None,
                blk_to_sink=blk_to_sink if use_sinks else None,
                rotated_space=True,
                macro_period=anchor_macro_period,
            )
        else:
            ks_p, vs_p = manifold_dequant_kv(
                kv_cache,
                block_table_row.unsqueeze(0),
                torch.tensor([cached_len], device=query.device, dtype=torch.int32),
                D,
                R_mat,
                preset,
                out_dtype=torch.float32,
                sink_k=exact_sink_k if use_sinks else None,
                sink_v=exact_sink_v if use_sinks else None,
                blk_to_sink=blk_to_sink if use_sinks else None,
                rotated_space=True,
            )
            kp, vp = ks_p[0], vs_p[0]
        if tail_k_slot is not None and tail_v_slot is not None and (cached_len & 63) != 0:
            c_sub = (cached_len - 1) // 64
            c_rem = cached_len & 63
            t_start = c_sub * 64
            has_b0_sink = False
            if c_sub == 0 and use_sinks and blk_to_sink is not None:
                b0 = int(block_table_row[0].item())
                if 0 <= b0 < blk_to_sink.numel():
                    has_b0_sink = int(blk_to_sink[b0].item()) >= 0
            c0 = 4 if has_b0_sink else 0
            if c_rem > c0:
                kp = kp.clone()
                vp = vp.clone()
                kp[t_start + c0 : cached_len] = tail_k_slot[c0:c_rem].float()
                vp[t_start + c0 : cached_len] = tail_v_slot[c0:c_rem].float()
        k_all = torch.cat([kp, k_cur_rot.float()], dim=0)
        v_all = torch.cat([vp, v_cur_rot.float()], dim=0)
    else:
        k_all = k_cur_rot.float()
        v_all = v_cur_rot.float()

    q_pos = torch.arange(cached_len, kv_len, device=query.device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
    mask = k_pos <= q_pos
    if sw > 0:
        mask = mask & (k_pos >= q_pos - sw + 1)
    qf = q_rot_f.transpose(0, 1)
    kf = k_all.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
    vf = v_all.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
    scores = torch.bmm(qf, kf.transpose(1, 2)) * scale
    if db_active and dual_band_carrier is not None:
        dz = dual_band_carrier_logit_addback_heads(
            query, dual_band_carrier, int(pos_offset), kv_len
        ).transpose(0, 1)
        scores = scores + dz * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        sc = (
            sinks.to(device=query.device, dtype=torch.float32)
            .view(Hq, 1, 1)
            .expand(Hq, q_len, 1)
        )
        probs = F.softmax(torch.cat([scores, sc], dim=-1), dim=-1)[..., :kv_len]
    else:
        probs = F.softmax(scores, dim=-1)
    out_rot = torch.bmm(probs, vf).transpose(0, 1)
    if absorbed_rv:
        return out_rot.to(query.dtype)
    return torch.matmul(out_rot, cast_r_t(R_mat, query.device, torch.float32)).to(
        query.dtype
    )
