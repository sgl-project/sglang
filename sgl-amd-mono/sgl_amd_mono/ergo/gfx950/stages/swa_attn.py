# SPDX-License-Identifier: Apache-2.0
"""Fused sliding-window (window=511) BF16 attention inside `ergo_mono_layer`.

Computes the exact causal sliding-window verification attention for Ergo's 48
SWA layers (head_dim=128, GQA=8, BF16 KV cache) directly into `corebuf` in
scratch before `oproj`, eliminating the two Triton launches and kernel exit/
re-entry per SWA layer.

    Stage A (CTAs 0 .. P * 17 - 1): 16 prefix splits of 32 keys (covering up to
            512 >= 511 window keys) + 1 causal draft-draft split per (req, kvh).
            All 8 Q heads share one cooperative K/V load into LDS; each wave
            handles one Q head with 16x16x32 BF16 MFMAs (8 for QK^T, 8 for PV)
            and register-only exp2 softmax.
    Stage B (S * H_Q CTAs): merges active splits in FP32 and writes BF16
            `corebuf[S, H_Q * 128]` with device-scope coherence.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from sgl_amd_mono.ergo.gfx950 import layout as L
from sgl_amd_mono.ergo.gfx950.base import BLOCKS
from sgl_amd_mono.ergo.gfx950.ops import (
    CM_DEV,
    bf16_pair,
    gld,
    hw_exp2,
    ld,
    ld_i32,
    lds_ld,
    lds_st,
    mfma_bf16,
    st,
    traced,
    xshfl,
    zeros,
)

D = L.HEAD_DIM  # 128
GQA = 8
WINDOW = 511  # local_attention_window - 1
BLOCK_N = 32
PREFIX_SPLITS = 16  # 16 * 32 = 512 >= 511
N_SPLITS = PREFIX_SPLITS + 1  # 17 (0..15 prefix, 16 draft-draft)
KV_STRIDE = D + 8  # 136 bf16 (68 i32 words = 272 B, 16 B aligned)
KV_STRIDE_W = KV_STRIDE // 2  # 68 i32 words
SCALE_LOG2E = (D**-0.5) * 1.4426950408889634


def req_geom(s: int):
    """(n_req, l_ext_max) for verify width s (7 -> (1, 7), 9 -> (1, 9), 14 -> (2, 7))."""
    if s > 7 and s % 7 == 0:
        return s // 7, 7
    return 1, s


def n_pairs(s: int, tp: int) -> int:
    n_req, _ = req_geom(s)
    return n_req * L.kvh(tp)


def stage_a_ctas(s: int, tp: int) -> int:
    return n_pairs(s, tp) * N_SPLITS


def stage_b_ctas(s: int, tp: int) -> int:
    return s * L.qh(tp)


def swa_lds_words() -> int:
    """i32 words for K_lds + V_lds ([32, 136] bf16 each)."""
    return 2 * BLOCK_N * KV_STRIDE_W


def apart_bytes(s: int, tp: int) -> int:
    _, l_ext_max = req_geom(s)
    return n_pairs(s, tp) * N_SPLITS * GQA * l_ext_max * D * 4


def apart_ml_bytes(s: int, tp: int) -> int:
    _, l_ext_max = req_geom(s)
    return n_pairs(s, tp) * N_SPLITS * GQA * l_ext_max * 2 * 4


def corebuf_bytes(s: int, tp: int) -> int:
    return s * L.qh(tp) * D * 2


@traced
def _stage_a(c, bid, s, tp):
    n_req, l_ext_max = req_geom(s)
    h_kv = L.kvh(tp)
    h_q = L.qh(tp)
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]

    pair = bid // N_SPLITS
    sp = bid % N_SPLITS
    b = pair // h_kv
    kvh = pair % h_kv

    q_start = ld_i32(a["qo_indptr"], b * 2)
    q_end = ld_i32(a["qo_indptr"], (b + 1) * 2)
    l_ext = q_end - q_start

    raw_start = ld_i32(a["kv_indptr"], b)
    raw_end = ld_i32(a["kv_indptr"], b + 1)
    raw_len = raw_end - raw_start
    skip = fx.max(raw_len - fx.Int32(WINDOW), fx.Int32(0))
    prefix_start = raw_start + skip
    prefix_len = raw_len - skip

    is_draft = sp == PREFIX_SPLITS
    k0 = is_draft.select(fx.Int32(0), sp * BLOCK_N)
    n_valid = is_draft.select(
        l_ext, fx.max(fx.min(prefix_len - k0, fx.Int32(BLOCK_N)), fx.Int32(0))
    )

    if (l_ext > 0) & (n_valid > 0):
        k_lds = c["swa_lds"]
        v_lds = k_lds + BLOCK_N * KV_STRIDE_W

        key_idx = tid // 16  # 0..31
        col8 = (tid % 16) * 8  # 0, 8, ..., 120
        ok = key_idx < n_valid
        k_clamped = fx.min(key_idx, n_valid - 1)

        if is_draft:
            row = fx.Int64(q_start + k_clamped)
            off_b = ((row * h_kv + fx.Int64(kvh)) * D + fx.Int64(col8)) * 2
            kk = gld(a["k_in"] + off_b, fx.Int32, 4)
            vv = gld(a["v_in"] + off_b, fx.Int32, 4)
            kk = fx.Vector.from_elements(
                [ok.select(kk[d], fx.Int32(0)) for d in range_constexpr(4)], fx.Int32
            )
            vv = fx.Vector.from_elements(
                [ok.select(vv[d], fx.Int32(0)) for d in range_constexpr(4)], fx.Int32
            )
            lds_st(k_lds + key_idx * KV_STRIDE_W + col8 // 2, kk)
            lds_st(v_lds + key_idx * KV_STRIDE_W + col8 // 2, vv)
        if ~is_draft:
            w_slot = ld(
                a["kv_indices"], (prefix_start + k0 + k_clamped) * 2, fx.Int32, 2
            )
            slot = (fx.Int64(w_slot[1]) << fx.Int64(32)) | fx.Int64(
                fx.Uint32(w_slot[0])
            )
            off_b = ((slot * h_kv + fx.Int64(kvh)) * D + fx.Int64(col8)) * 2
            kk = gld(a["k_cache_in"] + off_b, fx.Int32, 4)
            vv = gld(a["v_cache_in"] + off_b, fx.Int32, 4)
            kk = fx.Vector.from_elements(
                [ok.select(kk[d], fx.Int32(0)) for d in range_constexpr(4)], fx.Int32
            )
            vv = fx.Vector.from_elements(
                [ok.select(vv[d], fx.Int32(0)) for d in range_constexpr(4)], fx.Int32
            )
            lds_st(k_lds + key_idx * KV_STRIDE_W + col8 // 2, kk)
            lds_st(v_lds + key_idx * KV_STRIDE_W + col8 // 2, vv)
        gpu.barrier()

        # Each wave w (0..7) computes Q head h = kvh * 8 + w
        h = kvh * GQA + wave
        m_id = lane % 16
        g = lane // 16
        q_row = q_start + fx.min(m_id, fx.max(l_ext - 1, fx.Int32(0)))
        q_row_base = (fx.Int64(q_row) * h_q + fx.Int64(h)) * D

        q_vecs = []
        for kc in range_constexpr(4):
            q_off_b = (q_row_base + fx.Int64(kc * 32 + g * 8)) * 2
            q_vecs.append(gld(a["q_in"] + q_off_b, fx.Int32, 4))

        acc0 = zeros(4)
        acc1 = zeros(4)
        for kc in range_constexpr(4):
            k0v = lds_ld(k_lds + m_id * KV_STRIDE_W + kc * 16 + g * 4, 4, fx.Int32)
            acc0 = mfma_bf16(
                k0v.bitcast(fx.BFloat16), q_vecs[kc].bitcast(fx.BFloat16), acc0
            )
            k1v = lds_ld(
                k_lds + (16 + m_id) * KV_STRIDE_W + kc * 16 + g * 4, 4, fx.Int32
            )
            acc1 = mfma_bf16(
                k1v.bitcast(fx.BFloat16), q_vecs[kc].bitcast(fx.BFloat16), acc1
            )

        neg_inf = fx.Float32(-1e30)
        scale = fx.Float32(SCALE_LOG2E)
        s0, vis0 = [], []
        s1, vis1 = [], []
        for r in range_constexpr(4):
            kl0 = 4 * g + r
            v0 = (kl0 < n_valid) & is_draft.select(
                kl0 <= m_id, prefix_len + m_id <= k0 + kl0 + WINDOW
            )
            vis0.append(v0)
            s0.append(v0.select(acc0[r] * scale, neg_inf))

            kl1 = 16 + 4 * g + r
            v1 = (kl1 < n_valid) & is_draft.select(
                kl1 <= m_id, prefix_len + m_id <= k0 + kl1 + WINDOW
            )
            vis1.append(v1)
            s1.append(v1.select(acc1[r] * scale, neg_inf))

        m = fx.max(fx.max(s0[0], s0[1]), fx.max(s0[2], s0[3]))
        m = fx.max(m, fx.max(fx.max(s1[0], s1[1]), fx.max(s1[2], s1[3])))
        m = fx.max(m, xshfl(m, 16))
        m = fx.max(m, xshfl(m, 32))
        has_any = m > fx.Float32(-1e29)
        m_safe = has_any.select(m, fx.Float32(0.0))

        p0 = [
            vis0[r].select(hw_exp2(s0[r] - m_safe), fx.Float32(0.0))
            for r in range_constexpr(4)
        ]
        p1 = [
            vis1[r].select(hw_exp2(s1[r] - m_safe), fx.Float32(0.0))
            for r in range_constexpr(4)
        ]
        l_sum = (p0[0] + p0[1]) + (p0[2] + p0[3]) + (p1[0] + p1[1]) + (p1[2] + p1[3])
        l_sum = l_sum + xshfl(l_sum, 16)
        l_sum = l_sum + xshfl(l_sum, 32)

        p_vec = fx.Vector.from_elements(
            [
                bf16_pair(p0[0], p0[1]).bitcast(fx.Int32),
                bf16_pair(p0[2], p0[3]).bitcast(fx.Int32),
                bf16_pair(p1[0], p1[1]).bitcast(fx.Int32),
                bf16_pair(p1[2], p1[3]).bitcast(fx.Int32),
            ],
            fx.Int32,
        )

        # Compute O = P @ V over D = 128 in 8 tiles of 16 dims
        is_hi = m_id & 1
        out_slot = ((pair * N_SPLITS + sp) * GQA + wave) * l_ext_max + m_id
        for d_tile in range_constexpr(8):
            d_col = d_tile * 16 + m_id
            d_word = d_col // 2
            v_words = []
            for kbase in (4 * g, 4 * g + 2, 16 + 4 * g, 16 + 4 * g + 2):
                wa = lds_ld(v_lds + kbase * KV_STRIDE_W + d_word, 1, fx.Int32)
                wb = lds_ld(v_lds + (kbase + 1) * KV_STRIDE_W + d_word, 1, fx.Int32)
                ha = (is_hi != 0).select((wa >> 16) & 0xFFFF, wa & 0xFFFF)
                hb = (is_hi != 0).select((wb >> 16) & 0xFFFF, wb & 0xFFFF)
                v_words.append(ha | (hb << 16))
            v_vec = fx.Vector.from_elements(v_words, fx.Int32)
            o_acc = mfma_bf16(
                v_vec.bitcast(fx.BFloat16), p_vec.bitcast(fx.BFloat16), zeros(4)
            )
            if m_id < l_ext:
                st(
                    c["apart"],
                    out_slot * D + d_tile * 16 + 4 * g,
                    o_acc,
                    cm=CM_DEV,
                )

        if (g == 0) & (m_id < l_ext):
            st(
                c["apart_ml"],
                out_slot * 2,
                fx.Vector.from_elements([m, l_sum], fx.Float32),
                cm=CM_DEV,
            )

        gpu.barrier()
        if tid == 0:
            c["put"](c["af"], pair * N_SPLITS + sp, fx.Int32(1))


@traced
def _stage_b(c, row_idx, s, tp):
    _, l_ext_max = req_geom(s)
    h_kv = L.kvh(tp)
    h_q = L.qh(tp)
    tid = c["tid"]
    a = c["args"]

    t = row_idx // h_q
    h = row_idx % h_q
    b = t // l_ext_max
    loc = t % l_ext_max
    kvh = h // GQA
    w = h % GQA
    pair = b * h_kv + kvh

    q_start = ld_i32(a["qo_indptr"], b * 2)
    l_ext = ld_i32(a["qo_indptr"], (b + 1) * 2) - q_start
    raw_start = ld_i32(a["kv_indptr"], b)
    raw_len = ld_i32(a["kv_indptr"], b + 1) - raw_start
    prefix_len = fx.min(raw_len, fx.Int32(WINDOW))
    n_pre = (prefix_len + 31) // 32

    if loc < l_ext:
        if (tid < n_pre) | (tid == PREFIX_SPLITS):
            c["poll"]([(c["af"], pair * N_SPLITS + tid, 1)])
        gpu.barrier()

        if tid < D:
            m_acc = fx.Float32(-1e30)
            l_acc = fx.Float32(0.0)
            o_acc = fx.Float32(0.0)
            for sp in range_constexpr(N_SPLITS):
                use = fx.Int32(sp) < n_pre if sp < PREFIX_SPLITS else fx.Boolean(True)
                base_idx = ((pair * N_SPLITS + sp) * GQA + w) * l_ext_max + loc
                ml = ld(c["apart_ml"], base_idx * 2, fx.Float32, 2, cm=CM_DEV)
                m_s, l_s = ml[0], ml[1]
                o_s = ld(c["apart"], base_idx * D + tid, fx.Float32, 1, cm=CM_DEV)
                has = use & (l_s > fx.Float32(0.0))
                new_m = has.select(fx.max(m_acc, m_s), m_acc)
                alpha = (l_acc > fx.Float32(0.0)).select(
                    hw_exp2(m_acc - new_m), fx.Float32(0.0)
                )
                beta = has.select(hw_exp2(m_s - new_m), fx.Float32(0.0))
                o_acc = o_acc * alpha + has.select(o_s * beta, fx.Float32(0.0))
                l_acc = l_acc * alpha + has.select(l_s * beta, fx.Float32(0.0))
                m_acc = new_m
            val = (l_acc > 0.0).select(o_acc / l_acc, fx.Float32(0.0))
            partner = xshfl(val, 1)
            if tid % 2 == 0:
                st(
                    c["corebuf"],
                    row_idx * (D // 2) + tid // 2,
                    bf16_pair(val, partner).bitcast(fx.Int32),
                    cm=CM_DEV,
                )
    else:
        if tid < D // 2:
            st(c["corebuf"], row_idx * (D // 2) + tid, fx.Int32(0), cm=CM_DEV)

    gpu.barrier()
    if tid == 0:
        c["put"](c["cf"], row_idx, fx.Int32(1))


@traced
def run_swa_attn(c):
    """Run fused SWA-512 attention across all 256 CTAs into `c['corebuf']`."""
    s, tp, bid, tid = c["S"], c["tp"], c["bid"], c["tid"]
    na = stage_a_ctas(s, tp)
    nb = stage_b_ctas(s, tp)
    if const_expr(na + nb <= BLOCKS):
        b0 = BLOCKS - nb
        if bid < na:
            _stage_a(c, bid, s, tp)
        if bid >= b0:
            _stage_b(c, bid - b0, s, tp)
    else:
        if bid < na:
            _stage_a(c, bid, s, tp)
        if bid < nb:
            _stage_b(c, bid, s, tp)

    if tid < nb:
        c["poll"]([(c["cf"], tid, 1)])
    gpu.barrier()
