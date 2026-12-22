# SPDX-License-Identifier: Apache-2.0
"""Fused global (full-context) FP8-KV verification attention inside `ergo_mono_layer`.

Muse K-attn style wave-parallel architecture for Ergo's 16 global layers
(head_dim=128, GQA=8, FP8 E4M3 KV cache, BF16 Q/K_ext/V_ext):

  - Stage A (CTAs 0 .. na - 1): `N_PRE = BLOCKS // n_pairs - 1` prefix splits
    (255 for TP8 s=7, 127 for TP8 s=14 or TP4 s=7, 63 for TP4 s=14) + 1 causal
    draft-draft split per `(req, kvh)`, so `na <= BLOCKS` for every supported
    `(tp, s)` pair (`l_ext_max <= 8`).
    Inside each prefix CTA, all 8 waves split the prefix keys independently
    (256 keys per chunk = 8 waves x 32 keys, zero `gpu.barrier()` in the loop).
    Each lane loads 32 contiguous FP8 bytes of K and V in two 16-byte `dwordx4`
    loads (128-byte coalesced cache lines per token), converts K directly in
    registers via hardware `cvt_scalef32_pk_bf16_fp8` (no K LDS), stages FP8 V
    into a wave-private 4 KB LDS slice, and runs 4 Q-tiles (all 8 Q heads x
    `l_ext <= 8`) against the single HBM read. At loop exit, 8 waves merge in
    LDS and write one normalized BF16 partial `(m, l, O)` per split.
  - Stage B (S * H_Q CTAs): all 8 waves reduce the N_SPLITS partials in parallel
    with batched 8-split loads, merge across 8 waves in LDS, and write BF16
    `corebuf[S, H_Q * 128]` at device scope.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from sgl_amd_mono.common.ops import fp8_to_bf16x8
from sgl_amd_mono.ergo.gfx950 import layout as L
from sgl_amd_mono.ergo.gfx950.base import BLOCKS, WAVES
from sgl_amd_mono.ergo.gfx950.ops import (
    CM_DEV,
    bf2_f32,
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
WAVE_KEYS = 32  # 32 keys per wave per iteration (two 16-key halves)
CHUNK_KEYS = WAVES * WAVE_KEYS  # 256 keys per CTA iteration
# Wave-private FP8 V LDS: [32 keys, 33 i32 words] (32 words = 128 FP8 bytes + 1 pad)
V_STRIDE_W = 33
V_WAVE_W = WAVE_KEYS * V_STRIDE_W  # 1056 i32 words = 4224 bytes/wave
# Q in LDS: 4 tiles x 16 rows x 64 i32 words (128 bf16) = 4096 i32 words = 16 KB
Q_TILE_W = 16 * (D // 2)  # 1024 i32 words
Q_LDS_W = 4 * Q_TILE_W  # 4096 i32 words
LOG2E = 1.4426950408889634


def req_geom(s: int):
    if s > 7 and s % 7 == 0:
        return s // 7, 7
    return 1, s


def supports(s: int) -> bool:
    """True when every request fits in the 8-row per-head Q tile (`s=7, 14`, not `s=9`)."""
    _, l_ext_max = req_geom(s)
    return l_ext_max <= 8


def n_pairs(s: int, tp: int) -> int:
    n_req, _ = req_geom(s)
    return n_req * L.kvh(tp)


def prefix_splits(s: int, tp: int) -> int:
    """Prefix splits per (req, kvh) so `n_pairs * (n_pre + 1) <= BLOCKS` always holds."""
    np_ = n_pairs(s, tp)
    return max(1, BLOCKS // np_ - 1)


def n_splits(s: int, tp: int) -> int:
    return prefix_splits(s, tp) + 1


def stage_a_ctas(s: int, tp: int) -> int:
    ctas = n_pairs(s, tp) * n_splits(s, tp)
    L.need(ctas <= BLOCKS, f"global_attn stage_a_ctas {ctas} > BLOCKS ({BLOCKS})")
    return ctas


def stage_b_ctas(s: int, tp: int) -> int:
    return s * L.qh(tp)


def global_lds_words() -> int:
    """i32 words: Q_lds (16 KB) + 8 x wave-private FP8 V_lds (33.8 KB) = 49.8 KB."""
    return Q_LDS_W + WAVES * V_WAVE_W


def apart_bytes(s: int, tp: int) -> int:
    """BF16 normalized partial O: [n_pairs, n_splits, GQA, l_ext_max, D] bf16."""
    _, l_ext_max = req_geom(s)
    return n_pairs(s, tp) * n_splits(s, tp) * GQA * l_ext_max * D * 2


def apart_ml_bytes(s: int, tp: int) -> int:
    _, l_ext_max = req_geom(s)
    return n_pairs(s, tp) * n_splits(s, tp) * GQA * l_ext_max * 2 * 4


def corebuf_bytes(s: int, tp: int) -> int:
    return s * L.qh(tp) * D * 2


@traced
def _stage_a_draft(c, pair, sp, b, kvh, q_start, l_ext, s, tp):
    """Causal draft-draft split (<= 7 BF16 keys): 1 wave per Q head."""
    _, l_ext_max = req_geom(s)
    ns = n_splits(s, tp)
    h_kv = L.kvh(tp)
    h_q = L.qh(tp)
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]

    # Reuse gattn_lds for BF16 K_lds + V_lds ([32, 68] i32 each = 4352 words)
    kv_stride_w = 68
    k_lds = c["gattn_lds"]
    v_lds = k_lds + 32 * kv_stride_w

    key_idx = tid // 16
    col8 = (tid % 16) * 8
    ok = key_idx < l_ext
    k_clamped = fx.min(key_idx, l_ext - 1)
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
    lds_st(k_lds + key_idx * kv_stride_w + col8 // 2, kk)
    lds_st(v_lds + key_idx * kv_stride_w + col8 // 2, vv)
    gpu.barrier()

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
        k0v = lds_ld(k_lds + m_id * kv_stride_w + kc * 16 + g * 4, 4, fx.Int32)
        acc0 = mfma_bf16(
            k0v.bitcast(fx.BFloat16), q_vecs[kc].bitcast(fx.BFloat16), acc0
        )
        k1v = lds_ld(k_lds + (16 + m_id) * kv_stride_w + kc * 16 + g * 4, 4, fx.Int32)
        acc1 = mfma_bf16(
            k1v.bitcast(fx.BFloat16), q_vecs[kc].bitcast(fx.BFloat16), acc1
        )

    scale = fx.Float32(c["global_scale_log2e"])
    neg_inf = fx.Float32(-1e30)
    s0, vis0, s1, vis1 = [], [], [], []
    for r in range_constexpr(4):
        kl0 = 4 * g + r
        v0 = (kl0 < l_ext) & (kl0 <= m_id)
        vis0.append(v0)
        s0.append(v0.select(acc0[r] * scale, neg_inf))
        kl1 = 16 + 4 * g + r
        v1 = (kl1 < l_ext) & (kl1 <= m_id)
        vis1.append(v1)
        s1.append(v1.select(acc1[r] * scale, neg_inf))

    m = fx.max(fx.max(s0[0], s0[1]), fx.max(s0[2], s0[3]))
    m = fx.max(m, fx.max(fx.max(s1[0], s1[1]), fx.max(s1[2], s1[3])))
    m = fx.max(m, xshfl(m, 16))
    m = fx.max(m, xshfl(m, 32))
    m_safe = (m > fx.Float32(-1e29)).select(m, fx.Float32(0.0))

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
    is_hi = m_id & 1
    inv_l = (l_sum > fx.Float32(0.0)).select(fx.Float32(1.0) / l_sum, fx.Float32(0.0))
    out_slot = ((pair * ns + sp) * GQA + wave) * l_ext_max + m_id
    for d_tile in range_constexpr(8):
        d_col = d_tile * 16 + m_id
        d_word = d_col // 2
        v_words = []
        for kbase in (4 * g, 4 * g + 2, 16 + 4 * g, 16 + 4 * g + 2):
            wa = lds_ld(v_lds + kbase * kv_stride_w + d_word, 1, fx.Int32)
            wb = lds_ld(v_lds + (kbase + 1) * kv_stride_w + d_word, 1, fx.Int32)
            ha = (is_hi != 0).select((wa >> 16) & 0xFFFF, wa & 0xFFFF)
            hb = (is_hi != 0).select((wb >> 16) & 0xFFFF, wb & 0xFFFF)
            v_words.append(ha | (hb << 16))
        o_acc = mfma_bf16(
            fx.Vector.from_elements(v_words, fx.Int32).bitcast(fx.BFloat16),
            p_vec.bitcast(fx.BFloat16),
            zeros(4),
        )
        if m_id < l_ext:
            p_out = fx.Vector.from_elements(
                [
                    bf16_pair(o_acc[0] * inv_l, o_acc[1] * inv_l).bitcast(fx.Int32),
                    bf16_pair(o_acc[2] * inv_l, o_acc[3] * inv_l).bitcast(fx.Int32),
                ],
                fx.Int32,
            )
            st(c["apart"], out_slot * (D // 2) + d_tile * 8 + 2 * g, p_out, cm=CM_DEV)
    if (g == 0) & (m_id < l_ext):
        st(
            c["apart_ml"],
            out_slot * 2,
            fx.Vector.from_elements([m, l_sum], fx.Float32),
            cm=CM_DEV,
        )


@traced
def _stage_a_prefix(
    c, pair, sp, b, kvh, q_start, l_ext, raw_start, k_start, k_end, s, tp
):
    """Wave-parallel FP8 prefix split: 0 barriers inside loop, 16-byte coalesced K/V loads."""
    _, l_ext_max = req_geom(s)
    ns = n_splits(s, tp)
    h_kv = L.kvh(tp)
    h_q = L.qh(tp)
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]

    q_lds = c["gattn_lds"]
    v_lds = q_lds + Q_LDS_W + wave * V_WAVE_W

    # 1. Cooperatively stage all 4 Q tiles (64 rows: 8 Q heads x 8 slots) into Q_lds
    # Layout in Q_lds: [tile 0..3][row 0..15][g 0..3][kc 0..3][4 i32] = [64][64 i32]
    # 512 threads x 2 loads of 16B (8 bf16) = 1024 loads = 64 rows x 16 chunks of 8 bf16!
    for pass_i in range_constexpr(2):
        idx = tid + pass_i * 512  # 0..1023
        q_row_i = idx // 16  # 0..63
        ch = idx % 16  # 0..15 (8 bf16 = 4 i32; ch = g * 4 + kc -> dim = 32*g + 8*kc)
        qh_local = q_row_i // 8  # 0..7
        ql = q_row_i % 8  # 0..7
        h = kvh * GQA + qh_local
        q_row = q_start + fx.min(ql, fx.max(l_ext - 1, fx.Int32(0)))
        q_off_b = ((fx.Int64(q_row) * h_q + fx.Int64(h)) * D + fx.Int64(ch * 8)) * 2
        qv = gld(a["q_in"] + q_off_b, fx.Int32, 4)
        lds_st(q_lds + q_row_i * 64 + ch * 4, qv)
    gpu.barrier()

    m_id = lane % 16
    g = lane // 16  # 0..3 -> owns dims 32*g .. 32*g + 31 (32 contiguous FP8 bytes!)
    scale = fx.Float32(c["global_scale_log2e"])
    neg_inf = fx.Float32(-1e30)

    # Keep 4 Q-tiles x 8 d_tiles (128 FP32 VGPRs) in registers; Q stays in LDS.
    m_r0, l_r0 = neg_inf, fx.Float32(0.0)
    m_r1, l_r1 = neg_inf, fx.Float32(0.0)
    m_r2, l_r2 = neg_inf, fx.Float32(0.0)
    m_r3, l_r3 = neg_inf, fx.Float32(0.0)
    o00, o01, o02, o03, o04, o05, o06, o07 = (
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
    )
    o10, o11, o12, o13, o14, o15, o16, o17 = (
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
    )
    o20, o21, o22, o23, o24, o25, o26, o27 = (
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
    )
    o30, o31, o32, o33, o34, o35, o36, o37 = (
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
    )

    # Each wave takes keys k_start + wave * 32, step CHUNK_KEYS = 256
    k_base = k_start + wave * WAVE_KEYS
    while k_base < k_end:
        n_valid = fx.min(k_end - k_base, fx.Int32(WAVE_KEYS))
        # Load 32 FP8 keys (two 16-key halves): each lane (m_id, g) loads 32 contiguous FP8 bytes
        # of key m_id (half 0) and key 16 + m_id (half 1) using TWO 16-byte (dwordx4) loads!
        k0_c = fx.min(m_id, n_valid - 1)
        k1_c = fx.min(16 + m_id, n_valid - 1)

        ws0 = ld(a["kv_indices"], (raw_start + k_base + k0_c) * 2, fx.Int32, 2)
        slot0 = (fx.Int64(ws0[1]) << fx.Int64(32)) | fx.Int64(fx.Uint32(ws0[0]))
        ws1 = ld(a["kv_indices"], (raw_start + k_base + k1_c) * 2, fx.Int32, 2)
        slot1 = (fx.Int64(ws1[1]) << fx.Int64(32)) | fx.Int64(fx.Uint32(ws1[0]))

        # 32 contiguous bytes = two dwordx4 (16B) loads at col = 32*g and 32*g + 16
        base0 = (slot0 * h_kv + fx.Int64(kvh)) * D + fx.Int64(g * 32)
        base1 = (slot1 * h_kv + fx.Int64(kvh)) * D + fx.Int64(g * 32)

        k0_a = gld(a["k_cache_in"] + base0, fx.Int32, 4)
        k0_b = gld(a["k_cache_in"] + base0 + 16, fx.Int32, 4)
        k1_a = gld(a["k_cache_in"] + base1, fx.Int32, 4)
        k1_b = gld(a["k_cache_in"] + base1 + 16, fx.Int32, 4)

        v0_a = gld(a["v_cache_in"] + base0, fx.Int32, 4)
        v0_b = gld(a["v_cache_in"] + base0 + 16, fx.Int32, 4)
        v1_a = gld(a["v_cache_in"] + base1, fx.Int32, 4)
        v1_b = gld(a["v_cache_in"] + base1 + 16, fx.Int32, 4)

        # Store FP8 V into wave-private LDS (no gpu.barrier() needed!)
        lds_st(v_lds + m_id * V_STRIDE_W + g * 8, v0_a)
        lds_st(v_lds + m_id * V_STRIDE_W + g * 8 + 4, v0_b)
        lds_st(v_lds + (16 + m_id) * V_STRIDE_W + g * 8, v1_a)
        lds_st(v_lds + (16 + m_id) * V_STRIDE_W + g * 8 + 4, v1_b)

        # Upcast K in registers: 4 chunks of 8 FP8 -> 8 BF16 each (zero K LDS!)
        k0_bf = [
            fp8_to_bf16x8(k0_a[0], k0_a[1]),
            fp8_to_bf16x8(k0_a[2], k0_a[3]),
            fp8_to_bf16x8(k0_b[0], k0_b[1]),
            fp8_to_bf16x8(k0_b[2], k0_b[3]),
        ]
        k1_bf = [
            fp8_to_bf16x8(k1_a[0], k1_a[1]),
            fp8_to_bf16x8(k1_a[2], k1_a[3]),
            fp8_to_bf16x8(k1_b[0], k1_b[1]),
            fp8_to_bf16x8(k1_b[2], k1_b[3]),
        ]

        # Process all 4 Q-tiles against the single HBM K/V load.
        m_runs = [m_r0, m_r1, m_r2, m_r3]
        l_runs = [l_r0, l_r1, l_r2, l_r3]
        p_vecs = []
        alphas = []
        for qt in range_constexpr(4):
            acc0 = zeros(4)
            acc1 = zeros(4)
            q_tile_base = q_lds + (qt * 16 + m_id) * 64 + g * 16
            for kc in range_constexpr(4):
                qv = lds_ld(q_tile_base + kc * 4, 4, fx.Int32).bitcast(fx.BFloat16)
                acc0 = mfma_bf16(k0_bf[kc], qv, acc0)
                acc1 = mfma_bf16(k1_bf[kc], qv, acc1)

            s0, vis0, s1, vis1 = [], [], [], []
            for r in range_constexpr(4):
                kl0 = 4 * g + r
                v0 = kl0 < n_valid
                vis0.append(v0)
                s0.append(v0.select(acc0[r] * scale, neg_inf))
                kl1 = 16 + 4 * g + r
                v1 = kl1 < n_valid
                vis1.append(v1)
                s1.append(v1.select(acc1[r] * scale, neg_inf))

            m_blk = fx.max(fx.max(s0[0], s0[1]), fx.max(s0[2], s0[3]))
            m_blk = fx.max(m_blk, fx.max(fx.max(s1[0], s1[1]), fx.max(s1[2], s1[3])))
            m_blk = fx.max(m_blk, xshfl(m_blk, 16))
            m_blk = fx.max(m_blk, xshfl(m_blk, 32))

            m_old = m_runs[qt]
            l_old = l_runs[qt]
            new_m = fx.max(m_old, m_blk)
            alpha = (l_old > fx.Float32(0.0)).select(
                hw_exp2(m_old - new_m), fx.Float32(0.0)
            )
            p0 = [
                vis0[r].select(hw_exp2(s0[r] - new_m), fx.Float32(0.0))
                for r in range_constexpr(4)
            ]
            p1 = [
                vis1[r].select(hw_exp2(s1[r] - new_m), fx.Float32(0.0))
                for r in range_constexpr(4)
            ]
            l_blk = (
                (p0[0] + p0[1]) + (p0[2] + p0[3]) + (p1[0] + p1[1]) + (p1[2] + p1[3])
            )
            l_blk = l_blk + xshfl(l_blk, 16)
            l_blk = l_blk + xshfl(l_blk, 32)
            l_runs[qt] = l_old * alpha + l_blk
            m_runs[qt] = new_m
            alphas.append(alpha)
            p_vecs.append(
                fx.Vector.from_elements(
                    [
                        bf16_pair(p0[0], p0[1]).bitcast(fx.Int32),
                        bf16_pair(p0[2], p0[3]).bitcast(fx.Int32),
                        bf16_pair(p1[0], p1[1]).bitcast(fx.Int32),
                        bf16_pair(p1[2], p1[3]).bitcast(fx.Int32),
                    ],
                    fx.Int32,
                ).bitcast(fx.BFloat16)
            )

        m_r0, m_r1, m_r2, m_r3 = m_runs
        l_r0, l_r1, l_r2, l_r3 = l_runs

        # PV for all 4 Q-tiles sharing ONE transposed FP8 V load from wave-private LDS!
        o_prev = [
            [o00, o01, o02, o03, o04, o05, o06, o07],
            [o10, o11, o12, o13, o14, o15, o16, o17],
            [o20, o21, o22, o23, o24, o25, o26, o27],
            [o30, o31, o32, o33, o34, o35, o36, o37],
        ]
        o_next = [[None] * 8 for _ in range(4)]
        byte_shift = (m_id & 3) * 8
        for d_tile in range_constexpr(8):
            d_col = d_tile * 16 + m_id
            d_word = d_col // 4  # FP8: 4 bytes per i32 word
            b_list = []
            for kb in (4 * g, 16 + 4 * g):
                w0 = (
                    lds_ld(v_lds + kb * V_STRIDE_W + d_word, 1, fx.Int32) >> byte_shift
                ) & 0xFF
                w1 = (
                    lds_ld(v_lds + (kb + 1) * V_STRIDE_W + d_word, 1, fx.Int32)
                    >> byte_shift
                ) & 0xFF
                w2 = (
                    lds_ld(v_lds + (kb + 2) * V_STRIDE_W + d_word, 1, fx.Int32)
                    >> byte_shift
                ) & 0xFF
                w3 = (
                    lds_ld(v_lds + (kb + 3) * V_STRIDE_W + d_word, 1, fx.Int32)
                    >> byte_shift
                ) & 0xFF
                b_list.append(w0 | (w1 << 8) | (w2 << 16) | (w3 << 24))
            v_bf = fp8_to_bf16x8(b_list[0], b_list[1])
            for qt in range_constexpr(4):
                ob = mfma_bf16(v_bf, p_vecs[qt], zeros(4))
                prev = o_prev[qt][d_tile]
                al = alphas[qt]
                o_next[qt][d_tile] = fx.Vector.from_elements(
                    [prev[r] * al + ob[r] for r in range_constexpr(4)], fx.Float32
                )
        o00, o01, o02, o03, o04, o05, o06, o07 = o_next[0]
        o10, o11, o12, o13, o14, o15, o16, o17 = o_next[1]
        o20, o21, o22, o23, o24, o25, o26, o27 = o_next[2]
        o30, o31, o32, o33, o34, o35, o36, o37 = o_next[3]

        k_base = k_base + CHUNK_KEYS

    # 2. Merge the 8 waves' (m, l, normalized BF16 O) in LDS (1 barrier per Q-tile = 4 barriers total!)
    # Each Q-tile: 8 waves x 16 rows x 64 i32 (128 bf16) = 8192 i32 = 32 KB < 49.8 KB!
    gpu.barrier()
    o_t = [
        [o00, o01, o02, o03, o04, o05, o06, o07],
        [o10, o11, o12, o13, o14, o15, o16, o17],
        [o20, o21, o22, o23, o24, o25, o26, o27],
        [o30, o31, o32, o33, o34, o35, o36, o37],
    ]
    m_runs = [m_r0, m_r1, m_r2, m_r3]
    l_runs = [l_r0, l_r1, l_r2, l_r3]
    ml_lds = q_lds  # [8 waves][16 rows][2] = 256 i32
    o_lds = q_lds + 256  # [8 waves][16 rows][64 i32] = 8192 i32 = 32 KB

    for qt in range_constexpr(4):
        lw = l_runs[qt]
        inv_lw = (lw > fx.Float32(0.0)).select(fx.Float32(1.0) / lw, fx.Float32(0.0))
        if g == 0:
            lds_st(ml_lds + (wave * 16 + m_id) * 2, m_runs[qt].bitcast(fx.Int32))
            lds_st(ml_lds + (wave * 16 + m_id) * 2 + 1, lw.bitcast(fx.Int32))
        for d_tile in range_constexpr(8):
            ov = o_t[qt][d_tile]
            p_pair = fx.Vector.from_elements(
                [
                    bf16_pair(ov[0] * inv_lw, ov[1] * inv_lw).bitcast(fx.Int32),
                    bf16_pair(ov[2] * inv_lw, ov[3] * inv_lw).bitcast(fx.Int32),
                ],
                fx.Int32,
            )
            lds_st(o_lds + (wave * 16 + m_id) * 64 + d_tile * 8 + 2 * g, p_pair)
        gpu.barrier()

        # 16 rows x 64 bf16-pairs = 1024 pairs -> 512 threads handle 2 pairs each!
        for pass_m in range_constexpr(2):
            flat = tid + pass_m * 512  # 0..1023
            row_i = flat // 64  # 0..15
            p_i = flat % 64  # 0..63 (2 dims: 2*p_i, 2*p_i+1)
            qh_local = qt * 2 + row_i // 8
            ql = row_i % 8
            if ql < l_ext:
                m_acc = neg_inf
                l_acc = fx.Float32(0.0)
                o0_acc = fx.Float32(0.0)
                o1_acc = fx.Float32(0.0)
                for ww in range_constexpr(WAVES):
                    m_s = lds_ld(ml_lds + (ww * 16 + row_i) * 2, 1, fx.Int32).bitcast(
                        fx.Float32
                    )
                    l_s = lds_ld(
                        ml_lds + (ww * 16 + row_i) * 2 + 1, 1, fx.Int32
                    ).bitcast(fx.Float32)
                    op = lds_ld(o_lds + (ww * 16 + row_i) * 64 + p_i, 1, fx.Int32)
                    os0, os1 = bf2_f32(op)
                    has = l_s > fx.Float32(0.0)
                    nm = has.select(fx.max(m_acc, m_s), m_acc)
                    al = (l_acc > fx.Float32(0.0)).select(
                        hw_exp2(m_acc - nm), fx.Float32(0.0)
                    )
                    bt = has.select(l_s * hw_exp2(m_s - nm), fx.Float32(0.0))
                    o0_acc = o0_acc * al + has.select(os0 * bt, fx.Float32(0.0))
                    o1_acc = o1_acc * al + has.select(os1 * bt, fx.Float32(0.0))
                    l_acc = l_acc * al + bt
                    m_acc = nm
                inv_la = (l_acc > fx.Float32(0.0)).select(
                    fx.Float32(1.0) / l_acc, fx.Float32(0.0)
                )
                out_slot = ((pair * ns + sp) * GQA + qh_local) * l_ext_max + ql
                st(
                    c["apart"],
                    out_slot * (D // 2) + p_i,
                    bf16_pair(o0_acc * inv_la, o1_acc * inv_la).bitcast(fx.Int32),
                    cm=CM_DEV,
                )
                if p_i == 0:
                    st(
                        c["apart_ml"],
                        out_slot * 2,
                        fx.Vector.from_elements([m_acc, l_acc], fx.Float32),
                        cm=CM_DEV,
                    )
        gpu.barrier()


@traced
def _stage_a(c, bid, s, tp):
    n_pre = prefix_splits(s, tp)
    ns = n_pre + 1
    h_kv = L.kvh(tp)
    tid = c["tid"]
    a = c["args"]

    pair = bid // ns
    sp = bid % ns
    b = pair // h_kv
    kvh = pair % h_kv

    q_start = ld_i32(a["qo_indptr"], b * 2)
    q_end = ld_i32(a["qo_indptr"], (b + 1) * 2)
    l_ext = q_end - q_start

    raw_start = ld_i32(a["kv_indptr"], b)
    raw_end = ld_i32(a["kv_indptr"], b + 1)
    prefix_len = raw_end - raw_start

    is_draft = sp == n_pre
    k_start = is_draft.select(fx.Int32(0), (prefix_len * sp) // fx.Int32(n_pre))
    k_end = is_draft.select(l_ext, (prefix_len * (sp + 1)) // fx.Int32(n_pre))

    if (l_ext > 0) & (k_end > k_start):
        if is_draft:
            _stage_a_draft(c, pair, sp, b, kvh, q_start, l_ext, s, tp)
        if ~is_draft:
            _stage_a_prefix(
                c, pair, sp, b, kvh, q_start, l_ext, raw_start, k_start, k_end, s, tp
            )
        gpu.barrier()
        if tid == 0:
            c["put"](c["af"], pair * ns + sp, fx.Int32(1))


@traced
def _stage_b(c, row_idx, s, tp):
    _, l_ext_max = req_geom(s)
    n_pre = prefix_splits(s, tp)
    ns = n_pre + 1
    h_kv = L.kvh(tp)
    h_q = L.qh(tp)
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]

    t = row_idx // h_q
    h = row_idx % h_q
    b = t // l_ext_max
    loc = t % l_ext_max
    kvh = h // GQA
    w_q = h % GQA
    pair = b * h_kv + kvh

    q_start = ld_i32(a["qo_indptr"], b * 2)
    l_ext = ld_i32(a["qo_indptr"], (b + 1) * 2) - q_start
    raw_start = ld_i32(a["kv_indptr"], b)
    prefix_len = ld_i32(a["kv_indptr"], b + 1) - raw_start

    if loc < l_ext:
        if tid < ns:
            is_d = tid == n_pre
            ks = (prefix_len * tid) // fx.Int32(n_pre)
            ke = (prefix_len * (tid + 1)) // fx.Int32(n_pre)
            if is_d | (ke > ks):
                c["poll"]([(c["af"], pair * ns + tid, 1)])
        gpu.barrier()

        # Batched parallel Stage-B: issue 8 splits in flight per batch -> 4 HBM round-trips for ns=256!
        m_w = fx.Float32(-1e30)
        l_w = fx.Float32(0.0)
        o0_w = fx.Float32(0.0)
        o1_w = fx.Float32(0.0)
        n_iters = (ns + WAVES - 1) // WAVES
        BATCH = 8
        for b0 in range_constexpr(0, n_iters, BATCH):
            b_end = min(b0 + BATCH, n_iters)
            mls = []
            ops = []
            acts = []
            for it in range_constexpr(b0, b_end):
                sp = wave + it * WAVES
                in_b = sp < ns
                is_d = sp == n_pre
                sp_c = fx.min(sp, fx.Int32(ns - 1))
                ks = (prefix_len * sp_c) // fx.Int32(n_pre)
                ke = (prefix_len * (sp_c + 1)) // fx.Int32(n_pre)
                acts.append(in_b & (is_d | (ke > ks)))
                base_idx = ((pair * ns + sp_c) * GQA + w_q) * l_ext_max + loc
                mls.append(ld(c["apart_ml"], base_idx * 2, fx.Float32, 2, cm=CM_DEV))
                ops.append(
                    ld(c["apart"], base_idx * (D // 2) + lane, fx.Int32, 1, cm=CM_DEV)
                )
            for j in range_constexpr(b_end - b0):
                m_s, l_s = mls[j][0], mls[j][1]
                os0, os1 = bf2_f32(ops[j])
                has = acts[j] & (l_s > fx.Float32(0.0))
                new_m = has.select(fx.max(m_w, m_s), m_w)
                alpha = (l_w > fx.Float32(0.0)).select(
                    hw_exp2(m_w - new_m), fx.Float32(0.0)
                )
                beta = has.select(l_s * hw_exp2(m_s - new_m), fx.Float32(0.0))
                o0_w = o0_w * alpha + has.select(os0 * beta, fx.Float32(0.0))
                o1_w = o1_w * alpha + has.select(os1 * beta, fx.Float32(0.0))
                l_w = l_w * alpha + beta
                m_w = new_m

        merge_lds = c["gattn_lds"]
        w_off = wave * (D + 2)
        lds_st(merge_lds + w_off + 2 * lane, o0_w.bitcast(fx.Int32))
        lds_st(merge_lds + w_off + 2 * lane + 1, o1_w.bitcast(fx.Int32))
        if lane == 0:
            lds_st(merge_lds + w_off + D, m_w.bitcast(fx.Int32))
            lds_st(merge_lds + w_off + D + 1, l_w.bitcast(fx.Int32))
        gpu.barrier()

        if wave == 0:
            m_acc = fx.Float32(-1e30)
            l_acc = fx.Float32(0.0)
            o0_acc = fx.Float32(0.0)
            o1_acc = fx.Float32(0.0)
            for ww in range_constexpr(WAVES):
                wo = ww * (D + 2)
                m_s = lds_ld(merge_lds + wo + D, 1, fx.Int32).bitcast(fx.Float32)
                l_s = lds_ld(merge_lds + wo + D + 1, 1, fx.Int32).bitcast(fx.Float32)
                ov0 = lds_ld(merge_lds + wo + 2 * lane, 1, fx.Int32).bitcast(fx.Float32)
                ov1 = lds_ld(merge_lds + wo + 2 * lane + 1, 1, fx.Int32).bitcast(
                    fx.Float32
                )
                has = l_s > fx.Float32(0.0)
                new_m = has.select(fx.max(m_acc, m_s), m_acc)
                alpha = (l_acc > fx.Float32(0.0)).select(
                    hw_exp2(m_acc - new_m), fx.Float32(0.0)
                )
                beta = has.select(hw_exp2(m_s - new_m), fx.Float32(0.0))
                o0_acc = o0_acc * alpha + has.select(ov0 * beta, fx.Float32(0.0))
                o1_acc = o1_acc * alpha + has.select(ov1 * beta, fx.Float32(0.0))
                l_acc = l_acc * alpha + has.select(l_s * beta, fx.Float32(0.0))
                m_acc = new_m
            inv_l = (l_acc > fx.Float32(0.0)).select(
                fx.Float32(1.0) / l_acc, fx.Float32(0.0)
            )
            st(
                c["corebuf"],
                row_idx * (D // 2) + lane,
                bf16_pair(o0_acc * inv_l, o1_acc * inv_l).bitcast(fx.Int32),
                cm=CM_DEV,
            )
    else:
        if tid < D // 2:
            st(c["corebuf"], row_idx * (D // 2) + tid, fx.Int32(0), cm=CM_DEV)

    gpu.barrier()
    if tid == 0:
        c["put"](c["cf"], row_idx, fx.Int32(1))


@traced
def run_global_attn(c):
    """Run fused global FP8-KV attention across all 256 CTAs into `c['corebuf']`."""
    s, tp, bid, tid = c["S"], c["tp"], c["bid"], c["tid"]
    L.need(supports(s), f"global_attn requires l_ext_max <= 8, got s={s}")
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
