# SPDX-License-Identifier: Apache-2.0
"""Fused Triton store, online Value-coherence, P=16 Causal Anchor-Page store, and
bounded BF16 unpack kernels for ManifoldKV v4/v5."""

from __future__ import annotations

import torch
from sglang.srt.layers.attention.manifold.format import (
    ANCHOR_MACRO_PERIOD,
    NUM_EXACT_SINKS,
    ManifoldPreset,
    anchor_page_layout,
    cast_r_t,
    compute_online_v_coherence_scale,
    dc_subblock_size,
    get_lloyd_max_5b_pos,
    get_lloyd_max_codebook,
    get_s4d_shapes_f32,
    get_s4d_swar_f32,
    get_unpack_cb_f32,
    is_dual_band_active,
    pack_bits,
    pack_scale_gate_u16,
    rotate_kv_pair,
    s4d_decode_4d,
    s4d_encode_4d,
    subblock_has_dc_space,
    subblock_layout,
    subtract_fast_carrier_post_rope,
    unpack_bits,
    unpack_scale_gate_u16,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


def _get_encode_cb_thr(
    bits: int, is_s4d: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_s4d:
        shapes = get_s4d_shapes_f32(device)
        return shapes, shapes
    if bits == 5:
        return get_lloyd_max_5b_pos(device)
    return get_lloyd_max_codebook(bits, device)


def _get_unpack_cb_f32_side(
    bits: int, is_s4d: bool, device: torch.device
) -> torch.Tensor:
    if is_s4d:
        return get_s4d_swar_f32(device)
    return get_unpack_cb_f32(bits, device)


def as_planar_subblocks(kv_cache: torch.Tensor, sub_blk: int) -> torch.Tensor:
    """Zero-copy view of `(num_blocks, block_size, Hk, slot_size)` as
    `(num_blocks, n_sub, Hk, sub_blk * slot_size)`."""
    num_blocks, block_size, Hk, slot_bytes = kv_cache.shape
    n_sub = block_size // sub_blk
    return kv_cache.view(num_blocks, n_sub, Hk, sub_blk * slot_bytes)


if HAVE_TRITON:

    @triton.jit
    def _pack_sc_gate_i16(sc_f32, gate_u8):
        sc_pos = tl.where(
            sc_f32 == sc_f32, tl.maximum(tl.minimum(sc_f32, 65504.0), 0.0), 0.0
        ).to(tl.float16)
        sc_bits = sc_pos.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        return (sc_bits | ((gate_u8.to(tl.int32) & 1) << 15)).to(tl.int16)

    @triton.jit
    def _decode_sc_gate_i16(raw_i16):
        ui = raw_i16.to(tl.int32)
        gate = ((ui >> 15) & 1).to(tl.float32)
        sc = (ui & 0x7FFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        return sc, gate

    @triton.jit
    def _bsearch_4b(z, thr_ptr):
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6, t7 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
            tl.load(thr_ptr + 7),
        )
        t8, t9, t10, t11 = (
            tl.load(thr_ptr + 8),
            tl.load(thr_ptr + 9),
            tl.load(thr_ptr + 10),
            tl.load(thr_ptr + 11),
        )
        t12, t13, t14 = (
            tl.load(thr_ptr + 12),
            tl.load(thr_ptr + 13),
            tl.load(thr_ptr + 14),
        )
        r3 = z >= t7
        idx = tl.where(r3, 8, 0)
        r2 = z >= tl.where(r3, t11, t3)
        idx = idx + tl.where(r2, 4, 0)
        r1 = z >= tl.where(r3, tl.where(r2, t13, t9), tl.where(r2, t5, t1))
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(
            r3,
            tl.where(r2, tl.where(r1, t14, t12), tl.where(r1, t10, t8)),
            tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0)),
        )
        return idx + tl.where(z >= t_leaf, 1, 0)

    @triton.jit
    def _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3):
        z = u * inv_rms
        q = (z >= t0).to(tl.uint32) + (z >= t1).to(tl.uint32) + (z >= t2).to(tl.uint32)
        return q, tl.where(
            q == 0, c0, tl.where(q == 1, c1, tl.where(q == 2, c2, c3))
        )

    @triton.jit
    def _s4d_quant_4(u0, u1, u2, u3, inv_rms, shapes_ptr):
        """Exact 16-shape S4D-2b encoder: 4 coords -> uint8 byte + reconstructed coords."""
        z0, z1 = u0 * inv_rms, u1 * inv_rms
        z2, z3 = u2 * inv_rms, u3 * inv_rms
        n0, n1 = z0 < 0.0, z1 < 0.0
        n2, n3 = z2 < 0.0, z3 < 0.0
        a0, a1, a2, a3 = tl.abs(z0), tl.abs(z1), tl.abs(z2), tl.abs(z3)
        best_s = tl.zeros_like(u0).to(tl.uint32)
        best_d = tl.full(u0.shape, 1e30, dtype=tl.float32)
        best_c0 = tl.zeros_like(u0)
        best_c1 = tl.zeros_like(u0)
        best_c2 = tl.zeros_like(u0)
        best_c3 = tl.zeros_like(u0)
        for s in tl.static_range(16):
            s0 = tl.load(shapes_ptr + s * 4 + 0)
            s1 = tl.load(shapes_ptr + s * 4 + 1)
            s2 = tl.load(shapes_ptr + s * 4 + 2)
            s3 = tl.load(shapes_ptr + s * 4 + 3)
            d = (
                s0 * s0
                + s1 * s1
                + s2 * s2
                + s3 * s3
                - 2.0 * (a0 * s0 + a1 * s1 + a2 * s2 + a3 * s3)
            )
            better = d < best_d
            best_d = tl.where(better, d, best_d)
            best_s = tl.where(better, s, best_s)
            best_c0 = tl.where(better, s0, best_c0)
            best_c1 = tl.where(better, s1, best_c1)
            best_c2 = tl.where(better, s2, best_c2)
            best_c3 = tl.where(better, s3, best_c3)
        sgn = (
            n0.to(tl.uint32)
            | (n1.to(tl.uint32) << 1)
            | (n2.to(tl.uint32) << 2)
            | (n3.to(tl.uint32) << 3)
        )
        code = ((sgn << 4) | best_s).to(tl.uint8)
        qv0 = tl.where(n0, -best_c0, best_c0)
        qv1 = tl.where(n1, -best_c1, best_c1)
        qv2 = tl.where(n2, -best_c2, best_c2)
        qv3 = tl.where(n3, -best_c3, best_c3)
        return code, qv0, qv1, qv2, qv3

    @triton.jit
    def _pack_u8_1d(v, OUT_D: tl.constexpr, W: tl.constexpr):
        a, b = tl.split(tl.reshape(v, ((OUT_D * (8 // W)) // 2, 2)))
        r = a | (b << W)
        if W <= 2:
            a, b = tl.split(tl.reshape(r, ((OUT_D * (4 // W)) // 2, 2)))
            r = a | (b << (2 * W))
        if W == 1:
            a, b = tl.split(tl.reshape(r, (OUT_D, 2)))
            r = a | (b << 4)
        return r.to(tl.uint8)

    @triton.jit
    def _quant_pack_2d(
        x_ptr,
        tok_idx,
        stride_n,
        pid_h,
        stride_h,
        mu_f16,
        sub_base,
        offs_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
        HAS_VALID_MASK: tl.constexpr = False,
        valid_mask=None,
    ):
        row_base = x_ptr + tok_idx[:, None] * stride_n + pid_h * stride_h
        mu_f32 = mu_f16.to(tl.float32)
        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if HAS_VALID_MASK:
                vm2 = valid_mask[:, None]
                x0 = tl.load(row_base + op[None, :] * 4 + 0, mask=vm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 4 + 1, mask=vm2, other=0.0).to(
                    tl.float32
                )
                x2 = tl.load(row_base + op[None, :] * 4 + 2, mask=vm2, other=0.0).to(
                    tl.float32
                )
                x3 = tl.load(row_base + op[None, :] * 4 + 3, mask=vm2, other=0.0).to(
                    tl.float32
                )
            else:
                x0 = tl.load(row_base + op[None, :] * 4 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 4 + 1).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 4 + 2).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            m_ev, m_od = tl.split(tl.reshape(mu_f32, (PACK2 * 2, 2)))
            mu0, mu2 = tl.split(tl.reshape(m_ev, (PACK2, 2)))
            mu1, mu3 = tl.split(tl.reshape(m_od, (PACK2, 2)))
            d0, d1 = x0 - mu0[None, :], x1 - mu1[None, :]
            d2, d3 = x2 - mu2[None, :], x3 - mu3[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            if IS_S4D:
                packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                    u0, u1, u2, u3, inv_rms, cb_ptr
                )
            else:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q0, qv0 = _q2b_elem(u0, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q1, qv1 = _q2b_elem(u1, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q2, qv2 = _q2b_elem(u2, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q3, qv3 = _q2b_elem(u3, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                packed_b = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=1)
                    + 1e-12
                )
                sc = num / den
            if HAS_VALID_MASK:
                tl.store(
                    sub_base + CODES_OFF + offs_t[:, None] * PACK2 + op[None, :],
                    packed_b,
                    mask=valid_mask[:, None],
                )
            else:
                tl.store(
                    sub_base + CODES_OFF + offs_t[:, None] * PACK2 + op[None, :],
                    packed_b,
                )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            if HAS_VALID_MASK:
                vm2 = valid_mask[:, None]
                x0 = tl.load(row_base + op[None, :] * 2 + 0, mask=vm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 2 + 1, mask=vm2, other=0.0).to(
                    tl.float32
                )
            else:
                x0 = tl.load(row_base + op[None, :] * 2 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 2 + 1).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            mu0, mu1 = tl.split(tl.reshape(mu_f32, (HALF_D, 2)))
            d0, d1 = x0 - mu0[None, :], x1 - mu1[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            if BITS == 4:
                q0 = _bsearch_4b(u0 * inv_rms, thr_ptr).to(tl.uint32)
                q1 = _bsearch_4b(u1 * inv_rms, thr_ptr).to(tl.uint32)
                qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
                if HAS_VALID_MASK:
                    tl.store(
                        sub_base + CODES_OFF + offs_t[:, None] * HALF_D + op[None, :],
                        (q0 | (q1 << 4)).to(tl.uint8),
                        mask=valid_mask[:, None],
                    )
                else:
                    tl.store(
                        sub_base + CODES_OFF + offs_t[:, None] * HALF_D + op[None, :],
                        (q0 | (q1 << 4)).to(tl.uint8),
                    )
            else:
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                s0, s1 = (u0 < 0.0).to(tl.uint32), (u1 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(u0) * inv_rms, thr_ptr).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(u1) * inv_rms, thr_ptr).to(tl.uint32)
                qv0 = tl.where(s0 != 0, -tl.load(cb_ptr + m0), tl.load(cb_ptr + m0))
                qv1 = tl.where(s1 != 0, -tl.load(cb_ptr + m1), tl.load(cb_ptr + m1))
                dst = sub_base + CODES_OFF + offs_t[:, None] * PACK5
                sa, sb = tl.split(tl.reshape(s0 | (s1 << 1), (TILE_T, N_GRP * 2, 2)))
                sc_, sd_ = tl.split(tl.reshape(sa | (sb << 2), (TILE_T, N_GRP, 2)))
                if HAS_VALID_MASK:
                    tl.store(
                        dst + op[None, :],
                        (m0 | (m1 << 4)).to(tl.uint8),
                        mask=valid_mask[:, None],
                    )
                    tl.store(
                        dst + HALF_D + tl.arange(0, N_GRP)[None, :],
                        (sc_ | (sd_ << 4)).to(tl.uint8),
                        mask=valid_mask[:, None],
                    )
                else:
                    tl.store(dst + op[None, :], (m0 | (m1 << 4)).to(tl.uint8))
                    tl.store(
                        dst + HALF_D + tl.arange(0, N_GRP)[None, :],
                        (sc_ | (sd_ << 4)).to(tl.uint8),
                    )
            num = tl.sum(u0 * qv0 + u1 * qv1, axis=1)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv0 * qv0 + qv1 * qv1, axis=1) + 1e-12)
            )
        if HAS_VALID_MASK:
            tl.store(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
                mask=valid_mask,
            )
        else:
            tl.store(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _quant_pack_1d(
        x_ptr,
        row_off,
        g_u8,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            x0 = tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
            packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                x0, x1, x2, x3, inv_rms, cb_ptr
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            num = tl.sum(x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3, axis=0)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0)
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )
        else:
            x = tl.load(x_ptr + row_off + tl.arange(0, HEAD_DIM)).to(tl.float32)
            x_sq = tl.sum(x * x, axis=0)
            inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
            if BITS == 2:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q, qv = _q2b_elem(x, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(x * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (x < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(x) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(x * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )

    @triton.jit
    def _unpack_codes_2d(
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
        """Unpack `[TILE_T, HEAD_DIM]` codes -> float32 (16-shape SWAR XOR for S4D-2b)."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            s_idx = (b & 15) * 4
            v0 = (
                tl.load(cb_ptr + s_idx + 0).to(tl.uint32)
                ^ (((b >> 4) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v1 = (
                tl.load(cb_ptr + s_idx + 1).to(tl.uint32)
                ^ (((b >> 5) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v2 = (
                tl.load(cb_ptr + s_idx + 2).to(tl.uint32)
                ^ (((b >> 6) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v3 = (
                tl.load(cb_ptr + s_idx + 3).to(tl.uint32)
                ^ (((b >> 7) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
            v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
            v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
            v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
            v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + tl.arange(0, PACK4)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.interleave(
                tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
            op = tl.arange(0, HALF_D)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
            b = tl.load(tbase + op[None, :], mask=valid[:, None], other=0).to(tl.int32)
            sb = tl.load(
                tbase + HALF_D + (op >> 2)[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            sbit0 = (op & 3) * 2
            v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
            v1 = tl.load(
                cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
            )
            return tl.interleave(v0, v1)

    @triton.jit
    def _dc_compute_mu_contig(
        k_ptr,
        v_ptr,
        sink_mask_ptr,
        sub_base,
        tok_start,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        pid_h,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        USE_LOOP: tl.constexpr = (HEAD_DIM >= 512) and (SUB_BLK >= 16)
        USE_SPLIT: tl.constexpr = (
            (not USE_LOOP) and (HEAD_DIM >= 256) and (SUB_BLK >= 32)
        )
        if USE_LOOP:
            TILE_M: tl.constexpr = 8
            kn_sum = 0.0
            if not HAS_SINK_MASK:
                for tb in range(0, SUB_BLK, TILE_M):
                    tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                    kt = tl.load(
                        k_ptr
                        + tok[:, None] * stride_kn
                        + pid_h * stride_kh
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn_sum += tl.sum(
                        tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    )
            thr0 = 2.0 * tl.maximum(kn_sum / SUB_BLK, 1e-6)
            w0_sum = 0.0
            kn0_sum = 0.0
            if not HAS_SINK_MASK:
                for tb in range(0, SUB_BLK, TILE_M):
                    tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                    kt = tl.load(
                        k_ptr
                        + tok[:, None] * stride_kn
                        + pid_h * stride_kh
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m0 = kn <= thr0
                    w0_sum += tl.sum(m0.to(tl.float32))
                    kn0_sum += tl.sum(tl.where(m0, kn, 0.0))
            thr1 = 3.0 * tl.maximum(kn0_sum / tl.maximum(w0_sum, 1.0), 1e-6)
            k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            cnt_sum = 0.0
            for tb in range(0, SUB_BLK, TILE_M):
                tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :]
                ).to(tl.float32)
                if HAS_SINK_MASK:
                    m = tl.load(sink_mask_ptr + tok) == 0
                else:
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m = kn <= thr1
                cnt_sum += tl.sum(m.to(tl.float32))
                k_sum += tl.sum(tl.where(m[:, None], kt, 0.0), axis=0)
                vt = tl.load(
                    v_ptr
                    + tok[:, None] * stride_vn
                    + pid_h * stride_vh
                    + offs_d[None, :]
                ).to(tl.float32)
                v_sum += tl.sum(tl.where(m[:, None], vt, 0.0), axis=0)
            cnt = tl.maximum(cnt_sum, 1.0)
            km_f32 = k_sum / cnt
            vm_f32 = v_sum / cnt
        elif not USE_SPLIT:
            tok = (tok_start + tl.arange(0, SUB_BLK)).to(tl.int64)
            k = tl.load(
                k_ptr + tok[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            if HAS_SINK_MASK:
                m = tl.load(sink_mask_ptr + tok) == 0
            else:
                kn = tl.sqrt(tl.maximum(tl.sum(k * k, axis=1), 1e-12))
                m0 = kn <= 2.0 * tl.maximum(tl.sum(kn) / SUB_BLK, 1e-6)
                m1 = tl.sum(tl.where(m0, kn, 0.0)) / tl.maximum(
                    tl.sum(m0.to(tl.float32)), 1.0
                )
                m = kn <= 3.0 * tl.maximum(m1, 1e-6)
            cnt = tl.maximum(tl.sum(m.to(tl.float32)), 1.0)
            km_f32 = tl.sum(tl.where(m[:, None], k, 0.0), axis=0) / cnt
            v = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            vm_f32 = tl.sum(tl.where(m[:, None], v, 0.0), axis=0) / cnt
        else:
            HALF_T: tl.constexpr = SUB_BLK // 2
            oh = tl.arange(0, HALF_T)
            t0 = (tok_start + oh).to(tl.int64)
            t1 = (tok_start + HALF_T + oh).to(tl.int64)
            k0 = tl.load(
                k_ptr + t0[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            k1 = tl.load(
                k_ptr + t1[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            if HAS_SINK_MASK:
                m_lo = tl.load(sink_mask_ptr + t0) == 0
                m_hi = tl.load(sink_mask_ptr + t1) == 0
            else:
                kn0 = tl.sqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-12))
                kn1 = tl.sqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-12))
                thr0 = 2.0 * tl.maximum((tl.sum(kn0) + tl.sum(kn1)) / SUB_BLK, 1e-6)
                m0l, m0h = kn0 <= thr0, kn1 <= thr0
                c0 = tl.maximum(
                    tl.sum(m0l.to(tl.float32)) + tl.sum(m0h.to(tl.float32)), 1.0
                )
                thr1 = 3.0 * tl.maximum(
                    (tl.sum(tl.where(m0l, kn0, 0.0)) + tl.sum(tl.where(m0h, kn1, 0.0)))
                    / c0,
                    1e-6,
                )
                m_lo, m_hi = kn0 <= thr1, kn1 <= thr1
            cnt = tl.maximum(
                tl.sum(m_lo.to(tl.float32)) + tl.sum(m_hi.to(tl.float32)), 1.0
            )
            km_f32 = (
                tl.sum(tl.where(m_lo[:, None], k0, 0.0), axis=0)
                + tl.sum(tl.where(m_hi[:, None], k1, 0.0), axis=0)
            ) / cnt
            v0 = tl.load(
                v_ptr + t0[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            v1 = tl.load(
                v_ptr + t1[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            vm_f32 = (
                tl.sum(tl.where(m_lo[:, None], v0, 0.0), axis=0)
                + tl.sum(tl.where(m_hi[:, None], v1, 0.0), axis=0)
            ) / cnt
        k_mu_f16 = tl.where(
            km_f32 == km_f32, tl.maximum(tl.minimum(km_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            vm_f32 == vm_f32, tl.maximum(tl.minimum(vm_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
        )
        tl.store(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
        )
        return k_mu_f16, v_mu_f16

    @triton.jit
    def _fused_store_side(
        src_ptr,
        stride_n,
        stride_h,
        tok_start,
        pid_h,
        sub_base,
        mu_f16,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        TILE_T: tl.constexpr = (
            4
            if (HEAD_DIM >= 512 and SUB_BLK >= 4)
            else (
                8
                if (HEAD_DIM >= 256 and SUB_BLK >= 8)
                else (16 if SUB_BLK >= 16 else SUB_BLK)
            )
        )
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (tok_start + offs_t).to(tl.int64)
            _quant_pack_2d(
                src_ptr,
                tok_idx,
                stride_n,
                pid_h,
                stride_h,
                mu_f16,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF,
                SC_OFF,
                TILE_T,
                HEAD_DIM,
                BITS,
                USE_PROJ_EXACT,
                IS_S4D=IS_S4D,
            )

    @triton.jit
    def _apply_online_v_coherence_subblock(
        v_ptr,
        tok_start,
        stride_vn,
        stride_vh,
        pid_h,
        sub_base,
        v_mu_f16,
        cb_v_unpack_ptr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_V: tl.constexpr,
    ):
        """Online per-block Value-coherence scale `c_b*` (Prop. 1(3)) folded into
        stored `v_sc`."""
        offs_d = tl.arange(0, HEAD_DIM)
        v_mu = v_mu_f16.to(tl.float32)
        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        sum_y = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        sum_yh = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        tot_y_sq = 0.0
        tot_err_sq = 0.0
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            tok = (tok_start + sub_t).to(tl.int64)
            valid = sub_t < SUB_BLK
            v_raw = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            sc, gate = _decode_sc_gate_i16(
                tl.load((sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t)
            )
            y = v_raw - tl.where(gate[:, None] > 0.0, v_mu[None, :], 0.0)
            q_vals = _unpack_codes_2d(
                sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            y_hat = q_vals * sc[:, None]
            diff = y - y_hat
            sum_y += tl.sum(y, axis=0)
            sum_yh += tl.sum(y_hat, axis=0)
            tot_y_sq += tl.sum(y * y)
            tot_err_sq += tl.sum(diff * diff)
        if tot_y_sq > 1e-12:
            delta_b = tl.minimum(tl.maximum(tot_err_sq / tot_y_sq, 0.0), 0.5)
            one_m_d = tl.maximum(1.0 - delta_b, 1e-3)
            rho_v = tl.sum(sum_y * sum_y) / tot_y_sq
            sum_eta = sum_yh - one_m_d * sum_y
            tot_eta_sq = tl.maximum(delta_b * one_m_d * tot_y_sq, 1e-12)
            rho_eta = tl.sum(sum_eta * sum_eta) / tot_eta_sq
            c_star = 1.0 / tl.maximum(
                one_m_d + delta_b * (rho_eta / tl.maximum(rho_v, 1.0)), 1e-3
            )
            c_star = tl.minimum(tl.maximum(c_star, 1.0), 1.0 / one_m_d)
            offs_all = tl.arange(0, SUB_BLK)
            raw_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all
            )
            sc_old, g_old = _decode_sc_gate_i16(raw_i16)
            tl.store(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all,
                _pack_sc_gate_i16(sc_old * c_star, (g_old > 0.0).to(tl.uint8)),
            )

    @triton.jit
    def _manifold_store_fused_subblock_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        sub_ids_ptr,
        tok_starts_ptr,
        sink_mask_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        cb_v_unpack_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        V_USE_COHERENCE: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_m, pid_h = tl.program_id(0), tl.program_id(1)
        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        tok_start = tl.load(tok_starts_ptr + pid_m).to(tl.int64)
        blk = sub_id // N_SUB
        sub_base = (
            kv_sub_ptr
            + blk * stride_cb
            + (sub_id - blk * N_SUB) * stride_cs
            + pid_h * stride_ch
        )
        k_mu_f16, v_mu_f16 = _dc_compute_mu_contig(
            k_rot_ptr,
            v_rot_ptr,
            sink_mask_ptr,
            sub_base,
            tok_start,
            stride_kn,
            stride_kh,
            stride_vn,
            stride_vh,
            pid_h,
            KMU_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            HAS_SINK_MASK,
        )
        _fused_store_side(
            k_rot_ptr,
            stride_kn,
            stride_kh,
            tok_start,
            pid_h,
            sub_base,
            k_mu_f16,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _fused_store_side(
            v_rot_ptr,
            stride_vn,
            stride_vh,
            tok_start,
            pid_h,
            sub_base,
            v_mu_f16,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )
        if V_USE_COHERENCE:
            _apply_online_v_coherence_subblock(
                v_rot_ptr,
                tok_start,
                stride_vn,
                stride_vh,
                pid_h,
                sub_base,
                v_mu_f16,
                cb_v_unpack_ptr,
                V_OFF,
                VSC_OFF,
                SUB_BLK,
                HEAD_DIM,
                V_BITS,
                IS_S4D_V,
            )

    @triton.jit
    def _quant_pack_1d_anchor(
        x_ptr,
        row_off,
        mu_ptr,
        anc_ok,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Fused anchor-DC residual + gate decision + quantize + bit-pack for 1 token."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            am = (op < PACK2) & anc_ok
            x0 = tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32)
            m0 = tl.load(mu_ptr + op * 4 + 0, mask=am, other=0.0).to(tl.float32)
            m1 = tl.load(mu_ptr + op * 4 + 1, mask=am, other=0.0).to(tl.float32)
            m2 = tl.load(mu_ptr + op * 4 + 2, mask=am, other=0.0).to(tl.float32)
            m3 = tl.load(mu_ptr + op * 4 + 3, mask=am, other=0.0).to(tl.float32)
            d0, d1, d2, d3 = x0 - m0, x1 - m1, x2 - m2, x3 - m3
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=0)
            g = d_sq < x_sq
            u0, u1 = tl.where(g, d0, x0), tl.where(g, d1, x1)
            u2, u3 = tl.where(g, d2, x2), tl.where(g, d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                u0, u1, u2, u3, inv_rms, cb_ptr
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=0)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0)
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )
        else:
            offs_d = tl.arange(0, HEAD_DIM)
            am = (offs_d < HEAD_DIM) & anc_ok
            x = tl.load(x_ptr + row_off + offs_d).to(tl.float32)
            mu = tl.load(mu_ptr + offs_d, mask=am, other=0.0).to(tl.float32)
            d = x - mu
            x_sq = tl.sum(x * x, axis=0)
            d_sq = tl.sum(d * d, axis=0)
            g = d_sq < x_sq
            u = tl.where(g, d, x)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            if BITS == 2:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q, qv = _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(u * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (u < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(u) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(u * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _manifold_anchor_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        seq_lens_ptr,
        phys_ancs_ptr,
        anchor_dc_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        num_kv_blks,
        num_adc_blks,
        max_bt_cols,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_adb,
        stride_adh,
        stride_ads,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        USE_PHYS_ANCS: tl.constexpr = False,
    ):
        """Single-launch pure-GPU P=16 Anchor-Page store (zero host syncs, CUDA-graph
        safe)."""
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = BLOCK_SIZE * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + BLOCK_SIZE * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + BLOCK_SIZE * 2
        pid_n, pid_h = tl.program_id(0), tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if (slot < 0) or (slot >= num_kv_blks * BLOCK_SIZE):
            return
        phys_blk = slot // BLOCK_SIZE
        off_t = slot - phys_blk * BLOCK_SIZE
        if USE_PHYS_ANCS:
            phys_anc = tl.load(phys_ancs_ptr + pid_n).to(tl.int64)
        else:
            req_idx = pid_n // Q_LEN
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            pos = tl.maximum(0, seq_len - Q_LEN + q_idx)
            anc_lp = tl.minimum(
                (pos // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK), max_bt_cols - 1
            )
            phys_anc = tl.load(block_table_ptr + req_idx * stride_btb + anc_lp).to(
                tl.int64
            )
        anc_ok = (phys_anc >= 0) & (phys_anc < num_adc_blks)
        phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
        adc_base = anchor_dc_ptr + phys_anc_safe * stride_adb + pid_h * stride_adh
        sub_base = kv_sub_ptr + phys_blk * stride_cb + pid_h * stride_ch
        _quant_pack_1d_anchor(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            adc_base,
            anc_ok,
            sub_base,
            off_t,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d_anchor(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            adc_base + stride_ads,
            anc_ok,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _manifold_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_GATES: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_n, pid_h = tl.program_id(0), tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        if (not HAS_GATES) and (off_t == 0):
            offs_d = tl.arange(0, HEAD_DIM)
            z = tl.zeros((HEAD_DIM,), dtype=tl.float16)
            tl.store((sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
            tl.store((sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
        gk = (
            tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        gv = (
            tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        _quant_pack_1d(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            gk,
            sub_base,
            off_t,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            gv,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _unpack_side_to_bf16(
        sub_base,
        cb_ptr,
        out_ptr,
        pos0,
        start_pos,
        end_pos,
        pid_h,
        stride_ot,
        stride_oh,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        mu = tl.load((sub_base + MU_OFF).to(tl.pointer_type(tl.float16)) + offs_d).to(
            tl.float32
        )
        TILE_T: tl.constexpr = (
            16
            if (HEAD_DIM >= 512 and SUB_BLK >= 16)
            else (32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            pos = pos0 + sub_t
            valid = (pos >= start_pos) & (pos < end_pos)
            sc, gate = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            vals = _unpack_codes_2d(
                sub_base,
                CODES_OFF,
                tb,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            ).to(tl.float32)
            out = vals * sc[:, None] + tl.where(gate[:, None] > 0.0, mu[None, :], 0.0)
            out_pos = pos - start_pos
            tl.store(
                out_ptr
                + out_pos[:, None] * stride_ot
                + pid_h * stride_oh
                + offs_d[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=valid[:, None],
            )

    @triton.jit
    def _manifold_unpack_paged_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        k_out_ptr,
        v_out_ptr,
        start_pos,
        end_pos,
        first_sub,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_ot,
        stride_oh,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_sub, pid_h = tl.program_id(0), tl.program_id(1)
        pos0 = (first_sub + pid_sub) * SUB_BLK
        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        if phys_blk < 0:
            return
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_k_ptr,
            k_out_ptr,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_ot,
            stride_oh,
            0,
            KSC_OFF,
            KMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            IS_S4D=IS_S4D_K,
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_v_ptr,
            v_out_ptr,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_ot,
            stride_oh,
            V_OFF,
            VSC_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _manifold_online_softmax_merge_kernel(
        out_acc_ptr,
        lse_acc_ptr,
        o_j_ptr,
        lse_j_ptr,
        stride_oa_q,
        stride_oa_h,
        stride_la_q,
        stride_la_h,
        stride_oj_q,
        stride_oj_h,
        stride_lj_q,
        stride_lj_h,
        q_len,
        HEAD_DIM: tl.constexpr,
        Q_BLK: tl.constexpr,
        IS_FIRST: tl.constexpr,
    ):
        """Fused in-place online-softmax LSE merge across bounded FlashAttention slabs."""
        pid_q = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_q = pid_q * Q_BLK + tl.arange(0, Q_BLK)
        q_mask = offs_q < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        oj_ptrs = (
            o_j_ptr
            + offs_q[:, None] * stride_oj_q
            + pid_h * stride_oj_h
            + offs_d[None, :]
        )
        oa_ptrs = (
            out_acc_ptr
            + offs_q[:, None] * stride_oa_q
            + pid_h * stride_oa_h
            + offs_d[None, :]
        )
        lj_ptrs = lse_j_ptr + offs_q * stride_lj_q + pid_h * stride_lj_h
        la_ptrs = lse_acc_ptr + offs_q * stride_la_q + pid_h * stride_la_h

        oj = tl.load(oj_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        lj = tl.load(lj_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        if IS_FIRST:
            tl.store(oa_ptrs, oj, mask=q_mask[:, None])
            tl.store(la_ptrs, lj, mask=q_mask)
            return

        oa = tl.load(oa_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        la = tl.load(la_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(la, lj)
        fin = m_new > -1e30
        w_old = tl.where(fin, tl.exp(la - m_new), 0.0)
        w_new = tl.where(fin, tl.exp(lj - m_new), 0.0)
        denom = w_old + w_new
        inv_d = 1.0 / tl.maximum(denom, 1e-12)
        o_merged = (oa * w_old[:, None] + oj * w_new[:, None]) * inv_d[:, None]
        l_merged = tl.where(fin, m_new + tl.log(tl.maximum(denom, 1e-38)), m_new)
        tl.store(oa_ptrs, o_merged, mask=q_mask[:, None])
        tl.store(la_ptrs, l_merged, mask=q_mask)


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch quantization of rotated `(..., D)` rows."""
    x_f = torch.nan_to_num(x_rot.float(), nan=0.0, posinf=0.0, neginf=0.0)
    rms = torch.sqrt(torch.mean(x_f * x_f, dim=-1, keepdim=True) + 1e-12)
    z = x_f / rms
    use_s4d = preset.is_s4d_v if is_value else preset.is_s4d_k
    if use_s4d and bits == 2:
        packed = s4d_encode_4d(z)
        q_vals = s4d_decode_4d(packed)
    else:
        cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
        codes = torch.bucketize(z, thr, right=True)
        q_vals = cb[codes]
        packed = pack_bits(codes, bits)
    use_proj_exact = preset.v_use_proj_exact if is_value else preset.use_proj_exact
    num = (x_f * q_vals).sum(dim=-1)
    if use_proj_exact:
        x_sq = (x_f * x_f).sum(dim=-1)
        sc = torch.where(num > 1e-12, x_sq / (num + 1e-12), torch.zeros_like(num))
    else:
        den = (q_vals * q_vals).sum(dim=-1) + 1e-12
        sc = num / den
    g_t = (
        gate
        if gate is not None
        else torch.zeros(sc.shape, device=sc.device, dtype=torch.uint8)
    )
    sc_u16 = pack_scale_gate_u16(sc, g_t)
    sc_bytes = sc_u16.contiguous().view(torch.uint8).reshape(*sc.shape, 2)
    return packed, sc_bytes


def _compute_full_subblock_dc(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_sub4d: torch.Tensor,
    block_size: int,
    sub_blk: int,
    preset: ManifoldPreset,
    sink_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP16 rotated DC means `(k_mu, v_mu)` for all complete sub-blocks."""
    N, Hk, D = k_rot.shape
    dev = k_rot.device
    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    n_sub = block_size // sub_blk
    k_out = k_rot.float()
    v_out = v_rot.float()
    k_gate = torch.zeros((N, Hk), device=dev, dtype=torch.uint8)
    v_gate = torch.zeros((N, Hk), device=dev, dtype=torch.uint8)
    sm = slot_mapping.to(torch.int64)
    valid = (sm >= 0) & (sm < kv_sub4d.shape[0] * block_size)
    if not valid.any():
        return k_out, v_out, k_gate, v_gate
    idx = valid.nonzero(as_tuple=False).squeeze(-1)
    sm_v = sm[idx]
    sub_id = sm_v // sub_blk
    uniq, inv, counts = torch.unique(sub_id, return_inverse=True, return_counts=True)
    full_u = (counts == sub_blk).nonzero(as_tuple=False).squeeze(-1)
    kmu0, kmu1 = layout["k_mu"]
    vmu0, vmu1 = layout["v_mu"]

    partial_u = (counts < sub_blk).nonzero(as_tuple=False).squeeze(-1)
    if partial_u.numel() > 0:
        p_subs = uniq[partial_u]
        p_blks = p_subs // n_sub
        p_sibs = p_subs % n_sub
        kv_sub4d[p_blks, p_sibs, :, kmu0:kmu1] = 0
        kv_sub4d[p_blks, p_sibs, :, vmu0:vmu1] = 0

    if full_u.numel() == 0:
        return k_out, v_out, k_gate, v_gate

    for u_i in full_u.tolist():
        tok_pos = idx[inv == u_i]
        kr = k_out[tok_pos]
        vr = v_out[tok_pos]
        if sink_mask is not None:
            m = (~sink_mask[tok_pos].to(torch.bool)).unsqueeze(-1).unsqueeze(-1)
        else:
            kn = kr.square().sum(dim=-1).sqrt()
            m = (
                kn <= 3.0 * kn.median(dim=0, keepdim=True).values.clamp_min(1e-6)
            ).unsqueeze(-1)
        cnt = m.float().sum(dim=0).clamp_min(1.0)
        km = (
            torch.nan_to_num(
                torch.where(m, kr, 0.0).sum(dim=0) / cnt,
                nan=0.0,
                posinf=65504.0,
                neginf=-65504.0,
            )
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        vm = (
            torch.nan_to_num(
                torch.where(m, vr, 0.0).sum(dim=0) / cnt,
                nan=0.0,
                posinf=65504.0,
                neginf=-65504.0,
            )
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        sid = int(uniq[u_i].item())
        blk, sib = sid // n_sub, sid % n_sub
        kv_sub4d[blk, sib, :, kmu0:kmu1] = km.contiguous().view(torch.uint8)
        kv_sub4d[blk, sib, :, vmu0:vmu1] = vm.contiguous().view(torch.uint8)
        kd = kr - km.float().unsqueeze(0)
        vd = vr - vm.float().unsqueeze(0)
        gk = (kd.square().sum(dim=-1) < kr.square().sum(dim=-1)).to(torch.uint8)
        gv = (vd.square().sum(dim=-1) < vr.square().sum(dim=-1)).to(torch.uint8)
        k_out[tok_pos] = torch.where(gk.unsqueeze(-1).bool(), kd, kr)
        v_out[tok_pos] = torch.where(gv.unsqueeze(-1).bool(), vd, vr)
        k_gate[tok_pos] = gk
        v_gate[tok_pos] = gv
    return k_out, v_out, k_gate, v_gate


def _launch_planar_store(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_gate: torch.Tensor | None,
    v_gate: torch.Tensor | None,
    kv_sub4d: torch.Tensor,
    sm: torch.Tensor,
    block_size: int,
    sub_blk: int,
    preset: ManifoldPreset,
) -> None:
    N, Hk, D = k_in.shape
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, k_in.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, k_in.device)
    has_g = k_gate is not None and v_gate is not None
    kg = k_gate if (has_g and k_gate is not None) else sm
    vg = v_gate if (has_g and v_gate is not None) else sm
    _manifold_store_planar_kernel[(N, Hk)](
        k_in,
        v_in,
        kg,
        vg,
        kv_sub4d,
        sm,
        cb_k,
        thr_k,
        cb_v,
        thr_v,
        k_in.stride(0),
        k_in.stride(1),
        v_in.stride(0),
        v_in.stride(1),
        kg.stride(0) if has_g else 0,
        kg.stride(1) if has_g else 0,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        HAS_GATES=has_g,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        num_warps=2 if D <= 128 else 4,
    )


def manifold_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_mat: torch.Tensor | None = None,
    sink_mask: torch.Tensor | None = None,
    sink_token_mask: torch.Tensor | None = None,
    contig_sub_ids: torch.Tensor | None = None,
    return_rotated: bool = False,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Rotate, center (per sub-block FP16 DC + 0-byte sign-bit gate), quantize, and
    pack K/V into the planar ManifoldKV paged cache."""
    if sink_mask is None and sink_token_mask is not None:
        sink_mask = sink_token_mask
    N, Hk, D = key.shape
    if N == 0:
        return (key, value) if return_rotated else None

    _, block_size, _, slot_bytes = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    has_dc = subblock_has_dc_space(D, preset, sub_blk, slot_bytes)
    dev = key.device
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    work_dtype = torch.float32
    key_eff = (
        subtract_fast_carrier_post_rope(key, positions, dual_band_carrier).to(key.dtype)  # type: ignore[arg-type]
        if (is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    n_sub = block_size // sub_blk
    can_triton = (
        HAVE_TRITON
        and on_gpu
        and has_dc
        and (D & (D - 1)) == 0
        and (sub_blk & (sub_blk - 1)) == 0
    )

    if can_triton:
        # Fast fused sub-block DC + quant + optional online Value-coherence c_b*
        if contig_sub_ids is not None and contig_sub_ids.numel() > 0:
            m_fast = int(contig_sub_ids.numel())
            n_full = m_fast * sub_blk
            tok_starts = (
                torch.arange(m_fast, device=dev, dtype=torch.int64) * sub_blk
            )
            cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, dev)
            cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, dev)
            cb_v_unp = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, dev)
            sm_u8 = (
                sink_mask.to(device=dev, dtype=torch.uint8).contiguous()
                if sink_mask is not None
                else tok_starts
            )
            _manifold_store_fused_subblock_kernel[(m_fast, Hk)](
                k_rot,
                v_rot,
                kv_sub4d,
                contig_sub_ids.to(device=dev, dtype=torch.int64).contiguous(),
                tok_starts,
                sm_u8,
                cb_k,
                thr_k,
                cb_v,
                thr_v,
                cb_v_unp,
                k_rot.stride(0),
                k_rot.stride(1),
                v_rot.stride(0),
                v_rot.stride(1),
                kv_sub4d.stride(0),
                kv_sub4d.stride(1),
                kv_sub4d.stride(2),
                N_SUB=n_sub,
                SUB_BLK=sub_blk,
                HEAD_DIM=D,
                K_BITS=preset.k_bits,
                V_BITS=preset.v_bits,
                V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                HAS_SINK_MASK=sink_mask is not None,
                IS_S4D_K=preset.is_s4d_k,
                IS_S4D_V=preset.is_s4d_v,
                V_USE_COHERENCE=preset.v_use_coherence,
                num_warps=4,
            )
            if n_full < N:
                _launch_planar_store(
                    k_rot[n_full:].contiguous(),
                    v_rot[n_full:].contiguous(),
                    None,
                    None,
                    kv_sub4d,
                    sm[n_full:].contiguous(),
                    block_size,
                    sub_blk,
                    preset,
                )
            return (k_rot, v_rot) if return_rotated else None

        # Detect contiguous full sub-blocks automatically when N >= sub_blk
        if N >= sub_blk:
            m_fast = N // sub_blk
            n_full = m_fast * sub_blk
            sm_2d = sm[:n_full].view(m_fast, sub_blk)
            first = sm_2d[:, 0]
            ar = torch.arange(sub_blk, device=dev, dtype=torch.int64)
            is_contig = (
                (first >= 0)
                & (first < kv_cache.shape[0] * block_size)
                & ((first % sub_blk) == 0)
                & ((sm_2d - first.unsqueeze(1)) == ar.unsqueeze(0)).all(dim=1)
            )
            if bool(is_contig.all()):
                sub_ids = (first // sub_blk).contiguous()
                tok_starts = (
                    torch.arange(m_fast, device=dev, dtype=torch.int64) * sub_blk
                )
                cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, dev)
                cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, dev)
                cb_v_unp = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, dev)
                sm_u8 = (
                    sink_mask.to(device=dev, dtype=torch.uint8).contiguous()
                    if sink_mask is not None
                    else tok_starts
                )
                _manifold_store_fused_subblock_kernel[(m_fast, Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sub_ids,
                    tok_starts,
                    sm_u8,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    cb_v_unp,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    N_SUB=n_sub,
                    SUB_BLK=sub_blk,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    HAS_SINK_MASK=sink_mask is not None,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    V_USE_COHERENCE=preset.v_use_coherence,
                    num_warps=4,
                )
                if n_full < N:
                    _launch_planar_store(
                        k_rot[n_full:].contiguous(),
                        v_rot[n_full:].contiguous(),
                        None,
                        None,
                        kv_sub4d,
                        sm[n_full:].contiguous(),
                        block_size,
                        sub_blk,
                        preset,
                    )
                return (k_rot, v_rot) if return_rotated else None

        # General scatter/partial path
        if N >= sub_blk:
            k_in, v_in, k_g, v_g = _compute_full_subblock_dc(
                k_rot, v_rot, sm, kv_sub4d, block_size, sub_blk, preset, sink_mask
            )
            _launch_planar_store(
                k_in.contiguous(),
                v_in.contiguous(),
                k_g.contiguous(),
                v_g.contiguous(),
                kv_sub4d,
                sm,
                block_size,
                sub_blk,
                preset,
            )
        else:
            _launch_planar_store(
                k_rot.contiguous(),
                v_rot.contiguous(),
                None,
                None,
                kv_sub4d,
                sm,
                block_size,
                sub_blk,
                preset,
            )
        return (k_rot, v_rot) if return_rotated else None

    # Exact PyTorch CPU / fallback path
    k_in, v_in, k_g, v_g = _compute_full_subblock_dc(
        k_rot, v_rot, sm, kv_sub4d, block_size, sub_blk, preset, sink_mask
    )
    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_in, preset.k_bits, preset, gate=k_g, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_in, preset.v_bits, preset, gate=v_g, is_value=True
    )
    # Apply online Value-coherence c_b* on complete sub-blocks when enabled on CPU
    if preset.v_use_coherence and N >= sub_blk:
        valid_m = (sm >= 0) & (sm < kv_cache.shape[0] * block_size)
        if valid_m.any():
            idx = valid_m.nonzero(as_tuple=False).squeeze(-1)
            uniq, inv, counts = torch.unique(
                sm[idx] // sub_blk, return_inverse=True, return_counts=True
            )
            for u_i in (counts == sub_blk).nonzero(as_tuple=False).squeeze(-1).tolist():
                tok_pos = idx[inv == u_i]
                if preset.is_s4d_v:
                    vq = s4d_decode_4d(v_codes[tok_pos])
                else:
                    cb_v = get_lloyd_max_codebook(preset.v_bits, dev)[0]
                    vq = cb_v[unpack_bits(v_codes[tok_pos], preset.v_bits, D)]
                v_sc_u16 = (
                    v_sc_b[tok_pos].contiguous().view(torch.uint16).squeeze(-1)
                )
                v_sc, v_gt = unpack_scale_gate_u16(v_sc_u16)
                c_star = compute_online_v_coherence_scale(
                    v_in[tok_pos], vq * v_sc.unsqueeze(-1)
                )
                new_u16 = pack_scale_gate_u16(v_sc * c_star.unsqueeze(0), v_gt)
                v_sc_b[tok_pos] = (
                    new_u16.contiguous().view(torch.uint8).reshape(sub_blk, Hk, 2)
                )

    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    valid = (sm >= 0) & (sm < kv_cache.shape[0] * block_size)
    if valid.any():
        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        sm_v = sm[idx]
        blks = sm_v // block_size
        rem = sm_v % block_size
        sibs = rem // sub_blk
        offs = rem % sub_blk
        for i in range(idx.numel()):
            ti = int(idx[i].item())
            b, s, o = int(blks[i].item()), int(sibs[i].item()), int(offs[i].item())
            kv_sub4d[b, s, :, k0 + o * kp : k0 + (o + 1) * kp] = k_codes[ti]
            kv_sub4d[b, s, :, v0 + o * vp : v0 + (o + 1) * vp] = v_codes[ti]
            kv_sub4d[b, s, :, ksc0 + o * 2 : ksc0 + (o + 1) * 2] = k_sc_b[ti]
            kv_sub4d[b, s, :, vsc0 + o * 2 : vsc0 + (o + 1) * 2] = v_sc_b[ti]
    return (k_rot, v_rot) if return_rotated else None


def _dequant_planar_subblock(
    raw_sub: torch.Tensor,  # (..., Hk, sub_bytes) uint8
    head_dim: int,
    preset: ManifoldPreset,
    sub_blk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize planar sub-blocks `(..., Hk, sub_bytes)` -> `(..., sub_blk, Hk, D)`
    in rotated float32 space."""
    *lead, Hk, _ = raw_sub.shape
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    k_raw = raw_sub[..., layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        *lead, Hk, sub_blk, kp
    )
    v_raw = raw_sub[..., layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        *lead, Hk, sub_blk, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, raw_sub.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, raw_sub.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]

    k_sc, g_k = unpack_scale_gate_u16(
        raw_sub[..., layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(*lead, Hk, sub_blk)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw_sub[..., layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(*lead, Hk, sub_blk)
    )
    k_mu = (
        raw_sub[..., layout["k_mu"][0] : layout["k_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    v_mu = (
        raw_sub[..., layout["v_mu"][0] : layout["v_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    k_rot = k_q * k_sc.unsqueeze(-1) + torch.where(
        g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(-2), 0.0
    )
    v_rot = v_q * v_sc.unsqueeze(-1) + torch.where(
        g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(-2), 0.0
    )
    return k_rot.transpose(-3, -2).contiguous(), v_rot.transpose(-3, -2).contiguous()


def manifold_dequant_slots(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    out_dtype: torch.dtype = torch.float32,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize arbitrary `slots` (`[N]` int64) from planar ManifoldKV `kv_cache`."""
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    sm = slots.to(torch.int64)
    blks = sm // block_size
    rem = sm % block_size
    sibs = rem // sub_blk
    offs = rem % sub_blk
    N = sm.numel()
    k_rot = torch.empty((N, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
    v_rot = torch.empty((N, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
    uniq_sub, inv = torch.unique(
        blks * (block_size // sub_blk) + sibs, return_inverse=True
    )
    n_sub = block_size // sub_blk
    u_blks = uniq_sub // n_sub
    u_sibs = uniq_sub % n_sub
    k_sub, v_sub = _dequant_planar_subblock(
        kv_sub4d[u_blks, u_sibs], head_dim, preset, sub_blk
    )
    k_rot = k_sub[inv, offs]
    v_rot = v_sub[inv, offs]
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = cast_r_t(R_mat, kv_cache.device, torch.float32)
    return torch.matmul(k_rot, R_T).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dequantize all sequences in a batch to lists of `(L_b, Hk, D)` tensors."""
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    R_T = cast_r_t(R_mat, kv_cache.device, torch.float32)
    ks_out: list[torch.Tensor] = []
    vs_out: list[torch.Tensor] = []
    for b in range(int(seq_lens.shape[0])):
        L = int(seq_lens[b].item())
        if L <= 0:
            e = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
            ks_out.append(e)
            vs_out.append(e.clone())
            continue
        n_blks = (L + block_size - 1) // block_size
        blks = block_table[b, :n_blks].to(torch.int64)
        raw = kv_sub4d[blks]  # (n_blks, n_sub, Hk, sub_bytes)
        kr, vr = _dequant_planar_subblock(raw, head_dim, preset, sub_blk)
        kr = kr.reshape(n_blks * n_sub * sub_blk, Hk, head_dim)[:L].contiguous()
        vr = vr.reshape(n_blks * n_sub * sub_blk, Hk, head_dim)[:L].contiguous()
        if sink_k is not None and sink_v is not None and blk_to_sink is not None:
            blk0 = int(blks[0].item())
            if 0 <= blk0 < blk_to_sink.numel():
                s_slot = int(blk_to_sink[blk0].item())
                if 0 <= s_slot < sink_k.shape[0]:
                    ns = min(NUM_EXACT_SINKS, L)
                    kr[:ns] = sink_k[s_slot, :ns].float()
                    vr[:ns] = sink_v[s_slot, :ns].float()
        if rotated_space:
            ks_out.append(kr.to(out_dtype))
            vs_out.append(vr.to(out_dtype))
        else:
            ks_out.append(torch.matmul(kr, R_T).to(out_dtype))
            vs_out.append(torch.matmul(vr, R_T).to(out_dtype))
    return ks_out, vs_out


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_slot: int | None = None,
    start_pos: int = 0,
    anchor_dc_slab: torch.Tensor | None = None,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> None:
    """Unpack `[start_pos, start_pos + kv_len)` into rotated BF16 `(k_out, v_out)`."""
    if kv_len <= 0:
        return
    if anchor_dc_slab is not None:
        kr, vr = manifold_anchor_page_dequant_slice(
            kv_cache=kv_cache,
            block_table_row=block_table_row,
            start_pos=start_pos,
            end_pos=start_pos + kv_len,
            head_dim=head_dim,
            R_mat=torch.eye(head_dim, device=kv_cache.device),
            preset=preset,
            anchor_dc_slab=anchor_dc_slab,
            out_dtype=k_out.dtype,
            sink_k=sink_k,
            sink_v=sink_v,
            blk_to_sink=blk_to_sink,
            rotated_space=True,
            macro_period=macro_period,
        )
        k_out[:kv_len].copy_(kr)
        v_out[:kv_len].copy_(vr)
        return

    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    end_pos = start_pos + kv_len
    first_sub = start_pos // sub_blk
    last_sub = (end_pos + sub_blk - 1) // sub_blk
    n_subs = last_sub - first_sub
    on_gpu = kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (head_dim & (head_dim - 1)) == 0:
        bt = (
            block_table_row
            if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
            else block_table_row.to(torch.int32).contiguous()
        )
        cb_k = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, kv_cache.device)
        cb_v = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, kv_cache.device)
        _manifold_unpack_paged_planar_kernel[(n_subs, Hk)](
            kv_sub4d,
            bt,
            cb_k,
            cb_v,
            k_out,
            v_out,
            int(start_pos),
            int(end_pos),
            int(first_sub),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=head_dim,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            num_warps=4,
        )
    else:
        n_sub = block_size // sub_blk
        subs = torch.arange(first_sub, last_sub, device=kv_cache.device)
        blks = block_table_row[(subs * sub_blk) // block_size].to(torch.int64)
        sibs = subs % n_sub
        kr, vr = _dequant_planar_subblock(
            kv_sub4d[blks, sibs], head_dim, preset, sub_blk
        )
        lo = start_pos - first_sub * sub_blk
        k_out[:kv_len].copy_(kr.reshape(-1, Hk, head_dim)[lo : lo + kv_len].to(k_out.dtype))
        v_out[:kv_len].copy_(vr.reshape(-1, Hk, head_dim)[lo : lo + kv_len].to(v_out.dtype))

    if start_pos < NUM_EXACT_SINKS and sink_k is not None and sink_v is not None:
        s_sl = sink_slot
        if s_sl is None and blk_to_sink is not None and block_table_row.numel() > 0:
            blk0 = int(block_table_row[0].item())
            s_sl = (
                int(blk_to_sink[blk0].item())
                if 0 <= blk0 < blk_to_sink.numel()
                else -1
            )
        if s_sl is not None and 0 <= s_sl < sink_k.shape[0]:
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_out[:ns].copy_(sink_k[s_sl, start_pos:s_hi].to(k_out.dtype))
                v_out[:ns].copy_(sink_v[s_sl, start_pos:s_hi].to(v_out.dtype))


def manifold_online_softmax_merge(
    out_acc: torch.Tensor,
    lse_acc: torch.Tensor,
    o_j: torch.Tensor,
    lse_j: torch.Tensor,
    *,
    is_first: bool = False,
) -> None:
    """In-place online-softmax LSE merge of `(o_j, lse_j)` into `(out_acc, lse_acc)`.

    `out_acc` and `o_j` have shape `(q_len, Hq, D)` (`stride(-1) == 1`).
    `lse_acc` has shape `(q_len, Hq)`. `lse_j` has shape `(q_len, Hq)` or `(Hq, q_len)`.
    """
    q_len, Hq, D = out_acc.shape
    if q_len <= 0:
        return
    lj = lse_j
    if lj.ndim == 3 and lj.shape[0] == 1:
        lj = lj[0]
    lj_qh_transpose = lj.shape == (Hq, q_len) and (Hq != q_len or lj.stride(0) > lj.stride(1))
    on_gpu = out_acc.is_cuda or getattr(out_acc, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and out_acc.stride(-1) == 1
        and o_j.stride(-1) == 1
    ):
        q_blk = 16 if D <= 128 else 8
        s_lj_q = lj.stride(1) if lj_qh_transpose else lj.stride(0)
        s_lj_h = lj.stride(0) if lj_qh_transpose else lj.stride(1)
        _manifold_online_softmax_merge_kernel[(triton.cdiv(q_len, q_blk), Hq)](
            out_acc,
            lse_acc,
            o_j,
            lj,
            out_acc.stride(0),
            out_acc.stride(1),
            lse_acc.stride(0),
            lse_acc.stride(1),
            o_j.stride(0),
            o_j.stride(1),
            s_lj_q,
            s_lj_h,
            q_len,
            HEAD_DIM=D,
            Q_BLK=q_blk,
            IS_FIRST=is_first,
            num_warps=4,
        )
        return

    lj_f = lj.float().transpose(0, 1) if lj_qh_transpose else lj.float()
    oj_f = o_j.float()
    if is_first:
        out_acc.copy_(oj_f)
        lse_acc.copy_(lj_f)
        return
    m_new = torch.maximum(lse_acc, lj_f)
    fin = torch.isfinite(m_new)
    w_old = torch.where(fin, torch.exp(lse_acc - m_new), torch.zeros_like(m_new))
    w_new = torch.where(fin, torch.exp(lj_f - m_new), torch.zeros_like(m_new))
    denom = w_old + w_new
    out_acc.copy_(
        (out_acc * w_old.unsqueeze(-1) + oj_f * w_new.unsqueeze(-1))
        / denom.clamp_min(1e-12).unsqueeze(-1)
    )
    lse_acc.copy_(torch.where(fin, m_new + torch.log(denom.clamp_min(1e-38)), m_new))


# ---------------------------------------------------------------------------
# ManifoldKV v4/v5: APC-Safe P=16, M=4 Causal Anchor-Page Store & Dequant
# ---------------------------------------------------------------------------


def _anchor_page_encode_rotated(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> None:
    N, Hk, D = k_rot.shape
    if N <= 0:
        return
    page_size = kv_cache.shape[1]
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]

    cur = 0
    while cur < N:
        abs_pos = start_pos + cur
        blk_idx = abs_pos // page_size
        off_in_page = abs_pos % page_size
        take = min(N - cur, page_size - off_in_page)
        if blk_idx >= block_table_row.shape[0]:
            break
        phys_blk = int(block_table_row[blk_idx].item())
        anc_idx = (blk_idx // macro_period) * macro_period
        phys_anc = int(block_table_row[anc_idx].item())
        if (
            phys_blk < 0
            or phys_blk >= kv_cache.shape[0]
            or phys_anc < 0
            or phys_anc >= anchor_dc_slab.shape[0]
        ):
            break
        kf = k_rot[cur : cur + take].float()
        vf = v_rot[cur : cur + take].float()

        if (blk_idx % macro_period) == 0 and off_in_page == 0 and take == page_size:
            k_src = kf[NUM_EXACT_SINKS:] if (blk_idx == 0 and page_size > NUM_EXACT_SINKS) else kf
            v_src = vf[NUM_EXACT_SINKS:] if (blk_idx == 0 and page_size > NUM_EXACT_SINKS) else vf
            k_mu = (
                torch.nan_to_num(k_src.mean(dim=0), nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(torch.float16)
            )
            v_mu = (
                torch.nan_to_num(v_src.mean(dim=0), nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(torch.float16)
            )
            anchor_dc_slab[phys_anc, :, 0, :].copy_(k_mu)
            anchor_dc_slab[phys_anc, :, 1, :].copy_(v_mu)

        k_mu_f = anchor_dc_slab[phys_anc, :, 0, :].float()
        v_mu_f = anchor_dc_slab[phys_anc, :, 1, :].float()
        kd = kf - k_mu_f.unsqueeze(0)
        vd = vf - v_mu_f.unsqueeze(0)
        gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
        gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
        k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf)
        v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf)
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
            k_res, preset.k_bits, preset, gate=gk, is_value=False
        )
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
            v_res, preset.v_bits, preset, gate=gv, is_value=True
        )
        ot_s, ot_e = off_in_page, off_in_page + take
        kv_sub4d[phys_blk, 0, :, k0 + ot_s * kp : k0 + ot_e * kp] = (
            k_codes.transpose(0, 1).reshape(Hk, take * kp)
        )
        kv_sub4d[phys_blk, 0, :, v0 + ot_s * vp : v0 + ot_e * vp] = (
            v_codes.transpose(0, 1).reshape(Hk, take * vp)
        )
        kv_sub4d[phys_blk, 0, :, ksc0 + ot_s * 2 : ksc0 + ot_e * 2] = (
            k_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        kv_sub4d[phys_blk, 0, :, vsc0 + ot_s * 2 : vsc0 + ot_e * 2] = (
            v_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        cur += take


def manifold_anchor_page_store_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    block_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    q_len: int = 1,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-host-sync GPU batch store for `P=16` Causal Anchor-Page decode."""
    N, Hk, D = key.shape
    if N <= 0:
        return key, value
    num_blocks, page_size, _, _ = kv_cache.shape
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        subtract_fast_carrier_post_rope(key, positions, dual_band_carrier).to(key.dtype)  # type: ignore[arg-type]
        if (is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        adc = (
            anchor_dc_slab
            if anchor_dc_slab.is_contiguous()
            else anchor_dc_slab.contiguous()
        )
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        use_pa = (block_table is None) or (seq_lens is None)
        if use_pa:
            assert phys_ancs is not None
            pa_p = (
                phys_ancs
                if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
                else phys_ancs.to(torch.int64).contiguous()
            )
            bt_p, sl_p = pa_p, pa_p
            bt_stride0, max_bt_cols = 1, 1
        else:
            assert block_table is not None and seq_lens is not None
            bt_p = (
                block_table
                if block_table.dtype == torch.int32 and block_table.is_contiguous()
                else block_table.to(torch.int32).contiguous()
            )
            sl_p = (
                seq_lens
                if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
                else seq_lens.to(torch.int32).contiguous()
            )
            pa_p = sl_p
            bt_stride0 = bt_p.stride(0)
            max_bt_cols = int(bt_p.shape[1])
        _manifold_anchor_store_planar_kernel[(int(sm.shape[0]), Hk)](
            k_rot,
            v_rot,
            kv_sub4d,
            sm,
            bt_p,
            sl_p,
            pa_p,
            adc,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            int(num_blocks),
            int(adc.shape[0]),
            max_bt_cols,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            bt_stride0,
            adc.stride(0),
            adc.stride(1),
            adc.stride(2),
            BLOCK_SIZE=page_size,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            Q_LEN=max(1, int(q_len)),
            ANCHOR_MACRO_MASK=max(0, int(macro_period) - 1),
            USE_PHYS_ANCS=use_pa,
            num_warps=2 if D <= 128 else 4,
        )
        return k_rot, v_rot

    if phys_ancs is None:
        assert block_table is not None and seq_lens is not None
        B_fb = int(seq_lens.shape[0])
        ql_fb = max(1, int(q_len))
        q_offs = torch.arange(ql_fb, device=key.device, dtype=torch.int64)
        pos_2d = (seq_lens.to(torch.int64)[:, None] - ql_fb + q_offs[None, :]).clamp_min(0)
        anc_lp = (((pos_2d // page_size) // macro_period) * macro_period).clamp(
            0, block_table.shape[1] - 1
        )
        phys_ancs = block_table[:B_fb].gather(1, anc_lp).reshape(-1)[:N]

    valid = (sm >= 0) & (sm < num_blocks * page_size)
    idx = valid.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return k_rot, v_rot
    sm_v = sm.index_select(0, idx)
    pa_v = phys_ancs.index_select(0, idx).to(torch.int64).clamp(
        0, anchor_dc_slab.shape[0] - 1
    )
    kf = k_rot.index_select(0, idx).float()
    vf = v_rot.index_select(0, idx).float()
    phys_blks = sm_v // page_size
    offs = sm_v % page_size
    anc_dc = anchor_dc_slab.index_select(0, pa_v)
    kd = kf - anc_dc[:, :, 0, :].float()
    vd = vf - anc_dc[:, :, 1, :].float()
    gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
    k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf).contiguous()
    v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf).contiguous()
    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_res, preset.k_bits, preset, gate=gk, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_res, preset.v_bits, preset, gate=gv, is_value=True
    )
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    kv_sub4d[:, 0, :, k0 : k0 + page_size * kp].view(num_blocks, Hk, page_size, kp)[
        phys_blks, :, offs
    ] = k_codes
    kv_sub4d[:, 0, :, v0 : v0 + page_size * vp].view(num_blocks, Hk, page_size, vp)[
        phys_blks, :, offs
    ] = v_codes
    kv_sub4d[:, 0, :, ksc0 : ksc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)[
        phys_blks, :, offs
    ] = k_sc_b
    kv_sub4d[:, 0, :, vsc0 : vsc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)[
        phys_blks, :, offs
    ] = v_sc_b
    return k_rot, v_rot


def manifold_anchor_page_store_prefill_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor,
    full_anc_starts: torch.Tensor | None,
    full_anc_phys: torch.Tensor | None,
    full_anc_skip4: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU batched prefill store for `P=16` Causal Anchor-Pages."""
    N, Hk, D = key.shape
    if N <= 0:
        return key, value
    num_blocks, page_size, _, _ = kv_cache.shape
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        subtract_fast_carrier_post_rope(key, positions, dual_band_carrier).to(key.dtype)  # type: ignore[arg-type]
        if (is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    if (
        full_anc_starts is not None
        and full_anc_phys is not None
        and full_anc_starts.numel() > 0
    ):
        A = int(full_anc_starts.shape[0])
        offs_p = torch.arange(page_size, device=key.device, dtype=torch.int64)
        idx_2d = full_anc_starts.unsqueeze(1) + offs_p.unsqueeze(0)
        k_anc = k_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
        v_anc = v_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
        if (
            full_anc_skip4 is not None
            and page_size > NUM_EXACT_SINKS
            and bool(full_anc_skip4.any())
        ):
            tok_mask = torch.ones((A, page_size), device=key.device, dtype=torch.float32)
            tok_mask[:, :NUM_EXACT_SINKS] = torch.where(
                full_anc_skip4.unsqueeze(1),
                torch.zeros((A, NUM_EXACT_SINKS), device=key.device, dtype=torch.float32),
                torch.ones((A, NUM_EXACT_SINKS), device=key.device, dtype=torch.float32),
            )
            denom = tok_mask.sum(dim=1).clamp_min(1.0).view(A, 1, 1)
            w = tok_mask.view(A, page_size, 1, 1)
            k_mu = (k_anc * w).sum(dim=1) / denom
            v_mu = (v_anc * w).sum(dim=1) / denom
        else:
            k_mu = k_anc.mean(dim=1)
            v_mu = v_anc.mean(dim=1)
        k_mu_f16 = (
            torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        v_mu_f16 = (
            torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        anchor_dc_slab.index_copy_(0, full_anc_phys, torch.stack([k_mu_f16, v_mu_f16], dim=2))

    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        adc = (
            anchor_dc_slab
            if anchor_dc_slab.is_contiguous()
            else anchor_dc_slab.contiguous()
        )
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        pa_p = (
            phys_ancs
            if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
            else phys_ancs.to(torch.int64).contiguous()
        )
        _manifold_anchor_store_planar_kernel[(int(sm.shape[0]), Hk)](
            k_rot,
            v_rot,
            kv_sub4d,
            sm,
            pa_p,
            pa_p,
            pa_p,
            adc,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            int(num_blocks),
            int(adc.shape[0]),
            1,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            1,
            adc.stride(0),
            adc.stride(1),
            adc.stride(2),
            BLOCK_SIZE=page_size,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            Q_LEN=1,
            ANCHOR_MACRO_MASK=max(0, ANCHOR_MACRO_PERIOD - 1),
            USE_PHYS_ANCS=True,
            num_warps=2 if D <= 128 else 4,
        )
        return k_rot, v_rot

    return manifold_anchor_page_store_batch(
        key=key,
        value=value,
        kv_cache=kv_cache,
        slot_mapping=sm,
        phys_ancs=phys_ancs,
        R_mat=R_mat,
        preset=preset,
        anchor_dc_slab=anchor_dc_slab,
        R_k_mat=R_k_mat,
        dual_band_carrier=dual_band_carrier,
        positions=positions,
        absorbed_rv=absorbed_rv,
    )


def manifold_anchor_page_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """APC-safe `P=16` Causal Anchor-Page store (`M=4` macro-period = 64 tokens)."""
    if key.shape[0] == 0:
        return key, value
    key_eff = key
    if is_dual_band_active(dual_band_carrier):
        pos = torch.arange(
            int(start_pos) + int(pos_offset),
            int(start_pos) + int(pos_offset) + key.shape[0],
            device=key.device,
            dtype=torch.int64,
        )
        key_eff = subtract_fast_carrier_post_rope(key, pos, dual_band_carrier).to(key.dtype)  # type: ignore[arg-type]
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    _anchor_page_encode_rotated(
        k_rot,
        v_rot,
        kv_cache,
        block_table_row,
        start_pos,
        preset,
        anchor_dc_slab,
        macro_period=macro_period,
    )
    return k_rot, v_rot


def manifold_anchor_page_dequant_slice(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    end_pos: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize bounded slice `[start_pos, end_pos)` of a `P=16` Causal Anchor-Page
    sequence using `anchor_dc_slab`."""
    _, page_size, Hk, _ = kv_cache.shape
    start_pos = max(0, int(start_pos))
    end_pos = max(start_pos, int(end_pos))
    n_tok = end_pos - start_pos
    if n_tok <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    first_page = start_pos // page_size
    last_page = (end_pos + page_size - 1) // page_size
    n_pages = last_page - first_page
    page_range = torch.arange(first_page, last_page, device=kv_cache.device)
    blks = block_table_row[page_range].long()
    anc_logical = (page_range // macro_period) * macro_period
    phys_ancs = block_table_row[anc_logical].long()
    raw = kv_sub4d[blks, 0]
    k_raw = raw[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        n_pages, Hk, page_size, kp
    )
    v_raw = raw[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        n_pages, Hk, page_size, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_cache.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    k_mu = anchor_dc_slab[phys_ancs, :, 0, :].float()
    v_mu = anchor_dc_slab[phys_ancs, :, 1, :].float()
    local_lo = start_pos - first_page * page_size
    local_hi = local_lo + n_tok
    k_rot = (
        (
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    v_rot = (
        (
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    if (
        start_pos < NUM_EXACT_SINKS
        and sink_k is not None
        and sink_v is not None
        and blk_to_sink is not None
        and block_table_row.numel() > 0
    ):
        blk0 = int(block_table_row[0].item())
        s_slot = (
            int(blk_to_sink[blk0].item()) if 0 <= blk0 < blk_to_sink.numel() else -1
        )
        if 0 <= s_slot < sink_k.shape[0]:
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_rot[:ns] = sink_k[s_slot, start_pos:s_hi].float()
                v_rot[:ns] = sink_v[s_slot, start_pos:s_hi].float()
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = cast_r_t(R_mat, kv_cache.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_anchor_page_dequant(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize `[0, kv_len)` of a `P=16` Causal Anchor-Page sequence."""
    return manifold_anchor_page_dequant_slice(
        kv_cache=kv_cache,
        block_table_row=block_table_row,
        start_pos=0,
        end_pos=kv_len,
        head_dim=head_dim,
        R_mat=R_mat,
        preset=preset,
        anchor_dc_slab=anchor_dc_slab,
        R_k_inv_mat=R_k_inv_mat,
        out_dtype=out_dtype,
        sink_k=sink_k,
        sink_v=sink_v,
        blk_to_sink=blk_to_sink,
        rotated_space=rotated_space,
        macro_period=macro_period,
    )
