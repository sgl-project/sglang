# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SM90 low-rank W=4 Tensor Core Triton kernel for read-only / ReplaySSM GDN verify."""

import triton
import triton.language as tl


def _select_sm90_lowrank_config(n: int, hv: int) -> tuple[int, int]:
    """Choose ``(BV, NV)`` for the SM90 W=4 low-rank verify kernel (V=128).

    ``BV=8`` halves register pressure (~234 -> ~128 regs/thread) so 16 single-warp
    CTAs fit per SM, while ``NV`` statically unrolls consecutive V-tiles per CTA
    to amortize Q/K L2-norm, 16 Gram/KQ reductions, and gate math.
    Keyed on ``n * hv`` so the schedule generalizes across HV=16/32/48.
    """
    nh = n * hv
    if nh >= 640:  # e.g. B>=20 @ HV=32, B>=14 @ HV=48
        return 8, 8
    if nh >= 384:  # e.g. B>=12 @ HV=32, B>=8 @ HV=48
        return 16, 4
    if nh >= 192:  # e.g. B>=6 @ HV=32, B>=4 @ HV=48
        return 8, 2
    return 16, 1


@triton.jit
def _lr_pack_b8(k0, k1, k2, k3, q0, q1, q2, q3, BK: tl.constexpr):
    jk = tl.reshape(tl.join(tl.join(k0, k1), tl.join(k2, k3)), (BK, 4))
    jq = tl.reshape(tl.join(tl.join(q0, q1), tl.join(q2, q3)), (BK, 4))
    return tl.reshape(tl.join(jk, jq), (BK, 8))


@triton.jit
def _lr_split_bf16(x):
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    return hi, lo


@triton.jit
def _lr_split_d8(d, BV: tl.constexpr):
    ev, od = tl.split(tl.reshape(d, (BV, 4, 2)))
    e0, e1 = tl.split(tl.reshape(ev, (BV, 2, 2)))
    o0, o1 = tl.split(tl.reshape(od, (BV, 2, 2)))
    k0, k1 = tl.split(tl.reshape(e0, (BV, 1, 2)))
    k2, k3 = tl.split(tl.reshape(e1, (BV, 1, 2)))
    q0, q1 = tl.split(tl.reshape(o0, (BV, 1, 2)))
    q2, q3 = tl.split(tl.reshape(o1, (BV, 1, 2)))
    return (
        tl.reshape(k0, (BV,)),
        tl.reshape(k1, (BV,)),
        tl.reshape(k2, (BV,)),
        tl.reshape(k3, (BV,)),
        tl.reshape(q0, (BV,)),
        tl.reshape(q1, (BV,)),
        tl.reshape(q2, (BV,)),
        tl.reshape(q3, (BV,)),
    )


@triton.jit
def _lr_softplus_gate(x, A_log, softplus_beta, softplus_threshold):
    beta_x = softplus_beta * x
    sp = tl.where(
        beta_x <= softplus_threshold,
        (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
        x,
    )
    return -tl.exp(A_log) * sp


@triton.jit(do_not_specialize=["total_tokens"])
def fused_sigmoid_gating_delta_rule_verify_lowrank_w4_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    stride_h0_source,
    cu_seqlens,
    replayssm_rawv,
    replayssm_rawk,
    replayssm_g,
    replayssm_beta,
    stride_rawv_slot,
    stride_rawk_slot,
    stride_g_slot,
    stride_beta_slot,
    ring_indices,
    scale,
    total_tokens,
    stride_a,
    stride_q,
    stride_k,
    stride_v,
    stride_b,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    CACHE_RING: tl.constexpr,
    SEPARATE_RING_INDEX: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    ROUND_BETA_TO_INPUT_DTYPE: tl.constexpr = False,
):
    """SM90 W=4 read-only GDN verify via low-rank algebra + 3-term bf16 hi/lo dots.

    For a 4-token verify window with ``disable_state_update=True``, all 8
    initial-state projections ``h0 @ [k0..k3, q0..q3]`` are evaluated in one
    read pass over the FP32 state using three BF16 tensor-core dots:
        h @ B ~= h_hi @ B_hi + h_hi @ B_lo + h_lo @ B_hi   (rel err ~ 2^-17)
    Gram/KQ inner products, gates, and low-rank recurrence stay in FP32, and
    ReplaySSM ring writes (rawv/rawk/g/beta) are bit-identical to the generic
    recurrent kernel.

    If a varlen batch contains a sequence whose length != 4, 0-length CUDA-graph
    padding entries are skipped cleanly and non-zero heterogeneous entries fall
    back in-kernel to the exact scalar recurrence with zero host sync.
    """
    i_vg = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)

    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, BK)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        if i_n == tl.num_programs(1) - 1:
            for rep_pad in tl.range(0, NV, num_stages=1):
                o_v_pad = (i_vg * NV + rep_pad) * BV + tl.arange(0, BV)
                for pad_tok in tl.range(eos, total_tokens, num_stages=1):
                    tl.store(o + (pad_tok * HV + i_hv) * V + o_v_pad, 0.0)
    else:
        bos = i_n.to(tl.int64) * 4
        seq_len = 4

    h0_slot = tl.load(h0_indices + i_n).to(tl.int64) if USE_INITIAL_STATE else -1
    if CACHE_RING:
        ring_slot = (
            tl.load(ring_indices + i_n).to(tl.int64)
            if SEPARATE_RING_INDEX
            else tl.load(h0_indices + i_n).to(tl.int64)
        )
    else:
        ring_slot = -1

    h_off = h0_slot * stride_h0_source + i_hv * K * V
    rv_off = ring_slot * stride_rawv_slot + i_hv * MAX_CACHE_LEN * V
    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    if seq_len == 4:
        # 1. Load Q/K for the 4 draft tokens, optionally write rawk to ring.
        p_q = q + bos * stride_q + i_h * K + o_k
        p_k = k + bos * stride_k + i_h * K + o_k
        kr0 = tl.load(p_k).to(tl.float32)
        kr1 = tl.load(p_k + stride_k).to(tl.float32)
        kr2 = tl.load(p_k + 2 * stride_k).to(tl.float32)
        kr3 = tl.load(p_k + 3 * stride_k).to(tl.float32)
        qr0 = tl.load(p_q).to(tl.float32)
        qr1 = tl.load(p_q + stride_q).to(tl.float32)
        qr2 = tl.load(p_q + 2 * stride_q).to(tl.float32)
        qr3 = tl.load(p_q + 3 * stride_q).to(tl.float32)

        if CACHE_RING:
            if ring_slot >= 0 and i_vg == 0:
                p_rk = (
                    replayssm_rawk
                    + ring_slot * stride_rawk_slot
                    + i_h * MAX_CACHE_LEN * K
                    + o_k
                )
                if MAX_CACHE_LEN > 0:
                    tl.store(p_rk, kr0.to(replayssm_rawk.dtype.element_ty))
                if MAX_CACHE_LEN > 1:
                    tl.store(p_rk + K, kr1.to(replayssm_rawk.dtype.element_ty))
                if MAX_CACHE_LEN > 2:
                    tl.store(p_rk + 2 * K, kr2.to(replayssm_rawk.dtype.element_ty))
                if MAX_CACHE_LEN > 3:
                    tl.store(p_rk + 3 * K, kr3.to(replayssm_rawk.dtype.element_ty))

        if USE_QK_L2NORM_IN_KERNEL:
            k0 = kr0 * (1.0 / tl.sqrt(tl.sum(kr0 * kr0) + 1e-6))
            k1 = kr1 * (1.0 / tl.sqrt(tl.sum(kr1 * kr1) + 1e-6))
            k2 = kr2 * (1.0 / tl.sqrt(tl.sum(kr2 * kr2) + 1e-6))
            k3 = kr3 * (1.0 / tl.sqrt(tl.sum(kr3 * kr3) + 1e-6))
            q0 = (qr0 * (1.0 / tl.sqrt(tl.sum(qr0 * qr0) + 1e-6))) * scale
            q1 = (qr1 * (1.0 / tl.sqrt(tl.sum(qr1 * qr1) + 1e-6))) * scale
            q2 = (qr2 * (1.0 / tl.sqrt(tl.sum(qr2 * qr2) + 1e-6))) * scale
            q3 = (qr3 * (1.0 / tl.sqrt(tl.sum(qr3 * qr3) + 1e-6))) * scale
        else:
            k0, k1, k2, k3 = kr0, kr1, kr2, kr3
            q0, q1, q2, q3 = qr0 * scale, qr1 * scale, qr2 * scale, qr3 * scale

        # 2. Exact FP32 Gram (k_i . k_j) and KQ (k_i . q_j) scalars + gates.
        G01, G02, G03 = tl.sum(k0 * k1), tl.sum(k0 * k2), tl.sum(k0 * k3)
        G12, G13, G23 = tl.sum(k1 * k2), tl.sum(k1 * k3), tl.sum(k2 * k3)
        KQ00, KQ01 = tl.sum(k0 * q0), tl.sum(k0 * q1)
        KQ02, KQ03 = tl.sum(k0 * q2), tl.sum(k0 * q3)
        KQ11, KQ12, KQ13 = tl.sum(k1 * q1), tl.sum(k1 * q2), tl.sum(k1 * q3)
        KQ22, KQ23, KQ33 = tl.sum(k2 * q2), tl.sum(k2 * q3), tl.sum(k3 * q3)

        p_a = a + bos * stride_a + i_hv
        p_b = b + bos * stride_b + i_hv
        g0 = _lr_softplus_gate(
            tl.load(p_a).to(tl.float32) + b_dt_bias,
            b_A_log,
            softplus_beta,
            softplus_threshold,
        )
        g1 = _lr_softplus_gate(
            tl.load(p_a + stride_a).to(tl.float32) + b_dt_bias,
            b_A_log,
            softplus_beta,
            softplus_threshold,
        )
        g2 = _lr_softplus_gate(
            tl.load(p_a + 2 * stride_a).to(tl.float32) + b_dt_bias,
            b_A_log,
            softplus_beta,
            softplus_threshold,
        )
        g3 = _lr_softplus_gate(
            tl.load(p_a + 3 * stride_a).to(tl.float32) + b_dt_bias,
            b_A_log,
            softplus_beta,
            softplus_threshold,
        )
        d0, d1, d2, d3 = tl.exp(g0), tl.exp(g1), tl.exp(g2), tl.exp(g3)

        bt0 = 1.0 / (1.0 + tl.exp(-tl.load(p_b).to(tl.float32)))
        bt1 = 1.0 / (1.0 + tl.exp(-tl.load(p_b + stride_b).to(tl.float32)))
        bt2 = 1.0 / (1.0 + tl.exp(-tl.load(p_b + 2 * stride_b).to(tl.float32)))
        bt3 = 1.0 / (1.0 + tl.exp(-tl.load(p_b + 3 * stride_b).to(tl.float32)))
        if ROUND_BETA_TO_INPUT_DTYPE:
            bt0 = bt0.to(b.dtype.element_ty).to(tl.float32)
            bt1 = bt1.to(b.dtype.element_ty).to(tl.float32)
            bt2 = bt2.to(b.dtype.element_ty).to(tl.float32)
            bt3 = bt3.to(b.dtype.element_ty).to(tl.float32)

        if CACHE_RING:
            if ring_slot >= 0 and i_vg == 0:
                p_g = replayssm_g + ring_slot * stride_g_slot + i_hv * MAX_CACHE_LEN
                p_bt = (
                    replayssm_beta + ring_slot * stride_beta_slot + i_hv * MAX_CACHE_LEN
                )
                if MAX_CACHE_LEN > 0:
                    tl.store(p_g, g0)
                    tl.store(p_bt, bt0)
                if MAX_CACHE_LEN > 1:
                    tl.store(p_g + 1, g1)
                    tl.store(p_bt + 1, bt1)
                if MAX_CACHE_LEN > 2:
                    tl.store(p_g + 2, g2)
                    tl.store(p_bt + 2, bt2)
                if MAX_CACHE_LEN > 3:
                    tl.store(p_g + 3, g3)
                    tl.store(p_bt + 3, bt3)

        P0 = d0
        P1 = P0 * d1
        P2 = P1 * d2
        P3 = P2 * d3
        a10, a21, a20 = d1, d2, d2 * d1
        a32, a31 = d3, d3 * d2
        a30 = a31 * d1

        # 3. Pack hi/lo BF16 split of [k0..k3, q0..q3] once for all NV V-tiles.
        k0h, k0l = _lr_split_bf16(k0)
        k1h, k1l = _lr_split_bf16(k1)
        k2h, k2l = _lr_split_bf16(k2)
        k3h, k3l = _lr_split_bf16(k3)
        q0h, q0l = _lr_split_bf16(q0)
        q1h, q1l = _lr_split_bf16(q1)
        q2h, q2l = _lr_split_bf16(q2)
        q3h, q3l = _lr_split_bf16(q3)
        Bh = _lr_pack_b8(k0h, k1h, k2h, k3h, q0h, q1h, q2h, q3h, BK)
        Bl = _lr_pack_b8(k0l, k1l, k2l, k3l, q0l, q1l, q2l, q3l, BK)

        # 4. Single state read per V-tile + 3-term Tensor Core dot + low-rank output.
        for rep in tl.static_range(0, NV):
            o_v = (i_vg * NV + rep) * BV + tl.arange(0, BV)
            if USE_INITIAL_STATE and h0_slot >= 0:
                p_h = h0_source + h_off + o_v[:, None] * K + o_k[None, :]
                h = tl.load(p_h, eviction_policy="evict_first").to(tl.float32)
            else:
                h = tl.zeros([BV, BK], dtype=tl.float32)
            hh, hl = _lr_split_bf16(h)
            D = tl.dot(hh, Bh) + tl.dot(hh, Bl) + tl.dot(hl, Bh)
            hk0, hk1, hk2, hk3, hq0, hq1, hq2, hq3 = _lr_split_d8(D, BV)

            p_v = v + bos * stride_v + i_hv * V + o_v
            p_o = o + (bos * HV + i_hv) * V + o_v
            v0 = tl.load(p_v).to(tl.float32)
            v1 = tl.load(p_v + stride_v).to(tl.float32)
            v2 = tl.load(p_v + 2 * stride_v).to(tl.float32)
            v3 = tl.load(p_v + 3 * stride_v).to(tl.float32)
            if CACHE_RING:
                if ring_slot >= 0:
                    p_rv = replayssm_rawv + rv_off + o_v
                    if MAX_CACHE_LEN > 0:
                        tl.store(p_rv, v0.to(replayssm_rawv.dtype.element_ty))
                    if MAX_CACHE_LEN > 1:
                        tl.store(p_rv + V, v1.to(replayssm_rawv.dtype.element_ty))
                    if MAX_CACHE_LEN > 2:
                        tl.store(p_rv + 2 * V, v2.to(replayssm_rawv.dtype.element_ty))
                    if MAX_CACHE_LEN > 3:
                        tl.store(p_rv + 3 * V, v3.to(replayssm_rawv.dtype.element_ty))

            u0 = bt0 * (v0 - P0 * hk0)
            u1 = bt1 * (v1 - P1 * hk1 - a10 * u0 * G01)
            u2 = bt2 * (v2 - P2 * hk2 - a20 * u0 * G02 - a21 * u1 * G12)
            u3 = bt3 * (
                v3 - P3 * hk3 - a30 * u0 * G03 - a31 * u1 * G13 - a32 * u2 * G23
            )
            o0 = P0 * hq0 + u0 * KQ00
            o1 = P1 * hq1 + a10 * u0 * KQ01 + u1 * KQ11
            o2 = P2 * hq2 + a20 * u0 * KQ02 + a21 * u1 * KQ12 + u2 * KQ22
            o3 = (
                P3 * hq3
                + a30 * u0 * KQ03
                + a31 * u1 * KQ13
                + a32 * u2 * KQ23
                + u3 * KQ33
            )
            tl.store(p_o, o0.to(o.dtype.element_ty))
            tl.store(p_o + HV * V, o1.to(o.dtype.element_ty))
            tl.store(p_o + 2 * HV * V, o2.to(o.dtype.element_ty))
            tl.store(p_o + 3 * HV * V, o3.to(o.dtype.element_ty))
    elif seq_len > 0:
        # Rare fallback for heterogeneous varlen entries whose length != 4.
        # 0-length CUDA-graph padding entries skip both branches cleanly.
        for rep in tl.range(0, NV, num_stages=1):
            i_v = i_vg * NV + rep
            o_v = i_v * BV + tl.arange(0, BV)
            if USE_INITIAL_STATE and h0_slot >= 0:
                p_h = h0_source + h_off + o_v[:, None] * K + o_k[None, :]
                b_h = tl.load(p_h, eviction_policy="evict_first").to(tl.float32)
            else:
                b_h = tl.zeros([BV, BK], dtype=tl.float32)
            for s in tl.range(0, seq_len, num_stages=1):
                tok = bos + s
                b_q = tl.load(q + tok * stride_q + i_h * K + o_k).to(tl.float32)
                b_k = tl.load(k + tok * stride_k + i_h * K + o_k).to(tl.float32)
                b_v = tl.load(v + tok * stride_v + i_hv * V + o_v).to(tl.float32)
                b_a = tl.load(a + tok * stride_a + i_hv).to(tl.float32)
                b_b = tl.load(b + tok * stride_b + i_hv).to(tl.float32)
                b_g = _lr_softplus_gate(
                    b_a + b_dt_bias, b_A_log, softplus_beta, softplus_threshold
                )
                b_beta = 1.0 / (1.0 + tl.exp(-b_b))
                if ROUND_BETA_TO_INPUT_DTYPE:
                    b_beta = b_beta.to(b.dtype.element_ty).to(tl.float32)
                if CACHE_RING:
                    if ring_slot >= 0 and s < MAX_CACHE_LEN:
                        tl.store(
                            replayssm_rawv + rv_off + s * V + o_v,
                            b_v.to(replayssm_rawv.dtype.element_ty),
                        )
                        if i_v == 0:
                            tl.store(
                                replayssm_rawk
                                + ring_slot * stride_rawk_slot
                                + i_h * MAX_CACHE_LEN * K
                                + s * K
                                + o_k,
                                b_k.to(replayssm_rawk.dtype.element_ty),
                            )
                            tl.store(
                                replayssm_g
                                + ring_slot * stride_g_slot
                                + i_hv * MAX_CACHE_LEN
                                + s,
                                b_g,
                            )
                            tl.store(
                                replayssm_beta
                                + ring_slot * stride_beta_slot
                                + i_hv * MAX_CACHE_LEN
                                + s,
                                b_beta,
                            )
                if USE_QK_L2NORM_IN_KERNEL:
                    b_q *= 1.0 / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                    b_k *= 1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
                b_q = b_q * scale
                b_h *= tl.exp(b_g)
                b_v -= tl.sum(b_h * b_k[None, :], axis=1)
                b_v *= b_beta
                b_h += b_v[:, None] * b_k[None, :]
                b_o = tl.sum(b_h * b_q[None, :], axis=1)
                tl.store(o + (tok * HV + i_hv) * V + o_v, b_o.to(o.dtype.element_ty))
