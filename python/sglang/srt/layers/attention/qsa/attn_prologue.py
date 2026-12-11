"""L38 (SGLANG_Q38_QSA_TRT_PROLOGUE): a QSA decode / verify attention layer's prologue in one launch, after TRT-LLM's
_attn_decode_prologue_kernel (1.4.0rc5, qwen4_exp ops/attention/qwen4_exp_attn_decode_prologue__decode.py), on our buffers.

It replaces fused_qk_gemma_rmsnorm_rope_gate (main q/k Gemma norm + rope, gate copy) and qsa_index_prologue_fold
(index q norm + rope, raw index key and rope-position ring store, group compression), and optionally the FP8 K/V
append (_qsa_write_new_kv and its two casts). Per row t, grid (T, MAIN + 2 [+ HK]):
  programs [0, MAIN)   HPB heads of the main plane: q heads from the interleaved q|gate row, k heads from k;
                       q heads also copy the gate; with KV_STORE the k heads store their rotated row into the pool.
  program MAIN         the index query heads -> q_idx [T, IHP, ID] (heads IH..IHP zero).
  program MAIN + 1     the raw index key and the row's rope coordinates into the ring at cache_loc[t]; then group t
                       (group_locs[t]) is pooled, normalized, rotated at its first member's coordinates and stored at
                       write_locs[t]. A member slot written by an in-step row is read from that row's projection, as
                       the fold does; any other member from the ring. In-step rows are found as TRT does (member r of
                       row t is row t - (CR - 1) + r if cache_loc there matches), or by a scan over all rows.
  programs MAIN + 2 +h (KV_STORE) v head h into the V pool.
Math is TRT's: fp32 throughout and one rounding at each store (ours rounds the normed row to bf16 before rope; the
index plane also mimics eager bf16 rope). Against an fp32 reference TRT's main-plane q is exact to 1 ulp on all but
~1e-5 of elements; ours differs on ~8% (prologue_par.py, B=30/12/3). Rope factors are read per pair through
axis_map (mRoPE), as both of ours do."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_Q38_QSA_TRT_PROLOGUE", "0").strip().lower() in ("1", "true", "yes", "on")


@triton.jit
def _factors(positions, stride_pos, token, axis_map, cos_sin, stride_cs, D: tl.constexpr, ROT: tl.constexpr):
    """A D-wide head's NeoX rotation factors at the row's per-pair coordinates: cos, and sin signed for the
    halves; identity past ROT."""
    HALF: tl.constexpr = ROT // 2
    d = tl.arange(0, D)
    rot = d < ROT
    j = d % HALF
    axis = tl.load(axis_map + j, mask=rot, other=0)
    pos = tl.load(positions + axis.to(tl.int64) * stride_pos + token, mask=rot, other=0)
    row = cos_sin + pos.to(tl.int64) * stride_cs
    c = tl.load(row + j, mask=rot, other=1.0)
    s = tl.load(row + HALF + j, mask=rot, other=0.0)
    s = tl.where(d < HALF, -s, s)
    return c, s


@triton.jit
def _norm_rope(x, xp, w, wp, c, s, eps, D: tl.constexpr):
    """[H, D] fp32 rows x and their rotation partners xp: rms, * (1 + w), rotate (fp32)."""
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    return x * rstd[:, None] * w[None, :] * c[None, :] + xp * rstd[:, None] * wp[None, :] * s[None, :]


@triton.jit(do_not_specialize=["num_tokens"])
def _l38_prologue_kernel(
    q_gate, stride_qg, k_in, stride_k, v_in, stride_v, qk_idx, stride_qk,
    q_out, stride_qo, k_out, stride_ko, gate_out, stride_go, qi_out, stride_qi_t, stride_qi_h,
    positions, stride_pos, num_tokens, cos_sin, stride_cs, axis_map,
    q_weight, k_weight, iq_weight, ik_weight, eps_q, eps_k, eps_iq, eps_ik,
    cache_loc, ring, rope_buf, group_locs, write_locs, compressed,
    k_cache, v_cache, kv_loc,
    HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, IH: tl.constexpr, IHP: tl.constexpr, ID: tl.constexpr,
    ROT: tl.constexpr, ROT_I: tl.constexpr, CR: tl.constexpr, HPB: tl.constexpr, MAIN: tl.constexpr,
    NUM_AXES: tl.constexpr, TB: tl.constexpr, KV_STORE: tl.constexpr, USE_PDL: tl.constexpr,
    WINDOW: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    program = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if program < MAIN:
        HALF_m: tl.constexpr = ROT // 2
        heads_m = program * HPB + tl.arange(0, HPB)
        d_m = tl.arange(0, D)
        partner_m = tl.where(d_m < HALF_m, d_m + HALF_m, tl.where(d_m < ROT, d_m - HALF_m, d_m))
        is_q_m = heads_m < HQ
        is_k_m = (heads_m >= HQ) & (heads_m < HQ + HK)
        kh_m = tl.where(is_k_m, heads_m - HQ, 0).to(tl.int64)
        qh_m = tl.where(is_q_m, heads_m, 0).to(tl.int64)
        c_m, s_m = _factors(positions, stride_pos, token, axis_map, cos_sin, stride_cs, D, ROT)
        wq_m = tl.load(q_weight + d_m).to(tl.float32) + 1.0
        wqp_m = tl.load(q_weight + partner_m).to(tl.float32) + 1.0
        wk_m = tl.load(k_weight + d_m).to(tl.float32) + 1.0
        wkp_m = tl.load(k_weight + partner_m).to(tl.float32) + 1.0
        w_m = tl.where(is_k_m[:, None], wk_m[None, :], wq_m[None, :])
        wp_m = tl.where(is_k_m[:, None], wkp_m[None, :], wqp_m[None, :])
        rot_p_m = (d_m < ROT)[None, :]
        qsrc = q_gate + token * stride_qg + qh_m[:, None] * (2 * D)
        ksrc = k_in + token * stride_k + kh_m[:, None] * D
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        x_m = tl.load(qsrc + d_m[None, :], mask=is_q_m[:, None], other=0.0).to(tl.float32) + tl.load(
            ksrc + d_m[None, :], mask=is_k_m[:, None], other=0.0).to(tl.float32)
        xp_m = tl.load(qsrc + partner_m[None, :], mask=is_q_m[:, None] & rot_p_m, other=0.0).to(tl.float32) + tl.load(
            ksrc + partner_m[None, :], mask=is_k_m[:, None] & rot_p_m, other=0.0).to(tl.float32)
        rstd_m = tl.rsqrt(tl.sum(x_m * x_m, axis=1) / D + tl.where(is_k_m, eps_k, eps_q))
        y_m = (x_m * rstd_m[:, None] * w_m * c_m[None, :] + xp_m * rstd_m[:, None] * wp_m * s_m[None, :]).to(q_out.dtype.element_ty)
        tl.store(q_out + token * stride_qo + qh_m[:, None] * D + d_m[None, :], y_m, mask=is_q_m[:, None])
        tl.store(k_out + token * stride_ko + kh_m[:, None] * D + d_m[None, :], y_m, mask=is_k_m[:, None])
        g_m = tl.load(qsrc + D + d_m[None, :], mask=is_q_m[:, None], other=0.0)
        tl.store(gate_out + token * stride_go + qh_m[:, None] * D + d_m[None, :], g_m, mask=is_q_m[:, None])
        if KV_STORE:
            slot_m = tl.load(kv_loc + token).to(tl.int64)
            tl.store(k_cache + (slot_m * HK + kh_m[:, None]) * D + d_m[None, :], y_m.to(k_cache.dtype.element_ty),
                     mask=is_k_m[:, None] & (slot_m != 0))
    elif program == MAIN:
        HALF_I_i: tl.constexpr = ROT_I // 2
        heads_i = tl.arange(0, IHP)
        d_i = tl.arange(0, ID)
        partner_i = tl.where(d_i < HALF_I_i, d_i + HALF_I_i, tl.where(d_i < ROT_I, d_i - HALF_I_i, d_i))
        live_i = heads_i < IH
        c_i, s_i = _factors(positions, stride_pos, token, axis_map, cos_sin, stride_cs, ID, ROT_I)
        w_i = tl.load(iq_weight + d_i).to(tl.float32) + 1.0
        wp_i = tl.load(iq_weight + partner_i).to(tl.float32) + 1.0
        src_i = qk_idx + token * stride_qk + heads_i[:, None] * ID
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        x_i = tl.load(src_i + d_i[None, :], mask=live_i[:, None], other=0.0).to(tl.float32)
        xp_i = tl.load(src_i + partner_i[None, :], mask=live_i[:, None] & (d_i < ROT_I)[None, :], other=0.0).to(tl.float32)
        y_i = _norm_rope(x_i, xp_i, w_i, wp_i, c_i, s_i, eps_iq, ID)
        y_i = tl.where(live_i[:, None], y_i, 0.0).to(qi_out.dtype.element_ty)
        tl.store(qi_out + token * stride_qi_t + heads_i[:, None] * stride_qi_h + d_i[None, :], y_i)
    elif program == MAIN + 1:
        HALF_I2: tl.constexpr = ROT_I // 2
        d_c = tl.arange(0, ID)
        axes = tl.arange(0, 4)
        r = tl.arange(0, CR)
        loc = tl.load(cache_loc + token).to(tl.int64)
        tpos = tl.load(positions + tl.where(axes < NUM_AXES, axes, 0).to(tl.int64) * stride_pos + token,
                       mask=axes < 3, other=0)
        members = tl.load(group_locs + token * CR + r).to(tl.int64)
        wloc = tl.load(write_locs + token).to(tl.int64)
        if WINDOW:
            # TRT's positions -> members: member r of row t's group is row t - (CR - 1) + r when that row is in
            # the step (a request's rows are consecutive in position order: decode, verify, draft extend).
            cand = token - (CR - 1) + r.to(tl.int64)
            cl_w = tl.load(cache_loc + tl.maximum(cand, 0), mask=cand >= 0, other=-1).to(tl.int64)
            match = tl.where((cand >= 0) & (cl_w == members), cand, -1)
        else:
            # The last in-step row whose ring slot is each member's (host-filled: before the wait).
            match = tl.full([CR], -1, tl.int64)
            for base in range(0, num_tokens, TB):
                toks = base + tl.arange(0, TB)
                cl = tl.load(cache_loc + toks, mask=toks < num_tokens, other=-1).to(tl.int64)
                hit = cl[None, :] == members[:, None]
                match = tl.maximum(match, tl.max(tl.where(hit, toks[None, :].to(tl.int64), -1), axis=1))
        in_step = match >= 0
        ring_keys = tl.load(ring + members[:, None] * ID + d_c[None, :], mask=(~in_step)[:, None], other=0.0)
        m0 = tl.sum(tl.where(r == 0, match, 0))
        s0 = tl.sum(tl.where(r == 0, members, 0))
        p_step = tl.load(positions + tl.where(axes < NUM_AXES, axes, 0).to(tl.int64) * stride_pos + tl.maximum(m0, 0),
                         mask=(axes < 3) & (m0 >= 0), other=0)
        p_ring = tl.load(rope_buf + s0 * 3 + axes, mask=(axes < 3) & (m0 < 0), other=0)
        pfirst = tl.where(m0 >= 0, p_step, p_ring)
        p0 = tl.sum(tl.where(axes == 0, pfirst, 0))
        p1 = tl.sum(tl.where(axes == 1, pfirst, 0))
        p2 = tl.sum(tl.where(axes == 2, pfirst, 0))
        partner_c = tl.where(d_c < HALF_I2, d_c + HALF_I2, tl.where(d_c < ROT_I, d_c - HALF_I2, d_c))
        rot_c = d_c < ROT_I
        jj = d_c % HALF_I2
        axis = tl.load(axis_map + jj, mask=rot_c, other=0)
        pl = tl.where(axis == 0, p0, tl.where(axis == 1, p1, p2))
        csr = cos_sin + pl.to(tl.int64) * stride_cs
        cc = tl.load(csr + jj, mask=rot_c, other=1.0)
        ss = tl.load(csr + HALF_I2 + jj, mask=rot_c, other=0.0)
        ss = tl.where(d_c < HALF_I2, -ss, ss)
        kw = tl.load(ik_weight + d_c).to(tl.float32) + 1.0
        kwp = tl.load(ik_weight + partner_c).to(tl.float32) + 1.0
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        key = tl.load(qk_idx + token * stride_qk + IH * ID + d_c)
        tl.store(ring + loc * ID + d_c, key)
        tl.store(rope_buf + loc * 3 + axes, tpos, mask=axes < 3)
        step_keys = tl.load(qk_idx + tl.maximum(match, 0)[:, None] * stride_qk + IH * ID + d_c[None, :],
                            mask=in_step[:, None], other=0.0)
        group = tl.where(in_step[:, None], step_keys, ring_keys).to(tl.float32)
        pooled = (tl.sum(group, axis=0) / CR).to(tl.bfloat16).to(tl.float32)
        # partner_c values of the pooled row: same pooling over the partner_c columns
        step_kp = tl.load(qk_idx + tl.maximum(match, 0)[:, None] * stride_qk + IH * ID + partner_c[None, :],
                          mask=in_step[:, None], other=0.0)
        ring_kp = tl.load(ring + members[:, None] * ID + partner_c[None, :], mask=(~in_step)[:, None], other=0.0)
        pooled_p = (tl.sum(tl.where(in_step[:, None], step_kp, ring_kp).to(tl.float32), axis=0) / CR).to(
            tl.bfloat16).to(tl.float32)
        rstd_c = tl.rsqrt(tl.sum(pooled * pooled, axis=0) / ID + eps_ik)
        out_c = pooled * rstd_c * kw * cc + pooled_p * rstd_c * kwp * ss
        out_c = tl.where(rot_c, out_c, pooled * rstd_c * kw)
        tl.store(compressed + wloc * ID + d_c, out_c.to(compressed.dtype.element_ty))
    else:
        if KV_STORE:
            h_v = program - MAIN - 2
            d_v = tl.arange(0, D)
            slot_v = tl.load(kv_loc + token).to(tl.int64)
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            v_v = tl.load(v_in + token * stride_v + h_v * D + d_v)
            tl.store(v_cache + (slot_v * HK + h_v) * D + d_v, v_v.to(v_cache.dtype.element_ty), mask=slot_v != 0)


def _hpb(num_tokens: int):
    """TRT's _launch: main-plane heads per program and warps, by row count."""
    if num_tokens <= 16:
        return 1, 2
    if num_tokens <= 64:
        return 2, 2
    return 8, 8


def trt_attn_prologue(
    q_gate, k, v, qk_idx, positions, cos_sin_cache, axis_map, q_weight, k_weight, iq_weight, ik_weight,
    eps_q, eps_k, eps_iq, eps_ik, cache_loc, ring, rope_buf, group_locs, write_locs, compressed, compress_ratio,
    num_q_heads, num_kv_heads, head_dim, index_heads, index_heads_padded, index_head_dim, rotary_dim,
    index_rotary_dim, kv_cache=None, pdl=True, member_window=True,
):
    """Returns (q [T, HQ*D], k [T, HK*D], gate [T, HQ, D], q_idx [T, IHP, ID]); writes the ring, its rope
    coordinates, the compressed keys and, with kv_cache=(k_cache [slots, HK, D], v_cache, loc [T]), the K/V pool.
    positions: [3, T] (mRoPE rows, unit stride over T) or [T]; axis_map [rotary_dim // 2] int32.
    member_window: find in-step group members at rows t - (CR - 1) + r (TRT); False scans all rows for them."""
    T = q_gate.shape[0]
    HQ, HK, D, IH, IHP, ID = num_q_heads, num_kv_heads, head_dim, index_heads, index_heads_padded, index_head_dim
    q_out = torch.empty(T, HQ * D, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, HK * D, dtype=k.dtype, device=k.device)
    gate_out = torch.empty(T, HQ, D, dtype=q_gate.dtype, device=q_gate.device)
    qi_out = torch.empty(T, IHP, ID, dtype=compressed.dtype, device=q_gate.device)
    if T == 0:
        return q_out, k_out, gate_out, qi_out
    num_axes = positions.shape[0] if positions.dim() == 2 else 1
    stride_pos = positions.stride(0) if positions.dim() == 2 else 0
    assert positions.stride(-1) == 1 and q_gate.stride(-1) == 1 and k.stride(-1) == 1 and qk_idx.stride(-1) == 1
    assert ring.is_contiguous() and compressed.is_contiguous() and rope_buf.is_contiguous() and group_locs.is_contiguous()
    hpb, warps = _hpb(T)
    main = triton.cdiv(HQ + HK, hpb)
    kv = kv_cache is not None
    k_cache, v_cache, kv_loc = kv_cache if kv else (q_out, q_out, cache_loc)
    _l38_prologue_kernel[(T, main + 2 + (HK if kv else 0))](
        q_gate, q_gate.stride(0), k, k.stride(0), v, v.stride(0), qk_idx, qk_idx.stride(0),
        q_out, q_out.stride(0), k_out, k_out.stride(0), gate_out, gate_out.stride(0),
        qi_out, qi_out.stride(0), qi_out.stride(1),
        positions, stride_pos, T, cos_sin_cache, cos_sin_cache.stride(0), axis_map,
        q_weight, k_weight, iq_weight, ik_weight, eps_q, eps_k, eps_iq, eps_ik,
        cache_loc, ring, rope_buf, group_locs, write_locs, compressed,
        k_cache, v_cache, kv_loc,
        HQ=HQ, HK=HK, D=D, IH=IH, IHP=IHP, ID=ID, ROT=rotary_dim, ROT_I=index_rotary_dim, CR=compress_ratio,
        HPB=hpb, MAIN=main, NUM_AXES=num_axes, TB=128, KV_STORE=kv, USE_PDL=pdl, WINDOW=member_window,
        num_warps=warps, launch_pdl=pdl,
    )
    return q_out, k_out, gate_out, qi_out
