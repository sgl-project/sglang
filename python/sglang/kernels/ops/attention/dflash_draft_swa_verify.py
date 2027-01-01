"""Split-KV, GQA-packed sliding-window attention for the DFlash draft block.

All q heads sharing a KV head are packed into one tile, and the window is split
across programs whose partials are merged with a log-sum-exp combine (which
also runs the causal block-block part). Masking matches ``extend_attention_fwd``
with ``SLIDING_WINDOW_SIZE = W`` and ``IS_CAUSAL``: query row l of a request
with P window keys sees prefix key n iff ``P + l <= n + W``, block key j iff
``j <= l`` and ``l <= j + W``. Results equal it up to fp32 summation order.

An absorbed MLA draft (q and k 576 wide, v 512 wide, one KV head) also fits:
the dot is padded to the next power of two, a wide value tiles fewer q heads
per program, and an fp8 cache is dequantized with the layer's k/v scale.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip

_IS_HIP = is_hip()
_IS_GFX95 = _IS_HIP and is_gfx95_supported()
# gfx1250 keeps softmax weights in fp32 for P.V in extend_attention_fwd; this
# kernel's P.V is bf16, so that arch stays on the extend kernel.
_IS_GFX1250 = _IS_HIP and is_gfx1250_supported()
_AMD_KW = {"waves_per_eu": 2, "matrix_instr_nonkdim": 16} if _IS_HIP else {}
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
_MLA_DIMS = (576, 512)  # (kv_lora_rank + qk_rope_head_dim, kv_lora_rank)


@triton.jit
def _draft_swa_stage1(
    Q,  # [T, Hq, D] (strided)
    K_Ext,  # [T, Hkv, D] (strided) block keys
    V_Ext,
    stride_kt,
    stride_kht,
    stride_vt,
    stride_vht,
    K_Buffer,  # [slots, Hkv, D]
    V_Buffer,  # [slots, Hkv, Dv]
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, Hq, N_SPLITS, L_PAD, Dv] fp32
    Att_Lse,  # [BS, Hq, N_SPLITS, L_PAD] fp32
    sm_scale,
    k_scale,
    v_scale,
    stride_qt,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    SLIDING_WINDOW: tl.constexpr,
    G: tl.constexpr,
    BLOCK_H: tl.constexpr,
    L_PAD: tl.constexpr,
    N_SPLITS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LB: tl.constexpr,
    CACHE_FP8: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    # Axis 2 packs (q head tile, split): BLOCK_H of the G heads per program.
    s = tl.program_id(2) % (N_SPLITS + 1)
    head_base = tl.program_id(2) // (N_SPLITS + 1) * BLOCK_H
    R: tl.constexpr = BLOCK_H * L_PAD

    offs_r = tl.arange(0, R)
    row_l = offs_r % L_PAD
    local_h = head_base + offs_r // L_PAD
    row_h = kvh * G + local_h
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_dv = tl.arange(0, DV)

    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_r = (row_l < l_ext) & (local_h < G)
    kv_start = tl.load(kv_indptr + b)
    P = tl.load(kv_indptr + b + 1) - kv_start

    n_start = 0
    if SLIDING_WINDOW > 0:
        # Keys below P - W are invisible to every row (row 0 sees n >= P - W),
        # so only the last min(P, W) keys are split across programs.
        n_start = tl.maximum(P - SLIDING_WINDOW, 0)
    per_split = tl.cdiv(tl.cdiv(P - n_start, N_SPLITS), BLOCK_N) * BLOCK_N
    n_lo = n_start + per_split * s
    n_hi = tl.minimum(n_lo + per_split, P)

    m_i = tl.zeros([R], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, DV], dtype=tl.float32)

    if s == N_SPLITS:
        # Extra split: causal block-block attention (keys = the L block tokens).
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        offs_j = tl.arange(0, LB)
        mask_j = offs_j < l_ext
        ke = tl.load(
            K_Ext
            + (q_start + offs_j)[None, :] * stride_kt
            + kvh * stride_kht
            + offs_d[:, None],
            mask=mask_j[None, :] & mask_d[:, None],
            other=0.0,
        )
        qk = tl.dot(q, ke.to(q.dtype)) * sm_scale  # [R, L_PAD]
        vis = mask_r[:, None] & mask_j[None, :] & (offs_j[None, :] <= row_l[:, None])
        if SLIDING_WINDOW > 0:
            vis = vis & (row_l[:, None] <= offs_j[None, :] + SLIDING_WINDOW)
        qk = tl.where(vis, qk, float("-inf"))
        ve = tl.load(
            V_Ext
            + (q_start + offs_j)[:, None] * stride_vt
            + kvh * stride_vht
            + offs_dv[None, :],
            mask=mask_j[:, None],
            other=0.0,
        )
        m_i = tl.max(qk, 1)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp(qk - m_safe[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(ve.dtype), ve)
    elif n_hi > n_lo:
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        if not CACHE_FP8:
            q = q.to(K_Buffer.dtype.element_ty)
        for start_n in tl.range(n_lo, n_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_hi
            loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0)
            k = tl.load(
                K_Buffer
                + loc[None, :] * stride_kbs
                + kvh * stride_kh
                + offs_d[:, None],
                mask=mask_n[None, :] & mask_d[:, None],
                other=0.0,
            )
            if CACHE_FP8:
                k = (k.to(tl.float32) * k_scale).to(q.dtype)
            qk = tl.dot(q, k) * sm_scale  # [R, BLOCK_N]
            vis = mask_n[None, :] & mask_r[:, None]
            if SLIDING_WINDOW > 0:
                vis = vis & ((P + row_l)[:, None] <= offs_n[None, :] + SLIDING_WINDOW)
            qk = tl.where(vis, qk, float("-inf"))
            v = tl.load(
                V_Buffer
                + loc[:, None] * stride_vbs
                + kvh * stride_vh
                + offs_dv[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            if CACHE_FP8:
                v = (v.to(tl.float32) * v_scale).to(q.dtype)
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    has = l_i > 0.0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        Att_Out
        + b * stride_ob
        + row_h[:, None] * stride_oh
        + s * stride_os
        + row_l[:, None] * stride_ol
        + offs_dv[None, :],
        out,
        mask=mask_r[:, None],
    )
    tl.store(
        Att_Lse + b * stride_lb + row_h * stride_lh + s * stride_ls + row_l,
        lse,
        mask=mask_r,
    )


@triton.jit
def _draft_swa_stage2(
    Att_Out,
    Att_Lse,
    O,
    qo_indptr,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    L_PAD: tl.constexpr,
    NS: tl.constexpr,  # N_SPLITS + 1 (last = block-block part)
    NS_PAD: tl.constexpr,
    DV: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_l = tl.arange(0, L_PAD)
    offs_s = tl.arange(0, NS_PAD)
    offs_dv = tl.arange(0, DV)
    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_l = offs_l < l_ext
    lse = tl.load(
        Att_Lse
        + b * stride_lb
        + h * stride_lh
        + offs_s[:, None] * stride_ls
        + offs_l[None, :],
        mask=(offs_s[:, None] < NS) & mask_l[None, :],
        other=float("-inf"),
    )
    m = tl.max(lse, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    den = tl.sum(tl.exp(lse - m_safe[None, :]), 0)
    o = tl.zeros([L_PAD, DV], dtype=tl.float32)
    base_lse = Att_Lse + b * stride_lb + h * stride_lh + offs_l
    base_ao = (
        Att_Out
        + b * stride_ob
        + h * stride_oh
        + offs_l[:, None] * stride_ol
        + offs_dv[None, :]
    )
    for si in range(NS):
        lse_s = tl.load(base_lse + si * stride_ls, mask=mask_l, other=float("-inf"))
        w_s = tl.exp(lse_s - m_safe)
        ao_s = tl.load(
            base_ao + si * stride_os,
            mask=mask_l[:, None] & (lse_s > float("-inf"))[:, None],
            other=0.0,
        )
        o += ao_s * w_s[:, None]
    o = o / tl.where(den > 0, den, 1.0)[:, None]
    tl.store(
        O
        + (q_start + offs_l)[:, None] * stride_ot
        + h * stride_oh_out
        + offs_dv[None, :],
        o.to(O.dtype.element_ty),
        mask=mask_l[:, None],
    )


@triton.jit
def _draft_swa_stage2_row(
    Att_Out,
    Att_Lse,
    O,
    qo_indptr,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    NS: tl.constexpr,
    NS_PAD: tl.constexpr,
    DV: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    row = tl.program_id(2)
    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    if row >= l_ext:
        return
    offs_s = tl.arange(0, NS_PAD)
    offs_dv = tl.arange(0, DV)
    lse_base = Att_Lse + b * stride_lb + h * stride_lh + row
    lse = tl.load(
        lse_base + offs_s * stride_ls,
        mask=offs_s < NS,
        other=float("-inf"),
    )
    m = tl.max(lse, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    den = tl.sum(tl.exp(lse - m_safe), 0)
    o = tl.zeros([DV], dtype=tl.float32)
    offs_sb = tl.arange(0, SPLIT_BLOCK)
    ao_base = Att_Out + b * stride_ob + h * stride_oh + row * stride_ol
    for s0 in range(0, NS, SPLIT_BLOCK):
        s_idx = s0 + offs_sb
        s_mask = s_idx < NS
        lse_blk = tl.load(
            lse_base + s_idx * stride_ls,
            mask=s_mask,
            other=float("-inf"),
        )
        w_blk = tl.where(lse_blk > float("-inf"), tl.exp(lse_blk - m_safe), 0.0)
        ao_blk = tl.load(
            ao_base + s_idx[:, None] * stride_os + offs_dv[None, :],
            mask=s_mask[:, None],
            other=0.0,
        )
        o += tl.sum(ao_blk * w_blk[:, None], axis=0)
    o = o / tl.where(den > 0, den, 1.0)
    tl.store(
        O + (q_start + row) * stride_ot + h * stride_oh_out + offs_dv,
        o.to(O.dtype.element_ty),
    )


# Rows of the GQA-packed tile (G q heads x L_PAD block tokens): tl.arange needs
# a power of two and tl.dot at least 16; 128 bounds the per-program tile.
_MIN_ROWS, _MAX_ROWS = 16, 128
# With a 512-wide value, 64-row tiles are slower on MI355X and 128 rows exceed
# shared memory, so the q heads are split into 32-row tiles.
_WIDE_V_ROWS = 32


def _heads_per_tile(g, l_pad, dv):
    if dv < 512:
        return g
    return min(triton.next_power_of_2(g), max(1, _WIDE_V_ROWS // l_pad))


def can_handle(
    q,
    k,
    v,
    k_buffer,
    v_buffer,
    qo_indptr,
    max_len_extend,
    *,
    causal,
    sinks,
    logit_cap,
    xai_temperature_len,
    score_mod,
    k_scale=1.0,
    v_scale=1.0,
) -> bool:
    if _IS_GFX1250:
        return False
    if not causal or sinks is not None or score_mod is not None:
        return False
    if logit_cap and logit_cap > 0:
        return False
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return False
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return False
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    if hkv == 0 or hq % hkv:
        return False
    if k.shape[2] != d or k_buffer.shape[2] != d or v_buffer.shape[2] != dv:
        return False
    if k_buffer.shape[1] != hkv or v_buffer.shape[1] != hkv:
        return False
    is_mla = (d, dv) == _MLA_DIMS
    if is_mla and not _IS_GFX95:
        return False  # its 128 KiB K tile exceeds gfx942's 64 KiB of LDS
    if not is_mla and (d not in (64, 128, 256) or dv not in (64, 128, 256)):
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    if k_buffer.stride(-1) != 1 or v_buffer.stride(-1) != 1:
        return False
    if k_buffer.dtype != v_buffer.dtype:
        return False
    if k_buffer.dtype not in (torch.bfloat16, torch.float16) and not (
        is_mla and k_buffer.dtype in _FP8 and q.dtype == torch.bfloat16
    ):
        return False
    if (k_scale != 1.0 or v_scale != 1.0) and k_buffer.dtype not in _FP8:
        return False
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs < 1 or mle < 1 or mle > 16 or q.shape[0] != bs * mle:
        return False
    l_pad = triton.next_power_of_2(mle)
    rows = _heads_per_tile(hq // hkv, l_pad, dv) * l_pad
    return _MIN_ROWS <= rows <= _MAX_ROWS and rows & (rows - 1) == 0


def draft_swa_verify_fwd(
    q,
    k,
    v,
    o,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_len_extend,
    sm_scale,
    sliding_window_size,
    n_splits=None,
    block_n=64,
    num_warps=4,
    k_scale=1.0,
    v_scale=1.0,
    heads_per_tile=None,
):
    """q: [T, Hq, D]; k/v: [T, Hkv, D] (may be strided column slices);
    o: [T, Hq, Dv] output. kv_indptr/kv_indices describe the (window) prefix.
    k_scale/v_scale dequantize an fp8 cache.
    """
    bs = qo_indptr.shape[0] - 1
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    g = hq // hkv
    l_pad = triton.next_power_of_2(int(max_len_extend))
    if heads_per_tile is None:
        heads_per_tile = _heads_per_tile(g, l_pad, dv)
    sw = (
        int(sliding_window_size)
        if sliding_window_size and sliding_window_size > 0
        else 0
    )
    is_mla = (d, dv) == _MLA_DIMS
    if n_splits is None:
        if not is_mla and (sw == 0 or sw > 2048):
            n_splits = min(128, max(16, 128 // max(1, bs * hkv))) if bs <= 8 else 8
        else:
            n_splits = 16 if bs <= 8 else 8
    att_lse = torch.empty(
        (bs, hq, n_splits + 1, l_pad), dtype=torch.float32, device=q.device
    )
    att_out = att_lse.new_empty((*att_lse.shape, dv))
    n_tiles = triton.cdiv(g, heads_per_tile)
    _draft_swa_stage1[(bs, hkv, n_tiles * (n_splits + 1))](
        q,
        k,
        v,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        sm_scale,
        float(k_scale),
        float(v_scale),
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_lse.stride(0),
        att_lse.stride(1),
        att_lse.stride(2),
        SLIDING_WINDOW=sw,
        G=g,
        BLOCK_H=heads_per_tile,
        L_PAD=l_pad,
        N_SPLITS=n_splits,
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        DV=dv,
        BLOCK_N=block_n,
        LB=max(16, l_pad),
        CACHE_FP8=k_buffer.dtype in _FP8,
        num_warps=num_warps,
        num_stages=1,
        **_AMD_KW,
    )
    if n_splits > 16 and not is_mla:
        _draft_swa_stage2_row[(bs, hq, int(max_len_extend))](
            att_out,
            att_lse,
            o,
            qo_indptr,
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_lse.stride(0),
            att_lse.stride(1),
            att_lse.stride(2),
            o.stride(0),
            o.stride(1),
            NS=n_splits + 1,
            NS_PAD=triton.next_power_of_2(n_splits + 1),
            DV=dv,
            SPLIT_BLOCK=32,
            num_warps=4,
            num_stages=1,
        )
    else:
        _draft_swa_stage2[(bs, hq)](
            att_out,
            att_lse,
            o,
            qo_indptr,
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_lse.stride(0),
            att_lse.stride(1),
            att_lse.stride(2),
            o.stride(0),
            o.stride(1),
            L_PAD=l_pad,
            NS=n_splits + 1,
            NS_PAD=triton.next_power_of_2(n_splits + 1),
            DV=dv,
            num_warps=2,
            num_stages=1,
        )
    return o
