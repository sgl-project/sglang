"""DeepSeek-V4 MegaMoE (DP-attention EP) router front on gfx950: one Triton launch per MoE
layer for top-k routing, the EPLB static map, the MegaMoE padded-row fill and, for the
fixed-slot decode instance, the per-1x32 MXFP8 quant of the MoE input.

Coverage: 384 routed experts (6 slots per 64-lane wave), top-k <= 6, no fused shared slots,
bf16 hidden states with hidden % 32 == 0. Anything else stays on the stock chain.

Other implementations of the same pieces: aiter ``topk_gating`` (sqrtsoftplus) and
``rocm_router_gate`` (bitwise the same routing; V4.1 TP decode, no EPLB / pad / quant
epilogue), ``triton_hash_topk`` (hash layers), aiter ``per_1x32_mx_quant`` (fp8 mode) and
``fill_padded_rows``. Routing here is bitwise aiter's, ties and NaN included.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

DSV4_NUM_ROUTED_EXPERTS = 384
_MX_GROUP = 32
_QUANT_GROUPS_PER_PROGRAM = 64
_MAX_TOPK = 6
_FLT_MAX = tl.constexpr(3.4028234663852886e38)
# 1 / 448 (fp8 e4m3 max) as fp32 bits, as aiter's MXFP8 quant
_INV_FP8_MAX_BITS = tl.constexpr(0x3B124925)

# Gate GEMM as fixed-order split-K partials, (S, BM, BN, BK, num_warps, num_stages) per row
# bucket. Graph-replay timed on MI355X against tgemm.mm + the routing launch; above the last
# bucket tgemm.mm is as fast, so the stock gate runs.
_GATE_PARTIALS_BUCKETS = (
    (48, (14, 16, 32, 256, 4, 2)),
    (90, (14, 16, 64, 64, 4, 3)),
    (140, (14, 64, 64, 64, 4, 3)),
)
DSV4_GATE_PARTIALS_MAX_TOKENS = _GATE_PARTIALS_BUCKETS[-1][0]


@triton.jit
def _hw_exp2(x):
    return tl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _hw_log2(x):
    return tl.inline_asm_elementwise(
        "v_log_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _hw_sqrt(x):
    return tl.inline_asm_elementwise(
        "v_sqrt_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _sqrt_rn(x):
    # Correctly rounded sqrt for x >= 0 (LLVM's AMDGPU f32 fsqrt fixup, no denorm scaling).
    s = _hw_sqrt(x)
    sb = s.to(tl.int32, bitcast=True)
    s_dn = (sb - 1).to(tl.float32, bitcast=True)
    s_up = (sb + 1).to(tl.float32, bitcast=True)
    r_dn = tl.math.fma(-s_dn, s, x)
    r_up = tl.math.fma(-s_up, s, x)
    s = tl.where(r_dn <= 0.0, s_dn, s)
    s = tl.where(r_up > 0.0, s_up, s)
    return tl.where(x == 0.0, x, s)


@triton.jit
def _score(x):
    # aiter compute_score<SQRTSOFTPLUS>; checked exhaustively over all bf16 logits.
    x = tl.where(x > _FLT_MAX, _FLT_MAX, x)
    sp = tl.where(
        x > 20.0,
        x,
        _hw_log2(1.0 + _hw_exp2(x * 1.4426950408889634)) * 0.6931471805599453,
    )
    return _sqrt_rn(sp)


@triton.jit
def _select_key(score, bias_ptr, lane, SLOT: tl.constexpr):
    """int64 key: order-preserving int32 of (score + bias) << 32 | (63 - lane) << 16 | expert,
    so one max picks the largest value and, on ties, the lowest lane (aiter's ballot)."""
    e = lane + SLOT * 64
    v = score + tl.load(bias_ptr + e).to(tl.float32)[None, :]
    v = tl.maximum(v, float("-inf"))
    v = tl.where(v != v, float("-inf"), v)
    bits = v.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    low = (63 - lane) * 65536 + e
    return (ordered.to(tl.int64) << 32) | low[None, :].to(tl.int64)


@triton.jit
def _cas(ka, kb):
    # aiter sort_network_desc<6> comparator: swap only on a strictly smaller value.
    swap = (ka >> 32) < (kb >> 32)
    return tl.where(swap, kb, ka), tl.where(swap, ka, kb)


@triton.jit
def _load_slot(
    logits_ptr,
    ws_ptr,
    lg_out_ptr,
    rows,
    rmask,
    lane,
    M,
    stride_lm,
    SLOT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    N: tl.constexpr,
):
    """bf16 logits of experts lane + 64 * SLOT as fp32; with SPLIT_K > 0 they are the
    bf16 rounding of the in-order fp32 sum of the partials, also written to lg_out."""
    cols = (lane + SLOT * 64)[None, :]
    if SPLIT_K == 0:
        lg = tl.load(
            logits_ptr + rows[:, None] * stride_lm + cols,
            mask=rmask[:, None],
            other=0.0,
        )
    else:
        base = rows[:, None].to(tl.int64) * N + cols
        acc = tl.load(ws_ptr + base, mask=rmask[:, None], other=0.0)
        for s in tl.static_range(1, SPLIT_K):
            acc += tl.load(ws_ptr + base + s * M * N, mask=rmask[:, None], other=0.0)
        lg = acc.to(tl.bfloat16)
        tl.store(lg_out_ptr + base, lg, mask=rmask[:, None])
    return lg.to(tl.float32)


@triton.jit
def _mxfp8_quant_groups(x_ptr, q_ptr, s_ptr, gid, n_groups, QG: tl.constexpr):
    # aiter per_1x32_mx_quant(quant_mode="fp8"): e8m0 scale rounds amax / 448 up to a power of two.
    g = gid * QG + tl.arange(0, QG)
    gmask = g < n_groups
    offs = g.to(tl.int64)[:, None] * 32 + tl.arange(0, 32)[None, :]
    xv = tl.load(x_ptr + offs, mask=gmask[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(xv), axis=1), 1e-10)
    inv = tl.full([QG], _INV_FP8_MAX_BITS, tl.int32).to(tl.float32, bitcast=True)
    work = (amax * inv).to(tl.int32, bitcast=True)
    bexp = (work >> 23) & 0xFF
    e8 = tl.minimum(tl.where((work & 0x7FFFFF) != 0, bexp + 1, bexp), 255)
    qs = ((254 - e8) << 23).to(tl.float32, bitcast=True)
    tl.store(q_ptr + offs, (xv * qs[:, None]).to(tl.float8e4nv), mask=gmask[:, None])
    tl.store(s_ptr + g, e8.to(tl.uint8), mask=gmask)


@triton.jit
def _route_kernel(
    logits_ptr,
    ws_ptr,
    lg_out_ptr,
    bias_ptr,
    w_ptr,
    ids_ptr,
    rec_ptr,
    ntnp_ptr,
    map_ptr,
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    stride_lm,
    rsf,
    pad_id,
    n_groups,
    n_route_progs,
    SPLIT_K: tl.constexpr,
    HAS_NTNP: tl.constexpr,
    PAD_WEIGHTS: tl.constexpr,
    HAS_MAP: tl.constexpr,
    HAS_REC: tl.constexpr,
    DO_QUANT: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    QG: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_route_progs:
        if DO_QUANT:
            _mxfp8_quant_groups(x_ptr, q_ptr, s_ptr, pid - n_route_progs, n_groups, QG)
        return
    N: tl.constexpr = 384
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    lane = tl.arange(0, 64)
    rmask = rows < M
    # slot i of lane l holds expert l + 64 * i, as in aiter's wave64 register kernel
    C0 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            0,
            SPLIT_K,
            N,
        )
    )
    C1 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            1,
            SPLIT_K,
            N,
        )
    )
    C2 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            2,
            SPLIT_K,
            N,
        )
    )
    C3 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            3,
            SPLIT_K,
            N,
        )
    )
    C4 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            4,
            SPLIT_K,
            N,
        )
    )
    C5 = _score(
        _load_slot(
            logits_ptr,
            ws_ptr,
            lg_out_ptr,
            rows,
            rmask,
            lane,
            M,
            stride_lm,
            5,
            SPLIT_K,
            N,
        )
    )
    K0 = _select_key(C0, bias_ptr, lane, 0)
    K1 = _select_key(C1, bias_ptr, lane, 1)
    K2 = _select_key(C2, bias_ptr, lane, 2)
    K3 = _select_key(C3, bias_ptr, lane, 3)
    K4 = _select_key(C4, bias_ptr, lane, 4)
    K5 = _select_key(C5, bias_ptr, lane, 5)
    K0, K1 = _cas(K0, K1)
    K2, K3 = _cas(K2, K3)
    K4, K5 = _cas(K4, K5)
    K0, K2 = _cas(K0, K2)
    K1, K4 = _cas(K1, K4)
    K3, K5 = _cas(K3, K5)
    K0, K1 = _cas(K0, K1)
    K2, K3 = _cas(K2, K3)
    K4, K5 = _cas(K4, K5)
    K1, K2 = _cas(K1, K2)
    K3, K4 = _cas(K3, K4)
    K2, K3 = _cas(K2, K3)
    kcol = tl.arange(0, 8)
    out_i = tl.zeros([BLOCK_R, 8], dtype=tl.int32)
    sc = tl.zeros([BLOCK_R, 8], dtype=tl.float32)
    NEG: tl.constexpr = -9223372036854775807
    for k in tl.static_range(TOPK):
        km = tl.max(K0, axis=1)
        ik = (km & 511).to(tl.int32)
        win = lane[None, :] == (63 - ((km >> 16) & 63).to(tl.int32))[:, None]
        out_i = tl.where(kcol[None, :] == k, ik[:, None], out_i)
        slot = (ik >> 6)[:, None]
        sel = tl.where(slot == 0, C0, C5)
        sel = tl.where(slot == 1, C1, sel)
        sel = tl.where(slot == 2, C2, sel)
        sel = tl.where(slot == 3, C3, sel)
        sel = tl.where(slot == 4, C4, sel)
        wk = tl.sum(tl.where(win, sel, 0.0), axis=1)
        sc = tl.where(kcol[None, :] == k, wk[:, None], sc)
        # pop the winner lane's head
        if k + 1 < TOPK:
            K0 = tl.where(win, K1, K0)
            if k + 2 < TOPK:
                K1 = tl.where(win, K2, K1)
                if k + 3 < TOPK:
                    K2 = tl.where(win, K3, K2)
                    if k + 4 < TOPK:
                        K3 = tl.where(win, K4, K3)
                        if k + 5 < TOPK:
                            K4 = tl.where(win, K5, K4)
            K5 = tl.where(win, NEG, K5)
    smask = rmask[:, None] & (kcol[None, :] < TOPK)
    # aiter: a NaN score weighs 0; renorm sum in selection order
    sc = tl.where((sc != sc) | ~smask, 0.0, sc)
    total = tl.zeros([BLOCK_R], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        total = total + tl.sum(tl.where(kcol[None, :] == k, sc, 0.0), axis=1)
    out_w = sc * (rsf / tl.maximum(total, 1e-20))[:, None]
    if HAS_MAP:
        out_i = tl.load(map_ptr + out_i, mask=smask, other=0).to(tl.int32)
    off = rows[:, None] * TOPK + kcol[None, :]
    if HAS_NTNP:
        pad = (rows >= tl.load(ntnp_ptr))[:, None]
        if HAS_REC:
            # the stock HIP chain records padded rows as expert 0, mapped
            if HAS_MAP:
                pad_rec = tl.load(map_ptr).to(tl.int32)
            else:
                pad_rec = 0
            tl.store(rec_ptr + off, tl.where(pad, pad_rec, out_i), mask=smask)
        out_i = tl.where(pad, pad_id, out_i)
        if PAD_WEIGHTS:
            out_w = tl.where(pad, 0.0, out_w)
    tl.store(w_ptr + off, out_w, mask=smask)
    tl.store(ids_ptr + off, out_i, mask=smask)


@triton.jit
def _gate_partials_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # ws[s, m, n] = sum over k in split s of x[m, k] * w[n, k], fp32, no atomics
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    pm = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm < M
    k0 = ps * K_SPLIT
    a_ptrs = x_ptr + rm[:, None].to(tl.int64) * K + (k0 + rk)[None, :]
    b_ptrs = w_ptr + rn[None, :].to(tl.int64) * K + (k0 + rk)[:, None]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for _ in tl.range(0, K_SPLIT, BK):
        a = tl.load(a_ptrs, mask=mmask[:, None], other=0.0)
        acc = tl.dot(a, tl.load(b_ptrs), acc)
        a_ptrs += BK
        b_ptrs += BK
    off = (ps * M + rm)[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(ws_ptr + off, acc, mask=mmask[:, None])


@triton.jit
def _hash_route_kernel(
    logits_ptr,
    stride_lm,
    iid_ptr,
    tid_ptr,
    w_ptr,
    ids_ptr,
    rec_ptr,
    ntnp_ptr,
    map_ptr,
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    pad_id,
    n_groups,
    n_route_progs,
    HAS_NTNP: tl.constexpr,
    HAS_MAP: tl.constexpr,
    HAS_REC: tl.constexpr,
    DO_QUANT: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    QG: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_route_progs:
        if DO_QUANT:
            _mxfp8_quant_groups(x_ptr, q_ptr, s_ptr, pid - n_route_progs, n_groups, QG)
        return
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    kcol = tl.arange(0, 8)
    rmask = rows < M
    m2 = rmask[:, None] & (kcol < TOPK)[None, :]
    tok = tl.load(iid_ptr + rows, mask=rmask, other=0).to(tl.int64)
    eid = tl.load(tid_ptr + tok[:, None] * TOPK + kcol[None, :], mask=m2, other=0)
    eid = eid.to(tl.int32)
    lg = tl.load(
        logits_ptr + rows.to(tl.int64)[:, None] * stride_lm + eid, mask=m2, other=0.0
    ).to(tl.float32)
    # triton_hash_topk's weight expression, unscaled
    wt = tl.sqrt(tl.maximum(lg, 0.0) + libdevice.log1p(tl.exp(-tl.abs(lg))))
    wt = tl.where(m2, wt, 0.0)
    out_w = wt / (tl.sum(wt, axis=1)[:, None] + 1e-20)
    out_i = eid
    if HAS_MAP:
        out_i = tl.load(map_ptr + eid, mask=m2, other=0).to(tl.int32)
    off = rows[:, None] * TOPK + kcol[None, :]
    if HAS_NTNP:
        if HAS_REC:
            # the stock hash chain records padded rows with their hashed ids
            tl.store(rec_ptr + off, out_i, mask=m2)
        pad = (rows >= tl.load(ntnp_ptr))[:, None]
        out_i = tl.where(pad, pad_id, out_i)
        out_w = tl.where(pad, 0.0, out_w)
    tl.store(w_ptr + off, out_w, mask=m2)
    tl.store(ids_ptr + off, out_i, mask=m2)


def _route_block(num_tokens: int) -> Tuple[int, int]:
    # (rows per program, num_warps), graph-replay swept on MI355X
    if num_tokens <= 512:
        return 1, 1
    if num_tokens <= 3072:
        return 4, 4
    if num_tokens <= 8192:
        return 8, 4
    return 8, 1


def _hash_block(num_tokens: int) -> Tuple[int, int]:
    if num_tokens <= 512:
        return 8, 1
    if num_tokens <= 4096:
        return 32, 2
    return 64, 4


def _quant_outputs(x: Optional[torch.Tensor], num_tokens: int):
    """(a1, a1_scale, n_groups, n_programs): aiter's MXFP8 layout, fp8 e4m3 [M, K] and
    e8m0 bytes [M, K / 32]."""
    if x is None:
        return None, None, 0, 0
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    assert x.shape[0] == num_tokens and x.shape[1] % _MX_GROUP == 0
    hidden = x.shape[1]
    a1 = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    a1_scale = torch.empty(
        (num_tokens, hidden // _MX_GROUP), dtype=torch.uint8, device=x.device
    )
    n_groups = num_tokens * (hidden // _MX_GROUP)
    return a1, a1_scale, n_groups, triton.cdiv(n_groups, _QUANT_GROUPS_PER_PROGRAM)


def _check_pad_inputs(num_token_non_padded, dispatch_map, device):
    if num_token_non_padded is not None:
        assert num_token_non_padded.numel() == 1
        assert not num_token_non_padded.dtype.is_floating_point
    if dispatch_map is not None:
        assert dispatch_map.dim() == 1 and dispatch_map.is_contiguous()
        assert not dispatch_map.dtype.is_floating_point
        assert dispatch_map.numel() >= DSV4_NUM_ROUTED_EXPERTS
        assert dispatch_map.device == device


def dsv4_mega_route_quant(
    *,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float,
    pad_id: int,
    router_logits: Optional[torch.Tensor] = None,
    hidden_states: Optional[torch.Tensor] = None,
    gate_weight: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    dispatch_map: Optional[torch.Tensor] = None,
    pad_weights: bool = True,
    quantize: bool = False,
    record_ids: bool = False,
):
    """aiter ``topk_gating(..., renormalize=True, score_func="sqrtsoftplus")`` on bf16
    logits [M, 384], then the EPLB static map, padded rows (>= num_token_non_padded) set
    to ``pad_id`` with zero weight, and with ``quantize`` the MXFP8 quant of
    ``hidden_states``. With ``gate_weight`` ([384, K] bf16, M <= 140) the logits are computed
    here as bf16(fixed-order sum of fp32 split-K partials) instead of read from
    ``router_logits``. With ``record_ids`` (needs num_token_non_padded) it also returns the
    ids the stock chain hands the EPLB recorder (padded rows as mapped expert 0).

    Returns (router_logits, weights fp32 [M, topk], ids int32 [M, topk], a1, a1_scale,
    recorder_ids); the last three are None when not requested."""
    assert 0 < topk <= _MAX_TOPK
    assert correction_bias.shape == (DSV4_NUM_ROUTED_EXPERTS,)
    assert correction_bias.is_contiguous()
    if gate_weight is not None:
        assert hidden_states is not None and hidden_states.is_contiguous()
        assert gate_weight.dtype == hidden_states.dtype == torch.bfloat16
        assert gate_weight.is_contiguous()
        assert gate_weight.shape == (DSV4_NUM_ROUTED_EXPERTS, hidden_states.shape[1])
        num_tokens, device = hidden_states.shape[0], hidden_states.device
    else:
        assert router_logits.dtype == torch.bfloat16 and router_logits.stride(1) == 1
        assert router_logits.shape[1] == DSV4_NUM_ROUTED_EXPERTS
        num_tokens, device = router_logits.shape[0], router_logits.device
    assert num_tokens > 0
    assert not record_ids or num_token_non_padded is not None
    _check_pad_inputs(num_token_non_padded, dispatch_map, device)

    split_k, ws = 0, None
    if gate_weight is not None:
        router_logits, ws, split_k = _gate_partials(hidden_states, gate_weight)
        block_r, num_warps = 1, 1
    else:
        block_r, num_warps = _route_block(num_tokens)
    weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    rec = torch.empty_like(ids) if record_ids else None
    a1, a1_scale, n_groups, n_quant = _quant_outputs(
        hidden_states if quantize else None, num_tokens
    )
    n_route = triton.cdiv(num_tokens, block_r)
    _route_kernel[(n_route + n_quant,)](
        router_logits,
        ws if ws is not None else router_logits,
        router_logits,
        correction_bias,
        weights,
        ids,
        rec if rec is not None else ids,
        num_token_non_padded if num_token_non_padded is not None else ids,
        dispatch_map if dispatch_map is not None else ids,
        hidden_states if quantize else weights,
        a1 if quantize else weights,
        a1_scale if quantize else ids,
        num_tokens,
        router_logits.stride(0),
        float(routed_scaling_factor),
        int(pad_id),
        n_groups,
        n_route,
        SPLIT_K=split_k,
        HAS_NTNP=num_token_non_padded is not None,
        PAD_WEIGHTS=bool(pad_weights),
        HAS_MAP=dispatch_map is not None,
        HAS_REC=record_ids,
        DO_QUANT=quantize,
        TOPK=topk,
        BLOCK_R=block_r,
        QG=_QUANT_GROUPS_PER_PROGRAM,
        num_warps=num_warps,
    )
    return router_logits, weights, ids, a1, a1_scale, rec


def _gate_partials_config(num_tokens: int):
    for max_tokens, config in _GATE_PARTIALS_BUCKETS:
        if num_tokens <= max_tokens:
            return config
    raise ValueError(
        f"{num_tokens} rows: the split-K gate serves at most {DSV4_GATE_PARTIALS_MAX_TOKENS}"
    )


def gate_partials_supported(*, num_tokens: int, hidden: int) -> bool:
    """Whether the split-K gate takes num_tokens rows of a hidden-wide input: a bucket covers
    the rows and its split_k * BK tiles the hidden width."""
    if not 0 < num_tokens <= DSV4_GATE_PARTIALS_MAX_TOKENS:
        return False
    split_k, _, _, bk, _, _ = _gate_partials_config(num_tokens)
    return hidden % (split_k * bk) == 0


def _gate_partials(x: torch.Tensor, w: torch.Tensor):
    num_tokens, hidden = x.shape
    n_out = w.shape[0]
    split_k, bm, bn, bk, num_warps, num_stages = _gate_partials_config(num_tokens)
    assert gate_partials_supported(num_tokens=num_tokens, hidden=hidden)
    assert n_out % bn == 0
    ws = torch.empty((split_k, num_tokens, n_out), dtype=torch.float32, device=x.device)
    _gate_partials_kernel[(n_out // bn, split_k, triton.cdiv(num_tokens, bm))](
        x,
        w,
        ws,
        num_tokens,
        K=hidden,
        N=n_out,
        K_SPLIT=hidden // split_k,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    logits = torch.empty((num_tokens, n_out), dtype=torch.bfloat16, device=x.device)
    return logits, ws, split_k


def dsv4_mega_hash_route_quant(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    *,
    pad_id: int,
    hidden_states: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    dispatch_map: Optional[torch.Tensor] = None,
    quantize: bool = False,
    record_ids: bool = False,
):
    """Hash-layer routing (``hash_topk_triton`` with no shared slot: ids tid2eid[input_ids],
    weights sqrt(softplus) renormalized to 1) with the same EPLB map / pad / quant epilogue as
    :func:`dsv4_mega_route_quant`; ``record_ids`` returns the mapped ids before the pad fill.

    Returns (weights fp32 [M, topk], ids int32 [M, topk], a1, a1_scale, recorder_ids)."""
    num_tokens = router_logits.shape[0]
    device = router_logits.device
    topk = tid2eid.shape[1]
    assert num_tokens > 0 and 0 < topk <= 8
    assert router_logits.shape[1] == DSV4_NUM_ROUTED_EXPERTS
    assert router_logits.stride(1) == 1
    assert tid2eid.dtype == torch.int32 and tid2eid.is_contiguous()
    assert input_ids.shape == (num_tokens,) and input_ids.is_contiguous()
    assert not record_ids or num_token_non_padded is not None
    _check_pad_inputs(num_token_non_padded, dispatch_map, device)
    weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    rec = torch.empty_like(ids) if record_ids else None
    a1, a1_scale, n_groups, n_quant = _quant_outputs(
        hidden_states if quantize else None, num_tokens
    )
    block_r, num_warps = _hash_block(num_tokens)
    n_route = triton.cdiv(num_tokens, block_r)
    _hash_route_kernel[(n_route + n_quant,)](
        router_logits,
        router_logits.stride(0),
        input_ids,
        tid2eid,
        weights,
        ids,
        rec if rec is not None else ids,
        num_token_non_padded if num_token_non_padded is not None else ids,
        dispatch_map if dispatch_map is not None else ids,
        hidden_states if quantize else router_logits,
        a1 if quantize else weights,
        a1_scale if quantize else ids,
        num_tokens,
        int(pad_id),
        n_groups,
        n_route,
        HAS_NTNP=num_token_non_padded is not None,
        HAS_MAP=dispatch_map is not None,
        HAS_REC=record_ids,
        DO_QUANT=quantize,
        TOPK=topk,
        BLOCK_R=block_r,
        QG=_QUANT_GROUPS_PER_PROGRAM,
        num_warps=num_warps,
    )
    return weights, ids, a1, a1_scale, rec
