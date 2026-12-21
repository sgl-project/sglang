# SPDX-License-Identifier: Apache-2.0
"""Persistent gfx950 monokernels for Ergo's 5-layer Qwen3 DSpark draft model.

Zero weight copies: reads SGLang's live row-major BF16 weights in place.

Two launches per draft step (s <= 16 rows, TP=8):
  1. `draft_front` (once, before layer 0 attention):
     input_layernorm(x) -> qkv_proj -> q_norm / k_norm + neox RoPE -> q, k, v.
  2. `draft_layer` (once per layer 0..4, right after layer i attention):
     o_proj + Peer AR1 -> fused residual + post_attention_layernorm ->
     gate_up_proj + SiLU*mul -> down_proj + Peer AR2 ->
     fused residual + next_input_layernorm (or final norm on layer 4) ->
     [if front != 0] next layer's qkv_proj + q_norm / k_norm + neox RoPE.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Mailbox, preg, publish, shift, sreg
from sgl_amd_mono.ergo.gfx950 import layout as L
from sgl_amd_mono.ergo.gfx950.base import (
    BLOCKS,
    THREADS,
    WAVES,
    pair_layout,
    peer_bases,
    row_sum,
)
from sgl_amd_mono.ergo.gfx950.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    ld_i32,
    ld_ptr64,
    mfma_bf16,
    rsrc,
    silu,
    st,
    traced,
    uniform,
    wave_sum,
    xshfl,
)
from sgl_amd_mono.ergo.gfx950.stages import allreduce as AR
from sgl_amd_mono.ergo.gfx950.stages import boundary as B
from sgl_amd_mono.ergo.gfx950.stages import front as F
from sgl_amd_mono.ergo.gfx950.stages import gemv

SOURCES = kernel_sources(__name__)
H = 8192
D = 128
ROWS = L.ROWS  # 16
NRED = L.NRED  # 64
COLS = L.COLS  # 128
DRAFT_TP = 8
DRAFT_INTER = 16384
DRAFT_I_LOCAL = DRAFT_INTER // DRAFT_TP  # 2048
DRAFT_GU_GROUPS = DRAFT_I_LOCAL // ROWS  # 128
DRAFT_MAX_TOKENS = 16
TAG_SLOTS = 256
FLAGS_OFF = 0
_STREAM = fx.Stream(None)


def _bf2(addr, col, cm=0):
    """Two BF16 values at element offset `col` (must be even) as FP32."""
    return bf2_f32(ld(addr, col // 2, fx.Int32, cm=cm))


def _pair(a, b):
    return bf16_pair(a, b).bitcast(fx.Int32)


def _f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def step_tag(epoch, slot):
    e = uniform(ld_i32(epoch, 0))
    return (e % (1 << 22)) * TAG_SLOTS + slot + 1


# ---------------------------------------------------------------- peer buffers
PEER_REGIONS = ("ar1", "ar2")


def draft_peer_layout(tp: int = DRAFT_TP):
    return pair_layout(
        {name: tp * DRAFT_MAX_TOKENS * H // 2 for name in PEER_REGIONS}.items(),
        start=guard.FLAG_BYTES,
    )


def _half_bytes(tp: int = DRAFT_TP):
    lay = draft_peer_layout(tp)
    return max(o + n for o, n in lay.values()) - guard.FLAG_BYTES


def draft_peer_buffer_bytes(tp: int = DRAFT_TP) -> int:
    return guard.FLAG_BYTES + 2 * _half_bytes(tp)


def arm_peer_regions(peer) -> None:
    peer.bytes[: guard.FLAG_BYTES].zero_()
    peer.bytes[guard.FLAG_BYTES :].fill_(255)


def _peers(peers, own, epoch, tp: int):
    play = draft_peer_layout(tp)
    half = _half_bytes(tp)
    par = uniform(ld_i32(epoch, 0)) % 2
    bases = peer_bases(peers, tp)
    out = {}
    for region in PEER_REGIONS:
        off = play[region][0]
        out[region] = [shift(preg(b, off, region), fx.Int64(par) * half) for b in bases]
        out[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
    return out


# ---------------------------------------------------------------- scratch
def draft_scratch_layout(s: int, tp: int = DRAFT_TP) -> dict:
    qr = F.qkv_rows(tp)
    lay = pair_layout(
        {
            "stat1": NRED * s * B.STAT_SLOTS,
            "stat2": NRED * s * B.STAT_SLOTS,
            "xqf": NRED,
            # gate + up partials for K half 1: 128 groups * s * 16 * 2
            "spart": DRAFT_GU_GROUPS * s * ROWS * 2,
            "hsf": DRAFT_GU_GROUPS,
            "fpart": s * qr * F.PARTS,
            "outf": NRED,
        }.items()
    )
    for name, nbytes in (
        ("res1", s * H * 2),  # bf16
        ("xbuf", s * H * 2),  # bf16
        ("hs", s * DRAFT_I_LOCAL * 2),  # bf16
    ):
        cur = max(o + n for o, n in lay.values())
        lay |= pair_layout([(name, nbytes // 8)], 16, cur)
    return lay


def draft_scratch_bytes(layout: dict) -> int:
    return max(o + n for o, n in layout.values())


MAILBOXES = ("stat1", "stat2", "xqf", "spart", "hsf", "fpart", "outf")
BUFFERS = ("res1", "xbuf", "hs")


# ---------------------------------------------------------------- stages
@traced
def _stage_rmsnorm_ar(c, region, stat_reg, flag_reg, j, res_in, w_norm, res_out, x_out):
    """CTAs 0..63: AR(region) -> res_new = bf16(res_in + ar) -> RMSNorm(res_new) * w_norm -> x_out."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    np_ = B.token_passes(s)
    col = j * COLS + 2 * lane
    w0, w1 = _bf2(w_norm, col)
    res_vals = []
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        r0, r1 = _bf2(res_in, t * H + col, cm=CM_DEV)
        lo, hi = AR.reduce(c, region, t, col, tt < s)
        z0 = bf16_round(r0 + bf16_round(lo))
        z1 = bf16_round(r1 + bf16_round(hi))
        res_vals.append((z0, z1))
        if tt < s:
            st(res_out, (t * H + col) // 2, _pair(z0, z1), cm=CM_DEV)
        B._put_stats(c, stat_reg, j, t, tt < s, [z0 * z0 + z1 * z1])
    B.load_stats(c, stat_reg, 1)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        if tt < s:
            z0, z1 = res_vals[p]
            r = B._rsq(c, B._stat(c, tt, 0))
            y0 = bf16_round(z0 * r * w0)
            y1 = bf16_round(z1 * r * w1)
            st(x_out, (tt * H + col) // 2, _pair(y0, y1), cm=CM_DEV)
    gpu.barrier()
    c["publish"](flag_reg, j, 1, tid == 0)


@traced
def _stage_rmsnorm_only(c, stat_reg, flag_reg, j, x_in, w_norm, x_out):
    """CTAs 0..63: RMSNorm(x_in) * w_norm -> x_out (no AR, no residual add)."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    np_ = B.token_passes(s)
    col = j * COLS + 2 * lane
    w0, w1 = _bf2(w_norm, col)
    xs = []
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        z0, z1 = _bf2(x_in, t * H + col)
        xs.append((z0, z1))
        B._put_stats(c, stat_reg, j, t, tt < s, [z0 * z0 + z1 * z1])
    B.load_stats(c, stat_reg, 1)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        if tt < s:
            z0, z1 = xs[p]
            r = B._rsq(c, B._stat(c, tt, 0))
            y0 = bf16_round(z0 * r * w0)
            y1 = bf16_round(z1 * r * w1)
            st(x_out, (tt * H + col) // 2, _pair(y0, y1), cm=CM_DEV)
    gpu.barrier()
    c["publish"](flag_reg, j, 1, tid == 0)


@traced
def _stage_gate_up(c, bid):
    """All 256 CTAs: gate_up_proj [4096, 8192] (K split 2 -> 128 groups x 2) + SiLU*mul -> hs [s, 2048]."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    rg = bid // 2  # 0..127
    kh = bid % 2  # 0 or 1
    part_k = H // 2  # 4096
    k0 = kh * part_k
    w_gu = c["args"]["w_gu"]
    ops_g = gemv.loads(lane, wave, w_gu, rg * ROWS, part_k, ldk=H, k0=k0)
    ops_u = gemv.loads(
        lane, wave, w_gu, (DRAFT_GU_GROUPS + rg) * ROWS, part_k, ldk=H, k0=k0
    )
    # Wait for xbuf from post_attention_layernorm
    if tid < NRED:
        c["poll"]([(c["xqf"], tid, 1)])
    gpu.barrier()

    # Read xbuf once for both gate and up
    per, n = gemv.chunks(part_k)
    g_lane = lane // ROWS
    t_lane = fx.min(lane % ROWS, s - 1)
    r_x = rsrc(c["xbuf"])
    acc_g = fx.Vector.filled(4, 0.0, fx.Float32)
    acc_u = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g_lane * 8
        for q in range_constexpr(4):
            xb = fx.Vector(
                bo.buffer_load(
                    r_x,
                    (t_lane * H + k0 + kk + 32 * q) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            acc_g = mfma_bf16(
                ops_g[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc_g
            )
            acc_u = mfma_bf16(
                ops_u[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc_u
            )

    red_stride = WAVES * 64 * 4
    fx.ptr_store(acc_g, red + (wave * 64 + lane) * 4)
    fx.ptr_store(acc_u, red + (red_stride + (wave * 64 + lane) * 4))
    gpu.barrier()

    if kh == 1:
        if tid < ROWS * s:
            r, ti = tid % ROWS, tid // ROWS
            base = (rg * s + ti) * ROWS * 2 + 2 * r
            c["put"](c["spart"], base, row_sum(red, r, ti))
            c["put"](c["spart"], base + 1, row_sum(red + red_stride, r, ti))
    if kh == 0:
        if tid < (ROWS // 2) * s:
            rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
            base = (rg * s + ti) * ROWS * 2 + 4 * rp
            got = c["poll"]([(c["spart"], base + d, 1) for d in range(4)])
            vs = []
            for d in range_constexpr(2):
                r = 2 * rp + d
                gv = bf16_round(row_sum(red, r, ti) + _f32_of(got[2 * d][0]))
                uv = bf16_round(
                    row_sum(red + red_stride, r, ti) + _f32_of(got[2 * d + 1][0])
                )
                vs.append(bf16_round(silu(gv) * uv))
            st(
                c["hs"],
                (ti * DRAFT_I_LOCAL + rg * ROWS + 2 * rp) // 2,
                _pair(vs[0], vs[1]),
                cm=CM_DEV,
            )
        gpu.barrier()
        c["publish"](c["hsf"], rg, 1, tid == 0)
    gpu.barrier()


@traced
def _stage_down(c, bid):
    """All 256 CTAs: down_proj [8192, 2048] (2 row-groups/CTA) -> Peer AR2."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    w_down = c["args"]["w_down"]
    ops0 = gemv.loads(lane, wave, w_down, bid * ROWS, DRAFT_I_LOCAL)
    ops1 = gemv.loads(lane, wave, w_down, (bid + BLOCKS) * ROWS, DRAFT_I_LOCAL)
    if tid < DRAFT_GU_GROUPS:
        c["poll"]([(c["hsf"], tid, 1)])
    gpu.barrier()

    per, n = gemv.chunks(DRAFT_I_LOCAL)
    g_lane = lane // ROWS
    t_lane = fx.min(lane % ROWS, s - 1)
    r_hs = rsrc(c["hs"])
    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g_lane * 8
        for q in range_constexpr(4):
            xb = fx.Vector(
                bo.buffer_load(
                    r_hs,
                    (t_lane * DRAFT_I_LOCAL + kk + 32 * q) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            acc0 = mfma_bf16(
                ops0[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc0
            )
            acc1 = mfma_bf16(
                ops1[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc1
            )

    red_stride = WAVES * 64 * 4
    fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
    fx.ptr_store(acc1, red + (red_stride + (wave * 64 + lane) * 4))
    gpu.barrier()
    half_thr = (ROWS // 2) * s
    if tid < 2 * half_thr:
        j = tid // half_thr
        rem = tid % half_thr
        ti, rp = rem // (ROWS // 2), rem % (ROWS // 2)
        rg = bid + BLOCKS * j
        rptr = red + j * red_stride
        v0 = bf16_round(row_sum(rptr, 2 * rp, ti))
        v1 = bf16_round(row_sum(rptr, 2 * rp + 1, ti))
        AR.push(c, "ar2", ti, rg * ROWS + 2 * rp, [v0, v1])
    gpu.barrier()


@traced
def _stage_head_neox(c, h):
    """Head task h (8 Q, 1 K, 1 V): BF16 q_norm/k_norm + neox RoPE -> q_out/k_out/v_out."""
    s, lane, wave, tp = c["S"], c["lane"], c["wave"], c["tp"]
    a = c["args"]
    qh, kvh, qr = L.qh(tp), L.kvh(tp), F.qkv_rows(tp)
    is_q = h < qh
    is_k = (h >= qh) & (h < qh + kvh)
    kv_h = is_k.select(h - qh, h - (qh + kvh))
    w_ptr = is_q.select(a["q_norm_w"], a["k_norm_w"])
    # Load BF16 weights at lane (0..63) and lane + 64 (64..127)
    # Note: w_ptr is [128] bf16; load i32 at (lane//2) and extract lo/hi
    w0_word = ld(w_ptr, lane // 2, fx.Int32)
    w0_lo, w0_hi = bf2_f32(w0_word)
    w0 = ((lane & 1) != 0).select(w0_hi, w0_lo)
    w1_word = ld(w_ptr, (lane + 64) // 2, fx.Int32)
    w1_lo, w1_hi = bf2_f32(w1_word)
    w1 = ((lane & 1) != 0).select(w1_hi, w1_lo)

    for p in range_constexpr(-(-s // WAVES)):
        t = wave + WAVES * p
        if t < s:
            # Poll K parts for col = lane and col = lane + 64
            e0 = (t * qr + h * D + lane) * F.PARTS
            e1 = (t * qr + h * D + lane + 64) * F.PARTS
            g0 = c["poll"]([(c["fpart"], e0, 2), (c["fpart"], e0 + 2, 2)])
            g1 = c["poll"]([(c["fpart"], e1, 2), (c["fpart"], e1 + 2, 2)])
            x0 = (
                _f32_of(g0[0][0])
                + _f32_of(g0[0][1])
                + _f32_of(g0[1][0])
                + _f32_of(g0[1][1])
            )
            x1 = (
                _f32_of(g1[0][0])
                + _f32_of(g1[0][1])
                + _f32_of(g1[1][0])
                + _f32_of(g1[1][1])
            )
            x0, x1 = bf16_round(x0), bf16_round(x1)
            r = hw_rsq(
                wave_sum(x0 * x0 + x1 * x1) * fx.Float32(1.0 / D) + fx.Float32(c["eps"])
            )
            n0, n1 = bf16_round(x0 * r * w0), bf16_round(x1 * r * w1)
            pos = ld(a["positions"], 2 * t, fx.Int32)
            cs = bf16_round(ld(a["cos_sin"], pos * D + lane, fx.Float32))
            sn = bf16_round(ld(a["cos_sin"], pos * D + 64 + lane, fx.Float32))
            # Neox RoPE: (n0, n1) = (x[lane], x[lane + 64])
            y0 = bf16_round(n0 * cs) - bf16_round(n1 * sn)
            y1 = bf16_round(n1 * cs) + bf16_round(n0 * sn)
            y0 = (is_q | is_k).select(y0, x0)
            y1 = (is_q | is_k).select(y1, x1)
            # Pack adjacent lanes (2k, 2k+1) for coalesced BF16 pair stores
            y0_nbr = xshfl(y0, 1)
            y1_nbr = xshfl(y1, 1)
            if (lane & 1) == 0:
                p0 = _pair(y0, y0_nbr)
                p1 = _pair(y1, y1_nbr)
                if is_q:
                    base = (t * qh + h) * (D // 2)
                    st(a["q_out"], base + lane // 2, p0)
                    st(a["q_out"], base + 32 + lane // 2, p1)
                if is_k:
                    base = (t * kvh + kv_h) * (D // 2)
                    st(a["k_out"], base + lane // 2, p0)
                    st(a["k_out"], base + 32 + lane // 2, p1)
                if ~(is_q | is_k):
                    base = (t * kvh + kv_h) * (D // 2)
                    st(a["v_out"], base + lane // 2, p0)
                    st(a["v_out"], base + 32 + lane // 2, p1)


# ---------------------------------------------------------------- build kernels
class DraftBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int = DRAFT_TP
    eps: float = 1e-12
    fault_site: int = 0
    fault_after: int = 0
    stop: bool = True


FRONT_ABI = (
    "x_in",
    "in_w",
    "out",
    "w_qkv",
    "q_norm_w",
    "k_norm_w",
    "cos_sin",
    "positions",
    "q_out",
    "k_out",
    "v_out",
    "scratch",
    "epoch",
    "layer",
)

LAYER_ABI = (
    "core",
    "residual",
    "w_o",
    "post_attn_w",
    "w_gu",
    "w_down",
    "next_w",
    "out",
    "res_out",
    "w_qkv",
    "q_norm_w",
    "k_norm_w",
    "cos_sin",
    "positions",
    "q_out",
    "k_out",
    "v_out",
    "scratch",
    "peers",
    "rank",
    "epoch",
    "layer",
    "front",
)

_BUILT_FRONT: dict = {}
_BUILT_LAYER: dict = {}


def build_draft_front(key: DraftBuild):
    if key in _BUILT_FRONT:
        return _BUILT_FRONT[key]
    s, tp = key.tokens, key.tp
    L.need(tp == DRAFT_TP, f"draft tp {tp} != {DRAFT_TP}")
    L.need(1 <= s <= DRAFT_MAX_TOKENS, f"{s} rows out of 1..{DRAFT_MAX_TOKENS}")
    sp = L.s_pad(s)
    scr = draft_scratch_layout(s, tp)

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]

    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=f"ergo_draft_front_tp{tp}_s{s}", known_block_size=[THREADS, 1, 1])
    def kfront(
        x_in: Int64,
        in_w: Int64,
        out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        mb = Mailbox(step_tag(epoch, layer))
        c = {
            "S": s,
            "s_pad": sp,
            "tp": tp,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "eps": key.eps,
            "put": mb.put,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "poll_masked": mb.poll_masked,
            "publish": lambda a, i, v, who: publish(mb.put, a, i, v, who),
            "red": lds.red.ptr,
            "stats": lds.stats.ptr,
            "args": {
                "out": out,
                "w_qkv": w_qkv,
                "q_norm_w": q_norm_w,
                "k_norm_w": k_norm_w,
                "cos_sin": cos_sin,
                "positions": positions,
                "q_out": q_out,
                "k_out": k_out,
                "v_out": v_out,
            },
        }
        for region in MAILBOXES:
            c[region] = sreg(scratch, scr[region][0], region)
        for buf in BUFFERS:
            c[buf] = scratch + fx.Int64(scr[buf][0])

        if bid < NRED:
            _stage_rmsnorm_only(c, c["stat1"], c["outf"], bid, x_in, in_w, out)
        if (bid >= F.F0) & (bid < F.N0):
            fops = F.loads(c, bid - F.F0)
            F.wait_out(c)
            F.stage_gemv(c, bid - F.F0, fops)
        if (bid >= F.N0) & (bid < F.N0 + F.heads(tp)):
            _stage_head_neox(c, bid - F.N0)

    @flyc.jit
    def launch(
        x_in: Int64,
        in_w: Int64,
        out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kfront(
            x_in,
            in_w,
            out,
            w_qkv,
            q_norm_w,
            k_norm_w,
            cos_sin,
            positions,
            q_out,
            k_out,
            v_out,
            scratch,
            epoch,
            layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILT_FRONT[key] = launch
    return launch


def build_draft_layer(key: DraftBuild):
    if key in _BUILT_LAYER:
        return _BUILT_LAYER[key]
    s, tp = key.tokens, key.tp
    L.need(tp == DRAFT_TP, f"draft tp {tp} != {DRAFT_TP}")
    L.need(1 <= s <= DRAFT_MAX_TOKENS, f"{s} rows out of 1..{DRAFT_MAX_TOKENS}")
    core_k = L.core(tp)
    sp = L.s_pad(s)
    scr = draft_scratch_layout(s, tp)

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        xl: fx.Array[fx.Int32, s * (core_k + gemv.LDS_PAD) // 2, 16]
        stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]

    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site or None

    @flyc.kernel(name=f"ergo_draft_layer_tp{tp}_s{s}", known_block_size=[THREADS, 1, 1])
    def klayer(
        core: Int64,
        residual: Int64,
        w_o: Int64,
        post_attn_w: Int64,
        w_gu: Int64,
        w_down: Int64,
        next_w: Int64,
        out: Int64,
        res_out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        front: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        mb = Mailbox(step_tag(epoch, layer))
        own = ld_ptr64(peers, rank)
        with guard.scope(
            guard.Guard(
                epoch,
                own=own,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=FLAGS_OFF,
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            c = {
                "S": s,
                "s_pad": sp,
                "tp": tp,
                "core": core_k,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rank": rank,
                "eps": key.eps,
                "put": mb.put,
                "put_words": mb.put_words,
                "poll": mb.poll,
                "poll_masked": mb.poll_masked,
                "publish": lambda a, i, v, who: publish(mb.put, a, i, v, who),
                "red": lds.red.ptr,
                "xl": lds.xl.ptr,
                "stats": lds.stats.ptr,
                "peer": _peers(peers, own, epoch, tp),
                "args": {
                    "core": core,
                    "residual": residual,
                    "w_o": w_o,
                    "post_attn_w": post_attn_w,
                    "w_gu": w_gu,
                    "w_down": w_down,
                    "next_w": next_w,
                    "out": out,
                    "res_out": res_out,
                    "w_qkv": w_qkv,
                    "q_norm_w": q_norm_w,
                    "k_norm_w": k_norm_w,
                    "cos_sin": cos_sin,
                    "positions": positions,
                    "q_out": q_out,
                    "k_out": k_out,
                    "v_out": v_out,
                },
            }
            for region in MAILBOXES:
                c[region] = sreg(scratch, scr[region][0], region)
            for buf in BUFFERS:
                c[buf] = scratch + fx.Int64(scr[buf][0])

            # 1. o_proj + Peer AR1
            B.run_oproj(c, B.o_issue(c))
            # 2. Post-attention residual + RMSNorm (CTAs 0..63)
            if bid < NRED:
                _stage_rmsnorm_ar(
                    c,
                    "ar1",
                    c["stat1"],
                    c["xqf"],
                    bid,
                    residual,
                    post_attn_w,
                    c["res1"],
                    c["xbuf"],
                )
            # 3. gate_up + SiLU*mul (all 256 CTAs)
            _stage_gate_up(c, bid)
            # 4. down_proj + Peer AR2 (all 256 CTAs)
            _stage_down(c, bid)
            # 5. Next input_layernorm or final_norm (CTAs 0..63)
            if bid < NRED:
                _stage_rmsnorm_ar(
                    c,
                    "ar2",
                    c["stat2"],
                    c["outf"],
                    bid,
                    c["res1"],
                    next_w,
                    res_out,
                    out,
                )
            # 6. Next layer's QKV + QK-norm + neox RoPE
            if front != 0:
                if (bid >= F.F0) & (bid < F.N0):
                    fops = F.loads(c, bid - F.F0)
                    F.wait_out(c)
                    F.stage_gemv(c, bid - F.F0, fops)
                if (bid >= F.N0) & (bid < F.N0 + F.heads(tp)):
                    _stage_head_neox(c, bid - F.N0)

    @flyc.jit
    def launch(
        core: Int64,
        residual: Int64,
        w_o: Int64,
        post_attn_w: Int64,
        w_gu: Int64,
        w_down: Int64,
        next_w: Int64,
        out: Int64,
        res_out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        front: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        klayer(
            core,
            residual,
            w_o,
            post_attn_w,
            w_gu,
            w_down,
            next_w,
            out,
            res_out,
            w_qkv,
            q_norm_w,
            k_norm_w,
            cos_sin,
            positions,
            q_out,
            k_out,
            v_out,
            scratch,
            peers,
            rank,
            epoch,
            layer,
            front,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILT_LAYER[key] = launch
    return launch


def run_draft_front(key: DraftBuild, tensors: dict, *, scratch, epoch, layer=0):
    vals = {n: t.data_ptr() for n, t in tensors.items()}
    vals |= {"scratch": scratch.data_ptr(), "epoch": epoch.data_ptr(), "layer": layer}
    _run_compiled(
        build_draft_front(key),
        *[vals[n] for n in FRONT_ABI],
        torch.cuda.current_stream(),
    )


def run_draft_layer(
    key: DraftBuild, tensors: dict, *, scratch, peers, rank, epoch, layer, front=False
):
    vals = {n: t.data_ptr() for n, t in tensors.items()}
    vals |= {
        "scratch": scratch.data_ptr(),
        "peers": peers.data_ptr(),
        "rank": rank,
        "epoch": epoch.data_ptr(),
        "layer": layer,
        "front": int(front),
    }
    if not front:
        vals.update(dict.fromkeys(("w_qkv", "q_norm_w", "k_norm_w", "cos_sin"), 0))
    _run_compiled(
        build_draft_layer(key),
        *[vals[n] for n in LAYER_ABI],
        torch.cuda.current_stream(),
    )
