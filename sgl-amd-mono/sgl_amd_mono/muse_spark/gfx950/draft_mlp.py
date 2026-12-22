# SPDX-License-Identifier: Apache-2.0
"""D-MLP: one DFlash2 draft layer's MLP half as one launch, for S = ``tokens`` rows
(a block of 8 consecutive rows a request), on a rank of a TP group::

    res' = bf16(res + attn_out)                     (the fused add of the post norm)
    h    = RMSNorm(res') w_post                      (eps 1e-5, bf16)
    delta = h W_kp^T                                 (2048: side x tap x group)
    hc   = conv0(h): (base[0][tap] + delta[token, 0, tap, g]) . h[token - tap] in the block
    g, u = hc W_gu^T (3584 gate rows, 3584 up rows a rank), a = silu(g) u (bf16)
    d    = a W_down^T                                (this rank's partial, 8192)
    d    = sum over the ranks (bf16 pairs through the peer regions, rank order)
    out  = conv1(d) with side 1's coefficients        (bf16)

Stages (every CTA; 256 CTAs, one task each): S0 norm statistics (the K parts'
sums of squares through the mailbox) and the coefficient GEMV (16 row groups of
128 rows x 16 K parts; fp32 partials); S1 the coefficients' reduce (8 rows a
CTA); S2 conv0 on this K part and the gate / up GEMV (16 x 448 rows x 16 K parts,
28 tiles in rounds of 7); S3 the reduce + silu (14 dims a CTA, bf16 pairs); S4 the
down GEMV (7 K parts of 512 x 32 row groups of 256 rows, 224 tasks); S5 the reduce
(32 rows a CTA), the push to every rank, the ranks' sum, conv1 and the output.
Seven mailbox hops; ~280 MB of weights a layer a rank stream once.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf2_f32,
    bf16_round,
    butterfly,
    hw_rsq,
    mfma_bf16,
    peer_bases,
    row_sum,
    rsrc,
    sum_partials,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Addr, Mailbox, Space, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx950.config import LAYER_SLOTS, MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx950.device import (
    TRACE_LAYERS,
    TRACE_SLOTS,
    lds_barrier,
    lds_dma_4,
    lds_dma_16,
    poll_flags,
    release_stores,
    stamp,
    step_tag,
)
from sgl_amd_mono.muse_spark.gfx950.layout import (
    RED_FLOATS,
    TILE,
    scratch_bytes,
    token_tiles,
)
from sgl_amd_mono.muse_spark.gfx950.stages.ffn import poll_zs, zs_enc
from sgl_amd_mono.muse_spark.gfx950.stages.post_attn import (
    acc_row_sum,
    acc_store,
    sigmoid,
)

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# ---------------------------------------------------------------- the draft's shapes (a rank of TP 8)
H = 8192  # hidden
I = 3584  # intermediate a rank (28672 / 8)
GU_ROWS = 2 * I  # the merged gate (first) and up rows
GROUP = 16  # channels a convolution group
GROUPS = H // GROUP  # 512
TAPS = 2
SIDES = 2
COEF_ROWS = (
    SIDES * TAPS * GROUPS
)  # 2048: the kernel projection's rows, (side, tap, group)
BLOCK = 8  # rows a request: the convolution shifts within it
EPS = 1e-5
ROWS = 16  # an MFMA tile's rows
K_PARTS, K_PART, K_PER_WAVE, K_STEP = 16, 512, 64, 32
K_STEPS = K_PER_WAVE // K_STEP  # 2
C_ROWS, C_TILES = 128, 8  # a coefficient GEMV task's rows
G_ROWS, G_TILES, G_ROUND = (
    448,
    28,
    4,
)  # a gate / up GEMV task's rows, in rounds of 4 tiles (32 + 32 VGPRs in flight)
D_KPARTS, D_RGS, D_ROWS, D_TILES, D_ROUND = (
    7,
    32,
    256,
    16,
    4,
)  # the down GEMV: 224 tasks, rounds of 4 tiles
D_TASKS = D_KPARTS * D_RGS
C_RED, G_RED, D_RED = (
    COEF_ROWS // BLOCKS,
    I // BLOCKS,
    H // BLOCKS,
)  # rows a reducer CTA: 8, 14, 32
RED_TILES = max(
    C_TILES, G_ROUND, D_ROUND
)  # reduction row sets in LDS (the coefficient task's 8)
assert K_PARTS * K_PART == H and C_TILES * ROWS == C_ROWS and 16 * C_ROWS == COEF_ROWS
assert G_TILES * ROWS == G_ROWS and 16 * G_ROWS == GU_ROWS and G_TILES % G_ROUND == 0
assert (
    D_KPARTS * K_PART == I
    and D_RGS * D_ROWS == H
    and D_TILES * ROWS == D_ROWS
    and D_TILES % D_ROUND == 0
)
assert D_TASKS <= BLOCKS and G_RED % 2 == 0 and D_RED % 2 == 0 and THREADS == 64 * WAVES


def dm_scratch_layout() -> dict:
    """D-MLP's scratch regions (pairs), sized for MAX_TOKENS: the K parts' sums of
    squares, the coefficient partials and sums, the gate / up partials, the
    activations (bf16 pairs), the down partials, the trace."""
    return pair_layout(
        [
            ("dm_ss", K_PARTS * MAX_TOKENS),
            ("dm_cpart", K_PARTS * MAX_TOKENS * COEF_ROWS),
            ("dm_coef", MAX_TOKENS * COEF_ROWS),
            ("dm_gpart", K_PARTS * MAX_TOKENS * GU_ROWS),
            ("dm_act", MAX_TOKENS * I // 2),
            ("dm_dpart", D_KPARTS * MAX_TOKENS * H),
            ("dm_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
        ],
        align=256,
    )


def dm_sym_layout(npes: int) -> dict:
    """A rank's peer-symmetric regions: ``dm`` [source rank][token][H / 2] bf16 pairs,
    ``dmc`` the coefficients [token][COEF_ROWS] (each rank pushes its rows), ``dmo``
    out [token][H / 2] bf16 pairs (each column block's owner pushes it)."""
    return pair_layout(
        [
            ("dm", npes * MAX_TOKENS * H // 2),
            ("dmc", MAX_TOKENS * COEF_ROWS),
            ("dmo", MAX_TOKENS * H // 2),
        ],
        align=256,
    )


def owner_of(c: dict, bid):
    """The rank that sums CTA ``bid``'s column block of a TP sum (``BLOCKS / W`` blocks a
    rank), and whether it is this one."""
    owner = bid // (BLOCKS // c["W"])
    return owner, c["rank"] == owner


def rank_region(regions, rank):
    """``regions[rank]`` (one a rank) for a traced ``rank``."""
    v = regions[0].value
    for pe in range(1, len(regions)):
        v = (rank == pe).select(regions[pe].value, v)
    return Addr(regions[0].region, regions[0].space, v)


def coef_shard(c: dict, npes: int, rank, own=None, peers=None) -> dict:
    """``c`` with its coefficient GEMV's share: with ``peers`` (the ranks'
    ``own``-like regions) this rank computes rows ``COEF_ROWS / npes`` rank .. of
    the kernel projection and pushes them to every rank (the same per-row
    arithmetic as one rank computing all: the weights are replicated); ``own``
    is polled. Else the rows are all its own, in ``c["coef"]`` (scratch)."""
    rows = COEF_ROWS // npes if peers is not None else COEF_ROWS
    assert rows % BLOCKS == 0
    c.update(c_rows=rows // 16, c_tiles=rows // 16 // ROWS, c_red=rows // BLOCKS)
    if peers is None:
        c.update(coef_row0=0, coef_puts=[c["coef"]], coef_W=1, coef_rank=0)
    else:
        c.update(
            coef_row0=rank * rows,
            coef=own,
            coef_puts=peers,
            coef_W=npes,
            coef_rank=rank,
        )
    return c


def dm_sym_bytes(npes: int) -> int:
    return scratch_bytes(dm_sym_layout(npes))


def dm_lds(tokens: int):
    S = tokens

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, RED_TILES * RED_FLOATS, 16]
        hbuf: fx.Array[fx.BFloat16, S * K_PART, 16]  # h, then hc, of this K part
        ssl: fx.Array[fx.Float32, S * K_PARTS, 16]  # the K parts' sums of squares
        nf: fx.Array[fx.Float32, S, 16]  # 1 / rms a token
        cf: fx.Array[
            fx.Float32, S * TAPS * (K_PART // GROUP), 16
        ]  # side 0 deltas of this K part's groups
        dbuf: fx.Array[fx.Float32, S * D_RED, 16]  # the summed down rows of this CTA
        cf1: fx.Array[
            fx.Float32, S * TAPS * (D_RED // GROUP), 16
        ]  # side 1 deltas of this CTA's groups
        dpre: fx.Array[
            fx.Int32, D_ROUND * K_STEPS * THREADS * 4, 16
        ]  # the down GEMV's first round (``w_dma``)

    return Lds


LDS_BYTES = 160 * 1024  # a gfx950 workgroup's LDS


def dm_lds_bytes(tokens: int) -> int:
    S = tokens
    return (RED_TILES * RED_FLOATS + S * K_PARTS + S + S * TAPS * (K_PART // GROUP) + S * D_RED + S * TAPS * (D_RED // GROUP) + D_ROUND * K_STEPS * THREADS * 4) * 4 + S * K_PART * 2 + 8 * 16  # fmt: skip


# ---------------------------------------------------------------- shared pieces
def gemv_k(lane, wave, kpart, kc):
    return kpart * K_PART + wave * K_PER_WAVE + kc * K_STEP + 8 * (lane // 16)


def w_loads(c, w, width, row0, tiles, kpart, nbytes=None):
    """Weight tiles ``row0 + 16 it + l16`` over this wave's K steps of part ``kpart`` of
    a row-major bf16 [*, width] matrix: ``[tile][step]`` 16 B a lane, in flight
    (``nbytes``: the matrix's bytes, 0 to load nothing: zeros)."""
    lane, wave = c["lane"], c["wave"]
    r_w = rsrc(w, nbytes)
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (
                        (row0 + it * ROWS + lane % 16) * width
                        + gemv_k(lane, wave, kpart, kc)
                    )
                    // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )  # fmt: skip
            )
            for kc in range(K_STEPS)
        ]
        for it in range(tiles)
    ]


POLL_WAVES = 2  # the waves that poll a stage's hand-offs (``poll_items``)


def w_dma(c, w, width, row0, tiles, kpart, lds):
    """``w_loads``' tiles into LDS by DMA instead of registers (each lane's 16 B at
    ``lds`` + 1 KB (tile, step, wave) + 16 B lane): ``w_lds`` reads them back. The
    compiler does not count these loads: ``s_waitcnt vmcnt(0)`` before ``w_lds``."""
    lane, wave = c["lane"], c["wave"]
    r_w = rsrc(w)
    for it in range_constexpr(tiles):
        for kc in range_constexpr(K_STEPS):
            voff = (
                ((row0 + it * ROWS + lane % 16) * width + gemv_k(lane, wave, kpart, kc))
                // 2
                * 4
            )
            lds_dma_16(r_w, lds + ((it * K_STEPS + kc) * WAVES + wave) * 256, voff)


def w_lds(c, lds, tiles):
    """``w_dma``'s tiles as ``w_loads`` returns them."""
    lane, wave = c["lane"], c["wave"]
    V4I = fx.Vector.make_type(4, fx.Int32)
    return [
        [
            fx.Vector(
                fx.ptr_load(
                    lds + (((it * K_STEPS + kc) * WAVES + wave) * 256 + 4 * lane),
                    result_type=V4I,
                )
            )
            for kc in range(K_STEPS)
        ]  # fmt: skip
        for it in range(tiles)
    ]


def w_loads_split(c, w, width, row0, tiles, kpart, late: bool):
    """``w_loads`` on the waves past the poll waves (``late`` False) or on the poll
    waves only (``late``): the other waves' loads are empty (zeros, no memory
    traffic). A wave's loads return in order, so a prefetch delays the polls
    issued after it: the poll waves issue their share after their polls, and
    ``w_join`` puts the halves together."""
    wave = uniform(c["wave"])
    live = (wave < POLL_WAVES) if late else (wave >= POLL_WAVES)
    return w_loads(
        c, w, width, row0, tiles, kpart, live.select(fx.Int32(0x7FFFFFFF), fx.Int32(0))
    )


def w_join(a, b):
    """Two ``w_loads_split`` halves (one of each pair zeros) as one ``w_loads``."""
    return [
        [
            fx.Vector.from_elements(
                [fx.Int32(x[e]) | fx.Int32(y[e]) for e in range(4)], fx.Int32
            )
            for x, y in zip(ra, rb)
        ]
        for ra, rb in zip(a, b)
    ]


@flyc.jit
def poll_items(c, n, specs_of, use, masked: bool = False):
    """Items 0 .. n polled on the poll waves (a batch of items a thread, one round
    trip): ``specs_of(idx)`` its mailbox specs, ``use(idx, got)`` its values."""
    tid, PT = c["tid"], POLL_WAVES * 64
    per = -(-n // PT)
    if tid < min(n, PT):
        idxs = [fx.min(tid + q * PT, n - 1) for q in range(per)]
        specs = [specs_of(i) for i in idxs]
        flat = [s for sp in specs for s in sp]
        if const_expr(masked):
            got = []
            for s0 in range_constexpr(0, len(flat), 8):
                got.extend(c["poll_masked"](flat[s0 : s0 + 8]))
        else:
            got = c["poll"](flat, batch=len(flat))
        at = 0
        for q in range_constexpr(per):
            k = len(specs[q])
            if tid + q * PT < n:
                use(idxs[q], got[at : at + k])
            at += k


@flyc.jit
def gemv_tiles(c, w, xb_of, tiles, publish):
    """The MFMA tiles of a round: ``w[tile][step]`` weights, ``xb_of(t)`` the B
    operands of token tile t ([step]), the waves' accumulators summed through
    ``red`` and ``publish(tile, r, tk, v)`` called for every (row, token) of the
    round. Two barriers a token tile."""
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    for t in range_constexpr(token_tiles(S)):
        xb = xb_of(t)
        for it in range_constexpr(tiles):
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for kc in range_constexpr(K_STEPS):
                acc = mfma_bf16(w[it][kc].bitcast(fx.BFloat16), xb[kc], acc)
            acc_store(red + it * RED_FLOATS, wave, lane, acc)
        lds_barrier()
        nt = min(TILE, S - t * TILE)
        n_out = tiles * ROWS * nt
        for p in range_constexpr(-(-n_out // THREADS)):
            idx = tid + p * THREADS
            if idx < n_out:
                r = idx % (tiles * ROWS)
                tk = t * TILE + idx // (tiles * ROWS)
                v = acc_row_sum(
                    red + (r // ROWS) * RED_FLOATS, r % ROWS, idx // (tiles * ROWS)
                )
                publish(r, tk, v)
        lds_barrier()  # ``red`` is reused


def lds_b(c, base, tok_of, k_of):
    """B operands from LDS bf16 rows: token ``tok_of(t)`` of tile t, 8 values at ``k_of(kc)``."""
    V8B = fx.Vector.make_type(8, fx.BFloat16)

    def xb_of(t):
        tok = tok_of(t)
        return [
            fx.Vector(fx.ptr_load(base + (tok * K_PART + k_of(kc)), result_type=V8B))
            for kc in range(K_STEPS)
        ]

    return xb_of


# ---------------------------------------------------------------- S0: the norm, the coefficient GEMV
@flyc.jit
def stage_norm(c, rg, kp):
    """res' = bf16(res + attn_out) on this K part (row group 0 writes it out), the
    K part's sums of squares published (row group 0), every part's polled; h =
    RMSNorm(res') w_post -> ``hbuf``."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    put, poll, hbuf, ssl, nf = c["put"], c["poll"], c["hbuf"], c["ssl"], c["nf"]
    a = c["args"]
    V8B = fx.Vector.make_type(8, fx.BFloat16)
    ch = kp * K_PART + 8 * lane  # this lane's eight channels
    r_res, r_attn, r_out = rsrc(a["res"]), rsrc(a["attn_out"]), rsrc(a["res_out"])
    wv = fx.Vector(
        bo.buffer_load(rsrc(a["w_post"]), ch // 2, vec_width=4, dtype=T.i32)
    ).bitcast(fx.BFloat16)
    xcm = 0
    ocm = c.get("xcm", 0)  # res_out for a later D-pre of this launch: past the L2
    if const_expr(c.get("aflag") is not None):
        # res and attn_out from this launch (D-pre's CTA kp, D-post's CTAs of this K part)
        poll_flags(c, [(c["aflag"], kp * (BLOCKS // K_PARTS), BLOCKS // K_PARTS)])
        xcm = CM_DEV
    TPW = S // WAVES  # tokens a wave
    rp = []
    for j in range_constexpr(TPW):
        t = wave + WAVES * j
        rv = fx.Vector(
            bo.buffer_load(
                r_res, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm
            )
        ).bitcast(fx.BFloat16)
        av = fx.Vector(
            bo.buffer_load(
                r_attn, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm
            )
        ).bitcast(fx.BFloat16)
        r8 = [bf16_round(fx.Float32(rv[e]) + fx.Float32(av[e])) for e in range(8)]
        ss = r8[0] * r8[0]
        for e in range_constexpr(1, 8):
            ss = ss + r8[e] * r8[e]
        ss = butterfly(ss, (1, 2, 4, 8, 16, 32))
        if rg == 0:
            bo.buffer_store(fx.Vector.from_elements(r8, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32), r_out, (t * H + ch) // 2, cache_modifier=ocm)  # fmt: skip
            if lane == 0:
                put(c["ss"], kp * MAX_TOKENS + t, ss)
        rp.append(r8)
    # every part's sum of squares of every token
    poll_items(
        c, S * K_PARTS, lambda idx: [(c["ss"], (idx % K_PARTS) * MAX_TOKENS + idx // K_PARTS, 1)],
        lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), ssl + idx),
    )  # fmt: skip
    lds_barrier()
    if tid < S:
        tot = fx.ptr_load(ssl + tid * K_PARTS)
        for p in range_constexpr(1, K_PARTS):
            tot = tot + fx.ptr_load(ssl + (tid * K_PARTS + p))
        fx.ptr_store(hw_rsq(tot / float(H) + EPS), nf + tid)
    lds_barrier()
    for j in range_constexpr(TPW):
        t = wave + WAVES * j
        f = fx.ptr_load(nf + t)
        hv = fx.Vector.from_elements(
            [rp[j][e] * f * fx.Float32(wv[e]) for e in range(8)], fx.Float32
        ).to(fx.BFloat16)
        fx.ptr_store(hv, hbuf + (t * K_PART + 8 * lane))
    lds_barrier()


@flyc.jit
def stage_coef(c, rg, kp, w):
    """The coefficient GEMV task (``rg``, ``kp``): rows 128 rg .. of W_kp over K part
    kp against h; fp32 partials to ``dm_cpart`` [kp][token][row]."""
    S, lane, wave, put = c["S"], c["lane"], c["wave"], c["put"]
    cpart = c["cpart"]

    def tok_of(t):
        return fx.min(t * TILE + lane % 16, S - 1)

    def k_of(kc):
        return wave * K_PER_WAVE + kc * K_STEP + 8 * (lane // 16)

    row0 = c["coef_row0"] + rg * c["c_rows"]

    def publish(r, tk, v):
        put(cpart, (kp * MAX_TOKENS + tk) * COEF_ROWS + row0 + r, v)

    gemv_tiles(c, w, lds_b(c, c["hbuf"], tok_of, k_of), c["c_tiles"], publish)


# ---------------------------------------------------------------- S1: the coefficients
@flyc.jit
def stage_coef_reduce(c, bid):
    """Rows ``c_red`` bid .. of this rank's coefficients for every token: the K parts'
    partials summed in part order -> every ``coef_puts`` region [token][row] (fp32)
    and, with a ``coef_out`` argument (D-pre: D-post reads it), the plain fp32
    [S, COEF_ROWS] tensor."""
    S, tid, put = c["S"], c["tid"], c["put"]
    cpart, red, row0 = c["cpart"], c["c_red"], c["coef_row0"] + bid * c["c_red"]
    a = c["args"]
    cw = c.get("coef_W", 1)

    def specs_of(idx):
        j, t = idx % red, idx // red
        return [
            (cpart, (kp * MAX_TOKENS + t) * COEF_ROWS + row0 + j, 1)
            for kp in range(K_PARTS)
        ]

    def use(idx, got):
        j, t = idx % red, idx // red
        row = row0 + j
        v = got[0][0].bitcast(fx.Float32)
        for kp in range_constexpr(1, K_PARTS):
            v = v + got[kp][0].bitcast(fx.Float32)
        for dst in c["coef_puts"]:
            put(dst, t * COEF_ROWS + row, v)
        if const_expr("coef_out" in a):
            bo.buffer_store(
                v, rsrc(a["coef_out"]), t * COEF_ROWS + row, cache_modifier=CM_DEV
            )

    poll_items(c, red * S, specs_of, use)


# ---------------------------------------------------------------- S2: conv0, the gate / up GEMV
def conv0_base(c, kp):
    """Side 0's base coefficients of this lane's eight channels of K part ``kp``."""
    r_base = rsrc(c["args"]["base"])
    ch = kp * K_PART + 8 * c["lane"]
    return [
        fx.Vector(
            bo.buffer_load(
                r_base, ((0 * TAPS + tap) * H + ch) // 2, vec_width=4, dtype=T.i32
            )
        ).bitcast(fx.BFloat16)
        for tap in range(TAPS)
    ]


@flyc.jit
def stage_conv0(c, kp, b0):
    """``hbuf`` <- conv0(h) on this K part: coefficient = base[0][tap][channel]
    (``b0``: ``conv0_base``) + delta[token][0][tap][group], tap 1 reads the
    block's previous row."""
    S, tid, lane, wave, poll, hbuf, cf = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["poll"],
        c["hbuf"],
        c["cf"],
    )
    a = c["args"]
    GP = K_PART // GROUP  # groups a K part: 32
    V8B = fx.Vector.make_type(8, fx.BFloat16)
    # the deltas of this part's groups: (token, tap, group) a thread

    def specs_of(idx):
        t, tap, g = idx // (TAPS * GP), (idx // GP) % TAPS, idx % GP
        return [(c["coef"], t * COEF_ROWS + (0 * TAPS + tap) * GROUPS + kp * GP + g, 1)]

    poll_items(
        c,
        S * TAPS * GP,
        specs_of,
        lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), cf + idx),
    )
    lds_barrier()  # the deltas are in
    TPW = S // WAVES
    outs = []
    for j in range_constexpr(TPW):
        t = wave + WAVES * j
        tp = fx.max(t - 1, fx.Int32(0))
        hv = fx.Vector(fx.ptr_load(hbuf + (t * K_PART + 8 * lane), result_type=V8B))
        pv = fx.Vector(fx.ptr_load(hbuf + (tp * K_PART + 8 * lane), result_type=V8B))
        has_prev = (t % BLOCK) >= 1
        g = lane // 2  # the lane's group within the part (8 channels: half a group)
        d0 = fx.ptr_load(cf + ((t * TAPS + 0) * GP + g))
        d1 = fx.ptr_load(cf + ((t * TAPS + 1) * GP + g))
        vals = []
        for e in range_constexpr(8):
            c0 = fx.Float32(b0[0][e]) + d0
            c1 = fx.Float32(b0[1][e]) + d1
            v = c0 * fx.Float32(hv[e]) + has_prev.select(
                c1 * fx.Float32(pv[e]), fx.Float32(0.0)
            )
            vals.append(v)
        outs.append(fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16))
    lds_barrier()  # every read of h is done
    for j in range_constexpr(TPW):
        t = wave + WAVES * j
        fx.ptr_store(outs[j], hbuf + (t * K_PART + 8 * lane))
    lds_barrier()


@flyc.jit
def stage_gu(c, rg, kp, cur, nxt):
    """The gate / up GEMV task (``rg``, ``kp``): rows 448 rg .. of W_gu over K part kp
    against hc, in rounds of 4 tiles (``cur`` / ``nxt``: the first two rounds'
    weights, issued early; then the next round's in flight); fp32 partials to
    ``dm_gpart`` [kp][token][row]."""
    S, lane, wave, put = c["S"], c["lane"], c["wave"], c["put"]
    gpart = c["gpart"]
    a = c["args"]

    def tok_of(t):
        return fx.min(t * TILE + lane % 16, S - 1)

    def k_of(kc):
        return wave * K_PER_WAVE + kc * K_STEP + 8 * (lane // 16)

    xb_of = lds_b(c, c["hbuf"], tok_of, k_of)
    # two rounds in flight past the one computing (P2): round rd + 2 issued at round rd
    NR = G_TILES // G_ROUND
    ring = [cur, nxt]
    for rd in range_constexpr(NR):
        for ahead in range_constexpr(len(ring), min(rd + 4, NR)):
            ring.append(
                w_loads(
                    c, a["w_gu"], H, rg * G_ROWS + ahead * G_ROUND * ROWS, G_ROUND, kp
                )
            )

        def publish(r, tk, v, rd=rd):
            put(
                gpart,
                (kp * MAX_TOKENS + tk) * GU_ROWS
                + rg * G_ROWS
                + rd * G_ROUND * ROWS
                + r,
                v,
            )

        gemv_tiles(c, ring[rd], xb_of, G_ROUND, publish)


# ---------------------------------------------------------------- S3: the activations
@flyc.jit
def stage_act(c, bid):
    """Dims 14 bid .. of the intermediate for every token: the K parts' gate and up
    partials summed in part order across all 8 waves (2 K-parts/wave -> 4 specs/lane
    instead of 32 specs on wave 0), rounded to bf16, a = silu(g) u -> ``dm_act``
    [token][dim] bf16 pairs (two dims a thread)."""
    S, tid, lane, wave, poll, put_bf = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["poll"],
        c["put_bf"],
    )
    gpart, act, red = c["gpart"], c["act"], c["red"]
    PAIRS = G_RED // 2  # 7 dim pairs a CTA
    N = PAIRS * S  # 56 for S=8, 112 for S=16
    if const_expr(N <= 64 and K_PARTS == 16):
        # Waves 0..1 (clean of w_dma on waves 2..7!) split 16 K-parts -> 8 each (16 specs/lane vs 32)
        if uniform(wave) < POLL_WAVES:
            if lane < N:
                j, t = lane % PAIRS, lane // PAIRS
                d0 = bid * G_RED + 2 * j
                kp0 = wave * 8
                gu = poll(
                    [
                        (gpart, ((kp0 + k) * MAX_TOKENS + t) * GU_ROWS + d0, 2)
                        for k in range(8)
                    ]
                    + [
                        (gpart, ((kp0 + k) * MAX_TOKENS + t) * GU_ROWS + I + d0, 2)
                        for k in range(8)
                    ],
                    batch=16,
                )
                g0 = gu[0][0].bitcast(fx.Float32)
                g1 = gu[0][1].bitcast(fx.Float32)
                u0 = gu[8][0].bitcast(fx.Float32)
                u1 = gu[8][1].bitcast(fx.Float32)
                for k in range_constexpr(1, 8):
                    g0 = g0 + gu[k][0].bitcast(fx.Float32)
                    g1 = g1 + gu[k][1].bitcast(fx.Float32)
                    u0 = u0 + gu[8 + k][0].bitcast(fx.Float32)
                    u1 = u1 + gu[8 + k][1].bitcast(fx.Float32)
                base = (lane * POLL_WAVES + wave) * 4
                fx.ptr_store(g0, red + base)
                fx.ptr_store(g1, red + (base + 1))
                fx.ptr_store(u0, red + (base + 2))
                fx.ptr_store(u1, red + (base + 3))
        lds_barrier()
        if tid < N:
            j, t = tid % PAIRS, tid // PAIRS
            d0 = bid * G_RED + 2 * j
            b0 = (tid * POLL_WAVES) * 4
            b1 = b0 + 4
            g0 = bf16_round(fx.ptr_load(red + b0) + fx.ptr_load(red + b1))
            g1 = bf16_round(fx.ptr_load(red + (b0 + 1)) + fx.ptr_load(red + (b1 + 1)))
            u0 = bf16_round(fx.ptr_load(red + (b0 + 2)) + fx.ptr_load(red + (b1 + 2)))
            u1 = bf16_round(fx.ptr_load(red + (b0 + 3)) + fx.ptr_load(red + (b1 + 3)))
            a0 = bf16_round(g0 * sigmoid(g0)) * u0
            a1 = bf16_round(g1 * sigmoid(g1)) * u1
            put_bf(act, t * I + d0, [a0, a1])
    else:

        def specs_of(idx):
            j, t = idx % PAIRS, idx // PAIRS
            d0 = bid * G_RED + 2 * j
            return [
                (gpart, (kp * MAX_TOKENS + t) * GU_ROWS + d0, 2)
                for kp in range(K_PARTS)
            ] + [
                (gpart, (kp * MAX_TOKENS + t) * GU_ROWS + I + d0, 2)
                for kp in range(K_PARTS)
            ]

        def use(idx, gu):
            j, t = idx % PAIRS, idx // PAIRS
            d0 = bid * G_RED + 2 * j
            g0, g1, u0, u1 = (
                fx.Float32(0.0),
                fx.Float32(0.0),
                fx.Float32(0.0),
                fx.Float32(0.0),
            )
            for kp in range_constexpr(K_PARTS):
                g0 = g0 + gu[kp][0].bitcast(fx.Float32)
                g1 = g1 + gu[kp][1].bitcast(fx.Float32)
                u0 = u0 + gu[K_PARTS + kp][0].bitcast(fx.Float32)
                u1 = u1 + gu[K_PARTS + kp][1].bitcast(fx.Float32)
            g0, g1, u0, u1 = (
                bf16_round(g0),
                bf16_round(g1),
                bf16_round(u0),
                bf16_round(u1),
            )
            a0 = bf16_round(g0 * sigmoid(g0)) * u0
            a1 = bf16_round(g1 * sigmoid(g1)) * u1
            put_bf(act, t * I + d0, [a0, a1])

        poll_items(c, N, specs_of, use)


@flyc.jit
def stage_conv0_fk(c, kp, b0, hc_buf, hc_flag):
    """Full-K conv0 on ``rg == 0`` (16 CTAs, one per K part): writes plain bf16 ``hc``
    directly to ``hc_buf`` [S, H] (128 KB total) and raises ``hc_flag[kp]``."""
    S, tid, lane, wave, hbuf, cf = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["hbuf"],
        c["cf"],
    )
    GP = K_PART // GROUP  # 32
    V8B = fx.Vector.make_type(8, fx.BFloat16)

    def specs_of(idx):
        t, tap, g = idx // (TAPS * GP), (idx // GP) % TAPS, idx % GP
        return [(c["coef"], t * COEF_ROWS + (0 * TAPS + tap) * GROUPS + kp * GP + g, 1)]

    poll_items(
        c,
        S * TAPS * GP,
        specs_of,
        lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), cf + idx),
    )
    lds_barrier()
    r_hc = rsrc(hc_buf)
    TPW = S // WAVES
    for j in range_constexpr(TPW):
        t = wave + WAVES * j
        tp = fx.max(t - 1, fx.Int32(0))
        hv = fx.Vector(fx.ptr_load(hbuf + (t * K_PART + 8 * lane), result_type=V8B))
        pv = fx.Vector(fx.ptr_load(hbuf + (tp * K_PART + 8 * lane), result_type=V8B))
        has_prev = (t % BLOCK) >= 1
        g = lane // 2
        d0 = fx.ptr_load(cf + ((t * TAPS + 0) * GP + g))
        d1 = fx.ptr_load(cf + ((t * TAPS + 1) * GP + g))
        vals = []
        for e in range_constexpr(8):
            c0 = fx.Float32(b0[0][e]) + d0
            c1 = fx.Float32(b0[1][e]) + d1
            v = c0 * fx.Float32(hv[e]) + has_prev.select(
                c1 * fx.Float32(pv[e]), fx.Float32(0.0)
            )
            vals.append(v)
        out_v = (
            fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
        )
        bo.buffer_store(
            out_v,
            r_hc,
            (t * H + kp * K_PART + 8 * lane) // 2,
            cache_modifier=CM_DEV,
        )
    release_stores()
    lds_barrier()
    if tid == 0:
        c["put"](hc_flag, kp, fx.Int32(1))


@flyc.jit
def stage_gu_act_fk(c, bid, hc_buf, hc_flag, act_buf, act_flag):
    """Fused full-K gate/up GEMV + SiLU*up activation for ``S <= 16`` (224 CTAs: each
    CTA owns 16 gate rows + 16 up rows across all ``K_PARTS=16``, eliminates ``dm_gpart``
    and ``stage_act`` completely, writes plain bf16 ``act_buf`` [S, I] + ``act_flag[bid]``)."""
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    w_gu = c["args"]["w_gu"]
    row_g = bid * ROWS
    row_u = I + bid * ROWS
    r_w = rsrc(w_gu)
    r_hc = rsrc(hc_buf)
    r_act = rsrc(act_buf)
    tok = fx.min(lane % 16, S - 1)

    def load_gu_masked(kp, nbytes):
        rw = rsrc(w_gu, nbytes)
        wg = [
            fx.Vector(
                bo.buffer_load(
                    rw,
                    ((row_g + lane % 16) * H + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        wu = [
            fx.Vector(
                bo.buffer_load(
                    rw,
                    ((row_u + lane % 16) * H + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        return wg, wu

    def load_gu(kp):
        wg = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    ((row_g + lane % 16) * H + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        wu = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    ((row_u + lane % 16) * H + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        return wg, wu

    def load_hc(kp):
        return [
            fx.Vector(
                bo.buffer_load(
                    r_hc,
                    (tok * H + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            ).bitcast(fx.BFloat16)
            for kc in range(K_STEPS)
        ]

    # Prefetch first 3 K-parts of w_gu on waves 1..7 while wave 0 polls the 16 hc_flags
    hi_nb = (uniform(wave) >= 1).select(fx.Int32(0x7FFFFFFF), fx.Int32(0))
    lo_nb = (uniform(wave) == 0).select(fx.Int32(0x7FFFFFFF), fx.Int32(0))
    pre_hi = [load_gu_masked(kp, hi_nb) for kp in range(3)]
    poll_flags(c, [(hc_flag, 0, K_PARTS)])
    ring_x = [load_hc(kp) for kp in range(3)]
    pre_lo = [load_gu_masked(kp, lo_nb) for kp in range(3)]
    ring_w = [
        (
            [
                fx.Vector.from_elements(
                    [fx.Int32(a[e]) | fx.Int32(b[e]) for e in range(4)], fx.Int32
                )
                for a, b in zip(pre_hi[kp][0], pre_lo[kp][0])
            ],
            [
                fx.Vector.from_elements(
                    [fx.Int32(a[e]) | fx.Int32(b[e]) for e in range(4)], fx.Int32
                )
                for a, b in zip(pre_hi[kp][1], pre_lo[kp][1])
            ],
        )
        for kp in range(3)
    ]
    acc_g = fx.Vector.filled(4, 0.0, fx.Float32)
    acc_u = fx.Vector.filled(4, 0.0, fx.Float32)
    for kp in range_constexpr(K_PARTS):
        if const_expr(kp + 3 < K_PARTS):
            ring_w.append(load_gu(kp + 3))
            ring_x.append(load_hc(kp + 3))
        xb = ring_x[kp]
        wg, wu = ring_w[kp]
        for kc in range_constexpr(K_STEPS):
            acc_g = mfma_bf16(wg[kc].bitcast(fx.BFloat16), xb[kc], acc_g)
            acc_u = mfma_bf16(wu[kc].bitcast(fx.BFloat16), xb[kc], acc_u)
    fx.ptr_store(acc_g, red + (wave * 64 + lane) * 4)
    fx.ptr_store(acc_u, red + (RED_FLOATS + (wave * 64 + lane) * 4))
    lds_barrier()
    n_pairs = S * (ROWS // 2)
    if tid < n_pairs:
        j = tid % (ROWS // 2)
        tk = tid // (ROWS // 2)
        g0 = bf16_round(row_sum(red, 2 * j, tk))
        g1 = bf16_round(row_sum(red, 2 * j + 1, tk))
        u0 = bf16_round(row_sum(red + RED_FLOATS, 2 * j, tk))
        u1 = bf16_round(row_sum(red + RED_FLOATS, 2 * j + 1, tk))
        a0 = bf16_round(g0 * sigmoid(g0)) * u0
        a1 = bf16_round(g1 * sigmoid(g1)) * u1
        packed = (
            fx.Vector.from_elements([a0, a1], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        bo.buffer_store(
            packed, r_act, (tk * I + bid * ROWS + 2 * j) // 2, cache_modifier=CM_DEV
        )
    release_stores()
    lds_barrier()
    if tid == 0:
        c["put"](act_flag, bid, fx.Int32(1))


@flyc.jit
def stage_down_fk(c, bid, act_buf, act_flag):
    """Full-K down GEMV on all 256 CTAs for ``S <= 16``: each CTA computes its own 32
    output rows across all ``D_KPARTS=7`` directly into ``dbuf`` (100% CU utilization,
    zero ``dm_dpart`` traffic)."""
    S, tid, lane, wave, red, dbuf = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["dbuf"],
    )
    w_down = c["args"]["w_down"]
    row0 = bid * D_RED
    row1 = row0 + ROWS
    r_w = rsrc(w_down)
    r_act = rsrc(act_buf)
    tok = fx.min(lane % 16, S - 1)

    def load_d_masked(kp, nbytes):
        rw = rsrc(w_down, nbytes)
        w0 = [
            fx.Vector(
                bo.buffer_load(
                    rw,
                    ((row0 + lane % 16) * I + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        w1 = [
            fx.Vector(
                bo.buffer_load(
                    rw,
                    ((row1 + lane % 16) * I + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        return w0, w1

    def load_d(kp):
        w0 = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    ((row0 + lane % 16) * I + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        w1 = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    ((row1 + lane % 16) * I + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            for kc in range(K_STEPS)
        ]
        return w0, w1

    def load_act(kp):
        return [
            fx.Vector(
                bo.buffer_load(
                    r_act,
                    (tok * I + gemv_k(lane, wave, kp, kc)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            ).bitcast(fx.BFloat16)
            for kc in range(K_STEPS)
        ]

    # Waves 4..7 prefetch kp=0..2 of w_down while waves 0..3 poll the 224 act_flags
    hi_nb = (uniform(wave) >= 4).select(fx.Int32(0x7FFFFFFF), fx.Int32(0))
    lo_nb = (uniform(wave) < 4).select(fx.Int32(0x7FFFFFFF), fx.Int32(0))
    pre_hi = [load_d_masked(kp, hi_nb) for kp in range(3)]
    poll_flags(c, [(act_flag, 0, I // ROWS)])
    ring_x = [load_act(kp) for kp in range(3)]
    pre_lo = [load_d_masked(kp, lo_nb) for kp in range(3)]
    ring_w = [
        (
            [
                fx.Vector.from_elements(
                    [fx.Int32(a[e]) | fx.Int32(b[e]) for e in range(4)], fx.Int32
                )
                for a, b in zip(pre_hi[kp][0], pre_lo[kp][0])
            ],
            [
                fx.Vector.from_elements(
                    [fx.Int32(a[e]) | fx.Int32(b[e]) for e in range(4)], fx.Int32
                )
                for a, b in zip(pre_hi[kp][1], pre_lo[kp][1])
            ],
        )
        for kp in range(3)
    ]
    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    for kp in range_constexpr(D_KPARTS):
        if const_expr(kp + 3 < D_KPARTS):
            ring_w.append(load_d(kp + 3))
            ring_x.append(load_act(kp + 3))
        xb = ring_x[kp]
        w0, w1 = ring_w[kp]
        for kc in range_constexpr(K_STEPS):
            acc0 = mfma_bf16(w0[kc].bitcast(fx.BFloat16), xb[kc], acc0)
            acc1 = mfma_bf16(w1[kc].bitcast(fx.BFloat16), xb[kc], acc1)
    fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
    fx.ptr_store(acc1, red + (RED_FLOATS + (wave * 64 + lane) * 4))
    lds_barrier()
    n_out = D_RED * S
    if tid < n_out:
        r = tid % D_RED
        tk = tid // D_RED
        v = row_sum(red + (r // ROWS) * RED_FLOATS, r % ROWS, tk)
        fx.ptr_store(v, dbuf + (tk * D_RED + r))
    lds_barrier()


# ---------------------------------------------------------------- S4: the down GEMV
@flyc.jit
def stage_down(c, rg, kp, cur):
    """The down GEMV task (``rg``, ``kp``): rows 256 rg .. of W_down over K part kp (of
    7) against a (polled bf16 pairs), in rounds of 4 tiles (``cur``: the first
    round's weights); fp32 partials to ``dm_dpart`` [kp][token][row]."""
    S, lane, wave, put, poll = c["S"], c["lane"], c["wave"], c["put"], c["poll"]
    dpart, act = c["dpart"], c["act"]
    a = c["args"]
    k_lane = [
        kp * K_PART + wave * K_PER_WAVE + kc * K_STEP + 8 * (lane // 16)
        for kc in range(K_STEPS)
    ]

    def xb_of(t):
        tok = fx.min(t * TILE + lane % 16, S - 1)
        # a spec is at most two pairs (a 16 B load): four pairs a k-step as two specs
        got = poll([(act, (tok * I + k_lane[kc]) // 2 + 2 * q, 2) for kc in range(K_STEPS) for q in range(2)], batch=2 * K_STEPS)  # fmt: skip
        return [
            fx.Vector.from_elements(
                [
                    fx.Int32(got[2 * kc][0]),
                    fx.Int32(got[2 * kc][1]),
                    fx.Int32(got[2 * kc + 1][0]),
                    fx.Int32(got[2 * kc + 1][1]),
                ],
                fx.Int32,
            ).bitcast(fx.BFloat16)
            for kc in range(K_STEPS)
        ]

    # the activations polled once, behind the first round's weights only (a poll
    # issued after a round's loads waits for them: each round would wait the next)
    xbs = [xb_of(t) for t in range(token_tiles(S))]
    # two rounds in flight past the one computing (P2)
    NR = D_TILES // D_ROUND
    ring = [cur]
    for rd in range_constexpr(NR):
        for ahead in range_constexpr(len(ring), min(rd + 3, NR)):
            ring.append(
                w_loads(
                    c, a["w_down"], I, rg * D_ROWS + ahead * D_ROUND * ROWS, D_ROUND, kp
                )
            )

        def publish(r, tk, v, rd=rd):
            put(
                dpart,
                (kp * MAX_TOKENS + tk) * H + rg * D_ROWS + rd * D_ROUND * ROWS + r,
                v,
            )

        gemv_tiles(c, ring[rd], lambda t: xbs[t], D_ROUND, publish)


@flyc.jit
def zs_rs_ag(c, own_rs, peer_rs, own_ag, peer_ag, bid, w_bf, dbuf, r_out, ocm):
    """2-hop double-buffered 4B zero-sentinel RS+AG for ``S <= 32, W > 1``:
    - RS: non-owner CTAs push 4B zero-sentinel to owner (112 KB/rank, half of 8B pairs, no self-push);
      owner CTAs (0 remote stores!) poll ``W - 1`` peers via ``poll_zs``, re-arm to 0, sum all ``W``
      ranks in strict ``0..W-1`` order folding local ``w_bf``, write ``dbuf``.
    - AG: owner CTAs run ``conv1_out``, write local ``r_out`` directly (no self-XGMI!), stage
      ``zs_enc(w_out)`` in ``red``, and push ``W - 1`` remote peers in parallel across waves ``0..W-2``;
      non-owner CTAs poll 1 word via ``poll_zs``, re-arm to 0, write ``r_out``."""
    S, W, tid, lane, wave = c["S"], c["W"], c["tid"], c["lane"], c["wave"]
    rank, red, slot = c["rank"], c["red"], c["zs_slot"]
    owner, mine = owner_of(c, bid)
    PAIRS = D_RED // 2
    N = PAIRS * S
    RS_STRIDE = W * MAX_TOKENS * (H // 2)
    AG_STRIDE = MAX_TOKENS * (H // 2)
    if mine:
        if tid < N:
            j, t = tid % PAIRS, tid // PAIRS
            col = bid * D_RED + 2 * j
            offs = [
                slot * RS_STRIDE
                + ((((rank + 1 + k) % W) * MAX_TOKENS + t) * H + col) // 2
                for k in range(W - 1)
            ]
            got = poll_zs(own_rs.value, offs, 1)
            ro = rsrc(own_rs.value)
            for k in range_constexpr(W - 1):
                bo.buffer_store(fx.Int32(0), ro, offs[k], cache_modifier=CM_SYS)
            acc0, acc1 = fx.Float32(0.0), fx.Float32(0.0)
            for src in range_constexpr(W):
                w_s = w_bf
                for k in range_constexpr(W - 1):
                    w_s = (((rank + 1 + k) % W) == src).select(got[k][0], w_s)
                lo, hi = bf2_f32(w_s)
                if const_expr(src == 0):
                    acc0, acc1 = lo, hi
                else:
                    acc0 = acc0 + lo
                    acc1 = acc1 + hi
            fx.ptr_store(acc0, dbuf + (t * D_RED + 2 * j))
            fx.ptr_store(acc1, dbuf + (t * D_RED + 2 * j + 1))
        lds_barrier()

        def emit_ag(t, col, vals):
            w_out = (
                fx.Vector.from_elements(vals, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            bo.buffer_store(w_out, r_out, (t * H + col) // 2, cache_modifier=ocm)
            fx.ptr_store(zs_enc(w_out).bitcast(fx.Float32), red + tid)

        conv1_out(c, bid, emit_ag)
        lds_barrier()
        for k in range_constexpr(W - 1):
            if uniform(wave) == k:
                pe_k = (rank + 1 + k) % W
                rp = rsrc(rank_region(peer_ag, pe_k).value)
                for q in range_constexpr(-(-N // 64)):
                    idx = q * 64 + lane
                    if idx < N:
                        j, t = idx % PAIRS, idx // PAIRS
                        col = bid * D_RED + 2 * j
                        off = slot * AG_STRIDE + (t * H + col) // 2
                        w_enc = fx.ptr_load(red + idx).bitcast(fx.Int32)
                        bo.buffer_store(w_enc, rp, off, cache_modifier=CM_SYS)
    else:
        if tid < N:
            j, t = tid % PAIRS, tid // PAIRS
            col = bid * D_RED + 2 * j
            rp = rsrc(rank_region(peer_rs, owner).value)
            off_rs = slot * RS_STRIDE + ((rank * MAX_TOKENS + t) * H + col) // 2
            bo.buffer_store(zs_enc(w_bf), rp, off_rs, cache_modifier=CM_SYS)
            off_ag = slot * AG_STRIDE + (t * H + col) // 2
            got = poll_zs(own_ag.value, [off_ag], 1)
            bo.buffer_store(
                fx.Int32(0), rsrc(own_ag.value), off_ag, cache_modifier=CM_SYS
            )
            bo.buffer_store(got[0][0], r_out, (t * H + col) // 2, cache_modifier=ocm)


# ---------------------------------------------------------------- S5: the reduce, the all-reduce, conv1, out
@flyc.jit
def stage_out(c, bid, from_dbuf: bool = False):
    """Rows 32 bid .. of d for every token: the K parts' partials summed, pushed as
    bf16 pairs to every rank's ``dm`` region, the ranks' summed in rank order (two
    rows a thread), conv1 with side 1's coefficients over the block, out (bf16).
    With ``c["out_box"]`` (TP > 1) the sum is a reduce-scatter and an all-gather:
    the partials go to the block's owner rank only, which sums them, applies conv1
    and pushes out's bf16 pairs to every rank's box (the same arithmetic, a fifth of
    the link bytes); every rank stores its block from its box."""
    S, W, tid, poll, put_bf = c["S"], c["W"], c["tid"], c["poll"], c["put_bf"]
    rs = c.get("out_box") is not None
    if const_expr(rs):
        owner, mine = owner_of(c, bid)
    dpart, dbuf, cf1 = c["dpart"], c["dbuf"], c["cf1"]
    a = c["args"]
    rank = c["rank"]
    GP = D_RED // GROUP  # groups a CTA: 2
    PAIRS = D_RED // 2  # 16 row pairs
    # side 1's deltas of this CTA's groups: (token, tap, group) a thread (only live threads poll!)
    N1 = S * TAPS * GP
    for p in range_constexpr(-(-N1 // THREADS)):
        idx = tid + p * THREADS
        if idx < N1:
            t, tap, g = idx // (TAPS * GP), (idx // GP) % TAPS, idx % GP
            got = poll(
                [
                    (
                        c["coef"],
                        t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + bid * GP + g,
                        1,
                    )
                ]
            )
            fx.ptr_store(got[0][0].bitcast(fx.Float32), cf1 + idx)
    N = PAIRS * S
    poll_m = c.get("poll_masked", poll)
    r_out = rsrc(a["out"])
    ocm = c.get("xcm", 0)  # out for a later D-pre of this launch: past the L2
    if const_expr(False):
        w_bf = fx.Int32(0)
        if tid < N:
            j, t = tid % PAIRS, tid // PAIRS
            col = bid * D_RED + 2 * j
            got = poll_m(
                [(dpart, (kp * MAX_TOKENS + t) * H + col, 2) for kp in range(D_KPARTS)]
            )
            v0, v1 = fx.Float32(0.0), fx.Float32(0.0)
            for kp in range_constexpr(D_KPARTS):
                v0 = v0 + got[kp][0].bitcast(fx.Float32)
                v1 = v1 + got[kp][1].bitcast(fx.Float32)
            w_bf = (
                fx.Vector.from_elements([v0, v1], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
        zs_rs_ag(
            c,
            c["own_dm"],
            c["peer_dm"],
            c["out_box"],
            c["peer_out"],
            bid,
            w_bf,
            dbuf,
            r_out,
            ocm,
        )
    else:
        for p in range_constexpr(-(-N // THREADS)):
            idx = tid + p * THREADS
            live = idx < N
            v0 = fx.Float32(0.0)
            v1 = fx.Float32(0.0)
            j = fx.Int32(0)
            t = fx.Int32(0)
            col = fx.Int32(0)
            if live:
                j, t = idx % PAIRS, idx // PAIRS
                col = bid * D_RED + 2 * j
                if const_expr(from_dbuf):
                    v0 = fx.ptr_load(dbuf + (t * D_RED + 2 * j))
                    v1 = fx.ptr_load(dbuf + (t * D_RED + 2 * j + 1))
                else:
                    got = poll_m(
                        [
                            (dpart, (kp * MAX_TOKENS + t) * H + col, 2)
                            for kp in range(D_KPARTS)
                        ]
                    )
                    for kp in range_constexpr(D_KPARTS):
                        v0 = v0 + got[kp][0].bitcast(fx.Float32)
                        v1 = v1 + got[kp][1].bitcast(fx.Float32)
                if const_expr(rs):
                    put_bf(
                        rank_region(c["peer_dm"], owner),
                        (rank * MAX_TOKENS + t) * H + col,
                        [v0, v1],
                    )
                else:
                    # Rotate peer push order (rank + 1 .. rank) to avoid 8-to-1 XGMI incast
                    for k_r in range_constexpr(W):
                        pe_r = (rank + 1 + k_r) % W
                        b_r = c["peer_dm"][W - 1].value
                        for p_i in range_constexpr(W - 2, -1, -1):
                            b_r = (pe_r == p_i).select(c["peer_dm"][p_i].value, b_r)
                        put_bf(
                            preg(b_r, 0, "dm"),
                            (rank * MAX_TOKENS + t) * H + col,
                            [v0, v1],
                        )

            def pair_at(src):
                return ((src * MAX_TOKENS + t) * H + col) // 2

            if const_expr(rs):
                if mine:
                    d0, d1 = fx.Float32(0.0), fx.Float32(0.0)
                    if live:
                        d0, d1 = sum_partials(poll_m, c["own_dm"], pair_at, W)
                    if const_expr(from_dbuf):
                        lds_barrier()
                    if live:
                        fx.ptr_store(d0, dbuf + (t * D_RED + 2 * j))
                        fx.ptr_store(d1, dbuf + (t * D_RED + 2 * j + 1))
            else:
                d0, d1 = fx.Float32(0.0), fx.Float32(0.0)
                if live:
                    d0, d1 = sum_partials(poll_m, c["own_dm"], pair_at, W)
                if const_expr(from_dbuf):
                    lds_barrier()
                if live:
                    fx.ptr_store(d0, dbuf + (t * D_RED + 2 * j))
                    fx.ptr_store(d1, dbuf + (t * D_RED + 2 * j + 1))
        lds_barrier()
        if const_expr(rs):
            if mine:
                boxes = c["peer_out"]
                rot_out = []
                for k_r in range_constexpr(W - 1):
                    pe_r = (c["rank"] + 1 + k_r) % W
                    b_r = boxes[W - 1].value
                    for p_i in range_constexpr(W - 2, -1, -1):
                        b_r = (pe_r == p_i).select(boxes[p_i].value, b_r)
                    rot_out.append(preg(b_r, 0, "dmo"))

                def _emit_mine(t, col, vals):
                    bo.buffer_store(
                        fx.Vector.from_elements(vals, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)[0],
                        r_out,
                        (t * H + col) // 2,
                        cache_modifier=ocm,
                    )
                    for box in rot_out:
                        put_bf(box, t * H + col, vals)

                conv1_out(c, bid, _emit_mine)
            else:
                # this rank's block of out from its owner (only live threads poll!)
                for p in range_constexpr(-(-N // THREADS)):
                    idx = tid + p * THREADS
                    if idx < N:
                        j, t = idx % PAIRS, idx // PAIRS
                        col = bid * D_RED + 2 * j
                        got = poll([(c["out_box"], (t * H + col) // 2, 1)])
                        bo.buffer_store(
                            got[0][0], r_out, (t * H + col) // 2, cache_modifier=ocm
                        )
        else:
            conv1_out(c, bid, lambda t, col, vals: bo.buffer_store(fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0], r_out, (t * H + col) // 2, cache_modifier=ocm))  # fmt: skip


@flyc.jit
def conv1_out(c, bid, emit):
    """conv1 with side 1's coefficients (``cf1``) over the summed rows 32 bid ..
    (``dbuf``): ``emit(token, column, [two f32])`` a pair of columns a thread."""
    S, tid, dbuf, cf1 = c["S"], c["tid"], c["dbuf"], c["cf1"]
    GP, PAIRS, N = D_RED // GROUP, D_RED // 2, D_RED // 2 * c["S"]
    r_base = rsrc(c["args"]["base"])
    for p in range_constexpr(-(-N // THREADS)):
        idx = tid + p * THREADS
        if idx < N:
            j, t = idx % PAIRS, idx // PAIRS
            col = bid * D_RED + 2 * j
            g = (2 * j) // GROUP
            bw = [bf2_f32(fx.Int32(bo.buffer_load(r_base, ((1 * TAPS + tap) * H + col) // 2, vec_width=1, dtype=T.i32))) for tap in range(TAPS)]  # fmt: skip
            has_prev = (t % BLOCK) >= 1
            tp = fx.max(t - 1, fx.Int32(0))
            vals = []
            for e in range_constexpr(2):
                b0e, b1e = bw[0][e], bw[1][e]
                c0 = b0e + fx.ptr_load(cf1 + ((t * TAPS + 0) * GP + g))
                c1 = b1e + fx.ptr_load(cf1 + ((t * TAPS + 1) * GP + g))
                cur = fx.ptr_load(dbuf + (t * D_RED + 2 * j + e))
                prev = fx.ptr_load(dbuf + (tp * D_RED + 2 * j + e))
                vals.append(c0 * cur + has_prev.select(c1 * prev, fx.Float32(0.0)))
            emit(t, col, vals)


L2_TOUCH_ROUNDS = (
    2,
)  # the gate / up rounds whose lines a CTA pulls into the L2 over the coefficient chain


def l2_touch(c, rd):
    """Gate / up round ``rd`` of this CTA's task pulled into the L2 (a dword of every
    128 B line, by LDS DMA into the scratch ``dbuf``, which nothing reads before the
    out stage; the values are thrown away): the GEMV's loads of that round then hit
    the L2. On the waves past the poll waves, which issue no poll in the chain
    (a wave's loads return in order)."""
    bid, tid = c["bid"], c["tid"]
    rg, kp = bid // K_PARTS, bid % K_PARTS
    PT = POLL_WAVES * 64
    n_lanes = THREADS - PT
    LINES = G_ROUND * ROWS * (K_PART * 2 // 128)  # 64 rows x 8 lines of 128 B
    r_w = rsrc(c["args"]["w_gu"])
    me = tid - PT
    for q in range_constexpr(-(-LINES // n_lanes)):
        li = fx.min(me + q * n_lanes, LINES - 1)
        row = rg * G_ROWS + rd * G_ROUND * ROWS + li // 8
        voff = row * (H * 2) + kp * (K_PART * 2) + (li % 8) * 128
        lds_dma_4(r_w, c["dbuf"], voff)


# ---------------------------------------------------------------- the launch
@flyc.jit
def gu_dma(c, cond=None):
    """The gate / up GEMV's first round -> ``dpre`` by DMA (``cond``: only then)."""
    bid = c["bid"]
    if const_expr(cond is None):
        w_dma(
            c,
            c["args"]["w_gu"],
            H,
            (bid // K_PARTS) * G_ROWS,
            G_ROUND,
            bid % K_PARTS,
            c["dpre"],
        )
    else:
        if cond:
            w_dma(
                c,
                c["args"]["w_gu"],
                H,
                (bid // K_PARTS) * G_ROWS,
                G_ROUND,
                bid % K_PARTS,
                c["dpre"],
            )


@flyc.jit
def run_dmlp(c):
    """The stages in order; ``c["stages"]`` (a build's, for bisecting) stops after
    that many. For ``S <= 16`` and full 8-stage runs, uses fused full-K gate/up+SiLU
    (224 CTAs) and full-K down (256 CTAs), eliminating ``dm_gpart``, ``stage_act``, and
    ``dm_dpart``."""
    bid, n, S = c["bid"], c["stages"], c["S"]
    rg, kp = bid // K_PARTS, bid % K_PARTS
    fk = False
    stamp(c, 0)
    if const_expr(not fk):
        early = c.get("gu_early")
        if const_expr(early is None):
            gu_dma(c)
        else:
            gu_dma(c, early == 0)
    w0_hi = w_loads_split(
        c,
        c["args"]["w_kp"],
        H,
        c["coef_row0"] + rg * c["c_rows"],
        c["c_tiles"],
        kp,
        late=False,
    )  # the coefficient task's weights on non-poll waves
    stage_norm(c, rg, kp)
    stamp(c, 1)
    if const_expr(n > 1):
        w0 = w_join(
            w0_hi,
            w_loads_split(
                c,
                c["args"]["w_kp"],
                H,
                c["coef_row0"] + rg * c["c_rows"],
                c["c_tiles"],
                kp,
                late=True,
            ),
        )
        stage_coef(c, rg, kp, w0)
    if const_expr(fk):
        stamp(c, 2)
        stage_coef_reduce(c, bid)
        stamp(c, 3)
        hc_buf = c["gpart"].value
        act_buf = hc_buf + MAX_TOKENS * H * 2
        hc_flag = Addr("dm_dpart", Space.SCRATCH, c["dpart"].value)
        act_flag = Addr("dm_dpart", Space.SCRATCH, c["dpart"].value + 256)
        if rg == 0:
            b0 = conv0_base(c, kp)
            stage_conv0_fk(c, kp, b0, hc_buf, hc_flag)
        stamp(c, 4)
        if bid < I // ROWS:
            stage_gu_act_fk(c, bid, hc_buf, hc_flag, act_buf, act_flag)
        stamp(c, 5)
        stamp(c, 6)
        stage_down_fk(c, bid, act_buf, act_flag)
        stamp(c, 7)
        stage_out(c, bid, from_dbuf=True)
    else:
        # the gate / up GEMV's second round in flight over the coefficients' hand-offs
        b0 = conv0_base(c, kp)
        g1 = w_loads(c, c["args"]["w_gu"], H, rg * G_ROWS + G_ROUND * ROWS, G_ROUND, kp)
        if uniform(c["wave"]) >= POLL_WAVES:
            for rd_t in L2_TOUCH_ROUNDS:
                l2_touch(c, rd_t)
        stamp(c, 2)
        if const_expr(n > 2):
            stage_coef_reduce(c, bid)
        stamp(c, 3)
        if const_expr(n > 3):
            stage_conv0(c, kp, b0)
        stamp(c, 4)
        if const_expr(n > 4):
            rocdl.s_waitcnt(vmcnt=0)  # the first round's DMA landed
            stage_gu(c, rg, kp, w_lds(c, c["dpre"], G_ROUND), g1)
        # the down GEMV's first round into LDS over the activations' hand-off, by the
        # waves that do not poll it (the poll waves load their share after it)
        rgd, kpd = bid // D_KPARTS, bid % D_KPARTS
        if bid < D_TASKS:
            if uniform(c["wave"]) >= POLL_WAVES:
                w_dma(c, c["args"]["w_down"], I, rgd * D_ROWS, D_ROUND, kpd, c["dpre"])
        stamp(c, 5)
        if const_expr(n > 5):
            stage_act(c, bid)
        stamp(c, 6)
        if const_expr(n > 6):
            if bid < D_TASKS:
                rocdl.s_waitcnt(
                    vmcnt=0
                )  # the DMA landed (in flight since before the act stage)
                pw = uniform(c["wave"]) < POLL_WAVES
                mine = w_loads(c, c["args"]["w_down"], I, rgd * D_ROWS, D_ROUND, kpd, pw.select(fx.Int32(0x7FFFFFFF), fx.Int32(0)))  # fmt: skip
                dma = w_lds(c, c["dpre"], D_ROUND)
                cur = [[fx.Vector.from_elements([pw.select(fx.Int32(m[e]), fx.Int32(d[e])) for e in range(4)], fx.Int32) for m, d in zip(mr, dr)] for mr, dr in zip(mine, dma)]  # fmt: skip
                stage_down(c, rgd, kpd, cur)
        stamp(c, 7)
        if const_expr(n > 7):
            stage_out(c, bid)
    xflag, put_next = c.get("xflag"), c.get("put_next")
    if const_expr(xflag is not None):
        # this CTA's out columns are out: its flag under the next layer's tag (its D-pre)
        release_stores()
        lds_barrier()
        if c["tid"] == 0:
            put_next(xflag, bid, fx.Int32(1))
    stamp(c, 8)


class DMLPBuild(msgspec.Struct, frozen=True):
    tokens: int
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    stages: int = 8  # the stages run (fewer: a bisection build)


def dmlp_context(
    key: DMLPBuild,
    lds,
    args: dict,
    scratch,
    sym,
    peers,
    rank,
    tag,
    layout: dict,
    sym_layout: dict,
    layer=None,
) -> dict:
    s, npes = key.tokens, key.npes
    tid = fx.thread_idx.x
    mb = Mailbox(tag)
    bases = peer_bases(peers, npes)
    dm_off = sym_layout["dm"][0]
    c = {
        "S": s,
        "W": npes,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "hbuf": lds.hbuf.ptr,
        "ssl": lds.ssl.ptr,
        "nf": lds.nf.ptr,
        "cf": lds.cf.ptr,
        "dbuf": lds.dbuf.ptr,
        "cf1": lds.cf1.ptr,
        "dpre": lds.dpre.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "poll": mb.poll,
        "poll_masked": mb.poll_masked,
        "args": args,
        "rank": rank,
        "trace_on": key.trace,
        "layer": layer,
        "stages": key.stages,
        "own_dm": preg(sym, dm_off, "dm"),
        "peer_dm": [preg(base, dm_off, "dm") for base in bases],
        "zs_slot": ((tag // LAYER_SLOTS) + (tag % LAYER_SLOTS)) & 1,
    }
    for region, (off, _) in layout.items():
        c[region[3:]] = sreg(scratch, off, region)  # "dm_cpart" -> c["cpart"]
    dmc, dmo = sym_layout["dmc"][0], sym_layout["dmo"][0]
    if npes > 1:
        c.update(
            out_box=preg(sym, dmo, "dmo"),
            peer_out=[preg(base, dmo, "dmo") for base in bases],
        )
        return coef_shard(
            c,
            npes,
            rank,
            preg(sym, dmc, "dmc"),
            [preg(base, dmc, "dmc") for base in bases],
        )
    return coef_shard(c, npes, rank)


def build_dmlp(key: DMLPBuild):
    """``@flyc.jit`` launcher of D-MLP for ``key.tokens`` rows on a rank of a
    ``key.npes``-way TP group. Arguments: ``res`` / ``attn_out`` bf16 [S, H],
    ``w_post`` bf16 [H], ``w_kp`` bf16 [2048, H], ``base`` bf16 [2, 2, H], ``w_gu``
    bf16 [7168, H], ``w_down`` bf16 [H, 3584], ``res_out`` / ``out`` bf16 [S, H],
    ``scratch`` (``dm_scratch_layout`` bytes), ``sym`` (this rank's peer buffer),
    ``peers`` (the ranks' peer bases, int64 [npes]), ``rank``, ``epoch``, ``layer``."""
    S, npes = key.tokens, key.npes
    assert S % WAVES == 0 and 1 <= S <= MAX_TOKENS
    assert dm_lds_bytes(S) <= LDS_BYTES, (
        f"D-MLP at {S} rows: {dm_lds_bytes(S)} B of LDS (the down GEMV's staged first round "
        f"included), over {LDS_BYTES}: draft.DRAFT_WIDTHS"
    )
    name = kernel_symbol(
        "muse_spark_dmlp", s=S, w=npes, f=key.fault_site, t=int(key.trace), n=key.stages
    )
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout, sym_layout = dm_scratch_layout(), dm_sym_layout(npes)
    Lds = dm_lds(S)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dmlp(
        res: Int64, attn_out: Int64, w_post: Int64, w_kp: Int64, base: Int64, w_gu: Int64, w_down: Int64,
        res_out: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "res": res, "attn_out": attn_out, "w_post": w_post, "w_kp": w_kp, "base": base,
                "w_gu": w_gu, "w_down": w_down, "res_out": res_out, "out": out,
            }  # fmt: skip
            c = dmlp_context(
                key,
                lds,
                args,
                scratch,
                sym,
                peers,
                rank,
                step_tag(epoch, layer),
                layout,
                sym_layout,
                layer=layer,
            )
            run_dmlp(c)

    @flyc.jit
    def launch(
        res: Int64, attn_out: Int64, w_post: Int64, w_kp: Int64, base: Int64, w_gu: Int64, w_down: Int64,
        res_out: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dmlp(
            res,
            attn_out,
            w_post,
            w_kp,
            base,
            w_gu,
            w_down,
            res_out,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch
