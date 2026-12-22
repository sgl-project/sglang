# SPDX-License-Identifier: Apache-2.0
"""K2 ``layer_post``: one Kimi-K3 layer from the attention's core output (the
o_proj input) to the layer's MoE output, in one launch -- K2a's o_proj, its
all-reduce and the MLP AttnRes seam, then K2b's latent MoE (``moe``).

As ATOM's ``layer_post``, the two halves share the launch so that the MoE's
static weights stream while the AttnRes chain (partials -> reduce -> slice ->
gate -> mix) is still settling: the CTAs that will run the router, latent and
shared gate/up GEMVs issue their weights before they first wait.

    CTAs 0 .. 55     o_proj's last 48 tasks (0 .. 47), K2a's reduce + AttnRes
                     (slice, gate, mix -> x rows + XRDY); then route (0 .. S-1)
                     and the shared SiTU (8 .. 8+S-1)
    CTAs 56 .. 255   o_proj (2 x 200 of its 448 x 16 rows) -> partials to every
                     rank; then (.. 151) the shared gate/up (96 tasks, weights
                     right after o_proj)
    CTAs 160 .. 243  router parts (28) and latent parts (56): weights first
    every CTA        ug; down (0 .. 223) or the shared down (224 .. 255);
                     lnorm (56 .. 83), up (0 .. 55), reduce (200 .. 255)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    ld_i32,
    load_ptr64,
    peer_bases,
    rsrc,
    uniform,
    wait_vmem,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Mailbox, Space, preg, shift, sreg
from sgl_amd_mono.kimi_k3 import MAX_ROWS
from sgl_amd_mono.kimi_k3.gfx950.stages import gemv as gemv
from sgl_amd_mono.kimi_k3.gfx950.stages import moe as k2b
from sgl_amd_mono.kimi_k3.gfx950.stages import oproj as k2a
from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import COLS, HIDDEN, NA
from sgl_amd_mono.kimi_k3.gfx950.stages.seam import (
    slice_loads,
    slice_loads_split,
    stage_gate,
    stage_mix,
    stage_slice,
    stage_slice_blocks,
    stage_slice_prefix,
)
from sgl_amd_mono.kimi_k3.gfx950.stamps import (
    mark,
    stamp,
    stamp_begin,
    stamp_flush,
)
from sgl_amd_mono.kimi_k3.gfx950.tag import step_tag

SOURCES = kernel_sources(__name__)

O0, O1 = NA, BLOCKS  # o_proj CTAs: every CTA past AttnRes's
O_N = O1 - O0  # 200
OTASKS = k2a.OTASKS  # 448
O_ROUNDS = OTASKS // O_N  # 2 on every o_proj CTA
O_TAIL = OTASKS - O_ROUNDS * O_N  # 48: the tasks past them, on the AttnRes CTAs
E0 = 160  # router / latent CTAs (their weights in flight under their o_proj)
H0 = 8  # the shared SiTU's CTAs (after their AttnRes work)
SD0 = k2b.DOWN_TASKS  # 224: the shared down's CTAs
# timeline points: 0 start, 1 o_proj done / AR reduced, 2 early done / slice,
# 3 ug, 4 down/sdown, 5 lnorm, 6 up, 7 reduce, 8 gate, 9 mix (x published),
# 10 route, 11 route table, 12 latent quant, 13 route starts
# + 20-24 router: x / LDS / GEMV / parts / pushed; + 14 route logits in,
# 15 INTER loaded, 16 down done, 17-19 route keys / select / rank;
# a producer's publish apart from its consumer's wake-up (``stamps.mark``):
# 25 / 26 o_proj's core rows in LDS / first task pushed, 27 the AttnRes CTA's
# o_proj task, 28 gate PART in, 29-32 mix WGT in / MSQ put / MSQ in / x rows
# issued, 33 route parts in, 34 route table ROUTE in, 36 / 37 lnorm LATR in /
# LMSQ in, 38-40 up flags in / LN rows in LDS / GEMV done; 43 .. the probe
# 56 .. the expert phases' (k2b.TL_UG_MFMA ..), 80 .. the probe build's there
TL_POINTS = k2b.TL_FINE_END
TL_LDS = 25  # the record's LDS words in a build without it (its layout as it was)

assert E0 + k2b.R_TASKS + k2b.L_TASKS <= BLOCKS and k2b.G_TASKS <= E0 - O0
assert O_TAIL <= NA

REGIONS = (
    ("part", "wgt", "msq", "xrdy", "ar")
    + k2b.REGIONS
    + (
        "ars",
        "latrs",
        "finals",
        "xt",
    )
)

# K2 options (``K2Build.opt``), each bit for bit the launch without it:
OPT_SENT = 1  # o_proj's all-reduce through a sentinel region (sync.put_sent)
OPT_PRELOAD = 2  # the seam's block / prefix / norm loads before that poll
OPT_TAG_X = 8  # x rows also as tagged pairs to the router / latent GEMVs: no XRDY
OPT_SENT_LATR = 16  # the latent all-reduce through a sentinel region
OPT_SENT_FINAL = 32  # the final all-reduce through a sentinel region
OPT_SDOWN_FIRST = 64  # the shared-down tasks up waits on before the others
OPT_RLOG_PARTS = 256  # every router part pushes its partial: no part-0 sum hop
OPT_BATCH = 512  # the route's, down's and up's polls in one batch each
# o_proj's core rows issued between its two tasks' weights: a wave's loads are
# served in issue order, so the first task runs while the second's weights
# still arrive (stage_oproj). The same bits.
OPT_OPROJ_ORDER = 524288
# The latent norm's sums of squares put by wave 1, not by the waves that hold
# them: wave 0 pushed the CTA's down task to eight ranks just before, and a
# wave's store lands behind the ones it issued earlier. The same bits.
OPT_LMSQ_W1 = 2097152
OPT_FAST = OPT_OPROJ_ORDER | OPT_LMSQ_W1
# The routed experts' weight scales (w13s, w2s) loaded non-temporal, as their
# tiles are: a wave reads each scale line once, and the cached loads were a
# third of the scale loads' cost. The same bits.
OPT_SC_NT = 65536
# Down's weight scales from two loads an expert a wave, not three: the first
# two K steps' codes are bytes of one dword, which was loaded twice. The same
# bits. Worth it with OPT_SC_NT only (cached, the second load was nearly
# free).
OPT_DOWN_SC = 131072
# Gate/up's weight scales from two 4-dword loads a wave a task, not seven
# 1-dword ones: a K half's codes are 448 consecutive dwords, taken as 512 and
# handed to their lanes through 2 KB of the wave's LDS. The same bits.
OPT_UG_SCV = 1048576
# Down issues no batch of operands past the launch's experts: its loop took
# the next batch under every batch's MFMAs, and after the last one that was a
# whole batch of zero-range loads (no memory request, but each still issued)
# ahead of the fold. The same bits.
OPT_DOWN_TAIL = 128
OPT_EXPERTS = OPT_SC_NT | OPT_DOWN_SC | OPT_UG_SCV | OPT_DOWN_TAIL
# Down as a stream of slots, not of batches of five: a wave keeps three of its
# slots' operands in flight, multiplies the oldest and issues the next into
# the registers that freed (stages.moe.stage_down_win). A batch was waited for
# whole before the next was issued (2-3 us a round trip), its dead slots
# multiplied like its live ones, and INTER was polled behind five slots'
# weights, not three. Replaces OPT_DOWN_TAIL's loop and takes OPT_DOWN_SC's
# two scale loads a slot. The same bits.
OPT_DOWN_STREAM = 4
# o_proj's dead K chunk (a wave's second on waves 4 .. 7, past K = 1536) takes
# zero-range loads: no memory request for a product stage_o zeroes anyway.
OPT_O_DEAD = 8192
# the seam's first half polls the o_proj all-reduce (two items a thread) while
# the second half computes the block sources' slice rows (they do not wait on
# it); the prefix rows after. Needs OPT_SENT; replaces OPT_PRELOAD's loads.
# The same bits.
OPT_SLICE_SPLIT = 1 << 24
OPT_SENTS = OPT_SENT | OPT_SENT_LATR | OPT_SENT_FINAL
K2_OPT = (
    OPT_SENTS
    | OPT_PRELOAD
    | OPT_TAG_X
    | OPT_SDOWN_FIRST
    | OPT_RLOG_PARTS
    | OPT_BATCH
    | OPT_FAST
    | OPT_EXPERTS
    | OPT_O_DEAD
    | OPT_SLICE_SPLIT
    | OPT_DOWN_STREAM
)
NARROW_ROWS = 8  # this launch's widest step: the sentinel and tagged rows' size

_STREAM = fx.Stream(None)


class K2Build(msgspec.Struct, frozen=True):
    tokens: int
    nblocks: int  # the MLP AttnRes block sources
    eps: float = 1e-5  # mlp_res_norm
    out_eps: float = 1e-5  # post_attention_layernorm
    ln_eps: float = 1e-5  # the latent RMSNorm
    reduce: bool = True  # the final reduce here (else the next layer's K1)
    reset: bool = False  # a block-write layer: the prefix restarts at the o_proj output
    # the reduce writes out + the updated prefix (the layer's residual stream), and
    # the seam reads the incoming prefix from ``prefix_in``: no copy in, no add out.
    # False (the kernel checks): out is the MoE output alone
    fold: bool = True
    timeline: bool = False
    # fault injection (tests only): the wait to stall and how many launches
    # to let through first. Compile-time, so a serving build pays nothing.
    fault_site: int = 0
    fault_after: int = 0
    # timing experiments (7: route without its selection; 3 / 4 / 5: gate/up's,
    # down's, both's weight scales not loaded; 6 / 8: down's / gate/up's from one
    # load, not two: wrong results)
    xp: int = 0
    # a timeline build: the hand-off probe (``probe``) and the expert phases'
    # stamps a wave and an MFMA step (k2b.TL_UG_STEP ..)
    probe: bool = False
    guint: bool = False  # w13's AITER layout; see stages.moe.MoeBuild
    opt: int = 0  # the OPT_* bits
    ofmt: int = k2a.O_BF16  # o_proj's weight format; see stages.oproj.O_BF16


def peer_layout(s):
    """K2a's AR region, then K2b's: one parity's (name -> (byte offset, bytes))."""
    pairs = {"ar": k2a.ar_half_pairs(s), **k2b.peer_pairs(s)}
    return pair_layout(pairs.items())


def peer_bytes(s):
    lay = peer_layout(s)
    return 2 * max(o + n for o, n in lay.values())


def flags_offset() -> int:
    """Where every launch reads the guard flags in a rank's peer buffer.

    The runner allocates one peer buffer for all the widths. The flags follow
    the data, so they start after the widest data region of either launch.

    Both the runner and the kernel must use this function. A launch that
    computes the offset from its own width puts the flags inside the data
    region at every width below the widest one. The widths then disagree on
    where the flags are. A launch reads the bytes another width wrote, takes
    live data for an error word, and stops every rank.
    """
    return max(peer_bytes(MAX_ROWS), k2b.peer_bytes(MAX_ROWS))


def sent_layout() -> dict:
    """One layer parity's sentinel regions, name -> (byte offset, bytes): a word
    a (rank, bf16 pair, row), NARROW_ROWS rows."""
    sizes = {
        "ars": TP_ * NARROW_ROWS * HIDDEN // 2 * 4,
        "latrs": TP_ * NARROW_ROWS * k2b.LAT // 2 * 4,
        "finals": TP_ * NARROW_ROWS * HIDDEN // 2 * 4,
    }
    out, off = {}, 0
    for name, n in sizes.items():
        out[name] = (off, n)
        off += -(-n // 256) * 256
    return out


def sent_half_bytes() -> int:
    return max(o + n for o, n in sent_layout().values())


def sent_offset() -> int:
    """Where the sentinel regions start in a rank's peer buffer: past the guard
    flags, two layer parities. A word is pushed again two layers later, after
    a launch in between that its reader's rank finished first."""
    return -(-(flags_offset() + guard.FLAG_BYTES) // 4096) * 4096


def peer_alloc_bytes() -> int:
    """A rank's peer buffer: the parity halves, the guard flags, the sentinels."""
    return sent_offset() + 2 * sent_half_bytes()


# set by init_peer: a launch using the sentinel regions without it would read
# zeros as words that came
SENT_READY = False


def init_peer(buf: torch.Tensor) -> None:
    """Zero a rank's peer buffer (``peer_alloc_bytes``) and arm its sentinels."""
    global SENT_READY
    buf.zero_()
    buf[sent_offset() : peer_alloc_bytes()].fill_(0xFF)
    SENT_READY = True


def tag_offset() -> int:
    """Where the tagged x rows (OPT_TAG_X) start in the scratch: past every
    launch's layout at its widest, so no other launch's plain word sits where
    these keep tags."""
    from sgl_amd_mono.kimi_k3 import MAX_BLOCKS
    from sgl_amd_mono.kimi_k3.gfx950 import k1
    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre

    end = max(
        k2b.scratch_bytes(k2b.MoeBuild(tokens=MAX_ROWS)),
        scratch_bytes(K2Build(tokens=MAX_ROWS, nblocks=MAX_BLOCKS)),
        k1.scratch_bytes(MAX_ROWS),
        mla_pre.scratch_bytes(mla_pre.MlaPreBuild(tokens=MAX_ROWS, nblocks=MAX_BLOCKS)),
    )
    return -(-end // 4096) * 4096


def scratch_alloc_bytes() -> int:
    """The scratch every Kimi-K3 launch on a rank shares, tagged x rows included."""
    return tag_offset() + NARROW_ROWS * HIDDEN // 2 * 8


def scratch_layout(key: K2Build) -> dict:
    s = key.tokens
    a = k2a.scratch_layout(k2a.AttnPostBuild(tokens=s, nblocks=key.nblocks))
    end = max(o + n for o, n in a.values())
    b = k2b.scratch_layout(k2b.MoeBuild(tokens=s))
    lay = dict(a)
    for name, (o, n) in b.items():
        lay[name] = ((end + 15) // 16 * 16 + o, n)
    end = max(o + n for o, n in lay.values())
    lay["xrow"] = ((end + 15) // 16 * 16, s * HIDDEN * 2)
    return lay


def scratch_bytes(key: K2Build) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


@flyc.jit
def _oproj(c, gi):
    """o_proj tasks gi and gi + 200: both tasks' weights in flight at once (one
    memory latency, not two), then the MFMAs."""
    ops = [k2a.o_loads(c, gi + O_N * j) for j in range(O_ROUNDS)]
    k2a.load_core(c)
    mark(c, 25)
    for j in range_constexpr(O_ROUNDS):
        k2a.stage_o(c, gi + O_N * j, ops[j])
        if const_expr(j == 0):
            mark(c, 26)


@flyc.jit
def _oproj_ordered(c, gi):
    """``_oproj`` with the core rows' loads between the two tasks' (a wave's
    loads are served in issue order): the first task runs while the second's
    weights still arrive, not both tasks after both."""
    ops = [k2a.o_loads(c, gi)]
    core = k2a.core_issue(c)
    ops += [k2a.o_loads(c, gi + O_N * j) for j in range(1, O_ROUNDS)]
    k2a.core_store(c, core)
    mark(c, 25)
    for j in range_constexpr(O_ROUNDS):
        k2a.stage_o(c, gi + O_N * j, ops[j])
        if const_expr(j == 0):
            mark(c, 26)


def stage_oproj(c, gi):
    """This CTA's two o_proj tasks (OPT_OPROJ_ORDER: ``_oproj_ordered``)."""
    return (_oproj_ordered if c.get("oproj_order", False) else _oproj)(c, gi)


@flyc.jit
def stage_oproj_tail(c, bid):
    """o_proj task 400 + bid on AttnRes CTA bid (< 48), which would otherwise
    idle in its wait on the reduce: no o_proj CTA runs a third round."""
    t = O_ROUNDS * O_N + bid
    ops = k2a.o_loads(c, t)
    k2a.load_core(c)
    k2a.stage_o(c, t, ops)


PROBE0 = 43  # the probe's first timeline point
PROBE_REPS = 16


@flyc.jit
def probe(c, red):
    """``K2Build.probe`` (a timeline build): what one hand-off's pieces cost, measured
    by the launch's last CTA once its work is done (wave 0; a point after each
    step's drain). 43 start; a device-scope load of a word (44 first, 45
    again); a system-scope load of this rank's peer word (46, 47); a
    device-scope store (48); a system-scope store to this rank (49) and to
    every rank (50); PROBE_REPS polls of a word back to back: device scope
    (51), with ``s_sleep 1`` (52), system scope with it (53), eight words of
    system scope with it (54). The stores are tagged pairs of regions the
    launch is done with (XRDY's first, RLOG's of this rank: unread under
    OPT_RLOG_PARTS)."""
    tid, on, tls = c["tid"], True, c["tls"]
    dev, own = c["xrdy"], c["peer"]["rlog_own"]
    at = c["rank"] * c["S"] * (k2b.E // TP_) + c["lane"]

    def ld(a, i, n=1):
        return fx.Vector(
            bo.buffer_load(
                rsrc(a.value),
                fx.Int32(i) * 2,
                vec_width=2 * n,
                dtype=T.i32,
                cache_modifier=CM_DEV if a.space is Space.SCRATCH else CM_SYS,
            )
        )[0]

    stamp(on, tls, tid, PROBE0)
    acc = fx.Int32(0)
    if tid < 64:
        k = 1
        for a, i in ((dev, 0), (dev, 0), (own, at), (own, at)):
            acc = acc ^ ld(a, i)
            wait_vmem()
            stamp(on, tls, tid, PROBE0 + k)
            k += 1
        c["put"](dev, 0, fx.Int32(1))
        wait_vmem()
        stamp(on, tls, tid, PROBE0 + 5)
        c["put"](own, at, fx.Int32(1))
        wait_vmem()
        stamp(on, tls, tid, PROBE0 + 6)
        for p in range_constexpr(TP_):
            c["put"](c["peer"]["rlog"][p], at, fx.Int32(1))
        wait_vmem()
        stamp(on, tls, tid, PROBE0 + 7)
        k = 8
        for a, sleep, n in ((dev, 0, 1), (dev, 1, 1), (own, 1, 1), (own, 1, 8)):
            for _ in range_constexpr(PROBE_REPS):
                for q in range_constexpr(n):
                    acc = acc ^ ld(a, (at if a is own else 0) + 64 * q)
                wait_vmem()
                if const_expr(sleep):
                    rocdl.s_sleep(1)
            stamp(on, tls, tid, PROBE0 + k)
            k += 1
        fx.ptr_store(acc.bitcast(fx.Float32), red + tid)
    gpu.barrier()


_BUILDS: dict = {}


def build(key: K2Build):
    if key in _BUILDS:
        return _BUILDS[key]
    s, ns = key.tokens, key.nblocks + 1
    assert 1 <= s <= 8
    assert not key.opt & OPT_SLICE_SPLIT or key.opt & OPT_SENT, (
        "OPT_SLICE_SPLIT reduces the sentinel form"
    )
    lay = scratch_layout(key)
    play = peer_layout(s)
    half = peer_bytes(s) // 2

    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Int32, s * 2 * k2b.TOPK, 16]
        flag: fx.Array[fx.Int32, k2b.E, 16]
        expert: fx.Array[fx.Int32, k2b.MAX_U, 16]
        kof: fx.Array[fx.Int32, k2b.MAX_U * 8, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, s * (HIDDEN + gemv.LDS_PAD) // 2, 16]

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, s * ns * COLS, 16]
        dl: fx.Array[fx.Float32, s * COLS, 16]

    @fx.struct
    class UgLds:
        latq: fx.Array[fx.Int32, s * k2b.LAT // 8, 16]
        latsc: fx.Array[fx.Int32, s * k2b.LAT // 32, 16]
        av: fx.Array[fx.Float32, THREADS, 16]
        # OPT_UG_SCV: a wave's 512 scale dwords
        sc: fx.Array[fx.Int32, WAVES * 512 if key.opt & OPT_UG_SCV else 1, 16]

    @fx.struct
    class DownLds:
        interq: fx.Array[fx.Int32, s * k2b.TOPK * 48, 16]
        intsc: fx.Array[fx.Int32, s * k2b.TOPK * k2b.UG_GROUPS, 16]
        contrib: fx.Array[fx.Float32, s * k2b.TOPK * k2b.ROWS, 16]

    @fx.struct
    class PartsLds:
        rlp: fx.Array[fx.Float32, k2b.R_PARTS * k2b.E, 16]

    @fx.union
    class StageLds:
        early: EarlyLds
        attn: AttnLds
        ug: UgLds
        down: DownLds
        parts: PartsLds  # the route's router parts (OPT_RLOG_PARTS), after the mix

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else TL_LDS, 16]

    keyed = key_tuple(key, SOURCES)
    name = (
        f"k3_mono_k2_s{s}_nb{key.nblocks}_x{int(key.reset)}_r{int(key.reduce)}"
        f"_t{int(key.timeline)}"
        + ("_f1" if key.fold else "")
        + (f"_o{key.opt}" if key.opt else "")
        + (f"_w{key.ofmt}" if key.ofmt != k2a.O_BF16 else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        core: Int64,
        w_o: Int64,
        w_os: Int64,
        prefix: Int64,
        prefix_in: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        tl: Int64,
    ):
        _ = keyed
        own = load_ptr64(peers, rank)
        # Every wait of this launch runs under the guard. A wait past the
        # deadline sets this GPU's error word. It also flags every peer, so
        # their waits return too. The launch then stops on all of them.
        with guard.scope(
            guard.Guard(
                epoch,
                own=own,
                peers=peers,
                rank=rank,
                npes=TP_,
                # Not key.tokens: the offset is the same at every width. See
                # flags_offset().
                flags_offset=flags_offset(),
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            alloc = fx.SharedAllocator()
            lds = alloc.allocate(Smem).peek()
            rl = alloc.allocate(RouteLds).peek()
            st = alloc.allocate(StageLds)
            el, al, ul, dl, pl = (
                st.early.peek(),
                st.attn.peek(),
                st.ug.peek(),
                st.down.peek(),
                st.parts.peek(),
            )
            mb = Mailbox(step_tag(epoch, layer))
            par = uniform(ld_i32(epoch, 0)) % 2
            bases = peer_bases(peers, TP_)
            peer = {}
            for region in ("rlog", "lat", "latq", "latr", "final", "ar", "rlogp"):
                off = play[region][0]
                peer[region] = [
                    shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
                ]
                peer[region + "_own"] = shift(
                    preg(own, off, region), fx.Int64(par) * half
                )
            c = {
                "S": s,
                "NS": ns,
                "NB": key.nblocks,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rank": rank,
                "delta": True,
                "reset": key.reset,
                "fold": key.fold,
                # the top-16 by candidate rank; the latent quantized to MXFP4 by
                # its producers and pushed to every rank
                "route_v": 2,
                "latq_push": True,
                "gate_local": False,
                "debug": False,
                "eps": key.eps,
                "out_eps": key.out_eps,
                "ln_eps": key.ln_eps,
                "xp": key.xp,
                "guint": key.guint,
                "ofmt": key.ofmt,
                "lazy_inter": True,
                "put": mb.put,
                "put_bf": mb.put_bf,
                "put_words": mb.put_words,
                "poll": mb.poll,
                "red": lds.red.ptr,
                "peer": peer,
                "ar_peer": peer["ar"],
                "ar_own": peer["ar_own"],
                "xl": el.xl.ptr,
                "vals": al.vals.ptr,
                "delta_lds": al.dl.ptr,
                "latq": ul.latq.ptr,
                "latsc": ul.latsc.ptr,
                "av": ul.av.ptr,
                "ugsc": ul.sc.ptr,
                "ug_scv": bool(key.opt & OPT_UG_SCV),
                "interq": dl.interq.ptr,
                "intsc": dl.intsc.ptr,
                "contrib": dl.contrib.ptr,
                "scan": rl.scan.ptr,
                "rt": {
                    "route": rl.route.ptr,
                    "flag": rl.flag.ptr,
                    "expert": rl.expert.ptr,
                    "kof": rl.kof.ptr,
                },
                "xbuf": scratch + fx.Int64(lay["xrow"][0]),
                "xflags": NA,
                "tl_on": key.timeline,
                "tl_k2": key.timeline,
                "tl_fine": key.timeline and key.probe,
                "sc_nt": bool(key.opt & OPT_SC_NT),
                "down_sc": bool(key.opt & OPT_DOWN_SC),
                "down_tail": bool(key.opt & OPT_DOWN_TAIL),
                "down_win": bool(key.opt & OPT_DOWN_STREAM),
                "tls": lds.tls.ptr,
                "ln": scratch + fx.Int64(lay["ln"][0]),
                "shp": scratch + fx.Int64(lay["shp"][0]),
                "args": {
                    "core": core,
                    "w_o": w_o,
                    "w_os": w_os,
                    "prefix": prefix,
                    "prefix_in": prefix_in,
                    "blocks": blocks,
                    "blk_sm": blk_sm,
                    "blk_sr": blk_sr,
                    "ares_nw": ares_nw,
                    "ares_qk": ares_qk,
                    "in_nw": in_nw,
                    "x_dbg": 0,
                    "w_gate": w_gate,
                    "bias": bias,
                    "w_ld": w_ld,
                    "w_sgu": w_sgu,
                    "w_sd": w_sd,
                    "w13": w13,
                    "w13s": w13s,
                    "w2": w2,
                    "w2s": w2s,
                    "ln_w": ln_w,
                    "w_up": w_up,
                    "out": out,
                },
            }
            c["rlp"] = pl.rlp.ptr
            c["tag_x"] = bool(key.opt & OPT_TAG_X)
            c["rlog_parts"] = bool(key.opt & OPT_RLOG_PARTS)
            c["batch"] = bool(key.opt & OPT_BATCH)
            c["oproj_order"] = bool(key.opt & OPT_OPROJ_ORDER)
            c["lmsq_w1"] = bool(key.opt & OPT_LMSQ_W1)
            c["o_dead"] = bool(key.opt & OPT_O_DEAD)
            if const_expr(key.opt & OPT_TAG_X):
                c["xt"] = sreg(scratch, tag_offset(), "xt")
            c["sent_ar"] = bool(key.opt & OPT_SENT)
            c["sent_latr"] = bool(key.opt & OPT_SENT_LATR)
            # the K1 that takes a deferred reduce reads tagged pairs
            c["sent_final"] = bool(key.opt & OPT_SENT_FINAL) and key.reduce
            if const_expr(key.opt & OPT_SENTS):
                # this layer parity's copy
                lpar = fx.Int64(layer % 2) * sent_half_bytes()
                for region, (roff, _) in sent_layout().items():
                    off = sent_offset() + roff
                    c[region + "_peer"] = [
                        shift(preg(b, off, region), lpar) for b in bases
                    ]
                    c[region + "_own"] = shift(preg(own, off, region), lpar)
            for region in (
                "part",
                "wgt",
                "msq",
                "xrdy",
                "sgu",
                "h",
                "rpart",
                "lpart",
                "route",
                "inter",
                "isc",
                "lmsq",
                "lnrdy",
                "shrdy",
            ):
                c[region] = sreg(scratch, lay[region][0], region)
            on, tls = key.timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, TL_POINTS)
            # ---- o_proj on every CTA past AttnRes's
            eb = bid - E0
            lb = eb - k2b.R_TASKS
            is_r = (bid >= E0) & (eb < k2b.R_TASKS)
            is_l = (bid >= E0 + k2b.R_TASKS) & (lb < k2b.L_TASKS)
            # o_proj first (every AttnRes CTA waits on the slowest partial; loads
            # retire in order), the early weights after: they land before x does
            if is_r:
                stage_oproj(c, bid - O0)
                stamp(on, tls, tid, 1)
                rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
                k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
            if is_l:
                stage_oproj(c, bid - O0)
                stamp(on, tls, tid, 1)
                lops = k2b.early_loads(c, 3, lb // k2b.LQ_PARTS, lb % k2b.LQ_PARTS)
                k2b.early_compute(c, 3, lb // k2b.LQ_PARTS, lb % k2b.LQ_PARTS, lops)
            if (bid >= O0) & ~is_r & ~is_l:
                stage_oproj(c, bid - O0)
                stamp(on, tls, tid, 1)
                gi = bid - O0
                if gi < k2b.G_TASKS:
                    k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
            # ---- AttnRes: the reduced o_proj -> x; then route / SiTU
            if bid < NA:
                if bid < O_TAIL:
                    stage_oproj_tail(c, bid)
                stamp(on, tls, tid, 27)
                # PRELOAD: the slice's loads in flight across the o_proj poll
                if const_expr(key.opt & OPT_SLICE_SPLIT):
                    sld = slice_loads_split(c, bid)
                    k2a.stage_reduce_half(c, bid)
                    stage_slice_blocks(c, bid, sld)
                    gpu.barrier()
                    stamp(on, tls, tid, 1)
                    stage_slice_prefix(c, bid, sld)
                else:
                    sld = slice_loads(c, bid) if key.opt & OPT_PRELOAD else None
                    k2a.stage_reduce(c, bid)
                    stamp(on, tls, tid, 1)
                    stage_slice(c, bid, sld)
                stamp(on, tls, tid, 2)
                if bid < s:
                    stage_gate(c, bid)
                stamp(on, tls, tid, 8)
                stage_mix(c, bid, sld)
                if const_expr(key.opt & OPT_SENT):
                    # the words stage_reduce took, off the path to x
                    k2a.rearm_ar(c, bid)
                stamp(on, tls, tid, 9)
                stamp(on, tls, tid, 13)
                if bid < s:
                    k2b.stage_route(c, bid)
                stamp(on, tls, tid, 10)
                if (bid >= H0) & (bid < H0 + s):
                    k2b.stage_h(c, bid - H0)
            if bid >= NA:
                stamp(on, tls, tid, 2)
            # ---- the routed experts
            # the latent (ready ~10 us before the route) quantized first
            k2b.load_latq(c)
            stamp(on, tls, tid, 12)
            # the route table from a bitmask's wave scan
            nu = k2b.load_route2(c)
            stamp(on, tls, tid, 11)
            total = nu * k2b.UG_GROUPS
            last = total - 1
            # reversed placement: the round's leftover tasks go to the high CTAs,
            # whose early work ends first (the AttnRes / route CTAs start ug last)
            task = BLOCKS - 1 - bid
            ops = k2b.ug_loads(c, fx.min(task, last), task < total)
            # two tasks a turn, each prefetch under the other's compute, so a
            # prefetch stays in its operand registers (no loop-carried copy)
            while task + BLOCKS < total:
                ops_b = k2b.ug_loads(c, task + BLOCKS)
                k2b.stage_ug(c, task, ops)
                rocdl.sched_barrier(0)
                nxt = task + 2 * BLOCKS
                ops = k2b.ug_loads(c, fx.min(nxt, last), nxt < total)
                k2b.stage_ug(c, task + BLOCKS, ops_b)
                rocdl.sched_barrier(0)
                task = nxt
            if task < total:
                k2b.stage_ug(c, task, ops)
            stamp(on, tls, tid, 3)
            if bid < k2b.DOWN_TASKS:
                if const_expr(key.opt & OPT_DOWN_STREAM):
                    dops = k2b.down_win_loads(c, bid, nu)
                    k2b.load_inter(c)
                    stamp(on, tls, tid, 15)
                    k2b.stage_down_win(c, bid, nu, dops)
                else:
                    dops = k2b.down_loads(c, bid, nu, c["wave"])
                    k2b.load_inter(c)
                    stamp(on, tls, tid, 15)
                    k2b.stage_down(c, bid, nu, dops)
                stamp(on, tls, tid, 16)
            if const_expr(key.opt & OPT_SDOWN_FIRST):
                k2b.run_sdown_first(c, bid, w_sd)
                k2b.run_sdown_rest(c, bid, w_sd)
            else:
                k2b.run_sdown_rest(c, bid, w_sd)
                k2b.run_sdown(c, bid, w_sd)
            stamp(on, tls, tid, 4)
            if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
                k2b.stage_lnorm(c, bid - k2b.LN0)
            stamp(on, tls, tid, 5)
            if bid < k2b.UP_TASKS:
                k2b.stage_up(c, bid)
            stamp(on, tls, tid, 6)
            if const_expr(key.reduce):  # noqa: SIM102 (traced: `and` does not combine traced values)
                if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
                    k2b.stage_reduce(c, bid - k2b.RED0)
            stamp(on, tls, tid, 7)
            if const_expr(key.timeline and key.probe):  # noqa: SIM102 (traced: `and` does not combine traced values)
                if bid == BLOCKS - 1:
                    probe(c, lds.red.ptr)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        core: Int64,
        w_o: Int64,
        w_os: Int64,
        prefix: Int64,
        prefix_in: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            core,
            w_o,
            w_os,
            prefix,
            prefix_in,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_gate,
            bias,
            w_ld,
            w_sgu,
            w_sd,
            w13,
            w13s,
            w2,
            w2s,
            ln_w,
            w_up,
            out,
            scratch,
            peers,
            rank,
            epoch,
            layer,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = launch
    return launch


TP_ = k2b.TP


def route_experts(scratch: torch.Tensor, key: K2Build) -> torch.Tensor:
    """The experts the last launch of ``key`` routed its rows to, [rows, TOPK]
    int32, read back from the scratch's ROUTE pairs. A debug read (it syncs):
    the distinct ones are the experts whose weights that launch read."""
    off, _ = scratch_layout(key)["route"]
    n = key.tokens * 2 * k2b.TOPK * 8
    pairs = scratch[off : off + n].view(torch.int32).view(key.tokens, -1, 2)
    return pairs[:, : k2b.TOPK, 0]


def ptr(t):
    return 0 if t is None else t.data_ptr()


def k2_launch(
    key: K2Build,
    *,
    core,
    w_o,
    prefix,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_gate,
    bias,
    w_ld,
    w_sgu,
    w_sd,
    w13,
    w13s,
    w2,
    w2s,
    ln_w,
    w_up,
    out,
    scratch,
    peers,
    rank,
    epoch,
    layer,
    tl=None,
    prefix_in=None,
    w_os=None,
):
    """Host launcher: ``core`` [S, 1536] (o_proj's input), ``prefix`` updated in
    place (read from ``prefix_in`` when given), ``out`` the MoE output [S, 7168]
    (plus the updated prefix under ``key.fold``); MoE weights as ``moe``. ``w_o``
    is o_proj's [7168, 1536] storage in ``key.ofmt``, and ``w_os`` its fp32 scale
    a row when that is FP8."""
    assert (
        w_o.shape == (HIDDEN, k2a.OK)
        and core.is_contiguous()
        and prefix.is_contiguous()
    )
    wfmt.check(fmt=key.ofmt, w=w_o, scale=w_os, rows=HIDDEN, k=k2a.OK)
    assert w_up.shape == (k2b.UP_N, k2b.LAT) and w_up.is_contiguous()
    assert SENT_READY or not key.opt & OPT_SENTS, "OPT_SENTS without init_peer"
    assert not key.opt & OPT_TAG_X or scratch.numel() >= scratch_alloc_bytes(), (
        "OPT_TAG_X without scratch_alloc_bytes of scratch"
    )
    _run_compiled(
        build(key),
        core.data_ptr(),
        w_o.data_ptr(),
        ptr(w_os),
        prefix.data_ptr(),
        (prefix if prefix_in is None else prefix_in).data_ptr(),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        ares_nw.data_ptr(),
        ares_qk.data_ptr(),
        in_nw.data_ptr(),
        w_gate.data_ptr(),
        bias.data_ptr(),
        w_ld.data_ptr(),
        w_sgu.data_ptr(),
        w_sd.data_ptr(),
        w13.data_ptr(),
        w13s.data_ptr(),
        w2.data_ptr(),
        w2s.data_ptr(),
        ln_w.data_ptr(),
        w_up.data_ptr(),
        out.data_ptr(),
        scratch.data_ptr(),
        peers.data_ptr(),
        rank,
        epoch.data_ptr(),
        layer,
        ptr(tl),
        torch.cuda.current_stream(),
    )
