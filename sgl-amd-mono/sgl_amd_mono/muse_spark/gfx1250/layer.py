# SPDX-License-Identifier: Apache-2.0
"""Build the Muse Spark launches: K1 (``build_k1``) and K-attn (``build_kattn``) standalone,
and the whole layer (``build_layer``: attention, K2, K3 and the next layer's K1 in one launch)."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import CM_DEV, KernArgs
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import LAYER_SLOTS, MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx1250.device import (
    FLAG_STRIDE,
    acquire_loads,
    global_atomic,
    poll_flags,
    step_tag,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    GATE_TASKS,
    HEAD_TASKS,
    attn_rows,
    k1_scratch_layout,
    kattn_scratch_layout,
    scratch_bytes,
)
from sgl_amd_mono.muse_spark.gfx1250.stages import attention, pre_attn

BRIDGE = compat.install()  # FlyDSL 0.3.2: the upstream helpers the image lacks
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)


class K1Build(msgspec.Struct, frozen=True):
    """A K1 build: the step's row count and the fault injection site
    (SGLANG_AMD_MONO_FAULT_INJECT: the wait this rank stalls at, once
    ``fault_after`` launches have run)."""

    tokens: int
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False  # stage stamps into the ``k1_trace`` region (``device.stamp``)
    defer: bool = False  # a merged launch's K1 with the boundary's norms deferred (``stage_gemv_deferred``)
    kv_rows: int = 0  # the full layers' KV pool rows when it is head-major ([head][row][dim]; 0: NHD)
    swa_rows: int = (
        0  # the sliding layers' (SWA) KV pool rows when it is head-major (0: NHD)
    )
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (else fp8 NHD, 16-key pages)


def k1_context(
    key: K1Build,
    lds,
    args: dict,
    scratch,
    tag,
    layout: dict,
    merged: bool = False,
    layer=None,
) -> dict:
    """K1's context: LDS views, the mailbox, the scratch regions and arguments.
    ``merged``: x comes from this launch's earlier stages (device-scope loads)."""
    s = key.tokens
    tid = fx.thread_idx.x
    mb = Mailbox(tag)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        "red": lds.red.ptr,
        "put": mb.put,
        "poll": mb.poll,
        "args": args,
        "x_cm": CM_DEV
        if merged
        else 0,  # x from this launch: past the L2 (another XCD wrote it)
        "defer": key.defer,
        "kv_rows": key.kv_rows,
        "swa_rows": key.swa_rows,
        "kv5d": key.kv5d,
        "trace_on": key.trace,
        "layer": layer,
    }
    for region, (off, _) in layout.items():
        c[region[3:]] = sreg(scratch, off, region)  # "k1_part" -> c["part"]
    return c


def build_k1(key: K1Build):
    """``@flyc.jit`` launcher of K1 for a step of ``key.tokens`` rows."""
    tokens = key.tokens
    assert 1 <= tokens <= MAX_TOKENS
    name = kernel_symbol(
        "muse_spark_k1",
        s=tokens,
        f=key.fault_site,
        t=int(key.trace),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
    )
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = k1_scratch_layout()
    Lds = pre_attn.k1_lds(tokens)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        x: Int64,
        w: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        swa_map: Int64,
        k_cache: Int64,
        v_cache: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        g_out: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
    ):
        # every wait runs under the guard (deadline, error words); K1 exchanges
        # nothing with its peers, so a failure stays on this GPU
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "x": x, "w": w, "cos_sin": cos_sin, "positions": positions, "slots": slots,
                "swa_map": swa_map, "k_cache": k_cache, "v_cache": v_cache, "q_out": q_out,
                "k_out": k_out, "v_out": v_out, "g_out": g_out, "use_rope": use_rope,
                "use_swa": use_swa, "slot64": slot64, "swa64": swa64,
            }  # fmt: skip
            c = k1_context(
                key, lds, args, scratch, step_tag(epoch, layer), layout, layer=layer
            )
            pre_attn.run_k1(c, c["bid"])

    @flyc.jit
    def launch(
        x: Int64,
        w: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        swa_map: Int64,
        k_cache: Int64,
        v_cache: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        g_out: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            x, w, cos_sin, positions, slots, swa_map, k_cache, v_cache, q_out, k_out,
            v_out, g_out, scratch, epoch, layer, use_rope, use_swa, slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


class KAttnBuild(msgspec.Struct, frozen=True):
    """A K-attn build: the step's row count and rows a request, the row tiles a
    task shares its K / V loads over (clamped to the row tiles of ``q_len``; four
    spill registers, two fit), and the fault injection site."""

    tokens: int
    q_len: int = 8
    nt: int = 2
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    kind: str = ""  # "sliding": a sliding layer's own build (attention.run_kattn's SL); "": any layer
    kv_rows: int = (
        0  # the full layers' KV pool rows when head-major ([head][row][dim]; 0: NHD)
    )
    swa_rows: int = 0  # the sliding layers' (SWA) KV pool rows when head-major (0: NHD)
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (else fp8 NHD, 16-key pages)
    plan_in: bool = False  # the step's partition plan comes from the plan launch (``build_attn_plan``)


def _attn_views(lds):
    """The K-attn LDS views of a union holding them as (loop, tree) or (aloop, atree)."""
    if hasattr(lds, "aloop"):
        return lds.aloop.peek(), lds.atree.peek()
    return lds.loop.peek(), lds.tree.peek()


def kattn_context(
    key: KAttnBuild, lds, args: dict, scratch, tag, layout: dict, layer=None
) -> dict:
    """K-attn's context: LDS views, the mailbox, the scratch region and arguments."""
    tid = fx.thread_idx.x
    mb = Mailbox(tag)
    c = {
        "S": key.tokens,
        "QL": key.q_len,
        "NT": min(key.nt, (attn_rows(key.q_len) + 15) // 16),
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        **attention.lds_views(*_attn_views(lds)),
        "put": mb.put,
        "poll": mb.poll,
        "args": args,
        "trace_on": key.trace,
        "layer": layer,
        "KIND": key.kind,
        "kv_rows": key.kv_rows,
        "swa_rows": key.swa_rows,
        "kv5d": key.kv5d,
        "plan_in": key.plan_in,
    }
    for region in (
        "attn_part",
        "attn_pflag",
        "attn_l2",
        "attn_l2flag",
        "attn_trace",
        "attn_plan",
    ):
        c[region[5:]] = sreg(
            scratch, layout[region][0], region
        )  # "attn_part" -> c["part"]
    return c


def build_kattn(key: KAttnBuild):
    """``@flyc.jit`` launcher of K-attn for ``key.tokens`` rows, ``key.q_len`` a request."""
    S, QL, NT = key.tokens, key.q_len, key.nt
    assert QL in (1, 8) and S % QL == 0 and 1 <= S <= MAX_TOKENS
    row_tiles = (attn_rows(QL) + 15) // 16
    NT = min(NT, row_tiles)
    assert row_tiles % NT == 0, (row_tiles, NT)
    name = kernel_symbol(
        "muse_spark_kattn",
        s=S,
        q=QL,
        n=NT,
        f=key.fault_site,
        t=int(key.trace),
        **({"k": key.kind} if key.kind else {}),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
        **({"pl": 1} if key.plan_in else {}),
    )
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = kattn_scratch_layout(S, QL)
    Loop, Tree = attention.kattn_lds(NT, key.kv5d)

    @fx.union
    class Lds:
        loop: Loop  # type: ignore[valid-type]
        tree: Tree  # type: ignore[valid-type]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kattn(
        q: Int64,
        o: Int64,
        k_cache: Int64,
        v_cache: Int64,
        page_table: Int64,
        table_stride: Int32,  # int32 entries a request's row of the table
        table_bytes: Int32,  # the table's size: a key past the row reads page 0
        seq_lens: Int64,  # int32 / int64: the request's keys before this step's rows
        lens64: Int32,  # seq_lens is int64
        extra: Int32,  # keys past seq_lens (the step's rows a verify adds: QL; 0 for decode)
        window: Int32,  # the sliding window (keys), 0 for full attention
        part_in: Int32,  # keys a partition (a multiple of CHUNK); 0: sized here
        scale_bits: Int32,  # the softmax scale, f32 bits
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
    ):
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds)
            args = {
                "q": q, "o": o, "k_cache": k_cache, "v_cache": v_cache, "page_table": page_table,
                "table_stride": table_stride, "table_bytes": table_bytes, "seq_lens": seq_lens,
                "lens64": lens64, "extra": extra, "window": window, "part_in": part_in,
                "scale_bits": scale_bits,
            }  # fmt: skip
            c = kattn_context(
                key, lds, args, scratch, step_tag(epoch, layer), layout, layer=layer
            )
            attention.run_kattn(c)

    @flyc.jit
    def launch(
        q: Int64,
        o: Int64,
        k_cache: Int64,
        v_cache: Int64,
        page_table: Int64,
        table_stride: Int32,
        table_bytes: Int32,
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scale_bits: Int32,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kattn(
            q, o, k_cache, v_cache, page_table, table_stride, table_bytes, seq_lens, lens64,
            extra, window, part_in, scale_bits, scratch, epoch, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


class PlanBuild(msgspec.Struct, frozen=True):
    """The attention plan launch of a step of ``tokens`` rows, ``q_len`` a request (``nt`` as the attention's)."""

    tokens: int
    q_len: int = 8
    nt: int = 2


def build_attn_plan(key: PlanBuild):
    """``@flyc.jit`` launcher of the step's attention plan (``attention.run_attn_plan``): one wave computes the
    partition and every request's partition count of both layer kinds and stores them in K-attn's scratch
    (``attn_plan``), where the step's attention launches built with ``plan_in`` load them. Once a step, ahead of
    its first attention."""
    S, QL = key.tokens, key.q_len
    assert QL in (1, 8) and S % QL == 0 and 1 <= S <= MAX_TOKENS
    NT = min(key.nt, (attn_rows(QL) + 15) // 16)
    name = kernel_symbol("muse_spark_attn_plan", s=S, q=QL, n=NT)
    keyed = key_tuple(key, SOURCES)
    off = kattn_scratch_layout(S, QL)["attn_plan"][0]

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def plan(
        seq_lens: Int64,  # int32 / int64: the request's keys before this step's rows
        lens64: Int32,  # seq_lens is int64
        extra: Int32,  # keys past seq_lens (the step's rows a verify adds: QL; 0 for decode)
        window: Int32,  # the sliding layers' window (keys)
        part_in: Int32,  # keys a partition (a multiple of CHUNK); 0: sized here
        scratch: Int64,  # K-attn's scratch
    ):
        a = {
            "seq_lens": seq_lens,
            "lens64": lens64,
            "extra": extra,
            "window": window,
            "part_in": part_in,
        }
        attention.run_attn_plan(S, QL, NT, a, sreg(scratch, off, "attn_plan"))

    @flyc.jit
    def launch(
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scratch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        plan(seq_lens, lens64, extra, window, part_in, scratch).launch(
            grid=(1,), block=(WAVE,), stream=stream
        )

    return launch


def k1_late(tokens: int, npes: int) -> list:
    """A merged launch's CTAs that reach the next K1 late, [(first CTA, count)]: the
    boundary CTAs and, where the others can hold their tiles, the active unpool CTAs
    (``ffn.k3_bases``); the GEMV spreads over the others (``pre_attn.spread_tiles``)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn
    from sgl_amd_mono.muse_spark.gfx1250.stages.pre_attn import spread_max_tiles

    b = ffn.k3_bases(tokens, npes)
    late = [(b["bnd0"], tokens), (b["unp0"], b["unp_jobs"])]
    # Where the fin CTAs are few (plain decode below 8 rows) the unpool CTAs fit below BLOCKS, and the rule below
    # would leave the GEMV to the few CTAs left (slower than with every CTA but the boundary's); the unpool ends
    # well before the boundary's x. SGLANG_AMD_MONO_K1_LATE_UNP=1 keeps the unpool CTAs out.
    spread_all = os.environ.get("SGLANG_AMD_MONO_K1_LATE_UNP", "0") != "1"
    if (
        spread_all
        or b["unp0"] + b["unp_jobs"] > BLOCKS
        or spread_max_tiles(late) > SPREAD_TILES_MAX
    ):
        late = late[
            :1
        ]  # (wider steps: the unpool CTAs keep their part; the registers cap a CTA's tiles)
    return late


SPREAD_TILES_MAX = 14  # row tiles a CTA's GEMV holds in flight at most (two VGPR quads a tile and k-step)


class LayerBuild(msgspec.Struct, frozen=True):
    """A whole-layer build: the step's row count and rows a request, the TP / EP
    size, whether the next layer's K1 ends the launch, whether the FFN boundary is
    the last layer's, and the fault injection site."""

    tokens: int
    q_len: int = 8
    npes: int = 8
    next_k1: bool = True
    last: bool = False
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    fp8_dense: bool = False  # the pooler and unpooler as packed FP8 copies
    tpx: bool = False  # TP experts (``K3Build.tpx``)
    defer_k1: bool = (
        False  # the next K1 folds the FFN boundary's norms itself (needs next_k1)
    )
    xq_pre: bool = True  # K2's xn hands K3 the expert input as MXFP4 blocks (S <= 16; K3Build.xq_pre)
    ug_dyn: bool = (
        False  # K3's ug items from a launch-wide queue (with xq_pre; K3Build.ug_dyn)
    )
    pshard: bool = (
        False  # the pooler sharded by rows over the ranks (K2Build.pshard; npes == 8)
    )
    kshard: bool = False  # the K-sharded boundary (K2Build.kshard; with pshard, 8 rows at npes == 8)
    kind: str = (
        ""  # "sliding": the sliding layers' own build (KAttnBuild.kind); "": any layer
    )
    kv_rows: int = 0  # the full layers' KV pool rows when head-major (the K1 writes, the full layers' reads; 0: NHD)
    swa_rows: int = 0  # the sliding layers' (SWA) KV pool rows when head-major (K1's SWA writes, the sliding reads; 0: NHD)
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (K1Build / KAttnBuild.kv5d)
    pf: bool = False  # before the next K1, warm each XCD's L2 with the next layer's kernel code (code_prefetch)
    plan_in: bool = False  # the attention's partition plan comes from the plan launch (KAttnBuild.plan_in)
    bf16_exp: bool = False  # bf16 experts in place (layers 0 and 61: K3Build.bf16_exp)


# The code prefetch's table, past K1's scratch: entry (tokens, layer) = the code (address, bytes) of the kernel the
# next layer launches, filled by the runner once that kernel is loaded (0 bytes: nothing). A kernel switch (the
# sliding / full builds alternate) waits for instruction fetch from HBM otherwise: the other build's code
# has left L2. The warm-up only reads: exact.
def pf_table_offset() -> int:
    return (scratch_bytes(k1_scratch_layout()) + 255) // 256 * 256


def pf_table_bytes() -> int:
    return (MAX_TOKENS + 1) * LAYER_SLOTS * 16


def pf_entry(tokens: int, layer: int) -> int:
    return pf_table_offset() + (tokens * LAYER_SLOTS + layer) * 16


@flyc.jit
def prefetch_code(entry, lds_ptr, bid):
    """Wave 0 of each CTA: the table entry by a scalar load, then one 4 B async LDS copy a 128 B line of the
    code (line bid * WAVE + lane) into a dead LDS word; lanes past the code's bytes (and 0 bytes) read
    nothing. Nothing waits on the copy: it only warms L2 (the launch's end drains it)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import as_ir_value

    from sgl_amd_mono.muse_spark.gfx1250.device import lds_dma_4

    tid = fx.thread_idx.x
    if tid < WAVE:
        v4 = llvm.inline_asm(
            ir.VectorType.get([4], ir.IntegerType.get_signless(32)),
            [as_ir_value(fx.Int64(entry))],
            "s_load_b128 $0, $1, 0x0\n\ts_wait_kmcnt 0x0",
            "=s,s",
            has_side_effects=True,
        )
        w = fx.Vector(v4, (4,), fx.Int32)
        addr = (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))
        voff = (bid * WAVE + tid) * 128
        if voff < w[2]:
            lds_dma_4(addr, lds_ptr, voff)


def build_layer(key: LayerBuild):
    """``@flyc.jit`` launcher of a whole MXFP4 layer: the attention, K2, K3 and,
    with ``key.next_k1``, the next layer's K1, in one launch for ``key.tokens``
    rows, ``key.q_len`` a request, on a rank of a ``key.npes``-way TP / EP group.

    Every stage boundary is a mailbox flag: the attention's merge tasks flag each
    (request, KV head, row tile)'s o rows for K2's og tasks; K2's route / xn tasks
    flag each token for K3; K3's boundary task flags each token's x for the next
    layer's K1 (under that layer's tag). The LDS is the union of the stages' (a
    CTA is done with a stage's rows before it starts the next); the stages'
    scratch regions stay separate. A CTA runs the next layer's K1 only after its
    K3 stages, which every CTA's attention and K2 stages precede (K3's chain of
    flags runs through every token's route and expert input), so K1's q / g
    outputs are written after every read of this layer's.
    """
    from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, k2_context
    from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, k3_context
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn, post_attn
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
        k2_scratch_layout,
        sym_bytes,
    )

    S, QL, W, next_k1, last = key.tokens, key.q_len, key.npes, key.next_k1, key.last
    assert (
        1 <= S <= MAX_TOKENS
        and S % QL == 0
        and QL in (1, 8)
        and 1 <= W <= guard.FLAG_WORDS
    )
    name = kernel_symbol("muse_spark_layer", s=S, q=QL, w=W, n=int(next_k1), l=int(last), f=key.fault_site, t=int(key.trace), p8=int(key.fp8_dense), x=int(key.tpx), d=int(key.defer_k1 and next_k1), xq=int(key.xq_pre and S <= 16 and not key.bf16_exp), u=int(key.ug_dyn and key.xq_pre and S == 16 and not key.bf16_exp), ps=int(key.pshard), ks=int(key.kshard), **({"k": key.kind} if key.kind else {}), **({"hm": key.kv_rows} if key.kv_rows else {}), **({"hs": key.swa_rows} if key.swa_rows else {}), **({"kv": 5} if key.kv5d else {}), **({"pf": 1} if key.pf and next_k1 else {}), **({"pl": 1} if key.plan_in else {}), **({"bf": 1} if key.bf16_exp else {}))  # fmt: skip
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after, tr = key.fault_site, key.fault_after, key.trace
    defer = key.defer_k1 and next_k1
    k1_key = K1Build(
        S,
        fault_site,
        fault_after,
        tr,
        defer,
        key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
    )
    ka_key = KAttnBuild(
        S,
        QL,
        fault_site=fault_site,
        fault_after=fault_after,
        trace=tr,
        kind=key.kind,
        kv_rows=key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
        plan_in=key.plan_in,
    )
    xq = key.xq_pre and S <= 16 and not key.bf16_exp
    assert not key.pshard or (W == 8 and not key.fp8_dense), (
        "the sharded pooler: TP 8, bf16"
    )
    k2_key = K2Build(
        S,
        W,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        defer,
        xq,
        key.pshard,
        key.kshard,
    )
    ugd = key.ug_dyn and xq and S >= 16  # (it pays from 16 rows on: more items a CTA)
    k3_key = K3Build(
        S,
        W,
        last,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        key.tpx,
        defer,
        xq,
        ugd,
        key.bf16_exp,
    )
    k1_layout, ka_layout = k1_scratch_layout(), kattn_scratch_layout(S, QL)
    k2_layout, k3_layout = k2_scratch_layout(), ffn.k3_scratch_layout()
    sy = ffn.k3_sym_layout(W)
    flags_offset = sym_bytes(W)
    ALoop, ATree = attention.kattn_lds(
        min(ka_key.nt, (attn_rows(QL) + 15) // 16), key.kv5d
    )
    K2Lds, K3Lds, K1Lds = (
        post_attn.k2_lds(S),
        ffn.k3_lds(S, bf16_exp=key.bf16_exp),
        pre_attn.k1_lds(S),
    )

    @fx.struct
    class PfLds:
        buf: fx.Array[
            fx.Float32, 64, 16
        ]  # the code prefetch's dead DMA words (its own LDS symbol)

    @fx.union
    class Lds:
        aloop: ALoop  # type: ignore[valid-type]
        atree: ATree  # type: ignore[valid-type]
        k2: K2Lds  # type: ignore[valid-type]
        k3: K3Lds  # type: ignore[valid-type]
        k1: K1Lds  # type: ignore[valid-type]

    def layer_body(
        # hot entry + attention args first (default preload=8 args = 16 dwords into user SGPRs;
        # zero alignment padding throughout)
        epoch: Int64, q: Int64, k_cache: Int64, v_cache: Int64, page_table: Int64,
        seq_lens: Int64, scratch_a: Int64, o: Int64, g: Int64,
        layer: Int32, table_stride: Int32, table_bytes: Int32, lens64: Int32, extra: Int32,
        window: Int32, part_in: Int32, scale_bits: Int32, last_in: Int32, rank: Int32,
        # K2 pointers (reloaded stage-locally via KernArgs)
        sym: Int64, peers: Int64,
        res: Int64, w_o: Int64, alpha: Int64, beta: Int64, pre_w: Int64, w_router: Int64,
        arg_pad: Int64, bias: Int64, w_pool: Int64, xn_w: Int64, ids: Int64, scores: Int64,
        xin: Int64, scratch2: Int64,
        # K3 pointers (reloaded stage-locally via KernArgs)
        w13: Int64, s13: Int64, w2: Int64, s2: Int64, pen_w: Int64, pfw: Int64,
        alpha2: Int64, beta2: Int64, npw: Int64, w_unpool: Int64, attn_out: Int64, scratch3: Int64,
        # next K1 pointers (reloaded stage-locally via KernArgs)
        w1: Int64, cos_sin: Int64, positions: Int64, slots: Int64, swa_map: Int64, k_cache1: Int64,
        v_cache1: Int64, k_out: Int64, v_out: Int64, scratch1: Int64,
        # trailing Int32 scalars
        local_start: Int32, use_rope1: Int32, use_swa1: Int32, slot64: Int32, swa64: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=W,
                flags_offset=flags_offset,
                fault_site=fault_site or None,
                fault_after=fault_after,
            )  # fmt: skip
        ):
            lds_alloc = fx.SharedAllocator()
            lds = lds_alloc.allocate(Lds)
            pf = key.pf and next_k1
            if const_expr(pf):
                pfl = lds_alloc.allocate(PfLds)
            tag = step_tag(epoch, layer)
            bid = fx.block_idx.x
            if const_expr(ugd):
                # K3's ug queue starts at 0: CTA 0 zeroes it before its xn task (token 0),
                # whose flag (after a release) every K3 CTA polls before its first ticket
                if (bid == 0) & (fx.thread_idx.x == 0):
                    a_ug = ka("scratch3")
                    global_atomic(
                        a_ug.scratch3 + fx.Int64(k3_layout["k3_ugq"][0]), 0, xchg=True
                    )
            # ---- Stage 1: Attention (uses preloaded entry args directly; loads only scratch2 for o_flag)
            a_args = {
                "q": q, "o": o, "k_cache": k_cache, "v_cache": v_cache, "page_table": page_table,
                "table_stride": table_stride, "table_bytes": table_bytes, "seq_lens": seq_lens,
                "lens64": lens64, "extra": extra, "window": window, "part_in": part_in,
                "scale_bits": scale_bits, "g": g,
            }  # fmt: skip
            aa = ka("scratch2")
            oflag_a = sreg(aa.scratch2, k2_layout["k2_oflag"][0], "k2_oflag")
            ca = kattn_context(
                ka_key, lds, a_args, scratch_a, tag, ka_layout, layer=layer
            )
            attention.run_kattn(ca, o_flag=oflag_a)
            # ---- Stage 2: K2 (stage-local KernArgs issued before the barrier so s_loads hide under it)
            a2 = ka(
                "o", "g", "res", "w_o", "alpha", "beta", "pre_w", "w_router", "bias",
                "w_pool", "xn_w", "ids", "local_start", "scores", "xin", "npw", "alpha2",
                "scratch2", "sym", "peers", "rank", "layer",
            )  # fmt: skip
            k2_args = {
                "o": a2.o, "g": a2.g, "res": a2.res, "w_o": a2.w_o, "alpha": a2.alpha,
                "beta": a2.beta, "pre_w": a2.pre_w, "w_router": a2.w_router, "bias": a2.bias,
                "w_pool": a2.w_pool, "xn_w": a2.xn_w, "ids": a2.ids, "local_start": a2.local_start,
                "scores": a2.scores, "xin": a2.xin, "npw": a2.npw, "alpha2": a2.alpha2,
            }  # fmt: skip
            c2 = k2_context(
                k2_key,
                lds.k2.peek(),
                k2_args,
                a2.scratch2,
                a2.sym,
                a2.peers,
                a2.rank,
                tag,
                k2_layout,
                layer=a2.layer,
            )
            ffn.lds_barrier()  # this CTA is done with the attention's LDS
            post_attn.run_k2(
                c2,
                route_flag=c2["rflag"],
                xin_flag=c2["xinflag"],
                o_flag=c2["oflag"],
                QL=QL,
            )
            # ---- Stage 3: K3 (stage-local KernArgs issued before the barrier)
            a3 = ka(
                "xin", "ids", "scores", "local_start", "w13", "s13", "w2", "s2", "pen_w",
                "res", "pfw", "alpha2", "beta2", "npw", "w_unpool", "attn_out", "last_in",
                "scratch2", "scratch3", "sym", "peers", "rank", "layer",
                *(("scratch1",) if next_k1 else ()),
            )  # fmt: skip
            k3_args = {
                "xin": a3.xin, "ids": a3.ids, "scores": a3.scores, "local_start": a3.local_start,
                "w13": a3.w13, "s13": a3.s13, "w2": a3.w2, "s2": a3.s2, "pen_w": a3.pen_w,
                "res": a3.res, "pfw": a3.pfw, "alpha": a3.alpha2, "beta": a3.beta2, "npw": a3.npw,
                "w_unpool": a3.w_unpool, "attn_out": a3.attn_out, "last": a3.last_in,
                "xinq": a3.scratch2 + fx.Int64(k2_layout["k2_xinq"][0]),
            }  # fmt: skip
            c3 = k3_context(
                k3_key,
                lds.k3.peek(),
                k3_args,
                a3.scratch3,
                a3.sym,
                a3.peers,
                a3.rank,
                tag,
                k3_layout,
                sy,
                layer=a3.layer,
            )
            rflag3 = sreg(a3.scratch2, k2_layout["k2_rflag"][0], "k2_rflag")
            xinflag3 = sreg(a3.scratch2, k2_layout["k2_xinflag"][0], "k2_xinflag")
            resflag3 = sreg(a3.scratch2, k2_layout["k2_resflag"][0], "k2_resflag")
            idx3 = sreg(a3.scratch2, k2_layout["k2_idx"][0], "k2_idx")
            ffn.lds_barrier()
            if const_expr(next_k1):
                tag1 = tag + 1
                xflag3 = sreg(a3.scratch1, k1_layout["k1_xflag"][0], "k1_xflag")
                xput3 = Mailbox(tag1).put
                ffn.run_k3(
                    c3,
                    route_flag=rflag3,
                    xin_flag=xinflag3,
                    x_flag=xflag3,
                    x_put=xput3,
                    res_flag=(resflag3, S * post_attn.a_parts(S)),
                    ids_mb=idx3,
                    sc_mb=c3.get("own_scx"),
                )
                # ---- Stage 4: Next layer's K1 (stage-local KernArgs issued before the barrier)
                a1 = ka(
                    "w1", "pfw", "beta2", "npw", "cos_sin", "positions", "slots", "swa_map",
                    "k_cache1", "v_cache1", "q", "k_out", "v_out", "g", "use_rope1", "use_swa1",
                    "slot64", "swa64", "scratch1", "layer",
                    *(("scratch2", "scratch3", "sym") if defer else ("attn_out",)),
                )  # fmt: skip
                k1_args = {
                    "x": (a1.scratch2 + fx.Int64(k2_layout["k2_c1"][0])) if defer else a1.attn_out,
                    "w": a1.w1, "pfw": a1.pfw, "beta2": a1.beta2, "npw": a1.npw,
                    "cos_sin": a1.cos_sin, "positions": a1.positions, "slots": a1.slots,
                    "swa_map": a1.swa_map, "k_cache": a1.k_cache1, "v_cache": a1.v_cache1,
                    "q_out": a1.q, "k_out": a1.k_out, "v_out": a1.v_out, "g_out": a1.g,
                    "use_rope": a1.use_rope1, "use_swa": a1.use_swa1, "slot64": a1.slot64,
                    "swa64": a1.swa64,
                }  # fmt: skip
                c1 = k1_context(
                    k1_key,
                    lds.k1.peek(),
                    k1_args,
                    a1.scratch1,
                    tag1,
                    k1_layout,
                    merged=True,
                    layer=a1.layer + 1,
                )
                c1["late"] = k1_late(S, W)
                if const_expr(defer):
                    # the unpooled rows and the scalars are this layer's (K3's tag)
                    c1.update(
                        d_poll=Mailbox(tag).poll,
                        d_unp=preg(a1.sym, sy["unp"][0], "unp"),
                        d_nscal=sreg(a1.scratch3, k3_layout["k3_nscal"][0], "k3_nscal"),
                    )
                ffn.lds_barrier()
                if const_expr(pf):
                    prefetch_code(
                        a1.scratch1
                        + fx.Int64(pf_entry(S, 0))
                        + fx.Int64(a1.layer) * 16,
                        pfl.peek().buf.ptr,
                        bid,
                    )
                pre_attn.run_k1(c1, bid, x_flag=c1["xflag"])
            else:
                ffn.run_k3(
                    c3,
                    route_flag=rflag3,
                    xin_flag=xinflag3,
                    res_flag=(resflag3, S * post_attn.a_parts(S)),
                    ids_mb=idx3,
                    sc_mb=c3.get("own_scx"),
                )

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in layer_body.__annotations__.items()
            if n != "return"
        ]
    )
    layer_ = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(layer_body)

    @flyc.jit
    def launch(
        q: Int64, o: Int64, k_cache: Int64, v_cache: Int64, page_table: Int64, table_stride: Int32,
        table_bytes: Int32, seq_lens: Int64, lens64: Int32, extra: Int32, window: Int32, part_in: Int32,
        scale_bits: Int32, scratch_a: Int64,
        g: Int64, res: Int64, w_o: Int64, alpha: Int64, beta: Int64, pre_w: Int64, w_router: Int64,
        arg_pad: Int64, bias: Int64, w_pool: Int64, xn_w: Int64, ids: Int64, scores: Int64, xin: Int64,
        scratch2: Int64,
        local_start: Int32, w13: Int64, s13: Int64, w2: Int64, s2: Int64, pen_w: Int64, pfw: Int64,
        alpha2: Int64, beta2: Int64, npw: Int64, w_unpool: Int64, attn_out: Int64, scratch3: Int64,
        w1: Int64, cos_sin: Int64, positions: Int64, slots: Int64, swa_map: Int64, k_cache1: Int64,
        v_cache1: Int64, k_out: Int64, v_out: Int64, scratch1: Int64, use_rope1: Int32, use_swa1: Int32,
        slot64: Int32, swa64: Int32,
        sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32, last_in: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        layer_(
            epoch, q, k_cache, v_cache, page_table,
            seq_lens, scratch_a, o, g,
            layer, table_stride, table_bytes, lens64, extra,
            window, part_in, scale_bits, last_in, rank,
            sym, peers,
            res, w_o, alpha, beta, pre_w, w_router,
            arg_pad, bias, w_pool, xn_w, ids, scores,
            xin, scratch2,
            w13, s13, w2, s2, pen_w, pfw,
            alpha2, beta2, npw, w_unpool, attn_out, scratch3,
            w1, cos_sin, positions, slots, swa_map, k_cache1,
            v_cache1, k_out, v_out, scratch1,
            local_start, use_rope1, use_swa1, slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    preload = int(os.environ.get("SGLANG_AMD_MONO_KERNARG_PRELOAD", "8"))
    if preload > 0:
        launch = flyc.compile[
            {"llvm_options": {"amdgpu-kernarg-preload-count": preload}}
        ](launch)
    return launch


# ---------------------------------------------------------------- persistent multi-layer loop
DESC_STRIDE = 256  # bytes per layer descriptor (aligned to 256 B; 64 layers = 16 KB)
DESC_FIELDS = (
    # 25 Int64 pointers (bytes 0..199)
    ("k_cache", 8),
    ("v_cache", 8),
    ("page_table", 8),  # 0 => pick is_swa ? swa_pt : full_pt from launch args
    ("w_o", 8),
    ("alpha", 8),
    ("beta", 8),
    ("pre_w", 8),
    ("w_router", 8),
    ("bias", 8),
    ("w_pool", 8),
    ("xn_w", 8),
    ("w13", 8),
    ("s13", 8),
    ("w2", 8),
    ("s2", 8),
    ("pen_w", 8),
    ("pfw", 8),
    ("alpha2", 8),
    ("beta2", 8),
    ("npw", 8),
    ("w_unpool", 8),
    ("w1", 8),
    ("cos_sin1", 8),
    ("k_cache1", 8),
    ("v_cache1", 8),
    # 6 Int32 scalars (bytes 200..223; padded to 256 B)
    ("window", 4),
    ("is_swa", 4),
    ("scale_bits", 4),
    ("last_in", 4),
    ("use_rope1", 4),
    ("use_swa1", 4),
)
K1_DONE_COUNT = HEAD_TASKS + GATE_TASKS  # 20 head + 16 gate = 36 flags


def _desc_offsets():
    offs, off = {}, 0
    for name, nb in DESC_FIELDS:
        off = -(-off // nb) * nb
        offs[name] = (off, nb)
        off += nb
    assert off <= DESC_STRIDE, off
    return offs


DESC_OFFSETS = _desc_offsets()


def pack_layer_desc(entries: list, device):
    """Pack a list of per-layer descriptor dicts (None entries left zeroed) into a
    contiguous GPU byte buffer of shape ``(len(entries), DESC_STRIDE)``."""
    import struct

    import torch

    buf = bytearray(len(entries) * DESC_STRIDE)
    for i, e in enumerate(entries):
        if e is None:
            continue
        base = i * DESC_STRIDE
        for name, (off, nb) in DESC_OFFSETS.items():
            val = e.get(name, 0)
            struct.pack_into("<Q" if nb == 8 else "<i", buf, base + off, int(val))
    t = torch.frombuffer(buf, dtype=torch.uint8).clone()
    return t.view(len(entries), DESC_STRIDE).to(device)


class LayerLoopBuild(msgspec.Struct, frozen=True):
    """A persistent multi-layer build: executes a contiguous run of MXFP4 layers
    ``[start_layer .. end_layer)`` (each running Attention -> K2 -> K3 -> next K1)
    in ONE kernel launch, reloading per-layer pointers from a prebuilt GPU descriptor
    table stage-locally."""

    tokens: int
    q_len: int = 1
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    fp8_dense: bool = False
    tpx: bool = False
    defer_k1: bool = False
    xq_pre: bool = True
    ug_dyn: bool = False
    pshard: bool = False
    kshard: bool = False
    kv_rows: int = 0
    swa_rows: int = 0
    kv5d: bool = False
    plan_in: bool = False


def build_layer_loop(key: LayerLoopBuild):
    """``@flyc.jit`` persistent multi-layer launcher executing ``[start_layer .. end_layer)``
    MXFP4 layers in one launch without inter-layer HIP launch gaps."""
    from types import SimpleNamespace

    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import T

    from sgl_amd_mono.common.ops import uniform
    from sgl_amd_mono.common.plan import WAVES
    from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, k2_context
    from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, k3_context
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn, post_attn
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
        k2_scratch_layout,
        sym_bytes,
    )

    S, QL, W = key.tokens, key.q_len, key.npes
    assert (
        1 <= S <= MAX_TOKENS
        and S % QL == 0
        and QL in (1, 8)
        and 1 <= W <= guard.FLAG_WORDS
    )
    name = kernel_symbol(
        "muse_spark_layers_loop",
        s=S,
        q=QL,
        w=W,
        f=key.fault_site,
        t=int(key.trace),
        p8=int(key.fp8_dense),
        x=int(key.tpx),
        d=int(key.defer_k1),
        xq=int(key.xq_pre and S <= 16),
        u=int(key.ug_dyn and key.xq_pre and S == 16),
        ps=int(key.pshard),
        ks=int(key.kshard),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
        **({"pl": 1} if key.plan_in else {}),
    )
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after, tr = key.fault_site, key.fault_after, key.trace
    defer = key.defer_k1
    k1_key = K1Build(
        S,
        fault_site,
        fault_after,
        tr,
        defer,
        key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
    )
    ka_key = KAttnBuild(
        S,
        QL,
        fault_site=fault_site,
        fault_after=fault_after,
        trace=tr,
        kind="",
        kv_rows=key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
        plan_in=key.plan_in,
    )
    xq = key.xq_pre and S <= 16
    assert not key.pshard or (W == 8 and not key.fp8_dense), (
        "the sharded pooler: TP 8, bf16"
    )
    k2_key = K2Build(
        S,
        W,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        defer,
        xq,
        key.pshard,
        key.kshard,
    )
    ugd = key.ug_dyn and xq and S >= 16
    k3_key = K3Build(
        S,
        W,
        False,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        key.tpx,
        defer,
        xq,
        ugd,
        False,
    )
    k1_layout, ka_layout = k1_scratch_layout(), kattn_scratch_layout(S, QL)
    k2_layout, k3_layout = k2_scratch_layout(), ffn.k3_scratch_layout()
    sy = ffn.k3_sym_layout(W)
    flags_offset = sym_bytes(W)
    ALoop, ATree = attention.kattn_lds(
        min(ka_key.nt, (attn_rows(QL) + 15) // 16), key.kv5d
    )
    K2Lds, K3Lds, K1Lds = (
        post_attn.k2_lds(S),
        ffn.k3_lds(S, bf16_exp=False),
        pre_attn.k1_lds(S),
    )

    @fx.union
    class Lds:
        aloop: ALoop  # type: ignore[valid-type]
        atree: ATree  # type: ignore[valid-type]
        k2: K2Lds  # type: ignore[valid-type]
        k3: K3Lds  # type: ignore[valid-type]
        k1: K1Lds  # type: ignore[valid-type]

    def _tie_s64(v64, li):
        return fx.Int64(
            llvm.inline_asm(
                T.i64,
                [fx.Int64(v64).ir_value(), fx.Int32(li).ir_value()],
                "s_mov_b64 $0, $1",
                "=s,s,s",
                has_side_effects=True,
            )
        )

    def _tie_s32(v32, li):
        return fx.Int32(
            llvm.inline_asm(
                T.i32,
                [fx.Int32(v32).ir_value(), fx.Int32(li).ir_value()],
                "s_mov_b32 $0, $1",
                "=s,s,s",
                has_side_effects=True,
            )
        )

    def _tie_v32(v32, li):
        return fx.Int32(
            llvm.inline_asm(
                T.i32,
                [fx.Int32(v32).ir_value(), fx.Int32(li).ir_value()],
                "v_mov_b32 $0, $1",
                "=v,v,s",
                has_side_effects=True,
            )
        )

    def ka_at(li, *names):
        ptr4 = ir.Type.parse("!llvm.ptr<4>")
        seg = llvm.call_intrinsic(ptr4, "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        base = _tie_s64(fx.Int64(llvm.ptrtoint(T.i64, seg)), li)
        got = {}
        for nm in names:
            off, nb = ka.offs[nm]
            p = llvm.inttoptr(ptr4, (base + fx.Int64(off)).ir_value())
            v = llvm.load(T.i64 if nb == 8 else T.i32, p, alignment=nb, invariant=True)
            got[nm] = fx.Int64(v) if nb == 8 else fx.Int32(v)
        return SimpleNamespace(**got)

    def da(dt, li, *names):
        ptr4 = ir.Type.parse("!llvm.ptr<4>")
        base = _tie_s64(dt + fx.Int64(uniform(li)) * fx.Int64(DESC_STRIDE), li)
        got = {}
        for nm in names:
            off, nb = DESC_OFFSETS[nm]
            p = llvm.inttoptr(ptr4, (base + fx.Int64(off)).ir_value())
            v = llvm.load(T.i64 if nb == 8 else T.i32, p, alignment=nb, invariant=True)
            got[nm] = fx.Int64(v) if nb == 8 else fx.Int32(v)
        return SimpleNamespace(**got)

    def _rebind_tb(c, li, uwave: bool = False):
        """Tie tid / bid / lane / wave to ``li`` for this stage so LLVM LICM cannot hoist
        stage-local VGPR/SGPR offsets out of the outer layer loop, while masking ``tid``
        and optionally deriving wave-uniform ``wave = uniform(t >> 5) & (WAVES - 1)``
        in SGPR (bounded to ``[0, WAVES)`` so LLVM keeps zero signed-div fixups and zero
        loop-carried SGPRs, restoring scalar ``v_s_exp_f32`` and lower VGPRs at S <= 4)."""
        t = _tie_v32(fx.thread_idx.x, li) & fx.Int32(THREADS - 1)
        b = _tie_s32(fx.block_idx.x, li)
        c["tid"] = t
        c["bid"] = b
        c["lane"] = t & fx.Int32(WAVE - 1)
        c["wave"] = (
            (uniform(t >> fx.Int32(5)) & fx.Int32(WAVES - 1))
            if uwave
            else (t >> fx.Int32(5))
        )
        return b

    # At S <= 4, SGPR headroom allows keeping wave uniform in SGPR (all 4 stages at S == 1;
    # Attention/K2/K1 at 1 < S <= 4), dropping VGPRs/VALU shifts and restoring v_s_exp_f32
    # with s_sp <= 1; at S >= 8 SGPRs are at the 107 ceiling so wave stays in VGPR (s_sp=2).
    uwave_stage = S <= 4
    uwave_k3 = S == 1

    def loop_body(
        # preloaded hot args (first 8 args = 16 dwords)
        epoch: Int64, desc_table: Int64, q: Int64, o: Int64, g: Int64,
        seq_lens: Int64, scratch_a: Int64, scratch1: Int64,
        # shared step buffers (reloaded stage-locally via KernArgs)
        full_pt: Int64, swa_pt: Int64,
        sym: Int64, peers: Int64,
        res: Int64, ids: Int64, scores: Int64, xin: Int64, scratch2: Int64,
        attn_out: Int64, scratch3: Int64,
        positions: Int64, slots: Int64, swa_map: Int64, k_out: Int64, v_out: Int64,
        # trailing Int32 scalars
        start_layer: Int32, end_layer: Int32, rank: Int32, local_start: Int32,
        full_table_stride: Int32, full_table_bytes: Int32,
        swa_table_stride: Int32, swa_table_bytes: Int32,
        lens64: Int32, extra: Int32, part_in: Int32,
        slot64: Int32, swa64: Int32,
    ):  # fmt: skip
        lds = fx.SharedAllocator().allocate(Lds)
        s_lo = ka("start_layer").start_layer
        s_hi = ka("end_layer").end_layer

        def stage_guard(a_g):
            return guard.scope(
                guard.Guard(
                    a_g.epoch,
                    own=a_g.sym,
                    peers=a_g.peers,
                    rank=a_g.rank,
                    npes=W,
                    flags_offset=flags_offset,
                    fault_site=fault_site or None,
                    fault_after=fault_after,
                )
            )

        for li in range(s_lo, s_hi):
            li_u = uniform(li)
            # Wait for previous iteration's K1 (head + gate CTAs); q/g/res use CM_DEV and each
            # layer has its own distinct KV cache (never previously read in this launch).
            if li_u > ka_at(li_u, "start_layer").start_layer:
                a_sy = ka_at(li_u, "scratch1", "epoch", "sym", "peers", "rank")
                with stage_guard(a_sy):
                    k1_done_reg = sreg(
                        a_sy.scratch1, k1_layout["k1_done"][0], "k1_done"
                    )
                    poll_flags(
                        {
                            "tid": _tie_v32(fx.thread_idx.x, li_u)
                            & fx.Int32(THREADS - 1),
                            "poll": Mailbox(step_tag(a_sy.epoch, li_u)).poll,
                        },
                        [(k1_done_reg, 0, K1_DONE_COUNT, FLAG_STRIDE)],
                        sync=False,
                    )
                    ffn.lds_barrier()
                    acquire_loads()
            if const_expr(ugd):
                if (_tie_s32(fx.block_idx.x, li_u) == 0) & (
                    _tie_v32(fx.thread_idx.x, li_u) == 0
                ):
                    a_ug = ka_at(li_u, "scratch3")
                    global_atomic(
                        a_ug.scratch3 + fx.Int64(k3_layout["k3_ugq"][0]), 0, xchg=True
                    )
            # ---- Stage 1: Attention
            aa = ka_at(
                li_u, "desc_table", "q", "o", "g", "seq_lens", "scratch_a", "scratch2",
                "full_pt", "swa_pt",
                "full_table_stride", "full_table_bytes",
                "swa_table_stride", "swa_table_bytes",
                "lens64", "extra", "part_in",
                "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d1 = da(
                aa.desc_table,
                li_u,
                "k_cache",
                "v_cache",
                "page_table",
                "window",
                "is_swa",
                "scale_bits",
            )
            use_swa_pt = d1.is_swa != 0
            has_pt = d1.page_table != 0
            pt = has_pt.select(d1.page_table, use_swa_pt.select(aa.swa_pt, aa.full_pt))
            t_stride = has_pt.select(
                aa.full_table_stride,
                use_swa_pt.select(aa.swa_table_stride, aa.full_table_stride),
            )
            t_bytes = has_pt.select(
                aa.full_table_bytes,
                use_swa_pt.select(aa.swa_table_bytes, aa.full_table_bytes),
            )
            a_args = {
                "q": aa.q, "o": aa.o, "k_cache": d1.k_cache, "v_cache": d1.v_cache,
                "page_table": pt, "table_stride": t_stride, "table_bytes": t_bytes,
                "seq_lens": aa.seq_lens, "lens64": aa.lens64, "extra": aa.extra,
                "window": d1.window, "part_in": aa.part_in, "scale_bits": d1.scale_bits,
                "g": aa.g,
            }  # fmt: skip
            oflag_a = sreg(aa.scratch2, k2_layout["k2_oflag"][0], "k2_oflag")
            with stage_guard(aa):
                ca = kattn_context(
                    ka_key,
                    lds,
                    a_args,
                    aa.scratch_a,
                    step_tag(aa.epoch, li_u),
                    ka_layout,
                    layer=li_u,
                )
                _rebind_tb(ca, li_u, uwave=uwave_stage)
                attention.run_kattn(ca, o_flag=oflag_a)
            # ---- Stage 2: K2 (reloaded before barrier so scalar loads hide under it)
            a2 = ka_at(
                li_u, "desc_table", "o", "g", "res", "ids", "local_start", "scores", "xin",
                "scratch2", "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d2 = da(
                a2.desc_table, li_u, "w_o", "alpha", "beta", "pre_w", "w_router", "bias",
                "w_pool", "xn_w", "npw", "alpha2",
            )  # fmt: skip
            k2_args = {
                "o": a2.o, "g": a2.g, "res": a2.res, "w_o": d2.w_o, "alpha": d2.alpha,
                "beta": d2.beta, "pre_w": d2.pre_w, "w_router": d2.w_router, "bias": d2.bias,
                "w_pool": d2.w_pool, "xn_w": d2.xn_w, "ids": a2.ids, "local_start": a2.local_start,
                "scores": a2.scores, "xin": a2.xin, "npw": d2.npw, "alpha2": d2.alpha2,
            }  # fmt: skip
            with stage_guard(a2):
                c2 = k2_context(
                    k2_key,
                    lds.k2.peek(),
                    k2_args,
                    a2.scratch2,
                    a2.sym,
                    a2.peers,
                    a2.rank,
                    step_tag(a2.epoch, li_u),
                    k2_layout,
                    layer=li_u,
                )
                _rebind_tb(c2, li_u, uwave=uwave_stage)
                ffn.lds_barrier()
                post_attn.run_k2(
                    c2,
                    route_flag=c2["rflag"],
                    xin_flag=c2["xinflag"],
                    o_flag=c2["oflag"],
                    QL=QL,
                )
            # ---- Stage 3: K3
            a3 = ka_at(
                li_u, "desc_table", "xin", "ids", "scores", "local_start", "res", "attn_out",
                "scratch2", "scratch3", "scratch1", "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d3 = da(
                a3.desc_table, li_u, "w13", "s13", "w2", "s2", "pen_w", "pfw",
                "alpha2", "beta2", "npw", "w_unpool", "last_in",
            )  # fmt: skip
            k3_args = {
                "xin": a3.xin, "ids": a3.ids, "scores": a3.scores, "local_start": a3.local_start,
                "w13": d3.w13, "s13": d3.s13, "w2": d3.w2, "s2": d3.s2, "pen_w": d3.pen_w,
                "res": a3.res, "pfw": d3.pfw, "alpha": d3.alpha2, "beta": d3.beta2, "npw": d3.npw,
                "w_unpool": d3.w_unpool, "attn_out": a3.attn_out, "last": d3.last_in,
                "xinq": a3.scratch2 + fx.Int64(k2_layout["k2_xinq"][0]),
            }  # fmt: skip
            with stage_guard(a3):
                tag3 = step_tag(a3.epoch, li_u)
                c3 = k3_context(
                    k3_key,
                    lds.k3.peek(),
                    k3_args,
                    a3.scratch3,
                    a3.sym,
                    a3.peers,
                    a3.rank,
                    tag3,
                    k3_layout,
                    sy,
                    layer=li_u,
                )
                _rebind_tb(c3, li_u, uwave=uwave_k3)
                rflag3 = sreg(a3.scratch2, k2_layout["k2_rflag"][0], "k2_rflag")
                xinflag3 = sreg(a3.scratch2, k2_layout["k2_xinflag"][0], "k2_xinflag")
                resflag3 = sreg(a3.scratch2, k2_layout["k2_resflag"][0], "k2_resflag")
                idx3 = sreg(a3.scratch2, k2_layout["k2_idx"][0], "k2_idx")
                xflag3 = sreg(a3.scratch1, k1_layout["k1_xflag"][0], "k1_xflag")
                xput3 = Mailbox(tag3 + 1).put
                ffn.lds_barrier()
                ffn.run_k3(
                    c3,
                    route_flag=rflag3,
                    xin_flag=xinflag3,
                    x_flag=xflag3,
                    x_put=xput3,
                    res_flag=(resflag3, S * post_attn.a_parts(S)),
                    ids_mb=idx3,
                    sc_mb=c3.get("own_scx"),
                )
            # ---- Stage 4: Next layer's K1 (signals k1_done under tag1 for iteration li + 1)
            a1 = ka_at(
                li_u, "desc_table", "positions", "slots", "swa_map", "q", "k_out", "v_out", "g",
                "slot64", "swa64", "scratch1", "epoch", "sym", "peers", "rank",
                *(("scratch2", "scratch3") if defer else ("attn_out",)),
            )  # fmt: skip
            d4 = da(
                a1.desc_table, li_u, "w1", "cos_sin1", "k_cache1", "v_cache1", "use_rope1", "use_swa1",
                *(("pfw", "beta2", "npw") if defer else ()),
            )  # fmt: skip
            k1_args = {
                "x": (a1.scratch2 + fx.Int64(k2_layout["k2_c1"][0])) if defer else a1.attn_out,
                "w": d4.w1,
                **({"pfw": d4.pfw, "beta2": d4.beta2, "npw": d4.npw} if defer else {}),
                "cos_sin": d4.cos_sin1, "positions": a1.positions, "slots": a1.slots,
                "swa_map": a1.swa_map, "k_cache": d4.k_cache1, "v_cache": d4.v_cache1,
                "q_out": a1.q, "k_out": a1.k_out, "v_out": a1.v_out, "g_out": a1.g,
                "use_rope": d4.use_rope1, "use_swa": d4.use_swa1, "slot64": a1.slot64,
                "swa64": a1.swa64,
            }  # fmt: skip
            with stage_guard(a1):
                tag1 = step_tag(a1.epoch, li_u + 1)
                c1 = k1_context(
                    k1_key,
                    lds.k1.peek(),
                    k1_args,
                    a1.scratch1,
                    tag1,
                    k1_layout,
                    merged=True,
                    layer=li_u + 1,
                )
                bid1 = _rebind_tb(c1, li_u, uwave=uwave_stage)
                c1["late"] = k1_late(S, W)
                if const_expr(defer):
                    c1.update(
                        d_poll=Mailbox(tag1 - 1).poll,
                        d_unp=preg(a1.sym, sy["unp"][0], "unp"),
                        d_nscal=sreg(a1.scratch3, k3_layout["k3_nscal"][0], "k3_nscal"),
                    )
                done1 = sreg(a1.scratch1, k1_layout["k1_done"][0], "k1_done")
                ffn.lds_barrier()
                pre_attn.run_k1(c1, bid1, x_flag=c1["xflag"], done_flag=done1)

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in loop_body.__annotations__.items()
            if n != "return"
        ]
    )
    loop_ = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(loop_body)

    @flyc.jit
    def launch(
        epoch: Int64, desc_table: Int64, q: Int64, o: Int64, g: Int64,
        seq_lens: Int64, scratch_a: Int64, scratch1: Int64,
        full_pt: Int64, swa_pt: Int64,
        sym: Int64, peers: Int64,
        res: Int64, ids: Int64, scores: Int64, xin: Int64, scratch2: Int64,
        attn_out: Int64, scratch3: Int64,
        positions: Int64, slots: Int64, swa_map: Int64, k_out: Int64, v_out: Int64,
        start_layer: Int32, end_layer: Int32, rank: Int32, local_start: Int32,
        full_table_stride: Int32, full_table_bytes: Int32,
        swa_table_stride: Int32, swa_table_bytes: Int32,
        lens64: Int32, extra: Int32, part_in: Int32,
        slot64: Int32, swa64: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        loop_(
            epoch, desc_table, q, o, g,
            seq_lens, scratch_a, scratch1,
            full_pt, swa_pt,
            sym, peers,
            res, ids, scores, xin, scratch2,
            attn_out, scratch3,
            positions, slots, swa_map, k_out, v_out,
            start_layer, end_layer, rank, local_start,
            full_table_stride, full_table_bytes,
            swa_table_stride, swa_table_bytes,
            lens64, extra, part_in,
            slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    preload = int(os.environ.get("SGLANG_AMD_MONO_KERNARG_PRELOAD", "8"))
    if preload > 0:
        launch = flyc.compile[
            {"llvm_options": {"amdgpu-kernarg-preload-count": preload}}
        ](launch)
    return launch
