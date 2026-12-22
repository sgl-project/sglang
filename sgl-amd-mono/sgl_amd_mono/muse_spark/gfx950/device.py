# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's device helpers that ``sgl_amd_mono.common`` does not hold: the
step's mailbox tag and the fences of a plain-words hand-off (on the llvm dialect
directly, which every FlyDSL this family runs on provides)."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import clock, rsrc, uniform
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.muse_spark.gfx950.config import LAYER_SLOTS

# Dynamic launch-wide pair queue for K3's dn stage (pairs of 2 same-tile items)
# so CTAs that finish ug_dyn early immediately drain dn work instead of waiting
# on static per-CTA quotas.
DN_DYN = os.environ.get("SGLANG_AMD_MONO_MUSE_DN_DYN", "1") == "1"
# Store normalized O/l in BF16 inside attention r_part (2176 B vs 4224 B/block),
# halving r_part global write and merge_job single-CU read traffic.
ATTN_PART_BF16 = os.environ.get("SGLANG_AMD_MONO_MUSE_PART_BF16", "1") == "1"
# Split full-attention S=8 QL=8 merge_job across 2 or 4 CTAs per row-tile (4 => 32 merge
# CTAs on bids 224..255, 4 rows/CTA, single-shot grouped(16), helpers on bids 0..63).
ATTN_MERGE_SPLIT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_MERGE_SPLIT", "4"))
# Row tiles per full-attention CTA at QL=8 (4 covers all 64 rows in 1 CTA with
# up to 128 partitions, halving KV/page-table traffic and chunk iterations >=32k).
ATTN_FULL_NT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_ATTN_FULL_NT", "4"))
# Number of Q row-tiles kept in VGPRs across the NT=4 chunk loop (2 keeps VGPR<=250, 0 spill).
ATTN_QA_KEEP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_ATTN_QA_KEEP", "2"))
# Split K3 stage_bnd across 64 CTAs (t=bid//8, q=bid%8, 1024-col slices aligned with
# unpool owner rank & K1 kpart//2) at W=8, S<=8, non-deferred, bf16 unpooler.
BND_64 = os.environ.get("SGLANG_AMD_MONO_MUSE_BND64", "1") == "1"


def wave_id(tid):
    """Wave-uniform SGPR wave index ``0 .. WAVES - 1`` (wave64)."""
    return uniform((tid & fx.Int32(THREADS - 1)) >> fx.Int32(6)) & fx.Int32(WAVES - 1)


def step_tag(epoch_ptr, layer):
    """The layer's mailbox tag this step, ``step * LAYER_SLOTS + layer + 1``: the
    step is word 0 of the epoch buffer, which the host moves on after a step's last
    launch. Graph-safe, and no mailbox is cleared between steps."""
    step = uniform(bo.buffer_load(rsrc(epoch_ptr), 0, vec_width=1, dtype=T.i32))
    return step * LAYER_SLOTS + layer + 1


def release_stores():
    """Order this wave's earlier device-scope stores before a flag that other CTAs
    poll: wait for them (a workgroup release fence alone does not wait for global
    stores), then the fence."""
    rocdl.s_waitcnt(vmcnt=0)
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope="workgroup")


def acquire_loads():
    """Order this thread's later loads after a flag it polled."""
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="workgroup")


def lds_barrier():
    """Barrier for an LDS hand-off only: unlike gpu.barrier, does not drain
    in-flight VMEM loads/stores (vmcnt), and lets LLVM emit lgkmcnt(0) only
    when LDS writes are pending (preserving SMEM s_load overlap)."""
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope="workgroup")
    rocdl.s_barrier()
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="workgroup")


def wait_vmcnt(n: int):
    """Inline-asm ``s_waitcnt vmcnt(n)`` with memory clobber so AMDGPU's
    SIInsertWaitcnts pass cannot elide a second split wait after inline-asm
    LDS DMAs and cannot hoist subsequent LDS reads above it."""
    llvm.inline_asm(
        None,
        [],
        f"s_waitcnt vmcnt({n})",
        "~{memory}",
        has_side_effects=True,
    )


def udiv(a, b):
    """a // b of nonnegative int32 values as an unsigned division (no floor fixups:
    the same quotient in about half the scalar instructions)."""
    return fx.Int32(fx.Uint32(a) // (b if isinstance(b, int) else fx.Uint32(b)))


def umod(a, b):
    """a % b of nonnegative int32 values (unsigned)."""
    return fx.Int32(fx.Uint32(a) % (b if isinstance(b, int) else fx.Uint32(b)))


# ---------------------------------------------------------------- stage trace
TRACE_SLOTS = 16  # stamps a CTA: int64 clock ticks (100 MHz) at trace[((layer % TRACE_LAYERS) BLOCKS + bid) TRACE_SLOTS + idx]
TRACE_LAYERS = 64  # a layer's own stamp slots (``c["layer"]``): a server snapshot keeps every layer's last launch
TRACE_BLOCKS = 256  # CTAs a launch (``common.plan.BLOCKS``)


@flyc.jit
def stamp(c, idx: int, who: int = 0):
    """Trace stamp ``idx`` of this CTA, compiled in by a build with ``trace``: the
    100 MHz realtime clock, an int64 in the launch's ``*_trace`` scratch region
    (``c["trace"]``, a pair a stamp), written by thread ``who``."""
    if const_expr(not c.get("trace_on", False)):
        return
    layer = c.get("layer")
    if const_expr(layer is None):
        base = c["bid"] * TRACE_SLOTS
    else:
        base = (layer % TRACE_LAYERS) * (TRACE_BLOCKS * TRACE_SLOTS) + c[
            "bid"
        ] * TRACE_SLOTS
    if c["tid"] == who:
        now = clock()
        addr = c["trace"].value + fx.Int64((base + idx) * 8)
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
        llvm.StoreOp(as_ir_value(now), ptr, alignment=8)


FLAG_STRIDE = 8  # pairs between a broadcast flag and the next: a 64 B line each (every CTA polls them)


@flyc.jit
def poll_flags(c, regions, first=0, sync=True):
    """Wait for the flags ``regions`` = [(region, n) | (region, base, n) | (region,
    base, n, stride), ...] (flags base, base + stride, .. of each, n of them), one
    flag a thread, then a barrier and an acquire: one round trip whatever the count
    (a thread polling every flag takes a round trip per ``POLL_MAX`` specs). Every
    thread of the CTA must call it (the barrier)."""
    tid = c["tid"]
    off = first  # the first polling thread (``first`` > 0: off wave 0, which works meanwhile)
    for spec in regions:
        region, base, n, stride = (
            spec
            if len(spec) == 4
            else ((*spec, 1) if len(spec) == 3 else (spec[0], 0, spec[1], 1))
        )
        if (tid >= off) & (tid < off + n):
            c["poll"]([(region, base + (tid - off) * stride, 1)])
        off += n
    if isinstance(off, int):
        assert off <= THREADS, off
    if const_expr(sync):
        # (``sync`` False: the caller's next barrier and ``acquire_loads`` close the wait)
        lds_barrier()
        acquire_loads()


def rsrc_sgpr(rsrc_v):
    """Hoist a buffer resource ``rsrc_v`` into a wave-uniform SGPR quad (``v4i32``)
    once outside a loop so ``lds_dma_16_s`` skips 4 ``v_readfirstlane_b32`` per DMA."""
    r = as_ir_value(rsrc_v)
    if "ptr<8>" in str(r.type):
        r = bo._ptr8_to_v4i32(r)
    rv = fx.Vector(r, (4,), fx.Int32)
    return fx.Vector.from_elements(
        [uniform(fx.Int32(rv[i])) for i in range(4)], fx.Int32
    )


def lds_dma_16_s(rs, lds_ptr, voffset, policy: str = ""):
    """``lds_dma_16`` taking a pre-hoisted SGPR quad ``rs = rsrc_sgpr(rsrc_v)``."""
    base = uniform(fx.Int32(llvm.ptrtoint(T.i32, lds_ptr.llvm_ptr)))
    llvm.inline_asm(
        None,
        [
            as_ir_value(rs),
            as_ir_value(base),
            as_ir_value(fx.Int32(voffset)),
            as_ir_value(uniform(fx.Int32(0))),
        ],
        "s_mov_b32 m0, $1\n\ts_nop 0\n\tbuffer_load_dwordx4 $2, $0, $3 offen "  # codespell:ignore offen
        + (policy + " " if policy else "")
        + "lds",
        "s,s,v,s,~{m0},~{memory}",
        has_side_effects=True,
    )


def pack_bf16x8(ps):
    """Pack 8 f32 scalars ``ps[0..7]`` into a ``v8bf16`` via 4x gfx950 ``v_cvt_pk_bf16_f32``."""
    w4 = [
        fx.Int32(
            llvm.inline_asm(
                T.i32,
                [
                    as_ir_value(fx.Float32(ps[2 * i])),
                    as_ir_value(fx.Float32(ps[2 * i + 1])),
                ],
                "v_cvt_pk_bf16_f32 $0, $1, $2",
                "=v,v,v",
                has_side_effects=False,
            )
        )
        for i in range(4)
    ]
    return fx.Vector.from_elements(w4, fx.Int32).bitcast(fx.BFloat16)


def lds_dma_16(rsrc_v, lds_ptr, voffset, policy: str = ""):
    """``buffer_load_dwordx4 ... lds``: 16 B a lane from the buffer resource
    ``rsrc_v`` at byte ``voffset`` into LDS at ``lds_ptr`` (wave-uniform) + 16 lane,
    by inline asm so the compiler's wait counting does not see it (it waits for a
    visible LDS DMA before every LDS read, which serializes a ring): the caller
    counts them (``s_waitcnt vmcnt``, loads retire in order). ``policy``: cache
    modifiers, e.g. ``"sc1"`` for data another CTA stored in this launch."""
    lds_dma_16_s(rsrc_sgpr(rsrc_v), lds_ptr, voffset, policy)


def lds_dma_4(rsrc_v, lds_ptr, voffset):
    """``buffer_load_dword ... lds``: 4 B a lane from byte ``voffset`` of ``rsrc_v`` into
    LDS at ``lds_ptr`` (wave-uniform) + 4 lane, unseen by the compiler's wait counting
    (``lds_dma_16``'s rules: the caller waits ``vmcnt`` before anything reads it)."""
    r = as_ir_value(rsrc_v)
    if "ptr<8>" in str(r.type):
        r = bo._ptr8_to_v4i32(r)
    rv = fx.Vector(r, (4,), fx.Int32)
    rs = fx.Vector.from_elements([uniform(fx.Int32(rv[i])) for i in range(4)], fx.Int32)
    base = uniform(fx.Int32(llvm.ptrtoint(T.i32, lds_ptr.llvm_ptr)))
    llvm.inline_asm(
        None,
        [
            as_ir_value(rs),
            as_ir_value(base),
            as_ir_value(fx.Int32(voffset)),
            as_ir_value(uniform(fx.Int32(0))),
        ],
        "s_mov_b32 m0, $1\n\ts_nop 0\n\tbuffer_load_dword $2, $0, $3 offen lds",  # codespell:ignore offen
        "s,s,v,s,~{m0},~{memory}",
        has_side_effects=True,
    )


def global_atomic(addr, val, xchg=False):
    """Device-scope atomic add (or exchange) of ``val`` on the int32 at global
    address ``addr`` (Int64); the word's previous value."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
    op = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.xchg if xchg else llvm.AtomicBinOp.add, ptr, as_ir_value(fx.Int32(val)),
        llvm.AtomicOrdering.monotonic, syncscope="agent",
    )  # fmt: skip
    return fx.Int32(op.result)


def lds_atomic_add(ptr, val):
    """Atomic add of ``val`` to the LDS word at ``ptr`` (workgroup scope); the word's
    previous value."""
    op = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        ptr.llvm_ptr,
        as_ir_value(fx.Int32(val)),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
    )
    return fx.Int32(op.result)
