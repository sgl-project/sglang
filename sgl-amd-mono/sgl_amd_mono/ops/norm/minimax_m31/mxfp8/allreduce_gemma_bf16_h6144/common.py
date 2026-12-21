# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Bf16 reduction arithmetic and per-batch epoch handshakes.

ARR(row,rank) means that rank's previous read is done and its new input is
ready. RED(row) means the owner has published the reduced batch. Epochs live
on device and advance in graph replays. Every flag uses a separate 128-byte
line. Payload sums use fp32 with AITER's flush-to-zero, then round to bf16.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .norm_math import H, pk_bf16

WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent loads, write-through stores
ROW_DW = H // 2  # dwords per bf16 row
MAX_ROWS = 2048
MAX_Q = MAX_ROWS // WORLD
LINE = 32  # flag words per row: each row's flags in their own 128-byte line
ARR = 0  # flag word b * LINE + s
RED = MAX_ROWS * LINE  # flag word RED + b * LINE
FLAG_BYTES = 2 * MAX_ROWS * LINE * 4
RED_OFF = FLAG_BYTES
P1_OFF = RED_OFF + MAX_Q * H * 2
P1_ROWB = 6656  # 6144 B int8 codes + 384 B bf16 scales + 128 B pad
ONESHOT_ROWS = 8
ONESHOT_WFLAG_OFF = P1_OFF + MAX_ROWS * P1_ROWB
ONESHOT_WFLAG_BYTES = (ONESHOT_ROWS * WORLD * 128 + 4095) // 4096 * 4096
BUF_BYTES = ONESHOT_WFLAG_OFF + ONESHOT_WFLAG_BYTES


def _gptr(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        fx.Int64(addr),
    )


def _flag_store(addr, v):
    """An atomic exchange at system scope (write-through)."""
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.xchg,
        _gptr(addr).llvm_ptr,
        fx.Int32(v).ir_value(),
        _llvm.AtomicOrdering.monotonic,
        syncscope="",
        alignment=4,
    )


def sel4(p, a0, a1, a2, a3):
    return (p == 0).select(a0, (p == 1).select(a1, (p == 2).select(a2, a3)))


def _flag_read(addr):
    """An atomic add of 0 at system scope (a spin on it is never hoisted)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _gptr(addr).llvm_ptr,
            fx.Int32(0).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


@flyc.jit
def _spin(a, e):
    f = _flag_read(a)
    while (f - e) < 0:  # signed difference: the counts may wrap
        f = _flag_read(a)


@flyc.jit
def arrive(b0, b1, b2, b3, c, me, b, e, puller):
    """A puller's lane 0 stores e into ARR (b, me) on the reducer c."""
    if puller & (fx.thread_idx.x == 0):
        _flag_store(sel4(c, b0, b1, b2, b3) + fx.Int64((ARR + b * LINE + me) * 4), e)


@flyc.jit
def wait_pullers(mine, me, b, e, reducer):
    """The reducer's lanes 0-2 spin until ARR (b, s) of the 3 pullers reach e; then
    the barrier. A poll waits for the wave's outstanding vector loads (vmcnt):
    issue none before it."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        _spin(mine + fx.Int64((ARR + b * LINE + (me + 1 + lane) % WORLD) * 4), e)
    fx.gpu.barrier()


@flyc.jit
def publish(b0, b1, b2, b3, me, b, e, reducer):
    """The reducer's lanes 0-2 store e into RED (b) on the 3 pullers."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE) * 4), e)


@flyc.jit
def wait_reduced(mine, b, e):
    """A puller's lane 0 spins until RED (b) reaches e; then the barrier."""
    if fx.thread_idx.x == 0:
        _spin(mine + fx.Int64((RED + b * LINE) * 4), e)
    fx.gpu.barrier()


def load_ptrs(arg_xs):
    """The 4 ranks' input addresses from the int64[4] at arg_xs (scalar loads)."""
    tr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=32)
    out = []
    for h in range_constexpr(2):
        v = Vec(buffer_ops.buffer_load(tr, h * 4, vec_width=4, is_scalar=True))
        for i in range_constexpr(2):
            lo = fx.Int64(fx.Int32(v[2 * i])) & fx.Int64(0xFFFFFFFF)
            out.append(lo | (fx.Int64(fx.Int32(v[2 * i + 1])) << 32))
    return out


def unrotate(rot, vs):
    """The 3 packs loaded in rotated order (slot t = peer 1 + (t + rot) % 3) back in
    peer order 1, 2, 3."""
    out = []
    for i in range_constexpr(3):
        a, b, c = vs[i], vs[(i + 2) % 3], vs[(i + 1) % 3]
        out.append(
            Vec.from_elements(
                [
                    (rot == 0).select(
                        fx.Int32(a[d]),
                        (rot == 1).select(fx.Int32(b[d]), fx.Int32(c[d])),
                    )
                    for d in range_constexpr(4)
                ],
                fx.Int32,
            )
        )
    return out


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _ftz(u):
    """fp32 bits with a denormal flushed to a zero of its sign."""
    return ((u & 0x7F800000) == 0).select(u & fx.Int32(-0x80000000), u)


def _add_ftz(a, b):
    return _ftz((_as_f32(a) + _as_f32(_ftz(b))).bitcast(fx.Int32))


def sum4(packs):
    """bf16(((p0 + p1) + p2) + p3) per element of four 16 B packs in fp32, with
    AITER's denormal flush (-fgpu-flush-denormals-to-zero: operands and sums)."""
    out = []
    for i in range_constexpr(4):
        ws = [fx.Int32(p[i]) for p in packs]
        lo = _ftz(ws[0] << 16)
        hi = _ftz(ws[0] & fx.Int32(-65536))
        for r in range_constexpr(1, WORLD):
            lo = _add_ftz(lo, ws[r] << 16)
            hi = _add_ftz(hi, ws[r] & fx.Int32(-65536))
        out.append(pk_bf16(_as_f32(lo), _as_f32(hi)))
    return Vec.from_elements(out, fx.Int32)
