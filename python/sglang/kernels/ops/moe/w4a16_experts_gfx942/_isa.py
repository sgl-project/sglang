"""The grid, the slot table and the small helpers the routed-expert kernels share.

The slot table (int32) is written by ``prep`` and read by the gate/up and down kernels.
A slot is an expert and up to SLOT_COLS of the step's (token, expert) pairs routed to
it; a pair is ``top_k * token + j``. Word 0 holds the slots times ``slot_tasks`` and word 1
the slots; slot ``u`` starts at ``TAB0 + TAB_SLOT * u`` with its expert and its pair
count, and its pairs follow from ``+ TAB_PAIR``.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from . import HIDDEN

# A launch is BLOCKS workgroups of THREADS, no more than an MI300X's 304 compute units,
# so that all of them run at once and none waits for another.
BLOCKS = 256
THREADS = 512
WAVES = THREADS // 64

TAB0 = 8
TAB_SLOT = 24
TAB_PAIR = 8
SLOT_COLS = 16


# The tasks both products cut a slot into, so one count serves both: 8 gate and 8 up
# rows of w13 a task, and HIDDEN / slot_tasks rows of w2.
def slot_tasks(inter: int) -> int:
    tasks = 2 * inter // 16
    assert HIDDEN % (16 * tasks) == 0
    return tasks


CM_NT = 2  # nontemporal: a weight is read once a step

_STREAM = fx.Stream(None)


def tab_words(pairs: int) -> int:
    # At most a slot a pair.
    return TAB0 + TAB_SLOT * pairs


def rsrc(addr):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=None)


def ld_i32(ptr, word, cm=0):
    return fx.Int32(
        bo.buffer_load(rsrc(ptr), word, vec_width=1, dtype=T.i32, cache_modifier=cm)
    )


def ld_vec(ptr, dword, n, cm=0):
    return fx.Vector(
        bo.buffer_load(rsrc(ptr), dword, vec_width=n, dtype=T.i32, cache_modifier=cm)
    )


# n dwords, more than the 4 of one load.
def ld_words(ptr, dword, n):
    parts = [ld_vec(ptr, dword + i, 4) for i in range(0, n, 4)]
    return [parts[i // 4][i % 4] for i in range(n)]


# v must be the same in every lane of the wave; the result is a scalar.
def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


# A scalar load of a word of an int32 table that an earlier launch wrote.
def sload(addr, word):
    at = fx.Int64(addr) + fx.Int64(4) * fx.Int64(word)
    # Through readfirstlane: LLVM takes an address in a divergent branch for divergent,
    # and its vector load would wait behind the wave's weight loads.
    at = (fx.Int64(uniform(fx.Int32(at >> 32))) << 32) | fx.Int64(
        fx.Uint32(uniform(fx.Int32(at)))
    )
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<4>"), at.ir_value())
    return fx.Int32(llvm.load(T.i32, ptr, alignment=4, invariant=True))


def read_lane(value, lane):
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(value), fx.Int32(lane)))


# The f32 v of lane ``lane ^ off``, a DPP quad permute: off is 1 or 2.
def xshfl(v, off):
    ctrl = {1: 0xB1, 2: 0x4E}[off]
    x = v.bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(x, x, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)


# A pair gets a slot when its expert is on this rank, not -1,
# and its f32 routing weight is not zero; the rows of a padded batch carry zero.
def routed(expert, weight_bits):
    return (expert >= 0) & ((weight_bits & 0x7FFFFFFF) != 0)


def bf16_round(v):
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))
