"""The groups the gate/up and the down launch work through, built on the device from
the experts' pair counts. One launch.

``grp`` (int32): word 0 holds the groups; group ``g`` starts at ``TAB0 + GROUP_WORDS g``
with its expert, its first sorted pair and its pairs. An expert's sorted pairs are cut
into groups of ROWS, its last one shorter, and the groups are in expert order, so the
tasks of an expert are neighbours.

The launch is one wave, a lane for two experts (its index and its index + 64).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int32, Int64

from ..w4a16_experts_gfx942._isa import _STREAM, ld_i32, rsrc
from ..w4a16_experts_gfx942.prep import _wave_prefix
from . import GROUP_WORDS, ROWS, TAB0


# The expert's groups from group ``first`` on: ROWS pairs each from sorted pair
# ``start``, the last one what is left of its ``count``. ``cap``: the table's groups.
@flyc.jit
def _write_groups(grp, expert, count, start, first, cap):
    done = fx.Int32(0)
    while done < count:
        pairs = fx.min(count - done, ROWS)
        record = fx.Vector.from_elements(
            [expert, start + done, pairs, fx.Int32(0)], fx.Int32
        )
        # Inside the table also when the counts add up to more than the pairs.
        at = TAB0 + GROUP_WORDS * fx.min(first + done // ROWS, cap - 1)
        bo.buffer_store(record, rsrc(grp), at)
        done = done + pairs


@flyc.jit
def _run(counts, grp, experts, n_pairs, lane):
    zero = fx.Int32(0)
    # As many groups as plan_words gives the table.
    cap = n_pairs // ROWS + experts
    # An expert past the layer's has no pairs; a count is 0 .. n_pairs.
    count = [
        fx.min(
            fx.max(
                (e < experts).select(
                    ld_i32(counts, fx.max(fx.min(e, experts - 1), 0)), zero
                ),
                0,
            ),
            n_pairs,
        )
        for e in (lane, lane + 64)
    ]
    groups = [(c + (ROWS - 1)) // ROWS for c in count]
    pairs_lo, all_pairs_lo = _wave_prefix(count[0], lane)
    pairs_hi, _ = _wave_prefix(count[1], lane)
    groups_lo, all_groups_lo = _wave_prefix(groups[0], lane)
    groups_hi, all_groups_hi = _wave_prefix(groups[1], lane)
    _write_groups(grp, lane, count[0], pairs_lo - count[0], groups_lo - groups[0], cap)
    _write_groups(
        grp,
        lane + 64,
        count[1],
        all_pairs_lo + pairs_hi - count[1],
        all_groups_lo + groups_hi - groups[1],
        cap,
    )
    if lane == 0:
        total = fx.min(all_groups_lo + all_groups_hi, cap)
        bo.buffer_store(total, rsrc(grp), 0)


# launch(counts, grp, experts, n_pairs, stream): counts int32 [experts], the sorted
# pairs of every expert; grp int32 of plan_words(n_pairs, experts).
def build_plan():
    @flyc.kernel(name="w4a16_experts_gemm_gfx942_plan", known_block_size=[64, 1, 1])
    def kernel(counts: Int64, grp: Int64, experts: Int32, n_pairs: Int32):
        _run(counts, grp, experts, n_pairs, fx.thread_idx.x)

    @flyc.jit
    def launch(
        counts: Int64,
        grp: Int64,
        experts: Int32,
        n_pairs: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(counts, grp, experts, n_pairs).launch(
            grid=(1,), block=(64,), stream=stream
        )

    return launch
