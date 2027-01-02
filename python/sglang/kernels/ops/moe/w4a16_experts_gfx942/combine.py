"""The top-k sum of the routed experts on gfx942, one launch.

The down product, ``[K S, 6144]`` f32 with the routing weights applied, to ``[S,
6144]`` BF16: a token's routed pairs added in order and rounded once, which is
bit-identical to the stock path's ``reduce`` on the same input.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from . import HIDDEN
from ._isa import (
    _STREAM,
    BLOCKS,
    THREADS,
    ld_i32,
    ld_vec,
    ld_words,
    routed,
    rsrc,
)


# A thread takes 4 outputs of a token at a time; a pair that prep gave no slot,
# unrouted or a repeat that down has counted, was never written and adds nothing.
@flyc.jit
def _run_sum(dn, ids, gam, out, tokens, bid, tid, top_k):
    one, zero = fx.Int32(1), fx.Int32(0)
    for v in range(bid * THREADS + tid, tokens * (HIDDEN // 4), BLOCKS * THREADS):
        tok, col = v // (HIDDEN // 4), v % (HIDDEN // 4)
        expert = [ld_i32(ids, top_k * tok + j) for j in range(top_k)]
        on = [routed(expert[j], ld_i32(gam, top_k * tok + j)) for j in range(top_k)]
        acc = None
        for j in range_constexpr(top_k):
            first = on[j].select(one, zero)
            for i in range_constexpr(j):
                first = first - (on[i] & (expert[i] == expert[j])).select(one, zero)
            term = ld_vec(dn, (top_k * tok + j) * HIDDEN + 4 * col, 4)
            term = term.bitcast(fx.Float32)
            term = fx.Vector.from_elements(
                [(first > 0).select(term[n], fx.Float32(0.0)) for n in range(4)],
                fx.Float32,
            )
            acc = term if acc is None else acc + term
        bo.buffer_store(
            acc.to(fx.BFloat16).bitcast(fx.Int32),
            rsrc(out),
            tok * (HIDDEN // 2) + 2 * col,
        )


# launch(dn, ids, gam, out, tokens, stream); ids int32 and gam f32 are both [top_k S].
def build_sum(top_k: int):
    @flyc.kernel(name="w4a16_experts_gfx942_sum", known_block_size=[THREADS, 1, 1])
    def kernel(dn: Int64, ids: Int64, gam: Int64, out: Int64, tokens: Int32):
        _run_sum(dn, ids, gam, out, tokens, fx.block_idx.x, fx.thread_idx.x, top_k)

    @flyc.jit
    def launch(
        dn: Int64,
        ids: Int64,
        gam: Int64,
        out: Int64,
        tokens: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(dn, ids, gam, out, tokens).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


# As above; AITER's sort drops an unrouted pair, whose row is then never written.
@flyc.jit
def _run_bf16_sum(rows, ids, gam, out, tokens, bid, tid, top_k):
    for v in range(bid * THREADS + tid, tokens * (HIDDEN // 4), BLOCKS * THREADS):
        tok, col = v // (HIDDEN // 4), v % (HIDDEN // 4)
        experts, gammas = (ld_words(p, top_k * tok, top_k) for p in (ids, gam))
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for j in range_constexpr(top_k):
            at = (top_k * tok + j) * (HIDDEN // 2) + 2 * col
            term = ld_vec(rows, at, 2).bitcast(fx.BFloat16).to(fx.Float32)
            on = routed(experts[j], gammas[j])
            acc = acc + fx.Vector.from_elements(
                [on.select(term[n], fx.Float32(0.0)) for n in range(4)], fx.Float32
            )
        bo.buffer_store(
            acc.to(fx.BFloat16).bitcast(fx.Int32),
            rsrc(out),
            tok * (HIDDEN // 2) + 2 * col,
        )


# launch(rows, ids, gam, out, tokens, stream): the pairs' rows BF16 [top_k S, 6144], routing
# weights applied, to the top-k sum BF16 [S, 6144]; ids int32 and gam f32 are [top_k S].
def build_bf16_sum(top_k: int):
    @flyc.kernel(name="w4a16_experts_gfx942_bf16_sum", known_block_size=[THREADS, 1, 1])
    def kernel(rows: Int64, ids: Int64, gam: Int64, out: Int64, tokens: Int32):
        _run_bf16_sum(
            rows, ids, gam, out, tokens, fx.block_idx.x, fx.thread_idx.x, top_k
        )

    @flyc.jit
    def launch(
        rows: Int64,
        ids: Int64,
        gam: Int64,
        out: Int64,
        tokens: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(rows, ids, gam, out, tokens).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
