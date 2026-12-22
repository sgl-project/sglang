"""GEMV helpers that the BF16 GEMV shares: the GEMV result reduction, the A-tile row split and the padded LDS rows;
and attention merge's ``sigmoid`` and ``put_bf16``.
"""

from __future__ import annotations


import triton
import triton.language as tl
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language.extra.tlx as tlx

from ._tlx import glayout, linear_layout


@triton.constexpr_function
def result_layout(RP):
    """The layout of :func:`gemv_result`'s reshape, ``[16 // RP, RP, 16]`` (one N wave): the K-split sum's
    ``SliceLayout(0, mfma)`` (lane ``l``: MFMA row ``l % 16``, columns ``4 (l // 16) ..`` in 4 registers; the 8 waves
    hold copies) with MFMA row ``m`` split to ``(m // RP, m % RP)``. TLX cannot name an inferred layout, so the puts
    of a GEMV result pin this one."""
    bits = RP.bit_length() - 1

    def split(m, n):
        return [m >> bits, m & (RP - 1), n]

    return linear_layout(
        [split(0, 1), split(0, 2)],
        [split(1, 0), split(2, 0), split(4, 0), split(8, 0), split(0, 4), split(0, 8)],
        [[0, 0, 0]] * 3,
        [16 // RP, RP, 16],
    )


@triton.constexpr_function
def _acc_bases(split, nw):
    """Bases of the MFMA accumulator ``[split, 16, 16 nw]`` (:func:`bf16.mfma_layout`, 16x16x32 transposed): 2
    registers hold columns 1, 2; lanes rows 1 .. 8 then columns 4, 8; the waves the N waves, then the K-split index."""
    reg = [[0, 0, 1], [0, 0, 2]]
    lane = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 0, 4], [0, 0, 8]]
    warp = [[0, 0, 16 << i] for i in range(nw.bit_length() - 1)] + [[1 << i, 0, 0] for i in range(split.bit_length() - 1)]
    return reg, lane, warp


@triton.constexpr_function
def exchange_layout(split, nw):
    """The accumulator with its K-split wave bases swapped into the low lane bases (rows 1 .. 8; ``split`` <= 16),
    the layout Triton's ``getInterWarpReductionLayout`` builds: after one LDS exchange the K-split sum is a lane
    reduction."""
    reg, lane, warp = _acc_bases(split, nw)
    sb = split.bit_length() - 1
    nb = nw.bit_length() - 1
    for i in range(sb):
        lane[i], warp[nb + i] = warp[nb + i], lane[i]
    return linear_layout(reg, lane, warp, [split, 16, 16 * nw])


@triton.constexpr_function
def sum_layout(split, nw):
    """``SliceLayout(0, mfma)`` of the accumulator, ``[16, 16 nw]`` (the K-split waves hold copies)."""
    reg, lane, warp = _acc_bases(2, nw)
    drop = lambda b: [b[1], b[2]]  # noqa: E731
    return linear_layout([drop(b) for b in reg], [drop(b) for b in lane], [drop(b) for b in warp[:-1]] + [[0, 0]] * (split.bit_length() - 1),
                         [16, 16 * nw])


@triton.jit
def gemv_result(acc, RP: tl.constexpr):
    """``[RP, 16 * NW]`` FP32 rows of a GEMV accumulator ``[SPLIT, 16, 16 * NW]``."""
    NW: tl.constexpr = acc.shape[2] // 16
    SPLIT: tl.constexpr = acc.shape[0]
    # Sum the K-split waves in a fixed order. MFMA row m holds the result of activation row m % RP, so rows m and
    # m + RP agree.
    if SPLIT > 1 and SPLIT <= 16:
        # One LDS exchange puts the K-split index on lanes 0 ..; the sum is then a lane butterfly with packed adds,
        # and one exchange back. Left to the compiler, a cross-wave reduction takes a store, then one LDS round trip
        # and butterfly per register, serially.
        x = tlx.require_layout(acc, exchange_layout(SPLIT, NW))
        out = tlx.require_layout(tl.sum(x, axis=0), sum_layout(SPLIT, NW))
    else:
        out = tl.sum(acc, axis=0)
    return tl.max(tl.reshape(out, [16 // RP, RP, 16 * NW]), axis=0)


@triton.constexpr_function
def _split_mfma_rows(linear, RP):
    """``linear`` (``[SPLIT, 16, K]``) as ``[SPLIT, 16 // RP, RP, K]``: MFMA row ``m`` becomes ``(m // RP, m % RP)``."""
    bits = RP.bit_length() - 1

    def split(basis):
        s, m, k = basis
        return [s, m >> bits, m & (RP - 1), k]

    shape = linear.shape
    return linear_layout(
        [split(b) for b in linear.reg_bases],
        [split(b) for b in linear.lane_bases],
        [split(b) for b in linear.warp_bases],
        [shape[0], 16 // RP, RP, shape[2]],
    )


@triton.constexpr_function
def _padded_rows(shape, row, pad):
    """Shared layout of ``shape`` (row-major) with ``pad`` elements after every ``row`` elements
    (``PaddedSharedLayout.with_identity_for([[row, pad]], shape, [2, 1, 0])``)."""
    rank = len(shape)
    return tlx.padded_shared_layout_encoding(
        intervals=[int(row)],
        paddings=[int(pad)],
        order=list(reversed(range(rank))),
        shape=[int(s) for s in shape],
        numCTAsPerCGA=[1] * rank,
        numCTASplit=[1] * rank,
        numCTAOrder=list(range(rank)),
    )


@triton.jit
def sigmoid(x):
    """``1 / (1 + exp(-x))`` with a fast reciprocal (2.5 ulp)."""
    return tl.fdiv(1.0, 1.0 + tl.exp(-x), approx=True)


@triton.jit
def pack_bf16_pairs(values):
    """BF16 ``values [..., 2]`` (a pair in one thread) as int32 mailbox payloads, element 0 in the low half."""
    lo, hi = tl.split(values)
    word = lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return word | (hi.to(tl.int16, bitcast=True).to(tl.int32) << 16)


@triton.constexpr_function
def _pairs_layout(N, num_warps):
    """``BlockedLayout([2], [64], [num_warps], [0])`` of ``N`` values: a pair in one thread."""
    return glayout(gl.BlockedLayout([2], [64], [num_warps], [0]), [N])


@triton.constexpr_function
def _words_layout(N, num_warps):
    """The layout of the ``N // 2`` words :func:`pack_bf16_pairs` makes of :func:`_pairs_layout` values (the split's
    result): ``BlockedLayout([1], [64], [num_warps], [0])`` of ``N // 2``."""
    return glayout(gl.BlockedLayout([1], [64], [num_warps], [0]), [N // 2])


@triton.jit
def put_bf16(mb, region: tl.constexpr, pair0, values):
    """Publish ``values`` (1-D, even length) as BF16 pairs ``pair0 ..``, stored in their layout
    (``Mailbox.put_pinned``: no layout conversion before the store)."""
    N: tl.constexpr = values.shape[0]
    NW: tl.constexpr = tlx.num_warps()
    values = tlx.require_layout(values.to(tl.bfloat16), _pairs_layout(N, NW))
    word = pack_bf16_pairs(tl.reshape(values, [N // 2, 2]))
    wl: tl.constexpr = _words_layout(N, NW)
    mb.put_pinned(region, tlx.require_layout(pair0 + tl.arange(0, N // 2), wl), tlx.require_layout(word, wl), wl)
