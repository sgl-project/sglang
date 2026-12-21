"""The BF16-weight x BF16-activation decode GEMV building blocks.

One ``v_mfma_f32_16x16x32_bf16`` multiplies a 16x32 A tile (up to 16 activation rows, MFMA row ``m`` holding row
``m % RP``) by a 32x16 B tile (16 weight rows). Lane ``g * 16 + n`` of the B operand holds row ``n``, K values
``8 g .. 8 g + 7``, one ``dwordx4``. The weight is in the N16 tile order of ``weights.bf16_tiles``: one k-iteration of
one 16-row block is 1 KiB of contiguous memory in lane order.

The K split: the waves own the batch dimension of a rank-3 MFMA layout, wave ``s`` runs k-iterations
``s, s + S, ...``, and a fixed-order sum over the batch dimension combines them (:func:`mx.gemv_result`). A row's
result depends only on its own A row.

Activations sit in LDS as ``[RP, KP, 32]`` BF16 (k-iteration major), the task's own K range only.

Every layout is pinned with ``tlx.require_layout`` / ``local_load(layout=)``, so the compiler keeps it: the rank-3
MFMA (``warpsPerCTA = [SPLIT, 1, NW]``, 16x16x32, transposed), its dot operands (kWidth 8), the A tile's linear layout
and the padded LDS rows.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from . import mx
from . import schedule
from ._tlx import barrier, dot_operand, linear_layout, mfma, next_pow2, shared, slice_of
from .glayouts import blocked, pin

KITER = tl.constexpr(32)  # K values per MFMA


@triton.constexpr_function
def mfma_layout(split_k, n_waves):
    """Rank-3 BF16 MFMA layout: ``split_k`` K-split waves x ``n_waves`` N16 waves."""
    return mfma(version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[split_k, 1, n_waves])


@triton.constexpr_function
def a_layout(split_k, n_waves):
    return dot_operand(0, mfma_layout(split_k, n_waves), 8)


@triton.constexpr_function
def b_layout(split_k, n_waves):
    return dot_operand(1, mfma_layout(split_k, n_waves), 8)


@triton.constexpr_function
def a_linear(split_k, n_waves):
    """``gl.to_linear_layout(a_layout(split_k, n_waves), [split_k, 16, 32])``: lane ``l`` holds MFMA row ``l % 16``, K
    values ``8 (l // 16) ..`` (8 registers); the N waves hold copies, the K-split waves the batch index. (TLX has no
    ``to_linear_layout``; this is the dot-operand A layout of a 16x16x32 MFMA with kWidth 8, written out.)"""
    reg = [[0, 0, 1], [0, 0, 2], [0, 0, 4]]
    lane = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 0, 8], [0, 0, 16]]
    warp = [[0, 0, 0]] * (n_waves.bit_length() - 1) + [[1 << i, 0, 0] for i in range(split_k.bit_length() - 1)]
    return linear_layout(reg, lane, warp, [split_k, 16, 32])


@triton.constexpr_function
def _rows_load_layout(split_k, n_waves, RP):
    """The layout :func:`_a_tile` loads the ``[SPLIT, RP, 32]`` rows in: the A layout split to ``[SPLIT, 16 // RP, RP,
    32]``, sliced at dim 1."""
    return slice_of(mx._split_mfma_rows(a_linear(split_k, n_waves), RP), 1)


@triton.jit
def load_weight_tiles(
    w,
    nb0,
    K: tl.constexpr,
    kit0,
    KITS: tl.constexpr,
    SPLIT: tl.constexpr,
    NW: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_STRIDE: tl.constexpr,
):
    """Issue every weight load of one GEMV task. Nothing waits here.

    Args:
        w: The BF16 weight ``[N, K]`` in ``weights.bf16_tiles`` order.
        nb0: First 16-row block of the task. N wave ``v`` reads block ``nb0 + (v // GROUP) * GROUP_STRIDE + v %
            GROUP``.
        K: The weight's reduction width (a multiple of 32).
        kit0, KITS: The task's k-iterations ``kit0 .. kit0 + KITS - 1`` (``KITS`` a multiple of ``SPLIT``).
        SPLIT: K-split waves.
        NW: N waves (16 rows each).

    Returns:
        One ``[SPLIT, 32, 16 * NW]`` B tile per chain step.
    """
    tl.static_assert(K % 32 == 0 and KITS % SPLIT == 0 and KITS <= K // 32)
    bl: tl.constexpr = b_layout(SPLIT, NW)
    s = tl.arange(0, SPLIT)
    k = tl.arange(0, 32)
    n = tl.arange(0, 16 * NW)
    v = n // 16
    block = nb0 + (v // GROUP) * GROUP_STRIDE + v % GROUP
    # 512 values per (block, k-iteration): lane g * 16 + n reads values 128 g + 8 n .. of it.
    lane = ((k // 8) * 128 + k % 8)[None, :, None] + ((n % 16) * 8)[None, None, :]
    offset = (block[None, None, :] * (K // 32) + (kit0 + s)[:, None, None]) * 512 + lane
    offset = tlx.require_layout(offset, bl)
    tiles = ()
    for i in tl.static_range(KITS // SPLIT):
        # A launch reads each weight once, and its whole 1 KiB rows: loads that skip L1 (".cg") stream faster.
        tiles += (tlx.require_layout(tlx.buffer_load(w, offset + i * SPLIT * 512, cache=".cg"), bl), )
    return tiles


@triton.jit
def gemv(x_smem, tiles, FIRST: tl.constexpr, ROWS: tl.constexpr):
    """Activation rows times the loaded weight tiles.

    Args:
        x_smem: ``[R, KP, 32]`` BF16 activation rows in LDS, the task's K range.
        tiles: From :func:`load_weight_tiles`.
        FIRST, ROWS: The rows to multiply, ``FIRST .. FIRST + ROWS - 1``: one row, or all ``R`` rows from 0.

    Returns:
        FP32 ``[RP, 16 * NW]``.
    """
    SPLIT: tl.constexpr = tiles[0].shape[0]
    NW: tl.constexpr = tiles[0].shape[2] // 16
    RP: tl.constexpr = x_smem.type.shape[0] if ROWS > 1 else 1
    tl.static_assert(ROWS == 1 or (FIRST == 0 and ROWS <= RP and RP <= 16))
    ml: tl.constexpr = mfma_layout(SPLIT, NW)
    acc = tlx.require_layout(tl.zeros([SPLIT, 16, 16 * NW], tl.float32), ml)
    for i in tl.static_range(len(tiles)):
        a = _a_tile(x_smem, i * SPLIT, FIRST, RP, SPLIT, NW)
        acc = tlx.require_layout(tl.dot(a, tiles[i], acc), ml)
    return mx.gemv_result(acc, RP)


@triton.jit
def gemv_template(SPLIT: tl.constexpr, NW: tl.constexpr, RP: tl.constexpr):
    """Zeros ``[RP, 16 * NW]`` in :func:`gemv`'s result layout."""
    acc = tlx.require_layout(tl.zeros([SPLIT, 16, 16 * NW], tl.float32), mfma_layout(SPLIT, NW))
    return mx.gemv_result(acc, RP)


@triton.jit
def _a_tile(smem, kit: tl.constexpr, FIRST: tl.constexpr, RP: tl.constexpr, SPLIT: tl.constexpr, NW: tl.constexpr):
    """The A operand of k-iterations ``kit ..``, ``[SPLIT, 16, 32]`` in the dot-operand A layout: MFMA row ``m`` holds
    row ``FIRST`` (``RP`` 1) or ``m % RP``. The rows load as ``[SPLIT, RP, 32]`` in the operand's own lane order;
    a broadcast and a reshape then make the 16 MFMA rows without moving data."""
    view = tlx.local_trans(smem, (1, 0, 2))
    if RP == 1:
        view = tlx.local_slice(view, [kit, FIRST, 0], [SPLIT, 1, 32])
    else:
        view = tlx.local_slice(view, [kit, 0, 0], [SPLIT, RP, 32])
    x = tlx.local_load(view, layout=_rows_load_layout(SPLIT, NW, RP))
    x = tl.broadcast_to(tl.expand_dims(x, 1), [SPLIT, 16 // RP, RP, 32])
    return tlx.require_layout(tl.reshape(x, [SPLIT, 16, 32]), a_layout(SPLIT, NW))


@triton.jit
def load_global_rows(x, row_stride, k0, KS: tl.constexpr, R: tl.constexpr):
    """Activation rows in global memory that an earlier launch wrote (row ``r`` at ``x + r * row_stride``), values
    ``k0 .. k0 + KS - 1``, into LDS for :func:`gemv`. ``row_stride`` and ``k0`` are even.

    Returns:
        ``x_smem [RP, KP, 32] bf16``: k-iteration ``i`` holds values ``k0 + 32 i ..``; values past ``KS`` are 0.
    """
    tl.static_assert(KS % 32 == 0)
    KI: tl.constexpr = KS // 32
    KP: tl.constexpr = next_pow2(KI)
    RP: tl.constexpr = next_pow2(R)
    p = tlx.require_layout(tl.arange(0, RP * KP * 16), _blocked_1d(RP * KP * 16, tlx.num_warps()))
    row = tl.minimum(p // (KP * 16), R - 1)
    at = p % (KP * 16)
    words_ptr = x.to(tl.pointer_type(tl.int32), bitcast=True)
    got = tl.load(
        words_ptr + (row * row_stride + k0) // 2 + tl.minimum(at, KS // 2 - 1),
        mask=at < KS // 2,
        other=0,
    )
    # Each row ends in 32 bytes of padding: rows that start on the same LDS bank conflict when the MFMA lanes of a
    # multi-row GEMV read them.
    words = shared([RP, KP, 16], tl.int32, mx._padded_rows([RP, KP, 16], KP * 16, 8))
    tlx.local_store(words, tl.reshape(got, [RP, KP, 16]))
    barrier()
    return tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))


@triton.jit
def load_local_word_rows(mb, region: tl.constexpr, k0, KS: tl.constexpr, R: tl.constexpr):
    """:func:`load_global_rows` of BF16 rows that producers published as plain words (``Mailbox.store_words`` /
    ``raise_flag``) in region ``region``, values ``k0 .. k0 + KS - 1`` of rows ``0 .. R - 1``. Call it after the CTA
    polled the producers' flags and met at a barrier."""
    tl.static_assert(KS % 32 == 0)
    KI: tl.constexpr = KS // 32
    KP: tl.constexpr = next_pow2(KI)
    RP: tl.constexpr = next_pow2(R)
    p = tlx.require_layout(tl.arange(0, RP * KP * 16), _blocked_1d(RP * KP * 16, tlx.num_warps()))
    row = tl.minimum(p // (KP * 16), R - 1)
    at = p % (KP * 16)
    # Row r's words start at word 2 row_offset(r) (Mailbox.store_words).
    got = mb.load_words(region, 2 * mb.row_offset(row) + k0 // 2 + tl.minimum(at, KS // 2 - 1))
    words = shared([RP, KP, 16], tl.int32, mx._padded_rows([RP, KP, 16], KP * 16, 8))
    tlx.local_store(words, tl.reshape(tl.where(at < KS // 2, got, 0), [RP, KP, 16]))
    barrier()
    return tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))


@triton.constexpr_function
def _blocked_1d(numel, num_warps):
    """``BlockedLayout([1], [64], [num_warps], [0])`` over ``numel >= 64 * num_warps`` elements: thread ``t``
    holds elements ``t, t + 64 num_warps, ...``."""
    threads = 64 * num_warps
    assert numel % threads == 0, (numel, threads)
    return tlx.layout(shape=((threads, ), (numel // threads, )), stride=((1, ), (threads, )))


# Pairs per thread of one poll of load_rows (see "Few pairs per thread").
POLL_PAIRS = 16


@triton.constexpr_function
def _poll_group_rows(RP, KP, num_warps):
    """Rows of one poll of :func:`load_rows`: a power of two, at most ``POLL_PAIRS`` pairs per thread unless one row
    is wider."""
    group = RP
    while group > 1 and group * KP * 16 > POLL_PAIRS * 64 * num_warps:
        group //= 2
    return group


@triton.jit
def load_rows(mb, region: tl.constexpr, k0, KS: tl.constexpr, R: tl.constexpr):
    """Poll BF16 rows ``0 .. R - 1``, values ``k0 .. k0 + KS - 1`` of each, into LDS for :func:`gemv`, in one round
    trip per group of rows.

    ``region`` holds each row as BF16 pairs; ``k0`` and ``KS`` are even.

    Returns:
        ``x_smem [RP, KP, 32] bf16``: k-iteration ``i`` holds values ``k0 + 32 i ..``. Values past ``KS`` are 0.
        Nothing uses the rows past ``R``.
    """
    tl.static_assert(KS % 32 == 0)
    KI: tl.constexpr = KS // 32
    KP: tl.constexpr = next_pow2(KI)
    RP: tl.constexpr = next_pow2(R)
    G: tl.constexpr = _poll_group_rows(RP, KP, tlx.num_warps())
    LANES: tl.constexpr = blocked([1], [64], [tlx.num_warps()], [0])
    p = pin(tl.arange(0, G * KP * 16), LANES)
    at = p % (KP * 16)
    pair = k0 // 2 + tl.minimum(at, KS // 2 - 1)
    stride: tl.constexpr = schedule.row_pairs(mb.plan)
    # Each row ends in 32 bytes of padding: rows that start on the same LDS bank conflict when the MFMA lanes of a
    # multi-row GEMV read them.
    words = _word_rows_smem(RP, KP)
    row = tl.minimum(p // (KP * 16), R - 1)
    got = mb.poll_pinned(region, row * stride + pair, LANES)
    _store_word_rows(words, tl.where(at < KS // 2, got, 0), 0, G, RP, KP)
    for g in tl.static_range(1, RP // G):
        row = tl.minimum(g * G + p // (KP * 16), R - 1)
        more = mb.poll_pinned(region, row * stride + pair, LANES)
        _store_word_rows(words, tl.where(at < KS // 2, more, 0), g, G, RP, KP)
    barrier()
    return _bf16_rows_view(words, RP, KP)


@triton.jit
def _word_rows_smem(RP: tl.constexpr, KP: tl.constexpr):
    """The LDS words of ``RP`` activation rows: ``KP * 16`` int32 words, then 8 words of padding, a row. Allocated
    2-D (the bytes of a padded ``[RP, KP, 16]`` buffer): the BF16 view (:func:`_bf16_rows_view`) then changes
    the rank, which TLX layout propagation treats as an independent view. A same-rank reinterpret of a buffer that
    also has row-group subslices makes TlxPropagateLayout give one view the other's padded layout ("Mismatch in
    expected shape for dimension 2")."""
    return shared([RP, KP * 16], tl.int32, mx._padded_rows([RP, KP * 16], KP * 16, 8))


@triton.jit
def _store_word_rows(words, values, g: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, KP: tl.constexpr):
    """Store row group ``g`` (``G`` rows, ``values`` ``[G * KP * 16]`` row-major) into :func:`_word_rows_smem`."""
    if G == RP:
        tlx.local_store(words, tl.reshape(values, [RP, KP * 16]))
    else:
        tlx.local_store(tlx.local_slice(words, [g * G, 0], [G, KP * 16]), tl.reshape(values, [G, KP * 16]))


@triton.jit
def _bf16_rows_view(words, RP: tl.constexpr, KP: tl.constexpr):
    """``[RP, KP, 32]`` BF16 view of :func:`_word_rows_smem`, padded as :func:`load_global_rows`' rows."""
    return tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))


@triton.jit
def load_word_rows(mb, region: tl.constexpr, flags: tl.constexpr, FLAGS: tl.constexpr, KS: tl.constexpr,
                   R: tl.constexpr):
    """:func:`load_rows` of rows ``0 .. R - 1`` whose producers publish BF16 pairs as plain words in ``region`` (word
    ``k / 2`` of a row holds values ``k, k + 1``; ``Mailbox.store_words_peer``) and each raise one of the ``FLAGS``
    flags of the row in ``flags``. The flags are polled first, then the words are loaded past the caches.

    The flag index tensor is in the one-per-thread lane layout; with fewer flags than threads the waves hold copies
    and each wave polls its own copy, so the poll is pinned (``poll_pinned``).

    Returns:
        ``x_smem [RP, KP, 32] bf16``, as :func:`load_rows` with ``k0 = 0``.
    """
    tl.static_assert(KS % 32 == 0)
    KI: tl.constexpr = KS // 32
    KP: tl.constexpr = next_pow2(KI)
    RP: tl.constexpr = next_pow2(R)
    LANES: tl.constexpr = blocked([1], [64], [tlx.num_warps()], [0])
    f = pin(tl.arange(0, next_pow2(R * FLAGS)), LANES)
    mb.poll_many_pinned((flags, ), (mb.row_offset(tl.minimum(f // FLAGS, R - 1)) + f % FLAGS, ), LANES)
    # No load may issue before every wave's poll returned.
    barrier()
    G: tl.constexpr = _poll_group_rows(RP, KP, tlx.num_warps())
    p = pin(tl.arange(0, G * KP * 16), LANES)
    at = p % (KP * 16)
    word = tl.minimum(at, KS // 2 - 1)
    stride: tl.constexpr = schedule.row_pairs(mb.plan)
    words = _word_rows_smem(RP, KP)
    for g in tl.static_range(RP // G):
        row = tl.minimum(g * G + p // (KP * 16), R - 1)
        got = mb.load_words(region, 2 * row * stride + word)
        _store_word_rows(words, tl.where(at < KS // 2, got, 0), g, G, RP, KP)
    barrier()
    return _bf16_rows_view(words, RP, KP)
