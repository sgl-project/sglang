"""Attention of one Muse Spark rank, 16 q heads, 2 KV heads.

The launch's rows are the consecutive tokens of one or more requests (``Plan.chain`` a request). Row ``t`` of a
request is its token at position ``L0 + t``.

* head, 2 tasks per row: KV head ``g``: the RMS norm of k (gain 1), RoPE on sliding layers, one rounding to the
  cache's dtype; the rotated k and the raw v go to the KV cache slot of the row's token.
* attn, ``2 * SPLITS`` tasks a request: KV head ``g``, split ``s``, for every row of the request. The splits share
  the cached keys before ``L0`` in chunks of 128 with an online base-2 softmax through a 3-slot LDS ring; the last
  split also takes the launch's own tokens. On a full layer with 64 MFMA rows from ``LONG_KEYS`` cached keys the
  warps take two key groups (:func:`_group_keys`) and a BF16 cache's splits are whole pages. A task publishes FP32
  ``acc / l`` and the LSE as plain words, then one flag.
* merge, 16 tasks per row: the LSE merge of the splits, BF16, then the gated head norm, published in ``z``.

Multi-request plans (``stages(..., multi_req=True)``, the stages' ``MULTI``): the rows are one-token requests of
their own lengths, page-table rows (``table_stride`` apart: SGLang's ``kv_indices`` on full layers, its
``swa_page_table`` on sliding ones, both by absolute position), KV slots and windows. head is as above (it is per
row already). attn runs ``2 * SPLITS`` tasks in all: each KV head's ``SPLITS`` tasks are shared out over the rows by
their keys (:func:`_row_splits`), so a launch fills the grid whatever the mix of lengths; a split of more than
``MULTI_RING_CHUNKS`` chunks takes one key group a warp (:func:`_group_keys`, merged through LDS), and P enters the
PV MFMA as two BF16 terms (``MULTI_P2``). merge reads the row's share of the splits.

Every layout is pinned: blocked layouts as exact linear layouts from :func:`_tlx.glayout`, MFMA layouts and their
operands natively. Constraints of the TLX lowering that shape the code:

* ``poll_many`` of tensors of different shapes is one round trip per shape (``mailbox._poll_many``): merge
  polls the gate, then the flags; attn with more than 16 MFMA rows polls q, then k and v. Each poll passes its
  layouts' registers per thread (``_tlx.regs_per_thread``): these layouts replicate pairs across threads, and an asm
  packing fewer registers than a thread holds is emitted once per pack, one round trip each.
* The page-table loads and the RoPE loads are buffer loads: the Coalesce pass re-lays out every ``tt.load``,
  which would put an LDS layout conversion between a page load and its use.
* A BF16 page copy is ``tlx.buffer_load_to_local`` with the key bound as a mask and a zero fill, so keys past the
  bound read as zero. The offsets stay unpinned: the frontend gives ``buffer_load_to_local``'s offsets a placeholder
  layout, which a pinned ``other`` cannot match, so the fill is the scalar zero.
* The z put is ``Mailbox.put_pinned``, which stores in the layout the reduction left the values in.
"""

from __future__ import annotations


import triton
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import mx, schedule
from ..fp8 import e4m3_bits
from .._scheduling import wave_uniform_i32
from .._tlx import (barrier, dot_operand, glayout, in_layout_of, local_load_in, local_reshape, mfma, next_pow2,
                    regs_per_thread, slice_of, where_in_layout, widen_in)
from ..plan import Stage, placement
from .dims import GATE_ROW, HEAD_DIM, K_ROW, KV_HEADS, Q_HEADS, QKVG, V_ROW
from .qkvg import PROJ_WORDS

HEAD = HEAD_DIM
GROUP = tl.constexpr(8)  # q heads per KV head
PAGE = tl.constexpr(64)  # tokens a KV page
KV_STRIDE = tl.constexpr(128)  # cache elements a slot: 2 KV heads x 64
BN = tl.constexpr(128)  # keys a chunk
NBUF = tl.constexpr(3)  # chunks of K and V in LDS: two in flight while one is computed
LONG_KEYS = tl.constexpr(32768)  # cached keys from which a full layer's splits take the key groups
WINDOW = 2048  # a sliding layer attends the last 2048 positions, its own included
EPS = tl.constexpr(1e-5)
Q_GAIN = tl.constexpr(5.473006248474121)  # qk_scale_factor as an FP32 norm gain
QK_SCALE = tl.constexpr(0.125 * 1.4426950408889634)  # exp2 softmax of (q . k) / sqrt(64)
HEAD_TASKS = KV_HEADS
# MULTI's P as two BF16 terms (_softmax_step P2; the single-request path takes one).
MULTI_P2 = tl.constexpr(True)
# MULTI: key groups of a split's cached keys past MULTI_RING_CHUNKS chunks (_group_keys; one a warp at 8 warps).
MULTI_GROUPS = tl.constexpr(8)
MULTI_RING_CHUNKS = tl.constexpr(2)
MERGE_TASKS = Q_HEADS


def regions(splits: int) -> tuple[tuple[str, int], ...]:
    heads, kv, group, head = int(Q_HEADS), int(KV_HEADS), int(GROUP), int(HEAD)
    return (
        ("part", splits * kv * group * head),  # FP32 words (half the region)
        ("lse", splits * heads),  # FP32 words (half the region)
        ("pflag", splits * kv),  # a flag per attn task, in its request's first row
        ("z", heads * head // 2),  # BF16 pairs
    )


def multi_splits(rows: int, window: int) -> int:
    """A ``multi_req`` plan's attn tasks a KV head: 128 on a full layer (256 CTAs); on a sliding layer 16 a row up
    to 128 (a row's window is 16 chunks; fewer, longer tasks merge faster)."""
    return 128 if window == 0 else min(128, 16 * rows)


def stages(bases: dict[str, int], splits: int, rows: int, chain: int, own: bool,
           multi_req: bool = False) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` token rows (requests of ``chain`` tokens), placed by ``bases``.

    ``multi_req``: the rows are ``rows`` requests of one token each (``chain`` 1), each with its own length, page-table
    row, KV slot and window; attn runs ``2 * splits`` tasks in all, ``splits`` per KV head shared out over the rows
    by their keys (:func:`_row_splits`); the attn and merge stages then take ``MULTI``."""
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg", ) if own else ()
    if multi_req:
        if chain != 1:
            raise ValueError("multi-request rows are one token a request (chain 1)")
        if splits < rows:
            raise ValueError(f"{splits} splits a KV head cannot give each of {rows} rows one")
    attn_tasks = int(KV_HEADS) * splits if multi_req else rows // chain * int(KV_HEADS) * splits
    return (
        Stage("head", int(HEAD_TASKS) * rows, head, reads=proj),
        Stage("attn", attn_tasks, attn, reads=proj, writes=("part", "lse", "pflag")),
        Stage("merge", int(MERGE_TASKS) * rows, merge, reads=("part", "lse", "pflag", "gate"), writes=("z", )),
    )


# --- layouts ----------------------------------------------------------------------------------------------------------


@triton.constexpr_function
def _pair_layout(rank, nw, shape):
    """Index layouts of polls of projection pairs, the last axis (half 0 even, half 0 odd,
    half 1 even, half 1 odd) in one thread. ``rank`` 2: ``[32 pairs, 4]``; 3: ``[heads, 32 pairs, 4]``."""
    if rank == 2:
        return glayout(gl.BlockedLayout([1, 4], [64, 1], [nw, 1], [1, 0]), shape)
    return glayout(gl.BlockedLayout([1, 1, 4], [2, 32, 1], [nw, 1, 1], [2, 1, 0]), shape)


@triton.constexpr_function
def _qm(C):
    """MFMA rows: one per (row, q head), at least 16."""
    n = int(C) * int(GROUP)  # next power of two, inline (see _tlx.next_pow2)
    return max(16, 1 << (n - 1).bit_length() if n > 0 else 0)


@triton.constexpr_function
def _mfma(nw, QM, K):
    """The qk (``K`` 32) and pv (``K`` 16) MFMA layouts: with 32 MFMA rows or more the warps split
    the rows in two and the keys in ``nw / 2``."""
    rw = 2 if QM >= 32 else 1
    return mfma(version=4, instr_shape=[16, 16, K], transposed=True, warps_per_cta=[rw, nw // rw])


@triton.constexpr_function
def _copy_layout(nw, bits, shape):
    """Rows of a ``[BN, 64]`` chunk of K or V for the direct-to-LDS copies: 16 bytes a thread."""
    per = 128 // bits
    return glayout(gl.BlockedLayout([1, per], [64 // (64 // per), 64 // per], [nw, 1], [1, 0]), shape)


@triton.constexpr_function
def _group_layout(nw, K, G=2):
    """``[key group, row, ...]`` MFMA layouts: ``G`` key groups of ``nw / G`` warps."""
    G = int(G)
    return mfma(version=4, instr_shape=[16, 16, K], transposed=True, warps_per_cta=[G, nw // G, 1])


@triton.constexpr_function
def _k_ring_layout(bits):
    """The K ring's layout: an FP8 row's 16-byte blocks XOR-swizzled by ``(key // 4) % 4``; a BF16 row plain (the
    default unswizzled shared layout)."""
    if bits == 8:
        return tlx.swizzled_shared_layout_encoding(16, 4, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    return tlx.swizzled_shared_layout_encoding(1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])


@triton.constexpr_function
def _page_copy_layout(nw):
    """A ``[PAGE, 64]`` BF16 tile of one page: 16 bytes a thread."""
    return glayout(gl.BlockedLayout([1, 8], [64 // nw, 8], [nw, 1], [1, 0]), [64, 64])


@triton.constexpr_function
def _groups_layout(nw, G, QM):
    """``[G, QM, 64]`` with the key-group axis in each thread: the groups' LDS merge (:func:`_group_keys`
    ``LDS_MERGE``) sums it in registers."""
    G, QM = int(G), int(QM)
    lanes_c = 32
    lanes_r = 64 // lanes_c
    per_c = 64 // lanes_c
    return glayout(gl.BlockedLayout([G, 1, per_c], [1, lanes_r, lanes_c], [1, nw, 1], [2, 1, 0]), [G, QM, 64])


@triton.constexpr_function
def _merge_layout(nw, shape):
    return glayout(gl.BlockedLayout([1, 1], [2, 32], [nw, 1], [1, 0]), shape)


@triton.constexpr_function
def _gate_layout(nw):
    return glayout(gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0]), [64, 2])


# --- head ---------------------------------------------------------------------------------------------------------


@triton.jit
def _pair_index(pair, e, N: tl.constexpr, row0):
    """Partial-sum indices of values ``row0 + 2 pair`` and ``+ 1`` of a projection region of ``N`` rows a K half
    (``e``: the last axis)."""
    return (e // 2) * N + row0 + 2 * pair + e % 2


@triton.jit
def _pair_values(got, e, AX: tl.constexpr):
    """(even, odd) BF16-rounded values (FP32) from the polled partial sums of :func:`_pair_index`: half 0 plus half
    1."""
    x = got.to(tl.float32, bitcast=True)
    lo = tl.sum(where_in_layout(e % 2 == 0, x, 0.0), axis=AX)
    hi = tl.sum(where_in_layout(e % 2 == 1, x, 0.0), axis=AX)
    return lo.to(tl.bfloat16).to(tl.float32), hi.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _norm_rope(lo, hi, gain, cos_sin, pos, j, ROPE: tl.constexpr):
    """Per-head RMS norm over the 64 values (pairs ``j``), then RoPE, in FP32."""
    inv = tl.rsqrt(tl.sum(lo * lo + hi * hi, axis=0) / HEAD + EPS)
    lo = lo * inv * gain
    hi = hi * inv * gain
    if ROPE:
        # Buffer loads: the Coalesce pass would re-lay out a tt.load.
        c = tlx.buffer_load(cos_sin, pos * HEAD + j)
        s = tlx.buffer_load(cos_sin, pos * HEAD + HEAD // 2 + j)
        lo, hi = tl.fma(lo, c, -(hi * s)), tl.fma(hi, c, lo * s)
    return lo, hi


@triton.jit
def head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj, ROPE: tl.constexpr, OWN: tl.constexpr,
               KV_PAGE: tl.constexpr = PAGE):
    """Head task ``task``: k head ``task % 2`` of row ``task // 2`` to the KV cache. The projection comes from the
    launch's qkvg tasks (``OWN``), or from ``proj`` (int32 ``[rows, PROJ_WORDS]``).

    Args:
        seq_len: int32 ``[rows]``: ``L + 1`` for the row's token at position ``L``.
        slot: int32 ``[rows]``: KV cache slot of the row's token.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 2, 64]``.
        cos_sin: FP32 ``[positions, 64]``: ``cos`` of the 32 pairs, then ``sin`` (unused unless ``ROPE``).
    """
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    row, g, _ = schedule.row_task(mb.plan, task, HEAD_TASKS)
    mb = mb.row(row)
    NW: tl.constexpr = tlx.num_warps()
    pl: tl.constexpr = _pair_layout(2, NW, [HEAD // 2, 4])
    jl: tl.constexpr = slice_of(pl, 1)
    j = tlx.require_layout(tl.arange(0, HEAD // 2), jl)
    e = tl.arange(0, 4)[None, :]
    pos = tl.load(seq_len + row) - 1
    slot_at = tl.load(slot + row).to(tl.int64) * KV_STRIDE + 2 * j
    k_at = tlx.require_layout(_pair_index(tl.arange(0, HEAD // 2)[:, None], e, GATE_ROW, K_ROW + g * HEAD), pl)
    v_at = tlx.require_layout(_pair_index(tl.arange(0, HEAD // 2)[:, None], e, GATE_ROW, V_ROW + g * HEAD), pl)
    if OWN:
        kw, vw = mb.poll_many(("qkvg", "qkvg"), (k_at, v_at), (regs_per_thread(pl), regs_per_thread(pl)))
    else:
        kw = tl.load(proj + row * PROJ_WORDS + k_at)
        vw = tl.load(proj + row * PROJ_WORDS + v_at)
    lo, hi = _pair_values(kw, e, 1)
    lo, hi = _norm_rope(lo, hi, 1.0, cos_sin, pos, j, ROPE)
    # The cache keeps the rotated k and the raw v, each rounded once. The stored values are pinned, so the stores
    # stay in the pair layout (Coalesce honours a pinned store value).
    at = slot_at + g * HEAD
    tl.store(k_cache + at, tlx.require_layout(_to_cache(lo, kv_dtype, KV_PAGE), jl))
    tl.store(k_cache + at + 1, tlx.require_layout(_to_cache(hi, kv_dtype, KV_PAGE), jl))
    vlo, vhi = _pair_values(vw, e, 1)
    tl.store(v_cache + at, tlx.require_layout(_to_cache(vlo, kv_dtype, KV_PAGE), jl))
    tl.store(v_cache + at + 1, tlx.require_layout(_to_cache(vhi, kv_dtype, KV_PAGE), jl))


@triton.jit
def _to_cache(x, kv_dtype: tl.constexpr, KV_PAGE: tl.constexpr):
    """FP32 ``x`` as the cache holds it. A cache in 64-key pages (``KV_PAGE`` 64): one rounding to its dtype.
    SGLang's serving cache (``KV_PAGE`` 16, FP8 e4m3 at unit scale): as SGLang stores the model's BF16 k and v
    (``set_kv_buffer``: ``cache_k.to(float8_e4m3fn)``) and sgl-amd-mono's K1 writes them (``clamp_fp8`` then
    ``cvt_pk_fp8_f32``): the BF16 value, saturated to +-448, rounded to nearest even. That conversion is integer
    ops (``fp8.e4m3_bits``): a convert instruction would set the wave's FP16_OVFL mode bit for the rest of the
    launch."""
    if KV_PAGE == PAGE:
        y = x.to(kv_dtype)
    else:
        y = e4m3_bits(x.to(tl.bfloat16).to(tl.float32)).to(kv_dtype, bitcast=True)
    return y


# --- multi-request rows (MULTI) -----------------------------------------------------------------------------------


@triton.jit
def _row_splits(seq_len, ROWS: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr):
    """``(r, n)``: the attn tasks of a KV head, ``SPLITS`` in all, shared out over ``ROWS`` single-token requests by
    their keys (the cached keys in the row's window plus its own): row ``r`` takes ``n[r] = 1 + (SPLITS - ROWS) *
    keys[r] // total`` and the row with the most keys (the first such) the remainder too, so ``sum(n) == SPLITS``.
    Every attn and merge task computes the same ``n`` from ``seq_len``."""
    RP: tl.constexpr = next_pow2(ROWS)
    r = tl.arange(0, RP)
    L0 = tl.load(seq_len + r, mask=r < ROWS, other=1) - 1
    if WINDOW == 0:
        first = tl.zeros_like(L0)
    else:
        first = tl.maximum(L0 - WINDOW + 1, 0)
    keys = tl.where(r < ROWS, L0 - first + 1, 0)
    total = tl.sum(keys, axis=0).to(tl.int64)
    n = tl.where(r < ROWS, 1 + ((SPLITS - ROWS) * keys.to(tl.int64) // total).to(tl.int32), 0)
    top = tl.argmax(keys, axis=0, tie_break_left=True)
    n = n + tl.where(r == top, SPLITS - tl.sum(n, axis=0), 0)
    return r, n


@triton.jit
def _multi_task(seq_len, task, ROWS: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr):
    """``(row, g, s, n)`` of attn task ``task`` of a ``MULTI`` plan: KV head ``g = task // SPLITS``, and the
    ``k = task % SPLITS``-th task of that head: split ``s`` of the ``n`` splits of row ``row`` (rows in order)."""
    g = task // SPLITS
    k = task % SPLITS
    r, n = _row_splits(seq_len, ROWS, SPLITS, WINDOW)
    end = tl.cumsum(n, axis=0)
    # Uniform (SGPRs): the page-table row, and the copies' bounds, derive from them.
    row = wave_uniform_i32(tl.sum((end <= k).to(tl.int32), axis=0))
    start = wave_uniform_i32(tl.sum(tl.where(r < row, n, 0), axis=0))
    nr = wave_uniform_i32(tl.sum(tl.where(r == row, n, 0), axis=0))
    return row, g, k - start, nr


# --- attn ---------------------------------------------------------------------------------------------------------


@triton.jit
def _chunk_keys(c0, hi, cl: tl.constexpr):
    """Key positions of chunk ``c0 ..``, one per row of ``cl``. Positions from ``hi`` repeat the split's last key (or
    key 0): their scores are masked to -inf."""
    j = c0 + tlx.require_layout(tl.arange(0, BN), slice_of(cl, 1))
    return tl.maximum(tl.minimum(j, hi - 1), 0)


@triton.jit
def _load_pages(table, c0, hi, cl: tl.constexpr, KV_PAGE: tl.constexpr = PAGE):
    """The pages of chunk ``c0 ..``'s keys. A plain (not volatile) load, issued before the copies of the chunk ahead
    of the one it locates (loads retire in issue order). A buffer load, so it stays in ``cl``'s rows (Coalesce would
    re-lay out a tt.load)."""
    return tlx.buffer_load(table, _chunk_keys(c0, hi, cl) // KV_PAGE)


@triton.jit
def _issue_kv(k_ring, v_ring, slot, page, k_cache, v_cache, g, c0, hi, cl: tl.constexpr,
              KV_PAGE: tl.constexpr = PAGE):
    """Copy chunk ``c0 ..``'s keys and values ``[BN, 64]`` at ``page`` into ring slot ``slot``, as one commit group,
    straight to LDS. A chunk past the split's end copies the split's last key again (its scores are masked)."""
    j = _chunk_keys(c0, hi, cl)
    row = (page.to(tl.int64) * KV_PAGE + j % KV_PAGE) * KV_STRIDE + g * HEAD
    at = tlx.require_layout(row[:, None] + tl.arange(0, HEAD)[None, :], cl)
    tlx.async_load(k_cache + at, tlx.local_view(k_ring, slot))
    tlx.async_load(v_cache + at, tlx.local_view(v_ring, slot))
    tlx.async_load_commit_group()


@triton.jit
def _softmax_step(q, keys, values, valid, m, l, acc, qk: tl.constexpr, pv: tl.constexpr, p_layout: tl.constexpr,
                  P2: tl.constexpr = False):
    """One chunk of the online base-2 softmax: ``keys [64, N]`` and ``values [N, 64]`` (operand layouts), where
    ``valid [QM, N]``. ``P2``: P goes to the PV MFMA as two BF16 terms (``hi = bf16(p)``, ``lo = bf16(p - hi)``), so
    its rounding error is ~2^-17 instead of ~2^-9 (the MULTI path, whose splits run more keys each)."""
    scores = tlx.require_layout(tl.zeros([q.shape[0], keys.shape[1]], tl.float32), qk)
    scores = tl.dot(q, keys, scores)
    # The condition is pinned: an unpinned helper-argument condition of a select on the MFMA result sends
    # TLX's layout reconciliation (TritonTLXFixup) into a loop.
    scores = tl.where(tlx.require_layout(valid, qk), scores * QK_SCALE, float("-inf"))
    m_new = tl.maximum(m, tl.max(scores, axis=1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, None])
    l = l * alpha + tl.sum(p, axis=1)
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv)
    if P2:
        p_hi = p.to(tl.bfloat16)
        pvv = tl.dot(tlx.require_layout(p_hi, p_layout), values, pvv)
        pvv = tl.dot(tlx.require_layout((p - p_hi.to(tl.float32)).to(tl.bfloat16), p_layout), values, pvv)
    else:
        pvv = tl.dot(tlx.require_layout(p.to(tl.bfloat16), p_layout), values, pvv)
    acc = acc * tlx.require_layout(alpha, slice_of(pv, 1))[:, None] + pvv
    return m_new, l, tlx.require_layout(acc, pv)


@triton.jit
def _group_softmax_step(q, keys, values, valid, m, l, acc, qk3: tl.constexpr, pv3: tl.constexpr,
                        p_layout: tl.constexpr, MASK: tl.constexpr, P2: tl.constexpr = False):
    """:func:`_softmax_step` of every key group's own keys: ``q [G, QM, 64]``, ``keys [G, 64, KW]``, ``values [G, KW,
    64]``, ``valid [G, QM, KW]`` (used only when ``MASK``)."""
    scores = tlx.require_layout(tl.zeros([q.shape[0], q.shape[1], keys.shape[2]], tl.float32), qk3)
    scores = tl.dot(q, keys, scores)
    if MASK:
        scores = tl.where(tlx.require_layout(valid, qk3), scores * QK_SCALE, float("-inf"))  # condition pinned
    else:
        scores = scores * QK_SCALE
    m_new = tl.maximum(m, tl.max(scores, axis=2))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, :, None])
    l = l * alpha + tl.sum(p, axis=2)
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv3)
    if P2:  # as _softmax_step's
        p_hi = p.to(tl.bfloat16)
        pvv = tl.dot(tlx.require_layout(p_hi, p_layout), values, pvv)
        pvv = tl.dot(tlx.require_layout((p - p_hi.to(tl.float32)).to(tl.bfloat16), p_layout), values, pvv)
    else:
        pvv = tl.dot(tlx.require_layout(p.to(tl.bfloat16), p_layout), values, pvv)
    acc = acc * tlx.require_layout(alpha, slice_of(pv3, 2))[:, :, None] + pvv
    return m_new, l, tlx.require_layout(acc, pv3)


@triton.jit
def _page_of(table, c, hi):
    """The page-table entry of key ``c``, clamped to the split's last key (or key 0)."""
    return tl.load(table + tl.maximum(tl.minimum(c, hi - 1), 0) // PAGE)


@triton.jit
def _issue_page(ring, cache, page, c, hi, g, offs, half: tl.constexpr, slot):
    """Copy the page of keys ``c .. c + 64`` (entry ``page``) into half ``half`` of ring slot ``slot``: a buffer load
    at the page (its address in SGPRs, ``offs`` the same for every page). Keys from ``hi`` read as zero (their scores
    are masked).

    The head is in the base address and the key bound is a mask (row ``< n``) with a zero fill, which writes zero for
    the masked rows."""
    n = wave_uniform_i32(tl.minimum(tl.maximum(hi - c, 0), PAGE))
    at = cache + wave_uniform_i32(page).to(tl.int64) * (PAGE * KV_STRIDE) + g * HEAD
    dest = tlx.local_slice(tlx.local_view(ring, slot), [half * PAGE, 0], [PAGE, HEAD])
    tlx.buffer_load_to_local(dest, at, offs, mask=offs // KV_STRIDE < n, other=0.0)


@triton.jit
def _issue_chunk(k_ring, v_ring, slot, pa, pb, k_cache, v_cache, g, c0, hi, offs):
    """Chunk ``c0 ..``'s two pages (entries ``pa``, ``pb``) of K and V into ring slot ``slot``, one commit group."""
    _issue_page(k_ring, k_cache, pa, c0, hi, g, offs, 0, slot)
    _issue_page(v_ring, v_cache, pa, c0, hi, g, offs, 0, slot)
    _issue_page(k_ring, k_cache, pb, c0 + PAGE, hi, g, offs, 1, slot)
    _issue_page(v_ring, v_cache, pb, c0 + PAGE, hi, g, offs, 1, slot)
    tlx.async_load_commit_group()


@triton.jit
def _key_quarters(x):
    """``x [G, QM, 64]`` as its four ``[G, QM, 16]`` key quarters, in key order. A quarter is one K step of the PV
    MFMA; the 4 quarters sit in each thread's registers."""
    G: tl.constexpr = x.shape[0]
    QM: tl.constexpr = x.shape[1]
    y = tl.reshape(tl.permute(tl.reshape(x, [G, QM, 4, 16]), [0, 1, 3, 2]), [G, QM, 16, 2, 2])
    even, odd = tl.split(y)  # quarter % 2
    q0, q2 = tl.split(even)  # quarter // 2
    q1, q3 = tl.split(odd)
    return q0, q1, q2, q3


@triton.jit
def _group_qk(q_w, k_slot, qk3: tl.constexpr, k3: tl.constexpr):
    """The QK products ``[G, QM, KW]`` of every key group's own keys: ``q_w`` times the chunk's keys in LDS ``k_slot
    [BN, 64]``."""
    G: tl.constexpr = q_w.shape[0]
    QM: tl.constexpr = q_w.shape[1]
    KW: tl.constexpr = BN // G
    kbuf = local_reshape(k_slot, [G, KW, HEAD])
    keys = local_load_in(tlx.local_trans(kbuf, (0, 2, 1)), k3)
    keys = widen_in(keys, k3, tl.bfloat16)  # an FP8 cache's widen exactly
    scores = tlx.require_layout(tl.zeros([G, QM, KW], tl.float32), qk3)
    return tlx.require_layout(tl.dot(q_w, keys, scores), qk3)


@triton.jit
def _group_softmax(scores, valid, m, l, qk3: tl.constexpr, MASK: tl.constexpr):
    """The online softmax of every key group's own keys from their QK products ``scores [G, QM, KW]`` (``valid [G,
    QM, KW]`` used only when ``MASK``): the new running max and sum, the probabilities ``p`` and the running output's
    scale ``alpha``. :func:`_group_pv` finishes the step."""
    if MASK:
        scores = tl.where(tlx.require_layout(valid, qk3), scores * QK_SCALE, float("-inf"))  # condition pinned
    else:
        scores = scores * QK_SCALE
    m_new = tl.maximum(m, tl.max(scores, axis=2))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, :, None])
    l = l * alpha + tl.sum(p, axis=2)
    return m_new, l, p, alpha


@triton.jit
def _group_pv(p, alpha, v_slot, acc, pv3: tl.constexpr, p_layout: tl.constexpr):
    """``acc alpha + p V`` for the values in LDS ``v_slot [G, KW, 64]`` (the cache's dtype): the values load a K
    step (16 keys) at a time, each right before its MFMA, instead of the whole chunk at once. The 4 MFMAs accumulate
    in key order, as one K = 64 MFMA does."""
    G: tl.constexpr = acc.shape[0]
    v3: tl.constexpr = dot_operand(1, pv3, 4)
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv3)
    quarters = _key_quarters(p.to(tl.bfloat16))
    for t in tl.static_range(4):
        values = widen_in(local_load_in(tlx.local_slice(v_slot, [0, 16 * t, 0], [G, 16, HEAD]), v3), v3, tl.bfloat16)
        pvv = tlx.require_layout(tl.dot(tlx.require_layout(quarters[t], p_layout), values, pvv), pv3)
    return tlx.require_layout(acc * tlx.require_layout(alpha, slice_of(pv3, 2))[:, :, None] + pvv, pv3)


@triton.jit
def _group_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pa, pb, offs, pages, cl: tl.constexpr, m, l,
                acc, PAGES: tl.constexpr, qk: tl.constexpr, pv: tl.constexpr, KV_PAGE: tl.constexpr = PAGE,
                G: tl.constexpr = 2, P2: tl.constexpr = False, LDS_MERGE: tl.constexpr = False,
                PIPE: tl.constexpr = False):
    """A full layer's cached keys ``lo .. hi`` from ``LONG_KEYS`` (the ring holds chunks 0 and 1; ``pa``, ``pb``
    (``PAGES``) or ``pages`` locate chunk 2). Key group ``w`` takes keys ``KW w ..`` of each chunk with its own
    softmax state; the groups combine once at the end. Returns ``m``, ``l`` and ``acc`` with the keys folded in.

    ``G``: key groups, 2 (64 MFMA rows) or one a warp (MULTI: 16 MFMA rows, every row the same token, so
    only the split's end masks keys); ``P2`` as :func:`_softmax_step`'s. ``LDS_MERGE``: the groups combine through
    LDS, each thread summing the groups of its values in registers, instead of the compiler's cross-warp reductions
    (whose per-register lowering is slow at 8 groups)."""
    NW: tl.constexpr = tlx.num_warps()
    QM: tl.constexpr = q.shape[0]
    KW: tl.constexpr = BN // G
    qk3: tl.constexpr = _group_layout(NW, 32, G)
    pv3: tl.constexpr = _group_layout(NW, 16, G)
    q3l: tl.constexpr = dot_operand(0, qk3, 8)
    k3: tl.constexpr = dot_operand(1, qk3, 8)
    p3: tl.constexpr = dot_operand(0, pv3, 4)
    v3: tl.constexpr = dot_operand(1, pv3, 4)
    # Every group's copy of q: one conversion, then a broadcast in registers.
    q_w = tlx.require_layout(q, slice_of(q3l, 0))
    q_w = tlx.require_layout(q_w[None, :, :] + tlx.require_layout(tl.zeros([G, QM, HEAD], tl.bfloat16), q3l), q3l)
    ww = tlx.require_layout(tl.arange(0, G), slice_of(slice_of(qk3, 2), 1))[:, None, None]
    jw = tlx.require_layout(tl.arange(0, KW), slice_of(slice_of(qk3, 1), 0))[None, None, :]
    m_w = tlx.require_layout(tl.full([G, QM], float("-inf"), tl.float32), slice_of(qk3, 2))
    l_w = tlx.require_layout(tl.zeros([G, QM], tl.float32), slice_of(qk3, 2))
    acc_w = tlx.require_layout(tl.zeros([G, QM, HEAD], tl.float32), pv3)
    pages = tlx.require_layout(pages, slice_of(cl, 1))  # pinned, as in _ring_keys
    if PIPE:
        # Software pipelined: chunk 0's QK before the loop (chunks 0 and 1 are in flight). Iteration i then runs
        # chunk i's softmax, chunk i + 1's QK and chunk i's PV, so chunk i + 1's QK MFMAs overlap chunk i's
        # softmax-to-PV chain, and the values load a K step at a time (_group_pv). Every running state (max, sum,
        # output) still takes the chunks in order.
        tl.static_assert(not P2 and not LDS_MERGE, "PIPE: the single-request key groups")
        tlx.async_load_wait_group(1)
        barrier()
        scores = _group_qk(q_w, tlx.local_view(k_ring, 0), qk3, k3)
        i = 0
        for c0 in range(lo, hi, BN):
            # the loop-carried values pinned again.
            scores = tlx.require_layout(scores, qk3)
            valid = c0 + ww * KW + jw < hi  # [G, 1, KW]: every row attends every key
            # Every wave is done with the slot the next copy refills (chunk i - 1's: its keys were read for the QK
            # in iteration i - 2, its values by the PV in iteration i - 1), then chunk i + 3's pages and chunk i +
            # 2's copies.
            barrier()
            if PAGES:
                na = _page_of(table, c0 + 3 * BN, hi)
                nb = _page_of(table, c0 + 3 * BN + PAGE, hi)
                _issue_chunk(k_ring, v_ring, (i + 2) % NBUF, pa, pb, k_cache, v_cache, g, c0 + 2 * BN, hi, offs)
                pa = na
                pb = nb
            else:
                pages3 = _load_pages(table, c0 + 3 * BN, hi, cl, KV_PAGE)
                _issue_kv(k_ring, v_ring, (i + 2) % NBUF, pages, k_cache, v_cache, g, c0 + 2 * BN, hi, cl, KV_PAGE)
                pages = pages3
            # Only the split's last chunk has keys past its end.
            if c0 + BN > hi:
                m_w, l_w, p, alpha = _group_softmax(scores, valid, m_w, l_w, qk3, True)
            else:
                m_w, l_w, p, alpha = _group_softmax(scores, valid, m_w, l_w, qk3, False)
            if c0 + BN < hi:
                # Chunk i + 1 has landed once only chunk i + 2's copies are outstanding; every wave sees every
                # wave's copies after the barrier (lo and hi are uniform: all waves take this branch).
                tlx.async_load_wait_group(1)
                barrier()
                scores = _group_qk(q_w, tlx.local_view(k_ring, (i + 1) % NBUF), qk3, k3)
            acc_w = _group_pv(p, alpha, local_reshape(tlx.local_view(v_ring, i % NBUF), [G, KW, HEAD]), acc_w,
                              pv3, p3)
            i += 1
    else:
        i = 0
        for c0 in range(lo, hi, BN):
            valid = c0 + ww * KW + jw < hi  # [G, 1, KW]: every row attends every key
            barrier()
            if PAGES:
                na = _page_of(table, c0 + 3 * BN, hi)
                nb = _page_of(table, c0 + 3 * BN + PAGE, hi)
                _issue_chunk(k_ring, v_ring, (i + 2) % NBUF, pa, pb, k_cache, v_cache, g, c0 + 2 * BN, hi, offs)
                pa = na
                pb = nb
            else:
                pages3 = _load_pages(table, c0 + 3 * BN, hi, cl, KV_PAGE)
                _issue_kv(k_ring, v_ring, (i + 2) % NBUF, pages, k_cache, v_cache, g, c0 + 2 * BN, hi, cl, KV_PAGE)
                pages = pages3
            tlx.async_load_wait_group(2)
            barrier()
            kbuf = local_reshape(tlx.local_view(k_ring, i % NBUF), [G, KW, HEAD])
            keys = local_load_in(tlx.local_trans(kbuf, (0, 2, 1)), k3)
            values = local_load_in(local_reshape(tlx.local_view(v_ring, i % NBUF), [G, KW, HEAD]), v3)
            keys = widen_in(keys, k3, tl.bfloat16)  # an FP8 cache's widen exactly
            values = widen_in(values, v3, tl.bfloat16)
            # Only the split's last chunk has keys past its end.
            if c0 + BN > hi:
                m_w, l_w, acc_w = _group_softmax_step(q_w, keys, values, valid, m_w, l_w, acc_w, qk3, pv3, p3, True, P2)
            else:
                m_w, l_w, acc_w = _group_softmax_step(q_w, keys, values, valid, m_w, l_w, acc_w, qk3, pv3, p3, False, P2)
            i += 1
    tlx.async_load_wait_group(0)
    if LDS_MERGE:
        l3: tl.constexpr = _groups_layout(NW, G, QM)
        l2: tl.constexpr = slice_of(l3, 2)
        m_buf = tlx.local_view(tlx.local_alloc((G, QM), tl.float32, 1), 0)
        l_buf = tlx.local_view(tlx.local_alloc((G, QM), tl.float32, 1), 0)
        a_buf = tlx.local_view(tlx.local_alloc((G, QM, HEAD), tl.float32, 1), 0)
        tlx.local_store(m_buf, m_w)
        tlx.local_store(l_buf, l_w)
        tlx.local_store(a_buf, acc_w)
        barrier()
        m_all = local_load_in(m_buf, l2)
        l_all = local_load_in(l_buf, l2)
        a_all = local_load_in(a_buf, l3)
        m_max = tl.max(m_all, axis=0)
        m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
        scale = tl.exp2(m_all - m_safe[None, :])
        l_sum = tl.sum(l_all * scale, axis=0)
        acc_sum = tl.sum(a_all * scale[:, :, None], axis=0)
        return (tlx.require_layout(m_max, slice_of(qk, 1)), tlx.require_layout(l_sum, slice_of(qk, 1)),
                tlx.require_layout(acc_sum, pv))
    # The groups' states into one: their LSE merge, once.
    m_max = tl.max(m_w, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    scale = tl.exp2(m_w - in_layout_of(m_safe[None, :], m_w))
    l_sum = tl.sum(l_w * scale, axis=0)
    acc_w = acc_w * tlx.require_layout(scale, slice_of(pv3, 2))[:, :, None]
    acc_sum = tl.sum(acc_w, axis=0)
    return (tlx.require_layout(m_max, slice_of(qk, 1)), tlx.require_layout(l_sum, slice_of(qk, 1)),
            tlx.require_layout(acc_sum, pv))


@triton.jit
def _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl: tl.constexpr, row_first, m, l, acc,
               qk: tl.constexpr, pv: tl.constexpr, KV_PAGE: tl.constexpr = PAGE, P2: tl.constexpr = False):
    """The cached keys ``lo .. hi`` in chunks of ``BN`` through the ring (it holds chunks 0 and 1, ``pages`` locates
    chunk 2), every warp on its share of each chunk. Returns ``m``, ``l`` and ``acc`` with the keys folded in."""
    k_layout: tl.constexpr = dot_operand(1, qk, 8)
    v_layout: tl.constexpr = dot_operand(1, pv, 4)
    p_layout: tl.constexpr = dot_operand(0, pv, 4)
    # The loop-carried arguments are pinned again here: a helper argument as a loop's initial value sends
    # TLX's layout reconciliation (TritonTLXFixup) into a loop.
    m = tlx.require_layout(m, slice_of(qk, 1))
    l = tlx.require_layout(l, slice_of(qk, 1))
    acc = tlx.require_layout(acc, pv)
    pages = tlx.require_layout(pages, slice_of(cl, 1))
    i = 0
    for c0 in range(lo, hi, BN):
        js = c0 + tlx.require_layout(tl.arange(0, BN), slice_of(qk, 0))
        valid = (js[None, :] < hi) & (js[None, :] >= row_first[:, None])
        # Every wave is done with the slot the next copy refills (chunk i - 1's); then the pages of chunk i + 3 and
        # chunk i + 2's copies (at pages loaded before chunk i + 1's) go before this chunk's math.
        barrier()
        pages3 = _load_pages(table, c0 + 3 * BN, hi, cl, KV_PAGE)
        _issue_kv(k_ring, v_ring, (i + 2) % NBUF, pages, k_cache, v_cache, g, c0 + 2 * BN, hi, cl, KV_PAGE)
        pages = pages3
        # Chunk i's group is complete once at most two are outstanding.
        tlx.async_load_wait_group(2)
        barrier()
        keys = local_load_in(tlx.local_trans(tlx.local_view(k_ring, i % NBUF)), k_layout)
        values = local_load_in(tlx.local_view(v_ring, i % NBUF), v_layout)
        keys = widen_in(keys, k_layout, tl.bfloat16)
        values = widen_in(values, v_layout, tl.bfloat16)
        m, l, acc = _softmax_step(q, keys, values, valid, m, l, acc, qk, pv, p_layout, P2)
        i += 1
    # No copy may still write LDS when the launch moves on.
    tlx.async_load_wait_group(0)
    return m, l, acc


@triton.jit
def attn_stage(mb, task, seq_len, table, table_stride, k_cache, v_cache, cos_sin, proj, ROPE: tl.constexpr,
               OWN: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr,
               KV_PAGE: tl.constexpr = PAGE, MULTI: tl.constexpr = False):
    """Attn task ``task`` = (request ``task // (2 SPLITS)``, KV head, split) of every row of the request; with
    ``MULTI`` (a ``multi_req`` plan: one-token requests) (KV head, ``k``-th of its ``SPLITS`` tasks) = (row, head,
    split) by :func:`_multi_task`, the row's splits as many as its share.

    Args:
        seq_len: int32 ``[rows]``, as head_stage takes it (the request's first row's is read).
        table: int32 page tables of the requests, one row each (``PAGE`` tokens a page), ``table_stride`` apart.
        cos_sin, ROPE: As head_stage takes them.
        WINDOW: Attended positions of a sliding layer, 0 on a full layer.
        KV_PAGE: Tokens a cache page: 64, or 16 (SGLang's serving FP8 cache, see :func:`_to_cache`).
        MULTI: One-token requests with their tasks shared out by keys (see above).
    """
    C: tl.constexpr = schedule.chain(mb.plan)
    tl.static_assert(C <= 16, "the launch's keys are one chunk of 16")
    QM: tl.constexpr = _qm(C)
    KT: tl.constexpr = 16  # the launch's keys, rows past C zero
    if MULTI:
        tl.static_assert(C == 1, "multi-request rows are one token a request")
        req, g, s, nsplit = _multi_task(seq_len, task, schedule.rows(mb.plan), SPLITS, WINDOW)
    else:
        req = task // (KV_HEADS * SPLITS)
        g = task % (KV_HEADS * SPLITS) // SPLITS
        s = task % SPLITS
    base = req * C
    table = table + req.to(tl.int64) * table_stride
    NW: tl.constexpr = tlx.num_warps()
    qk: tl.constexpr = _mfma(NW, QM, 32)
    pv: tl.constexpr = _mfma(NW, QM, 16)
    q_layout: tl.constexpr = dot_operand(0, qk, 8)
    p_layout: tl.constexpr = dot_operand(0, pv, 4)
    v_layout: tl.constexpr = dot_operand(1, pv, 4)

    L0 = tl.load(seq_len + base) - 1
    # The cached keys of the splits: from row 0's first key, before L0.
    if WINDOW == 0:
        first = 0
    else:
        first = tl.maximum(L0 - WINDOW + 1, 0)
    if MULTI:
        per = (L0 - first + nsplit - 1) // nsplit
    else:
        per = (L0 - first + SPLITS - 1) // SPLITS
    # Key groups (_group_keys): 16 MFMA rows a warp, so 64 rows (8 token rows) at 8 warps, on a full layer.
    GROUPED: tl.constexpr = (WINDOW == 0) and (QM == 16 * (NW // 2))
    # A BF16 cache's chunks copy a page at a time (whole-page splits).
    PAGES: tl.constexpr = (k_cache.dtype.element_ty.primitive_bitwidth == 16) and (KV_PAGE == PAGE)
    tl.static_assert(KV_PAGE == PAGE or k_cache.dtype.element_ty.primitive_bitwidth == 8,
                     "a 16-token page is SGLang's FP8 cache")
    if GROUPED:
        # Uniform (an SGPR), so the paths branch on a scalar.
        long = wave_uniform_i32((L0 >= LONG_KEYS).to(tl.int32)) != 0
        if PAGES:
            per = tl.where(long, (per + PAGE - 1) // PAGE * PAGE, per)
    lo = first + s * per
    hi = tl.minimum(lo + per, L0)
    if GROUPED:
        # In SGPRs: the copies' descriptors derive from them.
        lo = wave_uniform_i32(lo)
        hi = wave_uniform_i32(hi)

    # The first two chunks' copies go before the poll: they do not depend on this launch.
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    k_ring = tlx.local_alloc((BN, HEAD), kv_dtype, NBUF, layout=_k_ring_layout(kv_dtype.primitive_bitwidth))
    v_ring = tlx.local_alloc((BN, HEAD), kv_dtype, NBUF)
    cl: tl.constexpr = _copy_layout(NW, kv_dtype.primitive_bitwidth, [BN, HEAD])
    if GROUPED:
        offs = tl.arange(0, PAGE)[:, None] * KV_STRIDE + tl.arange(0, HEAD)[None, :]
        pa = hi * 0
        pb = hi * 0
        pages = tlx.require_layout(tl.zeros([BN], tl.int32), slice_of(cl, 1))
        if PAGES:
            if long:
                p0a = _page_of(table, lo, hi)
                p0b = _page_of(table, lo + PAGE, hi)
                p1a = _page_of(table, lo + BN, hi)
                p1b = _page_of(table, lo + BN + PAGE, hi)
                pa = _page_of(table, lo + 2 * BN, hi)
                pb = _page_of(table, lo + 2 * BN + PAGE, hi)
                _issue_chunk(k_ring, v_ring, 0, p0a, p0b, k_cache, v_cache, g, lo, hi, offs)
                _issue_chunk(k_ring, v_ring, 1, p1a, p1b, k_cache, v_cache, g, lo + BN, hi, offs)
            else:
                page0 = _load_pages(table, lo, hi, cl, KV_PAGE)
                page1 = _load_pages(table, lo + BN, hi, cl, KV_PAGE)
                pages = _load_pages(table, lo + 2 * BN, hi, cl, KV_PAGE)
                _issue_kv(k_ring, v_ring, 0, page0, k_cache, v_cache, g, lo, hi, cl, KV_PAGE)
                _issue_kv(k_ring, v_ring, 1, page1, k_cache, v_cache, g, lo + BN, hi, cl, KV_PAGE)
        else:
            page0 = _load_pages(table, lo, hi, cl, KV_PAGE)
            page1 = _load_pages(table, lo + BN, hi, cl, KV_PAGE)
            pages = _load_pages(table, lo + 2 * BN, hi, cl, KV_PAGE)
            _issue_kv(k_ring, v_ring, 0, page0, k_cache, v_cache, g, lo, hi, cl, KV_PAGE)
            _issue_kv(k_ring, v_ring, 1, page1, k_cache, v_cache, g, lo + BN, hi, cl, KV_PAGE)
    else:
        page0 = _load_pages(table, lo, hi, cl, KV_PAGE)
        page1 = _load_pages(table, lo + BN, hi, cl, KV_PAGE)
        pages = _load_pages(table, lo + 2 * BN, hi, cl, KV_PAGE)
        _issue_kv(k_ring, v_ring, 0, page0, k_cache, v_cache, g, lo, hi, cl, KV_PAGE)
        _issue_kv(k_ring, v_ring, 1, page1, k_cache, v_cache, g, lo + BN, hi, cl, KV_PAGE)

    # q of the 8 heads of every row, and the launch's k and v. A thread holds one pair, 32 lanes a head: the norm sums
    # in head_stage's order.
    q3: tl.constexpr = _pair_layout(3, NW, [QM, HEAD // 2, 4])
    k3: tl.constexpr = _pair_layout(3, NW, [KT, HEAD // 2, 4])
    qr = tl.arange(0, QM)[:, None]
    qp = tl.arange(0, HEAD // 2)[None, :]
    eq = tl.arange(0, 4)[None, None, :]
    q_tok = tl.minimum(qr // GROUP, C - 1)
    q_head = qr % GROUP
    kr = tl.arange(0, KT)[:, None]
    k_tok = tl.minimum(kr, C - 1)
    if ROPE:
        # The RoPE rows load before the poll: a load after a poll would start only when the poll returns. Buffer
        # loads: the Coalesce pass would re-lay out a tt.load.
        ql_q: tl.constexpr = slice_of(q3, 2)
        ql_k: tl.constexpr = slice_of(k3, 2)
        cq = tlx.buffer_load(cos_sin, tlx.require_layout((L0 + q_tok) * HEAD + qp, ql_q))
        sq = tlx.buffer_load(cos_sin, tlx.require_layout((L0 + q_tok) * HEAD + HEAD // 2 + qp, ql_q))
        ck = tlx.buffer_load(cos_sin, tlx.require_layout((L0 + k_tok) * HEAD + qp, ql_k))
        sk = tlx.buffer_load(cos_sin, tlx.require_layout((L0 + k_tok) * HEAD + HEAD // 2 + qp, ql_k))
    q_at = _pair_index(qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None])
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    if OWN:
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                tlx.require_layout(mb.row_offset(base + q_tok)[:, :, None] + q_at, q3),
                tlx.require_layout(mb.row_offset(base + k_tok)[:, :, None] + k_at, k3),
                tlx.require_layout(mb.row_offset(base + k_tok)[:, :, None] + v_at, k3),
            ),
            (regs_per_thread(q3), regs_per_thread(k3), regs_per_thread(k3)),
        )
    else:
        got_q = tl.load(proj + tlx.require_layout(((base + q_tok) * PROJ_WORDS)[:, :, None] + q_at, q3))
        got_k = tl.load(proj + tlx.require_layout(((base + k_tok) * PROJ_WORDS)[:, :, None] + k_at, k3))
        got_v = tl.load(proj + tlx.require_layout(((base + k_tok) * PROJ_WORDS)[:, :, None] + v_at, k3))
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    k_lo, k_hi = _pair_values(got_k, eq, 2)
    inv_k = tl.rsqrt(tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
    k_lo = k_lo * inv_k * 1.0
    k_hi = k_hi * inv_k * 1.0
    if ROPE:
        q_lo, q_hi = tl.fma(q_lo, cq, -(q_hi * sq)), tl.fma(q_hi, cq, q_lo * sq)
        k_lo, k_hi = tl.fma(k_lo, ck, -(k_hi * sk)), tl.fma(k_hi, ck, k_lo * sk)
    q = tl.reshape(tl.join(q_lo, q_hi), [QM, HEAD])
    q = where_in_layout(tl.arange(0, QM)[:, None] < C * GROUP, q, 0.0)
    q = tlx.require_layout(q.to(tl.bfloat16), q_layout)
    v_lo, v_hi = _pair_values(got_v, eq, 2)
    # The launch's k and v as the cache holds them: rounded once to its dtype.
    cur_k = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    cur_v = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    tlx.local_store(cur_k, _to_cache(tl.reshape(tl.join(k_lo, k_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))
    tlx.local_store(cur_v, _to_cache(tl.reshape(tl.join(v_lo, v_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))

    # Row t's first attended key (a sliding layer's window).
    qi = tlx.require_layout(tl.arange(0, QM), slice_of(qk, 1))
    qi_tok = tl.minimum(qi // GROUP, C - 1)
    if WINDOW == 0:
        row_first = tl.zeros_like(qi_tok)
    else:
        row_first = L0 + qi_tok - WINDOW + 1
    m = tlx.require_layout(tl.full([QM], float("-inf"), tl.float32), slice_of(qk, 1))
    l = tlx.require_layout(tl.zeros([QM], tl.float32), slice_of(qk, 1))
    acc = tlx.require_layout(tl.zeros([QM, HEAD], tl.float32), pv)
    if GROUPED:
        if long:
            m, l, acc = _group_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pa, pb, offs, pages, cl, m,
                                    l, acc, PAGES, qk, pv, KV_PAGE, PIPE=True)
        else:
            m, l, acc = _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, row_first, m, l,
                                   acc, qk, pv, KV_PAGE)
    elif MULTI:
        # A split of more than MULTI_RING_CHUNKS chunks: one key group a warp (no cross-warp step a chunk; the task's
        # rows are one token, so no window mask), merged once through LDS; a shorter one: the ring, whose fixed cost
        # is lower.
        grouped = wave_uniform_i32(((hi - lo) > MULTI_RING_CHUNKS * BN).to(tl.int32)) != 0
        if grouped:
            m, l, acc = _group_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, hi * 0, hi * 0, 0, pages, cl,
                                    m, l, acc, False, qk, pv, KV_PAGE, MULTI_GROUPS, MULTI_P2, True)
        else:
            m, l, acc = _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, row_first, m, l,
                                   acc, qk, pv, KV_PAGE, MULTI_P2)
    else:
        m, l, acc = _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, row_first, m, l, acc,
                               qk, pv, KV_PAGE)
    # The launch's tokens: token u is the key at L0 + u; row t attends u <= t.
    barrier()
    u = tlx.require_layout(tl.arange(0, KT), slice_of(qk, 0))
    if MULTI:
        own = (u[None, :] <= qi_tok[:, None]) & (u[None, :] < C) & (s == nsplit - 1)
    else:
        own = (u[None, :] <= qi_tok[:, None]) & (u[None, :] < C) & (s == SPLITS - 1)
    if MULTI:
        m, l, acc = _softmax_step(q, local_load_in(tlx.local_trans(cur_k), dot_operand(1, qk, 8)),
                                  local_load_in(cur_v, v_layout), own, m, l, acc, qk, pv, p_layout, MULTI_P2)
    else:
        m, l, acc = _softmax_step(q, local_load_in(tlx.local_trans(cur_k), dot_operand(1, qk, 8)),
                                  local_load_in(cur_v, v_layout), own, m, l, acc, qk, pv, p_layout)
    l_acc = tlx.require_layout(l, slice_of(pv, 1))
    out = acc / tl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = tl.where(l > 0, m + tl.log2(tl.where(l > 0, l, 1.0)), float("-inf"))
    r = tlx.require_layout(tl.arange(0, QM), slice_of(pv, 1))
    c = tlx.require_layout(tl.arange(0, HEAD), slice_of(pv, 0))
    part = ((s * KV_HEADS + g) * GROUP + r[:, None] % GROUP) * HEAD + c[None, :]
    # Plain words (row r's copy starts at word 2 row_offset(r)), then the flag.
    mb.store_words("part", tlx.require_layout(2 * mb.row_offset(base + r[:, None] // GROUP) + part, pv),
                   tlx.require_layout(out, pv), mask=tlx.require_layout((r < C * GROUP)[:, None] & (c >= 0)[None, :],
                                                                        pv))
    ql1: tl.constexpr = slice_of(qk, 1)
    mb.store_words("lse",
                   tlx.require_layout(2 * mb.row_offset(base + qi // GROUP) + s * Q_HEADS + g * GROUP + qi % GROUP,
                                      ql1), tlx.require_layout(lse, ql1), mask=tlx.require_layout(qi < C * GROUP, ql1))
    mb.raise_flag("pflag", mb.row_offset(base) + g * SPLITS + s)


# --- merge --------------------------------------------------------------------------------------------------------


@triton.jit
def merge_stage(mb, task, SPLITS: tl.constexpr, seq_len=None, WINDOW: tl.constexpr = 0,
                MULTI: tl.constexpr = False):
    """Merge task ``task`` = q head ``h = task % 16`` of row ``task // 16``: the LSE merge, then the gated head norm of
    the regular path's output projection. ``MULTI``: the row's splits are its share of :func:`_row_splits` (from
    ``seq_len`` and ``WINDOW``, as attn_stage takes them); the slots past them weigh 0."""
    row, h, tok = schedule.row_task(mb.plan, task, MERGE_TASKS)
    # The splits' flags sit in the request's first row (row - tok).
    flag0 = -tok * schedule.row_pairs(mb.plan)
    mb = mb.row(row)
    g = h // GROUP
    hh = h % GROUP
    NW: tl.constexpr = tlx.num_warps()
    ml: tl.constexpr = _merge_layout(NW, [SPLITS, HEAD])
    sl: tl.constexpr = slice_of(ml, 1)
    cl: tl.constexpr = slice_of(ml, 0)
    s = tlx.require_layout(tl.arange(0, SPLITS), sl)
    c = tlx.require_layout(tl.arange(0, HEAD), cl)
    if MULTI:
        _, n = _row_splits(seq_len, schedule.rows(mb.plan), SPLITS, WINDOW)
        nr = tl.sum(tl.where(tl.arange(0, n.shape[0]) == row, n, 0), axis=0)
        # The flags of slots past the row's splits: its last split's again; their words do not load (0, weight 0).
        s_at = tl.minimum(s, nr - 1)
        part = tlx.require_layout(((tl.arange(0, SPLITS)[:, None] * KV_HEADS + g) * GROUP + hh) * HEAD +
                                  tl.arange(0, HEAD)[None, :], ml)
        live = tlx.require_layout((tl.arange(0, SPLITS) < nr)[:, None] & (tl.arange(0, HEAD) >= 0)[None, :], ml)
    else:
        part = tlx.require_layout(((tl.arange(0, SPLITS)[:, None] * KV_HEADS + g) * GROUP + hh) * HEAD +
                                  tl.arange(0, HEAD)[None, :], ml)
    gl2: tl.constexpr = _gate_layout(NW)
    gate_at = tlx.require_layout(
        tl.arange(0, 2)[None, :] * (QKVG - GATE_ROW) + h * HEAD + tl.arange(0, HEAD)[:, None], gl2)
    # The flags and the gate are two shapes, so two round trips (``mailbox._poll_many``); the gate (long published)
    # polls first, so the flags' poll, which waits for the attn tasks anyway, is the one left to wait on.
    (got_g, ) = mb.poll_many(("gate", ), (gate_at, ), (regs_per_thread(gl2), ))
    if MULTI:
        mb.poll_many(("pflag", ), (flag0 + g * SPLITS + s_at, ), (regs_per_thread(sl), ))
    else:
        mb.poll_many(("pflag", ), (flag0 + g * SPLITS + s, ), (regs_per_thread(sl), ))
    # Every split's flag is in: the words load after the poll returned.
    barrier()
    if MULTI:
        got_p = mb.load_words_masked("part", part, live)
        got_l = mb.load_words_masked("lse", s * Q_HEADS + h, s < nr)
    else:
        got_p = mb.load_words("part", part)
        got_l = mb.load_words("lse", s * Q_HEADS + h)
    lse = got_l.to(tl.float32, bitcast=True)
    if MULTI:
        lse = tl.where(s < nr, lse, float("-inf"))
    top = tl.max(lse, axis=0)
    w = tl.where(lse == float("-inf"), 0.0, tl.exp2(lse - top))
    p = got_p.to(tl.float32, bitcast=True)
    out = tl.sum(p * w[:, None], axis=0) / tl.sum(w, axis=0)
    a = out.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, axis=0) / HEAD + EPS)
    gate = tl.sum(got_g.to(tl.float32, bitcast=True), axis=1)
    gate = tlx.require_layout(gate.to(tl.bfloat16).to(tl.float32), cl)
    z = a * inv * mx.sigmoid(gate)
    mx.put_bf16(mb, "z", h * (HEAD // 2), z)
