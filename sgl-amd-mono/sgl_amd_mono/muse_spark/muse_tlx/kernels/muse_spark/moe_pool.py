"""The pre-expert projection (the pooler) of one Muse Spark rank.

pool, 32 tasks: one 16-row block of the rank's 512 pooler rows (BF16 ``[512, 8192]``, 256 KiB a task) times the whole
BF16 MoE input ``xin``, rounded to BF16 like the regular path, for every row. A task puts its 16 values of each row
into every rank's ``cg``, so every rank gets the whole pooled rows (4096 each, rank-major).

The layouts are pinned (``glayouts``); the puts of the BF16 words store in place in the words' layout
(``put_peer_pinned``, :func:`split_pairs`); the flag polls of replicated index tensors are pinned
(``bf16.load_word_rows``).
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mx, schedule
from .._tlx import lanes, linear_layout
from ..glayouts import as_linear, blocked, convert, pin
from ..plan import Stage, placement
from .attn_tail import TAIL_TASKS
from .dims import HIDDEN, WORLD

POOLED = tl.constexpr(4096)
POOL_ROWS = tl.constexpr(512)  # pooled columns a rank computes: POOLED / WORLD
POOL_TASKS = tl.constexpr(32)

PEERS = ("cg", )


def regions() -> tuple[tuple[str, int], ...]:
    return (("cg", int(POOLED) // 2), )  # BF16 pairs of the pooled row


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """The pool stage for ``rows`` rows (``POOL_TASKS`` a group of up to 8 rows), placed by ``bases``."""
    (pool, ) = placement(bases, ("pool", ))
    tasks = int(POOL_TASKS) * ((rows + 7) // 8)
    return (Stage("pool", tasks, pool, reads=("xin", "xflag"), writes=("cg", )), )


@triton.constexpr_function
def pairs_layout(num_warps):
    """``BlockedLayout([1, 2], [1, 64], [num_warps, 1], [1, 0])`` of a BF16 GEMV result ``[RP, N]``."""
    return blocked([1, 2], [1, 64], [num_warps, 1], [1, 0])


@triton.constexpr_function
def split_pairs(L, RP, N):
    """The layout of the words ``[RP, N / 2]`` of ``L`` over ``[RP, N]`` reshaped to ``[RP, N / 2, 2]`` and split
    on the last dim: column ``c`` taken as (word ``c // 2``, half ``c % 2``), the half dropped."""
    lin = as_linear(L, [RP, N])
    # Register 0 is the pair's half (split off); past 8 rows (8 waves), rows 8.. take a register too.
    assert lin.reg_bases[:1] == [[0, 1]] and all(b[1] == 0 for b in lin.reg_bases[1:]), lin.reg_bases
    return linear_layout([[b[0], 0] for b in lin.reg_bases[1:]], [[b[0], b[1] // 2] for b in lin.lane_bases],
                         [[b[0], b[1] // 2] for b in lin.warp_bases],
                         [RP, N // 2])


@triton.jit
def bf16_words(out, N: tl.constexpr):
    """The FP32 GEMV result ``out [RP, N]`` rounded to BF16 and packed into words ``[RP, N / 2]`` (element ``2 p`` in
    the low half), with the row and word index tensors, all in the words' layout (a convert to the pairs layout,
    reshape, ``pack_bf16_pairs``)."""
    RP: tl.constexpr = out.shape[0]
    values = convert(out.to(tl.bfloat16), pairs_layout(tlx.num_warps()))
    WL: tl.constexpr = split_pairs(pairs_layout(tlx.num_warps()), RP, N)
    word = pin(tl.reshape(mx.pack_bf16_pairs(tl.reshape(values, [RP, N // 2, 2])), [RP, N // 2]), WL)
    row = pin(tl.arange(0, RP)[:, None] + tl.zeros([RP, N // 2], tl.int32), WL)
    p = pin(tl.arange(0, N // 2)[None, :] + tl.zeros([RP, N // 2], tl.int32), WL)
    return word, row, p


@triton.jit
def pool_stage(mb, task, w, RANK: tl.constexpr):
    """Pool task ``task``: pooled columns ``512 RANK + 16 (task % 32) ..`` of row group ``task // 32``.

    Args:
        w: This rank's pooler rows, BF16 ``[512, 8192]`` (``weights.bf16_tiles``).
    """
    R: tl.constexpr = schedule.rows(mb.plan)
    if R > 8:
        # Past 8 rows: row group ``task // 32``, weight block ``task % 32``; the two groups run on separate
        # tasks, each streaming the same weights (the rows of K sit in LDS, 16 KiB a row: 8 rows at a time).
        group = task // POOL_TASKS
        task = task % POOL_TASKS
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task,
        K=HIDDEN,
        kit0=0,
        KITS=HIDDEN // 32,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    # One wave spins on the group's last row's flags first: the attention tail publishes every row at about the same
    # time.
    if R > 8:
        mb.row(tl.minimum(8 * group + 7, R - 1)).pre_poll("xflag", lanes() % (WORLD * TAIL_TASKS))
        if group == 0:
            _pool_pass(mb, tiles, 0, 8, task, RANK)
        else:
            _pool_pass(mb, tiles, 8, R - 8, task, RANK)
    else:
        mb.row(R - 1).pre_poll("xflag", lanes() % (WORLD * TAIL_TASKS))
        _pool_pass(mb, tiles, 0, R, task, RANK)


@triton.jit
def _pool_pass(mb, tiles, p0: tl.constexpr, n: tl.constexpr, task, RANK: tl.constexpr):
    """Rows ``p0 .. p0 + n - 1`` of pool task ``task``: their whole rows of ``xin`` in LDS times the task's weight
    ``tiles``, BF16, into every rank's ``cg``."""
    x_smem = bf16.load_word_rows(mb.row(p0), "xin", "xflag", WORLD * TAIL_TASKS, HIDDEN, n)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=n)  # FP32 [RP, 16]
    RP: tl.constexpr = out.shape[0]
    word, row, p = bf16_words(out, 16)
    WL: tl.constexpr = split_pairs(pairs_layout(tlx.num_warps()), RP, 16)
    at = mb.row_offset(p0 + row) + RANK * (POOL_ROWS // 2) + task * 8 + p
    for r in tl.static_range(WORLD):
        # The padding rows past n are masked.
        mb.put_peer_pinned("cg", r, at, word, WL, mask=(row < n) & (p >= 0))
