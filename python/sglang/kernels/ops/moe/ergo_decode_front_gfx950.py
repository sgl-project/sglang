"""MoE routing front for batches of 1 to ``max_rows(num_local)`` rows of sigmoid-routed experts on gfx950 (FlyDSL):
router, biased top-k, local ids and the expert sort in one launch, which can also run a shared expert slice's up
projection with ReLU².

For ``T`` rows of bf16 hidden states ``x [T, K]``, the bf16 gate ``[E, K]`` and the fp32 selection bias ``[E]``:

  * logits ``x @ gate.T`` in fp32, not returned (bf16 x bf16 products are exact; only the summation order is this
    kernel's own);
  * scores ``sigmoid(logits)``; a row takes the ``top_k`` experts of ``scores + bias`` in descending order, ties to the
    lower expert id, and weights ``score / sum of the selected scores * routed_scaling_factor`` (the Triton router's
    selection, order and weights);
  * each route's local expert id, ``id - first_local`` for this rank's ``num_local`` experts and -1 for the others;
    rows at or past ``num_valid`` (graph padding) route nowhere: ids -1, weights 0;
  * the routes sorted by local expert in blocks of 16, in ``moe_align_block_size(ids, 16, num_local)``'s format:
    routes to other ranks' experts first, then each local expert's in route order, every group padded to a multiple of
    16 with the route count ``T * top_k``; one expert id a block (-1 for the first group); the padded total.

The router runs as tiles of 16 rows x 16 experts: workgroup (row tile, K split, expert tile) reads the tile's 16
input rows and 16 gate rows over its share of K (gate loads issued first) and sums the products with BF16 MFMAs in 16
consecutive K parts summed in part order (a wave's parts in its own accumulators); the tile's fp32 partials are
written through. The workgroup that arrives last on its row tile's counter sums the tile rows' partials over the K
splits in split order and runs their top-k, a wave a row at a time (the top_k-th largest biased score by a bitwise
threshold search over ballots).
With several row tiles, the routers' local ids are written through and the router that arrives last on the top
counter sorts every route: each group's routes as a bit set (LDS atomic adds of distinct bits), group sizes padded to
16 and their offsets, each route at its group's offset plus the routes of its group before it. Past
``TILE_SORT_ROWS`` rows a router item computes ``wide_e_tiles`` expert tiles (the same chains and sums a tile), each
row tile's router also counts its tile's routes by group and ranks each route in its group (a bit set a group of the
tile), and the last router places each route at its group's offset plus its group's routes in the row tiles before
its own plus its rank: the same outputs, with LDS for one row tile's routes. Each counter is put back to 0 by its last
arrival, so graph replays need no reset, and no workgroup waits on another. Deterministic: no float atomics, fixed
summation orders, counters only order the work.

With a shared expert slice (up weights ``[width, K]``), the launch also computes ``relu2(x @ up.T)``: workgroups after
the router's, each over every row tile, stream the slice's weights while the routing waits on its hand-offs. A shared
item is 16 columns of the slice and one K split, whose sum is stored as a partial and the last split of a column tile to
arrive sums the splits in split order; or, with ``sh_whole`` (the one-row-tile bucket only), 16 columns over every K
split, summed in split order in the workgroup. The sum is rounded to bf16, ReLU² applied in fp32 and rounded to bf16;
both item kinds give the same bits. The routes do not change. A row's summation order is fixed within a row bucket,
so its result does not depend on the rest of the batch there; it is not the same across buckets, as the K split count
changes at 32 rows (``_splits``).

The row limit ``max_rows(num_local)`` is the largest row count (up to ``MAX_ROWS``) whose LDS fits a workgroup's
160 KB: ``MAX_ROWS`` at 32, 64 and 128 local experts.

The row count is a launch argument: a launch of ``T`` rows runs the kernel built for the smallest row bucket
(``row_buckets``) of at least ``T`` rows, with the bucket's LDS and K splits and a grid of ``T``'s row tiles.
``build`` builds every bucket's kernel up front, so no row count builds one when it first runs.

The launch runs ``front_stage`` items, one a workgroup; another kernel can run the same items as a stage of its own
(any item-to-workgroup mapping, 256-thread workgroups included) and gets the same outputs bit for bit.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import sort_capacity
from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import M_SPLIT

MAX_ROWS = M_SPLIT  # rows a launch routes at most: the FlyDSL expert kernels' batches
TOP_K = 8  # routes a row
TILE = 16  # rows and experts of a tile (a 16x16x32 MFMA's output)
NUM_EXPERTS = 256  # routed experts
BLOCK = 16  # routes a sorted block
CM_NT = 2  # nontemporal: the gate is read once a launch
CM_COHERENT = 0x11  # sc0 sc1: partials and ids cross XCDs, which do not share L2
LOG2E = 1.4426950408889634
INT_MIN = -(2**31)
LINE = 32  # int32 words a counter's 128 B line
COUNTER_WORDS = (
    MAX_ROWS // TILE + 1
) * LINE  # the top counter, then the row tiles': zeros between launches
THREADS = 1024  # the launch's workgroup
K_PARTS = 16  # parts of a (row tile, K split)'s K range: MFMA chains summed in part order (FrontConfig default)
LDS_BYTES = 160 * 1024  # a gfx950 workgroup's LDS
LDS_ALIGN = 16
SHARED_LOADS = 8  # 16-byte weight loads a lane a whole shared item keeps in flight (FrontConfig default)
TILE_SORT_ROWS = (
    4 * TILE
)  # buckets of more rows sort by per-row-tile counts and route several expert tiles an item


def wide_e_tiles(rows: int) -> int:
    """Expert tiles a router item computes in a bucket of ``rows`` rows: 1 up to ``TILE_SORT_ROWS``, then 2, and 4
    past 8 row tiles (about one router item a CU)."""
    return 1 if rows <= TILE_SORT_ROWS else 2 if rows <= 8 * TILE else 4


def _rsrc(addr, nbytes):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _i32(v):
    return fx.Int32(v)


def _uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _to_raw(fx.Int32(v))))


def _ballot_count(cond):
    return _i32(fx.ctpop(fx.Int64(rocdl.ballot(T.i64, _to_raw(cond)))))


def _router_sum(t):
    """The eight selected scores summed in the Triton router's order: a lane holds slots 4h .. 4h + 3 and sums
    (s0 + s2) + (s1 + s3), then the two lanes' sums are added."""
    return ((t[0] + t[2]) + (t[1] + t[3])) + ((t[4] + t[6]) + (t[5] + t[7]))


def _lds_layout(rows, num_local, threads=THREADS, k_parts=K_PARTS):
    """Int32 word offset of each LDS array (16 B aligned) of a launch for ``rows`` rows and ``num_local`` local
    experts in workgroups of ``threads`` threads with ``k_parts`` K parts, and the words in all. Past
    ``TILE_SORT_ROWS`` rows the sort's arrays are a row tile's (route bit sets) and the row tiles' group counts."""
    waves = threads // 64
    groups = (
        num_local + 1
    )  # bucket 0: other ranks' experts; bucket e + 1: local expert e
    num_routes = rows * TOP_K
    if rows > TILE_SORT_ROWS:
        tile_routes = TILE * TOP_K
        sort_words = dict(
            lid=tile_routes,  # the row tile's local ids
            gmask=groups
            * (tile_routes // 32),  # per group: the tile's routes as a bit set
            tpre=-(-rows // TILE)
            * groups,  # per row tile and group: the group's routes in the row tiles before it
            cnt=groups,
            tot=groups,
            pre=groups + 1,
        )
    else:
        mask_words = -(-num_routes // 32)
        sort_words = dict(
            lid=num_routes,
            gmask=groups * mask_words,  # per group: its routes as a bit set
            cum=groups
            * mask_words,  # per group: its routes in the words before each word
            cnt=groups,
            pre=groups + 1,
            smap=sort_capacity(num_routes, num_local),
        )
    words = dict(
        red=k_parts
        * 64
        * 4
        * wide_e_tiles(rows),  # the K parts' 16 x 16 partials of each expert tile
        flag=1,
        win=max(
            waves * TOP_K * 3, 64 * 4
        ),  # per wave's row: key, expert, score bits (a whole shared item's sums)
        best=waves * TOP_K * 2,  # per wave's row, in slot order: expert, score bits
        **sort_words,
    )
    offsets = {}
    at = 0
    for name, n in words.items():
        offsets[name] = at
        at += -(-n // (LDS_ALIGN // 4)) * (LDS_ALIGN // 4)
    return offsets, at


def _lds_bytes(rows, num_local, threads=THREADS):
    return 4 * _lds_layout(rows, num_local, threads)[1]


def _rows_within(num_local, lds_bytes):
    """The most rows (up to ``MAX_ROWS``) a launch's LDS holds within ``lds_bytes`` for ``num_local`` local
    experts."""
    rows = MAX_ROWS
    while rows > 0 and _lds_bytes(rows, num_local) > lds_bytes:
        rows -= 1
    return rows


@functools.cache
def max_rows(num_local: int) -> int:
    """The most rows a launch routes for ``num_local`` local experts: up to ``MAX_ROWS``, as long as its LDS fits
    ``LDS_BYTES``."""
    return _rows_within(num_local, LDS_BYTES)


@functools.cache
def row_buckets(num_local: int) -> tuple:
    """The row counts the front's kernels are built for at ``num_local`` local experts: ``TILE`` and its doublings
    below ``max_rows(num_local)``, the most rows whose LDS lets two workgroups share a CU (half of ``LDS_BYTES``), and
    ``max_rows(num_local)``. The first bucket is the only one of a single row tile, and 2 ``TILE`` is a bucket, so a
    bucket's K splits (``_splits``) are those of each of its row counts."""
    limit = max_rows(num_local)
    buckets = {limit, _rows_within(num_local, LDS_BYTES // 2)}
    rows = TILE
    while rows < limit:
        buckets.add(rows)
        rows *= 2
    return tuple(sorted(buckets))


def _bucket(rows: int, num_local: int) -> int:
    """The smallest row bucket of at least ``rows`` rows."""
    return next(b for b in row_buckets(num_local) if b >= rows)


class FrontConfig(NamedTuple):
    """Build parameters of the front's stage: the row bucket, router sizes, routed scale, whether rows past
    ``num_valid`` are padding, the K splits, the shared slice's width (0: none), the workgroup size, whether
    outputs are stored write-through (sc0 sc1: same values, for consumers in other workgroups of the same launch),
    whether a shared slice item covers every K split of its 16 columns (else one K split), the K parts of a (row tile,
    K split) and the 16-byte weight loads a lane a whole shared item keeps in flight.
    A tuple, so FlyDSL's compile cache keys a kernel that closes over it on its values; every build parameter is a
    field, so launches of different values build side by side in one process (FlyDSL refuses a module global that
    changes after a build)."""

    bucket: int
    num_experts: int
    k: int
    top_k: int
    num_local: int
    scale: float
    padded: bool
    splits: int
    sh_n: int
    threads: int = THREADS
    coherent_out: bool = False
    sh_whole: bool = False
    k_parts: int = K_PARTS
    shared_loads: int = SHARED_LOADS


def front_lds_words(cfg: FrontConfig) -> int:
    """Int32 words of LDS the stage takes (16 B aligned); raises ValueError for a configuration the stage does not
    run."""
    waves = cfg.threads // 64
    if (
        cfg.threads % 64
        or cfg.k_parts % waves
        or TILE % waves
        or cfg.threads < cfg.num_local + 2
    ):
        raise ValueError(
            f"the MoE front runs in workgroups of 64 to {64 * min(cfg.k_parts, TILE)} threads, waves dividing "
            f"{cfg.k_parts} K parts and {TILE} tile rows, with more than {cfg.num_local + 1} threads; got {cfg.threads}"
        )
    if cfg.k % (cfg.splits * cfg.k_parts * 32):
        raise ValueError(
            f"the MoE front cuts K into {cfg.splits} splits of {cfg.k_parts} parts of 32-element MFMA steps; got K "
            f"{cfg.k}"
        )
    if cfg.sh_whole and cfg.bucket > TILE:
        raise ValueError(
            f"the MoE front's whole shared items (every K split of 16 columns) hold one row tile's weights, so they "
            f"run at the {TILE}-row bucket only; got bucket {cfg.bucket}"
        )
    return _lds_layout(cfg.bucket, cfg.num_local, cfg.threads, cfg.k_parts)[1]


def _vpw(cfg: FrontConfig) -> int:
    """K parts a wave runs."""
    return cfg.k_parts // (cfg.threads // 64)


def _steps(cfg: FrontConfig) -> int:
    """16x16x32 MFMA steps of a K part."""
    return cfg.k // (cfg.splits * cfg.k_parts) // 32


def _split_loads(cfg: FrontConfig) -> int:
    """16-byte loads a lane takes for one K split of a 16-row operand."""
    return _vpw(cfg) * _steps(cfg)


def _shared_items(cfg: FrontConfig) -> int:
    """Shared slice items: a 16-column tile's, or one per K split of it."""
    return (cfg.sh_n // TILE) * (1 if cfg.sh_whole else cfg.splits)


def _whole_ahead(cfg: FrontConfig) -> int:
    """K splits whose weights a whole shared item keeps in flight: ``cfg.shared_loads`` loads a lane (at least
    one)."""
    return min(max(1, cfg.shared_loads // _split_loads(cfg)), cfg.splits)


def _k0s(cfg: FrontConfig, ks, wave):
    """First K element of each part of K split ``ks`` that wave ``wave`` runs."""
    vpw = _vpw(cfg)
    k_part = cfg.k // (cfg.splits * cfg.k_parts)
    return [ks * (cfg.k // cfg.splits) + (wave * vpw + v) * k_part for v in range(vpw)]


def _operand(rsrc, row0, ld, k0s, steps, lane, cm=0):
    """16 rows of a bf16 MFMA operand from row ``row0`` (leading dimension ``ld`` elements): lane (r16, grp) of a
    part holds K elements k0 + 32 i + 8 grp .. + 8 of row row0 + r16, ``[part][step]`` 16-byte vectors."""
    grp = lane // 16
    r16 = lane % 16
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    rsrc, (row0 + r16) * (ld // 2) + k0 // 2 + grp * 4 + i * 16, vec_width=4, dtype=T.i32,
                    cache_modifier=cm,
                )
            )
            for i in range(steps)
        ]
        for k0 in k0s
    ]  # fmt: skip


def _relu2_bf16(ssum):
    """A lane's 4 fp32 sums rounded to bf16, ReLU² in fp32, rounded to bf16: packed in 2 Int32."""
    vals = []
    for c in range_constexpr(4):
        rv = fx.max(fx.Float32(fx.Float32(ssum[c]).to(fx.BFloat16)), fx.Float32(0.0))
        vals.append(rv * rv)
    return fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)


def _e_tiles(cfg: FrontConfig) -> int:
    """Expert tiles a router item computes."""
    return wide_e_tiles(cfg.bucket)


def _route_items(cfg: FrontConfig, rows):
    """Router items of a launch of ``rows`` rows; the shared slice's items follow them."""
    return ((rows + (TILE - 1)) // TILE) * (
        cfg.splits * (cfg.num_experts // TILE // _e_tiles(cfg))
    )


def _router_coords(cfg: FrontConfig, item):
    """(row tile, K split, first expert tile) of router item ``item``, the expert tiles fastest."""
    groups = cfg.num_experts // TILE // _e_tiles(cfg)
    return (
        (item // groups) // cfg.splits,
        (item // groups) % cfg.splits,
        (item % groups) * _e_tiles(cfg),
    )


def _shared_coords(cfg: FrontConfig, swg):
    """(column tile, first K split) of the ``swg``-th shared item: (K split, column tile) with the column tile fastest,
    or with ``cfg.sh_whole`` a column tile from K split 0."""
    if cfg.sh_whole:
        return swg, _i32(0)
    sh_tiles = cfg.sh_n // TILE
    return swg % sh_tiles, swg // sh_tiles


def _weights(cfg: FrontConfig, item, lane, wave, gate, sh_w, rows, sh_ld):
    """``front_weights`` for the thread of lane ``lane`` of wave ``wave`` (uniform)."""
    steps = _steps(cfg)
    _, ks, et = _router_coords(cfg, item)
    row0 = et * TILE
    r_w = _rsrc(gate, cfg.num_experts * cfg.k * 2)
    ld = _i32(cfg.k)
    if fx.const_expr(cfg.sh_n > 0):
        shared = item >= _route_items(cfg, rows)
        st, sh_ks = _shared_coords(cfg, item - _route_items(cfg, rows))
        ks = shared.select(sh_ks, ks)
        row0 = shared.select(st, et) * TILE
        r_w = _rsrc(
            shared.select(fx.Int64(sh_w), fx.Int64(gate)),
            shared.select(cfg.sh_n * sh_ld * 2, _i32(cfg.num_experts * cfg.k * 2)),
        )
        ld = shared.select(sh_ld, ld)
    return _operand(r_w, row0, ld, _k0s(cfg, ks, wave), steps, lane, CM_NT)


def front_weights(cfg: FrontConfig, item, tid, gate, sh_w, rows, sh_ld):
    """The weight loads ``front_stage`` issues first for item ``item`` (a router item's, a shared item's; a whole
    shared item's first K split), issued and not waited for: ``[part][step]`` vectors, the same shape for every item.
    ``front_stage`` issues these same loads itself when it is not given them. A kernel that issues them before the
    item's input is ready passes them to ``front_stage`` as ``weights``."""
    return _weights(cfg, item, tid % 64, _uniform(tid // 64), gate, sh_w, rows, sh_ld)


def front_x(cfg: FrontConfig, ks, tid, x, rows):
    """The input operand of row tile 0 for the router items and the one-split shared items of K split ``ks``, loaded:
    ``[part][step]`` vectors over the K parts of thread ``tid``'s wave (rows past ``rows`` read as zeros). A kernel
    running several such items passes it to each ``front_stage`` as ``x_vals``; ``x`` is read as by the stage (see
    ``front_stage``'s input contract)."""
    steps = _steps(cfg)
    r_x = _rsrc(x, rows * (cfg.k * 2))  # rows past the batch read as zeros
    return _operand(r_x, 0, cfg.k, _k0s(cfg, ks, _uniform(tid // 64)), steps, tid % 64)


def front_items(cfg: FrontConfig, rows, sh_rows):
    """Items of a launch of ``rows`` rows: the router's, then with ``sh_rows`` > 0 the shared slice's."""
    return _route_items(cfg, rows) + (sh_rows > 0).select(
        _i32(_shared_items(cfg)), _i32(0)
    )


def _chains(a, b):
    """Per K part, the chain of 16x16x32 BF16 MFMAs from zero over its steps (A operands ``a[part][step]``)."""
    accs = []
    for ap, bp in zip(a, b):
        acc = fx.full(4, 0.0, fx.Float32)
        for av, bv in zip(ap, bp):
            acc = fx.Vector(
                rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4,
                    [
                        _to_raw(av.bitcast(fx.BFloat16)),
                        _to_raw(bv.bitcast(fx.BFloat16)),
                        _to_raw(acc),
                        0,
                        0,
                        0,
                    ],
                )
            )
        accs.append(acc)
    return accs


def _part_sum(red, lane, k_parts):
    """Lane ``lane``'s 4 values of the ``k_parts`` K parts' partials in LDS, summed in part order."""
    tot = fx.Vector(
        fx.ptr_load(red + lane * 4, result_type=fx.Vector.make_type(4, fx.Int32))
    ).bitcast(fx.Float32)
    for p in range_constexpr(1, k_parts):
        tot = tot + fx.Vector(
            fx.ptr_load(
                red + (p * 64 + lane) * 4, result_type=fx.Vector.make_type(4, fx.Int32)
            )
        ).bitcast(fx.Float32)
    return tot


def _wide(cfg: FrontConfig) -> bool:
    """Whether the launch sorts by per-row-tile counts (``_tile_ranks`` and ``_sort_tiles``)."""
    return cfg.bucket > TILE_SORT_ROWS


def _sort_ws(cfg: FrontConfig, partial, rows):
    """Address of the per-row-tile sort's workspace, after the router partials in the ``partial`` buffer: the row
    tiles' group counts ``[bucket // TILE][groups]``, then each route's rank in its group within its row tile."""
    r_tiles = (rows + (TILE - 1)) // TILE
    return partial + fx.Int64(r_tiles * (cfg.splits * TILE * cfg.num_experts * 4))


def sort_ws_words(bucket: int, num_local: int, rows: int) -> int:
    """Int32 words of that workspace for a launch of ``rows`` rows."""
    return -(-bucket // TILE) * (num_local + 1) + rows * TOP_K


def _offsets(cfg: FrontConfig):
    """Int32 word offset of each of the stage's LDS arrays."""
    return _lds_layout(cfg.bucket, cfg.num_local, cfg.threads, cfg.k_parts)[0]


def _out_cm(cfg: FrontConfig):
    """Cache modifier of the stage's output stores: write-through with ``cfg.coherent_out``."""
    return CM_COHERENT if cfg.coherent_out else 0


def _stash_parts(red, accs, wave, lane):
    """A wave's K part sums (``accs``, its parts in order) into the LDS partials at ``red``: part p, lane l's 4 values
    at words (p * 64 + l) * 4."""
    for v in range_constexpr(len(accs)):
        fx.ptr_store(
            accs[v].bitcast(fx.Int32), red + ((wave * len(accs) + v) * 64 + lane) * 4
        )


@flyc.jit
def _arrive(tid, flag, at, n):
    """The workgroup's arrival on the int32 counter at address ``at`` (``n`` arrivals a round), once its stores are
    complete (``s_waitcnt`` 0: with write-through stores, the release): the LDS ``flag`` word says whether it arrived
    last, and the last arrival puts the counter back to 0."""
    rocdl.s_waitcnt(0)
    gpu.barrier()
    if tid == 0:
        prev = _i32(comm.atomic_add_agent(at, 1))
        last = prev == _i32(n - 1)
        flag[0] = last.select(_i32(1), _i32(0))
        if last:
            comm.atomic_add_agent(at, _i32(0) - n)
    gpu.barrier()


@flyc.jit
def _shared_whole_item(
    cfg, item, tid, lane, wave, grp, r16, lds, x, gate, sh_w, sh_out, rows, sh_rows, sh_ld, on_shared_tile, weights
):  # fmt: skip
    """A whole shared item: 16 columns over every K split of the only row tile. The workgroup sums the splits itself
    (no partials), in split order, keeping ``_whole_ahead`` splits' weights in flight; the running sum of the splits so
    far stays in LDS."""
    k, splits, sh_n = cfg.k, cfg.splits, cfg.sh_n
    steps = _steps(cfg)
    offsets = _offsets(cfg)
    red = lds + _i32(offsets["red"])
    r_sw = _rsrc(sh_w, sh_n * sh_ld * 2)
    r_x = _rsrc(x, rows * (k * 2))  # rows past the batch read as zeros
    r_so = _rsrc(sh_out, sh_rows * (sh_n * 2))
    st, _ = _shared_coords(cfg, item - _route_items(cfg, rows))
    w_col = st * TILE + grp * 4
    ssum_at = lds + _i32(
        offsets["win"]
    )  # the router's winner words, unused by a shared item
    ahead = _whole_ahead(cfg)
    w_in = {}
    for ks in range_constexpr(ahead):
        if fx.const_expr(ks == 0):
            w_in[ks] = (
                weights if weights is not None
                else _weights(cfg, item, lane, wave, gate, sh_w, rows, sh_ld)
            )  # fmt: skip
        else:
            w_in[ks] = _operand(
                r_sw, st * TILE, sh_ld, _k0s(cfg, ks, wave), steps, lane, CM_NT
            )
    x_in = _operand(r_x, 0, k, _k0s(cfg, 0, wave), steps, lane)
    for ks in range_constexpr(splits):
        if fx.const_expr(ks + ahead < splits):
            w_in[ks + ahead] = _operand(
                r_sw, st * TILE, sh_ld, _k0s(cfg, ks + ahead, wave), steps, lane, CM_NT
            )
        if fx.const_expr(ks + 1 < splits):
            x_next = _operand(r_x, 0, k, _k0s(cfg, ks + 1, wave), steps, lane)
        saccs = _chains(w_in.pop(ks), x_in)
        gpu.barrier()  # the previous split's sums are read
        _stash_parts(red, saccs, wave, lane)
        gpu.barrier()
        if tid < 64:
            wtot = _part_sum(red, tid, cfg.k_parts)
            if fx.const_expr(ks > 0):
                wtot = (
                    fx.Vector(
                        fx.ptr_load(
                            ssum_at + tid * 4,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    ).bitcast(fx.Float32)
                    + wtot
                )
            if fx.const_expr(ks + 1 < splits):
                fx.ptr_store(wtot.bitcast(fx.Int32), ssum_at + tid * 4)
            else:
                bo.buffer_store(
                    _relu2_bf16(wtot),
                    r_so,
                    (r16 * sh_n + w_col) // 2,
                    mask=r16 < sh_rows,
                    cache_modifier=_out_cm(cfg),
                )
        if fx.const_expr(ks + 1 < splits):
            x_in = x_next
    if fx.const_expr(on_shared_tile is not None):
        rocdl.s_waitcnt(0)
        gpu.barrier()
        on_shared_tile(st)


@flyc.jit
def _shared_split_item(
    cfg, item, tid, lane, wave, grp, r16, lds, x, gate, sh_w, sh_part, sh_counter, sh_out, rows, sh_rows, sh_ld,
    on_shared_tile, weights, x_vals,
):  # fmt: skip
    """A one-split shared item: (K split, 16 columns), its weights in registers over the row tiles; the split's sum
    is stored as its partial, and the last split of the column tile to arrive sums the splits in order, a row tile a
    wave (release / acquire as the router's). The MFMA leaves column st * 16 + 4 grp + c, row rt * 16 + r16 in element
    c."""
    k, splits, sh_n = cfg.k, cfg.splits, cfg.sh_n
    waves = cfg.threads // 64
    steps = _steps(cfg)
    offsets = _offsets(cfg)
    r_tiles = (rows + (TILE - 1)) // TILE
    red = lds + _i32(offsets["red"])
    flag = lds + _i32(offsets["flag"])
    r_x = _rsrc(x, rows * (k * 2))  # rows past the batch read as zeros
    r_so = _rsrc(sh_out, sh_rows * (sh_n * 2))
    st, ks = _shared_coords(cfg, item - _route_items(cfg, rows))
    r_sp = _rsrc(sh_part, r_tiles * (splits * TILE * sh_n * 4))
    k0s = _k0s(cfg, ks, wave)
    sw = (
        weights
        if weights is not None
        else _weights(cfg, item, lane, wave, gate, sh_w, rows, sh_ld)
    )
    for rt in range(0, r_tiles, 1):
        sx = (
            x_vals
            if x_vals is not None
            else _operand(r_x, rt * TILE, k, k0s, steps, lane)
        )
        saccs = _chains(sw, sx)
        gpu.barrier()  # the previous row tile's sums are read
        _stash_parts(red, saccs, wave, lane)
        gpu.barrier()
        if tid < 64:
            stot = _part_sum(red, tid, cfg.k_parts)
            if rt * TILE + r16 < sh_rows:
                at = ((rt * splits + ks) * TILE + r16) * sh_n + st * TILE + grp * 4
                bo.buffer_store(
                    stot.bitcast(fx.Int32), r_sp, at, cache_modifier=CM_COHERENT
                )
    _arrive(tid, flag, sh_counter + fx.Int64(st) * 4, splits)
    col = st * TILE + grp * 4
    if flag[0] != _i32(0):
        for rt in range(wave, r_tiles, waves):
            row = rt * TILE + r16
            sparts = [
                fx.Vector(
                    bo.buffer_load(
                        r_sp, ((rt * splits + s) * TILE + r16) * sh_n + col, vec_width=4, dtype=T.f32,
                        cache_modifier=CM_COHERENT,
                    )
                )
                for s in range(splits)
            ]  # fmt: skip
            ssum = sparts[0]
            for s in range_constexpr(1, splits):
                ssum = ssum + sparts[s]
            bo.buffer_store(
                _relu2_bf16(ssum),
                r_so,
                (row * sh_n + col) // 2,
                mask=row < sh_rows,
                cache_modifier=_out_cm(cfg),
            )
        if fx.const_expr(on_shared_tile is not None):
            rocdl.s_waitcnt(0)
            gpu.barrier()
            on_shared_tile(st)


@flyc.jit
def _router_partials(
    cfg, item, tid, lane, wave, grp, r16, lds, x, gate, sh_w, partial, counter, rows, sh_ld, weights, x_vals
):  # fmt: skip
    """A router item's logit partials: (row tile, K split, expert tile) stored write-through, then its arrival on the
    row tile's counter; the LDS flag word says whether this item arrived last (and so routes the tile). Lane (r16, grp)
    of a part holds K elements k0 + 32 i + 8 grp .. + 8 of gate row et * 16 + r16 and of input row rt * 16 + r16; the
    MFMA leaves expert et * 16 + 4 grp + c, row rt * 16 + r16 in element c. Gate loads first. The write-through
    partial stores, complete before the arrival (s_waitcnt), are the release."""
    num_experts, k, splits = cfg.num_experts, cfg.k, cfg.splits
    steps = _steps(cfg)
    offsets = _offsets(cfg)
    r_tiles = (rows + (TILE - 1)) // TILE
    red = lds + _i32(offsets["red"])
    flag = lds + _i32(offsets["flag"])
    rt, ks, et = _router_coords(cfg, item)
    r_x = _rsrc(x, rows * (k * 2))  # rows past the batch read as zeros
    r_p = _rsrc(partial, r_tiles * (splits * TILE * num_experts * 4))
    k0s = _k0s(cfg, ks, wave)
    gw = (
        weights
        if weights is not None
        else _weights(cfg, item, lane, wave, gate, sh_w, rows, sh_ld)
    )
    xw = x_vals if x_vals is not None else _operand(r_x, rt * TILE, k, k0s, steps, lane)
    ets = _e_tiles(cfg)
    if fx.const_expr(ets == 1):
        accs = _chains(gw, xw)
        _stash_parts(red, accs, wave, lane)
        gpu.barrier()
        if tid < 64:
            tot = _part_sum(red, tid, cfg.k_parts)
            if rt * TILE + r16 < rows:
                at = (
                    ((rt * splits + ks) * TILE + r16) * num_experts
                    + et * TILE
                    + grp * 4
                )
                bo.buffer_store(
                    tot.bitcast(fx.Int32), r_p, at, cache_modifier=CM_COHERENT
                )
    else:
        # the item's other expert tiles' gate loads, issued before the first tile's MFMAs; wave e sums tile et + e
        gws = [gw] + [
            _operand(
                _rsrc(gate, num_experts * k * 2),
                (et + e) * TILE,
                _i32(k),
                k0s,
                steps,
                lane,
                CM_NT,
            )
            for e in range(1, ets)
        ]
        for e in range_constexpr(ets):
            _stash_parts(
                red + _i32(e * cfg.k_parts * 64 * 4), _chains(gws[e], xw), wave, lane
            )
        gpu.barrier()
        if tid < 64 * ets:
            e = tid // 64
            tot = _part_sum(red + e * (cfg.k_parts * 64 * 4), tid % 64, cfg.k_parts)
            if rt * TILE + r16 < rows:
                at = (
                    ((rt * splits + ks) * TILE + r16) * num_experts
                    + (et + e) * TILE
                    + grp * 4
                )
                bo.buffer_store(
                    tot.bitcast(fx.Int32), r_p, at, cache_modifier=CM_COHERENT
                )
    _arrive(
        tid,
        flag,
        counter + fx.Int64((rt + 1) * LINE) * 4,
        splits * (num_experts // TILE // ets),
    )


@flyc.jit
def _route_tile(
    cfg, rt, lane, wave, lds, bias, valid, partial, ids_out, w_out, first_local, rows
):
    """The top-k of row tile ``rt``'s rows, by the tile's last router item: the logits are the K splits' partials
    (read with sc0 sc1 loads, the acquire) summed in split order; wave w routes tile rows w, w + waves, ... Each row's
    local ids go to LDS and, with its weights, to the outputs; rows at or past the valid count route nowhere."""
    num_experts, top_k, num_local, splits = (
        cfg.num_experts,
        cfg.top_k,
        cfg.num_local,
        cfg.splits,
    )
    waves = cfg.threads // 64
    rpw = TILE // waves  # tile rows a wave routes
    per_lane = num_experts // 64  # experts a lane holds in the top-k
    offsets = _offsets(cfg)
    num_routes = rows * top_k
    r_tiles = (rows + (TILE - 1)) // TILE
    lid = lds + _i32(offsets["lid"])
    win = lds + _i32(offsets["win"])
    best = lds + _i32(offsets["best"])
    ids_cm = (
        CM_COHERENT if cfg.bucket > TILE or cfg.coherent_out else 0
    )  # write-through when another workgroup sorts
    r_p = _rsrc(partial, r_tiles * (splits * TILE * num_experts * 4))
    r_b = _rsrc(bias, num_experts * 4)
    r_ids = _rsrc(ids_out, num_routes * 4)
    r_w = _rsrc(w_out, num_routes * 4)
    n_valid = rows
    if fx.const_expr(cfg.padded):
        r_v = _rsrc(valid, 4)
        n_valid = fx.min(
            _i32(
                bo.buffer_load(r_v, _i32(0), vec_width=1, dtype=T.i32, is_scalar=True)
            ),
            n_valid,
        )
    # lane l holds experts l + 64 j, expert order = (j, lane)
    slot0 = wave * top_k
    bias_l = [
        fx.Float32(bo.buffer_load(r_b, lane + 64 * j, vec_width=1, dtype=T.f32))
        for j in range(per_lane)
    ]
    parts = [
        [
            [
                fx.Float32(
                    bo.buffer_load(
                        r_p, ((rt * splits + s) * TILE + wave + rr * waves) * num_experts + lane + 64 * j,
                        vec_width=1, dtype=T.f32, cache_modifier=CM_COHERENT,
                    )
                )
                for j in range(per_lane)
            ]
            for s in range(splits)
        ]
        for rr in range(rpw)
    ]  # fmt: skip
    # the logits of the wave's rows: the K splits' partials summed in split order
    lgss = []
    for rr in range_constexpr(rpw):
        lgs = []
        for j in range_constexpr(per_lane):
            lg = parts[rr][0][j]
            for s in range_constexpr(1, splits):
                lg = lg + parts[rr][s][j]
            lgs.append(lg)
        lgss.append(lgs)
    lt_mask = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
    for rr in range_constexpr(rpw):
        r = rt * TILE + wave + rr * waves
        lgs = lgss[rr]
        if r < n_valid:
            keys = []
            scores = []
            for j in range_constexpr(per_lane):
                sc = fx.Float32(1.0) / (
                    fx.Float32(1.0)
                    + fx.Float32(
                        rocdl.exp2(T.f32, _to_raw(lgs[j] * fx.Float32(-LOG2E)))
                    )
                )
                b = sc + bias_l[j]
                b = (b == b).select(b, fx.Float32(-1e30))
                bits = b.bitcast(fx.Int32)
                # signed-int order equal to the float order
                keys.append(bits ^ ((bits >> 31) & _i32(0x7FFFFFFF)))
                scores.append(sc)
            # The top_k-th largest key: the largest t with at least top_k keys >= t, bit by bit (t unsigned,
            # compared as t ^ INT_MIN on the signed keys).
            t = _i32(0)
            for bit in range_constexpr(31, -1, -1):
                cand = t | _i32(INT_MIN if bit == 31 else 1 << bit)
                cs = cand ^ _i32(INT_MIN)
                n_ge = _ballot_count(keys[0] >= cs)
                for j in range_constexpr(1, per_lane):
                    n_ge = n_ge + _ballot_count(keys[j] >= cs)
                t = (n_ge >= _i32(top_k)).select(cand, t)
            ts = t ^ _i32(INT_MIN)
            n_gt = _i32(0)
            for j in range_constexpr(per_lane):
                n_gt = n_gt + _ballot_count(keys[j] > ts)
            need = _i32(top_k) - n_gt
            # keys above the threshold, then the lowest-id ties; compacted in expert order
            ties_before = _i32(0)
            taken_before = _i32(0)
            for j in range_constexpr(per_lane):
                eq = keys[j] == ts
                eq_mask = fx.Int64(rocdl.ballot(T.i64, _to_raw(eq)))
                tie_rank = ties_before + _i32(fx.ctpop(eq_mask & lt_mask))
                sel = (keys[j] > ts) | (eq & (tie_rank < need))
                sel_mask = fx.Int64(rocdl.ballot(T.i64, _to_raw(sel)))
                pos = taken_before + _i32(fx.ctpop(sel_mask & lt_mask))
                if sel:
                    at = (slot0 + pos) * 3
                    win[at] = keys[j]
                    win[at + 1] = lane + 64 * j
                    win[at + 2] = scores[j].bitcast(fx.Int32)
                ties_before = ties_before + _i32(fx.ctpop(eq_mask))
                taken_before = taken_before + _i32(fx.ctpop(sel_mask))
        gpu.barrier()
        if r < n_valid:
            # Slot of winner q: the winners ahead of it (larger key, or equal key and lower id).
            if lane < top_k:
                kq = win[(slot0 + lane) * 3]
                eq_id = win[(slot0 + lane) * 3 + 1]
                rank = _i32(0)
                for p in range_constexpr(top_k):
                    kp = win[(slot0 + p) * 3]
                    ep = win[(slot0 + p) * 3 + 1]
                    ahead = (kp > kq) | ((kp == kq) & (ep < eq_id))
                    rank = rank + ahead.select(_i32(1), _i32(0))
                best[(slot0 + rank) * 2] = eq_id
                best[(slot0 + rank) * 2 + 1] = win[(slot0 + lane) * 3 + 2]
        gpu.barrier()
        if (lane < top_k) & (r < rows):
            # padding rows (at or past n_valid): id -1, weight 0
            route = r * top_k + lane
            ok = r < n_valid
            total = _router_sum(
                [best[(slot0 + p) * 2 + 1].bitcast(fx.Float32) for p in range(top_k)]
            )
            norm = (total > fx.Float32(0.0)).select(total, fx.Float32(1.0))
            w = (
                best[(slot0 + lane) * 2 + 1].bitcast(fx.Float32)
                / norm
                * fx.Float32(cfg.scale)
            )
            loc = best[(slot0 + lane) * 2] - first_local
            loc = (ok & (loc >= _i32(0)) & (loc < _i32(num_local))).select(
                loc, _i32(-1)
            )
            if fx.const_expr(_wide(cfg)):
                lid[route - rt * (TILE * top_k)] = loc
            else:
                lid[route] = loc
            bo.buffer_store(loc, r_ids, route, cache_modifier=ids_cm)
            bo.buffer_store(
                ok.select(w, fx.Float32(0.0)), r_w, route, cache_modifier=_out_cm(cfg)
            )


@flyc.jit
def _tile_ranks(cfg, rt, tid, lds, partial, rows):
    """Row tile ``rt``'s routes counted by group, by the tile's router after its top-k: the group counts and each
    route's rank among its group's routes of the tile (in route order) stored write-through to the sort's workspace
    (``_sort_ws``), from the tile's routes as a bit set a group (LDS atomic adds of distinct bits)."""
    top_k, num_local, threads = cfg.top_k, cfg.num_local, cfg.threads
    groups = num_local + 1
    tile_routes = TILE * top_k
    mask_words = tile_routes // 32
    offsets = _offsets(cfg)
    num_routes = rows * top_k
    lid = lds + _i32(offsets["lid"])
    gmask = lds + _i32(offsets["gmask"])
    gmask_base = fx.Int64(fx.ptrtoint(gmask))
    n_tile = fx.min(
        _i32(tile_routes), _i32(num_routes) - rt * tile_routes
    )  # the tile's routes
    cnt_words = -(-cfg.bucket // TILE) * groups
    r_ws = _rsrc(_sort_ws(cfg, partial, rows), (cnt_words + num_routes) * 4)
    for p in range(tid, _i32(groups * mask_words), _i32(threads)):
        gmask[p] = _i32(0)
    gpu.barrier()  # also: the tile's local ids are in LDS
    for p in range(tid, n_tile, _i32(threads)):
        word = gmask_base + fx.Int64((lid[p] + 1) * mask_words + p // 32) * 4
        comm.atomic_add_workgroup(word, _i32(1) << (p % 32))
    gpu.barrier()
    if tid < groups:
        c = _i32(0)
        for mw in range_constexpr(mask_words):
            c = c + _i32(fx.ctpop(gmask[tid * mask_words + mw]))
        bo.buffer_store(c, r_ws, rt * groups + tid, cache_modifier=CM_COHERENT)
    for p in range(tid, n_tile, _i32(threads)):
        g = lid[p] + 1
        w = p // 32
        rank = _i32(fx.ctpop(gmask[g * mask_words + w] & ((_i32(1) << (p % 32)) - 1)))
        for mw in range_constexpr(mask_words - 1):
            rank = rank + (_i32(mw) < w).select(
                _i32(fx.ctpop(gmask[g * mask_words + mw])), _i32(0)
            )
        bo.buffer_store(
            rank, r_ws, cnt_words + rt * tile_routes + p, cache_modifier=CM_COHERENT
        )


@flyc.jit
def _sort_tiles(
    cfg, tid, lds, counter, partial, ids_out, sids, eids, npost, rows, cap, on_sorted
):
    """The sort by the router that arrives last on the top counter (after its tile's write-through ranks, the
    release; it reads the workspace and the ids with sc0 sc1 loads): each group's routes in the row tiles before each
    tile (from the tiles' counts), group sizes padded to 16 and their offsets, each route at its group's offset plus
    its group's routes in the tiles before its own plus its rank in its tile. The same outputs as ``_sort``."""
    top_k, num_local, threads = cfg.top_k, cfg.num_local, cfg.threads
    groups = num_local + 1
    tile_routes = TILE * top_k
    out_cm = _out_cm(cfg)
    offsets = _offsets(cfg)
    num_routes = rows * top_k
    r_tiles = (rows + (TILE - 1)) // TILE
    cnt_words = -(-cfg.bucket // TILE) * groups
    flag = lds + _i32(offsets["flag"])
    tpre = lds + _i32(offsets["tpre"])
    cnt = lds + _i32(offsets["cnt"])
    tot = lds + _i32(offsets["tot"])
    pre = lds + _i32(offsets["pre"])
    per_thread = -(-(cfg.bucket * top_k) // threads)  # routes a thread places
    spans = [
        1 << i for i in reversed(range(groups.bit_length()))
    ]  # the binary search's steps over groups + 1
    _arrive(tid, flag, counter, r_tiles)
    if flag[0] != _i32(0):
        r_ws = _rsrc(_sort_ws(cfg, partial, rows), (cnt_words + num_routes) * 4)
        r_ids = _rsrc(ids_out, num_routes * 4)
        # the thread's routes' groups and ranks, loaded first (routes past the batch read as zeros)
        groups_of = [
            _i32(
                bo.buffer_load(
                    r_ids,
                    tid + j * threads,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_COHERENT,
                )
            )
            + 1
            for j in range(per_thread)
        ]
        ranks_of = [
            _i32(bo.buffer_load(r_ws, cnt_words + tid + j * threads, vec_width=1, dtype=T.i32,
                                cache_modifier=CM_COHERENT))
            for j in range(per_thread)
        ]  # fmt: skip
        for p in range(tid, r_tiles * groups, _i32(threads)):
            tpre[p] = _i32(
                bo.buffer_load(
                    r_ws, p, vec_width=1, dtype=T.i32, cache_modifier=CM_COHERENT
                )
            )
        gpu.barrier()
        if tid < groups:
            c = _i32(0)
            for t in range(0, r_tiles, 1):
                v = tpre[t * groups + tid]
                tpre[t * groups + tid] = c
                c = c + v
            tot[tid] = c
            cnt[tid] = (c + (BLOCK - 1)) // BLOCK * BLOCK
        gpu.barrier()
        if tid <= groups:
            off = _i32(0)
            for g in range_constexpr(groups):
                off = off + (tid > _i32(g)).select(cnt[g], _i32(0))
            pre[tid] = off
        gpu.barrier()
        r_sid = _rsrc(sids, cap * 4)
        for j in range_constexpr(per_thread):
            p = tid + j * threads
            if p < num_routes:
                g = groups_of[j]
                at = pre[g] + tpre[(p // tile_routes) * groups + g] + ranks_of[j]
                bo.buffer_store(p, r_sid, at, cache_modifier=out_cm)
        total = pre[groups]
        if tid < groups:
            for at in range(pre[tid] + tot[tid], pre[tid + 1], 1):
                bo.buffer_store(_i32(num_routes), r_sid, at, cache_modifier=out_cm)
        r_eid = _rsrc(eids, ((cap + (BLOCK - 1)) // BLOCK) * 4)
        for blk in range(tid, total // BLOCK, _i32(threads)):
            # the block's group: the last g with pre[g] <= its first slot (binary search over groups + 1 offsets)
            lo = _i32(0)
            for span in spans:
                mid = fx.min(lo + span, _i32(groups))
                lo = (pre[mid] <= blk * BLOCK).select(mid, lo)
            bo.buffer_store(lo - 1, r_eid, blk, cache_modifier=out_cm)
        for at in range(total + tid, cap, _i32(threads)):
            bo.buffer_store(_i32(num_routes), r_sid, at, cache_modifier=out_cm)
        if tid == 0:
            bo.buffer_store(total, _rsrc(npost, 4), _i32(0), cache_modifier=out_cm)
        if fx.const_expr(on_sorted is not None):
            rocdl.s_waitcnt(0)
            gpu.barrier()
            on_sorted()


@flyc.jit
def _sort(cfg, tid, lds, counter, ids_out, sids, eids, npost, rows, cap, on_sorted):
    """The sort, by the router of the only row tile, or with several row tiles by the last row tile's router (its
    arrival on the top counter after its write-through ids stores, the release; it then reads every route's id with
    sc0 sc1 loads): each group's routes as a bit set (LDS atomic adds of distinct bits), group sizes padded to 16 and
    their offsets, each route at its group's offset plus the routes of its group before it."""
    top_k, num_local, threads = cfg.top_k, cfg.num_local, cfg.threads
    groups = (
        num_local + 1
    )  # bucket 0: other ranks' experts; bucket e + 1: local expert e
    mask_words = -(
        -(cfg.bucket * top_k) // 32
    )  # words of a group's bit set: one bit a route of the bucket
    out_cm = _out_cm(cfg)
    offsets = _offsets(cfg)
    num_routes = rows * top_k
    r_tiles = (rows + (TILE - 1)) // TILE
    flag = lds + _i32(offsets["flag"])
    lid = lds + _i32(offsets["lid"])
    if fx.const_expr(
        cfg.bucket > TILE
    ):  # every row count of a bucket past the first spans several row tiles
        r_ids = _rsrc(ids_out, num_routes * 4)
        _arrive(tid, flag, counter, r_tiles)
        if flag[0] != _i32(0):
            for p in range(tid, num_routes, _i32(threads)):
                lid[p] = _i32(
                    bo.buffer_load(
                        r_ids, p, vec_width=1, dtype=T.i32, cache_modifier=CM_COHERENT
                    )
                )
    if flag[0] != _i32(0):
        gmask = lds + _i32(offsets["gmask"])
        cum = lds + _i32(offsets["cum"])
        cnt = lds + _i32(offsets["cnt"])
        pre = lds + _i32(offsets["pre"])
        smap = lds + _i32(offsets["smap"])
        gmask_base = fx.Int64(fx.ptrtoint(gmask))
        for p in range(tid, _i32(groups * mask_words), _i32(threads)):
            gmask[p] = _i32(0)
        for p in range(tid, cap, _i32(threads)):
            smap[p] = num_routes
        gpu.barrier()
        for p in range(tid, num_routes, _i32(threads)):
            word = gmask_base + fx.Int64((lid[p] + 1) * mask_words + p // 32) * 4
            comm.atomic_add_workgroup(word, _i32(1) << (p % 32))
        gpu.barrier()
        if tid < groups:
            c = _i32(0)
            for mw in range_constexpr(mask_words):
                cum[tid * mask_words + mw] = c
                c = c + _i32(fx.ctpop(gmask[tid * mask_words + mw]))
            cnt[tid] = (c + (BLOCK - 1)) // BLOCK * BLOCK
        gpu.barrier()
        if tid <= groups:
            off = _i32(0)
            for g in range_constexpr(groups):
                off = off + (tid > _i32(g)).select(cnt[g], _i32(0))
            pre[tid] = off
        gpu.barrier()
        for p in range(tid, num_routes, _i32(threads)):
            g = lid[p] + 1
            at = g * mask_words + p // 32
            smap[
                pre[g]
                + cum[at]
                + _i32(fx.ctpop(gmask[at] & ((_i32(1) << (p % 32)) - 1)))
            ] = p
        if tid < groups:
            r_eid = _rsrc(eids, ((cap + (BLOCK - 1)) // BLOCK) * 4)
            for blk in range(pre[tid] // BLOCK, pre[tid + 1] // BLOCK, 1):
                bo.buffer_store(tid - 1, r_eid, blk, cache_modifier=out_cm)
        total = pre[groups]
        gpu.barrier()
        r_sid = _rsrc(sids, cap * 4)
        for p in range(tid, cap, _i32(threads)):
            bo.buffer_store(smap[p], r_sid, p, cache_modifier=out_cm)
        if tid == 0:
            bo.buffer_store(total, _rsrc(npost, 4), _i32(0), cache_modifier=out_cm)
        if fx.const_expr(on_sorted is not None):
            rocdl.s_waitcnt(0)
            gpu.barrier()
            on_sorted()


@flyc.jit
def front_stage(
    cfg, item, tid, lds, x, gate, bias, valid, partial, counter, ids_out, w_out, sids, eids, npost, sh_w, sh_part,
    sh_counter, sh_out, first_local, rows, cap, sh_rows, sh_ld, on_sorted=None, on_shared_tile=None, weights=None,
    x_vals=None,
):  # fmt: skip
    """Item ``item`` (uniform in the workgroup) of a launch of the front, by thread ``tid`` of a workgroup of
    ``cfg.threads``, with ``front_lds_words(cfg)`` words of LDS at ``lds``. Addresses as in ``ergo_decode_front``: x
    [rows, K] bf16, gate, bias, valid (int32 scalar, with ``cfg.padded``), partial and counter (and the shared
    slice's) workspace, and the outputs.

    Items: the router's (row tile, K split, expert tile), the expert tile fastest, then the shared slice's (K split, 16
    columns of the slice), the column tile fastest, or with ``cfg.sh_whole`` one a 16-column tile (``front_items``). An
    item never waits on another: the last of a row tile's router items to arrive sums the tile's partials over the K
    splits in order and routes its rows (top-k, weights, local ids); with several row tiles the last row tile's router
    sorts every route; the last of a column tile's one-split shared items sums the splits in order and writes the tile's
    ReLU² columns. So any mapping of items to workgroups works, provided every item of a launch runs once (the counters
    then return to 0). A workgroup that runs several items needs a workgroup barrier between them; the LDS holds nothing
    from one item to the next.

    The K range of a (row tile, K split) is cut into ``cfg.k_parts`` parts, each a chain of MFMAs from zero, summed in
    part order; a wave runs consecutive parts, and routes tile rows in turn. No sum's order depends on the workgroup
    size, so every size gives the same bits.

    Input contract for producers in the same launch: ``x`` and ``bias`` are read with plain vector loads (through the
    CU's L1 and the XCD's L2) and ``valid`` with a scalar load (through the scalar cache); none of these caches is
    coherent across workgroups or XCDs, and the stage invalidates none of them. A caller whose launch writes ``x``,
    ``bias`` or ``valid`` before running front items must have the producer's stores visible at agent scope (written
    through with sc0 sc1, or released) and, once it has observed that, acquire before calling the stage:
    ``buffer_inv sc0 sc1``, and also ``s_dcache_inv`` for a ``valid`` written in the launch. The weights (``gate``, the
    shared slice) are read nontemporal and must not change during the launch. The partials, ids and counters are the
    stage's own hand-offs and need nothing from the caller.

    ``on_sorted()`` runs in the workgroup that sorted the routes, every thread, after its outputs and every row's
    ids and weights are stored (``s_waitcnt`` 0 and a barrier); ``on_shared_tile(st)`` likewise in the workgroup
    that wrote the shared slice's column tile ``st``. ``weights``: the item's first weight loads from
    ``front_weights`` (a router item's gate tile, a one-split shared item's weights, a whole shared item's first K
    split), issued earlier by the caller; without them the item issues the same loads itself first. ``x_vals``: the
    input operand from ``front_x`` for the item's K split (row tile 0's rows over the K parts of this thread's wave),
    loaded by the caller; used by router items and one-split shared items, at the one-row-tile bucket only (a whole
    shared item loads its own input over every K split)."""
    assert x_vals is None or cfg.bucket <= TILE
    # a thread's lane, its wave (uniform) and its lane's 4-column group and row in a 16x16 MFMA tile
    lane = tid % 64
    wave = _uniform(tid // 64)
    grp = lane // 16
    r16 = lane % 16
    flag = lds + _i32(_offsets(cfg)["flag"])
    if item >= _route_items(cfg, rows):
        if fx.const_expr(cfg.sh_n > 0):
            if fx.const_expr(cfg.sh_whole):
                _shared_whole_item(
                    cfg,
                    item,
                    tid,
                    lane,
                    wave,
                    grp,
                    r16,
                    lds,
                    x,
                    gate,
                    sh_w,
                    sh_out,
                    rows,
                    sh_rows,
                    sh_ld,
                    on_shared_tile,
                    weights,
                )
            else:
                _shared_split_item(
                    cfg,
                    item,
                    tid,
                    lane,
                    wave,
                    grp,
                    r16,
                    lds,
                    x,
                    gate,
                    sh_w,
                    sh_part,
                    sh_counter,
                    sh_out,
                    rows,
                    sh_rows,
                    sh_ld,
                    on_shared_tile,
                    weights,
                    x_vals,
                )
    else:
        # with one item a workgroup, the row tiles' router items of one gate slice share an XCD (workgroups go to XCDs
        # round robin)
        _router_partials(
            cfg,
            item,
            tid,
            lane,
            wave,
            grp,
            r16,
            lds,
            x,
            gate,
            sh_w,
            partial,
            counter,
            rows,
            sh_ld,
            weights,
            x_vals,
        )
        if flag[0] != _i32(0):
            rt, _, _ = _router_coords(cfg, item)
            _route_tile(
                cfg,
                rt,
                lane,
                wave,
                lds,
                bias,
                valid,
                partial,
                ids_out,
                w_out,
                first_local,
                rows,
            )
            if fx.const_expr(_wide(cfg)):
                _tile_ranks(cfg, rt, tid, lds, partial, rows)
                _sort_tiles(
                    cfg,
                    tid,
                    lds,
                    counter,
                    partial,
                    ids_out,
                    sids,
                    eids,
                    npost,
                    rows,
                    cap,
                    on_sorted,
                )
            else:
                _sort(
                    cfg,
                    tid,
                    lds,
                    counter,
                    ids_out,
                    sids,
                    eids,
                    npost,
                    rows,
                    cap,
                    on_sorted,
                )


@functools.cache
def _build(cfg: FrontConfig):
    """The launch of ``cfg``'s front for 1 to ``cfg.bucket`` rows (the row count ``rows`` and the sort's capacity
    ``cap`` are launch arguments): one ``front_stage`` item a workgroup, a grid of the launch's items. With
    ``cfg.sh_n`` > 0 the launch can also run the shared slice's up projection (``sh_rows`` 0: no such items); its
    summation order is fixed for the bucket's row counts, not across buckets (the K splits change at 32 rows)."""
    lds_words = front_lds_words(cfg)
    threads = cfg.threads
    shared = f"_sh{cfg.sh_n}" if cfg.sh_n else ""
    width = ("" if threads == THREADS else f"_t{threads}") + (
        "_w" if cfg.sh_whole else ""
    )
    name = (
        f"ergo_front_b{cfg.bucket}_e{cfg.num_experts}_k{cfg.k}_tk{cfg.top_k}_l{cfg.num_local}_p{int(cfg.padded)}"
        f"_s{cfg.splits}{shared}{width}"
    )

    @fx.struct
    class Lds:
        words: fx.Array[fx.Int32, lds_words, LDS_ALIGN]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        x: fx.Int64,
        gate: fx.Int64,
        bias: fx.Int64,
        valid: fx.Int64,
        partial: fx.Int64,
        counter: fx.Int64,
        ids_out: fx.Int64,
        w_out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        sh_w: fx.Int64,
        sh_part: fx.Int64,
        sh_counter: fx.Int64,
        sh_out: fx.Int64,
        first_local: fx.Int32,
        rows: fx.Int32,
        cap: fx.Int32,
        sh_rows: fx.Int32,
        sh_ld: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Lds).peek()
        front_stage(
            cfg,
            _i32(fx.block_idx.x),
            _i32(fx.thread_idx.x),
            smem.words.ptr,
            x,
            gate,
            bias,
            valid,
            partial,
            counter,
            ids_out,
            w_out,
            sids,
            eids,
            npost,
            sh_w,
            sh_part,
            sh_counter,
            sh_out,
            first_local,
            rows,
            cap,
            sh_rows,
            sh_ld,
        )

    @flyc.jit
    def launch(
        x: fx.Int64,
        gate: fx.Int64,
        bias: fx.Int64,
        valid: fx.Int64,
        partial: fx.Int64,
        counter: fx.Int64,
        ids_out: fx.Int64,
        w_out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        sh_w: fx.Int64,
        sh_part: fx.Int64,
        sh_counter: fx.Int64,
        sh_out: fx.Int64,
        first_local: fx.Int32,
        rows: fx.Int32,
        cap: fx.Int32,
        sh_rows: fx.Int32,
        sh_ld: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x,
            gate,
            bias,
            valid,
            partial,
            counter,
            ids_out,
            w_out,
            sids,
            eids,
            npost,
            sh_w,
            sh_part,
            sh_counter,
            sh_out,
            first_local,
            rows,
            cap,
            sh_rows,
            sh_ld,
        ).launch(
            grid=(front_items(cfg, rows, sh_rows), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch


def _splits(bucket: int) -> int:
    """K splits of the tiled router for a row bucket: workgroups = row tiles x splits x 16 expert tiles. More splits
    shorten each workgroup's load chain; past two row tiles they cost more in arrivals and partial reads."""
    return 8 if bucket <= 2 * TILE else 4


def front_supported(num_experts: int, hidden_size: int, top_k: int) -> bool:
    """Whether a router of these sizes fits the front."""
    return num_experts == NUM_EXPERTS and hidden_size % 8192 == 0 and top_k == TOP_K


def ergo_decode_front(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    counter: torch.Tensor,
    *,
    top_k: int,
    first_local: int,
    num_local: int,
    routed_scaling_factor: float,
    num_valid: torch.Tensor | None = None,
    shared_width: int = 0,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Routes of ``hidden_states`` ``[T, K]`` (bf16, T <= ``max_rows(num_local)``) for this rank's experts.

    ``gate`` bf16 ``[E, K]``, ``bias`` fp32 ``[E]``, ``counter`` int32 ``[COUNTER_WORDS]``, zeros between launches
    (one a concurrent caller); ``num_valid`` an int32 device scalar, the rows past it are padding. Returns int32 local
    ids and fp32 weights ``[T, top_k]`` and ``moe_align_block_size(ids, 16, num_local)``'s ``(sorted_ids,
    expert_ids, num_tokens_post_padded)``.

    ``shared_width``: the launch is the one built to also compute a shared expert slice's up projection of this width.
    ``shared`` = (up weights bf16 ``[width, K]`` with unit column stride, an int32 counter of ``width // TILE`` words,
    zeros between launches, out bf16 ``[T, width]``): ``relu2(x @ up.T)`` into out (the sum rounded to bf16, ReLU² in
    fp32, rounded to bf16), in this launch. A row's sum is in an order fixed within ``T``'s row bucket: the same
    whatever the other rows of a batch in that bucket, not across buckets (the K splits change at 32 rows).
    """
    rows, k = hidden_states.shape
    num_experts = gate.shape[0]
    limit = max_rows(num_local)
    if not 1 <= rows <= limit:
        raise ValueError(
            f"the MoE front routes 1 to {limit} rows for {num_local} local experts; got {rows}"
        )
    if gate.shape != (num_experts, k) or not front_supported(num_experts, k, top_k):
        raise ValueError(
            f"the MoE front routes top-8 of a gate [{NUM_EXPERTS}, K], K a multiple of 8192; got {tuple(gate.shape)}"
        )
    assert (
        hidden_states.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and gate.is_contiguous()
    )
    assert (
        bias.dtype == torch.float32
        and bias.shape == (num_experts,)
        and bias.is_contiguous()
    )
    assert counter.dtype == torch.int32 and counter.numel() >= COUNTER_WORDS
    assert num_valid is None or (
        num_valid.dtype == torch.int32 and num_valid.numel() == 1
    )
    if shared is not None:
        w_up, sh_counter, sh_out = shared
        if w_up.shape != (shared_width, k) or w_up.stride(1) != 1:
            raise ValueError(
                f"the front's shared slice takes up weights [{shared_width}, {k}]; got {tuple(w_up.shape)}"
            )
        assert (
            w_up.dtype == torch.bfloat16
            and sh_out.dtype == torch.bfloat16
            and sh_out.is_contiguous()
        )
        assert (
            sh_out.shape == (rows, shared_width)
            and sh_counter.numel() >= shared_width // TILE
        )
    bucket = _bucket(rows, num_local)
    cfg = FrontConfig(
        bucket,
        num_experts,
        k,
        top_k,
        num_local,
        float(routed_scaling_factor),
        num_valid is not None,
        _splits(bucket),
        shared_width,
    )
    return _run(
        cfg,
        hidden_states.contiguous(),
        gate,
        bias,
        counter,
        first_local,
        num_valid,
        shared,
    )


def _run(
    cfg: FrontConfig, hidden_states, gate, bias, counter, first_local, num_valid, shared
):
    """``cfg``'s launch (``_build(cfg)``) on tensors as ``ergo_decode_front`` checks them (``hidden_states``
    contiguous): ``ergo_decode_front``'s outputs."""
    rows = hidden_states.shape[0]
    dev = hidden_states.device
    cap = sort_capacity(rows * cfg.top_k, cfg.num_local)
    ids = torch.empty((rows, cfg.top_k), dtype=torch.int32, device=dev)
    weights = torch.empty((rows, cfg.top_k), dtype=torch.float32, device=dev)
    sorted_ids = torch.empty((cap,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((-(-cap // BLOCK),), dtype=torch.int32, device=dev)
    num_post = torch.empty((1,), dtype=torch.int32, device=dev)
    stream = fx.Stream(torch.cuda.current_stream(dev).cuda_stream)
    valid_ptr = 0 if num_valid is None else num_valid.data_ptr()
    outs = (
        ids.data_ptr(),
        weights.data_ptr(),
        sorted_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_post.data_ptr(),
    )
    r_tiles = -(-rows // TILE)
    partial = torch.empty(
        r_tiles * cfg.splits * TILE * cfg.num_experts
        + (sort_ws_words(cfg.bucket, cfg.num_local, rows) if _wide(cfg) else 0),
        dtype=torch.float32,
        device=dev,
    )
    sh_ptrs, sh_rows, sh_ld = (0, 0, 0, 0), 0, 0
    if shared is not None:
        w_up, sh_counter, sh_out = shared
        sh_part = torch.empty(
            (r_tiles, cfg.splits, TILE, cfg.sh_n), dtype=torch.float32, device=dev
        )
        sh_ptrs = (
            w_up.data_ptr(),
            sh_part.data_ptr(),
            sh_counter.data_ptr(),
            sh_out.data_ptr(),
        )
        sh_rows, sh_ld = rows, w_up.stride(0)
    _run_compiled(
        _build(cfg),
        hidden_states.data_ptr(),
        gate.data_ptr(),
        bias.data_ptr(),
        valid_ptr,
        partial.data_ptr(),
        counter.data_ptr(),
        *outs,
        *sh_ptrs,
        first_local,
        rows,
        cap,
        sh_rows,
        sh_ld,
        stream,
    )
    return ids, weights, sorted_ids, expert_ids, num_post


def build(
    gate: torch.Tensor,
    bias: torch.Tensor,
    counter: torch.Tensor,
    *,
    top_k: int,
    num_local: int,
    routed_scaling_factor: float,
    shared_width: int = 0,
) -> None:
    """Builds the front's kernel of every row bucket for these router sizes (with ``shared_width``'s shared slice),
    with and without padding rows, by launching each once on an all-zero batch of the bucket's row count;
    ``ergo_decode_front`` at any row count up to ``max_rows(num_local)`` then runs one of them."""
    valid = torch.zeros((1,), dtype=torch.int32, device=gate.device)
    for rows in row_buckets(num_local):
        x = torch.zeros((rows, gate.shape[1]), dtype=torch.bfloat16, device=gate.device)
        for num_valid in (None, valid):
            ergo_decode_front(
                x,
                gate,
                bias,
                counter,
                top_k=top_k,
                first_local=0,
                num_local=num_local,
                routed_scaling_factor=routed_scaling_factor,
                num_valid=num_valid,
                shared_width=shared_width,
            )
