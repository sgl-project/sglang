"""Compact A4W4 MoE experts at EP8 and EP4 for 16-136 rows, with a work partition for the slowest EP rank (gfx950).

Same contract as ``mxfp4_compact_a4_moe.compact_a4_experts``, and bitwise the same output: the GEMMs, SiLU-and-mul,
MXFP4 re-quantization and BF16 rounding are the default kernels' bodies; only how the work is split into programs
changes. The fast path applies to a4w4 preshuffled weights (``shuffled``), a pre-quantized input (``quantized``),
32 (EP8) or 64 (EP4) local experts, the default block size and 16-128 (EP8) or 16-136 (EP4) rows; every other call
runs ``compact_a4_experts``.

- Split-N, EP8 16 <= M < 56, EP4 M = 16 (BLOCK_M 16): the default route launch, then gate/up and down with
  32-column programs on 2 warps (default: 64 columns on 4 warps), twice the programs over the few experts the slowest
  rank holds.
- One launch, EP8 56 <= M <= 128 (BLOCK_M 32), EP4 24 <= M <= 136 (BLOCK_M 16 below 40 rows, 32 from 40): gate/up
  and down in one launch (``_fused_a4``). The first 64 x NB programs are the gate/up programs, the next 64 x NB the
  down programs; a down program waits on its expert block's counter until all 64 gate/up tiles of the block have
  landed. See ``_gemm`` for how the tiles are published. At EP4 the down programs run 1024-wide K tiles and the
  route launch is ``_route_lean``.

The host sees only M and the local expert count, so the choice is graph safe; ``warmup`` compiles every variant
before graph capture.
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import (
    BLOCK_M,
    BLOCK_M_LARGE,
    _expert_a4,
    _load_w,
    _route_quant_a4,
    _s_offset,
    _scatter_body,
    compact_a4_applies,
    compact_a4_experts,
)

# MI355X, slowest of 8 EP ranks, Muse Spark routing: these bands and tiles measured fastest; re-tune elsewhere.
SPLIT_BN, SPLIT_NUM_WARPS = 32, 2
FUSED_ROWS = 56
FUSED_BN = 64
MIN_ROWS, MAX_FAST_ROWS = 16, 128
LOCAL_EXPERTS = 32
# MI355X, slowest of 4 EP ranks, Muse Spark routing: the EP4 (64 local experts) bands and down K tile.
EP4_LOCAL_EXPERTS = 64
EP4_FUSED_ROWS, EP4_LARGE_ROWS, EP4_MAX_FAST_ROWS = 24, 40, 136
EP4_DOWN_BK = 1024
_MAX_FAST_ROWS = {LOCAL_EXPERTS: MAX_FAST_ROWS, EP4_LOCAL_EXPERTS: EP4_MAX_FAST_ROWS}
# int32 per counter: one 256-byte line each (counters packed into a few lines serialize their atomics).
CNT_STRIDE = 64


def fast_path_applies(
    x,
    ids,
    w13,
    w2,
    s13,
    s2,
    *,
    shuffled,
    quantized,
    block_m,
    local_experts=(LOCAL_EXPERTS, EP4_LOCAL_EXPERTS),
) -> bool:
    m, e = ids.shape[0], w13.shape[0]
    return bool(
        shuffled
        and quantized is not None
        and block_m is None
        and e in local_experts
        and MIN_ROWS <= m <= _MAX_FAST_ROWS.get(e, 0)
        and ids.shape == (m, 8)
        and ids.dtype == torch.int32
        and compact_a4_applies(m, w2.shape[1], w13, w2, s13, s2)
        and quantized[0].shape == (m, 2048)
        and quantized[1].shape == (m, 128)
    )


def _split_n_small(x, ids, w13, w2, s13, s2, local_start, q, qs, load):
    m = ids.shape[0]
    dev = ids.device
    bm, e_local = BLOCK_M, w13.shape[0]
    rows, cap = m * 8, m * 8 + e_local * (bm - 1)
    nb = triton.cdiv(cap, bm)
    sid = torch.empty(cap, device=dev, dtype=torch.int32)
    eid = torch.empty(nb, device=dev, dtype=torch.int32)
    inter = torch.empty((rows, 2048), device=dev, dtype=torch.uint8)
    inter_scale = torch.empty((rows, 128), device=dev, dtype=torch.uint8)
    y = torch.empty((rows, w2.shape[1]), device=dev, dtype=torch.bfloat16)
    _route_quant_a4[(e_local,)](
        ids, sid, eid, x, q, qs, load, m, local_start, e_local, triton.next_power_of_2(rows),
        triton.next_power_of_2(triton.cdiv(rows, bm)), bm, nb, triton.next_power_of_2(nb), False,
        num_warps=4,
    )  # fmt: skip
    grid = (4096 // SPLIT_BN, nb)
    options = dict(num_warps=SPLIT_NUM_WARPS, num_stages=2, matrix_instr_nonkdim=16)
    _expert_a4[grid](
        q, qs, w13, s13, sid, eid, inter, inter_scale, rows, SPLIT_BN, 512, True, bm, True, **options
    )  # fmt: skip
    _expert_a4[grid](
        inter, inter_scale, w2, s2, sid, eid, y, y, rows, SPLIT_BN, 512, False, bm, True, **options
    )  # fmt: skip
    return y


@triton.jit
def _route_cnt(
    IDS,
    SORTED,
    EXPERT,
    CNT,
    LOAD,
    M: tl.constexpr,
    START: tl.constexpr,
    E: tl.constexpr,
    S: tl.constexpr,
    PER_E: tl.constexpr,
    BM: tl.constexpr,
    NB: tl.constexpr,
    NBB: tl.constexpr,
    CS: tl.constexpr,
):
    # The default route placement, plus zeroing the fused launch's block counters (no memset launch).
    pid = tl.program_id(0)
    if pid == 0:
        b = tl.arange(0, NBB)
        tl.store(CNT + b * CS, 0, b < NB)
    _scatter_body(IDS, SORTED, EXPERT, LOAD, pid, M, START, E, S, PER_E, BM, NB, NBB)


@triton.jit
def _route_lean(
    IDS,
    SORTED,
    EXPERT,
    CNT,
    LOAD,
    M: tl.constexpr,
    START,
    E: tl.constexpr,
    S: tl.constexpr,
    PER_E: tl.constexpr,
    BM: tl.constexpr,
    NB: tl.constexpr,
    NBB: tl.constexpr,
    CS: tl.constexpr,
):
    # _route_cnt's SORTED / EXPERT, computed with one masked E-bin histogram; the sentinel goes only to the block
    # slots no route fills, so it and the route scatter write disjoint addresses and need no workgroup barrier.
    e = tl.program_id(0)
    if e == 0:
        b0 = tl.arange(0, NBB)
        tl.store(CNT + b0 * CS, 0, b0 < NB)
    ee = tl.arange(0, E)
    s = tl.arange(0, S)
    ids = tl.load(IDS + s, s < M * 8, other=-1)
    rel = ids - START
    local = (rel >= 0) & (rel < E)
    counts = tl.histogram(tl.where(local, rel, 0), E, mask=local)
    blocks_all = (counts + BM - 1) // BM
    first = tl.sum(tl.where(ee < e, blocks_all, 0), axis=0)
    if e == E - 1:
        b = tl.arange(0, NBB)
        tl.store(EXPERT + b, -1, (b >= tl.sum(blocks_all, axis=0)) & (b < NB))
    hit = (rel == e) & (s < M * 8)
    count = tl.sum(tl.where(ee == e, counts, 0), axis=0)
    blocks = tl.cdiv(count, BM)
    if blocks > 0:
        if LOAD is not None:
            tl.store(LOAD + START + e, tl.load(LOAD + START + e) + blocks)
        eb = tl.arange(0, PER_E)
        tl.store(EXPERT + first + eb, e, eb < blocks)
        rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
        base = first * BM
        c = tl.arange(0, PER_E * BM)
        tl.store(SORTED + base + c, M * 8, (c >= count) & (c < blocks * BM))
        tl.store(SORTED + base + rank, s, hit)


@triton.jit
def _wait_stores(x):
    return tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,0", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _gemm(
    A,
    AS,
    W,
    WS,
    slot,
    valid,
    expert,
    n_block,
    OUT,
    OS,
    CNT_PTR,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
):
    # The default _expert_a4 body on preshuffled weights. Publication: a gate/up program stores its tile
    # write-through (.wt, sc0 sc1), waits until those stores complete (s_waitcnt vmcnt(0)), syncs the workgroup and
    # then bumps the block counter (relaxed, agent scope); a down program reads the tile past the per-XCD L2 (.cv).
    # In place of agent-scope release/acquire (LLVM AMDGPUUsage, "Memory Model GFX942"): write-through stores and a
    # completion wait on the writer, cache-bypassing loads on the reader.
    src = slot // 8 if ACT else slot
    n = n_block * BN + tl.arange(0, BN)
    kp = tl.arange(0, BK // 2)
    ks = tl.arange(0, BK // 32)
    wn: tl.constexpr = 8192 if ACT else 4096
    acc = tl.full((BM, BN), 0, tl.float32)
    if ACT:
        up = tl.full((BM, BN), 0, tl.float32)
    for tile in range(4096 // BK):
        if ACT:
            a = tl.load(
                A + src[:, None] * 2048 + tile * (BK // 2) + kp[None, :],
                valid[:, None],
                other=0,
            )
            asc = tl.load(
                AS + src[:, None] * 128 + tile * (BK // 32) + ks[None, :],
                valid[:, None],
                other=127,
            )
        else:
            a = tl.load(
                A + src[:, None] * 2048 + tile * (BK // 2) + kp[None, :],
                valid[:, None],
                other=0,
                cache_modifier=".cv",
            )
            asc = tl.load(
                AS + src[:, None] * 128 + tile * (BK // 32) + ks[None, :],
                valid[:, None],
                other=127,
                cache_modifier=".cv",
            )
        w = _load_w(
            W + expert * (wn * 2048), n_block * BN, tile * (BK // 2), BN, BK // 2, True
        )
        ws = tl.load(
            WS + expert * (wn * 128) + _s_offset(n, tile * (BK // 32) + ks, True)
        )
        acc = tl.dot_scaled(a, asc, "e2m1", w, ws, "e2m1", acc)
        if ACT:
            wu = _load_w(
                W + expert * (wn * 2048),
                n_block * BN + 4096,
                tile * (BK // 2),
                BN,
                BK // 2,
                True,
            )
            wsu = tl.load(
                WS
                + expert * (wn * 128)
                + _s_offset(n + 4096, tile * (BK // 32) + ks, True)
            )
            up = tl.dot_scaled(a, asc, "e2m1", wu, wsu, "e2m1", up)
    if ACT:
        activated = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16).to(tl.float32)
        q, s = _mxfp4_quant_op(activated, BN, BM, 32)
        pn = n_block * (BN // 2) + tl.arange(0, BN // 2)
        sn = n_block * (BN // 32) + tl.arange(0, BN // 32)
        tl.store(
            OUT + slot[:, None] * 2048 + pn[None, :],
            q,
            valid[:, None],
            cache_modifier=".wt",
        )
        tl.store(
            OS + slot[:, None] * 128 + sn[None, :],
            s,
            valid[:, None],
            cache_modifier=".wt",
        )
        # The atomic's operand depends on the waitcnt's result, so it cannot issue before the stores complete.
        done = _wait_stores(tl.full((BM,), 0, tl.int32))
        tl.debug_barrier()
        tl.atomic_add(CNT_PTR, 1 + tl.max(done, axis=0), sem="relaxed", scope="gpu")
    else:
        tl.store(OUT + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


@triton.jit
def _fused_a4(
    Q,
    QS,
    W13,
    S13,
    W2,
    S2,
    SORTED,
    EXPERT,
    CNT,
    INTER,
    ISC,
    Y,
    NB,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    CS: tl.constexpr,
    BK_D: tl.constexpr,
):
    # BK is the gate/up K tile, BK_D the down K tile (512 at EP8, 1024 at EP4).
    # Forward progress assumes the hardware dispatches workgroups in grid order (on each XCD, as AMD's dispatcher
    # does; HIP does not promise it): every gate/up program precedes every down program, so a waiting down program
    # never waits on one that is neither resident nor done.
    pid = tl.program_id(0)
    NT: tl.constexpr = 4096 // BN
    act = pid < NT * NB
    p = tl.where(act, pid, pid - NT * NB)
    blk = p // NT
    n_block = p % NT
    expert = tl.load(EXPERT + blk)
    if expert >= 0:
        slot = tl.load(SORTED + blk * BM + tl.arange(0, BM))
        valid = slot < ROWS
        if act:
            _gemm(
                Q, QS, W13, S13, slot, valid, expert, n_block, INTER, ISC, CNT + blk * CS, BN, BK, True, BM
            )  # fmt: skip
        else:
            c = tl.atomic_add(CNT + blk * CS, 0, sem="relaxed", scope="gpu")
            while c < NT:
                c = tl.atomic_add(CNT + blk * CS, 0, sem="relaxed", scope="gpu")
            _gemm(
                INTER, ISC, W2, S2, slot, valid, expert, n_block, Y, Y, CNT, BN, BK_D, False, BM
            )  # fmt: skip


def _fused(ids, w13, w2, s13, s2, local_start, q, qs, load):
    bn = FUSED_BN
    m = ids.shape[0]
    dev = ids.device
    e_local = w13.shape[0]
    if e_local == LOCAL_EXPERTS:
        bm, down_bk, route, route_warps = BLOCK_M_LARGE, 512, _route_cnt, 4
    else:
        bm = BLOCK_M_LARGE if m >= EP4_LARGE_ROWS else BLOCK_M
        down_bk, route, route_warps = EP4_DOWN_BK, _route_lean, 8
    rows, cap = m * 8, m * 8 + e_local * (bm - 1)
    nb = triton.cdiv(cap, bm)
    sid = torch.empty(cap, device=dev, dtype=torch.int32)
    eid = torch.empty(nb, device=dev, dtype=torch.int32)
    cnt = torch.empty(nb * CNT_STRIDE, device=dev, dtype=torch.int32)
    inter = torch.empty((rows, 2048), device=dev, dtype=torch.uint8)
    inter_scale = torch.empty((rows, 128), device=dev, dtype=torch.uint8)
    y = torch.empty((rows, w2.shape[1]), device=dev, dtype=torch.bfloat16)
    route[(e_local,)](
        ids, sid, eid, cnt, load, m, local_start, e_local, triton.next_power_of_2(rows),
        triton.next_power_of_2(triton.cdiv(rows, bm)), bm, nb, triton.next_power_of_2(nb), CNT_STRIDE,
        num_warps=route_warps,
    )  # fmt: skip
    _fused_a4[(2 * (4096 // bn) * nb,)](
        q, qs, w13, s13, w2, s2, sid, eid, cnt, inter, inter_scale, y, nb, rows, bn, 512, bm, CNT_STRIDE,
        down_bk, num_warps=4, num_stages=2, matrix_instr_nonkdim=16,
    )  # fmt: skip
    return y


def compact_a4_experts_split_n(
    x,
    ids,
    w13,
    w2,
    s13,
    s2,
    *,
    local_start,
    shuffled=False,
    quantized=None,
    block_m=None,
    load=None,
    local_experts=(LOCAL_EXPERTS, EP4_LOCAL_EXPERTS),
):
    """``compact_a4_experts`` with the EP8 / EP4 partition where it applies (``local_experts``: the local expert
    counts it may serve); ``compact_a4_experts`` elsewhere. ``load`` counts blocks at the chosen block size."""
    if not fast_path_applies(
        x,
        ids,
        w13,
        w2,
        s13,
        s2,
        shuffled=shuffled,
        quantized=quantized,
        block_m=block_m,
        local_experts=local_experts,
    ):
        return compact_a4_experts(
            x, ids, w13, w2, s13, s2, local_start=local_start, shuffled=shuffled,
            quantized=quantized, block_m=block_m, load=load,
        )  # fmt: skip
    q, qs = quantized
    fused_rows = FUSED_ROWS if w13.shape[0] == LOCAL_EXPERTS else EP4_FUSED_ROWS
    if ids.shape[0] >= fused_rows:
        return _fused(ids, w13, w2, s13, s2, local_start, q, qs, load)
    return _split_n_small(x, ids, w13, w2, s13, s2, local_start, q, qs, load)


@torch.no_grad()
def warmup(w13, w2, s13, s2, *, local_start=0, load=None):
    """Compile every fast-path variant (one per row count) for this rank's ``local_start`` and local expert count
    on its own weights."""
    dev = w13.device
    # Compile the placement-aware route variant without counting the synthetic routes.
    if load is not None:
        load = torch.zeros_like(load)
    for m in range(MIN_ROWS, _MAX_FAST_ROWS[w13.shape[0]] + 1, 8):
        ids = torch.full((m, 8), local_start, device=dev, dtype=torch.int32)
        x = torch.zeros((m, w2.shape[1]), device=dev, dtype=torch.bfloat16)
        q = torch.zeros((m, 2048), device=dev, dtype=torch.uint8)
        qs = torch.full((m, 128), 127, device=dev, dtype=torch.uint8)
        compact_a4_experts_split_n(
            x, ids, w13, w2, s13, s2, local_start=local_start, shuffled=True, quantized=(q, qs), load=load
        )  # fmt: skip
    torch.cuda.synchronize(dev)
