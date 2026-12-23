"""Device equivalent of FlashInfer 0.7.7 PrefillSplitQOKVIndptr for dense DFlash graphs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _verify_plan(
    Prefix,
    ReadLens,
    Start,
    QPtr,
    KVPtr,
    Int,
    Bytes,
    bs,
    window,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    QTILES: tl.constexpr,
    GRID: tl.constexpr,
    LIMIT: tl.constexpr,
    TILES: tl.constexpr,
    ROW_COUNT: tl.constexpr,
    REQ: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    MERGE: tl.constexpr,
    OUT: tl.constexpr,
    CHUNK: tl.constexpr,
    MASK: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.arange(0, ROWS)
    prefix = tl.load(Prefix + row, mask=row < bs, other=0).to(tl.int32)
    lens = tl.where(row < bs, tl.minimum(prefix, window) + WIDTH, 0)
    before = row < b
    k0 = tl.sum(tl.where(before, lens, 0), 0)
    kb = tl.sum(tl.where(row == b, lens, 0), 0)
    pb = tl.load(Prefix + b).to(tl.int32)
    tl.store(ReadLens + b, kb)
    tl.store(Start + b, pb + WIDTH - kb)
    tl.store(QPtr + b + 1, (b + 1) * WIDTH)
    tl.store(KVPtr + b + 1, k0 + kb)

    # Same smallest feasible chunk (at least 128) as the host split planner.
    # 17 bisections cover the context limit, including the verify block.
    lo = 128
    hi = tl.maximum(tl.max(lens, 0), 128)
    for _ in range(17):
        step = (lo + hi) // 2
        over = tl.sum((lens + step - 1) // step, 0) * QTILES > LIMIT
        lo = tl.where(over & (lo < hi), step + 1, lo)
        hi = tl.where(over, hi, step)

    chunks = (lens + lo - 1) // lo
    c0 = tl.sum(tl.where(before, chunks, 0), 0)
    cb = tl.sum(tl.where(row == b, chunks, 0), 0)
    tiles = tl.arange(0, TILES)
    idx = c0 * QTILES + tiles
    take = tiles < cb * QTILES
    tl.store(Int + REQ + idx, b, mask=take)
    tl.store(Int + Q_TILE + idx, tiles // cb, mask=take)
    tl.store(Int + KV_TILE + idx, tiles % cb, mask=take)

    q = tl.arange(0, WIDTH) + 1
    tl.store(Int + MERGE + b * WIDTH + q, c0 * WIDTH + q * cb)
    tl.store(Int + OUT + b + 1, (c0 + cb) * WIDTH)
    if b == 0:
        tl.store(QPtr, 0)
        tl.store(KVPtr, 0)
        tl.store(Int + ROW_COUNT, bs * WIDTH)
        tl.store(Int + CHUNK, lo)
        tl.store(Int + MERGE, 0)
        tl.store(Int + OUT, 0)
        tl.store(
            Bytes + MASK + tiles, tiles < tl.sum(chunks, 0) * QTILES, mask=tiles < GRID
        )


def supports_verify_plan(wrapper, bs, width, max_ctas):
    """Check FlashInfer 0.7.7 PrefillPlanInfo before indexing its workspace."""
    p = getattr(wrapper, "_plan_info", None)
    if (
        p is None
        or len(p) != 15
        or not p[13]  # enable_cuda_graph
        or not p[14]  # split_kv
        or p[1] != bs * width
        or p[3] < width
        or wrapper._backend != "fa2"
        or wrapper._custom_mask_buf is not None
    ):
        return False
    # Use the actual per-wrapper GQA and query tile from capture. The
    # allocated grid must fit either the split budget or one tile set per
    # request when even the unsplit batch is larger than the budget.
    groups = wrapper._num_qo_heads // wrapper._num_kv_heads
    qtiles = triton.cdiv(width * groups, p[3])
    return p[0] >= max(bs * qtiles, max_ctas // wrapper._num_kv_heads)


def fill_verify_plan(wrapper, prefix, read_lens, start, width, window, max_ctas):
    """Fill the captured wrapper's FA2 split schedule and CSR row offsets."""
    p = wrapper._plan_info
    bs = prefix.numel()
    if not (0 < bs <= 64):
        raise ValueError(f"fill_verify_plan expects 0 < bs <= 64, got {bs}")
    group = wrapper._num_qo_heads // wrapper._num_kv_heads
    qtiles = triton.cdiv(width * group, p[3])
    work = wrapper._int_workspace_buffer
    return _verify_plan[(bs,)](
        prefix,
        read_lens,
        start,
        wrapper._qo_indptr_buf,
        wrapper._paged_kv_indptr_buf,
        work.view(torch.int32),
        work,
        bs,
        window,
        ROWS=64,
        WIDTH=width,
        QTILES=qtiles,
        GRID=p[0],
        LIMIT=max_ctas // wrapper._num_kv_heads,
        TILES=triton.next_power_of_2(p[0]),
        ROW_COUNT=p[2] // 4,
        REQ=p[4] // 4,
        Q_TILE=p[5] // 4,
        KV_TILE=p[6] // 4,
        MERGE=p[7] // 4,
        OUT=p[8] // 4,
        CHUNK=p[9] // 4,
        MASK=p[12],
        num_warps=1,
    )
