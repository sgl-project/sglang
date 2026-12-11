"""L38 dense16: TRT-LLM's `_qsa_index_scores_flat_kernel` (qwen4_exp/ops/attention/qsa_index_scores_fp8.py, via
mb/trt_flat.py) on our BF16 compressed index cache, as a drop-in for the grouped verify scorer (tilelang
qsa_mqa_decode with rows_per_group 4). Changes to TRT's kernel, all constexpr:
  LEN_INPUT   `query_positions` holds each row's compressed length (visible = min(len, max_blocks));
  TABLE_LAST  a group's table row is its last row (the grouped4 kernels' table_row), no request_indices read;
  SCALE_DIV   scores / score_scale, as the TileLang kernels divide by sqrt(head_dim).
Switch: SGLANG_Q38_QSA_DENSE16_SCORER=1 (qsa_indexer overlay); SGLANG_Q38_QSA_DENSE16_SCORER_EARLY=1 (default) launches with PDL and
prefetches the first PF_TILES tiles before the grid-dependency wait."""
import functools, os
import torch, triton
import triton.language as tl
_EARLY_PF_TILES = 2
_EARLY_PF_ROWS = 0
@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _l2_prefetch(ptrs):
    """`prefetch.global.L2::evict_last` of each address (a hint, no value); returns zeros."""
    return tl.inline_asm_elementwise(
        "prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [ptrs.to(tl.int64)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(
    do_not_specialize=[
        "rows",
        "max_blocks",
        "q_stride_row",
        "q_stride_head",
        "cache_stride_page16",
        "cache_stride_token16",
        "block_table_stride_request",
        "output_stride_row4",
    ],
    do_not_specialize_on_alignment=["block_table", "query_positions", "request_indices"],
)
def _qsa_index_scores_flat_kernel(
    q,
    cache8,
    block_table,
    query_positions,
    request_indices,
    output,
    sink,
    score_scale,
    rows,
    max_blocks,
    q_stride_row,
    q_stride_head,
    cache_stride_page16,
    cache_stride_token16,
    block_table_stride_request,
    output_stride_row4,
    NUM_INDEX_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    ROW_BY_ROW: tl.constexpr,
    EARLY: tl.constexpr,
    PF_TILES: tl.constexpr,
    QDT: tl.constexpr,
    LEN_INPUT: tl.constexpr = False,
    TABLE_LAST: tl.constexpr = False,
    SCALE_DIV: tl.constexpr = False,
):
    """e4m3 keys (the first INDEX_HEAD_DIM bytes of each anchor slot) x the bf16 query rounded
    to e4m3 here. Program `pid` takes tiles [pid * chunk, (pid + 1) * chunk) of the runs' tiles
    laid end to end; a run is GROUP_ROWS consecutive rows. Scores are written at each row's
    visible blocks only. EARLY (a PDL launch): the tile map and the L2 prefetch of the first
    PF_TILES tiles' key lines come before the grid-dependency wait (`sink` is never written: the
    prefetch's dummy result is stored under a false mask)."""
    BLOCK_H: tl.constexpr = BLOCK_G * NUM_INDEX_HEADS
    pid = tl.program_id(0)
    # Every run's visible bound (the largest of its rows') and tile count, then this program's
    # share of the concatenated tiles.
    g = tl.arange(0, MAX_GROUPS)
    slots = tl.arange(0, BLOCK_G)
    all_rows = g[:, None] * GROUP_ROWS + slots[None, :]
    all_ok = (slots[None, :] < GROUP_ROWS) & (all_rows < rows)
    all_pos = tl.load(query_positions + all_rows, mask=all_ok, other=-1)
    if LEN_INPUT:
        all_vis = tl.where(all_ok, tl.maximum(tl.minimum(all_pos, max_blocks), 0).to(tl.int32), 0)
    else:
        all_vis = tl.where(
            all_ok,
            tl.maximum(tl.minimum((all_pos + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
            0,
        )
    g_tiles = (tl.max(all_vis, axis=1) + (BLOCK_N - 1)) // BLOCK_N
    cum = tl.cumsum(g_tiles, axis=0)
    total = tl.sum(g_tiles, axis=0)
    chunk = tl.maximum((total + (PROGRAMS - 1)) // PROGRAMS, 1)
    start = pid * chunk
    if start >= total:
        if EARLY:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        return
    end = tl.minimum(start + chunk, total)
    # The runs holding tiles `start` and `end - 1`: the first whose prefix sum exceeds each.
    g_first = tl.sum((cum <= start).to(tl.int32), axis=0)
    g_last = tl.sum((cum <= end - 1).to(tl.int32), axis=0)

    dim_offsets = tl.arange(0, INDEX_HEAD_DIM)
    # Dot column c is head c % heads of the run's row c // heads.
    columns = tl.arange(0, BLOCK_H)
    column_slot = columns // NUM_INDEX_HEADS
    block_offsets = tl.arange(0, BLOCK_N)
    if EARLY:
        # Before the wait: the program's first PF_TILES tiles (they may run into the next run),
        # one L2 line a block; only step inputs are read.
        acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        for k in tl.static_range(PF_TILES):
            gt = start + k
            if gt < end:
                gk = tl.sum((cum <= gt).to(tl.int32), axis=0)
                mine = g == gk
                before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
                mv = tl.max(tl.where(mine[:, None], all_vis, 0))
                if TABLE_LAST:
                    req = tl.minimum(gk * GROUP_ROWS + GROUP_ROWS - 1, rows - 1).to(tl.int64)
                else:
                    req = tl.load(request_indices + gk * GROUP_ROWS).to(tl.int64)
                bc = (gt - before) * BLOCK_N + block_offsets
                vb = bc < mv
                ap = bc * COMPRESS_RATIO + COMPRESS_RATIO - 1
                pp = tl.load(
                    block_table + req * block_table_stride_request + ap // TOKENS_PER_BLOCK,
                    mask=vb,
                    other=0,
                ).to(tl.int64)
                kp = (
                    cache8
                    + (
                        pp * cache_stride_page16
                        + (ap % TOKENS_PER_BLOCK).to(tl.int64) * cache_stride_token16
                    )
                    * 16
                )
                acc += tl.where(vb, _l2_prefetch(kp), 0)
        tl.store(sink + pid, tl.sum(acc, axis=0), mask=pid < 0)
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    for grp in tl.range(g_first, g_last + 1):
        mine = g == grp
        before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
        ntiles = tl.sum(tl.where(mine, g_tiles, 0), axis=0)
        first_tile = tl.maximum(start - before, 0)
        last_tile = tl.minimum(end - before, ntiles)
        group_rows = grp * GROUP_ROWS + slots
        row_ok = (slots < GROUP_ROWS) & (group_rows < rows)
        if TABLE_LAST:
            lead = tl.minimum(grp * GROUP_ROWS + GROUP_ROWS - 1, rows - 1).to(tl.int64)
        else:
            lead = tl.load(request_indices + grp * GROUP_ROWS).to(tl.int64)
        positions = tl.load(query_positions + group_rows, mask=row_ok, other=0)
        # int32, bounded by the table: every per-block compare below stays 32-bit.
        if LEN_INPUT:
            visible = tl.where(row_ok, tl.maximum(tl.minimum(positions, max_blocks), 0).to(tl.int32), 0)
        else:
            visible = tl.where(
                row_ok,
                tl.maximum(tl.minimum((positions + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
                0,
            )
        max_visible = tl.max(visible, axis=0)
        column_rows = grp * GROUP_ROWS + column_slot
        column_ok = (column_slot < GROUP_ROWS) & (column_rows < rows)
        query_values = tl.load(
            q
            + column_rows[None, :] * q_stride_row
            + dim_offsets[:, None]
            + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
            mask=column_ok[None, :],
            other=0.0,
        ).to(QDT)
        if ROW_BY_ROW:
            # A run whose rows name one request (a verify step's) takes one pass: one key gather
            # feeds every row's heads. A run whose rows name different requests takes one pass
            # a row, gathering that row's own request and storing that row only: the fp8 group
            # kernel's row-by-row branch (the same dot of the same operands for the row's
            # columns), kept out of the tile loop so that the one-request pass is the only body.
            requests = tl.load(request_indices + group_rows, mask=row_ok, other=0).to(tl.int64)
            requests = tl.where(row_ok, requests, lead)
            shared = tl.max((requests != lead).to(tl.int32), axis=0) == 0
            passes = tl.where(shared, 1, GROUP_ROWS)
        else:
            passes = 1
        for sub in tl.range(0, passes):
            if ROW_BY_ROW:
                request = tl.sum(tl.where(slots == sub, requests, 0), axis=0)
                store_ok = row_ok & (shared | (slots == sub))
            else:
                request = lead
                store_ok = row_ok
            for tile in tl.range(first_tile, last_tile):
                block_columns = tile * BLOCK_N + block_offsets
                valid_blocks = block_columns < max_visible
                anchor_positions = block_columns * COMPRESS_RATIO + COMPRESS_RATIO - 1
                logical_pages = anchor_positions // TOKENS_PER_BLOCK
                token_in_page = (anchor_positions % TOKENS_PER_BLOCK).to(tl.int64)
                physical_pages = tl.load(
                    block_table + request * block_table_stride_request + logical_pages,
                    mask=valid_blocks,
                    other=0,
                ).to(tl.int64)
                keys = tl.load(
                    cache8
                    + (
                        physical_pages[:, None] * cache_stride_page16
                        + token_in_page[:, None] * cache_stride_token16
                    )
                    * 16
                    + dim_offsets[None, :],
                    mask=valid_blocks[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
                # The row-wise kernel's head sum is (h0 + h1) + (h2 + h3): pairs, then the pairs.
                pairs = tl.sum(
                    tl.reshape(
                        tl.maximum(per_head_scores, 0.0),
                        (BLOCK_N, BLOCK_G, NUM_INDEX_HEADS // 2, 2),
                    ),
                    axis=3,
                )
                scores = tl.sum(pairs, axis=2)
                tl.store(
                    output
                    + group_rows[None, :] * (output_stride_row4 * 4)
                    + block_columns[:, None],
                    scores / score_scale if SCALE_DIV else scores * score_scale,
                    mask=(block_columns[:, None] < visible[None, :]) & store_ok[None, :],
                )




_EARLY = os.environ.get("SGLANG_Q38_QSA_DENSE16_SCORER_EARLY", "1") == "1"
_SINK = {}
_LOGGED = set()


def applies(q, cache, page_table, logits, rows_per_group, index_heads):
    """The grouped bf16 verify/draft-extend scorer shapes this replaces; anything else keeps TileLang."""
    return (
        q.is_cuda
        and rows_per_group == 4
        and q.shape[0] % 4 == 0
        and q.shape[0] > 0
        and q.dim() == 3
        and q.shape[1] >= index_heads == 4
        and q.shape[2] == 128
        and q.dtype == torch.bfloat16
        and cache.dtype == torch.bfloat16
        and cache.dim() == 4
        and cache.shape[2] == 1
        and cache.shape[3] == 128
        and cache.shape[1] == 16
        and cache.stride(3) == 1
        and cache.stride(0) % 16 == 0
        and cache.stride(1) % 16 == 0
        and q.stride(2) == 1
        and logits.stride(0) % 4 == 0
        and torch.cuda.get_device_capability(q.device)[0] == 10
    )


def score(q, cache, page_table, lengths, logits, score_scale):
    """logits[r, :len_r] = sum_h relu(k . q_h) / score_scale over heads 0-3, each group of 4 rows reading the
    page-table row of its last row; nothing written at or past a row's length."""
    rows = q.shape[0]
    dev = q.device
    max_blocks = min(page_table.shape[1] * 16, logits.shape[1])
    progs = 4 * _sm_count(dev.index or 0)
    groups = rows // 4
    max_groups = max(16, triton.next_power_of_2(groups))
    sink = _SINK.get(dev)
    if sink is None:
        sink = _SINK[dev] = torch.zeros(progs, dtype=torch.int32, device=dev)
    if rows not in _LOGGED:
        _LOGGED.add(rows)
        import logging
        logging.getLogger(__name__).info("L38 dense16 scorer engaged rows=%d groups=%d max_groups=%d early=%d",
                                         rows, groups, max_groups, int(_EARLY))
    kw = {"launch_pdl": True} if _EARLY else {}
    _qsa_index_scores_flat_kernel[(progs,)](
        q, cache, page_table, lengths, lengths, logits, sink, float(score_scale), rows, max_blocks,
        q.stride(0), q.stride(1), cache.stride(0) // 16, cache.stride(1) // 16, page_table.stride(0),
        logits.stride(0) // 4,
        NUM_INDEX_HEADS=4, INDEX_HEAD_DIM=128, TOKENS_PER_BLOCK=16, COMPRESS_RATIO=1, GROUP_ROWS=4,
        BLOCK_G=4, BLOCK_N=128, MAX_GROUPS=max_groups, PROGRAMS=progs, ROW_BY_ROW=False,
        EARLY=_EARLY, PF_TILES=_EARLY_PF_TILES if _EARLY else 0, QDT=tl.bfloat16,
        LEN_INPUT=True, TABLE_LAST=True, SCALE_DIV=True, num_warps=4, **kw,
    )
    return logits
