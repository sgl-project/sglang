"""Host-side plans for DeepSeek-V4.1 SM90 prefill.

CP attention weights are replicated for prefill. The alternate decode TP weight
views cannot be selected mid-forward without switching the Q/O, compressor and
MoE layouts together. The tail uses a byte-copy CP KV gather on the existing
layout under SGLANG_OPT_DSV41_CP_TAIL_PULL_COMM.
"""

from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

from sglang.srt.environ import envs


class BatchedIndexRequest(NamedTuple):
    """One request of a batched score: rows and keys are back to back."""

    request: int  # index into the batch's requests
    row_start: int  # first query row
    num_rows: int
    column_start: int  # first column of the request in the flattened index K
    key_start: int  # first key row of the request among the batched keys
    lc: int  # compressed positions visible at the request's newest row
    k: int


class BatchedIndexPlan(NamedTuple):
    requests: Tuple[BatchedIndexRequest, ...]
    num_rows: int  # query rows the scores cover (packed when fallback_requests is non-empty)
    num_keys: int
    out_width: int  # score columns; a multiple of 4, as the ragged top-k needs
    block_m: int
    # (first row, rows, first key, keys) of each row block; a block holds rows
    # of one request, so its key tile is the same for every row.
    blocks: Tuple[Tuple[int, int, int, int], ...]
    # The batched keys are the flattened index K's first num_keys columns.
    contiguous_columns: bool
    # Mixed-batch overflow: active requests left to the per-request scorer, in
    # ascending request order. Empty when every active request is batched.
    fallback_requests: Tuple[BatchedIndexRequest, ...] = ()
    # True when batched queries/weights/lens are a contiguous slice of the batch
    # (starting at 0 when fallback_requests is empty, or at requests[0].row_start
    # when fallback_requests is non-empty); False requires packing rows.
    contiguous_rows: bool = True
    # Starting row of each request in `requests` inside the batched score buffer
    # (equal to r.row_start when fallback_requests is empty).
    batched_row_starts: Tuple[int, ...] = ()


def _batched_workspace_metrics(
    kept: Sequence[BatchedIndexRequest],
    *,
    has_excluded: bool,
    total_rows: int,
    heads: int,
    small_rows: int,
    small_block_m: int,
    block_m: int,
) -> Tuple[int, int, int, bool]:
    """Return ``(workspace_bytes, out_width, tile, contiguous_rows)``."""
    b_keys = sum(r.lc for r in kept)
    if has_excluded:
        b_rows = sum(r.num_rows for r in kept)
        contiguous_rows = (
            kept[-1].row_start + kept[-1].num_rows - kept[0].row_start == b_rows
        )
        slots_contiguous = (
            kept[-1].column_start + kept[-1].lc - kept[0].column_start == b_keys
        )
        # Packing non-contiguous int32 visibility lengths allocates b_rows * 4 B.
        extra_row_copy = 0 if contiguous_rows else 4
    else:
        b_rows = total_rows
        contiguous_rows = True
        col = 0
        slots_contiguous = True
        for r in kept:
            if r.column_start != col:
                slots_contiguous = False
                break
            col += r.lc
        extra_row_copy = 0
    out_width = (max(r.lc for r in kept) + 3) // 4 * 4
    tile = small_block_m if max(r.num_rows for r in kept) <= small_rows else block_m
    num_blocks = sum((r.num_rows + tile - 1) // tile for r in kept)
    # Float scores, E4M3 keys, optional packed int64 slots and the int32 block
    # table. Budget the E4M3 query cast, an optional contiguous BF16 input,
    # a BF16 weight conversion/contiguous copy and the int64 visibility vector.
    # Projection outputs and the request's top-k are common to both paths.
    workspace = (
        b_rows * out_width * 4
        + b_keys * (128 if slots_contiguous else 136)
        + b_rows * (heads * (3 * 128 + 4) + 8 + extra_row_copy)
        + num_blocks * 16
    )
    return workspace, out_width, tile, contiguous_rows


def _pick_over_budget_victim(
    kept: Sequence[BatchedIndexRequest],
    *,
    heads: int,
    small_rows: int,
    small_block_m: int,
    block_m: int,
) -> int:
    """Index in ``kept`` (len >= 3) whose exclusion minimizes remaining workspace.

    O(1) per candidate; ties break toward excluding the largest request
    (num_rows * lc, lc, request index).
    """
    n = len(kept)
    sum_rows = sum(r.num_rows for r in kept)
    sum_keys = sum(r.lc for r in kept)
    max_lc_1 = max_lc_2 = -1
    max_lc_idx = -1
    max_rows_1 = max_rows_2 = -1
    max_rows_idx = -1
    blocks_small = blocks_large = 0
    for i, r in enumerate(kept):
        if r.lc > max_lc_1:
            max_lc_2, max_lc_1, max_lc_idx = max_lc_1, r.lc, i
        elif r.lc > max_lc_2:
            max_lc_2 = r.lc
        if r.num_rows > max_rows_1:
            max_rows_2, max_rows_1, max_rows_idx = max_rows_1, r.num_rows, i
        elif r.num_rows > max_rows_2:
            max_rows_2 = r.num_rows
        blocks_small += (r.num_rows + small_block_m - 1) // small_block_m
        blocks_large += (r.num_rows + block_m - 1) // block_m
    row_overhead = heads * (3 * 128 + 4) + 8
    best_idx = 0
    best_key: Optional[Tuple[int, int, int, int]] = None
    for i, cand in enumerate(kept):
        t_rows = sum_rows - cand.num_rows
        t_keys = sum_keys - cand.lc
        t_max_lc = max_lc_2 if i == max_lc_idx else max_lc_1
        t_max_rows = max_rows_2 if i == max_rows_idx else max_rows_1
        t_out_width = (t_max_lc + 3) // 4 * 4
        use_small = t_max_rows <= small_rows
        t_tile = small_block_m if use_small else block_m
        t_blocks = (blocks_small if use_small else blocks_large) - (
            cand.num_rows + t_tile - 1
        ) // t_tile
        first_r = kept[1] if i == 0 else kept[0]
        last_r = kept[n - 2] if i == n - 1 else kept[n - 1]
        t_contig_rows = (
            last_r.row_start + last_r.num_rows - first_r.row_start == t_rows
        )
        t_contig_cols = last_r.column_start + last_r.lc - first_r.column_start == t_keys
        t_extra = 0 if t_contig_rows else 4
        trial_ws = (
            t_rows * t_out_width * 4
            + t_keys * (128 if t_contig_cols else 136)
            + t_rows * (row_overhead + t_extra)
            + t_blocks * 16
        )
        key_tuple = (trial_ws, -(cand.num_rows * cand.lc), -cand.lc, -cand.request)
        if best_key is None or key_tuple < best_key:
            best_key = key_tuple
            best_idx = i
    return best_idx


def plan_batched_index_scores(
    *,
    rows_per_request: Sequence[int],
    seq_lens: Sequence[int],
    ratio: int,
    index_topk: int,
    heads: int,
    max_request_scores: Optional[int],
    budget_bytes: int,
    small_rows: int,
    small_block_m: int,
    block_m: int,
    allow_mixed: bool = False,
) -> Optional[BatchedIndexPlan]:
    """The one-launch layout of a chunk's index scores, or None to score request
    by request: fewer than two requests have rows and keys, a request reaches
    ``max_request_scores`` (the scorer for large calls takes it), or its batched
    scoring workspace exceeds ``budget_bytes``.

    When ``allow_mixed`` is True, oversized / over-budget requests are split
    into ``fallback_requests`` so the remaining ``>= 2`` small requests still
    share one batched launch."""
    assert len(rows_per_request) == len(seq_lens)
    requests: List[BatchedIndexRequest] = []
    row = column = key = 0
    for index, (num_rows, seq_len) in enumerate(zip(rows_per_request, seq_lens)):
        lc = seq_len // ratio
        if num_rows > 0 and lc > 0:
            requests.append(
                BatchedIndexRequest(
                    request=index,
                    row_start=row,
                    num_rows=num_rows,
                    column_start=column,
                    key_start=key,
                    lc=lc,
                    k=min(index_topk, lc),
                )
            )
            key += lc
        row += num_rows
        column += lc
    if len(requests) < 2:
        return None
    excluded: List[BatchedIndexRequest] = []
    if max_request_scores is not None:
        kept: List[BatchedIndexRequest] = []
        for r in requests:
            if r.num_rows * r.lc >= max_request_scores:
                if not allow_mixed:
                    return None
                excluded.append(r)
            else:
                kept.append(r)
    else:
        kept = requests
    if len(kept) < 2:
        return None
    workspace, out_width, tile, contiguous_rows = _batched_workspace_metrics(
        kept,
        has_excluded=bool(excluded),
        total_rows=row,
        heads=heads,
        small_rows=small_rows,
        small_block_m=small_block_m,
        block_m=block_m,
    )
    if workspace > budget_bytes:
        if not allow_mixed:
            return None
        while workspace > budget_bytes:
            if len(kept) <= 2:
                return None
            victim = _pick_over_budget_victim(
                kept,
                heads=heads,
                small_rows=small_rows,
                small_block_m=small_block_m,
                block_m=block_m,
            )
            excluded.append(kept.pop(victim))
            workspace, out_width, tile, contiguous_rows = _batched_workspace_metrics(
                kept,
                has_excluded=True,
                total_rows=row,
                heads=heads,
                small_rows=small_rows,
                small_block_m=small_block_m,
                block_m=block_m,
            )
    if excluded:
        excluded.sort(key=lambda r: r.request)
        packed_kept: List[BatchedIndexRequest] = []
        key = 0
        batched_row_starts: List[int] = []
        b_row = 0
        for r in kept:
            packed_kept.append(r._replace(key_start=key))
            key += r.lc
            batched_row_starts.append(b_row)
            b_row += r.num_rows
        plan_num_rows = b_row
    else:
        packed_kept = kept
        batched_row_starts = [r.row_start for r in packed_kept]
        plan_num_rows = row
    contiguous_columns = all(r.column_start == r.key_start for r in packed_kept)
    blocks = tuple(
        (start, min(tile, b_start + r.num_rows - start), r.key_start, r.lc)
        for r, b_start in zip(packed_kept, batched_row_starts)
        for start in range(b_start, b_start + r.num_rows, tile)
    )
    return BatchedIndexPlan(
        requests=tuple(packed_kept),
        num_rows=plan_num_rows,
        num_keys=key,
        out_width=out_width,
        block_m=tile,
        blocks=blocks,
        contiguous_columns=contiguous_columns,
        fallback_requests=tuple(r._replace(key_start=0) for r in excluded),
        contiguous_rows=contiguous_rows,
        batched_row_starts=tuple(batched_row_starts),
    )


# ---------------------------------------------------------------------------
# Tail-graph hygiene
# ---------------------------------------------------------------------------


TAIL_CP_ROW_BUCKETS = (32, 64, 96, 128, 192, 256, 384, 512)


def bucket_tail_cp_rows(rows: int) -> int:
    """Smallest swap-AB bucket that accommodates the largest rank's shard."""
    if rows > 0:
        for bucket in TAIL_CP_ROW_BUCKETS:
            if rows <= bucket:
                return bucket
    return rows


class EvictionCandidate(NamedTuple):
    key: object  # the owner's handle of the graph
    # Identity of the graph that is the same on every rank and across processes.
    ticket: int
    last_use: int


class LowMemoryEvictor:
    """After a failed free-memory vote: evict one idle graph and vote again.

    Every branch follows a collective result, and every rank issues the same
    collectives in the same order whatever its local state, so no rank captures
    while another runs eagerly. A rank with nothing to evict still joins the
    agreement, and a disagreement evicts nothing anywhere. Failed attempts back
    off, so a batch of unseen shapes under real memory pressure costs one graph
    per window, not the cache."""

    def __init__(self, *, min_idle: int, base_backoff: int, max_backoff: int) -> None:
        self.min_idle = min_idle
        self.base_backoff = base_backoff
        self.max_backoff = max_backoff
        self._backoff = base_backoff
        self._wait = 0
        self.evicted = 0
        self.disagreed = 0

    @classmethod
    def from_env(cls) -> Optional[LowMemoryEvictor]:
        if not envs.SGLANG_OPT_DSV41_TAIL_GRAPH_HYGIENE.get():
            return None
        return cls(min_idle=32, base_backoff=8, max_backoff=512)

    def try_make_room(
        self,
        *,
        clock: int,
        candidates: Sequence[EvictionCandidate],
        agree: Callable[[int], Optional[int]],
        evict: Callable[[object], None],
        has_room: Callable[[], bool],
    ) -> bool:
        """``agree(ticket)``: the ticket every rank proposed, or None when they
        differ. ``has_room()``: the collective free-memory vote. Both are
        collectives; ``evict`` is local."""
        idle = [c for c in candidates if clock - c.last_use >= self.min_idle]
        victim = min(idle, key=lambda c: (c.last_use, c.ticket)) if idle else None
        ticket = -1 if victim is None else victim.ticket
        # Even a worker in cooldown votes. If its local state drifted, its
        # peers must not enter a barrier to destroy a graph alone.
        agreed = agree(-2 if self._wait > 0 else ticket)
        if agreed == -2:
            self._wait -= 1
            return False
        if agreed is None:
            self.disagreed += 1
            self._backoff = self.base_backoff
        if agreed is None or agreed < 0:
            return self._failed()
        assert victim is not None and victim.ticket == agreed
        evict(victim.key)
        self.evicted += 1
        if not has_room():
            return self._failed()
        self._backoff = self.base_backoff
        return True

    def _failed(self) -> bool:
        self._wait = self._backoff
        self._backoff = min(self._backoff * 2, self.max_backoff)
        return False


# ---------------------------------------------------------------------------
# Per-request late-layer tail skip
# ---------------------------------------------------------------------------


class TailSkipPlan(NamedTuple):
    """The late-layer tail of a chunk whose non-final requests skip it, in
    late_layer_tail_layout's terms."""

    tail_lens: Tuple[int, ...]  # per request; zero where skipped
    token_indices: Tuple[int, ...]  # extend rows of the tail rows
    window_floors: Tuple[int, ...]  # per tail row, the lowest position it reads


def plan_per_request_tail_skip(
    *,
    extend_lens: Sequence[int],
    seq_lens: Sequence[int],
    remaining_lens: Sequence[int],
    tail_len: int,
) -> Optional[TailSkipPlan]:
    """Select complete readable tails of a mixed batch from the global host layout.

    A non-final request leaving a whole SWA window has no consumer until a
    self-contained continuation. Its sampled token is discarded by the chunk
    result processor. Its full source KV has already been written at the switch.
    """
    if not (
        len(extend_lens) == len(seq_lens) == len(remaining_lens)
        and tail_len > 0
        and all(0 < extend <= seq for extend, seq in zip(extend_lens, seq_lens))
        and all(remaining >= 0 for remaining in remaining_lens)
    ):
        return None
    keep = tuple(remaining < tail_len for remaining in remaining_lens)
    if all(keep) or not any(keep):
        return None
    tail_lens = []
    token_indices = []
    window_floors = []
    end = 0
    for extend, seq, kept in zip(extend_lens, seq_lens, keep):
        end += extend
        rows = min(tail_len, extend) if kept else 0
        tail_lens.append(rows)
        token_indices.extend(range(end - rows, end))
        window_floors.extend([max(0, seq - tail_len)] * rows)
    return TailSkipPlan(
        tail_lens=tuple(tail_lens),
        token_indices=tuple(token_indices),
        window_floors=tuple(window_floors),
    )
