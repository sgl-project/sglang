"""A request's demand: the window bound covers the rows the scheduler's own
window retirement keeps live, grows with the chunk, and the chunk grid
admission searches."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    branch_checkpoint,
    prefill_checkpoint_boundary,
)
from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
from sglang.srt.mem_cache.kv.alloc.demand import (
    WindowRetirement,
    largest_fitting_chunk,
    request_demand,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    branching_checkpoint_depth,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

PAGE = 128
WINDOW = 4096
CHUNK = 1024
PROMPT = 8192


class _WindowCache(RadixCache):
    """One window whose rows the scheduler's own retirement frees, counting
    every row it frees."""

    def __init__(
        self,
        *,
        window,
        page_size,
        rows,
        shares_prefixes,
        checkpoints=False,
        reprefill_tail=0,
    ):
        self.disable = False
        self.checkpoints = checkpoints
        self.reprefill_tail = reprefill_tail
        self.sliding_window_size = window
        self.page_size = page_size
        self.shares_prefixes = shares_prefixes
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(rows).reshape(1, -1)
        )
        allocator = Mock(
            spec=[
                "free_swa_segment",
                "free_group_begin",
                "free_group_end",
                "page_size",
                "storage",
                "window_pool_names",
                "target_window_pool",
                "get_kvcache",
            ]
        )
        allocator.page_size = page_size
        allocator.storage = None
        allocator.window_pool_names = lambda: ("swa",)
        allocator.target_window_pool = lambda: "swa"
        allocator.get_kvcache = lambda: SimpleNamespace(request_window=None)
        self.token_to_kv_pool_allocator = allocator
        kv_storage_of(self.req_to_token_pool, allocator).bind_window_retention(
            window, None
        )

    def supports_swa(self):
        return True

    def supports_prefix_sharing(self):
        return self.shares_prefixes

    def window_reprefill_tail_tokens(self, req=None) -> int:
        return self.reprefill_tail

    def swa_retain_floor(self, req):
        # As `UnifiedRadixCache.swa_retain_floor`: keep the window behind the
        # latest state checkpoint.
        checkpoint = req.kv.mamba_last_track_seqlen
        if not self.checkpoints or checkpoint is None:
            return None
        return checkpoint - self.sliding_window_size

    def freed(self) -> int:
        calls = self.token_to_kv_pool_allocator.free_swa_segment.call_args_list
        return sum(len(call.args[0]) for call in calls)


def _decode_reserve(reserve):
    return patch(
        "sglang.srt.mem_cache.allocation_sizing.get_decode_ahead",
        return_value=reserve,
    )


def _retired_peak(
    prompt,
    new_tokens,
    *,
    window,
    page_size,
    chunk,
    overlap,
    shares,
    interval,
    checkpoint_grid=0,
    pages=False,
    reserve=None,
    full_kv_hit=0,
    reprefill_tail=0,
):
    """The most window rows one request holds live (allocated, whole pages
    with ``pages``, less retired) while the scheduler's own retirement
    (`ScheduleBatch.maybe_evict_swa`) runs its chunks and decode steps.

    With ``checkpoint_grid`` each chunk tracks the checkpoint the scheduler
    picks (`prefill_checkpoint_boundary`, or `branch_checkpoint` for a
    ``full_kv_hit``) and the tree retires behind it, as `checkpoint_into_tree`
    does. A speculative ``reserve`` allocates ahead per decode step
    (`decode_alloc_targets`) and accepts one token per step."""
    cache = _WindowCache(
        window=window,
        page_size=page_size,
        rows=prompt + new_tokens + (reserve or 0) + 2 * page_size + 1,
        shares_prefixes=shares,
        checkpoints=bool(checkpoint_grid),
        reprefill_tail=reprefill_tail,
    )

    def live(allocated):
        if pages:
            allocated = -(-allocated // page_size) * page_size
        return allocated - cache.freed()

    req = SimpleNamespace(
        seqlen=0,
        extend_batch_idx=0,
        decode_batch_idx=0,
        kv=ReqKvInfo(req_pool_idx=0),
    )
    batch = ScheduleBatch(
        reqs=[req],
        tree_cache=cache,
        req_to_token_pool=cache.req_to_token_pool,
        token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
        forward_mode=ForwardMode.EXTEND,
    )
    allocated = peak = 0
    with (
        envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval),
        envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        patch(
            "sglang.srt.managers.schedule_batch.window_retirement",
            return_value=WindowRetirement(
                max(chunk or 0, 0) if overlap and not shares else 0,
                0,
                interval,
                shares,
                prefill_waits_for_result=overlap,
            ),
        ),
        patch(
            "sglang.srt.managers.schedule_batch.get_schedule",
            return_value=SimpleNamespace(
                chunked_prefill_size=chunk, launches_before_result=overlap
            ),
        ),
    ):
        branching = (
            branching_checkpoint_depth(full_kv_hit, 0, checkpoint_grid)
            if checkpoint_grid
            else None
        )

        def take_into_tree(chunk_start, end):
            # The tree takes each chunk once it ran; with state checkpoints,
            # only up to the latest checkpoint, and nothing without one.
            if not checkpoint_grid:
                batch._evict_swa(req, end)
                return
            boundary = prefill_checkpoint_boundary(
                chunk_start, end - chunk_start, checkpoint_grid
            )
            if boundary is not None:
                # The scheduler checks the branch on any state chunk; the page
                # is the finest one, so the replay takes every branch it can.
                branch = branch_checkpoint(chunk_start, branching, end, page_size)
                req.kv.mamba_last_track_seqlen = boundary if branch is None else branch
            cached = req.kv.mamba_last_track_seqlen or 0
            if cached > 0:
                batch._evict_swa(req, cached - 1)

        for idx, start in enumerate(range(0, prompt, chunk)):
            req.extend_batch_idx = idx
            batch.prefix_lens = [start]
            if shares:
                if idx > 0:
                    take_into_tree(start - chunk, start)
            else:
                batch.maybe_evict_swa()
            allocated = min(prompt, start + chunk)
            peak = max(peak, live(allocated))
        if shares:
            take_into_tree((prompt - 1) // chunk * chunk, prompt)
        # The prefill emits the first token; each decode step writes one row.
        # Under overlap the latest token is still pending when the next step
        # is allocated.
        batch.forward_mode = ForwardMode.DECODE
        if reserve is not None:
            committed = prompt
            for step in range(new_tokens - 1):
                req.decode_batch_idx = step
                req.seqlen = committed if overlap else committed + 1
                if checkpoint_grid:
                    req.kv.mamba_last_track_seqlen = (
                        committed // checkpoint_grid * checkpoint_grid
                    )
                batch.maybe_evict_swa()
                kv = SimpleNamespace(
                    kv_allocated_len=allocated, kv_committed_len=committed
                )
                with _decode_reserve(reserve):
                    _, nxt, _ = decode_alloc_targets(
                        [SimpleNamespace(kv=kv)], page_size=page_size
                    )
                allocated = nxt[0]
                peak = max(peak, live(allocated))
                committed += 1
            return peak
        for step in range(new_tokens - 1):
            req.decode_batch_idx = step
            req.seqlen = allocated if overlap else allocated + 1
            if checkpoint_grid:
                req.kv.mamba_last_track_seqlen = (
                    allocated // checkpoint_grid * checkpoint_grid
                )
            batch.maybe_evict_swa()
            allocated += 1
            peak = max(peak, live(allocated))
    return peak


class TestWindowDemandUnderRetirement(CustomTestCase):
    """The window demand bounds the rows the scheduler keeps live: retiring
    a chunk behind the frontier the overlap scheduler keeps for the prefill
    still running, and decode retiring once an interval slid out."""

    def _check(
        self,
        prompt,
        new_tokens,
        *,
        page_size,
        chunk,
        lag,
        interval,
        decode_lag=0,
        **kw,
    ):
        peak = _retired_peak(
            prompt,
            new_tokens,
            window=WINDOW,
            page_size=page_size,
            chunk=chunk,
            interval=interval,
            **kw,
        )
        demand = request_demand(
            prompt,
            new_tokens,
            windows={"swa": WINDOW},
            page_size=page_size,
            chunk_size=chunk,
            prefill_retire_lag=lag,
            decode_retire_lag=decode_lag,
            eviction_interval=interval,
        ).window_tokens["swa"]
        self.assertGreaterEqual(demand, peak)
        return peak

    def test_an_overlapped_chunked_prefill_keeps_a_chunk_more(self):
        # No prefix sharing: the overlap scheduler retires a chunk behind.
        peak = self._check(
            PROMPT,
            1,
            page_size=PAGE,
            chunk=CHUNK,
            lag=CHUNK,
            interval=128,
            overlap=True,
            shares=False,
        )
        self.assertEqual(peak, WINDOW + 2 * CHUNK)

    def test_decode_keeps_an_eviction_interval_more(self):
        for shares in (False, True):
            with self.subTest(shares=shares):
                peak = self._check(
                    1,
                    2 * WINDOW,
                    page_size=1,
                    chunk=CHUNK,
                    lag=0,
                    interval=128,
                    overlap=False,
                    shares=shares,
                )
                self.assertEqual(peak, WINDOW + 128)

    def test_an_overlapped_decode_keeps_its_pending_row(self):
        # One-row pages leave no rounding to hide the row allocated ahead of
        # the pending result; the prefill lag alone does not cover it.
        for shares in (False, True):
            with self.subTest(shares=shares):
                peak = self._check(
                    1024,
                    2 * WINDOW,
                    page_size=1,
                    chunk=CHUNK,
                    lag=CHUNK,
                    decode_lag=1,
                    interval=128,
                    overlap=True,
                    shares=shares,
                )
                self.assertEqual(peak, WINDOW + 128 + 1)


class TestWindowDemandUnderPageRetention(CustomTestCase):
    """REGRESSION: a prefix-sharing cache keeps the window rounded up to whole
    pages; the demand must cover that page, not the raw window."""

    def _pages(self, window, page, interval, *, shares):
        peak = _retired_peak(
            1024,
            8192,
            window=window,
            page_size=page,
            chunk=1024,
            overlap=True,
            shares=shares,
            interval=interval,
            pages=True,
        )
        demand = request_demand(
            1024,
            8192,
            windows={"swa": window},
            page_size=page,
            chunk_size=1024,
            prefill_retire_lag=0 if shares else 1024,
            decode_retire_lag=1,
            eviction_interval=interval,
        ).window_tokens["swa"]
        return -(-peak // page), -(-demand // page)

    def test_a_window_short_of_whole_pages(self):
        peak_pages, demand_pages = self._pages(4095, 128, 1, shares=True)
        self.assertEqual(peak_pages, 34)
        self.assertGreaterEqual(demand_pages, peak_pages)


class TestDecodeRowsAllocatedAhead(CustomTestCase):
    """REGRESSION: the rows a speculative decode step allocates ahead sit on
    top of a short request's length, in the token sub-pool and every window."""

    def _allocated(self, prompt, page_size, reserve):
        """The rows the first decode step allocates after the prefill."""
        req = SimpleNamespace(
            kv=SimpleNamespace(kv_allocated_len=prompt, kv_committed_len=prompt)
        )
        with _decode_reserve(reserve):
            _, nxt, _ = decode_alloc_targets([req], page_size=page_size)
        return nxt[0]

    def test_a_speculative_reserve_beyond_a_short_request(self):
        for prompt, page_size in ((128, 1), (100, 16)):
            with self.subTest(prompt=prompt, page_size=page_size):
                reserve = 64
                demand = request_demand(
                    prompt,
                    2,
                    windows={"swa": WINDOW},
                    page_size=page_size,
                    prefill_retire_lag=0,
                    eviction_interval=128,
                    decode_retire_lag=reserve,
                )
                allocated = self._allocated(prompt, page_size, reserve)
                self.assertGreater(allocated, prompt + 2)
                self.assertGreaterEqual(demand.window_tokens["swa"], allocated)
                self.assertGreaterEqual(demand.full_tokens, allocated)

    def test_the_first_decode_beside_the_last_prefill(self):
        """REGRESSION: the first decode step retires nothing, so its
        speculative reserve adds to the last prefill chunk still live."""
        demand = request_demand(
            PROMPT,
            2,
            windows={"swa": WINDOW},
            page_size=1,
            chunk_size=CHUNK,
            prefill_retire_lag=CHUNK,
            eviction_interval=128,
            decode_retire_lag=64,
        ).window_tokens["swa"]
        self.assertGreaterEqual(demand, WINDOW + 2 * CHUNK + 64)
        peak = _retired_peak(
            PROMPT,
            2,
            window=WINDOW,
            page_size=1,
            chunk=CHUNK,
            overlap=True,
            shares=False,
            interval=128,
            reserve=64,
        )
        self.assertEqual(peak, WINDOW + 2 * CHUNK + 64)
        self.assertGreaterEqual(demand, peak)

    def test_a_prefill_only_request_reserves_no_decode_rows(self):
        args = dict(
            windows={"swa": WINDOW},
            page_size=PAGE,
            prefill_retire_lag=0,
            eviction_interval=128,
        )
        without = request_demand(PROMPT, 0, **args)
        with_lag = request_demand(PROMPT, 0, decode_retire_lag=64, **args)
        self.assertEqual(with_lag, without)


class TestWindowDemandBoundsTheRetiredPeak(CustomTestCase):
    """The window demand bounds, in whole pages, the most rows the
    scheduler's own retirement keeps live, over seeded random requests."""

    CASES = 160

    def _case(self, rng):
        page = rng.choice((1, 16, 64))
        window = max(
            1,
            rng.choice((page, 2 * page, 8 * page, 16 * page))
            + rng.choice((-1, 0, 0, 1)),
        )
        chunk = page * rng.randint(1, max(1, 1024 // page))
        overlap = rng.random() < 0.5
        shares = rng.random() < 0.5
        grid = page * rng.choice((0, 0, 1, 4, 16)) if shares else 0
        if grid:
            # Every cut lands on the checkpoint grid (`mamba_prefill_chunk_grid`;
            # a configured chunk below it is refused at startup).
            chunk = grid * max(1, chunk // grid)
        prompt = rng.randint(1, 2048)
        # A full-KV match past the request's state: a branch checkpoint.
        hit = rng.choice((0, 0, rng.randint(0, prompt))) if grid else 0
        spec = rng.random() < 0.5
        reserve = rng.randint(1, 2 * rng.choice((4, 8, 32))) if spec else None
        reprefill_tail = rng.choice((0, 0, window)) if shares else 0
        return dict(
            prompt=prompt,
            new_tokens=rng.randint(1, 320),
            window=window,
            page_size=page,
            chunk=chunk,
            overlap=overlap,
            shares=shares,
            interval=rng.choice((1, 16, 128)),
            checkpoint_grid=grid,
            reserve=reserve,
            full_kv_hit=hit,
            reprefill_tail=reprefill_tail,
        )

    def _demand(self, c):
        if c["reserve"] is not None:
            ahead = c["reserve"]
        else:
            ahead = 1 if c["overlap"] else 0
        return request_demand(
            c["prompt"],
            c["new_tokens"],
            windows={"swa": c["window"]},
            page_size=c["page_size"],
            chunk_size=c["chunk"],
            prefill_retire_lag=(c["chunk"] if c["overlap"] and not c["shares"] else 0),
            decode_retire_lag=ahead,
            eviction_interval=c["interval"],
            checkpoint_interval=c["checkpoint_grid"],
            reprefill_tail_tokens=c.get("reprefill_tail", 0),
        ).window_tokens["swa"]

    def test_an_early_branch_checkpoint_keeps_the_whole_chunk(self):
        """REGRESSION: a chunk tracking a branch early in it retires only
        behind the branch, so the bound keeps a whole chunk past it."""
        c = dict(
            prompt=4096,
            new_tokens=1,
            window=512,
            page_size=16,
            chunk=1024,
            overlap=False,
            shares=True,
            interval=1,
            checkpoint_grid=64,
            reserve=None,
            full_kv_hit=100,
        )
        self.assertEqual(branching_checkpoint_depth(100, 0, 64), 64)
        self.assertEqual(branch_checkpoint(0, 64, 1024, 64), 64)
        peak = -(-_retired_peak(pages=True, **c) // 16)
        self.assertGreaterEqual(peak, 124)
        self.assertGreaterEqual(-(-self._demand(c) // 16), peak)

    def test_chunks_below_the_checkpoint_grid_retire_no_window_row(self):
        """REGRESSION: chunks below the checkpoint grid retire no window row,
        which the bound does not cover; the scheduler keeps them from running
        (`mamba_prefill_chunk_grid`), and on the grid the bound holds."""
        c = dict(
            prompt=4096,
            new_tokens=1,
            window=512,
            page_size=16,
            chunk=32,
            overlap=False,
            shares=True,
            interval=128,
            checkpoint_grid=64,
            reserve=None,
        )
        # A chunk below the grid tracks no checkpoint, and the tree caches an
        # unfinished request without one at length 0, retiring no row.
        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        self.assertIsNone(prefill_checkpoint_boundary(64, 32, 64))
        unfinished = SimpleNamespace(kv=SimpleNamespace(mamba_last_track_seqlen=None))
        self.assertEqual(
            MambaComponent.prepare_for_caching_req(
                SimpleNamespace(cache=SimpleNamespace(enable_mamba_extra_buffer=True)),
                req=unfinished,
                insert_params=None,
                token_ids_len=96,
                is_finished=False,
            ),
            0,
        )
        peak = _retired_peak(pages=True, **c)
        self.assertEqual(-(-peak // 16), 256)
        self.assertLess(-(-self._demand(c) // 16), 256)
        aligned = dict(c, chunk=64)
        peak = _retired_peak(pages=True, **aligned)
        self.assertGreaterEqual(-(-self._demand(aligned) // 16), -(-peak // 16))

    def test_a_shared_chunk_ending_between_checkpoints(self):
        """REGRESSION: a shared chunk ending between checkpoints keeps its
        tail past the latest one, beside the window behind it."""
        c = dict(
            prompt=4096,
            new_tokens=2,
            window=512,
            page_size=16,
            chunk=1008,
            overlap=True,
            shares=True,
            interval=1,
            checkpoint_grid=64,
            reserve=None,
        )
        peak = _retired_peak(pages=True, **c)
        self.assertGreaterEqual(-(-self._demand(c) // 16), -(-peak // 16))


class TestCachedWindowRowsCountOnce(CustomTestCase):
    def test_a_cached_prefix_is_credited_whichever_phase_peaks(self):
        """REGRESSION: the window rows a cached prefix holds count once,
        whichever phase sets the bound."""
        args = dict(
            input_tokens=256,
            max_new_tokens=4,
            windows={"swa": 64},
            page_size=16,
            chunk_size=64,
            prefill_retire_lag=0,
            eviction_interval=128,
            decode_retire_lag=1,
        )
        cold = request_demand(**args).window_tokens["swa"]
        cached = request_demand(cached_tokens=1024, **args).window_tokens["swa"]
        self.assertEqual(cold - cached, 64)


class TestWindowDemandGrowsWithTheChunk(CustomTestCase):
    """Admission searches the chunk grid for the largest chunk that fits,
    which holds only while a smaller chunk never needs more: a long cached
    prefix and a retirement lag must not charge more rows than the prompt
    adds."""

    def _demand(self, chunk, **kw):
        return request_demand(
            chunk_size=chunk, windows={"swa": WINDOW}, page_size=PAGE, **kw
        ).window_tokens["swa"]

    def test_the_search_finds_the_whole_prompt_behind_a_long_prefix(self):
        args = dict(
            input_tokens=512,
            max_new_tokens=1,
            prefill_retire_lag=CHUNK,
            eviction_interval=128,
            cached_tokens=2 * WINDOW,
        )
        for chunk in range(PAGE, 513, PAGE):
            with self.subTest(chunk=chunk):
                self.assertEqual(self._demand(chunk, **args), 512 + PAGE + 1)
        self.assertEqual(
            largest_fitting_chunk(
                lambda chunk: self._demand(chunk, **args) <= 768,
                chunk_limit=512,
                granule=PAGE,
            ),
            512,
        )

    def test_the_demand_never_falls_as_the_chunk_grows(self):
        for prompt in (512, 1024, 4096, PROMPT):
            for cached in (0, PAGE, WINDOW // 2, WINDOW, 2 * WINDOW, 3 * WINDOW):
                for lag, ahead in ((0, 0), (CHUNK, 0), (CHUNK, 64)):
                    demands = [
                        self._demand(
                            chunk,
                            input_tokens=prompt,
                            max_new_tokens=2,
                            prefill_retire_lag=lag,
                            decode_retire_lag=ahead,
                            eviction_interval=128,
                            cached_tokens=cached,
                        )
                        for chunk in range(PAGE, prompt + 1, PAGE)
                    ]
                    with self.subTest(
                        prompt=prompt, cached=cached, lag=lag, ahead=ahead
                    ):
                        self.assertEqual(demands, sorted(demands))


class TestWindowDemandUnderCheckpointRetention(CustomTestCase):
    """A cache that keeps state checkpoints keeps the window behind the latest
    one: decode holds up to the checkpoint interval past the window, which
    the demand must cover, page rounding included."""

    def test_the_window_behind_the_latest_checkpoint(self):
        window, page, interval, grid = 4096, 128, 128, 512
        prompt, new_tokens = 1024, 8192
        peak = _retired_peak(
            prompt,
            new_tokens,
            window=window,
            page_size=page,
            chunk=1024,
            overlap=False,
            shares=True,
            interval=interval,
            checkpoint_grid=grid,
            pages=True,
        )

        def demand(checkpoint_interval):
            return request_demand(
                prompt,
                new_tokens,
                windows={"swa": window},
                page_size=page,
                prefill_retire_lag=0,
                eviction_interval=interval,
                checkpoint_interval=checkpoint_interval,
                chunk_size=1024,
            ).window_tokens["swa"]

        self.assertGreater(peak, window + interval)
        self.assertGreaterEqual(demand(grid), peak)

    def test_a_window_only_branch_keeps_a_second_window(self):
        """REGRESSION: a window-only prefix-sharing cache inserting at a
        branch locks that branch's window beside the request's own, and the
        next chunk is allocated beside both."""
        page, window, chunk = 16, 512, 1024
        # The branch's window, the request's own, and the next chunk.
        live = 2 * window + chunk
        demand = request_demand(
            4096,
            1,
            windows={"swa": window},
            page_size=page,
            prefill_retire_lag=0,
            eviction_interval=1,
            chunk_size=chunk,
        ).window_tokens["swa"]
        self.assertEqual(live // page, 128)
        self.assertGreaterEqual(demand // page, live // page)

    def test_a_publication_without_a_state_slot_keeps_the_last_lock(self):
        """REGRESSION: a publication no free state slot can take moves no tree
        lock, so what the last published checkpoint locks, up to two retained
        windows less a page, stays beside the request's window while the next
        chunk is written."""
        page, window, chunk, grid = 128, 511, 384, 128
        retained = 512
        # The request's window, the last lock, and the next chunk.
        live = retained + (2 * retained - page) + chunk
        demand = request_demand(
            8192,
            1,
            windows={"swa": window},
            page_size=page,
            prefill_retire_lag=0,
            eviction_interval=1,
            checkpoint_interval=grid,
            chunk_size=chunk,
        ).window_tokens["swa"]
        self.assertGreaterEqual(demand, live)


class TestWindowDemandUnderReplayTail(CustomTestCase):
    """A cache with a non-zero replay tail keeps an extra window behind the
    trimmed match boundary; `request_demand` must cover that peak for windows
    both within and larger than a page."""

    def test_decode_and_prefill_cover_reprefill_tail(self):
        for window, page, tail, prompt, new_tokens in (
            # Window within a page (e.g. DSV4.1: window 128, page 256).
            (128, 256, 128, 1024, 1024),
            # Window larger than a page, including page=1 (no rounding slack).
            (WINDOW, 1, WINDOW, 1, 3 * WINDOW),
            (WINDOW, PAGE, WINDOW, 1024, 3 * WINDOW),
            # Non-page-aligned window and tail.
            (17, 16, 18, 256, 256),
        ):
            with self.subTest(window=window, page=page, tail=tail):
                peak = _retired_peak(
                    prompt,
                    new_tokens,
                    window=window,
                    page_size=page,
                    chunk=min(CHUNK, max(page, 256)),
                    overlap=False,
                    shares=True,
                    interval=128,
                    pages=True,
                    reprefill_tail=tail,
                )
                demand = request_demand(
                    prompt,
                    new_tokens,
                    windows={"swa": window},
                    page_size=page,
                    chunk_size=min(CHUNK, max(page, 256)),
                    prefill_retire_lag=0,
                    eviction_interval=128,
                    reprefill_tail_tokens=tail,
                ).window_tokens["swa"]
                self.assertGreaterEqual(-(-demand // page), -(-peak // page))


def _window_rows_beside_the_locked_prompt(
    *,
    prefix,
    prompt,
    chunk,
    release,
    page=4,
    window=32,
    interval=8,
    overlap=True,
    running_pricings=None,
    publications=None,
    new_tokens=None,
):
    """The most window rows one request makes unavailable from its last
    admission on, and the window demand that admission commits; and the same
    for each re-pricing of the running request before a decode step.

    Real storage, prefix tree and window retirement, in the scheduler's order
    of chunks, inserts and decode steps (under overlap the last chunk enters
    the tree after the first decode step is allocated), with no forward.
    ``running_pricings`` collects (`request_demand`,
    `reserve_running_windows`) pairs per re-pricing; ``publications`` collects
    each prefix length published into the tree."""
    from array import array

    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import (
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.alloc.demand import DemandPurpose
    from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
    from sglang.srt.mem_cache.kv.decl import (
        MHAGeometry,
        WindowLayers,
        kv_layer_decls,
    )
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
    from sglang.srt.mem_cache.prefill_budget import ChainPrefillBudget
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    if new_tokens is None:
        new_tokens = 2 * (window + interval) + 3 * page
    rows = 1024
    setup_allocator_context()
    geometry = MHAGeometry(
        head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
    )
    plan = plan_kv_storage(
        kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=geometry,
            windows=[WindowLayers(layer_ids=(1,), geometry=geometry, window=window)],
        ),
        page_size=page,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=rows,
            window_tokens=rows,
            state_slots=0,
            max_running_requests=2,
            context_len=rows,
            req_to_token_row_width=rows,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=2,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            lazy_compaction=True,
        ),
    )
    a = storage.allocator
    (name,) = a.window_pool_names()
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=storage.requests,
            token_to_kv_pool_allocator=a,
            page_size=page,
            sliding_window_size=window,
            tree_slots=storage.tree_slots(),
            tree_core_backend="python",
        )
    )

    def unavailable():
        return a.window_allocators[
            name
        ].allocated_count() - cache.window_evictable_size(name)

    tokens = array("q", range(1000, 1000 + prompt))
    if prefix:
        # Another request left this prefix in the tree.
        cache.insert(
            InsertParams(key=RadixKey(tokens[:prefix]), value=a.alloc(prefix).clone())
        )
    schedule = SimpleNamespace(
        chunked_prefill_size=chunk,
        launches_before_result=overlap,
        disable_overlap_schedule=not overlap,
    )
    with (
        envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval),
        envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(release),
        _decode_reserve(1),
        patch("sglang.srt.managers.schedule_batch.get_schedule", return_value=schedule),
        patch("sglang.srt.runtime_context.get_schedule", return_value=schedule),
    ):
        budget = ChainPrefillBudget(a, cache)
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=tokens,
            sampling_params=SamplingParams(temperature=0, max_new_tokens=new_tokens),
        )
        req.refresh_fill_ids()
        (row,) = storage.requests.alloc([req])
        req.kv.req_pool_idx = row
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))
        start = match.device_prefix_len
        storage.requests.req_to_token[row, :start] = cache.path_device_indices(
            match.last_device_node
        )[:start]
        req.last_node = match.last_device_node
        # Admission prices the request with its matched prefix pinned.
        req.lock = cache.lock(match.last_device_node)
        req.kv.protect_prefix(start)
        req.kv.set_row_len(start)
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=storage.requests,
            token_to_kv_pool_allocator=a,
            forward_mode=ForwardMode.EXTEND,
        )

        def into_tree(end):
            req.extend_end = end
            cache.checkpoint_into_tree(req, up_to=end)
            if publications is not None:
                publications.append(end)

        trace, running = [], []

        def record():
            trace.append(unavailable())

        first_chunk_start = allocated = start
        while start < prompt:
            if start > first_chunk_start:
                # The previous chunk enters the tree as the next is scheduled
                # (`Scheduler.stash_chunked_request`).
                into_tree(start)
            committed = budget.request_demand(
                prompt - start, new_tokens, chunk_limit=chunk, cached_tokens=start
            ).window_tokens[name]
            record()
            admitted = len(trace) - 1
            end = min(prompt, start + chunk)
            top = -(-end // page) * page
            storage.requests.req_to_token[row, allocated:top] = a.alloc(top - allocated)
            allocated = top
            req.kv.set_row_len(end)
            req.kv.kv_allocated_len = end
            record()
            start = end
        batch.forward_mode = ForwardMode.DECODE

        def process_result():
            req.output_ids.append(1)
            req.refresh_fill_ids()
            req.kv.kv_committed_len = prompt + len(req.output_ids) - 1

        if not overlap:
            into_tree(prompt)
            process_result()
            record()
        # Under overlap the step past the last token is allocated before the
        # finish is seen.
        for step in range(1, new_tokens + 1 if overlap else new_tokens):
            req.decode_batch_idx = step - 1
            if len(req.output_ids) < new_tokens:
                record()
                recommitted = budget.request_demand(
                    0,
                    new_tokens - len(req.output_ids),
                    purpose=DemandPurpose.RUNNING,
                    held_window_tokens=budget._retiring_window_rows(req),
                ).window_tokens[name]
                running.append((recommitted, len(trace) - 1))
                if running_pricings is not None:
                    before = budget.window_offsets[name]
                    budget.reserve_running_windows(
                        [req], [new_tokens - len(req.output_ids)]
                    )
                    running_pricings.append(
                        (recommitted, budget.window_offsets[name] - before)
                    )
                    budget.window_offsets[name] = before
            batch.maybe_evict_swa()
            record()
            # The step writes position prompt + step - 1, in whole pages.
            if prompt + step > allocated:
                ids = a.alloc(page)
                storage.requests.req_to_token[row, allocated : allocated + page] = ids
                allocated += page
            req.kv.kv_allocated_len = prompt + step
            record()
            if overlap and step == 1:
                into_tree(prompt)
                record()
            if len(req.output_ids) < new_tokens:
                process_result()
            record()

    def growth(at):
        return max(trace[at:]) - trace[at]

    return (
        growth(admitted),
        committed,
        [(growth(at), commit) for commit, at in running],
    )


class TestWindowDemandBesideTheLockedPrompt(CustomTestCase):
    def test_a_short_admission_after_a_long_prefix(self):
        """REGRESSION: the tree keeps the prompt's last insert locked beside the
        decode window, so a cached prefix earns no credit against the decode.
        Each running re-pricing must equal `request_demand`'s."""
        cases = {
            "cached by another request": dict(prefix=96, prompt=104, chunk=64),
            "its own earlier chunks": dict(prefix=0, prompt=132, chunk=64),
            "unaligned window, page 16": dict(
                prefix=96, prompt=104, chunk=64, page=16, window=33, interval=3
            ),
        }
        for label, case in cases.items():
            for release, overlap in itertools.product((False, True), (True, False)):
                with self.subTest(label, release=release, overlap=overlap):
                    pricings = []
                    growth, committed, running = _window_rows_beside_the_locked_prompt(
                        release=release,
                        overlap=overlap,
                        running_pricings=pricings,
                        **case,
                    )
                    self.assertLessEqual(growth, committed)
                    for later, recommitted in running:
                        self.assertLessEqual(later, recommitted)
                    self.assertTrue(pricings)
                    for expected, reserved in pricings:
                        self.assertEqual(reserved, expected)
        # earlier chunks are published before the next is scheduled, so the
        # last admission's cached rows are the tree's, not the request's
        publications = []
        _window_rows_beside_the_locked_prompt(
            prefix=0, prompt=132, chunk=64, release=False, publications=publications
        )
        self.assertEqual(publications[:2], [64, 128])
        growth, committed, running = _window_rows_beside_the_locked_prompt(
            prefix=96, prompt=104, chunk=64, release=False
        )
        self.assertEqual(growth, committed)
        # A running request is re-priced to what retirement still lets it add.
        self.assertEqual(min(c - g for g, c in running), 0)

    def test_a_running_request_counts_the_rows_it_holds(self):
        """REGRESSION: a running request's remaining decode caps what it adds,
        not what it keeps past its cursor: the rows it holds there already
        count too. A decode shorter than its retention left out of the cap
        under-committed by up to an interval here."""
        pricings = []
        _, _, running = _window_rows_beside_the_locked_prompt(
            prefix=0,
            prompt=300,
            chunk=64,
            release=False,
            page=16,
            window=128,
            interval=8,
            new_tokens=200,
            running_pricings=pricings,
        )
        for later, recommitted in running:
            self.assertLessEqual(later, recommitted)
        for expected, reserved in pricings:
            self.assertEqual(reserved, expected)

    def test_decode_holds_its_window_and_interval_beside_a_cached_prefix(self):
        """The decode bound is what retirement keeps (a page-ceiled window and
        interval plus the rows allocated ahead), with nothing for a cached
        prefix the request writes no row of."""
        demand = request_demand(
            36,
            1024,
            windows={"swa": 127},
            page_size=64,
            prefill_retire_lag=0,
            eviction_interval=128,
            decode_retire_lag=1,
            chunk_size=16384,
            cached_tokens=4224,
        ).window_tokens["swa"]
        self.assertEqual(demand, 256)


class TestWindowDemandOfAStreamingTurn(CustomTestCase):
    def test_only_the_records_rows_past_its_cursor_count_as_held(self):
        """REGRESSION: a streaming turn that leaves the session's tree lock on
        the first turn's prompt holds only its record's rows past its cursor
        (5 here), not a whole window. On the real storage and tree this turn
        makes 154 window rows unavailable; crediting a whole window committed
        130."""
        demand = request_demand(
            600,
            5,
            windows={"swa": 31},
            page_size=1,
            prefill_retire_lag=0,
            eviction_interval=1,
            decode_retire_lag=1,
            chunk_size=64,
            cached_tokens=305,
            credited_window_tokens={"swa": 5},
        ).window_tokens["swa"]
        self.assertGreaterEqual(demand, 154)
        # Without a credit limit the cached prefix holds the whole window.
        whole = dict(
            windows={"swa": 31},
            page_size=1,
            prefill_retire_lag=0,
            eviction_interval=1,
            decode_retire_lag=1,
            chunk_size=64,
            cached_tokens=305,
        )
        self.assertEqual(
            request_demand(600, 5, **whole).window_tokens["swa"],
            request_demand(
                600, 5, credited_window_tokens={"swa": 305}, **whole
            ).window_tokens["swa"],
        )


class TestWindowDemandWithoutPrefixSharing(CustomTestCase):
    def test_no_prompt_lock_without_a_tree(self):
        """REGRESSION: a cache that shares no prefixes locks no prompt rows in
        decode, so the empty-pool clip leaves a long prompt's decode whole."""
        args = dict(
            windows={"swa": WINDOW},
            page_size=PAGE,
            chunk_size=CHUNK,
            prefill_retire_lag=CHUNK,
            eviction_interval=128,
            decode_retire_lag=1,
        )
        prefill_only = request_demand(16384, 0, **args).window_tokens["swa"]
        decode = request_demand(16384, 256, shares_prefixes=False, **args)
        self.assertEqual(decode.window_tokens["swa"], prefill_only + 1)
        shared = request_demand(16384, 256, **args).window_tokens["swa"]
        self.assertGreater(shared, decode.window_tokens["swa"])

        from sglang.test.unified_allocator_fixtures import (
            build_test_unified_pools,
            setup_allocator_context,
        )

        setup_allocator_context()
        allocator = build_test_unified_pools(
            device="cpu",
            kv_cache_dtype=torch.float16,
            head_num=1,
            head_dim=8,
            v_head_dim=8,
            swa_head_num=1,
            swa_head_dim=8,
            swa_v_head_dim=8,
            page_size=PAGE,
            start_layer=0,
            end_layer=2,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            # 24576 rows of either band.
            total_bytes=24576 * 32,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        ).token_to_kv_pool_allocator
        clip = dict(
            token_capacity=10**6,
            sliding_window_size=WINDOW,
            chunk_size=CHUNK,
            prefill_retire_lag=CHUNK,
            eviction_interval=128,
            decode_retire_lag=1,
        )
        self.assertEqual(
            allocator.max_new_tokens_for_memory(
                16384, 256, shares_prefixes=False, **clip
            ),
            256,
        )
        self.assertLess(
            allocator.max_new_tokens_for_memory(16384, 256, **clip) or 0, 256
        )

    def test_finished_checkpoint_retires_out_of_window_swa_before_insert(self):
        """Finished requests (both prefill-only finishes and decoded finishes whose
        trailing tokens have not yet hit periodic maybe_evict_swa) must retire
        out-of-window SWA slots before inserting into the tree unless a storage
        subclass sets _trims_finished_prefill = False."""
        from array import array

        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import FINISH_LENGTH
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.common import release_kv_cache
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            WindowLayers,
            kv_layer_decls,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        class _NoTrimUnifiedRadixCache(UnifiedRadixCache):
            _trims_finished_prefill = False

        page, window, rows, prompt = 4, 8, 256, 64
        setup_allocator_context()
        geometry = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=geometry,
                windows=[
                    WindowLayers(layer_ids=(1,), geometry=geometry, window=window)
                ],
            ),
            page_size=page,
        )
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=rows,
                window_tokens=rows,
                state_slots=0,
                max_running_requests=2,
                context_len=rows,
                req_to_token_row_width=rows,
                alignment=1,
            ),
        )

        for label, decoded_committed, cache_cls, trims in [
            ("prefill_finish", 0, UnifiedRadixCache, True),
            ("decode_finish", 16, UnifiedRadixCache, True),
            ("opt_out_subclass", 16, _NoTrimUnifiedRadixCache, False),
        ]:
            with self.subTest(case=label):
                storage = build_kv_storage(
                    plan,
                    sized,
                    UnifiedBuildContext(
                        device="cpu",
                        start_layer=0,
                        end_layer=2,
                        enable_memory_saver=False,
                        need_sort=False,
                        max_num_reqs=2,
                        lazy_compaction=True,
                    ),
                )
                allocator = storage.allocator
                (window_name,) = allocator.window_pool_names()
                cache = cache_cls(
                    CacheInitParams(
                        disable=False,
                        req_to_token_pool=storage.requests,
                        token_to_kv_pool_allocator=allocator,
                        page_size=page,
                        sliding_window_size=window,
                        tree_slots=storage.tree_slots(),
                        tree_core_backend="python",
                    )
                )

                prompt_ids = array("q", range(2000, 2000 + prompt))
                committed = prompt + decoded_committed
                req = Req(
                    rid=f"req_{label}",
                    origin_input_text="",
                    origin_input_ids=prompt_ids,
                    sampling_params=SamplingParams(
                        temperature=0, max_new_tokens=decoded_committed + 1
                    ),
                )
                (row,) = storage.requests.alloc([req])
                req.kv.req_pool_idx = row
                storage.requests.req_to_token[row, :committed] = allocator.alloc(
                    committed
                )
                req.kv.set_row_len(committed)
                req.kv.kv_allocated_len = committed
                req.output_ids.extend(range(3000, 3000 + decoded_committed + 1))
                req.refresh_fill_ids()
                req.kv.kv_committed_len = committed
                req.finished_reason = FINISH_LENGTH(length=decoded_committed + 1)

                with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(
                    True
                ):
                    release_kv_cache(req, cache, checkpoint=True)

                cached_key = RadixKey(req.full_untruncated_fill_ids[:committed])
                self.assertEqual(
                    cache.match_prefix(
                        MatchPrefixParams(key=cached_key)
                    ).device_prefix_len,
                    committed,
                )
                allocated_swa = allocator.window_allocators[
                    window_name
                ].allocated_count()
                if trims:
                    self.assertLessEqual(allocated_swa, window + 2 * page)
                else:
                    self.assertEqual(allocated_swa, committed)


if __name__ == "__main__":
    unittest.main()
