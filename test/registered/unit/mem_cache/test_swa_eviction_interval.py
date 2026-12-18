import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.demand import window_retirement
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _SwaCache(RadixCache):
    def __init__(self, window=128, page=16, rows=1, width=1024):
        self.disable = False
        self.sliding_window_size = window
        self.page_size = page
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(rows * width).reshape(rows, -1),
            row_width=width,
        )
        self.token_to_kv_pool_allocator = Mock(
            spec=[
                "free_swa_segment",
                "free_group_begin",
                "free_group_end",
                "page_size",
                "storage",
                "window_pool_names",
                "target_window_pool",
                "get_kvcache",
                "pools_share_memory",
                "available_size",
            ]
        )
        allocator = self.token_to_kv_pool_allocator
        allocator.page_size = page
        allocator.storage = None
        allocator.pools_share_memory = False
        # A static window pool keeping the window.
        allocator.window_pool_names = lambda: ("swa",)
        allocator.target_window_pool = lambda: "swa"
        allocator.get_kvcache = lambda: SimpleNamespace(request_window=None)
        kv_storage_of(self.req_to_token_pool, allocator).bind_window_retention(
            window, None
        )
        self.trim_calls = 0

    def supports_swa(self):
        return True

    def swa_retain_floor(self, req):
        # Read once per window retirement the scheduler runs.
        self.trim_calls += 1
        return super().swa_retain_floor(req)


class TestSWAEvictionInterval(unittest.TestCase):
    def test_scheduler_gates_on_request_cursor_before_protected_prefix(self):
        for protected, shield in [(256, 0), (0, 249)]:
            with (
                self.subTest(protected=protected, shield=shield),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                req = SimpleNamespace(
                    seqlen=401,
                    decode_batch_idx=1,
                    kv=ReqKvInfo(
                        req_pool_idx=0,
                        cache_protected_len=protected,
                        window_evict_floor=shield,
                    ),
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.DECODE,
                )
                free = cache.token_to_kv_pool_allocator.free_swa_segment

                # The raw cursor makes eviction due; the protected prefix only
                # limits which rows may be freed, not when the interval starts.
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(256, 272))
                )
                self.assertEqual(free.call_args.kwargs, {"start_pos": 256})
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), 272)
                free.reset_mock()

                # Not due: the window's own cursor gates the retirement.
                req.seqlen = 528
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_not_called()

                req.seqlen += 1
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 2)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(272, 400))
                )

    def test_retirement_passes_the_tree_replay_tail(self):
        # Without the tail, the window behind the replay-trimmed match is freed.
        for tail, cursor in ((0, 272), (16, 256)):
            with (
                self.subTest(tail=tail),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                cache.window_reprefill_tail_tokens = lambda req=None, t=tail: t
                req = SimpleNamespace(
                    seqlen=401, decode_batch_idx=1, kv=ReqKvInfo(req_pool_idx=0)
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.DECODE,
                )
                batch.maybe_evict_swa()
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), cursor)

    def test_forward_cadence_is_not_gated_again_by_token_interval(self):
        cache = _SwaCache()
        req = SimpleNamespace(
            seqlen=201,
            decode_batch_idx=1,
            kv=ReqKvInfo(req_pool_idx=0),
        )
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=cache.req_to_token_pool,
            token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
            forward_mode=ForwardMode.DECODE,
            forward_iter=127,
        )
        free = cache.token_to_kv_pool_allocator.free_swa_segment
        with (
            patch("sglang.srt.utils.is_hip", return_value=True),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            batch.maybe_evict_swa()
            free.assert_not_called()
            batch.forward_iter += 1
            batch.maybe_evict_swa()

        free.assert_called_once()
        self.assertTrue(torch.equal(free.call_args.args[0], torch.arange(64)))
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), 64)


class TestForwardCadenceRetirementIsPriced(unittest.TestCase):
    def test_the_request_cap_reserves_what_the_demand_keeps(self):
        """A decode node's per-request cap takes the retirement's rows (the
        interval where windows retire by rows, every draft token of the interval's
        forwards where they retire by forward) and the headroom pages of the
        algorithms that take them; a unified server keeps a draft step per
        interval row beside its prefill chunks in flight."""
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
        from sglang.srt.runtime_context import get_context

        window, page, requests, slots, chunk = 2047, 128, 6, 4, 4096
        for mode, by_forward, algorithm, kept, headroom in (
            ("decode", False, "EAGLE", 128, 0),
            ("decode", True, "EAGLE", 128 * 8, 0),
            ("decode", False, "DFLASH", 128, 2 * page),
            ("null", False, "EAGLE", 128 * 8, 0),
            ("null", False, "DFLASH", 128 * 8, 0),
        ):
            with (
                self.subTest(mode=mode, by_forward=by_forward, algorithm=algorithm),
                patch("sglang.srt.utils.is_hip", return_value=by_forward),
                get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.override(2),
                get_context().override_server_args(
                    speculative_algorithm=algorithm,
                    speculative_num_draft_tokens=8,
                    page_size=page,
                    disaggregation_mode=mode,
                    disaggregation_decode_extra_slots=slots,
                    chunked_prefill_size=chunk,
                ),
                # The rows a decode step allocates ahead (their own term).
                patch(
                    "sglang.srt.mem_cache.allocation_sizing.get_decode_ahead",
                    return_value=16,
                ),
                patch(
                    "sglang.srt.model_executor.pool_configurator.get_max_decode_ahead",
                    return_value=143,
                ),
            ):
                cap = compute_swa_request_cap(
                    page_size=page,
                    window=window,
                    attn_dp_size=1,
                    max_running_requests=requests,
                )
                self.assertEqual(
                    cap,
                    requests * (window + kept + page + 143 + headroom)
                    + (
                        (window + page) * slots
                        if mode == "decode"
                        else 2 * chunk + page
                    ),
                )

    def test_the_request_cap_prices_the_page_size_it_is_given(self):
        """The cap takes the pool's page size from its argument, like the
        decode-ahead beside it: a decode node whose server arguments carry no page
        size is sized without one, and headroom pages count in the given page."""
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
        from sglang.srt.runtime_context import get_context

        window, page, interval = 8, 4, 4
        for algorithm, headroom_pages in ((None, 0), ("DFLASH", 2)):
            server_args = dict(disaggregation_mode="decode")
            if algorithm is not None:
                server_args.update(
                    speculative_algorithm=algorithm, speculative_num_draft_tokens=8
                )
            with (
                self.subTest(algorithm=algorithm),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval),
                envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.override(2),
                get_context().override_server_args(
                    disaggregation_decode_extra_slots=0, **server_args
                ),
                patch(
                    "sglang.srt.mem_cache.allocation_sizing.get_decode_ahead",
                    return_value=1,
                ),
            ):
                cap = compute_swa_request_cap(
                    page_size=page,
                    window=window,
                    attn_dp_size=1,
                    max_running_requests=2,
                )
                # window + interval + page, the decode-ahead rounded up to a page
                # (1 + page - 1), and the headroom pages.
                self.assertEqual(
                    cap, 2 * (window + interval + 2 * page + headroom_pages * page)
                )

    def test_a_pool_of_the_request_cap_serves_every_decode_step(self):
        """Decodes driven through the scheduler's retirement and each algorithm's
        allocation targets, on a pool of exactly the request cap: no request holds
        more than the cap reserves for it and no step's allocation runs short,
        whatever the accepted lengths, with the step's result processed before or
        after the next step is prepared, and while transfers wait preallocated."""
        import random

        from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
        from sglang.srt.mem_cache.kv.storage import window_tail_len
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative import dflash_info_v2

        def ceil_page(tokens, page):
            return -(-tokens // page) * page

        cases = [
            # algorithm, window, page, interval, draft tokens, headroom pages
            ("EAGLE", 2047, 128, 128, 8, 2),
            ("EAGLE", 2047, 128, 16, 8, 2),
            ("EAGLE", 127, 16, 512, 4, 2),
            ("DFLASH", 2047, 128, 128, 16, 2),
            ("DFLASH", 2047, 128, 16, 16, 8),
            ("DFLASH", 127, 16, 16, 4, 8),
        ]
        requests, slots, width = 6, 2, 1 << 15
        for (algorithm, window, page, interval, draft, pages), overlap in product(
            cases, (True, False)
        ):
            rng = random.Random(f"{algorithm}{window}{page}{interval}{overlap}")
            with (
                self.subTest(
                    algorithm=algorithm, page=page, interval=interval, overlap=overlap
                ),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
                envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.override(pages),
                get_context().override_server_args(
                    speculative_algorithm=algorithm,
                    speculative_num_steps=draft - 1,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=draft,
                    page_size=page,
                    disaggregation_mode="decode",
                    disaggregation_decode_extra_slots=slots,
                ),
            ):
                dflash_info_v2._prealloc_pages.cache_clear()
                cap = lambda n: compute_swa_request_cap(
                    page_size=page,
                    window=window,
                    attn_dp_size=1,
                    max_running_requests=n,
                )
                pool, per_request = ceil_page(cap(requests), page), cap(2) - cap(1)
                cache = _SwaCache(window, page, rows=requests, width=width)
                allocator = cache.token_to_kv_pool_allocator

                def arrive(row):
                    # A transferred request: its prompt's tail of the window.
                    prompt = rng.randrange(window + 1, window + 12 * page)
                    req = SimpleNamespace(
                        seqlen=prompt + 1,
                        decode_batch_idx=0,
                        kv=ReqKvInfo(req_pool_idx=row),
                        left=rng.randrange(draft, 60 * draft),
                        result=0,
                    )
                    req.kv.set_row_len(prompt)
                    tail = window_tail_len(
                        prompt, window, page, keep_insert_boundary=False
                    )
                    req.kv.set_evicted_seqlen("swa", prompt - tail)
                    return req

                def held(req):
                    return ceil_page(
                        req.kv.kv_allocated_len, page
                    ) - req.kv.get_evicted_seqlen("swa")

                waiting, reqs, arriving = [], [], True
                batch = ScheduleBatch(
                    reqs=reqs,
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=allocator,
                    forward_mode=ForwardMode.DECODE,
                )
                free = lambda: pool - sum(map(held, reqs)) - sum(map(held, waiting))
                allocator.available_size = free
                for step in range(2500):
                    # Load comes and goes, so steps also run on a pool with room
                    # (where headroom pages are taken) before the server fills up.
                    if step % 150 == 0:
                        arriving = rng.random() < 0.6
                    while arriving and len(waiting) < slots:
                        waiting.append(arrive(0))
                        self.assertGreaterEqual(free(), 0)
                    rows = set(range(requests)) - {r.kv.req_pool_idx for r in reqs}
                    while waiting and rows:
                        reqs.append(waiting.pop(0))
                        reqs[-1].kv.req_pool_idx = rows.pop()
                    batch.maybe_evict_swa()
                    _, targets, needed = decode_alloc_targets(reqs, page_size=page)
                    self.assertLessEqual(needed, free())
                    if algorithm == "DFLASH":
                        targets, _ = dflash_info_v2._add_prealloc_pages(
                            batch, targets, needed
                        )
                    for req, target in zip(reqs, targets):
                        req.kv.allocate_spec_decode(target)
                        req.decode_batch_idx += 1
                        self.assertLessEqual(held(req), per_request)
                    for req in reqs:
                        accepted = rng.choice((1, draft, rng.randrange(1, draft + 1)))
                        # Under overlap a step's result lands after the next prepare.
                        accepted, req.result = (
                            (req.result, accepted) if overlap else (accepted, 0)
                        )
                        req.kv.commit_decode(accepted)
                        req.seqlen += accepted
                        req.left -= accepted
                    reqs[:] = [req for req in reqs if req.left > 0]
            dflash_info_v2._prealloc_pages.cache_clear()

    def test_extend_retires_window_for_streaming_session_rows(self):
        # A streaming session chunk extends its own row on a prefix-sharing cache;
        # without retirement every SWA row it ever wrote stays allocated. A later
        # chunk of a plain chunked prefill also holds its row but is left alone.
        sessions = (
            None,
            SimpleNamespace(streaming=False),
            SimpleNamespace(streaming=True),
        )
        for overlap, held, session in product([False, True], [True, False], sessions):
            with (
                self.subTest(overlap=overlap, held=held, session=session),
                published_topology(
                    device="cpu",
                    chunked_prefill_size=256,
                    disable_overlap_schedule=not overlap,
                ),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                req = SimpleNamespace(
                    extend_batch_idx=0,
                    kv=ReqKvInfo(req_pool_idx=0 if held else None),
                    session=session,
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.EXTEND,
                )
                batch.prefix_lens = [800]
                free = cache.token_to_kv_pool_allocator.free_swa_segment

                batch.maybe_evict_swa()

                if not (held and session is not None and session.streaming):
                    free.assert_not_called()
                    continue
                # Overlap keeps one chunk behind the frontier for the in-flight
                # previous extend; the window itself stays in either case.
                frontier = 800 - 256 if overlap else 800
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(frontier - 128))
                )
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), frontier - 128)

    def test_prefill_lag_is_priced_where_retirement_applies_it(self):
        # Without prefix sharing a prefill retires a chunk behind its frontier
        # only where its previous chunk may still run (the overlap loop), and
        # the price charges that lag in exactly the same configurations. The
        # pipeline-parallel loop has overlap on but retires without the lag.
        for pp_size, overlap in product((1, 2), (False, True)):
            with (
                self.subTest(pp_size=pp_size, overlap=overlap),
                published_topology(
                    device="cpu",
                    chunked_prefill_size=256,
                    pp_size=pp_size,
                    disable_overlap_schedule=not overlap,
                ),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                lags = overlap and pp_size == 1
                retirement = window_retirement(shares_prefixes=False)
                self.assertEqual(retirement.prefill_retire_lag, 256 if lags else 0)
                cache = _SwaCache()
                cache.disable = True
                req = SimpleNamespace(
                    extend_batch_idx=2,
                    kv=ReqKvInfo(req_pool_idx=0),
                    session=None,
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.EXTEND,
                )
                batch.prefix_lens = [800]

                batch.maybe_evict_swa()

                frontier = 800 - retirement.prefill_retire_lag
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), frontier - 128)


if __name__ == "__main__":
    unittest.main()
