"""CPU regressions for allocator-owned prefill admission and pending demand."""

import contextlib
import itertools
import random
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.dllm.admission import DllmAdmission, block_quota
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.hardware_backend.npu.ring_swa import RingRegionAllocator
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache import prefill_budget
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    PrefillWrite,
    WindowRetirement,
)
from sglang.srt.mem_cache.kv.decl import WindowLifetime
from sglang.srt.mem_cache.prefill_budget import (
    ChainPrefillBudget,
    DecodeProjection,
    DecodingRequest,
    PrefillBudget,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.unlimited_ocr_support.ring_swa_budget import (
    UocrRingSWAPrefillBudget,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology
from sglang.test.token_demand import demand_windows
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    setup_allocator_context,
)

# A request that holds no request row: no other holder of memory unless a
# test takes rows for one.
_NO_ROW_REQ = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=None))

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

# Window rows retire at once in these tests, which price chunks and
# admission; the scheduler's window retirement is priced in
# test_request_demand.py.
RETIRE_AT_ONCE = dict(prefill_retire_lag=0, eviction_interval=1)


def tearDownModule():
    # pytest runs module teardown but omits unittest's module cleanup stack.
    unittest.doModuleCleanups()


def setUpModule():
    for target in (
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        "sglang.srt.managers.scheduler.window_retirement",
    ):
        patcher = patch(target, return_value=WindowRetirement(0, 0, 1))
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


def _shared_allocator(*, page_size=4, total_bytes=2048, pool_tokens=None, window=8):
    """A full + window pool whose window states no length: ``window`` is the
    length the cache builder binds for it, as for a model that resolves it."""
    setup_allocator_context()
    # `pool_tokens` sizes both sub-pools directly, for a test whose arithmetic
    # needs an exact token count rather than whatever a byte budget buys.
    sized = (
        dict(
            full_max_total_num_tokens=pool_tokens, swa_max_total_num_tokens=pool_tokens
        )
        if pool_tokens is not None
        else dict(total_bytes=total_bytes)
    )
    allocator = build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=page_size,
        start_layer=0,
        end_layer=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
        **sized,
    ).token_to_kv_pool_allocator
    allocator.storage.bind_window_retention(window, None)
    return allocator


def _cache():
    return SimpleNamespace(
        session=None,
        sliding_window_size=8,
        # The target's window slot retains its own window; a draft window more.
        window_retain_size=lambda name: 8 if name == "window" else 32,
        full_evictable_size=lambda: 0,
        window_evictable_size=lambda component: 0,
        supports_prefix_sharing=lambda: True,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda req=None: 0,
        transfers_in_flight=lambda: False,
    )


def _multi_window_state_allocator(
    *, lazy_compaction=True, extra_buffer=False, lazy_tracking=False, tokens=16
):
    from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
    from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
    from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy
    from sglang.srt.mem_cache.layout.fused_draft import (
        FusedDraftPlacement,
    )

    setup_allocator_context()
    placement = FusedDraftPlacement.from_counts(
        counts={"draft_swa": [1]},
        geometries={
            "draft_swa": MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
            )
        },
        lifetimes={"draft_swa": WindowLifetime(window=32)},
    )
    plan = plan_kv_storage(
        kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MHAGeometry(
                head_num=1,
                head_dim=8,
                v_head_dim=8,
                kv_cache_dtype=torch.float16,
            ),
            window_layer_ids=(1,),
            window_geometry=MHAGeometry(
                head_num=1,
                head_dim=32,
                v_head_dim=32,
                kv_cache_dtype=torch.float16,
            ),
            window=16,
            state_layer_ids=(2,),
            state_geometry=StateGeometry(
                conv_state_shapes=((1, 1023),),
                conv_dtype=torch.float16,
                temporal_state_shape=(1, 1, 1),
                temporal_dtype=torch.float16,
            ),
            checkpoint_interval=4,
        ),
        page_size=4,
        fused_draft=placement,
    )
    strategy = StateSlotStrategy(
        radix_cache=False, extra_buffer=extra_buffer, overlap=True, lazy=lazy_tracking
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=tokens,
            window_tokens=tokens,
            state_slots=4 * (1 + strategy.initial_tracking_slots),
            state_strategy=strategy,
            max_running_requests=4,
            context_len=2 * tokens,
            req_to_token_row_width=2 * tokens,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=3,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=4,
            lazy_compaction=lazy_compaction,
            state_cache_params=SimpleNamespace(layers=(2,)),
        ),
    )
    return storage


class TestJointStatePrefillMemoryBudget(unittest.TestCase):
    def test_memory_clip_prices_a_fresh_request_state_like_acquire(self):
        """Regression: the memory clip prices a fresh request's state slots as
        acquire takes them (working slot plus initial tracking slots)."""
        from sglang.srt.mem_cache.kv.alloc import chain

        for tracking in (False, True):
            with self.subTest(tracking=tracking):
                storage = _multi_window_state_allocator(extra_buffer=tracking)
                allocator = storage.allocator
                fresh = Req("fresh", None, array("q", range(8)), SamplingParams())
                needed = storage.pending_state_slots(fresh)
                with unittest.mock.patch.object(
                    chain, "feasible", wraps=chain.feasible
                ) as fit:
                    allocator.max_new_tokens_for_memory(
                        8,
                        64,
                        token_capacity=allocator.available_size(),
                        sliding_window_size=16,
                        chunk_size=None,
                        **RETIRE_AT_ONCE,
                    )
                state = allocator.roles.state
                priced = {call.args[1][state] for call in fit.call_args_list}
                self.assertEqual(priced, {needed})


class TestSharedPrefillMemoryBudget(unittest.TestCase):
    def setUp(self):
        self.allocator = _shared_allocator()
        self.cache = _cache()
        self.budget = create_prefill_budget(self.allocator, self.cache)
        self.request = dict(
            extend_input_len=12,
            total_tokens=20,
            max_new_tokens=4,
            input_tokens=12,
            chunk_limit=16,
        )

    def test_stateless_admission_skips_request_pricing(self):
        budget = self.budget
        self.assertFalse(budget.has_state_slots)
        self.assertEqual(budget.request_held_state_slots(None), 0)
        self.assertEqual(budget.request_state_slots(None), 0)
        self.assertEqual(budget.state_slots_with_load_back(None), 0)

    def test_waiting_blocks_protect_all_pools_only_during_admission(self):
        budget = self.budget
        with budget.reserve_decode_blocks(count=2, block_size=budget.page_size):
            held = 2 * budget.page_size
            self.assertEqual(budget.total_offset, held)
            self.assertTrue(budget.window_offsets)
            self.assertEqual(set(budget.window_offsets.values()), {held})
            self.assertEqual(budget.current_offset, 0)
            budget.reserve(budget.price(PrefillWrite(12, 4)))
        expected = create_prefill_budget(self.allocator, self.cache)
        expected.reserve(expected.price(PrefillWrite(12, 4)))
        self.assertEqual(budget.total_offset, expected.total_offset)
        self.assertEqual(budget.window_offsets, expected.window_offsets)

    def test_pending_batch_cannot_spend_shared_bytes_twice(self):
        """A request priced beside a pending one is refused when only their
        combined reservation overruns the shared bytes, and pricing allocates
        nothing."""
        self.assertTrue(self.budget.check_prefill(**self.request)[0])
        self.budget.reserve(self.budget.price(PrefillWrite(12, 4, chunk_limit=16)))
        # Each side separately has room, but their combined reservation does not.
        self.assertGreater(
            self.allocator.full_attn_allocator.available_size()
            - self.budget.total_offset,
            20,
        )
        self.assertGreater(
            self.allocator.swa_attn_allocator.available_size()
            - self.budget.window_offsets[self.allocator.roles.window],
            16,
        )
        # The whole request no longer fits beside the pending one. It would fit
        # an empty pool, so it waits rather than being cut to a chunk.
        whole = {**self.request, "chunk_limit": None}
        self.assertEqual(self.budget.check_prefill(**whole), (False, None))
        self.assertEqual(self.budget.check_prefill(**self.request), (False, None))
        self.assertEqual(self.allocator.full_attn_allocator.allocated_count(), 0)
        self.assertEqual(self.allocator.swa_attn_allocator.allocated_count(), 0)

    def test_mixed_decode_reserves_both_sides(self):
        """Mixed decode rows are reserved in the token pool and in the window
        pool beside the request's own demand."""
        window = self.allocator.roles.window
        budgets = [
            create_prefill_budget(
                self.allocator, self.cache, num_mixed_decode_tokens=decode_tokens
            )
            for decode_tokens in (0, 4)
        ]
        for budget in budgets:
            budget.reserve(budget.price(PrefillWrite(12, 4, chunk_limit=16)))
        without, mixed = budgets
        self.assertGreater(mixed.total_offset, without.total_offset)
        self.assertGreater(mixed.current_offset, without.current_offset)
        self.assertGreater(mixed.window_offsets[window], without.window_offsets[window])

    def test_prefix_lock_changes_admission_without_rebuilding_budget(self):
        self.assertIsNotNone(self.allocator.alloc(24))
        self.cache.full_evictable_size = lambda: 24
        self.cache.window_evictable_size = lambda name: 24
        self.assertTrue(self.budget.check_prefill(**self.request)[0])
        # Locking the cached prefix removes its eviction credit.
        self.cache.full_evictable_size = lambda: 0
        self.cache.window_evictable_size = lambda name: 0
        self.assertEqual(self.budget.check_prefill(**self.request), (False, None))

    def test_host_swa_load_is_part_of_joint_demand(self):
        """Window rows restored from host count against every chunk of the
        request: it no longer fits whole, and is admitted at a smaller chunk."""
        self.assertEqual(self.budget.check_prefill(**self.request), (True, 16))
        # Behind a 32-token cached prefix whose window rows come back from host.
        request = {
            **self.request,
            "input_tokens": 44,
            "window_host_hit_lengths": {"window": 32},
        }
        self.assertEqual(
            self.budget.check_prefill(**{**request, "chunk_limit": None}),
            (False, None),
        )
        admitted, limit = self.budget.check_prefill(**request)
        self.assertTrue(admitted)
        self.assertLess(limit, 16)

    def test_shared_stats_pair_available_tokens_with_current_capacity(self):
        # Sub-pools whose free counts differ: the token pools and a state pool.
        storage = _multi_window_state_allocator(tokens=64)
        allocator = storage.allocator
        self.assertIsNotNone(allocator.alloc(12))
        owner, windows, state = allocator.sub_pool_roles()
        stats = {u.name: (u.capacity, u.available) for u in storage.usage()}
        held = {owner: 12, **dict.fromkeys(windows, 12), state: 0}
        for usage in (allocator.usage(), stats):
            for name, rows in held.items():
                capacity, free = usage[name]
                self.assertEqual(capacity - free, rows, name)
                self.assertEqual(free, allocator.estimated_units_available(name), name)


class TestSharedPrefillAdmission(unittest.TestCase):
    def _new_admission(self, page_size, pool_pages, *, ignore_eos=False):
        allocator = _shared_allocator(
            page_size=page_size, pool_tokens=pool_pages * page_size, window=page_size
        )
        # Each end may borrow the other's unused initial share.
        self.assertEqual(allocator.size_full, 2 * pool_pages * page_size)
        req = Req(
            rid="unaligned-prompt",
            origin_input_text=None,
            origin_input_ids=array("q", [1] * (page_size + 1)),
            sampling_params=SamplingParams(max_new_tokens=1, ignore_eos=ignore_eos),
        )
        req.refresh_fill_ids()

        cache = SimpleNamespace(
            session=None,
            sliding_window_size=page_size,
            window_retain_size=lambda component: page_size,
            disable=True,
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda component: 0,
            supports_prefix_sharing=lambda: False,
            window_checkpoint_interval=lambda: 0,
            window_reprefill_tail_tokens=lambda req=None: 0,
            transfers_in_flight=lambda: False,
            supports_mamba=lambda: False,
            # A disabled cache locks and accounts nothing.
            lock=lambda node: None,
            unlock=lambda lock: None,
            finish_storage_prefetch_admission=lambda *args, **kwargs: None,
        )
        adder = PrefillAdder(
            page_size=page_size,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=16 * page_size,
            rem_chunk_tokens=page_size,
        )
        return allocator, req, adder

    def test_unaligned_prompt_makes_progress_in_a_tight_pool(self):
        """In a pool that holds just what it needs, an unaligned prompt's last
        chunk completes it, and an ignore-EOS request enters an empty pool."""
        for page_size in (4, 64):
            with self.subTest(page_size=page_size, ignore_eos=False):
                allocator, req, adder = self._new_admission(page_size, pool_pages=6)
                req.prefix_len = len(allocator.alloc(page_size))
                last_chunk = KVDemand(
                    page_size + 2,
                    demand_windows(allocator, page_size + 2, page_size + 2),
                )
                self.assertTrue(allocator.admits(last_chunk))
                # Hold pages until the last chunk's demand just fits.
                while (filler := allocator.alloc(page_size)) is not None:
                    if not allocator.admits(last_chunk):
                        allocator.free(filler)
                        break

                self.assertIsNone(adder.add_chunked_req(req, adder.chunk_budget(req)))
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual(req.extend_end, len(req.full_untruncated_fill_ids))

            with self.subTest(page_size=page_size, ignore_eos=True):
                allocator, req, adder = self._new_admission(
                    page_size, pool_pages=5, ignore_eos=True
                )
                self.assertTrue(
                    allocator.admits(
                        KVDemand(
                            2 * page_size + 2,
                            demand_windows(allocator, 2 * page_size + 2, 2 * page_size),
                        ),
                    )
                )

                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(adder.can_run_list, [req])


def _state_cache():
    cache = _cache()
    cache.sliding_window_size = 16
    cache.supports_mamba = lambda: True
    cache.mamba_evictable_size = lambda: 0
    return cache


def _random_passes(allocator, cache, rng, *, passes=12, steps=8):
    """Drive budgets through randomized admission passes over ``allocator``:
    admission, the shape check, commitment, a continuation's chunk, the
    fixed-length decode check, a load-back's windows, and the pass state the
    scheduler asks between candidates. Memory and the evictable credit change
    between checks, as takes, frees and prefix locks change them. Returns
    every answer and the reservations they led to."""
    windows = allocator.window_pool_names()
    trace, held = [], []

    def request():
        return dict(
            extend_input_len=rng.choice((4, 9, 16, 30, 48)),
            max_new_tokens=rng.choice((0, 3, 16)),
            chunk_limit=rng.choice((None, 8, 16, 32)),
            state_slots=rng.choice((0, 1, 2)),
            cached=rng.choice((0, 4, 12)),
            extra=rng.choice((0, 4)),
            hits=rng.choice((None, {}, {windows[0]: 8}, {windows[-1]: 5})),
        )

    for _ in range(passes):
        budget = create_prefill_budget(allocator, cache)
        requests = [request() for _ in range(3)]
        for _ in range(steps):
            r = rng.choice(requests)
            extend, max_new = r["extend_input_len"], r["max_new_tokens"]
            extra = r["extra"]
            shape = dict(
                extend_input_len=extend,
                max_new_tokens=max_new,
                chunk_limit=r["chunk_limit"],
                state_slots=r["state_slots"],
            )
            trace.append(("more", budget.admits_more()))
            admitted, limit = budget.check_prefill(
                total_tokens=extend + max_new + 4 + extra,
                input_tokens=extend + r["cached"],
                window_host_hit_lengths=r["hits"],
                chunk_align=rng.choice((None, 8)),
                **shape,
            )
            cost = budget.price(
                PrefillWrite(
                    extra_tokens=extra,
                    window_host_hit_lengths=r["hits"],
                    admitted_chunk_limit=limit,
                    cached_tokens=r["cached"],
                    **shape,
                )
            )
            shaped = admitted and budget.can_allocate_prefill(cost)
            trace.append(("admit", admitted, limit, shaped))
            if shaped:
                budget.reserve(cost)
            elif r["chunk_limit"] is not None:
                trace.append(
                    ("chunk", budget.fit_chunk(_NO_ROW_REQ, chunk_align=8, **shape))
                )
            trace.append(
                (
                    "decode",
                    budget._decode_peak_fits(
                        DecodeProjection(
                            [DecodingRequest(8, 16)],
                            paged_input=extend + 4,
                            reserve_tokens=2,
                        ),
                        cached_tokens=r["cached"],
                        request_rows=0,
                        **shape,
                    ),
                )
            )
            budget.window_tokens(
                extend,
                max_new,
                purpose=rng.choice((DemandPurpose.ADMIT, DemandPurpose.LOAD_BACK)),
                chunk_limit=r["chunk_limit"],
                host_hit_lengths=r["hits"],
                cached_tokens=r["cached"],
            )
            trace.append(
                (
                    "reserved",
                    budget.total_offset,
                    budget.current_offset,
                    budget.pending_state_slots,
                    dict(budget.window_offsets),
                )
            )
            # A take or a free moves memory; a prefix lock moves the credit.
            if rng.random() < 0.3 and (tokens := allocator.alloc(4)) is not None:
                held.append(tokens)
            elif rng.random() < 0.2 and held:
                allocator.free(held.pop(rng.randrange(len(held))))
            credit = rng.choice((0, 0, 4, 8))
            cache.full_evictable_size = lambda credit=credit: credit
            window_credit = rng.choice((0, 0, 8))
            cache.window_evictable_size = lambda name, c=window_credit: c
    for tokens in held:
        allocator.free(tokens)
    return trace


class TestPassPricingReuse(unittest.TestCase):
    def test_reused_answers_decide_as_fresh_pricing(self):
        """Over the same randomized passes, a budget that reuses the
        allocator's answers within a memory state makes every decision, chunk
        limit and reservation that pricing every question afresh makes: the
        memory state key and the evictable credit are all an answer depends on
        beyond its question."""
        traces = []
        for reuse in (True, False):
            allocator = _multi_window_state_allocator(tokens=64).allocator
            with contextlib.ExitStack() as stack:
                if not reuse:
                    # A new memory state at every question: nothing is reused.
                    keys = itertools.count()
                    stack.enter_context(
                        patch.object(
                            type(allocator), "pricing_key", lambda self: next(keys)
                        )
                    )
                traces.append(
                    _random_passes(allocator, _state_cache(), random.Random(1))
                )
        reused, fresh = traces
        self.assertEqual(reused, fresh)
        self.assertEqual({e[1] for e in reused if e[0] == "admit"}, {True, False})


class _RetiringWindows(RadixCache):
    """A prefix-sharing tree whose windows the scheduler retires by its own
    rule (`ScheduleBatch.maybe_evict_swa`), each on its own cursor, counting
    the rows each window frees."""

    swa_retain_window = None

    def __init__(self, windows, *, page_size, rows, reprefill_tail=0):
        self.disable = False
        self.windows = dict(windows)
        self.reprefill_tail = reprefill_tail
        self.freed = dict.fromkeys(self.windows, 0)
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(rows).reshape(1, -1)
        )
        cache = self

        class Storage:
            # As a unified pool's storage: retire each window into its own frees.
            def advance(self, req, frontier, *, window, window_sub_pool, **kwargs):
                def free(ids, start_pos):
                    cache.freed[window_sub_pool] += len(ids)

                retire_window_rows(
                    req,
                    frontier,
                    window_sub_pool=window_sub_pool,
                    sliding_window_size=window,
                    page_size=page_size,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=None,
                    supports_prefix_sharing=kwargs["shares_prefixes"],
                    retain_floor=kwargs["retain_floor"],
                    eviction_interval=kwargs["eviction_interval"],
                    reprefill_tail_tokens=kwargs["reprefill_tail_tokens"],
                    free_segment=free,
                )

        self.token_to_kv_pool_allocator = SimpleNamespace(
            storage=Storage(),
            state=None,
            forward_steps=None,
            page_size=page_size,
            mamba_allocator=None,
            request_allocators={},
            window_pool_names=lambda: tuple(self.windows),
            free_group_begin=lambda: None,
            free_group_end=lambda: None,
        )

    def supports_swa(self):
        return True

    def supports_prefix_sharing(self):
        return True

    def window_lengths(self):
        return tuple(self.windows.items())

    def window_sub_pools(self):
        return self.window_lengths()

    def window_retention(self, req):
        return tuple((name, window, None) for name, window in self.windows.items())

    def window_retain_size(self, name):
        return self.windows[name]

    def window_checkpoint_interval(self):
        return 0

    def window_reprefill_tail_tokens(self, req=None):
        return self.reprefill_tail


class TestRunningDecodeReservation(CustomTestCase):
    def test_cached_admission_reserves_fixed_length_decode(self):
        # 900 tokens remain free. A new 600-token prompt with 100 output tokens
        # fits only if the running request can stop before its remaining 300.
        for ignore_eos, decoded, should_admit in (
            (True, 100, False),
            (True, 350, True),
            (False, 100, True),
        ):
            with (
                self.subTest(ignore_eos=ignore_eos, decoded=decoded),
                published_topology(),
            ):
                allocator = TokenToKVPoolAllocator(
                    2048, torch.bfloat16, "cpu", None, False
                )
                allocator.alloc(1148)
                cache = RadixCache.create_simulated(mock_allocator=allocator)
                running = Req(
                    "running",
                    None,
                    array("q", [1]),
                    SamplingParams(max_new_tokens=400, ignore_eos=ignore_eos),
                )
                running.output_ids.extend([1] * decoded)
                # An ignore-EOS candidate would project the decodes instead.
                waiting = Req(
                    "waiting",
                    None,
                    array("q", [2] * 600),
                    SamplingParams(max_new_tokens=100),
                )
                waiting.init_next_round_input(cache)
                adder = PrefillAdder(
                    page_size=1,
                    tree_cache=cache,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=SimpleNamespace(reqs=[running]),
                    estimator=DecodeTokenEstimator.fixed(0.1),
                    rem_input_tokens=8192,
                    rem_chunk_tokens=8192,
                )
                result = adder.add_one_req(
                    waiting, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(result.admitted, should_admit)
                self.assertEqual(bool(adder.can_run_list), should_admit)
                if not should_admit:
                    self.assertEqual(result.scan_verdict, AddReqResult.NO_TOKEN)

    def test_ignore_eos_admission_and_chunk_continuation_use_decode_projection(self):
        """When remaining_total is exhausted by exact-length decodes, exact
        waiters keep the queue open and exact chunked continuations advance
        while their own decode projection fits, while non-exact requests stay
        gated on remaining_total and chunked requests whose full remaining
        prompt plus decode projection do not fit still park."""

        def make_req(rid, prompt_len, max_new, *, ignore_eos, base):
            req = Req(
                rid,
                None,
                array("q", [base + (i % 97) for i in range(prompt_len)]),
                SamplingParams(max_new_tokens=max_new, ignore_eos=ignore_eos),
            )
            req.refresh_fill_ids()
            return req

        with published_topology():
            # 1. Queue stays open after admitting r_a when r_b fits projection,
            #    while a following non-ignore_eos request still returns NO_TOKEN.
            alloc = TokenToKVPoolAllocator(2048, torch.bfloat16, "cpu", None, False)
            cache = RadixCache.create_simulated(mock_allocator=alloc)
            r1 = make_req("r1", 400, 500, ignore_eos=True, base=100)
            r2 = make_req("r2", 400, 600, ignore_eos=True, base=300)
            alloc.alloc(400)
            alloc.alloc(400)
            r_a = make_req("r_a", 64, 200, ignore_eos=True, base=500)
            r_b = make_req("r_b", 64, 200, ignore_eos=True, base=700)
            r_eos = make_req("r_eos", 64, 200, ignore_eos=False, base=900)
            for req in (r_a, r_b, r_eos):
                req.init_next_round_input(cache)
            adder = PrefillAdder(
                page_size=1,
                tree_cache=cache,
                token_to_kv_pool_allocator=alloc,
                running_batch=SimpleNamespace(reqs=[r1, r2]),
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=4096,
                rem_chunk_tokens=4096,
            )
            out_a = adder.add_one_req(
                r_a, has_chunked_req=False, truncation_align_size=None
            )
            self.assertTrue(out_a.admitted)
            self.assertLess(adder.rem_total_tokens, 0)
            self.assertIs(out_a.scan_verdict, AddReqResult.CONTINUE)
            out_b = adder.add_one_req(
                r_b, has_chunked_req=False, truncation_align_size=None
            )
            self.assertTrue(out_b.admitted)
            self.assertIs(out_b.scan_verdict, AddReqResult.CONTINUE)
            out_eos = adder.add_one_req(
                r_eos, has_chunked_req=False, truncation_align_size=None
            )
            self.assertFalse(out_eos.admitted)
            self.assertIs(out_eos.scan_verdict, AddReqResult.NO_TOKEN)

            # 2. Chunked continuation advances within running-only headroom
            #    while non-ignore_eos still parks.
            alloc2 = TokenToKVPoolAllocator(3400, torch.bfloat16, "cpu", None, False)
            cache2 = RadixCache.create_simulated(mock_allocator=alloc2)
            c1 = make_req("c1", 400, 650, ignore_eos=True, base=100)
            c2 = make_req("c2", 400, 700, ignore_eos=True, base=300)
            c3 = make_req("c3", 400, 750, ignore_eos=True, base=500)
            for _ in range(3):
                alloc2.alloc(400)
            long_req = make_req("long", 1000, 100, ignore_eos=True, base=900)
            long_req.init_next_round_input(cache2)
            long_req.prefix_len = 200
            alloc2.alloc(200)
            long_req.kv.req_pool_idx = 0
            adder2 = PrefillAdder(
                page_size=1,
                tree_cache=cache2,
                token_to_kv_pool_allocator=alloc2,
                running_batch=SimpleNamespace(reqs=[c1, c2, c3]),
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=4096,
                rem_chunk_tokens=512,
            )
            adder2.add_chunked_req(long_req, adder2.chunk_budget(long_req))
            self.assertLess(adder2.rem_total_tokens, 0)
            self.assertFalse(adder2.chunked_req_waits)
            # Full remaining prompt (801) + projected peak (953) = 1754 <= 2000,
            # so the continuation takes its full 512-token chunk without parking.
            self.assertEqual(long_req.extend_end - long_req.prefix_len, 512)

            long_eos = make_req("long_eos", 1000, 100, ignore_eos=False, base=900)
            long_eos.init_next_round_input(cache2)
            long_eos.prefix_len = 200
            long_eos.kv.req_pool_idx = 1
            adder2b = PrefillAdder(
                page_size=1,
                tree_cache=cache2,
                token_to_kv_pool_allocator=alloc2,
                running_batch=SimpleNamespace(reqs=[c1, c2, c3]),
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=4096,
                rem_chunk_tokens=512,
            )
            adder2b.add_chunked_req(long_eos, adder2b.chunk_budget(long_eos))
            self.assertTrue(adder2b.chunked_req_waits)
            self.assertEqual(adder2b.can_run_list, [])

            # 3. Short-output continuation must not credit freeing its prompt KV.
            alloc3 = TokenToKVPoolAllocator(2000, torch.bfloat16, "cpu", None, False)
            cache3 = RadixCache.create_simulated(mock_allocator=alloc3)
            d1 = make_req("d1", 100, 1000, ignore_eos=True, base=100)
            d2 = make_req("d2", 100, 1000, ignore_eos=True, base=200)
            alloc3.alloc(100)
            alloc3.alloc(100)
            short_chunk = make_req("short_chunk", 800, 1, ignore_eos=True, base=500)
            short_chunk.init_next_round_input(cache3)
            short_chunk.prefix_len = 400
            alloc3.alloc(400)
            short_chunk.kv.req_pool_idx = 0
            adder3 = PrefillAdder(
                page_size=1,
                tree_cache=cache3,
                token_to_kv_pool_allocator=alloc3,
                running_batch=SimpleNamespace(reqs=[d1, d2]),
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=4096,
                rem_chunk_tokens=512,
            )
            adder3.add_chunked_req(short_chunk, adder3.chunk_budget(short_chunk))
            self.assertTrue(adder3.chunked_req_waits)
            self.assertEqual(adder3.can_run_list, [])

            # 4. With page_size > 1, a request within the empty-pool door clip
            #    (e.g. page 64, pool 640, prompt 64, max_new_tokens 500..511) is
            #    admitted instead of returning NO_TOKEN forever.
            from sglang.srt.mem_cache.allocator.paged import (
                PagedTokenToKVPoolAllocator,
            )

            for max_new, should_admit in ((500, True), (511, True), (512, False)):
                alloc4 = PagedTokenToKVPoolAllocator(
                    640, 64, torch.bfloat16, "cpu", None, False
                )
                cache4 = RadixCache.create_simulated(mock_allocator=alloc4)
                cache4.page_size = 64
                door_req = make_req(
                    f"door_{max_new}", 64, max_new, ignore_eos=True, base=1200
                )
                door_req.init_next_round_input(cache4)
                adder4 = PrefillAdder(
                    page_size=64,
                    tree_cache=cache4,
                    token_to_kv_pool_allocator=alloc4,
                    running_batch=SimpleNamespace(reqs=[]),
                    estimator=DecodeTokenEstimator.fixed(1.0),
                    rem_input_tokens=4096,
                    rem_chunk_tokens=4096,
                )
                out4 = adder4.add_one_req(
                    door_req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(out4.admitted, should_admit)

            # 5. Mixed chunks and prefill_decode_interval account for running
            #    decode steps executed between a chunked request's chunks.
            #    Running r1, r2 each have 100 left; cand has prompt 300 (3 chunks
            #    of 100), max_new=10. Without inter-chunk decodes, peak before
            #    cand frees is 11*3 = 33 (+301 paged_input = 334). With 2 extra
            #    chunks and 4 decode steps per chunk (start_delay=8), r1 and r2
            #    decode 18+1 tokens each before cand frees (peak=49, total=350).
            for decode_interval, should_admit in ((0, True), (4, False)):
                alloc5 = TokenToKVPoolAllocator(540, torch.bfloat16, "cpu", None, False)
                cache5 = RadixCache.create_simulated(mock_allocator=alloc5)
                m1 = make_req("m1", 100, 100, ignore_eos=True, base=2000)
                m2 = make_req("m2", 100, 100, ignore_eos=True, base=2200)
                alloc5.alloc(100)
                alloc5.alloc(100)
                cand = make_req("cand", 300, 10, ignore_eos=True, base=2500)
                cand.init_next_round_input(cache5)
                with get_context().override_server_args(
                    prefill_decode_interval=decode_interval
                ):
                    adder5 = PrefillAdder(
                        page_size=1,
                        tree_cache=cache5,
                        token_to_kv_pool_allocator=alloc5,
                        running_batch=SimpleNamespace(reqs=[m1, m2]),
                        estimator=DecodeTokenEstimator.fixed(1.0),
                        rem_input_tokens=4096,
                        rem_chunk_tokens=100,
                    )
                    out5 = adder5.add_one_req(
                        cand, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertEqual(out5.admitted, should_admit)

    def test_next_pass_reserves_running_window_growth(self):
        # The last pass admitted A, which now decodes. The tree owns A's prompt
        # (`protect_prefix`), so A holds no window row of its own yet, but its
        # decode regrows a window: those rows stay committed beside B, the same
        # request, which then fits in 76 tokens but not in 72. Dropping that
        # commitment, or crediting A's tree-owned prompt as window rows A
        # holds, admits B at 72 into rows A's decode takes.
        page, prompt = 4, 12

        def request(rid):
            req = Req(
                rid, None, array("q", [1] * prompt), SamplingParams(max_new_tokens=32)
            )
            req.refresh_fill_ids()
            return req

        def adder(allocator, cache, running):
            return PrefillAdder(
                page_size=page,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=SimpleNamespace(reqs=running),
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=1024,
                rem_chunk_tokens=16,
            )

        for pool_tokens, should_admit in ((72, False), (76, True)):
            with self.subTest(pool_tokens=pool_tokens):
                allocator = _shared_allocator(page_size=page, pool_tokens=pool_tokens)
                cache = SimpleNamespace(
                    **vars(_cache()),
                    supports_mamba=lambda: False,
                    lock=lambda node: None,
                    unlock=lambda lock: None,
                    finish_storage_prefetch_admission=lambda *args, **kwargs: None,
                )
                running = request("A")
                result = adder(allocator, cache, []).add_one_req(
                    running, has_chunked_req=False, truncation_align_size=None
                )
                self.assertTrue(result.admitted)
                self.assertEqual(result.scan_verdict, AddReqResult.CONTINUE)
                # A's prefill ran: the tree took its prompt and A sampled a token.
                self.assertIsNotNone(allocator.alloc(prompt))
                running.kv.req_pool_idx = 0
                running.kv.protect_prefix(prompt)
                running.kv.kv_allocated_len = running.kv.kv_committed_len = prompt
                running.output_ids.append(7)

                next_pass = adder(allocator, cache, [running])
                result = next_pass.add_one_req(
                    request("B"), has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(result.admitted, should_admit)
                self.assertEqual(bool(next_pass.can_run_list), should_admit)
                if not should_admit:
                    self.assertEqual(result.scan_verdict, AddReqResult.NO_TOKEN)

    def test_running_windows_cover_what_retirement_still_adds(self):
        # Each running reservation covers future retirement, with and without a
        # replay tail, without holding more than a retirement cycle beyond it.
        near_far = {"near": 8, "far": 20}
        for page, interval, lag, prompt, new_tokens, windows in (
            (1, 8, 1, 12, 96, near_far),
            (4, 1, 1, 16, 96, near_far),
            (1, 8, 3, 12, 40, {"big": 200}),
        ):
            for replay_tail in (0, max(windows.values())):
                with self.subTest(
                    page=page, interval=interval, lag=lag, tail=replay_tail
                ):
                    self._check_running_windows(
                        page, interval, lag, prompt, new_tokens, windows, replay_tail
                    )

    def _check_running_windows(
        self, page, interval, lag, prompt, new_tokens, windows, replay_tail
    ):
        cache = _RetiringWindows(
            windows,
            page_size=page,
            rows=prompt + new_tokens + lag,
            reprefill_tail=replay_tail,
        )
        req = SimpleNamespace(
            seqlen=0, decode_batch_idx=0, kv=ReqKvInfo(req_pool_idx=0)
        )
        req.kv.set_row_len(prompt)
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=cache.req_to_token_pool,
            token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
            forward_mode=ForwardMode.DECODE,
        )

        def held():
            rows = -(-req.kv.kv_allocated_len // page) * page
            return {name: rows - freed for name, freed in cache.freed.items()}

        states, commitments = [held()], []
        with (
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            patch.object(
                prefill_budget,
                "window_retirement",
                return_value=WindowRetirement(0, lag, interval),
            ),
        ):
            for step in range(new_tokens):
                # The last forward's token is pending: `step` tokens are out,
                # and the allocation leads the processed length by `lag`.
                budget = ChainPrefillBudget(cache.token_to_kv_pool_allocator, cache)
                budget.reserve_running_requests(
                    [req], max_new_tokens=[new_tokens - step]
                )
                commitments.append(dict(budget.window_offsets))
                if step == 0:
                    # The prefill's result comes in after the first pass.
                    req.kv.protect_prefix(prompt)
                req.decode_batch_idx = step
                req.seqlen = req.kv.kv_allocated_len - (lag - 1 if step else 0)
                batch.maybe_evict_swa()
                req.kv.allocate_decode(lag if step == 0 else 1)
                req.decode_batch_idx = step + 1
                states.append(held())
        for step, committed in enumerate(commitments):
            for name in windows:
                adds = max(s[name] for s in states[step:]) - states[step][name]
                at = f"window {name}, pass {step}"
                self.assertGreaterEqual(committed[name], adds, at)
                self.assertLessEqual(committed[name], adds + interval + lag + page, at)


class TestDecodeProjection(unittest.TestCase):
    """An exact-length request's future-memory check: every decode beside it
    runs to its end, fewest tokens left first, instead of the total."""

    def _admits(self, projection):
        """Whether a fixed pool of 1000 rows admits by ``projection`` alone;
        the total check would refuse it."""
        budget = PrefillBudget(
            SimpleNamespace(state=None, page_size=1, available_size=lambda: 1000),
            SimpleNamespace(supports_mamba=lambda: False, evictable_size=lambda: 0),
        )
        admitted, _ = budget.check_prefill(
            extend_input_len=1,
            total_tokens=1 << 30,
            max_new_tokens=1,
            input_tokens=1,
            chunk_limit=None,
            decode_projection=projection,
        )
        return admitted

    def _fits(self, available, *requests, upfront_tokens=0, headroom=1.0):
        """With ``available`` rows left after the candidate's prompt."""
        return self._admits(
            DecodeProjection(
                list(requests),
                paged_input=1000 - available,
                reserve_tokens=1,
                upfront_tokens=upfront_tokens,
                headroom=headroom,
            )
        )

    def test_shared_prefix_is_counted_once_and_freed_at_its_last_user(self):
        node = ("prefix", 100)
        # The prefix stays held until the later of its users finishes.
        first, last = DecodingRequest(1, 5, (node,)), DecodingRequest(50, 5, (node,))
        self.assertTrue(self._fits(46, first, last))
        self.assertFalse(self._fits(45, first, last))
        # It comes back once, not once per user.
        users = DecodingRequest(1, 5, (node,)), DecodingRequest(2, 5, (node,))
        self.assertTrue(self._fits(191, *users, DecodingRequest(300, 5)))
        self.assertFalse(self._fits(190, *users, DecodingRequest(300, 5)))

    def test_the_at_once_bound_admits_only_what_the_projection_admits(self):
        rng = random.Random(1)
        nodes = (("a", 100), ("b", 40), ("c", 7))
        bound_admits = 0
        for _ in range(2000):
            requests = [
                DecodingRequest(
                    rng.choice((4, 50, 400)) - rng.randint(0, 60),
                    rng.randint(0, 300),
                    tuple(rng.sample(nodes, rng.randint(0, 3))),
                )
                for _ in range(rng.randint(0, 8))
            ]
            upfront_tokens = rng.choice((0, rng.randint(0, 500)))
            headroom = rng.choice((1.0, 1.3))
            decode_tokens = upfront_tokens + sum(
                r.tokens_left + 1 for r in requests if r.tokens_left > 0
            )
            # Half land within a few rows of the bound, where an undercount shows.
            available = rng.choice(
                (
                    rng.randint(-50, 3000),
                    round(headroom * decode_tokens) + rng.randint(-3, 3),
                )
            )
            bound = DecodeProjection.at_once(
                decode_tokens,
                paged_input=1000 - available,
                reserve_tokens=1,
                headroom=headroom,
            )
            if self._admits(bound):
                bound_admits += 1
                self.assertTrue(
                    self._fits(
                        available,
                        *requests,
                        upfront_tokens=upfront_tokens,
                        headroom=headroom,
                    )
                )
        self.assertGreater(bound_admits, 100)

    def test_page_size_rounding_bounds_growth_and_credits_only_whole_pages(self):
        """With page_size > 1, decode growth rounds up per request and freed
        memory credits only whole pages, so the at-once bound stays valid."""
        # 10 short requests each need 1 whole page (64), not 3 raw tokens.
        proj = DecodeProjection(
            [DecodingRequest(2, 50) for _ in range(10)],
            paged_input=0,
            reserve_tokens=1,
            page_size=64,
        )
        self.assertEqual(proj.peak_tokens(), 640)
        # First request frees floor(50/64)*64 = 0; second frees floor(133/64)*64 = 128.
        staged = DecodeProjection(
            [
                DecodingRequest(10, 50),
                DecodingRequest(20, 133),
                DecodingRequest(100, 0),
            ],
            paged_input=0,
            reserve_tokens=1,
            page_size=64,
        )
        # Stage 0: 64*3=192; Stage 1: 64*2-0=128; Stage 2: 128*1-128=0.
        self.assertEqual(staged.peak_tokens(), 192)
        staged_late = DecodeProjection(
            [DecodingRequest(10, 50), DecodingRequest(20, 133)],
            paged_input=0,
            reserve_tokens=1,
            page_size=64,
        )
        self.assertEqual(staged_late.peak_tokens(), 128)
        # With larger final decode, only whole pages freed earlier reduce peak.
        staged_free = DecodeProjection(
            [DecodingRequest(10, 50), DecodingRequest(130, 133)],
            paged_input=0,
            reserve_tokens=1,
            page_size=64,
        )
        # Stage 0: 64*2=128; Stage 1: ceil(131/64)*64 - floor(50/64)*64 = 192 - 0 = 192.
        self.assertEqual(staged_free.peak_tokens(), 192)
        rng = random.Random(7)
        for page_size in (1, 16, 64):
            for _ in range(200):
                requests = [
                    DecodingRequest(
                        rng.randint(1, 200),
                        rng.randint(0, 300),
                        start_delay=rng.choice((0, 0, rng.randint(1, 20))),
                    )
                    for _ in range(rng.randint(1, 8))
                ]
                exact_sum = sum(
                    -(-(r.tokens_left + 1) // page_size) * page_size for r in requests
                )
                self.assertLessEqual(
                    DecodeProjection(
                        requests, paged_input=0, reserve_tokens=1, page_size=page_size
                    ).peak_tokens(),
                    DecodeProjection.at_once(
                        exact_sum, paged_input=0, reserve_tokens=1, page_size=page_size
                    ).peak_tokens(),
                )

    def test_peak_tokens_with_delays_matches_naive_reference(self):
        rng = random.Random(19)
        for page_size in (1, 16, 64):
            for _ in range(100):
                requests = [
                    DecodingRequest(
                        rng.randint(1, 200),
                        rng.randint(0, 300),
                        start_delay=rng.choice((0, 0, 0, 4, 8, rng.randint(1, 20))),
                    )
                    for _ in range(rng.randint(1, 12))
                ]
                finishes = sorted(
                    (r for r in requests if r.tokens_left > 0),
                    key=lambda r: r.start_delay + r.tokens_left,
                )
                naive_peak, freed = 0, 0
                for i, r in enumerate(finishes):
                    finish_step = r.start_delay + r.tokens_left
                    added = sum(
                        (
                            finish_step - q.start_delay + 1
                            if page_size <= 1
                            else -(-(finish_step - q.start_delay + 1) // page_size)
                            * page_size
                        )
                        for q in finishes[i:]
                        if finish_step > q.start_delay
                    )
                    naive_peak = max(naive_peak, added - freed)
                    freed += r.private_tokens // page_size * page_size
                got = DecodeProjection(
                    requests, paged_input=0, reserve_tokens=1, page_size=page_size
                ).peak_tokens()
                self.assertEqual(got, naive_peak)

    def test_paged_input_credits_owned_partial_page_room(self):
        allocator = _shared_allocator(page_size=64, pool_tokens=1024)
        cache = SimpleNamespace(
            **vars(_cache()),
            supports_mamba=lambda: False,
        )
        adder = PrefillAdder(
            page_size=64,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=1024,
            rem_chunk_tokens=None,
        )

        # Started chunked req: page 64, prompt 500, prefix_len 278 (42 tokens
        # free in owned last page). Remaining 222 - 42 = 180 -> 192 (3 pages).
        started = SimpleNamespace(
            full_untruncated_fill_ids=[0] * 500,
            prefix_len=278,
            kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=278, kv_committed_len=278),
        )
        overhead = adder.per_req_token_overhead
        self.assertEqual(adder._paged_input(started), 192 + overhead)

        # Unadmitted waiting req does not claim unowned partial-page room.
        waiting = SimpleNamespace(
            full_untruncated_fill_ids=[0] * 500,
            prefix_len=278,
            kv=ReqKvInfo(req_pool_idx=None, kv_allocated_len=0, kv_committed_len=0),
        )
        self.assertEqual(adder._paged_input(waiting), 256 + overhead)

    def test_overlap_in_flight_decode_token_counted_once(self):
        allocator = _shared_allocator(page_size=1, pool_tokens=1024)
        cache = SimpleNamespace(**vars(_cache()), supports_mamba=lambda: False)
        cache.supports_prefix_sharing = lambda: False
        adder = PrefillAdder(
            page_size=1,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=1024,
            rem_chunk_tokens=None,
        )
        # At admission time, 100 prompt + 5 output_ids has kv_committed_len=105
        # when a decode step is in flight, and 104 when idle.
        in_flight = SimpleNamespace(
            origin_input_ids=[1] * 100,
            output_ids=[2] * 5,
            sampling_params=SimpleNamespace(max_new_tokens=10, ignore_eos=True),
            beam_group=None,
            finished=lambda: False,
            kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=105, kv_committed_len=105),
        )
        idle = SimpleNamespace(
            origin_input_ids=[1] * 100,
            output_ids=[2] * 5,
            sampling_params=SimpleNamespace(max_new_tokens=10, ignore_eos=True),
            beam_group=None,
            finished=lambda: False,
            kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=104, kv_committed_len=104),
        )
        last_in_flight = SimpleNamespace(
            origin_input_ids=[1] * 100,
            output_ids=[2] * 5,
            sampling_params=SimpleNamespace(max_new_tokens=6, ignore_eos=True),
            beam_group=None,
            finished=lambda: False,
            kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=105, kv_committed_len=105),
        )
        adder.running_batch = SimpleNamespace(reqs=[in_flight, idle, last_in_flight])
        self.assertEqual(adder._tokens_left(in_flight), 4)
        self.assertEqual(adder._tokens_left(idle), 5)
        self.assertEqual(adder._tokens_left(last_in_flight), 1)
        projected = adder._decoding_requests([in_flight, idle, last_in_flight])
        self.assertEqual(projected[0].tokens_left, 4)
        self.assertEqual(projected[0].private_tokens, 105)
        self.assertEqual(projected[1].tokens_left, 5)
        self.assertEqual(projected[1].private_tokens, 104)
        self.assertEqual(projected[2].tokens_left, 1)
        self.assertEqual(projected[2].private_tokens, 105)


def _dllm_admission(allocator, cache, *, block_size):
    config = DllmConfig("LowConfidence", {}, block_size, 15, 2)
    adder = PrefillAdder(
        page_size=allocator.page_size,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=None,
        estimator=DecodeTokenEstimator.fixed(1.0),
        rem_input_tokens=2 * block_size,
        rem_chunk_tokens=None,
        block_tokens=block_quota(config, input_tokens=2 * block_size),
    )
    return DllmAdmission(config, adder)


class TestFixedPrefillMemoryBudget(unittest.TestCase):
    def _allocator(self, cls=SWATokenToKVPoolAllocator):
        allocator = object.__new__(cls)
        allocator.page_size = 4
        allocator._size_full = 128
        allocator._size_swa = 64
        allocator.full_available_size = lambda: 128
        allocator.swa_available_size = lambda: 64
        return allocator

    def test_fresh_block_checks_full_capacity_before_window_capacity(self):
        allocator = self._allocator()
        budget = create_prefill_budget(allocator, _cache())
        with patch.object(allocator, "swa_available_size", return_value=64) as window:
            self.assertFalse(budget.can_fit_block(None, width=132))
            window.assert_not_called()
            self.assertFalse(budget.can_fit_block(None, width=65))
            self.assertTrue(budget.can_fit_block(None, width=64))
            self.assertEqual(budget.max_extend_tokens(None, limit=128), 60)

    def test_dllm_window_shortage_blocks_only_fresh_rows(self):
        """FULL has room, but a fresh block needs a whole window allocation too."""
        setup_allocator_context()
        allocator = self._allocator()
        allocator.swa_available_size = lambda: 4
        admission = _dllm_admission(allocator, _cache(), block_size=8)
        adder = admission.adder

        def block(rid):
            req = Req(
                rid,
                None,
                array("q", range(8)),
                SamplingParams(max_new_tokens=8),
                dllm_config=DllmConfig("LowConfidence", {}, 8, 15, 2),
            )
            req.refresh_fill_ids()
            return req

        fresh = block("fresh")
        self.assertEqual(admission.add_staged(fresh), AddReqResult.NO_TOKEN)
        self.assertFalse(adder.can_run_list)

        retained = block("retained")
        retained.dllm_incomplete_ids = retained.origin_input_ids
        retained.kv.req_pool_idx = 1
        self.assertEqual(admission.add_staged(retained), AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [retained])
        self.assertEqual(adder.rem_block_tokens, 8)
        self.assertEqual(adder.memory_budget.remaining_window_tokens, 4)

        allocator.swa_available_size = lambda: 8
        admission.add_staged(fresh)
        self.assertEqual(adder.can_run_list, [retained, fresh])

    def test_separate_context_fits_window_before_first_canvas(self):
        setup_allocator_context()
        allocator = self._allocator()
        allocator.page_size = 256
        allocator._size_full = 4096
        allocator._size_swa = 1536
        allocator.full_available_size = lambda: 4096
        allocator.swa_available_size = lambda: 1536
        allocator.device = "cpu"
        cache = RadixCache.create_simulated(page_size=256, mock_allocator=allocator)
        cache.sliding_window_size = 1023
        cache.window_evictable_size = lambda component: 0
        config = DllmConfig(
            "Gemma4Renoise", {}, 256, 15, 2, requires_separate_context_encoding=True
        )
        req = Req(
            "context",
            None,
            array("q", [1] * 2048),
            SamplingParams(max_new_tokens=1),
            dllm_config=config,
        )
        req.init_next_round_input(cache)
        adder = PrefillAdder(
            page_size=256,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=2048,
            rem_chunk_tokens=None,
            block_tokens=2048,
        )
        outcome = DllmAdmission(config, adder).add_incoming(
            req, truncation_align_size=None
        )
        self.assertTrue(outcome.admitted)
        self.assertGreater(req.extend_end, 0)
        self.assertLessEqual(req.extend_end, 1280)

    def test_separate_context_cannot_wait_for_more_than_the_whole_window(self):
        setup_allocator_context()
        allocator = self._allocator()
        allocator.page_size = 32
        allocator._size_full = 4224
        allocator._size_swa = 1056
        allocator.full_available_size = lambda: 4224
        allocator.swa_available_size = lambda: 1056
        allocator.device = "cpu"
        cache = RadixCache.create_simulated(page_size=32, mock_allocator=allocator)
        cache.sliding_window_size = 1023
        cache.window_evictable_size = lambda component: 0
        config = DllmConfig(
            "Gemma4Renoise", {}, 256, 15, 2, requires_separate_context_encoding=True
        )
        req = Req(
            "context",
            None,
            array("q", [1] * 3167),
            SamplingParams(max_new_tokens=769),
            dllm_config=config,
        )
        req.init_next_round_input(cache)
        adder = PrefillAdder(
            page_size=32,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=4096,
            rem_chunk_tokens=None,
            block_tokens=4096,
        )
        admission = DllmAdmission(config, adder)

        # Four output blocks leave one token after window headroom.
        outcome = admission.add_incoming(req, truncation_align_size=None)
        self.assertFalse(outcome.admitted)
        self.assertEqual(outcome.scan_verdict, AddReqResult.UNSCHEDULABLE)

        # With the same free space in a larger pool, one page can return.
        allocator._size_swa = 1088
        outcome = admission.add_incoming(req, truncation_align_size=None)
        self.assertFalse(outcome.admitted)
        self.assertEqual(outcome.scan_verdict, AddReqResult.NO_TOKEN)
        allocator.swa_available_size = lambda: 1088
        self.assertTrue(
            admission.add_incoming(req, truncation_align_size=None).admitted
        )
        self.assertEqual(req.extend_end, 32)

    def test_separate_canvas_can_take_the_final_page(self):
        allocator = self._allocator()
        allocator.swa_available_size = lambda: 8
        budget = create_prefill_budget(allocator, _cache())
        self.assertTrue(budget.can_fit_block(None, width=8, check_current=True))
        self.assertEqual(budget.max_extend_tokens(None, limit=8), 4)

    def test_dllm_full_only_pool_needs_no_window_rows(self):
        setup_allocator_context()
        allocator = TokenToKVPoolAllocator(8, torch.bfloat16, "cpu", None, False)
        cache = RadixCache.create_simulated(mock_allocator=allocator)
        budget = create_prefill_budget(allocator, cache)
        self.assertTrue(budget.can_fit_block(None, width=8))
        allocator.alloc(1)
        self.assertFalse(budget.can_fit_block(None, width=8))

    def test_waiting_blocks_protect_both_fixed_pools(self):
        budget = create_prefill_budget(self._allocator(), _cache())
        full = budget.remaining_total
        window = budget.remaining_window_tokens
        with budget.reserve_decode_blocks(count=2, block_size=5):
            self.assertEqual(budget.remaining_total, full - 16)
            self.assertEqual(budget.remaining_window_tokens, window - 16)
        self.assertEqual(budget.remaining_total, full)
        self.assertEqual(budget.remaining_window_tokens, window)

    def test_ring_slot_is_reserved_once_per_request(self):
        """A chunked continuation takes no second ring slot, and the last
        exact ring slot remains admissible."""
        allocator = self._allocator()
        allocator._swa_req_ring = True
        allocator._swa_ring_cost = 32
        budget = create_prefill_budget(allocator, _cache())
        budget.reserve(budget.price(PrefillWrite(12, 4, chunk_limit=16)))
        remaining = budget.remaining_window_tokens
        budget.reserve(
            budget.price(
                PrefillWrite(12, 4, chunk_limit=16, is_chunked_continuation=True)
            )
        )
        self.assertEqual(budget.remaining_window_tokens, remaining)
        admitted, _ = budget.check_prefill(
            extend_input_len=4,
            total_tokens=12,
            max_new_tokens=4,
            input_tokens=4,
            chunk_limit=16,
        )
        self.assertTrue(admitted)

    def test_committed_rest_is_pending_not_allocated(self):
        """Committing a chunk's rest charges the FULL total and, without a
        ring, the window pool; none of it is allocated now."""
        for cls, ring, charges_total, charges_window in (
            (SWATokenToKVPoolAllocator, False, True, True),
            (PureSWATokenToKVPoolAllocator, False, True, True),
            (SWATokenToKVPoolAllocator, True, True, False),
            (PureSWATokenToKVPoolAllocator, True, False, False),
        ):
            with self.subTest(allocator=cls.__name__, ring=ring):
                offsets = []
                for commit in (False, True):
                    allocator = self._allocator(cls)
                    allocator._swa_req_ring = ring
                    allocator._swa_ring_cost = 32
                    budget = create_prefill_budget(allocator, _cache())
                    budget.reserve(
                        budget.price(
                            PrefillWrite(
                                8,
                                0,
                                chunk_limit=16,
                                unfinished_input_len=40,
                                deferred_max_new_tokens=2,
                                commit_unfinished=commit,
                            )
                        )
                    )
                    offsets.append(
                        (budget.total_offset, budget.swa_offset, budget.current_offset)
                    )
                (total_off, swa_off, cur_off), (total_on, swa_on, cur_on) = offsets
                self.assertEqual(total_on > total_off, charges_total)
                self.assertEqual(swa_on > swa_off, charges_window)
                self.assertEqual(cur_on, cur_off)


class _RingPrefillAllocator(PureSWATokenToKVPoolAllocator):
    def __init__(self, regions):
        self.page_size = regions.page_size
        self._size_full = 0
        self._size_swa = regions.total_pages * regions.page_size
        self._uocr_ring_regions = regions
        self.state = None
        # Ring allocations bypass the paged allocator, so its free list stays
        # full. Admission must read the ring regions instead of this stale view.
        self.swa_attn_allocator = SimpleNamespace(
            available_size=lambda: regions.total_pages * regions.page_size,
            clear=lambda: None,
        )


class TestUocrRingPrefillBudget(unittest.TestCase):
    @staticmethod
    def _allocator(regions):
        return _RingPrefillAllocator(regions)

    def test_budget_sees_ring_regions_and_pending_region_cost(self):
        regions = RingRegionAllocator(page_size=4, window=2, total_pages=8)
        allocator = self._allocator(regions)
        budget = create_prefill_budget(allocator, _cache())
        self.assertIsInstance(budget, UocrRingSWAPrefillBudget)
        self.assertEqual(allocator.swa_available_size(), 7 * 4)
        self.assertEqual(budget.remaining_window_tokens, 7 * 4)

        admitted, _ = budget.check_prefill(
            extend_input_len=18,
            total_tokens=18,
            max_new_tokens=0,
            input_tokens=18,
            chunk_limit=64,
        )
        self.assertTrue(admitted)
        budget.reserve(budget.price(PrefillWrite(18, 0, chunk_limit=64)))
        # 18-token prompt + 2-token window = 5 pages, charged once in full.
        self.assertEqual(budget.swa_offset, 5 * 4)

        admitted, _ = budget.check_prefill(
            extend_input_len=18,
            total_tokens=18,
            max_new_tokens=0,
            input_tokens=18,
            chunk_limit=64,
        )
        self.assertFalse(admitted)

        # A continuation already owns its region.
        budget.reserve(
            budget.price(
                PrefillWrite(8, 0, chunk_limit=64, is_chunked_continuation=True)
            )
        )
        self.assertEqual(budget.swa_offset, 5 * 4)

    def test_budget_rejects_fragmented_ring_region(self):
        regions = RingRegionAllocator(page_size=4, window=2, total_pages=8)
        # Three one-page live regions; free the middle one. Five pages are free
        # in total, but the largest contiguous run is four pages.
        self.assertIsNotNone(regions.alloc(2))
        middle = regions.alloc(2)
        self.assertIsNotNone(regions.alloc(2))
        regions.free_run(middle)
        allocator = self._allocator(regions)
        self.assertEqual(allocator.swa_available_size(), 5 * 4)
        budget = create_prefill_budget(allocator, _cache())
        admitted, _ = budget.check_prefill(
            extend_input_len=18,
            total_tokens=18,
            max_new_tokens=0,
            input_tokens=18,
            chunk_limit=64,
        )
        self.assertFalse(admitted)


class TestFixedPoolStateSlotBudget(CustomTestCase):
    """Fixed pools gate admission on state slots only when an external linker
    can pin evicted device state slots."""

    @staticmethod
    def _fixture(*, has_pinned: bool, free_slots: int, evictable_mamba: int):
        from sglang.srt.mem_cache.kv.state_storage import StateStorage
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        state_free = {"value": free_slots}
        slots = SimpleNamespace(
            schedulable_available_size=lambda: state_free["value"],
            slots_fit=lambda needed: state_free["value"] >= needed,
        )
        state = object.__new__(StateStorage)
        state.slots = slots
        state.pending_request_slots = lambda req_pool, req: 1

        allocator = SimpleNamespace(
            page_size=4,
            state=state,
            available_size=lambda: 256,
        )
        cache = object.__new__(UnifiedRadixCache)
        cache.req_to_token_pool = SimpleNamespace()
        cache.supports_mamba = lambda: True
        cache.request_mamba_only = False
        cache.full_evictable_size = lambda: 0
        cache.evictable_size = lambda: 0
        cache.mamba_evictable_size = lambda include_pinned=True: (
            evictable_mamba if not include_pinned else evictable_mamba + 4
        )
        cache.linker = (
            SimpleNamespace(cache_linker=SimpleNamespace(publishes_inserted_kv=True))
            if has_pinned
            else None
        )
        cache.evict_for_alloc = lambda demand: None
        return allocator, cache, state_free

    def test_fixed_pool_ignores_state_slots_without_pinned_device_slots(self):
        allocator, cache, _ = self._fixture(
            has_pinned=False, free_slots=0, evictable_mamba=0
        )
        budget = PrefillBudget(allocator, cache)
        self.assertFalse(budget.has_state_slots)
        self.assertTrue(budget.admits_more())
        self.assertTrue(budget.prepare_state_slots(1))

    def test_fixed_pool_state_slot_budget_tracks_unpinned_evictables_and_reservations(
        self,
    ):
        """State slots free or held by unpinned evictable entries are the
        budget; admission and the shape check agree on it, and reserving it
        all admits no more."""
        # 1 free slot + 1 unpinned evictable slot = 2 total schedulable state slots.
        allocator, cache, _ = self._fixture(
            has_pinned=True, free_slots=1, evictable_mamba=1
        )
        budget = PrefillBudget(allocator, cache)
        self.assertTrue(budget.has_state_slots)
        request = dict(
            extend_input_len=8, total_tokens=16, max_new_tokens=4, input_tokens=8
        )
        shape = dict(
            extra_tokens=-budget.page_size, extend_input_len=8, max_new_tokens=4
        )
        for state_slots, fits in ((2, True), (3, False)):
            with self.subTest(state_slots=state_slots):
                self.assertEqual(budget.state_slots_fit(state_slots), fits)
                admitted, _ = budget.check_prefill(
                    chunk_limit=16, state_slots=state_slots, **request
                )
                self.assertEqual(admitted, fits)
                self.assertEqual(
                    budget.can_allocate_prefill(
                        budget.price(
                            PrefillWrite(
                                chunk_limit=16, state_slots=state_slots, **shape
                            )
                        )
                    ),
                    fits,
                )

        budget.reserve(budget.price(PrefillWrite(8, 4, state_slots=2)))
        self.assertFalse(budget.admits_more())

    def test_prepare_state_slots_evicts_before_admitting_and_rejects_when_pinned(self):
        """Preparing state slots evicts to make room for the pending and new
        slots, and refuses when eviction frees nothing."""
        allocator, cache, state_free = self._fixture(
            has_pinned=True, free_slots=0, evictable_mamba=2
        )
        cache.evict_for_alloc = lambda demand: state_free.__setitem__(
            "value", state_free["value"] + 1
        )
        budget = PrefillBudget(allocator, cache)
        self.assertTrue(budget.prepare_state_slots(1))

        budget.reserve(budget.price(PrefillWrite(8, 4, state_slots=1)))
        cache.evict_for_alloc = lambda demand: None
        self.assertFalse(budget.prepare_state_slots(1))

    def test_direct_linker_mamba_hit_does_not_double_count_working_slot(self):
        """A direct external-linker Mamba load writes straight into the request's
        working slot, so a fresh request needs 1 working slot plus tracking slots."""
        from sglang.srt.mem_cache.kv.state_storage import StateStorage

        allocator, cache, _ = self._fixture(
            has_pinned=True, free_slots=1, evictable_mamba=0
        )
        allocator.state.pending_request_slots = (
            StateStorage.pending_request_slots.__get__(allocator.state, StateStorage)
        )
        cache.req_to_token_pool = SimpleNamespace(
            enable_mamba_extra_buffer=False, mamba_initial_tracking_slots=2
        )
        cache.linker = SimpleNamespace(
            cache_linker=SimpleNamespace(publishes_inserted_kv=True),
            has_hit=lambda rid: rid == "req-direct",
        )
        budget = PrefillBudget(allocator, cache)

        fresh_direct = SimpleNamespace(
            rid="req-direct",
            mamba_host_hit_length=1,
            kv=SimpleNamespace(holds_mamba=False, mamba_ping_pong_track_buffer=None),
        )
        self.assertEqual(budget.state_slots_with_load_back(fresh_direct), 1)
        cache.req_to_token_pool.enable_mamba_extra_buffer = True
        self.assertEqual(budget.state_slots_with_load_back(fresh_direct), 3)
        cache.req_to_token_pool.enable_mamba_extra_buffer = False
        held_direct = SimpleNamespace(
            rid="req-direct",
            mamba_host_hit_length=1,
            kv=SimpleNamespace(holds_mamba=True, mamba_ping_pong_track_buffer=None),
        )
        self.assertEqual(budget.state_slots_with_load_back(held_direct), 1)
        fresh_hicache = SimpleNamespace(
            rid="req-hicache",
            mamba_host_hit_length=1,
            kv=SimpleNamespace(holds_mamba=False, mamba_ping_pong_track_buffer=None),
        )
        self.assertEqual(budget.state_slots_with_load_back(fresh_hicache), 2)


if __name__ == "__main__":
    unittest.main()
