import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.managers.scheduler_components.prefill_admission as prefill_admission
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    max_bootstrap_input_len,
)
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement
from sglang.srt.mem_cache.page_interleave import PageShardSpec
from sglang.srt.mem_cache.prefill_budget import (
    ChainPrefillBudget,
    PrefillBudget,
    SWAPrefillBudget,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    largest_take,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

# Window rows retire at once here; the scheduler's window retirement is
# priced in test_request_demand.py.
RETIRE_AT_ONCE = dict(prefill_retire_lag=0, eviction_interval=1)


def setUpModule():
    for target in (
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        "sglang.srt.managers.scheduler.window_retirement",
    ):
        patcher = patch(target, return_value=WindowRetirement(0, 0, 1))
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


class _RecordingDelayer:
    """Duck-typed stand-in for PrefillDelayerSinglePassExecutor that records
    the local_prefillable value of every negotiate call and returns a fixed
    verdict."""

    def __init__(self, allow: bool):
        self.allow = allow
        self.calls = []

    def negotiate_should_allow_prefill(self, local_prefillable, **kwargs):
        self.calls.append(local_prefillable)
        return self.allow


class TestPrefillAdder(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.mock_tree_cache = self.create_tree_cache()
        self.mock_token_allocator = self.create_token_allocator()

    def create_tree_cache(
        self,
        *,
        full_evictable_size: int = 0,
        swa_evictable_size: int = 0,
        evictable_size: int = 0,
    ) -> MagicMock:
        tree_cache = MagicMock()
        tree_cache.full_evictable_size.return_value = full_evictable_size
        tree_cache.window_evictable_size.return_value = swa_evictable_size
        tree_cache.evictable_size.return_value = evictable_size
        tree_cache.disable = False
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        # Route lock/unlock through inc/dec_lock_ref so tests can hook those.
        tree_cache.lock.side_effect = lambda node: TreeLock(
            node, tree_cache.inc_lock_ref(node).to_dec_params()
        )
        tree_cache.unlock.side_effect = lambda lock: (
            lock is not None and tree_cache.dec_lock_ref(lock.node, lock.receipt)
        )
        tree_cache.buffer_pipeline = None
        tree_cache.window_checkpoint_interval.return_value = 0
        tree_cache.window_reprefill_tail_tokens.return_value = 0
        tree_cache.logical_page_size = 1
        return tree_cache

    def create_token_allocator(
        self,
        *,
        full_available_size: int = 0,
        swa_available_size: int = 0,
        available_size: int = 0,
        size_swa: int = 1_000_000,
    ) -> MagicMock:
        allocator = MagicMock()
        # Separate pools: the allocator's own hooks reclaim from the cache.
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.full_available_size.return_value = full_available_size
        allocator.swa_available_size.return_value = swa_available_size
        allocator.available_size.return_value = available_size
        allocator.size_swa = size_swa
        allocator.swa_req_ring = False
        allocator.request_slot_reserve.return_value = 0
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            PrefillBudget(allocator, tree_cache, **kwargs)
        )
        return allocator

    def create_running_batch(self, reqs=None) -> MagicMock:
        batch = MagicMock()
        batch.reqs = list(reqs or [])
        batch.filter_batch.return_value = None
        return batch

    def scheduling_order(self, *, schedule_low_priority_values_first: bool):
        """State the policy on the context, which is where the scheduler reads
        it: `preempt_to_schedule` takes no record to state it on."""
        override = get_context().override_server_args(
            schedule_low_priority_values_first=schedule_low_priority_values_first
        )
        override.install()
        self.addCleanup(override.restore)

    def create_mock_req(self, rid, priority, max_new_tokens, output_len=0, wait_time=0):
        req = MagicMock(spec=Req)
        req.kv = ReqKvInfo()
        req.rid = str(rid)
        req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        req.priority = priority
        req.prefix_len = 0
        req.bidir_prefix_len = -1
        # A spec=Req mock gets a per-instance class; derive extend_len like Req.
        type(req).extend_len = Req.extend_len
        req.extend_end = None
        req.full_untruncated_fill_ids = []
        req.output_ids = [0] * output_len
        req.sampling_params = SimpleNamespace(
            max_new_tokens=max_new_tokens, ignore_eos=False
        )
        req.time_stats = SimpleNamespace(wait_queue_entry_time=wait_time)
        req.arrival_processed_tokens = 0
        req.retracted_stain = False
        req.host_hit_length = 0
        req.window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.materialized_host_hit_len.return_value = 0
        req.fulfilled_storage_hit_len.return_value = 0
        req.finished.return_value = False
        req.needs_host_load_back.return_value = False
        req.beam_group = None
        req.last_node = MagicMock()
        return req

    def create_adder(self, running_batch, **kwargs):
        defaults = dict(
            page_size=1,
            tree_cache=self.mock_tree_cache,
            token_to_kv_pool_allocator=self.mock_token_allocator,
            running_batch=running_batch,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=None,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        defaults.update(kwargs)
        defaults["token_to_kv_pool_allocator"].page_size = defaults["page_size"]
        return PrefillAdder(**defaults)

    def create_shared_adder(self, *, num_mixed_decode_tokens=0, total_bytes=2048):
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.sliding_window_size = 8
        # The tree's target window slot retains its sliding window.
        self.mock_tree_cache.window_retain_size.side_effect = lambda component: 8
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_tree_cache.logical_page_size = 4
        allocator = build_test_unified_pools(
            device="cpu",
            kv_cache_dtype=torch.float16,
            head_num=1,
            head_dim=8,
            v_head_dim=8,
            swa_head_num=1,
            swa_head_dim=8,
            swa_v_head_dim=8,
            page_size=4,
            start_layer=0,
            end_layer=2,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            total_bytes=total_bytes,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        ).token_to_kv_pool_allocator
        self.mock_tree_cache.token_to_kv_pool_allocator = allocator
        return self.create_adder(
            self.create_running_batch(),
            page_size=4,
            rem_chunk_tokens=16,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            token_to_kv_pool_allocator=allocator,
        )

    def create_shared_req(self, rid, max_new_tokens=4):
        req = self.create_mock_req(rid, priority=0, max_new_tokens=max_new_tokens)
        req.sampling_params.ignore_eos = False
        req.window_host_hit_lengths = {}
        req.last_node = MagicMock()
        req.full_untruncated_fill_ids = list(range(12))
        return req

    def create_shortest_prefill_adder(self, *, chunk_tokens=4096, encoder_replay=False):
        override = get_context().override_server_args(
            schedule_policy="shortest-prefill-first",
            enable_encoder_swa_bounded_replay=encoder_replay,
        )
        override.install()
        self.addCleanup(override.restore)
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        return self.create_adder(
            self.create_running_batch(), page_size=256, rem_chunk_tokens=chunk_tokens
        )

    def test_chunk_cut_short_holds_its_rest_from_later_requests(self):
        self.create_shortest_prefill_adder()
        # At 512 tokens the chunk and its rest hold 5185 and the short request
        # needs 321 more; at the whole 1024 no chunk budget is left for it.
        for (chunk_tokens, available, admitted), ignore_eos in itertools.product(
            (
                (512, 5400, ["long"]),
                (512, 5600, ["long", "short"]),
                (1024, 5400, ["long"]),
            ),
            (False, True),
        ):
            with self.subTest(
                chunk_tokens=chunk_tokens, available=available, ignore_eos=ignore_eos
            ):
                self.mock_token_allocator.available_size.return_value = available
                long_req = self.create_mock_req("long", priority=0, max_new_tokens=1)
                long_req.origin_input_ids = long_req.full_untruncated_fill_ids = list(
                    range(6100)
                )
                long_req.prefix_len = 1024
                short = self.create_mock_req("short", priority=0, max_new_tokens=1)
                short.origin_input_ids = short.full_untruncated_fill_ids = list(
                    range(256)
                )
                short.sampling_params.ignore_eos = ignore_eos
                adder = self.create_adder(
                    self.create_running_batch(), page_size=64, rem_chunk_tokens=1024
                )
                self.assertIs(adder.add_chunked_req(long_req, chunk_tokens), long_req)
                result = adder.add_one_req(
                    short, has_chunked_req=True, truncation_align_size=None
                )
                self.assertEqual([r.rid for r in adder.can_run_list], admitted)
                if chunk_tokens == 512 and admitted == ["long"]:
                    self.assertEqual(result, AddReqResult.NO_TOKEN)

    def test_skipped_chunked_prefill_holds_its_rest_from_later_requests(self):
        self.create_shortest_prefill_adder()
        # The skipped rest holds 5185 tokens and the short request needs 321 more.
        for (available, admitted), ignore_eos in itertools.product(
            ((5400, []), (5600, ["short"])), (False, True)
        ):
            with self.subTest(available=available, ignore_eos=ignore_eos):
                self.mock_token_allocator.available_size.return_value = available
                long_req = self.create_mock_req("long", priority=0, max_new_tokens=1)
                long_req.origin_input_ids = list(range(6100))
                long_req.full_untruncated_fill_ids = long_req.origin_input_ids
                long_req.prefix_len = long_req.extend_end = 1024
                short = self.create_mock_req("short", priority=0, max_new_tokens=1)
                short.origin_input_ids = list(range(256))
                short.full_untruncated_fill_ids = short.origin_input_ids
                short.sampling_params.ignore_eos = ignore_eos
                adder = self.create_adder(
                    self.create_running_batch(), page_size=64, rem_chunk_tokens=1024
                )
                # 0 tokens skips the chunk.
                self.assertIs(adder.add_chunked_req(long_req, 0), long_req)
                self.assertFalse(adder.chunked_req_waits)
                adder.add_one_req(
                    short, has_chunked_req=True, truncation_align_size=None
                )
                self.assertEqual([r.rid for r in adder.can_run_list], admitted)

    def test_shortest_prefill_limit_leaves_room_for_waiting_requests(self):
        """The continuation's chunk limit leaves room for the shorter waiting
        requests, encoder replay rows of a hit included, so each is admitted
        whole beside it."""
        planner = SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        for encoder_replay in (False, True):
            with self.subTest(encoder_replay=encoder_replay):
                adder = self.create_shortest_prefill_adder(
                    encoder_replay=encoder_replay
                )
                continuation = self.create_shared_req("continuation")
                continuation.full_untruncated_fill_ids = list(range(16384))
                if encoder_replay:
                    hit = self.create_shared_req("hit")
                    hit.origin_input_ids = list(range(4096 + 1024))
                    hit.full_untruncated_fill_ids = hit.origin_input_ids
                    hit.num_matched_prefix_tokens = 4096
                    hit.prefix_len = 4096
                    hit.kv.req_pool_idx = None
                    hit.is_retracted = False
                    waiting = [hit]
                else:
                    waiting = [self.create_shared_req("a"), self.create_shared_req("b")]
                    for req, length in zip(waiting, [512, 1024]):
                        req.origin_input_ids = list(range(length))
                        req.full_untruncated_fill_ids = list(range(length))
                        req.num_matched_prefix_tokens = 0
                chunk_tokens = planner.next_chunk_tokens(
                    continuation,
                    waiting,
                    adder.chunk_budget(continuation),
                    adder.page_size,
                    processed_tokens=0,
                )
                self.assertIs(
                    adder.add_chunked_req(continuation, chunk_tokens), continuation
                )
                for req in waiting:
                    adder.add_one_req(
                        req, has_chunked_req=True, truncation_align_size=None
                    )
                self.assertEqual(adder.can_run_list, [continuation, *waiting])
                self.assertIsNone(adder.new_chunked_req)
                self.assertGreaterEqual(adder.rem_chunk_tokens, 0)
                self.assertGreaterEqual(adder.rem_total_tokens, 0)

    def test_a_second_unfinished_chunk_is_refused(self):
        """Only one chunked request is tracked: a request that needs a chunk
        while one is unfinished is refused and leaves the budget unchanged,
        also when a host miss turns it into one after selection."""
        for host_miss in (False, True):
            with self.subTest(host_miss=host_miss):
                adder = self.create_shortest_prefill_adder(chunk_tokens=512)
                req = self.create_shared_req("second-chunk")
                req.full_untruncated_fill_ids = list(range(1024))
                if host_miss:
                    # 256 tokens after the hit fit the chunk; the whole 1024 do not.
                    req.host_hit_length = 768
                    req.best_match_node = req.last_node
                    req.needs_host_load_back.return_value = True
                    self.mock_tree_cache.init_load_back.return_value = (
                        0,
                        req.last_node,
                    )
                before = adder.rem_total_tokens
                self.assertEqual(
                    adder.add_one_req(
                        req, has_chunked_req=True, truncation_align_size=None
                    ),
                    AddReqResult.OTHER,
                )
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(adder.new_chunked_req)
                self.assertIsNone(req.extend_end)
                self.assertEqual(adder.rem_total_tokens, before)

    def test_continuation_parks_when_decode_headroom_exhausts_budget(self):
        """A chunked continuation must not take KV reserved for running decodes;
        it waits instead of overcommitting the pool."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 3200
        running = [
            self.create_mock_req(f"decode{i}", priority=0, max_new_tokens=4096)
            for i in range(4)
        ]
        adder = self.create_adder(
            self.create_running_batch(running), page_size=64, rem_chunk_tokens=16384
        )
        req = self.create_shared_req("continuation")
        req.full_untruncated_fill_ids = list(range(100_000))
        self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req)), req)
        self.assertEqual(adder.can_run_list, [])

    def test_continuation_runs_no_chunk_when_mixed_decode_exhausts_chunk_budget(self):
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 1000

        def fixed_pool(decode_tokens):
            return self.create_adder(
                self.create_running_batch(),
                rem_chunk_tokens=16,
                num_mixed_decode_tokens=decode_tokens,
            )

        def shared_pool(decode_tokens):
            return self.create_shared_adder(num_mixed_decode_tokens=decode_tokens)

        # The shared pool rewires the tree cache mock, so it runs last.
        for make_adder in (fixed_pool, shared_pool):
            for decode_tokens in (16, 28, "grid"):
                with self.subTest(pool=make_adder.__name__, decode=decode_tokens):
                    adder = make_adder(0 if decode_tokens == "grid" else decode_tokens)
                    budget = adder.memory_budget
                    req = self.create_shared_req("continuation")
                    if decode_tokens == "grid":
                        # A chunk cut below the grid floors to nothing.
                        adder.mamba_chunk_grid = 64
                        adder.strict_chunk_grid = True
                        req.full_untruncated_fill_ids = list(range(40))
                    before = (budget.total_offset, budget.current_offset)
                    self.assertIs(
                        adder.add_chunked_req(req, adder.chunk_budget(req)), req
                    )
                    self.assertEqual(adder.can_run_list, [])
                    if decode_tokens == "grid":
                        self.assertIsNone(req.extend_end)
                        self.assertTrue(adder.chunked_req_waits)
                        self.assertEqual(
                            (budget.total_offset, budget.current_offset), before
                        )
                    else:
                        self.assertEqual(adder.chunk_budget(req), 0)
                        self.assertEqual(req.extend_end, req.prefix_len)
                        self.assertEqual(adder.counted_reqs, [req])
                        self.assertFalse(adder.chunked_req_waits)

    def test_sharded_continuation_ends_on_a_page(self):
        """Under KV sharding a continuation's chunk ends on a page boundary; a
        chunk budget shorter than the step to the next boundary still runs
        whole, so the continuation makes progress."""
        # Mixed decode rows leave a chunk budget of 7 (floored to a page) or 3
        # (shorter than a page).
        page, prefix_len = 4, 4
        for mixed_decode, aligned in ((1, True), (5, False)):
            with self.subTest(mixed_decode=mixed_decode):
                adder = self.create_sharded_adder(
                    chunk_tokens=8, num_mixed_decode_tokens=mixed_decode
                )
                chunk_budget = adder.rem_chunk_tokens
                req = self.create_sharded_req(
                    "continuation", prefix_len=prefix_len, extend_len=40
                )
                self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req)), req)
                self.assertGreater(req.extend_len, 0)
                if aligned:
                    self.assertEqual(req.extend_end % page, 0)
                else:
                    self.assertEqual(req.extend_len, chunk_budget)

    def test_exact_chunk_fill_keeps_mamba_chunks_page_aligned(self):
        # A Mamba checkpoint only lands on a page-aligned chunk end, so an
        # off-grid chunk leaves the rest of the prompt uncacheable. Without
        # prefix sharing nothing is cached, so the chunk stays exact.
        self.mock_token_allocator.available_size.return_value = 32768
        cases = ((False, True, 100), (True, True, 64), (True, False, 100))
        for supports_mamba, supports_prefix_sharing, expected in cases:
            with (
                self.subTest(
                    supports_mamba=supports_mamba,
                    supports_prefix_sharing=supports_prefix_sharing,
                ),
                patch.object(
                    prefill_admission, "_use_exact_chunk_fill", return_value=True
                ),
            ):
                self.mock_tree_cache.supports_mamba.return_value = supports_mamba
                self.mock_tree_cache.supports_prefix_sharing.return_value = (
                    supports_prefix_sharing
                )
                adder = self.create_adder(
                    self.create_running_batch(), page_size=64, rem_chunk_tokens=100
                )
                req = self.create_shared_req("chunked")
                req.full_untruncated_fill_ids = list(range(300))
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(req.extend_len, expected)

    def test_mamba_branch_cut_respects_prefill_alignment(self):
        """A branch below the cut alignment must not admit an empty chunk;
        skip the cut when it leaves no later state boundary to preserve."""
        self.mock_token_allocator.available_size.return_value = 32768
        self.mock_tree_cache.supports_mamba.return_value = True
        self.mock_tree_cache.page_size = 4
        for prefix, branch, alignment, expected in (
            (0, 4, 8, 8),
            (0, 8, 16, 16),
            (0, 12, 8, 16),
            (16, 20, 8, 8),
        ):
            with self.subTest(branch=branch, alignment=alignment):
                with get_context().override_server_args(
                    mamba_radix_cache_strategy="extra_buffer",
                    _mamba_cache_chunk_size=4,
                ):
                    req = self.create_mock_req("branch", 0, 1)
                    req.prefix_len = prefix
                    req.full_untruncated_fill_ids = list(range(prefix + 16))
                    req.mamba_branching_seqlen = branch
                    adder = self.create_adder(
                        self.create_running_batch(), page_size=4, rem_chunk_tokens=64
                    )
                    if prefix:
                        adder.add_chunked_req(req, adder.chunk_budget(req), alignment)
                    else:
                        adder.add_one_req(
                            req, has_chunked_req=False, truncation_align_size=alignment
                        )
                    self.assertIn(req, adder.can_run_list)
                    self.assertEqual(req.extend_len, expected)

    def test_continuation_respects_truncation_align_under_mixed_chunk(self):
        """A truncated continuation aligns to truncation_align_size when no
        Mamba branch cut applies, and commits its unfinished tail when alignment
        leaves chunk budget for another request."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        running = [self.create_mock_req("decode", priority=0, max_new_tokens=32)]
        for align, expected_len in ((256, 256), (4, 508), (None, 511)):
            with self.subTest(truncation_align_size=align):
                req = self.create_mock_req("long", priority=0, max_new_tokens=16)
                req.full_untruncated_fill_ids = list(range(1500))
                req.prefix_len = 256
                adder = self.create_adder(
                    self.create_running_batch(running),
                    page_size=16,
                    rem_chunk_tokens=512,
                    num_mixed_decode_tokens=1,
                )
                self.assertIs(
                    adder.add_chunked_req(req, adder.chunk_budget(req), align), req
                )
                self.assertEqual(req.extend_len, expected_len)
                if align is not None:
                    self.assertEqual(req.extend_len % align, 0)
                    self.assertEqual(req.extend_end % align, 0)

        # Alignment flooring from 511 -> 256 leaves 255 chunk tokens; committing
        # the unfinished tail prevents a later waiting request from overcommitting KV.
        self.mock_token_allocator.available_size.return_value = 1400
        req = self.create_mock_req("long-commit", priority=0, max_new_tokens=16)
        req.full_untruncated_fill_ids = list(range(1500))
        req.prefix_len = 256
        adder = self.create_adder(
            self.create_running_batch(running),
            page_size=16,
            rem_chunk_tokens=512,
            num_mixed_decode_tokens=1,
        )
        self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req), 256), req)
        self.assertEqual(req.extend_len, 256)
        self.assertGreater(adder.rem_chunk_tokens, 0)
        waiting = self.create_mock_req("waiter", priority=0, max_new_tokens=16)
        waiting.full_untruncated_fill_ids = list(range(128))
        result = adder.add_one_req(
            waiting, has_chunked_req=True, truncation_align_size=256
        )
        self.assertIs(result, AddReqResult.NO_TOKEN)
        self.assertEqual(adder.can_run_list, [req])

    def test_continuation_respects_truncation_align_with_planner_limit(self):
        """Planner next_chunk_tokens under shortest-prefill-first and uniboost
        never emits an unaligned continuation cut or stalls when the raw cap is
        shorter than truncation_align_size; 0-token skips still leave the pass open."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        for policy in ("shortest-prefill-first", "uniboost"):
            planner = SchedulePlanner(
                policy=policy,
                tree_cache=RadixCache.create_simulated(),
                enable_hierarchical_cache=False,
                enable_priority_scheduling=False,
                schedule_low_priority_values_first=False,
            )
            for num_short in (1, 5):
                with self.subTest(policy=policy, num_short=num_short):
                    long_req = self.create_shared_req("long")
                    long_req.origin_input_ids = long_req.full_untruncated_fill_ids = (
                        list(range(4096))
                    )
                    long_req.prefix_len = 512
                    waiting = []
                    for i in range(num_short):
                        short = self.create_shared_req(f"short-{i}")
                        short.origin_input_ids = short.full_untruncated_fill_ids = list(
                            range(100)
                        )
                        short.num_matched_prefix_tokens = 0
                        waiting.append(short)
                    adder = self.create_adder(
                        self.create_running_batch(),
                        page_size=16,
                        rem_chunk_tokens=512,
                    )
                    chunk_tokens = planner.next_chunk_tokens(
                        long_req,
                        waiting,
                        adder.chunk_budget(long_req),
                        adder.page_size,
                        processed_tokens=0,
                    )
                    self.assertGreater(chunk_tokens, 0)
                    self.assertLess(chunk_tokens, adder.rem_chunk_tokens)
                    self.assertIs(
                        adder.add_chunked_req(long_req, chunk_tokens, 256), long_req
                    )
                    self.assertEqual(long_req.extend_len, 256)
                    self.assertEqual(long_req.extend_end, 768)
                    # Shorter waiting request still fits in the remaining 256 tokens.
                    adder.add_one_req(
                        waiting[0], has_chunked_req=True, truncation_align_size=256
                    )
                    self.assertEqual(adder.can_run_list, [long_req, waiting[0]])

        # A 0-token planner skip still bypasses continuation fitting cleanly even
        # when truncation_align_size > 1, holding its rest for later candidates.
        skipped = self.create_shared_req("skipped")
        skipped.origin_input_ids = skipped.full_untruncated_fill_ids = list(range(4096))
        skipped.prefix_len = 512
        waiter = self.create_shared_req("waiter")
        waiter.origin_input_ids = waiter.full_untruncated_fill_ids = list(range(128))
        skip_adder = self.create_adder(
            self.create_running_batch(),
            page_size=16,
            rem_chunk_tokens=512,
        )
        self.assertIs(skip_adder.add_chunked_req(skipped, 0, 256), skipped)
        self.assertFalse(skip_adder.chunked_req_waits)
        self.assertEqual(skipped.extend_end, skipped.prefix_len)
        self.assertEqual(skip_adder.counted_reqs, [skipped])
        skip_adder.add_one_req(waiter, has_chunked_req=True, truncation_align_size=256)
        self.assertEqual(skip_adder.can_run_list, [waiter])

    def test_continuation_waits_or_progresses_when_budget_below_truncation_align(self):
        """When rem_chunk_tokens < truncation_align_size, a continuation waits
        if running/mixed work will free headroom, and otherwise makes progress
        when solo instead of deadlocking."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        running = [self.create_mock_req("decode", priority=0, max_new_tokens=32)]

        req = self.create_mock_req("wait", priority=0, max_new_tokens=16)
        req.full_untruncated_fill_ids = list(range(1024))
        req.prefix_len = 256
        waiting_adder = self.create_adder(
            self.create_running_batch(running),
            page_size=16,
            rem_chunk_tokens=256,
            num_mixed_decode_tokens=1,
        )
        budget = waiting_adder.memory_budget
        before = (budget.total_offset, budget.current_offset)
        self.assertIs(
            waiting_adder.add_chunked_req(req, waiting_adder.chunk_budget(req), 256),
            req,
        )
        self.assertEqual(waiting_adder.can_run_list, [])
        self.assertTrue(waiting_adder.chunked_req_waits)
        self.assertIsNone(req.extend_end)
        self.assertEqual((budget.total_offset, budget.current_offset), before)

        # Once running decode finishes, the full 256-token budget runs aligned.
        next_adder = self.create_adder(
            self.create_running_batch(),
            page_size=16,
            rem_chunk_tokens=256,
            num_mixed_decode_tokens=0,
        )
        self.assertIs(
            next_adder.add_chunked_req(req, next_adder.chunk_budget(req), 256), req
        )
        self.assertEqual(next_adder.can_run_list, [req])
        self.assertEqual(req.extend_len, 256)

        # Solo uncontended budget shorter than align still makes progress.
        solo_req = self.create_mock_req("solo", priority=0, max_new_tokens=16)
        solo_req.full_untruncated_fill_ids = list(range(1024))
        solo_req.prefix_len = 256
        solo_adder = self.create_adder(
            self.create_running_batch(),
            page_size=16,
            rem_chunk_tokens=128,
            num_mixed_decode_tokens=0,
        )
        self.assertIs(
            solo_adder.add_chunked_req(
                solo_req, solo_adder.chunk_budget(solo_req), 256
            ),
            solo_req,
        )
        self.assertEqual(solo_adder.can_run_list, [solo_req])
        self.assertEqual(solo_req.extend_len, 128)

    def test_continuation_does_not_split_final_chunk_with_truncation_align(self):
        """A continuation whose remaining prompt fits the pass finishes unsplit
        even when its remaining length is not a multiple of truncation_align_size."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        running = [self.create_mock_req("decode", priority=0, max_new_tokens=32)]
        for remaining in (132, 300):
            with self.subTest(remaining=remaining):
                req = self.create_mock_req("final", priority=0, max_new_tokens=16)
                req.full_untruncated_fill_ids = list(range(768 + remaining))
                req.prefix_len = 768
                adder = self.create_adder(
                    self.create_running_batch(running),
                    page_size=16,
                    rem_chunk_tokens=512,
                    num_mixed_decode_tokens=1,
                )
                self.assertIsNone(
                    adder.add_chunked_req(req, adder.chunk_budget(req), 256)
                )
                self.assertEqual(req.extend_len, remaining)
                self.assertEqual(req.extend_end, 768 + remaining)

    def test_continuation_solo_chain_budget_makes_progress_below_truncation_align(self):
        """On ChainPrefillBudget with less free KV than lcm(page_size, align),
        a solo continuation falls back to page-granule fitting instead of
        deadlocking, while a contended continuation still waits."""
        page_size = 16
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_tree_cache.sliding_window_size = 32
        self.mock_tree_cache.window_retain_size.side_effect = lambda component: 32
        self.mock_tree_cache.logical_page_size = page_size
        for has_running in (False, True):
            with self.subTest(has_running=has_running):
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
                    full_max_total_num_tokens=128,
                    swa_max_total_num_tokens=128,
                    enable_memory_saver=False,
                    need_sort=False,
                    lazy_compaction=True,
                ).token_to_kv_pool_allocator
                self.mock_tree_cache.token_to_kv_pool_allocator = allocator
                # Leave 128 total free tokens (< truncation_align_size=256).
                cap = largest_take(allocator)
                if cap > 128:
                    self.assertIsNotNone(allocator.alloc(cap - 128))
                if has_running:
                    self.assertIsNotNone(kv_storage_of(None, allocator).take_rows(1))
                adder = self.create_adder(
                    self.create_running_batch(),
                    page_size=page_size,
                    rem_chunk_tokens=512,
                    token_to_kv_pool_allocator=allocator,
                )
                req = self.create_shared_req("solo-chain")
                req.full_untruncated_fill_ids = list(range(600))
                req.prefix_len = 0
                self.assertIs(
                    adder.add_chunked_req(req, adder.chunk_budget(req), 256), req
                )
                if has_running:
                    self.assertEqual(adder.can_run_list, [])
                    self.assertTrue(adder.chunked_req_waits)
                else:
                    self.assertEqual(adder.can_run_list, [req])
                    self.assertGreater(req.extend_len, 0)
                    self.assertEqual(req.extend_len % page_size, 0)

    def test_continuation_preserves_kv_shard_granule_with_truncation_align(self):
        """Under page-interleaved KV sharding, truncation_align_size flooring
        never breaks kv_shard_granule page boundaries."""
        # kv_shard_granule=64, truncation_align_size=96 -> lcm(64, 96) = 192.
        for prefix_len, chunk_tokens, expected_len in (
            # 150 floors to 128 for kv_shard_granule; 128 < 192 keeps 128
            # (extend_end=192, aligned to 64) rather than 96 (extend_end=160).
            (64, 150, 128),
            # 256 fits lcm(64, 96)=192 -> both % 96 == 0 and extend_end % 64 == 0.
            (64, 256, 192),
            # Non-granule prefix_len=32: 32 + 96 = 128 (% 64 == 0) and 96 % 96 == 0.
            (32, 160, 96),
        ):
            with self.subTest(prefix_len=prefix_len, chunk_tokens=chunk_tokens):
                spec = PageShardSpec(
                    shard_rank=0,
                    shard_size=2,
                    page_size=64,
                    max_prefix_tokens=512,
                    chunk_tokens=chunk_tokens,
                )
                adder = self.create_sharded_adder(shard_spec=spec, allocator_size=4096)
                req = self.create_sharded_req(
                    "sharded-align", prefix_len=prefix_len, extend_len=1024
                )
                self.assertIs(
                    adder.add_chunked_req(req, adder.chunk_budget(req), 96), req
                )
                self.assertEqual(req.extend_len, expected_len)
                self.assertEqual(req.extend_end % 64, 0)

    def test_continuation_non_mixed_chunk_below_align_advances_with_running(self):
        """In non-mixed-chunk mode with plenty of KV, a chunk budget shorter
        than truncation_align_size advances instead of stalling on running
        decodes; when KV pressure trims the chunk below align, it waits."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        running = [self.create_mock_req("decode", priority=0, max_new_tokens=32)]

        # Plenty of KV, non-mixed chunk budget=128 < align=256: waiting frees
        # nothing, so advance with 128.
        self.mock_token_allocator.available_size.return_value = 32768
        req = self.create_mock_req("non-mixed", priority=0, max_new_tokens=16)
        req.full_untruncated_fill_ids = list(range(1024))
        req.prefix_len = 256
        adder = self.create_adder(
            self.create_running_batch(running),
            page_size=16,
            rem_chunk_tokens=128,
            num_mixed_decode_tokens=0,
        )
        self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req), 256), req)
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_len, 128)

        # KV pressure trims available chunk from 512 down to 128 < align=256
        # while a running decode holds KV: wait for KV to free.
        self.mock_token_allocator.available_size.return_value = 160
        req_kv = self.create_mock_req("kv-wait", priority=0, max_new_tokens=16)
        req_kv.full_untruncated_fill_ids = list(range(1024))
        req_kv.prefix_len = 256
        kv_adder = self.create_adder(
            self.create_running_batch(running),
            page_size=16,
            rem_chunk_tokens=512,
            num_mixed_decode_tokens=0,
        )
        self.assertIs(
            kv_adder.add_chunked_req(req_kv, kv_adder.chunk_budget(req_kv), 256),
            req_kv,
        )
        self.assertEqual(kv_adder.can_run_list, [])
        self.assertTrue(kv_adder.chunked_req_waits)

    def test_continuation_windows_retire_preserves_planner_limit_guard(self):
        """When windows_retire_behind_checkpoints is True, truncation_align_size
        does not force mamba_chunk_grid into chunk_tokens."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        adder = self.create_adder(
            self.create_running_batch(),
            page_size=16,
            rem_chunk_tokens=512,
        )
        adder.mamba_chunk_grid = 128
        adder.windows_retire_behind_checkpoints = True
        adder.strict_chunk_grid = True
        req = self.create_mock_req("win-retire", priority=0, max_new_tokens=16)
        req.full_untruncated_fill_ids = list(range(1024))
        req.prefix_len = 0
        # grid_continuation_limit rounds 32 up to min(128, remaining)=128 only
        # via its own rule, whereas chunk_tokens clamping uses align=16
        # rather than overriding the windows_retire_behind_checkpoints guard.
        self.assertIs(adder.add_chunked_req(req, 32, 16), req)
        self.assertEqual(req.extend_len, 128)

    def test_mamba_branch_keeps_bidir_prompt_whole(self):
        """A branch inside an indivisible prompt must not block its admission."""
        self.mock_token_allocator.available_size.return_value = 8192
        self.mock_tree_cache.supports_mamba.return_value = True
        self.mock_tree_cache.page_size = 1
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer", _mamba_cache_chunk_size=64
        ):
            req = self.create_mock_req("bidir", 0, 1)
            req.origin_input_ids = req.full_untruncated_fill_ids = list(range(512))
            req.bidir_prefix_len = 260
            req.mamba_branching_seqlen = 256
            adder = self.create_adder(
                self.create_running_batch(), rem_chunk_tokens=2048
            )
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            self.assertEqual(adder.can_run_list, [req])
            self.assertEqual(req.extend_len, 512)

    def test_mamba_branch_reserves_tail_and_decode(self):
        """An adjacent prefill must leave room for the rest of a forked request."""
        self.mock_token_allocator.available_size.return_value = 1024
        self.mock_tree_cache.supports_mamba.return_value = True
        self.mock_tree_cache.page_size = 1
        for prefix in (0, 64):
            with (
                self.subTest(prefix=prefix),
                get_context().override_server_args(
                    mamba_radix_cache_strategy="extra_buffer",
                    _mamba_cache_chunk_size=64,
                ),
            ):
                adder = self.create_adder(
                    self.create_running_batch(), rem_chunk_tokens=1024
                )
                req = self.create_mock_req("fork", 0, 128)
                req.full_untruncated_fill_ids = list(range(512))
                req.prefix_len = prefix
                req.mamba_branching_seqlen = 256
                if prefix:
                    self.assertIs(
                        adder.add_chunked_req(req, adder.chunk_budget(req)), req
                    )
                else:
                    adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertEqual(req.extend_end, 256)
                other = self.create_mock_req("other", 0, 1)
                other.full_untruncated_fill_ids = list(range(448))
                other.mamba_branching_seqlen = None
                result = adder.add_one_req(
                    other, has_chunked_req=True, truncation_align_size=None
                )
                self.assertEqual(result, AddReqResult.NO_TOKEN)
                self.assertEqual(adder.can_run_list, [req])

    def test_mamba_branch_cut_keeps_one_chunked_req(self):
        """A branch cut leaves chunk budget, yet a pass still admits only one
        chunked request, and a fork beside one is admitted whole."""
        self.mock_token_allocator.available_size.return_value = 32768
        self.mock_tree_cache.supports_mamba.return_value = True
        self.mock_tree_cache.page_size = 4
        # (rem_chunk_tokens, has_chunked_req, [(prompt_len, branch, extend_len)])
        cases = (
            (64, False, [(16, 8, 8), (200, None, None)]),
            (None, False, [(16, 8, 8), (32, 16, 32)]),
            (64, True, [(16, 8, 16)]),
        )
        for rem_chunk_tokens, has_chunked_req, shapes in cases:
            with self.subTest(
                rem_chunk_tokens=rem_chunk_tokens, has_chunked_req=has_chunked_req
            ):
                with get_context().override_server_args(
                    mamba_radix_cache_strategy="extra_buffer",
                    _mamba_cache_chunk_size=4,
                ):
                    adder = self.create_adder(
                        self.create_running_batch(),
                        page_size=4,
                        rem_chunk_tokens=rem_chunk_tokens,
                    )
                    for i, (prompt_len, branch, expected) in enumerate(shapes):
                        req = self.create_mock_req(i, 0, 1)
                        req.full_untruncated_fill_ids = list(range(prompt_len))
                        req.mamba_branching_seqlen = branch
                        adder.add_one_req(
                            req,
                            has_chunked_req=has_chunked_req,
                            truncation_align_size=None,
                        )
                        if expected is None:
                            self.assertNotIn(req, adder.can_run_list)
                        else:
                            self.assertIn(req, adder.can_run_list)
                            self.assertEqual(req.extend_len, expected)
                    truncated = [
                        r
                        for r in adder.can_run_list
                        if r.extend_end < len(r.full_untruncated_fill_ids)
                    ]
                    chunked = adder.new_chunked_req
                    self.assertEqual(truncated, [] if chunked is None else [chunked])

    def test_encoder_replay_rows_share_the_chunk(self):
        # A hit's replay rows run in the same step as its extend, so both must
        # fit the chunk: the MegaMoE token cap is sized from it.
        override = get_context().override_server_args(
            enable_encoder_swa_bounded_replay=True
        )
        override.install()
        self.addCleanup(override.restore)
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_token_allocator.available_size.return_value = 32768
        for prefix_len, rem_chunk, admitted in (
            (0, 1024, True),
            (64, 1024, True),
            (4096, 1024, True),
            (4096, 192, True),
            # The replay rows alone fill the chunk.
            (4096, 128, False),
        ):
            with self.subTest(prefix_len=prefix_len, rem_chunk=rem_chunk):
                adder = self.create_adder(
                    self.create_running_batch(),
                    page_size=64,
                    rem_chunk_tokens=rem_chunk,
                )
                req = self.create_shared_req(f"hit-{prefix_len}-{rem_chunk}")
                req.prefix_len = prefix_len
                req.full_untruncated_fill_ids = list(range(prefix_len + 4096))
                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                if not admitted:
                    self.assertEqual(result, AddReqResult.OTHER)
                    self.assertEqual(adder.can_run_list, [])
                    continue
                replay = prefill_admission.encoder_swa_replay.replay_len(prefix_len)
                self.assertGreater(req.extend_len, 0)
                self.assertLessEqual(req.extend_len + replay, rem_chunk)
                self.assertGreaterEqual(adder.rem_chunk_tokens, 0)

    def test_shared_continuation_takes_its_rows_and_commits_its_decode(self):
        """A finishing continuation takes the whole remainder now; its decode,
        committed at admission, is charged as pending, not as rows taken now,
        and its window commitment is what pricing the request charges."""
        adder = self.create_shared_adder()
        req = self.create_shared_req("continuation", max_new_tokens=80)
        self.assertIsNone(adder.add_chunked_req(req, adder.chunk_budget(req)))
        self.assertEqual(req.extend_end, len(req.full_untruncated_fill_ids))
        budget = adder.memory_budget
        self.assertGreaterEqual(budget.total_offset - budget.current_offset, 80)
        self.assertEqual(
            list(budget.window_offsets.values()),
            list(budget.window_tokens(12, 80).values()),
        )

    def _preemption_adder(self, params, *, low_values_first):
        """An adder whose running requests' decode reservations fill the pool."""
        running = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        self.scheduling_order(schedule_low_priority_values_first=low_values_first)
        running_batch = self.create_running_batch(running)
        adder = self.create_adder(running_batch, rem_chunk_tokens=64)
        full = sum(max_new_tokens for _, _, max_new_tokens in params)
        self.mock_token_allocator.full_available_size.return_value = full
        self.mock_token_allocator.available_size.return_value = full
        return adder, running

    def test_preemption_evicts_only_lower_priority_and_frees_the_room(self):
        """Preemption evicts the lowest-priority running request first, and
        only requests of lower priority, until the new request fits."""
        for low_values_first, params, new_priority, new_tokens, evicted in (
            (False, [("run1", 0, 50), ("run2", 1, 75), ("run3", 2, 100)], 1, 49, (0,)),
            (
                True,
                [
                    ("run1", 0, 50),
                    ("run2", 1, 75),
                    ("run3", 2, 100),
                    ("run4", 2, 125),
                    ("run4", 2, 125),
                ],
                1,
                75,
                (2,),
            ),
            # Evicting the one lower-priority request is not enough, and an
            # equal-priority request is not evicted for the rest.
            (False, [("run1", 0, 50), ("run2", 1, 75), ("run3", 2, 100)], 1, 120, ()),
        ):
            with self.subTest(low_values_first=low_values_first, new_tokens=new_tokens):
                adder, running = self._preemption_adder(
                    params, low_values_first=low_values_first
                )
                new_req = self.create_mock_req(
                    "new", priority=new_priority, max_new_tokens=new_tokens
                )
                self.assertEqual(
                    adder.preempt_to_schedule(new_req, MagicMock()), bool(evicted)
                )
                self.assertEqual(adder.preempt_list, [running[i] for i in evicted])
                if evicted:
                    self.assertGreaterEqual(adder.rem_total_tokens, new_tokens)

    def test_preemption_refused_evicts_no_one(self):
        """No running request is evicted for a request of no higher priority,
        for one the lower-priority requests cannot make room for, or while the
        unfinished chunked request waits and the pass admits no one."""
        params = [("run1", 0, 50), ("run2", 1, 75), ("run3", 2, 100)]
        for case, low_values_first, new_priority, new_tokens in (
            ("no lower priority", True, 2, 49),
            ("not enough room", True, 1, 110),
            ("chunk waits", False, 1, 49),
        ):
            with self.subTest(case):
                adder, _ = self._preemption_adder(
                    params, low_values_first=low_values_first
                )
                if case == "chunk waits":
                    continuation = self.create_mock_req(
                        "chunk", priority=0, max_new_tokens=1
                    )
                    continuation.full_untruncated_fill_ids = list(range(64))
                    self.assertIs(
                        adder.add_chunked_req(
                            continuation, adder.chunk_budget(continuation)
                        ),
                        continuation,
                    )
                    self.assertEqual(adder.can_run_list, [])
                before = adder.memory_budget.total_offset
                new_req = self.create_mock_req(
                    "new", priority=new_priority, max_new_tokens=new_tokens
                )
                self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))
                self.assertEqual(adder.preempt_list, [])
                self.assertEqual(adder.memory_budget.total_offset, before)

    def test_a_request_is_preempted_at_most_once(self):
        """A request preempted earlier in the pass is not preempted again."""
        adder, running = self._preemption_adder(
            [("req_prio_0", 0, 50), ("req_prio_1", 1, 75), ("req_prio_2", 2, 100)],
            low_values_first=False,
        )
        first = self.create_mock_req("first", priority=1, max_new_tokens=49)
        self.assertTrue(adder.preempt_to_schedule(first, MagicMock()))
        self.assertEqual(adder.preempt_list, [running[0]])
        before = adder.memory_budget.total_offset
        # Only req_prio_0, already preempted, has lower priority than this one.
        second = self.create_mock_req("second", priority=1, max_new_tokens=76)
        self.assertFalse(adder.preempt_to_schedule(second, MagicMock()))
        self.assertEqual(adder.preempt_list, [running[0]])
        self.assertEqual(adder.memory_budget.total_offset, before)

    def test_mixed_chunk_prefill_budgets(self):
        """Mixed decode rows share the chunk with the prefill: the verdict says
        CONTINUE while chunk budget remains and OTHER once it is spent."""
        self.mock_token_allocator.available_size.return_value = 1000
        decode_reqs = [
            self.create_mock_req(f"decode_{i}", priority=0, max_new_tokens=50)
            for i in range(8)
        ]
        # (running decodes, prompts admitted in turn, verdict after each)
        for num_decodes, prompts, verdicts in (
            (8, [56], [AddReqResult.OTHER]),
            (5, [56, 3], [AddReqResult.CONTINUE, AddReqResult.OTHER]),
        ):
            with self.subTest(num_decodes=num_decodes):
                running = decode_reqs[:num_decodes]
                adder = self.create_adder(
                    self.create_running_batch(running),
                    rem_input_tokens=200,
                    rem_chunk_tokens=64,
                    num_mixed_decode_tokens=len(running),
                )
                for i, (prompt, verdict) in enumerate(zip(prompts, verdicts)):
                    req = self._create_delayer_req(
                        prompt, rid=f"req{i}", max_new_tokens=16
                    )
                    result = adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                    self.assertEqual(len(adder.can_run_list), i + 1)
                    self.assertEqual(result, verdict)
                    self.assertGreaterEqual(adder.rem_chunk_tokens, 0)

    def test_a_later_admitted_request_is_in_the_next_projection(self):
        """An ignore-EOS request's decode projection counts every request
        admitted before it in the pass, one of an estimated length whole."""
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_token_allocator.available_size.return_value = 1000
        adder = self.create_adder(self.create_running_batch(), new_token_ratio=0.3)
        reqs = []
        for rid, max_new_tokens, ignore_eos in (
            ("first", 10, True),
            ("second", 400, False),
            ("third", 398, True),
        ):
            req = self.create_mock_req(rid, priority=0, max_new_tokens=max_new_tokens)
            req.sampling_params.ignore_eos = ignore_eos
            req.origin_input_ids = req.full_untruncated_fill_ids = list(range(100))
            reqs.append(req)
        first, second, third = reqs
        for req in (first, second):
            self.assertEqual(
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                ),
                AddReqResult.CONTINUE,
            )
        self.assertEqual(
            adder.add_one_req(third, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [first, second])

    def test_only_exact_length_decodes_are_projected(self):
        """A decode of an estimated length is charged from the start as the
        total budget charges it, and frees nothing; a beam request is not
        projected."""
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.supports_mamba.return_value = False

        def req(rid, max_new_tokens, ignore_eos, output_len=0, beam=False):
            r = self.create_mock_req(
                rid, priority=0, max_new_tokens=max_new_tokens, output_len=output_len
            )
            r.sampling_params.ignore_eos = ignore_eos
            r.origin_input_ids = r.full_untruncated_fill_ids = list(range(100))
            if beam:
                r.beam_group = MagicMock()
                r.beam_group.decode_slot_budget.return_value = None
            return r

        def admits(available, running, candidate, new_token_ratio):
            self.mock_token_allocator.available_size.return_value = available
            adder = self.create_adder(
                self.create_running_batch([running]), new_token_ratio=new_token_ratio
            )
            adder.add_one_req(
                candidate, has_chunked_req=False, truncation_align_size=None
            )
            return candidate in adder.can_run_list

        # Its 600 tokens left at ratio 0.3 are charged 180, though its output
        # already passes 1000 * 0.3.
        for available, admitted in ((292, False), (293, True)):
            with self.subTest("estimated", available=available):
                running = req("running", 1000, False, output_len=400)
                self.assertEqual(
                    admits(available, running, req("c", 10, True), 0.3), admitted
                )
        # The projection admits the exact request where the total check turns
        # the beam one away.
        for candidate, admitted in (
            (req("exact", 10, True), True),
            (req("beam", 10, True, beam=True), False),
        ):
            with self.subTest(candidate.rid):
                running = req("running", 1000, True)
                self.assertEqual(admits(1003, running, candidate, 1.0), admitted)

    def create_sharded_adder(
        self,
        *,
        chunk_tokens=16,
        max_prefix_tokens=16,
        shard_spec=None,
        allocator_size=1024,
        **kwargs,
    ):
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        if shard_spec is None:
            shard_spec = PageShardSpec(
                shard_rank=0,
                shard_size=2,
                page_size=4,
                max_prefix_tokens=max_prefix_tokens,
                chunk_tokens=chunk_tokens,
            )
        if shard_spec.shard_size == 1:
            allocator = TokenToKVPoolAllocator(
                size=allocator_size,
                dtype=torch.int64,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
        else:
            allocator = PageInterleavePoolAllocator(
                size=allocator_size,
                physical_page_size=shard_spec.page_size,
                shard_size=shard_spec.shard_size,
                dtype=torch.int64,
                device="cpu",
                kvcache=None,
                need_sort=False,
                shard_spec=shard_spec,
            )
        return self.create_adder(
            self.create_running_batch(),
            page_size=shard_spec.page_size,
            rem_chunk_tokens=shard_spec.chunk_tokens,
            token_to_kv_pool_allocator=allocator,
            **kwargs,
        )

    def create_sharded_req(self, rid, *, prefix_len=12, extend_len=4):
        req = self.create_shared_req(rid, max_new_tokens=1)
        req.prefix_len = prefix_len
        req.full_untruncated_fill_ids = list(range(prefix_len + extend_len))
        return req

    def test_sharded_admission_defers_prefix_scratch_overflow(self):
        """A request whose prefix overflows the sharded assembly scratch is
        refused with the budget unchanged, and leaves the chunk scratch to a
        request without a prefix."""
        adder = self.create_sharded_adder()
        first = self.create_sharded_req("first")
        second = self.create_sharded_req("second")
        self.assertEqual(
            adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        remaining = (adder.rem_total_tokens, adder.rem_chunk_tokens)

        # Both requests fit KV capacity, but prefix scratch fits only one.
        self.assertEqual(
            adder.add_one_req(
                second, has_chunked_req=False, truncation_align_size=None
            ),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [first])
        self.assertIsNone(second.extend_end)
        self.assertEqual((adder.rem_total_tokens, adder.rem_chunk_tokens), remaining)

        third = self.create_sharded_req("no-prefix", prefix_len=0)
        self.assertEqual(
            adder.add_one_req(third, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        self.assertEqual(adder.can_run_list, [first, third])

    def test_bootstrap_limit_is_the_admission_boundary(self):
        """The P/D bootstrap check rejects every prompt that admission can
        never fit, so none of them waits in the queue forever."""
        page_size, tokens_per_rank = 64, 16384
        for shard_size in (1, 2, 4):
            capacity = shard_size * tokens_per_rank
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.request_retirer = SimpleNamespace(retire_unadmitted=MagicMock())
            queue.max_input_len = max_bootstrap_input_len(
                capacity=capacity, page_size=page_size, shard_size=shard_size
            )
            limit = queue.max_input_len
            # Every request fits the limit; an ignore_eos request's decode
            # projection, the strictest check, refuses one token more.
            for prompt_len, ignore_eos, fits in (
                (limit, False, True),
                (limit, True, True),
                (limit + 1, True, False),
            ):
                with self.subTest(
                    shard_size=shard_size, prompt_len=prompt_len, ignore_eos=ignore_eos
                ):
                    self.mock_tree_cache.disable = ignore_eos
                    spec = PageShardSpec(
                        shard_rank=0,
                        shard_size=shard_size,
                        page_size=page_size,
                        max_prefix_tokens=capacity,
                        chunk_tokens=8192,
                    )
                    adder = self.create_sharded_adder(
                        shard_spec=spec,
                        allocator_size=tokens_per_rank,
                        rem_input_tokens=capacity,
                    )
                    # PD prefill runs every request with max_new_tokens=1.
                    req = self.create_sharded_req(
                        "boundary", prefix_len=0, extend_len=prompt_len
                    )
                    req.origin_input_ids = req.full_untruncated_fill_ids
                    req.sampling_params.ignore_eos = ignore_eos
                    req.return_logprob = False
                    req.time_stats.trace_ctx = MagicMock()

                    result = adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                    self.assertEqual(req in adder.can_run_list, fits)
                    if not fits:
                        self.assertEqual(result, AddReqResult.NO_TOKEN)
                    self.assertEqual(
                        queue._check_if_req_exceed_kv_capacity(req), not fits
                    )

    def test_sharded_admission_reserves_scratch_before_load_back(self):
        """A queued H2D must be consumed by its own batch, whose prefix gather
        waits on the load: a host hit the scratch cannot hold never loads."""
        adder = self.create_sharded_adder()
        first = self.create_sharded_req("first")
        self.assertEqual(
            adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        req = self.create_sharded_req("host-hit", prefix_len=0, extend_len=16)
        req.host_hit_length = 12
        req.needs_host_load_back = MagicMock(return_value=True)
        req.best_match_node = req.last_node

        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.mock_tree_cache.init_load_back.assert_not_called()
        self.assertEqual(adder.can_run_list, [first])

    def _swa_budget_adder(self, *, page_size, **kwargs):
        """An adder whose allocator builds a window-pool budget."""
        self.mock_token_allocator.create_prefill_budget.side_effect = (
            lambda tree_cache, **budget_kwargs: SWAPrefillBudget(
                self.mock_token_allocator, tree_cache, **budget_kwargs
            )
        )
        return self.create_adder(
            self.create_running_batch(), page_size=page_size, **kwargs
        )

    def test_swa_continuation_leaves_a_page_for_alloc_extend(self):
        """alloc_extend takes a page beyond the chunk from the window pool: a
        continuation's chunk leaves it, and with no more than that page free
        the continuation waits instead of bypassing the window budget."""
        page = 64
        for rem_swa, admitted in ((100, True), (page, False)):
            with self.subTest(rem_swa=rem_swa):
                self.mock_token_allocator.swa_available_size.return_value = rem_swa
                self.mock_token_allocator.full_available_size.return_value = 100_000
                self.mock_token_allocator.available_size.return_value = 100_000
                self.mock_tree_cache.sliding_window_size = 128
                adder = self._swa_budget_adder(page_size=page, rem_chunk_tokens=2048)
                req = self.create_mock_req("chunked", priority=0, max_new_tokens=128)
                req.full_untruncated_fill_ids = list(range(500))

                self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req)), req)
                if admitted:
                    self.assertGreater(req.extend_len, 0)
                    self.assertLessEqual(req.extend_len + page, rem_swa)
                else:
                    self.assertIsNone(req.extend_end)
                    self.assertEqual(adder.can_run_list, [])

    def test_swa_admission_admits_short_cached_resume_at_two_window_pool(self):
        # Livelock regression (real incident). At an SWA pool ~= 2 sliding
        # windows, a cached-prefix resume matches >= 1 window (locked, excluded
        # from rem_swa) and has only a short uncached tail + a little decode
        # left. Its window demand is the tail and decode, not a second window,
        # so it fits and is admitted instead of being rejected every pass.
        WINDOW, PAGE, REM_SWA = 128, 8, 100
        PREFIX, EXTEND = 200, 16  # cached prefix > window; short uncached tail
        self.mock_token_allocator.swa_available_size.return_value = REM_SWA
        self.mock_token_allocator.full_available_size.return_value = 100_000
        self.mock_token_allocator.available_size.return_value = 100_000
        self.mock_tree_cache.sliding_window_size = WINDOW
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        adder = self._swa_budget_adder(page_size=PAGE)

        req = self.create_mock_req(
            "resume", priority=0, max_new_tokens=40, output_len=10
        )
        req.prefix_len = PREFIX
        req.full_untruncated_fill_ids = list(range(PREFIX + EXTEND))

        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIn(req, adder.can_run_list)

    def test_load_back_delivery_mismatch_reselects_the_prefill_shape(self):
        # Two incidents: a load that delivers nothing left the SWA gate sized
        # for the tail and the allocator OOMed; a cache-mode load that also
        # surfaces FULL device tokens behind a host-only SWA window tripped a
        # strict promised==loaded check and crashed the scheduler.
        WINDOW, PAGE = 128, 8
        SPAN, HOST_HIT = 1024, 1016
        self.mock_tree_cache.sliding_window_size = WINDOW
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False

        def run(delivered: int, remaining_after_load: int = 100_000):
            self.mock_token_allocator.full_available_size.return_value = 100_000
            self.mock_token_allocator.available_size.return_value = 100_000
            self.mock_token_allocator.swa_available_size.return_value = 400
            adder = self._swa_budget_adder(page_size=PAGE)
            req = self.create_mock_req("dropped-fetch", priority=0, max_new_tokens=8)
            req.full_untruncated_fill_ids = list(range(SPAN))
            req.host_hit_length = HOST_HIT
            req.window_host_hit_lengths = {"swa": WINDOW}
            req.needs_host_load_back.return_value = True
            req.best_match_node = MagicMock()
            req.kv.cache_protected_len = 0

            def load_back(params):
                self.mock_token_allocator.full_available_size.return_value = (
                    remaining_after_load
                )
                if remaining_after_load == 0:
                    self.mock_token_allocator.swa_available_size.return_value = 0
                return delivered, req.last_node

            self.mock_tree_cache.init_load_back.side_effect = load_back
            verdict = adder.add_one_req(
                req, has_chunked_req=False, truncation_align_size=None
            )
            return verdict, list(adder.can_run_list), req

        # Promise kept: only the 8-token tail is prefilled, which fits.
        _, admitted, _ = run(HOST_HIT)
        self.assertEqual(len(admitted), 1)
        # Nothing delivered: the whole span is prefilled and no longer fits, so
        # admission must decline rather than OOM the pool.
        verdict, admitted, _ = run(0)
        self.assertIs(verdict, AddReqResult.NO_TOKEN)
        self.assertEqual(admitted, [])
        # Over-delivery: admitted from the loaded prefix to the end, though the
        # loaded prefix now pins what the budget counted as free.
        _, admitted, req = run(HOST_HIT + 4, remaining_after_load=0)
        self.assertEqual(len(admitted), 1)
        self.assertEqual((req.prefix_len, req.extend_end), (HOST_HIT + 4, SPAN))

    def _build_hicache_restore_admission(
        self,
        *,
        restored_tokens=0,
        restored_swa_tokens=0,
        available_swa=4096,
        chunk_tokens=16384,
        size_swa=16384,
        ring=False,
    ):
        self.mock_token_allocator = self.create_token_allocator(
            full_available_size=100_000,
            swa_available_size=available_swa,
            size_swa=size_swa,
        )
        self.mock_token_allocator.mock_add_spec(SWATokenToKVPoolAllocator)
        self.mock_token_allocator.pools_share_memory = False
        self.mock_token_allocator.has_window_pool = True
        self.mock_token_allocator.swa_req_ring = ring
        self.mock_token_allocator.swa_ring_cost_tokens = 4096
        self.mock_token_allocator.create_prefill_budget.side_effect = (
            lambda tree_cache, **kwargs: SWAPrefillBudget(
                self.mock_token_allocator, tree_cache, **kwargs
            )
        )
        self.mock_tree_cache = self.create_tree_cache()
        self.mock_tree_cache.sliding_window_size = 1024
        self.mock_tree_cache.supports_mamba.return_value = False
        adder = self.create_adder(
            self.create_running_batch(), page_size=128, rem_chunk_tokens=chunk_tokens
        )
        req = self._create_host_hit_req(host_hit=6144, tail=2048)
        req.sampling_params.max_new_tokens = 1024
        req.window_host_hit_lengths = {"swa": 1024}
        req.best_match_node = MagicMock()
        req.needs_host_load_back.return_value = True

        def load_back(params):
            self.assertIs(params.req, req)
            self.mock_token_allocator.swa_available_size.return_value -= (
                restored_swa_tokens
            )
            return restored_tokens, req.last_node

        self.mock_tree_cache.init_load_back.side_effect = load_back
        return adder, req

    def test_swa_failed_host_restore_defers_before_committing_request(self):
        """A restore that brings nothing back and no longer fits refuses the
        request before committing it: the budget and the admitted batch are
        unchanged, and every lock taken on the way is released."""
        for chunk_tokens, has_prior_req in (
            (None, False),
            (4096, False),
            (16384, False),
            (16384, True),
        ):
            with self.subTest(chunk_tokens=chunk_tokens, has_prior_req=has_prior_req):
                adder, req = self._build_hicache_restore_admission(
                    chunk_tokens=chunk_tokens
                )
                if has_prior_req:
                    first = self._create_delayer_req(
                        512, rid="first", max_new_tokens=16
                    )
                    first.window_host_hit_lengths = {}
                    adder.add_one_req(
                        first, has_chunked_req=False, truncation_align_size=None
                    )
                admitted_before = list(adder.can_run_list)
                budget_before = (
                    adder.memory_budget.remaining_window_tokens,
                    adder.rem_total_tokens,
                    adder.rem_chunk_tokens,
                )
                original_receipt = req.lock_receipt = DecLockRefParams(node_id=7)
                self.mock_tree_cache.inc_lock_ref.return_value = IncLockRefResult(
                    node_id=42, skipped_lock_components=(ComponentType.SWA,)
                )
                self.mock_tree_cache.reset_mock()

                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertIs(result, AddReqResult.NO_TOKEN)
                self.assertEqual(adder.can_run_list, admitted_before)
                self.assertIsNone(adder.new_chunked_req)
                self.assertIsNone(req.extend_end)
                self.assertEqual(
                    (
                        adder.memory_budget.remaining_window_tokens,
                        adder.rem_total_tokens,
                        adder.rem_chunk_tokens,
                    ),
                    budget_before,
                )
                self.assertIs(req.lock_receipt, original_receipt)
                self.assertEqual(
                    self.mock_tree_cache.inc_lock_ref.call_count,
                    self.mock_tree_cache.dec_lock_ref.call_count,
                )

    def test_swa_failed_host_restore_retries_when_capacity_recovers(self):
        """A refusal leaves nothing behind: once window capacity recovers, the
        same request is admitted whole, within the window budget, holding only
        its own lock."""
        adder, req = self._build_hicache_restore_admission()
        self.assertIs(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [])

        self.mock_token_allocator.swa_available_size.return_value = 10_240
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_end, len(req.full_untruncated_fill_ids))
        self.assertGreaterEqual(adder.memory_budget.remaining_window_tokens, 0)
        self.assertEqual(
            self.mock_tree_cache.inc_lock_ref.call_count
            - self.mock_tree_cache.dec_lock_ref.call_count,
            1,
        )

    def test_swa_host_restore_admitted(self):
        """An admitted restore starts after what was loaded, is chunked exactly
        when it stops short of the prompt, stays within the window budget, and
        its verdict says what is left: NO_TOKEN with no window room, OTHER
        with the chunk spent, else CONTINUE."""
        for label, options in (
            (
                "restored",
                dict(
                    restored_tokens=6144, restored_swa_tokens=1024, available_swa=3328
                ),
            ),
            ("exact_fit_ring", dict(ring=True)),
            ("fitting_chunk", dict(chunk_tokens=2048)),
            ("never_fits", dict(size_swa=4096)),
        ):
            with self.subTest(label=label):
                adder, req = self._build_hicache_restore_admission(**options)

                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual(req.prefix_len, req.host_loaded_length)
                prompt = len(req.full_untruncated_fill_ids)
                self.assertIs(
                    adder.new_chunked_req, req if req.extend_end < prompt else None
                )
                remaining = adder.memory_budget.remaining_window_tokens
                self.assertGreaterEqual(remaining, 0)
                if remaining == 0:
                    expected = AddReqResult.NO_TOKEN
                elif adder.rem_chunk_tokens <= 0:
                    expected = AddReqResult.OTHER
                else:
                    expected = AddReqResult.CONTINUE
                self.assertIs(result, expected)

    def test_swa_partial_host_restore_fails_loudly_before_request_commit(self):
        adder, req = self._build_hicache_restore_admission(
            restored_tokens=3072, restored_swa_tokens=1024
        )

        with self.assertRaisesRegex(RuntimeError, "HiCache load-back"):
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(req.extend_end)

    def _create_host_hit_req(self, *, prefix_len=0, host_hit=8192, tail=1024):
        req = self._create_delayer_req(prefix_len + host_hit + tail)
        req.prefix_len = prefix_len
        req.host_hit_length = host_hit
        req.needs_host_load_back.return_value = True
        req.best_match_node = req.last_node
        req.kv.cache_protected_len = prefix_len
        return req

    def _build_mamba_restore_admission(self, *, holds_state, available_slots):
        self.mock_token_allocator = self.create_token_allocator(available_size=100_000)
        self.mock_tree_cache = self.create_tree_cache()
        self.mock_tree_cache.mock_add_spec(prefill_admission.UnifiedRadixCache)
        self.mock_tree_cache.linker = None
        self.mock_tree_cache.buffer_pipeline = MagicMock()
        allocator = self.mock_token_allocator
        allocator.window_pool_names.return_value = ()
        allocator.sub_pool_roles.return_value = ("full", (), None)
        # One shared memory: the cache evicts, and the pool says it fits.
        allocator.pools_share_memory = True
        allocator.prealloc_shortfall.return_value = None
        # A state slot takes free slot ids and 64 tokens' worth of shared bytes.
        allocator.admits.side_effect = lambda demand, **kwargs: (
            demand.state_slots <= allocator.mamba_allocator.schedulable_available_size()
            and demand.full_tokens + demand.state_slots * 64
            <= allocator.available_size()
        )
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            ChainPrefillBudget(allocator, tree_cache, **kwargs)
        )
        adder = self.create_adder(self.create_running_batch())
        allocator.mamba_allocator.schedulable_available_size.return_value = (
            available_slots
        )
        self.mock_tree_cache.supports_mamba.return_value = True
        self.mock_tree_cache.mamba_evictable_size.return_value = 0
        req = self._create_host_hit_req(host_hit=32, tail=8)
        req.mamba_host_hit_length = 1
        req.kv.mamba_pool_idx = torch.tensor([0]) if holds_state else None
        allocator.storage.pending_state_slots.side_effect = lambda req: int(
            not req.kv.holds_mamba
        )

        def load_back(params):
            allocator.mamba_allocator.schedulable_available_size.return_value -= (
                int(not req.kv.holds_mamba) + req.mamba_host_hit_length
            )
            req.kv.mamba_pool_idx = torch.tensor([0])
            return req.host_hit_length, req.last_node

        self.mock_tree_cache.init_load_back.side_effect = load_back
        return adder, req

    def _build_window_bound_admission(self, *, interval, window_rows):
        """A shared pool bounded only by a ``window_rows``-row window sub-pool
        (page 64, window 127, prefix sharing)."""
        allocator = self.create_token_allocator()
        allocator.pools_share_memory = True
        allocator.mamba_allocator = None
        allocator.request_allocators = ()
        allocator.window_pool_names.return_value = ("swa",)
        allocator.sub_pool_roles.return_value = ("full", ("swa",), None)
        allocator.pricing_key.return_value = None
        allocator.admits.side_effect = lambda demand, **kwargs: (
            demand.window_tokens["swa"] <= window_rows
        )
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            ChainPrefillBudget(allocator, tree_cache, **kwargs)
        )
        self.mock_token_allocator = allocator
        tree = self.mock_tree_cache
        tree.supports_mamba.return_value = False
        tree.supports_prefix_sharing.return_value = True
        tree.window_retain_size.side_effect = lambda component: 127
        tree.transfers_in_flight.return_value = False
        retirement = patch(
            "sglang.srt.mem_cache.prefill_budget.window_retirement",
            return_value=WindowRetirement(0, 1, interval),
        )
        retirement.start()
        self.addCleanup(retirement.stop)
        return self.create_adder(
            self.create_running_batch(), page_size=64, rem_chunk_tokens=16384
        )

    def _req_after_cached_prefix(self, rid):
        # A 36-token tail after a 4224-token cached prefix, not page aligned.
        req = self._create_delayer_req(4260, rid=rid, max_new_tokens=1024)
        req.prefix_len = 4224
        req.kv.cache_protected_len = 4224
        return req

    def test_reservation_prices_the_window_as_admission(self):
        """An unaligned tail commits the window rows admission priced, so room
        for two requests at that price admits both."""
        for interval in (128, 256):
            with self.subTest(interval=interval):
                adder = self._build_window_bound_admission(
                    interval=interval, window_rows=10**6
                )
                budget = adder.memory_budget
                price = budget.request_demand(
                    36, 1024, chunk_limit=16384, cached_tokens=4224
                ).window_tokens["swa"]
                req = self._req_after_cached_prefix("a")
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual(budget.window_offsets["swa"], price)

                adder = self._build_window_bound_admission(
                    interval=interval, window_rows=2 * price
                )
                reqs = [self._req_after_cached_prefix(rid) for rid in ("a", "b")]
                for req in reqs:
                    adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertEqual(adder.can_run_list, reqs)

                # Room short of the whole prompt cuts its chunk; the commitment
                # is priced at the cut chunk, so it stays within that room.
                whole = budget.request_demand(
                    4000, 1024, chunk_limit=16384, cached_tokens=4224
                ).window_tokens["swa"]
                adder = self._build_window_bound_admission(
                    interval=interval, window_rows=whole - 1
                )
                req = self._create_delayer_req(
                    4224 + 4000, rid="c", max_new_tokens=1024
                )
                req.prefix_len = req.kv.cache_protected_len = 4224
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertIs(adder.new_chunked_req, req)
                self.assertLess(req.extend_end - req.prefix_len, 4000)
                self.assertLessEqual(
                    adder.memory_budget.window_offsets["swa"], whole - 1
                )

    def _unreserved_state_slots(self, adder):
        """Free state slots not yet promised to admitted requests."""
        return (
            self.mock_token_allocator.mamba_allocator.schedulable_available_size()
            - adder.memory_budget.pending_state_slots
        )

    def test_mamba_restore_admission_counts_request_and_checkpoint(self):
        """A Mamba host restore needs a working slot (unless the request holds
        one) and a checkpoint slot, in slot ids and in shared bytes; refused,
        it leaves the budget unchanged."""
        for holds_state, slots, capacity, admitted in (
            (False, 1, 100_000, False),
            (True, 0, 100_000, False),
            (False, 2, 100_000, True),
            (True, 1, 100_000, True),
            (False, 2, 150, False),  # Enough shared bytes for one state, not two.
        ):
            with self.subTest(holds_state=holds_state, slots=slots, capacity=capacity):
                adder, req = self._build_mamba_restore_admission(
                    holds_state=holds_state, available_slots=slots
                )
                self.mock_token_allocator.available_size.return_value = capacity
                result = adder.add_one_req(req, False, None)
                self.assertEqual(adder.can_run_list, [req] if admitted else [])
                if admitted:
                    self.assertGreaterEqual(self._unreserved_state_slots(adder), 0)
                else:
                    self.assertIs(result, AddReqResult.NO_TOKEN)
                    self.assertEqual(self._unreserved_state_slots(adder), slots)
                    self.assertEqual(adder.memory_budget.total_offset, 0)

    def test_idle_budget_failure_defers_staged_prefix_unless_kv_awaits_transfer(self):
        """With nothing running to free memory, a refused request releases its
        staged prefix, else the pass waits forever on it; KV awaiting a
        transfer will free memory, so the prefix stays staged."""
        for kv_awaiting_transfer in (False, True):
            with self.subTest(kv_awaiting_transfer=kv_awaiting_transfer):
                self.mock_token_allocator = self.create_token_allocator(
                    available_size=100
                )
                self.mock_tree_cache = self.create_tree_cache()
                self.mock_tree_cache.buffer_pipeline = MagicMock()
                adder = self.create_adder(
                    self.create_running_batch(),
                    kv_awaiting_transfer=kv_awaiting_transfer,
                )
                req = self._create_delayer_req(1000)

                result = adder.add_one_req(req, False, None)

                self.assertIs(result, AddReqResult.NO_TOKEN)
                defer = self.mock_tree_cache.buffer_pipeline.defer_staged_admission
                if kv_awaiting_transfer:
                    defer.assert_not_called()
                else:
                    defer.assert_called()

    def test_a_continuation_that_stops_short_admits_no_other_request(self):
        """A continuation that waits, or that memory cuts short with chunk
        budget to spare, closes the pass: a request admitted beside it, whole
        or as a second chunked request, would take the room it needs next."""
        _, allocator = self._pressured_shared_adder(running=0, held_tokens=0)
        capacity = largest_take(allocator)
        # Rows held by a running request come back; rows held by no running
        # request (a transfer, a load) do not, so the continuation shrinks.
        for case, running, held, prefix_len in (
            ("waits", 1, capacity - 4, 4),
            ("cut short", 0, capacity - 12, 0),
        ):
            with self.subTest(case):
                adder, allocator = self._pressured_shared_adder(
                    running=running, held_tokens=0
                )
                held_ids = allocator.alloc(held)
                continuation = self.create_shared_req(
                    "continuation", max_new_tokens=4096
                )
                continuation.prefix_len = prefix_len
                self.assertIs(
                    adder.add_chunked_req(
                        continuation, adder.chunk_budget(continuation)
                    ),
                    continuation,
                )
                batch = [continuation] if case == "cut short" else []
                self.assertEqual(adder.can_run_list, batch)
                if batch:
                    self.assertGreater(adder.rem_chunk_tokens, 0)
                # Memory would now admit a waiting request: the closed pass refuses it.
                allocator.free(held_ids)
                for length in (4, 40):
                    waiting = self.create_shared_req("waiting")
                    waiting.full_untruncated_fill_ids = list(range(length))
                    result = adder.add_one_req(
                        waiting, has_chunked_req=True, truncation_align_size=None
                    )
                    self.assertIs(result, AddReqResult.NO_TOKEN)
                    self.assertIsNone(adder.new_chunked_req)
                    self.assertEqual(adder.can_run_list, batch)

    def test_admitted_chunk_continuation_lets_others_follow(self):
        """A continuation that makes progress leaves the pass open, whether it
        finishes its prompt or admits one more chunk of it."""
        for case, prefix_len, prompt_len in (("finishes", 11, 12), ("chunk", 8, 48)):
            with self.subTest(case):
                adder = self.create_shared_adder(total_bytes=16384)
                continuation = self.create_shared_req("continuation")
                continuation.full_untruncated_fill_ids = list(range(prompt_len))
                continuation.prefix_len = prefix_len
                result = adder.add_chunked_req(continuation, 8)
                self.assertIs(result, continuation if case == "chunk" else None)
                self.assertEqual(adder.can_run_list, [continuation])
                waiting = self.create_shared_req("waiting")
                waiting.full_untruncated_fill_ids = list(range(4))
                adder.add_one_req(
                    waiting, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(adder.can_run_list, [continuation, waiting])

    def _pressured_shared_adder(self, *, running, held_tokens):
        """A shared-pool adder holding `held_tokens` ids and `running` row holders
        outside its (empty) batch, as for PD sends or PP microbatches."""
        adder = self.create_shared_adder()
        allocator = adder.token_to_kv_pool_allocator
        if held_tokens:
            self.assertIsNotNone(allocator.alloc(held_tokens))
        if running:
            self.assertIsNotNone(kv_storage_of(None, allocator).take_rows(running))
        return adder, allocator

    def test_transient_pressure_waits_instead_of_shrinking_a_new_chunk(self):
        """A request that fits an empty pool but not now waits while running work
        will give memory back; with nothing to give back it is unschedulable."""
        probe, allocator = self._pressured_shared_adder(running=0, held_tokens=0)
        capacity = largest_take(allocator)
        for running, held, expected in (
            (1, capacity - 8, AddReqResult.NO_TOKEN),
            (0, capacity - 8, AddReqResult.UNSCHEDULABLE),
        ):
            with self.subTest(running=running):
                adder, _ = self._pressured_shared_adder(
                    running=running, held_tokens=held
                )
                req = self.create_shared_req("transient")
                req.full_untruncated_fill_ids = list(range(capacity // 2))
                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertIs(result, expected)
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(adder.new_chunked_req)

    def test_permanent_shortfall_still_shrinks_a_new_chunk(self):
        """A request that could not fit even an empty pool is cut to a chunk,
        so it can make progress at all."""
        adder, allocator = self._pressured_shared_adder(running=1, held_tokens=0)
        req = self.create_shared_req("long", max_new_tokens=4096)
        req.full_untruncated_fill_ids = list(range(largest_take(allocator) * 2))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [req])
        self.assertIs(adder.new_chunked_req, req)
        self.assertGreater(req.extend_end, 0)

        # One that fits an empty pool but not beside a held page, with nothing
        # running to give memory back, takes the chunk that fits now.
        _, empty = self._pressured_shared_adder(running=0, held_tokens=0)
        capacity = largest_take(empty)
        adder, _ = self._pressured_shared_adder(running=0, held_tokens=4)
        req = self.create_shared_req("short")
        req.full_untruncated_fill_ids = list(range(capacity * 3 // 4))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [req])
        self.assertIs(adder.new_chunked_req, req)

    def test_continuation_waits_for_running_requests_under_transient_pressure(self):
        """A continuation waits, closing the pass, while other row holders will
        free memory; with no other holder it shrinks to make progress."""
        probe, allocator = self._pressured_shared_adder(running=0, held_tokens=0)
        capacity = largest_take(allocator)
        held = capacity - 8
        adder, _ = self._pressured_shared_adder(running=1, held_tokens=held)
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(64))
        continuation.prefix_len = 4
        self.assertIs(
            adder.add_chunked_req(continuation, adder.chunk_budget(continuation)),
            continuation,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertIs(adder.budget_state(), AddReqResult.NO_TOKEN)

        alone, _ = self._pressured_shared_adder(running=0, held_tokens=held)
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(64))
        continuation.prefix_len = 4
        self.assertIs(
            alone.add_chunked_req(continuation, alone.chunk_budget(continuation)),
            continuation,
        )
        self.assertEqual(alone.can_run_list, [continuation])
        self.assertGreater(continuation.extend_end, 4)

    def test_an_idle_session_row_does_not_hold_back_a_continuation(self):
        """An idle streaming session's parked row gives no memory back, so a
        continuation shrinks to fit rather than wait for the session to close."""
        probe, _ = self._pressured_shared_adder(running=0, held_tokens=0)
        held = largest_take(probe.token_to_kv_pool_allocator) - 8
        adder, allocator = self._pressured_shared_adder(running=0, held_tokens=held)
        storage = kv_storage_of(None, allocator)
        session = StreamingSession(
            SimpleNamespace(
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=allocator,
                page_size=4,
                logical_page_size=4,
            )
        )
        turn = SimpleNamespace(
            session=SimpleNamespace(
                session_id="idle", streaming=True, finish_req=lambda req: None
            ),
            kv=ReqKvInfo(),
            origin_input_ids=list(range(4)),
            output_ids=[],
            finished_reason=FINISH_LENGTH(length=0),
            finished_len=0,
            swa_branching_seqlen=None,
        )
        turn.detach_kv = lambda: setattr(turn, "kv", ReqKvInfo())
        self.assertIsNotNone(storage.requests.alloc([turn]))
        turn.kv.kv_committed_len = turn.kv.kv_allocated_len = 4
        session.slots["idle"] = SessionSlot(kv=turn.kv)
        self.assertTrue(session.try_cache_finished_req(turn))
        self.assertTrue(session.slots["idle"].kv.holds_kv)

        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(64))
        continuation.prefix_len = 4
        self.assertIs(
            adder.add_chunked_req(continuation, adder.chunk_budget(continuation)),
            continuation,
        )
        self.assertEqual(adder.can_run_list, [continuation])
        self.assertGreater(continuation.extend_end, 4)

        # BUG REGRESSION. Matching the session's next turn, before admission,
        # must not mark the row in use, or the continuation and turn deadlock.
        next_turn = SimpleNamespace(
            session=turn.session, kv=ReqKvInfo(), to_finish=None, shares_history=False
        )
        self.assertIsNotNone(
            session.try_match_prefix(SimpleNamespace(req=next_turn, key=list(range(4))))
        )
        self.assertIs(next_turn.kv, session.slots["idle"].kv)
        self.assertFalse(storage.others_hold_rows(None))
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(64))
        continuation.prefix_len = 4
        again = self._next_pass(allocator)
        self.assertIs(
            again.add_chunked_req(continuation, again.chunk_budget(continuation)),
            continuation,
        )
        self.assertEqual(again.can_run_list, [continuation])
        # Allocating the admitted turn's rows puts the row in use again.
        session.take(next_turn)
        self.assertTrue(storage.others_hold_rows(None))

    def test_parked_session_memory_lets_a_new_request_take_a_smaller_chunk(self):
        """BUG REGRESSION. With only an idle session's parked rows held, a new
        request is admitted at a smaller chunk instead of waiting for the session."""
        prompt = 80

        def adder_after(held, *, park):
            # ``held`` tokens held by a request whose row is live (running
            # work, which gives them back) or parked (an idle session).
            adder = self.create_shared_adder(total_bytes=8192)
            allocator = adder.token_to_kv_pool_allocator
            storage = kv_storage_of(None, allocator)
            if held:
                self.assertIsNotNone(allocator.alloc(held))
            holder = SimpleNamespace(kv=ReqKvInfo())
            self.assertIsNotNone(storage.requests.alloc([holder]))
            if park:
                storage.park_row(holder)
            return adder

        def new_req():
            req = self.create_shared_req("after-session", max_new_tokens=4)
            req.full_untruncated_fill_ids = list(range(prompt))
            return req

        capacity = adder_after(0, park=False).token_to_kv_pool_allocator
        capacity = largest_take(capacity)
        found = False
        for held in range(0, capacity, 4):
            waiting = adder_after(held, park=False)
            req = new_req()
            result = waiting.add_one_req(
                req, has_chunked_req=False, truncation_align_size=None
            )
            if waiting.can_run_list:
                continue
            parked = adder_after(held, park=True)
            req = new_req()
            parked.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            if parked.can_run_list != [req]:
                continue
            found = True
            # Held by running work the same pressure is transient: it waits.
            self.assertIs(result, AddReqResult.NO_TOKEN)
            # Admitted whole, with a chunk limit below the configured 16.
            self.assertIs(parked.new_chunked_req, req)
            self.assertGreater(req.extend_end, 0)
            self.assertLess(req.extend_end, 16)
            break
        self.assertTrue(found, "no pool state where only a smaller chunk fits")

    def _next_pass(self, allocator, *, running=0):
        adder = self.create_adder(
            self.create_running_batch(),
            page_size=4,
            rem_chunk_tokens=16,
            token_to_kv_pool_allocator=allocator,
        )
        if running:
            self.assertIsNotNone(kv_storage_of(None, allocator).take_rows(running))
        return adder

    def _write_chunk(self, allocator, req, held):
        """What the chunk's forward and its cache insert leave held: its rows,
        less the window rows that fell out of the window."""
        rows = allocator.alloc(req.extend_end - req.prefix_len)
        self.assertIsNotNone(rows)
        held = torch.cat([held, rows])
        (window,) = allocator.window_pool_names()
        out_of_window = len(held) - 8
        if out_of_window > 0:
            allocator.free_window(window, held[:out_of_window])
        req.prefix_len = req.extend_end
        return held

    def test_lone_chunked_request_reaches_its_last_chunk(self):
        """A lone clipped request runs every chunk, including an unaligned last
        chunk shorter than a page: the clip, admission and chunks price alike."""
        for prompt in (16 * 2 + 3, 16 * 2 + 1, 16 * 3):
            with self.subTest(prompt=prompt):
                allocator = self.create_shared_adder(
                    total_bytes=8192
                ).token_to_kv_pool_allocator
                max_new = allocator.max_new_tokens_for_memory(
                    prompt,
                    4096,
                    token_capacity=largest_take(allocator),
                    sliding_window_size=8,
                    chunk_size=16,
                    **RETIRE_AT_ONCE,
                )
                self.assertGreater(max_new, 0)
                req = self.create_shared_req("lone", max_new_tokens=max_new)
                req.full_untruncated_fill_ids = list(range(prompt))
                adder = self._next_pass(allocator)
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertIs(adder.new_chunked_req, req)
                held = self._write_chunk(
                    allocator, req, torch.empty(0, dtype=torch.int64)
                )
                for _ in range(prompt):
                    next_pass = self._next_pass(allocator)
                    if (
                        next_pass.add_chunked_req(req, next_pass.chunk_budget(req))
                        is None
                    ):
                        break
                    self.assertGreater(req.extend_end, req.prefix_len)
                    held = self._write_chunk(allocator, req, held)
                self.assertEqual(req.extend_end, prompt)

    def test_fresh_chunked_request_commits_its_window_peak(self):
        """A fresh chunked request's first commitment covers its window peak (the
        window plus a chunk), so later chunks never take room promised to others."""
        for prompt in (40, 16 * 2 + 3, 16 * 4):
            with self.subTest(prompt=prompt):
                adder = self.create_shared_adder(total_bytes=8192)
                allocator = adder.token_to_kv_pool_allocator
                window = adder.memory_budget.windows[0][0]
                req = self.create_shared_req("fresh", max_new_tokens=4)
                req.full_untruncated_fill_ids = list(range(prompt))
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertIs(adder.new_chunked_req, req)
                committed = adder.memory_budget.window_offsets[window]
                held = torch.empty(0, dtype=torch.int64)
                peak = 0
                chunks = []
                while True:
                    rows = -(-(req.extend_end - req.prefix_len) // 4) * 4
                    chunks.append((req.prefix_len, req.extend_end, len(held)))
                    taken = allocator.alloc(rows)
                    self.assertIsNotNone(taken)
                    held = torch.cat([held, taken])
                    peak = max(peak, len(held))
                    if len(held) > 8:
                        allocator.free_swa(held[: len(held) - 8])
                        held = held[len(held) - 8 :]
                    req.prefix_len = req.extend_end
                    if req.extend_end >= prompt:
                        break
                    next_pass = self._next_pass(allocator)
                    next_pass.add_chunked_req(req, next_pass.chunk_budget(req))
                    self.assertGreater(req.extend_end, req.prefix_len)
                self.assertLessEqual(peak, committed, chunks)

    def test_chunked_request_commits_its_rest_at_admission(self):
        """Each chunk of a chunked request commits the rest of its prompt and
        decode, so a request admitted beside it is priced after that."""
        adder = self.create_shared_adder(total_bytes=8192)
        allocator = adder.token_to_kv_pool_allocator
        req = self.create_shared_req("long", max_new_tokens=0)
        req.full_untruncated_fill_ids = list(range(40))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIs(adder.new_chunked_req, req)
        self._write_chunk(allocator, req, torch.empty(0, dtype=torch.int64))

        # A pass beside the continuation admits a smaller request than its
        # chunk alone would leave room for.
        def admitted(prompt, committed):
            probe = self._next_pass(allocator)
            if committed:
                self.assertIs(probe.add_chunked_req(req, probe.chunk_budget(req)), req)
            else:
                probe.memory_budget.reserve(16, 0, chunk_limit=16)
            req.extend_end = None
            # Leave chunk budget over, so only memory limits what fits.
            probe.rem_chunk_tokens = 4096
            other = self.create_shared_req("other", max_new_tokens=4)
            other.full_untruncated_fill_ids = list(range(prompt))
            probe.add_one_req(other, has_chunked_req=True, truncation_align_size=None)
            return other in probe.can_run_list

        largest = {
            committed: max(
                (n for n in range(4, 400, 4) if admitted(n, committed)), default=0
            )
            for committed in (False, True)
        }
        # Two 16-token chunks are done; the committed rest is the last 8 tokens.
        self.assertGreaterEqual(largest[False] - largest[True], 40 - 2 * 16)

    def test_mamba_chunk_continuation_does_not_charge_restored_state_again(self):
        """A continuation of a restored Mamba request holds its state slot, so
        it runs with no free slot and is charged none."""
        adder, req = self._build_mamba_restore_admission(
            holds_state=False, available_slots=2
        )
        adder.rem_chunk_tokens = 4
        adder.add_one_req(req, False, None)
        self.assertIs(adder.new_chunked_req, req)
        req.prefix_len = req.extend_end
        next_adder = self.create_adder(self.create_running_batch(), rem_chunk_tokens=4)
        self.mock_token_allocator.mamba_allocator.schedulable_available_size.return_value = 0
        self.assertIsNone(next_adder.add_chunked_req(req, next_adder.chunk_budget(req)))
        self.assertEqual(self._unreserved_state_slots(next_adder), 0)

    def test_successful_load_back_commits_the_selected_shape_once(self):
        """After a load-back the request is admitted once, from the end of what
        was loaded to the end of the selected shape, continuing from the
        restored node, and is the chunked request exactly when chunked."""
        dllm = SimpleNamespace(
            block_size=4,
            max_running_requests=2,
            requires_separate_context_encoding=False,
        )
        cases = (
            ("full", 0, 24, None, None, 8),
            ("full_unaligned", 0, 24, None, None, 7),
            ("chunk", 0, 24, 4, None, 4),
            ("aux_only", 24, 0, None, None, 8),
            ("overdelivery_full", 0, 24, None, None, 8),
            ("overdelivery_chunk", 0, 24, 4, None, 4),
            ("overdelivery_chunk_end", 0, 24, 8, None, 8),
            ("dllm", 0, 24, None, dllm, 4),
            ("overdelivery_dllm", 0, 24, None, dllm, 4),
        )
        for name, prefix_len, host_hit, chunk, dllm_config, extend in cases:
            with self.subTest(mode=name):
                self.mock_tree_cache.reset_mock()
                adder = self._create_delayer_adder(
                    available_tokens=100_000,
                    delayer=None,
                    page_size=2,
                    rem_chunk_tokens=chunk,
                    dllm_config=dllm_config,
                )
                req = self._create_host_hit_req(
                    prefix_len=prefix_len,
                    host_hit=host_hit,
                    tail=extend if chunk is None and dllm_config is None else 8,
                )
                if name.startswith("overdelivery"):
                    req.host_hit_length -= 4
                restored_node = object()
                if name == "aux_only":
                    req.window_host_hit_lengths = {"swa": 8}
                self.mock_tree_cache.init_load_back.return_value = (
                    host_hit,
                    restored_node,
                )

                adder.add_one_req(req, False, None)

                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual((req.prefix_len, req.extend_end), (24, 24 + extend))
                self.assertIs(req.last_node, restored_node)
                self.assertEqual(
                    adder.new_chunked_req is req,
                    name in ("chunk", "overdelivery_chunk"),
                )

    def test_a_refused_request_does_not_report_prefillable(self):
        """A rank whose candidate the KV budget refuses, before or after
        locking its own prefix, must not tell its peers it is prefillable:
        they would allow a prefill it then cannot run, and the DP-synced
        forward would mix prefill and decode."""
        for locks_evictable_prefix in (False, True):
            with self.subTest(locks_evictable_prefix=locks_evictable_prefix):
                delayer = _RecordingDelayer(allow=True)
                adder = self._create_delayer_adder(available_tokens=10, delayer=delayer)
                if locks_evictable_prefix:
                    # Evictable tokens cover the request until its own prefix
                    # lock pins them.
                    self.mock_tree_cache.evictable_size.return_value = 1000
                    self.mock_tree_cache.full_evictable_size.return_value = 1000

                    def pin_prefix(node):
                        self.mock_tree_cache.evictable_size.return_value = 0
                        self.mock_tree_cache.full_evictable_size.return_value = 0
                        return IncLockRefResult()

                    self.mock_tree_cache.inc_lock_ref.side_effect = pin_prefix

                result = adder.add_one_req(
                    self._create_delayer_req(50),
                    has_chunked_req=False,
                    truncation_align_size=None,
                )

                self.assertEqual(result, AddReqResult.NO_TOKEN)
                self.assertEqual(delayer.calls, [])
                self.assertEqual(adder.can_run_list, [])

    def test_a_delay_verdict_admits_nothing(self):
        """An admissible request reports prefillable; on a delay verdict it is
        not admitted and the budget is unchanged, so the same request is
        admitted once the delayer allows."""
        for pool in ("fixed", "sharded"):
            with self.subTest(pool=pool):
                delayer = _RecordingDelayer(allow=False)
                if pool == "fixed":
                    adder = self._create_delayer_adder(
                        available_tokens=100_000, delayer=delayer
                    )
                    req = self._create_delayer_req(50)
                else:
                    adder = self.create_sharded_adder(
                        prefill_delayer_single_pass=delayer
                    )
                    req = self.create_sharded_req("delayed")
                before = (adder.rem_total_tokens, adder.rem_chunk_tokens)

                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertEqual(result, AddReqResult.OTHER)
                self.assertEqual(delayer.calls, [True])
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(req.extend_end)
                self.assertEqual(
                    (adder.rem_total_tokens, adder.rem_chunk_tokens), before
                )

                delayer.allow = True
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(adder.can_run_list, [req])

    def test_chunked_req_negotiates_prefillable_and_proceeds(self):
        """A rank resuming a chunked prefill runs it this pass regardless of
        the verdict, so add_chunked_req must report prefillable=True (else a
        rank with an empty waiting queue reports False via finalize() and
        peers delay while it prefills alone) and must not drop the chunk on
        a delay verdict (that would leak memory)."""
        delayer = _RecordingDelayer(allow=False)
        adder = self._create_delayer_adder(
            available_tokens=100_000, delayer=delayer, rem_chunk_tokens=500
        )
        req = self._create_delayer_req(200)

        result = adder.add_chunked_req(req, adder.chunk_budget(req))

        self.assertIsNone(result)  # chunk fully admitted, not truncated
        self.assertEqual(delayer.calls, [True])
        self.assertIn(req, adder.can_run_list)

    def _create_delayer_adder(self, *, available_tokens, delayer, **kwargs):
        self.mock_token_allocator.available_size.return_value = available_tokens
        self.mock_token_allocator.full_available_size.return_value = available_tokens
        return self.create_adder(
            self.create_running_batch(),
            prefill_delayer_single_pass=delayer,
            **kwargs,
        )

    def _create_delayer_req(
        self, num_tokens: int, *, rid="delayer_req", max_new_tokens=8
    ):
        req = self.create_mock_req(rid, priority=0, max_new_tokens=max_new_tokens)
        req.full_untruncated_fill_ids = list(range(num_tokens))
        req.host_hit_length = 0
        req.last_node = MagicMock()
        req.sampling_params.ignore_eos = False
        return req

    def test_swa_never_fits_only_when_the_whole_pool_cannot_hold_it(self):
        """The escape hatch that shrinks a chunk instead of waiting fires only
        for a request whose window budget exceeds the whole drained pool;
        admitting under transient pressure instead collapses the evictable
        cushion and causes a retraction storm."""
        for size_swa, host_hit, never_fits in (
            (1024, None, False),
            (1024, 4096, True),
            (512, 600, True),
            (4096, 600, False),
        ):
            with self.subTest(size_swa=size_swa, host_hit=host_hit):
                self.mock_tree_cache.sliding_window_size = 128
                self.mock_token_allocator = self.create_token_allocator(
                    size_swa=size_swa
                )
                adder = self._swa_budget_adder(page_size=16, rem_chunk_tokens=512)
                hits = (
                    {}
                    if host_hit is None
                    else {"window_host_hit_lengths": {"swa": host_hit}}
                )
                self.assertEqual(
                    adder.memory_budget.swa_never_fits(
                        extend_input_len=256, max_new_tokens=64, **hits
                    ),
                    never_fits,
                )


if __name__ == "__main__":
    unittest.main()
