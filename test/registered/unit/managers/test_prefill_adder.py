import itertools
import random
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.managers.schedule_policy as schedule_policy
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    max_bootstrap_input_len,
)
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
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
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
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
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import empty_request_lists
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import storage_tree_slots
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    largest_take,
    setup_allocator_context,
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
        batch.release_req.return_value = True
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
        req.session = None
        req.resumable_by_reprefill = True
        # Not decoded yet: it holds no window rows its decode retires.
        req.decode_batch_idx = 0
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

    def create_shared_adder(
        self,
        *,
        num_mixed_decode_tokens=0,
        total_bytes=2048,
        running_batch=None,
        max_num_reqs=1,
        windows=True,
        new_token_ratio=1.0,
    ):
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
            swa_attention_layer_ids=[1] if windows else [],
            full_attention_layer_ids=[0] if windows else [0, 1],
            total_bytes=total_bytes,
            max_num_reqs=max_num_reqs,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        ).token_to_kv_pool_allocator
        self.mock_tree_cache.token_to_kv_pool_allocator = allocator
        return self.create_adder(
            running_batch or self.create_running_batch(),
            page_size=4,
            rem_chunk_tokens=16,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            token_to_kv_pool_allocator=allocator,
            new_token_ratio=new_token_ratio,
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

    def test_capped_chunk_holds_its_rest_from_later_requests(self):
        """A request admitted beside a capped chunk may not take the KV the
        chunk's rest needs next pass; an uncapped chunk holds only itself."""
        self.create_shortest_prefill_adder()
        # Capped: a 512-token chunk + a page, and the 4564-token rest paged to
        # 4608 + 1 decode token, hold 5185; a 256-token request needs 256 + a
        # page + 1 = 321 more. Uncapped: a 1024-token chunk + a page = 1088,
        # and the spent chunk budget turns the request away.
        for cap, available, held, admitted in (
            (512, 5400, 5185, ["long"]),
            (512, 5600, 5185, ["long", "short"]),
            (None, 5400, 1088, ["long"]),
        ):
            with self.subTest(cap=cap, available=available):
                self.mock_token_allocator.available_size.return_value = available
                long_req = self.create_mock_req("long", priority=0, max_new_tokens=1)
                long_req.full_untruncated_fill_ids = list(range(6100))
                long_req.prefix_len = 1024
                short = self.create_mock_req("short", priority=0, max_new_tokens=1)
                short.full_untruncated_fill_ids = list(range(256))
                adder = self.create_adder(
                    self.create_running_batch(), page_size=64, rem_chunk_tokens=1024
                )
                adder.chunked_req_limit = cap
                before = adder.memory_budget.total_offset
                self.assertIs(adder.add_chunked_req(long_req), long_req)
                self.assertEqual(adder.memory_budget.total_offset - before, held)
                result = adder.add_one_req(
                    short, has_chunked_req=True, truncation_align_size=None
                )
                self.assertEqual([r.rid for r in adder.can_run_list], admitted)
                if cap is not None and admitted == ["long"]:
                    self.assertEqual(result, AddReqResult.NO_TOKEN)

    def test_shortest_prefill_reserves_space_for_complete_waiting_requests(self):
        adder = self.create_shortest_prefill_adder()
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(16384))
        waiting = [self.create_shared_req("a"), self.create_shared_req("b")]
        for req, length in zip(waiting, [512, 1024]):
            req.origin_input_ids = list(range(length))
            req.full_untruncated_fill_ids = list(range(length))
            req.num_matched_prefix_tokens = 0
        adder.chunked_req_limit = policy.shortest_prefill_chunk_limit(
            continuation,
            waiting,
            adder.rem_chunk_tokens,
            adder.page_size,
            processed_tokens=0,
        )
        self.assertIs(adder.add_chunked_req(continuation), continuation)
        self.assertEqual(continuation.extend_len, 2560)
        for req in waiting:
            adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [continuation, *waiting])
        self.assertIsNone(adder.new_chunked_req)
        self.assertEqual(adder.rem_chunk_tokens, 0)
        self.assertGreaterEqual(adder.rem_total_tokens, 0)

    def test_shortest_prefill_reserves_encoder_replay_rows_of_hits(self):
        # Admission charges a hit's replay rows to the chunk. A reservation
        # without them leaves the hit unable to fit whole, so it waits and the
        # room reserved for it goes unused.
        adder = self.create_shortest_prefill_adder(encoder_replay=True)
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(16384))
        hit = self.create_shared_req("hit")
        hit.origin_input_ids = list(range(4096 + 1024))
        hit.full_untruncated_fill_ids = hit.origin_input_ids
        hit.num_matched_prefix_tokens = 4096
        hit.prefix_len = 4096
        hit.kv.req_pool_idx = None
        hit.is_retracted = False
        adder.chunked_req_limit = policy.shortest_prefill_chunk_limit(
            continuation,
            [hit],
            adder.rem_chunk_tokens,
            adder.page_size,
            processed_tokens=0,
        )
        adder.add_chunked_req(continuation)
        # 1024 extend + 128 replay rows reserved, page-floored: 4096 - 1280.
        self.assertEqual(continuation.extend_len, 2816)
        adder.add_one_req(hit, has_chunked_req=True, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [continuation, hit])

    def test_shortest_prefill_rejects_second_unfinished_chunk(self):
        adder = self.create_shortest_prefill_adder(chunk_tokens=512)
        req = self.create_shared_req("second-chunk")
        req.full_untruncated_fill_ids = list(range(1024))
        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(adder.new_chunked_req)
        self.assertIsNone(req.extend_end)
        self.mock_tree_cache.init_load_back.assert_not_called()

    def test_shortest_prefill_rechecks_chunk_limit_after_host_miss(self):
        adder = self.create_shortest_prefill_adder(chunk_tokens=512)
        req = self.create_shared_req("host-miss")
        req.full_untruncated_fill_ids = list(range(1024))
        req.prefix_len = 0
        req.host_hit_length = 768
        req.best_match_node = req.last_node
        req.needs_host_load_back.return_value = True
        self.mock_tree_cache.init_load_back.return_value = (0, req.last_node)
        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.mock_tree_cache.init_load_back.assert_called_once()
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(req.extend_end)

    def test_shortest_prefill_preserves_memory_admission(self):
        adder = self.create_shortest_prefill_adder()
        self.mock_token_allocator.available_size.return_value = 256
        req = self.create_shared_req("no-memory")
        req.full_untruncated_fill_ids = list(range(512))
        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [])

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
        self.assertIs(adder.add_chunked_req(req), req)
        self.assertEqual(adder.can_run_list, [])

    def test_continuation_parks_when_mixed_decode_exhausts_chunk_budget(self):
        """With more mixed decode rows than the chunk holds, the chunk budget is
        not positive; the continuation must not get an empty or negative chunk."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_token_allocator.available_size.return_value = 1000
        for decode_tokens in (16, 28):
            with self.subTest(decode_tokens=decode_tokens):
                adder = self.create_adder(
                    self.create_running_batch(),
                    rem_chunk_tokens=16,
                    num_mixed_decode_tokens=decode_tokens,
                )
                req = self.create_shared_req("continuation")
                before = adder.memory_budget.total_offset
                self.assertIs(adder.add_chunked_req(req), req)
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(req.extend_end)
                self.assertEqual(adder.memory_budget.total_offset, before)

    def test_sharded_continuation_waits_for_memory_but_not_for_a_short_chunk(self):
        """Under KV sharding the chunk ends on a page; when that leaves nothing,
        the continuation waits if memory bounds it, else runs the chunk as is."""
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        cases = [
            # (free tokens, chunk tokens, expected extend_len; None parks)
            (1000, 64, 64),
            (3, 64, None),
            (1000, 3, 3),
        ]
        for available, chunk, expected in cases:
            with self.subTest(available=available, chunk=chunk):
                self.mock_token_allocator.available_size.return_value = available
                adder = self.create_adder(
                    self.create_running_batch(), page_size=16, rem_chunk_tokens=chunk
                )
                adder.kv_shard_granule = 16
                req = self.create_shared_req("continuation")
                req.prefix_len = 16
                req.full_untruncated_fill_ids = list(range(200))
                self.assertIs(adder.add_chunked_req(req), req)
                if expected is None:
                    self.assertEqual(adder.can_run_list, [])
                    self.assertIsNone(req.extend_end)
                else:
                    self.assertEqual(req.extend_len, expected)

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
                    schedule_policy, "_use_exact_chunk_fill", return_value=True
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
        for prefix_len, rem_chunk, extend_len in (
            (0, 1024, 1024),
            (64, 1024, 960),
            (4096, 1024, 896),
            (4096, 192, 64),  # the startup floor: replay rows plus one page
            (4096, 128, None),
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
                if extend_len is None:
                    self.assertEqual(result, AddReqResult.OTHER)
                    self.assertEqual(adder.can_run_list, [])
                    continue
                self.assertEqual(req.extend_len, extend_len)
                self.assertEqual(adder.log_replay_tokens, min(prefix_len, 128))
                self.assertEqual(adder.rem_chunk_tokens, 0)

    def test_shared_admission_reserves_all_pending_requests(self):
        adder = self.create_shared_adder()
        first, second = (
            self.create_shared_req("first"),
            self.create_shared_req("second"),
        )
        adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [first])
        # The second request is priced beside the first one's reservation: it
        # does not fit whole there, but would fit an empty pool, so it waits
        # rather than being cut to the chunk that fits beside the first.
        self.assertEqual(
            adder.add_one_req(
                second, has_chunked_req=False, truncation_align_size=None
            ),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [first])
        self.assertIsNone(adder.new_chunked_req)

    def test_shared_admission_rechecks_after_prefix_lock(self):
        adder = self.create_shared_adder()
        self.assertIsNotNone(adder.token_to_kv_pool_allocator.alloc(24))
        # Running work holds a row: the pressure it leaves is transient.
        allocator = adder.token_to_kv_pool_allocator
        self.assertIsNotNone(kv_storage_of(None, allocator).take_rows(1))
        self.mock_tree_cache.full_evictable_size.return_value = 24
        self.mock_tree_cache.window_evictable_size.return_value = 24

        def lock_prefix(_):
            self.mock_tree_cache.full_evictable_size.return_value = 0
            self.mock_tree_cache.window_evictable_size.return_value = 0
            return IncLockRefResult()

        self.mock_tree_cache.inc_lock_ref.side_effect = lock_prefix
        req = self.create_shared_req("locked-prefix")
        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.mock_tree_cache.inc_lock_ref.assert_called_once()
        self.assertEqual(adder.can_run_list, [])

    def test_shared_continuation_defers_when_decode_consumes_chunk_budget(self):
        """Mixed decode must not commit an empty or negatively sliced prompt."""
        for decode_tokens in (16, 28):
            with self.subTest(decode_tokens=decode_tokens):
                adder = self.create_shared_adder(num_mixed_decode_tokens=decode_tokens)
                req = self.create_shared_req("continuation")
                before = (
                    adder.memory_budget.total_offset,
                    dict(adder.memory_budget.window_offsets),
                )
                self.assertIs(adder.add_chunked_req(req), req)
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(req.extend_end)
                self.assertEqual(
                    (
                        adder.memory_budget.total_offset,
                        adder.memory_budget.window_offsets,
                    ),
                    before,
                )

    def test_shared_continuation_takes_its_rows_and_commits_its_decode(self):
        """A finishing continuation takes the whole remainder now; its decode,
        committed at admission, is charged as pending, not as rows taken now."""
        adder = self.create_shared_adder()
        req = self.create_shared_req("continuation", max_new_tokens=80)
        self.assertIsNone(adder.add_chunked_req(req))
        self.assertEqual(req.extend_len, 12)
        budget = adder.memory_budget
        # The prompt, one page of rounding, and the clipped decode.
        self.assertEqual(budget.total_offset, 12 + 4 + 80)
        self.assertEqual(budget.current_offset, 12 + 4)
        # The window commits the request's own demand, priced alike.
        self.assertEqual(
            list(budget.window_offsets.values()),
            list(budget.window_tokens(12, 80).values()),
        )
        # This pass takes the window's tail beyond the window, the window, a page.
        self.assertEqual(list(budget.window_current_offsets.values()), [4 + 8 + 4])

    def test_preempt_success_high_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.memory_budget.total_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=49)

        success = adder.preempt_to_schedule(new_req, MagicMock())

        self.assertTrue(success)
        self.assertIn(running_reqs[0], adder.preempt_list)
        self.assertEqual(
            adder.memory_budget.total_offset, 175
        )  # 50 + 75 + 100 - 50 = 175
        running_batch.release_req.assert_called_once()

    @staticmethod
    def create_unified_cache(
        *,
        page=4,
        window=8,
        sessions=False,
        total_bytes=8192,
        max_num_reqs=2,
        state_slots=0,
    ):
        """A FULL + window pool with its prefix tree, for a running request's
        row; with ``state_slots``, a state sub-pool of that many slots too."""
        state = {}
        if state_slots:
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=64,
                n_groups=1,
                num_heads=4,
                head_dim=16,
                state_size=8,
                conv_kernel=4,
            )
            state = dict(
                mamba_layer_ids=[0],
                mamba2_cache_params=Mamba2CacheParams(shape=shape, layers=[0]),
                max_mamba_cache_size=state_slots,
                # A paged pool tracks checkpoints in the extra buffer.
                enable_mamba_extra_buffer=True,
            )
        bundle = build_test_unified_pools(
            **state,
            device="cpu",
            kv_cache_dtype=torch.float16,
            head_num=1,
            head_dim=8,
            v_head_dim=8,
            swa_head_num=1,
            swa_head_dim=8,
            swa_v_head_dim=8,
            page_size=page,
            start_layer=0,
            end_layer=2,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            total_bytes=total_bytes,
            model_context_len=128,
            req_to_token_row_width=128,
            max_num_reqs=max_num_reqs,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        )
        allocator = bundle.token_to_kv_pool_allocator
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                enable_session_radix_cache=sessions,
                enable_mamba_extra_buffer=bool(state_slots),
                req_to_token_pool=bundle.req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=page,
                sliding_window_size=window,
                tree_slots=storage_tree_slots(allocator.storage, window=window),
            )
        )
        return bundle, allocator, cache

    def _retained_dllm_staging(self, *, separate, fresh_block_fits):
        """An adder with a 32-token dLLM compute budget over a pool, beside two
        retained 16-token blocks' rows, with room for one fresh block or none."""
        block = 16
        adder = self.create_shared_adder(total_bytes=4096)
        allocator = adder.token_to_kv_pool_allocator
        self.assertIsNotNone(allocator.alloc(2 * block))
        # Fill until no chunk fits, or until a second fresh block does not.
        room = 2 * block if fresh_block_fits else 1
        while adder.memory_budget.largest_chunk_tokens(room) >= room:
            self.assertIsNotNone(allocator.alloc(4))
        if fresh_block_fits:
            self.assertGreaterEqual(
                adder.memory_budget.largest_chunk_tokens(block), block
            )
        dllm = SimpleNamespace(
            block_size=block,
            max_running_requests=2,
            requires_separate_context_encoding=separate,
        )
        return self.create_adder(
            self.create_running_batch(),
            page_size=4,
            rem_input_tokens=2 * block,
            rem_chunk_tokens=block,
            token_to_kv_pool_allocator=allocator,
            dllm_config=dllm,
        )

    def _dllm_block_req(self, rid, *, retained_row=None):
        block = 16
        req = self.create_shared_req(rid)
        req.origin_input_ids = []
        req.full_untruncated_fill_ids = list(range(block))
        req.is_dllm_prefill.return_value = False
        req.extend_end = None
        if retained_row is not None:
            req.dllm_incomplete_ids = list(range(block))
            req.kv = ReqKvInfo(
                req_pool_idx=retained_row, kv_committed_len=0, kv_allocated_len=block
            )
        else:
            req.dllm_incomplete_ids = []
        return req

    def test_preempt_fail_low_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        self.scheduling_order(schedule_low_priority_values_first=True)
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.memory_budget.total_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req_fail_by_priority_check = self.create_mock_req(
            "new1", priority=2, max_new_tokens=49
        )

        success_by_priority_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, MagicMock()
        )
        self.assertFalse(success_by_priority_check)

        new_req_fail_by_priority_check = self.create_mock_req(
            "new2", priority=1, max_new_tokens=110
        )
        success_by_capacity_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, MagicMock()
        )
        self.assertFalse(success_by_capacity_check)

    def test_preempt_skip_already_preempted_request(self):
        params = [
            ("req_prio_0", 0, 50),
            ("req_prio_1", 1, 75),
            ("req_prio_2", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.memory_budget.total_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = 225
        self.mock_token_allocator.available_size.return_value = 225

        # New request preempts req_prio_0
        first_req = self.create_mock_req(
            "new_req_prio_1", priority=1, max_new_tokens=49
        )
        first_success = adder.preempt_to_schedule(first_req, MagicMock())
        self.assertTrue(first_success)
        self.assertIn(running_reqs[0], adder.preempt_list)
        self.assertEqual(adder.memory_budget.total_offset, 175)
        running_batch.release_req.assert_called_once()

        # Second call needs more tokens than currently free, so it would need to
        # preempt req_prio_0 again if already-preempted requests were not filtered out.
        second_req = self.create_mock_req(
            "second_new_req_prio_1", priority=1, max_new_tokens=76
        )
        second_success = adder.preempt_to_schedule(second_req, MagicMock())

        self.assertFalse(second_success)
        self.assertEqual(adder.memory_budget.total_offset, 175)
        self.assertEqual(adder.preempt_list.count(running_reqs[0]), 1)
        running_batch.release_req.assert_called_once()

    def test_preempt_success_low_priority_values_first_exact_once(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
            ("run4", 2, 125),
            ("run4", 2, 125),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        self.scheduling_order(schedule_low_priority_values_first=True)
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.memory_budget.total_offset, 475)

        self.mock_token_allocator.full_available_size.return_value = (
            475  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 475

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=75)

        success = adder.preempt_to_schedule(new_req, MagicMock())
        self.assertTrue(success)
        self.assertIn(running_reqs[2], adder.preempt_list)
        self.assertEqual(
            adder.memory_budget.total_offset, 375
        )  # 50 + 75 + 100 + 125 + 125 - 100 = 375
        running_batch.release_req.assert_called_once()

    def _shared_preemption_adder(
        self, victims, *, total_bytes=2048, windows=True, new_token_ratio=1.0
    ):
        """A unified-pool adder whose running ``victims`` reserve their decode
        headroom in the shared arena. Their release is a mock: these tests
        are about which requests preemption releases, not what that frees."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch(victims)
        adder = self.create_shared_adder(
            running_batch=running_batch,
            total_bytes=total_bytes,
            windows=windows,
            new_token_ratio=new_token_ratio,
        )
        return adder, running_batch

    def test_unified_preemption_releases_nothing_when_no_set_makes_room(self):
        """When even every preemptible victim leaves the request unadmitted,
        no victim is released."""
        low = self.create_mock_req("low", priority=0, max_new_tokens=1000)
        adder, running_batch = self._shared_preemption_adder([low])
        adder.rem_chunk_tokens = None
        new_req = self.create_shared_req("huge")
        new_req.priority = 5
        new_req.full_untruncated_fill_ids = list(range(100_000))

        self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))
        self.assertEqual(adder.preempt_list, [])
        running_batch.release_req.assert_not_called()
        self.assertEqual(adder.memory_budget.total_offset, 1000)

    def test_preemption_skips_a_streaming_session_turn(self):
        """A preempted session turn keeps its row, so releasing one for a full
        batch would admit a request that then finds no row."""
        turn = self.create_mock_req("turn", priority=0, max_new_tokens=50)
        turn.session = SimpleNamespace(streaming=True)
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch([turn])
        adder = self.create_adder(running_batch)
        self.mock_token_allocator.available_size.return_value = 50
        new_req = self.create_mock_req("new", priority=1, max_new_tokens=49)

        self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))
        running_batch.release_req.assert_not_called()

    def test_a_fixed_pool_preempts_before_matching_only(self):
        """A fixed pool preempts by token counts for a full batch, before the
        request is matched; once it is matched there is nothing left to ask."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        low = self.create_mock_req("low", priority=0, max_new_tokens=50)
        running_batch = self.create_running_batch([low])
        adder = self.create_adder(running_batch)
        self.mock_token_allocator.available_size.return_value = 50
        new_req = self.create_mock_req("new", priority=1, max_new_tokens=49)
        self.assertFalse(adder.preempts_by_demand)

        self.assertTrue(adder.preempt_before_matching(new_req, MagicMock()))
        self.assertEqual(adder.preempt_list, [low])
        self.assertTrue(
            adder.preempt_after_matching(
                new_req,
                MagicMock(),
                min_victims=1,
                has_chunked_req=False,
                truncation_align_size=None,
            )
        )
        running_batch.release_req.assert_called_once()

    def test_unified_preemption_does_not_wait_for_its_own_victim(self):
        """With a parked session holding memory, releasing the last running
        request lets a smaller chunk in; preemption must not count that victim
        as work whose memory the request should wait for."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        prompt = 80

        def adder_after(held, *, park_victim):
            victim = self.create_mock_req("victim", priority=0, max_new_tokens=1)
            # An idle adder runs nothing: the victim's row is parked too.
            adder = self.create_shared_adder(
                total_bytes=8192,
                running_batch=self.create_running_batch(
                    [] if park_victim else [victim]
                ),
                max_num_reqs=2,
            )
            allocator = adder.token_to_kv_pool_allocator
            storage = kv_storage_of(None, allocator)
            if held:
                self.assertIsNotNone(allocator.alloc(held))
            session, row = (SimpleNamespace(kv=ReqKvInfo()) for _ in range(2))
            self.assertIsNotNone(storage.requests.alloc([session, row]))
            storage.park_row(session)
            if park_victim:
                storage.park_row(row)
            victim.kv = row.kv
            req = self.create_shared_req("new", max_new_tokens=4)
            req.priority = 5
            req.full_untruncated_fill_ids = list(range(prompt))
            return adder, req

        capacity = largest_take(
            adder_after(0, park_victim=True)[0].token_to_kv_pool_allocator
        )
        found = False
        for held in range(0, capacity, 4):
            running, req = adder_after(held, park_victim=False)
            running.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            idle, idle_req = adder_after(held, park_victim=True)
            idle.add_one_req(
                idle_req, has_chunked_req=False, truncation_align_size=None
            )
            if running.can_run_list or idle.can_run_list != [idle_req]:
                continue
            if idle_req.extend_end >= 16:  # only a chunk cut below the usual 16
                continue
            found = True
            adder, req = adder_after(held, park_victim=False)
            self.assertTrue(adder.preempt_to_schedule(req, MagicMock()))
            break
        self.assertTrue(found, "no pool state where only a smaller chunk fits")

    def test_preemption_checks_the_ignore_eos_decodes_that_stay(self):
        """With the radix cache off, an ignore-EOS request also needs the
        decodes that stay to finish. The decode check is a stub that counts
        the decodes it is shown: preemption shows it those that stay, without
        the victims, and `add_one_req` then admits on the same answer."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        for survivor_stays in (False, True):
            with self.subTest(survivor_stays=survivor_stays):
                running = [self.create_mock_req("low", priority=0, max_new_tokens=16)]
                if survivor_stays:
                    running.append(
                        self.create_mock_req("high", priority=9, max_new_tokens=16)
                    )
                for r in running:
                    r.origin_input_ids = list(range(4))
                self.mock_tree_cache.disable = True
                adder, running_batch = self._shared_preemption_adder(
                    running, windows=False
                )
                self.assertFalse(adder.is_hybrid_swa)
                running_batch.filter_batch.side_effect = lambda keep_indices: setattr(
                    running_batch, "reqs", [running_batch.reqs[i] for i in keep_indices]
                )
                # Only the new request's own decode can finish.
                adder.memory_budget.ignore_eos_decode_fits = (
                    lambda req_states, **kwargs: len(req_states) == 1
                )
                adder._released_decode_may_fit = lambda *args: True
                new_req = self.create_shared_req("new")
                new_req.priority = 5
                new_req.sampling_params.ignore_eos = True
                new_req.origin_input_ids = list(range(12))

                self.assertEqual(
                    adder.preempt_to_schedule(new_req, MagicMock()), not survivor_stays
                )
                adder.add_one_req(
                    new_req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(adder.can_run_list == [new_req], not survivor_stays)

    def test_preemption_tries_each_ignore_eos_victim_set_in_order(self):
        """A shorter decode that stays can make room when it finishes, so
        releasing one request may admit where releasing two does not: the
        search tries every count in order. The decode check is a stub that
        admits with exactly one decode staying."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        running = [
            self.create_mock_req(rid, priority=priority, max_new_tokens=16)
            for rid, priority in (("low", 0), ("mid", 1))
        ]
        for r in running:
            r.origin_input_ids = list(range(4))
        self.mock_tree_cache.disable = True
        # Memory is ample: only the decode check decides.
        adder, _ = self._shared_preemption_adder(
            running, total_bytes=16384, windows=False
        )
        # Only with one decode staying beside the new request does it fit.
        adder.memory_budget.ignore_eos_decode_fits = lambda req_states, **kwargs: (
            len(req_states) == 2
        )
        adder._released_decode_may_fit = lambda *args: True
        new_req = self.create_shared_req("new")
        new_req.priority = 5
        new_req.sampling_params.ignore_eos = True
        new_req.origin_input_ids = list(range(12))

        self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
        self.assertEqual(adder.preempt_list, [running[0]])

    def test_an_ignore_eos_search_reads_each_decode_state_once(self):
        """A search that admits at no count shows the decode check, at each
        count, the decodes that stay beside the new request, fewest tokens
        left first. It reads each running request's state once and adds one
        request's release per count, so its own work grows with the number of
        candidates, not with its square."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        num_running = 200
        running = [
            self.create_mock_req(
                f"r{i}", priority=i, max_new_tokens=16 + (7 * i) % 23, output_len=i % 5
            )
            for i in range(num_running)
        ]
        for r in running:
            r.origin_input_ids = list(range(4))
        self.mock_tree_cache.disable = True
        adder, running_batch = self._shared_preemption_adder(
            running, total_bytes=1 << 22, windows=False
        )
        budget = adder.memory_budget
        shown = []
        budget.ignore_eos_decode_fits = lambda req_states, **kwargs: (
            shown.append(list(req_states)) or False
        )
        adder._released_decode_may_fit = lambda *args: True
        new_req = self.create_shared_req("new")
        new_req.priority = num_running + 5
        new_req.sampling_params.ignore_eos = True
        new_req.origin_input_ids = list(range(12))
        candidates = adder._preemption_candidates(new_req)
        self.assertEqual(len(candidates), num_running)
        # What a fresh sort of the requests that stay, the new one first, gives.
        expected = []
        for count in range(1, num_running + 1):
            states = map(adder._ignore_eos_state, [new_req, *candidates[count:]])
            expected.append(sorted(states, key=lambda state: state[0]))

        state_reads, sorts, released = [], [], []
        read_state, sort_states = adder._ignore_eos_state, adder._decode_states
        released_by = budget.released_by
        adder._ignore_eos_state = lambda req: state_reads.append(req) or read_state(req)
        adder._decode_states = lambda: sorts.append(1) or sort_states()
        budget.released_by = lambda reqs: (
            released.append(len(list(reqs))) or released_by(reqs)
        )

        self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))

        running_batch.release_req.assert_not_called()
        self.assertEqual(shown, expected)
        self.assertEqual(len(sorts), 1)
        # Each running request once, and the new request once for the index
        # and once per exact check.
        self.assertEqual(len(state_reads), 2 * num_running + 1)
        self.assertEqual(sum(released), num_running)
        self.assertEqual(budget._released_units, {})
        self.assertEqual(adder._leaving, frozenset())

    def test_decode_peak_updates_bound_a_fresh_scan(self):
        """Every maintained bound stays at or above the exact expression, so
        an upper-bound refusal can never prune a feasible victim count."""
        rng = random.Random(0)
        reserve = 8
        for n in (1, 2, 7, 32, 100):
            states = sorted(
                ((rng.random() * 1000, rng.randrange(1000)), key)
                for key in range(n)
            )
            order = list(range(n))
            rng.shuffle(order)
            peak = schedule_policy._DecodePeak(states, reserve)
            active = list(states)
            for key in order:
                freed = 0
                expected = 0.0
                for i, (state, _) in enumerate(active):
                    expected = max(
                        expected,
                        (state[0] + reserve) * (len(active) - i) - freed,
                    )
                    freed += state[1]
                self.assertGreaterEqual(peak.peak, expected)
                peak.remove(key)
                active = [item for item in active if item[1] != key]

    def test_an_unsuccessful_ignore_eos_search_prunes_the_decode_scan(self):
        """The real budget rejects this population at every victim count.
        Incremental upper bounds must prove most counts infeasible instead of
        filtering and scanning all surviving decode states for each one."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        num_running = 128
        running = [
            self.create_mock_req(
                f"r{i}", priority=i, max_new_tokens=16384, output_len=64
            )
            for i in range(num_running)
        ]
        for req in running:
            req.origin_input_ids = list(range(448))
        self.mock_tree_cache.disable = True
        adder, _ = self._shared_preemption_adder(
            running,
            total_bytes=131072 * 32,
            windows=False,
            new_token_ratio=0.098,
        )
        adder.rem_chunk_tokens = None
        new_req = self.create_shared_req("new", max_new_tokens=98304)
        new_req.priority = num_running + 1
        new_req.sampling_params.ignore_eos = True
        new_req.origin_input_ids = list(range(128))
        new_req.full_untruncated_fill_ids = list(range(128))
        exact = adder.memory_budget.ignore_eos_decode_fits
        exact_calls = []
        adder.memory_budget.ignore_eos_decode_fits = (
            lambda states, **kwargs: exact_calls.append(1)
            or exact(states, **kwargs)
        )

        self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))
        self.assertLess(len(exact_calls), 4)

    def test_preemption_commits_the_chunk_approved_before_the_release(self):
        """Extra KV freed by the real release must not make add_one_req choose
        a larger chunk that the compute gate then rejects."""
        running = [self.create_mock_req("low", priority=0, max_new_tokens=16)]
        adder, _ = self._shared_preemption_adder(
            running, total_bytes=1 << 20, windows=False
        )
        adder.rem_chunk_tokens = 384
        new_req = self.create_shared_req("new")
        new_req.priority = 5
        new_req.origin_input_ids = list(range(448))
        new_req.full_untruncated_fill_ids = list(range(448))
        release = adder._release_victims

        def release_and_offer_a_larger_chunk(victims, retirer):
            release(victims, retirer)
            adder.rem_chunk_tokens = 448

        adder._release_victims = release_and_offer_a_larger_chunk
        with patch.object(
            adder,
            "_check_prefill_tile_budget",
            side_effect=lambda tokens: (
                AddReqResult.OTHER if tokens > 384 else None
            ),
        ):
            self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
            self.assertEqual(adder._preempted_plan.admission.extend_len, 384)
            adder.add_one_req(new_req, False, None)

        self.assertEqual(adder.can_run_list, [new_req])
        self.assertEqual(new_req.extend_end, 384)
        self.assertIs(adder.new_chunked_req, new_req)

    def test_preemption_finds_a_feasible_count_when_more_victims_do_not_fit(self):
        """One victim selects a 384-token chunk that passes; two or three
        select a 512-token chunk the compute gate rejects. The search cannot
        assume that releasing more keeps admission true."""
        running = [
            self.create_mock_req(f"low{i}", priority=i, max_new_tokens=16)
            for i in range(3)
        ]
        adder, _ = self._shared_preemption_adder(
            running, total_bytes=1 << 20, windows=False
        )
        adder.rem_chunk_tokens = 512
        new_req = self.create_shared_req("new")
        new_req.priority = 10
        new_req.origin_input_ids = list(range(512))
        new_req.full_untruncated_fill_ids = list(range(512))
        adder._check_prefill_budget = lambda *args, **kwargs: (
            True,
            384 if len(adder._leaving) == 1 else 512,
        )
        with patch.object(
            adder,
            "_check_prefill_tile_budget",
            side_effect=lambda tokens: (
                AddReqResult.OTHER if tokens > 384 else None
            ),
        ):
            self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
            self.assertEqual(adder.preempt_list, running[:1])
            adder.add_one_req(new_req, False, None)

        self.assertEqual(adder.can_run_list, [new_req])
        self.assertEqual(new_req.extend_end, 384)

    def test_an_ignore_eos_search_adds_each_release_to_the_one_before(self):
        """The release a count is checked with is what `released_by` answers
        for all its requests at once, though the search sums it one request
        at a time."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        running = [
            self.create_mock_req(f"r{i}", priority=i, max_new_tokens=11 + 3 * i)
            for i in range(6)
        ]
        for r in running:
            r.origin_input_ids = list(range(4))
        self.mock_tree_cache.disable = True
        adder, _ = self._shared_preemption_adder(running, total_bytes=1 << 18)
        adder.is_hybrid_swa = False
        budget = adder.memory_budget
        new_req = self.create_shared_req("new")
        new_req.priority = 20
        new_req.sampling_params.ignore_eos = True
        new_req.origin_input_ids = list(range(12))
        candidates = adder._preemption_candidates(new_req)
        credited = []
        crediting_release = budget.crediting_release
        budget.crediting_release = lambda release: (
            credited.append(release) or crediting_release(release)
        )
        budget.ignore_eos_decode_fits = lambda req_states, **kwargs: False
        adder._released_decode_may_fit = lambda *args: True

        for min_victims in (0, 3):
            with self.subTest(min_victims=min_victims):
                del credited[:]
                victims = adder._victims_by_demand(
                    new_req,
                    candidates,
                    has_chunked_req=False,
                    truncation_align_size=None,
                    min_victims=min_victims,
                )
                self.assertEqual(victims, [])
                counts = range(max(min_victims, 1), len(candidates) + 1)
                self.assertEqual(
                    credited, [budget.released_by(candidates[:c]) for c in counts]
                )
                self.assertGreater(credited[-1].tokens, 0)

    def test_preemption_stops_at_the_prefill_request_limit(self):
        """A batch at its request limit admits no one more, so no running
        request is evicted for the next candidate."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        low = self.create_mock_req("low", priority=0, max_new_tokens=16)
        adder, running_batch = self._shared_preemption_adder([low])
        adder.prefill_max_requests = 1
        adder.can_run_list = [self.create_shared_req("admitted")]
        new_req = self.create_shared_req("new")
        new_req.priority = 5

        self.assertFalse(adder.preempt_before_matching(new_req, MagicMock()))
        self.assertFalse(adder.preempt_to_schedule(new_req, MagicMock()))
        running_batch.release_req.assert_not_called()

    def test_unpreemptable_state_slot_refusal_counts_against_staging(self):
        """With the batch full `add_one_req` does not run, so a staged
        checkpoint whose state slot no victim frees is counted against its
        retry limit here; any other refusal is not."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        for slot_fits in (False, True):
            with self.subTest(refused_for="other" if slot_fits else "state slot"):
                adder, req = self._build_mamba_restore_admission(
                    holds_state=False, available_slots=0
                )
                low = self.create_mock_req("low", priority=0, max_new_tokens=16)
                adder.running_batch = self.create_running_batch([low])
                req.priority = 5
                if slot_fits:
                    adder._plan_admission = lambda *args, **kwargs: (
                        schedule_policy._Refused(AddReqResult.NO_TOKEN)
                    )

                self.assertFalse(
                    adder.preempt_after_matching(
                        req,
                        MagicMock(),
                        min_victims=1,
                        has_chunked_req=False,
                        truncation_align_size=None,
                    )
                )
                defer = self.mock_tree_cache.buffer_pipeline.defer_staged_admission
                if slot_fits:
                    defer.assert_not_called()
                else:
                    defer.assert_called_once_with(req, "mamba")

    def _assert_swap(self, adder, running_batch, req, *, released):
        """With the batch full, ``req``'s preemption releases only if
        ``released``."""
        admits = adder.preempt_after_matching(
            req,
            MagicMock(),
            min_victims=1,
            has_chunked_req=False,
            truncation_align_size=None,
        )
        self.assertEqual(admits, released)
        self.assertEqual(running_batch.release_req.called, released)

    def test_preemption_releases_nothing_the_queue_cannot_take_back(self):
        """A victim with no room in the waiting queue would end in a 503, so
        the queue is asked first; one that cannot resume is never a victim."""
        for resumable, room in ((True, False), (True, True), (False, True)):
            with self.subTest(resumable=resumable, room=room):
                low = self.create_mock_req("low", priority=0, max_new_tokens=16)
                low.resumable_by_reprefill = resumable
                adder, running_batch = self._shared_preemption_adder([low])
                adder.can_requeue = MagicMock(return_value=room)
                new_req = self.create_shared_req("new")
                new_req.priority = 5

                self._assert_swap(
                    adder, running_batch, new_req, released=resumable and room
                )
                if resumable:
                    adder.can_requeue.assert_called_once_with([low], [new_req])
                else:
                    adder.can_requeue.assert_not_called()

    def test_preemption_releases_nothing_the_delayer_would_hold_back(self):
        """A delayed pass prefills no one, so the delayer is asked before the
        release, about the batch as it stands without the victim."""
        for allow in (False, True):
            with self.subTest(allow=allow):
                low = self.create_mock_req("low", priority=0, max_new_tokens=16)
                adder, running_batch = self._shared_preemption_adder([low])
                running_batch.batch_size.return_value = 1
                delayer = MagicMock()
                delayer.negotiate_should_allow_prefill.return_value = allow
                adder.prefill_delayer_single_pass = delayer
                new_req = self.create_shared_req("new")
                new_req.priority = 5

                self._assert_swap(adder, running_batch, new_req, released=allow)
                kwargs = delayer.negotiate_should_allow_prefill.call_args.kwargs
                self.assertEqual(kwargs["running_batch"], 0)

    def test_preemption_releases_nothing_for_an_ignore_eos_chunk_of_no_tokens(self):
        """An ignore-EOS chunk limit below the cut grid runs no chunk, so no one
        is released for it."""
        self.mock_tree_cache.disable = True
        for grid in (64, 1):
            with self.subTest(grid=grid):
                low = self.create_mock_req("low", priority=0, max_new_tokens=16)
                low.origin_input_ids = list(range(4))
                adder, running_batch = self._shared_preemption_adder(
                    [low], windows=False, total_bytes=8192
                )
                adder.memory_budget.ignore_eos_decode_fits = (
                    lambda req_states, **kwargs: len(req_states) == 1
                )
                adder._released_decode_may_fit = lambda *args: True
                adder.mamba_chunk_grid, adder.strict_chunk_grid = grid, True
                new_req = self.create_shared_req("new")
                new_req.priority = 5
                new_req.sampling_params.ignore_eos = True
                new_req.full_untruncated_fill_ids = list(range(32))
                new_req.origin_input_ids = list(range(32))

                self._assert_swap(adder, running_batch, new_req, released=grid == 1)

    def test_preemption_aborts_a_victim_that_cannot_resume(self):
        """A victim whose release finds no KV backup or rebuild is aborted, not
        requeued: requeueing it would resume a request whose KV is gone."""
        victim = self.create_mock_req("victim", priority=0, max_new_tokens=50)
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch([victim])
        running_batch.release_req.return_value = False
        adder = self.create_adder(running_batch)
        self.mock_token_allocator.full_available_size.return_value = 50
        self.mock_token_allocator.available_size.return_value = 50
        new_req = self.create_mock_req("new", priority=1, max_new_tokens=49)

        self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
        self.assertEqual(adder.preempt_list, [])
        self.assertEqual(adder.preempt_aborted, [victim])
        (reason,), _ = victim.request_finish.call_args
        self.assertIsInstance(reason, FINISH_ABORT)

    def test_running_window_growth_is_credited_and_released(self):
        """The pass reserves each window's growth for a running decode; the
        check before a release gives that back and restores it after, and the
        release drops it for the rest of the pass."""
        low = self.create_mock_req("low", priority=0, max_new_tokens=16)
        low.decode_batch_idx = 1
        adder, _ = self._shared_preemption_adder([low])
        budget = adder.memory_budget
        (name,) = (name for name, _ in budget.windows)
        reserved = dict(budget.window_offsets)
        release = budget.released_by([low])
        self.assertEqual(release.tokens, 16)
        self.assertGreater(release.window_tokens[name], 0)
        self.assertEqual(reserved[name], release.window_tokens[name])

        with budget.crediting_release(release):
            self.assertEqual(budget.total_offset, 0)
            self.assertEqual(budget.window_offsets[name], 0)
            with self.assertRaises(AssertionError):
                with budget.crediting_release(release):
                    pass
        self.assertEqual((budget.total_offset, budget.window_offsets), (16, reserved))

        adder._release_victims([low], MagicMock())
        self.assertEqual(budget.total_offset, 0)
        self.assertEqual(budget.window_offsets[name], 0)
        self.assertEqual(budget.released_by([low]).window_tokens[name], 0)

    def _really_running(self, held, *, max_new_tokens=16, **pool):
        """An adder over a unified pool with its prefix cache, beside a real
        running batch released through a real retirer. Each request of ``held``
        (its tokens; the first is preempted first) holds what its prefill and
        first decode left: a request row and KV rows with their window rows."""
        if pool.get("state_slots"):
            # Its context states the checkpoint grid, and the default order.
            setup_allocator_context()
            self.addCleanup(reset_context)
        else:
            self.scheduling_order(schedule_low_priority_values_first=False)
        bundle, allocator, cache = self.create_unified_cache(**pool)
        table = bundle.req_to_token_pool
        storage = kv_storage_of(table, allocator)
        victims = []
        for priority, tokens in enumerate(held):
            req = Req(
                f"victim{priority}",
                "",
                array(
                    "q", range(1000 * (priority + 1), 1000 * (priority + 1) + tokens)
                ),
                SamplingParams(max_new_tokens=max_new_tokens),
            )
            req.priority = priority
            req.time_stats.wait_queue_entry_time = 0.0
            req.decode_batch_idx = 1
            self.assertIsNotNone(storage.acquire([req]))
            rows = allocator.alloc(tokens)
            self.assertIsNotNone(rows)
            table.write((req.kv.req_pool_idx, slice(0, tokens)), rows)
            req.kv.kv_allocated_len = req.kv.kv_committed_len = tokens
            victims.append(req)
        batch = ScheduleBatch(reqs=victims)
        batch.tree_cache = cache
        # The batch's tensors are not built here: only its request list is kept.
        batch.filter_batch = lambda keep_indices: setattr(
            batch, "reqs", [batch.reqs[i] for i in keep_indices]
        )
        retirer = RequestRetirer(
            tree_cache=cache,
            beam_coordinator=MagicMock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=MagicMock(),
            send_abort_output=MagicMock(),
            stream_output=MagicMock(),
        )
        adder = self.create_adder(
            batch,
            page_size=4,
            rem_chunk_tokens=16,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
        )
        return adder, batch, retirer

    def _real_req(self, cache, prompt, *, max_new_tokens=8):
        req = Req(
            "new",
            "",
            array("q", range(prompt)),
            SamplingParams(max_new_tokens=max_new_tokens),
        )
        req.priority = 5
        req.init_next_round_input(cache)
        return req

    @staticmethod
    def _free_units(adder):
        """What is physically free: request table rows, state slots, token rows."""
        allocator = adder.token_to_kv_pool_allocator
        slots = allocator.state_slots
        return (
            adder.tree_cache.req_to_token_pool.available_size(),
            0 if slots is None else slots.available_size(),
            largest_take(allocator),
        )

    @staticmethod
    def _budget_state(budget):
        return (
            budget.total_offset,
            dict(budget.window_offsets),
            budget.pending_state_slots,
            budget.pending_request_rows,
            dict(budget._released_units),
            budget._released_rows,
        )

    def _preempt_then_admit(self, adder, retirer, req, *, min_victims=0, **plan_args):
        """Run a pass's two steps for ``req``, and check what holds whatever
        they decide: a check that releases no one leaves the budget as it was;
        a release frees at least what the check credited; and the request it
        was made for is admitted, with rows and memory it can then take.
        Returns the released requests."""
        plan_args = dict(
            dict(has_chunked_req=False, truncation_align_size=None), **plan_args
        )
        budget = adder.memory_budget
        held = {id(r): r.kv.kv_allocated_len for r in adder.running_batch.reqs}
        credited = []
        release_running = budget.release_running

        def record(reqs):
            credited.append(budget.released_by(reqs))
            release_running(reqs)

        budget.release_running = record
        budget_before, free_before = self._budget_state(budget), self._free_units(adder)

        admits = adder.preempt_after_matching(
            req, retirer, min_victims=min_victims, **plan_args
        )

        released = list(adder.preempt_list)
        self.assertEqual(adder.preempt_aborted, [])
        if not released:
            self.assertEqual(self._budget_state(budget), budget_before)
            self.assertEqual(self._free_units(adder), free_before)
            self.assertEqual(admits, min_victims == 0)
            return released
        self.assertTrue(admits)
        self.assertGreaterEqual(len(released), min_victims)
        (credit,) = credited
        rows, slots, tokens = (
            after - before
            for before, after in zip(free_before, self._free_units(adder))
        )
        self.assertEqual((rows, slots), (credit.request_rows, credit.state_slots))
        self.assertEqual(rows, len(released))
        # Their KV rows come back too, though the check counted on none of them.
        self.assertGreaterEqual(tokens, sum(held[id(r)] for r in released))

        adder.add_one_req(req, **plan_args)

        self.assertEqual(adder.can_run_list, [req])
        allocator = adder.token_to_kv_pool_allocator
        storage = kv_storage_of(adder.tree_cache.req_to_token_pool, allocator)
        self.assertIsNotNone(storage.acquire([req]))
        self.assertIsNotNone(allocator.alloc(req.extend_end - req.prefix_len))
        return released

    # Two running requests on a FULL + window pool with a row to spare, and on
    # one with state slots as well, whose request table is full.
    _WINDOW_POOL = dict(total_bytes=8192, max_num_reqs=3)
    _STATE_POOL = dict(total_bytes=28672, max_num_reqs=3, state_slots=8)

    def test_a_release_the_check_accepts_admits_the_request(self):
        """Whatever the prompt and however many requests must leave for a row,
        a real release that the check accepted admits the request in the same
        pass (`_preempt_then_admit`), whole or as a first chunk."""
        for pool in (self._WINDOW_POOL, self._STATE_POOL):
            outcomes = set()
            for min_victims, prompt in itertools.product((0, 1, 2), range(4, 124, 8)):
                with self.subTest(pool=pool, min_victims=min_victims, prompt=prompt):
                    adder, _, retirer = self._really_running([24, 24], **pool)
                    req = self._real_req(adder.tree_cache, prompt)
                    released = self._preempt_then_admit(
                        adder, retirer, req, min_victims=min_victims
                    )
                    outcomes.add((len(released), adder.new_chunked_req is req))
            with self.subTest(pool=pool):
                # One and both released, for a whole prompt and for a chunk.
                self.assertLessEqual({(1, True), (2, True), (2, False)}, outcomes)
                self.assertIn(0, {count for count, _ in outcomes})

    def test_kv_rows_a_release_would_free_are_not_counted_on(self):
        """The check credits no KV row of a victim, so a request that only
        those rows would make room for releases no one, though it would fit
        once they left."""
        prompt = 80
        adder, batch, retirer = self._really_running([24, 24], **self._WINDOW_POOL)
        req = self._real_req(adder.tree_cache, prompt)
        self.assertEqual(self._preempt_then_admit(adder, retirer, req), [])
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [])

        adder._release_victims(list(batch.reqs), retirer)
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [req])

    def test_a_requeued_victims_prefetch_takes_nothing_promised_to_the_request(self):
        """Queueing a request may start a prefetch, which takes device memory
        at once and keeps it while it runs: here the pages of the victim's own
        prefix and a state slot. The pool cannot serve that and the request
        the release was for, whose memory the batch takes after admission. So
        the victims are queued once the batch holds its memory
        (`Scheduler.requeue_preempted`), and it is the prefetch that goes
        short."""
        held = 24
        adder, batch, retirer = self._really_running(
            [held], total_bytes=28672, max_num_reqs=2, state_slots=8
        )
        allocator = adder.token_to_kv_pool_allocator
        slots = allocator.state_slots
        (victim,) = batch.reqs
        # Other state holds every slot the pool can still serve.
        while slots.alloc(1) is not None:
            pass
        req = self._real_req(adder.tree_cache, 12)
        plan_args = dict(has_chunked_req=False, truncation_align_size=None)
        self.assertTrue(
            adder.preempt_after_matching(req, retirer, min_victims=0, **plan_args)
        )
        self.assertEqual(adder.preempt_list, [victim])
        adder.add_one_req(req, **plan_args)
        self.assertEqual(adder.can_run_list, [req])

        prefetched = []
        s = Scheduler.__new__(Scheduler)
        empty_request_lists(s)
        s._flush_linker_ingress_batch = MagicMock()
        s._uses_pp_linker_boundary = lambda: False
        s.invariant_checker = MagicMock()
        s._set_or_validate_priority = lambda queued: True
        s._abort_on_queued_limit = lambda queued: False
        s._prefetch_kvcache = lambda queued: prefetched.append(
            (allocator.alloc(held), slots.alloc(1))
        )
        s.processed_tokens_counter = 0
        s.metrics_reporter = SimpleNamespace(enable_metrics=False)

        # The batch takes its memory (`ScheduleBatch.prepare_for_extend`), then
        # the pass queues the victims.
        storage = kv_storage_of(adder.tree_cache.req_to_token_pool, allocator)
        self.assertIsNotNone(storage.acquire([req]))
        self.assertIsNotNone(allocator.alloc(req.extend_end - req.prefix_len))
        s.requeue_preempted(adder)

        self.assertEqual(list(s.waiting_queue), [victim])
        ((pages, slot),) = prefetched
        self.assertTrue(pages is None or slot is None)

    def test_preemption_releases_the_rows_the_batch_is_short_of(self):
        """With the batch full, releasing one request for memory is not enough
        when the row gate is short of more rows (rows promised to beam
        members): preemption releases that many, or no one."""
        for promised, beam_width, released in (
            (0, None, 1),
            (1, None, 2),
            (0, 2, 2),  # a beam leader seats two rows
            (2, None, 0),
        ):
            with self.subTest(promised=promised, beam_width=beam_width):
                adder, batch, retirer = self._really_running(
                    [24, 24], total_bytes=8192, max_num_reqs=2
                )
                override = get_context().override_server_args(pp_max_micro_batch_size=8)
                override.install()
                self.addCleanup(override.restore)
                s = Scheduler.__new__(Scheduler)
                s.req_to_token_pool = adder.tree_cache.req_to_token_pool
                s.beam_coordinator = SimpleNamespace(
                    pending_member_rows=lambda batch: promised,
                    pending_member_rows_of=lambda reqs: 0,
                )
                gate = dict(beam_width=beam_width, running_batch=batch)
                self.assertEqual(s.get_num_allocatable_reqs(2, **gate), 0)
                min_victims = s.victims_for_a_row(2, 0, **gate)
                req = self._real_req(adder.tree_cache, 8)

                self.assertEqual(
                    len(
                        self._preempt_then_admit(
                            adder, retirer, req, min_victims=min_victims
                        )
                    ),
                    released,
                )
                # The gate now counts a row for the request, which took it.
                self.assertEqual(
                    s.get_num_allocatable_reqs(
                        len(batch.reqs), num_held_rows=len(adder.can_run_list), **gate
                    ),
                    int(bool(released)),
                )

    def test_victim_search_takes_the_fewest_the_check_and_the_rows_allow(self):
        """The search returns the shortest leading run of candidates the check
        accepts, no shorter than the rows needed, and no one when none does."""
        victims = [
            self.create_mock_req(f"v{i}", priority=i, max_new_tokens=4)
            for i in range(5)
        ]
        adder, _ = self._shared_preemption_adder(victims)
        req = self.create_shared_req("new")
        for enough, min_victims in itertools.product(range(1, 7), range(0, 7)):
            with self.subTest(enough=enough, min_victims=min_victims):
                adder._admits_with_or_without_load = lambda req, **_: (
                    len(adder._leaving) >= enough
                )
                expected = max(enough, min_victims)
                self.assertEqual(
                    adder._victims_by_demand(
                        req,
                        victims,
                        has_chunked_req=False,
                        truncation_align_size=None,
                        min_victims=min_victims,
                    ),
                    victims[:expected] if expected <= len(victims) else [],
                )

    def _host_hit_req(self, adder, prompt, *, host_hit):
        """A request whose first ``host_hit`` tokens are a FULL host hit."""
        req = self._real_req(adder.tree_cache, prompt)
        req.host_hit_length = host_hit
        req.best_match_node = req.last_node
        return req

    def test_a_load_back_that_fails_after_a_release_recomputes(self):
        """Victims are released for the request already, so when its host hit
        does not load back (its reservation fails, or the load declines or
        fails), it is admitted recomputing the hit in the same pass. A request
        no one was released for keeps waiting for its load."""
        for failure, preempts in itertools.product(
            ("reserve", "declined", "failed"), (True, False)
        ):
            with self.subTest(failure=failure, preempts=preempts):
                adder, _, retirer = self._really_running([24, 24], **self._WINDOW_POOL)
                req = self._host_hit_req(adder, 40 if preempts else 8, host_hit=4)
                if failure == "reserve":
                    adder.memory_budget.prepare_load_back = lambda **kwargs: False
                elif failure == "declined":
                    adder.tree_cache.init_load_back = lambda params: None
                # Otherwise the cache has no host tier to load from.

                if preempts:
                    self.assertTrue(self._preempt_then_admit(adder, retirer, req))
                    self.assertEqual((req.prefix_len, req.host_loaded_length), (0, 0))
                    continue
                self.assertEqual(self._preempt_then_admit(adder, retirer, req), [])
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                # The pre-existing fallback of a load that ran and loaded nothing.
                self.assertEqual(adder.can_run_list == [req], failure == "failed")

    def test_preemption_needs_the_recompute_to_fit_too(self):
        """A host hit that may not load back leaves the request recomputing it.
        Here the hit keeps the prompt within one chunk and the recompute does
        not, which a pass with a chunked request under way cannot take: no one
        is released."""
        for has_chunked_req in (True, False):
            with self.subTest(has_chunked_req=has_chunked_req):
                adder, batch, retirer = self._really_running(
                    [24, 24], **self._WINDOW_POOL
                )
                req = self._host_hit_req(adder, 24, host_hit=16)
                with adder._as_if_released(list(batch.reqs)):
                    plans = [
                        adder._plan_admission(
                            req,
                            has_chunked_req=has_chunked_req,
                            truncation_align_size=None,
                            recompute=recompute,
                        )
                        for recompute in (False, True)
                    ]
                self.assertEqual(plans[0].admission.prefix_len, 16)
                self.assertEqual(
                    isinstance(plans[1], schedule_policy._Refused), has_chunked_req
                )

                released = self._preempt_then_admit(
                    adder, retirer, req, min_victims=1, has_chunked_req=has_chunked_req
                )
                self.assertEqual(bool(released), not has_chunked_req)

    def test_preemption_releases_no_one_for_a_prefix_only_a_load_completes(self):
        """State or window rows on the host are part of the prefix the request
        matched, and a load only its own run confirms may not run: either way
        no recompute stands in for the load, so no one is released."""

        def state_on_host(adder, req):
            req.mamba_host_hit_length = 1

        def window_on_host(adder, req):
            (name,) = (name for name, _ in adder.memory_budget.windows)
            req.matched_window_host_hit_lengths = {name: 4}

        def staged(adder, req):
            adder.tree_cache.buffer_pipeline = SimpleNamespace(
                defer_staged_admission=MagicMock()
            )

        def external(adder, req):
            adder.tree_cache.linker = SimpleNamespace(has_hit=lambda rid: True)

        for unloaded in (None, state_on_host, window_on_host, staged, external):
            with self.subTest(unloaded=unloaded and unloaded.__name__):
                adder, _, retirer = self._really_running([24, 24], **self._WINDOW_POOL)
                req = self._host_hit_req(adder, 40, host_hit=4)
                self.assertFalse(adder.tree_cache.load_back_unpredictable(req))
                if unloaded is not None:
                    unloaded(adder, req)
                self.assertEqual(
                    adder.tree_cache.load_back_unpredictable(req),
                    unloaded in (staged, external),
                )

                released = adder.preempt_to_schedule(req, retirer)

                self.assertEqual(released, unloaded is None)
                self.assertEqual(bool(adder.preempt_list), unloaded is None)

    def test_a_host_only_state_checkpoint_load_is_unpredictable(self):
        """Its anchor may still have a load in flight, which the load declines."""
        adder, _, _ = self._really_running([24], **self._STATE_POOL)
        cache = adder.tree_cache
        req = self._real_req(cache, 8)
        self.assertFalse(cache.load_back_unpredictable(req))
        cache.components[ComponentType.MAMBA].host_only_checkpoint = True
        self.assertTrue(cache.load_back_unpredictable(req))

    def test_mixed_chunk_prefill_budgets(self):
        self.mock_token_allocator.available_size.return_value = 1000

        decode_reqs = [
            self.create_mock_req(f"decode_{i}", priority=0, max_new_tokens=50)
            for i in range(8)
        ]
        running_batch = self.create_running_batch(decode_reqs)

        adder = self.create_adder(
            running_batch,
            rem_input_tokens=200,
            rem_chunk_tokens=64,
            num_mixed_decode_tokens=len(decode_reqs),
        )

        self.assertEqual(adder.rem_input_tokens, 192)  # 200 - 8
        self.assertEqual(adder.rem_chunk_tokens, 56)  # 64 - 8
        self.assertEqual(adder.memory_budget.total_offset, 408)  # 8 + 8 * 50
        self.assertEqual(adder.memory_budget.current_offset, 8)
        self.assertEqual(adder.budget_state(), AddReqResult.CONTINUE)

        # Add a prefill that exactly consumes the chunk budget
        req1 = self._create_delayer_req(56, rid="req1", max_new_tokens=64)

        result1 = adder.add_one_req(
            req1, has_chunked_req=False, truncation_align_size=None
        )

        self.assertEqual(len(adder.can_run_list), 1)
        self.assertEqual(adder.rem_chunk_tokens, 0)  # 56 - 56
        self.assertEqual(adder.rem_input_tokens, 136)  # 192 - 56
        self.assertEqual(result1, AddReqResult.OTHER)

        # 3 decode requests finished
        remaining_decode_reqs = decode_reqs[3:]
        running_batch2 = self.create_running_batch(remaining_decode_reqs)

        adder2 = self.create_adder(
            running_batch2,
            rem_input_tokens=200,
            rem_chunk_tokens=64,
            num_mixed_decode_tokens=len(remaining_decode_reqs),
        )

        self.assertEqual(adder2.rem_input_tokens, 195)  # 200 - 5
        self.assertEqual(adder2.rem_chunk_tokens, 59)  # 64 - 5
        self.assertEqual(adder2.memory_budget.total_offset, 255)  # 5 + 5 * 50
        self.assertEqual(adder2.budget_state(), AddReqResult.CONTINUE)

        # Same prefill no longer exhausts the chunk budget
        req2 = self._create_delayer_req(56, rid="req2", max_new_tokens=64)

        result2 = adder2.add_one_req(
            req2, has_chunked_req=False, truncation_align_size=None
        )

        self.assertEqual(len(adder2.can_run_list), 1)
        self.assertEqual(adder2.rem_chunk_tokens, 3)  # 59 - 56 = 3 remaining
        self.assertEqual(result2, AddReqResult.CONTINUE)

        # Fit last small prefill request
        req3 = self._create_delayer_req(3, rid="req3", max_new_tokens=16)

        result3 = adder2.add_one_req(
            req3, has_chunked_req=False, truncation_align_size=None
        )

        self.assertEqual(len(adder2.can_run_list), 2)
        self.assertEqual(adder2.rem_chunk_tokens, 0)  # 3 - 3 = 0
        self.assertEqual(result3, AddReqResult.OTHER)

    @patch(
        "sglang.srt.managers.schedule_policy.page_interleave_shard_size",
        return_value=4,
    )
    def test_ignore_eos_reserves_all_shard_class_pages(self, _shard_size):
        """Disabled-radix admission must charge one page per shard class."""
        self.mock_tree_cache.disable = True
        self.mock_token_allocator.page_size = 16
        self.mock_token_allocator.shard_spec = SimpleNamespace(
            max_prefix_tokens=1024, chunk_tokens=1024
        )
        self.mock_token_allocator.available_size.return_value = 64
        adder = self.create_adder(self.create_running_batch(), page_size=16)

        req = self.create_mock_req("ignore_eos", priority=0, max_new_tokens=1)
        req.sampling_params.ignore_eos = True
        req.origin_input_ids = list(range(16))
        req.full_untruncated_fill_ids = list(range(16))
        req.last_node = MagicMock()

        result = adder.add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )

        self.assertEqual(result, AddReqResult.NO_TOKEN)
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(req.extend_end)

    def test_ignore_eos_chunks_a_streaming_session_turn_after_its_prefix(self):
        self.mock_tree_cache.disable = True
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_token_allocator.available_size.return_value = 4096
        adder = self.create_adder(self.create_running_batch(), rem_chunk_tokens=128)

        req = self.create_mock_req("session-turn", priority=0, max_new_tokens=8)
        req.sampling_params.ignore_eos = True
        req.origin_input_ids = list(range(512))
        req.full_untruncated_fill_ids = list(range(512))
        req.prefix_len = 64

        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

        self.assertEqual(adder.can_run_list, [req])
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(req.extend_end, 64 + 128)
        self.assertEqual(adder.rem_chunk_tokens, 0)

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
        self.assertEqual(adder.kv_shard_block_bound_pages, 2)
        self.assertEqual(adder.kv_shard_chunk_pages, 1)

        # Rejection leaves the remaining chunk scratch usable.
        third = self.create_sharded_req("no-prefix", prefix_len=0)
        self.assertEqual(
            adder.add_one_req(third, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        self.assertEqual(adder.can_run_list, [first, third])
        self.assertEqual(adder.kv_shard_block_bound_pages, 2)
        self.assertEqual(adder.kv_shard_chunk_pages, 2)

    def test_sharded_admission_reserves_only_selected_chunk(self):
        # Use normal page rounding without a sharding alignment override.
        for remaining, selected, verdict in (
            (8, 8, AddReqResult.OTHER),
            (7, 4, AddReqResult.CONTINUE),
        ):
            with self.subTest(remaining=remaining):
                adder = self.create_sharded_adder(chunk_tokens=8)
                adder.exact_chunk_fill = False
                adder.rem_chunk_tokens = remaining
                req = self.create_sharded_req("chunked", extend_len=28)

                self.assertEqual(
                    adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    ),
                    verdict,
                )
                self.assertEqual(adder.can_run_list, [req])
                self.assertIs(adder.new_chunked_req, req)
                self.assertEqual((req.prefix_len, req.extend_end), (12, 12 + selected))
                self.assertEqual(adder.kv_shard_block_bound_pages, 2)
                self.assertEqual(adder.kv_shard_chunk_pages, selected // 4)

    def test_sharded_admission_reserves_nothing_when_delayed(self):
        delayer = _RecordingDelayer(allow=False)
        adder = self.create_sharded_adder(prefill_delayer_single_pass=delayer)
        req = self.create_sharded_req("delayed")

        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(req.extend_end)
        self.assertEqual(adder.kv_shard_block_bound_pages, 0)
        self.assertEqual(adder.kv_shard_chunk_pages, 0)

        delayer.allow = True
        self.assertEqual(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(adder.kv_shard_block_bound_pages, 2)
        self.assertEqual(adder.kv_shard_chunk_pages, 1)

    def test_bootstrap_limit_is_the_admission_boundary(self):
        """The P/D bootstrap check rejects every prompt that admission can
        never fit, so none of them waits in the queue forever."""
        page_size, tokens_per_rank = 64, 16384
        self.assertEqual(
            max_bootstrap_input_len(capacity=32768, page_size=64, shard_size=2), 32576
        )
        self.assertEqual(
            max_bootstrap_input_len(capacity=16384, page_size=64, shard_size=1), 16256
        )
        for shard_size in (1, 2, 4):
            capacity = shard_size * tokens_per_rank
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.request_retirer = SimpleNamespace(retire_unadmitted=MagicMock())
            queue.max_input_len = max_bootstrap_input_len(
                capacity=capacity, page_size=page_size, shard_size=shard_size
            )
            limit = queue.max_input_len
            # Both admission paths fit the limit; the stricter ignore_eos path
            # (radix cache disabled) refuses one token more.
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
                    self.assertEqual(adder.rem_total_tokens, capacity)  # empty pool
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
        self.assertEqual(adder.kv_shard_block_bound_pages, 2)

    def _build_hybrid_swa_chunked_req(
        self,
        *,
        page_size,
        rem_swa,
        rem_chunk=2048,
        extend_input_len=500,
        is_hybrid_swa=True,
        full_available=100_000,
    ):
        self.mock_token_allocator.swa_available_size.return_value = rem_swa
        self.mock_token_allocator.full_available_size.return_value = full_available
        self.mock_token_allocator.available_size.return_value = full_available
        self.mock_tree_cache.sliding_window_size = 128
        adder = self.create_adder(
            self.create_running_batch(),
            page_size=page_size,
            rem_chunk_tokens=rem_chunk,
        )
        adder.is_hybrid_swa = is_hybrid_swa
        if is_hybrid_swa:
            adder.memory_budget = SWAPrefillBudget(
                self.mock_token_allocator, self.mock_tree_cache
            )

        req = self.create_mock_req("chunked", priority=0, max_new_tokens=128)
        req.prefix_len = 0
        req.full_untruncated_fill_ids = list(range(extend_input_len))
        return adder, req

    def test_add_chunked_req_hybrid_swa_reserves_page_for_alloc_extend(self):
        # alloc_extend needs extend_num_tokens + page_size per request. If the
        # scheduler hands out all of rem_swa_tokens, alloc_extend cannot get its
        # extra page and OOMs. With the fix, extend_input_len must cap at
        # rem_swa_tokens - page_size so the page is reserved.
        PAGE_SIZE = 64
        REM_SWA = 100
        adder, req = self._build_hybrid_swa_chunked_req(
            page_size=PAGE_SIZE, rem_swa=REM_SWA
        )

        result = adder.add_chunked_req(req)

        self.assertIs(result, req)  # truncated → chunked prefill continues
        start, end = req.prefix_len, req.extend_end
        new_len = end - start
        self.assertLessEqual(new_len + PAGE_SIZE, REM_SWA)
        self.assertEqual(new_len, REM_SWA - PAGE_SIZE)

    def test_add_chunked_req_hybrid_swa_defers_when_swa_below_page(self):
        # When rem_swa_tokens <= page_size there is no room to serve even the
        # reservation, so the chunked req must be deferred (returned unchanged)
        # instead of falling back to rem_chunk_tokens and bypassing SWA budget.
        PAGE_SIZE = 64
        adder, req = self._build_hybrid_swa_chunked_req(
            page_size=PAGE_SIZE, rem_swa=PAGE_SIZE
        )

        result = adder.add_chunked_req(req)

        self.assertIs(result, req)
        self.assertIsNone(req.extend_end)
        self.assertEqual(len(adder.can_run_list), 0)

    def test_a_continuation_below_the_checkpoint_grid_waits(self):
        """REGRESSION: a continuation whose memory fits less than one
        checkpoint grid unit waits instead of running an empty chunk."""
        adder = self.create_adder(
            self.create_running_batch(), page_size=16, rem_chunk_tokens=64
        )
        budget = object.__new__(ChainPrefillBudget)
        budget.page_size = 16
        budget.windows = ()
        budget.retirement = SimpleNamespace(
            prefill_retire_lag=0, decode_retire_lag=0, eviction_interval=1
        )
        budget.checkpoint_interval = 0
        budget._demands = {}
        # 48 owner tokens free; nothing else holds memory to give back.
        budget._fits = lambda full, windows, state_slots, request_rows=0, **kwargs: (
            full <= 48
        )
        budget._others_hold_memory = lambda req: False
        adder.memory_budget = budget
        adder.mamba_chunk_grid = 64
        adder.strict_chunk_grid = True
        adder.windows_retire_behind_checkpoints = True
        req = self.create_mock_req("continuing", priority=0, max_new_tokens=1)
        # Fitted on the page grid alone, the chunk is 32 tokens.
        self.assertEqual(
            budget.fit_chunk(
                req, extend_input_len=3072, max_new_tokens=0, chunk_limit=64
            ),
            32,
        )
        req.prefix_len = 1024
        req.full_untruncated_fill_ids = list(range(4096))
        req.extend_end = None

        self.assertIs(adder.add_chunked_req(req), req)
        self.assertIsNone(req.extend_end)
        self.assertEqual(adder.can_run_list, [])

    def test_swa_admission_admits_short_cached_resume_at_two_window_pool(self):
        # Livelock regression (real incident). At an SWA pool ~= 2 sliding
        # windows, a cached-prefix resume matches >= 1 window (locked, excluded
        # from rem_swa) and has only a short uncached tail + a little decode
        # left. The pre-fix constant-window reservation charged a second full
        # window, so the admission gate (swa_needed >= rem_swa_tokens) rejected
        # it every scheduler iteration while LPM kept it at the queue head --
        # 100% scheduler CPU, idle GPU. Capping the reservation at
        # min(extend + decode, window) admits it.
        WINDOW, PAGE, REM_SWA = 128, 8, 100
        PREFIX, EXTEND = 200, 16  # cached prefix > window; short uncached tail
        self.mock_token_allocator.swa_available_size.return_value = REM_SWA
        self.mock_token_allocator.full_available_size.return_value = 100_000
        self.mock_token_allocator.available_size.return_value = 100_000
        self.mock_tree_cache.sliding_window_size = WINDOW
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        adder = self.create_adder(self.create_running_batch(), page_size=PAGE)
        adder.is_hybrid_swa = True
        adder.memory_budget = SWAPrefillBudget(
            self.mock_token_allocator, self.mock_tree_cache
        )

        req = self.create_mock_req(
            "resume", priority=0, max_new_tokens=40, output_len=10
        )
        req.prefix_len = PREFIX
        req.full_untruncated_fill_ids = list(range(PREFIX + EXTEND))
        req.host_hit_length = 0
        req.window_host_hit_lengths = {}
        req.last_node = MagicMock()
        req.sampling_params = SimpleNamespace(max_new_tokens=40, ignore_eos=False)

        # Pre-fix: a constant sliding-window reservation rejects the resume.
        with patch.object(
            adder.memory_budget, "swa_tokens", return_value=WINDOW + PAGE
        ):
            self.assertIs(
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                ),
                AddReqResult.NO_TOKEN,
            )
        self.assertEqual(len(adder.can_run_list), 0)

        # Fix: min(extend + decode, window) reservation admits it.
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIn(req, adder.can_run_list)

    def test_load_back_delivery_mismatch_reselects_the_prefill_shape(self):
        # Two incidents: a load that delivers nothing left the SWA gate sized
        # for the tail and the allocator OOMed; a cache-mode load that also
        # surfaces FULL device tokens behind a host-only SWA window tripped a
        # strict promised==loaded check and crashed the scheduler.
        WINDOW, PAGE = 128, 8
        SPAN, HOST_HIT = 1024, 1016
        self.mock_token_allocator.swa_available_size.return_value = 400
        self.mock_token_allocator.full_available_size.return_value = 100_000
        self.mock_token_allocator.available_size.return_value = 100_000
        self.mock_tree_cache.sliding_window_size = WINDOW
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False

        def run(delivered: int, remaining_after_load: int = 100_000):
            self.mock_token_allocator.full_available_size.return_value = 100_000
            self.mock_token_allocator.swa_available_size.return_value = 400
            adder = self.create_adder(self.create_running_batch(), page_size=PAGE)
            adder.is_hybrid_swa = True
            adder.memory_budget = SWAPrefillBudget(
                self.mock_token_allocator, self.mock_tree_cache
            )
            req = self.create_mock_req("dropped-fetch", priority=0, max_new_tokens=8)
            req.prefix_len = 0
            req.full_untruncated_fill_ids = list(range(SPAN))
            req.host_hit_length = HOST_HIT
            req.window_host_hit_lengths = {"swa": WINDOW}
            req.needs_host_load_back.return_value = True
            req.last_node = MagicMock()
            req.best_match_node = MagicMock()
            req.kv.cache_protected_len = 0

            req.sampling_params = SimpleNamespace(max_new_tokens=8, ignore_eos=False)

            def load_back(params):
                self.mock_token_allocator.full_available_size.return_value = (
                    remaining_after_load
                )
                if remaining_after_load == 0:
                    self.mock_token_allocator.swa_available_size.return_value = 0
                return delivered, req.last_node

            self.mock_tree_cache.init_load_back.side_effect = load_back
            with patch.object(
                adder, "_kv_shard_reserve_scratch", side_effect=AssertionError
            ):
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
        # Over-delivery: admitted with the loaded prefix, not the promise.
        # The loaded prefix is now pinned and no longer part of the evictable
        # budget. A successful load must not run admission gates again.
        _, admitted, req = run(HOST_HIT + 4, remaining_after_load=0)
        self.assertEqual(len(admitted), 1)
        self.assertEqual(req.prefix_len, HOST_HIT + 4)
        self.assertEqual(req.kv.cache_protected_len, HOST_HIT + 4)
        self.assertEqual((req.prefix_len, req.extend_end), (HOST_HIT + 4, SPAN))
        # A partial FULL load stays fatal.
        with self.assertRaisesRegex(RuntimeError, "promised"):
            run(HOST_HIT // 2)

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
                admitted_before = [first] if has_prior_req else []
                budget_before = (
                    adder.memory_budget.remaining_window_tokens,
                    adder.rem_total_tokens,
                    adder.rem_chunk_tokens,
                )
                original_node = req.last_node = 42
                original_receipt = req.lock_receipt = DecLockRefParams(node_id=7)
                acquired = IncLockRefResult(
                    node_id=42, skipped_lock_components=(ComponentType.SWA,)
                )
                self.mock_tree_cache.inc_lock_ref.return_value = acquired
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
                self.mock_tree_cache.init_load_back.assert_called_once()
                self.mock_tree_cache.inc_lock_ref.assert_called_once_with(original_node)
                self.mock_tree_cache.dec_lock_ref.assert_called_once_with(
                    original_node, acquired.to_dec_params()
                )

    def test_swa_failed_host_restore_retries_when_capacity_recovers(self):
        adder, req = self._build_hicache_restore_admission()
        self.assertIs(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [])

        self.mock_token_allocator.swa_available_size.return_value = 10_240
        result = adder.add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )

        self.assertIs(result, AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual((req.prefix_len, req.extend_end), (0, 8192))
        self.assertGreaterEqual(adder.memory_budget.remaining_window_tokens, 0)
        self.assertEqual(self.mock_tree_cache.inc_lock_ref.call_count, 3)
        self.assertEqual(self.mock_tree_cache.dec_lock_ref.call_count, 2)

    def test_swa_host_restore_admitted(self):
        for label, options, expected_range, remaining_swa, expected_result in (
            (
                "restored",
                dict(
                    restored_tokens=6144, restored_swa_tokens=1024, available_swa=3328
                ),
                (6144, 8192),
                128,
                AddReqResult.CONTINUE,
            ),
            (
                "exact_fit_ring",
                dict(ring=True),
                (0, 8192),
                0,
                AddReqResult.NO_TOKEN,
            ),
            (
                "fitting_chunk",
                dict(chunk_tokens=2048),
                (0, 2048),
                1920,
                AddReqResult.OTHER,
            ),
            (
                "never_fits",
                dict(size_swa=4096),
                (0, 2944),
                1024,
                AddReqResult.CONTINUE,
            ),
        ):
            with self.subTest(label=label):
                adder, req = self._build_hicache_restore_admission(**options)

                result = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertIs(result, expected_result)
                self.mock_tree_cache.init_load_back.assert_called_once()
                self.assertEqual(adder.can_run_list, [req])
                expected_start, expected_end = expected_range
                self.assertEqual((req.prefix_len, req.extend_end), expected_range)
                self.assertEqual(req.host_loaded_length, expected_start)
                self.assertIs(
                    adder.new_chunked_req, req if expected_end < 8192 else None
                )
                self.assertEqual(
                    adder.memory_budget.remaining_window_tokens, remaining_swa
                )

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
        self.mock_tree_cache.mock_add_spec(schedule_policy.UnifiedRadixCache)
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

    def _unreserved_state_slots(self, adder):
        """Free state slots not yet promised to admitted requests."""
        return (
            self.mock_token_allocator.mamba_allocator.schedulable_available_size()
            - adder.memory_budget.pending_state_slots
        )

    def test_mamba_restore_admission_counts_request_and_checkpoint(self):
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
                self.assertEqual(
                    self._unreserved_state_slots(adder), 0 if admitted else slots
                )
                if admitted:
                    self.mock_tree_cache.init_load_back.assert_called_once()
                    self.assertEqual(adder.memory_budget.total_offset, 8 + 8 + 1)
                else:
                    self.assertIs(result, AddReqResult.NO_TOKEN)
                    self.mock_tree_cache.init_load_back.assert_not_called()
                    self.assertEqual(adder.memory_budget.total_offset, 0)
                    if capacity == 100_000:
                        self.mock_tree_cache.buffer_pipeline.defer_staged_admission.assert_called_once_with(
                            req, "mamba"
                        )

    def test_idle_budget_failure_defers_staged_prefix_unless_kv_awaits_transfer(self):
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
                    defer.assert_called_once_with(req, "prefill_budget")

    def test_refused_chunk_continuation_admits_no_other_request(self):
        """A waiting chunked continuation closes the pass: another request
        admitted beside it would take the room it waits for."""
        probe, allocator = self._pressured_shared_adder(running=0, held_tokens=0)
        adder, _ = self._pressured_shared_adder(
            running=1, held_tokens=largest_take(allocator) - 4
        )
        continuation = self.create_shared_req("continuation", max_new_tokens=4096)
        continuation.prefix_len = 4
        self.assertIs(adder.add_chunked_req(continuation), continuation)
        self.assertEqual(adder.can_run_list, [])

        waiting = self.create_shared_req("waiting")
        waiting.full_untruncated_fill_ids = list(range(40))
        result = adder.add_one_req(
            waiting, has_chunked_req=True, truncation_align_size=None
        )
        self.assertIs(result, AddReqResult.NO_TOKEN)
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(adder.new_chunked_req)
        self.assertIs(adder.budget_state(), AddReqResult.NO_TOKEN)

    def test_admitted_chunk_continuation_lets_others_follow(self):
        """A continuation that makes progress leaves the pass open."""
        adder = self.create_shared_adder()
        continuation = self.create_shared_req("continuation")
        continuation.prefix_len = 11
        self.assertIsNone(adder.add_chunked_req(continuation))
        self.assertEqual(adder.can_run_list, [continuation])
        waiting = self.create_shared_req("waiting")
        waiting.full_untruncated_fill_ids = list(range(4))
        adder.add_one_req(waiting, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [continuation, waiting])

    def test_memory_cut_continuation_admits_no_other_request(self):
        """A continuation cut short by memory, with chunk tokens to spare, admits
        no waiting request beside it, whole or as a second chunked request."""
        probe, allocator = self._pressured_shared_adder(running=0, held_tokens=0)
        # Rows held by no running request (a transfer, a load): with nothing
        # running, the continuation shrinks to the rows there are.
        adder, _ = self._pressured_shared_adder(
            running=0, held_tokens=largest_take(allocator) - 12
        )
        continuation = self.create_shared_req("continuation", max_new_tokens=4096)
        continuation.prefix_len = 0
        self.assertIs(adder.add_chunked_req(continuation), continuation)
        self.assertEqual(adder.can_run_list, [continuation])
        self.assertLess(continuation.extend_end, 12)
        self.assertGreater(adder.rem_chunk_tokens, 0)

        for length in (4, 40):
            waiting = self.create_shared_req("waiting")
            waiting.full_untruncated_fill_ids = list(range(length))
            result = adder.add_one_req(
                waiting, has_chunked_req=True, truncation_align_size=None
            )
            self.assertIs(result, AddReqResult.NO_TOKEN)
            self.assertIsNone(adder.new_chunked_req)
            self.assertEqual(adder.can_run_list, [continuation])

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
        self.assertIs(adder.add_chunked_req(continuation), continuation)
        self.assertEqual(adder.can_run_list, [])
        self.assertIs(adder.budget_state(), AddReqResult.NO_TOKEN)

        alone, _ = self._pressured_shared_adder(running=0, held_tokens=held)
        continuation = self.create_shared_req("continuation")
        continuation.full_untruncated_fill_ids = list(range(64))
        continuation.prefix_len = 4
        self.assertIs(alone.add_chunked_req(continuation), continuation)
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
        self.assertIs(adder.add_chunked_req(continuation), continuation)
        self.assertEqual(adder.can_run_list, [continuation])
        self.assertGreater(continuation.extend_end, 4)

        # BUG REGRESSION. Matching the session's next turn, before admission,
        # must not mark the row in use, or the continuation and turn deadlock.
        next_turn = SimpleNamespace(
            session=turn.session, kv=ReqKvInfo(), to_finish=None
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
        self.assertIs(again.add_chunked_req(continuation), continuation)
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
                    if self._next_pass(allocator).add_chunked_req(req) is None:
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
                    self._next_pass(allocator).add_chunked_req(req)
                    self.assertGreater(req.extend_end, req.prefix_len)
                self.assertLessEqual(peak, committed, chunks)

    def test_chunked_request_commits_its_rest_at_admission(self):
        """Each chunk of a chunked request commits the rest of its prompt and
        decode, so a request admitted beside it is priced after that."""
        adder = self.create_shared_adder(total_bytes=8192)
        allocator = adder.token_to_kv_pool_allocator
        req = self.create_shared_req("long", max_new_tokens=4)
        req.full_untruncated_fill_ids = list(range(40))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(req.extend_end, 16)
        budget = adder.memory_budget
        # Taken now: the chunk and its rounding page. Pending: all 40 tokens,
        # the page, and the decode.
        self.assertEqual(budget.current_offset, 16 + 4)
        self.assertEqual(budget.total_offset, 40 + 4 + 4)

        held = self._write_chunk(allocator, req, torch.empty(0, dtype=torch.int64))
        passed = self._next_pass(allocator)
        self.assertIs(passed.add_chunked_req(req), req)
        self.assertEqual(passed.memory_budget.total_offset, 24 + 4 + 4)
        self.assertEqual(passed.memory_budget.current_offset, 16 + 4)

        # The rest of the continuation is held for it: a pass beside it admits
        # a smaller request than its chunk alone would leave room for.
        def admitted(prompt, committed):
            probe = self._next_pass(allocator)
            if committed:
                self.assertIs(probe.add_chunked_req(req), req)
            else:
                probe.memory_budget.reserve(16, 0, chunk_limit=16)
            req.extend_end = None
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
        self.assertLess(largest[True], largest[False])
        self.assertIsNotNone(held)

    def test_waiting_chunk_stops_priority_preemption(self):
        """While the unfinished chunked request waits, the pass admits no one,
        so no running request is preempted for a waiting one."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        self.mock_token_allocator.full_available_size.return_value = 225
        self.mock_token_allocator.available_size.return_value = 225
        for waits in (False, True):
            with self.subTest(waits=waits):
                running = [
                    self.create_mock_req(rid, priority, max_new_tokens)
                    for rid, priority, max_new_tokens in (
                        ("run1", 0, 50),
                        ("run2", 1, 75),
                        ("run3", 2, 100),
                    )
                ]
                running_batch = self.create_running_batch(running)
                adder = self.create_adder(running_batch)
                adder.chunked_req_waits = waits
                new_req = self.create_mock_req("new", priority=1, max_new_tokens=49)
                # Without a waiting chunk the same request preempts run1.
                self.assertEqual(
                    adder.preempt_to_schedule(new_req, MagicMock()), not waits
                )
                self.assertEqual(adder.preempt_list, [] if waits else [running[0]])

    def test_mamba_chunk_continuation_does_not_charge_restored_state_again(self):
        adder, req = self._build_mamba_restore_admission(
            holds_state=False, available_slots=2
        )
        adder.rem_chunk_tokens = 4
        adder.add_one_req(req, False, None)
        self.assertIs(adder.new_chunked_req, req)
        req.prefix_len = req.extend_end
        # Continuing chunks retain the original host-hit metadata.
        self.assertEqual(req.mamba_host_hit_length, 1)
        next_adder = self.create_adder(self.create_running_batch(), rem_chunk_tokens=4)
        self.mock_token_allocator.mamba_allocator.schedulable_available_size.return_value = 0
        self.assertIsNone(next_adder.add_chunked_req(req))
        self.assertEqual(self._unreserved_state_slots(next_adder), 0)
        self.assertEqual(next_adder.memory_budget.total_offset, 4 + 8 + 1)

    def test_successful_load_back_commits_the_selected_shape_once(self):
        cases = (
            ("full", 0, 24, None, None, 8, 8),
            ("full_unaligned", 0, 24, None, None, 7, 8),
            ("retracted_unaligned", 0, 24, None, None, 7, 8),
            ("chunk", 0, 24, 4, None, 4, 0),
            ("aux_only", 24, 0, None, None, 8, 8),
            ("overdelivery_full", 0, 24, None, None, 8, 8),
            ("overdelivery_chunk", 0, 24, 4, None, 4, 0),
            ("overdelivery_chunk_end", 0, 24, 8, None, 8, 8),
            (
                "dllm",
                0,
                24,
                None,
                SimpleNamespace(
                    block_size=4,
                    max_running_requests=2,
                    requires_separate_context_encoding=False,
                ),
                4,
                0,
            ),
            (
                "overdelivery_dllm",
                0,
                24,
                None,
                SimpleNamespace(
                    block_size=4,
                    max_running_requests=2,
                    requires_separate_context_encoding=False,
                ),
                4,
                0,
            ),
        )
        for name, prefix_len, host_hit, chunk, dllm, extend, decode in cases:
            with self.subTest(mode=name):
                self.mock_tree_cache.reset_mock()
                adder = self._create_delayer_adder(
                    available_tokens=100_000,
                    delayer=None,
                    page_size=2,
                    rem_chunk_tokens=chunk,
                    dllm_config=dllm,
                )
                req = self._create_host_hit_req(
                    prefix_len=prefix_len,
                    host_hit=host_hit,
                    tail=extend if chunk is None and dllm is None else 8,
                )
                req.retracted_stain = name == "retracted_unaligned"
                if name.startswith("overdelivery"):
                    req.host_hit_length -= 4
                old_node, restored_node = req.last_node, object()
                if name == "aux_only":
                    req.window_host_hit_lengths = {"swa": 8}

                def load_back(params):
                    self.assertIs(params.req, req)
                    tile_gate.assert_called_once()
                    tile_gate.return_value = AddReqResult.OTHER
                    return host_hit, restored_node

                self.mock_tree_cache.init_load_back.side_effect = load_back
                with patch.object(
                    adder, "_check_prefill_tile_budget", return_value=None
                ) as tile_gate:
                    adder.add_one_req(req, False, None)
                    tile_gate.assert_called_once()
                self.mock_tree_cache.init_load_back.assert_called_once()
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual((req.prefix_len, req.extend_end), (24, 24 + extend))
                self.mock_tree_cache.inc_lock_ref.assert_any_call(restored_node)
                self.assertIs(
                    self.mock_tree_cache.dec_lock_ref.call_args.args[0], old_node
                )
                self.assertEqual(adder.log_hit_tokens, 24)
                self.assertEqual(adder.log_input_tokens, extend)
                self.assertEqual(
                    adder.reprocessed_log_input_tokens,
                    extend if req.retracted_stain else 0,
                )
                self.assertEqual(
                    adder.memory_budget.total_offset,
                    adder.ceil_paged_tokens(extend) + decode + 2,
                )
                self.assertEqual(
                    adder.new_chunked_req is req,
                    name in ("chunk", "overdelivery_chunk"),
                )
                self.mock_tree_cache.init_load_back.side_effect = None

    def test_delayer_not_consulted_when_kv_budget_rejects(self):
        """A rank whose first candidate fails the KV-budget gate must NOT
        report local_prefillable=True: add_one_req returns NO_TOKEN before
        negotiating, and finalize() later reports the rank as not
        prefillable. Regression guard: the negotiate used to run at the top
        of add_one_req, so under KV pressure a full rank still claimed
        prefillable=True, the delayer saw "all prefillable" and allowed, the
        full ranks then NO_TOKEN'ed out, and the DP-synced forward mixed
        prefill and decode — the exact pattern the delayer exists to
        prevent."""
        delayer = _RecordingDelayer(allow=True)
        adder = self._create_delayer_adder(available_tokens=10, delayer=delayer)

        result = adder.add_one_req(
            self._create_delayer_req(50),
            has_chunked_req=False,
            truncation_align_size=None,
        )

        self.assertEqual(result, AddReqResult.NO_TOKEN)
        self.assertEqual(delayer.calls, [])
        self.assertEqual(adder.can_run_list, [])

    def test_delayer_not_consulted_when_post_lock_recheck_rejects(self):
        """Locking the request's own prefix converts evictable tokens into
        protected ones, so a request can pass the pre-lock KV gate yet fail
        the post-lock recheck — precisely the high-utilization regime the
        delayer targets. The negotiate must sit after that recheck too, or
        the rank claims prefillable=True and then runs decode."""
        delayer = _RecordingDelayer(allow=True)
        adder = self._create_delayer_adder(available_tokens=10, delayer=delayer)
        # Pre-lock budget is covered by evictable tokens; inc_lock_ref pins
        # them (evictable -> protected), shrinking the budget below demand.
        self.mock_tree_cache.evictable_size.return_value = 1000
        self.mock_tree_cache.full_evictable_size.return_value = 1000

        def _pin_prefix(node):
            self.mock_tree_cache.evictable_size.return_value = 0
            self.mock_tree_cache.full_evictable_size.return_value = 0
            return IncLockRefResult()

        self.mock_tree_cache.inc_lock_ref.side_effect = _pin_prefix

        result = adder.add_one_req(
            self._create_delayer_req(50),
            has_chunked_req=False,
            truncation_align_size=None,
        )

        self.assertEqual(result, AddReqResult.NO_TOKEN)
        self.assertEqual(delayer.calls, [])
        self.assertEqual(adder.can_run_list, [])

    def test_delay_verdict_blocks_admissible_request(self):
        """An admissible request must still be gated by the (relocated)
        negotiate: on a delay verdict it is not admitted, and the rank
        reported prefillable=True exactly once."""
        delayer = _RecordingDelayer(allow=False)
        adder = self._create_delayer_adder(available_tokens=100_000, delayer=delayer)

        result = adder.add_one_req(
            self._create_delayer_req(50),
            has_chunked_req=False,
            truncation_align_size=None,
        )

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(delayer.calls, [True])
        self.assertEqual(adder.can_run_list, [])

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

        result = adder.add_chunked_req(req)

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

    def _adder_with_extend_lens(self, extend_lens):
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.can_run_list = []
        for i, length in enumerate(extend_lens):
            req = Req(str(i), "", array("q", range(8 + length)), SamplingParams())
            req.prefix_len = 8
            req.extend_end = req.prefix_len + length
            adder.can_run_list.append(req)
        # BLOCK_M is auto-detected from the attention backend in production; the
        # __new__ helper bypasses __init__, so set it explicitly. 64 matches the
        # block_m the tile-count assertions below are computed against.
        adder.prefill_tile_block_m = 64
        return adder

    # ---- _swa_req_never_fits: the gate on the _swa_chunk_cap escape hatch ----
    # The hatch shrinks a chunk and admits it instead of waiting; it must fire
    # ONLY for a request whose SWA budget can never fit the drained pool (true
    # head-of-line livelock). Admitting transient-pressure requests instead
    # collapses the SWA evictable cushion and causes a retraction storm.

    def create_swa_adder(
        self, *, size_swa: int, sliding_window: int, page_size: int = 16
    ) -> PrefillAdder:
        self.mock_tree_cache.sliding_window_size = sliding_window
        self.mock_token_allocator = self.create_token_allocator(size_swa=size_swa)
        self.mock_token_allocator.create_prefill_budget.side_effect = (
            lambda tree_cache, **kwargs: SWAPrefillBudget(
                self.mock_token_allocator, tree_cache, **kwargs
            )
        )
        return self.create_adder(
            self.create_running_batch(),
            page_size=page_size,
            rem_chunk_tokens=512,
        )

    def test_swa_never_fits_false_under_transient_pressure(self):
        # Small request against an ample pool: budget << pool, so it would fit
        # once running decodes drain -> must wait, not take the hatch.
        adder = self.create_swa_adder(size_swa=1024, sliding_window=128)
        self.assertFalse(
            adder.memory_budget.swa_never_fits(extend_input_len=256, max_new_tokens=64)
        )

    def test_swa_never_fits_true_when_budget_exceeds_whole_pool(self):
        # A large host-hit load-back charge pushes the budget past the entire
        # pool: it can never fit however far the pool drains -> hatch.
        adder = self.create_swa_adder(size_swa=1024, sliding_window=128)
        self.assertTrue(
            adder.memory_budget.swa_never_fits(
                extend_input_len=256,
                max_new_tokens=64,
                window_host_hit_lengths={"swa": 4096},
            )
        )

    def test_swa_never_fits_is_gated_by_pool_capacity(self):
        # Same request; only the pool size changes. Proves the check compares
        # the budget against size_swa (guards against a wrong-accessor bug).
        req = dict(
            extend_input_len=256,
            max_new_tokens=64,
            window_host_hit_lengths={"swa": 600},
        )
        self.assertTrue(
            self.create_swa_adder(
                size_swa=512, sliding_window=128
            ).memory_budget.swa_never_fits(**req)
        )
        self.assertFalse(
            self.create_swa_adder(
                size_swa=4096, sliding_window=128
            ).memory_budget.swa_never_fits(**req)
        )


if __name__ == "__main__":
    unittest.main()
