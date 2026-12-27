import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.managers.scheduler_components.prefill_admission as prefill_admission
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    max_bootstrap_input_len,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo, RetractionAction
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    BlockConstraint,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    DecLockRefResult,
    IncLockRefResult,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite, WindowRetirement
from sglang.srt.mem_cache.page_interleave import PageShardSpec
from sglang.srt.mem_cache.prefill_budget import (
    ChainPrefillBudget,
    PrefillBudget,
    SWAPrefillBudget,
)
from sglang.srt.mem_cache.prefill_match import MatchScope, PrefillScan, PrefixMatchMode
from sglang.srt.mem_cache.prefill_plan import GridPolicy, PrefillCuts
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.session.streaming_session import (
    ParkedPrefix,
    SessionSlot,
    StreamingSession,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    empty_request_lists,
    release_only_retirer,
)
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


def _add_req(adder, req, *, has_chunked_req=False, truncation_align_size=None):
    return adder.add_one_req(
        req,
        has_chunked_req=has_chunked_req,
        truncation_align_size=truncation_align_size,
    ).scan_verdict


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
        # What a release is asked of; its `retract` returns resumable.
        batch.retirer = MagicMock()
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
        req.time_stats = SchedulerReqTimeStats(wait_queue_entry_time=wait_time)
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
        req.input_embeds = None
        # Not decoded yet: it holds no window rows its decode retires.
        req.decode_batch_idx = 0
        req.eviction_request = None
        req.last_node = MagicMock()
        req.session_cut = None
        return req

    def create_adder(self, running_batch=None, **kwargs):
        if running_batch is None:
            running_batch = self.create_running_batch()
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

    def _image_request(self, rid=0):
        req = self.create_mock_req(rid, 0, 1)
        req.origin_input_ids = req.full_untruncated_fill_ids = list(range(32))
        image = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(0, 15)],
            model_specific_data={"image_grid_thw": torch.tensor([[1, 8, 8]])},
        )
        req.multimodal_inputs = MultimodalInputs(mm_items=[image])
        return req

    def _patch_budget_error(self, mm, *, request=None, batch=None):
        from sglang.srt.managers.scheduler import Scheduler

        scheduler = SimpleNamespace(_reject_bad_request=MagicMock())
        with get_context().override_server_args(
            max_mm_patch_tokens_per_request=request, max_prefill_mm_patch_tokens=batch
        ):
            rejected = Scheduler._reject_over_mm_patch_budget(
                scheduler, SimpleNamespace(multimodal_inputs=mm)
            )
        return scheduler._reject_bad_request.call_args.args[1] if rejected else None

    def test_mm_patch_budget_defers_request_until_next_batch(self):
        self.mock_token_allocator.available_size.return_value = 8192
        self.mock_tree_cache.supports_mamba.return_value = False
        requests = [self._image_request(i) for i in range(3)]
        adder = self.create_adder(max_prefill_mm_patch_tokens=128)
        for req in requests[:2]:
            _add_req(adder, req)
        self.assertEqual(_add_req(adder, requests[2]), AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, requests[:2])
        self.assertFalse(adder.preempt_to_schedule(requests[2], MagicMock()))
        adder.running_batch.filter_batch.assert_not_called()

        next_adder = self.create_adder(max_prefill_mm_patch_tokens=64)
        # A continuation past its image spans leaves the entire budget available.
        continuation = self._image_request()
        continuation.prefix_len, continuation.extend_end = 16, 32
        next_adder._admit(continuation)
        _add_req(next_adder, requests[2])
        self.assertEqual(next_adder.can_run_list, [continuation, requests[2]])

    def test_patch_budget_on_assembled_session_and_unknown_grid(self):
        mm = self._image_request().multimodal_inputs
        self.assertIsNone(self._patch_budget_error(mm, request=64))
        mm.merge(self._image_request().multimodal_inputs)
        self.assertIn("128 raw ViT", self._patch_budget_error(mm, request=100))
        self.assertIn(
            "prefill batch limit of 100", self._patch_budget_error(mm, batch=100)
        )
        unknown = MultimodalInputs(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE)]
        )
        self.assertIsNone(self._patch_budget_error(unknown))
        self.assertIn(
            "requires a patch grid", self._patch_budget_error(unknown, request=64)
        )

    def test_video_and_precomputed_embedding_patch_cost(self):
        mm = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.VIDEO,
                    offsets=[(4, 7)],
                    model_specific_data={"video_grid_thw": [[4, 8, 16]]},
                ),
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(8, 11)],
                    precomputed_embeddings=torch.empty(4, 16),
                    model_specific_data={"image_grid_thw": [[1, 64, 64]]},
                ),
            ]
        )
        self.assertEqual(mm.vit_patch_tokens(), 512)
        self.assertEqual(mm.vit_patch_tokens(0, 4), 0)
        self.assertEqual(mm.vit_patch_tokens(7, 8), 512)
        self.assertEqual(mm.vit_patch_tokens(8, 12), 0)
        self.assertIsNone(self._patch_budget_error(mm, request=512, batch=512))

    def test_disaggregated_encoder_patch_budget_rejected(self):
        from sglang.srt.arg_groups.serving_hook import handle_multimodal

        for encoder_only in (False, True):
            args = SimpleNamespace(
                encoder_only=encoder_only,
                language_only=not encoder_only,
                max_mm_patch_tokens_per_request=None,
                max_prefill_mm_patch_tokens=1024,
            )
            with (
                self.subTest(encoder_only=encoder_only),
                self.assertRaisesRegex(ValueError, "colocated vision encoder"),
            ):
                handle_multimodal(args)

    def test_max_requests_trace_does_not_change_admission(self):
        for tracing_enable in (False, True):
            with self.subTest(tracing_enable=tracing_enable):
                adder = self.create_adder(
                    self.create_running_batch(), prefill_max_requests=1
                )
                chosen = object()
                adder.can_run_list.append(chosen)
                ctx = SimpleNamespace(
                    tracing_enable=tracing_enable,
                    trace_event=MagicMock(),
                )
                req = SimpleNamespace(time_stats=SchedulerReqTimeStats(trace_ctx=ctx))
                for _ in range(2):
                    self.assertEqual(_add_req(adder, req), AddReqResult.OTHER)
                self.assertEqual(adder.can_run_list, [chosen])
                expected = int(tracing_enable)
                self.assertEqual(ctx.trace_event.call_count, expected)
                if expected:
                    args = ctx.trace_event.call_args.args
                    self.assertEqual(args[0], "try_schedule")
                    self.assertEqual(args[1], 4)
                    self.assertEqual(
                        args[3],
                        {
                            "reason": "prefill_max_requests",
                            "selected_requests": 1,
                            "max_requests": 1,
                        },
                    )

    def test_input_budget_trace_preserves_rejected_request(self):
        adder = self.create_adder(self.create_running_batch(), rem_input_tokens=10)
        adder.can_run_list.append(object())
        req = self.create_mock_req("waiting", 0, 4)
        req.full_untruncated_fill_ids = [1] * 12
        ctx = SimpleNamespace(
            tracing_enable=True,
            trace_event=MagicMock(),
        )
        req.time_stats.trace_ctx = ctx
        with patch.object(adder, "_check_prefill_budget", return_value=(True, None)):
            for _ in range(2):
                verdict = adder._select_prefill_admission(
                    req,
                    total_tokens=17,
                    host_hit_length=0,
                    window_host_hit_lengths={},
                    truncation_align_size=None,
                )
                self.assertEqual(verdict, AddReqResult.OTHER)
        self.assertEqual(adder.rem_input_tokens, 10)
        self.assertIsNone(req.extend_end)
        self.assertEqual(len(adder.can_run_list), 1)
        ctx.trace_event.assert_called_once()
        args = ctx.trace_event.call_args.args
        self.assertEqual(args[0], "try_schedule")
        self.assertEqual(args[1], 4)
        self.assertEqual(
            args[3],
            {
                "reason": "prefill_input_budget",
                "input_tokens": 12,
                "remaining_input_tokens": 10,
                "selected_requests": 1,
            },
        )

    def create_shared_adder(
        self,
        *,
        num_mixed_decode_tokens=0,
        total_bytes=2048,
        running_batch=None,
        max_num_reqs=1,
        windows=True,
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
        return self.create_adder(page_size=256, rem_chunk_tokens=chunk_tokens)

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
                adder = self.create_adder(page_size=64, rem_chunk_tokens=1024)
                self.assertIs(adder.add_chunked_req(long_req, chunk_tokens), long_req)
                result = _add_req(adder, short, has_chunked_req=True)
                self.assertEqual([r.rid for r in adder.can_run_list], admitted)
                if chunk_tokens == 512 and admitted == ["long"]:
                    self.assertEqual(result, AddReqResult.NO_TOKEN)

    def test_hold_and_expand_shares_pass_when_waiter_fits_and_reclaims_when_refused(
        self,
    ):
        self.create_shortest_prefill_adder()
        # The continuing chunk holds 5185 and the 256-token waiter needs 321.
        for available, fits, expected_chunk in (
            (5400, False, 1024),
            (5505, False, 1024),
            (5507, True, 768),
        ):
            with self.subTest(available=available):
                self.mock_token_allocator.available_size.return_value = available
                long_req = self.create_mock_req("long", priority=0, max_new_tokens=1)
                long_req.full_untruncated_fill_ids = list(range(6100))
                long_req.prefix_len = 1024
                short = self.create_mock_req("short", priority=0, max_new_tokens=1)
                short.origin_input_ids = list(range(256))
                short.full_untruncated_fill_ids = list(range(256))
                adder = self.create_adder(
                    self.create_running_batch(), page_size=64, rem_chunk_tokens=1024
                )
                self.assertIs(
                    adder.add_chunked_req(long_req, 512, expandable=True), long_req
                )
                adder.add_one_req(
                    short, has_chunked_req=True, truncation_align_size=None
                )
                self.assertFalse(adder.expand_chunked_req())
                self.assertEqual(short in adder.can_run_list, fits)
                self.assertEqual(adder.can_run_list[0], long_req)
                self.assertEqual(
                    long_req.extend_end - long_req.prefix_len, expected_chunk
                )

    def test_hold_and_expand_on_swa_pool_uses_real_window_budget(self):
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        for swa_available, fits in ((4000, True), (1500, False), (1000, False)):
            with self.subTest(swa_available=swa_available):
                allocator = self.mock_token_allocator
                allocator.swa_available_size.return_value = swa_available
                allocator.full_available_size.return_value = 1_000_000
                allocator.available_size.return_value = 1_000_000
                self.mock_tree_cache.sliding_window_size = 128
                adder = self.create_adder(
                    self.create_running_batch(), page_size=1, rem_chunk_tokens=1024
                )
                adder.memory_budget = SWAPrefillBudget(allocator, self.mock_tree_cache)
                long_req = self.create_mock_req("chunked", priority=0, max_new_tokens=1)
                long_req.prefix_len = 0
                long_req.full_untruncated_fill_ids = list(range(20000))
                short = self.create_mock_req("short", priority=0, max_new_tokens=1)
                short.origin_input_ids = list(range(100))
                short.full_untruncated_fill_ids = list(range(100))
                self.assertIs(
                    adder.add_chunked_req(long_req, 512, expandable=True), long_req
                )
                adder.add_one_req(
                    short, has_chunked_req=True, truncation_align_size=None
                )
                self.assertFalse(adder.expand_chunked_req())
                self.assertEqual(short in adder.can_run_list, fits)
                if fits:
                    self.assertEqual(long_req.extend_end, 924)
                else:
                    self.assertEqual(long_req.extend_end, min(1024, swa_available - 1))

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
                adder = self.create_adder(page_size=64, rem_chunk_tokens=1024)
                # 0 tokens skips the chunk.
                self.assertIs(adder.add_chunked_req(long_req, 0), long_req)
                self.assertFalse(adder.chunked_req_waits)
                _add_req(adder, short, has_chunked_req=True)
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
                floor_tokens, allows = planner.plan_chunked_req(
                    continuation,
                    waiting,
                    adder.chunk_budget(continuation),
                    adder.page_size,
                    processed_tokens=0,
                )
                self.assertIsNotNone(allows)
                self.assertIs(
                    adder.add_chunked_req(continuation, floor_tokens, expandable=True),
                    continuation,
                )
                for req in waiting:
                    if allows(req, adder.rem_chunk_tokens):
                        _add_req(adder, req, has_chunked_req=True)
                self.assertFalse(adder.expand_chunked_req())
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
                    _add_req(adder, req, has_chunked_req=True),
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
                rem_chunk_tokens=16, num_mixed_decode_tokens=decode_tokens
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
                        adder.cuts = PrefillCuts(
                            page_size=adder.page_size,
                            grid=64,
                            policy=GridPolicy.REQUIRED,
                        )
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
                adder = self.create_adder(page_size=64, rem_chunk_tokens=100)
                req = self.create_shared_req("chunked")
                req.full_untruncated_fill_ids = list(range(300))
                _add_req(adder, req)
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
                    adder = self.create_adder(page_size=4, rem_chunk_tokens=64)
                    if prefix:
                        adder.add_chunked_req(req, adder.chunk_budget(req), alignment)
                    else:
                        _add_req(adder, req, truncation_align_size=alignment)
                    self.assertIn(req, adder.can_run_list)
                    self.assertEqual(req.extend_len, expected)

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
            adder = self.create_adder(rem_chunk_tokens=2048)
            _add_req(adder, req)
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
                adder = self.create_adder(rem_chunk_tokens=1024)
                req = self.create_mock_req("fork", 0, 128)
                req.full_untruncated_fill_ids = list(range(512))
                req.prefix_len = prefix
                req.mamba_branching_seqlen = 256
                if prefix:
                    self.assertIs(
                        adder.add_chunked_req(req, adder.chunk_budget(req)), req
                    )
                else:
                    _add_req(adder, req)
                self.assertEqual(req.extend_end, 256)
                other = self.create_mock_req("other", 0, 1)
                other.full_untruncated_fill_ids = list(range(448))
                other.mamba_branching_seqlen = None
                result = _add_req(adder, other, has_chunked_req=True)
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
                        page_size=4, rem_chunk_tokens=rem_chunk_tokens
                    )
                    for i, (prompt_len, branch, expected) in enumerate(shapes):
                        req = self.create_mock_req(i, 0, 1)
                        req.full_untruncated_fill_ids = list(range(prompt_len))
                        req.mamba_branching_seqlen = branch
                        _add_req(adder, req, has_chunked_req=has_chunked_req)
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
                adder = self.create_adder(page_size=64, rem_chunk_tokens=rem_chunk)
                req = self.create_shared_req(f"hit-{prefix_len}-{rem_chunk}")
                req.prefix_len = prefix_len
                req.full_untruncated_fill_ids = list(range(prefix_len + 4096))
                result = _add_req(adder, req)
                if not admitted:
                    self.assertEqual(result, AddReqResult.OTHER)
                    self.assertEqual(adder.can_run_list, [])
                    continue
                replay = encoder_swa_replay.replay_len(prefix_len)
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

    def test_preemption_counts_only_the_current_private_cut(self):
        for forced, retry, stale in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (True, True, False),
            (True, True, True),
        ):
            with self.subTest(forced=forced, retry=retry, stale=stale):
                adder, running = self._preemption_adder(
                    [("first", 0, 50), ("second", 1, 75)], low_values_first=False
                )
                # A new row also needs eight tokens of scratch. A valid
                # private cut keeps the row for pricing even after rejection.
                self.mock_token_allocator.request_slot_reserve.side_effect = (
                    lambda *, has_req_pool_slot, prefill_tokens: (
                        0 if has_req_pool_slot else 8
                    )
                )
                tree = adder.tree_cache
                tree.page_size = adder.memory_budget.page_size = 4
                tree.supports_mamba.return_value = False
                tree.session_windows_cover.return_value = True
                tree.session = StreamingSession(tree)
                slot = SessionSlot(
                    kv=ReqKvInfo(
                        req_pool_idx=0, kv_committed_len=7, kv_allocated_len=7
                    ),
                    parked=ParkedPrefix(),
                )
                tree.session.slots["s"] = slot
                tree.match_prefix.side_effect = tree.session.try_match_prefix
                tree.supports_prefix_sharing.return_value = True
                req = self.create_mock_req(
                    "next", priority=2, max_new_tokens=46 if forced else 50
                )
                req.extra_key = req.cache_salt = req._user_cache_salt = None
                req.media_prefix_identity = None
                req._compute_max_prefix_len.return_value = 7
                req.session = SimpleNamespace(session_id="s", streaming=True)
                req.to_finish = None
                req.prefix_match_alignment = 1
                req.full_untruncated_fill_ids = list(range(8))
                with (
                    envs.SGLANG_RADIX_FORCE_MISS.override(forced),
                    patch(
                        "sglang.srt.session.streaming_session.is_npu", return_value=True
                    ),
                ):
                    ids = array("q", range(8))
                    if retry:
                        req.shares_history = False
                        req.init_next_round_input = lambda cache, **kw: match_kv_cache(
                            req, cache, ids, **kw
                        )
                        scan = PrefillScan(
                            cache=tree,
                            mode=PrefixMatchMode.PREFILL,
                            track_state=False,
                            budget=adder.memory_budget,
                        )
                        with scan.match(req):
                            self.assertEqual(
                                adder.memory_budget.remaining_for_preemption(req), 4
                            )
                            with self.assertRaisesRegex(
                                AssertionError, "different request"
                            ):
                                adder.memory_budget.remaining_for_preemption(running[0])
                        self.assertFalse(req.kv.holds_kv)
                    else:
                        match_kv_cache(req, tree, ids)
                self.assertEqual(req.prefix_len, 0 if forced else 4)
                if stale:
                    slot.parked = ParkedPrefix()
                # Both requests need 54 tokens. Only the last page is private
                # to the cut even when the reported match is zero.
                self.assertEqual(
                    adder.memory_budget.remaining_for_preemption(req),
                    -8 if stale else 4,
                )
                self.assertTrue(adder.preempt_to_schedule(req, MagicMock()))
                self.assertEqual(adder.preempt_list, running if stale else running[:1])
                tree.free_kv_row.assert_not_called()

    def test_preemption_refused_evicts_no_one(self):
        """Refused preemption must preserve the running batch and its budget."""
        params = [("run1", 0, 50), ("run2", 1, 75), ("run3", 2, 100)]
        for case, low_values_first, new_priority, new_tokens in (
            ("no lower priority", True, 2, 49),
            ("not enough room", True, 1, 110),
            ("chunk waits", False, 1, 49),
            ("unreplayable victim", False, 1, 49),
        ):
            with self.subTest(case):
                adder, running = self._preemption_adder(
                    params, low_values_first=low_values_first
                )
                if case == "unreplayable victim":
                    running[0].reprefill_action.return_value = RetractionAction.ABORT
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

    def test_preemption_aborts_once_without_requeue_when_grammar_rollback_fails(self):
        self.scheduling_order(schedule_low_priority_values_first=False)
        victim = Req(
            "victim",
            "",
            array("q", [1]),
            SamplingParams(max_new_tokens=9),
            priority=0,
            input_embeds=[[0.0]],
        )
        victim.grammar = BaseGrammarObject()
        victim.init_next_round_input()
        victim.output_ids.append(42)
        self.assertIs(victim.reprefill_action(), RetractionAction.RESTART_GENERATION)

        batch = ScheduleBatch(reqs=[victim])
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        adder = self.create_adder(
            running_batch=batch,
            token_to_kv_pool_allocator=self.create_token_allocator(
                full_available_size=8, available_size=8
            ),
        )
        retirer = release_only_retirer(tree_cache=self.mock_tree_cache)
        retirer.send_abort_output = MagicMock()
        incoming = self.create_mock_req("new", priority=1, max_new_tokens=4)
        with patch.object(
            victim.grammar, "rollback", wraps=victim.grammar.rollback
        ) as rollback:
            self.assertTrue(adder.preempt_to_schedule(incoming, retirer))

        rollback.assert_called_once_with(1)
        self.assertIsInstance(victim.to_finish, FINISH_ABORT)
        # The scheduler sends the abort once the pass is over (`requeue_preempted`).
        retirer.send_abort_output.assert_not_called()
        self.assertEqual(batch.reqs, [])
        self.assertEqual(adder.preempt_list, [])
        self.assertEqual(adder.preempt_aborted, [victim])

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

    def _shared_preemption_adder(self, victims, *, total_bytes=2048, windows=True):
        """A unified-pool adder whose running ``victims`` reserve their decode
        headroom in the shared arena. Their release is a mock: these tests
        are about which requests preemption releases, not what that frees."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch(victims)
        adder = self.create_shared_adder(
            running_batch=running_batch, total_bytes=total_bytes, windows=windows
        )
        return adder, running_batch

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

        self.assertFalse(adder.preempt_to_schedule(new_req, running_batch.retirer))
        running_batch.retirer.retract.assert_not_called()

    @staticmethod
    def _decodes_counted(count):
        """A stub of the projection check that admits only when exactly
        ``count`` requests decode in it; the all-at-once bound has none."""
        return lambda projection, **kwargs: (
            sum(r.tokens_left > 0 for r in projection.requests) == count
        )

    def _ignore_eos_adder(self, running, **pool):
        """An adder over a shared pool, radix cache off, whose ``running``
        requests and a new priority-5 request (``self._new``) all ignore EOS."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        for r in running:
            r.origin_input_ids = list(range(4))
            r.sampling_params.ignore_eos = True
        self.mock_tree_cache.disable = True
        adder, running_batch = self._shared_preemption_adder(
            running, windows=False, **pool
        )
        new_req = self.create_shared_req("new")
        new_req.priority = 5
        new_req.sampling_params.ignore_eos = True
        new_req.origin_input_ids = list(range(12))
        return adder, running_batch, new_req

    def test_preemption_checks_the_ignore_eos_decodes_that_stay(self):
        """With the radix cache off, an ignore-EOS request also needs the
        decodes that stay to finish. The decode check is a stub that counts
        the decodes it is shown: preemption shows it those that stay, without
        the victims, and `add_one_req` then admits on the same answer."""
        for survivor_stays in (False, True):
            with self.subTest(survivor_stays=survivor_stays):
                running = [self.create_mock_req("low", priority=0, max_new_tokens=16)]
                if survivor_stays:
                    running.append(
                        self.create_mock_req("high", priority=9, max_new_tokens=16)
                    )
                adder, running_batch, new_req = self._ignore_eos_adder(running)
                self.assertNotIsInstance(adder.memory_budget, SWAPrefillBudget)
                running_batch.filter_batch.side_effect = lambda keep_indices: setattr(
                    running_batch, "reqs", [running_batch.reqs[i] for i in keep_indices]
                )
                # Only the new request's own decode can finish.
                adder.memory_budget._decode_peak_fits = self._decodes_counted(1)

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
        running = [
            self.create_mock_req(rid, priority=priority, max_new_tokens=16)
            for rid, priority in (("low", 0), ("mid", 1))
        ]
        # Memory is ample: only the decode check decides.
        adder, _, new_req = self._ignore_eos_adder(running, total_bytes=16384)
        # Only with one decode staying beside the new request does it fit.
        adder.memory_budget._decode_peak_fits = self._decodes_counted(2)

        self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
        self.assertEqual(adder.preempt_list, [running[0]])

    def test_ignore_eos_search_ruled_out_when_releasing_all_does_not_fit(self):
        """A request that no release makes room for costs one check, however
        many ignore-EOS victims run: the capacity checks without the decode
        projection already fail with every victim released, so no smaller set
        is tried."""
        running = [
            self.create_mock_req(f"low{i}", priority=0, max_new_tokens=16)
            for i in range(32)
        ]
        adder, running_batch, new_req = self._ignore_eos_adder(
            running, total_bytes=16384
        )
        adder.rem_chunk_tokens = None
        new_req.full_untruncated_fill_ids = list(range(100_000))
        plan_admission = adder._plan_admission
        adder._plan_admission = MagicMock(side_effect=plan_admission)

        self.assertFalse(adder.preempt_to_schedule(new_req, running_batch.retirer))

        self.assertEqual(adder._plan_admission.call_count, 1)
        running_batch.retirer.retract.assert_not_called()

    def test_preemption_stops_at_the_prefill_request_limit(self):
        """A batch at its request limit evicts no one for the next candidate."""
        self.scheduling_order(schedule_low_priority_values_first=False)
        low = self.create_mock_req("low", priority=0, max_new_tokens=16)
        adder, running_batch = self._shared_preemption_adder([low])
        adder.prefill_max_requests = 1
        adder.can_run_list = [self.create_shared_req("admitted")]
        new_req = self.create_shared_req("new")
        new_req.priority = 5

        self.assertFalse(adder.preempt_before_matching(new_req, running_batch.retirer))
        self.assertFalse(adder.preempt_to_schedule(new_req, running_batch.retirer))
        running_batch.retirer.retract.assert_not_called()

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
                        prefill_admission._Refused(AddReqResult.NO_TOKEN)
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

    def _assert_swap(self, adder, running_batch, req, *, released, align=None):
        """With the batch full, ``req``'s preemption releases only if
        ``released``."""
        admits = adder.preempt_after_matching(
            req,
            running_batch.retirer,
            min_victims=1,
            has_chunked_req=False,
            truncation_align_size=align,
        )
        self.assertEqual(admits, released)
        self.assertEqual(running_batch.retirer.retract.called, released)

    def test_preemption_releases_nothing_the_queue_cannot_take_back(self):
        """A victim with no room in the waiting queue would end in a 503, so
        the queue is asked first. A request whose re-prefill would abort is never
        a victim."""
        for resumable, room in ((True, False), (True, True), (False, True)):
            with self.subTest(resumable=resumable, room=room):
                low = self.create_mock_req(
                    "low", priority=0, max_new_tokens=16, output_len=1
                )
                low.reprefill_action = lambda: (
                    RetractionAction.KEEP_OUTPUT
                    if resumable
                    else RetractionAction.ABORT
                )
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
        """The delayer is asked before the release, without the victim."""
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

    def test_preemption_releases_nothing_for_a_chunk_of_no_tokens(self):
        """A chunk limit below the cut alignment runs no chunk, so no one is
        released for it."""
        for align in (64, 1):
            with self.subTest(align=align):
                low = self.create_mock_req("low", priority=0, max_new_tokens=16)
                low.origin_input_ids = list(range(4))
                adder, running_batch = self._shared_preemption_adder(
                    [low], windows=False, total_bytes=8192
                )
                new_req = self.create_shared_req("new")
                new_req.priority = 5
                new_req.full_untruncated_fill_ids = list(range(32))
                new_req.origin_input_ids = list(range(32))

                self._assert_swap(
                    adder, running_batch, new_req, released=align == 1, align=align
                )

    def test_preemption_aborts_a_victim_that_cannot_resume(self):
        """A victim whose release finds no KV backup or rebuild is aborted, not
        requeued: requeueing it would resume a request whose KV is gone."""
        victim = self.create_mock_req("victim", priority=0, max_new_tokens=50)
        victim.to_finish = None
        self.scheduling_order(schedule_low_priority_values_first=False)
        running_batch = self.create_running_batch([victim])
        running_batch.retirer.retract.return_value = False
        adder = self.create_adder(running_batch)
        self.mock_token_allocator.full_available_size.return_value = 50
        self.mock_token_allocator.available_size.return_value = 50
        new_req = self.create_mock_req("new", priority=1, max_new_tokens=49)

        self.assertTrue(adder.preempt_to_schedule(new_req, running_batch.retirer))
        self.assertEqual(adder.preempt_list, [])
        self.assertEqual(adder.preempt_aborted, [victim])
        (reason,), _ = victim.request_finish.call_args
        self.assertIsInstance(reason, FINISH_ABORT)

    def test_running_window_growth_is_credited_and_released(self):
        """A release credits, and gives back, a victim's reserved window growth."""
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

    def test_a_requeued_victim_starts_its_storage_retries_over(self):
        """A preempted request requeues like a retracted one, retries reset."""
        victim = Req("victim", "", array("q", range(4)), SamplingParams())
        victim.storage_prefetch_retry_attempts = 3
        victim.storage_prefetch_last_match_len = 128
        victim.staged_prefetch_plan = object()
        s = Scheduler.__new__(Scheduler)
        empty_request_lists(s)
        s._flush_linker_ingress_batch = MagicMock()
        s._uses_pp_linker_boundary = lambda: False
        s.invariant_checker = MagicMock()
        s._set_or_validate_priority = lambda queued: True
        s._abort_on_queued_limit = lambda queued: False
        s._prefetch_kvcache = MagicMock()
        s.processed_tokens_counter = 0
        s.metrics_reporter = SimpleNamespace(enable_metrics=False)

        s.requeue_preempted(SimpleNamespace(preempt_list=[victim], preempt_aborted=[]))

        self.assertEqual(victim.storage_prefetch_retry_attempts, 0)
        self.assertIsNone(victim.storage_prefetch_last_match_len)
        self.assertIsNone(victim.staged_prefetch_plan)
        self.assertEqual(list(s.waiting_queue), [victim])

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
                s.max_running_requests = 8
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
                adder._plans_with_or_without_load = lambda req, **_: (
                    (len(adder._leaving), None)
                    if len(adder._leaving) >= enough
                    else None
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
                if expected <= len(victims):
                    # The plan kept is the one for the count returned.
                    self.assertEqual(adder._approved_plan, expected)

    def test_victim_search_tries_counts_in_order_under_the_tile_budget(self):
        """Under the HIP tile budget, releasing more can pick a chunk over the
        cap, so the one count that fits is found when larger ones do not."""
        victims = [
            self.create_mock_req(f"v{i}", priority=0, max_new_tokens=4)
            for i in range(3)
        ]
        adder, _ = self._shared_preemption_adder(victims)
        adder.can_run_list = [MagicMock()]
        adder._plans_with_or_without_load = lambda req, **_: (
            ("plan", None) if len(adder._leaving) == 1 else None
        )
        with (
            patch.object(prefill_admission, "_IS_HIP", True),
            patch.object(prefill_admission, "PREFILL_TILE_BUDGET", 1),
        ):
            found = adder._victims_by_demand(
                self.create_shared_req("new"),
                victims,
                has_chunked_req=False,
                truncation_align_size=None,
            )
        self.assertEqual(found, victims[:1])

    def test_preemption_commits_the_chunk_approved_before_the_release(self):
        """Extra room the release leaves must not make add_one_req choose a
        larger chunk that the compute gate then refuses."""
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
            side_effect=lambda tokens: AddReqResult.OTHER if tokens > 384 else None,
        ):
            self.assertTrue(adder.preempt_to_schedule(new_req, MagicMock()))
            adder.add_one_req(new_req, False, None)

        self.assertEqual(adder.can_run_list, [new_req])
        self.assertEqual(new_req.extend_end, 384)
        self.assertIs(adder.new_chunked_req, new_req)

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
        """A host hit that may not load back leaves the request recomputing it."""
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
                    isinstance(plans[1], prefill_admission._Refused), has_chunked_req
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
                    outcome = adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                    self.assertTrue(outcome.admitted)
                    self.assertEqual(len(adder.can_run_list), i + 1)
                    self.assertEqual(outcome.scan_verdict, verdict)
                    self.assertGreaterEqual(adder.rem_chunk_tokens, 0)

    def test_a_later_admitted_request_is_in_the_next_projection(self):
        """An ignore-EOS request's decode projection counts every request
        admitted before it in the pass, one of an estimated length whole."""
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_token_allocator.available_size.return_value = 1000
        adder = self.create_adder(new_token_ratio=0.3)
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
                _add_req(adder, req),
                AddReqResult.CONTINUE,
            )
        self.assertEqual(
            _add_req(adder, third),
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
            _add_req(adder, candidate)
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
            _add_req(adder, first),
            AddReqResult.CONTINUE,
        )
        remaining = (adder.rem_total_tokens, adder.rem_chunk_tokens)

        # Both requests fit KV capacity, but prefix scratch fits only one.
        self.assertEqual(
            _add_req(adder, second),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [first])
        self.assertIsNone(second.extend_end)
        self.assertEqual((adder.rem_total_tokens, adder.rem_chunk_tokens), remaining)

        third = self.create_sharded_req("no-prefix", prefix_len=0)
        self.assertEqual(
            _add_req(adder, third),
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

                    result = _add_req(adder, req)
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
            _add_req(adder, first),
            AddReqResult.CONTINUE,
        )
        req = self.create_sharded_req("host-hit", prefix_len=0, extend_len=16)
        req.host_hit_length = 12
        req.needs_host_load_back = MagicMock(return_value=True)
        req.best_match_node = req.last_node

        self.assertEqual(
            _add_req(adder, req),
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
        return self.create_adder(page_size=page_size, **kwargs)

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

        _add_req(adder, req)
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
            verdict = _add_req(adder, req)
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
        adder = self.create_adder(page_size=128, rem_chunk_tokens=chunk_tokens)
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
                    _add_req(adder, first)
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

                result = _add_req(adder, req)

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
            _add_req(adder, req),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [])

        self.mock_token_allocator.swa_available_size.return_value = 10_240
        _add_req(adder, req)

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

                outcome = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertTrue(outcome.admitted)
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
                self.assertIs(outcome.scan_verdict, expected)

    def test_swa_partial_host_restore_fails_loudly_before_request_commit(self):
        adder, req = self._build_hicache_restore_admission(
            restored_tokens=3072, restored_swa_tokens=1024
        )

        with self.assertRaisesRegex(RuntimeError, "HiCache load-back"):
            _add_req(adder, req)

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
        adder = self.create_adder()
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
        return self.create_adder(page_size=64, rem_chunk_tokens=16384)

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
                _add_req(adder, req)
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual(budget.window_offsets["swa"], price)

                adder = self._build_window_bound_admission(
                    interval=interval, window_rows=2 * price
                )
                reqs = [self._req_after_cached_prefix(rid) for rid in ("a", "b")]
                for req in reqs:
                    _add_req(adder, req)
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
                _add_req(adder, req)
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
                result = _add_req(adder, req)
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
                adder = self.create_adder(kv_awaiting_transfer=kv_awaiting_transfer)
                req = self._create_delayer_req(1000)

                result = _add_req(adder, req)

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
                    result = _add_req(adder, waiting, has_chunked_req=True)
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
                _add_req(adder, waiting)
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
                outcome = adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertFalse(outcome.admitted)
                self.assertIs(outcome.scan_verdict, expected)
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(adder.new_chunked_req)

    def test_permanent_shortfall_still_shrinks_a_new_chunk(self):
        """A request that could not fit even an empty pool is cut to a chunk,
        so it can make progress at all."""
        adder, allocator = self._pressured_shared_adder(running=1, held_tokens=0)
        req = self.create_shared_req("long", max_new_tokens=4096)
        req.full_untruncated_fill_ids = list(range(largest_take(allocator) * 2))
        _add_req(adder, req)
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
        _add_req(adder, req)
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
                supports_mamba=lambda: False,
                session_windows_cover=lambda *args: True,
                fences_loads_behind_forward=True,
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
            eviction_request=None,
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
            session=turn.session,
            kv=ReqKvInfo(),
            to_finish=None,
            shares_history=False,
            eviction_request=None,
            prefix_match_alignment=1,
        )
        hit = session.try_match_prefix(
            MatchPrefixParams(req=next_turn, key=list(range(4)), is_probe=True)
        )
        self.assertIsNotNone(hit)
        self.assertFalse(next_turn.kv.holds_kv)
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
        session.try_match_prefix(MatchPrefixParams(req=next_turn, key=range(4)))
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
            result = _add_req(waiting, req)
            if waiting.can_run_list:
                continue
            parked = adder_after(held, park=True)
            req = new_req()
            _add_req(parked, req)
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
            page_size=4, rem_chunk_tokens=16, token_to_kv_pool_allocator=allocator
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
                _add_req(adder, req)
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

    def test_shape_check_preserves_physical_pages_when_allocator_widens(self):
        """Charging whole DCP groups at the physical page gate can reject a fitting write."""
        adder = self.create_shared_adder(total_bytes=8192)
        adder.page_size = adder.logical_page_size = adder.per_req_token_overhead = 2
        req = self.create_shared_req("dcp", max_new_tokens=1)
        req.full_untruncated_fill_ids = [1]
        budget = adder.memory_budget
        self.assertEqual(budget.page_size, 4)
        with patch.object(budget, "reserve", wraps=budget.reserve) as reserve:
            _add_req(adder, req)
        cost = reserve.call_args.args[0]
        self.assertEqual(cost.required.full_tokens, 2 + 2 + 1)
        self.assertEqual(cost.committed.full_tokens, 4 + 4 + 1)

    def test_rejected_match_cannot_spend_or_release_private_pages(self):
        for split in (False, True):
            with self.subTest(split=split):
                tree = self.create_tree_cache()
                tree.page_size = 1
                tree.supports_mamba.return_value = False
                tree.supports_prefix_sharing.return_value = False
                tree.sliding_window_size = 8
                tree.session = StreamingSession(tree)
                slot = SessionSlot(
                    kv=ReqKvInfo(
                        req_pool_idx=0, kv_allocated_len=12, kv_committed_len=12
                    ),
                    parked=ParkedPrefix(),
                )
                tree.session.slots["s"] = slot
                req = self.create_mock_req("s", 0, 1)
                req.session = SimpleNamespace(session_id="s", streaming=True)
                req.to_finish = None
                req.shares_history = False
                req.prefix_match_alignment = 1
                req.full_untruncated_fill_ids = list(range(9))

                def prepare(cache, *, match_mode, match_scope):
                    hit = cache.session.try_match_prefix(
                        MatchPrefixParams(
                            req=req, key=range(4), match_scope=match_scope
                        )
                    )
                    req.prefix_len, req.last_node = (
                        hit.device_prefix_len,
                        hit.last_device_node,
                    )

                req.init_next_round_input = prepare
                delayer = _RecordingDelayer(allow=False)
                build = self._swa_budget_adder if split else self.create_adder
                adder = build(
                    tree_cache=tree, page_size=1, prefill_delayer_single_pass=delayer
                )
                scan = PrefillScan(
                    cache=tree,
                    mode=PrefixMatchMode.PREFILL,
                    track_state=False,
                    budget=adder.memory_budget,
                )
                # The only capacity is in the row being replaced.
                for allow in (False, True):
                    delayer.allow = allow
                    with scan.match(req) as match:
                        # Preemption reads this before add_one_req. The hit
                        # must lose its credit as soon as its tail is returned.
                        self.assertEqual(adder.rem_total_tokens, 8)
                        result = adder.add_one_req(req, False, None, match=match)
                        if allow:
                            after_keep = adder.rem_total_tokens
                    if allow:
                        self.assertEqual(adder.rem_total_tokens, after_keep)
                    self.assertEqual(result.admitted, allow)
                    if not allow:
                        tree.free_kv_row.assert_not_called()
                        self.assertEqual(adder.rem_total_tokens, 0)
                        self.assertFalse(req.kv.holds_kv)
                self.assertEqual(delayer.calls, [True, True])
                tree.free_kv_row.assert_called_once()
                self.assertEqual(tree.free_kv_row.call_args.args[1], [(4, 12)])
                self.assertIs(req.kv, slot.kv)

    def test_selected_chunk_reserves_the_checked_cost(self):
        """Repricing after truncation can omit the rest of the prompt from the reservation."""
        adder = self.create_shared_adder(total_bytes=8192)
        req = self.create_shared_req("chunk")
        req.full_untruncated_fill_ids = list(range(35))
        budget = adder.memory_budget
        with (
            patch.object(
                budget, "can_allocate_prefill", wraps=budget.can_allocate_prefill
            ) as check,
            patch.object(budget, "reserve", wraps=budget.reserve) as reserve,
        ):
            match = MatchScope(previous_kv=req.kv, had_state_slot=False)
            outcome = adder.add_one_req(req, False, None, match=match)
        self.assertTrue(outcome.admitted)
        self.assertTrue(match.retained)
        self.assertIs(adder.new_chunked_req, req)
        cost = check.call_args.args[0]
        reserve.assert_called_once()
        self.assertIs(reserve.call_args.args[0], cost)
        self.assertEqual(budget.current_offset, cost.step.full_tokens)
        self.assertEqual(budget.total_offset, cost.committed.full_tokens)
        self.assertGreater(budget.total_offset, budget.current_offset)
        self.assertEqual(budget.window_offsets, cost.committed.window_tokens)

        waiting = self.create_shared_req("waiting")
        refused = MatchScope(previous_kv=waiting.kv, had_state_slot=False)
        outcome = adder.add_one_req(waiting, True, None, match=refused)
        self.assertFalse(outcome.admitted)
        self.assertFalse(refused.retained)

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
                _add_req(adder, req)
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
        _add_req(adder, req)
        self.assertIs(adder.new_chunked_req, req)
        self._write_chunk(allocator, req, torch.empty(0, dtype=torch.int64))

        # A pass beside the continuation admits a smaller request than its
        # chunk alone would leave room for.
        def admitted(prompt, committed):
            probe = self._next_pass(allocator)
            if committed:
                self.assertIs(probe.add_chunked_req(req, probe.chunk_budget(req)), req)
            else:
                probe.memory_budget.reserve(
                    probe.memory_budget.price(PrefillWrite(16, 0, chunk_limit=16))
                )
            req.extend_end = None
            # Leave chunk budget over, so only memory limits what fits.
            probe.rem_chunk_tokens = 4096
            other = self.create_shared_req("other", max_new_tokens=4)
            other.full_untruncated_fill_ids = list(range(prompt))
            _add_req(probe, other, has_chunked_req=True)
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
        _add_req(adder, req)
        self.assertIs(adder.new_chunked_req, req)
        req.prefix_len = req.extend_end
        next_adder = self.create_adder(rem_chunk_tokens=4)
        self.mock_token_allocator.mamba_allocator.schedulable_available_size.return_value = 0
        self.assertIsNone(next_adder.add_chunked_req(req, next_adder.chunk_budget(req)))
        self.assertEqual(self._unreserved_state_slots(next_adder), 0)

    def test_successful_load_back_commits_the_selected_shape_once(self):
        """After a load-back the request is admitted once, from the end of what
        was loaded to the end of the selected shape, continuing from the
        restored node, and is the chunked request exactly when chunked."""
        block = BlockConstraint(width=4, input_tokens=28, output_tokens=4)
        cases = (
            ("full", 0, 24, None, None, 8),
            ("full_unaligned", 0, 24, None, None, 7),
            ("chunk", 0, 24, 4, None, 4),
            ("aux_only", 24, 0, None, None, 8),
            ("overdelivery_full", 0, 24, None, None, 8),
            ("overdelivery_chunk", 0, 24, 4, None, 4),
            ("overdelivery_chunk_end", 0, 24, 8, None, 8),
            ("dllm", 0, 24, None, block, 4),
            ("overdelivery_dllm", 0, 24, None, block, 4),
        )
        for name, prefix_len, host_hit, chunk, constraint, extend in cases:
            with self.subTest(mode=name):
                self.mock_tree_cache.reset_mock()
                adder = self._create_delayer_adder(
                    available_tokens=100_000,
                    delayer=None,
                    page_size=2,
                    rem_chunk_tokens=chunk,
                    block_tokens=8 if constraint is not None else None,
                )
                req = self._create_host_hit_req(
                    prefix_len=prefix_len,
                    host_hit=host_hit,
                    tail=extend if chunk is None and constraint is None else 8,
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

                adder.add_one_req(
                    req,
                    has_chunked_req=False,
                    truncation_align_size=None,
                    block=constraint,
                )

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

                result = _add_req(adder, self._create_delayer_req(50))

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

                result = _add_req(adder, req)

                self.assertEqual(result, AddReqResult.OTHER)
                self.assertEqual(delayer.calls, [True])
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(req.extend_end)
                self.assertEqual(
                    (adder.rem_total_tokens, adder.rem_chunk_tokens), before
                )

                delayer.allow = True
                _add_req(adder, req)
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
        return self.create_adder(prefill_delayer_single_pass=delayer, **kwargs)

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
