"""Tests for Scheduler's batch_is_full admission latch (#41841, #46643)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _AdmissionAttempted(Exception):
    pass


class TestBatchIsFullLatch(CustomTestCase):
    def _scheduler(
        self,
        *,
        full_available: int = 100,
        full_evictable: int = 0,
        mamba_available: int = 4,
        mamba_evictable: int = 0,
        allocatable_reqs: int = 8,
    ) -> tuple[Scheduler, SimpleNamespace]:
        pool_stats = SimpleNamespace(
            full_available_size=full_available,
            full_evictable_size=full_evictable,
            mamba_available_size=mamba_available,
            mamba_evictable_size=mamba_evictable,
        )
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.waiting_queue._join(
            [
                SimpleNamespace(
                    rid="req-0",
                    owner_list=None,
                    beam_group=None,
                    token_indices_to_pool=None,
                    kv=SimpleNamespace(holds_mamba=False),
                    session=None,
                    init_next_round_input=Mock(),
                )
            ]
        )
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.prefill_launched_reqs = IndexedReqList(ListKind.PREFILL_LAUNCHED)
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = Mock(return_value=allocatable_reqs)
        s.processed_tokens_counter = 0
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_overlap = False
        s.last_batch = None
        s.pool_stats_observer = SimpleNamespace(get_pool_stats=lambda: pool_stats)
        s._ack_waiting_health_checks = Mock()
        # Reaching the policy means the admission gates were passed.
        s.policy = SimpleNamespace(
            calc_priority=Mock(side_effect=_AdmissionAttempted),
            poll_storage_prefetches=lambda waiting_queue: None,
            prefill_token_budget=lambda **kwargs: None,
            _bounded_active=False,
        )
        return s, pool_stats

    def test_latched_empty_batch_still_admits(self):
        # Whichever pass set the flag on an empty batch (no KV room, or no free
        # request slot), no later step shrinks the batch to clear it.
        s, _ = self._scheduler()
        running_batch = ScheduleBatch(reqs=[], batch_is_full=True)

        with self.assertRaises(_AdmissionAttempted):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertFalse(running_batch.batch_is_full)

    def test_no_token_rejection_latches_and_skips_until_state_changes(self):
        s, pool_stats = self._scheduler(full_available=100, full_evictable=20)
        s.chunked_prefill_size = 512
        s.dynamic_chunk_sizer = None
        s.max_prefill_tokens = 1024
        s.is_mixed_chunk = False
        s.page_size = 16
        s.truncation_align_size = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.tree_cache = SimpleNamespace(buffer_pipeline=None)
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
        s.new_token_ratio_tracker = SimpleNamespace(current=0.5)
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 16
        s.max_running_requests = 16
        s.dllm_config = None
        s.request_retirer = None
        s.enable_lora = False
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s._maybe_log_schedule_decision = Mock()

        fake_adder = SimpleNamespace(
            can_run_list=[],
            preempt_list=[],
            budget_state=lambda: AddReqResult.CONTINUE,
            should_defer=lambda req: False,
            add_one_req=Mock(return_value=AddReqResult.NO_TOKEN),
            batch_is_full_after_rejection=Mock(return_value=True),
        )
        s.get_prefill_adder_class = lambda: Mock(return_value=fake_adder)
        s.policy.calc_priority = Mock(return_value=list(s.waiting_queue))

        running_batch = ScheduleBatch(
            reqs=[SimpleNamespace(rid="running-0")], batch_is_full=False
        )

        # First pass: NO_TOKEN rejects the waiting request and latches batch_is_full.
        with (
            patch("sglang.srt.managers.scheduler.shares_memory", return_value=False),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(prefill_max_requests=None),
            ),
        ):
            new_batch, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(new_batch)
        self.assertTrue(running_batch.batch_is_full)
        self.assertIsNotNone(running_batch.batch_is_full_latch_state)
        self.assertEqual(s.policy.calc_priority.call_count, 1)
        self.assertEqual(fake_adder.add_one_req.call_count, 1)

        # Decode steps consume KV (availability stays flat or drops): latch holds,
        # so calc_priority and the adder are not re-entered.
        for remaining in (100, 96, 92):
            pool_stats.full_available_size = remaining
            new_batch, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
            self.assertIsNone(new_batch)
            self.assertTrue(running_batch.batch_is_full)
        self.assertEqual(s.policy.calc_priority.call_count, 1)
        self.assertEqual(fake_adder.add_one_req.call_count, 1)

        # Once KV availability increases past the latched watermark, latch clears.
        pool_stats.full_available_size = 101
        s.policy.calc_priority = Mock(side_effect=_AdmissionAttempted)
        with self.assertRaises(_AdmissionAttempted):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertFalse(running_batch.batch_is_full)
        self.assertIsNone(running_batch.batch_is_full_latch_state)

    def test_latched_running_batch_clears_when_mamba_or_running_set_changes(self):
        s, pool_stats = self._scheduler(full_available=100, mamba_available=2)
        running_batch = ScheduleBatch(reqs=[SimpleNamespace(rid="running-0")])
        s._latch_batch_full(running_batch)

        # Same state stays latched.
        new_batch, _ = s._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=None, running_batch=running_batch
        )
        self.assertIsNone(new_batch)
        self.assertTrue(running_batch.batch_is_full)
        s.policy.calc_priority.assert_not_called()

        # Mamba/state availability increasing clears the latch.
        pool_stats.mamba_available_size = 3
        with self.assertRaises(_AdmissionAttempted):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertFalse(running_batch.batch_is_full)

        # Re-latch and change running set: also clears the latch.
        s._latch_batch_full(running_batch)
        running_batch.reqs = [SimpleNamespace(rid="running-1")]
        with self.assertRaises(_AdmissionAttempted):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertFalse(running_batch.batch_is_full)

    def test_lone_parked_chunked_continuation_is_aborted(self):
        s, _ = self._scheduler(full_available=16)
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        chunked_req = SimpleNamespace(
            rid="chunked-0",
            owner_list=None,
            init_next_round_input=Mock(),
        )
        s.chunked_reqs._join([chunked_req])
        s.chunked_prefill_size = 512
        s.dynamic_chunk_sizer = None
        s.max_prefill_tokens = 1024
        s.is_mixed_chunk = False
        s.page_size = 16
        s.truncation_align_size = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.tree_cache = SimpleNamespace(buffer_pipeline=None)
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
        s.new_token_ratio_tracker = SimpleNamespace(current=0.5)
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 16
        s.max_running_requests = 16
        s.dllm_config = None
        s.request_retirer = None
        s.enable_lora = False
        s._maybe_log_schedule_decision = Mock()
        s._abort_unavailable = Mock()
        s.policy.calc_priority = Mock(return_value=[])
        s.policy.shortest_prefill_chunk_limit = Mock(return_value=None)

        fake_adder = SimpleNamespace(
            can_run_list=[],
            preempt_list=[],
            rem_chunk_tokens=512,
            chunked_req_limit=None,
            add_chunked_req=Mock(return_value=chunked_req),
        )
        s.get_prefill_adder_class = lambda: Mock(return_value=fake_adder)

        with (
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(prefill_max_requests=None),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
        ):
            # With a running request, the parked continuation waits instead of aborting.
            running_batch = ScheduleBatch(reqs=[SimpleNamespace(rid="running-0")])
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
            self.assertIsNone(new_batch)
            s._abort_unavailable.assert_not_called()

            # With nothing running, the lone parked continuation is aborted.
            empty_batch = ScheduleBatch(reqs=[])
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=empty_batch
            )
            self.assertIsNone(new_batch)
            s._abort_unavailable.assert_called_once()
            self.assertIs(s._abort_unavailable.call_args.args[0], chunked_req)


if __name__ == "__main__":
    unittest.main()
