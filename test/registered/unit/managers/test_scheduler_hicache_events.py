"""HiCache progress must not depend on whether a prefill batch is admitted."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestSchedulerHiCacheEvents(unittest.TestCase):
    def setUp(self):
        self.calls = Mock()
        self.scheduler = s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.enable_hierarchical_cache = True
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.enable_hicache_storage = True
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, check_hicache_events=self.calls.drain
        )
        s._process_storage_prefetch_retries = self.calls.retry
        s.process_pending_chunked_abort = Mock()
        s.process_prefill_chunk = Mock()
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.invariant_checker = Mock()
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.return_value = None
        self.running_batch = SimpleNamespace(
            batch_is_full=False,
            is_prefill_only=False,
            is_empty=lambda: True,
            batch_size=lambda: 0,
            filter_batch=lambda: None,
        )

    def test_unified_drains_when_prefill_is_deferred(self):
        s = self._unified_scheduler()
        s._should_defer_prefill.return_value = True
        s.get_new_batch_prefill = Mock()

        plan = s.get_next_batch_to_run(self.running_batch, None)

        self.assertIsNone(plan.batch_to_run)
        s.get_new_batch_prefill.assert_not_called()
        self.assertEqual(
            self.calls.mock_calls,
            [
                call.drain(),
                call.retry(),
                call.defer(self.running_batch),
            ],
        )

    def _unified_scheduler(self):
        s = self.scheduler
        s.enable_fpm = False
        s._abort_on_waiting_timeout = Mock()
        s._abort_on_running_timeout = Mock()
        s.dllm_config = None
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.enable_hisparse = False
        s.require_mlp_sync = False
        s._should_defer_prefill = self.calls.defer
        s.dp_attn_adapter.maybe_convert_decode_to_extend.return_value = None
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.return_value = None
        return s

    def test_write_ack_reopens_prefill_with_unchanged_decode_batch(self):
        s = self._unified_scheduler()
        s._should_defer_prefill.return_value = False
        s.update_running_batch = Mock(return_value=None)
        batch = self.running_batch
        batch.batch_is_full = True
        batch.is_empty = lambda: False
        batch.batch_size = lambda: 1
        s.get_new_batch_prefill = Mock(
            return_value=NextBatchPlan(batch_to_run=None, running_batch=batch)
        )
        self.calls.drain.side_effect = (False, True)

        s.get_next_batch_to_run(batch, None)
        self.assertTrue(batch.batch_is_full)
        s.get_next_batch_to_run(batch, None)
        self.assertFalse(batch.batch_is_full)

if __name__ == "__main__":
    unittest.main()
