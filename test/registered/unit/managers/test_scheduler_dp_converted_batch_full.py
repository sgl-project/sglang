"""A running batch that DP attention converts to extend stays the running batch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _RunningBatch:
    """A full running batch that DP attention converts to extend in place."""

    def __init__(self, num_reqs):
        self.reqs = [SimpleNamespace(finished=False) for _ in range(num_reqs)]
        self.forward_mode = SimpleNamespace(is_extend=lambda: False)
        self.chunked_req = None
        self.is_prefill_only = False
        self.batch_is_full = True

    def convert_decode_to_extend(self):
        self.forward_mode = SimpleNamespace(is_extend=lambda: True)
        return self

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=()):
        self.reqs = [
            r for r in self.reqs if not r.finished and r not in reqs_to_exclude
        ]

    def merge_batch(self, other):
        raise AssertionError("a converted running batch must not be merged")


class TestDpConvertedBatchFull(unittest.TestCase):
    def _scheduler(self, seen, *, is_generation=True):
        enter_scope(self, published_topology())
        s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.is_generation = is_generation
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.enable_fpm = False
        s.dllm_config = None
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.enable_hisparse = False
        s.invariant_checker = Mock()
        s.require_mlp_sync = False
        s._should_defer_prefill = Mock(return_value=False)
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b, **_: b
        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: (
            b.convert_decode_to_extend() if b is not None else b
        )
        s.update_running_batch = Mock(side_effect=lambda b: b)
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b

        def get_new_batch_prefill(running_batch):
            seen.append((running_batch, running_batch.batch_is_full))
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

        s.get_new_batch_prefill = get_new_batch_prefill
        return s

    def test_non_generation_scheduler_never_runs_decode(self):
        # Removing the is_generation guard from the decode gate would let an
        # embedding/reward scheduler schedule a decode batch once
        # is_prefill_only is False (a generate request bypassing
        # TokenizerManager, or spec disabling prefill-only), crashing the
        # hybrid GDN fused decode path (sgl-project/sglang#61178).
        s = self._scheduler([], is_generation=False)
        running = _RunningBatch(num_reqs=3)

        plan = s.get_next_batch_to_run(running_batch=running, last_batch=None)

        self.assertIsNone(plan.batch_to_run)
        self.assertIs(plan.running_batch, running)

    def test_converted_batch_stays_running_and_reopens_admission(self):
        seen = []
        s = self._scheduler(seen)
        running = _RunningBatch(num_reqs=3)

        # Step N: decode is converted to extend because a peer rank extends.
        plan = s.get_next_batch_to_run(running_batch=running, last_batch=None)
        self.assertIs(plan.batch_to_run, running)
        self.assertIs(plan.running_batch, running)

        # Step N+1: one row finished; the batch comes back as last_batch.
        running.reqs[0].finished = True
        plan = s.get_next_batch_to_run(
            running_batch=plan.running_batch, last_batch=plan.batch_to_run
        )

        batch, batch_is_full = seen[-1]
        self.assertIs(batch, running)
        self.assertEqual(running.batch_size(), 2)
        self.assertFalse(batch_is_full)


if __name__ == "__main__":
    unittest.main()
