"""A sampling barrier that processes the queued results in full: each result is
processed once, before the next step's sample, and each forward is fenced once."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.utils import GenerationBatchResult

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Batch(SimpleNamespace):
    def copy(self):
        return self


class TestSamplingBarrierProcessing(CustomTestCase):
    def test_results_are_processed_once_before_the_next_sample(self):
        events = []
        batches = iter([_Batch(step=1), _Batch(step=2), _Batch(step=3), None])
        s = Scheduler.__new__(Scheduler)
        s.gracefully_exit = False
        s.increment_scheduler_iterations = Mock()
        s.tick_elastic_scale = Mock()
        s.ingest_requests = Mock(side_effect=[None] * 4 + [StopIteration])
        s.pause_state = SimpleNamespace(paused=False)
        s.should_process_last_batch_early = Mock(return_value=False)
        s.get_next_batch_to_run = lambda **_: SimpleNamespace(
            running_batch=None, batch_to_run=next(batches)
        )
        s.running_batch = s.last_batch = None
        s.is_generation = True
        s.enable_unified_memory = False
        s.invariant_checker = Mock()
        s.on_idle = Mock()
        s.device_module = SimpleNamespace(stream=lambda stream: nullcontext())
        s.schedule_stream = None
        s.forward_stream = Mock()
        s._apply_war_barrier = lambda: events.append("fence")
        s.process_batch_result = lambda batch, result: events.append(
            f"process {batch.step}"
        )

        def run_batch(batch):
            # The worker's call for a first-row-only processor, then its sample.
            s._sampling_barrier(process_results_behind=batch)
            events.append(f"sample {batch.step}")
            return GenerationBatchResult(queued_results_processed=True)

        s.run_batch = run_batch
        with self.assertRaises(StopIteration):
            s.event_loop_overlap()

        self.assertEqual(
            events,
            [
                "fence",
                "sample 1",
                "fence",
                "process 1",
                "sample 2",
                "fence",
                "process 2",
                "sample 3",
                "process 3",
            ],
        )


if __name__ == "__main__":
    unittest.main()
