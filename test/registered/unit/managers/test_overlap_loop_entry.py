"""The overlap loop sets, at entry, what its launch needs on the components it
shares with the other loops; they keep their defaults until then."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOverlapLoopEntry(CustomTestCase):
    def test_entry_keeps_captures_on_device_and_fences_on_forward_stream(self):
        experts, indexer = (object.__new__(BaseTopkCapturer) for _ in range(2))
        controller = SimpleNamespace(forward_on_fence_stream=False)
        scheduler = Scheduler.__new__(Scheduler)
        # The launch resources are built; only the entry's settings are under test.
        scheduler.batch_record_buf = [None, None]
        scheduler.enable_hierarchical_cache = True
        scheduler.tree_cache = SimpleNamespace(cache_controller=controller)
        self.assertFalse(experts.no_copy_to_cpu or indexer.no_copy_to_cpu)

        with (
            mock.patch(
                "sglang.srt.managers.scheduler.get_global_experts_capturer",
                return_value=experts,
            ),
            mock.patch(
                "sglang.srt.managers.scheduler.get_global_indexer_capturer",
                return_value=indexer,
            ),
        ):
            scheduler._enter_overlap_loop()

        self.assertTrue(experts.no_copy_to_cpu and indexer.no_copy_to_cpu)
        self.assertTrue(controller.forward_on_fence_stream)

    def test_decode_queue_defers_publish_from_overlap_entry(self):
        shapes = {
            # name: (enable_staging, defers)
            "deferred": (False, True),
            # Staging registers a room only at publish.
            "staging": (True, False),
        }
        for name, (enable_staging, defers) in shapes.items():
            queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
            queue.scheduler = SimpleNamespace(enable_hisparse=False)
            queue.transfer_queue = SimpleNamespace(enable_staging=enable_staging)
            with (
                self.subTest(shape=name),
                envs.SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH.override(True),
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch(
                    "sglang.srt.disaggregation.decode.is_war_barrier_enabled",
                    return_value=True,
                ),
                mock.patch("torch.cuda.Stream") as stream,
            ):
                queue.enter_overlap_loop()
                self.assertIs(queue._defer_publish, defers)
                self.assertEqual(queue._publish_stream is not None, defers)
                self.assertEqual(stream.call_count, int(defers))


if __name__ == "__main__":
    unittest.main()
