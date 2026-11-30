"""The scheduler's streams: forwards run on forward_stream, and the schedule
stream is a separate one only when the scheduler runs ahead of forwards."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerStreams(CustomTestCase):
    def test_schedule_stream_is_forward_stream_unless_scheduler_runs_ahead(self):
        shapes = {
            # name: (enable_overlap, pp_size, schedule_stream)
            "no_overlap": (False, 1, "forward"),
            "overlap": (True, 1, "own"),
            "pp": (False, 2, "own"),
        }
        for name, (overlap, pp_size, expected) in shapes.items():
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.enable_overlap = overlap
            model_runner = SimpleNamespace(
                forward_stream=torch.cpu.Stream(), device="cpu"
            )
            with (
                self.subTest(shape=name),
                mock.patch(
                    "sglang.srt.managers.scheduler.get_parallel",
                    return_value=SimpleNamespace(pp_size=pp_size),
                ),
            ):
                scheduler.init_streams(model_runner)
                self.assertIs(scheduler.forward_stream, model_runner.forward_stream)
                if expected == "forward":
                    self.assertIs(scheduler.schedule_stream, scheduler.forward_stream)
                else:
                    self.assertIsNotNone(scheduler.schedule_stream)
                    self.assertIsNot(
                        scheduler.schedule_stream, scheduler.forward_stream
                    )


if __name__ == "__main__":
    unittest.main()
