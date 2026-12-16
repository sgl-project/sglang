"""Unit tests for exact EPLB recording with DeepEP auto mode."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb import expert_distribution
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDeepEPAutoSinglePassGatherer(CustomTestCase):
    def test_auto_counts_valid_selections_once_even_when_dispatch_changes(self):
        from sglang.srt.runtime_context import get_context

        metadata = SimpleNamespace(
            num_layers=1, num_physical_experts=4, num_local_physical_experts=2
        )
        with (
            get_context().override_server_args(
                moe_a2a_backend="deepep",
                deepep_mode="auto",
                expert_distribution_recorder_mode="stat",
            ),
            patch.object(expert_distribution, "get_device", return_value="cpu"),
        ):
            gatherer = expert_distribution._SinglePassGatherer.init_new(
                metadata, rank=1
            )

        # A breakable graph can force normal dispatch after TopK. A low-latency
        # callback, when present, must not count the same routes a second time.
        for extend, low_latency in [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ]:
            with self.subTest(extend=extend, low_latency=low_latency):
                gatherer.reset()
                gatherer.on_forward_pass_start(
                    SimpleNamespace(is_extend_in_batch=extend)
                )
                gatherer.on_select_experts(0, torch.tensor([[0, 1, 1, -1, 4, -2]]))
                if low_latency:
                    gatherer.on_deepep_dispatch_low_latency(0, torch.tensor([3, 4, 99]))
                self.assertEqual(
                    gatherer.collect()["global_physical_count"].tolist(), [[1, 2, 0, 0]]
                )


if __name__ == "__main__":
    import unittest

    unittest.main()
