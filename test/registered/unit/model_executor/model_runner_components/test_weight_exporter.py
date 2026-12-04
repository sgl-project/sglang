"""Unit tests for the remote-instance weight export component."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSendWeightsToRemoteInstance(CustomTestCase):
    def test_send_before_group_init_reports_failure(self):
        """Sending weights for a group that was never initialized must return a
        failure message to the control request, not raise out of the handler."""
        model = torch.nn.Linear(2, 2)
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=1,
            gpu_id=0,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )

        with patch.object(torch.distributed, "is_initialized", return_value=True):
            success, message = exporter.send_weights_to_remote_instance(
                master_address="127.0.0.1", ports="29500", group_name="sync"
            )

        self.assertFalse(success)
        self.assertIn("init_weights_send_group_for_remote_instance", message)

    def test_only_rank_zero_of_the_send_group_may_send(self):
        """The broadcast sends from rank 0 into the other ranks' live parameters:
        a "sender" at another rank would be overwritten, so it is refused."""
        weight = torch.nn.Parameter(torch.full((2,), 5.0), requires_grad=False)
        model = torch.nn.Module()
        model.weight = weight
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=1,
            gpu_id=0,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "init_process_group") as init,
            patch.object(torch.distributed, "new_group") as new_group,
        ):
            success, message = exporter.init_weights_send_group_for_remote_instance(
                master_address="127.0.0.1",
                ports="29500",
                group_rank=1,
                world_size=2,
                group_name="sync",
                backend="gloo",
            )
        self.assertFalse(success)
        self.assertIn("rank 0", message)
        init.assert_not_called()
        new_group.assert_not_called()
        self.assertTrue(torch.equal(weight, torch.full((2,), 5.0)))

    def test_every_tp_rank_of_a_seed_sends_in_its_own_group(self):
        """A seed's TP rank 1 is rank 0 of the group of two it shares with the
        fork's TP rank 1. Its rank in the engine's own groups (1) says nothing
        about that group, and torch.distributed.get_rank would answer with it."""
        model = torch.nn.Linear(2, 2)
        exporter = WeightExporter(
            tp_rank=1,
            tp_size=2,
            gpu_id=1,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )
        group, sent = SimpleNamespace(rank=lambda: 0), []
        exporter._weights_send_group["sync_29501_1"] = group

        def not_the_engines_rank(group=None):
            raise AssertionError("the engine's rank is not the send group's")

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_rank", not_the_engines_rank),
            patch.object(
                torch.distributed,
                "broadcast",
                lambda tensor, src, group: sent.append((src, group)),
            ),
            patch.object(
                torch.distributed.distributed_c10d, "destroy_process_group"
            ) as destroy,
        ):
            success, message = exporter.send_weights_to_remote_instance(
                master_address="127.0.0.1", ports="29500,29501", group_name="sync"
            )
            self.assertTrue(success, message)
            self.assertEqual(sent, [(0, group)] * 2)  # the weight and the bias
            destroy.assert_called_once_with(group)
            # The fork's side of that group is not a sender.
            exporter._weights_send_group["sync_29501_1"] = SimpleNamespace(
                rank=lambda: 1
            )
            success, message = exporter.send_weights_to_remote_instance(
                master_address="127.0.0.1", ports="29500,29501", group_name="sync"
            )
        self.assertFalse(success)
        self.assertIn("not its sender", message)
        self.assertEqual(len(sent), 2)


if __name__ == "__main__":
    unittest.main()
