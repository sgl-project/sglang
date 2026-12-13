"""Unit tests for the remote-instance weight export component."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    ordered_weight_layout_digest,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSendWeightsToRemoteInstance(CustomTestCase):
    def test_nccl_preflight_checks_the_ordered_layout_on_every_rank(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        peer = torch.nn.Linear(2, 1)
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=2,
            gpu_id=0,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )
        peer_digest = ordered_weight_layout_digest(peer)
        group = SimpleNamespace(
            all_gather_object=lambda value: [value, peer_digest],
        )
        local_digest = ordered_weight_layout_digest(model)
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_group=group),
        ):
            success, message = exporter.check_remote_weight_layout(
                [local_digest, peer_digest]
            )
            self.assertTrue(success, message)
            success, message = exporter.check_remote_weight_layout(
                [
                    local_digest,
                    ordered_weight_layout_digest(torch.nn.Linear(2, 1, bias=False)),
                ]
            )
            self.assertFalse(success)
            self.assertIn("different ordered NCCL weight layouts", message)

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


if __name__ == "__main__":
    unittest.main()
