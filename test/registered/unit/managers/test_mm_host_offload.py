from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers import mm_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMMHostOffload(CustomTestCase):
    def test_offload_and_upload_use_device_module_in_order(self):
        device = torch.device("xpu:0")
        order = []
        feature = Mock(spec=torch.Tensor, device=device, is_cpu=False)
        feature.numel.return_value = 6
        feature.element_size.return_value = 4
        host = Mock(spec=torch.Tensor, device=torch.device("cpu"), is_cpu=True)
        feature.record_stream.side_effect = lambda stream: order.append("record")
        feature.to.side_effect = lambda *a, **kw: order.append("offload") or host
        host.to.side_effect = lambda *a, **kw: order.append("upload") or feature
        item = SimpleNamespace(
            feature=feature, precomputed_embeddings=None, keep_device_embedding=False
        )
        stream, event = Mock(), Mock()
        event.record.side_effect = lambda stream: order.append("ready")
        stream.wait_event.side_effect = lambda event: order.append("wait")
        module = SimpleNamespace(
            current_stream=Mock(return_value=stream), Event=Mock(return_value=event)
        )
        with (
            patch.object(mm_schedule, "host_offload_event", None),
            patch.object(torch, "get_device_module", return_value=module) as get_module,
        ):
            self.assertEqual(
                mm_schedule.offload_mm_features(
                    [SimpleNamespace(mm_items=[item])], device
                ),
                24,
            )
            self.assertIs(item.feature, host)
            mm_schedule._move_items_to_device([item], device, lambda items: None)
        self.assertIs(item.feature, feature)
        self.assertEqual(order, ["record", "offload", "ready", "wait", "upload"])
        feature.record_stream.assert_called_once_with(stream)
        feature.to.assert_called_once_with("cpu", non_blocking=True)
        host.to.assert_called_once_with(device, non_blocking=True)
        module.Event.assert_called_once_with()
        event.record.assert_called_once_with(stream)
        stream.wait_event.assert_called_once_with(event)
        self.assertTrue(
            all(call.args == (device,) for call in get_module.call_args_list)
        )
        module.current_stream.assert_called_with(device)
        event.synchronize.assert_not_called()

    def test_cpu_keeps_host_features_and_synchronizes_before_use(self):
        feature = torch.ones(2)
        item = SimpleNamespace(feature=feature, precomputed_embeddings=None)
        event = Mock()
        with (
            patch.object(mm_schedule, "host_offload_event", event),
            patch.object(torch, "get_device_module") as get_module,
        ):
            self.assertEqual(
                mm_schedule.offload_mm_features(
                    [SimpleNamespace(mm_items=[item])], torch.device("cpu")
                ),
                0,
            )
            mm_schedule._move_items_to_device(
                [item], torch.device("cpu"), lambda items: None
            )
        self.assertIs(item.feature, feature)
        event.synchronize.assert_called_once_with()
        get_module.assert_not_called()


if __name__ == "__main__":
    import unittest

    unittest.main()
