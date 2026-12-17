"""CPU-only tests for DWDPWeightManager.release() synchronization."""

import unittest
from unittest.mock import MagicMock, call, patch

from sglang.srt.layers.moe.dwdp import weight_manager
from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_manager(buffer, transport):
    # Bypass __init__ (which creates CUDA streams/events); release() only
    # touches _weight_buffer, _transport and _peer_views.
    manager = object.__new__(DWDPWeightManager)
    manager._weight_buffer = buffer
    manager._transport = transport
    manager._peer_views = {(0, 0, "w"): object()}
    return manager


class TestDWDPWeightManagerRelease(CustomTestCase):
    def test_release_synchronizes_device_before_unmapping(self):
        order = []
        buffer = MagicMock()
        buffer.device_id = 3
        buffer.release.side_effect = lambda: order.append("buffer")
        transport = MagicMock()
        transport.release.side_effect = lambda: order.append("transport")
        manager = _make_manager(buffer, transport)

        with patch.object(
            weight_manager.torch.cuda,
            "synchronize",
            side_effect=lambda device_id: order.append(("sync", device_id)),
        ) as sync:
            manager.release()

        sync.assert_called_once_with(3)
        self.assertEqual(order, [("sync", 3), "buffer", "transport"])
        self.assertIsNone(manager._weight_buffer)
        self.assertIsNone(manager._transport)
        self.assertEqual(manager._peer_views, {})

    def test_release_still_releases_transport_when_buffer_fails(self):
        buffer = MagicMock()
        buffer.device_id = 0
        buffer.release.side_effect = RuntimeError("unmap failed")
        transport = MagicMock()
        manager = _make_manager(buffer, transport)

        with patch.object(weight_manager.torch.cuda, "synchronize"):
            with self.assertRaises(RuntimeError):
                manager.release()

        transport.release.assert_called_once_with()
        self.assertIsNone(manager._weight_buffer)
        self.assertIsNone(manager._transport)
        self.assertEqual(manager._peer_views, {})

    def test_release_is_idempotent(self):
        buffer = MagicMock()
        buffer.device_id = 0
        transport = MagicMock()
        manager = _make_manager(buffer, transport)

        with patch.object(weight_manager.torch.cuda, "synchronize") as sync:
            manager.release()
            manager.release()

        # Second release is a no-op: no extra sync, no double release.
        self.assertEqual(sync.call_args_list, [call(0)])
        buffer.release.assert_called_once_with()
        transport.release.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
