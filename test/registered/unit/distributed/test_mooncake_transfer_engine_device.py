"""CPU tests for Mooncake's deadline thread device context."""

import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.common import utils
from sglang.srt.distributed.device_communicators import mooncake_transfer_engine as mc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMooncakeTransferEngineDevice(CustomTestCase):
    def _initialize(self, gpu_id, *, ascend=False):
        events = []

        def record(name, device):
            events.append((name, device, threading.current_thread()))
            return 0

        engine = Mock()
        engine.initialize.side_effect = lambda host, mode, protocol, nic: record(
            "initialize", protocol
        )
        engine.get_rpc_port.return_value = 12345
        module = Mock()
        module.set_device.side_effect = lambda device: record("set_device", device)
        with (
            patch.dict(
                sys.modules,
                {"mooncake.engine": SimpleNamespace(TransferEngine=lambda: engine)},
            ),
            patch.object(
                mc.envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE, "get", return_value=ascend
            ),
            patch.object(mc.envs.MOONCAKE_PROTOCOL, "get", return_value="tcp"),
            patch.object(mc, "get_free_port", return_value=12346),
            patch.object(mc, "is_npu", return_value=ascend),
            patch.object(mc, "get_device_module", return_value=module),
            patch.object(
                utils,
                "bind_thread_to_device",
                side_effect=lambda device: record("bind", device),
            ),
        ):
            mc.MooncakeTransferEngine("127.0.0.1", gpu_id=gpu_id)

        thread = events[-1][2]
        self.assertIsNot(thread, threading.current_thread())
        self.assertTrue(all(t is thread for _, _, t in events))
        return [(name, value) for name, value, _ in events]

    def test_bind_before_initialize(self):
        self.assertEqual(self._initialize(3), [("bind", 3), ("initialize", "tcp")])

    def test_host_only(self):
        self.assertEqual(self._initialize(None), [("initialize", "tcp")])

    def test_initialize_without_constructor(self):
        transfer = mc.MooncakeTransferEngine.__new__(mc.MooncakeTransferEngine)
        transfer.gpu_id = 3
        transfer.engine = Mock()
        transfer.engine.initialize.return_value = 0
        with (
            patch.object(
                mc.envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE, "get", return_value=False
            ),
            patch.object(mc.envs.MOONCAKE_PROTOCOL, "get", return_value="tcp"),
            patch.object(utils, "bind_thread_to_device") as bind,
        ):
            transfer.initialize("127.0.0.1", None)
        bind.assert_not_called()
        transfer.engine.initialize.assert_called_once_with(
            "127.0.0.1", "P2PHANDSHAKE", "tcp", ""
        )

    def test_ascend_direct(self):
        self.assertEqual(
            self._initialize(3, ascend=True),
            [("set_device", 3), ("initialize", "ascend")],
        )


if __name__ == "__main__":
    unittest.main()
