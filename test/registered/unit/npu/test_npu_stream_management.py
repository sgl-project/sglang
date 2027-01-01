"""CPU-only unit tests for the unified NPU stream registry.

These tests do not require an Ascend NPU: the accelerator device module is
replaced with a lightweight fake that records stream ordering operations.
"""

import unittest
from unittest.mock import patch

from sglang.srt.hardware_backend.npu import stream_management as sm


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waited_on = []
        self.entered = False

    def wait_stream(self, other):
        self.waited_on.append(other)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.entered = False
        return False


class _FakeDeviceModule:
    def __init__(self, device=0):
        self.device = device
        self.streams = []
        self.current = _FakeStream(f"current:{device}")
        self.active_stream = self.current

    def current_device(self):
        return self.device

    def current_stream(self):
        return self.current

    def Stream(self):
        s = _FakeStream(f"stream:{self.device}:{len(self.streams)}")
        self.streams.append(s)
        return s

    def stream(self, s):
        outer = self

        class _Ctx:
            def __enter__(self):
                self.prev = outer.active_stream
                outer.active_stream = s
                s.entered = True
                return s

            def __exit__(self, exc_type, exc, tb):
                outer.active_stream = self.prev
                s.entered = False
                return False

        return _Ctx()


class TestNPUStreamManagement(unittest.TestCase):
    def setUp(self):
        sm.reset_npu_streams()
        self.device = _FakeDeviceModule()
        self.patcher = patch.object(sm, "_device_module", return_value=self.device)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        sm.reset_npu_streams()

    def test_registry_is_singleton_per_name_and_device(self):
        s1 = sm.get_or_create_npu_stream(sm.CMO_STREAM)
        s2 = sm.get_or_create_npu_stream(sm.CMO_STREAM)
        self.assertIs(s1, s2)
        self.assertIs(sm.get_cmo_stream(), s1)

        other = sm.get_or_create_npu_stream(sm.CMO_STREAM, device=1)
        self.assertIsNot(other, s1)
        self.assertIs(sm.get_npu_stream(sm.CMO_STREAM, device=1), other)

    def test_get_returns_none_before_creation(self):
        self.assertIsNone(sm.get_cmo_stream())
        self.assertIsNone(sm.get_share_stream())
        self.assertIsNone(sm.get_routed_stream())
        # indexer weight stream is intentionally created lazily on first get
        indexer = sm.get_indexer_weight_stream()
        self.assertIsNotNone(indexer)
        self.assertIs(indexer, sm.get_indexer_weight_stream())

    def test_set_and_wait_stream(self):
        s = _FakeStream("manual")
        sm.set_share_stream(s)
        self.assertIs(sm.get_share_stream(), s)
        sm.wait_share_stream()
        self.assertEqual(self.device.current.waited_on, [s])

        sm.wait_routed_stream()
        self.assertEqual(self.device.current.waited_on, [s])

    def test_run_on_npu_stream_forks_and_executes(self):
        seen = {}

        def fn(x, scale=1):
            seen["active"] = self.device.active_stream
            seen["entered"] = self.device.active_stream.entered
            return x * scale

        result = sm.run_on_npu_stream(sm.SHARE_STREAM, fn, 3, scale=2)
        stream = sm.get_share_stream()
        self.assertEqual(result, 6)
        self.assertEqual(stream.waited_on, [self.device.current])
        self.assertTrue(seen["entered"])
        self.assertIs(seen["active"], stream)

        sm.wait_share_stream()
        self.assertEqual(self.device.current.waited_on, [stream])

    def test_shared_and_routed_expert_helpers(self):
        self.assertEqual(
            sm.process_shared_expert(4, lambda x: x + 1), 5
        )
        self.assertEqual(
            sm.shared_expert_on_independent_stream(4, lambda x: x + 2), 6
        )
        self.assertIs(sm.get_share_stream(), sm.get_share_stream())
        self.assertEqual(
            sm.process_routed_expert(2, 3, lambda x, y: x * y), 6
        )
        self.assertIsNotNone(sm.get_routed_stream())

    def test_reset_clears_streams(self):
        sm.get_or_create_npu_stream(sm.CMO_STREAM)
        sm.get_or_create_npu_stream(sm.CMO_STREAM, device=1)
        sm.reset_npu_streams(device=1)
        self.assertIsNotNone(sm.get_cmo_stream())
        self.assertIsNone(sm.get_npu_stream(sm.CMO_STREAM, device=1))
        sm.reset_npu_streams()
        self.assertIsNone(sm.get_cmo_stream())


if __name__ == "__main__":
    unittest.main()
