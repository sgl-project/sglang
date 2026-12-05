"""Unit tests for NPU stream_management module (no real NPU required)."""

import unittest
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")

from sglang.srt.hardware_backend.npu import stream_management as sm  # noqa: E402


class TestNpuStreamManagement(unittest.TestCase):
    def setUp(self):
        sm.clear_npu_streams_for_test()

    def tearDown(self):
        sm.clear_npu_streams_for_test()

    def test_share_stream_lifecycle(self):
        fake = MagicMock(name="share_stream")
        sm.set_share_stream(fake)
        self.assertIs(sm.get_share_stream(), fake)
        sm.wait_share_stream()  # should not raise when stream set

    def test_cmo_stream_setters(self):
        fake = MagicMock(name="cmo_stream")
        sm.set_cmo_stream(fake)
        self.assertIs(sm.get_cmo_stream(), fake)

    @patch(
        "sglang.srt.hardware_backend.npu.stream_management.torch.npu",
        create=True,
    )
    def test_get_indexer_weight_stream_lazy_init(self, mock_npu):
        mock_npu.Stream.return_value = MagicMock(name="idx_stream")
        s1 = sm.get_indexer_weight_stream()
        s2 = sm.get_indexer_weight_stream()
        self.assertIs(s1, s2)
        mock_npu.Stream.assert_called_once()

    @patch("sglang.srt.hardware_backend.npu.stream_management._device_module")
    def test_process_shared_expert_creates_stream(self, mock_dev_mod):
        dev = MagicMock()
        stream = MagicMock()
        dev.Stream.return_value = stream
        dev.current_stream.return_value = MagicMock()
        dev.stream.return_value.__enter__ = MagicMock(return_value=None)
        dev.stream.return_value.__exit__ = MagicMock(return_value=False)
        mock_dev_mod.return_value = dev

        out = sm.process_shared_expert("hidden", lambda h: "ok")
        self.assertEqual(out, "ok")
        dev.Stream.assert_called_once()

    def test_shared_expert_alias(self):
        self.assertIs(sm.shared_expert_on_independent_stream, sm.process_shared_expert)

    def test_streams_live_on_runtime_context(self):
        fake = MagicMock(name="share_stream")
        sm.set_share_stream(fake)
        from sglang.srt.runtime_context import get_context

        self.assertIs(
            get_context().resources.streams.get(sm._STREAM_SHARE),
            fake,
        )


if __name__ == "__main__":
    unittest.main()
