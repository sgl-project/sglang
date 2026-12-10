"""Unit tests for sglang.srt.hardware_backend.npu.cmo."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu import cmo  # noqa: E402
from sglang.srt.hardware_backend.npu import utils as npu_utils  # noqa: E402
from sglang.srt.hardware_backend.npu.stream_management import (  # noqa: E402
    clear_npu_streams_for_test,
)


class _FakeStream:
    def __init__(self):
        self.wait_stream = MagicMock()


class _NpuPatch:
    """Small context manager installing a fake ``torch.npu`` namespace."""

    def __init__(self):
        self.streams = []
        self.current = MagicMock(name="current_stream")
        self.contexts = []

    def stream_factory(self):
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def stream_ctx(self, stream):
        self.contexts.append(stream)
        return nullcontext()

    def __enter__(self):
        self._patch = patch.object(
            torch,
            "npu",
            SimpleNamespace(
                Stream=self.stream_factory,
                current_device=lambda: 0,
                current_stream=MagicMock(return_value=self.current),
                stream=self.stream_ctx,
                is_available=lambda: False,
            ),
            create=True,
        )
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


class TestStreamGlobals(CustomTestCase):
    def setUp(self):
        clear_npu_streams_for_test()
        self.addCleanup(clear_npu_streams_for_test)

    def test_cmo_stream_get_set(self):
        npu = _NpuPatch()
        with npu:
            self.assertIsNone(cmo.get_cmo_stream())
            stream = object()
            cmo.set_cmo_stream(stream)
            self.assertIs(cmo.get_cmo_stream(), stream)

    def test_share_stream_get_set(self):
        npu = _NpuPatch()
        with npu:
            self.assertIsNone(cmo.get_share_stream())
            stream = object()
            cmo.set_share_stream(stream)
            self.assertIs(cmo.get_share_stream(), stream)


class TestPrepareWeightCache(CustomTestCase):
    def setUp(self):
        clear_npu_streams_for_test()
        self.addCleanup(clear_npu_streams_for_test)

    def _run_prepare(self, cache, *, supported=True, **kwargs):
        npu = _NpuPatch()
        prefetch = MagicMock()
        with (
            npu,
            patch.object(cmo, "npu_data_move_ops", SimpleNamespace(prefetch=prefetch)),
            patch.object(npu_utils, "is_npu_op_supported", return_value=supported),
        ):
            cmo.prepare_weight_cache("handle", cache, **kwargs)
        return npu, prefetch

    def test_none_cache_returns_early(self):
        npu, prefetch = self._run_prepare(None)
        with npu:
            self.assertIsNone(cmo.get_cmo_stream())
        self.assertEqual(npu.streams, [])
        prefetch.assert_not_called()

    def test_unsupported_op_returns_early(self):
        npu, prefetch = self._run_prepare("weight", supported=False)
        with npu:
            self.assertIsNone(cmo.get_cmo_stream())
        self.assertEqual(npu.streams, [])
        prefetch.assert_not_called()

    def test_list_cache_creates_stream_and_prefetches_each_weight(self):
        npu, prefetch = self._run_prepare(["w1", "w2"])
        with npu:
            self.assertIs(cmo.get_cmo_stream(), npu.streams[0])
        npu.streams[0].wait_stream.assert_called_once_with(npu.current)
        calls = prefetch.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args, ("w1", "handle", 1_000_000_000))
        self.assertEqual(calls[1].args, ("w2", "handle", 1_000_000_000))

    def test_single_tensor_cache_uses_custom_size(self):
        _, prefetch = self._run_prepare("weight", PREFETCH_MAX_SIZE=4096)
        prefetch.assert_called_once_with("weight", "handle", 4096)

    def test_existing_stream_is_reused(self):
        existing = _FakeStream()
        with _NpuPatch():
            cmo.set_cmo_stream(existing)
        npu, prefetch = self._run_prepare("weight")
        with npu:
            self.assertIs(cmo.get_cmo_stream(), existing)
        self.assertEqual(npu.streams, [])
        existing.wait_stream.assert_called_once_with(npu.current)
        prefetch.assert_called_once_with("weight", "handle", 1_000_000_000)


class TestWaitStreams(CustomTestCase):
    def setUp(self):
        clear_npu_streams_for_test()
        self.addCleanup(clear_npu_streams_for_test)

    def test_wait_cmo_stream_noop_without_stream(self):
        npu = _NpuPatch()
        with npu:
            cmo.wait_cmo_stream()
        npu.current.wait_stream.assert_not_called()

    def test_wait_cmo_stream_waits_on_registered_stream(self):
        stream = _FakeStream()
        npu = _NpuPatch()
        with npu:
            cmo.set_cmo_stream(stream)
            cmo.wait_cmo_stream()
        npu.current.wait_stream.assert_called_once_with(stream)

    def test_wait_share_stream_noop_without_stream(self):
        npu = _NpuPatch()
        with npu:
            cmo.wait_share_stream()
        npu.current.wait_stream.assert_not_called()

    def test_wait_share_stream_waits_on_registered_stream(self):
        stream = _FakeStream()
        npu = _NpuPatch()
        with npu:
            cmo.set_share_stream(stream)
            cmo.wait_share_stream()
        npu.current.wait_stream.assert_called_once_with(stream)


class TestSharedExpertStream(CustomTestCase):
    def setUp(self):
        clear_npu_streams_for_test()
        self.addCleanup(clear_npu_streams_for_test)

    def test_creates_stream_and_returns_forward_result(self):
        npu = _NpuPatch()
        forward = MagicMock(return_value="shared-output")
        with npu:
            result = cmo.shared_expert_on_independent_stream("hidden", forward)
        self.assertEqual(result, "shared-output")
        forward.assert_called_once_with("hidden")
        with npu:
            self.assertIs(cmo.get_share_stream(), npu.streams[0])
        npu.streams[0].wait_stream.assert_called_once_with(npu.current)
        self.assertEqual(npu.contexts, [npu.streams[0]])

    def test_reuses_existing_stream(self):
        existing = _FakeStream()
        npu = _NpuPatch()
        forward = MagicMock(return_value=1)
        with npu:
            cmo.set_share_stream(existing)
            cmo.shared_expert_on_independent_stream("hidden", forward)
        self.assertEqual(npu.streams, [])
        with npu:
            self.assertIs(cmo.get_share_stream(), existing)
        existing.wait_stream.assert_called_once_with(npu.current)


if __name__ == "__main__":
    unittest.main()
