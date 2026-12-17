"""Unit tests for reusable per-stream padding rows in ``sglang.srt.utils.pad_rows``."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils import pad_rows as pad_rows_module
from sglang.srt.utils.pad_rows import (
    PadRows,
    _stream_is_capturing,
    admit,
    clear_pad_rows_cache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPadRows(CustomTestCase):
    def setUp(self) -> None:
        super().setUp()
        clear_pad_rows_cache()
        self.addCleanup(clear_pad_rows_cache)

    def test_pads_with_value_and_reuses_single_buffer(self) -> None:
        cache = PadRows()
        ids = torch.tensor([3, 4], dtype=torch.int64)
        self.assertEqual(cache.pad(ids, 5, 7).tolist(), [3, 4, 7, 7, 7])
        self.assertEqual(cache.pad(ids, 3, 7).tolist(), [3, 4, 7])
        self.assertEqual(cache.pad(ids, 4, 0).tolist(), [3, 4, 0, 0])
        self.assertEqual(
            cache.rows(ids, 1, 7).data_ptr(), cache.rows(ids, 3, 7).data_ptr()
        )

        temps = torch.full((1, 1), 0.7)
        torch.testing.assert_close(
            cache.pad(temps, 3, 1.0), torch.tensor([[0.7], [1.0], [1.0]])
        )

        flags = torch.tensor([True])
        self.assertEqual(cache.pad(flags, 3, False).tolist(), [True, False, False])

    def test_keeps_signed_zeros_distinct(self) -> None:
        cache = PadRows()
        temps = torch.ones(1)
        positive = cache.rows(temps, 2, 0.0)
        negative = cache.rows(temps, 2, -0.0)
        self.assertNotEqual(positive.data_ptr(), negative.data_ptr())
        self.assertEqual(torch.signbit(negative).tolist(), [True, True])

    def test_grows_for_larger_pads_and_stays_bounded(self) -> None:
        cache = PadRows()
        ids = torch.tensor([3], dtype=torch.int64)
        small = cache.rows(ids, 2, 7)
        self.assertEqual(cache.pad(ids, 6, 7).tolist(), [3, 7, 7, 7, 7, 7])
        self.assertEqual(small.tolist(), [7, 7])

        with mock.patch.object(pad_rows_module, "_MAX_CACHED_PAD_ROWS", 4):
            big = cache.rows(ids, 5, 7)
            self.assertEqual(big.tolist(), [7] * 5)
            self.assertFalse(any(f.shape[0] > 6 for f in cache._fills.values()))

        with mock.patch.object(pad_rows_module, "_MAX_FILLS", 3):
            for value in range(10):
                cache.rows(ids, 1, value)
            self.assertEqual(len(cache._fills), 3)

        cache.clear()
        self.assertEqual(len(cache._fills), 0)

    def test_rejects_negative_pads_and_returns_full_tensors(self) -> None:
        cache = PadRows()
        ids = torch.tensor([3, 4], dtype=torch.int64)
        self.assertIs(cache.pad(ids, 2, 7), ids)
        with self.assertRaises(ValueError):
            cache.pad(ids, 1, 7)
        with self.assertRaises(ValueError):
            cache.rows(ids, -1, 7)
        self.assertEqual(cache.pad(ids[:0], 2, 7).tolist(), [7, 7])

    def test_keeps_one_buffer_per_stream(self) -> None:
        cache = PadRows()
        ids = torch.tensor([3], dtype=torch.int64)
        first = cache.rows(ids, 2, 7, stream="stream_a")
        second = cache.rows(ids, 2, 7, stream="stream_b")
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertEqual(
            cache.rows(ids, 2, 7, stream="stream_a").data_ptr(), first.data_ptr()
        )

    def test_admits_only_plain_eager_device_rows(self) -> None:
        ids = torch.zeros(4, dtype=torch.int64)
        self.assertIsNone(admit(ids))
        self.assertIsNone(admit(torch.zeros(4, device="meta")))

        with (
            mock.patch.object(pad_rows_module, "_UNCACHED_DEVICE_TYPES", ("meta",)),
            mock.patch.object(pad_rows_module, "current_stream_key", return_value="s"),
        ):
            self.assertEqual(admit(ids), "s")
            self.assertEqual(admit(ids, False), "s")
            self.assertTrue(PadRows.cacheable(ids))
            self.assertIsNone(admit(ids, float("nan")))
            self.assertIsNone(admit(ids, "1"))
            self.assertIsNone(admit(torch.tensor(3)))
            self.assertIsNone(admit(torch.zeros(4, 64)))
            self.assertIsNone(admit(ids.to_sparse()))
            with mock.patch("torch.compiler.is_compiling", return_value=True):
                self.assertIsNone(admit(ids))
            with mock.patch("torch.jit.is_tracing", return_value=True):
                self.assertIsNone(admit(ids))
            with mock.patch.object(
                pad_rows_module, "_get_current_dispatch_mode", return_value=object()
            ):
                self.assertIsNone(admit(ids))
            with mock.patch.object(
                pad_rows_module, "_stream_is_capturing", return_value=True
            ):
                self.assertIsNone(admit(ids))
            with FakeTensorMode() as mode:
                fake = mode.from_tensor(ids)
            self.assertIsNone(admit(fake))

        with (
            mock.patch.object(pad_rows_module, "_UNCACHED_DEVICE_TYPES", ("meta",)),
            mock.patch.object(
                pad_rows_module, "current_stream_key", return_value=None
            ),
        ):
            self.assertIsNone(admit(ids))

    def test_device_queries_run_under_target_device_scope(self) -> None:
        entered = []

        @contextlib.contextmanager
        def device_scope(device):
            entered.append(device)
            yield

        fake_module = SimpleNamespace(
            device=device_scope,
            current_stream=lambda device: SimpleNamespace(stream_id=11),
            is_current_stream_capturing=mock.Mock(side_effect=RuntimeError("off")),
        )
        with mock.patch.object(torch, "cpu", fake_module):
            device = torch.device("cpu")
            self.assertEqual(
                pad_rows_module.current_stream_key(device), ("cpu", None, 11)
            )
            self.assertTrue(_stream_is_capturing(device))
        self.assertEqual(entered, [torch.device("cpu"), torch.device("cpu")])

    def test_fills_created_under_inference_mode_are_normal_tensors(self) -> None:
        cache = PadRows()
        ids = torch.tensor([3], dtype=torch.int64)
        with torch.inference_mode():
            inside = cache.rows(ids, 2, 7)
        self.assertFalse(cache.rows(ids, 2, 7).is_inference())
        self.assertEqual(inside.tolist(), [7, 7])
        self.assertEqual(cache.pad(ids, 3, 7).tolist(), [3, 7, 7])

    def test_forward_batch_pad_tensor_to_size_uses_shared_rows_when_admitted(
        self,
    ) -> None:
        fb = object.__new__(ForwardBatch)
        ids = torch.tensor([3, 4], dtype=torch.int64)

        # Equal-size tensor returns input without copying.
        self.assertIs(fb._pad_tensor_to_size(ids, 2, value=7), ids)

        # CPU fallback produces independent padded tensor without populating cache.
        cpu_padded = fb._pad_tensor_to_size(ids, 4, value=7)
        self.assertEqual(cpu_padded.tolist(), [3, 4, 7, 7])
        self.assertEqual(len(pad_rows_module.pad_rows()._fills), 0)

        # Admitted device tensors reuse one cached buffer across calls.
        with mock.patch(
            "sglang.srt.model_executor.forward_batch_info.admit_pad_rows",
            return_value=("test", 0, 1),
        ):
            first = fb._pad_tensor_to_size(ids, 5, value=7)
            second = fb._pad_tensor_to_size(ids, 3, value=7)
        self.assertEqual(first.tolist(), [3, 4, 7, 7, 7])
        self.assertEqual(second.tolist(), [3, 4, 7])
        self.assertEqual(len(pad_rows_module.pad_rows()._fills), 1)
        # Padded output owns independent storage from the shared buffer.
        first[2] = 99
        with mock.patch(
            "sglang.srt.model_executor.forward_batch_info.admit_pad_rows",
            return_value=("test", 0, 1),
        ):
            third = fb._pad_tensor_to_size(ids, 4, value=7)
        self.assertEqual(third.tolist(), [3, 4, 7, 7])


if __name__ == "__main__":
    unittest.main()
