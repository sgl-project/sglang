"""Unit tests for XPU fp32-accumulated bf16 all-reduce — no GPU required."""

import os
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators.xpu_communicator import (
    xpu_all_reduce_in_place,
)
from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    arc_allreduce_graph_capture,
)
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


def _ring_sum_in_tensor_dtype(peer_values):
    """Simulate a 4-rank ring all-reduce that accumulates in the tensor's dtype."""

    def _fake_all_reduce(tensor, group=None):
        acc = tensor.clone()
        for val in peer_values:
            acc = acc + torch.full_like(acc, val)
        tensor.copy_(acc)

    return _fake_all_reduce


class TestXpuFp32AllReduce(CustomTestCase):
    def test_bf16_upcast_avoids_cancellation(self):
        group = MagicMock()
        # Rank 0 holds +200; peers hold +0.5, +0.5, -200. True sum is 1.0,
        # whereas sequential bf16 addition rounds 200 + 0.5 -> 200 and yields 0.0.
        fake_ar = _ring_sum_in_tensor_dtype([0.5, 0.5, -200.0])

        with patch("torch.distributed.all_reduce", side_effect=fake_ar):
            x = torch.full((4, 8), 200.0, dtype=torch.bfloat16)
            xpu_all_reduce_in_place(x, group)
            self.assertEqual(x.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(x, torch.ones_like(x)))

    def test_non_bf16_dtypes_are_not_upcast(self):
        group = MagicMock()
        seen_dtypes = []

        def _fake_ar(tensor, group=None):
            seen_dtypes.append(tensor.dtype)
            tensor.add_(1)

        with patch("torch.distributed.all_reduce", side_effect=_fake_ar):
            for dtype in (torch.float16, torch.float32, torch.int32):
                x = torch.zeros((2, 4), dtype=dtype)
                xpu_all_reduce_in_place(x, group)
                self.assertEqual(x.dtype, dtype)
                self.assertTrue(torch.equal(x, torch.ones_like(x)))

        self.assertEqual(seen_dtypes, [torch.float16, torch.float32, torch.int32])

    def test_arc_guard_records_fp32_nbytes_for_upcast_bf16(self):
        group = MagicMock()
        recorded_pad_bytes = []
        in_capture_body = True

        def _fake_ar(tensor, group=None):
            if not in_capture_body:
                recorded_pad_bytes.append(tensor.nbytes)

        # 2048 bf16 elems = 4096 bytes -> upcast fp32 = 8192 bytes.
        x = torch.zeros(2048, dtype=torch.bfloat16)

        # Simulate is_xpu=True on the fp32 buffer so record_arc_allreduce accepts it.
        from sglang.srt.hardware_backend.xpu.graph_runner import (
            arc_allreduce_guard as guard_mod,
        )

        orig_record = guard_mod.record_arc_allreduce

        def _record_as_xpu(grp, tensor):
            proxy = MagicMock(
                is_xpu=True, nbytes=tensor.nbytes, device=torch.device("cpu")
            )
            orig_record(grp, proxy)

        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce", side_effect=_fake_ar),
            patch(
                "sglang.srt.distributed.device_communicators.xpu_communicator.record_arc_allreduce",
                side_effect=_record_as_xpu,
            ),
        ):
            with arc_allreduce_graph_capture():
                xpu_all_reduce_in_place(x, group)
                in_capture_body = False

        # N=1 capture of an 8192-byte fp32 all-reduce -> pads [2, 8192, 2].
        self.assertEqual(recorded_pad_bytes, [2, 8192, 2])


if __name__ == "__main__":
    unittest.main()
