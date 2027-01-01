"""Eager ring write-slot coverage for the Ascend attention backend."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.ring_swa import RingRegionAllocator  # noqa: E402


class TestRingWriteSlots(CustomTestCase):
    def test_eager_write_slots_do_not_require_graph_state(self):
        regions = RingRegionAllocator(page_size=4, window=4, total_pages=16)
        base = regions.alloc(10)
        self.assertIsNotNone(base)
        regions.base_by_row[1] = base
        backend = SimpleNamespace(
            device="cpu",
            sliding_window_size=4,
            reference_lens=torch.tensor([10, 10], dtype=torch.int32),
            token_to_kv_pool=SimpleNamespace(_uocr_ring_regions=regions),
        )
        self.assertFalse(hasattr(backend, "cuda_graph_swa_out_cache_loc"))
        slots = AscendAttnBackend._ring_write_slots(backend, [1], torch.tensor([11]), 1)
        self.assertEqual(slots.dtype, torch.int64)
        self.assertEqual(slots.tolist(), [base + 10])


if __name__ == "__main__":
    unittest.main()
