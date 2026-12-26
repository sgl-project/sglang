"""gfx115x KV row padding: a K/V slot stride that is a multiple of 2 KiB gets one 128 B
line of pad so rows a decode split reads together do not alias on one L2/MALL channel.
    python -m pytest test/registered/unit/mem_cache/test_gfx115_kv_row_pad.py -v
"""
import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ALLOWED = "sglang.srt.mem_cache.kv.layout.mha.gfx115_kv_row_pad_allowed"


def _spec(layer_num, head_num=4, head_dim=256, dtype=torch.bfloat16):
    return MHASubPoolSpec(
        name="full",
        layer_num=layer_num,
        head_num=head_num,
        head_dim=head_dim,
        store_dtype=dtype,
        grow_direction="down",
    )


class TestUnifiedEntryPad(CustomTestCase):
    def test_pads_a_2kib_multiple_entry(self):
        # 16 layers x (4 x 256 x 2 B) x (K + V) = 64 KiB, a 2 KiB multiple.
        with patch(_ALLOWED, return_value=True):
            self.assertEqual(_spec(16).entry_bytes(), 65536 + 128)

    def test_no_pad_when_disallowed(self):
        with patch(_ALLOWED, return_value=False):
            self.assertEqual(_spec(16).entry_bytes(), 65536)

    def test_no_pad_for_entry_that_is_not_a_2kib_multiple(self):
        with patch(_ALLOWED, return_value=True):
            # 4 x 64 x 2 B x 2 x 3 layers = 3 KiB.
            spec = _spec(3, head_dim=64)
            self.assertEqual(spec.entry_bytes(), spec.host_entry_bytes())

    def test_other_model_geometries(self):
        with patch(_ALLOWED, return_value=True):
            # 24 layers x 8 kv heads x 128 dim: 96 KiB, a 2 KiB multiple.
            self.assertEqual(_spec(24, head_num=8, head_dim=128).entry_bytes(), 98304 + 128)
            # 13 layers x 2 kv heads x 128 dim: 13 KiB, not a multiple.
            self.assertEqual(_spec(13, head_num=2, head_dim=128).entry_bytes(), 13312)

    def test_fp8_store_is_not_padded(self):
        with patch(_ALLOWED, return_value=True):
            spec = _spec(32, dtype=torch.uint8)
            self.assertEqual(spec.entry_bytes(), spec.host_entry_bytes())

    def test_padded_layout_validates_and_keeps_rows_dense(self):
        with patch(_ALLOWED, return_value=True):
            layout = _spec(16).layout()
            layout.validate()
            self.assertEqual(layout.entry_bytes, 65536 + 128)


if __name__ == "__main__":
    unittest.main()
