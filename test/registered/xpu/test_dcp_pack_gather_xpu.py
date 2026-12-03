"""The PD DCP pack gather must run on real XPU memory.

copy_mla_rows_into_pack hands per-layer KV base addresses to a Triton kernel.
Level Zero / SYCL USM sets the top bit of those addresses, so building the table
as int64 raised "Overflow when unpacking long long" and PD DCP was gated off XPU
entirely (the same defect #35047 fixed elsewhere via make_ptr_table).

The shapes below are the three properties the PD DCP sender actually relies on:
per-layer KV pools, a scattered selection of owned token rows, and a source row
stride wider than the copied width (a page-strided MLA pool).
"""

from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

import unittest

import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_mla_rows_into_pack
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
class TestDcpPackGatherOnDeviceMemory(CustomTestCase):
    def _check(self, layers, rows, item_len, src_item_len):
        g = torch.Generator(device="cpu").manual_seed(0)
        pools = [
            torch.randint(
                0, 256, (rows * 4, src_item_len), dtype=torch.uint8, generator=g
            ).to("xpu")
            for _ in range(layers)
        ]
        row_indices = (
            torch.randperm(rows * 4, generator=g)[:rows].to(torch.int64).to("xpu")
        )
        pack = torch.zeros(layers * rows * item_len, dtype=torch.uint8, device="xpu")

        copy_mla_rows_into_pack(
            [p.data_ptr() for p in pools],
            row_indices,
            pack,
            [item_len] * layers,
            [src_item_len] * layers,
        )
        torch.xpu.synchronize()

        expected = torch.cat([p[row_indices][:, :item_len].reshape(-1) for p in pools])
        self.assertTrue(
            torch.equal(pack, expected),
            f"gather mismatch at layers={layers} rows={rows} "
            f"item_len={item_len} src_item_len={src_item_len}",
        )

    def test_gather_matches_an_indexing_reference(self):
        cases = [
            (1, 8, 64, 64),
            (4, 16, 128, 128),
            # Copied width narrower than the source row stride.
            (3, 7, 64, 256),
            # DeepSeek-V3 geometry: 61 layers x 576 bf16 dims.
            (61, 32, 1152, 1152),
            (2, 1, 32, 32),
        ]
        for layers, rows, item_len, src_item_len in cases:
            with self.subTest(layers=layers, rows=rows, item_len=item_len):
                self._check(layers, rows, item_len, src_item_len)

    def test_kv_pointers_really_do_set_the_top_bit(self):
        """Otherwise the test above would pass without exercising the defect."""
        ptr = torch.zeros(1024, dtype=torch.bfloat16, device="xpu").data_ptr()
        self.assertTrue(
            ptr >> 63,
            f"expected an XPU USM address with bit 63 set, got 0x{ptr:016x}",
        )
        with self.assertRaises(ValueError):
            torch.tensor([ptr], dtype=torch.int64)


if __name__ == "__main__":
    unittest.main()
