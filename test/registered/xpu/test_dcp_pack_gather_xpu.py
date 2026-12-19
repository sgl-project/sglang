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
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_mla_rows_into_pack
from sglang.srt.disaggregation.common.dcp_pack import (
    dcp_pack_buffer_bytes,
    init_dcp_pack_buffers,
)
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


@unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
class TestDcpPackBuffersAllocateOnXPU(CustomTestCase):
    """The positive half of the platform gate, on real device memory.

    The CPU-side suite asserts that an excluded device allocates nothing, which
    is what routes a sender to per-token RDMA. Nothing asserted the opposite:
    that XPU now reaches a real StagingBuffer. That is the step a decode peer
    triggers, because registering a peer with dst_dcp_size > 1 calls
    _init_dcp_pack_buffers_once, so if allocation or registration failed here
    the gate would be open with nothing behind it.
    """

    KV_ARGS = SimpleNamespace(
        kv_item_lens=[64 * 576 * 2] * 4,
        num_draft_entries=0,
        page_size=64,
        gpu_id=0,
        dsa_index_k_token_bytes=None,
    )

    def test_buffers_are_allocated_registered_and_sized(self):
        registered = []
        buffers = init_dcp_pack_buffers(
            lambda ptr, size: registered.append((ptr, size)),
            self.KV_ARGS,
            2,
            2,
            512,
            device_type="xpu",
        )
        try:
            self.assertEqual(len(buffers), 2, "asked for two queues")
            expected = dcp_pack_buffer_bytes(
                self.KV_ARGS.kv_item_lens, self.KV_ARGS.page_size, 512, 2
            )
            # Registration is what lets a peer RDMA into the buffer, so the
            # callback firing with the real pointer is part of the contract.
            self.assertEqual([size for _, size in registered], [expected] * 2)
            for buf in buffers:
                self.assertEqual(buf.get_size(), expected)
                self.assertEqual(buf.buffer.device.type, "xpu")
                self.assertTrue(
                    buf.get_ptr() >> 63,
                    f"expected a USM address with bit 63 set, got 0x{buf.get_ptr():016x}",
                )
            self.assertEqual(
                [ptr for ptr, _ in registered], [buf.get_ptr() for buf in buffers]
            )
        finally:
            buffers.clear()
            torch.xpu.empty_cache()

    def test_a_gather_into_the_allocated_buffer_round_trips(self):
        """Ties the two halves together: allocate as PD does, then pack into it."""
        buffers = init_dcp_pack_buffers(
            lambda ptr, size: None, self.KV_ARGS, 1, 2, 512, device_type="xpu"
        )
        try:
            buf = buffers[0]
            rows, item_len, layers = (
                8,
                64 * 576 * 2 // 64,
                len(self.KV_ARGS.kv_item_lens),
            )
            g = torch.Generator(device="cpu").manual_seed(1)
            pools = [
                torch.randint(
                    0, 256, (rows * 2, item_len), dtype=torch.uint8, generator=g
                ).to("xpu")
                for _ in range(layers)
            ]
            row_indices = (
                torch.randperm(rows * 2, generator=g)[:rows].to(torch.int64).to("xpu")
            )
            pack = buf.buffer.narrow(0, 0, layers * rows * item_len)
            copy_mla_rows_into_pack(
                [p.data_ptr() for p in pools],
                row_indices,
                pack,
                [item_len] * layers,
                [item_len] * layers,
            )
            torch.xpu.synchronize()
            expected = torch.cat([p[row_indices].reshape(-1) for p in pools])
            self.assertTrue(torch.equal(pack, expected))
        finally:
            buffers.clear()
            torch.xpu.empty_cache()


if __name__ == "__main__":
    unittest.main()
