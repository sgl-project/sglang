"""Edge-case regression tests for DeepSeek-V4 main KV store Triton kernel."""

import unittest

import torch

from sglang.kernels.ops.kvcache.dsv4_main_kv_store import (
    NopeFp8RopeBf16Pack,
    _set_k_and_s_triton,
    fp8_dtype,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _page_bytes(page_size: int) -> int:
    return ((page_size * 584 + 575) // 576) * 576


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDsv4MainKvStoreEdgeCases(CustomTestCase):
    def test_negative_sentinel_loc_skipped_without_oob(self):
        page_size = 16
        bpp = _page_bytes(page_size)
        backing = torch.full((6, bpp), 0x5A, dtype=torch.uint8, device="cuda")
        buf = backing[2:4]

        loc = torch.tensor([-1, 3, -42, 18], dtype=torch.int32, device="cuda")
        k_nope = (
            torch.randn((4, 448), dtype=torch.bfloat16, device="cuda")
            .clamp(-16, 16)
            .to(fp8_dtype)
        )
        k_rope = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
        scale = torch.randint(110, 140, (4, 7), dtype=torch.uint8, device="cuda")

        _set_k_and_s_triton(
            buf, loc, NopeFp8RopeBf16Pack(k_nope, k_rope, scale), page_size
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.all(backing[:2] == 0x5A).item())
        self.assertTrue(torch.all(backing[4:] == 0x5A).item())

        for row_idx, slot_val in ((1, 3), (3, 18)):
            page = slot_val // page_size
            slot = slot_val % page_size
            got_nope = buf[page, slot * 576 : slot * 576 + 448].view(fp8_dtype)
            got_rope = buf[page, slot * 576 + 448 : slot * 576 + 576].view(
                torch.bfloat16
            )
            s_base = page_size * 576 + slot * 8
            got_scale = buf[page, s_base : s_base + 7]
            self.assertTrue(
                torch.equal(
                    got_nope.view(torch.uint8), k_nope[row_idx].view(torch.uint8)
                )
            )
            self.assertTrue(torch.equal(got_rope, k_rope[row_idx]))
            self.assertTrue(torch.equal(got_scale, scale[row_idx]))

    def test_strided_inputs_and_strided_loc(self):
        page_size = 16
        bpp = _page_bytes(page_size)
        buf = torch.zeros((4, bpp), dtype=torch.uint8, device="cuda")

        loc_backing = torch.tensor(
            [2, 99, 19, 88, 37, 77], dtype=torch.int32, device="cuda"
        )
        loc = loc_backing[::2]
        nope_backing = (
            torch.randn((3, 512), dtype=torch.bfloat16, device="cuda")
            .clamp(-16, 16)
            .to(fp8_dtype)
        )
        k_nope = nope_backing[:, :448]
        rope_backing = torch.randn((3, 96), dtype=torch.bfloat16, device="cuda")
        k_rope = rope_backing[:, :64]
        scale_backing = torch.randint(
            100, 150, (3, 16), dtype=torch.uint8, device="cuda"
        )
        scale = scale_backing[:, :7]

        _set_k_and_s_triton(
            buf, loc, NopeFp8RopeBf16Pack(k_nope, k_rope, scale), page_size
        )
        torch.cuda.synchronize()

        for row_idx, slot_val in enumerate((2, 19, 37)):
            page = slot_val // page_size
            slot = slot_val % page_size
            got_nope = buf[page, slot * 576 : slot * 576 + 448].view(fp8_dtype)
            got_rope = buf[page, slot * 576 + 448 : slot * 576 + 576].view(
                torch.bfloat16
            )
            s_base = page_size * 576 + slot * 8
            got_scale = buf[page, s_base : s_base + 7]
            self.assertTrue(
                torch.equal(
                    got_nope.view(torch.uint8),
                    k_nope[row_idx].contiguous().view(torch.uint8),
                )
            )
            self.assertTrue(torch.equal(got_rope, k_rope[row_idx].contiguous()))
            self.assertTrue(torch.equal(got_scale, scale[row_idx].contiguous()))

    def test_empty_batch_is_noop(self):
        page_size = 16
        bpp = _page_bytes(page_size)
        buf = torch.full((2, bpp), 0x3C, dtype=torch.uint8, device="cuda")
        loc = torch.empty((0,), dtype=torch.int32, device="cuda")
        k_nope = torch.empty((0, 448), dtype=fp8_dtype, device="cuda")
        k_rope = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
        scale = torch.empty((0, 7), dtype=torch.uint8, device="cuda")

        _set_k_and_s_triton(
            buf, loc, NopeFp8RopeBf16Pack(k_nope, k_rope, scale), page_size
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(buf == 0x3C).item())

    def test_validation_rejects_bad_page_size_and_buf(self):
        page_size = 16
        bpp = _page_bytes(page_size)
        loc = torch.zeros((1,), dtype=torch.int32, device="cuda")
        pack = NopeFp8RopeBf16Pack(
            torch.zeros((1, 448), dtype=torch.uint8, device="cuda").view(fp8_dtype),
            torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.zeros((1, 7), dtype=torch.uint8, device="cuda"),
        )
        buf_ok = torch.zeros((2, bpp), dtype=torch.uint8, device="cuda")
        with self.assertRaises(ValueError):
            _set_k_and_s_triton(buf_ok, loc, pack, 0)
        buf_odd = torch.zeros((2, bpp + 1), dtype=torch.uint8, device="cuda")
        with self.assertRaises(ValueError):
            _set_k_and_s_triton(buf_odd, loc, pack, page_size)
        buf_small = torch.zeros((2, 576), dtype=torch.uint8, device="cuda")
        with self.assertRaises(ValueError):
            _set_k_and_s_triton(buf_small, loc, pack, page_size)

    def test_int64_offsets_above_int32_max(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 4 * 1024**3:
            self.skipTest("Requires >= 4 GiB free GPU memory")

        page_size = 256
        bpp = _page_bytes(page_size)
        num_pages = 15000  # 15000 * 149760 = 2,246,400,000 bytes > 2^31
        buf = torch.zeros((num_pages, bpp), dtype=torch.uint8, device="cuda")
        target_page = num_pages - 1
        target_slot = 7
        loc = torch.tensor(
            [target_page * page_size + target_slot], dtype=torch.int32, device="cuda"
        )
        k_nope = torch.full((1, 448), 1.5, dtype=torch.bfloat16, device="cuda").to(
            fp8_dtype
        )
        k_rope = torch.full((1, 64), 2.25, dtype=torch.bfloat16, device="cuda")
        scale = torch.full((1, 7), 127, dtype=torch.uint8, device="cuda")

        _set_k_and_s_triton(
            buf, loc, NopeFp8RopeBf16Pack(k_nope, k_rope, scale), page_size
        )
        torch.cuda.synchronize()

        row_base = target_slot * 576
        got_nope = buf[target_page, row_base : row_base + 448].view(fp8_dtype)
        got_rope = buf[target_page, row_base + 448 : row_base + 576].view(
            torch.bfloat16
        )
        s_base = page_size * 576 + target_slot * 8
        got_scale = buf[target_page, s_base : s_base + 7]
        self.assertTrue(
            torch.equal(got_nope.view(torch.uint8), k_nope[0].view(torch.uint8))
        )
        self.assertTrue(torch.equal(got_rope, k_rope[0]))
        self.assertTrue(torch.equal(got_scale, scale[0]))


if __name__ == "__main__":
    unittest.main()
