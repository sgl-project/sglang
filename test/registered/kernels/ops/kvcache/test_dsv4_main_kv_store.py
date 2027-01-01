import unittest

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_main_kv_store import (
    NopeFp8RopeBf16Pack,
    _set_k_and_s_triton,
    fp8_dtype,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.k_cache_reference import set_k_and_s_torch
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

PAGE_SIZE = 256
PAGE_BYTES = KVLayout.V4.page_bytes(PAGE_SIZE)


def _inputs(n):
    return (
        torch.randn(n, 448, device="cuda").to(fp8_dtype),
        torch.randn(n, 64, device="cuda", dtype=torch.bfloat16),
        torch.randint(1, 255, (n, 7), device="cuda", dtype=torch.uint8),
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestDSV4MainKVStore(CustomTestCase):
    def test_int32_location_past_2gib(self):
        """An int32 slot must address all three fields beyond the 2 GiB boundary."""
        page = 2**31 // PAGE_BYTES + 1
        buf = torch.empty((page + 1, PAGE_BYTES), device="cuda", dtype=torch.uint8)
        buf[-1].fill_(0xA5)
        expected = buf[-1:].clone()
        pack = NopeFp8RopeBf16Pack(*_inputs(1))
        loc = torch.tensor([page * PAGE_SIZE + 7], device="cuda", dtype=torch.int32)

        set_k_and_s_torch(expected, loc % PAGE_SIZE, pack, PAGE_SIZE)
        _set_k_and_s_triton(buf, loc, pack, PAGE_SIZE)
        torch.testing.assert_close(buf[-1:], expected)

    def test_negative_location(self):
        """Padding slots must leave both the cache and its prefix untouched."""
        backing = torch.full((2, PAGE_BYTES), 0xA5, device="cuda", dtype=torch.uint8)
        expected = backing.clone()
        loc = torch.tensor([-1, 0], device="cuda", dtype=torch.int32)
        inputs = _inputs(2)
        valid = NopeFp8RopeBf16Pack(*(x[1:] for x in inputs))
        set_k_and_s_torch(expected[1:], loc[1:], valid, PAGE_SIZE)

        _set_k_and_s_triton(backing[1:], loc, NopeFp8RopeBf16Pack(*inputs), PAGE_SIZE)
        torch.testing.assert_close(backing, expected)

    def test_strided_inputs(self):
        """Sliced locations and input rows must match packed writes across pages."""
        loc = torch.tensor([PAGE_SIZE - 1, 1, PAGE_SIZE, 2, 0], device="cuda")[::2]
        nope, rope, scale = _inputs(5)
        # The row stride fits int32, but the third FP8 row starts at 2 GiB.
        wide_nope = torch.empty_strided(
            (3, 448), (1 << 30, 1), device="cuda", dtype=fp8_dtype
        )
        wide_nope.copy_(nope[::2])
        pack = NopeFp8RopeBf16Pack(wide_nope, rope[::2], scale[::2])
        buf = torch.zeros((2, PAGE_BYTES), device="cuda", dtype=torch.uint8)
        expected = buf.clone()
        packed = NopeFp8RopeBf16Pack(
            *(x[::2].contiguous() for x in (nope, rope, scale))
        )
        set_k_and_s_torch(expected, loc.contiguous(), packed, PAGE_SIZE)

        _set_k_and_s_triton(buf, loc, pack, PAGE_SIZE)
        torch.testing.assert_close(buf, expected)

    def test_empty_batch(self):
        """An empty batch validates the page layout and leaves the cache untouched."""
        loc = torch.empty(0, device="cuda", dtype=torch.int32)
        pack = NopeFp8RopeBf16Pack(*_inputs(0))
        buf = torch.zeros((1, PAGE_BYTES), device="cuda", dtype=torch.uint8)
        _set_k_and_s_triton(buf, loc, pack, PAGE_SIZE)
        self.assertEqual(buf.count_nonzero().item(), 0)

        min_bytes = PAGE_SIZE * KVLayout.V4.bytes_per_token
        for size, width in [
            (0, PAGE_BYTES),
            (PAGE_SIZE, min_bytes + 1),
            (PAGE_SIZE, min_bytes - 2),
        ]:
            with (
                self.subTest(size=size, width=width),
                self.assertRaises(AssertionError),
            ):
                _set_k_and_s_triton(buf[:, :width], loc, pack, size)


if __name__ == "__main__":
    unittest.main()
