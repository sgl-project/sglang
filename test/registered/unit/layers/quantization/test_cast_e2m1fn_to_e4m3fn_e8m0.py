import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.quantization.fp8 import (  # noqa: E402
    cast_e2m1fn_to_e4m3fn,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestCastE2M1ToE4M3(CustomTestCase):
    def test_e8m0_floor_and_normal_tiles(self):
        # Two rows of blocks and four columns, each with a different scale.
        codes = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 127]], dtype=torch.uint8)
        scales = codes.repeat_interleave(128, 0).repeat_interleave(4, 1)
        scales = scales.view(torch.float8_e8m0fnu)
        packed = torch.full((256, 256), 0x33, dtype=torch.int8)  # two +1.5s
        expected = 1.5 * scales.float().repeat_interleave(32, 1)
        for scale in (scales, scales.float()):
            values, blocks = cast_e2m1fn_to_e4m3fn(packed, scale)
            expanded = (
                blocks.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
            )
            torch.testing.assert_close(
                values.float() * expanded, expected, rtol=0, atol=0
            )

    def test_zero_scale_tile(self):
        packed = torch.zeros((128, 64), dtype=torch.int8)
        values, blocks = cast_e2m1fn_to_e4m3fn(packed, torch.zeros(128, 4))
        self.assertEqual(values.float().abs().max().item(), 0.0)
        self.assertEqual(blocks.float().item(), 2.0**-127)

    def test_e8m0_nan_scale(self):
        packed = torch.full((128, 64), 0x33, dtype=torch.int8)
        scales = torch.full((128, 4), 127, dtype=torch.uint8)
        scales[0, 0] = 0xFF
        _, blocks = cast_e2m1fn_to_e4m3fn(packed, scales.view(torch.float8_e8m0fnu))
        self.assertTrue(torch.isnan(blocks.float()).item())


if __name__ == "__main__":
    unittest.main()
