# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang.kernels.ops.attention.vidu_s3_rope import RotaryPhases, apply_rotary
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestViduS3Rotary(CustomTestCase):
    def test_reference_rounding_and_untouched_tail(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        widths = (8, 12, 4)
        # The transposed token/head axes exercise the packed attention view.
        x = (
            torch.randn(3, 7, 28, device="cuda", generator=generator)
            .bfloat16()
            .transpose(0, 1)
        )
        angles = torch.randn(7, sum(widths) // 2, device="cuda", generator=generator)
        phases = RotaryPhases(angles.cos(), angles.sin(), widths)
        for fused, low_precision in ((False, False), (True, False), (False, True)):
            with self.subTest(fused=fused, low_precision=low_precision):
                parts = []
                start = 0
                for width in widths:
                    end = start + width
                    own = x[..., start:end].float()
                    left, right = own.chunk(2, -1)
                    other = torch.cat((-right, left), -1)
                    cos, sin = (
                        t[:, None, start // 2 : end // 2].repeat(1, 1, 2)
                        for t in (phases.cos, phases.sin)
                    )
                    if low_precision:
                        y = (own * cos).bfloat16() + (other * sin).bfloat16()
                    elif fused:
                        y = torch.addcmul(other * sin, own, cos)
                    else:
                        y = own * cos + other * sin
                    parts.append(y.bfloat16())
                    start = end
                expected = torch.cat([*parts, x[..., start:]], -1)
                actual = apply_rotary(
                    x, phases, fused=fused, low_precision=low_precision
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
