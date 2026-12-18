"""inkling2_fp8_rows: packed FP8 rows round trip against a torch reference of the same format (bitwise)."""

import unittest

import torch

from sglang.kernels.ops.quantization.inkling2_fp8_rows import (
    FP8_MAX,
    GROUP,
    dequantize_rows,
    packed_row_bytes,
    quantize_rows,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


def _reference(x):
    h = x.shape[-1]
    g = x.float().view(*x.shape[:-1], h // GROUP, GROUP)
    amax = g.abs().amax(-1)
    # tensor / tensor is an IEEE division; tensor / python-scalar multiplies by the reciprocal on GPU
    scale = torch.clamp(amax / torch.full_like(amax, FP8_MAX), min=1e-12)
    q = (g / scale[..., None]).to(torch.float8_e4m3fn)
    packed = torch.cat(
        [
            q.view(torch.uint8).view(*x.shape[:-1], h),
            scale.contiguous().view(torch.uint8),
        ],
        -1,
    )
    deq = (q.float() * scale[..., None]).view(*x.shape).bfloat16()
    return packed, deq


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "ROCm GPU test")
class TestInkling2Fp8Rows(unittest.TestCase):
    def test_round_trip(self):
        torch.manual_seed(0)
        for shape in ((1, 4608), (3, 2048, 4608), (7, 512), (0, 4608), (64, 4608)):
            x = torch.randn(shape, device="cuda") * (
                1 + 0.1 * torch.randn(shape[-1], device="cuda")
            )
            if x.numel():
                x[..., :3] *= 50  # outlier channels in one group
                x[..., 128:256] = 0  # an all-zero group
                x[..., 256:384] *= (
                    1e-4  # values far below the group amax: e4m3 subnormals after scaling
                )
                x[..., 384] = (
                    1e3  # one huge value per row, the rest of its group subnormal
                )
            x = x.bfloat16().contiguous()
            packed = quantize_rows(x)
            self.assertEqual(packed.shape[-1], packed_row_bytes(shape[-1]))
            y = dequantize_rows(packed, shape[-1])
            ref_packed, ref_y = _reference(x)
            self.assertTrue(torch.equal(packed, ref_packed), shape)
            self.assertTrue(torch.equal(y, ref_y), shape)
            if x.numel():
                rel = ((y.float() - x.float()).norm() / x.float().norm()).item()
                self.assertLess(rel, 3e-2)


if __name__ == "__main__":
    unittest.main()
