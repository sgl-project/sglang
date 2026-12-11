"""The per-32 e4m3 activation fake-quant, bit for bit against torch's
``float8_e4m3fn`` cast. Runs on any CUDA GPU from SM80."""

import unittest

import torch

from sglang.kernels.ops.quantization.fp8_act_quant import quantize_activation
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
D = "cuda"


def ref_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """Per 32 values: e4m3 with the power-of-two scale at or above amax / 448."""
    v = x.float().unflatten(-1, (-1, 32))
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    bits = (amax * torch.tensor(1 / 448.0, dtype=torch.float32)).view(torch.int32)
    e = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    s = (e << 23).view(torch.float32)
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.flatten(-2).to(torch.bfloat16)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestActivationQuant(CustomTestCase):
    def test_against_torch(self):
        gen = torch.Generator(device=D).manual_seed(0)
        for sigma in (0, 1e-7, 1e-5, 1e-3, 0.02, 0.3, 1, 7, 300, 3e4, 1e8):
            for rows, cols in ((1, 576), (3, 1280), (65, 2048), (257, 5120)):
                x = (
                    torch.randn(rows, cols, device=D, generator=gen) * sigma
                ).bfloat16()
                self.assertTrue(
                    torch.equal(
                        bits(quantize_activation(x)), bits(ref_fake_quant(x))
                    ),
                    (sigma, rows, cols),
                )

    def test_ties_and_limits(self):
        # Every e4m3 value, every midpoint and its neighbours, at several scales.
        v = torch.arange(0, 127, dtype=torch.uint8, device=D)
        v = v.view(torch.float8_e4m3fn).float()
        pts = torch.cat([v, (v[:-1] + v[1:]) / 2])
        pts = torch.cat([pts, pts * (1 + 1 / 128), pts * (1 - 1 / 256)])
        pts = torch.cat([pts, -pts])
        for power in (-12, -3, 0, 5):
            body = torch.nn.functional.pad(pts, (0, -len(pts) % 31)).view(-1, 31)
            x = torch.cat([body, torch.full((len(body), 1), 448.0, device=D)], 1)
            x = (x.clamp(-448, 448) * 2.0**power).bfloat16()
            self.assertTrue(
                torch.equal(bits(quantize_activation(x)), bits(ref_fake_quant(x)))
            )

    def test_strided_rows_and_tiles(self):
        # A row stride other than the width, and widths for each tile choice.
        gen = torch.Generator(device=D).manual_seed(1)
        for rows, cols in ((5, 32), (5, 96), (64, 192), (65, 192), (100, 4096)):
            x = torch.randn(rows, cols + 64, device=D, generator=gen).bfloat16()
            x = x[:, 32 : 32 + cols]
            self.assertTrue(
                torch.equal(bits(quantize_activation(x)), bits(ref_fake_quant(x))),
                (rows, cols),
            )

    def test_empty(self):
        x = torch.empty(0, 256, dtype=torch.bfloat16, device=D)
        self.assertEqual(quantize_activation(x).shape, (0, 256))


if __name__ == "__main__":
    unittest.main()
