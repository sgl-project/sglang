"""Exactness of the int_exact RMSNorm: bit-equal to the same operations in torch, with
and without a residual and the fused int8 codes, for any batch."""

import unittest

import torch

from sglang.kernels.ops.layernorm.int_exact_rmsnorm import int_exact_rmsnorm
from sglang.kernels.ops.quantization.int_exact_quant import int_exact_quant8
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _div(a, c):
    # torch divides by a Python scalar as a multiply by its reciprocal (not correctly
    # rounded); the kernels divide correctly rounded, so the reference divides by a tensor.
    return torch.div(a, torch.full_like(a, float(c)))


def _tree_sum(x):
    """Pairwise tree over the last dim, zero-padded to a power of two (element i with
    i + P / 2 first), one torch op per level so each add is rounded on its own."""
    n = x.shape[-1]
    p = 1 << (n - 1).bit_length()
    x = torch.nn.functional.pad(x, (0, p - n))
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def _rsqrt(v):
    y = (0x5F3759DF - (v.view(torch.int32) >> 1)).view(torch.float32)
    for _ in range(3):
        y = y * (1.5 - ((0.5 * v) * y) * y)
    return torch.where(
        v == float("inf"), torch.zeros_like(y), y
    )  # as the kernel's _rsqrt


def _reference(x, w, eps, residual):
    if residual is not None:
        x = (x.float() + residual.float()).to(x.dtype)
    xf = x.float()
    r = _rsqrt(_div(_tree_sum(xf * xf), x.shape[-1]) + eps)
    y = ((xf * r[:, None]) * w.float()[None, :]).to(x.dtype)
    return y, x


class TestIntExactRMSNorm(CustomTestCase):
    def test_matches_reference(self):
        torch.manual_seed(0)
        for rows, width in ((1, 4096), (5, 5120), (130, 2880), (17, 128)):
            x = torch.randn(rows, width, device="cuda").bfloat16()
            x[0, :8] = 1e30  # a row whose sum of squares overflows: rsqrt(+inf) = 0
            res = torch.randn(rows, width, device="cuda").bfloat16()
            w = (torch.rand(width, device="cuda") + 0.5).bfloat16()
            for residual in (None, res):
                y_ref, res_ref = _reference(x, w, 1e-6, residual)
                y, new_res, q, s = int_exact_rmsnorm(
                    x, w, 1e-6, residual=residual, quant=True
                )
                self.assertTrue(
                    torch.equal(y.view(torch.int16), y_ref.view(torch.int16))
                )
                if residual is not None:
                    self.assertTrue(
                        torch.equal(
                            new_res.view(torch.int16), res_ref.view(torch.int16)
                        )
                    )
                q_ref, s_ref = int_exact_quant8(y_ref)
                self.assertTrue(torch.equal(q, q_ref))
                self.assertTrue(
                    torch.equal(s.view(torch.int32), s_ref.view(torch.int32))
                )

    def test_row_does_not_depend_on_batch(self):
        torch.manual_seed(0)
        x = torch.randn(512, 4096, device="cuda").bfloat16()
        w = (torch.rand(4096, device="cuda") + 0.5).bfloat16()
        alone = int_exact_rmsnorm(x[3:4], w, 1e-6)[0]
        self.assertTrue(
            torch.equal(
                int_exact_rmsnorm(x, w, 1e-6)[0][3:4].view(torch.int16),
                alone.view(torch.int16),
            )
        )


if __name__ == "__main__":
    unittest.main()
