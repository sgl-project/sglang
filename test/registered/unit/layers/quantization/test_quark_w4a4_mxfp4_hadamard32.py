"""Unit test for the Hadamard-32 rotation of the online MXFP4 GDN projections — CPU-only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    _block_hadamard32,
)
from sglang.test.test_utils import CustomTestCase


class TestBlockHadamard32(CustomTestCase):
    def test_hadamard_keeps_products(self):
        x, w = torch.randn(4, 256), torch.randn(8, 256)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)  # as in the model loader
        try:
            xh, wh = _block_hadamard32(x), _block_hadamard32(w)
        finally:
            torch.set_default_dtype(default)
        torch.testing.assert_close(xh @ wh.T, x @ w.T, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
