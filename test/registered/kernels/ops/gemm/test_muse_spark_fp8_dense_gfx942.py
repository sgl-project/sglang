"""Muse Spark's dense FP8 GEMMs on gfx942: every width from ``GFX942_MIN_ROWS`` runs on hipBLASLt's row-wise FP8 GEMM.

Checked against the FP64 product of the same FP8 operands, so only the GEMM's own arithmetic is compared, at decode,
verify and prefill row counts of the TP4 shapes and the gathered Ulysses ones."""

import unittest

import torch

from sglang.kernels.ops.gemm import fp8_prefill_gemm as fg
from sglang.kernels.ops.gemm.fp8w_small_m_gemm import (
    F8,
    fp8_gemm_applies,
    quantize_weight,
)
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd")

# QKV + gate, O, pooler, unpooler at TP4; the gathered Ulysses QKV + gate and O.
_SHAPES = (
    (4608, 8192),
    (8192, 2048),
    (4096, 8192),
    (8192, 4096),
    (18432, 8192),
    (8192, 8192),
)
# Around the threshold, verify batches (8 rows per request) and prefill widths, multiples of 8 and not.
_ROWS = (17, 32, 64, 131, 256, 512, 1000, 2048)


@unittest.skipUnless(torch.cuda.is_available() and is_gfx942_supported(), "gfx942 only")
class TestMuseSparkFp8DenseGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.weights = {}
        for n, k in _SHAPES:
            w = torch.randn(n, k, device="cuda") * 0.02
            cls.weights[(n, k)] = quantize_weight(w.to(torch.bfloat16))

    @staticmethod
    def _rows(m, k):
        return fg.quantize_rows_fp8(
            torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        )

    def test_matches_fp64_product(self):
        for (n, k), weight in self.weights.items():
            wq, ws = weight
            dense = wq.double() * ws.double()[:, None]
            for m in _ROWS:
                with self.subTest(n=n, k=k, m=m):
                    xq, xs = self._rows(m, k)
                    self.assertIs(xq.dtype, F8)
                    self.assertTrue(fg.fp8_prefill_gemm_applies(xq, weight))
                    self.assertTrue(fg.on_hipblaslt(m, n, k))
                    ref = (xq.double() * xs.double()[:, None]) @ dense.T
                    out = fg.fp8_prefill_gemm(xq, xs, weight)
                    self.assertIs(out.dtype, torch.bfloat16)
                    # The BF16 rounding of the result is 2**-9 at most, 1.7e-3 as a relative norm.
                    error = (out.double() - ref).norm() / ref.norm()
                    self.assertLess(error.item(), 2.5e-3)

    def test_row_block_write_stays_in_its_block(self):
        weight = self.weights[(8192, 8192)]
        xq, xs = self._rows(1536, 8192)
        out = torch.full((1600, 8192), 3.0, device="cuda", dtype=torch.bfloat16)
        fg.fp8_prefill_gemm_into(out[32:1568], xq, xs, weight)
        self.assertTrue(torch.equal(out[32:1568], fg.fp8_prefill_gemm(xq, xs, weight)))
        self.assertTrue(bool((out[:32] == 3).all()) and bool((out[1568:] == 3).all()))

    def test_routing(self):
        weight = self.weights[(4608, 8192)]
        below, _ = self._rows(fg.GFX942_MIN_ROWS - 1, 8192)
        self.assertFalse(fg.fp8_prefill_gemm_applies(below, weight))
        # The TP8 O projection stays BF16 up to 95 rows, where FP8 does not pay.
        self.assertEqual(fg.min_rows(8192, 1024), 96)
        # The gfx950-tuned small-batch launches stay off.
        rows, _ = self._rows(64, 8192)
        self.assertFalse(fp8_gemm_applies(rows, weight))


if __name__ == "__main__":
    unittest.main()
