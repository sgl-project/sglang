"""The Muse Spark prefill FP8 GEMMs at the row counts that run on hipBLASLt's row-wise FP8 GEMM (gfx950) against
aiter's CK a8w8 GEMM they replace there: same FP8 operands and FP32 accumulation in another K order, so the BF16
outputs may differ by one rounding; the row-block write of the pipelined Ulysses O projection must stay inside its
block."""

import unittest

import torch

from sglang.kernels.ops.gemm import fp8_prefill_gemm as fg
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _ck(xq, xs, weight):
    from aiter import gemm_a8w8_CK

    wq, ws = weight
    return gemm_a8w8_CK(
        xq, wq, xs.view(-1, 1), ws.view(-1, 1), bias=None, dtype=torch.bfloat16
    )


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """One BF16 ulp at |x| (the spacing above the value's binade)."""
    e = torch.frexp(x.float().abs().clamp_min(2.0**-126))[1]
    return torch.ldexp(torch.ones_like(x, dtype=torch.float32), e - 8)


@unittest.skipUnless(torch.cuda.is_available() and is_gfx95_supported(), "gfx950 only")
class TestPrefillFp8Hipblaslt(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.weights = {
            shape: fg.quantize_rows_fp8(
                torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
            )
            for shape in fg.HIPBLASLT_ROWS
        }

    def test_matches_ck_at_every_hipblaslt_width(self):
        # Each routed (N, K, M) against CK on the same FP8 operands: at most one BF16 rounding apart, and on all
        # but a handful of elements bitwise equal (the K order differs, the FP32 sums nearly never cross a
        # rounding boundary).
        fg.warm_hipblaslt_widths(list(self.weights.values()))
        for (n, k), rows in fg.HIPBLASLT_ROWS.items():
            weight = self.weights[(n, k)]
            for m in sorted(rows):
                with self.subTest(n=n, k=k, m=m):
                    self.assertTrue(fg.on_hipblaslt(m, n, k))
                    xq, xs = fg.quantize_rows_fp8(
                        torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                    )
                    out = fg.fp8_prefill_gemm(xq, xs, weight, hipblaslt=True)
                    ref = _ck(xq, xs, weight)
                    diff = (out.float() - ref.float()).abs()
                    self.assertTrue(bool((diff <= _bf16_ulp(ref)).all()))
                    self.assertLessEqual(int((diff > 0).sum()), out.numel() // 10**5)

    def test_row_block_write_stays_in_its_block(self):
        # The pipelined Ulysses O projection writes each chunk into result[lo:hi]: on both routes the rows
        # outside the block keep their bytes and the block equals the standalone GEMM.
        n, k = 8192, 8192
        weight = self.weights[(n, k)]
        for m, routed in ((1024, True), (2048, False)):
            with self.subTest(m=m):
                self.assertEqual(fg.on_hipblaslt(m, n, k), routed)
                xq, xs = fg.quantize_rows_fp8(
                    torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                )
                result = torch.full(
                    (m + 64, n), 3.0, device="cuda", dtype=torch.bfloat16
                )
                fg.fp8_prefill_gemm_into(
                    result[32 : 32 + m], xq, xs, weight, hipblaslt=True
                )
                torch.testing.assert_close(
                    result[32 : 32 + m],
                    fg.fp8_prefill_gemm(xq, xs, weight, hipblaslt=True),
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(bool((result[:32] == 3).all()))
                self.assertTrue(bool((result[32 + m :] == 3).all()))


if __name__ == "__main__":
    unittest.main()
