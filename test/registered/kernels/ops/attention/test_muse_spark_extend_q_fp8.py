"""The Muse Spark FP8 prefill extend's per-tensor FP8 Q quantization (``quantize_q_fp8``: per-program partial
maxima reduced inside the cast kernel) against the torch expression it replaces, bitwise, and one compiled variant
of each of its kernels for every row count."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.cuda.is_available() and is_gfx95_supported(), "gfx950 only")
class TestMuseExtendQFp8(CustomTestCase):
    def test_q_fp8_matches_torch(self):
        from sglang.kernels.ops.attention.muse_extend_gfx1250 import quantize_q_fp8

        # strided rows (a view into the fused QKV rows), row counts whose partial-max count is not a power of two,
        # and the outlier that sets the scale in any one partial
        for rows in (1, 33, 1000, 16384, 20000):
            with self.subTest(rows=rows):
                qkv = torch.randn(rows, 3072, device="cuda", dtype=torch.bfloat16) * 3
                qkv[(rows * 7) // 10, 5] = 900.0
                q = qkv[:, :2048]
                out, descale = quantize_q_fp8(q, 32)
                ref_descale = (q.abs().amax().float() / 448).clamp_min(1e-12)
                torch.testing.assert_close(descale[0], ref_descale, rtol=0, atol=0)
                ref = (q.float() / ref_descale).to(torch.float8_e4m3fn)
                self.assertTrue(
                    torch.equal(
                        out.view(rows, 2048).view(torch.uint8), ref.view(torch.uint8)
                    )
                )

    def test_one_variant_for_any_row_count(self):
        from sglang.kernels.ops.attention import muse_extend_gfx1250 as mod

        kernels = (mod._q_absmax_kernel, mod._q_fp8_kernel)

        def variants():
            return [sum(len(c[0]) for c in k.device_caches.values()) for k in kernels]

        qkv = torch.randn(32768, 3072, device="cuda", dtype=torch.bfloat16)
        mod.quantize_q_fp8(qkv[:300, :2048], 32)
        compiled = variants()
        for rows in (1, 16, 33, 1000, 4096, 8192, 16384, 20000, 32768):
            mod.quantize_q_fp8(qkv[:rows, :2048], 32)
        self.assertEqual(variants(), compiled)


if __name__ == "__main__":
    unittest.main()
