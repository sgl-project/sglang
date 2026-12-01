"""Hopper prefill WoA must not change numerics with the local group count."""

import unittest

import torch

from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.cuda is not None,
    "Requires CUDA",
)
class TestWoAPrefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not get_platform().is_sm90:
            raise unittest.SkipTest("Requires Hopper")
        from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul

        cls.matmul = staticmethod(_apply_wo_a_bf16_matmul)

    def test_tp4_matches_tp8_on_identical_group_inputs(self):
        """A grouped cuBLAS contraction can round differently from single groups."""
        torch.manual_seed(0)
        weight = torch.randn(2, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
        for strided in (False, True):
            with self.subTest(strided=strided):
                x = torch.randn(
                    128,
                    4 if strided else 2,
                    4096,
                    device="cuda",
                    dtype=torch.bfloat16,
                )[:, :2]
                tp4 = self.matmul(
                    x, weight, is_decode=False, is_prefill=True, fast_path=True
                )
                tp8 = torch.cat(
                    [
                        self.matmul(
                            x[:, g : g + 1].contiguous(),
                            weight[g : g + 1],
                            is_decode=False,
                            is_prefill=True,
                            fast_path=True,
                        )
                        for g in range(2)
                    ],
                    dim=1,
                )
                self.assertEqual(tp4.dtype, torch.bfloat16)
                self.assertEqual(tp4.shape, (128, 2, 1024))
                torch.testing.assert_close(tp4, tp8, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
