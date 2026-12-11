"""Hopper prefill WoA must not change numerics with the local group count."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")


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

    @envs.SGLANG_ENABLE_DSV41_WOA_TP_ALIGNMENT.override(True)
    def test_tp4_matches_tp8_on_identical_group_inputs(self):
        """Changing the local group count must preserve each group's arithmetic."""
        torch.manual_seed(0)
        weight = torch.randn(2, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
        for rows in (128, 129, 4096):
            for strided in (False, True):
                with self.subTest(rows=rows, strided=strided):
                    x = torch.randn(
                        rows,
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
                    self.assertEqual(tp4.shape, (rows, 2, 1024))
                    self.assertTrue(tp4.is_contiguous())
                    torch.testing.assert_close(tp4, tp8, rtol=0, atol=0)

    def test_disabled_or_unset_matches_native_prefill(self):
        """Opting out must preserve the original einsum output exactly."""
        torch.manual_seed(2)
        for groups in (1, 2):
            x = torch.randn(128, groups, 4096, device="cuda", dtype=torch.bfloat16)
            weight = (
                torch.randn(groups, 1024, 4096, device="cuda", dtype=torch.bfloat16)
                * 0.02
            )
            expected = torch.einsum("tgd,grd->tgr", x, weight)
            for unset in (False, True):
                with self.subTest(groups=groups, unset=unset):
                    with envs.SGLANG_ENABLE_DSV41_WOA_TP_ALIGNMENT.override(False):
                        if unset:
                            envs.SGLANG_ENABLE_DSV41_WOA_TP_ALIGNMENT.clear()
                            self.assertFalse(
                                envs.SGLANG_ENABLE_DSV41_WOA_TP_ALIGNMENT.is_set()
                            )
                        self.assertFalse(
                            envs.SGLANG_ENABLE_DSV41_WOA_TP_ALIGNMENT.get()
                        )
                        actual = self.matmul(
                            x, weight, is_decode=False, is_prefill=True, fast_path=True
                        )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_matches_fp64_reference(self):
        """Independent dot products catch a consistently wrong group indexing."""
        from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_prefill

        torch.manual_seed(1)
        x = torch.randn(128, 2, 4096, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(2, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
        actual = wo_a_bf16_prefill(x, weight)
        expected = torch.stack(
            [x[:4, g].double() @ weight[g, :32].double().T for g in range(2)],
            dim=1,
        )
        torch.testing.assert_close(
            actual[:4, :, :32].double(), expected, rtol=0.004, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
