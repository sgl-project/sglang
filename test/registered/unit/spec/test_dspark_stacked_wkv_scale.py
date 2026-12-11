"""Stack DSpark's block-FP8 wkv scales without changing their memory layout.

The stacked weight feeds the same block-FP8 GEMM as each wkv linear, so its
scale must keep the per-linear layout: the SM120 CUTLASS kernel takes K-major
scales only, and an MN-major source must stay MN-major.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark import dspark_draft_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_BLOCK = 128
# Stacks to the 1536 x 4096 weight whose 12 x 32 scale failed on SM120.
_OUT_DIMS = (512, 512, 512)
_IN_DIM = 4096


def _block_fp8_linear(*, out_dim: int, mn_major: bool) -> SimpleNamespace:
    weight = torch.zeros(out_dim, _IN_DIM).to(torch.float8_e4m3fn)
    scale = torch.rand(out_dim // _BLOCK, _IN_DIM // _BLOCK) + 0.5
    if mn_major:
        scale = scale.t().contiguous().t()
    quant_method = SimpleNamespace(
        block_quant=True,
        w8a8_block_fp8_linear=None,
        quant_config=SimpleNamespace(weight_block_size=[_BLOCK, _BLOCK]),
    )
    return SimpleNamespace(
        weight=weight, weight_scale_inv=scale, quant_method=quant_method
    )


class TestDSparkStackedWkvScale(CustomTestCase):
    def _stack(self, *, mn_major: bool):
        linears = [_block_fp8_linear(out_dim=n, mn_major=mn_major) for n in _OUT_DIMS]
        stacked = dspark_draft_model._build_stacked_wkv_weight(wkv_linears=linears)
        expected = torch.cat([linear.weight_scale_inv for linear in linears], dim=0)
        torch.testing.assert_close(stacked.fp8_scale, expected, rtol=0, atol=0)
        return stacked.fp8_scale

    def test_k_major_scales_stay_k_major(self):
        """The CUTLASS path reads weight_scale.T and needs its stride(0) == 1;
        an MN-major stack made DeepSeek-V4 DSpark prefill fail on SM120."""
        scale = self._stack(mn_major=False)
        self.assertEqual(scale.stride(-1), 1)
        self.assertEqual(scale.T.stride(0), 1)

    def test_mn_major_scales_stay_mn_major(self):
        scale = self._stack(mn_major=True)
        self.assertEqual(scale.stride(-2), 1)


if __name__ == "__main__":
    unittest.main()
