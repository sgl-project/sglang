from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import unittest

import torch
from torch import nn

from sglang.srt.models.ernie55_dspark import _Ernie5_5DSparkWeightLoader
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_BLOCK = 128


class TestErnie5_5DSparkMainProjLoad(CustomTestCase):
    def test_bf16_feature_projection_is_quantized_into_the_fp8_main_proj(self):
        rows, cols = 2 * _BLOCK, 3 * _BLOCK
        loader = _Ernie5_5DSparkWeightLoader.__new__(_Ernie5_5DSparkWeightLoader)
        loader.loaded = set()
        loader.params = {
            "stages.0.main_proj.weight": nn.Parameter(
                torch.empty(rows, cols, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            "stages.0.main_proj.weight_scale_inv": nn.Parameter(
                torch.empty(rows // _BLOCK, cols // _BLOCK), requires_grad=False
            ),
        }
        torch.manual_seed(0)
        weight = torch.randn(rows, cols, dtype=torch.bfloat16)
        weight[:_BLOCK, :_BLOCK] *= 1000

        loader.load("model.mtp.feature_projection.weight", weight)

        self.assertEqual(loader.loaded, set(loader.params))
        scale = loader.params["stages.0.main_proj.weight_scale_inv"].data
        dequantized = loader.params["stages.0.main_proj.weight"].data.float() * (
            scale.repeat_interleave(_BLOCK, 0).repeat_interleave(_BLOCK, 1)
        )
        blocks = (rows // _BLOCK, _BLOCK, cols // _BLOCK, _BLOCK)
        block_amax = weight.float().abs().view(blocks).amax(dim=(1, 3))
        error = (dequantized - weight.float()).abs().view(blocks).amax(dim=(1, 3))
        # e4m3 keeps 3 mantissa bits: at most 1/16 of the block's largest value.
        self.assertTrue(bool((error <= block_amax / 16).all()), error / block_amax)


if __name__ == "__main__":
    unittest.main()
