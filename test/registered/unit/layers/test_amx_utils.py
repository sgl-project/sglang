import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPackWeightMethod(CustomTestCase):
    def test_fp8_mla_weights_choose_packing_from_layout(self):
        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                self.w_kc = nn.Parameter(
                    torch.ones(2, 256, 64, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                self.w_vc = nn.Parameter(
                    torch.full((2, 256, 64), 2, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                self.w_scale = torch.tensor(0.25)

        def prepack(weight, scales, block_size):
            self.assertEqual(tuple(weight.shape), (64, 256))
            self.assertEqual(tuple(scales.shape), (64, 2))
            torch.testing.assert_close(scales, torch.full((64, 2), 0.25))
            self.assertEqual(block_size, [1, 128])
            return (
                torch.full(
                    (2, 2, 128, 32),
                    float(weight[0, 0]),
                    dtype=torch.float8_e4m3fn,
                ),
                torch.ones(2, 2, 32, dtype=torch.float32),
            )

        module = Module()
        with patch(
            "sglang.kernels.ops.quantization.fp8_linear_prepack_cpu",
            side_effect=prepack,
        ):
            PackWeightMethod(
                weight_names=["w_kc", "w_vc"],
                transpose_dims=[[1, 2], [1, 2]],
            ).process_weights_after_loading(module)

        self.assertEqual(tuple(module.w_kc.shape), (2, 2, 2, 128, 32))
        self.assertEqual(tuple(module.w_vc.shape), (2, 2, 2, 128, 32))
        self.assertEqual(tuple(module.w_kc_scale.shape), (2, 2, 2, 32))
        self.assertTrue(torch.all(module.w_kc == 1))
        self.assertTrue(torch.all(module.w_vc == 2))
        self.assertTrue(module.use_intel_amx_backend)


if __name__ == "__main__":
    unittest.main()
