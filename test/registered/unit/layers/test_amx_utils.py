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
                self.w_kc.weight_loader = "preserved"

        def prepack(weight, scales, block_size):
            self.assertEqual(tuple(weight.shape), (2, 64, 256))
            self.assertEqual(scales.item(), 0.25)
            self.assertEqual(block_size, [])
            return (
                torch.full(
                    (2, 2, 2, 128, 32),
                    float(weight[0, 0, 0]),
                    dtype=torch.float8_e4m3fn,
                ),
                torch.full((2, 2, 1, 32), scales.item(), dtype=torch.float32),
            )

        module = Module()
        with (
            patch("sglang.srt.layers.amx_utils.cpu_has_amx_support", return_value=True),
            patch(
                "torch.ops.sgl_kernel.fp8_linear_prepack_cpu",
                side_effect=prepack,
                create=True,
            ),
        ):
            PackWeightMethod(
                weight_names=["w_kc", "w_vc"],
                transpose_dims=[[1, 2], [1, 2]],
            ).process_weights_after_loading(module)

        self.assertEqual(tuple(module.w_kc.shape), (2, 2, 2, 128, 32))
        self.assertEqual(tuple(module.w_vc.shape), (2, 2, 2, 128, 32))
        self.assertEqual(tuple(module.w_kc_scale.shape), (2, 2, 1, 32))
        self.assertTrue(torch.all(module.w_kc == 1))
        self.assertTrue(torch.all(module.w_vc == 2))
        self.assertEqual(module.w_kc.weight_loader, "preserved")
        self.assertTrue(module.use_intel_amx_backend)

    def test_fp8_mla_fallbacks(self):
        for has_amx in (False, True):
            with self.subTest(has_amx=has_amx):
                module = nn.Module()
                module.w_kc = nn.Parameter(
                    torch.ones(2, 256, 64, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                module.w_kc.weight_loader = "preserved"
                module.w_scale = torch.tensor(0.25)

                def fallback(weight, scales, block_size):
                    return weight.clone(), scales

                with (
                    patch(
                        "sglang.srt.layers.amx_utils.cpu_has_amx_support",
                        return_value=has_amx,
                    ),
                    patch(
                        "torch.ops.sgl_kernel.fp8_linear_prepack_cpu",
                        side_effect=fallback,
                        create=True,
                    ) as prepack,
                ):
                    PackWeightMethod(
                        weight_names=["w_kc"], transpose_dims=[[1, 2]]
                    ).process_weights_after_loading(module)

                self.assertEqual(tuple(module.w_kc.shape), (2, 64, 256))
                self.assertEqual(module.w_kc.weight_loader, "preserved")
                self.assertFalse(hasattr(module, "w_kc_scale"))
                self.assertEqual(prepack.call_count, int(has_amx))
                self.assertEqual(module.use_intel_amx_backend, has_amx)

    def test_unsupported_later_weight_does_not_partially_pack(self):
        module = nn.Module()
        module.w_kc = nn.Parameter(
            torch.ones(2, 256, 64, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        module.w_vc = nn.Parameter(
            torch.ones(2, 256, 63, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        module.w_scale = torch.tensor(0.25)
        with (
            patch("sglang.srt.layers.amx_utils.cpu_has_amx_support", return_value=True),
            patch(
                "torch.ops.sgl_kernel.fp8_linear_prepack_cpu", create=True
            ) as prepack,
        ):
            PackWeightMethod(
                weight_names=["w_kc", "w_vc"],
                transpose_dims=[[1, 2], [1, 2]],
            ).process_weights_after_loading(module)

        self.assertFalse(module.use_intel_amx_backend)
        self.assertEqual(tuple(module.w_kc.shape), (2, 256, 64))
        prepack.assert_not_called()


if __name__ == "__main__":
    unittest.main()
