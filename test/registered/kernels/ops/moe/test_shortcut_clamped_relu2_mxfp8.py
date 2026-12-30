"""Fused clamped_relu2 + MXFP8 swizzled quant matches the unfused bf16 chain
and flashinfer.mxfp8_quantize byte for byte across padded shapes and edge values."""

import unittest

import torch

from sglang.kernels.ops.moe.shortcut import (
    can_use_clamped_relu2_mxfp8,
    fused_clamped_relu2,
    fused_clamped_relu2_mxfp8,
)
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFusedClampedRelu2Mxfp8(CustomTestCase):
    def test_byte_exact_vs_unfused_triton_and_flashinfer(self):
        try:
            import flashinfer
        except ImportError:
            flashinfer = None

        g = torch.Generator(device="cuda").manual_seed(42)
        for m in (0, 1, 3, 16, 33, 127, 128, 129, 256, 512):
            for k in (128, 160, 1792, 3584, 4096):
                with self.subTest(m=m, k=k):
                    x = (torch.randn((m, k), device="cuda", generator=g) * 5.0).to(
                        torch.bfloat16
                    )
                    q_fused, s_fused = fused_clamped_relu2_mxfp8(x, 7.0)
                    act_ref = fused_clamped_relu2(x, 7.0)
                    q_ref, s_ref = mxfp8_quantize_swizzled(act_ref)
                    self.assertTrue(
                        torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s_fused, s_ref))
                    if flashinfer is not None and m > 0:
                        q_fi, s_fi = flashinfer.mxfp8_quantize(
                            act_ref, is_sf_swizzled_layout=True
                        )
                        self.assertTrue(
                            torch.equal(
                                q_fused.view(torch.uint8), q_fi.view(torch.uint8)
                            )
                        )
                        self.assertTrue(
                            torch.equal(s_fused, s_fi.view(torch.uint8).reshape(-1))
                        )

    def test_edge_cases_byte_exact(self):
        for name, x in (
            ("zeros", torch.zeros((64, 1792), device="cuda", dtype=torch.bfloat16)),
            (
                "negatives",
                -torch.abs(torch.randn((64, 1792), device="cuda", dtype=torch.bfloat16))
                - 0.1,
            ),
            (
                "large_values",
                torch.full((64, 1792), 1e4, device="cuda", dtype=torch.bfloat16),
            ),
            (
                "mixed_sign_large",
                torch.where(
                    torch.arange(1792, device="cuda")[None, :] % 2 == 0,
                    torch.tensor(1e4, device="cuda", dtype=torch.bfloat16),
                    torch.tensor(-1e4, device="cuda", dtype=torch.bfloat16),
                )
                .expand(64, 1792)
                .contiguous(),
            ),
        ):
            with self.subTest(case=name):
                q_fused, s_fused = fused_clamped_relu2_mxfp8(x, 7.0)
                q_ref, s_ref = mxfp8_quantize_swizzled(fused_clamped_relu2(x, 7.0))
                self.assertTrue(
                    torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(s_fused, s_ref))

    def test_layout_guard(self):
        x = torch.randn((8, 1792), device="cuda", dtype=torch.bfloat16)
        self.assertTrue(can_use_clamped_relu2_mxfp8(x))
        self.assertFalse(can_use_clamped_relu2_mxfp8(x.to(torch.float16)))
        self.assertFalse(can_use_clamped_relu2_mxfp8(x[:, ::2]))
        self.assertFalse(
            can_use_clamped_relu2_mxfp8(
                torch.randn((8, 100), device="cuda", dtype=torch.bfloat16)
            )
        )


if __name__ == "__main__":
    unittest.main()
