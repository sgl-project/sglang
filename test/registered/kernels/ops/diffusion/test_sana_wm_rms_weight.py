"""Cover the two FP32 multiplies and single BF16 store in SANA-WM RMSNorm."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.models.dits import sana_wm_components as wm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSanaWMRMSWeight(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest("CUDA required")
        self.gate = BitExactFusionGate("test", per_signature=True)
        self.addCleanup(setattr, wm, "_SANA_WM_RMS_WEIGHT", wm._SANA_WM_RMS_WEIGHT)
        wm._SANA_WM_RMS_WEIGHT = self.gate
        torch.manual_seed(42)

    @staticmethod
    def reference(x, module):
        x32 = x.float()
        inv = (x32.square().mean(-1, keepdim=True) + module.eps).rsqrt()
        return (x32 * inv * module.weight.float()).to(x.dtype)

    @torch.inference_mode()
    def test_qkv_views_and_conditioning(self):
        for tokens, parts in [(3, 3), (300, 2), (41, 1)]:
            storage = torch.randn(
                2, tokens, 2240 * parts, device="cuda", dtype=torch.bfloat16
            )
            x = storage.chunk(parts, dim=-1)[-1]
            for eps in (1e-5, 1e-6):
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(tokens=tokens, eps=eps, weight=dtype):
                        module = wm._RMSNorm(2240, eps=eps).to(
                            device="cuda", dtype=dtype
                        )
                        module.weight.copy_(torch.randn_like(module.weight))
                        with patch.object(
                            wm.diffusion_ops,
                            "apply_rms_weight_bf16",
                            wraps=wm.diffusion_ops.apply_rms_weight_bf16,
                        ) as call:
                            self.assertTrue(
                                torch.equal(module(x), self.reference(x, module))
                            )
                            call.assert_called_once()
            self.assertFalse(self.gate.disabled)

    @torch.inference_mode()
    def test_fallback_and_replay(self):
        module = wm._RMSNorm(2240).cuda().bfloat16()
        x = torch.randn(1, 7, 2240, device="cuda", dtype=torch.bfloat16)
        self.reference(x, module)
        with patch.object(
            wm.diffusion_ops,
            "apply_rms_weight_bf16",
            side_effect=AssertionError("uncaptured signature"),
        ) as kernel:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = module(x)
            graph.replay()
            self.assertTrue(torch.equal(out, self.reference(x, module)))
            kernel.assert_not_called()
        self.assertTrue(torch.equal(module(x), self.reference(x, module)))
        self.assertTrue(self.gate.verified)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = module(x)
        x.copy_(torch.randn_like(x))
        graph.replay()
        self.assertTrue(torch.equal(out, self.reference(x, module)))
        with patch.object(
            wm.diffusion_ops,
            "apply_rms_weight_bf16",
            side_effect=RuntimeError("unavailable"),
        ):
            self.assertTrue(torch.equal(module(x), self.reference(x, module)))
        self.assertTrue(self.gate.disabled)

    def test_reference_in_training_and_other_widths(self):
        for width in (2240, 2560):
            module = wm._RMSNorm(width).cuda()
            x = torch.randn(
                1, 3, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            with patch.object(
                wm.diffusion_ops,
                "apply_rms_weight_bf16",
                side_effect=AssertionError("unexpected fused call"),
            ):
                y = module(x)
                self.assertTrue(torch.equal(y, self.reference(x, module)))
                y.sum().backward()
                self.assertIsNotNone(x.grad)
                if width == 2560:
                    with torch.inference_mode():
                        self.assertTrue(
                            torch.equal(module(x), self.reference(x, module))
                        )

    @torch.inference_mode()
    def test_direct_operator_rejects_invalid_statistics(self):
        x = torch.ones(1, 3, 2240, device="cuda", dtype=torch.float32)
        weight = torch.ones(2240, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "reciprocal RMS"):
            wm.diffusion_ops.apply_rms_weight_bf16(x, x[:, 0, 0], weight)


if __name__ == "__main__":
    unittest.main()
