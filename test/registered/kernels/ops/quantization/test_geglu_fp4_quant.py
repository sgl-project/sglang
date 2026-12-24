"""Unit tests for fused tanh-GeGLU + NVFP4 quantization."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-b200")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.activation import GeluAndMul
from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
    can_run_geglu_fp4_quant_fusion,
)
from sglang.test.test_utils import CustomTestCase


def _has_blackwell_fp4() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


class TestGeluTanhFp4Quant(CustomTestCase):
    @unittest.skipUnless(_has_blackwell_fp4(), "NVFP4 requires SM100+ CUDA GPU")
    def test_matches_unfused_geglu_and_flashinfer_fp4_quantize(self):
        from flashinfer import fp4_quantize

        from sglang.kernels.ops.quantization.gelu_tanh_fp4_quant import (
            gelu_tanh_and_mul_nvfp4_quant,
        )

        act_fn = GeluAndMul(approximate="tanh")
        for m in (0, 1, 4, 8, 16, 31, 32, 64, 127, 128, 129, 256):
            for k in (128, 2048, 21504):
                if m > 32 and k == 21504 and m not in (64, 128, 256):
                    continue
                torch.manual_seed(17 + m + k)
                gate_up = (
                    torch.randn(m, 2 * k, dtype=torch.bfloat16, device="cuda") * 2.0
                )
                gs = torch.tensor([1.75], dtype=torch.float32, device="cuda")

                got_fp4, got_sf = gelu_tanh_and_mul_nvfp4_quant(gate_up, gs)
                if m == 0:
                    self.assertEqual(got_fp4.shape, (0, k // 2))
                    self.assertEqual(got_sf.shape, (0, k // 16))
                    continue

                ref_act = act_fn(gate_up)
                ref_fp4, ref_sf = fp4_quantize(
                    ref_act, gs, sf_vec_size=16, is_sf_swizzled_layout=True
                )
                self.assertTrue(
                    torch.equal(got_fp4, ref_fp4),
                    f"FP4 mismatch at m={m}, k={k}",
                )
                self.assertTrue(
                    torch.equal(got_sf, ref_sf.view(torch.uint8)),
                    f"SF mismatch at m={m}, k={k}",
                )

    @unittest.skipUnless(_has_blackwell_fp4(), "NVFP4 requires SM100+ CUDA GPU")
    def test_zeros_extremes_and_cuda_graph_replay(self):
        from flashinfer import fp4_quantize

        from sglang.kernels.ops.quantization.gelu_tanh_fp4_quant import (
            gelu_tanh_and_mul_nvfp4_quant,
        )

        act_fn = GeluAndMul(approximate="tanh")
        k = 2048
        gs = torch.tensor([2.5], dtype=torch.float32, device="cuda")
        # Mix zeros, small subnormals, large negatives, and large positives
        gate_up = torch.zeros(16, 2 * k, dtype=torch.bfloat16, device="cuda")
        gate_up[1] = 1e-4
        gate_up[2] = -50.0
        gate_up[3, :k] = 15.0
        gate_up[3, k:] = -20.0
        gate_up[4] = torch.randn(2 * k, dtype=torch.bfloat16, device="cuda") * 100.0

        ref_fp4, ref_sf = fp4_quantize(
            act_fn(gate_up), gs, sf_vec_size=16, is_sf_swizzled_layout=True
        )
        got_fp4, got_sf = gelu_tanh_and_mul_nvfp4_quant(gate_up, gs)
        self.assertTrue(torch.equal(got_fp4, ref_fp4))
        self.assertTrue(torch.equal(got_sf, ref_sf.view(torch.uint8)))

        # CUDA Graph capture and replay
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_fp4, cg_sf = gelu_tanh_and_mul_nvfp4_quant(gate_up, gs)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_fp4, ref_fp4))
        self.assertTrue(torch.equal(cg_sf, ref_sf.view(torch.uint8)))

    @unittest.skipUnless(_has_blackwell_fp4(), "NVFP4 requires SM100+ CUDA GPU")
    def test_runtime_guards_skip_lora_non_bf16_and_3d(self):
        down = SimpleNamespace(
            params_dtype=torch.bfloat16,
            input_scale_inv=torch.tensor([1.0], device="cuda"),
        )
        mlp = SimpleNamespace(
            _enable_geglu_fp4_quant_fusion=True,
            _down_input_scale_inv_1d=None,
            down_proj=down,
        )
        x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
        self.assertTrue(can_run_geglu_fp4_quant_fusion(mlp, x))
        self.assertFalse(can_run_geglu_fp4_quant_fusion(mlp, x.float()))
        self.assertFalse(can_run_geglu_fp4_quant_fusion(mlp, x.unsqueeze(0)))
        self.assertFalse(can_run_geglu_fp4_quant_fusion(mlp, (x, x)))
        # LoRA-wrapped down_proj has base_layer
        down.base_layer = object()
        self.assertFalse(can_run_geglu_fp4_quant_fusion(mlp, x))


if __name__ == "__main__":
    unittest.main()
