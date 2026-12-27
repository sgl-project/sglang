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


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10,
    "NVFP4 requires SM100+ CUDA GPU",
)
class TestGeluTanhFp4Quant(CustomTestCase):
    def _check_quantized(self, gate_up, scale, actual):
        from flashinfer import fp4_quantize

        activation = GeluAndMul(approximate="tanh")(gate_up)
        fp4, scales = fp4_quantize(
            activation, scale, sf_vec_size=16, is_sf_swizzled_layout=True
        )
        self.assertTrue(torch.equal(actual[0], fp4))
        self.assertTrue(torch.equal(actual[1], scales.view(torch.uint8)))

    def test_geglu_matches_flashinfer(self):
        from sglang.kernels.ops.quantization.gelu_tanh_fp4_quant import (
            gelu_tanh_and_mul_nvfp4_quant,
        )

        scale = torch.tensor([1.75], dtype=torch.float32, device="cuda")
        for m, k in (
            (0, 128),
            (1, 128),
            (1, 21504),
            (4, 2048),
            (8, 21504),
            (16, 2048),
            (31, 128),
            (32, 21504),
            (64, 21504),
            (127, 2048),
            (128, 2048),
            (128, 21504),
            (129, 2048),
            (256, 21504),
        ):
            with self.subTest(m=m, k=k):
                torch.manual_seed(17 + m + k)
                gate_up = (
                    torch.randn(m, 2 * k, dtype=torch.bfloat16, device="cuda") * 2.0
                )
                actual = gelu_tanh_and_mul_nvfp4_quant(gate_up, scale)
                if m:
                    self._check_quantized(gate_up, scale, actual)
                else:
                    self.assertEqual(actual[0].shape, (0, k // 2))
                    self.assertEqual(actual[1].shape, (0, k // 16))

    def test_zeros_extremes_and_cuda_graph_replay(self):
        from sglang.kernels.ops.quantization.gelu_tanh_fp4_quant import (
            gelu_tanh_and_mul_nvfp4_quant,
        )

        torch.manual_seed(7)
        k = 2048
        scale = torch.tensor([2.5], dtype=torch.float32, device="cuda")
        gate_up = torch.zeros(16, 2 * k, dtype=torch.bfloat16, device="cuda")
        gate_up[1] = 1e-4
        gate_up[2] = -50.0
        gate_up[3, :k] = 15.0
        gate_up[3, k:] = -20.0
        gate_up[4].normal_().mul_(100)
        self._check_quantized(
            gate_up, scale, gelu_tanh_and_mul_nvfp4_quant(gate_up, scale)
        )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = gelu_tanh_and_mul_nvfp4_quant(gate_up, scale)
        gate_up[5:].normal_()
        graph.replay()
        self._check_quantized(gate_up, scale, captured)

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
        down.base_layer = object()
        self.assertFalse(can_run_geglu_fp4_quant_fusion(mlp, x))


if __name__ == "__main__":
    unittest.main()
