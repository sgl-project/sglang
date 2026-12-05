"""Verify Qwen2MoeMLP's fused FP8 input reaches the real down projection."""

import unittest
from unittest.mock import Mock

import torch

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    requant_weight_ue8m0,
)
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestQwen2MoeMlpBlockFp8FusionCuda(unittest.TestCase):
    @torch.inference_mode()
    def test_forward_matches_unfused_down_projection(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        capability = torch.cuda.get_device_capability()
        if capability not in ((9, 0), (10, 0)):
            self.skipTest("requires SM90 or SM100")
        self.assertTrue(deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM)
        sm100 = capability == (10, 0)
        self.assertEqual(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0, sm100)

        m, k, n = 32, 512, 2048
        block_size = [128, 128]
        generator = torch.Generator(device="cuda").manual_seed(7)
        gate_up = torch.randn(
            (m, 2 * k), dtype=torch.bfloat16, device="cuda", generator=generator
        )
        weight = torch.randn((n, k), device="cuda", generator=generator).to(
            torch.float8_e4m3fn
        )
        weight_scale = torch.full((n // 128, k // 128), 0.03125, device="cuda")
        if sm100:
            weight, weight_scale = requant_weight_ue8m0(
                weight, weight_scale, block_size
            )

        mlp = Qwen2MoeMLP.__new__(Qwen2MoeMLP)
        torch.nn.Module.__init__(mlp)
        mlp.gate_up_proj = Mock(return_value=(gate_up, None))
        mlp.act_fn = SiluAndMul()
        mlp._enable_silu_fp4_quant_fusion = False
        with get_parallel().override(tp_group=None):
            with torch.device("cuda"):
                mlp.down_proj = RowParallelLinear(
                    k,
                    n,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=Fp8Config(
                        is_checkpoint_fp8_serialized=True, weight_block_size=block_size
                    ),
                    parallel_group="replicated",
                )
            mlp.down_proj.weight.data = weight
            mlp.down_proj.weight_scale_inv.data = weight_scale
            mlp.down_proj.quant_method.w8a8_block_fp8_linear = (
                deepgemm_w8a8_block_fp8_linear_with_fallback
            )

            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
            seen = []
            with mlp.down_proj.register_forward_pre_hook(
                lambda _module, args: seen.append(args[0])
            ):
                actual = mlp(gate_up)

        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0], tuple)
        quantized, scales = seen[0]
        self.assertEqual(quantized.dtype, torch.float8_e4m3fn)
        self.assertEqual(scales.dtype, torch.int32 if sm100 else torch.float32)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
