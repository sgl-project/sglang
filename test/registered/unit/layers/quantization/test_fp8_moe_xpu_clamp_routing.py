"""On XPU, an FP8 MoE layer whose SwiGLU clamp has no GPT-OSS alpha runs on the
triton runner instead of sgl-kernel-xpu's fused_experts; MXFP4 experts stay native."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.quantization.fp8 as fp8
from sglang.srt.layers.moe import MoeRunnerBackend, MoeRunnerConfig

# apply() imports this lazily; importing it while sgl_kernel is faked would fail.
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput  # noqa: F401
from sglang.test.test_utils import CustomTestCase


def _config(**kwargs):
    # A layout can_use_xpu_fp8_moe accepts: bf16 params, gated SiLU, no EP.
    return MoeRunnerConfig(params_dtype=torch.bfloat16, **kwargs)


def _route_on_xpu(moe_runner_config, *, fp4_experts=False):
    """Run Fp8MoEMethod.apply as XPU does; return (native kernel called, triton runner called)."""
    method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
    method.is_fp4_expert = fp4_experts
    method.block_quant = True
    method.weight_block_size = [128, 128]
    method.use_mxfp8 = False
    method.moe_runner_config = moe_runner_config
    method.runner = MagicMock(runner_backend=MoeRunnerBackend.TRITON)
    method.get_triton_quant_info = MagicMock()
    weight_dtype = torch.int8 if fp4_experts else torch.float8_e4m3fn
    layer = SimpleNamespace(
        w13_weight=torch.zeros(1, 2, 2, dtype=weight_dtype),
        w2_weight=torch.zeros(1, 2, 2, dtype=weight_dtype),
        w13_weight_scale_inv=torch.ones(1, 1, 1),
        w2_weight_scale_inv=torch.ones(1, 1, 1),
    )
    dispatch_output = SimpleNamespace(
        hidden_states=torch.zeros(1, 2, dtype=torch.bfloat16),
        topk_output=(torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32), None),
    )
    sgl_kernel = SimpleNamespace(
        fused_experts=MagicMock(return_value=torch.zeros(1, 2))
    )
    with (
        patch.object(fp8, "_is_xpu", True),
        patch.object(fp8, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO),
        patch.dict(sys.modules, {"sgl_kernel": sgl_kernel}),
    ):
        method.apply(layer, dispatch_output)
    return sgl_kernel.fused_experts.called, method.runner.run.called


def _block_sizes_on_xpu(moe_runner_config):
    """(w13, w2) weight blocks XPU picks for a 96-wide TP shard of 128x128 blocks."""
    method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
    method.block_quant = True
    method.use_mxfp8 = False
    method.is_fp4_expert = False
    method.weight_block_size = [128, 128]
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
    # What auto resolves to on XPU.
    method._resolve_moe_runner_backend = lambda: MoeRunnerBackend.TRITON
    layer = SimpleNamespace(
        use_presharded_weights=False,
        moe_runner_config=moe_runner_config,
        moe_tp_size=8,
    )
    with (
        patch.object(fp8, "_is_xpu", True),
        patch.object(fp8, "_is_cpu", False),
        patch.object(fp8, "_is_cuda", False),
        patch.object(fp8, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO),
    ):
        return method._tp_weight_block_sizes(
            layer=layer, hidden_size=2048, intermediate_size_per_partition=96
        )


class TestFp8MoeXpuClampRouting(CustomTestCase):
    def test_clamp_without_alpha_runs_on_triton(self):
        """Ling-3.0-flash-fp8 (routed clamp 4 on its last 7 layers, no alpha) died at the
        first forward: sgl-kernel-xpu asserts that a clamp limit comes with the GPT-OSS
        alpha, and its alpha-free clamp op clamps before SiLU rather than after."""
        native, triton = _route_on_xpu(_config(gemm1_clamp_limit=4.0))
        self.assertFalse(native)
        self.assertTrue(triton)

    def test_unclamped_and_gpt_oss_layers_stay_native(self):
        for config in (
            _config(),
            _config(gemm1_alpha=1.702, gemm1_clamp_limit=7.0),
        ):
            with self.subTest(config=config):
                native, triton = _route_on_xpu(config)
                self.assertTrue(native)
                self.assertFalse(triton)

    def test_clamped_layer_refines_a_tp_shard_that_splits_blocks(self):
        """Weight creation used to decide refinement without the clamp check: it
        assumed the native kernel, kept the checkpoint's 128x128 block and rejected a
        96-wide TP shard that apply() would have sent to Triton anyway."""
        self.assertEqual(
            _block_sizes_on_xpu(_config(gemm1_clamp_limit=4.0)),
            ([32, 128], [128, 32]),
        )
        self.assertEqual(_block_sizes_on_xpu(_config()), ([128, 128], None))

    def test_clamped_mxfp4_experts_stay_native(self):
        """Ling-3.0-flash-VL-fp4 carries the same clamp on MXFP4 experts. The triton
        fallback builds FP8 quant info and cannot read MXFP4 weights, so the clamp
        check must not send MXFP4 layers there."""
        native, triton = _route_on_xpu(_config(gemm1_clamp_limit=4.0), fp4_experts=True)
        self.assertTrue(native)
        self.assertFalse(triton)


if __name__ == "__main__":
    unittest.main()
