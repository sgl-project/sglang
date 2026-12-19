"""CPU coverage for the triton_mxfp4 MoE runner backend: selection and plumbing."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.moe import mxfp4_triton_moe as kernel  # noqa: E402
from sglang.srt.arg_groups.choices import MOE_RUNNER_BACKEND_CHOICES  # noqa: E402
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE  # noqa: E402
from sglang.srt.layers.moe.utils import (  # noqa: E402
    MoeRunnerBackend,
    resolve_moe_runner_backend,
)
from sglang.srt.layers.quantization import fp8  # noqa: E402
from sglang.srt.layers.quantization import (  # noqa: E402
    mxfp4_triton_moe as method_module,
)
from sglang.srt.layers.quantization.mxfp4_marlin_moe import (  # noqa: E402
    Mxfp4MarlinMoEMethod,
)
from sglang.srt.layers.quantization.mxfp4_triton_moe import (  # noqa: E402
    Mxfp4TritonMoEMethod,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def select(backend, is_fp4_experts=True):
    config = fp8.Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[32, 32],
        is_fp4_experts=is_fp4_experts,
    )
    # get_quant_method only checks the layer's type on this path.
    layer = Mock(spec=FusedMoE)
    with patch.object(fp8, "get_moe_runner_backend", return_value=backend):
        return config.get_quant_method(layer, "model.layers.0.ffn.experts")


def make_method():
    return select(MoeRunnerBackend.TRITON_MXFP4)


class TestMxfp4TritonMoEMethod(CustomTestCase):
    def test_backend_name(self):
        self.assertIn("triton_mxfp4", MOE_RUNNER_BACKEND_CHOICES)
        backend = resolve_moe_runner_backend("triton_mxfp4")
        self.assertIs(backend, MoeRunnerBackend.TRITON_MXFP4)
        self.assertTrue(backend.is_triton_mxfp4())
        self.assertFalse(backend.is_triton())
        self.assertFalse(MoeRunnerBackend.TRITON.is_triton_mxfp4())
        self.assertFalse(MoeRunnerBackend.AUTO.is_triton_mxfp4())

    def test_selected_for_fp4_experts_only_when_asked(self):
        method = select(MoeRunnerBackend.TRITON_MXFP4)
        self.assertIsInstance(method, Mxfp4TritonMoEMethod)
        self.assertIsInstance(method._fp8, fp8.Fp8MoEMethod)
        self.assertEqual(method.prefix, "model.layers.0.ffn.experts")
        # FP8 experts, the default and the other backends are unchanged.
        plain = select(MoeRunnerBackend.TRITON_MXFP4, is_fp4_experts=False)
        self.assertIs(type(plain), fp8.Fp8MoEMethod)
        self.assertIs(type(select(MoeRunnerBackend.AUTO)), fp8.Fp8MoEMethod)
        self.assertIsInstance(select(MoeRunnerBackend.MARLIN), Mxfp4MarlinMoEMethod)

    def test_direct_kernel_contract(self):
        method = make_method()
        layer = torch.nn.Module()
        method.create_moe_runner(layer, SimpleNamespace(swiglu_limit=10.0))
        self.assertIsNone(method.get_moe_runner_backend(layer))
        self.assertIsNone(method.runner)
        self.assertTrue(method.fuse_routed_scaling_factor_in_topk)

    def test_create_weights_keeps_the_checkpoint_layout(self):
        method = make_method()
        layer = torch.nn.Module()
        layer.moe_tp_size = 4
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        # 576 is DeepSeek-V4.1-Flash's shard at TP4: no padding to 128.
        method.create_weights(layer, 3, 256, 576, torch.bfloat16, weight_loader=Mock())
        expected = {
            "w13_weight": ((3, 1152, 128), torch.int8),
            "w2_weight": ((3, 256, 288), torch.int8),
            "w13_weight_scale_inv": ((3, 1152, 8), torch.float8_e8m0fnu),
            "w2_weight_scale_inv": ((3, 256, 18), torch.float8_e8m0fnu),
        }
        for name, (shape, dtype) in expected.items():
            param = getattr(layer, name)
            self.assertEqual((tuple(param.shape), param.dtype), (shape, dtype), name)
        with self.assertRaises(ValueError):
            method.create_weights(
                torch.nn.Module(), 3, 256, 48, torch.bfloat16, weight_loader=Mock()
            )

    def test_packed_decode_needs_scale_codes_up_to_128(self):
        method = make_method()
        method._fp8 = Mock()
        for top, packed in ((128, True), (129, False)):
            layer = torch.nn.Module()
            codes = torch.full((2, 4, 8), 120, dtype=torch.uint8)
            layer.w13_weight_scale_inv = codes.view(torch.float8_e8m0fnu)
            codes = codes.clone()
            codes[1, 3, 7] = top
            layer.w2_weight_scale_inv = codes.view(torch.float8_e8m0fnu)
            method.process_weights_after_loading(layer)
            method._fp8.process_weights_after_loading.assert_called_with(layer)
            self.assertIs(layer.mxfp4_packed_decode, packed)

    def test_apply_passes_the_layer_and_deterministic_mode(self):
        method = make_method()
        layer = SimpleNamespace(
            w13_weight="w13",
            w13_weight_scale_inv="s13",
            w2_weight="w2",
            w2_weight_scale_inv="s2",
            num_local_experts=96,
            mxfp4_packed_decode=True,
        )
        topk = SimpleNamespace(topk_weights="route", topk_ids="ids")
        dispatch = SimpleNamespace(hidden_states="x", topk_output=topk)
        for limit, deterministic in ((10.0, True), (None, False)):
            method.create_moe_runner(layer, SimpleNamespace(swiglu_limit=limit))
            exec_ = SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=deterministic
                )
            )
            out = torch.zeros(2, 4)
            with (
                patch.object(kernel, "mxfp4_triton_moe", return_value=out) as run,
                patch.object(method_module, "get_exec", return_value=exec_),
            ):
                combined = method.apply(layer, dispatch)
            self.assertIs(combined.hidden_states, out)
            run.assert_called_once_with(
                "x",
                "w13",
                "s13",
                "w2",
                "s2",
                "route",
                "ids",
                96,
                swiglu_limit=float("inf") if limit is None else limit,
                packed=True,
                batch_invariant=deterministic,
            )


if __name__ == "__main__":
    unittest.main()
