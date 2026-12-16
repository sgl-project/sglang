import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.choices import QUANTIZATION_CHOICES
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
    quantize_moe_expert_weight_channelwise,
)
from sglang.srt.layers.quantization.w8a8_int8 import ExpertsInt8Config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _exec_context(*, eplb=False, paged=False):
    return SimpleNamespace(
        moe=SimpleNamespace(enable_eplb=eplb, enable_paged_experts=paged)
    )


class ExpertsInt8OnlineQuantTest(CustomTestCase):
    def test_channelwise_reference_and_zero_rows(self):
        weight = torch.tensor(
            [
                [
                    [0.0, 0.5, -1.0, 2.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [-3.0, 1.5, 0.25, -0.5],
                ]
            ],
            dtype=torch.bfloat16,
        )
        q, scale = quantize_moe_expert_weight_channelwise(weight)
        w = weight.float()
        expected_scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
        expected_q = torch.round(w / expected_scale).clamp(-127, 127).to(torch.int8)

        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(tuple(scale.shape), (1, 3, 1))
        self.assertTrue(torch.equal(q, expected_q))
        self.assertTrue(torch.equal(scale, expected_scale))
        self.assertTrue(torch.all(q[0, 1] == 0))
        self.assertTrue(torch.isfinite(scale).all())
        self.assertGreater(scale[0, 1].item(), 0.0)
        self.assertTrue(q.is_contiguous() and scale.is_contiguous())

    def test_noncontiguous_input_and_bounds(self):
        # Transpose produces a non-contiguous [E=2, N=8, K=5] tensor.
        weight = torch.randn(2, 5, 8, dtype=torch.float32).transpose(-1, -2)
        self.assertFalse(weight.is_contiguous())
        q, scale = quantize_moe_expert_weight_channelwise(weight)
        self.assertEqual(tuple(q.shape), (2, 8, 5))
        self.assertEqual(tuple(scale.shape), (2, 8, 1))
        self.assertTrue(q.is_contiguous())
        self.assertLessEqual(q.max().item(), 127)
        self.assertGreaterEqual(q.min().item(), -127)

    def test_rejects_wrong_rank(self):
        with self.assertRaises(ValueError):
            quantize_moe_expert_weight_channelwise(torch.zeros(4, 8))

    def test_cli_and_config_contract(self):
        config = ExpertsInt8Config({})
        self.assertIn("experts_int8", QUANTIZATION_CHOICES)
        self.assertEqual(config.get_name(), "experts_int8")
        self.assertFalse(config.can_fuse_shared_expert())
        self.assertIsNone(config.get_quant_method(object(), "unused"))

    def test_linear_and_moe_dispatch(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        config = ExpertsInt8Config({})
        linear = Mock(spec=LinearBase)
        moe = Mock(spec=FusedMoE)
        moe.num_fused_shared_experts = 0
        moe.moe_ep_size = 1
        with patch(
            "sglang.srt.layers.quantization.w8a8_int8.get_exec",
            return_value=_exec_context(),
        ):
            self.assertIsInstance(
                config.get_quant_method(linear, "linear"), UnquantizedLinearMethod
            )
            method = config.get_quant_method(moe, "experts")
        self.assertIsInstance(method, UnquantizedFusedMoEMethod)
        self.assertTrue(method.online_int8)

        shared = config.get_quant_method(moe, "model.layers.0.shared_expert")
        self.assertIsInstance(shared, UnquantizedFusedMoEMethod)
        self.assertFalse(shared.online_int8)

        moe.num_fused_shared_experts = 1
        with self.assertRaisesRegex(ValueError, "disable shared-expert fusion"):
            config.get_quant_method(moe, "model.layers.0.experts")

    def test_ep_and_paged_rejected_at_dispatch(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        config = ExpertsInt8Config({})
        moe = Mock(spec=FusedMoE)
        moe.num_fused_shared_experts = 0
        moe.moe_ep_size = 2
        with (
            patch(
                "sglang.srt.layers.quantization.w8a8_int8.get_exec",
                return_value=_exec_context(),
            ),
            self.assertRaisesRegex(ValueError, "expert parallelism size 1"),
        ):
            config.get_quant_method(moe, "experts")

        moe.moe_ep_size = 1
        with (
            patch(
                "sglang.srt.layers.quantization.w8a8_int8.get_exec",
                return_value=_exec_context(paged=True),
            ),
            self.assertRaisesRegex(ValueError, "paged experts"),
        ):
            config.get_quant_method(moe, "experts")

    def test_triton_quant_info(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        layer = torch.nn.Module()
        layer.w13_weight = torch.zeros(1, 2, 4, dtype=torch.int8)
        layer.w2_weight = torch.zeros(1, 4, 2, dtype=torch.int8)
        layer.w13_weight_scale = torch.ones(1, 2, 1)
        layer.w2_weight_scale = torch.ones(1, 4, 1)

        info = method.get_triton_quant_info(layer)
        self.assertTrue(info.use_int8_w8a8)
        self.assertTrue(info.per_channel_quant)
        self.assertIs(info.w13_scale, layer.w13_weight_scale)
        self.assertIs(info.w2_scale, layer.w2_weight_scale)
        self.assertIs(info.w13_weight, layer.w13_weight)
        self.assertIs(info.w2_weight, layer.w2_weight)

    def test_torch_compile_native_path_disabled(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        self.assertIsNone(method._torch_compile_forward(1))
        self.assertIsNone(method._torch_compile_forward(32))

    def test_weight_update_guard(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        model = torch.nn.Module()
        model.quant_method = SimpleNamespace(online_int8=True)
        reason = _unsupported_derived_weight_cache_error(model)
        self.assertIn(
            "Online weight updates are not supported with experts_int8", reason
        )

    def test_finalize_is_idempotent(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        layer = torch.nn.Module()
        layer.moe_ep_size = 1
        layer.w13_weight = torch.nn.Parameter(
            torch.randn(2, 4, 8, dtype=torch.bfloat16), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randn(2, 8, 4, dtype=torch.bfloat16), requires_grad=False
        )
        runner = SimpleNamespace(is_triton=lambda: True)
        method.get_moe_runner_backend = lambda layer: runner
        method.use_deep_gemm = False
        method.use_flashinfer_cutlass = False
        method.use_flashinfer_trtllm_moe = False
        method._aiter_ck_moe_supported = lambda layer: False
        with (
            patch("sglang.srt.layers.quantization.unquant._is_cuda", True),
            patch("sglang.srt.layers.quantization.unquant._is_cpu", False),
            patch("sglang.srt.layers.quantization.unquant._is_npu", False),
            patch(
                "sglang.srt.layers.quantization.unquant.get_moe_a2a_backend",
                return_value=SimpleNamespace(
                    is_none=lambda: True,
                    is_deepep=lambda: False,
                    is_pplx=lambda: False,
                    is_mori=lambda: False,
                ),
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=_exec_context(),
            ),
        ):
            method.process_weights_after_loading(layer)
            q13 = layer.w13_weight.detach().clone()
            s13 = layer.w13_weight_scale.detach().clone()
            q2 = layer.w2_weight.detach().clone()
            s2 = layer.w2_weight_scale.detach().clone()
            method.process_weights_after_loading(layer)
        self.assertTrue(torch.equal(q13, layer.w13_weight))
        self.assertTrue(torch.equal(s13, layer.w13_weight_scale))
        self.assertTrue(torch.equal(q2, layer.w2_weight))
        self.assertTrue(torch.equal(s2, layer.w2_weight_scale))

    def test_unmarked_int8_weights_do_not_bypass_first_use_validation(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        method.get_moe_runner_backend = lambda layer: SimpleNamespace(
            is_triton=lambda: True
        )
        layer = torch.nn.Module()
        layer.moe_ep_size = 1
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros(1, 1, 1, dtype=torch.int8), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros(1, 1, 1, dtype=torch.int8), requires_grad=False
        )
        layer.w13_weight_scale = torch.ones(1, 1, 1)
        layer.w2_weight_scale = torch.ones(1, 1, 1)

        self.assertFalse(method._online_int8_weights_ready(layer))
        with (
            patch("sglang.srt.layers.quantization.unquant._is_cuda", True),
            patch(
                "sglang.srt.layers.quantization.unquant.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=_exec_context(),
            ),
            self.assertRaisesRegex(RuntimeError, "experts_int8"),
        ):
            method._validate_online_int8(layer)

    def test_ep_and_paged_rejected_before_weight_processing(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        method.get_moe_runner_backend = lambda layer: SimpleNamespace(
            is_triton=lambda: True
        )
        for ep_size, paged in [(2, False), (1, True)]:
            with self.subTest(ep_size=ep_size, paged=paged):
                layer = torch.nn.Module()
                layer.moe_ep_size = ep_size
                layer.w13_weight = torch.nn.Parameter(
                    torch.zeros(1, 1, 1, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                layer.w2_weight = torch.nn.Parameter(
                    torch.zeros(1, 1, 1, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                with (
                    patch("sglang.srt.layers.quantization.unquant._is_cuda", True),
                    patch(
                        "sglang.srt.layers.quantization.unquant.get_moe_a2a_backend",
                        return_value=SimpleNamespace(is_none=lambda: True),
                    ),
                    patch(
                        "sglang.srt.layers.quantization.unquant.get_lora",
                        return_value=SimpleNamespace(
                            enable_lora=False, lora_paths=None
                        ),
                    ),
                    patch(
                        "sglang.srt.layers.quantization.unquant.get_exec",
                        return_value=_exec_context(paged=paged),
                    ),
                    self.assertRaisesRegex(RuntimeError, "experts_int8"),
                ):
                    method.process_weights_after_loading(layer)
                self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)

    def test_rejects_non_triton_before_weight_processing(self):
        method = UnquantizedFusedMoEMethod(online_int8=True)
        layer = torch.nn.Module()
        layer.moe_ep_size = 1
        layer.w13_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        method.get_moe_runner_backend = lambda layer: SimpleNamespace(
            is_triton=lambda: False
        )
        with (
            patch("sglang.srt.layers.quantization.unquant._is_cuda", True),
            patch(
                "sglang.srt.layers.quantization.unquant.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            ),
            self.assertRaisesRegex(RuntimeError, "experts_int8"),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
