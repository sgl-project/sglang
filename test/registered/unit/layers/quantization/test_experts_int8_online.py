import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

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
        self.assertEqual(config.get_supported_act_dtypes(), [torch.bfloat16])
        self.assertFalse(config.can_fuse_shared_expert())
        self.assertIsNone(config.get_quant_method(object(), "unused"))

    def test_fp16_rejected_by_model_loader_before_weight_loading(self):
        from sglang.srt.model_loader import loader as model_loader
        from sglang.srt.runtime_context import reset_context

        class DummyModel:
            packed_modules_mapping = {}
            remap_prefix = None

        reset_context()
        self.addCleanup(reset_context)
        config = ExpertsInt8Config({})
        model_config = SimpleNamespace(quantization="experts_int8", dtype=torch.float16)
        with (
            patch.object(model_loader, "_is_npu", False),
            patch.object(model_loader, "get_device_capability", return_value=(8, 0)),
            patch.object(
                model_loader, "get_model_architecture", return_value=(DummyModel, "")
            ),
            patch.object(model_loader, "get_quant_config", return_value=config),
            self.assertRaisesRegex(
                ValueError,
                "torch.float16 is not supported for quantization method experts_int8",
            ),
        ):
            model_loader._get_quantization_config(model_config, Mock())

        model_config.dtype = torch.bfloat16
        with (
            patch.object(model_loader, "_is_npu", False),
            patch.object(model_loader, "get_device_capability", return_value=(8, 0)),
            patch.object(
                model_loader, "get_model_architecture", return_value=(DummyModel, "")
            ),
            patch.object(model_loader, "get_quant_config", return_value=config),
        ):
            self.assertIs(
                model_loader._get_quantization_config(model_config, Mock()), config
            )

    def _make_real_moe_loader(self, *, use_weight_loader_fused):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=1,
                ep_size=1,
                moe_runner_backend="triton",
            ),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        with torch.device("cpu"):
            layer = FusedMoE(
                num_experts=1,
                top_k=1,
                hidden_size=8,
                intermediate_size=8,
                layer_id=0,
                quant_config=ExpertsInt8Config({}),
                params_dtype=torch.bfloat16,
                uses_expert_location=False,
                use_weight_loader_fused=use_weight_loader_fused,
                prefix="model.layers.0.mlp.experts",
            )
        self.assertIsInstance(layer.quant_method, UnquantizedFusedMoEMethod)
        self.assertTrue(layer.quant_method.online_int8)
        layer.w13_weight.data.fill_(7.0)
        layer.w2_weight.data.fill_(7.0)
        return layer

    @staticmethod
    def _expert_weight_loader_call(layer, weight_name, dtype, *, fused):
        if weight_name == "w13_weight":
            if fused:
                loaded = torch.arange(16 * 8, dtype=torch.int8).reshape(1, 16, 8)
                loaded = loaded.to(dtype)
                return (
                    layer.w13_weight,
                    loaded,
                    "model.layers.0.mlp.experts.w13_weight",
                    "w13",
                )
            loaded = torch.arange(8 * 8, dtype=torch.int8).reshape(8, 8).to(dtype)
            return (
                layer.w13_weight,
                loaded,
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                "w1",
                0,
            )

        if fused:
            loaded = torch.arange(8 * 8, dtype=torch.int8).reshape(1, 8, 8).to(dtype)
            return (
                layer.w2_weight,
                loaded,
                "model.layers.0.mlp.experts.w2_weight",
                "w2",
            )
        loaded = torch.arange(8 * 8, dtype=torch.int8).reshape(8, 8).to(dtype)
        return (
            layer.w2_weight,
            loaded,
            "model.layers.0.mlp.experts.0.down_proj.weight",
            "w2",
            0,
        )

    def test_non_bf16_checkpoint_rejected_by_real_loader_before_copy(self):
        for fused in (False, True):
            for weight_name in ("w13_weight", "w2_weight"):
                for source_dtype in (torch.int8, torch.float16, torch.float32):
                    with self.subTest(
                        fused=fused,
                        weight_name=weight_name,
                        source_dtype=source_dtype,
                    ):
                        layer = self._make_real_moe_loader(
                            use_weight_loader_fused=fused
                        )
                        param = getattr(layer, weight_name)
                        before = param.detach().clone()
                        call = self._expert_weight_loader_call(
                            layer, weight_name, source_dtype, fused=fused
                        )
                        with self.assertRaisesRegex(
                            ValueError,
                            "experts_int8 requires BF16 expert weights before "
                            f"loading; got {source_dtype}",
                        ):
                            if fused:
                                layer.weight_loader_fused(*call)
                            else:
                                param.weight_loader(*call)
                        self.assertEqual(param.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(param, before))

    def test_bf16_checkpoint_passes_real_loader(self):
        for fused in (False, True):
            for weight_name in ("w13_weight", "w2_weight"):
                with self.subTest(fused=fused, weight_name=weight_name):
                    layer = self._make_real_moe_loader(use_weight_loader_fused=fused)
                    param = getattr(layer, weight_name)
                    call = self._expert_weight_loader_call(
                        layer, weight_name, torch.bfloat16, fused=fused
                    )
                    loaded = call[1]
                    if fused:
                        layer.weight_loader_fused(*call)
                    else:
                        param.weight_loader(*call)
                    self.assertEqual(param.dtype, torch.bfloat16)
                    if fused:
                        expected = loaded
                    elif weight_name == "w13_weight":
                        expected = loaded
                        actual = param.data[0, : loaded.shape[0]]
                    else:
                        expected = loaded
                        actual = param.data[0]
                    if fused:
                        actual = param.data
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            reason = _unsupported_derived_weight_cache_error(model)
        self.assertIn(
            "Online weight updates are not supported with experts_int8", reason
        )

    def test_weight_update_guard_ignores_mock_quant_method(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        model = torch.nn.Module()
        model.quant_method = MagicMock()
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            reason = _unsupported_derived_weight_cache_error(model)
        self.assertIsNone(reason)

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
