"""Dispatch contracts for W8A8 and W4A8 GMM1/SwiGLU/quant fusion."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.quantization import moe_methods
from sglang.srt.layers.moe.moe_runner import ascend
from sglang.srt.layers.moe.utils import MoeA2ABackend


class TestInt8MoEFusion(unittest.TestCase):
    def test_fused_gmm_is_opt_in(self):
        loader = utils.get_grouped_matmul_swiglu_quant
        loader.cache_clear()
        self.addCleanup(loader.cache_clear)
        flag = envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT
        self.assertFalse(flag.default)
        with flag.override(False), patch.object(utils, "is_npu_arch22") as is_arch22:
            self.assertIsNone(loader(require_w4a8=False))
            self.assertIsNone(loader(require_w4a8=True))
            is_arch22.assert_not_called()

    def test_loader_checks_wheel_support_for_each_weight_format(self):
        def w8a8_op(x, weight, weight_scale, x_scale, group_list, swiglu_limit):
            pass

        def w4a8_op(*args, weight_assist_matrix=None):
            pass

        op_name = "sgl_grouped_matmul_swiglu_quant"
        package = SimpleNamespace()
        operators = SimpleNamespace()
        loader = utils.get_grouped_matmul_swiglu_quant
        self.addCleanup(loader.cache_clear)
        with (
            patch.dict(
                "sys.modules",
                {
                    "sgl_kernel_npu": package,
                    "sgl_kernel_npu.operators.moe": operators,
                },
            ),
            patch.object(utils, "is_npu_arch22") as is_arch22,
            envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT.override(True),
        ):
            for arch22, native, ops, op, expected_w8, expected_w4 in (
                (False, True, [op_name], w4a8_op, None, None),
                (True, False, [], w4a8_op, None, None),
                (True, False, [op_name], w8a8_op, w8a8_op, None),
                (True, False, [op_name], w4a8_op, w4a8_op, w4a8_op),
                (True, True, [], w4a8_op, w4a8_op, w4a8_op),
            ):
                with self.subTest(arch22=arch22, native=native, ops=ops, op=op):
                    loader.cache_clear()
                    is_arch22.return_value = arch22
                    operators.grouped_matmul_swiglu_quant = op
                    package._manifest = {
                        "operators_by_type": {
                            "cann": ["grouped_matmul_swiglu_quant"] if native else [],
                        },
                        "third_party": [{"ops": ops}] if ops else [],
                    }
                    self.assertIs(loader(require_w4a8=False), expected_w8)
                    self.assertIs(loader(require_w4a8=True), expected_w4)

    def setUp(self):
        kernel = moe_methods.NPUW4A8Int8MoEMethod
        self.w13 = kernel.__new__(kernel)
        self.w13.apply = Mock(return_value=torch.zeros(3, 64, dtype=torch.bfloat16))
        self.w2 = kernel.__new__(kernel)
        self.w2.apply = Mock(return_value=torch.zeros(3, 32, dtype=torch.bfloat16))
        self.x = torch.zeros(3, 128, dtype=torch.int8)
        self.scale = torch.ones(3)
        self.w13.hidden_states_quantizer = Mock(return_value=(self.x, self.scale))
        self.info = ascend.AscendQuantInfo(
            w13_weight=torch.empty(3, 128, 8, dtype=torch.int32),
            w2_weight=torch.empty(0),
            w13_weight_scale=torch.empty(3, 2, 64, dtype=torch.int64),
            w13_scale_bias=torch.ones(3, 64),
        )
        self.qact = torch.empty(3, 32, dtype=torch.int8)
        self.qscale = torch.full((3,), 0.5)
        self.fused = Mock(return_value=(self.qact, self.qscale))
        self.config = SimpleNamespace(
            layer=SimpleNamespace(w13_kernel=self.w13, w2_kernel=self.w2),
            activation="silu",
            is_gated=True,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            use_tp_all_gather_activation=False,
            swiglu_limit=10.0,
        )
        self.enterContext(envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT.override(True))
        self.enterContext(
            patch.object(ascend, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE)
        )
        self.loader = self.enterContext(
            patch.object(
                moe_methods,
                "get_grouped_matmul_swiglu_quant",
                return_value=self.fused,
            )
        )
        self.npu_format = self.enterContext(
            patch.object(torch.ops.npu, "get_npu_format", return_value=29, create=True)
        )

    def _make_runner(self):
        runner = ascend.AscendRunnerCore(self.config)
        runner.activation = Mock()
        runner.activation._apply_activation.return_value = self.qact, self.qscale
        return runner

    def test_fused_runner_passes_compensation_and_preserves_gmm2_metadata(self):
        runner = self._make_runner()
        for kind, groups, x, scale in (
            (1, [2, 0, 1], self.x, self.scale.reshape(3, 1)),
            (0, [2, 2, 3], self.x.to(torch.bfloat16), None),
        ):
            with self.subTest(group_list_type=kind):
                self.w13.hidden_states_quantizer.reset_mock()
                group_list = torch.tensor(groups, dtype=torch.int64)
                runner_input = ascend.AscendRunnerInput(x, scale, group_list, kind)
                out = runner.run(runner_input, self.info, {})
                args, kwargs = self.fused.call_args
                self.assertIs(args[0], self.x)
                self.assertIs(args[1], self.info.w13_weight)
                self.assertIs(args[2], self.info.w13_weight_scale)
                torch.testing.assert_close(args[3], self.scale)
                torch.testing.assert_close(args[4], torch.tensor([2, 2, 3]))
                self.assertEqual(args[5], 10.0)
                self.assertIs(kwargs["weight_assist_matrix"], self.info.w13_scale_bias)
                if scale is None:
                    self.w13.hidden_states_quantizer.assert_called_once_with(x)
                else:
                    self.w13.hidden_states_quantizer.assert_not_called()
                args, kwargs = self.w2.apply.call_args
                self.assertIs(args[1], self.qact)
                self.assertIs(args[2], group_list)
                self.assertIs(kwargs["pertoken_scale"], self.qscale)
                self.assertEqual(kwargs["group_list_type"], kind)
                self.assertIs(out.hidden_states, self.w2.apply.return_value)
        self.w13.apply.assert_not_called()
        runner.activation._apply_activation.assert_not_called()

    def _use_w8a8_weights(self):
        method = moe_methods.NPUW8A8Int8MoEMethod
        w13 = method.__new__(method)
        w2 = method.__new__(method)
        w13.apply = self.w13.apply
        w2.apply = self.w2.apply
        w13.hidden_states_quantizer = self.w13.hidden_states_quantizer
        self.config.layer.w13_kernel = w13
        self.config.layer.w2_kernel = w2
        self.x = self.x[:, :32].contiguous()
        w13.hidden_states_quantizer.return_value = self.x, self.scale
        self.info.w13_weight = torch.empty(3, 32, 64, dtype=torch.int8)
        self.info.w13_weight_scale = torch.ones(3, 64, dtype=torch.bfloat16)
        self.info.w13_weight_bias = None
        self.info.w13_scale_bias = None

    def test_w8a8_fuses_with_and_without_clipping(self):
        self._use_w8a8_weights()
        counts = torch.tensor([2, 0, 1])
        for limit, x, scale in (
            (10.0, self.x, self.scale),
            (None, self.x.to(torch.bfloat16), None),
        ):
            with self.subTest(limit=limit):
                self.w13.hidden_states_quantizer.reset_mock()
                self.config.swiglu_limit = limit
                runner = self._make_runner()
                runner_input = ascend.AscendRunnerInput(x, scale, counts, 1)
                runner.run(runner_input, self.info, {})
                args, kwargs = self.fused.call_args
                self.loader.assert_called_with(require_w4a8=False)
                self.assertIs(args[0], self.x)
                self.assertIs(args[1], self.info.w13_weight)
                self.assertIs(args[2], self.info.w13_weight_scale)
                self.assertIs(args[3], self.scale)
                torch.testing.assert_close(args[4], torch.tensor([2, 2, 3]))
                self.assertEqual(args[5], limit or 0.0)
                self.assertEqual(kwargs, {})
                if scale is None:
                    self.w13.hidden_states_quantizer.assert_called_once_with(x)
                else:
                    self.w13.hidden_states_quantizer.assert_not_called()
                args, kwargs = self.w2.apply.call_args
                self.assertIs(args[1], self.qact)
                self.assertIs(args[2], counts)
                self.assertIs(kwargs["pertoken_scale"], self.qscale)
                self.assertEqual(kwargs["group_list_type"], 1)
                runner.activation._apply_activation.assert_not_called()
        self.w13.apply.assert_not_called()

    def test_w8a8_preserves_compensated_gmm(self):
        self._use_w8a8_weights()
        self.info.w13_scale_bias = torch.ones(3, 64)
        runner = self._make_runner()
        runner_input = ascend.AscendRunnerInput(
            self.x, self.scale, torch.tensor([2, 0, 1]), 1
        )
        runner.run(runner_input, self.info, {})
        self.fused.assert_not_called()
        self.w13.apply.assert_called_once()
        runner.activation._apply_activation.assert_called_once_with(
            self.w13.apply.return_value
        )

    def test_default_off_skips_fused_operator_lookup(self):
        with envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT.override(False):
            runner = self._make_runner()
        runner_input = ascend.AscendRunnerInput(
            self.x, self.scale, torch.tensor([2, 0, 1]), 1
        )
        runner.run(runner_input, self.info, {})
        self.loader.assert_not_called()
        self.w13.apply.assert_called_once()

    def test_w4a8_falls_back_for_unsupported_bias(self):
        runner = self._make_runner()
        runner_input = ascend.AscendRunnerInput(
            self.x, self.scale, torch.tensor([2, 0, 1]), 1
        )
        weight_bias = torch.zeros(3, 64)
        for compensation, bias in (
            (None, None),
            (None, weight_bias),
            (self.info.w13_scale_bias, weight_bias),
        ):
            with self.subTest(
                has_compensation=compensation is not None,
                has_weight_bias=bias is not None,
            ):
                self.info.w13_scale_bias = compensation
                self.info.w13_weight_bias = bias
                self.w13.apply.reset_mock()
                runner.run(runner_input, self.info, {})
                self.fused.assert_not_called()
                self.w13.apply.assert_called_once()

    def test_w4a8_falls_back_for_unaligned_k(self):
        runner = self._make_runner()
        for k, groups in ((32, 1), (128, 4)):
            with self.subTest(k=k, groups=groups):
                self.info.w13_weight = torch.empty(3, k, 8, dtype=torch.int32)
                self.info.w13_weight_scale = torch.empty(
                    3, groups, 64, dtype=torch.int64
                )
                runner_input = ascend.AscendRunnerInput(
                    self.x[:, :k].contiguous(), self.scale, torch.tensor([2, 0, 1]), 1
                )
                self.w13.apply.reset_mock()
                runner.run(runner_input, self.info, {})
                self.fused.assert_not_called()
                self.w13.apply.assert_called_once()

    def test_runner_preserves_unfused_path_for_incompatible_inputs(self):
        runner_input = ascend.AscendRunnerInput(
            self.x, self.scale, torch.tensor([2, 0, 1]), 1
        )
        for context in (
            patch.object(self.loader, "return_value", None),
            patch.object(self.npu_format, "return_value", 2),
            patch.object(self.info, "w13_weight_scale", None),
            patch.object(runner_input, "hidden_states", self.x[:0]),
            patch.object(self.config, "use_tp_all_gather_activation", True),
            patch.object(self.config, "swiglu_limit", None),
        ):
            with self.subTest(context=context.attribute), context:
                runner = self._make_runner()
                self.w13.apply.reset_mock()
                runner.run(runner_input, self.info, {})
                self.w13.apply.assert_called_once()
                runner.activation._apply_activation.assert_called_once_with(
                    self.w13.apply.return_value
                )
        self.fused.assert_not_called()


if __name__ == "__main__":
    unittest.main()
