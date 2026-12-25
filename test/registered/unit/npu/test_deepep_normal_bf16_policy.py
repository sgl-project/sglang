"""CPU contracts for automatic Normal BF16 and quantized LowLatency on A2/A3."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.srt.layers.moe.utils import DispatcherOutputDtype as Dtype
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, stage="base-a", runner_config="cpu")


class TestNormalBf16Policy(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(deepep_dispatcher_output_dtype="auto")
        )
        self.enterContext(envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False))
        self.enterContext(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(False))
        self.enterContext(patch.object(deepep, "_is_npu", True))
        self.enterContext(patch.object(moe_utils, "_is_npu", True))
        self.arch22 = self.enterContext(
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=True
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            )
        )

    @staticmethod
    def dispatcher(phase, config, mode=DeepEPMode.AUTO):
        cls = (
            deepep._DeepEPDispatcherImplNormal
            if phase == DeepEPMode.NORMAL
            else deepep._DeepEPDispatcherImplLowLatency
        )
        options = (
            {"async_finish": False}
            if phase == DeepEPMode.NORMAL
            else {"return_recv_hook": False}
        )
        with patch.object(deepep, "use_deepep", True):
            obj = cls(
                group=None,
                router_topk=2,
                permute_fusion=False,
                num_experts=4,
                num_local_experts=2,
                hidden_size=128,
                params_dtype=torch.bfloat16,
                deepep_mode=mode,
                **options,
            )
        obj.set_quant_config(config)
        return obj

    def test_auto_preserves_quantization_only_in_low_latency(self):
        for dtype in (Dtype.BF16, Dtype.INT8, Dtype.FP8, Dtype.MXFP8):
            config = {"dispatcher_output_dtype": dtype.value}
            for phase in (DeepEPMode.NORMAL, DeepEPMode.LOW_LATENCY):
                with self.subTest(dtype=dtype, phase=phase):
                    obj = self.dispatcher(phase, config)
                    expected = (
                        Dtype.BF16
                        if phase == DeepEPMode.NORMAL
                        and dtype in (Dtype.INT8, Dtype.FP8)
                        else dtype
                    )
                    self.assertEqual(obj.deepep_output_dtype, expected)
                    self.assertEqual(obj.use_fp8, expected in (Dtype.FP8, Dtype.INT8))
                    self.assertEqual(obj.use_mxfp8, expected == Dtype.MXFP8)
        with self.assertRaisesRegex(RuntimeError, "nvfp4"):
            self.dispatcher(DeepEPMode.NORMAL, {"input_global_scale": 1})

    def test_existing_cli_phase_and_deepep_settings_take_precedence(self):
        generic = {"dispatcher_output_dtype": "int8"}
        specific = {
            **generic,
            "normal_dispatcher_output_dtype": "int8",
            "low_latency_dispatcher_output_dtype": "bf16",
        }
        for phase, expected in (
            (DeepEPMode.NORMAL, Dtype.INT8),
            (DeepEPMode.LOW_LATENCY, Dtype.BF16),
        ):
            self.assertEqual(
                self.dispatcher(phase, specific).deepep_output_dtype, expected
            )
        for requested in ("int8", "fp8", "bf16"):
            with (
                self.subTest(requested=requested),
                get_context().override_server_args(
                    deepep_dispatcher_output_dtype=requested
                ),
            ):
                for phase in (DeepEPMode.NORMAL, DeepEPMode.LOW_LATENCY):
                    self.assertEqual(
                        self.dispatcher(phase, specific).deepep_output_dtype,
                        Dtype(requested),
                    )
        with envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(True):
            for phase in (DeepEPMode.NORMAL, DeepEPMode.LOW_LATENCY):
                self.assertEqual(
                    self.dispatcher(phase, generic).deepep_output_dtype, Dtype.INT8
                )
        self.assertEqual(
            self.dispatcher(
                DeepEPMode.NORMAL, generic, mode=DeepEPMode.NORMAL
            ).deepep_output_dtype,
            Dtype.INT8,
        )

    def test_other_devices_keep_their_existing_dtype(self):
        self.arch22.return_value = False
        config = {"dispatcher_output_dtype": "int8"}
        self.assertEqual(
            self.dispatcher(DeepEPMode.NORMAL, config).deepep_output_dtype, Dtype.INT8
        )
        with (
            patch.object(moe_utils, "_is_npu", False),
            patch.object(deepep, "_is_npu", False),
        ):
            self.assertEqual(
                self.dispatcher(DeepEPMode.NORMAL, config).deepep_output_dtype,
                Dtype.FP8,
            )

    def test_quant_config_refresh_updates_normal_buffer_arguments(self):
        class FlagBuffer:
            def dispatch(self, use_fp8=False, use_mxfp4=False, use_mxfp8=False):
                pass

        class QuantModeBuffer:
            def dispatch(self, quant_mode="int8"):
                pass

        class LegacyBuffer:
            def dispatch(self, x):
                pass

        normal = self.dispatcher(
            DeepEPMode.NORMAL, {"normal_dispatcher_output_dtype": "int8"}
        )
        self.assertTrue(normal.use_fp8)
        self.assertEqual(
            normal._get_quantization_kwargs(QuantModeBuffer()), {"quant_mode": "int8"}
        )
        normal.set_quant_config({"dispatcher_output_dtype": "int8"})
        self.assertEqual(
            normal._get_quantization_kwargs(FlagBuffer()),
            {"use_fp8": False, "use_mxfp4": False, "use_mxfp8": False},
        )
        self.assertEqual(
            normal._get_quantization_kwargs(QuantModeBuffer()), {"quant_mode": "bf16"}
        )
        self.assertEqual(normal._get_quantization_kwargs(LegacyBuffer()), {})
        normal.set_quant_config({"normal_dispatcher_output_dtype": "int8"})
        self.assertTrue(normal.use_fp8)


if __name__ == "__main__":
    unittest.main()
