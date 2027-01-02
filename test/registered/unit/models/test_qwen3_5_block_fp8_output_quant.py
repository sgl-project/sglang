"""Block FP8 producers must select the layout expected by the projection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _linear(k=4096, n=2048):
    config = fp8.Fp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
    )
    method = fp8.Fp8LinearMethod(config)
    method.w8a8_block_fp8_linear = deepgemm_w8a8_block_fp8_linear_with_fallback
    return SimpleNamespace(
        quant_method=method,
        weight=torch.empty((n, k), device="meta", dtype=torch.float8_e4m3fn),
        small_m_w8a16_max_tokens=0,
        input_is_parallel=True,
    )


class TestBlockFp8TupleInputLayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.deterministic = SimpleNamespace(
            enable_deterministic_inference=False, rl_on_policy_target=None
        )
        self.lora = SimpleNamespace(enable_lora=False)
        self.enterContext(
            patch.object(
                fp8,
                "get_exec",
                return_value=SimpleNamespace(deterministic=self.deterministic),
            )
        )
        self.enterContext(patch.object(fp8, "get_lora", return_value=self.lora))
        self.enterContext(patch.object(fp8, "get_fused_op_backend", return_value=None))
        self.enterContext(
            patch.object(fp8, "_fp8_block_gemv_enabled", return_value=False)
        )
        self.enterContext(
            patch.object(fp8.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
        )

    def test_layout_selection(self):
        layout = fp8.get_block_fp8_tuple_input_layout
        linear = _linear()
        self.assertEqual(layout(linear, 32, 4096, torch.bfloat16), (False, True))
        self.assertEqual(layout(_linear(n=96), 8, 4096, torch.bfloat16), (False, False))
        with patch.object(fp8, "_fp8_block_gemv_enabled", return_value=True):
            self.assertEqual(layout(linear, 8, 4096, torch.bfloat16), (False, False))
        linear.quant_method.quant_config.scale_fmt = "ue8m0"
        self.assertIsNone(layout(linear, 8, 4096, torch.bfloat16))

    def test_packed_scale_boundaries(self):
        layout = fp8.get_block_fp8_tuple_input_layout
        linear = _linear()
        with patch.object(fp8.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True):
            for m in (1, 16, 49, 64):
                self.assertEqual(layout(linear, m, 4096, torch.bfloat16), (True, True))
            for m in (0, 17, 32, 48):
                self.assertIsNone(layout(linear, m, 4096, torch.bfloat16))
            self.assertIsNone(layout(_linear(k=768), 8, 768, torch.bfloat16))
            self.assertIsNone(layout(_linear(n=96), 8, 4096, torch.bfloat16))

    def test_small_m_w8a16_keeps_bf16_input(self):
        layout = fp8.get_block_fp8_tuple_input_layout
        linear = _linear(k=2048)
        with patch.object(fp8.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True):
            linear.small_m_w8a16_max_tokens = 16
            self.assertIsNone(layout(linear, 16, 2048, torch.bfloat16))
            self.assertEqual(layout(linear, 64, 2048, torch.bfloat16), (True, True))
            linear.small_m_w8a16_max_tokens = 8
            self.assertIsNone(layout(linear, 8, 2048, torch.bfloat16))
            self.assertEqual(layout(linear, 9, 2048, torch.bfloat16), (True, True))

    def test_early_rejections_skip_runtime_checks(self):
        class NonFp8Linear:
            quant_method = object()

            @property
            def small_m_w8a16_max_tokens(self):
                raise AssertionError("non-FP8 layers must skip the W8A16 lookup")

        linear = _linear()
        linear.small_m_w8a16_max_tokens = 16
        with patch.object(fp8, "get_forward", side_effect=AssertionError):
            for layer in (NonFp8Linear(), linear):
                self.assertIsNone(
                    fp8.get_block_fp8_tuple_input_layout(layer, 8, 4096, torch.bfloat16)
                )
            linear.small_m_w8a16_max_tokens = 0
            with patch.object(fp8.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True):
                self.assertIsNone(
                    fp8.get_block_fp8_tuple_input_layout(
                        linear, 32, 4096, torch.bfloat16
                    )
                )
            for field, value in (
                ("block_quant", False),
                ("use_marlin", True),
                ("use_mxfp8", True),
                ("weight_block_size", [32, 32]),
            ):
                with patch.object(linear.quant_method, field, value):
                    self.assertIsNone(
                        fp8.get_block_fp8_tuple_input_layout(
                            linear, 8, 4096, torch.bfloat16
                        )
                    )

    def test_rejection_gates(self):
        linear = _linear()

        def layout():
            return fp8.get_block_fp8_tuple_input_layout(linear, 8, 4096, torch.bfloat16)

        self.assertIsNone(
            fp8.get_block_fp8_tuple_input_layout(linear, 8, 4096, torch.float16)
        )
        self.assertIsNone(
            fp8.get_block_fp8_tuple_input_layout(_linear(k=200), 8, 200, torch.bfloat16)
        )
        with get_forward().scoped(sp_active=True):
            self.assertIsNone(layout())
        with patch.object(
            fp8, "get_fused_op_backend", return_value=KernelBackend.TORCH
        ):
            self.assertIsNone(layout())
        with patch.object(fp8, "is_batch_invariant_mode_enabled", return_value=True):
            self.assertIsNone(layout())
        for obj, field, value in (
            (self.deterministic, "enable_deterministic_inference", True),
            (self.deterministic, "rl_on_policy_target", "ref"),
            (self.lora, "enable_lora", True),
            (linear, "input_is_parallel", False),
        ):
            with patch.object(obj, field, value):
                self.assertIsNone(layout())
        linear.quant_method.block_fp8_as_mxfp8 = True
        linear.block_fp8_mxfp8_ready = True
        self.assertIsNone(layout())
        linear.block_fp8_mxfp8_ready = False
        linear.base_layer = object()
        self.assertIsNone(layout())


if __name__ == "__main__":
    unittest.main()
