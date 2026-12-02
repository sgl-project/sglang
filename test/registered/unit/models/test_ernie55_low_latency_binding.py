# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import builtins
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.kernel_plugins.nvidia import ernie55_low_latency_binding as binding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_mhc import AttnOutput
from sglang.srt.models.ernie55 import Ernie5_5Moe
from sglang.srt.models.ernie55_dspark import Ernie5_5DSparkAttention
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestErnie55LowLatencyBinding(unittest.TestCase):
    def test_disabled_path_needs_no_mega(self):
        original = builtins.__import__

        def without_mega(name, *args, **kwargs):
            if name.startswith("sgl_nvidia_mega"):
                raise ModuleNotFoundError(name=name)
            return original(name, *args, **kwargs)

        with (
            patch.object(binding, "megakernel_enabled", return_value=False),
            patch("builtins.__import__", side_effect=without_mega),
        ):
            self.assertFalse(binding.low_latency_moe_enabled(object()))
            self.assertIsNone(
                binding.bind_low_latency_moe(SimpleNamespace(_shared_sharded=False))
            )
            self.assertIsNone(binding.bind_low_latency_mhc([], ()))

    def test_attention_conversion_runs_after_quantization(self):
        calls = []
        original = Mock(side_effect=lambda *args, **kwargs: calls.append("quantize"))
        linear = SimpleNamespace(
            quant_method=SimpleNamespace(process_weights_after_loading=original)
        )
        callback = Mock(side_effect=lambda: calls.append("convert"))
        binding.after_weight_load(linear, callback)
        linear.quant_method.process_weights_after_loading(linear, marker=3)
        original.assert_called_once_with(linear, marker=3)
        self.assertEqual(calls, ["quantize", "convert"])

    def test_failed_quantization_does_not_convert(self):
        original = Mock(side_effect=ValueError("invalid weights"))
        linear = SimpleNamespace(
            quant_method=SimpleNamespace(process_weights_after_loading=original)
        )
        callback = Mock()
        binding.after_weight_load(linear, callback)
        with self.assertRaisesRegex(ValueError, "invalid weights"):
            linear.quant_method.process_weights_after_loading(linear)
        callback.assert_not_called()

    def test_dspark_idle_respects_defer_all_reduce(self):
        attn = Ernie5_5DSparkAttention.__new__(Ernie5_5DSparkAttention)
        x = torch.ones(2, 4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        deferred = attn.forward(x, None, batch, defer_all_reduce=True)
        self.assertIsInstance(deferred, AttnOutput)
        self.assertEqual(tuple(deferred.partial.shape), (2, 4))
        self.assertEqual(deferred.partial.abs().sum().item(), 0.0)
        plain = attn.forward(x, None, batch, defer_all_reduce=False)
        self.assertIsInstance(plain, torch.Tensor)
        self.assertEqual(plain.abs().sum().item(), 0.0)

    def test_has_low_latency_gemm_plan(self):
        self.assertFalse(binding.has_low_latency_gemm_plan(SimpleNamespace()))
        self.assertTrue(
            binding.has_low_latency_gemm_plan(
                SimpleNamespace(_low_latency_gemm_plan=object())
            )
        )

    def test_moe_in_dispatch_all_reduces_sharded_shared_expert(self):
        moe = Ernie5_5Moe.__new__(Ernie5_5Moe)
        moe._use_mega_moe = False
        moe._low_latency_moe = None
        moe._shared_sharded = True
        moe.alt_stream = None
        moe.moe_a2a_backend = SimpleNamespace(
            is_deepep=lambda: True, is_none=lambda: False
        )
        moe.gate_weight = torch.zeros(2, 4)
        moe.topk = Mock(return_value="topk")
        moe.fc1_latent_proj = Mock(return_value=(torch.zeros(2, 4), None))
        moe._run_experts = Mock(return_value=torch.zeros(2, 4))
        moe.latent_norm = lambda t: t
        moe.fc2_latent_proj = Mock(return_value=(torch.ones(2, 4), None))
        moe._shared_experts_in_dispatch = Mock(return_value=[torch.full((2, 4), 2.0)])
        moe.shared_experts = Mock(side_effect=AssertionError("should not run"))

        with (
            patch("sglang.srt.models.ernie55.get_is_capture_mode", return_value=False),
            patch(
                "sglang.srt.models.ernie55.is_in_breakable_cuda_graph",
                return_value=False,
            ),
            patch(
                "sglang.srt.models.ernie55.get_is_extend_in_batch", return_value=True
            ),
            patch(
                "sglang.srt.models.ernie55.linear_bf16_fp32",
                return_value=torch.zeros(2, 2),
            ),
            patch(
                "sglang.srt.models.ernie55.get_parallel",
                return_value=SimpleNamespace(tp_size=4),
            ),
            patch(
                "sglang.srt.models.ernie55.tensor_model_parallel_all_reduce",
                side_effect=lambda t: t * 4,
            ) as all_reduce,
        ):
            out = moe.forward(torch.zeros(2, 4))
        all_reduce.assert_called_once()
        self.assertTrue(torch.equal(out, torch.full((2, 4), 9.0)))


if __name__ == "__main__":
    unittest.main()
