# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SAIL W8A8 INT8 dense linear and compressed-tensors linear scheme."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization import (
    w8a8_int8_linear as sail_w8a8_linear,
)
from sglang.srt.hardware_backend.sail.quantization.w8a8_int8_linear import (
    SAILCompressedTensorsW8A8Int8,
    sail_apply_w8a8_int8_linear,
)
from sglang.srt.layers.quantization import w8a8_int8 as w8a8_int8_mod
from sglang.srt.layers.quantization.compressed_tensors import (
    compressed_tensors as ct_mod,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)
from sglang.srt.layers.quantization.w8a8_int8 import (
    W8A8Int8Config,
    W8A8Int8LinearMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_ct_config(
    *,
    weight_strategy: str = "channel",
    act_strategy: str = "token",
    dynamic: bool = True,
    symmetric: bool = True,
) -> CompressedTensorsConfig:
    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "ignore": [],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": weight_strategy,
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": act_strategy,
                        "symmetric": symmetric,
                        "dynamic": dynamic,
                    },
                }
            },
        }
    )


@contextmanager
def _patch_ct_platform(*, sail: bool):
    with (
        patch.object(ct_mod, "_is_sail", sail),
        patch.object(ct_mod, "_is_xpu", False),
        patch.object(ct_mod, "_is_npu", False),
        patch.object(
            CompressedTensorsConfig,
            "_check_scheme_supported",
            return_value=True,
        ),
    ):
        yield


def _per_token_quant_ref(x: torch.Tensor):
    x_f = x.float()
    absmax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scale = absmax / 127.0
    x_q = torch.round(x_f * (127.0 / absmax)).to(torch.int8)
    return x_q, scale


class TestSailCompressedTensorsW8A8Int8(CustomTestCase):
    def test_compressed_tensors_routes_only_dynamic_symmetric_w8a8_to_sail(self):
        probe_layer = torch.nn.Linear(16, 16, device="meta")
        for weight_strategy in ("channel", "tensor"):
            cfg = _make_ct_config(weight_strategy=weight_strategy)

            with (
                self.subTest(sail=True, weight_strategy=weight_strategy),
                _patch_ct_platform(sail=True),
            ):
                scheme = cfg.get_linear_scheme(
                    probe_layer, layer_name="model.layers.0.mlp.fc1"
                )
                self.assertIsInstance(scheme, SAILCompressedTensorsW8A8Int8)

            with (
                self.subTest(sail=False, weight_strategy=weight_strategy),
                _patch_ct_platform(sail=False),
            ):
                scheme = cfg.get_linear_scheme(
                    probe_layer, layer_name="model.layers.0.mlp.fc1"
                )
                self.assertIs(type(scheme), CompressedTensorsW8A8Int8)

        for name, cfg in (
            ("static_tensor", _make_ct_config(act_strategy="tensor", dynamic=False)),
            ("asymmetric_token", _make_ct_config(symmetric=False)),
        ):
            with (
                self.subTest(rejected=name),
                _patch_ct_platform(sail=True),
                self.assertRaisesRegex(
                    NotImplementedError, "dynamic symmetric per-token"
                ),
            ):
                cfg.get_linear_scheme(probe_layer, layer_name="model.layers.0.mlp.fc1")

    def test_process_weights_after_loading_preserves_channel_and_tensor_weights(self):
        with self.subTest(case="channel"):
            scheme = SAILCompressedTensorsW8A8Int8(
                strategy=QuantizationStrategy.CHANNEL,
                is_static_input_scheme=False,
                input_symmetric=True,
            )
            layer = torch.nn.Module()
            scheme.create_weights(
                layer=layer,
                output_partition_sizes=[64, 64],
                input_size_per_partition=128,
                params_dtype=torch.bfloat16,
                weight_loader=lambda *args, **kwargs: None,
            )
            torch.manual_seed(0)
            raw_w = torch.randint(-127, 128, (128, 128), dtype=torch.int8)
            raw_s = torch.rand(128, 1, dtype=torch.float32) + 1e-3
            layer.weight.data.copy_(raw_w)
            layer.weight_scale.data.copy_(raw_s)
            with (
                patch.object(
                    sail_w8a8_linear.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
                ),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            ):
                scheme.process_weights_after_loading(layer)

            self.assertTrue(scheme.use_deepgemm)
            self.assertEqual(tuple(layer.weight.shape), (128, 128))
            self.assertTrue(layer.weight.t().is_contiguous())
            self.assertTrue(torch.equal(layer.weight.t(), raw_w))
            self.assertEqual(tuple(layer.weight_scale.shape), (128, 1))
            self.assertTrue(torch.equal(layer.weight_scale, raw_s))
            self.assertIsNone(layer.input_scale)

        with self.subTest(case="tensor_multi_shard_and_single"):
            # Boundary values 124..127 wrap to -128 if routed through float8_e4m3fn.
            row = torch.tensor(
                [124, 125, 126, 127, -127, -128, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                dtype=torch.int8,
            )
            for partitions, scales, expected in (
                ([4, 4], [0.01, 0.04], [[0.01]] * 4 + [[0.04]] * 4),
                ([8], [0.03], [[0.03]] * 8),
            ):
                scheme = SAILCompressedTensorsW8A8Int8(
                    strategy=QuantizationStrategy.TENSOR,
                    is_static_input_scheme=False,
                    input_symmetric=True,
                )
                layer = torch.nn.Module()
                scheme.create_weights(
                    layer=layer,
                    output_partition_sizes=partitions,
                    input_size_per_partition=16,
                    params_dtype=torch.bfloat16,
                    weight_loader=lambda *args, **kwargs: None,
                )
                raw_w = row.repeat(sum(partitions), 1)
                layer.weight.data.copy_(raw_w)
                layer.weight_scale.data.copy_(torch.tensor(scales, dtype=torch.float32))
                scheme.process_weights_after_loading(layer)

                expected_scales = torch.tensor(expected, dtype=torch.float32)
                self.assertEqual(tuple(layer.weight.shape), (16, sum(partitions)))
                self.assertTrue(torch.equal(layer.weight.t(), raw_w))
                self.assertTrue(torch.equal(layer.weight_scale, expected_scales))

    def test_sail_linear_deepgemm_fallback_and_w8a8_method_sharing(self):
        calls = {"deepgemm": 0, "fallback": 0}

        def fake_gemm_nt_i8i8bf16(a, a_s, b_nt, b_s, out):
            calls["deepgemm"] += 1
            self.assertTrue(a.is_contiguous())
            self.assertTrue(b_nt.is_contiguous())
            self.assertEqual(tuple(a_s.shape), (a.shape[0], 1))
            self.assertEqual(tuple(b_s.shape), (b_nt.shape[0], 1))
            acc = (a.float() @ b_nt.t().float()) * a_s.float() * b_s.t().float()
            out.copy_(acc.to(torch.bfloat16))

        def fake_int8_scaled_mm(a, b, a_s, b_s, out_dtype, bias=None):
            calls["fallback"] += 1
            acc = (
                (a.float() @ b.float())
                * a_s.reshape(-1, 1).float()
                * b_s.reshape(1, -1).float()
            )
            if bias is not None:
                acc = acc + bias.float()
            return acc.to(out_dtype)

        fake_ops = SimpleNamespace(gemm_nt_i8i8bf16=fake_gemm_nt_i8i8bf16)

        with (
            patch.object(
                sail_w8a8_linear,
                "per_token_quant_int8",
                side_effect=_per_token_quant_ref,
            ),
            patch.object(
                sail_w8a8_linear,
                "triton_scaled_mm",
                side_effect=fake_int8_scaled_mm,
            ),
            patch.dict(
                "sys.modules",
                {
                    "sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops": fake_ops
                },
            ),
        ):
            torch.manual_seed(7)
            w_nk = torch.randint(-64, 64, (64, 128), dtype=torch.int8)
            ws = (torch.rand(64, 1, dtype=torch.float32) + 0.1) / 32.0

            with self.subTest(case="empty_batch"):
                calls.update(deepgemm=0, fallback=0)
                empty_out = sail_apply_w8a8_int8_linear(
                    weight=w_nk.t(),
                    weight_scale=ws,
                    x=torch.empty((2, 0, 128), dtype=torch.bfloat16),
                    use_deepgemm=True,
                )
                self.assertEqual(tuple(empty_out.shape), (2, 0, 64))
                self.assertEqual(calls, {"deepgemm": 0, "fallback": 0})

            with self.subTest(case="aligned_deepgemm_vs_fallback_and_w8a8_method"):
                calls.update(deepgemm=0, fallback=0)
                bias = torch.randn(64, dtype=torch.bfloat16)
                x_3d = torch.randn(2, 5, 128, dtype=torch.bfloat16)[:, ::2, :]
                self.assertFalse(x_3d.is_contiguous())

                method = W8A8Int8LinearMethod(W8A8Int8Config({}))
                layer = torch.nn.Module()
                layer.weight = torch.nn.Parameter(w_nk.clone(), requires_grad=False)
                layer.weight_scale = torch.nn.Parameter(ws.clone(), requires_grad=False)
                with (
                    patch.object(w8a8_int8_mod, "_is_cpu", False),
                    patch.object(w8a8_int8_mod, "_is_cpu_arm64", False),
                    patch.object(w8a8_int8_mod, "_is_sail", True),
                    patch.object(
                        sail_w8a8_linear.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
                    ),
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                ):
                    method.process_weights_after_loading(layer)
                    out_dg = method.apply(layer, x_3d, bias=bias)

                self.assertTrue(method.use_sail_deepgemm)
                self.assertEqual(calls, {"deepgemm": 1, "fallback": 0})
                self.assertEqual(tuple(out_dg.shape), (2, 3, 64))

                out_fb = sail_apply_w8a8_int8_linear(
                    weight=layer.weight,
                    weight_scale=layer.weight_scale,
                    x=x_3d,
                    use_deepgemm=False,
                    bias=bias,
                )
                self.assertEqual(calls, {"deepgemm": 1, "fallback": 1})
                torch.testing.assert_close(out_dg, out_fb, rtol=1e-2, atol=2e-2)

            with self.subTest(case="unaligned_falls_back_to_int8_scaled_mm"):
                calls.update(deepgemm=0, fallback=0)
                unaligned_scheme = SAILCompressedTensorsW8A8Int8(
                    strategy=QuantizationStrategy.CHANNEL,
                    is_static_input_scheme=False,
                    input_symmetric=True,
                )
                unaligned_layer = torch.nn.Module()
                unaligned_layer.weight = torch.nn.Parameter(
                    torch.randint(-32, 32, (50, 100), dtype=torch.int8),
                    requires_grad=False,
                )
                unaligned_layer.weight_scale = torch.nn.Parameter(
                    torch.ones(50, 1, dtype=torch.float32) * 0.05, requires_grad=False
                )
                with (
                    patch.object(
                        sail_w8a8_linear.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
                    ),
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                ):
                    unaligned_scheme.process_weights_after_loading(unaligned_layer)
                    out_unaligned = unaligned_scheme.apply_weights(
                        unaligned_layer, torch.randn(4, 100, dtype=torch.bfloat16)
                    )
                self.assertFalse(unaligned_scheme.use_deepgemm)
                self.assertEqual(tuple(out_unaligned.shape), (4, 50))
                self.assertEqual(calls, {"deepgemm": 0, "fallback": 1})


if __name__ == "__main__":
    unittest.main()
