# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SAIL W8A8 INT8 dense linear helpers and compressed-tensors scheme."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.kernels.ops.quantization import int8_kernel as int8_kernel_mod
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization import (
    w8a8_int8_linear as sail_w8a8_linear,
)
from sglang.srt.hardware_backend.sail.quantization.w8a8_int8_linear import (
    SAILCompressedTensorsW8A8Int8,
    can_use_sail_deepgemm_int8_linear,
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
from sglang.test.layer_ut_utils import make_compressed_tensors_w8a8_int8_config
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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


def _build_scheme_layer(*, strategy: str, partitions: list[int], k: int):
    scheme = SAILCompressedTensorsW8A8Int8(
        strategy=strategy,
        is_static_input_scheme=False,
        input_symmetric=True,
    )
    layer = torch.nn.Module()
    scheme.create_weights(
        layer=layer,
        output_partition_sizes=partitions,
        input_size_per_partition=k,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )
    return scheme, layer


def _scaled_mm_fp32(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_nk: torch.Tensor,
    b_s: torch.Tensor,
) -> torch.Tensor:
    return (a_q.float() @ b_nk.t().float()) * a_s.reshape(-1, 1) * b_s.reshape(1, -1)


class TestSailW8A8Int8Linear(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(int8_kernel_mod, "_is_cpu", True))
        stack.enter_context(
            patch.object(
                sail_w8a8_linear.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
            )
        )
        stack.enter_context(envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True))

    def test_compressed_tensors_routing(self):
        probe_layer = torch.nn.Linear(16, 16)
        for name, expected_strategy in (
            ("channel", QuantizationStrategy.CHANNEL),
            ("tensor", QuantizationStrategy.TENSOR),
        ):
            cfg = make_compressed_tensors_w8a8_int8_config(name)
            with self.subTest(sail=True, strategy=name), _patch_ct_platform(sail=True):
                scheme = cfg.get_linear_scheme(
                    probe_layer, layer_name="model.layers.0.mlp.fc1"
                )
                self.assertIsInstance(scheme, SAILCompressedTensorsW8A8Int8)
                self.assertEqual(scheme.strategy, expected_strategy)

        with _patch_ct_platform(sail=False):
            scheme = make_compressed_tensors_w8a8_int8_config(
                "channel"
            ).get_linear_scheme(probe_layer, layer_name="model.layers.0.mlp.fc1")
            self.assertIs(type(scheme), CompressedTensorsW8A8Int8)

        rejected_cases = (
            (
                "static_tensor",
                make_compressed_tensors_w8a8_int8_config(
                    act_strategy="tensor", dynamic=False
                ),
            ),
            (
                "asymmetric_token",
                make_compressed_tensors_w8a8_int8_config(symmetric=False),
            ),
        )
        for name, cfg in rejected_cases:
            with (
                self.subTest(rejected=name),
                _patch_ct_platform(sail=True),
                self.assertRaisesRegex(
                    NotImplementedError, "dynamic symmetric per-token"
                ),
            ):
                cfg.get_linear_scheme(probe_layer, layer_name="model.layers.0.mlp.fc1")

    def test_can_use_sail_deepgemm_int8_linear_gates(self):
        # (48, 80) is 16-aligned but not 32-aligned; (128, 24) and (24, 64) are
        # 8-aligned but not 16-aligned, pinning _DEEPGEMM_INT8_ALIGNMENT == 16.
        cases = (
            (True, True, 48, 80, True),
            (False, True, 128, 64, False),
            (True, False, 128, 64, False),
            (True, True, 24, 64, False),
            (True, True, 128, 24, False),
        )
        for jit_enabled, dense_env, k, n, expected in cases:
            with (
                self.subTest(jit=jit_enabled, dense=dense_env, k=k, n=n),
                patch.object(
                    sail_w8a8_linear.deep_gemm_wrapper,
                    "ENABLE_JIT_DEEPGEMM",
                    jit_enabled,
                ),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense_env),
            ):
                self.assertEqual(
                    can_use_sail_deepgemm_int8_linear(k=k, n=n),
                    expected,
                )

        scheme, layer = _build_scheme_layer(
            strategy=QuantizationStrategy.CHANNEL, partitions=[48, 48], k=128
        )
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(False):
            scheme.process_weights_after_loading(layer)
        self.assertFalse(scheme.use_deepgemm)

    def test_process_weights_after_loading_channel(self):
        torch.manual_seed(0)
        scheme, layer = _build_scheme_layer(
            strategy=QuantizationStrategy.CHANNEL, partitions=[48, 48], k=128
        )
        raw_w = torch.randint(-127, 128, (96, 128), dtype=torch.int8)
        raw_s = torch.rand(96, 1, dtype=torch.float32) + 1e-3
        layer.weight.data.copy_(raw_w)
        layer.weight_scale.data.copy_(raw_s)
        scheme.process_weights_after_loading(layer)

        self.assertTrue(scheme.use_deepgemm)
        self.assertEqual(tuple(layer.weight.shape), (128, 96))
        self.assertTrue(layer.weight.t().is_contiguous())
        self.assertTrue(torch.equal(layer.weight.t(), raw_w))
        self.assertTrue(torch.equal(layer.weight_scale, raw_s))

    def test_process_weights_after_loading_tensor(self):
        # Boundary values 124..127 wrap to -128 if routed through float8_e4m3fn.
        row = torch.tensor(
            [124, 125, 126, 127, -127, -128, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            dtype=torch.int8,
        )
        scheme, layer = _build_scheme_layer(
            strategy=QuantizationStrategy.TENSOR, partitions=[4, 4], k=16
        )
        raw_w = row.repeat(8, 1)
        layer.weight.data.copy_(raw_w)
        layer.weight_scale.data.copy_(torch.tensor([0.01, 0.04], dtype=torch.float32))
        scheme.process_weights_after_loading(layer)

        expected_scales = torch.tensor([[0.01]] * 4 + [[0.04]] * 4, dtype=torch.float32)
        self.assertEqual(tuple(layer.weight.shape), (16, 8))
        self.assertTrue(torch.equal(layer.weight.t(), raw_w))
        self.assertTrue(torch.equal(layer.weight_scale, expected_scales))

    @contextmanager
    def _mock_gemm_backends(self):
        calls = {"deepgemm": 0, "triton": 0}
        real_quant = sail_w8a8_linear.per_token_quant_int8

        def checked_per_token_quant(x):
            self.assertTrue(x.is_contiguous())
            return real_quant(x)

        def fake_gemm_nt_i8i8bf16(a, a_s, b_nt, b_s, out):
            calls["deepgemm"] += 1
            self.assertTrue(b_nt.is_contiguous())
            self.assertEqual(tuple(a_s.shape), (a.shape[0], 1))
            self.assertEqual(tuple(b_s.shape), (b_nt.shape[0], 1))
            out.copy_(_scaled_mm_fp32(a, a_s, b_nt, b_s).to(torch.bfloat16))

        def fake_triton_scaled_mm(a, b, a_s, b_s, out_dtype, bias=None):
            calls["triton"] += 1
            acc = _scaled_mm_fp32(a, a_s, b.t(), b_s)
            if bias is not None:
                acc = acc + bias.float()
            return acc.to(out_dtype)

        fake_ops = SimpleNamespace(gemm_nt_i8i8bf16=fake_gemm_nt_i8i8bf16)
        with (
            patch.object(
                sail_w8a8_linear,
                "per_token_quant_int8",
                side_effect=checked_per_token_quant,
            ),
            patch.object(
                sail_w8a8_linear,
                "triton_scaled_mm",
                side_effect=fake_triton_scaled_mm,
            ),
            patch.dict(
                "sys.modules",
                {
                    "sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops": fake_ops
                },
            ),
        ):
            yield calls

    def test_empty_batch_skips_gemm_kernels(self):
        w_nk = torch.zeros((64, 128), dtype=torch.int8)
        ws = torch.ones((64, 1), dtype=torch.float32)
        with self._mock_gemm_backends() as calls:
            out = sail_apply_w8a8_int8_linear(
                weight=w_nk.t(),
                weight_scale=ws,
                x=torch.empty((2, 0, 128), dtype=torch.float16),
                use_deepgemm=True,
            )
        self.assertEqual(tuple(out.shape), (2, 0, 64))
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(calls, {"deepgemm": 0, "triton": 0})

    def test_w8a8_method_deepgemm_with_and_without_bias(self):
        torch.manual_seed(7)
        w_nk = torch.randint(-64, 64, (48, 64), dtype=torch.int8)
        ws = (torch.rand(48, 1, dtype=torch.float32) + 0.1) / 32.0
        bias = torch.randn(48, dtype=torch.float16)
        # Column slice keeps reshape(-1, 64) non-contiguous until .contiguous().
        x = torch.randn(2, 3, 128, dtype=torch.float16)[:, :, :64]
        x_q, x_s = sail_w8a8_linear.per_token_quant_int8(x.reshape(-1, 64).contiguous())
        base_fp16 = (
            _scaled_mm_fp32(x_q, x_s, w_nk, ws)
            .to(torch.bfloat16)
            .to(torch.float16)
            .view(2, 3, 48)
        )

        for use_bias in (False, True):
            with self.subTest(use_bias=use_bias):
                method = W8A8Int8LinearMethod(W8A8Int8Config({}))
                layer = torch.nn.Module()
                layer.weight = torch.nn.Parameter(w_nk.clone(), requires_grad=False)
                layer.weight_scale = torch.nn.Parameter(ws.clone(), requires_grad=False)
                cur_bias = bias if use_bias else None

                with (
                    self._mock_gemm_backends() as calls,
                    patch.object(w8a8_int8_mod, "_is_cpu", False),
                    patch.object(w8a8_int8_mod, "_is_cpu_arm64", False),
                    patch.object(w8a8_int8_mod, "_is_sail", True),
                ):
                    method.process_weights_after_loading(layer)
                    out = method.apply(layer, x, bias=cur_bias)

                self.assertTrue(method.use_sail_deepgemm)
                self.assertEqual(calls, {"deepgemm": 1, "triton": 0})
                self.assertEqual(out.dtype, torch.float16)
                expected = base_fp16 + bias if use_bias else base_fp16
                self.assertTrue(torch.equal(out, expected))

    def test_unaligned_scheme_dispatches_triton_scaled_mm(self):
        torch.manual_seed(11)
        scheme, layer = _build_scheme_layer(
            strategy=QuantizationStrategy.CHANNEL, partitions=[50], k=64
        )
        w_nk = torch.randint(-32, 32, (50, 64), dtype=torch.int8)
        ws = torch.full((50, 1), 0.05, dtype=torch.float32)
        bias = torch.randn(50, dtype=torch.bfloat16)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        layer.weight.data.copy_(w_nk)
        layer.weight_scale.data.copy_(ws)

        with self._mock_gemm_backends() as calls:
            scheme.process_weights_after_loading(layer)
            out = scheme.apply_weights(layer, x, bias=bias)

        self.assertFalse(scheme.use_deepgemm)
        self.assertEqual(calls, {"deepgemm": 0, "triton": 1})
        x_q, x_s = sail_w8a8_linear.per_token_quant_int8(x)
        oracle = (_scaled_mm_fp32(x_q, x_s, w_nk, ws) + bias.float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(out, oracle))


if __name__ == "__main__":
    unittest.main()
