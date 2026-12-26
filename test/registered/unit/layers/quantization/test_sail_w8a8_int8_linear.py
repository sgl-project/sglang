# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SAIL W8A8 INT8 dense linear helpers and compressed-tensors scheme."""

import unittest
from contextlib import contextmanager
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
from sglang.srt.layers.linear import QKVParallelLinear, ReplicatedLinear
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
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import make_compressed_tensors_w8a8_int8_config
from sglang.test.test_utils import CustomTestCase, published_topology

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


def _build_scheme_layer(
    *,
    strategy: str,
    partitions: list[int],
    k: int,
    layer: torch.nn.Module | None = None,
):
    scheme = SAILCompressedTensorsW8A8Int8(
        strategy=strategy,
        is_static_input_scheme=False,
        input_symmetric=True,
    )
    if layer is None:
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
        self.enterContext(patch.object(int8_kernel_mod, "_is_cpu", True))
        self.enterContext(
            patch.object(
                sail_w8a8_linear.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
            )
        )
        self.enterContext(envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True))

    def test_compressed_tensors_routing(self):
        """Mixed INT8 weights and FP8 activations must not select INT8 schemes."""
        probe_layer = torch.nn.Linear(16, 16)
        invalid_activation = "dynamic symmetric per-token"
        mixed_types = "No compressed-tensors compatible scheme"
        static = {"act_strategy": "tensor", "dynamic": False}

        with _patch_ct_platform(sail=False):
            scheme = make_compressed_tensors_w8a8_int8_config(
                "channel"
            ).get_linear_scheme(probe_layer, layer_name="model.layers.0.mlp.fc1")
            self.assertIs(type(scheme), CompressedTensorsW8A8Int8)

        with _patch_ct_platform(sail=True):
            for name, expected_strategy in (
                ("channel", QuantizationStrategy.CHANNEL),
                ("tensor", QuantizationStrategy.TENSOR),
            ):
                with self.subTest(sail=True, strategy=name):
                    cfg = make_compressed_tensors_w8a8_int8_config(name)
                    scheme = cfg.get_linear_scheme(
                        probe_layer, layer_name="model.layers.0.mlp.fc1"
                    )
                    self.assertIsInstance(scheme, SAILCompressedTensorsW8A8Int8)
                    self.assertEqual(scheme.strategy, expected_strategy)

            for options, pattern in (
                (static, invalid_activation),
                ({"symmetric": False}, invalid_activation),
                ({"act_type": "float"}, mixed_types),
                ({**static, "act_type": "float"}, mixed_types),
            ):
                with self.subTest(**options):
                    cfg = make_compressed_tensors_w8a8_int8_config(**options)
                    with self.assertRaisesRegex(NotImplementedError, pattern):
                        cfg.get_linear_scheme(
                            probe_layer, layer_name="model.layers.0.mlp.fc1"
                        )

            moe_cfg = make_compressed_tensors_w8a8_int8_config(act_type="float")
            with self.assertRaisesRegex(RuntimeError, "Unsupported FusedMoe scheme"):
                moe_cfg._get_moe_scheme_from_dict(
                    moe_cfg.target_scheme_map["Linear"], None
                )

    def test_can_use_sail_deepgemm_int8_linear_gates(self):
        # (48, 80) is 16-aligned but not 32-aligned;
        # 24 is 8-aligned but not 16-aligned, pinning the 16-element boundary.
        cases = (
            (True, True, 48, 80, True),
            (False, True, 128, 64, False),
            (True, False, 128, 64, False),
            (True, True, 24, 64, False),
            (True, True, 128, 24, False),
            (True, True, 0, 64, False),
            (True, True, 64, 0, False),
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
        self.assertTrue(torch.equal(layer.weight, raw_w))
        self.assertTrue(torch.equal(layer.weight_scale, raw_s))

    def test_process_weights_after_loading_tensor(self):
        # Boundary values 124..127 wrap to -128 if routed through float8_e4m3fn.
        row = torch.tensor(
            [124, 125, 126, 127, -127, -128, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            dtype=torch.int8,
        )
        raw_w = row.repeat(15, 1)
        raw_s = torch.tensor([0.01, 0.04], dtype=torch.float32)

        # Sharded loaders run process_weights_after_loading before copying state_dict.
        with torch.device("meta"):
            scheme, layer = _build_scheme_layer(
                strategy=QuantizationStrategy.TENSOR, partitions=[4, 11], k=16
            )
        layer.to_empty(device="cpu")
        layer.weight.data.copy_(raw_w)
        layer.weight_scale.data.zero_()
        scheme.process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.weight, raw_w))

        raw_w = raw_w.flip(1)
        layer.state_dict()["weight"].copy_(raw_w)
        layer.state_dict()["weight_scale"].copy_(raw_s)
        self.assertEqual(set(layer.state_dict()), {"weight", "weight_scale"})

        x = torch.eye(16, dtype=torch.bfloat16).t()
        with (
            self._mock_gemm_backends(expected_layer=layer) as calls,
            patch.object(
                sail_w8a8_linear,
                "per_token_quant_int8_with_weight_scales",
                wraps=sail_w8a8_linear.per_token_quant_int8_with_weight_scales,
            ) as spy_fused_quant,
        ):
            out = scheme.apply_weights(layer, x)
        self.assertEqual(spy_fused_quant.call_count, 1)
        self.assertEqual(calls, {"deepgemm": 0, "triton": 1})
        scales = torch.tensor([0.01] * 4 + [0.04] * 11, dtype=torch.float32)
        oracle = (raw_w.t().float() * scales).to(torch.bfloat16)
        torch.testing.assert_close(out, oracle, rtol=0, atol=0)

    @contextmanager
    def _mock_gemm_backends(self, expected_layer=None, fused_bias: bool | None = None):
        calls = {"deepgemm": 0, "triton": 0}
        real_quant = sail_w8a8_linear.per_token_quant_int8

        def check_storage(w_view, b_s):
            if expected_layer is not None:
                self.assertEqual(w_view.data_ptr(), expected_layer.weight.data_ptr())
                if expected_layer.weight_scale.ndim == 2:
                    self.assertEqual(
                        b_s.data_ptr(), expected_layer.weight_scale.data_ptr()
                    )

        def checked_per_token_quant(x):
            self.assertTrue(x.is_contiguous())
            return real_quant(x)

        def fake_gemm_nt_i8i8bf16(a, a_s, b_nt, b_s, out):
            calls["deepgemm"] += 1
            check_storage(b_nt, b_s)
            self.assertTrue(b_nt.is_contiguous())
            self.assertTrue(b_s.is_contiguous())
            self.assertEqual(tuple(a_s.shape), (a.shape[0], 1))
            self.assertEqual(tuple(b_s.shape), (b_nt.shape[0], 1))
            out.copy_(_scaled_mm_fp32(a, a_s, b_nt, b_s).to(torch.bfloat16))

        def fake_triton_scaled_mm(a, b, a_s, b_s, out_dtype, bias=None):
            calls["triton"] += 1
            check_storage(b, b_s)
            out = _scaled_mm_fp32(a, a_s, b.t(), b_s).to(out_dtype)
            if fused_bias is not None:
                self.assertEqual(bias is not None, fused_bias)
            if bias is not None:
                self.assertEqual(bias.dtype, out_dtype)
                self.assertTrue(bias.is_contiguous())
                out = out + bias
            return out

        fake_ops = SimpleNamespace(gemm_nt_i8i8bf16=fake_gemm_nt_i8i8bf16)
        with (
            patch.object(
                sail_w8a8_linear, "per_token_quant_int8", checked_per_token_quant
            ),
            patch.object(sail_w8a8_linear, "triton_scaled_mm", fake_triton_scaled_mm),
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
            zero_n = sail_apply_w8a8_int8_linear(
                weight=torch.empty((128, 0), dtype=torch.int8),
                weight_scale=torch.empty((0, 1), dtype=torch.float32),
                x=torch.ones((2, 128), dtype=torch.float16),
                use_deepgemm=True,
            )
        self.assertEqual(tuple(out.shape), (2, 0, 64))
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(tuple(zero_n.shape), (2, 0))
        self.assertEqual(zero_n.dtype, torch.float16)
        self.assertEqual(calls, {"deepgemm": 0, "triton": 0})
        with self.assertRaisesRegex(ValueError, "Expected input last dim 128, got 32"):
            sail_apply_w8a8_int8_linear(
                weight=w_nk.t(),
                weight_scale=ws,
                x=torch.empty((0, 32), dtype=torch.float16),
                use_deepgemm=True,
            )

    def test_w8a8_method_deepgemm_with_and_without_bias(self):
        torch.manual_seed(7)
        w_nk = torch.randint(-64, 64, (48, 64), dtype=torch.int8)
        ws = (torch.rand(48, 1, dtype=torch.float32) + 0.1) / 32.0
        bias = torch.randn(48, dtype=torch.bfloat16)
        # Column slice keeps reshape(-1, 64) non-contiguous until .contiguous().
        x = torch.randn(2, 3, 128, dtype=torch.bfloat16)[:, :, :64]
        x_q, x_s = sail_w8a8_linear.per_token_quant_int8(x.reshape(-1, 64).contiguous())
        base_bf16 = (
            _scaled_mm_fp32(x_q, x_s, w_nk, ws).to(torch.bfloat16).view(2, 3, 48)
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
                self.assertEqual(out.dtype, torch.bfloat16)
                expected = base_bf16 + bias if use_bias else base_bf16
                self.assertTrue(torch.equal(out, expected))

    def test_fp16_routes_to_triton_and_avoids_bf16_overflow(self):
        """Finite FP16 products and FP32 bias cancellation must remain finite."""
        w_nk = (64 * torch.eye(16, dtype=torch.int32)).to(torch.int8)
        x = torch.full((1, 16), 1023.0, dtype=torch.float16)
        expected = torch.full((1, 16), 65472.0, dtype=torch.float16)

        for strategy in (QuantizationStrategy.CHANNEL, QuantizationStrategy.TENSOR):
            with self.subTest(scheme=strategy):
                scheme, layer = _build_scheme_layer(
                    strategy=strategy, partitions=[16], k=16
                )
                layer.weight.data.copy_(w_nk)
                layer.weight_scale.data.fill_(1.0)
                with self._mock_gemm_backends(expected_layer=layer) as calls:
                    scheme.process_weights_after_loading(layer)
                    out = scheme.apply_weights(layer, x)
                self.assertTrue(scheme.use_deepgemm)
                self.assertEqual(calls, {"deepgemm": 0, "triton": 1})
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

        with self._mock_gemm_backends(fused_bias=False) as calls:
            cancelled = sail_apply_w8a8_int8_linear(
                weight=(-w_nk).t(),
                weight_scale=torch.ones((16, 1), dtype=torch.float32),
                x=x,
                use_deepgemm=True,
                bias=torch.full((32,), 65536.0, dtype=torch.float32)[::2],
            )
        self.assertEqual(calls, {"deepgemm": 0, "triton": 1})
        torch.testing.assert_close(cancelled, torch.full_like(x, 64.0), rtol=0, atol=0)

    def test_weight_checker_reset_preserves_scale_indices(self):
        """Reset and checkpoint restore must preserve split-scale lookups."""
        layer = torch.nn.Module()
        layer.register_buffer("existing_buf", torch.tensor([7]), persistent=False)
        layer._weight_checker_ignored_buffers = ("existing_buf",)
        scheme, _ = _build_scheme_layer(
            strategy=QuantizationStrategy.TENSOR,
            partitions=[4, 11],
            k=16,
            layer=layer,
        )
        layer.weight.data.copy_(torch.arange(1, 17, dtype=torch.int8).repeat(15, 1))
        layer.weight_scale.data.copy_(torch.tensor([0.01, 0.04], dtype=torch.float32))
        scheme.process_weights_after_loading(layer)

        checkpoint = {k: v.clone() for k, v in layer.state_dict().items()}
        x = torch.eye(16, dtype=torch.bfloat16)
        with self._mock_gemm_backends(expected_layer=layer):
            expected = scheme.apply_weights(layer, x)
        with published_topology():
            checker = WeightChecker(get_model=lambda: layer)
            checker.handle("reset_tensors", role="target")
            layer.load_state_dict(checkpoint)
            raw_info = checker.handle("raw_checksum", role="target")
        self.assertEqual(layer.existing_buf.item(), 7)
        self.assertEqual(set(raw_info["checksums"]), {"weight", "weight_scale"})
        with self._mock_gemm_backends(expected_layer=layer):
            torch.testing.assert_close(
                scheme.apply_weights(layer, x), expected, rtol=0, atol=0
            )

    def test_unaligned_scheme_dispatches_triton_scaled_mm(self):
        torch.manual_seed(11)
        scheme, layer = _build_scheme_layer(
            strategy=QuantizationStrategy.CHANNEL, partitions=[50], k=64
        )
        w_nk = torch.randint(-32, 32, (50, 64), dtype=torch.int8)
        ws = torch.full((50, 1), 0.05, dtype=torch.float32)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        layer.weight.data.copy_(w_nk)
        layer.weight_scale.data.copy_(ws)
        scheme.process_weights_after_loading(layer)
        self.assertFalse(scheme.use_deepgemm)
        x_q, x_s = sail_w8a8_linear.per_token_quant_int8(x)
        base_bf16 = _scaled_mm_fp32(x_q, x_s, w_nk, ws).to(torch.bfloat16)

        for bias_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(bias_dtype=bias_dtype):
                bias = torch.randn(100, dtype=bias_dtype)[::2]
                with self._mock_gemm_backends(
                    expected_layer=layer, fused_bias=bias_dtype == x.dtype
                ) as calls:
                    out = scheme.apply_weights(layer, x, bias=bias)
                self.assertEqual(calls, {"deepgemm": 0, "triton": 1})
                oracle = (base_bf16 + bias).to(torch.bfloat16)
                torch.testing.assert_close(out, oracle, rtol=0, atol=0)

    def test_linear_reload_preserves_buffers_and_scales(self):
        """In-place weight reloads preserve parameters, loaders, storage, and scales."""
        x = torch.eye(64, dtype=torch.bfloat16)
        qkv = (("q", 64), ("k", 32), ("v", 32))
        cases = (
            ("channel", qkv),
            ("tensor", qkv),
            ("tensor", ((None, 48),)),
        )

        for strategy, shards in cases:
            with self.subTest(strategy=strategy, partitions=len(shards)):
                cfg = make_compressed_tensors_w8a8_int8_config(strategy)
                with _patch_ct_platform(sail=True):
                    layer = (
                        QKVParallelLinear(
                            64,
                            16,
                            4,
                            2,
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=cfg,
                            parallel_group="replicated",
                        )
                        if len(shards) > 1
                        else ReplicatedLinear(
                            64,
                            48,
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=cfg,
                        )
                    )
                initial = [
                    (name, param, param.weight_loader)
                    for name, param in layer.named_parameters()
                ]

                def load_and_run(version: int):
                    gen = torch.Generator().manual_seed(version * 97)
                    parts = []
                    for i, (shard, rows) in enumerate(shards, 1):
                        w = torch.randint(
                            -64, 64, (rows, 64), generator=gen, dtype=torch.int8
                        )
                        s = (
                            torch.rand((rows, 1), generator=gen) / 64 + i * version / 32
                            if strategy == "channel"
                            else torch.tensor([i * version / 32], dtype=torch.float32)
                        )
                        args = () if shard is None else (shard,)
                        layer.weight.weight_loader(layer.weight, w, *args)
                        layer.weight_scale.weight_loader(layer.weight_scale, s, *args)
                        parts.append(w.t().float() * s.reshape(1, -1))
                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertEqual(
                        set(dict(layer.named_parameters())), {"weight", "weight_scale"}
                    )
                    for name, param, loader in initial:
                        self.assertIs(getattr(layer, name), param)
                        self.assertIs(param.weight_loader, loader)
                    with self._mock_gemm_backends(expected_layer=layer) as calls:
                        out, _ = layer(x)
                    self.assertEqual(calls, {"deepgemm": 1, "triton": 0})
                    torch.testing.assert_close(
                        out,
                        torch.cat(parts, dim=1).to(torch.bfloat16),
                        rtol=0,
                        atol=0,
                    )
                    ptrs = tuple(
                        t.data_ptr() for t in (*layer.parameters(), *layer.buffers())
                    )
                    return out, ptrs

                out_a, ptrs_a = load_and_run(1)
                out_b, ptrs_b = load_and_run(2)
                self.assertEqual(ptrs_a, ptrs_b)
                self.assertFalse(torch.equal(out_a, out_b))


if __name__ == "__main__":
    unittest.main()
