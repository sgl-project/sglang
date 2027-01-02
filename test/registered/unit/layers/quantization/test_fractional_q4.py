"""fractional_q4 (Muse Glimmer 1.5 INT4) weight math and CPU loading."""

import importlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.layers.quantization as quantization_pkg
from sglang.srt.hardware_backend.xpu.quantization.int4pack_utils import (
    unpack_awq_to_codes,
)
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.quantization import fractional_q4
from sglang.srt.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4EmbeddingMethod,
    FractionalQ4LinearMethod,
    FractionalQ4Weight,
    dequantize_fractional_q4,
    dequantize_ptq_vision_weights,
)
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GROUP_SIZE = 256


def _quantize_like_checkpoint(weight: torch.Tensor, group_size: int):
    """The checkpoint's export formula from qat_quantization_spec.json."""
    n, k = weight.shape
    grouped = weight.float().view(n, k // group_size, group_size)
    low, high = grouped.amin(-1), grouped.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = torch.clamp(span / 15.0, min=2**-24).half()
    offset = (low / scale.float()).half()
    codes = torch.round(
        grouped / scale.float()[..., None] - offset.float()[..., None]
    ).clamp(0, 15)
    codes = codes.view(n, k).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), scale, offset, codes


def _spec_dequant(codes, scale, offset, group_size):
    # Literal "dequant" expression from packed_quant_config.json.
    n, k = codes.shape
    return (
        (codes.float().view(n, k // group_size, group_size) + offset.float()[..., None])
        * scale.float()[..., None]
    ).view(n, k)


class TestFractionalQ4Math(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.weight = torch.randn(64, 2 * GROUP_SIZE) * 0.05
        self.packed, self.scale, self.offset, self.codes = _quantize_like_checkpoint(
            self.weight, GROUP_SIZE
        )

    def test_packed_layout_matches_spec(self):
        expected = _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE)
        got = dequantize_fractional_q4(
            self.packed, self.scale, self.offset, GROUP_SIZE, torch.float32
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_integer_zero_point_plus_residual_is_exact(self):
        weight = FractionalQ4Weight.from_packed(self.packed, self.scale, self.offset)
        n, k = weight.codes.shape
        integer_part = (
            weight.codes.float().view(n, -1, GROUP_SIZE)
            - weight.zero.float()[..., None]
        ) * weight.scale[..., None]
        rebuilt = (integer_part + weight.residual_scale[..., None]).view(n, k)
        expected = _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE)
        torch.testing.assert_close(rebuilt, expected, rtol=1e-6, atol=1e-7)
        # Keeps the integer GEMM close to the result instead of cancelling.
        self.assertLessEqual(
            (weight.residual_scale.abs() / weight.scale).max().item(), 0.5
        )

    def test_residual_correction_matches_dense_gemm(self):
        weight = FractionalQ4Weight.from_packed(self.packed, self.scale, self.offset)
        n, k = weight.codes.shape
        x = torch.randn(3, k)
        integer_weight = (
            (
                weight.codes.float().view(n, -1, GROUP_SIZE)
                - weight.zero.float()[..., None]
            )
            * weight.scale[..., None]
        ).view(n, k)
        group_sums = x.view(3, -1, GROUP_SIZE).sum(-1)
        out = x @ integer_weight.t() + group_sums @ weight.residual_scale.t()
        expected = (
            x @ _spec_dequant(self.codes, self.scale, self.offset, GROUP_SIZE).t()
        )
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_unsupported_platform_raises(self):
        # No dequantize-and-matmul fallback: only the platform int4 kernels run fractional_q4.
        with (
            mock.patch.object(fractional_q4, "is_cpu", return_value=False),
            mock.patch.object(fractional_q4, "is_xpu", return_value=False),
        ):
            with self.assertRaises(NotImplementedError):
                FractionalQ4LinearMethod(FractionalQ4Config(GROUP_SIZE))

    def test_registration_gated_by_cpu_or_xpu(self):
        try:
            for cpu_flag, xpu_flag, expected in (
                (False, False, False),
                (True, False, True),
                (False, True, True),
                (True, True, True),
            ):
                with (
                    self.subTest(is_cpu=cpu_flag, is_xpu=xpu_flag),
                    mock.patch("sglang.srt.utils.is_cpu", return_value=cpu_flag),
                    mock.patch("sglang.srt.utils.is_xpu", return_value=xpu_flag),
                ):
                    importlib.reload(quantization_pkg)
                    self.assertEqual(
                        "fractional_q4" in quantization_pkg.BASE_QUANTIZATION_METHODS,
                        expected,
                    )
                    self.assertEqual(
                        "fractional_q4" in quantization_pkg.QUANTIZATION_METHODS,
                        expected,
                    )
        finally:
            importlib.reload(quantization_pkg)

    def test_supported_act_dtypes_xpu_bf16_only(self):
        with mock.patch.object(fractional_q4, "is_xpu", return_value=True):
            self.assertEqual(
                FractionalQ4Config.get_supported_act_dtypes(), [torch.bfloat16]
            )
        with mock.patch.object(fractional_q4, "is_xpu", return_value=False):
            self.assertEqual(
                FractionalQ4Config.get_supported_act_dtypes(),
                [torch.bfloat16, torch.float16],
            )

    def test_xpu_kernel_rejects_float16(self):
        from sglang.srt.hardware_backend.xpu.quantization.fractional_q4_kernels import (
            FractionalQ4XPULinearKernel,
        )

        kernel = FractionalQ4XPULinearKernel(GROUP_SIZE)
        layer = SimpleNamespace(fractional_q4_dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            kernel.process_weights_after_loading(layer)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            kernel.apply(layer, torch.randn(2, GROUP_SIZE, dtype=torch.float16))

    def test_lm_head_quant_method_requires_packed_attrs(self):
        with mock.patch.object(
            fractional_q4, "_create_linear_kernel", return_value=SimpleNamespace()
        ):
            quant_method = FractionalQ4LinearMethod(FractionalQ4Config(GROUP_SIZE))
        packed_head = SimpleNamespace(
            weight_packed=self.packed, weight_scale=self.scale
        )
        self.assertTrue(should_apply_lm_head_quant_method(packed_head, quant_method))
        # Stale quant_method attached to a dense head or partially initialized head.
        for stale_head in (
            SimpleNamespace(weight=torch.empty(4, 4)),
            SimpleNamespace(weight_packed=self.packed),
            SimpleNamespace(weight_scale=self.scale),
        ):
            with self.subTest(stale_head=stale_head):
                self.assertFalse(
                    should_apply_lm_head_quant_method(stale_head, quant_method)
                )

    def test_awq_repack_round_trips(self):
        from sglang.srt.hardware_backend.cpu.quantization.fractional_q4_kernels import (
            _pack_awq_int32,
        )

        codes_t = self.codes.t().contiguous()  # [K, N]
        packed = _pack_awq_int32(codes_t)
        self.assertEqual(packed.dtype, torch.int32)
        torch.testing.assert_close(
            unpack_awq_to_codes(packed, codes_t.shape[0]), codes_t, rtol=0, atol=0
        )

    def test_embedding_rows_match_dequantized_table(self):
        method = FractionalQ4EmbeddingMethod(FractionalQ4Config(GROUP_SIZE))
        layer = SimpleNamespace(
            weight_packed=self.packed,
            weight_scale=self.scale,
            weight_offset=self.offset,
            fractional_q4_dtype=torch.bfloat16,
        )
        ids = torch.tensor([[3, 0], [63, 3]])
        table = dequantize_fractional_q4(
            self.packed, self.scale, self.offset, GROUP_SIZE, torch.bfloat16
        )
        torch.testing.assert_close(
            method.embedding(layer, ids), table[ids], rtol=0, atol=0
        )


class TestPtqVisionWeights(CustomTestCase):
    def _int4_affine(self, n=8, k=64, gs=32):
        codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        scale = torch.rand(n, k // gs).half() * 0.01
        minimum = -torch.rand(n, k // gs).half() * 0.05
        packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        expected = (
            codes.float().view(n, -1, gs) * scale.float()[..., None]
            + minimum.float()[..., None]
        ).view(n, k)
        return packed, scale, minimum, expected

    def test_folds_out_of_order_parts_and_passes_others_through(self):
        packed, scale, minimum, expected_q = self._int4_affine()
        int8_w = torch.randint(-127, 128, (8, 64), dtype=torch.int8)
        int8_s = torch.rand(8, 2).half() * 0.01
        expected_v = (int8_w.float().view(8, 2, 32) * int8_s.float()[..., None]).view(
            8, 64
        )
        lm_packed = torch.zeros(4, 128, dtype=torch.uint8)
        stream = [
            ("model.vision_tower.layers.0.attn.q_proj.weight_scale", scale),
            ("model.vision_tower.layers.0.attn.v_proj.weight_scale", int8_s),
            ("model.language_model.layers.0.mlp.up_proj.weight_packed", lm_packed),
            ("model.vision_tower.layers.0.attn.q_proj.bias", torch.ones(8)),
            ("model.vision_tower.layers.0.attn.q_proj.weight_min", minimum),
            ("model.vision_tower.layers.0.attn.v_proj.weight", int8_w),
            ("model.vision_tower.layers.0.attn.q_proj.weight_packed", packed),
        ]
        out = dict(
            dequantize_ptq_vision_weights(
                stream,
                is_vision_weight=lambda name: "vision_tower" in name,
                dtype=torch.float32,
            )
        )
        self.assertEqual(
            sorted(out),
            [
                "model.language_model.layers.0.mlp.up_proj.weight_packed",
                "model.vision_tower.layers.0.attn.q_proj.bias",
                "model.vision_tower.layers.0.attn.q_proj.weight",
                "model.vision_tower.layers.0.attn.v_proj.weight",
            ],
        )
        torch.testing.assert_close(
            out["model.vision_tower.layers.0.attn.q_proj.weight"], expected_q
        )
        torch.testing.assert_close(
            out["model.vision_tower.layers.0.attn.v_proj.weight"], expected_v
        )
        self.assertIs(
            out["model.language_model.layers.0.mlp.up_proj.weight_packed"], lm_packed
        )

    def test_incomplete_module_raises(self):
        packed, scale, _, _ = self._int4_affine()
        stream = [
            ("model.vision_tower.layers.0.mlp.fc1.weight_packed", packed),
            ("model.vision_tower.layers.0.mlp.fc1.weight_scale", scale),
        ]
        with self.assertRaisesRegex(ValueError, "mlp.fc1"):
            list(
                dequantize_ptq_vision_weights(
                    stream,
                    is_vision_weight=lambda name: "vision_tower" in name,
                    dtype=torch.bfloat16,
                )
            )


def _amx_kernel_available() -> bool:
    try:
        import sgl_kernel  # noqa: F401
    except ImportError:
        return False
    return cpu_has_amx_support()


@unittest.skipUnless(_amx_kernel_available(), "needs sgl_kernel CPU with AMX")
class TestFractionalQ4IntelAMX(CustomTestCase):
    def _build_amx_layer(self, n=96, k=3 * GROUP_SIZE, seed=0):
        from sglang.srt.hardware_backend.cpu.quantization.fractional_q4_kernels import (
            FractionalQ4IntelAMXLinearKernel,
        )

        torch.manual_seed(seed)
        packed, scale, offset, _ = _quantize_like_checkpoint(
            torch.randn(n, k) * 0.05, GROUP_SIZE
        )
        layer = torch.nn.Module()
        for name, value in (
            ("weight_packed", packed),
            ("weight_scale", scale),
            ("weight_offset", offset),
        ):
            layer.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )
        weight = dequantize_fractional_q4(
            packed, scale, offset, GROUP_SIZE, torch.float32
        )
        amx = FractionalQ4IntelAMXLinearKernel(GROUP_SIZE)
        amx.process_weights_after_loading(layer)
        return layer, amx, weight, packed, scale, offset

    def test_matches_reference_within_int8_activation_error(self):
        n, k = 96, 3 * GROUP_SIZE
        layer, amx, weight, _, _, _ = self._build_amx_layer(n=n, k=k, seed=0)
        bias = torch.randn(n, dtype=torch.float32) * 0.1
        # bf16 takes the AVX512 quantize + group-sum row pass, fp16 the scalar one.
        # m=(1, 5, 64) exercises small-m (<=4), small-m (>4), and BRGEMM paths.
        for dtype in (torch.bfloat16, torch.float16):
            for use_bias in (False, True):
                for m in (1, 5, 64):
                    x = torch.randn(m, k, dtype=dtype)
                    b = bias.to(dtype) if use_bias else None
                    ref = x.float() @ weight.t() + (b.float() if b is not None else 0.0)
                    got = amx.apply(layer, x, b).float()
                    # Per-token int8 activations bound the error to ~1% of the output scale.
                    err = (got - ref).abs().max() / ref.abs().max()
                    self.assertLess(
                        err.item(), 2e-2, f"M={m} dtype={dtype} bias={use_bias}"
                    )

    def test_residual_and_bias_template_paths(self):
        n, k = 96, 3 * GROUP_SIZE
        layer, _, full_weight, packed, scale, offset = self._build_amx_layer(
            n=n, k=k, seed=1
        )
        fq4 = FractionalQ4Weight.from_packed(packed, scale, offset)
        integer_weight = (
            (fq4.codes.float().view(n, -1, GROUP_SIZE) - fq4.zero.float()[..., None])
            * fq4.scale[..., None]
        ).view(n, k)
        bias = torch.randn(n, dtype=torch.float32) * 0.1
        for dtype in (torch.bfloat16, torch.float16):
            for use_residual in (False, True):
                ref_weight = full_weight if use_residual else integer_weight
                residual = layer.weight_residual if use_residual else None
                for use_bias in (False, True):
                    b = bias if use_bias else None
                    for m in (1, 5, 64):
                        x = torch.randn(m, k, dtype=dtype)
                        ref = x.float() @ ref_weight.t() + (b if b is not None else 0.0)
                        got = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                            x,
                            layer.weight_packed,
                            layer.weight_zero_point,
                            layer.weight_scale,
                            b,
                            residual,
                        ).float()
                        err = (got - ref).abs().max() / ref.abs().max()
                        self.assertLess(
                            err.item(),
                            2e-2,
                            f"M={m} dtype={dtype} bias={use_bias} residual={use_residual}",
                        )

    def test_invalid_num_groups_raises(self):
        n, k = 64, 2 * GROUP_SIZE
        layer, _, _, _, _, _ = self._build_amx_layer(n=n, k=k, seed=2)
        x = torch.randn(2, k, dtype=torch.bfloat16)
        nc, _, meta_bytes = layer.weight_zero_point.shape

        empty_qzeros = torch.empty(nc, 0, meta_bytes, dtype=torch.int8)
        with self.assertRaisesRegex(RuntimeError, "num_groups"):
            torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                x,
                layer.weight_packed,
                empty_qzeros,
                layer.weight_scale,
                None,
                None,
            )

        bad_qzeros = torch.zeros(nc, 3, meta_bytes, dtype=torch.int8)
        with self.assertRaisesRegex(RuntimeError, "num_groups"):
            torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                x,
                layer.weight_packed,
                bad_qzeros,
                layer.weight_scale,
                None,
                None,
            )


if __name__ == "__main__":
    unittest.main()
