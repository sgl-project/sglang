"""CPU checks for Ascend projection layouts and output precision."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed.tensor  # Load registrations before scoped sys.modules patches.

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _unpack_scale(sf):
    if sf.dtype == torch.int16:
        return (sf.contiguous().view(torch.uint8).int() << 23).view(torch.float32)
    return sf


class TestDSV41DeepGemm(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.gemm import npu_deep_gemm

        self.ops = npu_deep_gemm
        vendor = ModuleType("deep_gemm")

        def bf16(a, b, out):
            out.copy_(a.float() @ b.float().T)

        def fp8(a, b, out, **kwargs):
            aq, sa = a
            bq, sb = b
            sa, sb = _unpack_scale(sa), _unpack_scale(sb)
            av = aq.float() * sa.repeat_interleave(32, -1)
            bv = bq.float() * sb.repeat_interleave(32, -1)
            out.copy_(av @ bv.T)

        def transform(sf, mn, k, *, recipe, is_sfa):
            # External contract: DeepGEMM-Ascend csrc/apis/layout.hpp,
            # check_sf_layout + transform_sf_into_required_layout. In particular,
            # recipe[1] describes B's INPUT scale rows, not its packed K layout.
            gran_mn = recipe[0 if is_sfa else 1]
            gran_k = recipe[2]
            self.assertEqual(gran_k, 32)
            self.assertEqual(sf.shape[-2], (mn + gran_mn - 1) // gran_mn)
            self.assertEqual(sf.shape[-1], (k + gran_k - 1) // gran_k)
            self.assertEqual(sf.dtype, torch.float32)
            self.assertTrue(torch.all((sf.view(torch.int32) & 0x7FFFFF) == 0))
            exponents = (sf.view(torch.int32) >> 23).to(torch.uint8)
            expanded = exponents.repeat_interleave(gran_mn, 0)[:mn]
            return expanded.contiguous().view(torch.int16).T.contiguous().T

        vendor.bf16_gemm_nt = bf16
        vendor.fp8_gemm_nt = fp8
        vendor.transform_sf_into_required_layout = transform
        self.enterContext(patch.dict(sys.modules, {"deep_gemm": vendor}))

    def test_lm_head_preserves_fp32_accumulation_and_output_buffer(self):
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        w = torch.randn(128, 64, dtype=torch.bfloat16)
        out = torch.empty(3, 128)
        y = self.ops.npu_bf16_gemm(x, w, out=out)
        self.assertIs(y, out)
        torch.testing.assert_close(y, x.float() @ w.float().T)
        self.assertGreater((y - y.bfloat16().float()).abs().max().item(), 0)

    def test_lm_head_does_not_use_bf16_or_noncontiguous_output_buffer(self):
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        w = torch.randn(128, 64, dtype=torch.bfloat16)
        for out in (torch.empty(3, 128, dtype=torch.bfloat16), torch.empty(128, 3).T):
            y = self.ops.npu_bf16_gemm(x, w, out=out)
            self.assertIsNot(y, out)
            self.assertEqual(y.dtype, torch.float32)
            torch.testing.assert_close(y, x.float() @ w.float().T)

    def test_zero_rows_do_not_launch_vendor_kernels(self):
        vendor = sys.modules["deep_gemm"]
        vendor.bf16_gemm_nt = vendor.fp8_gemm_nt = lambda *a, **k: self.fail(
            "empty launch"
        )
        x = torch.empty(0, 64, dtype=torch.bfloat16)
        self.assertEqual(
            self.ops.npu_bf16_gemm(x, torch.empty(128, 64, dtype=x.dtype)).shape,
            (0, 128),
        )
        self.assertEqual(
            self.ops.npu_fp8_gemm(
                (x.to(torch.float8_e4m3fn), torch.empty(0, 2)),
                (torch.empty(128, 64, dtype=torch.float8_e4m3fn), torch.empty(128, 2)),
            ).shape,
            (0, 128),
        )

    def test_wq_b_checkpoint_and_cann_layouts_preserve_values(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        w = torch.randn(128, 64).to(torch.float8_e4m3fn)
        exponents = torch.randint(123, 130, (128, 2), dtype=torch.uint8)
        sf = (exponents.int() << 23).view(torch.float32)
        for layer in (
            SimpleNamespace(weight=w, weight_scale_inv=exponents),
            SimpleNamespace(weight=w, weight_scale_inv=exponents.reshape(128, 1, 2)),
            SimpleNamespace(
                weight=w.T,
                weight_scale_inv=exponents.reshape(128, 1, 2).transpose(0, 1),
            ),
            SimpleNamespace(weight=w, weight_scale=exponents),
        ):
            prepared = prepare_fp8_projection(layer, input_size=64, output_size=128)
            self.assertIsNotNone(prepared)
            torch.testing.assert_close(prepared[0].float(), w.float())
            torch.testing.assert_close(_unpack_scale(prepared[1]), sf)
            x = torch.randn(3, 64).to(torch.float8_e4m3fn)
            xs = torch.rand(3, 2)
            y = self.ops.npu_fp8_gemm((x, xs), prepared)
            reference = (x.float() * xs.repeat_interleave(32, -1)) @ (
                w.float() * sf.repeat_interleave(32, -1)
            ).T
            torch.testing.assert_close(y, reference.bfloat16())

    def test_wq_b_unsupported_layout_has_no_stale_preparation(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        layer = SimpleNamespace(weight=torch.ones(128, 64, dtype=torch.bfloat16))
        self.assertIsNone(prepare_fp8_projection(layer, input_size=64, output_size=128))

    def test_wq_b_rejects_non_ue8m0_fp32_scales_for_all_shapes(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        w = torch.randn(128, 64).to(torch.float8_e4m3fn)
        ue8m0 = torch.tensor([0.25, 2.0] * 128).reshape(128, 2).float()
        for bad in (
            torch.full((128, 2), 0.3),
            -torch.ones(128, 2),
        ):
            for scale in (bad, bad.reshape(128, 1, 2)):
                layer = SimpleNamespace(weight=w, weight_scale_inv=scale)
                self.assertIsNone(
                    prepare_fp8_projection(layer, input_size=64, output_size=128)
                )
        # DeepGEMM accepts any non-negative float with a zero mantissa,
        # including powers of two and zero.
        for good in (ue8m0, torch.zeros(128, 2)):
            for scale in (good, good.reshape(128, 1, 2)):
                layer = SimpleNamespace(weight=w, weight_scale_inv=scale)
                self.assertIsNotNone(
                    prepare_fp8_projection(layer, input_size=64, output_size=128)
                )

    def test_wq_b_dynamic_and_prequantized_inputs_match(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import apply_fp8_projection

        w = torch.randn(128, 64).to(torch.float8_e4m3fn)
        ws = torch.ones(128, 2)
        layer = SimpleNamespace(_npu_deepgemm_weight=(w, ws))
        qx = torch.randn(6, 64).to(torch.float8_e4m3fn)
        sf = torch.tensor([125, 128], dtype=torch.uint8).expand(6, 1, 2).contiguous()
        x = qx.float() * torch.tensor([0.25, 2.0]).repeat_interleave(32)
        expected = (x @ w.float().T).bfloat16()
        npu = SimpleNamespace(npu_dynamic_mx_quant=lambda value, **kw: (qx, sf))
        with patch.object(torch.ops, "npu", npu, create=True):
            y, bias = apply_fp8_projection(layer, x.bfloat16().reshape(2, 3, 64))
        self.assertIsNone(bias)
        torch.testing.assert_close(y, expected.reshape(2, 3, 128))
        y, _ = apply_fp8_projection(layer, (qx, sf))
        torch.testing.assert_close(y, expected)
        packed = sf.view(torch.int16).reshape(6, 1).T.contiguous().T
        y, _ = apply_fp8_projection(layer, (qx, packed))
        torch.testing.assert_close(y, expected)

    def test_wq_b_fallback_preserves_linear_output_and_bias(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import apply_fp8_projection

        linear = torch.nn.Linear(64, 128).to(torch.bfloat16)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        torch.testing.assert_close(apply_fp8_projection(linear, x), linear(x))

    def test_wq_b_block_ue8m0_expansion_is_exact(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        scale = torch.tensor([[125, 128]], dtype=torch.uint8)
        layer = SimpleNamespace(
            weight=torch.randn(128, 256).to(torch.float8_e4m3fn),
            weight_scale_inv=scale,
            quant_method=SimpleNamespace(
                quant_config=SimpleNamespace(
                    weight_block_size=[128, 128], scale_fmt="ue8m0"
                )
            ),
        )
        _, sf = prepare_fp8_projection(layer, input_size=256, output_size=128)
        torch.testing.assert_close(
            _unpack_scale(sf), torch.tensor([0.25] * 4 + [2.0] * 4).expand(128, 8)
        )
        layer.quant_method.quant_config.scale_fmt = "float32"
        layer.weight_scale_inv = scale.float()
        self.assertIsNone(
            prepare_fp8_projection(layer, input_size=256, output_size=128)
        )

    def test_wq_b_runtime_geometries_pack_per_row_scales(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        for n, k in (
            (4096, 1280),
            (32768, 1280),
            (36864, 1280),
            (25600, 6144),
            (5120, 15360),
        ):
            with self.subTest(n=n, k=k):
                exponents = (
                    torch.arange(n)[:, None] % 7
                    + torch.arange(k // 32)[None, :] % 5
                    + 123
                ).to(torch.uint8)
                layer = SimpleNamespace(
                    weight=torch.empty(n, k, dtype=torch.float8_e4m3fn),
                    weight_scale_inv=(
                        exponents.reshape(n, k // 64, 2)
                        if n in (25600, 5120)
                        else exponents
                    ),
                )
                _, packed = prepare_fp8_projection(layer, input_size=k, output_size=n)
                self.assertEqual(packed.dtype, torch.int16)
                self.assertEqual(packed.shape, (n, k // 64))
                self.assertEqual(packed.stride(), (1, n))
                torch.testing.assert_close(
                    _unpack_scale(packed), (exponents.int() << 23).view(torch.float32)
                )

    def test_model_and_switch_selection(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4.gemm import projection_enabled

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        config = SimpleNamespace(model_type="deepseek_v41", hidden_size=5120)
        with patch.dict(sys.modules, {hardware.__name__: hardware}):
            for lm_head, flag in (
                (True, envs.SGLANG_NPU_DSV41_BF16_LM_HEAD),
                (False, envs.SGLANG_NPU_DSV41_FP8_WQ_B),
            ):
                with flag.override(True):
                    self.assertTrue(
                        projection_enabled(
                            config, projection="lm_head" if lm_head else "wq_b"
                        )
                    )
                with flag.override(False):
                    self.assertFalse(
                        projection_enabled(
                            config, projection="lm_head" if lm_head else "wq_b"
                        )
                    )
            config.model_type = "deepseek_v4"
            self.assertFalse(projection_enabled(config, projection="lm_head"))
            config.model_type = "deepseek_v41"
            hardware.is_npu_arch35 = lambda: False
            self.assertFalse(projection_enabled(config, projection="wq_b"))

    def test_empty_prequantized_and_batched_wq_b(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import apply_fp8_projection

        layer = SimpleNamespace(_npu_deepgemm_weight=(torch.empty(128, 64), None))
        for x, shape in (
            (torch.empty(2, 0, 64, dtype=torch.bfloat16), (2, 0, 128)),
            (
                (
                    torch.empty(0, 64, dtype=torch.float8_e4m3fn),
                    torch.empty(0, 1, 2, dtype=torch.uint8),
                ),
                (0, 128),
            ),
        ):
            y, _ = apply_fp8_projection(layer, x)
            self.assertEqual(y.shape, shape)
            self.assertEqual(y.dtype, torch.bfloat16)

    def test_engram_projection_switch_is_independent_of_wq_b(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4.gemm import projection_enabled

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        config = SimpleNamespace(model_type="deepseek_v41", hidden_size=5120)
        with patch.dict(sys.modules, {hardware.__name__: hardware}):
            with envs.SGLANG_NPU_DSV41_FP8_WQ_B.override(False):
                with envs.SGLANG_NPU_DSV41_FP8_ENGRAM.override(True):
                    self.assertTrue(projection_enabled(config, projection="engram"))
                with envs.SGLANG_NPU_DSV41_FP8_ENGRAM.override(False):
                    self.assertFalse(projection_enabled(config, projection="engram"))

    def test_dspark_main_projection_switch_and_model_gate(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4.gemm import projection_enabled

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        config = SimpleNamespace(model_type="deepseek_v41", hidden_size=5120)
        with patch.dict(sys.modules, {hardware.__name__: hardware}):
            with envs.SGLANG_NPU_DSV41_FP8_WQ_B.override(False):
                with envs.SGLANG_NPU_DSV41_FP8_DSPARK_MAIN_PROJ.override(True):
                    self.assertTrue(
                        projection_enabled(config, projection="dspark_main")
                    )
                    config.hidden_size = 7168
                    self.assertFalse(
                        projection_enabled(config, projection="dspark_main")
                    )
                    config.hidden_size = 5120
                with envs.SGLANG_NPU_DSV41_FP8_DSPARK_MAIN_PROJ.override(False):
                    self.assertFalse(
                        projection_enabled(config, projection="dspark_main")
                    )

    def test_bf16_head_gate_keeps_other_formats_on_original_path(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import can_use_bf16_head

        x = torch.empty(8, 64, dtype=torch.bfloat16)
        w = torch.empty(128, 64, dtype=torch.bfloat16)
        self.assertTrue(can_use_bf16_head(x, w))
        for other_x, other_w in (
            (x.float(), w),
            (x, w.float()),
            (x, w[:127]),
            (x, w.T),
            (x.unsqueeze(0), w),
        ):
            self.assertFalse(can_use_bf16_head(other_x, other_w))


if __name__ == "__main__":
    unittest.main()
