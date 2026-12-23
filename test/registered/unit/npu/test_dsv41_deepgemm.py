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

        def transform(sf, mn, k, *, recipe, is_sfa, num_groups=None):
            # External contract: DeepGEMM-Ascend csrc/apis/layout.hpp,
            # check_sf_layout + transform_sf_into_required_layout. In particular,
            # recipe[1] describes B's INPUT scale rows, not its packed K layout.
            gran_mn = recipe[0 if is_sfa else 1]
            gran_k = recipe[2]
            self.assertEqual(gran_k, 32)
            if num_groups is not None:
                self.assertEqual(sf.shape[-3], num_groups)
            self.assertEqual(sf.shape[-2], (mn + gran_mn - 1) // gran_mn)
            self.assertEqual(sf.shape[-1], (k + gran_k - 1) // gran_k)
            self.assertEqual(sf.dtype, torch.float32)
            self.assertTrue(torch.all((sf.view(torch.int32) & 0x7FFFFF) == 0))
            exponents = (sf.view(torch.int32) >> 23).to(torch.uint8)
            expanded = exponents.repeat_interleave(gran_mn, dim=-2)[..., :mn, :]
            packed = expanded.contiguous().view(torch.int16)
            return packed.transpose(-2, -1).contiguous().transpose(-2, -1)

        vendor.bf16_gemm_nt = bf16
        vendor.fp8_gemm_nt = fp8
        vendor.transform_sf_into_required_layout = transform
        vendor.fp8_einsum = lambda *a, **k: None
        vendor.experimental = SimpleNamespace(v41f_wv_o_proj=lambda *a, **k: None)
        vendor.get_num_sms = lambda: 32
        # Replace only ``deep_gemm``. ``patch.dict(sys.modules, ...)`` would
        # restore the whole mapping and evict modules imported by the test
        # (e.g. tvm_ffi -> ml_dtypes), whose extension cannot re-register
        # bfloat16 when imported a second time.
        old = sys.modules.get("deep_gemm")
        sys.modules["deep_gemm"] = vendor

        def restore():
            if old is None:
                sys.modules.pop("deep_gemm", None)
            else:
                sys.modules["deep_gemm"] = old

        self.addCleanup(restore)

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

    def test_projection_enabled_checks_transform_and_warns_once(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import gemm as gemm_mod
        from sglang.srt.hardware_backend.npu.dsv4.gemm import projection_enabled

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        config = SimpleNamespace(model_type="deepseek_v41", hidden_size=5120)
        vendor = ModuleType("deep_gemm")
        vendor.fp8_gemm_nt = lambda *a, **k: None
        vendor.bf16_gemm_nt = lambda *a, **k: None
        # Missing transform_sf_into_required_layout must reject FP8 projections.
        with patch.dict(
            sys.modules, {hardware.__name__: hardware, "deep_gemm": vendor}
        ):
            gemm_mod._WARNED_KEYS.clear()
            with envs.SGLANG_NPU_DSV41_FP8_WQ_B.override(True):
                with patch.object(gemm_mod.logger, "warning") as warn:
                    self.assertFalse(projection_enabled(config, projection="wq_b"))
                    self.assertFalse(projection_enabled(config, projection="engram"))
                    self.assertEqual(warn.call_count, 1)
            # BF16 lm_head does not require the FP8 scale transform.
            with envs.SGLANG_NPU_DSV41_BF16_LM_HEAD.override(True):
                self.assertTrue(projection_enabled(config, projection="lm_head"))
        # Missing deep_gemm warns once per process, not once per layer.
        with patch.dict(
            sys.modules, {hardware.__name__: hardware, "deep_gemm": None}
        ):
            gemm_mod._WARNED_KEYS.clear()
            with envs.SGLANG_NPU_DSV41_FP8_WQ_B.override(True):
                with patch.object(gemm_mod.logger, "warning") as warn:
                    for _ in range(4):
                        self.assertFalse(projection_enabled(config, projection="wq_b"))
                    self.assertEqual(warn.call_count, 1)

    def test_prepare_fp8_projection_rejects_unsupported_layers(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        w = torch.randn(128, 64).to(torch.float8_e4m3fn)
        sf = torch.ones(128, 2, dtype=torch.uint8)
        base = dict(weight=w, weight_scale_inv=sf)
        self.assertIsNone(
            prepare_fp8_projection(
                SimpleNamespace(**base, bias=torch.zeros(128)),
                input_size=64,
                output_size=128,
            )
        )
        self.assertIsNone(
            prepare_fp8_projection(
                SimpleNamespace(**base, gather_output=True),
                input_size=64,
                output_size=128,
            )
        )
        self.assertIsNone(
            prepare_fp8_projection(
                SimpleNamespace(weight=None, weight_scale_inv=sf),
                input_size=64,
                output_size=128,
            )
        )
        # A block checkpoint whose K is not divisible by block_k is rejected.
        block_layer = SimpleNamespace(
            weight=torch.empty(128, 192, dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.ones(1, 1, dtype=torch.uint8),
            quant_method=SimpleNamespace(
                quant_config=SimpleNamespace(
                    weight_block_size=[128, 128], scale_fmt="ue8m0"
                )
            ),
        )
        self.assertIsNone(
            prepare_fp8_projection(block_layer, input_size=192, output_size=128)
        )
        # Missing transform helper also falls back instead of crashing.
        vendor = ModuleType("deep_gemm")
        with patch.dict(sys.modules, {"deep_gemm": vendor}):
            self.assertIsNone(
                prepare_fp8_projection(
                    SimpleNamespace(**base), input_size=64, output_size=128
                )
            )

    def test_apply_fp8_projection_shape_and_scale_guards(self):
        from sglang.srt.hardware_backend.npu.dsv4.gemm import apply_fp8_projection

        w = torch.randn(128, 64).to(torch.float8_e4m3fn)
        ws = torch.ones(128, 2)
        qx = torch.randn(6, 64).to(torch.float8_e4m3fn)
        sf = torch.tensor([125, 128], dtype=torch.uint8).expand(6, 1, 2).contiguous()
        x = qx.float() * torch.tensor([0.25, 2.0]).repeat_interleave(32)
        expected = (x @ w.float().T).bfloat16()

        # 3D pre-quantized qx is flattened to 2D and reshaped back.
        layer = SimpleNamespace(_npu_deepgemm_weight=(w, ws))
        y, _ = apply_fp8_projection(
            layer, (qx.reshape(2, 3, 64), sf.reshape(2, 3, 1, 2))
        )
        torch.testing.assert_close(y, expected.reshape(2, 3, 128))

        # FP32 activation scales must not be reinterpreted as UE8M0 bytes;
        # the original tuple is handed to the layer's own implementation.
        linear = torch.nn.Linear(64, 128).to(torch.bfloat16)
        calls = []

        class TupleLinear(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.weight = base.weight

            def forward(self, value):
                calls.append(value)
                return torch.zeros(6, 128, dtype=torch.bfloat16)

        fallback = TupleLinear(linear)
        fallback._npu_deepgemm_weight = (w, ws)
        y = apply_fp8_projection(fallback, (qx, torch.ones(6, 2)))
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0], tuple)
        torch.testing.assert_close(y, torch.zeros(6, 128, dtype=torch.bfloat16))

        # A LoRA wrapper bypasses the prepared cache.
        class Wrapper(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base_layer = base
                self.weight = base.weight

            def forward(self, value):
                return self.base_layer(value)

        wrapped = Wrapper(linear)
        wrapped._npu_deepgemm_weight = (w, ws)
        y = apply_fp8_projection(wrapped, x.bfloat16().reshape(2, 3, 64))
        torch.testing.assert_close(y, linear(x.bfloat16().reshape(2, 3, 64)))

        # CP decode attn-TP changes the layer's weight width; stale cache falls back.
        sharded = torch.nn.Linear(64, 64).to(torch.bfloat16)
        sharded._npu_deepgemm_weight = (w, ws)
        x2 = torch.randn(2, 64, dtype=torch.bfloat16)
        torch.testing.assert_close(apply_fp8_projection(sharded, x2), sharded(x2))

    @staticmethod
    def _make_v41f_layer(*, raw=True, scale_fmt="ue8m0", block=(32, 32)):
        from sglang.srt.models.deepseek_v4 import MQALayer

        layer = MQALayer.__new__(MQALayer)
        torch.nn.Module.__init__(layer)
        layer.is_dsv41 = True
        layer.use_npu_arch35_mxfp8_wo_a = True
        layer.attn_tp_size = 1
        layer.attn_tp_rank = 0
        layer.enable_decode_dp_for_prefill_cp = False
        layer.use_mega_attention = False
        layer.mega_wo_a = None
        layer.mega_wq_b_permuted = False
        layer.n_local_groups = 8
        layer.n_local_heads = 64
        layer.n_heads = 64
        layer.n_groups = 8
        layer.qk_nope_head_dim = 448
        layer.qk_rope_head_dim = 64
        layer.o_lora_rank = 1024
        layer.hidden_size = 5120
        qcfg = SimpleNamespace(weight_block_size=block, scale_fmt=scale_fmt)
        if raw:
            layer.wo_a = SimpleNamespace(
                weight=torch.empty(8192, 4096, dtype=torch.float8_e4m3fn),
                weight_scale_inv=torch.ones(256, 128, dtype=torch.uint8),
                bias=None,
                quant_method=SimpleNamespace(quant_config=qcfg),
            )
            layer.wo_b = SimpleNamespace(
                weight=torch.empty(5120, 8192, dtype=torch.float8_e4m3fn),
                weight_scale_inv=torch.ones(160, 256, dtype=torch.uint8),
                bias=None,
                quant_method=SimpleNamespace(quant_config=qcfg),
            )
        else:
            layer.wo_a = SimpleNamespace(
                weight=torch.empty(8, 4096, 1024, dtype=torch.float8_e4m3fn),
                weight_scale_inv=torch.randint(
                    0, 255, (8, 64, 1024, 2), dtype=torch.uint8
                ),
                bias=None,
                quant_method=SimpleNamespace(quant_config=qcfg),
            )
            layer.wo_b = SimpleNamespace(
                weight=torch.empty(8192, 5120, dtype=torch.float8_e4m3fn),
                weight_scale_inv=torch.randint(
                    0, 255, (128, 5120, 2), dtype=torch.uint8
                ),
                bias=None,
                quant_method=SimpleNamespace(quant_config=qcfg),
            )
        return layer

    def test_setup_v41f_raw_processed_and_missing_ops(self):
        from sglang.srt.environ import envs
        from sglang.srt.models import deepseek_v4

        with patch.object(deepseek_v4, "_is_npu", True):
            layer = self._make_v41f_layer(raw=True)
            layer.setup_v41f_wv_o_proj()
            self.assertTrue(layer.use_v41f_wv_o_proj)
            self.assertTrue(layer.use_v41f_fp8_einsum)
            self.assertEqual(tuple(layer._v41f_wv[0].shape), (8, 1024, 4096))
            self.assertEqual(tuple(layer._v41f_wv[1].shape), (8, 1024, 64))
            self.assertEqual(tuple(layer._v41f_o[0].shape), (5120, 8192))
            self.assertEqual(tuple(layer._v41f_o[1].shape), (5120, 128))
            self.assertIsNotNone(
                getattr(layer.wo_a, "_derived_weight_cache_error", None)
            )
            self.assertIsNotNone(
                getattr(layer.wo_b, "_derived_weight_cache_error", None)
            )

            # Processed CANN reload layout: no transform call, exact strides.
            layer = self._make_v41f_layer(raw=False)
            wv = layer.wo_a.weight
            o_w = layer.wo_b.weight
            wv_sf = layer.wo_a.weight_scale_inv
            o_sf = layer.wo_b.weight_scale_inv
            layer.setup_v41f_wv_o_proj()
            self.assertTrue(layer.use_v41f_wv_o_proj)
            torch.testing.assert_close(
                layer._v41f_wv[0], wv.transpose(1, 2).contiguous()
            )
            torch.testing.assert_close(
                layer._v41f_wv[1],
                wv_sf.contiguous().view(torch.int16).squeeze(-1).permute(0, 2, 1),
            )
            torch.testing.assert_close(
                layer._v41f_o[0], o_w.transpose(0, 1).contiguous()
            )
            torch.testing.assert_close(
                layer._v41f_o[1],
                o_sf.contiguous().view(torch.int16).squeeze(-1).transpose(0, 1),
            )
            self.assertEqual(layer._v41f_wv[1].stride(), (64 * 1024, 1, 1024))
            self.assertEqual(layer._v41f_o[1].stride(), (1, 5120))

            # 32x32 layout with a non-UE8M0 config, a non-power-of-two FP32
            # scale, or a 128x128 config must fall back cleanly.
            for sf_fmt, block, bad_shapes in (
                ("float32", (32, 32), False),
                ("ue8m0", (128, 128), False),
                ("ue8m0", (32, 32), True),
            ):
                layer = self._make_v41f_layer(
                    raw=True, scale_fmt=sf_fmt, block=block
                )
                if bad_shapes:
                    layer.wo_a.weight_scale_inv = torch.full(
                        (256, 128), 0.3, dtype=torch.float32
                    )
                layer.setup_v41f_wv_o_proj()
                self.assertFalse(layer.use_v41f_wv_o_proj)
                self.assertFalse(layer.use_v41f_fp8_einsum)

            # A 128x128 checkpoint has different raw scale shapes; reject cleanly.
            layer = self._make_v41f_layer(raw=True, block=(128, 128))
            layer.wo_a.weight_scale_inv = torch.ones(64, 32, dtype=torch.uint8)
            layer.wo_b.weight_scale_inv = torch.ones(40, 64, dtype=torch.uint8)
            layer.setup_v41f_wv_o_proj()
            self.assertFalse(layer.use_v41f_wv_o_proj)

            # Missing fp8_einsum disables only prefill.
            vendor = sys.modules["deep_gemm"]
            with patch.object(vendor, "fp8_einsum", None):
                layer = self._make_v41f_layer(raw=True)
                layer.setup_v41f_wv_o_proj()
                self.assertTrue(layer.use_v41f_wv_o_proj)
                self.assertFalse(layer.use_v41f_fp8_einsum)

            # Missing v41f_wv_o_proj disables only decode.
            with patch.object(vendor, "experimental", SimpleNamespace()):
                layer = self._make_v41f_layer(raw=True)
                layer.setup_v41f_wv_o_proj()
                self.assertFalse(layer.use_v41f_wv_o_proj)
                self.assertTrue(layer.use_v41f_fp8_einsum)
                self.assertIsNone(layer._v41f_o)

            # 28-core budgets and env switches disable both paths.
            with patch.object(vendor, "get_num_sms", lambda: 28):
                layer = self._make_v41f_layer(raw=True)
                layer.setup_v41f_wv_o_proj()
                self.assertFalse(layer.use_v41f_wv_o_proj)
                self.assertFalse(layer.use_v41f_fp8_einsum)
            with envs.SGLANG_NPU_V41F_WV_O_PROJ.override(False):
                layer = self._make_v41f_layer(raw=True)
                layer.setup_v41f_wv_o_proj()
                self.assertFalse(layer.use_v41f_wv_o_proj)
            with envs.SGLANG_NPU_V41F_FP8_EINSUM.override(False):
                layer = self._make_v41f_layer(raw=True)
                layer.setup_v41f_wv_o_proj()
                self.assertTrue(layer.use_v41f_wv_o_proj)
                self.assertFalse(layer.use_v41f_fp8_einsum)

    def test_v41f_runtime_gates_lora_and_cp_decode_attn_tp(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        layer = self._make_v41f_layer(raw=False)
        layer.use_v41f_wv_o_proj = True
        layer.use_v41f_fp8_einsum = True
        t = torch.empty(1)
        layer._v41f_wv = (t, t)
        layer._v41f_o = (t, t)
        o = torch.empty(2, 8, 4096, dtype=torch.bfloat16)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        self.assertTrue(layer._can_use_v41f_wv_o_proj(o, decode, None, None, False))
        self.assertFalse(layer._can_use_v41f_wv_o_proj(o, extend, None, None, False))
        self.assertTrue(layer._can_use_v41f_fp8_einsum(o, extend, None, None, False))
        self.assertFalse(layer._can_use_v41f_fp8_einsum(o, decode, None, None, False))

        # CP decode attn-TP dynamically shrinks local groups/heads.
        layer.attn_tp_size = 2
        layer.n_local_groups = 4
        layer.n_local_heads = 32
        self.assertFalse(layer._can_use_v41f_wv_o_proj(o, decode, None, None, False))
        self.assertFalse(layer._can_use_v41f_fp8_einsum(o, extend, None, None, False))
        layer.attn_tp_size = 1
        layer.n_local_groups = 8
        layer.n_local_heads = 64

        # LoRA wrappers must disable both paths.
        layer.wo_a = SimpleNamespace(base_layer=object())
        self.assertFalse(layer._can_use_v41f_wv_o_proj(o, decode, None, None, False))
        layer.wo_a = SimpleNamespace()
        layer.wo_b = SimpleNamespace(lora_active=True)
        self.assertFalse(layer._can_use_v41f_wv_o_proj(o, decode, None, None, False))

        # Runtime gates never import deep_gemm or query SM count per forward.
        with patch.dict(sys.modules, {"deep_gemm": None}):
            layer.wo_b = SimpleNamespace()
            self.assertTrue(layer._can_use_v41f_wv_o_proj(o, decode, None, None, False))

    def test_logits_processor_npu_head_gates_and_fallback(self):
        from sglang.srt.layers import logits_processor as lp
        from sglang.srt.layers.logits_processor import LogitsProcessor

        head = torch.nn.Linear(64, 128, bias=False).to(torch.bfloat16)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        reference = x.float() @ head.weight.float().T

        target = LogitsProcessor.__new__(LogitsProcessor)
        torch.nn.Module.__init__(target)
        target.use_npu_bf16_lm_head = True
        target.use_fp32_lm_head = False
        target.use_fp32_lm_head_output = True
        target.rl_on_policy_target = None
        target.do_tensor_parallel_all_gather = False
        out = torch.empty_like(reference)
        result = target._compute_lm_head(x, head, out=out)
        self.assertIs(result, out)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, reference)

        # Runtime shape fallback (non-16-aligned rows) must keep FP32 contract.
        narrow = torch.nn.Linear(64, 17, bias=False).to(torch.bfloat16)
        out = torch.empty(2, 17, dtype=torch.float32)
        result = target._compute_lm_head(x, narrow, out=out)
        self.assertIs(result, out)
        self.assertEqual(result.dtype, torch.float32)
        # Fallback keeps the ordinary BF16 rounding then casts to FP32.
        torch.testing.assert_close(result, (x @ narrow.weight.T).float())

        # All-gather without an explicit FP32 request gathers in weight dtype.
        target.do_tensor_parallel_all_gather = True
        target.use_fp32_lm_head_output = False
        result = target._compute_lm_head(x, head)
        self.assertEqual(result.dtype, torch.bfloat16)
        torch.testing.assert_close(result, reference.bfloat16())

        # On-policy RL keeps the BF16 path even when the NPU flag is set.
        target.do_tensor_parallel_all_gather = False
        target.rl_on_policy_target = "fsdp"
        target.use_fp32_lm_head_output = False
        result = target._compute_lm_head(x, head)
        self.assertEqual(result.dtype, torch.bfloat16)
        torch.testing.assert_close(result, reference.bfloat16())

        # Batch-invariant mode also bypasses the NPU head.
        target.rl_on_policy_target = None
        with patch.object(lp, "is_batch_invariant_mode_enabled", lambda: True):
            result = target._compute_lm_head(x, head)
            self.assertEqual(result.dtype, torch.bfloat16)

        # Init gating: disable for RL/batch-invariant, force FP32 only without AG.
        def make_processor(*, rl=None, batch_inv=False, tp_size=1):
            fake_exec = SimpleNamespace(
                deterministic=SimpleNamespace(rl_on_policy_target=rl),
                features=SimpleNamespace(
                    enable_fp32_lm_head=False,
                    aux_hidden_state_capture=None,
                    return_aux_hidden_state_layer_ids=None,
                ),
                graph=SimpleNamespace(cuda_graph_config=None),
            )
            fake_parallel = SimpleNamespace(
                enable_dp_lm_head=False,
                enable_tp_lm_head_all_to_all=False,
                tp_size=tp_size,
                attn_dp_size=1,
                tp_group=SimpleNamespace(cpu_group=None),
                attn_tp_group=None,
            )
            dummy_gatherer = SimpleNamespace()
            dummy_logprob = type(
                "DummyLogprob", (), {"__init__": lambda self, *a, **k: None}
            )
            with (
                patch.object(lp, "_is_npu", True),
                patch.object(lp, "get_exec", lambda: fake_exec),
                patch.object(lp, "get_parallel", lambda: fake_parallel),
                patch.object(
                    lp,
                    "get_spec",
                    lambda: SimpleNamespace(speculative_num_draft_tokens=None),
                ),
                patch.object(lp, "lm_head_vp_group", lambda: None),
                patch.object(
                    lp, "is_batch_invariant_mode_enabled", lambda: batch_inv
                ),
                patch.object(
                    lp.triton_symm_mem_ag, "recommended_max_tokens", lambda **k: 1
                ),
                patch.object(
                    lp.triton_symm_mem_ag,
                    "MultimemAllGatherer",
                    lambda **k: dummy_gatherer,
                ),
                patch.object(
                    LogitsProcessor,
                    "input_logprob_processor_cls",
                    dummy_logprob,
                ),
                patch(
                    "sglang.srt.hardware_backend.npu.dsv4.gemm.projection_enabled",
                    lambda *a, **k: True,
                ),
            ):
                return LogitsProcessor(
                    SimpleNamespace(vocab_size=128, final_logit_softcapping=None)
                )

        proc = make_processor(rl=None, tp_size=1)
        self.assertTrue(proc.use_npu_bf16_lm_head)
        self.assertTrue(proc.use_fp32_lm_head_output)
        proc = make_processor(rl=None, tp_size=2)
        self.assertTrue(proc.use_npu_bf16_lm_head)
        self.assertFalse(proc.use_fp32_lm_head_output)
        proc = make_processor(rl="fsdp", tp_size=1)
        self.assertFalse(proc.use_npu_bf16_lm_head)
        proc = make_processor(batch_inv=True, tp_size=1)
        self.assertFalse(proc.use_npu_bf16_lm_head)

    def test_dspark_markov_step_bias_npu_and_fallback(self):
        from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead

        def make_head(*, npu=True, shard=None):
            head = DSparkV4MarkovHead.__new__(DSparkV4MarkovHead)
            torch.nn.Module.__init__(head)
            head.markov_w2 = torch.nn.Linear(64, 32, bias=False).to(torch.bfloat16)
            head._opt_markov_w2_bf16 = True
            head._use_npu_bf16_lm_head = npu
            head._tp_shard = shard
            latent = torch.randn(2, 64, dtype=torch.bfloat16)
            head.get_prev_embeddings = lambda ids: latent
            return head, latent

        prev = torch.tensor([0, 1], dtype=torch.long)
        head, latent = make_head(npu=True)
        bias, state = head.step_bias(prev, hidden_states=None, state=None)
        self.assertIsNone(state)
        self.assertEqual(bias.dtype, torch.float32)
        torch.testing.assert_close(
            bias, latent.float() @ head.markov_w2.weight.float().T
        )

        # TP-sharded Markov w2 uses the local vocab slice.
        shard = SimpleNamespace(org_vocab_start=4, org_vocab_end=20)
        head, latent = make_head(npu=True, shard=shard)
        bias, _ = head.step_bias(prev, hidden_states=None, state=None)
        local_w = head.markov_w2.weight[4:20]
        torch.testing.assert_close(bias, latent.float() @ local_w.float().T)

        # Non-NPU fallback keeps the original BF16/FP32 behavior.
        head, latent = make_head(npu=False)
        bias, _ = head.step_bias(prev, hidden_states=None, state=None)
        self.assertEqual(bias.dtype, torch.float32)
        torch.testing.assert_close(
            bias, (latent @ head.markov_w2.weight.T).float()
        )
        head, latent = make_head(npu=False, shard=shard)
        bias, _ = head.step_bias(prev, hidden_states=None, state=None)
        self.assertEqual(bias.dtype, torch.bfloat16)

        # NPU flag set but weight shape ineligible falls back to FP32.
        head, latent = make_head(npu=True)
        head.markov_w2 = torch.nn.Linear(64, 15, bias=False).to(torch.bfloat16)
        bias = head.project_bias(latent)
        self.assertEqual(bias.dtype, torch.float32)
        torch.testing.assert_close(
            bias, (latent @ head.markov_w2.weight.T).float()
        )


if __name__ == "__main__":
    unittest.main()
