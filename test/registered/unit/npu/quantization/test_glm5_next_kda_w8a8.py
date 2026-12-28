"""Unit tests for GLM-5.3-Flash NPU online KDA W8A8 INT8 quantization."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.hardware_backend.npu.quantization import linear_method_npu as lm
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import glm5_next
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

PREFIX = "model.layers.0.self_attn"
QKV = ("q_proj", "k_proj", "v_proj")
BFG = ("b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj")
KDA_FP8_INPUT_MODULES = ("qkv_proj", "f_a_proj", "g_a_proj")
KDA_FP8_ALL_MODULES = ",".join(KDA_FP8_INPUT_MODULES + ("o_proj",))


def _mock_linear_apply(self, layer, x, bias=None):
    return F.linear(x, layer.weight, bias)


def modelslim_config(desc):
    """A ModelSlim config mapped with the NPU naming variant."""
    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
    from sglang.srt.model_loader.auto_loader import WeightsMapper

    npu_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.visual": "visual",
            ".forget_gate.": ".",
            ".attn_hc.": ".hc_attn_",
            ".ffn_hc.": ".hc_ffn_",
        },
        orig_to_new_prefix={"model.language_model.": "model."},
        orig_to_new_suffix={".attn.qkv": ".attn.qkv_proj"},
    )
    quant = ModelSlimConfig(desc)
    quant.apply_weight_name_mapper(npu_mapper)
    quant.update_packed_modules_mapping(
        glm5_next.Glm5NextForConditionalGeneration.packed_modules_mapping
    )
    return quant


class TestGlm5NextKdaNpuW8A8Int8(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        self.enterContext(envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""))
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=1,
            )
        )
        patcher = patch.object(
            UnquantizedLinearMethod,
            "apply",
            _mock_linear_apply,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @torch.no_grad()
    def test_modelslim_kda_fusion_and_arch22_wiring(self):
        desc = {
            f"model.language_model.layers.0.self_attn.{name}.weight": "FLOAT"
            for name in (
                "q_proj",
                "k_proj",
                "v_proj",
                "b_proj",
                "forget_gate.f_a_proj",
                "forget_gate.f_b_proj",
                "g_a_proj",
                "g_b_proj",
                "o_proj",
            )
        }
        quant = modelslim_config(desc)
        desc_qkv_quant = dict(desc)
        for name in QKV:
            desc_qkv_quant[f"model.language_model.layers.0.self_attn.{name}.weight"] = (
                "W8A8_DYNAMIC"
            )
            desc_qkv_quant[
                f"model.language_model.layers.0.self_attn.{name}.weight_scale"
            ] = "W8A8_DYNAMIC"
        quant_qkv = modelslim_config(desc_qkv_quant)

        def make_attn(quant_config):
            return glm5_next.Glm5NextLinearAttention(
                layer_idx=0,
                hidden_size=16,
                config=SimpleNamespace(
                    linear_attn_config={
                        "head_dim": 8,
                        "num_heads": 4,
                        "short_conv_kernel_size": 4,
                    }
                ),
                quant_config=quant_config,
                prefix=PREFIX,
            )

        # Switch unset preserves the unfused ModelSlim layout (sharded_state compat).
        with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""):
            attn_unfused = make_attn(quant)
        self.assertFalse(attn_unfused.do_fuse_qkvbfg)
        self.assertFalse(attn_unfused.fuse_bfg)

        with (
            envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(KDA_FP8_ALL_MODULES),
            patch.object(npu_utils, "is_npu_arch22", return_value=True),
            patch.object(npu_utils, "is_npu_arch35", return_value=False),
            patch.object(glm5_next, "cutlass_fp8_supported", return_value=False),
            patch.object(glm5_next, "get_device_capability", return_value=(0, 0)),
        ):
            # Explicit CPU runtime device must not pick NPU W8A8 even on an arch22 host.
            with self.assertRaisesRegex(ValueError, "Hopper|Ascend NPU"):
                glm5_next._kda_fp8_modules()

            override_npu = get_context().override_server_args(
                device="npu", enable_lora=False, lora_paths=None
            )
            override_npu.install()
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                self.assertEqual(
                    glm5_next._kda_fp8_modules(),
                    set(KDA_FP8_INPUT_MODULES) | {"o_proj"},
                )
                attention = make_attn(quant)
                self.assertTrue(attention.do_fuse_qkvbfg)
                self.assertFalse(attention.fuse_bfg)
                self.assertIs(
                    type(attention.fused_qkvbfg_a_proj.quant_method),
                    lm.NPUW8A8Int8OnlineDynamicLinearMethod,
                )
                self.assertIs(
                    type(attention.o_proj.quant_method),
                    lm.NPUW8A8Int8OnlineDynamicLinearMethod,
                )
                # fused_bfg_a_proj stays closed for ModelSlim; quantized Q/K/V rejects fusion.
                self.assertFalse(
                    glm5_next.Glm5NextLinearAttention._can_fuse_proj(
                        quant, PREFIX, "fused_bfg_a_proj", "fused_fg_b_proj"
                    )
                )
                self.assertFalse(
                    glm5_next.Glm5NextLinearAttention._can_fuse_proj(
                        quant_qkv, PREFIX, "fused_qkvbfg_a_proj", "fused_fg_b_proj"
                    )
                )
                with self.assertRaisesRegex(ValueError, "needs the fused"):
                    make_attn(quant_qkv)
            finally:
                torch.set_default_dtype(prev_dtype)
                override_npu.restore()

    @torch.no_grad()
    def test_modelslim_split_and_packed_qkv_loading_tp1_and_tp2(self):
        torch.manual_seed(7)
        hidden, heads, dim = 16, 4, 8
        shapes = {name: (heads * dim, hidden) for name in QKV}
        shapes.update(
            b_proj=(heads, hidden),
            f_a_proj=(dim, hidden),
            g_a_proj=(dim, hidden),
            f_b_proj=(heads * dim, dim),
            g_b_proj=(heads * dim, dim),
        )
        base_weights = {name: torch.randn(shape) for name, shape in shapes.items()}
        packed_qkv = torch.cat([base_weights[name] for name in QKV], dim=0)
        x = torch.randn(5, hidden)
        input_switch = ",".join(KDA_FP8_INPUT_MODULES)

        for layout in ("split", "packed"):
            qkv_desc_names = QKV if layout == "split" else ("qkv_proj",)
            desc = {
                f"model.language_model.layers.0.self_attn.{name}.weight": "FLOAT"
                for name in qkv_desc_names
                + (
                    "b_proj",
                    "forget_gate.f_a_proj",
                    "forget_gate.f_b_proj",
                    "g_a_proj",
                    "g_b_proj",
                    "o_proj",
                )
            }
            quant = modelslim_config(desc)
            weight_items = (
                [(f"{PREFIX}.{name}.weight", base_weights[name]) for name in QKV]
                if layout == "split"
                else [(f"{PREFIX}.qkv_proj.weight", packed_qkv)]
            ) + [(f"{PREFIX}.{name}.weight", base_weights[name]) for name in BFG]

            for switch_val, expected_fused in (("", False), (input_switch, True)):
                for attn_tp, rank in ((1, 0), (2, 0), (2, 1)):
                    with (
                        self.subTest(
                            layout=layout,
                            switch=switch_val,
                            attn_tp=attn_tp,
                            rank=rank,
                        ),
                        envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(switch_val),
                        patch.object(npu_utils, "is_npu_arch22", return_value=True),
                        patch.object(npu_utils, "is_npu_arch35", return_value=False),
                        get_parallel().override(
                            tp_size=attn_tp,
                            tp_rank=rank,
                            attn_tp_size=attn_tp,
                            attn_tp_rank=rank,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            attn_cp_size=1,
                            attn_cp_rank=0,
                            moe_tp_size=attn_tp,
                        ),
                    ):
                        override_dev = None
                        prev_dtype = torch.get_default_dtype()
                        if expected_fused:
                            override_dev = get_context().override_server_args(
                                device="npu", enable_lora=False, lora_paths=None
                            )
                            override_dev.install()
                            torch.set_default_dtype(torch.bfloat16)
                        try:
                            attention = glm5_next.Glm5NextLinearAttention(
                                layer_idx=0,
                                hidden_size=hidden,
                                config=SimpleNamespace(
                                    linear_attn_config={
                                        "head_dim": dim,
                                        "num_heads": heads,
                                        "short_conv_kernel_size": 4,
                                    }
                                ),
                                quant_config=quant,
                                prefix=PREFIX,
                            )
                            self.assertEqual(attention.do_fuse_qkvbfg, expected_fused)
                            for parameter in attention.parameters():
                                parameter.fill_(torch.nan)
                            model = SimpleNamespace(
                                config=SimpleNamespace(n_routed_experts=0),
                                num_fused_shared_experts=0,
                                quant_config=quant,
                                named_parameters=lambda: (
                                    (f"{PREFIX}.{name}", param)
                                    for name, param in attention.named_parameters()
                                ),
                            )
                            with patch.object(
                                glm5_next.DeepseekV2WeightLoaderMixin,
                                "post_load_weights",
                            ):
                                if (
                                    layout == "packed"
                                    and expected_fused
                                    and attn_tp == 1
                                ):
                                    # Oversized but divisible-by-3 packed QKV must be rejected.
                                    oversized = torch.randn(
                                        3 * heads * dim + 3,
                                        hidden,
                                        dtype=torch.bfloat16,
                                    )
                                    with self.assertRaisesRegex(ValueError, "expected"):
                                        glm5_next.Glm5NextForConditionalGeneration.load_weights(
                                            model,
                                            [(f"{PREFIX}.qkv_proj.weight", oversized)],
                                        )
                                cur_weights = (
                                    [(k, v.to(torch.bfloat16)) for k, v in weight_items]
                                    if expected_fused
                                    else weight_items
                                )
                                glm5_next.Glm5NextForConditionalGeneration.load_weights(
                                    model, cur_weights
                                )

                            loaded = (
                                (
                                    attention.fused_qkvbfg_a_proj.weight,
                                    attention.fused_fg_b_proj.weight,
                                )
                                if expected_fused
                                else (
                                    attention.qkv_proj.weight,
                                    *(getattr(attention, name).weight for name in BFG),
                                )
                            )
                            for weight in loaded:
                                self.assertFalse(torch.isnan(weight).any())

                            def linear(value, name):
                                weight = base_weights[name]
                                if expected_fused:
                                    weight = weight.to(torch.bfloat16)
                                if name not in ("f_a_proj", "g_a_proj"):
                                    weight = weight.chunk(attn_tp, dim=0)[rank]
                                return F.linear(value, weight)

                            cur_x = x.to(torch.bfloat16) if expected_fused else x
                            expected = (
                                torch.cat(
                                    [linear(cur_x, name) for name in QKV], dim=-1
                                ),
                                linear(cur_x, "b_proj"),
                                linear(linear(cur_x, "f_a_proj"), "f_b_proj"),
                                linear(linear(cur_x, "g_a_proj"), "g_b_proj"),
                            )
                            with patch.object(
                                lm.NPUW8A8Int8OnlineDynamicLinearMethod,
                                "apply",
                                _mock_linear_apply,
                            ):
                                forward = (
                                    attention.forward_qkvbfg_fused
                                    if attention.do_fuse_qkvbfg
                                    else attention.forward_qkvbfg
                                )
                                tol = 1e-2 if expected_fused else 1e-5
                                for actual, reference in zip(
                                    forward(cur_x, None), expected
                                ):
                                    torch.testing.assert_close(
                                        actual, reference, atol=tol, rtol=tol
                                    )
                        finally:
                            torch.set_default_dtype(prev_dtype)
                            if override_dev is not None:
                                override_dev.restore()

    def test_npu_non_arch22_is_rejected_and_reserves_arch35_fp8(self):
        override_npu = get_context().override_server_args(
            device="npu", enable_lora=False, lora_paths=None
        )
        override_npu.install()
        self.addCleanup(override_npu.restore)
        for name, is_arch35, error_pattern in (
            ("arch35_a5", True, "arch22"),
            ("other_npu", False, "arch22"),
        ):
            with (
                self.subTest(arch=name),
                patch.object(npu_utils, "is_npu_arch22", return_value=False),
                patch.object(npu_utils, "is_npu_arch35", return_value=is_arch35),
            ):
                with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        glm5_next._kda_fp8_modules()
                with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""):
                    self.assertEqual(glm5_next._kda_fp8_modules(), frozenset())

    @torch.no_grad()
    def test_npu_w8a8_int8_quantization_padding_and_scale_dtype(self):
        from sglang.srt.hardware_backend.npu.quantization import linear_utils as lu
        from sglang.srt.hardware_backend.npu.utils import _is_nz_aligned

        def _fake_dynamic_quant(x_2d):
            x_f32 = x_2d.float()
            scale = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(x_f32 / scale), -128, 127).to(torch.int8)
            return q, scale.squeeze(-1)

        torch.manual_seed(0)
        self.assertFalse(hasattr(lm, "NPUW8A8Int8OnlineDynamicConfig"))
        cfg = glm5_next._KdaNpuW8A8Int8Config()

        # Unsupported activation dtype (float32) must be rejected before weight allocation.
        bad_method = cfg.get_quant_method(torch.nn.Linear(256, 128), "")
        with self.assertRaisesRegex(ValueError, "supports only"):
            bad_method.create_weights(
                torch.nn.Module(), 256, [128], 256, 128, torch.float32
            )

        for out_dim, in_dim, expected_pad_dim, params_dtype, expected_scale_dtype in (
            (1796, 256, 1824, torch.bfloat16, torch.bfloat16),
            (4096, 256, 4096, torch.float16, torch.float32),
        ):
            with self.subTest(out_dim=out_dim, params_dtype=params_dtype):
                method = cfg.get_quant_method(torch.nn.Linear(in_dim, out_dim), "")
                layer = torch.nn.Module()
                layer.quant_method = method
                method.create_weights(
                    layer, in_dim, [out_dim], in_dim, out_dim, params_dtype
                )
                w = (torch.randn(out_dim, in_dim) * 0.05).to(params_dtype)
                layer.weight.data.copy_(w)

                with (
                    patch.object(
                        lm.current_platform, "empty_cache"
                    ) as mock_empty_cache,
                    patch.object(lu, "npu_format_cast", side_effect=lambda t: t),
                ):
                    method.process_weights_after_loading(layer)
                    mock_empty_cache.assert_called_once()
                    # Idempotent on repeated post-load calls
                    method.process_weights_after_loading(layer)

                self.assertEqual(layer.weight.dtype, torch.int8)
                self.assertEqual(tuple(layer.weight.shape), (in_dim, expected_pad_dim))
                self.assertTrue(_is_nz_aligned(layer.weight))
                self.assertEqual(layer.weight_scale.dtype, expected_scale_dtype)
                self.assertEqual(tuple(layer.weight_scale.shape), (expected_pad_dim,))
                if expected_pad_dim > out_dim:
                    self.assertTrue(torch.all(layer.weight[:, out_dim:] == 0))
                self.assertIn(
                    "quantized at load",
                    layer._derived_weight_cache_error,
                )
                self.assertIn("quantized at load", layer._weight_export_error)

                recorded = {}

                def _recording_quant_matmul(
                    x1,
                    x2,
                    weight_scale,
                    *,
                    pertoken_scale=None,
                    bias=None,
                    output_dtype=None,
                ):
                    recorded["scale_dtype"] = weight_scale.dtype
                    recorded["output_dtype"] = output_dtype
                    recorded["bias"] = bias
                    acc = (x1.to(torch.int32) @ x2.to(torch.int32)).float()
                    out = acc * weight_scale.float().unsqueeze(0)
                    if pertoken_scale is not None:
                        out = out * pertoken_scale.float().unsqueeze(-1)
                    if bias is not None:
                        out = out + bias.float()
                    return out.to(output_dtype or params_dtype)

                self.assertIsInstance(method, lm.NPUW8A8Int8DynamicLinearMethod)
                self.assertFalse(hasattr(method, "_pad"))

                with (
                    patch.object(
                        lm,
                        "npu_quant_ops",
                        SimpleNamespace(dynamic_quant=_fake_dynamic_quant),
                        create=True,
                    ),
                    patch.object(
                        lm,
                        "npu_matmul_ops",
                        SimpleNamespace(quant_matmul=_recording_quant_matmul),
                        create=True,
                    ),
                ):
                    x_2d = torch.randn(16, in_dim, dtype=params_dtype)
                    y_2d = method.apply(layer, x_2d)
                    self.assertEqual(recorded["scale_dtype"], expected_scale_dtype)
                    self.assertEqual(recorded["output_dtype"], params_dtype)
                    self.assertEqual(tuple(y_2d.shape), (16, out_dim))
                    ref_2d = F.linear(x_2d.float(), w.float())
                    cos = F.cosine_similarity(
                        y_2d.float().flatten(), ref_2d.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.999)

                    bias = torch.randn(out_dim, dtype=params_dtype)
                    y_bias = method.apply(layer, x_2d, bias=bias)
                    if expected_pad_dim > out_dim:
                        self.assertIsNone(recorded["bias"])
                    else:
                        self.assertIs(recorded["bias"], bias)
                    self.assertEqual(tuple(y_bias.shape), (16, out_dim))
                    ref_bias = F.linear(x_2d.float(), w.float(), bias.float())
                    cos_bias = F.cosine_similarity(
                        y_bias.float().flatten(), ref_bias.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos_bias, 0.999)

                    if expected_pad_dim > out_dim:
                        y_3d = method.apply(
                            layer, torch.randn(2, 3, in_dim, dtype=params_dtype)
                        )
                        self.assertEqual(tuple(y_3d.shape), (2, 3, out_dim))
                        y_empty = method.apply(
                            layer,
                            torch.empty(0, in_dim, dtype=params_dtype),
                            bias=bias,
                        )
                        self.assertEqual(tuple(y_empty.shape), (0, out_dim))


if __name__ == "__main__":
    unittest.main()
