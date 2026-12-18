import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import _prefer_torch_rowwise_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import glm5_next
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache.protocol import (
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

PREFIX = "model.layers.0.self_attn"
QKV = ("q_proj", "k_proj", "v_proj")
BFG = ("b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj")
KDA_FP8_INPUT_MODULES = ("qkv_proj", "f_a_proj", "g_a_proj")
KDA_FP8_ALL_MODULES = ",".join(KDA_FP8_INPUT_MODULES + ("o_proj",))


class MockQuantizedLinearMethod:
    """Keep dense storage so the test isolates routing and checkpoint loading."""

    create_weights = UnquantizedLinearMethod.create_weights

    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)


class MockFp8Config:
    def __init__(self, ignored):
        self.ignored_layers = {f"{PREFIX}.{name}" for name in ignored}

    is_linear_unquantized = QuantizationConfig.is_linear_unquantized

    def get_name(self):
        return "fp8"

    def get_quant_method(self, layer, prefix):
        names = (
            [prefix.replace("qkv_proj", name) for name in QKV]
            if prefix.endswith(".qkv_proj")
            else [prefix]
        )
        if all(name in self.ignored_layers for name in names):
            return UnquantizedLinearMethod()
        return MockQuantizedLinearMethod()


def quark_mxfp4_config(excluded):
    """A Quark MXFP4 export that keeps `excluded` in BF16, named as the HF
    checkpoint names them and mapped the way the loader maps them."""
    from sglang.srt.layers.quantization.quark.quark import QuarkConfig

    mxfp4 = {"dtype": "fp4", "qscheme": "per_group", "group_size": 32}
    model = glm5_next.Glm5NextForConditionalGeneration
    quant = QuarkConfig.from_config(
        {
            "quant_method": "quark",
            "export": {"kv_cache_group": [], "pack_method": "reorder"},
            "global_quant_config": {
                "weight": {**mxfp4, "is_dynamic": False, "scale_format": "e8m0"},
                "input_tensors": {**mxfp4, "is_dynamic": True, "scale_format": "e8m0"},
                "output_tensors": None,
                "bias": None,
            },
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "exclude": [
                f"model.language_model.layers.0.self_attn.{name}" for name in excluded
            ],
            "packed_modules_mapping": dict(model.packed_modules_mapping),
        }
    )
    quant.apply_weight_name_mapper(model.hf_to_sglang_mapper)
    return quant


class TestGlm5NextBfgFusion(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)
        patcher = patch.object(
            UnquantizedLinearMethod,
            "apply",
            MockQuantizedLinearMethod.apply,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @torch.no_grad()
    def test_projection_loading_matches_unfused_reference(self):
        torch.manual_seed(42)
        hidden, heads, dim = 16, 4, 8
        shapes = {name: (heads * dim, hidden) for name in QKV}
        shapes.update(
            b_proj=(heads, hidden),
            f_a_proj=(dim, hidden),
            g_a_proj=(dim, hidden),
            f_b_proj=(heads * dim, dim),
            g_b_proj=(heads * dim, dim),
        )
        weights = {name: torch.randn(shape) for name, shape in shapes.items()}
        x = torch.randn(7, hidden)
        for ignored, expected_route in (
            (QKV + BFG, (True, False)),
            (BFG, (False, True)),
            ((), (False, False)),
        ):
            for attn_tp, rank in ((1, 0), (2, 0), (2, 1)):
                with (
                    self.subTest(route=expected_route, attn_tp=attn_tp, rank=rank),
                    get_parallel().override(
                        tp_size=4,
                        tp_rank=rank,
                        attn_tp_size=attn_tp,
                        attn_tp_rank=rank,
                        attn_dp_size=4 // attn_tp,
                        attn_dp_rank=0,
                        attn_cp_size=1,
                        attn_cp_rank=0,
                        moe_tp_size=4,
                    ),
                ):
                    quant = MockFp8Config(ignored)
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
                    self.assertEqual(
                        (attention.do_fuse_qkvbfg, attention.fuse_bfg), expected_route
                    )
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
                        glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                    ):
                        glm5_next.Glm5NextForConditionalGeneration.load_weights(
                            model,
                            [
                                (f"{PREFIX}.{name}.weight", w)
                                for name, w in weights.items()
                            ],
                        )

                    def linear(value, name):
                        weight = weights[name]
                        if name not in ("f_a_proj", "g_a_proj"):
                            weight = weight.chunk(attn_tp, dim=0)[rank]
                        return F.linear(value, weight)

                    expected = (
                        torch.cat([linear(x, name) for name in QKV], dim=-1),
                        linear(x, "b_proj"),
                        linear(linear(x, "f_a_proj"), "f_b_proj"),
                        linear(linear(x, "g_a_proj"), "g_b_proj"),
                    )
                    forward = (
                        attention.forward_qkvbfg_fused
                        if attention.do_fuse_qkvbfg
                        else attention.forward_qkvbfg
                    )
                    for actual, reference in zip(forward(x, None), expected):
                        torch.testing.assert_close(
                            actual, reference, atol=1e-5, rtol=1e-5
                        )


def kda_fp8_modules(value, fp8_gemm=True, capability=(9, 0)):
    with (
        envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(value),
        patch.object(glm5_next, "cutlass_fp8_supported", return_value=fp8_gemm),
        patch.object(glm5_next, "get_device_capability", return_value=capability),
    ):
        return glm5_next._kda_fp8_modules()


class TestGlm5NextKdaFp8Switch(CustomTestCase):
    """SGLANG_OPT_GLM53_KDA_PTPC_MODULES parsing and wiring; the FP8 numerics run on
    GPU in test/registered/kernels/ops/gemm/test_glm53_kda_fp8_projection.py."""

    def setUp(self):
        super().setUp()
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

    def build(self, modules, quant_config=None):
        with (
            envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(modules),
            patch.object(glm5_next, "cutlass_fp8_supported", return_value=True),
            patch.object(glm5_next, "get_device_capability", return_value=(9, 0)),
        ):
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

    def test_input_projections_switch_together(self):
        # The fused input projection is one GEMM, so its parts cannot differ in dtype.
        self.assertEqual(
            kda_fp8_modules(KDA_FP8_ALL_MODULES),
            set(KDA_FP8_INPUT_MODULES) | {"o_proj"},
        )
        self.assertEqual(kda_fp8_modules("o_proj"), {"o_proj"})
        for partial in ("qkv_proj", "qkv_proj,f_a_proj", "g_a_proj,o_proj"):
            with (
                self.subTest(partial=partial),
                self.assertRaisesRegex(ValueError, "together"),
            ):
                kda_fp8_modules(partial)

    def test_switch_logs_once_that_it_is_experimental(self):
        glm5_next._warn_kda_fp8_experimental.cache_clear()
        with self.assertLogs(glm5_next.logger, "WARNING") as logs:
            for _ in range(2):  # the check runs for every KDA layer
                kda_fp8_modules("o_proj")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("experimental", logs.output[0])

    def test_rejects_unknown_module_and_gpus_other_than_hopper(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            kda_fp8_modules("in_proj")
        with self.assertRaisesRegex(ValueError, "Hopper"):
            kda_fp8_modules("o_proj", fp8_gemm=False)
        for capability in ((8, 9), (10, 0), (12, 0)):
            with (
                self.subTest(capability=capability),
                self.assertRaisesRegex(ValueError, "Hopper"),
            ):
                kda_fp8_modules("o_proj", capability=capability)
        with (
            envs.SGLANG_FORCE_FP8_MARLIN.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_FORCE_FP8_MARLIN"),
        ):
            kda_fp8_modules("o_proj")
        self.assertEqual(kda_fp8_modules("", fp8_gemm=False), frozenset())

    def test_switch_selects_the_fp8_method_per_projection(self):
        for modules, in_fp8, o_fp8 in (
            ("", False, False),
            ("o_proj", False, True),
            (",".join(KDA_FP8_INPUT_MODULES), True, False),
            (KDA_FP8_ALL_MODULES, True, True),
        ):
            with self.subTest(modules=modules):
                attention = self.build(modules)
                for layer, fp8 in (
                    (attention.fused_qkvbfg_a_proj, in_fp8),
                    (attention.o_proj, o_fp8),
                ):
                    expected = (
                        glm5_next._KdaFp8LinearMethod
                        if fp8
                        else UnquantizedLinearMethod
                    )
                    self.assertIs(type(layer.quant_method), expected)

    def test_fp8_checkpoint_keeps_the_bf16_projections_for_the_switch(self):
        # GLM-5.3-Flash's block-FP8 checkpoint lists the KDA projections as unquantized.
        attention = self.build(
            KDA_FP8_ALL_MODULES, MockFp8Config(QKV + BFG + ("o_proj",))
        )
        for layer in (attention.fused_qkvbfg_a_proj, attention.o_proj):
            self.assertIs(type(layer.quant_method), glm5_next._KdaFp8LinearMethod)
        with self.assertRaisesRegex(ValueError, "needs a BF16 o_proj"):
            self.build("o_proj", MockFp8Config(QKV + BFG))

    def test_unsupported_loads_and_runtime_modes_are_rejected(self):
        # These load formats copy processed tensors into parameters built from the
        # checkpoint; a transfer-engine seed serves its FP8 tensors to such peers.
        cases = [
            ({"load_format": fmt}, fmt)
            for fmt in ("remote_instance", "sharded_state", "presharded", "remote")
        ]
        cases.append(
            (
                {"remote_instance_weight_loader_start_seed_via_transfer_engine": True},
                "transfer-engine",
            )
        )
        # Elastic EP reloads lost experts from disk and ignores the update's refusal.
        cases.append(({"elastic_ep_backend": "mooncake"}, "elastic-ep-backend"))
        # The FP8 path picks its kernel by token count.
        cases.append(
            ({"enable_deterministic_inference": True}, "deterministic-inference")
        )
        for args, error in cases:
            with self.subTest(**args):
                override = get_context().override_server_args(
                    device="cpu", enable_lora=False, lora_paths=None, **args
                )
                override.install()
                self.addCleanup(override.restore)
                with self.assertRaisesRegex(ValueError, error):
                    kda_fp8_modules("o_proj")
                self.assertEqual(kda_fp8_modules(""), frozenset())

    def test_unfused_input_projection_is_rejected(self):
        # A quant config that quantizes the input projections turns the fusion off.
        with self.assertRaisesRegex(ValueError, "fused"):
            self.build(KDA_FP8_ALL_MODULES, MockFp8Config(("o_proj",)))

    def test_lora_is_rejected(self):
        override = get_context().override_server_args(enable_lora=True)
        override.install()
        self.addCleanup(override.restore)
        with self.assertRaisesRegex(ValueError, "LoRA"):
            kda_fp8_modules("o_proj")
        self.assertEqual(kda_fp8_modules(""), frozenset())
        # As in _can_fuse_proj, adapter paths alone count as LoRA.
        with (
            patch.object(
                glm5_next,
                "get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=["adapter"]),
            ),
            self.assertRaisesRegex(ValueError, "LoRA"),
        ):
            kda_fp8_modules("o_proj")

    def test_fp8_scaled_mm_keeps_the_aot_kernel_below_8192_rows(self):
        # _apply_dynamic_per_token calls the AOT kernel directly below 8192 rows, where
        # fp8_scaled_mm never prefers torch._scaled_mm.
        cuda = torch.device("cuda", 0)

        def tensor(shape, stride, dtype):
            # The predicate reads only metadata, so CUDA tensors are described, not allocated.
            return SimpleNamespace(
                shape=shape,
                ndim=len(shape),
                stride=lambda dim: stride[dim],
                dtype=dtype,
                device=cuda,
                is_contiguous=lambda: stride[-1] == 1,
                numel=lambda: shape[0] * shape[1],
            )

        def prefers_torch(m, n=24896, k=4096):
            return _prefer_torch_rowwise_fp8(
                tensor((m, k), (k, 1), torch.float8_e4m3fn),
                tensor((k, n), (1, k), torch.float8_e4m3fn),
                tensor((m, 1), (1, 1), torch.float32),
                tensor((n, 1), (1, 1), torch.float32),
                torch.bfloat16,
                None,
            )

        self.assertTrue(prefers_torch(8192))
        for n, k in ((24896, 4096), (6416, 4096), (3344, 4096), (4096, 8192)):
            with self.subTest(n=n, k=k):
                self.assertFalse(prefers_torch(8191, n, k))

    def test_ipc_weight_cache_is_rejected(self):
        # The checkpoint's quant config passes the allowlist, but the switch
        # quantizes its BF16 KDA projections at load.
        with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
            for where in ("daemon", "client"):
                with (
                    self.subTest(where=where),
                    self.assertRaisesRegex(
                        UnsupportedQuantForIPCError, "SGLANG_OPT_GLM53_KDA_PTPC"
                    ),
                ):
                    check_ipc_quant_support(
                        "fp8", {"weight_block_size": [128, 128]}, where=where
                    )

    @torch.no_grad()
    def test_modelslim_fuses_unquantized_kda_projections(self):
        from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig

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
        quant = ModelSlimConfig(desc)
        mapper = glm5_next.Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        # Mirror NPU mapping variant where .forget_gate. is stripped.
        with patch("sglang.srt.models.glm5_next.is_npu", return_value=True):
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
            quant.apply_weight_name_mapper(npu_mapper)
            quant.update_packed_modules_mapping(
                glm5_next.Glm5NextForConditionalGeneration.packed_modules_mapping
            )
        del mapper

        with get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            moe_tp_size=1,
        ):
            attention = glm5_next.Glm5NextLinearAttention(
                layer_idx=0,
                hidden_size=16,
                config=SimpleNamespace(
                    linear_attn_config={
                        "head_dim": 8,
                        "num_heads": 4,
                        "short_conv_kernel_size": 4,
                    }
                ),
                quant_config=quant,
                prefix=PREFIX,
            )
        self.assertTrue(attention.do_fuse_qkvbfg)
        self.assertFalse(attention.fuse_bfg)

        # Quantized q/k/v disables do_fuse_qkvbfg but still allows fuse_bfg.
        desc_qkv_quant = dict(desc)
        for name in ("q_proj", "k_proj", "v_proj"):
            desc_qkv_quant[f"model.language_model.layers.0.self_attn.{name}.weight"] = (
                "W8A8_DYNAMIC"
            )
        quant2 = ModelSlimConfig(desc_qkv_quant)
        quant2.apply_weight_name_mapper(npu_mapper)
        quant2.update_packed_modules_mapping(
            glm5_next.Glm5NextForConditionalGeneration.packed_modules_mapping
        )
        with patch.object(
            quant2,
            "is_linear_unquantized",
            side_effect=lambda p: (
                not any(
                    p.endswith(s)
                    for s in (".q_proj", ".k_proj", ".v_proj", ".qkv_proj")
                )
            ),
        ):
            self.assertFalse(
                glm5_next.Glm5NextLinearAttention._can_fuse_proj(
                    quant2, PREFIX, "fused_qkvbfg_a_proj", "fused_fg_b_proj"
                )
            )
            self.assertTrue(
                glm5_next.Glm5NextLinearAttention._can_fuse_proj(
                    quant2, PREFIX, "fused_bfg_a_proj", "fused_fg_b_proj"
                )
            )


class TestGlm5NextKdaNpuW8A8(CustomTestCase):
    """NPU on-load online W8A8 quantization for GLM-5.3-Flash KDA projections."""

    def setUp(self):
        super().setUp()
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

    def test_npu_switch_allows_npu_and_wires_w8a8_method(self):
        with (
            envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(KDA_FP8_ALL_MODULES),
            patch.object(glm5_next, "is_npu", return_value=True),
            patch.object(glm5_next, "cutlass_fp8_supported", return_value=False),
            patch.object(glm5_next, "get_device_capability", return_value=(0, 0)),
        ):
            self.assertEqual(
                glm5_next._kda_fp8_modules(),
                set(KDA_FP8_INPUT_MODULES) | {"o_proj"},
            )
            attention = glm5_next.Glm5NextLinearAttention(
                layer_idx=0,
                hidden_size=16,
                config=SimpleNamespace(
                    linear_attn_config={
                        "head_dim": 8,
                        "num_heads": 4,
                        "short_conv_kernel_size": 4,
                    }
                ),
                quant_config=MockFp8Config(QKV + BFG + ("o_proj",)),
                prefix=PREFIX,
            )
            self.assertIs(
                type(attention.fused_qkvbfg_a_proj.quant_method),
                glm5_next._KdaNpuW8A8LinearMethod,
            )
            self.assertIs(
                type(attention.o_proj.quant_method),
                glm5_next._KdaNpuW8A8LinearMethod,
            )

    @torch.no_grad()
    def test_npu_w8a8_padding_and_accuracy(self):
        from sglang.srt.hardware_backend.npu.quantization import linear_method_npu as lm
        from sglang.srt.hardware_backend.npu.quantization import linear_utils as lu
        from sglang.srt.hardware_backend.npu.utils import _is_nz_aligned

        def _fake_dynamic_quant(x_2d):
            x_f32 = x_2d.float()
            scale = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(x_f32 / scale), -128, 127).to(torch.int8)
            return q, scale.squeeze(-1)

        def _fake_quant_matmul(
            x1, x2, weight_scale, *, pertoken_scale=None, bias=None, output_dtype=None
        ):
            acc = (x1.to(torch.int32) @ x2.to(torch.int32)).float()
            out = acc * weight_scale.float().unsqueeze(0)
            if pertoken_scale is not None:
                out = out * pertoken_scale.float().unsqueeze(-1)
            if bias is not None:
                out = out + bias.float()
            return out.to(output_dtype or torch.bfloat16)

        torch.manual_seed(0)
        cfg = glm5_next._KdaNpuW8A8Config()
        self.assertEqual(cfg.get_name(), "kda_npu_w8a8")
        self.assertEqual(cfg.get_min_capability(), 0)
        self.assertEqual(cfg.get_scaled_act_names(), [])

        for out_dim, in_dim, expected_pad_dim in (
            (1796, 256, 1824),
            (3332, 256, 3360),
            (4096, 256, 4096),
        ):
            with self.subTest(out_dim=out_dim, expected_pad_dim=expected_pad_dim):
                method = cfg.get_quant_method(torch.nn.Linear(in_dim, out_dim), "")
                layer = torch.nn.Module()
                layer.quant_method = method
                method.create_weights(
                    layer, in_dim, [out_dim], in_dim, out_dim, torch.bfloat16
                )
                w_bf16 = (torch.randn(out_dim, in_dim) * 0.05).to(torch.bfloat16)
                layer.weight.data.copy_(w_bf16)

                with (
                    patch.object(glm5_next, "is_npu", return_value=True),
                    patch.object(
                        glm5_next.torch,
                        "npu",
                        SimpleNamespace(empty_cache=unittest.mock.Mock()),
                        create=True,
                    ) as mock_npu,
                    patch.object(lu, "npu_format_cast", side_effect=lambda t: t),
                ):
                    method.process_weights_after_loading(layer)
                    mock_npu.empty_cache.assert_called_once()
                    # Idempotent on repeated post-load calls
                    method.process_weights_after_loading(layer)

                self.assertEqual(layer.weight.dtype, torch.int8)
                self.assertEqual(tuple(layer.weight.shape), (in_dim, expected_pad_dim))
                self.assertTrue(_is_nz_aligned(layer.weight))
                self.assertEqual(layer.weight_scale.dtype, torch.bfloat16)
                self.assertEqual(tuple(layer.weight_scale.shape), (expected_pad_dim,))
                if expected_pad_dim > out_dim:
                    self.assertTrue(torch.all(layer.weight[:, out_dim:] == 0))
                self.assertIn(
                    "SGLANG_OPT_GLM53_KDA_PTPC_MODULES",
                    layer._derived_weight_cache_error,
                )
                self.assertIn(
                    "SGLANG_OPT_GLM53_KDA_PTPC_MODULES", layer._weight_export_error
                )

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
                        SimpleNamespace(quant_matmul=_fake_quant_matmul),
                        create=True,
                    ),
                ):
                    x_2d = torch.randn(16, in_dim, dtype=torch.bfloat16)
                    y_2d = method.apply(layer, x_2d)
                    self.assertEqual(tuple(y_2d.shape), (16, out_dim))
                    ref_2d = F.linear(x_2d.float(), w_bf16.float())
                    cos = F.cosine_similarity(
                        y_2d.float().flatten(), ref_2d.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.999)

                    x_3d = torch.randn(2, 3, in_dim, dtype=torch.bfloat16)
                    y_3d = method.apply(layer, x_3d)
                    self.assertEqual(tuple(y_3d.shape), (2, 3, out_dim))

                    y_empty = method.apply(
                        layer, torch.empty(0, in_dim, dtype=torch.bfloat16)
                    )
                    self.assertEqual(tuple(y_empty.shape), (0, out_dim))


class TestNpuLayerRunwayThrottle(CustomTestCase):
    """Bounded-runway NPU event throttle for Glm5NextModel eager prefill."""

    def test_ring_records_and_synchronizes_at_window_depth(self):
        events = []

        class FakeEvent:
            def __init__(self):
                self.id = len(events)
                self.ops = []
                events.append(self)

            def record(self):
                self.ops.append("record")

            def synchronize(self):
                self.ops.append("sync")

        with patch.object(
            glm5_next.torch,
            "npu",
            SimpleNamespace(Event=FakeEvent),
            create=True,
        ):
            throttle = glm5_next._NpuLayerRunwayThrottle(window=3)

            # Layers 0..2 populate the ring without synchronizing.
            for _ in range(3):
                throttle.wait_before_layer()
                throttle.record_after_layer()
            self.assertEqual(len(events), 3)
            self.assertEqual([ev.ops for ev in events], [["record"]] * 3)

            # Layer 3 synchronizes event 0 before re-recording it; Layer 4 syncs event 1.
            throttle.wait_before_layer()
            self.assertEqual(events[0].ops, ["record", "sync"])
            throttle.record_after_layer()
            self.assertEqual(events[0].ops, ["record", "sync", "record"])

            throttle.wait_before_layer()
            self.assertEqual(events[1].ops, ["record", "sync"])
            throttle.record_after_layer()

            # Simulate crossing a step boundary up to 8 layers total; ring stays 3 events.
            for _ in range(3):
                throttle.wait_before_layer()
                throttle.record_after_layer()

            self.assertEqual(len(events), 3)
            self.assertEqual(
                events[0].ops,
                ["record", "sync", "record", "sync", "record"],
            )
            self.assertEqual(
                events[1].ops,
                ["record", "sync", "record", "sync", "record"],
            )
            self.assertEqual(events[2].ops, ["record", "sync", "record"])

    def test_model_only_enables_throttle_on_npu(self):
        cfg = SimpleNamespace(
            pad_token_id=0,
            vocab_size=32,
            first_k_dense_replace=0,
            num_hidden_layers=0,
            hidden_size=16,
            rms_norm_eps=1e-6,
        )
        fake_parallel = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=False)
        )
        with (
            patch.object(glm5_next, "get_parallel", return_value=fake_parallel),
            patch.object(glm5_next, "make_pp_layers", return_value=([], 0, 0)),
            patch.object(
                glm5_next, "is_moe_input_scattered_across_dp_ranks", return_value=False
            ),
            patch.object(
                glm5_next, "cp_moe_fp8_transport_supported", return_value=False
            ),
        ):
            with patch.object(glm5_next, "is_npu", return_value=False):
                model_cpu = glm5_next.Glm5NextModel(config=cfg)
                self.assertIsNone(model_cpu._npu_runway_throttle)

            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                patch.object(
                    glm5_next.torch,
                    "npu",
                    SimpleNamespace(Event=object),
                    create=True,
                ),
            ):
                model_npu = glm5_next.Glm5NextModel(config=cfg)
                self.assertIsInstance(
                    model_npu._npu_runway_throttle, glm5_next._NpuLayerRunwayThrottle
                )


class TestGlm5NextKdaCpTransport(CustomTestCase):
    """Tests for KDA CP o_proj AllToAll transport optimization."""

    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        self.enterContext(envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""))
        self.enterContext(envs.SGLANG_OPT_GLM53_KDA_O_PROJ_ALLTOALL.override(False))
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)

    def test_feature_gating(self):
        base_parallel = dict(
            tp_size=16,
            tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=16,
            attn_cp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            moe_ep_size=16,
            moe_dp_size=1,
            moe_tp_size=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            enable_cp_decode_attn_tp=False,
            enable_attn_tp_input_scattered=False,
            enable_cp_tp_group_sharing=True,
        )
        # Off by default
        with (
            patch.object(glm5_next, "is_npu", return_value=True),
            patch.object(glm5_next, "linear_attn_parallel_group", return_value="tp"),
            patch.object(glm5_next, "linear_attn_tp_size", return_value=16),
            patch.object(
                glm5_next,
                "resolve_cp_transport_policy",
                return_value=glm5_next.CpTransportPolicy.ATTN_CP_EQUAL,
            ),
            get_parallel().override(**base_parallel),
        ):
            self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_supported())

        # Flag on: CP16 and DP2+CP8 supported; non-NPU and cp=1 gated out
        with (
            envs.SGLANG_OPT_GLM53_KDA_O_PROJ_ALLTOALL.override(True),
            patch.object(
                glm5_next,
                "resolve_cp_transport_policy",
                return_value=glm5_next.CpTransportPolicy.ATTN_CP_EQUAL,
            ),
        ):
            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                patch.object(
                    glm5_next, "linear_attn_parallel_group", return_value="tp"
                ),
                patch.object(glm5_next, "linear_attn_tp_size", return_value=16),
                get_parallel().override(**base_parallel),
            ):
                self.assertTrue(glm5_next._kda_cp_o_proj_alltoall_supported())

            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                patch.object(
                    glm5_next, "linear_attn_parallel_group", return_value="attn_cp"
                ),
                patch.object(glm5_next, "linear_attn_tp_size", return_value=8),
                get_parallel().override(
                    **{**base_parallel, "attn_dp_size": 2, "attn_cp_size": 8}
                ),
            ):
                self.assertTrue(glm5_next._kda_cp_o_proj_alltoall_supported())

            with (
                patch.object(glm5_next, "is_npu", return_value=False),
                patch.object(
                    glm5_next, "linear_attn_parallel_group", return_value="tp"
                ),
                patch.object(glm5_next, "linear_attn_tp_size", return_value=16),
                get_parallel().override(**base_parallel),
            ):
                self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_supported())

            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                patch.object(
                    glm5_next, "linear_attn_parallel_group", return_value="tp"
                ),
                patch.object(glm5_next, "linear_attn_tp_size", return_value=1),
                get_parallel().override(
                    **{
                        **base_parallel,
                        "tp_size": 1,
                        "moe_ep_size": 1,
                        "attn_cp_size": 1,
                    }
                ),
            ):
                self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_supported())

    @torch.no_grad()
    def test_opt2_o_proj_alltoall_numerical_equivalence(self):
        from sglang.srt.layers.cp import base as cp_base
        from sglang.srt.layers.cp.interleave import (
            InterleaveCPStrategy,
        )
        from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
        from sglang.srt.model_executor.forward_mode import ForwardMode

        torch.manual_seed(13)
        cp_size, hidden, heads, dim = 4, 24, 8, 4
        local_heads = heads // cp_size
        local_proj = local_heads * dim
        proj_size = heads * dim
        full_o_weight = torch.randn(hidden, proj_size)

        for block_size, seq_len in ((1, 13), (4, 15)):
            with self.subTest(block_size=block_size, seq_len=seq_len):
                strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
                with (
                    get_parallel().override(
                        tp_size=cp_size,
                        tp_rank=0,
                        attn_cp_size=cp_size,
                        attn_cp_rank=0,
                        attn_tp_size=1,
                        attn_tp_rank=0,
                        attn_dp_size=1,
                        attn_dp_rank=0,
                        moe_ep_size=cp_size,
                    ),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    cp_meta = strategy.build_metadata(seq_len, None, [seq_len])
                    pad_logical_token_to_physical(cp_meta)

                gathered_rows = cp_size * max(cp_meta.per_rank_actual_token)
                local_rows = gathered_rows // cp_size
                seq_x = torch.randn(seq_len, hidden)

                # Reference RowParallelLinear across all cp_size ranks
                rank_attns = []
                full_core_outs = [
                    torch.randn(1, gathered_rows, local_heads, dim)
                    for _ in range(cp_size)
                ]
                ref_partials = []
                for r in range(cp_size):
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ),
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(
                            glm5_next, "linear_attn_parallel_group", return_value="tp"
                        ),
                        patch.object(
                            glm5_next, "linear_attn_tp_size", return_value=cp_size
                        ),
                    ):
                        ref_attn = glm5_next.Glm5NextLinearAttention(
                            layer_idx=0,
                            hidden_size=hidden,
                            config=SimpleNamespace(
                                linear_attn_config={
                                    "head_dim": dim,
                                    "num_heads": heads,
                                    "short_conv_kernel_size": 4,
                                }
                            ),
                            quant_config=None,
                            prefix=PREFIX,
                            o_proj_alltoall=False,
                        )
                        ref_attn.o_proj.weight_loader(
                            ref_attn.o_proj.weight, full_o_weight
                        )
                        flat_core = full_core_outs[r].squeeze(0).flatten(-2)
                        ref_partials.append(
                            torch.nn.functional.linear(
                                flat_core, ref_attn.o_proj.weight
                            )
                        )
                # Reference: reorder seq->rank_major per rank, reduce_scatter sum over head shards
                with patch.object(cp_base, "_STRATEGY", strategy):
                    fb0 = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND, attn_cp_metadata=cp_meta
                    )
                    reordered_partials = []
                    for r in range(cp_size):
                        with get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ):
                            reordered_partials.append(
                                glm5_next._cp_interleave.cp_sequence_to_interleave_order(
                                    ref_partials[r], fb0, gathered_rows
                                )
                            )
                ref_sum_rank_major = torch.stack(reordered_partials, dim=0).sum(dim=0)

                # Test AllToAll replicated o_proj across all cp_size ranks
                opt_attns = []
                for r in range(cp_size):
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ),
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(
                            glm5_next, "linear_attn_parallel_group", return_value="tp"
                        ),
                        patch.object(
                            glm5_next, "linear_attn_tp_size", return_value=cp_size
                        ),
                    ):
                        a2a_attn = glm5_next.Glm5NextLinearAttention(
                            layer_idx=0,
                            hidden_size=hidden,
                            config=SimpleNamespace(
                                linear_attn_config={
                                    "head_dim": dim,
                                    "num_heads": heads,
                                    "short_conv_kernel_size": 4,
                                }
                            ),
                            quant_config=None,
                            prefix=PREFIX,
                            o_proj_alltoall=True,
                        )
                        a2a_attn.o_proj.weight_loader(
                            a2a_attn.o_proj.weight, full_o_weight
                        )
                        opt_attns.append(a2a_attn)

                # Step 1: capture send_buf on each rank before all_to_all_single
                fb_cp = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    logical_forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=cp_meta,
                )
                send_bufs = []
                with patch.object(cp_base, "_STRATEGY", strategy):
                    for r in range(cp_size):
                        with get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ):
                            send_bufs.append(
                                glm5_next._cp_interleave.cp_sequence_to_interleave_order(
                                    full_core_outs[r].squeeze(0).flatten(-2),
                                    fb_cp,
                                    gathered_rows,
                                )
                            )
                # Simulated all_to_all_single exchange matrix: [src_rank][dst_rank]
                recv_by_dst = [
                    torch.cat(
                        [
                            send_bufs[src][dst * local_rows : (dst + 1) * local_rows]
                            for src in range(cp_size)
                        ],
                        dim=0,
                    )
                    for dst in range(cp_size)
                ]

                for r in range(cp_size):
                    mock_group = SimpleNamespace(
                        all_to_all_single=lambda out, inp, _r=r: out.copy_(
                            recv_by_dst[_r]
                        )
                    )
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                            attn_cp_group=mock_group,
                        ),
                        patch.object(cp_base, "_STRATEGY", strategy),
                        patch.object(
                            opt_attns[r],
                            "forward_qkvbfg_fused",
                            return_value=(seq_x, seq_x, seq_x, seq_x),
                        ),
                        patch.object(
                            opt_attns[r].attn, "forward", return_value=full_core_outs[r]
                        ),
                        patch.object(
                            opt_attns[r].o_norm, "forward", side_effect=lambda x, _g: x
                        ),
                        patch.object(
                            glm5_next._cp_interleave,
                            "cp_interleave_to_sequence_order",
                            side_effect=lambda h, fb: h[:seq_len],
                        ),
                    ):
                        opt_attns[r].do_fuse_qkvbfg = False
                        with patch.object(
                            opt_attns[r],
                            "forward_qkvbfg",
                            return_value=(seq_x, seq_x, seq_x, seq_x),
                        ):
                            out_r = opt_attns[r].forward(
                                torch.zeros(gathered_rows, hidden), fb_cp
                            )
                    ref_r = ref_sum_rank_major[r * local_rows : (r + 1) * local_rows]
                    torch.testing.assert_close(out_r, ref_r, atol=1e-5, rtol=1e-5)

        # Also test non-CP BatchVariant.ORDINARY fallback head-gather
        ord_tokens = 3
        ord_fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logical_forward_mode=ForwardMode.DECODE,
            attn_cp_metadata=None,
        )
        full_head_tensor = torch.cat(
            [
                full_core_outs[src].squeeze(0).flatten(-2)[:ord_tokens]
                for src in range(cp_size)
            ],
            dim=0,
        )
        expected_ord = F.linear(
            full_head_tensor.view(cp_size, ord_tokens, local_proj)
            .transpose(0, 1)
            .reshape(ord_tokens, proj_size),
            full_o_weight,
        )
        with (
            get_parallel().override(
                tp_size=cp_size,
                tp_rank=0,
                attn_cp_size=cp_size,
                attn_cp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                moe_ep_size=cp_size,
            ),
            patch.object(
                glm5_next,
                "attn_cp_all_gather_into_tensor",
                side_effect=lambda dst, _src: dst.copy_(full_head_tensor),
            ),
            patch.object(
                opt_attns[0],
                "forward_qkvbfg",
                return_value=(
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                ),
            ),
            patch.object(
                opt_attns[0].attn,
                "forward",
                return_value=full_core_outs[0][:, :ord_tokens],
            ),
            patch.object(opt_attns[0].o_norm, "forward", side_effect=lambda x, _g: x),
        ):
            opt_attns[0].do_fuse_qkvbfg = False
            ord_out = opt_attns[0].forward(torch.zeros(ord_tokens, hidden), ord_fb)
        torch.testing.assert_close(ord_out, expected_ord, atol=1e-5, rtol=1e-5)

    def test_stage_facts_and_layer_stack_all_combinations(self):
        from sglang.srt.layers.layer_boundary import append_stages, layer_stack
        from sglang.srt.layers.layer_boundary.facts import facts_of
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.test import boundary_fixtures as fixture

        cfg = SimpleNamespace(
            mhc=True,
            hc_mult=4,
            n_routed_experts=288,
            first_k_dense_replace=0,
            moe_layer_freq=1,
            is_kda_layer=lambda idx: idx % 4 != 3,
        )
        topologies = [
            (
                "CP16",
                dict(
                    attn_dp=1,
                    attn_tp=1,
                    attn_cp=16,
                    attn_dp_rank=0,
                    attn_cp_rank=0,
                    tp_rank=0,
                    enable_prefill_cp=True,
                    enable_cp_tp_group_sharing=True,
                    moe_dense_tp_size=1,
                    moe_ep_size=16,
                    moe_tp_size=1,
                ),
                "tp",
            ),
            (
                "DP2_CP8",
                dict(
                    attn_dp=2,
                    attn_tp=1,
                    attn_cp=8,
                    attn_dp_rank=1,
                    attn_cp_rank=2,
                    tp_rank=10,
                    enable_prefill_cp=True,
                    enable_cp_tp_group_sharing=True,
                    moe_dense_tp_size=1,
                    moe_ep_size=16,
                    moe_tp_size=1,
                    attn_cp_group=SimpleNamespace(
                        name="attn_cp", ranks=list(range(8, 16))
                    ),
                ),
                "attn_cp",
            ),
        ]
        for topo_name, par_kwargs, lin_grp in topologies:
            parallel = fixture.parallel_of(**par_kwargs)
            for o_a2a in (False, True):
                with self.subTest(topo=topo_name, o_a2a=o_a2a):
                    norm = fixture.Norm()
                    with (
                        fixture.planning(parallel, a2a=True, dsa_cp=True),
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(
                            glm5_next,
                            "linear_attn_parallel_group",
                            return_value=lin_grp,
                        ),
                        get_parallel().override(enable_cp_tp_group_sharing=True),
                        layer_stack(),
                    ):
                        kda_facts = glm5_next.Glm5NextDecoderLayer.stage_facts(
                            cfg,
                            0,
                            kda_cp_o_proj_alltoall=o_a2a,
                        )
                        attn_decl, ffn_decl = (
                            glm5_next.Glm5NextDecoderLayer.stage_facts(
                                cfg,
                                0,
                                kda_cp_o_proj_alltoall=o_a2a,
                            )
                        )
                        self.assertEqual(
                            [facts_of(d) for d in kda_facts],
                            [facts_of(attn_decl), facts_of(ffn_decl)],
                        )
                        b_attn, b_ffn = append_stages(
                            (attn_decl, norm), (ffn_decl, norm)
                        )
                    cp_edge = b_attn.plan.edges[
                        glm5_next.BatchVariant.CONTEXT_PARALLEL
                    ].outgoing
                    if o_a2a:
                        self.assertIsNotNone(b_attn.declaration.row_transport)
                        self.assertIsNone(cp_edge.produced.group)
                        self.assertIsNotNone(
                            b_attn.declaration.row_transport.rows[
                                glm5_next.BatchVariant.ORDINARY
                            ]
                        )
                        cp_rows = b_attn.declaration.row_transport.rows[
                            glm5_next.BatchVariant.CONTEXT_PARALLEL
                        ]
                        local_x = torch.randn(4, 8)
                        gathered_x = torch.randn(16, 8)
                        local_out = torch.randn(4, 8)
                        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
                        with patch.object(
                            glm5_next._cp_interleave,
                            "attn_cp_interleave_gather",
                            return_value=gathered_x,
                        ) as mock_gather:
                            transport = b_attn.declaration.row_transport.bind(
                                local_x, fb, None, cp_rows, None
                            )
                        mock_gather.assert_called_once_with(local_x)
                        self.assertIs(transport.input, gathered_x)
                        self.assertFalse(transport.sum_in_return)
                        self.assertIs(transport.return_output(local_out), local_out)
                        transport.release()
                        self.assertIsNone(transport.input)
                    else:
                        self.assertIsNone(b_attn.declaration.row_transport)
                    self.assertIsNotNone(b_ffn.plan)


if __name__ == "__main__":
    unittest.main()
