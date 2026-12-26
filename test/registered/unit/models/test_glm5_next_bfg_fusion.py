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
        patch.object(glm5_next, "is_npu", return_value=False),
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
            patch.object(glm5_next, "is_npu", return_value=False),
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
            patch.object(glm5_next, "is_npu", return_value=True),
            patch.object(glm5_next, "is_npu_arch22", return_value=True),
            patch.object(glm5_next, "is_npu_arch35", return_value=False),
        ):
            self.assertEqual(
                glm5_next._kda_fp8_modules(),
                set(KDA_FP8_INPUT_MODULES) | {"o_proj"},
            )
            attention = make_attn(quant)
            self.assertTrue(attention.do_fuse_qkvbfg)
            self.assertFalse(attention.fuse_bfg)
            self.assertIs(
                type(attention.fused_qkvbfg_a_proj.quant_method),
                glm5_next._KdaNpuW8A8Int8LinearMethod,
            )
            self.assertIs(
                type(attention.o_proj.quant_method),
                glm5_next._KdaNpuW8A8Int8LinearMethod,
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
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(glm5_next, "is_npu_arch22", return_value=True),
                        patch.object(glm5_next, "is_npu_arch35", return_value=False),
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
                            glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                        ):
                            glm5_next.Glm5NextForConditionalGeneration.load_weights(
                                model, weight_items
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
                            if name not in ("f_a_proj", "g_a_proj"):
                                weight = weight.chunk(attn_tp, dim=0)[rank]
                            return F.linear(value, weight)

                        expected = (
                            torch.cat([linear(x, name) for name in QKV], dim=-1),
                            linear(x, "b_proj"),
                            linear(linear(x, "f_a_proj"), "f_b_proj"),
                            linear(linear(x, "g_a_proj"), "g_b_proj"),
                        )
                        with patch.object(
                            glm5_next._KdaNpuW8A8Int8LinearMethod,
                            "apply",
                            MockQuantizedLinearMethod.apply,
                        ):
                            forward = (
                                attention.forward_qkvbfg_fused
                                if attention.do_fuse_qkvbfg
                                else attention.forward_qkvbfg
                            )
                            for actual, reference in zip(forward(x, None), expected):
                                torch.testing.assert_close(
                                    actual, reference, atol=1e-5, rtol=1e-5
                                )

    def test_npu_non_arch22_is_rejected_and_reserves_arch35_fp8(self):
        for name, is_arch35, error_pattern in (
            ("arch35_a5", True, r"FP8.*arch35"),
            ("other_npu", False, "arch22"),
        ):
            with (
                self.subTest(arch=name),
                patch.object(glm5_next, "is_npu", return_value=True),
                patch.object(glm5_next, "is_npu_arch22", return_value=False),
                patch.object(glm5_next, "is_npu_arch35", return_value=is_arch35),
            ):
                with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        glm5_next._kda_fp8_modules()
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        glm5_next._resolve_kda_online_quant_config()
                with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""):
                    self.assertEqual(glm5_next._kda_fp8_modules(), frozenset())

    @torch.no_grad()
    def test_npu_w8a8_int8_quantization_padding_and_scale_dtype(self):
        from sglang.srt.hardware_backend.npu.quantization import linear_method_npu as lm
        from sglang.srt.hardware_backend.npu.quantization import linear_utils as lu
        from sglang.srt.hardware_backend.npu.utils import _is_nz_aligned

        def _fake_dynamic_quant(x_2d):
            x_f32 = x_2d.float()
            scale = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(x_f32 / scale), -128, 127).to(torch.int8)
            return q, scale.squeeze(-1)

        torch.manual_seed(0)
        cfg = glm5_next._KdaNpuW8A8Int8Config()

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
                self.assertEqual(layer.weight_scale.dtype, expected_scale_dtype)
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
                    acc = (x1.to(torch.int32) @ x2.to(torch.int32)).float()
                    out = acc * weight_scale.float().unsqueeze(0)
                    if pertoken_scale is not None:
                        out = out * pertoken_scale.float().unsqueeze(-1)
                    if bias is not None:
                        out = out + bias.float()
                    return out.to(output_dtype or params_dtype)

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

                    if expected_pad_dim > out_dim:
                        y_3d = method.apply(
                            layer, torch.randn(2, 3, in_dim, dtype=params_dtype)
                        )
                        self.assertEqual(tuple(y_3d.shape), (2, 3, out_dim))
                        y_empty = method.apply(
                            layer, torch.empty(0, in_dim, dtype=params_dtype)
                        )
                        self.assertEqual(tuple(y_empty.shape), (0, out_dim))


if __name__ == "__main__":
    unittest.main()
