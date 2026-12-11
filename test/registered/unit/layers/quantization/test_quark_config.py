"""Unit tests for QuarkConfig and its MoE scheme — CPU-only, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import importlib
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.moe import smallm_moe_gfx950
from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.quark import quark as quark_config_mod
from sglang.srt.layers.quantization.quark.quark import (
    QuarkConfig,
    _build_mixed_precision_layer_quant_config,
    _mixed_precision_layer_map,
    _parse_nvfp4_excludes,
)
from sglang.srt.layers.quantization.quark.schemes import (
    quark_w4a4_mxfp4_moe as quark_moe,
)
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.layers.quantization.quark.utils import check_equal_or_regex_match
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.test.test_utils import CustomTestCase

_GET_CAP = "sglang.srt.layers.quantization.quark.quark.get_device_capability"


def _bare_config() -> QuarkConfig:
    """Skip __init__ — _check_scheme_supported reads no instance attributes."""
    return QuarkConfig.__new__(QuarkConfig)


class TestCheckSchemeSupportedError(CustomTestCase):
    """Regression for `RuntimeError("a", "b", "c")` being passed three args.

    Bug: `_check_scheme_supported` raised `RuntimeError` with three positional
    string fragments. `RuntimeError.__str__` formats `self.args` as a tuple
    when `len(args) != 1`, so the user saw
        ('Quantization scheme is not supported for ', 'the current GPU…', 'Current capability: 70.')
    instead of a sentence. Fix: pass one already-joined message.
    """

    def test_error_is_single_argument(self):
        # The structural assertion that catches the bug regardless of wording.
        with patch(_GET_CAP, return_value=(7, 0)):  # capability = 70 < 200
            with self.assertRaises(RuntimeError) as ctx:
                _bare_config()._check_scheme_supported(min_capability=200)
        err = ctx.exception
        self.assertEqual(
            len(err.args),
            1,
            f"RuntimeError must carry a single joined message, got {err.args!r}",
        )

    # ---- Guardrails: unchanged code paths ---------------------------------

    def test_unsupported_returns_false_when_error_disabled(self):
        with patch(_GET_CAP, return_value=(7, 0)):
            ok = _bare_config()._check_scheme_supported(min_capability=200, error=False)
        self.assertFalse(ok)

    def test_supported_returns_true(self):
        with patch(_GET_CAP, return_value=(8, 0)):  # capability = 80 >= 70
            ok = _bare_config()._check_scheme_supported(min_capability=70)
        self.assertTrue(ok)

    def test_no_device_returns_false(self):
        # get_device_capability() reports a device without one as (None, None).
        with patch(_GET_CAP, return_value=(None, None)):
            ok = _bare_config()._check_scheme_supported(min_capability=70)
        self.assertFalse(ok)


class TestMixedPrecisionLayerConfig(CustomTestCase):
    """NVFP4-only-experts + FP8-elsewhere online requant (quark_mxfp4).

    A MIXED_PRECISION NVFP4 checkpoint (e.g. nvidia/Qwen3.5-397B-A17B-NVFP4-V2)
    keeps some layers in NVFP4 while others in FP8. Online requant must send
    only the NVFP4 layers through the dequant->MXFP4 path and load the FP8 layers
    as FP8.
    """

    _LAYER_MAP_SRC = {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
            "model.language_model.layers.0.self_attn.k_proj": {"quant_algo": "FP8"},
            "model.language_model.layers.0.self_attn.v_proj": {"quant_algo": "FP8"},
            "model.language_model.layers.0.self_attn.o_proj": {"quant_algo": "FP8"},
            "model.language_model.layers.0.mlp.shared_expert.gate_proj": {
                "quant_algo": "FP8"
            },
            "model.language_model.layers.0.mlp.shared_expert.down_proj": {
                "quant_algo": "FP8"
            },
            "model.language_model.layers.0.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            },
            "model.language_model.layers.1.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            },
            "model.language_model.layers.1.self_attn.q_proj": {"quant_algo": "FP8"},
        },
    }

    def _build_bare_config(self) -> QuarkConfig:
        layer_map = _mixed_precision_layer_map(self._LAYER_MAP_SRC)
        layer_quant_config, has_nvfp4 = _build_mixed_precision_layer_quant_config(
            layer_map
        )
        self.assertTrue(has_nvfp4)
        synth_config = QuarkConfig._create_online_mxfp4_config(
            model_type="qwen3_5_moe",
            layer_quant_config=layer_quant_config,
        )
        synth_config["packed_modules_mapping"] = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        quark_config = _bare_config()
        quark_config.quant_config = synth_config
        quark_config.packed_modules_mapping = synth_config["packed_modules_mapping"]
        quark_config.exclude_layers = synth_config["exclude"]
        return quark_config

    def test_experts_route_to_mxfp4_requant(self):
        # fnmatch keys (not `re:`) must match the sglang module path so experts
        # hit the fp4 target, not fall through to the global config
        quark_config = self._build_bare_config()
        matched = quark_config._find_matched_config(
            "model.layers.0.mlp.experts", torch.nn.Module()
        )
        self.assertEqual(matched["weight"]["dtype"], "fp4")
        self.assertEqual(matched["weight"]["group_size"], 32)

    def test_fp8_layers_not_requantized(self):
        quark_config = self._build_bare_config()
        for name in (
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_expert.down_proj",
        ):
            matched = quark_config._find_matched_config(name, torch.nn.Module())
            self.assertEqual(matched["weight"]["dtype"], "fp8_e4m3", msg=name)
            self.assertEqual(matched["weight"]["qscheme"], "per_tensor", msg=name)

    def test_fused_qkv_shards_share_fp8_scheme(self):
        # _find_matched_config expands qkv_proj -> q/k/v shards and requires a
        # consistent scheme; all three are FP8 so this must resolve
        quark_config = self._build_bare_config()
        matched = quark_config._find_matched_config(
            "model.layers.0.self_attn.qkv_proj", torch.nn.Module()
        )
        self.assertEqual(matched["weight"]["dtype"], "fp8_e4m3")

    def test_shared_expert_fusion_disabled_on_precision_mismatch(self):
        quark_config = self._build_bare_config()
        self.assertFalse(quark_config.can_fuse_shared_expert())

    def test_mixed_precision_skips_model_type_default_excludes(self):
        quark_config = self._build_bare_config()
        self.assertNotIn("re:.*shared_expert", quark_config.exclude_layers)
        self.assertNotIn("re:.*o_proj", quark_config.exclude_layers)

    def test_non_mixed_config_returns_none(self):
        self.assertIsNone(_mixed_precision_layer_map({"quant_algo": "NVFP4"}))


class TestFusedExpertConfig(CustomTestCase):
    """Per-expert-only entries must not leave a FusedMoE on the global scheme."""

    _FP8 = {
        "weight": {
            "dtype": "fp8_e4m3",
            "qscheme": "per_block",
            "block_size": [128, 128],
        },
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "qscheme": "per_group",
            "group_size": 128,
        },
    }
    _MXFP4 = {
        "weight": {"dtype": "fp4", "qscheme": "per_group", "group_size": 32},
        "input_tensors": {"dtype": "fp4", "qscheme": "per_group", "group_size": 32},
    }
    _PREFIX = "model.decoder.mlp.experts"

    def _entries(self, num_experts):
        return {
            f"{index}.{projection}": deepcopy(self._FP8)
            for index in range(num_experts)
            for projection in ("gate_proj", "up_proj", "down_proj")
        }

    def _config_with(self, layer_quant_config):
        quark_config = _bare_config()
        quark_config.quant_config = {
            "layer_quant_config": layer_quant_config,
            "layer_type_quant_config": {},
            "global_quant_config": self._MXFP4,
        }
        quark_config.packed_modules_mapping = {}
        return quark_config

    def _lookup(self, entries):
        quark_config = self._config_with(
            {f"{self._PREFIX}.{s}": cfg for s, cfg in entries.items()}
        )
        return quark_config._find_matched_config(self._PREFIX, torch.nn.Module())

    def test_fused_moe_resolves_from_per_expert_entries(self):
        matched = self._lookup(self._entries(288))
        self.assertEqual(matched["weight"]["dtype"], "fp8_e4m3")

    def test_incomplete_or_mixed_expert_coverage_raises(self):
        missing = {s: c for s, c in self._entries(4).items() if not s.startswith("2.")}
        conflicting = self._entries(4)
        conflicting["2.up_proj"] = deepcopy(self._MXFP4)
        partial_projections = self._entries(4)
        del partial_projections["3.down_proj"]
        cases = {
            "missing_expert": (missing, "skip experts"),
            "conflicting_scheme": (conflicting, "different quantization"),
            "partial_projections": (partial_projections, "different projections"),
            "fused_param_name": ({"w13_weight_scale": self._FP8}, "expert index"),
        }
        for name, (entries, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self._lookup(entries)

    def test_experts_without_per_expert_entries_fall_through_to_global(self):
        self.assertEqual(self._lookup({})["weight"]["dtype"], "fp4")


class TestParseNvfp4Excludes(CustomTestCase):
    """ModelOpt `ignore` lists mix `re:`-prefixed regexes with fnmatch globs."""

    def test_already_regex_entries_pass_through_and_match(self):
        # wrapping an already-`re:` entry with another `re:` +
        # fnmatch.translate produced `re:(?s:re:\\..*...)` which never matches,
        excludes = _parse_nvfp4_excludes(
            {"ignore": [r"re:.*linear_attn\.in_proj_a$", "mtp*"]}
        )
        self.assertTrue(
            check_equal_or_regex_match("model.layers.0.linear_attn.in_proj_a", excludes)
        )
        # fnmatch glob still translated and matches.
        self.assertTrue(check_equal_or_regex_match("mtp.layers.0.foo", excludes))
        # A quantized layer stays un-excluded.
        self.assertFalse(
            check_equal_or_regex_match("model.layers.0.mlp.experts", excludes)
        )


class TestQuarkPerLayerBlockFp8(CustomTestCase):
    _BLOCK_FP8_CONFIG = {
        "weight": {
            "dtype": "fp8_e4m3",
            "qscheme": "per_block",
            "block_size": [128, 128],
            "is_dynamic": False,
        },
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "qscheme": "per_group",
            "group_size": 128,
            "is_dynamic": True,
        },
        "output_tensors": None,
        "bias": None,
    }

    def _build_bare_config(self) -> QuarkConfig:
        config = _bare_config()
        config.quant_config = {
            "layer_quant_config": {
                "model.language_model.layers.0.mlp.down_proj": self._BLOCK_FP8_CONFIG
            },
            "layer_type_quant_config": {},
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "is_dynamic": False,
                    "scale_format": "e8m0",
                },
                "input_tensors": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "is_dynamic": True,
                    "scale_format": "e8m0",
                },
            },
        }
        config.exclude_layers = []
        config.kv_cache_group = []
        config.packed_modules_mapping = {}
        config.excluded_fp8_config = None
        config._online_quantized_layers = set()
        return config

    def test_model_mapper_rewrites_explicit_layer_config(self):
        config = self._build_bare_config()

        config.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )

        self.assertIn(
            "model.layers.0.mlp.down_proj",
            config.quant_config["layer_quant_config"],
        )

    def test_model_mapper_rewrites_fused_visual_exclusion(self):
        config = self._build_bare_config()
        config.exclude_layers = ["model.visual.blocks.0.attn.qkv"]

        config.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )

        self.assertEqual(
            config.exclude_layers,
            ["visual.blocks.0.attn.qkv_proj"],
        )
        self.assertNotIn(
            "model.language_model.layers.0.mlp.down_proj",
            config.quant_config["layer_quant_config"],
        )

    def test_explicit_block_fp8_linear_uses_fp8_method(self):
        config = self._build_bare_config()
        config.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )
        layer = LinearBase.__new__(LinearBase)

        method = config.get_quant_method(layer, "model.layers.0.mlp.down_proj")

        self.assertIsInstance(method, Fp8LinearMethod)
        self.assertTrue(method.quant_config.is_checkpoint_fp8_serialized)
        self.assertEqual(method.quant_config.weight_block_size, [128, 128])

    def test_dynamic_block_fp8_weight_is_not_treated_as_serialized(self):
        layer_config = deepcopy(self._BLOCK_FP8_CONFIG)
        layer_config["weight"]["is_dynamic"] = True

        self.assertIsNone(QuarkConfig._get_block_fp8_config(layer_config, {}))

    def test_unmatched_layer_still_uses_global_quark_config(self):
        config = self._build_bare_config()
        config.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )

        matched = config._find_matched_config(
            "model.layers.4.mlp.down_proj", torch.nn.Module()
        )

        self.assertEqual(matched["weight"]["dtype"], "fp4")


class TestDeepseekV4QuarkMapping(CustomTestCase):
    """amd/DeepSeek-V4-*-MXFP4 layout: MXFP4 experts everywhere, but the MTP
    block keeps FP8-block shared experts; specs are keyed by checkpoint names."""

    _HF_CONFIG = SimpleNamespace(quantization_config={"quant_method": "quark"})

    _FP8 = TestQuarkPerLayerBlockFp8._BLOCK_FP8_CONFIG
    _MXFP4 = {
        "weight": {
            "dtype": "fp4",
            "qscheme": "per_group",
            "group_size": 32,
            "is_dynamic": False,
            "scale_format": "e8m0",
        },
        "input_tensors": {
            "dtype": "fp4",
            "qscheme": "per_group",
            "group_size": 32,
            "is_dynamic": True,
            "scale_format": "e8m0",
        },
        "output_tensors": None,
        "bias": None,
    }

    def _config_for(self, model_cls) -> QuarkConfig:
        config = _bare_config()
        config.quant_config = {
            "layer_quant_config": {
                "layers.0.attn.wq_a": deepcopy(self._FP8),
                "layers.0.attn.wkv": deepcopy(self._FP8),
                **{
                    f"mtp.0.ffn.shared_experts.w{i}": deepcopy(self._FP8)
                    for i in (1, 2, 3)
                },
                **{
                    f"mtp.0.ffn.experts.{e}.w{i}": deepcopy(self._MXFP4)
                    for e in range(2)
                    for i in (1, 2, 3)
                },
            },
            "layer_type_quant_config": {},
            "global_quant_config": deepcopy(self._MXFP4),
        }
        config.exclude_layers = []
        config.kv_cache_group = []
        config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        config.excluded_fp8_config = None
        config.is_prequantized = True
        config.dequantization_config = None
        config._online_quantized_layers = set()
        config.apply_weight_name_mapper(
            model_cls.get_hf_to_sglang_mapper(self._HF_CONFIG)
        )
        return config

    def test_only_draft_vetoes_fusion_on_fp8_mtp_shared_experts(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

        self.assertTrue(
            self._config_for(DeepseekV4ForCausalLM).can_fuse_shared_expert()
        )
        self.assertFalse(
            self._config_for(DeepseekV4ForCausalLMNextN).can_fuse_shared_expert()
        )

    def test_fused_wqkv_a_takes_the_wq_a_block_fp8_spec(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        config = self._config_for(DeepseekV4ForCausalLM)
        layer = LinearBase.__new__(LinearBase)

        method = config.get_quant_method(layer, "model.layers.0.self_attn.wqkv_a")

        self.assertIsInstance(method, Fp8LinearMethod)


def _stub(*args, **kwargs):
    return None


def _fake_aiter_shuffle_modules():
    """The aiter modules the scheme imports at load, so this stays a CPU test."""
    shuffle = types.ModuleType("aiter.ops.shuffle")
    for name in (
        "moe_shuffle_scale",
        "moe_shuffle_weight",
        "shuffle_scale_a16w4",
        "shuffle_weight",
        "shuffle_weight_a16w4",
    ):
        setattr(shuffle, name, _stub)
    fp4_utils = types.ModuleType("aiter.utility.fp4_utils")
    fp4_utils.e8m0_shuffle = _stub
    triton_quant = types.ModuleType("aiter.ops.triton.quant")
    triton_quant.dynamic_mxfp4_quant = _stub
    return {
        "aiter.ops.shuffle": shuffle,
        "aiter.utility.fp4_utils": fp4_utils,
        "aiter.ops.triton.quant": triton_quant,
    }


class TestQuarkMxfp4MoEShuffleImports(CustomTestCase):
    """process_weights_after_loading's shuffle helpers must be bound wherever it
    calls them, whatever SGLANG_USE_AITER says: e8m0_shuffle() on gfx95 and
    moe_shuffle_scale()/moe_shuffle_weight() on gfx1250."""

    def _reload_without_env(self, *, is_gfx95, is_gfx1250):
        previous = os.environ.pop("SGLANG_USE_AITER", None)
        arch = "gfx950" if is_gfx95 else "gfx1250" if is_gfx1250 else "gfx942"
        try:
            with (
                patch.dict(sys.modules, _fake_aiter_shuffle_modules()),
                patch("sglang.srt.utils.is_hip", lambda: True),
                patch("sglang.srt.utils.is_gfx95_supported", lambda: is_gfx95),
                patch("sglang.srt.utils.is_gfx1250_supported", lambda: is_gfx1250),
                patch(
                    "torch.cuda.get_device_properties",
                    lambda _: SimpleNamespace(gcnArchName=arch),
                ),
            ):
                return importlib.reload(quark_moe)
        finally:
            if previous is not None:
                os.environ["SGLANG_USE_AITER"] = previous

    def tearDown(self):
        importlib.reload(quark_moe)

    def test_gfx95_binds_the_scale_and_weight_shuffles(self):
        reloaded = self._reload_without_env(is_gfx95=True, is_gfx1250=False)

        self.assertTrue(reloaded._is_shuffle_moe_mxfp4)
        self.assertTrue(hasattr(reloaded, "e8m0_shuffle"))
        self.assertTrue(hasattr(reloaded, "shuffle_weight"))

    def test_gfx1250_binds_the_n32k4_shuffles(self):
        reloaded = self._reload_without_env(is_gfx95=False, is_gfx1250=True)

        self.assertTrue(hasattr(reloaded, "moe_shuffle_scale"))
        self.assertTrue(hasattr(reloaded, "moe_shuffle_weight"))

    def test_other_hip_arches_still_follow_the_env_var(self):
        reloaded = self._reload_without_env(is_gfx95=False, is_gfx1250=False)

        self.assertFalse(reloaded._use_aiter)


class _Runner:
    """Records the quant_info apply_weights() hands to the runner."""

    def __init__(self):
        self.quant_info = None

    def run(self, dispatch_output, quant_info):
        self.quant_info = quant_info
        return dispatch_output


class TestQuarkMxfp4MoEAiterQuantInfo(CustomTestCase):
    """apply_weights assembles what the AITER runner consumes.

    The gfx950 e2e builds AiterMoeQuantInfo by hand, so dropping the gate/up
    layout, the clamp or the padding here would leave it passing while served
    experts read the gate and up halves swapped.
    """

    def test_apply_forwards_clamp_separated_layout_and_padding(self):
        scheme = object.__new__(QuarkW4A4MXFp4MoE)
        scheme.moe_runner_config = MoeRunnerConfig(swiglu_limit=10.0)
        scheme.runner = _Runner()

        layer = SimpleNamespace(
            w13_weight=torch.zeros((1, 4, 2), dtype=torch.uint8),
            w2_weight=torch.zeros((1, 2, 2), dtype=torch.uint8),
            w13_weight_scale=torch.ones((1, 4, 1), dtype=torch.uint8),
            w2_weight_scale=torch.ones((1, 2, 1), dtype=torch.uint8),
            hidden_pad=0,
            intermediate_pad=128,
            dispatcher=SimpleNamespace(expert_mask_gpu=torch.tensor([True, False])),
        )
        layer.w13_weight.is_shuffled = True
        fake_moe_common = types.ModuleType("aiter.ops.flydsl.moe_common")
        fake_moe_common.GateMode = SimpleNamespace(
            SEPARATED=SimpleNamespace(value="separated"),
            INTERLEAVE=SimpleNamespace(value="interleave"),
        )

        with (
            patch.dict(sys.modules, {"aiter.ops.flydsl.moe_common": fake_moe_common}),
            patch.object(quark_moe, "_is_gfx95", True),
            patch.object(quark_moe, "_is_gfx1250", False),
        ):
            marker = object()
            result = scheme.apply_weights(layer, marker)

        self.assertIs(result, marker)
        quant_info = scheme.runner.quant_info
        self.assertEqual(quant_info.quant_type, AiterQuantType.PER_1X32)
        self.assertEqual(quant_info.swiglu_limit, 10.0)
        self.assertEqual(quant_info.hidden_pad, 0)
        self.assertEqual(quant_info.intermediate_pad, 128)
        self.assertEqual(quant_info.fused_moe_kwargs, {"gate_mode": "separated"})
        self.assertIs(quant_info.expert_mask, layer.dispatcher.expert_mask_gpu)
        self.assertTrue(quant_info.w13_weight.is_shuffled)
        self.assertTrue(quant_info.w2_weight.is_shuffled)


class TestQuarkMxfp4MoEPaddedTpLoading(CustomTestCase):
    """aiter skips the last intermediate_pad channels of every TP rank, so each
    rank's real checkpoint channels must load at the head of its padded buffer.
    Regression: DeepSeek-V4-Pro TP8 (384 -> 512) silently lost 25% of channels."""

    TP, REAL, PADDED, COLS = 8, 384, 512, 3

    def _load_rank(self, rank, loader):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        moe = SimpleNamespace(
            moe_runner_config=SimpleNamespace(is_gated=True),
            quant_method=SimpleNamespace(),
            quant_config=None,
            use_padded_loading=True,
            use_presharded_weights=False,
            moe_tp_rank=rank,
            moe_tp_size=self.TP,
        )

        def fused_moe_weight_loader(param, w, name, shard_id, expert_id):
            load = FusedMoE._load_w2 if shard_id == "w2" else FusedMoE._load_w13
            load(
                moe,
                expert_data=param.data[expert_id],
                shard_dim=1 if shard_id == "w2" else 0,
                shard_id=shard_id,
                loaded_weight=w,
            )

        load = loader(fused_moe_weight_loader)
        full = self.TP * self.REAL
        channel = torch.arange(1, full + 1, dtype=torch.float32)
        gate, up = channel[:, None].repeat(1, self.COLS), -channel[:, None]
        down = channel[None, :].repeat(self.COLS, 1)
        w13 = torch.full((1, 2 * self.PADDED, self.COLS), float("nan"))
        w2 = torch.full((1, self.COLS, self.PADDED), float("nan"))
        load(w13, gate, "w13_weight", "w1", 0)
        load(w13, up.repeat(1, self.COLS), "w13_weight", "w3", 0)
        load(w2, down, "w2_weight", "w2", 0)
        return w13[0], w2[0]

    def test_each_rank_holds_its_own_channels_then_zero_padding(self):
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            _rank_chunk_padding_loader,
        )

        loader = lambda wl: _rank_chunk_padding_loader(wl, tp_size=self.TP)
        real, padded = self.REAL, self.PADDED
        for rank in range(self.TP):
            w13, w2 = self._load_rank(rank, loader)
            expected = torch.arange(rank * real + 1, (rank + 1) * real + 1).float()
            with self.subTest(rank=rank):
                self.assertTrue(torch.equal(w13[:real, 0], expected))
                self.assertTrue(torch.equal(w13[padded : padded + real, 0], -expected))
                self.assertTrue(torch.equal(w2[0, :real], expected))
                self.assertEqual(w13[real:padded].abs().sum().item(), 0)
                self.assertEqual(w13[padded + real :].abs().sum().item(), 0)
                self.assertEqual(w2[:, real:].abs().sum().item(), 0)

    def test_unpadded_weights_pass_through_unchanged(self):
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            _pad_tp_chunks,
        )

        weight = torch.randn(self.TP * self.REAL, self.COLS)
        out = _pad_tp_chunks(weight, dim=0, tp_size=self.TP, padded=self.REAL)
        self.assertIs(out, weight)


class TestQuarkMxfp4MoEFlydslPadding(CustomTestCase):
    """AITER's FlyDSL W4A4 MoE takes multiples of 128 intermediate columns: a
    320-column shard pads to 384, not to the generic 512."""

    def _create_weights(
        self,
        runner=None,
        monokernel=False,
        aiter_guard=True,
        env=None,
        serialized=True,
        gfx95=True,
        flydsl=True,
        hidden_size=64,
        intermediate_size=320,
        moe_ep_size=1,
        smallm=False,
    ):
        scheme = object.__new__(QuarkW4A4MXFp4MoE)
        scheme.dequantization_config = None
        scheme.quantize_shared_expert_online = False
        scheme.is_checkpoint_mxfp4_serialized = serialized
        layer = torch.nn.Module()
        layer.moe_runner_config = MoeRunnerConfig(**(runner or {}))
        layer.use_presharded_weights = False
        layer.moe_tp_size = 2
        layer.moe_ep_size = moe_ep_size
        kernel = SimpleNamespace(enable_amd_monokernel=monokernel)
        with (
            patch.dict(os.environ, env or {}),
            patch.object(quark_moe, "_use_aiter", True),
            patch.object(quark_moe, "_is_gfx95", gfx95),
            patch.object(quark_moe, "_aiter_k3_opt", False),
            patch.object(quark_moe, "_use_triton_w4a16", False),
            patch.object(
                quark_moe, "get_exec", return_value=SimpleNamespace(kernel=kernel)
            ),
            patch.object(quark_moe, "_aiter_has_flydsl", return_value=flydsl),
            patch.object(
                quark_moe,
                "_aiter_refuses_unaligned_cktile_mxfp4",
                return_value=aiter_guard,
            ),
            patch.object(smallm_moe_gfx950, "smallm_moe_enabled", return_value=smallm),
        ):
            scheme.create_weights(
                layer,
                num_experts=2,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size,
                params_dtype=torch.bfloat16,
            )
        return layer

    def test_flydsl_pads_to_a_multiple_of_128_columns(self):
        layer = self._create_weights()

        self.assertEqual(layer.intermediate_pad, 64)
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 768, 32))
        self.assertEqual(tuple(layer.w2_weight.shape), (2, 64, 192))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 64, 12))

    def test_other_paths_keep_the_generic_alignment(self):
        cases = {
            "amd_monokernel": {"monokernel": True},
            "situ": {"runner": {"activation": "situ"}},
            "swiglu_limit": {"runner": {"swiglu_limit": 10.0}},
            "swiglu_oai_clamp": {
                "runner": {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0}
            },
            "flydsl_not_forced": {"env": {"AITER_FLYDSL_FORCE": "0"}},
            "flydsl_not_importable": {"flydsl": False},
            "aiter_without_the_cktile_guard": {"aiter_guard": False},
            "not_gfx95": {"gfx95": False},
            "online_quantization": {"serialized": False},
        }
        for case, kwargs in cases.items():
            with self.subTest(case=case):
                layer = self._create_weights(**kwargs)
                self.assertEqual(layer.intermediate_pad, 192)
                self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 64, 16))

    # Qwen3.5-397B-A17B at TP8: hidden 4096, 128 columns per rank, top-10 routed
    # experts (top-11 with the shared expert fused). The widths the small-M kernel
    # dispatches are pinned, so the result does not depend on its current table.
    _TP8 = {"hidden_size": 4096, "intermediate_size": 128, "smallm": True}

    def _tp8(self, top_k=10, smallm_widths=(256,), **kwargs):
        runner = {"top_k": top_k, "params_dtype": torch.bfloat16}
        caps = dict.fromkeys(smallm_widths, 40)
        with patch.dict(smallm_moe_gfx950.MAX_TOK_DISPATCH, caps, clear=True):
            return self._create_weights(runner=runner, **{**self._TP8, **kwargs})

    def test_keeps_the_generic_width_the_small_m_kernel_serves(self):
        # gfx950's small-M MoE kernel serves this shard's small batches only at
        # AITER's generic 256-column alignment.
        for top_k in (10, 11):
            with self.subTest(top_k=top_k):
                layer = self._tp8(top_k)
                self.assertEqual(layer.intermediate_pad, 128)
                self.assertEqual(tuple(layer.w2_weight.shape), (2, 4096, 128))

    def test_flydsl_width_where_the_small_m_kernel_does_not_decide(self):
        cases = {
            "small_m_kernel_off": {"smallm": False},
            "expert_parallel": {"moe_ep_size": 2},
            "top_8": {"top_k": 8},
            "small_m_kernel_at_128_columns": {"smallm_widths": (256, 128)},
        }
        for case, kwargs in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self._tp8(**kwargs).intermediate_pad, 0)


class TestAiterCktileMxfp4GuardProbe(CustomTestCase):
    """The probe finds the CK-Tile MXFP4 stage-2 check (ROCm/aiter#5232) in each
    aiter layout: in aiter.fused_moe, and in aiter.moev2 re-exported from it
    (ROCm/aiter#8912)."""

    _STAGE2 = (
        "def cktile_moe_stage2(w2, inter_dim):\n"
        "    if inter_dim % 256 != 0:\n"
        "        raise NotImplementedError(\n"
        '            "CK-Tile MXFP4 stage2 requires inter_dim to be a multiple of 256; "\n'
        '            f"got {inter_dim}"\n'
        "        )\n"
    )
    _UNCHECKED_STAGE2 = "def cktile_moe_stage2(w2, inter_dim):\n    pass\n"
    _LAYOUTS = {
        "in_fused_moe": ({"aiter/fused_moe.py": _STAGE2}, True),
        "in_moev2_reexported": (
            {
                "aiter/fused_moe.py": (
                    "from aiter.moev2.segments.ck_tile import cktile_moe_stage2\n"
                ),
                "aiter/moev2/__init__.py": "",
                "aiter/moev2/segments/__init__.py": "",
                "aiter/moev2/segments/ck_tile.py": _STAGE2,
            },
            True,
        ),
        "before_the_check": ({"aiter/fused_moe.py": _UNCHECKED_STAGE2}, False),
    }

    def _probe(self, files):
        probe = quark_moe._aiter_refuses_unaligned_cktile_mxfp4
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules):
            for name in [m for m in sys.modules if m.split(".")[0] == "aiter"]:
                del sys.modules[name]
            for path, text in {"aiter/__init__.py": "", **files}.items():
                Path(root, path).parent.mkdir(parents=True, exist_ok=True)
                Path(root, path).write_text(text)
            importlib.invalidate_caches()
            probe.cache_clear()
            try:
                with patch.object(sys, "path", [root, *sys.path]):
                    return probe()
            finally:
                probe.cache_clear()

    def test_finds_the_check_in_each_aiter_layout(self):
        for layout, (files, refuses) in self._LAYOUTS.items():
            with self.subTest(layout=layout):
                self.assertIs(self._probe(files), refuses)


_MXFP4_MOE_SPEC = {
    "weight": {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": False,
        "scale_format": "e8m0",
    },
    "input_tensors": {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": True,
        "scale_format": "e8m0",
    },
}

_FP8_MOE_SPEC = {
    "weight": {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": False},
    "input_tensors": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_tensor",
        "is_dynamic": False,
    },
}

# Unlike _FP8_MOE_SPEC, this one satisfies _get_block_fp8_config, so a layer
# carrying it is dispatched to Fp8MoEMethod without ever reaching the MoE
# scheme lookup.
_BLOCK_FP8_MOE_SPEC = {
    "weight": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_block",
        "block_size": [128, 128],
        "is_dynamic": False,
    },
    "input_tensors": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_group",
        "group_size": 128,
        "is_dynamic": True,
    },
    "output_tensors": None,
    "bias": None,
}

_MXFP8_LINEAR_SPEC = {
    "weight": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_block",
        "block_size": [1, 32],
        "is_dynamic": False,
        "scale_type": "float8_e8m0fnu",
    },
    "input_tensors": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": True,
    },
    "output_tensors": None,
    "bias": None,
}


class TestSharedExpertFusionGateDenseLeadingLayers(CustomTestCase):
    """amd/MiniMax-M3.1-Flash-Quark-MXFP4 layout: the leading layers are dense
    MLPs, the routed experts take the MXFP4 global spec, and every MoE layer
    names its shared expert MXFP8 in layer_quant_config.

    Layer 0 has neither routed nor shared experts, so both of its lookups fall
    back to the global spec and agree. Fusing on that answer copies the MXFP8
    shared expert into the packed MXFP4 slot, which fails at load.
    """

    _PREFIX = "language_model.model.layers"

    def _config(
        self,
        shared_spec_by_layer,
        prefix=_PREFIX,
        num_hidden_layers=None,
        num_nextn_predict_layers=0,
    ) -> QuarkConfig:
        config = _bare_config()
        config.quant_config = {
            "global_quant_config": deepcopy(_MXFP4_MOE_SPEC),
            "layer_quant_config": {
                f"{prefix}.0.self_attn.q_proj": deepcopy(_MXFP8_LINEAR_SPEC),
                **{
                    f"{prefix}.{layer}.mlp.shared_experts.{proj}": deepcopy(spec)
                    for layer, spec in shared_spec_by_layer.items()
                    for proj in ("gate_proj", "up_proj", "down_proj")
                },
            },
            "layer_type_quant_config": {},
        }
        config.exclude_layers = []
        config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        config.num_hidden_layers = num_hidden_layers
        config.num_nextn_predict_layers = num_nextn_predict_layers
        return config

    def test_shared_expert_in_another_format_blocks_fusion(self):
        shared = {3: _MXFP8_LINEAR_SPEC, 4: _MXFP8_LINEAR_SPEC}
        for prefix in (self._PREFIX, "model.layers"):
            with self.subTest(prefix=prefix):
                config = self._config(shared, prefix=prefix)
                self.assertFalse(config.can_fuse_shared_expert())

    def test_shared_expert_in_the_routed_format_still_fuses(self):
        config = self._config({3: _MXFP4_MOE_SPEC, 4: _MXFP4_MOE_SPEC})
        self.assertTrue(config.can_fuse_shared_expert())

    def test_one_mismatched_moe_layer_blocks_fusion_in_any_entry_order(self):
        for shared in (
            {3: _MXFP4_MOE_SPEC, 4: _MXFP8_LINEAR_SPEC},
            {4: _MXFP8_LINEAR_SPEC, 3: _MXFP4_MOE_SPEC},
        ):
            with self.subTest(order=list(shared)):
                self.assertFalse(self._config(shared).can_fuse_shared_expert())

    def test_named_routed_experts_in_another_format_block_fusion(self):
        config = self._config({})
        config.quant_config["layer_quant_config"][f"{self._PREFIX}.3.mlp.experts"] = (
            deepcopy(_FP8_MOE_SPEC)
        )
        self.assertFalse(config.can_fuse_shared_expert())

    def test_a_draft_layer_does_not_answer_for_the_target(self):
        # The NextN layer appended after the decoder keeps its shared expert
        # MXFP8; the target's own MoE layer matches its routed experts.
        config = self._config(
            {4: _MXFP8_LINEAR_SPEC, 3: _MXFP4_MOE_SPEC},
            prefix="model.layers",
            num_hidden_layers=4,
            num_nextn_predict_layers=1,
        )
        self.assertTrue(config.can_fuse_shared_expert())


class TestSharedExpertOnlineMxfp4Gate(CustomTestCase):
    """Load-time MXFP4 quantization of a BF16 shared expert into the fused slot.

    Quark MXFP4 checkpoints (Qwen3.5, Qwen3.8) quantize the routed experts but
    list the shared-expert body in `exclude`, so it ships in BF16. Fusion appends
    the shared expert as one more routed expert, which only works when every
    slot of the packed FP4 buffer holds the same format. The gate therefore has
    to answer three questions without conflating them: is the target model's
    shared-expert body really excluded, can this build quantize it while
    loading, and does every MoE layer resolve to the one scheme that knows how.

    Getting any of these wrong is silent: the BF16 body gets copied into packed
    FP4 buffers unconverted and the model serves garbage rather than failing.
    """

    _NUM_HIDDEN_LAYERS = 4
    _NUM_NEXTN = 1

    def _config(
        self,
        exclude_layers=(),
        global_spec=None,
        layer_quant_config=None,
        is_prequantized=True,
        model_type="qwen3_5_moe_text",
    ) -> QuarkConfig:
        config = _bare_config()
        config.quant_config = {
            "global_quant_config": deepcopy(global_spec or _MXFP4_MOE_SPEC),
            "layer_quant_config": deepcopy(layer_quant_config or {}),
            "layer_type_quant_config": {},
        }
        config.exclude_layers = list(exclude_layers)
        config.packed_modules_mapping = {}
        config.is_prequantized = is_prequantized
        config.dequantization_config = None
        config.num_hidden_layers = self._NUM_HIDDEN_LAYERS
        config.num_nextn_predict_layers = self._NUM_NEXTN
        # What amd/Qwen3.8-2.4T-A95B-Quark-MXFP4 reports; the conversion is
        # offered on the Qwen3.5 MoE architectures only.
        config.model_type = model_type
        # Normally built in __init__, which _bare_config skips; get_quant_method
        # records every layer it quantizes in it.
        config._online_quantized_layers = set()
        return config

    @staticmethod
    def _moe_layer(has_fused_shared=True):
        """A FusedMoE stand-in that answers the two things the gate reads.

        `_has_fused_shared` is an instance attribute, so a class spec does not
        carry it and it has to be set explicitly.
        """
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        layer = MagicMock(spec=FusedMoE)
        layer._has_fused_shared = has_fused_shared
        return layer

    @staticmethod
    @contextmanager
    def _online_quant_available(use_aiter=True, gfx95=True, flag=True, rocm=True):
        """Pretend this is an aiter + gfx95 build run with
        --enforce-shared-experts-fusion.

        get_exec() is stubbed rather than published: these tests are CPU-only
        and never build a server config, and the gate reads exactly one leaf.
        """
        with (
            envs.SGLANG_USE_AITER.override(use_aiter),
            patch.object(quark_config_mod, "is_hip", return_value=rocm),
            patch.object(quark_config_mod, "is_gfx95_supported", return_value=gfx95),
            patch.object(
                quark_config_mod,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(enforce_shared_experts_fusion=flag)
                ),
            ),
        ):
            yield

    # ---- which excludes mean "the shared expert body is BF16" -------------

    def test_excluded_shared_expert_body_is_detected(self):
        for exclude in (
            "model.layers.0.mlp.shared_expert.gate_proj",
            "re:.*shared_expert.*",
            "model.language_model.layers.2.mlp.shared_expert.down_proj",
        ):
            with self.subTest(exclude=exclude):
                config = self._config(exclude_layers=[exclude])
                self.assertTrue(config.shared_expert_excluded_from_quant())

    def test_shared_expert_gate_alone_does_not_count(self):
        # `"shared_expert" in layer` also matches `shared_expert_gate`, a tiny
        # router that is BF16 in every checkpoint and is not part of the fused
        # GEMM. Counting it would enable online quantization for checkpoints
        # whose shared-expert body is already MXFP4.
        config = self._config(exclude_layers=["model.layers.0.mlp.shared_expert_gate"])
        self.assertFalse(config.shared_expert_excluded_from_quant())

    def test_draft_stack_excludes_do_not_count(self):
        # An MTP/NextN draft layer is excluded in most checkpoints and says
        # nothing about how the target model stores its shared experts.
        appended = self._NUM_HIDDEN_LAYERS  # first draft layer index
        for exclude in (
            "mtp.0.mlp.shared_expert.gate_proj",
            f"model.layers.{appended}.mlp.shared_expert.down_proj",
        ):
            with self.subTest(exclude=exclude):
                config = self._config(exclude_layers=[exclude])
                self.assertFalse(config.shared_expert_excluded_from_quant())

    def test_target_body_still_counts_when_draft_is_also_excluded(self):
        config = self._config(
            exclude_layers=[
                "mtp.0.mlp.shared_expert.gate_proj",
                f"model.layers.{self._NUM_HIDDEN_LAYERS}.mlp.shared_expert.down_proj",
                "model.layers.0.mlp.shared_expert.gate_proj",
            ]
        )
        self.assertTrue(config.shared_expert_excluded_from_quant())

    def test_draft_layer_detection_without_hf_layer_count(self):
        # num_hidden_layers is unknown for some configs; the appended-layer
        # spelling cannot be recognised then, but "mtp." still must be.
        config = self._config(exclude_layers=["mtp.0.mlp.shared_expert.gate_proj"])
        config.num_hidden_layers = None
        self.assertFalse(config.shared_expert_excluded_from_quant())

    # ---- when the conversion is actually available -------------------------

    def test_every_precondition_is_required(self):
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        with self._online_quant_available():
            self.assertTrue(config.shared_expert_online_mxfp4_supported())

        cases = {
            "no_aiter": {"use_aiter": False},
            "not_gfx95": {"gfx95": False},
            "flag_unset": {"flag": False},
            "not_rocm": {"rocm": False},
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name), self._online_quant_available(**kwargs):
                self.assertFalse(config.shared_expert_online_mxfp4_supported())

        with self.subTest(case="not_prequantized"), self._online_quant_available():
            not_prequantized = self._config(
                exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
                is_prequantized=False,
            )
            self.assertFalse(not_prequantized.shared_expert_online_mxfp4_supported())

    def test_a_cuda_build_is_not_blamed_on_aiter(self):
        # is_hip() is checked before SGLANG_USE_AITER: on a CUDA build the aiter
        # flag is meaningless, so naming it would send the user after the wrong
        # fix. Both are unset here, and the ROCm reason has to win.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        with (
            self._online_quant_available(rocm=False, use_aiter=False),
            patch.object(quark_config_mod.logger, "warning_once") as warn,
        ):
            self.assertFalse(config.shared_expert_online_mxfp4_supported())
        self.assertIn("not a ROCm build", warn.call_args[0][0])

    def test_only_the_qwen_moe_architectures_are_supported(self):
        # can_fuse_shared_expert() is also reached from DeepSeek's
        # quant_blocks_shared_experts_fusion(), and "shared_expert" in layer
        # matches DeepSeek's mlp.shared_experts.* too. Without the model_type
        # gate this flag would silently enable fusion for a model family it was
        # never measured on.
        excluded = ["model.layers.0.mlp.shared_expert.gate_proj"]
        for model_type in ("qwen3_5_moe", "qwen3_5_moe_text"):
            with self.subTest(model_type=model_type), self._online_quant_available():
                config = self._config(exclude_layers=excluded, model_type=model_type)
                self.assertTrue(config.shared_expert_online_mxfp4_supported())

        for model_type in ("deepseek_v3", "deepseek_v32", "qwen3_moe", None):
            with self.subTest(model_type=model_type), self._online_quant_available():
                config = self._config(exclude_layers=excluded, model_type=model_type)
                self.assertFalse(config.shared_expert_online_mxfp4_supported())
                # And the pre-existing refusal is what such a checkpoint gets.
                self.assertFalse(config.can_fuse_shared_expert())

    def test_non_mxfp4_moe_layer_override_falls_back_instead_of_raising(self):
        # A per-layer entry sending some later MoE layer elsewhere is visible up
        # front, so it is reported here as a warning and fallback rather than as
        # a NotImplementedError part way through loading.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={"model.layers.3.mlp.experts": _FP8_MOE_SPEC},
        )
        with self._online_quant_available():
            self.assertFalse(config.shared_expert_online_mxfp4_supported())
            self.assertFalse(config.shared_expert_needs_online_mxfp4())
            # The layer that is routed elsewhere no longer brings startup down.
            self.assertIsNotNone(
                config.get_quant_method(self._moe_layer(), "model.layers.3.mlp.experts")
            )

    def test_an_mxfp4_moe_layer_override_is_not_mistaken_for_a_refusal(self):
        # The scan must only reject entries that are not MXFP4, and must ignore
        # the shared expert's own entry, which is the tensor being converted.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={
                "model.layers.3.mlp.experts": _MXFP4_MOE_SPEC,
                "model.layers.3.mlp.shared_experts.gate_proj": _FP8_MOE_SPEC,
            },
        )
        with self._online_quant_available():
            self.assertTrue(config.shared_expert_online_mxfp4_supported())

    def test_non_mxfp4_global_spec_is_not_supported(self):
        # Only QuarkW4A4MXFp4MoE can do the conversion, and unmatched names
        # fall back to the global spec, so a non-MXFP4 global spec must not
        # claim support.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            global_spec=_FP8_MOE_SPEC,
        )
        with self._online_quant_available():
            self.assertFalse(config.shared_expert_online_mxfp4_supported())

    def test_per_layer_config_sending_moe_elsewhere_is_not_supported(self):
        # layer_quant_config can route an individual MoE layer to the W4A8 or
        # FP8 scheme even when the global spec is MXFP4; those would copy the
        # BF16 shared expert into their own buffers unconverted.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={"model.layers.0.mlp.experts": _FP8_MOE_SPEC},
        )
        with self._online_quant_available():
            self.assertFalse(config.shared_expert_online_mxfp4_supported())

    # ---- how the two combine into the fusion decision ----------------------

    def test_needs_online_requires_both_halves(self):
        excluded = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        already_quantized = self._config(exclude_layers=[])
        with self._online_quant_available():
            self.assertTrue(excluded.shared_expert_needs_online_mxfp4())
            self.assertFalse(already_quantized.shared_expert_needs_online_mxfp4())
        with self._online_quant_available(flag=False):
            self.assertFalse(excluded.shared_expert_needs_online_mxfp4())

    def test_fusion_follows_online_support_when_body_is_excluded(self):
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        with self._online_quant_available():
            self.assertTrue(config.can_fuse_shared_expert())
        # Without the opt-in the checkpoint must fall back to a standalone
        # shared expert rather than fuse a BF16 body into FP4 buffers.
        with self._online_quant_available(flag=False):
            self.assertFalse(config.can_fuse_shared_expert())

    def test_fusion_unchanged_for_uniformly_quantized_checkpoint(self):
        # No shared-expert exclude and no per-layer config -> uniform spec, and
        # the pre-existing "nothing to compare" answer must still be reached
        # even with the flag on.
        config = self._config(exclude_layers=[])
        with self._online_quant_available():
            self.assertTrue(config.can_fuse_shared_expert())

    # ---- the scheme must be told, and must refuse when it cannot -----------

    def test_moe_scheme_is_told_to_quantize_the_shared_slot(self):
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        with self._online_quant_available():
            scheme = config.get_moe_scheme(
                self._moe_layer(), "model.layers.0.mlp.experts"
            )
        self.assertIsInstance(scheme, QuarkW4A4MXFp4MoE)
        self.assertTrue(scheme.quantize_shared_expert_online)

    def test_moe_scheme_not_told_when_shared_expert_is_quantized(self):
        config = self._config(exclude_layers=[])
        with self._online_quant_available():
            scheme = config.get_moe_scheme(
                self._moe_layer(), "model.layers.0.mlp.experts"
            )
        self.assertFalse(scheme.quantize_shared_expert_online)

    def test_moe_scheme_not_told_when_this_layer_has_no_fused_slot(self):
        # The model-wide answer says "convert", but fusion can still be off for
        # an individual layer: --disable-shared-experts-fusion, a DeepEP / MoRI
        # a2a backend, a mismatched shared-expert intermediate size, or per-rank
        # shared slots at moe_ep_size > 1. Nothing is copied into a fused slot
        # then, so the scheme must not claim to be converting one -- that log
        # line is what someone greps when chasing an accuracy difference.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"]
        )
        with self._online_quant_available():
            self.assertTrue(config.shared_expert_needs_online_mxfp4())
            scheme = config.get_moe_scheme(
                self._moe_layer(has_fused_shared=False),
                "model.layers.0.mlp.experts",
            )
        self.assertFalse(scheme.quantize_shared_expert_online)

    def test_moe_layer_outside_the_mxfp4_scheme_raises(self):
        # can_fuse_shared_expert() answers once for the whole model off layer 0,
        # but the fused slot lives in every MoE layer. A later layer routed to a
        # different scheme must fail loudly, not serve corrupted weights.
        # Checked in get_quant_method rather than get_moe_scheme: block-FP8 MoE
        # layers are dispatched to Fp8MoEMethod and never reach the latter.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={"model.layers.3.mlp.experts": _FP8_MOE_SPEC},
        )
        # The up-front scan in shared_expert_online_mxfp4_supported() already
        # rejects this config, so reach past it to pin the backstop itself.
        with (
            self._online_quant_available(),
            patch.object(config, "shared_expert_needs_online_mxfp4", return_value=True),
        ):
            with self.assertRaisesRegex(NotImplementedError, "W4A4 MXFP4 MoE scheme"):
                config.get_quant_method(self._moe_layer(), "model.layers.3.mlp.experts")

    def test_a_layer_without_a_fused_slot_does_not_raise(self):
        # Same mixed config, but this layer never gets a shared slot, so no
        # BF16 tensor can reach its buffers and a hard startup failure would be
        # wrong. It loads through its own scheme instead.
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={"model.layers.3.mlp.experts": _FP8_MOE_SPEC},
        )
        with (
            self._online_quant_available(),
            patch.object(config, "shared_expert_needs_online_mxfp4", return_value=True),
        ):
            self.assertIsNotNone(
                config.get_quant_method(
                    self._moe_layer(has_fused_shared=False),
                    "model.layers.3.mlp.experts",
                )
            )

    def test_block_fp8_moe_layer_raises_before_the_fp8_dispatch(self):
        # The per-tensor case above would also be caught by a check inside
        # get_moe_scheme. A block-FP8 layer would not: get_quant_method returns
        # Fp8MoEMethod for it first, so the scheme lookup never happens and the
        # BF16 shared expert would land in an FP8 buffer unconverted. The first
        # assertion pins that this spec really does take that branch, so the
        # test fails if the guard ever moves back into get_moe_scheme.
        self.assertIsNotNone(QuarkConfig._get_block_fp8_config(_BLOCK_FP8_MOE_SPEC, {}))
        config = self._config(
            exclude_layers=["model.layers.0.mlp.shared_expert.gate_proj"],
            layer_quant_config={"model.layers.3.mlp.experts": _BLOCK_FP8_MOE_SPEC},
        )
        with (
            self._online_quant_available(),
            patch.object(config, "shared_expert_needs_online_mxfp4", return_value=True),
        ):
            with self.assertRaisesRegex(NotImplementedError, "W4A4 MXFP4 MoE scheme"):
                config.get_quant_method(self._moe_layer(), "model.layers.3.mlp.experts")


class TestSharedExpertOnlineMxfp4Quantize(CustomTestCase):
    """The scheme side of the conversion the loader hook calls into.

    TestSharedExpertOnlineMxfp4Loader stubs this method out to pin where the
    packed result lands, so what it hands back is only checked here.
    """

    @staticmethod
    def _scheme() -> QuarkW4A4MXFp4MoE:
        # __init__ reads the quant specs and logs; none of that is involved.
        return object.__new__(QuarkW4A4MXFp4MoE)

    def test_a_build_without_aiter_refuses_instead_of_returning_none(self):
        # dynamic_mxfp4_quant is None on a CUDA build. Calling it would raise
        # TypeError part way through weight loading; the fused slot cannot be
        # filled at all, so say so.
        with patch.object(quark_moe, "dynamic_mxfp4_quant", None):
            with self.assertRaisesRegex(NotImplementedError, "dynamic_mxfp4_quant"):
                self._scheme().quantize_shared_expert(
                    torch.zeros(4, 64, dtype=torch.bfloat16), torch.device("cpu")
                )


class TestSharedExpertOnlineMxfp4CreateWeightsGuards(CustomTestCase):
    """The startup geometry checks create_weights applies to the fused slot."""

    BLOCK = quark_moe.OCP_MX_BLOCK_SIZE

    @staticmethod
    def _scheme() -> QuarkW4A4MXFp4MoE:
        scheme = object.__new__(QuarkW4A4MXFp4MoE)
        scheme.dequantization_config = None
        scheme.quantize_shared_expert_online = True
        return scheme

    @staticmethod
    def _layer(has_fused_shared: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            _has_fused_shared=has_fused_shared,
            use_presharded_weights=True,
            moe_tp_size=1,
        )

    def _create_weights(self, scheme, layer, hidden_size, intermediate_size):
        scheme.create_weights(
            layer=layer,
            num_experts=4,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=torch.bfloat16,
        )

    def test_a_hidden_size_off_the_block_boundary_is_refused(self):
        with self.assertRaisesRegex(ValueError, "hidden"):
            self._create_weights(
                self._scheme(),
                self._layer(),
                hidden_size=self.BLOCK + 1,
                intermediate_size=self.BLOCK,
            )

    def test_an_intermediate_size_off_the_block_boundary_is_refused(self):
        with self.assertRaisesRegex(ValueError, "intermediate size per partition"):
            self._create_weights(
                self._scheme(),
                self._layer(),
                hidden_size=self.BLOCK,
                intermediate_size=self.BLOCK + 1,
            )

    def test_an_aligned_geometry_clears_both_guards(self):
        with self.assertRaises(Exception) as past_the_guards:
            self._create_weights(
                self._scheme(),
                self._layer(),
                hidden_size=self.BLOCK * 2,
                intermediate_size=self.BLOCK * 2,
            )
        self.assertNotIn("MX block size", str(past_the_guards.exception))

    def test_the_guards_are_scoped_to_an_online_fused_layer(self):
        cases = {
            "no_fused_slot": (self._scheme(), self._layer(has_fused_shared=False)),
            "conversion_off": (self._scheme(), self._layer()),
        }
        cases["conversion_off"][0].quantize_shared_expert_online = False

        for case, (scheme, layer) in cases.items():
            with self.subTest(case=case):
                with self.assertRaises(Exception) as past_the_guards:
                    self._create_weights(
                        scheme,
                        layer,
                        hidden_size=self.BLOCK + 1,
                        intermediate_size=self.BLOCK + 1,
                    )
                self.assertNotIn("MX block size", str(past_the_guards.exception))


if __name__ == "__main__":
    unittest.main()
