"""Unit tests for QuarkConfig and its MoE scheme — CPU-only, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import importlib
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.moe import smallm_moe_gfx950
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.quark import quark as quark_config_mod
from sglang.srt.layers.quantization.quark.quark import (
    QuarkConfig,
    _build_mixed_precision_layer_quant_config,
    _mixed_precision_layer_map,
)
from sglang.srt.layers.quantization.quark.schemes import (
    quark_w4a4_mxfp4_moe as quark_moe,
)
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase


def _bare_config() -> QuarkConfig:
    """Skip __init__ — _check_scheme_supported reads no instance attributes."""
    return QuarkConfig.__new__(QuarkConfig)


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
            patch.object(quark_moe, "_use_aiter_moe_layout", True),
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
            override_platform(is_hip=rocm),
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

    # ---- when the conversion is actually available -------------------------

    # ---- how the two combine into the fusion decision ----------------------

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


if __name__ == "__main__":
    unittest.main()
