"""CPU regression tests for multi-group ("mixed-precision") compressed-tensors configs.

Such a checkpoint used to load completely unquantized. ``ignore`` was matched by
substring, so a parent module entry swallowed its quantized children, and the
activation-quantization gate read the top-level format -- which compressed-tensors
sets to ``mixed-precision`` when groups disagree -- dropping ``input_activations``
for every group. Both are config-parsing paths, so these tests run on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import ast
import re
import sys
import unittest

import pytest
from pathlib import Path

import torch

from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import (
    check_equal_or_regex_match,
    should_ignore_layer,
)
from sglang.test.test_utils import CustomTestCase

EXPERTS_LAYER = "model.language_model.layers.0.mlp.experts"
GATE_PROJ = f"{EXPERTS_LAYER}.0.gate_proj"
MLP_LAYER = "model.language_model.layers.0.mlp.gate_proj"

# A vision tower whose ignore list is spelled against the CompressedLinear
# wrapper. The names below are the prefixes the matcher actually receives:
# ClippableQKVParallelLinear and ClippableGateUpParallelLinear hand their own
# prefix to the inner fused linear, while ClippableRowParallelLinear nests its
# inner linear at ".linear".
VISION_PREFIX = "model.vision_tower.encoder.layers"
VISION_QKV_LAYER = f"{VISION_PREFIX}.0.self_attn.qkv_proj"
VISION_GATE_UP_LAYER = f"{VISION_PREFIX}.0.mlp.gate_up_proj"
VISION_O_PROJ_LAYER = f"{VISION_PREFIX}.0.self_attn.o_proj.linear"
VISION_DOWN_PROJ_LAYER = f"{VISION_PREFIX}.0.mlp.down_proj.linear"
VISION_FUSED_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}
VISION_NUM_LAYERS = 27
TEXT_PREFIX = "model.language_model.layers.0"


def _wrapped_tower_ignore_list():
    """27 layers x 7 projections, every entry spelled ``<module>.linear``.

    135 name fused shards (q/k/v, gate/up) and 54 name unfused layers
    (o_proj, down_proj).
    """
    entries = []
    for idx in range(VISION_NUM_LAYERS):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            entries.append(f"{VISION_PREFIX}.{idx}.self_attn.{proj}.linear")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            entries.append(f"{VISION_PREFIX}.{idx}.mlp.{proj}.linear")
    return entries


FP8_TARGET = "re:.*self_attn\\.(q|k|v|o)_proj$"
NVFP4_TARGET = "re:.*mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$"
WNA16_TARGET = "re:.*mlp\\.(gate|up|down)_proj$"

# FP8 W8A8 attention projections.
FP8_GROUP = {
    "format": "float-quantized",
    "targets": [FP8_TARGET],
    "weights": {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "channel",
        "dynamic": False,
    },
    "input_activations": {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "token",
        "dynamic": True,
    },
}

# NVFP4 W4A4 expert projections.
NVFP4_GROUP = {
    "format": "nvfp4-pack-quantized",
    "targets": [NVFP4_TARGET],
    "weights": {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor_group",
        "group_size": 16,
        "dynamic": False,
    },
    "input_activations": {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor_group",
        "group_size": 16,
        "dynamic": "local",
    },
}

# Weight-only INT4: a group whose format is not an activation format.
WNA16_GROUP = {
    "format": "pack-quantized",
    "targets": [WNA16_TARGET],
    "weights": {
        "num_bits": 4,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": 128,
        "dynamic": False,
    },
    "input_activations": None,
}


def _mixed_precision_config(*groups, ignore=()):
    """Groups disagree, so compressed-tensors writes format="mixed-precision"."""
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {f"group_{i}": g for i, g in enumerate(groups)},
        "ignore": list(ignore),
    }


class TestIgnoreListPrefixMatching(CustomTestCase):
    """A parent module in `ignore` must not de-quantize its children."""

    def test_parent_module_does_not_swallow_children(self):
        ignore = [f"{EXPERTS_LAYER}.0", "model.language_model.layers.0.linear_attn"]

        # The parent itself is still ignored: semantics are unchanged.
        self.assertTrue(should_ignore_layer(f"{EXPERTS_LAYER}.0", ignore=ignore))
        self.assertTrue(
            should_ignore_layer(
                "model.language_model.layers.0.linear_attn", ignore=ignore
            )
        )

        # Its quantized children are not.
        self.assertFalse(should_ignore_layer(GATE_PROJ, ignore=ignore))
        self.assertFalse(
            should_ignore_layer(
                "model.language_model.layers.0.linear_attn.out_proj", ignore=ignore
            )
        )

    def test_module_suffix_target_still_matches(self):
        # Targets written as a module suffix keep working (dotted-path boundary).
        self.assertTrue(
            check_equal_or_regex_match(
                "model.layers.0.self_attn.kv_b_proj", ["self_attn.kv_b_proj"]
            )
        )
        self.assertTrue(check_equal_or_regex_match("model.lm_head", ["lm_head"]))
        # ... but only on a boundary, never mid-token.
        self.assertFalse(
            check_equal_or_regex_match("model.layers.0.gate_proj", ["ate"])
        )
        self.assertFalse(
            check_equal_or_regex_match(
                "model.layers.0.mlp.shared_expert_gate", ["gate"]
            )
        )


class TestFusedIgnoreLinearWrapper(CustomTestCase):
    """Fused shard names must honor ignores written for the CT wrapper."""

    def test_all_wrapped_shards_are_ignored(self):
        ignore = [
            f"{VISION_PREFIX}.0.self_attn.{proj}.linear"
            for proj in ("q_proj", "k_proj", "v_proj")
        ]

        self.assertTrue(
            should_ignore_layer(
                VISION_QKV_LAYER,
                ignore=ignore,
                fused_mapping=VISION_FUSED_MAPPING,
            )
        )

    def test_partial_wrapped_shards_extend_inconsistent_scheme_error(self):
        """Wrapped shards join the consistency check, so a partial list now raises.

        Before this change the wrapped entry matched nothing, every shard agreed
        on "not ignored", and the layer loaded quantized. The error boundary is
        extended to the wrapper spelling, not preserved unchanged.
        """
        ignore = [f"{VISION_PREFIX}.0.mlp.gate_proj.linear"]

        with self.assertRaisesRegex(ValueError, "different quantization schemes"):
            should_ignore_layer(
                VISION_GATE_UP_LAYER,
                ignore=ignore,
                fused_mapping=VISION_FUSED_MAPPING,
            )

    def test_mixed_spelling_shards_resolve_to_ignored(self):
        """A list mixing plain and wrapped shard spellings is now consistent.

        Before this change the plain entry matched and the wrapped ones did not,
        which raised the inconsistent-scheme error. Both spellings now match, so
        the layer is ignored instead of aborting the load.
        """
        ignore = [f"{VISION_PREFIX}.0.self_attn.q_proj"] + [
            f"{VISION_PREFIX}.0.self_attn.{proj}.linear"
            for proj in ("k_proj", "v_proj")
        ]

        self.assertTrue(
            should_ignore_layer(
                VISION_QKV_LAYER,
                ignore=ignore,
                fused_mapping=VISION_FUSED_MAPPING,
            )
        )

    def test_wrapped_tower_list_leaves_the_text_model_quantized(self):
        """A tower-only ignore list must not reach the language model."""
        ignore = _wrapped_tower_ignore_list()

        for layer_name in (
            f"{TEXT_PREFIX}.self_attn.qkv_proj",
            f"{TEXT_PREFIX}.mlp.gate_up_proj",
            f"{TEXT_PREFIX}.self_attn.o_proj.linear",
            f"{TEXT_PREFIX}.mlp.down_proj.linear",
            "lm_head",
        ):
            self.assertFalse(
                should_ignore_layer(
                    layer_name,
                    ignore=ignore,
                    fused_mapping=VISION_FUSED_MAPPING,
                ),
                layer_name,
            )

    def test_intentionally_quantized_tower_keeps_its_scheme(self):
        config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {"group_0": WNA16_GROUP},
                "ignore": [],
            }
        )
        config.update_packed_modules_mapping(VISION_FUSED_MAPPING)

        scheme = config.get_scheme_dict(torch.nn.Linear(1, 1), VISION_GATE_UP_LAYER)

        self.assertIsNotNone(
            scheme, "an empty ignore list must not force the tower to bf16"
        )

    def test_parent_ignore_does_not_swallow_fused_children(self):
        """The no-prefix invariant, in both spellings of the parent entry."""
        for entry in (f"{VISION_PREFIX}.0.mlp", f"{VISION_PREFIX}.0.mlp.linear"):
            self.assertFalse(
                should_ignore_layer(
                    VISION_GATE_UP_LAYER,
                    ignore=[entry],
                    fused_mapping=VISION_FUSED_MAPPING,
                ),
                entry,
            )

    def test_retry_stays_keyed_on_the_ignore_list(self):
        """Only the wrapper suffix, only one level, only listed modules."""
        for entry in (
            "some.other.module.linear",
            f"{VISION_PREFIX}.0.self_attn.q_proj.linear.linear",
            f"{VISION_PREFIX}.0.self_attn.q_proj.weight",
        ):
            self.assertFalse(
                should_ignore_layer(
                    VISION_QKV_LAYER,
                    ignore=[entry],
                    fused_mapping=VISION_FUSED_MAPPING,
                ),
                entry,
            )


class TestMixedPrecisionFormat(CustomTestCase):
    """The per-group `format` must win over a top-level "mixed-precision"."""

    def test_input_activations_survive_mixed_precision(self):
        config = _mixed_precision_config(FP8_GROUP, NVFP4_GROUP)
        quant_config = CompressedTensorsConfig.from_config(config)

        for target, scheme in quant_config.target_scheme_map.items():
            self.assertIsNotNone(
                scheme["input_activations"],
                f"input_activations dropped for target {target}",
            )

        expert_scheme = quant_config.target_scheme_map[NVFP4_TARGET]
        self.assertEqual(expert_scheme["format"], "nvfp4-pack-quantized")
        self.assertEqual(expert_scheme["weights"].num_bits, 4)
        self.assertEqual(expert_scheme["input_activations"].num_bits, 4)


class TestMixedBlockLayout(CustomTestCase):
    def test_global_block_size_requires_all_weighted_groups_blocked(self):
        block = dict(
            FP8_GROUP,
            targets=["q_proj"],
            weights=dict(
                FP8_GROUP["weights"], strategy="block", block_structure=[128, 128]
            ),
            input_activations=dict(
                FP8_GROUP["input_activations"], strategy="group", group_size=128
            ),
        )
        for other, expected in [
            (FP8_GROUP, None),
            (dict(block, targets=["kv_b_proj"]), [128, 128]),
        ]:
            config = CompressedTensorsConfig.from_config(
                _mixed_precision_config(block, other)
            )
            self.assertEqual(config.weight_block_size, expected)


# Layer-0 excerpt of cyankiwi/GLM-4.5-Air-AWQ-4bit's ignore list. Glm4Moe declares
# no packed_modules_mapping; AFMoE and DeepSeek-V3 AWQ repos use the same names.
GLM_IGNORE = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.self_attn.k_proj",
    "model.layers.0.self_attn.v_proj",
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
]

# Layer-0/2 excerpt of cyankiwi/LFM2-8B-A1B-AWQ-4bit's ignore list.
LFM2_IGNORE = [
    "model.layers.0.conv.in_proj",
    "model.layers.0.feed_forward.w1",
    "model.layers.0.feed_forward.w3",
    "model.layers.0.feed_forward.w2",
    "model.layers.2.self_attn.q_proj",
    "model.layers.2.self_attn.k_proj",
    "model.layers.2.self_attn.v_proj",
    "model.layers.2.self_attn.out_proj",
]


class TestFusedIgnoreWithoutModelMapping(CustomTestCase):
    """Ignore lists name unfused shards even when the model declares no mapping."""

    def test_fused_layers_follow_their_ignored_shards(self):
        """qkv_proj / gate_up_proj are ignored exactly when all their shards are."""
        for name in ("self_attn.qkv_proj", "mlp.gate_up_proj"):
            with self.subTest(name=name):
                self.assertTrue(
                    should_ignore_layer(f"model.layers.0.{name}", ignore=GLM_IGNORE)
                )
                self.assertFalse(
                    should_ignore_layer(f"model.layers.1.{name}", ignore=GLM_IGNORE)
                )

    def test_direct_match_on_a_real_fused_tensor_wins(self):
        """A checkpoint that stores a real qkv_proj tensor can ignore it by name."""
        for ignore in (
            ["model.layers.0.self_attn.qkv_proj"],
            ["re:.*self_attn\\.qkv_proj$"],
        ):
            with self.subTest(ignore=ignore):
                self.assertTrue(
                    should_ignore_layer(
                        "model.layers.0.self_attn.qkv_proj", ignore=ignore
                    )
                )

    def test_partially_ignored_fused_layer_raises(self):
        """Ignoring only some shards of a fused layer is rejected, not half-loaded."""
        with self.assertRaisesRegex(ValueError, "same scheme"):
            should_ignore_layer(
                "model.layers.0.self_attn.qkv_proj", ignore=GLM_IGNORE[:2]
            )

    def test_fused_regex_matching_some_shards_raises(self):
        """`re:.*v_proj$` also matches qkv_proj, but q/k stay quantized, so it raises."""
        with self.assertRaisesRegex(ValueError, "same scheme"):
            should_ignore_layer(
                "model.layers.0.self_attn.qkv_proj",
                ignore=["re:.*v_proj$"],
                fused_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
            )

    def test_literal_fused_name_wins_over_a_partial_regex(self):
        """A real fused tensor named literally stays ignored even if a regex hits one shard."""
        self.assertTrue(
            should_ignore_layer(
                "visual.blocks.0.attn.qkv_proj",
                ignore=["visual.blocks.0.attn.qkv_proj", "re:.*v_proj$"],
            )
        )

    @staticmethod
    def _lfm2_scheme(ignore):
        """Scheme lookup with LFM2-MoE's class mapping and mapper, as the loader applies them."""
        from sglang.srt.models.lfm2_moe import Lfm2MoeForCausalLM

        quant_config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {"group_0": {**WNA16_GROUP, "targets": ["Linear"]}},
                "ignore": list(ignore),
            }
        )
        quant_config.update_packed_modules_mapping(
            Lfm2MoeForCausalLM.packed_modules_mapping
        )
        quant_config.apply_weight_name_mapper(Lfm2MoeForCausalLM.hf_to_sglang_mapper)
        return lambda name: quant_config.get_scheme_dict(torch.nn.Linear(1, 1), name)

    @staticmethod
    def _lfm2_qkv_scheme(*groups, quant_format="mixed-precision"):
        """Scheme of layer 2's qkv_proj with per-shard exact targets."""
        from sglang.srt.models.lfm2_moe import Lfm2MoeForCausalLM

        quant_config = CompressedTensorsConfig.from_config(
            {**_mixed_precision_config(*groups), "format": quant_format}
        )
        quant_config.update_packed_modules_mapping(
            Lfm2MoeForCausalLM.packed_modules_mapping
        )
        return quant_config.get_scheme_dict(
            torch.nn.Linear(1, 1), "model.layers.2.self_attn.qkv_proj"
        )


def _declared_fused_mappings():
    """(model, fused, shards) for every literal packed_modules_mapping entry.

    Read with ast so the sweep needs no model imports. Mappings built at
    runtime (Qwen3.5, Glm5Next, ...) are left out, and so are entries whose
    shards are not plain leaf names: Solar's (name, shard_id) tuples are read
    only by its own load_weights, and dotted keys (Gemma3n's ".qkv_proj") are
    never found by the leaf-name lookup, so the fallback table covers them.
    """
    import sglang

    models_dir = Path(sglang.__file__).parent / "srt" / "models"
    entries = []
    for path in sorted(models_dir.rglob("*.py")):
        for cls in ast.walk(ast.parse(path.read_text())):
            if not isinstance(cls, ast.ClassDef):
                continue
            for stmt in cls.body:
                if not (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "packed_modules_mapping"
                ):
                    continue
                try:
                    mapping = ast.literal_eval(stmt.value)
                except ValueError:
                    continue
                for fused, shards in mapping.items():
                    names = [fused, *shards]
                    if all(isinstance(n, str) and "." not in n for n in names):
                        entries.append((f"{path.stem}.{cls.name}", fused, shards))
    return entries


class TestDeclaredFusedMappingSweep(CustomTestCase):
    """Every model's declared fusion resolves ignore lists and schemes the same way."""

    PREFIX = "model.layers.0.blk"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.entries = _declared_fused_mappings()

    def _cases(self):
        for model, fused, shards in self.entries:
            with self.subTest(model=model, fused=fused):
                yield (
                    f"{self.PREFIX}.{fused}",
                    [f"{self.PREFIX}.{shard}" for shard in shards],
                    {fused: list(shards)},
                )

    def test_ignore_list_follows_the_shards(self):
        """All shards listed: ignored. None: kept. The fused name itself: ignored."""
        for layer, shard_names, mapping in self._cases():
            self.assertTrue(
                should_ignore_layer(layer, ignore=shard_names, fused_mapping=mapping)
            )
            self.assertFalse(
                should_ignore_layer(layer, ignore=["lm_head"], fused_mapping=mapping)
            )
            self.assertTrue(
                should_ignore_layer(layer, ignore=[layer], fused_mapping=mapping)
            )

    def test_some_shards_ignored_raises(self):
        """A literal entry or a regex on one shard only is a mixed scheme, even
        when the regex also matches the fused name (`re:.*v_proj$` on qkv_proj)."""
        for layer, shard_names, mapping in self._cases():
            if len(shard_names) < 2:
                continue
            last = re.escape(shard_names[-1].rsplit(".", 1)[1])
            for ignore in (
                shard_names[:1],
                [f"re:.*\\.{last}$"],
                [f"re:.*{last}$"],
            ):
                with self.assertRaisesRegex(ValueError, "same scheme"):
                    should_ignore_layer(layer, ignore=ignore, fused_mapping=mapping)

    @staticmethod
    def _scheme(mapping, *groups):
        quant_config = CompressedTensorsConfig.from_config(
            _mixed_precision_config(*groups)
        )
        quant_config.update_packed_modules_mapping(mapping)
        return quant_config

    def test_shard_targets_resolve_to_one_scheme(self):
        """Per-shard exact targets: one scheme loads, two different schemes raise."""
        for layer, shard_names, mapping in self._cases():
            linear = torch.nn.Linear(1, 1)
            mse = {**WNA16_GROUP["weights"], "observer": "mse"}
            same = self._scheme(
                mapping,
                {**WNA16_GROUP, "targets": shard_names[:1]},
                {**WNA16_GROUP, "weights": mse, "targets": shard_names[1:]},
            )
            self.assertEqual(same.get_scheme_dict(linear, layer)["weights"].num_bits, 4)
            if len(shard_names) < 2:
                continue
            mixed = self._scheme(
                mapping,
                {**FP8_GROUP, "targets": shard_names[:-1]},
                {**WNA16_GROUP, "targets": shard_names[-1:]},
            )
            with self.assertRaisesRegex(ValueError, "same scheme"):
                mixed.get_scheme_dict(linear, layer)


def _fp8_block_group(targets, **extra):
    return {
        **FP8_GROUP,
        "targets": list(targets),
        "weights": {
            **FP8_GROUP["weights"],
            "strategy": "block",
            "block_structure": [128, 128],
        },
        "input_activations": {
            **FP8_GROUP["input_activations"],
            "strategy": "group",
            "group_size": 128,
        },
        **extra,
    }


def _mxfp4_group(targets, *, input_activations=None, **extra):
    group = {
        "format": "mxfp4-pack-quantized",
        "targets": list(targets),
        "weights": {
            "num_bits": 4,
            "type": "float",
            "strategy": "group",
            "group_size": 32,
            "scale_dtype": "torch.uint8",
            "symmetric": True,
            "dynamic": False,
        },
        **extra,
    }
    if input_activations is not None:
        group["input_activations"] = input_activations
    return group


_FP8_GROUP128_ACT = {
    "num_bits": 8,
    "type": "float",
    "strategy": "group",
    "group_size": 128,
    "symmetric": True,
    "dynamic": True,
}

# Real HuggingFace quantization_config excerpts (verified against online config.json):
# 1. https://huggingface.co/RedHatAI/GLM-5.3-Flash-MXFP4xFP8/blob/main/config.json
#    Allowlist-only regexes with empty ignore; MXFP4 experts + FP8_BLOCK shared_experts/dense/MLA.
GLM53_FLASH_MXFP4XFP8_CONFIG = _mixed_precision_config(
    _fp8_block_group(
        [
            r"re:.*layers\.(3|7|11|15|19|23|27|31|35|39|43|45)\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)$",
            r"re:.*layers\.\d+\.mlp\.(gate|up|down)_proj$",
            r"re:.*mlp\.shared_experts\.(gate|up|down)_proj$",
        ]
    ),
    _mxfp4_group([NVFP4_TARGET], input_activations=_FP8_GROUP128_ACT),
    ignore=[],
)

# 2. https://huggingface.co/RedHatAI/Qwen4-35B-A3B-MXFP4xFP8/blob/main/config.json
#    Blocklist "Linear" (FP8 channel) + start-anchored `model.language_model.layers.*` MXFP4 experts.
QWEN4_35B_MXFP4XFP8_CONFIG = _mixed_precision_config(
    {
        **FP8_GROUP,
        "targets": ["Linear"],
        "weights": {**FP8_GROUP["weights"], "actorder": "static", "observer": "memoryless_minmax"},
    },
    _mxfp4_group(
        [
            r"re:^model\.language_model\.layers\.(?:0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|35|36|37|38|39)\.mlp\.experts\.(?:0|1|2|3)\.(gate|up|down)_proj$"
        ],
        input_activations=_FP8_GROUP128_ACT,
    ),
    ignore=[
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.attn.proj",
        "lm_head",
    ],
)

# 3. https://huggingface.co/RedHatAI/Muse-Spark-Open-816B-A42B-MXFP4xFP8/blob/main/config.json
#    Allowlist regexes WITH non-empty ignore; FP8_BLOCK dense + MXFP4 experts, no shared_experts target.
MUSE_SPARK_MXFP4XFP8_CONFIG = _mixed_precision_config(
    _fp8_block_group(
        [
            r"re:.*self_attn\.(q|k|v|o|gate)_proj$",
            r"re:.*mlp\.(pre|post)_expert_proj$",
        ]
    ),
    _mxfp4_group([NVFP4_TARGET], input_activations=_FP8_GROUP128_ACT),
    ignore=[
        "lm_head",
        r"re:.*embed_tokens$",
        r"re:.*mlp\.gate$",
        r"re:model\.(audio_tower|vision_tower|vision_adapter|vision_projection).*",
    ],
)

# 4. https://huggingface.co/RedHatAI/GLM-5.3-MXFP4/blob/main/config.json
#    Uniform blocklist "Linear" (MXFP4) with ignore on routers/lm_head/indexer.
GLM53_MXFP4_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "mxfp4-pack-quantized",
    "ignore": [
        r"re:.*mlp.gate$",
        r"re:.*lm_head",
        r"re:.*embed_tokens$",
        r"re:.*eh_proj$",
        r"re:.*self_attn.indexer.weights_proj$",
        r"re:.*self_attn.indexer.wk$",
    ],
    "config_groups": {
        "MXFP4": _mxfp4_group(
            ["Linear"],
            input_activations={
                "num_bits": 4,
                "type": "float",
                "strategy": "group",
                "group_size": 32,
                "scale_dtype": "torch.uint8",
                "symmetric": True,
                "dynamic": True,
            },
        )
    },
}

# Synthetic edge-case configs for targeted regressions:
# - Exact-name allowlist + ignore (no regexes, no "Linear")
EXACT_ALLOWLIST_CONFIG = _mixed_precision_config(
    _fp8_block_group(["model.layers.0.mlp.down_proj"]),
    ignore=["lm_head"],
)
# - Blocklist "Linear" (MXFP4) + explicit FP8 shared_experts override
#   (unused `shared_expert` spelling must NOT fall back to "Linear" and mask mismatch)
BLOCKLIST_SHARED_OVERRIDE_CONFIG = _mixed_precision_config(
    _fp8_block_group([r"re:.*mlp\.shared_experts\.(gate|up|down)_proj$"]),
    _mxfp4_group(["Linear"]),
    ignore=["lm_head"],
)
# - Allowlist FP8 shared_experts with unquantized (BF16) routed experts
ALLOWLIST_SHARED_ONLY_CONFIG = _mixed_precision_config(
    _fp8_block_group([r"re:.*mlp\.shared_experts\.(gate|up|down)_proj$"]),
    ignore=[],
)
# - Two groups with identical runtime scheme differing only in calibration-only
#   fields (observer) and inherited top-level format -> fusable
_SAME_SHARED = _fp8_block_group([r"re:.*mlp\.shared_experts\.(gate|up|down)_proj$"])
_SAME_SHARED.pop("format")
_SAME_SHARED["weights"] = {**_SAME_SHARED["weights"], "observer": "minmax"}
_SAME_EXPERTS = _fp8_block_group([NVFP4_TARGET])
_SAME_EXPERTS["weights"] = {**_SAME_EXPERTS["weights"], "observer": "mse"}
SAME_RUNTIME_SCHEME_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "ignore": [],
    "config_groups": {"shared": _SAME_SHARED, "experts": _SAME_EXPERTS},
}


@pytest.mark.parametrize(
    ("cfg", "expect_ignore_unmatched", "unmatched_layer", "matched_layer"),
    [
        pytest.param(
            GLM53_FLASH_MXFP4XFP8_CONFIG,
            True,
            "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.3.mlp.shared_experts.down_proj",
            id="glm53_flash_mxfp4xfp8_kda_unmatched",
        ),
        pytest.param(
            GLM53_FLASH_MXFP4XFP8_CONFIG,
            True,
            "model.layers.3.self_attn.kv_b_proj",
            "model.layers.3.self_attn.o_proj",
            id="glm53_flash_mxfp4xfp8_kv_b_unmatched",
        ),
        pytest.param(
            QWEN4_35B_MXFP4XFP8_CONFIG,
            False,
            "model.visual.blocks.0.attn.qkv",
            "model.language_model.layers.0.mlp.experts.0.down_proj",
            id="qwen4_35b_mxfp4xfp8_blocklist",
        ),
        pytest.param(
            MUSE_SPARK_MXFP4XFP8_CONFIG,
            True,
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.experts.0.down_proj",
            id="muse_spark_mxfp4xfp8_allowlist_with_ignore",
        ),
        pytest.param(
            GLM53_MXFP4_CONFIG,
            False,
            "model.layers.3.self_attn.indexer.wk",
            "model.layers.3.mlp.experts.0.down_proj",
            id="glm53_mxfp4_uniform_blocklist",
        ),
        pytest.param(
            EXACT_ALLOWLIST_CONFIG,
            True,
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.down_proj",
            id="exact_name_allowlist_with_ignore",
        ),
    ],
)
def test_allowlist_unmatched_layers_across_models(
    cfg, expect_ignore_unmatched, unmatched_layer, matched_layer
):
    quant_config = CompressedTensorsConfig.from_config(cfg)
    dummy = torch.nn.Linear(16, 16)
    assert quant_config.ignore_unmatched_layers is expect_ignore_unmatched
    assert quant_config.get_scheme_dict(dummy, unmatched_layer) is None
    assert quant_config.get_scheme_dict(dummy, matched_layer) is not None


def test_partial_fused_layer_match_raises_mixed_shard_error():
    cfg = _mixed_precision_config(
        _fp8_block_group([r"re:.*mlp\.gate_proj$"]),
        ignore=[],
    )
    quant_config = CompressedTensorsConfig.from_config(cfg)
    quant_config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    dummy = torch.nn.Linear(16, 16)
    with pytest.raises(ValueError, match="Found different quantization schemes"):
        quant_config.get_scheme_dict(dummy, "model.layers.0.mlp.gate_up_proj")
    # Completely unmatched fused layer still falls back to unquantized.
    assert quant_config.get_scheme_dict(dummy, "model.layers.0.self_attn.qkv_proj") is None


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        pytest.param(GLM53_FLASH_MXFP4XFP8_CONFIG, False, id="glm53_flash_mxfp4xfp8"),
        pytest.param(QWEN4_35B_MXFP4XFP8_CONFIG, False, id="qwen4_35b_mxfp4xfp8"),
        pytest.param(MUSE_SPARK_MXFP4XFP8_CONFIG, False, id="muse_spark_mxfp4xfp8"),
        pytest.param(GLM53_MXFP4_CONFIG, True, id="glm53_mxfp4_uniform"),
        pytest.param(
            BLOCKLIST_SHARED_OVERRIDE_CONFIG,
            False,
            id="blocklist_linear_shared_experts_override",
        ),
        pytest.param(
            ALLOWLIST_SHARED_ONLY_CONFIG,
            False,
            id="allowlist_shared_experts_only",
        ),
        pytest.param(
            SAME_RUNTIME_SCHEME_CONFIG,
            True,
            id="same_runtime_scheme_different_observer",
        ),
    ],
)
def test_can_fuse_shared_expert_mixed_precision_matrix(cfg, expected):
    quant_config = CompressedTensorsConfig.from_config(cfg)
    assert quant_config.can_fuse_shared_expert() is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
