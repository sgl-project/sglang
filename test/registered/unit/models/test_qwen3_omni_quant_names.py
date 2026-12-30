"""CPU tests: a Qwen3-Omni quantization ignore list reaches the layers SGLang builds.

Checkpoints name thinker modules `thinker.visual.*` / `thinker.audio_tower.*` /
`thinker.model.*` and keep unfused names (`attn.qkv`, `self_attn.q_proj`), while
SGLang builds `visual.*` / `audio_tower.*` / `model.language_model.*` with fused
`attn.qkv_proj`. The model's quant-name mapper must bridge the two.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import fnmatch
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.qwen3_omni import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.gptq.gptq import _CheckpointTensorManifest
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.quark.quark import (
    QuarkConfig,
    _parse_nvfp4_excludes,
)
from sglang.srt.layers.quantization.quark.utils import should_ignore_layer
from sglang.srt.models.qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeVisionEncoder,
)
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

# Excerpt of cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit's ignore list: the
# checkpoint stores all of these BF16 and quantizes the thinker's attention and
# routed experts.
OMNI_AWQ_IGNORE = [
    "thinker.visual.blocks.0.attn.qkv",
    "thinker.visual.blocks.0.attn.proj",
    "thinker.visual.blocks.0.mlp.linear_fc1",
    "thinker.visual.blocks.0.mlp.linear_fc2",
    "thinker.visual.merger.mlp.0",
    "thinker.visual.merger.mlp.2",
    "thinker.visual.merger_list.0.mlp.0",
    "thinker.visual.merger_list.0.mlp.2",
    "thinker.audio_tower.conv_out",
    "thinker.audio_tower.proj1",
    "thinker.audio_tower.proj2",
    "thinker.audio_tower.layers.0.self_attn.q_proj",
    "thinker.audio_tower.layers.0.self_attn.k_proj",
    "thinker.audio_tower.layers.0.self_attn.v_proj",
    "thinker.audio_tower.layers.0.self_attn.out_proj",
    "thinker.audio_tower.layers.0.fc1",
    "thinker.audio_tower.layers.0.fc2",
    "thinker.model.layers.0.mlp.gate",
    "thinker.lm_head",
]

WNA16_GROUP = {
    "format": "pack-quantized",
    "targets": ["Linear"],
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


def _omni_mapper():
    hf_config = SimpleNamespace(
        thinker_config=SimpleNamespace(
            audio_config=SimpleNamespace(encoder_layers=32),
            text_config=SimpleNamespace(num_hidden_layers=48),
            vision_config=SimpleNamespace(depth=27),
        )
    )
    return Qwen3OmniMoeForConditionalGeneration.get_hf_to_sglang_mapper(hf_config)


def _omni_scheme(ignore=OMNI_AWQ_IGNORE):
    """Scheme lookup with the model's mapper applied, as the loader applies it."""
    quant_config = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {"group_0": WNA16_GROUP},
            "ignore": list(ignore),
        }
    )
    quant_config.apply_weight_name_mapper(_omni_mapper())
    return lambda name: quant_config.get_scheme_dict(torch.nn.Linear(1, 1), name)


class TestQwen3OmniQuantNames(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(
            CompressedTensorsConfig, "_check_scheme_supported", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.scheme = _omni_scheme()

    def test_ignored_vision_layers_are_built_bf16(self):
        """The BF16 vision tower is not built quantized (it trips group_size on main)."""
        for name in (
            "visual.blocks.0.attn.qkv_proj",
            "visual.blocks.0.attn.proj",
            "visual.blocks.0.mlp.linear_fc1",
            "visual.blocks.0.mlp.linear_fc2",
            "visual.merger.mlp.0",
            "visual.merger.mlp.2",
            "visual.merger_list.0.mlp.0",
            "visual.merger_list.0.mlp.2",
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.scheme(name))

    def test_ignored_audio_layers_are_built_bf16(self):
        for name in (
            "audio_tower.conv_out",
            "audio_tower.proj1",
            "audio_tower.proj2",
            "audio_tower.layers.0.attn.qkv_proj",
            "audio_tower.layers.0.attn.proj",
            "audio_tower.layers.0.fc1",
            "audio_tower.layers.0.fc2",
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.scheme(name))

    def test_quantized_thinker_layers_stay_quantized(self):
        """Only the listed layers change: the thinker's attention and other blocks keep a scheme."""
        for name in (
            "model.language_model.layers.0.self_attn.qkv_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "visual.blocks.1.attn.qkv_proj",
            "audio_tower.layers.1.attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(self.scheme(name))

    def test_vision_qkv_is_renamed_in_every_name_form(self):
        """Unfused `attn.qkv` becomes `attn.qkv_proj` as a whole component only."""
        mapper = _omni_mapper()
        cases = {
            # module names (ignore lists)
            "thinker.visual.blocks.0.attn.qkv": "visual.blocks.0.attn.qkv_proj",
            # already fused: must not become attn.qkv_proj_proj
            "thinker.visual.blocks.0.attn.qkv_proj": "visual.blocks.0.attn.qkv_proj",
            # tensor names (GPTQ checkpoint manifest, modelslim keys)
            "thinker.visual.blocks.0.attn.qkv.weight": (
                "visual.blocks.0.attn.qkv_proj.weight"
            ),
            "thinker.visual.blocks.0.attn.qkv.qweight": (
                "visual.blocks.0.attn.qkv_proj.qweight"
            ),
            "thinker.visual.blocks.0.attn.qkv_proj.weight": (
                "visual.blocks.0.attn.qkv_proj.weight"
            ),
            # bare substring entries (fp8 / GPTQ `entry in prefix` matching)
            "attn.qkv": "attn.qkv_proj",
            "attn.qkv_proj": "attn.qkv_proj",
            # text model and audio tower are untouched by the vision rule
            "thinker.model.layers.0.self_attn.qkv_proj": (
                "model.language_model.layers.0.self_attn.qkv_proj"
            ),
            "thinker.audio_tower.layers.0.self_attn.q_proj": (
                "audio_tower.layers.0.attn.qkv_proj"
            ),
            "thinker.audio_tower.layers.0.self_attn.q_proj.weight": (
                "audio_tower.layers.0.attn.qkv_proj.weight"
            ),
            "thinker.audio_tower.layers.0.self_attn.out_proj": (
                "audio_tower.layers.0.attn.proj"
            ),
        }
        for orig, expected in cases.items():
            with self.subTest(name=orig):
                self.assertEqual(mapper.apply_list([orig]), [expected])

    def test_vision_qkv_fnmatch_globs_reach_only_vision_blocks(self):
        """A wildcard before `attn.qkv` could cover the text model's `self_`, so
        for an fnmatch field such a glob is pinned to the vision blocks it named
        in the checkpoint."""
        mapper = _omni_mapper()
        cases = {
            "*attn.qkv": ["visual.blocks.*.attn.qkv_proj"],
            "*.attn.qkv": ["visual.blocks.*.attn.qkv_proj"],
            "*attn.qkv*": ["visual.blocks.*.attn.qkv_proj"],
            "*.0.attn.qkv": ["visual.blocks.0.attn.qkv_proj"],
            "*.[01].attn.qkv": [
                "visual.blocks.0.attn.qkv_proj",
                "visual.blocks.1.attn.qkv_proj",
            ],
            "*s.1?.attn.qkv": [
                f"visual.blocks.{i}.attn.qkv_proj" for i in range(10, 20)
            ],
            # names no checkpoint module (the text model spells q/k/v_proj),
            # so it selects nothing rather than the text model's fused QKV
            "thinker.model.*attn.qkv*": [],
            "thinker.model.*.self_attn.qkv*": [],
            "thinker.model.*.self_attn.qkv_proj": [],
            "thinker.model.*qkv*": [],
            "thinker.audio_tower.*qkv*": [],
            "thinker.model*qkv*": [],
            "thinker.audio_tower.layers.*.attn.*": [],
            # names the q/k/v_proj shards, so it still reaches the fused layer
            "thinker.model.*.self_attn.q*": ["model.language_model.*.self_attn.q*"],
            "thinker.model.layers.0.*": ["model.language_model.layers.0.*"],
            "thinker.audio_tower.*": ["audio_tower.*"],
            # a tower named without its trailing dot
            "thinker.audio_tower*": ["audio_tower*"],
            "thinker.visual*": ["visual*"],
            "thinker.visual": ["visual"],
            "thinker.model*": ["model.language_model*"],
            "thinker.visual_other*": ["thinker.visual_other*"],
            # already spelled for SGLang's names: kept, as without the mapper
            "*self_attn.qkv*": ["*self_attn.qkv*"],
            # already confined to vision: renamed as written
            "*blocks.*.attn.qkv": ["*blocks.*.attn.qkv_proj"],
            "*blocks.1?.attn.qkv": ["*blocks.1?.attn.qkv_proj"],
            "thinker.visual.*attn.qkv": ["visual.*attn.qkv_proj"],
        }
        for orig, expected in cases.items():
            with self.subTest(name=orig):
                self.assertEqual(mapper.map_fnmatch_glob(orig), expected)

    def test_generic_mapping_keeps_narrowed_globs_as_written(self):
        """Outside fnmatch fields a narrowed glob is neither expanded nor dropped:
        other matchers read `*` and `[...]` differently (compressed-tensors
        literally), so it reaches them as it would without this mapper."""
        mapper = _omni_mapper()
        narrowed = [
            "*attn.qkv",
            "*.[01].attn.qkv",
            "thinker.model.*attn.qkv*",
            "thinker.model.*.self_attn.qkv*",
        ]
        self.assertEqual(mapper.apply_list(narrowed), narrowed)
        specs = {glob: {"scheme": i} for i, glob in enumerate(narrowed)}
        self.assertEqual(mapper.apply_dict(specs), specs)
        self.assertEqual(
            mapper.apply_list(["*blocks.*.attn.qkv"]), ["*blocks.*.attn.qkv_proj"]
        )

    def test_regex_entries_pass_through_unchanged(self):
        """`re:` entries reach the matcher exactly as written, as without a mapper.

        Rewriting a pattern breaks lookarounds, named groups and exclusions, so a
        regex must already be spelled against SGLang's module names.
        """
        mapper = _omni_mapper()
        entries = [
            "re:visual.*attn.qkv$",
            r"re:.*(?:attn\.qkv|mlp\.gate_up)_proj$",
            r"re:visual\..*(?<=attn\.qkv)$",
            r"re:visual\.blocks\.(?P<block>\d+)\.attn\.qkv$",
            r"re:visual\.(?!.*attn\.qkv$).*",
            r"re:(?i)visual.*attn\.qkv$",
            r"re:thinker\.visual\..*",
            r"re:audio_tower\.layers\.0\.self_attn\.q_proj",
        ]
        self.assertEqual(mapper.apply_list(entries), entries)

    def test_regex_ignore_on_sglang_names_keeps_vision_bf16(self):
        scheme = _omni_scheme(ignore=[r"re:visual\..*", r"re:audio_tower\..*"])
        for name in (
            "visual.blocks.0.attn.qkv_proj",
            "visual.merger_list.0.mlp.0",
            "audio_tower.proj1",
        ):
            with self.subTest(name=name):
                self.assertIsNone(scheme(name))
        self.assertIsNotNone(scheme("model.language_model.layers.0.self_attn.qkv_proj"))

    def test_gptq_manifest_sees_dense_vision_qkv(self):
        """A GPTQ checkpoint storing BF16 vision QKV is classified dense after mapping."""
        manifest = _CheckpointTensorManifest.from_tensor_names(
            [
                "thinker.visual.blocks.0.attn.qkv.weight",
                "thinker.model.layers.0.self_attn.q_proj.qweight",
            ]
        ).with_weight_name_mapper(_omni_mapper())
        self.assertEqual(
            manifest.classify_module("visual.blocks.0.attn.qkv_proj"), "dense"
        )
        self.assertEqual(
            manifest.classify_module("model.language_model.layers.0.self_attn.q_proj"),
            "quantized",
        )

    def test_text_model_names_are_renamed_to_language_model(self):
        self.assertIsNone(self.scheme("model.language_model.layers.0.mlp.gate"))
        self.assertIsNone(self.scheme("lm_head"))


class TestQwen3OmniQuarkRequantExcludes(CustomTestCase):
    """`--quantization quark_mxfp4` turns a source's fnmatch excludes into `re:`
    entries; the mapper must rename the glob before that, since it passes `re:`
    entries through."""

    def _excludes(self, source_excludes):
        quant_config = QuarkConfig(
            quant_config=QuarkConfig._create_online_mxfp4_config(
                model_type="qwen3_omni_moe",
                source_excludes=_parse_nvfp4_excludes({"exclude": source_excludes}),
            ),
            hf_config=SimpleNamespace(model_type="qwen3_omni_moe"),
        )
        quant_config.apply_weight_name_mapper(_omni_mapper())
        return quant_config.exclude_layers

    def test_checkpoint_globs_exclude_the_layers_sglang_builds(self):
        excludes = self._excludes(
            ["*blocks.*.attn.qkv", "thinker.visual.merger*", "thinker.audio_tower.*"]
        )
        for name in (
            "visual.blocks.0.attn.qkv_proj",
            "visual.blocks.26.attn.qkv_proj",
            "visual.merger.mlp.0",
            "visual.merger_list.0.mlp.2",
            "audio_tower.proj1",
        ):
            with self.subTest(name=name):
                self.assertTrue(should_ignore_layer(name, ignore=excludes))
        for name in (
            "visual.blocks.0.attn.proj",
            "model.language_model.layers.0.self_attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertFalse(should_ignore_layer(name, ignore=excludes))

    def test_wildcard_qkv_glob_skips_text_and_audio_qkv(self):
        excludes = self._excludes(["*attn.qkv"])
        self.assertTrue(
            should_ignore_layer("visual.blocks.0.attn.qkv_proj", ignore=excludes)
        )
        for name in (
            "model.language_model.layers.0.self_attn.qkv_proj",
            "audio_tower.layers.0.attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertFalse(should_ignore_layer(name, ignore=excludes))

    def test_broad_qkv_glob_is_not_kept_as_written(self):
        """`*attn.qkv*` as written matches the thinker's `self_attn.qkv_proj`,
        so only its vision form is kept."""
        excludes = self._excludes(["*attn.qkv*"])
        self.assertTrue(
            should_ignore_layer("visual.blocks.0.attn.qkv_proj", ignore=excludes)
        )
        for name in (
            "model.language_model.layers.0.self_attn.qkv_proj",
            "audio_tower.layers.0.attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertFalse(should_ignore_layer(name, ignore=excludes))

    def test_partial_qkv_glob_excludes_each_named_vision_block(self):
        excludes = self._excludes(["*.[01].attn.qkv"])
        for name in ("visual.blocks.0.attn.qkv_proj", "visual.blocks.1.attn.qkv_proj"):
            with self.subTest(name=name):
                self.assertTrue(should_ignore_layer(name, ignore=excludes))
        for name in (
            "visual.blocks.2.attn.qkv_proj",
            "audio_tower.layers.0.attn.qkv_proj",
            "audio_tower.layers.1.attn.qkv_proj",
            "model.language_model.layers.0.self_attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertFalse(should_ignore_layer(name, ignore=excludes))

    def test_partial_qkv_glob_is_a_literal_name_in_compressed_tensors(self):
        """The same entry through compressed-tensors' `ignore`, which reads `*`
        and `[01]` literally, selects no block: both stay quantized."""
        with mock.patch.object(
            CompressedTensorsConfig, "_check_scheme_supported", return_value=True
        ):
            scheme = _omni_scheme(ignore=["*.[01].attn.qkv"])
            for name in (
                "visual.blocks.0.attn.qkv_proj",
                "visual.blocks.1.attn.qkv_proj",
                "visual.blocks.2.attn.qkv_proj",
                "audio_tower.layers.0.attn.qkv_proj",
            ):
                with self.subTest(name=name):
                    self.assertIsNotNone(scheme(name))

    def test_glob_naming_no_checkpoint_module_keeps_text_qkv_quantized(self):
        """These globs name nothing in the checkpoint (the text model stores
        q/k/v_proj), so neither their rename nor their spelling may reach the
        text model's fused `self_attn.qkv_proj`."""
        for glob in (
            "thinker.model.*attn.qkv*",
            "thinker.model.*.self_attn.qkv*",
            "thinker.model.*qkv*",
        ):
            excludes = self._excludes([glob])
            self.assertNotIn("re:" + fnmatch.translate(glob), excludes)
            for name in (
                "model.language_model.layers.0.self_attn.qkv_proj",
                "visual.blocks.0.attn.qkv_proj",
                "audio_tower.layers.0.attn.qkv_proj",
            ):
                with self.subTest(glob=glob, name=name):
                    self.assertFalse(should_ignore_layer(name, ignore=excludes))

    def test_glob_naming_text_shards_excludes_text_qkv(self):
        excludes = self._excludes(["thinker.model.*.self_attn.q*"])
        self.assertTrue(
            should_ignore_layer(
                "model.language_model.layers.0.self_attn.qkv_proj", ignore=excludes
            )
        )

    def test_modelopt_tower_globs_without_a_dot(self):
        """Exclude list of YihongJin/Qwen3-Omni-30B-A3B-Instruct-NVFP4-W4A16-max."""
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            exclude_modules=[
                "code2wav*",
                "talker*",
                "thinker.audio_tower*",
                "thinker.lm_head",
                "thinker.visual*",
                "*mlp.gate*",
                "*lm_head*",
            ],
        )
        quant_config.apply_weight_name_mapper(_omni_mapper())
        for name, excluded in (
            ("audio_tower.conv_out", True),
            ("audio_tower.proj1", True),
            ("visual.blocks.0.attn.qkv_proj", True),
            ("visual.merger_list.0.mlp.2", True),
            ("lm_head", True),
            ("model.language_model.layers.0.mlp.gate", True),
            ("model.language_model.layers.0.self_attn.qkv_proj", False),
            ("model.language_model.layers.0.self_attn.o_proj", False),
            ("model.language_model.layers.0.mlp.experts", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(bool(quant_config.is_layer_excluded(name)), excluded)

    def test_glob_naming_no_checkpoint_module_in_modelopt(self):
        """ModelOpt expands `*` too, but maps names through `apply_list`."""
        name = "model.language_model.layers.0.self_attn.qkv_proj"
        for glob, excluded in (
            ("thinker.model.*.self_attn.qkv*", False),
            ("thinker.model.*.self_attn.q*", True),
        ):
            quant_config = ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True, exclude_modules=[glob]
            )
            quant_config.apply_weight_name_mapper(_omni_mapper())
            with self.subTest(glob=glob):
                self.assertEqual(bool(quant_config.is_layer_excluded(name)), excluded)

    def test_layer_quant_config_glob_keys_keep_their_order(self):
        """A `layer_quant_config` key is an fnmatch glob tried in order: a
        multi-block key gives each block its scheme ahead of a later, broader key."""
        two_blocks = {"weight": {"dtype": "fp8_e4m3"}}
        all_blocks = {"weight": {"dtype": "int8"}}
        quant_config = QuarkConfig(
            quant_config=QuarkConfig._create_online_mxfp4_config(
                model_type="qwen3_omni_moe",
                layer_quant_config={
                    "*.[01].attn.qkv": two_blocks,
                    "*attn.qkv": all_blocks,
                },
            ),
            hf_config=SimpleNamespace(model_type="qwen3_omni_moe"),
        )
        quant_config.apply_weight_name_mapper(_omni_mapper())

        def spec(name):
            return quant_config._find_matched_config(name, torch.nn.Module())

        for name in ("visual.blocks.0.attn.qkv_proj", "visual.blocks.1.attn.qkv_proj"):
            with self.subTest(name=name):
                self.assertIs(spec(name), two_blocks)
        self.assertIs(spec("visual.blocks.2.attn.qkv_proj"), all_blocks)
        default = quant_config.quant_config["global_quant_config"]
        for name in (
            "model.language_model.layers.0.self_attn.qkv_proj",
            "audio_tower.layers.0.attn.qkv_proj",
        ):
            with self.subTest(name=name):
                self.assertIs(spec(name), default)

    def test_layer_quant_config_first_key_wins_when_names_collide(self):
        """An explicit block key and a later glob can map to the same SGLang
        name; the earlier key keeps the block, as fnmatch order does."""
        block_0 = {"weight": {"dtype": "fp8_e4m3"}}
        two_blocks = {"weight": {"dtype": "int8"}}
        quant_config = QuarkConfig(
            quant_config=QuarkConfig._create_online_mxfp4_config(
                model_type="qwen3_omni_moe",
                layer_quant_config={
                    "thinker.visual.blocks.0.attn.qkv": block_0,
                    "*.[01].attn.qkv": two_blocks,
                },
            ),
            hf_config=SimpleNamespace(model_type="qwen3_omni_moe"),
        )
        quant_config.apply_weight_name_mapper(_omni_mapper())

        def spec(name):
            return quant_config._find_matched_config(name, torch.nn.Module())

        self.assertIs(spec("visual.blocks.0.attn.qkv_proj"), block_0)
        self.assertIs(spec("visual.blocks.1.attn.qkv_proj"), two_blocks)

    def test_globs_not_narrowed_keep_their_spelling(self):
        """A glob the mapper only renames stays next to its renamed form."""
        excludes = self._excludes(["*mlp.gate"])
        self.assertTrue(
            should_ignore_layer(
                "model.language_model.layers.0.mlp.gate", ignore=excludes
            )
        )
        self.assertIn("re:" + fnmatch.translate("*mlp.gate"), excludes)

    def test_regex_excludes_keep_their_spelling(self):
        excludes = self._excludes([r"re:visual\..*"])
        self.assertIn(r"re:visual\..*", excludes)
        self.assertIn("re:.*lm_head", excludes)


class TestQwen3OmniTowerPrefixes(CustomTestCase):
    """Build the towers and record the prefix each layer hands to quantization,
    so a dropped `prefix=`, merger index or projection name fails here."""

    VISION_DEPTH = 3
    VISION_IGNORE = [
        f"thinker.visual.blocks.{i}.{name}"
        for i in range(VISION_DEPTH)
        for name in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    ] + [
        f"thinker.visual.{merger}.mlp.{i}"
        for merger in ("merger", "merger_list.0", "merger_list.1")
        for i in (0, 2)
    ]
    AUDIO_IGNORE = [
        "thinker.audio_tower.conv_out",
        "thinker.audio_tower.proj1",
        "thinker.audio_tower.proj2",
    ]

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        patcher = mock.patch.object(
            CompressedTensorsConfig, "_check_scheme_supported", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # A GPU-less runner detects no platform, so RoPE would import vllm's kernel.
        rope_patcher = mock.patch(
            "sglang.srt.layers.rotary_embedding.base._is_cpu", True
        )
        rope_patcher.start()
        self.addCleanup(rope_patcher.stop)

    def _build(self, tower_cls, tower_config, prefix, tp_size):
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=tp_size,
                mm_attention_backend="sdpa",
            ),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        quant_config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {"group_0": WNA16_GROUP},
                "ignore": self.VISION_IGNORE + self.AUDIO_IGNORE,
            }
        )
        quant_config.apply_weight_name_mapper(_omni_mapper())
        methods = {}
        get_quant_method = quant_config.get_quant_method

        def record(layer, prefix):
            method = get_quant_method(layer, prefix)
            if method is not None:
                methods[prefix] = type(method).__name__
            return method

        with (
            parallel_scope(
                pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True)
            ),
            mock.patch.object(quant_config, "get_quant_method", side_effect=record),
        ):
            tower = tower_cls(tower_config, quant_config=quant_config, prefix=prefix)
        return tower, methods

    def test_vision_tower_at_tp8_builds_listed_layers_bf16(self):
        """At TP8 a quantized merger `linear_fc2` (576 inputs per partition)
        fails Marlin's 128 min_thread_k check, so Qwen3-VL's mergers must not be built
        before Omni's."""
        tower, methods = self._build(
            Qwen3OmniMoeVisionEncoder,
            Qwen3OmniMoeVisionEncoderConfig(
                depth=self.VISION_DEPTH, deepstack_visual_indexes=[0, 1]
            ),
            prefix="visual",
            tp_size=8,
        )
        expected = {
            name.removeprefix("thinker.").replace("attn.qkv", "attn.qkv_proj")
            for name in self.VISION_IGNORE
        }
        self.assertEqual(set(methods), expected)
        self.assertEqual(set(methods.values()), {"UnquantizedLinearMethod"})
        self.assertIs(tower.graph_runners._deepstack_merger_list, tower.merger_list)

    def test_audio_projections_build_bf16(self):
        # the audio encoder's 20 heads do not divide by 8
        _, methods = self._build(
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeAudioEncoderConfig(encoder_layers=1),
            prefix="audio_tower",
            tp_size=4,
        )
        self.assertEqual(
            methods,
            dict.fromkeys(
                ["audio_tower.conv_out", "audio_tower.proj1", "audio_tower.proj2"],
                "UnquantizedLinearMethod",
            ),
        )


if __name__ == "__main__":
    unittest.main()
