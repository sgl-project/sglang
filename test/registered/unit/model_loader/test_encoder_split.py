import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.encoder_split import (
    EncoderSplit,
    check_built_modules,
    checkpoint_filter,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import (
    buffered_multi_thread_safetensors_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ENCODER = SimpleNamespace(encoder_only=True, language_only=False)
LANGUAGE = SimpleNamespace(encoder_only=False, language_only=True)
TEXT_ONLY = SimpleNamespace(language_model_only=True)
COLOCATED = SimpleNamespace(encoder_only=False, language_only=False)

# Shard 1 holds only the tower, shard 2 both halves, shard 3 only the LM.
SHARDS = {
    "model-00001-of-00003.safetensors": ["model.visual.blocks.0.attn.qkv.weight"],
    "model-00002-of-00003.safetensors": [
        "model.visual.merger.linear_fc2.weight",
        "model.language_model.embed_tokens.weight",
    ],
    "model-00003-of-00003.safetensors": [
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "lm_head.weight",
        "mtp.fc.weight",
    ],
}
VISION = {n for names in SHARDS.values() for n in names if "visual" in n}


class _Model(nn.Module):
    encoder_split = EncoderSplit(
        checkpoint_prefixes=("model.visual.",), module_prefixes=("visual.",)
    )

    def __init__(self, vision: bool, language: bool):
        super().__init__()
        self.visual = nn.Linear(2, 2) if vision else None
        self.model = nn.Linear(2, 2) if language else None


class TestEncoderSplit(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = self.tmp.name
        weight_map = {}
        for file, names in SHARDS.items():
            save_file({n: torch.zeros(2) for n in names}, os.path.join(self.path, file))
            weight_map.update({n: file for n in names})
        with open(os.path.join(self.path, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": weight_map}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def _files(self, *numbers):
        return [
            os.path.join(self.path, f"model-0000{i}-of-00003.safetensors")
            for i in numbers
        ]

    def test_roles_read_only_their_shards(self):
        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        model = _Model(vision=True, language=True)
        for config, expected in (
            (ENCODER, self._files(1, 2)),
            (LANGUAGE, self._files(2, 3)),
            (TEXT_ONLY, self._files(2, 3)),
            (COLOCATED, self._files(1, 2, 3)),
        ):
            with self.subTest(config=config):
                with patch.object(loader_mod, "get_server_args", return_value=None):
                    _, files, _ = loader._prepare_weights(
                        self.path,
                        None,
                        fall_back_to_pt=False,
                        weight_filter=checkpoint_filter(model, config),
                    )
                self.assertEqual(sorted(files), expected)

    def test_encoder_only_downloads_only_its_shards(self):
        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        weight_filter = checkpoint_filter(_Model(True, True), ENCODER)
        index = os.path.join(self.path, "model.safetensors.index.json")
        with (
            patch.object(loader_mod, "get_server_args", return_value=None),
            patch.object(
                loader_mod,
                "download_safetensors_index_file_from_hf",
                return_value=index,
            ),
            patch.object(
                loader_mod, "download_weights_from_hf", return_value=self.path
            ) as download,
        ):
            _, files, _ = loader._prepare_weights(
                "org/remote-model",
                None,
                fall_back_to_pt=False,
                weight_filter=weight_filter,
            )
        self.assertEqual(
            download.call_args.kwargs["files"],
            ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors"],
        )
        self.assertEqual(sorted(files), self._files(1, 2))

    def test_encoder_only_loads_without_the_language_shards(self):
        os.remove(self._files(3)[0])
        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        with patch.object(loader_mod, "get_server_args", return_value=None):
            _, files, _ = loader._prepare_weights(
                self.path,
                None,
                fall_back_to_pt=False,
                weight_filter=checkpoint_filter(_Model(True, True), ENCODER),
            )
            self.assertEqual(sorted(files), self._files(1, 2))
            with self.assertRaisesRegex(RuntimeError, "missing"):
                loader._prepare_weights(
                    self.path,
                    None,
                    fall_back_to_pt=False,
                    weight_filter=checkpoint_filter(_Model(False, True), LANGUAGE),
                )

    def test_roles_read_only_their_tensors(self):
        model = _Model(vision=True, language=True)
        all_names = {n for names in SHARDS.values() for n in names}
        for iterate in (
            lambda files, f: safetensors_weights_iterator(files, name_filter=f),
            lambda files, f: buffered_multi_thread_safetensors_weights_iterator(
                files, max_workers=2, name_filter=f
            ),
        ):
            for config, expected in (
                (ENCODER, VISION),
                (LANGUAGE, all_names - VISION),
            ):
                with self.subTest(config=config):
                    weight_filter = checkpoint_filter(model, config)
                    weights = weight_filter.wrap(
                        iterate(self._files(1, 2, 3), weight_filter), filtered=True
                    )
                    self.assertEqual({n for n, _ in weights}, expected)
                    self.assertEqual(weight_filter.kept, len(expected))
                    self.assertEqual(
                        weight_filter.skipped, len(all_names) - len(expected)
                    )

    def test_unfiltered_iterators_are_filtered_after_reading(self):
        weight_filter = checkpoint_filter(_Model(True, True), ENCODER)
        weights = [(n, torch.zeros(1)) for names in SHARDS.values() for n in names]
        kept = {n for n, _ in weight_filter.wrap(iter(weights), filtered=False)}
        self.assertEqual(kept, VISION)

    def test_roles_refuse_the_other_half(self):
        for config, vision, language, ok in (
            (LANGUAGE, False, True, True),
            (LANGUAGE, True, True, False),
            (TEXT_ONLY, True, True, False),
            (ENCODER, True, False, True),
            (ENCODER, True, True, False),
            (COLOCATED, True, True, True),
        ):
            with self.subTest(config=config, vision=vision, language=language):
                model = _Model(vision, language)
                if ok:
                    check_built_modules(model, config)
                else:
                    with self.assertRaisesRegex(RuntimeError, "does not run"):
                        check_built_modules(model, config)

    def test_key_models_split_their_checkpoints(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
        from sglang.srt.models.kimi_k3 import (
            KimiK3ForConditionalGeneration,
            KimiK31ForConditionalGeneration,
        )
        from sglang.srt.models.qwen3_5 import (
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForConditionalGeneration,
        )
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        qwen = (
            ["model.visual.blocks.0.attn.proj.bias", "model.visual.merger.norm.weight"],
            [
                "model.language_model.embed_tokens.weight",
                "lm_head.weight",
                "mtp.fc.weight",
            ],
        )
        # Tensor names from the released checkpoints.
        cases = {
            Qwen3_5ForConditionalGeneration: qwen,
            Qwen3_5MoeForConditionalGeneration: qwen,
            Qwen4ExpForConditionalGeneration: qwen,
            Glm5NextForConditionalGeneration: (
                ["model.visual.blocks.0.attn.k_norm.weight"],
                ["model.language_model.embed_tokens.weight", "lm_head.weight"],
            ),
            KimiK3ForConditionalGeneration: (
                [
                    "vision_tower.patch_embed.pos_emb.weight",
                    "mm_projector.proj.0.weight",
                ],
                [
                    "language_model.model.embed_tokens.weight",
                    "language_model.lm_head.weight",
                ],
            ),
            KimiK31ForConditionalGeneration: (
                ["vision_tower.encoder.blocks.0.mlp.fc0.weight"],
                ["language_model.model.embed_tokens.weight"],
            ),
            DeepseekV4ForCausalLM: (
                ["vision.blocks.0.attn.wq.weight", "aligner.w1.bias", "image_newline"],
                ["embed.weight", "head.weight", "layers.0.attn.attn_sink"],
            ),
        }
        for cls, (vision, language) in cases.items():
            with self.subTest(model=cls.__name__):
                encoder = checkpoint_filter(cls, ENCODER)
                self.assertTrue(all(encoder.keeps(n) for n in vision))
                self.assertFalse(any(encoder.keeps(n) for n in language))
                lm = checkpoint_filter(cls, LANGUAGE)
                self.assertTrue(all(lm.keeps(n) for n in language))


if __name__ == "__main__":
    unittest.main()
