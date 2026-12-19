"""Bare-tekken Mistral3 checkpoints get a PixtralProcessor built from config.json.

Repos such as ``mistralai/Mistral-Small-3.2-24B-Instruct-2506`` ship tekken.json
and params.json but no preprocessor_config.json / processor_config.json, so
``AutoProcessor.from_pretrained`` raises OSError ("Can't load image processor")
and the server never starts. The fallback wraps the tokenizer as a
PixtralProcessor using the vision patch/image size and the top-level
``spatial_merge_size`` from config.json.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.srt.hf_transformers import processor as processor_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PATCH_SIZE = 14
IMAGE_SIZE = 1540
SPATIAL_MERGE_SIZE = 2


def _mistral3_config(model_type="mistral3"):
    return {
        "architectures": ["Mistral3ForConditionalGeneration"],
        "model_type": model_type,
        "spatial_merge_size": SPATIAL_MERGE_SIZE,
        "image_token_index": 10,
        "text_config": {"model_type": "mistral", "vocab_size": 32},
        "vision_config": {
            "model_type": "pixtral",
            "patch_size": PATCH_SIZE,
            "image_size": IMAGE_SIZE,
        },
    }


def _tiny_tokenizer():
    vocab = {"[UNK]": 0, "[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tok.chat_template = "{{ messages }}"
    return tok


class TestMistral3BareTekkenProcessor(CustomTestCase):
    def _load(self, config, files=("tekken.json",)):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps(config))
            for name in files:
                (Path(d) / name).write_text("{}")
            with (
                mock.patch.object(
                    processor_mod.AutoProcessor,
                    "from_pretrained",
                    side_effect=OSError("Can't load image processor"),
                ),
                mock.patch.object(
                    processor_mod, "get_tokenizer", return_value=_tiny_tokenizer()
                ),
            ):
                return processor_mod._get_processor(d)

    def test_bare_tekken_mistral3_builds_pixtral_processor(self):
        processor = self._load(_mistral3_config())
        self.assertEqual(type(processor).__name__, "PixtralProcessor")
        # The top-level spatial_merge_size (Mistral3) is used, not vision_config's default 1.
        self.assertEqual(processor.spatial_merge_size, SPATIAL_MERGE_SIZE)
        self.assertEqual(processor.patch_size, PATCH_SIZE)
        effective = PATCH_SIZE * SPATIAL_MERGE_SIZE
        self.assertEqual(
            processor.image_processor.patch_size,
            {"height": effective, "width": effective},
        )
        self.assertEqual(processor.image_processor.size["longest_edge"], IMAGE_SIZE)

    def test_other_model_types_still_raise(self):
        config = _mistral3_config(model_type="llava")
        with self.assertRaises(OSError):
            self._load(config)

    def test_native_mistral5_uses_vision_merge_size(self):
        config = SimpleNamespace(
            model_type=processor_mod.MISTRAL_LARGE_5_MODEL_TYPE,
            vision_config=SimpleNamespace(
                patch_size=PATCH_SIZE,
                image_size=IMAGE_SIZE,
                spatial_merge_size=SPATIAL_MERGE_SIZE,
            ),
        )
        with (
            mock.patch.object(processor_mod, "is_mistral_model", return_value=True),
            mock.patch.object(
                processor_mod, "load_mistral_config", return_value=config
            ),
        ):
            processor = self._load({})
        self.assertEqual(type(processor).__name__, "PixtralProcessor")
        self.assertEqual(processor.spatial_merge_size, SPATIAL_MERGE_SIZE)

    def test_mistral3_with_tokenizer_json_still_raises(self):
        with self.assertRaises(OSError):
            self._load(_mistral3_config(), files=("tekken.json", "tokenizer.json"))


if __name__ == "__main__":
    unittest.main()
