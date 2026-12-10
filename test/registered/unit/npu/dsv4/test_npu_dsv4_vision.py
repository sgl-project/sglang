"""Unit tests for DeepSeek-V4 vision config aliases, encoding, and NPU features."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Loaded before the NPU stubs below: importing transformers runs accelerate's
# find_spec("torch_npu") and must see a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.configs.deepseek_v4 import (  # noqa: E402
    DeepSeekV4Config,
    has_dsv4_vision,
)
from sglang.srt.entrypoints.openai.chat_encoding import (  # noqa: E402
    resolve_chat_encoding_spec,
)
from sglang.srt.hf_transformers import processor as hf_processor  # noqa: E402
from sglang.srt.multimodal.processors.deepseek_v41 import (  # noqa: E402
    DeepseekV41ImageProcessor,
)


def _v4_config(**overrides):
    kwargs = {"architectures": ["DeepseekV4ForCausalLM"]}
    kwargs.update(overrides)
    return DeepSeekV4Config(**kwargs)


class TestDeepSeekV4ConfigAliases(CustomTestCase):
    def test_num_hash_layers_fills_n_hash_layers(self):
        config = _v4_config(num_hash_layers=5)
        self.assertEqual(config.num_hash_layers, 5)
        self.assertEqual(config.n_hash_layers, 5)

    def test_n_hash_layers_fills_num_hash_layers(self):
        config = _v4_config(n_hash_layers=7)
        self.assertEqual(config.n_hash_layers, 7)
        self.assertEqual(config.num_hash_layers, 7)

    def test_hash_layers_default_when_both_omitted(self):
        config = _v4_config()
        self.assertEqual(config.n_hash_layers, 3)
        self.assertEqual(config.num_hash_layers, 3)

    def test_hash_layers_accept_equal_values(self):
        config = _v4_config(num_hash_layers=4, n_hash_layers=4)
        self.assertEqual(config.num_hash_layers, 4)
        self.assertEqual(config.n_hash_layers, 4)

    def test_hash_layers_conflict_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _v4_config(num_hash_layers=2, n_hash_layers=4)
        self.assertIn("Conflicting num_hash_layers and n_hash_layers", str(ctx.exception))

    def test_sliding_window_fills_window_size(self):
        config = _v4_config(sliding_window=256)
        self.assertEqual(config.sliding_window, 256)
        self.assertEqual(config.window_size, 256)

    def test_window_size_fills_sliding_window(self):
        config = _v4_config(window_size=64)
        self.assertEqual(config.window_size, 64)
        self.assertEqual(config.sliding_window, 64)

    def test_window_default_when_both_omitted(self):
        config = _v4_config()
        self.assertEqual(config.window_size, 128)
        self.assertEqual(config.sliding_window, 128)

    def test_window_accepts_equal_values(self):
        config = _v4_config(sliding_window=64, window_size=64)
        self.assertEqual(config.sliding_window, 64)
        self.assertEqual(config.window_size, 64)

    def test_window_conflict_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _v4_config(sliding_window=128, window_size=256)
        self.assertIn("Conflicting sliding_window and window_size", str(ctx.exception))


class TestHasDsv4Vision(CustomTestCase):
    def test_v4_vision(self):
        config = _v4_config(model_type="deepseek_v4", vision_n_layers=32)
        self.assertTrue(has_dsv4_vision(config))
        self.assertTrue(has_dsv4_vision(config, respect_lm_only=False))

    def test_v4_text(self):
        config = _v4_config(model_type="deepseek_v4", vision_n_layers=0)
        self.assertFalse(has_dsv4_vision(config))
        self.assertFalse(has_dsv4_vision(config, respect_lm_only=False))

    def test_language_model_only(self):
        config = _v4_config(
            model_type="deepseek_v4",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertFalse(has_dsv4_vision(config, respect_lm_only=True))
        self.assertTrue(has_dsv4_vision(config, respect_lm_only=False))

    def test_v41_vision_and_text(self):
        vision = _v4_config(model_type="deepseek_v41", vision_n_layers=32)
        text = _v4_config(model_type="deepseek_v41", vision_n_layers=0)
        self.assertTrue(has_dsv4_vision(vision))
        self.assertFalse(has_dsv4_vision(text))

    def test_v41_language_model_only(self):
        config = _v4_config(
            model_type="deepseek_v41",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertFalse(has_dsv4_vision(config, respect_lm_only=True))
        self.assertTrue(has_dsv4_vision(config, respect_lm_only=False))


class TestResolveChatEncodingSpec(CustomTestCase):
    def _resolve(self, **overrides):
        fields = dict(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            vision_n_layers=0,
            language_model_only=False,
        )
        fields.update(overrides)
        tokenizer = SimpleNamespace(chat_template="unused")
        return resolve_chat_encoding_spec(
            hf_config=SimpleNamespace(**fields),
            tokenizer=tokenizer,
        )

    def test_v4_vision_uses_dsv41(self):
        spec = self._resolve(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            vision_n_layers=32,
        )
        self.assertEqual(spec, "dsv41")

    def test_v4_text_uses_dsv4(self):
        spec = self._resolve(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            vision_n_layers=0,
        )
        self.assertEqual(spec, "dsv4")

    def test_v4_vision_ignores_language_model_only(self):
        # resolve_chat_encoding_spec calls has_dsv4_vision(..., respect_lm_only=False).
        spec = self._resolve(
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertEqual(spec, "dsv41")


class TestGetProcessorDsv4VisionBypass(CustomTestCase):
    def _load(self, config):
        sentinel = object()
        with (
            patch.object(hf_processor, "is_mistral_model", return_value=False),
            patch.object(hf_processor, "AutoConfig") as auto_config,
            patch.object(hf_processor, "get_tokenizer", return_value=sentinel) as get_tok,
            patch.object(hf_processor, "AutoProcessor") as auto_processor,
            patch.object(hf_processor, "AutoTokenizer") as auto_tokenizer,
        ):
            auto_config.from_pretrained.return_value = config
            result = hf_processor._get_processor("deepseek-ai/DeepSeek-V4")
        return result, sentinel, get_tok, auto_processor, auto_tokenizer

    def test_vision_bypasses_autoprocessor(self):
        config = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            language_model_only=False,
        )
        self.assertTrue(has_dsv4_vision(config, respect_lm_only=False))
        result, sentinel, get_tok, auto_processor, auto_tokenizer = self._load(config)
        self.assertIs(result, sentinel)
        get_tok.assert_called_once_with(
            "deepseek-ai/DeepSeek-V4",
            trust_remote_code=False,
            revision=None,
        )
        auto_processor.from_pretrained.assert_not_called()
        auto_tokenizer.from_pretrained.assert_not_called()

    def test_language_model_only_still_uses_tokenizer(self):
        config = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertTrue(has_dsv4_vision(config, respect_lm_only=False))
        self.assertFalse(has_dsv4_vision(config, respect_lm_only=True))
        result, sentinel, get_tok, auto_processor, auto_tokenizer = self._load(config)
        self.assertIs(result, sentinel)
        get_tok.assert_called_once()
        auto_processor.from_pretrained.assert_not_called()
        auto_tokenizer.from_pretrained.assert_not_called()

    def test_v41_vision_bypasses_autoprocessor(self):
        config = SimpleNamespace(
            model_type="deepseek_v41",
            vision_n_layers=32,
            language_model_only=False,
        )
        result, sentinel, get_tok, auto_processor, _auto_tokenizer = self._load(config)
        self.assertIs(result, sentinel)
        get_tok.assert_called_once()
        auto_processor.from_pretrained.assert_not_called()


class TestDeepseekV41FeatureDevice(CustomTestCase):
    def _processor(self, device):
        processor = DeepseekV41ImageProcessor.__new__(DeepseekV41ImageProcessor)
        processor.server_args = SimpleNamespace(device=device, base_gpu_id=0)
        return processor

    def test_npu_when_available(self):
        processor = self._processor("npu")
        npu = SimpleNamespace(is_available=lambda: True)
        with patch.object(torch, "npu", npu, create=True):
            self.assertEqual(processor._feature_device, torch.device("npu", 0))

    def test_npu_index_from_device_string(self):
        processor = self._processor("npu:0")
        npu = SimpleNamespace(is_available=lambda: True)
        with patch.object(torch, "npu", npu, create=True):
            self.assertEqual(processor._feature_device, torch.device("npu", 0))


if __name__ == "__main__":
    unittest.main()
