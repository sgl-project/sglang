"""Unit tests for the sglang.srt.hf_transformers subpackage.

Tests cover the pure utility functions (compat patches, config helpers,
context length, GGUF detection, etc.) that don't require actual model files.
"""

import copy
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Glm5NextProcessor, PretrainedConfig, PreTrainedTokenizerFast
from transformers.image_processing_backends import PilBackend
from transformers.image_processing_utils import BaseImageProcessor

import sglang.srt.hf_transformers.processor as processor_utils
import sglang.srt.hf_transformers.tokenizer as tokenizer_utils
from sglang.srt.configs.speculators import (
    normalize_speculators_qwen3_dense_dspark_config,
)
from sglang.srt.hf_transformers.common import (
    _patch_text_config,
    attach_additional_stop_token_ids,
    check_gguf_file,
    get_hf_text_config,
    resolve_hf_gguf_reference,
)
from sglang.srt.hf_transformers.config import (
    _apply_gemma4_attention_overrides,
    get_config,
)
from sglang.srt.utils import hf_transformers_patches
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSpeculatorsDsparkConfig(CustomTestCase):
    @staticmethod
    def _raw_config():
        # Small synthetic decoder, with the published GLM DSpark window/layer
        # convention. Target feature count and draft depth are independent;
        # Qwen3 also permits an explicit head_dim != hidden_size / head count.
        return {
            "architectures": ["DSparkDraftModel"],
            "auto_map": {"": "config.DSparkSpeculatorConfig"},
            "speculators_model_type": "dspark",
            "dtype": "bfloat16",
            "block_size": 8,
            "aux_hidden_state_layer_ids": [8, 23, 39, 55, 70],
            "draft_vocab_size": 128,
            "mask_token_id": 127,
            "markov_rank": 4,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "target_hidden_size": None,
            "transformer_layer_config": {
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 128,
                "max_position_embeddings": 128,
                "rope_parameters": {
                    "rope_theta": 8000000,
                    "rope_type": "default",
                },
                "layer_types": ["full_attention"] * 3,
                "tie_word_embeddings": False,
            },
        }

    def test_conflicts_and_invalid_capture_ids_fail_before_loading(self):
        """Competing aliases must not silently override trained tensor or layer
        semantics; bool/float IDs must not be truncated into valid layer IDs.
        """
        overrides = [
            {"hidden_size": 64},
            {"target_layer_ids": [8, 23, 39, 55, 70]},
            {"dflash_config": {"block_size": 9}},
            {"dspark_target_layer_ids": [0]},
            {"aux_hidden_state_layer_ids": []},
            {"aux_hidden_state_layer_ids": [0, 2]},
            {"aux_hidden_state_layer_ids": [True, 2]},
            {"aux_hidden_state_layer_ids": [1.5, 2]},
            {"aux_hidden_state_layer_ids": [2, 2]},
            {"aux_hidden_state_layer_ids": [5, 2]},
            {"mask_token_id": -1},
            {"draft_vocab_size": 64},
            {"target_hidden_size": 64},
        ]
        for override in overrides:
            with self.subTest(override=override):
                raw = self._raw_config()
                raw.update(override)
                with self.assertRaises(ValueError):
                    normalize_speculators_qwen3_dense_dspark_config(raw)

    def test_normalization_preserves_source_and_does_not_shift_ids_twice(self):
        """Retained canonical IDs must not trigger another -1 on reload, and
        editing an in-memory normalized config must not rewrite its source.
        """
        raw = self._raw_config()
        raw.pop("speculators_model_type")
        raw["aux_hidden_state_layer_ids"] = [2, 5]
        raw["target_hidden_size"] = 32
        original = copy.deepcopy(raw)

        normalized = normalize_speculators_qwen3_dense_dspark_config(raw)
        self.assertEqual(normalized["target_layer_ids"], [1, 4])
        self.assertIsNone(normalize_speculators_qwen3_dense_dspark_config(normalized))
        self.assertEqual(raw, original)

        normalized["layer_types"][0] = "changed"
        normalized["aux_hidden_state_layer_ids"][0] = 99
        self.assertEqual(raw, original)


# ---------------------------------------------------------------------------
# get_processor
# ---------------------------------------------------------------------------


class TestGetProcessor(CustomTestCase):
    def test_glm5_next_keeps_media_with_separate_tokenizer_path(self):
        """A tokenizer-only override must still load the model's media processors."""
        with tempfile.TemporaryDirectory() as path:
            model_path = Path(path, "model")
            model_path.mkdir()
            (model_path / "config.json").write_text(
                json.dumps({"model_type": "glm5_next"})
            )
            (model_path / "processor_config.json").write_text(
                json.dumps(
                    {
                        "processor_class": "Glm5NextProcessor",
                        "image_processor": {
                            "image_processor_type": "Glm5NextImageProcessor",
                            "max_image_tokens": 64,
                        },
                        "video_processor": {
                            "video_processor_type": "Glm5NextVideoProcessor",
                            "fps": 4,
                        },
                    }
                )
            )
            model_template = "Model: {{ messages[0].content }}"
            (model_path / "chat_template.jinja").write_text(model_template)
            for index, tokenizer_template in enumerate(
                (None, "Tokenizer: {{ messages[0].content }}")
            ):
                with self.subTest(tokenizer_template=tokenizer_template):
                    tokenizer_path = Path(path, f"tokenizer-{index}")
                    tokenizer = PreTrainedTokenizerFast(
                        tokenizer_object=Tokenizer(
                            WordLevel({"[UNK]": 0, "split_token": 1}, unk_token="[UNK]")
                        ),
                        unk_token="[UNK]",
                        chat_template=tokenizer_template,
                    )
                    tokenizer.save_pretrained(tokenizer_path)

                    processor = processor_utils.get_processor(
                        str(tokenizer_path),
                        model_name=str(model_path),
                        local_files_only=True,
                    )

                    self.assertIsInstance(processor, Glm5NextProcessor)
                    self.assertEqual(processor.tokenizer.encode("split_token"), [1])
                    self.assertEqual(
                        processor.chat_template, tokenizer_template or model_template
                    )
                    self.assertEqual(processor.image_processor.max_image_tokens, 64)
                    self.assertEqual(processor.video_processor.fps, 4)

    def test_phi4mm_missing_audio_args_uses_manual_processor(self):
        config = SimpleNamespace(model_type="phi4mm", auto_map={})
        loaded_processor = SimpleNamespace(tokenizer=MagicMock(chat_template="x"))
        auto_config = MagicMock()
        auto_config.from_pretrained.return_value = config
        auto_processor = MagicMock()
        auto_processor.from_pretrained.side_effect = TypeError(
            "Phi4MMAudioFeatureExtractor.__init__() missing 3 required "
            "positional arguments: 'audio_compression_rate', "
            "'audio_downsample_rate', and 'audio_feat_stride'"
        )
        manual_processor = MagicMock(return_value=loaded_processor)

        with patch.multiple(
            processor_utils,
            AutoConfig=auto_config,
            AutoProcessor=auto_processor,
            _build_phi4mm_processor=manual_processor,
            get_tokenizer_from_processor=lambda processor: processor.tokenizer,
            _install_tokenizer_warnings_filter=MagicMock(),
            patch_mistral_common_tokenizer=MagicMock(),
            _fix_special_tokens_pattern=MagicMock(),
            _fix_added_tokens_encoding=MagicMock(),
            attach_additional_stop_token_ids=MagicMock(),
        ):
            processor = processor_utils.get_processor(
                "test-phi4mm", trust_remote_code=True
            )

        self.assertIs(processor, loaded_processor)
        manual_processor.assert_called_once_with("test-phi4mm", True, None)

    def test_phi4mm_unrelated_type_error_is_not_masked(self):
        config = SimpleNamespace(model_type="phi4mm", auto_map={})
        auto_config = MagicMock()
        auto_config.from_pretrained.return_value = config
        auto_processor = MagicMock()
        auto_processor.from_pretrained.side_effect = TypeError("unrelated failure")
        manual_processor = MagicMock()

        with patch.multiple(
            processor_utils,
            AutoConfig=auto_config,
            AutoProcessor=auto_processor,
            _build_phi4mm_processor=manual_processor,
        ):
            with self.assertRaisesRegex(TypeError, "unrelated failure"):
                processor_utils.get_processor("test-phi4mm")

        manual_processor.assert_not_called()

    def test_phi4mm_manual_processor_requires_trust_remote_code(self):
        with self.assertRaisesRegex(ValueError, "trust-remote-code"):
            processor_utils._build_phi4mm_processor("test-phi4mm", False, None)

    def test_applies_v5_bos_eos_fix_to_processor_tokenizer(self):
        class ProcessorTokenizer:
            chat_template = "template"

            def __init__(self):
                self._add_bos_token = False
                self._add_eos_token = False
                self.update_post_processor_calls = 0

            @property
            def add_bos_token(self):
                return self._add_bos_token

            @property
            def add_eos_token(self):
                return self._add_eos_token

            def update_post_processor(self):
                self.update_post_processor_calls += 1

        with tempfile.TemporaryDirectory() as model_path:
            Path(model_path, "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "GemmaTokenizer",
                        "add_bos_token": True,
                        "add_eos_token": False,
                    }
                )
            )
            config = SimpleNamespace(model_type="test_vlm", auto_map={})
            tokenizer = ProcessorTokenizer()
            loaded_processor = SimpleNamespace(tokenizer=tokenizer)
            auto_config = MagicMock()
            auto_config.from_pretrained.return_value = config
            auto_processor = MagicMock()
            auto_processor.from_pretrained.return_value = loaded_processor

            with patch.multiple(
                processor_utils,
                AutoConfig=auto_config,
                AutoProcessor=auto_processor,
                _install_tokenizer_warnings_filter=MagicMock(),
                patch_mistral_common_tokenizer=MagicMock(),
                _fix_special_tokens_pattern=MagicMock(),
                _fix_added_tokens_encoding=MagicMock(),
                attach_additional_stop_token_ids=MagicMock(),
            ):
                processor = processor_utils.get_processor(model_path)

        self.assertIs(processor, loaded_processor)
        self.assertTrue(tokenizer.add_bos_token)
        self.assertFalse(tokenizer.add_eos_token)
        self.assertEqual(tokenizer.update_post_processor_calls, 1)

    def test_does_not_forward_backend_to_auto_processor(self):
        config = SimpleNamespace(model_type="test_vlm", auto_map={})
        loaded_processor = MagicMock()
        loaded_processor.image_processor.backend = "torchvision"
        loaded_processor.tokenizer.chat_template = "template"
        auto_config = MagicMock()
        auto_config.from_pretrained.return_value = config
        auto_processor = MagicMock()
        auto_processor.from_pretrained.return_value = loaded_processor
        auto_image_processor = MagicMock()

        with patch.multiple(
            processor_utils,
            AutoConfig=auto_config,
            AutoProcessor=auto_processor,
            AutoImageProcessor=auto_image_processor,
        ):
            processor_utils.get_processor(
                "test-model", image_processor_backend="torchvision"
            )

        call_kwargs = auto_processor.from_pretrained.call_args.kwargs
        self.assertNotIn("backend", call_kwargs)
        self.assertNotIn("use_fast", call_kwargs)
        auto_image_processor.from_pretrained.assert_not_called()

    def test_applies_pil_backend_only_to_image_processor(self):
        config = SimpleNamespace(model_type="test_vlm", auto_map={})

        for processor_kwargs in (
            {"image_processor_backend": "pil"},
            {"use_fast": False},
        ):
            with self.subTest(processor_kwargs=processor_kwargs):
                loaded_processor = MagicMock()
                loaded_processor.image_processor.backend = "torchvision"
                loaded_processor.tokenizer.chat_template = "template"
                pil_processor = MagicMock(backend="pil")
                auto_config = MagicMock()
                auto_config.from_pretrained.return_value = config
                auto_processor = MagicMock()
                auto_processor.from_pretrained.return_value = loaded_processor
                auto_image_processor = MagicMock()
                auto_image_processor.from_pretrained.return_value = pil_processor

                with patch.multiple(
                    processor_utils,
                    AutoConfig=auto_config,
                    AutoProcessor=auto_processor,
                    AutoImageProcessor=auto_image_processor,
                ):
                    processor = processor_utils.get_processor(
                        "test-model", **processor_kwargs
                    )

                call_kwargs = auto_processor.from_pretrained.call_args.kwargs
                self.assertNotIn("backend", call_kwargs)
                self.assertNotIn("use_fast", call_kwargs)
                auto_image_processor.from_pretrained.assert_called_once_with(
                    "test-model",
                    trust_remote_code=False,
                    revision=None,
                    backend="pil",
                )
                self.assertIs(processor.image_processor, pil_processor)

    def test_resolves_model_name_before_loading_config(self):
        remote_model = "s3://bucket/model"
        local_model = "/cache/model"
        config = SimpleNamespace(model_type="clip", auto_map={})
        loaded_processor = MagicMock()
        loaded_processor.tokenizer.chat_template = "template"
        auto_config = MagicMock()
        auto_config.from_pretrained.return_value = config
        auto_processor = MagicMock()
        auto_processor.from_pretrained.return_value = loaded_processor

        def resolve_uri(path):
            return local_model if path == remote_model else path

        with patch.multiple(
            processor_utils,
            resolve_runai_obj_uri=MagicMock(side_effect=resolve_uri),
            AutoConfig=auto_config,
            AutoProcessor=auto_processor,
        ):
            processor = processor_utils.get_processor(
                "local-tokenizer",
                model_name=remote_model,
            )

        self.assertIs(processor, loaded_processor)
        auto_config.from_pretrained.assert_called_once_with(
            local_model,
            trust_remote_code=False,
            revision=None,
        )


# ---------------------------------------------------------------------------
# _patch_image_processor_kwargs
# ---------------------------------------------------------------------------


class TestGetTokenizerRevision(CustomTestCase):
    def _load(self, **revision_kwargs):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        # A named subclass, so the load is not retried as a generic TokenizersBackend.
        class TinyTokenizer(PreTrainedTokenizerFast):
            pass

        vocab = {"a": 0, "[UNK]": 1}
        loaded = TinyTokenizer(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        )
        cache_lookups = []

        def fake_cache_lookup(model_name_or_path, filename, revision=None):
            cache_lookups.append((filename, revision))
            raise FileNotFoundError(filename)

        auto_tokenizer = MagicMock()
        auto_tokenizer.from_pretrained.return_value = loaded
        tekken_probe = MagicMock(return_value=False)
        with patch.multiple(
            tokenizer_utils,
            AutoTokenizer=auto_tokenizer,
            is_bare_tekken_checkpoint=tekken_probe,
            _resolve_local_or_cached_file=fake_cache_lookup,
        ):
            tokenizer_utils.get_tokenizer("org/model", **revision_kwargs)
        return (
            auto_tokenizer.from_pretrained.call_args.kwargs,
            tekken_probe,
            cache_lookups,
        )

    def test_revision_selects_the_branch_of_every_tokenizer_file(self):
        """With `revision=`, the tekken probe and the post-load fix-ups must read
        the files of that revision, not of the default branch."""
        load_kwargs, tekken_probe, cache_lookups = self._load(revision="rev-a")

        self.assertEqual(load_kwargs["revision"], "rev-a")
        self.assertEqual(tekken_probe.call_args.args, ("org/model", "rev-a"))
        self.assertEqual(
            cache_lookups,
            [("tokenizer.json", "rev-a"), ("tokenizer_config.json", "rev-a")],
        )

    def test_tokenizer_revision_is_loaded_as_the_revision(self):
        """`tokenizer_revision=`, the spelling the processor reload passes, must
        load that revision: AutoTokenizer only reads `revision`."""
        load_kwargs, _, cache_lookups = self._load(tokenizer_revision="rev-a")

        self.assertEqual(load_kwargs["revision"], "rev-a")
        self.assertEqual({revision for _, revision in cache_lookups}, {"rev-a"})


class TestMistralConfigRevision(CustomTestCase):
    def test_params_json_is_fetched_at_the_requested_revision(self):
        """A Mistral-format config must be parsed from the requested revision's
        params.json, not from the default branch's."""
        from sglang.srt.hf_transformers import common as hf_common
        from sglang.srt.hf_transformers.mistral_utils import load_mistral_config

        params = {"dim": 8, "n_layers": 1, "n_heads": 1, "hidden_dim": 16}
        with tempfile.TemporaryDirectory() as snapshot_dir:
            Path(snapshot_dir, "params.json").write_text(json.dumps(params))
            with patch.object(
                hf_common, "snapshot_download", return_value=snapshot_dir
            ) as snapshot_download:
                config = load_mistral_config(
                    "org/mistral-revision-test", revision="rev-a"
                )

        self.assertEqual(config.hidden_size, 8)
        self.assertEqual(snapshot_download.call_args.kwargs.get("revision"), "rev-a")


class TestImageProcessorKwargsPatch(CustomTestCase):
    def test_filters_unsupported_kwargs_and_caches_signature(self):
        class StrictImageProcessor(BaseImageProcessor):
            model_input_names = ["pixel_values"]

            def preprocess(self, images, accepted=None):
                return {"images": images, "accepted": accepted}

        processor = StrictImageProcessor()
        with patch.object(
            hf_transformers_patches.inspect,
            "signature",
            wraps=inspect.signature,
        ) as signature:
            first = processor("first", accepted=True, device="cuda")
            second = processor("second", accepted=False, device="cuda")

        self.assertEqual(first, {"images": "first", "accepted": True})
        self.assertEqual(second, {"images": "second", "accepted": False})
        self.assertEqual(signature.call_count, 1)


class TestPilImageProcessorTensorPatch(CustomTestCase):
    def test_grayscale_jpeg_tensor_matches_pil_rgb(self):
        """A grayscale JPEG tensor should match the PIL RGB backend output."""
        image = Image.new("L", (56, 56), 128)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG")
        decoded = Image.open(io.BytesIO(encoded.getvalue()))
        gray_tensor = torch.from_numpy(np.array(decoded)).unsqueeze(0)
        self.assertEqual(gray_tensor.shape[0], 1)
        backend = PilBackend()

        actual = backend.process_image(gray_tensor, do_convert_rgb=True)
        expected = backend.process_image(decoded.convert("RGB"), do_convert_rgb=True)

        np.testing.assert_array_equal(actual, expected)

    def test_rgb_conversion_flag_and_channel_layout(self):
        """Only requested RGB conversion may expand a grayscale tensor."""
        backend = PilBackend()
        gray = torch.full((1, 16, 16), 128, dtype=torch.uint8)
        self.assertEqual(
            backend.process_image(gray, do_convert_rgb=False).shape, (1, 16, 16)
        )
        self.assertEqual(backend.process_image(gray, True).shape, (3, 16, 16))

        rgb_hwc = torch.zeros((1, 16, 3), dtype=torch.uint8)
        self.assertEqual(
            backend.process_image(rgb_hwc, True, "channels_last").shape,
            (3, 1, 16),
        )


# ---------------------------------------------------------------------------
# normalize_rope_scaling_compat
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# get_rope_config
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _patch_text_config
# ---------------------------------------------------------------------------


class TestPatchTextConfig(CustomTestCase):
    def test_propagates_parent_to_text(self):
        parent = PretrainedConfig()
        parent.pad_token_id = 0
        parent.bos_token_id = 1
        parent.eos_token_id = 2
        parent.tie_word_embeddings = False

        text = PretrainedConfig()
        text.num_attention_heads = 32

        result = _patch_text_config(parent, text)
        self.assertEqual(result.pad_token_id, 0)
        self.assertEqual(result.bos_token_id, 1)
        self.assertEqual(result.eos_token_id, 2)
        self.assertIs(result, text)

    def test_propagates_text_to_parent(self):
        parent = PretrainedConfig()
        text = PretrainedConfig()
        text.pad_token_id = 42

        _patch_text_config(parent, text)
        self.assertEqual(parent.pad_token_id, 42)

    def test_no_overwrite_when_both_have_attr(self):
        parent = PretrainedConfig()
        parent.pad_token_id = 0
        text = PretrainedConfig()
        text.pad_token_id = 99

        _patch_text_config(parent, text)
        self.assertEqual(parent.pad_token_id, 0)
        self.assertEqual(text.pad_token_id, 99)


# ---------------------------------------------------------------------------
# get_context_length
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# check_gguf_file
# ---------------------------------------------------------------------------


class TestCheckGgufFile(CustomTestCase):
    def test_gguf_magic_header(self):
        with tempfile.NamedTemporaryFile(suffix=".bin") as f:
            f.write(b"GGUF" + b"\x00" * 100)
            f.flush()
            self.assertTrue(check_gguf_file(f.name))


class TestResolveHfGgufReference(CustomTestCase):
    @patch("huggingface_hub.hf_hub_download", return_value="/cache/model-Q4_K.gguf")
    @patch("huggingface_hub.HfApi")
    def test_resolves_quant_type(self, api_cls, download):
        api_cls.return_value.repo_info.return_value.siblings = [
            SimpleNamespace(rfilename="model-Q4_K.gguf"),
            SimpleNamespace(rfilename="model-Q8_0.gguf"),
        ]

        resolved = resolve_hf_gguf_reference("owner/repo:Q4_K", revision="revision")

        self.assertEqual(resolved, "/cache/model-Q4_K.gguf")
        download.assert_called_once_with(
            "owner/repo", "model-Q4_K.gguf", revision="revision"
        )

    @patch("huggingface_hub.HfApi")
    def test_rejects_ambiguous_quant_type(self, api_cls):
        api_cls.return_value.repo_info.return_value.siblings = [
            SimpleNamespace(rfilename="fl2va-Q4_K.gguf"),
            SimpleNamespace(rfilename="ref2va-Q4_K.gguf"),
        ]

        with self.assertRaisesRegex(ValueError, "ambiguous"):
            resolve_hf_gguf_reference("owner/repo:Q4_K")

    @patch("huggingface_hub.HfApi")
    def test_reports_available_files_when_quant_type_is_missing(self, api_cls):
        api_cls.return_value.repo_info.return_value.siblings = [
            SimpleNamespace(rfilename="model-Q4_K.gguf"),
            SimpleNamespace(rfilename="README.md"),
        ]

        with self.assertRaisesRegex(ValueError, "model-Q4_K.gguf"):
            resolve_hf_gguf_reference("owner/repo:Q8_0")


# ---------------------------------------------------------------------------
# _is_deepseek_ocr_model / _is_deepseek_ocr2_model
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _override_v_head_dim_if_zero
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# get_hf_text_config
# ---------------------------------------------------------------------------


class TestGetHfTextConfig(CustomTestCase):
    def test_returns_config_for_pure_text_model(self):
        cfg = PretrainedConfig()
        cfg.architectures = ["LlamaForCausalLM"]
        result = get_hf_text_config(cfg)
        self.assertIs(result, cfg)

    def test_returns_text_config_for_multimodal(self):
        text_cfg = PretrainedConfig()
        text_cfg.num_attention_heads = 32
        cfg = PretrainedConfig()
        cfg.architectures = ["SomeVLMForCausalLM"]
        cfg.text_config = text_cfg
        result = get_hf_text_config(cfg)
        self.assertIs(result, text_cfg)

    def test_llm_config_priority_over_text_config(self):
        llm_cfg = PretrainedConfig()
        llm_cfg.num_attention_heads = 16
        text_cfg = PretrainedConfig()
        text_cfg.num_attention_heads = 32
        cfg = PretrainedConfig()
        cfg.architectures = ["SomeModel"]
        cfg.llm_config = llm_cfg
        cfg.text_config = text_cfg
        result = get_hf_text_config(cfg)
        self.assertIs(result, llm_cfg)

    def test_thinker_config_highest_priority(self):
        thinker_cfg = PretrainedConfig()
        thinker_cfg.num_attention_heads = 8
        cfg = PretrainedConfig()
        cfg.architectures = ["SomeModel"]
        cfg.thinker_config = thinker_cfg
        result = get_hf_text_config(cfg)
        self.assertIs(result, thinker_cfg)

    def test_thinker_config_with_text_sub_config(self):
        inner_text = PretrainedConfig()
        inner_text.num_attention_heads = 8
        thinker_cfg = PretrainedConfig()
        thinker_cfg.text_config = inner_text
        thinker_cfg.torch_dtype = "float16"
        cfg = PretrainedConfig()
        cfg.architectures = ["Qwen2OmniModel"]
        cfg.thinker_config = thinker_cfg
        result = get_hf_text_config(cfg)
        self.assertIs(result, inner_text)
        self.assertEqual(inner_text.torch_dtype, "float16")

    def test_converts_dict_sub_config(self):
        cfg = PretrainedConfig()
        cfg.architectures = ["SomeModel"]
        cfg.text_config = {
            "num_attention_heads": 32,
            "hidden_size": 4096,
        }
        result = get_hf_text_config(cfg)
        self.assertIsInstance(cfg.text_config, PretrainedConfig)
        self.assertEqual(result.num_attention_heads, 32)

    def test_llava_returns_parent_config(self):
        cfg = PretrainedConfig()
        cfg.architectures = ["LlavaForCausalLM"]
        text_cfg = PretrainedConfig()
        text_cfg.num_attention_heads = 32
        cfg.text_config = text_cfg
        result = get_hf_text_config(cfg)
        self.assertIs(result, cfg)

    def test_calls_normalize_rope_scaling(self):
        cfg = PretrainedConfig()
        cfg.architectures = ["LlamaForCausalLM"]
        cfg.rope_scaling = {"rope_type": "llama3", "factor": 8.0}
        get_hf_text_config(cfg)
        self.assertIn("type", cfg.rope_scaling)
        self.assertEqual(cfg.rope_scaling["type"], "llama3")


# ---------------------------------------------------------------------------
# attach_additional_stop_token_ids
# ---------------------------------------------------------------------------


class TestAttachAdditionalStopTokenIds(CustomTestCase):
    """Cover model turn boundaries that can be missing from checkpoint EOS metadata."""

    @staticmethod
    def _tokenizer(added, chat_template=None):
        return SimpleNamespace(
            get_added_vocab=lambda: added,
            chat_template=chat_template,
        )

    def test_glm53_assistant_turn_marker_ends_generation(self):
        # A generated assistant turn opener can start a duplicate answer (#50119).
        template = (
            "[gMASK]<sop>Reasoning Effort: {{ reasoning_effort }}"
            "<tool_call><arg_key><arg_value>"
        )
        tokenizer = self._tokenizer({"<|assistant|>": 154828}, template)

        attach_additional_stop_token_ids(tokenizer)

        self.assertEqual(tokenizer.additional_stop_token_ids, {154828})

    def test_glm45_assistant_turn_marker_keeps_existing_behavior(self):
        template = (
            "[gMASK]<sop>{% if enable_thinking %}{% endif %}"
            "<tool_call><arg_key><arg_value>"
        )
        tokenizer = self._tokenizer({"<|assistant|>": 151337}, template)

        attach_additional_stop_token_ids(tokenizer)

        self.assertIsNone(tokenizer.additional_stop_token_ids)


# ---------------------------------------------------------------------------
# _fix_special_tokens_pattern
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _fix_v5_tokenizer_components
# ---------------------------------------------------------------------------

# A tokenizer.json whose declared normalizer has one step more than the class builds:
# "collapse runs of 2+ spaces". XLM-R checkpoints ship this shape with a Precompiled
# first element; a BertNormalizer keeps the fixture small (a real charsmap is ~240 KB)
# while exercising the same repair.
_WHITESPACE_COLLAPSING_TOKENIZER_JSON = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {
            "id": i,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, tok in enumerate(("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"))
    ],
    "normalizer": {
        "type": "Sequence",
        "normalizers": [
            {
                "type": "BertNormalizer",
                "clean_text": True,
                "handle_chinese_chars": True,
                "strip_accents": None,
                "lowercase": False,
            },
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
        ],
    },
    "pre_tokenizer": {
        "type": "Metaspace",
        "replacement": "\u2581",
        "add_prefix_space": True,
        "prepend_scheme": "always",
        "split": True,
    },
    "post_processor": None,
    "decoder": {
        "type": "Metaspace",
        "replacement": "\u2581",
        "add_prefix_space": True,
        "prepend_scheme": "always",
        "split": True,
    },
    "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[MASK]": 4,
            "\u2581": 5,
            "\u2581a": 6,
            "\u2581b": 7,
        },
    },
}

# A Llama-2 shaped tokenizer.json: it declares a sentencepiece normalizer but no
# pre_tokenizer, and the loaded LlamaTokenizer has no normalizer.
_LLAMA_STYLE_TOKENIZER_JSON = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {
            "id": i,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, tok in enumerate(("<unk>", "<s>", "</s>"))
    ],
    "normalizer": {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": "\u2581"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        ],
    },
    "pre_tokenizer": None,
    "post_processor": None,
    "decoder": None,
    "model": {
        "type": "BPE",
        "dropout": None,
        "unk_token": "<unk>",
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": False,
        "vocab": {
            "<unk>": 0,
            "<s>": 1,
            "</s>": 2,
            "\u2581": 3,
            "\u2581a": 4,
            "\u2581b": 5,
            "\u2581padded": 6,
            "a": 7,
            "b": 8,
            "\u2581\u2581": 9,
        },
        "merges": [],
    },
}


def _write_tokenizer_dir(model_path, tokenizer_json, tokenizer_class):
    Path(model_path, "tokenizer.json").write_text(json.dumps(tokenizer_json))
    Path(model_path, "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class})
    )


def _bert_normalizer_step(tokenizer):
    """The BertNormalizer step of the loaded backend normalizer, if any."""
    from tokenizers import normalizers as _normalizers

    normalizer = tokenizer._tokenizer.normalizer
    steps = (
        list(normalizer)
        if isinstance(normalizer, _normalizers.Sequence)
        else [normalizer]
    )
    for step in steps:
        if isinstance(step, _normalizers.BertNormalizer):
            return step
    return None


class TestFixV5TokenizerComponents(CustomTestCase):
    def test_restores_normalizer_the_class_dropped(self):
        """The declared whitespace-collapsing normalizer survives the v5 class rebuild."""
        from tokenizers import Tokenizer

        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(
                model_path, _WHITESPACE_COLLAPSING_TOKENIZER_JSON, "BertTokenizer"
            )
            declared = Tokenizer.from_file(str(Path(model_path, "tokenizer.json")))
            self.assertEqual(declared.encode("a  b").ids, [6, 7])

            tokenizer = get_tokenizer(model_path)
            self.assertEqual(
                tokenizer("a  b", add_special_tokens=False)["input_ids"], [6, 7]
            )

    def test_leaves_a_checkpoint_without_a_declared_pre_tokenizer_alone(self):
        """A tokenizer.json with no pre_tokenizer is left as the class built it."""
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(
                model_path, _LLAMA_STYLE_TOKENIZER_JSON, "LlamaTokenizer"
            )
            tokenizer = get_tokenizer(model_path)
            self.assertIsNone(tokenizer._tokenizer.normalizer)
            self.assertEqual(
                type(tokenizer._tokenizer.pre_tokenizer).__name__, "Metaspace"
            )

    def test_explicit_do_lower_case_survives_component_fix(self):
        """#56363: get_tokenizer(..., do_lower_case=True) lowercases even
        though the v5 component fix restores the declared normalizer."""
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(
                model_path, _WHITESPACE_COLLAPSING_TOKENIZER_JSON, "BertTokenizer"
            )
            tokenizer = get_tokenizer(model_path, do_lower_case=True)
            self.assertEqual(tokenizer.encode("a b", add_special_tokens=False), [6, 7])
            self.assertEqual(tokenizer.encode("A B", add_special_tokens=False), [6, 7])
            # The declared Replace step still survives alongside the override.
            self.assertEqual(tokenizer.encode("a  b", add_special_tokens=False), [6, 7])
            step = _bert_normalizer_step(tokenizer)
            self.assertIsNotNone(step)
            self.assertTrue(step.lowercase)

    def test_no_override_keeps_declared_normalizer(self):
        """Without an explicit override the declared normalizer is restored
        as-is (lowercase stays False): the original #53496 repair is intact."""
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(
                model_path, _WHITESPACE_COLLAPSING_TOKENIZER_JSON, "BertTokenizer"
            )
            tokenizer = get_tokenizer(model_path)
            self.assertEqual(tokenizer.encode("A B", add_special_tokens=False), [1, 1])
            step = _bert_normalizer_step(tokenizer)
            self.assertIsNotNone(step)
            self.assertFalse(step.lowercase)

    def test_explicit_strip_accents_only_changes_that_flag(self):
        """Only the explicitly passed flag changes; the other attributes of
        the restored BertNormalizer step are preserved."""
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(
                model_path, _WHITESPACE_COLLAPSING_TOKENIZER_JSON, "BertTokenizer"
            )
            tokenizer = get_tokenizer(model_path, strip_accents=True)
            step = _bert_normalizer_step(tokenizer)
            self.assertIsNotNone(step)
            self.assertTrue(step.strip_accents)
            self.assertFalse(step.lowercase)

    def test_explicit_do_lower_case_prepends_when_no_bert_step(self):
        """When the declared normalizer has no BertNormalizer step, the
        explicit flag is honored by prepending one instead of being dropped."""
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        fixture = copy.deepcopy(_WHITESPACE_COLLAPSING_TOKENIZER_JSON)
        fixture["normalizer"] = {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
            ],
        }
        with tempfile.TemporaryDirectory() as model_path:
            _write_tokenizer_dir(model_path, fixture, "BertTokenizer")
            tokenizer = get_tokenizer(model_path, do_lower_case=True)
            self.assertEqual(tokenizer.encode("A B", add_special_tokens=False), [6, 7])
            step = _bert_normalizer_step(tokenizer)
            self.assertIsNotNone(step)
            self.assertTrue(step.lowercase)


# ---------------------------------------------------------------------------
# __init__.py re-exports
# ---------------------------------------------------------------------------


class TestModuleReExports(CustomTestCase):
    def test_all_public_symbols_importable(self):
        import sglang.srt.hf_transformers as pkg

        for name in pkg.__all__:
            self.assertTrue(
                hasattr(pkg, name),
                f"{name} listed in __all__ but not importable from package",
            )


# ---------------------------------------------------------------------------
# compat: _patch_removed_symbols
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# compat: _patch_rope_parameters_validation
# ---------------------------------------------------------------------------


class TestRopeParametersValidationPatch(CustomTestCase):
    def test_default_rope_type_survives_a_missing_max_position_embeddings(self):
        class _AxialConfig(PretrainedConfig):
            default_rope_type = "axial"

        config = _AxialConfig(rope_theta=10000.0)
        self.assertFalse(hasattr(config, "max_position_embeddings"))
        config.standardize_rope_params()

        self.assertEqual(config.rope_parameters["rope_type"], "axial")

    def test_scaling_rope_type_without_max_position_embeddings_does_not_raise(self):
        class _ScalingConfig(PretrainedConfig):
            pass

        config = _ScalingConfig(
            rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0}
        )
        self.assertFalse(hasattr(config, "max_position_embeddings"))
        config.standardize_rope_params()


# ---------------------------------------------------------------------------
# compat: _ensure_is_torch_fx_available_compat
# ---------------------------------------------------------------------------


# `inkling_mm_model` predates the invariant: `sglang.srt.configs.inkling` writes
# `InklingMMConfig` straight into `_extra_content`, over a native `InklingConfig`.
_KNOWN_NAME_MISMATCHES = {"inkling_mm_model"}


class TestAutoConfigRegistration(CustomTestCase):
    """`_LazyAutoMapping` keys on the config class `__name__`: a shadow under
    another name drops out of PROCESSOR / TOKENIZER / MODEL_MAPPING."""

    def test_shadowing_entries_keep_the_native_class_name(self):
        from transformers.models.auto.configuration_auto import (
            CONFIG_MAPPING,
            CONFIG_MAPPING_NAMES,
        )

        import sglang.srt.configs.all_configs  # noqa: F401  (populates the registrations)

        # `_extra_content` is exactly the set of classes SGLang registered, so
        # this covers `_CONFIG_REGISTRY` and the standalone registrations alike.
        for model_type, cls in CONFIG_MAPPING._extra_content.items():
            native_name = CONFIG_MAPPING_NAMES.get(model_type)
            if native_name is None or model_type in _KNOWN_NAME_MISMATCHES:
                continue
            with self.subTest(model_type=model_type):
                self.assertEqual(
                    cls.__name__,
                    native_name,
                    f"{cls.__name__} shadows the native {native_name} for "
                    f"'{model_type}'; the Auto* mappings key on __name__ and "
                    f"would stop resolving this model type",
                )

    def test_autoconfig_only_registrations_win_over_native(self):
        """zaya / cosmos3-edge have no `_CONFIG_REGISTRY` re-parse to fall back on."""
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        from sglang.srt.configs.cosmos3 import Cosmos3EdgeConfig
        from sglang.srt.configs.zaya import ZayaConfig

        for model_type, expected in (
            ("zaya", ZayaConfig),
            ("cosmos3_edge", Cosmos3EdgeConfig),
        ):
            with self.subTest(model_type=model_type):
                self.assertIs(CONFIG_MAPPING[model_type], expected)


class TestPixtralVisionRope(CustomTestCase):
    """The Pixtral tower takes its rope table from transformers: a changed axial
    recomposition rotates every patch wrongly with the shapes still intact."""

    def test_rope_table_matches_the_axial_closed_form(self):
        import torch
        from transformers import PixtralVisionConfig
        from transformers.models.pixtral.modeling_pixtral import (
            PixtralVisionRotaryEmbedding,
        )

        from sglang.srt.models.pixtral import position_meshgrid

        config = PixtralVisionConfig(
            hidden_size=64, num_attention_heads=4, image_size=32, patch_size=8
        )
        dim = config.head_dim
        max_side = config.image_size // config.patch_size
        base = config.rope_parameters["rope_theta"]

        # Separate H and W frequency ladders over the full grid, indexed by the
        # flattened patch offset, then duplicated for rotate_half.
        freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        freqs_h = torch.outer(torch.arange(max_side), freqs[::2]).float()
        freqs_w = torch.outer(torch.arange(max_side), freqs[1::2]).float()
        table = torch.cat(
            [
                freqs_h[:, None, :].repeat(1, max_side, 1),
                freqs_w[None, :, :].repeat(max_side, 1, 1),
            ],
            dim=-1,
        ).reshape(-1, dim // 2)
        table = torch.cat((table, table), dim=-1)

        # Two images of different aspect ratios, as the tower batches them.
        grids = [torch.empty(1, 3, 4), torch.empty(1, 2, 2)]
        position_ids = position_meshgrid(grids)
        flat = position_ids[:, 0] * max_side + position_ids[:, 1]
        expected = table[flat]

        cos, sin = PixtralVisionRotaryEmbedding(config)(
            torch.zeros(position_ids.shape[0], config.hidden_size), position_ids
        )

        torch.testing.assert_close(cos, expected.cos(), rtol=0, atol=1e-6)
        torch.testing.assert_close(sin, expected.sin(), rtol=0, atol=1e-6)


class TestGemma4AttentionOverrides(CustomTestCase):
    """A parsed Gemma4 config carries the full-attention shape on its base
    attributes, the sliding-window one on `swa_*`, and no per-layer spec."""

    def _make_config(self, **text_overrides):
        from transformers import Gemma4Config

        text_config = dict(
            num_hidden_layers=6,
            head_dim=128,
            global_head_dim=256,
            num_key_value_heads=2,
            num_global_key_value_heads=4,
            # Gates the kv-head override; without it every layer keeps the base count.
            attention_k_eq_v=True,
        )
        text_config.update(text_overrides)
        return Gemma4Config(text_config=text_config)

    def test_text_only_config_preserves_full_and_sliding_attention_shapes(self):
        config = self._make_config().text_config
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            parsed = get_config(directory, trust_remote_code=False)

        self.assertEqual(parsed.head_dim, 256)
        self.assertEqual(parsed.v_head_dim, 256)
        self.assertEqual(parsed.num_key_value_heads, 4)
        self.assertEqual(parsed.swa_head_dim, 128)
        self.assertEqual(parsed.swa_v_head_dim, 128)
        self.assertEqual(parsed.swa_num_key_value_heads, 2)
        self.assertFalse(parsed.is_heterogeneous)

    def test_gguf_preserves_shared_kv_layers_and_logit_softcap(self):
        """Preserve the metadata used by the Bolt E4B Q4_K_M checkpoint."""
        import os

        import gguf

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gemma4.gguf")
            writer = gguf.GGUFWriter(path, "gemma4")
            writer.add_block_count(6)
            writer.add_embedding_length(64)
            writer.add_feed_forward_length(128)
            writer.add_head_count(4)
            writer.add_head_count_kv(2)
            writer.add_uint32("gemma4.attention.shared_kv_layers", 2)
            writer.add_float32("gemma4.final_logit_softcapping", 30.0)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            config = get_config(path, trust_remote_code=False)

        self.assertEqual(config.num_kv_shared_layers, 2)
        self.assertEqual(config.final_logit_softcapping, 30.0)

    def test_unflattenable_per_layer_attribute_is_rejected(self):
        """An attribute the parser does not flatten would otherwise revert to
        the global value and build the model with the wrong per-layer shapes."""
        config = self._make_config(
            intermediate_size=1024,
            per_layer_config={
                **{layer_idx: {"intermediate_size": 512} for layer_idx in range(5)},
                5: {"head_dim": 256},
            },
        )

        with self.assertRaisesRegex(ValueError, "intermediate_size"):
            _apply_gemma4_attention_overrides(config)

    def test_layer_type_with_more_than_one_shape_is_rejected(self):
        """SGLang carries one shape per layer type, so such a config must be
        rejected here rather than deep inside the transformers layer view."""
        config = self._make_config(
            per_layer_config={0: {"head_dim": 64}, 5: {"head_dim": 256}}
        )

        with self.assertRaisesRegex(ValueError, "single shape per layer type"):
            _apply_gemma4_attention_overrides(config)


class TestGgufMultimodalSidecarConfig(CustomTestCase):
    """A .gguf holds only the text weights, so the multimodal config.json of
    the base checkpoint next to it must load as the text model."""

    def _get_config_next_to_gguf(self, config):
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            gguf_path = Path(directory) / "model.gguf"
            gguf_path.write_bytes(b"GGUF")
            return get_config(str(gguf_path), trust_remote_code=False)

    def test_gemma4_serves_the_text_model_and_stops_on_end_of_turn(self):
        """The multimodal class expects vision weights the .gguf lacks, and the
        text config alone stops only on id 1, not on Gemma4's end of turn (106)."""
        from transformers import Gemma4Config

        config = Gemma4Config(
            text_config=dict(num_hidden_layers=6), eos_token_id=[1, 106]
        )
        config.architectures = ["Gemma4ForConditionalGeneration"]

        parsed = self._get_config_next_to_gguf(config)

        self.assertEqual(parsed.architectures, ["Gemma4ForCausalLM"])
        self.assertEqual(parsed.model_type, "gemma4_text")
        self.assertEqual(parsed.eos_token_id, [1, 106])

    def test_text_eos_is_kept_when_the_outer_config_has_none(self):
        from transformers import Qwen3_5MoeConfig

        config = Qwen3_5MoeConfig(
            text_config=dict(num_hidden_layers=4, eos_token_id=248044)
        )
        config.architectures = ["Qwen3_5MoeForConditionalGeneration"]
        self.assertIsNone(getattr(config, "eos_token_id", None))

        parsed = self._get_config_next_to_gguf(config)

        self.assertEqual(parsed.architectures, ["Qwen3_5MoeForCausalLM"])
        self.assertEqual(parsed.eos_token_id, 248044)


class TestLayerTypesValidationPatch(CustomTestCase):
    """Step-3.5-Flash lists a `layer_types` entry per main *and* next-n-predict
    layer, which transformers' strict validator would otherwise reject."""

    _SLIDING = ["sliding_attention"]

    def test_a_length_the_mtp_layers_do_not_explain_still_raises(self):
        with self.assertRaises(Exception):
            PretrainedConfig(
                num_hidden_layers=4,
                num_nextn_predict_layers=1,
                layer_types=self._SLIDING * 6,
            )

    def test_an_accepted_length_does_not_excuse_a_later_list(self):
        """A rejected `layer_types` length aborts the original validator before
        it reaches `mlp_layer_types`, whose entries must still be checked."""
        with self.assertRaisesRegex(Exception, "`mlp_layer_types` entries must be in"):
            PretrainedConfig(
                num_hidden_layers=4,
                num_nextn_predict_layers=1,
                layer_types=self._SLIDING * 5,
                mlp_layer_types=["not_a_layer_type"] * 5,
            )

    def test_each_list_keeps_its_own_vocabulary(self):
        """`mlp_layer_types` takes only MLP names, so an attention name in it
        must be rejected even though it is a valid `layer_types` entry."""
        with self.assertRaisesRegex(Exception, "`mlp_layer_types` entries must be in"):
            PretrainedConfig(
                num_hidden_layers=4,
                num_nextn_predict_layers=1,
                layer_types=self._SLIDING * 5,
                mlp_layer_types=self._SLIDING * 5,
            )


if __name__ == "__main__":
    unittest.main()
