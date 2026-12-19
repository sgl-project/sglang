"""Gemma 4 image preprocessing through the preprocess cache; real HF processors, no weights.

One row per test: what it pins, then the test.

    parity  cached output == full preprocessing (ids, offsets, pixels, positions)
            for single and multi-image prompts of different aspect ratios
            -> test_cache_hit_and_miss_match_full_preprocessing
    reuse   each turn of a growing conversation preprocesses only its new images
            -> test_multi_turn_preprocesses_only_new_images
            a repeated image in one request is preprocessed once
            -> test_duplicate_image_in_one_request_is_preprocessed_once
    identity  workers derive the same identity for the same image; different
            images, or the same image under another preprocess fingerprint, differ
            -> test_identity_is_stable_across_workers_and_separates_images
    storage pixels are held in the model dtype, one owned storage per image
            -> test_cached_pixels_use_model_dtype_and_own_their_storage
    fallback  prompts and requests the cache path does not cover keep full
            preprocessing and its output, and are not preprocessed for the cache first
            -> test_unsupported_requests_take_full_preprocessing
            -> test_expanded_prompt_falls_back_to_full_preprocessing
            -> test_unaligned_prompts_are_not_preprocessed_twice
            -> test_placeholder_without_media_is_rejected_with_the_cache
    opt-out the encoder-free unified processor and EmbeddingGemma2 keep full
            preprocessing
            -> test_unified_processor_keeps_full_preprocessing
            -> test_embedding_gemma2_keeps_full_preprocessing
"""

import asyncio
import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    Gemma4AudioFeatureExtractor,
    Gemma4Config,
    Gemma4ImageProcessor,
    Gemma4Processor,
    Gemma4VideoProcessor,
    PreTrainedTokenizerFast,
)

from sglang.srt.multimodal.processors.embedding_gemma2 import (
    EmbeddingGemma2SGLangProcessor,
)
from sglang.srt.multimodal.processors.gemma4 import (
    Gemma4ImagePreprocessArtifact,
    Gemma4SGLangProcessor,
)
from sglang.srt.multimodal.processors.gemma4_unified import (
    Gemma4UnifiedSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_SPECIAL = {
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
}
_MULTIMODAL = {
    "image_token": "<|image|>",
    "boi_token": "<|image>",
    "eoi_token": "<image|>",
    "audio_token": "<|audio|>",
    "boa_token": "<|audio>",
    "eoa_token": "<audio|>",
}
_WORDS = ["system", "user", "model", "look", "at", "this", "and", "that", "next"]
# Distinct aspect ratios give distinct soft-token counts.
_SIZES = [(64, 48), (32, 96), (80, 80), (120, 40)]


def _tokenizer():
    vocab = {token: i for i, token in enumerate(_SPECIAL.values())}
    for word in _WORDS:
        vocab[word] = len(vocab)
    model = models.WordLevel(vocab=vocab, unk_token=_SPECIAL["unk_token"])
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Like the Gemma tokenizer, prepend BOS unless told not to.
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        extra_special_tokens=_MULTIMODAL,
        **_SPECIAL,
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(_MULTIMODAL.values())}
    )
    return tokenizer


def _hf_processor():
    return Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(),
        image_processor=Gemma4ImageProcessor(),
        tokenizer=_tokenizer(),
        video_processor=Gemma4VideoProcessor(),
    )


def _hf_config(hf_processor):
    tokenizer = hf_processor.tokenizer
    ids = {
        name: tokenizer.convert_tokens_to_ids(token)
        for name, token in _MULTIMODAL.items()
    }
    return Gemma4Config(
        image_token_id=ids["image_token"],
        boi_token_id=ids["boi_token"],
        eoi_token_id=ids["eoi_token"],
        audio_token_id=ids["audio_token"],
        boa_token_id=ids["boa_token"],
        eoa_token_id=ids["eoa_token"],
        video_token_id=hf_processor.video_token_id,
    )


def _png(size, seed):
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(
        256, (size[1], size[0], 3), generator=generator, dtype=torch.uint8
    )
    buffer = io.BytesIO()
    Image.fromarray(pixels.numpy()).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _prompt(num_images, turn="next"):
    images = " and ".join(["look at <|image|>"] * num_images)
    return f"<bos> system user {images} {turn} model"


class _Request(SimpleNamespace):
    def __init__(self, **fields):
        defaults = dict(video_data=None, audio_data=None, mm_content_hashes=None)
        super().__init__(**{**defaults, **fields})


class TestGemma4PreprocessCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.images = [_png(size, seed) for seed, size in enumerate(_SIZES)]

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _processor(self, cache_mb, cls=Gemma4SGLangProcessor, **fields):
        fields.setdefault("mm_process_config", {})
        args = ServerArgs(
            model_path="dummy", mm_preprocess_cache_size_mb=cache_mb, **fields
        )
        publish(args, role="tokenizer")
        hf_processor = _hf_processor()
        processor = cls(_hf_config(hf_processor), args, hf_processor, "default")
        processor.bind_model_dtype(torch.bfloat16)
        self.addCleanup(processor.io_executor.shutdown)
        return processor

    @staticmethod
    def _run(processor, images, prompt, request=None):
        return asyncio.run(
            processor.process_mm_data_async(
                image_data=list(images),
                audio_data=None,
                input_text=prompt,
                request_obj=request or _Request(),
            )
        )

    def _assert_same_output(self, expected, actual):
        self.assertEqual(list(actual.input_ids), list(expected.input_ids))
        self.assertEqual(len(actual.mm_items), len(expected.mm_items))
        for want, got in zip(expected.mm_items, actual.mm_items):
            self.assertEqual(got.modality, want.modality)
            self.assertEqual(
                [tuple(o) for o in got.offsets], [tuple(o) for o in want.offsets]
            )
            # Full preprocessing may leave tensors on the fast processor's GPU.
            want_pixels = want.feature.reshape(-1, want.feature.shape[-1]).cpu()
            got_pixels = got.feature.reshape(-1, got.feature.shape[-1]).cpu()
            self.assertEqual(got_pixels.dtype, want_pixels.dtype)
            self.assertTrue(torch.equal(got_pixels, want_pixels))
            want_positions = want.image_position_ids.reshape(-1, 2).cpu()
            got_positions = got.image_position_ids.reshape(-1, 2).cpu()
            self.assertTrue(torch.equal(got_positions, want_positions))

    def test_cache_hit_and_miss_match_full_preprocessing(self):
        full = self._processor(cache_mb=0)
        cached = self._processor(cache_mb=64)
        self.assertFalse(full.mm_preprocess_cache.enabled)
        self.assertTrue(cached.mm_preprocess_cache.enabled)
        for count in (1, 2, len(self.images)):
            images, prompt = self.images[:count], _prompt(count)
            with self.subTest(images=count):
                expected = self._run(full, images, prompt)
                spans = {
                    end - start + 1
                    for item in expected.mm_items
                    for start, end in item.offsets
                }
                if count == len(self.images):
                    self.assertGreater(len(spans), 1)
                self.assertEqual(
                    expected.input_ids.count(cached._tokenizer.bos_token_id), 1
                )
                miss = self._run(cached, images, prompt)
                hit = self._run(cached, images, prompt)
                self._assert_same_output(expected, miss)
                self._assert_same_output(expected, hit)
                self.assertEqual(hit.padded_input_ids, miss.padded_input_ids)

    def test_multi_turn_preprocesses_only_new_images(self):
        full = self._processor(cache_mb=0)
        cached = self._processor(cache_mb=64)
        batches = []
        prepare = cached.prepare_artifact_batch

        def record(entries, **kwargs):
            batches.append(len(entries))
            return prepare(entries, **kwargs)

        with patch.object(cached, "prepare_artifact_batch", side_effect=record):
            for turn in range(1, len(self.images) + 1):
                images, prompt = self.images[:turn], _prompt(turn, "next" * turn)
                with self.subTest(turn=turn):
                    self._assert_same_output(
                        self._run(full, images, prompt),
                        self._run(cached, images, prompt),
                    )
        self.assertEqual(batches, [1] * len(self.images))

    def test_duplicate_image_in_one_request_is_preprocessed_once(self):
        cached = self._processor(cache_mb=64)
        images = [self.images[0], self.images[1], self.images[0]]
        batches = []
        prepare = cached.prepare_artifact_batch

        def record(entries, **kwargs):
            batches.append(len(entries))
            return prepare(entries, **kwargs)

        with patch.object(cached, "prepare_artifact_batch", side_effect=record):
            output = self._run(cached, images, _prompt(len(images)))
        self.assertEqual(batches, [2])
        identities = [item.identity for item in output.mm_items]
        self.assertEqual(identities[0], identities[2])
        self.assertNotEqual(identities[0], identities[1])
        self._assert_same_output(
            self._run(self._processor(cache_mb=0), images, _prompt(len(images))),
            output,
        )

    def test_identity_is_stable_across_workers_and_separates_images(self):
        prompt = _prompt(2)
        first = self._run(self._processor(cache_mb=64), self.images[:2], prompt)
        # Another tokenizer worker has its own cache and preprocesses again.
        second = self._run(self._processor(cache_mb=64), self.images[:2], prompt)
        self.assertEqual(
            [item.identity for item in first.mm_items],
            [item.identity for item in second.mm_items],
        )
        self.assertEqual(first.padded_input_ids, second.padded_input_ids)
        self.assertEqual(len({item.identity for item in first.mm_items}), 2)

        # A different preprocessing fingerprint must not share artifacts or identity.
        other = self._processor(
            cache_mb=64, mm_process_config={"image": {"max_soft_tokens": 70}}
        )
        self.assertNotEqual(other.processor_fingerprint, None)
        resized = self._run(other, self.images[:2], prompt)
        self.assertNotEqual(
            [item.identity for item in first.mm_items],
            [item.identity for item in resized.mm_items],
        )

    def test_cached_pixels_use_model_dtype_and_own_their_storage(self):
        cached = self._processor(cache_mb=64)
        self._run(cached, self.images, _prompt(len(self.images)))
        cache = cached.mm_preprocess_cache
        artifacts = [entry.value for entry in cache._entries.values()]
        self.assertEqual(len(artifacts), len(self.images))
        self.assertTrue(
            all(isinstance(a, Gemma4ImagePreprocessArtifact) for a in artifacts)
        )
        pixel_bytes = sum(artifact.feature.nbytes for artifact in artifacts)
        # Each image is charged its own pixels, not the batch they came from.
        self.assertLess(cache.stats()["size_bytes"], 2 * pixel_bytes)
        for artifact in artifacts:
            feature = artifact.feature
            self.assertEqual(feature.dtype, torch.bfloat16)
            self.assertEqual(feature.device.type, "cpu")
            self.assertEqual(feature.shape[0], 1)
            self.assertEqual(feature.untyped_storage().nbytes(), feature.nbytes)
            positions = artifact.model_specific_data["image_position_ids"]
            self.assertEqual(positions.shape[:2], feature.shape[:2])

    def test_unsupported_requests_take_full_preprocessing(self):
        cached = self._processor(cache_mb=64)
        image = self.images[:1]
        prompt = _prompt(1)
        ids = cached._tokenizer(prompt)["input_ids"]
        for name, (images, audio, text, request) in {
            "token ids": (image, None, ids, _Request()),
            "video": (image, None, prompt, _Request(video_data=["video"])),
            "audio": (image, ["audio"], prompt, _Request()),
            "no image": ([], None, "<bos> user next model", _Request()),
        }.items():
            with self.subTest(request=name):
                self.assertFalse(
                    cached._can_use_image_artifacts(images, audio, text, request)
                )
        self.assertTrue(
            cached._can_use_image_artifacts(image, None, prompt, _Request())
        )
        disabled = self._processor(cache_mb=0)
        self.assertFalse(
            disabled._can_use_image_artifacts(image, None, prompt, _Request())
        )

    def test_expanded_prompt_falls_back_to_full_preprocessing(self):
        """A prompt the cache path cannot align takes full preprocessing, so the
        request gets the same result, here the same error, as without the cache."""
        full = self._processor(cache_mb=0)
        cached = self._processor(cache_mb=64)
        expected = self._run(full, self.images[:1], _prompt(1))
        artifacts = asyncio.run(cached.prepare_media_artifacts(self.images[:1]))
        # Each artifact must match one plain placeholder.
        self.assertIsNone(cached.compose_image_artifacts(_prompt(2), artifacts))
        ((start, end),) = expected.mm_items[0].offsets
        expanded = _prompt(1).replace(
            "<|image|>", "<|image>" + "<|image|>" * (end - start + 1) + "<image|>"
        )
        self.assertIsNone(cached.compose_image_artifacts(expanded, artifacts))
        for processor in (full, cached):
            with self.subTest(cache=processor.mm_preprocess_cache.enabled):
                with self.assertRaisesRegex(ValueError, "image"):
                    self._run(processor, self.images[:1], expanded)

    def test_unaligned_prompts_are_not_preprocessed_twice(self):
        """A prompt the cache path cannot compose goes straight to full
        preprocessing: it is not preprocessed for the cache first."""
        full = self._processor(cache_mb=0)
        cached = self._processor(cache_mb=64)
        image = self.images[:1]
        ((start, end),) = self._run(full, image, _prompt(1)).mm_items[0].offsets
        expanded = _prompt(1).replace(
            "<|image|>", "<|image>" + "<|image|>" * (end - start + 1) + "<image|>"
        )
        prompts = {
            "begin-of-image marker in text": _prompt(1).replace(
                "look at", "<|image> look at"
            ),
            "already expanded": expanded,
            "more placeholders than images": _prompt(2),
        }
        batches = []
        prepare = cached.prepare_artifact_batch

        def record(entries, **kwargs):
            batches.append(len(entries))
            return prepare(entries, **kwargs)

        for name, prompt in prompts.items():
            with self.subTest(prompt=name):
                self.assertFalse(
                    cached._can_use_image_artifacts(image, None, prompt, _Request())
                )
                with patch.object(cached, "prepare_artifact_batch", side_effect=record):
                    try:
                        self._run(cached, image, prompt)
                    except ValueError:
                        pass  # full preprocessing rejects some of them
        self.assertEqual(batches, [])
        self.assertEqual(len(cached.mm_preprocess_cache._entries), 0)

    def test_placeholder_without_media_is_rejected_with_the_cache(self):
        """A video or audio placeholder without media is rejected by full
        preprocessing; the cache path must not tokenize it as text instead."""
        image = self.images[:1]
        for token in ("<|video|>", "<|audio|>"):
            prompt = _prompt(1).replace("next", f"{token} next")
            for cache_mb in (0, 64):
                processor = self._processor(cache_mb=cache_mb)
                with self.subTest(token=token, cache_mb=cache_mb):
                    self.assertFalse(
                        processor._can_use_image_artifacts(
                            image, None, prompt, _Request()
                        )
                    )
                    with self.assertRaises(ValueError):
                        self._run(processor, image, prompt)

    def test_unified_processor_keeps_full_preprocessing(self):
        self.assertFalse(Gemma4UnifiedSGLangProcessor.supports_image_artifacts)
        self.assertFalse(Gemma4UnifiedSGLangProcessor.pixel_values_in_model_dtype)
        self.assertTrue(Gemma4SGLangProcessor.supports_image_artifacts)
        self.assertTrue(Gemma4SGLangProcessor.pixel_values_in_model_dtype)

    def test_embedding_gemma2_keeps_full_preprocessing(self):
        # Its prompt checks run in load_mm_data, which the cache path skips.
        self.assertFalse(EmbeddingGemma2SGLangProcessor.supports_image_artifacts)
        processor = self._processor(cache_mb=64, cls=EmbeddingGemma2SGLangProcessor)
        image = self.images[:1]
        self.assertFalse(
            processor._can_use_image_artifacts(image, None, _prompt(1), _Request())
        )
        with self.assertRaisesRegex(ValueError, "placeholder"):
            self._run(processor, image, _prompt(1).replace("next", "<|audio|> next"))


if __name__ == "__main__":
    unittest.main()
