"""Unit tests for generic multimodal preprocess caching across VLM processors."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import transformers
from PIL import ExifTags, Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    MultimodalPreprocessCache,
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import fast_uncached_media_identity
from sglang.srt.multimodal.media_artifacts.base import (
    MediaArtifactInput,
    build_image_artifact,
    build_image_mm_items,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.cohere2_vision import (
    Cohere2VisionSGLangImageProcessor,
)
from sglang.srt.multimodal.processors.embedding_gemma2 import (
    EmbeddingGemma2SGLangProcessor,
)
from sglang.srt.multimodal.processors.gemma3 import Gemma3SGLangImageProcessor
from sglang.srt.multimodal.processors.gemma3n import Gemma3nSGLangProcessor
from sglang.srt.multimodal.processors.gemma4 import Gemma4SGLangProcessor
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.lfm2_vl import Lfm2VlImageProcessor
from sglang.srt.multimodal.processors.lfm3_vl import Lfm3VlImageProcessor
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.multimodal.processors.minimax_m31_media import (
    MiniMaxM31ImageProcessor,
)
from sglang.srt.multimodal.processors.mlama import MllamaImageProcessor
from sglang.srt.multimodal.processors.mllama4 import Mllama4ImageProcessor
from sglang.srt.multimodal.processors.nemotron35_reranker import (
    Nemotron35RerankerProcessor,
)
from sglang.srt.multimodal.processors.pixtral import PixtralProcessor
from sglang.srt.multimodal.processors.whisper import WhisperProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


_NO_VIDEO = SimpleNamespace(video_data=None)


def _run(coro):
    return asyncio.run(coro)


def _bind_tok(tok, mapping: dict[str, str], id_attrs: tuple[str, ...] = ()) -> None:
    for attr, token in mapping.items():
        setattr(tok, attr, token)
    for attr in id_attrs:
        setattr(tok, f"{attr}_id", tok.convert_tokens_to_ids(mapping[attr]))


class _CacheTestCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)


def _png_bytes(width: int, height: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_tokenizer(
    specials: list[str], *, with_pad_token: bool = True
) -> PreTrainedTokenizerFast:
    words = (
        "[UNK] [PAD] describe the screen then click and compare "
        "Here is original image here are some crops to help you see better"
    ).split()
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]" if with_pad_token else None,
    )
    tokenizer.add_special_tokens({"additional_special_tokens": specials})
    return tokenizer


def _build_gemma3_processor(
    test_case: unittest.TestCase,
    *,
    cache_mb: int = 64,
    admission: str = ADMIT_ON_REUSE,
    image_seq_length: int = 4,
    do_pan_and_scan: bool = False,
    trust_mm_content_hashes: bool = False,
    tokenizer_worker_num: int = 1,
) -> Gemma3SGLangImageProcessor:
    args = _publish_args(
        cache_mb=cache_mb,
        admission=admission,
        trust_mm_content_hashes=trust_mm_content_hashes,
        tokenizer_worker_num=tokenizer_worker_num,
    )
    tok = _make_tokenizer(["<start_of_image>", "<end_of_image>", "<image_soft_token>"])
    _bind_tok(
        tok,
        {
            "boi_token": "<start_of_image>",
            "eoi_token": "<end_of_image>",
            "image_token": "<image_soft_token>",
        },
        ("boi_token", "eoi_token", "image_token"),
    )
    hf = transformers.Gemma3Processor(
        image_processor=transformers.Gemma3ImageProcessor(
            do_pan_and_scan=do_pan_and_scan
        ),
        tokenizer=tok,
        image_seq_length=image_seq_length,
    )
    cfg = _Config(
        model_type="gemma3",
        architectures=["Gemma3ForConditionalGeneration"],
        boi_token_index=tok.boi_token_id,
        eoi_token_index=tok.eoi_token_id,
        image_token_index=tok.image_token_id,
    )
    proc = Gemma3SGLangImageProcessor(cfg, args, hf, "default")
    test_case.addCleanup(proc.shutdown)
    return proc


class _Config:
    def __init__(self, **values):
        self._values = dict(values)
        for key, value in values.items():
            setattr(self, key, value)

    def to_dict(self):
        return {
            k: (v.to_dict() if isinstance(v, _Config) else v)
            for k, v in self._values.items()
        }


def _publish_args(
    *,
    cache_mb: int = 0,
    admission: str = ADMIT_ON_REUSE,
    mm_process_config: dict | None = None,
    trust_mm_content_hashes: bool = False,
    tokenizer_worker_num: int = 1,
    mm_feature_transport: str = "cpu",
) -> ServerArgs:
    args = ServerArgs(
        model_path="dummy",
        image_processor_backend="pil",
        mm_process_config=mm_process_config or {},
        mm_preprocess_cache_size_mb=cache_mb,
        mm_preprocess_cache_admission=admission,
        mm_processor_worker_num=1,
        trust_mm_content_hashes=trust_mm_content_hashes,
        tokenizer_worker_num=tokenizer_worker_num,
        mm_feature_transport=mm_feature_transport,
    )
    publish(args, role="tokenizer")
    return args


def _assert_outputs_bit_exact(test_case: unittest.TestCase, actual, expected) -> None:
    test_case.assertEqual(actual.input_ids, expected.input_ids)
    test_case.assertEqual(len(actual.mm_items), len(expected.mm_items))
    for item, want in zip(actual.mm_items, expected.mm_items):
        test_case.assertEqual(
            (item.modality, item.offsets, item.feature.dtype, item.feature.shape),
            (want.modality, want.offsets, want.feature.dtype, want.feature.shape),
        )
        test_case.assertTrue(torch.equal(item.feature, want.feature))
        test_case.assertEqual(
            set(item.model_specific_data), set(want.model_specific_data)
        )
        for key, want_val in want.model_specific_data.items():
            got_val = item.model_specific_data[key]
            if isinstance(want_val, torch.Tensor):
                test_case.assertTrue(torch.equal(got_val, want_val), key)
            else:
                test_case.assertEqual(got_val, want_val, key)
    for attr in ("mrope_positions", "mrope_position_delta"):
        want_val, got_val = getattr(expected, attr), getattr(actual, attr)
        if want_val is None:
            test_case.assertIsNone(got_val)
        else:
            test_case.assertTrue(torch.equal(got_val, want_val))


def _assert_cache_detached(test_case: unittest.TestCase, cache) -> None:
    for entry in cache._entries.values():
        for item in entry.value.items:
            _assert_detached_cpu_storage(
                test_case, (item.feature, item.model_specific_data)
            )


def _assert_detached_cpu_storage(test_case: unittest.TestCase, value) -> None:
    if isinstance(value, torch.Tensor):
        test_case.assertEqual(
            (value.device.type, value.untyped_storage().nbytes()), ("cpu", value.nbytes)
        )
    elif isinstance(value, (dict, list, tuple)):
        for child in value.values() if isinstance(value, dict) else value:
            _assert_detached_cpu_storage(test_case, child)


def _fake_artifact(
    tag: str,
    feature: torch.Tensor,
    *,
    msd: dict | None = None,
    retain: bool = False,
    decode_fallback: bool = False,
    cacheable: bool = True,
):
    key = "sha256:" + tag * 64
    return build_image_artifact(
        MediaArtifactInput(
            key,
            key,
            Modality.IMAGE,
            None,
            retain=retain,
            decode_fallback=decode_fallback,
        ),
        [(feature, msd or {}, 1)],
        max_cache_size_bytes=1024 * 1024,
        cacheable=cacheable,
    )


def _build_gemma4_processor(
    test_case: unittest.TestCase,
    *,
    cache_mb: int = 64,
    admission: str = ADMIT_ALL,
    mm_feature_transport: str = "cpu",
) -> Gemma4SGLangProcessor:
    args = _publish_args(
        cache_mb=cache_mb,
        admission=admission,
        mm_feature_transport=mm_feature_transport,
    )
    tok = _make_tokenizer(
        "<|image> <image|> <|image|> <|video|> <|audio|> <|audio> <audio|>".split()
    )
    _bind_tok(
        tok,
        {
            "boi_token": "<|image>",
            "eoi_token": "<image|>",
            "image_token": "<|image|>",
            "video_token": "<|video|>",
            "boa_token": "<|audio>",
            "eoa_token": "<audio|>",
            "audio_token": "<|audio|>",
        },
        ("boi_token", "eoi_token", "image_token", "video_token", "audio_token"),
    )
    hf = transformers.Gemma4Processor(
        image_processor=transformers.Gemma4ImageProcessor(),
        tokenizer=tok,
        feature_extractor=transformers.Gemma4AudioFeatureExtractor(),
        video_processor=transformers.Gemma4VideoProcessor(),
    )
    cfg = _Config(
        model_type="gemma4",
        architectures=["Gemma4ForConditionalGeneration"],
        boi_token_id=tok.boi_token_id,
        eoi_token_id=tok.eoi_token_id,
        image_token_id=tok.image_token_id,
        video_token_id=tok.video_token_id,
        audio_token_id=tok.audio_token_id,
    )
    proc = Gemma4SGLangProcessor(
        cfg, args, hf, "default", skip_mm_pool=(mm_feature_transport != "cpu")
    )
    test_case.addCleanup(proc.shutdown)
    return proc


class TestGlm4vPreprocessCache(_CacheTestCase):
    def _build_glm(
        self,
        *,
        variant: str,
        cache_mb: int,
        admission: str = ADMIT_ON_REUSE,
        use_mrope: bool = False,
        mm_process_config: dict | None = None,
    ) -> Glm4vImageProcessor:
        args = _publish_args(
            cache_mb=cache_mb,
            admission=admission,
            mm_process_config=mm_process_config,
        )
        tokenizer = _make_tokenizer(
            "<|image|> <|video|> <|begin_of_image|> <|end_of_image|> <|begin_of_video|> <|end_of_video|>".split()
        )
        if variant == "glm5_next":
            hf_processor = transformers.Glm5NextProcessor(
                image_processor=transformers.Glm5NextImageProcessor(),
                tokenizer=tokenizer,
                video_processor=transformers.Glm5NextVideoProcessor(),
            )
            model_type = "glm5_next"
        else:
            hf_processor = transformers.Glm4vProcessor(
                image_processor=transformers.Glm4vImageProcessor(),
                tokenizer=tokenizer,
                video_processor=transformers.Glm4vVideoProcessor(),
            )
            model_type = "glm4v"
        config = _Config(
            model_type=model_type,
            architectures=["Glm4vForConditionalGeneration"],
            image_token_id=tokenizer.convert_tokens_to_ids("<|image|>"),
            video_token_id=tokenizer.convert_tokens_to_ids("<|video|>"),
            image_start_token_id=tokenizer.convert_tokens_to_ids("<|begin_of_image|>"),
            image_end_token_id=tokenizer.convert_tokens_to_ids("<|end_of_image|>"),
            video_start_token_id=tokenizer.convert_tokens_to_ids("<|begin_of_video|>"),
            video_end_token_id=tokenizer.convert_tokens_to_ids("<|end_of_video|>"),
            vision_config=_Config(spatial_merge_size=2),
            rope_scaling={"mrope_section": [8, 12, 12]} if use_mrope else None,
            rope_parameters=None,
        )
        processor = Glm4vImageProcessor(config, args, hf_processor, "default")
        self.addCleanup(processor.shutdown)
        return processor

    def test_glm4v_and_glm5_next_conversation_bit_exact_and_reuse_admission(self):
        img_a, img_b, img_c = (
            _png_bytes(112, 84, 1),
            _png_bytes(140, 112, 2),
            _png_bytes(84, 168, 3),
        )
        img_tok = "<|begin_of_image|><|image|><|end_of_image|>"

        for variant, use_mrope in (("glm4v", True), ("glm5_next", False)):
            with self.subTest(variant=variant, use_mrope=use_mrope):
                uncached = self._build_glm(
                    variant=variant, cache_mb=0, use_mrope=use_mrope
                )
                cached = self._build_glm(
                    variant=variant, cache_mb=64, use_mrope=use_mrope
                )
                uncached.bind_model_dtype(torch.bfloat16)
                cached.bind_model_dtype(torch.bfloat16)

                call_counts: list[int] = []
                orig_preprocess = cached._processor.image_processor.preprocess

                def counted_preprocess(*args, **kwargs):
                    imgs = kwargs.get("images", args[0] if args else [])
                    call_counts.append(len(imgs))
                    return orig_preprocess(*args, **kwargs)

                turns = [
                    ([img_a], f"describe {img_tok}", [1], 0),
                    ([img_a, img_b], f"describe {img_tok} then {img_tok}", [2], 2),
                    (
                        [img_a, img_b, img_c],
                        f"describe {img_tok} then {img_tok} and {img_tok}",
                        [1],
                        3,
                    ),
                    (
                        [img_a, img_b, img_c],
                        f"compare {img_tok} and {img_tok} then {img_tok}",
                        [],
                        3,
                    ),
                ]
                identities: dict[bytes, bytes] = {}
                prev_output = None

                with patch.object(
                    cached._processor.image_processor,
                    "preprocess",
                    side_effect=counted_preprocess,
                ):
                    for images, prompt, want_calls, want_entries in turns:
                        call_counts.clear()
                        want = _run(
                            uncached.process_mm_data_async(images, prompt, _NO_VIDEO)
                        )
                        got = _run(
                            cached.process_mm_data_async(images, prompt, _NO_VIDEO)
                        )
                        _assert_outputs_bit_exact(self, got, want)
                        self.assertEqual(
                            (call_counts, len(cached.mm_preprocess_cache)),
                            (want_calls, want_entries),
                        )
                        for raw, item in zip(images, got.mm_items):
                            self.assertIsNotNone(item.identity)
                            self.assertIsNotNone(item.pad_value)
                            self.assertEqual(
                                identities.setdefault(raw, item.identity), item.identity
                            )
                            self.assertEqual(item.feature.dtype, torch.bfloat16)
                        prev_output = got

                # cache hit reuses cached CPU tensor storage directly without copies
                hit_output = _run(
                    cached.process_mm_data_async(turns[-1][0], turns[-1][1], _NO_VIDEO)
                )
                for prev_item, hit_item in zip(
                    prev_output.mm_items, hit_output.mm_items
                ):
                    self.assertEqual(
                        prev_item.feature.data_ptr(), hit_item.feature.data_ptr()
                    )
                _assert_cache_detached(self, cached.mm_preprocess_cache)

    def test_glm4v_pretokenized_prompt_and_dtype_refresh(self):
        img_a = _png_bytes(112, 84, 7)
        img_tok = "<|begin_of_image|><|image|><|end_of_image|>"
        uncached = self._build_glm(variant="glm4v", cache_mb=0)
        cached = self._build_glm(variant="glm4v", cache_mb=64, admission=ADMIT_ALL)
        prompt_ids = uncached._encode_image_prompt(f"describe {img_tok} click")

        req = _NO_VIDEO
        want = _run(uncached.process_mm_data_async([img_a], prompt_ids, req))
        got = _run(cached.process_mm_data_async([img_a], prompt_ids, req))
        _assert_outputs_bit_exact(self, got, want)
        self.assertEqual(len(cached.mm_preprocess_cache), 1)

        fp_fp32 = cached.processor_fingerprint
        cached.bind_model_dtype(torch.bfloat16)
        self.assertNotEqual(cached.processor_fingerprint, fp_fp32)
        self.assertEqual(len(cached.mm_preprocess_cache), 0)

        # mismatched placeholder count must raise ValueError without admitting into cache
        img_unused = _png_bytes(112, 84, 8)
        with patch.object(
            cached._processor.image_processor,
            "preprocess",
            side_effect=AssertionError("invalid prompt must not preprocess/admit"),
        ):
            for bad in (
                "describe screen",
                uncached._encode_image_prompt("describe screen"),
            ):
                with self.assertRaisesRegex(ValueError, "no <|image|> placeholder"):
                    _run(cached.process_mm_data_async([img_unused], bad, _NO_VIDEO))
        self.assertEqual(len(cached.mm_preprocess_cache), 0)

        # unmatched video markers with image-only inputs must be rejected, not left in ids
        mixed_str = (
            f"describe {img_tok} and <|begin_of_video|><|video|><|end_of_video|>"
        )
        for bad_prompt in (mixed_str, uncached._encode_image_prompt(mixed_str)):
            with self.subTest(prompt_type=type(bad_prompt).__name__):
                with self.assertRaises(ValueError):
                    _run(cached.process_mm_data_async([img_a], bad_prompt, _NO_VIDEO))


class TestMiniMaxM3PreprocessCache(_CacheTestCase):
    def _build_minimax(
        self,
        *,
        m31: bool,
        cache_mb: int,
        admission: str = ADMIT_ON_REUSE,
        mm_process_config: dict | None = None,
        feature_dtype: torch.dtype = torch.bfloat16,
    ) -> MiniMaxM3VLProcessor:
        args = _publish_args(
            cache_mb=cache_mb,
            admission=admission,
            mm_process_config=mm_process_config,
        )
        tokenizer = _make_tokenizer(
            [
                "]<]image[>[",
                "]<]video[>[",
                "]<]start of image[>[",
                "]<]end of image[>[",
            ],
            # real MiniMax-M3 tokenizer has no pad_token (tokenizer_padding = False)
            with_pad_token=False,
        )
        image_processor = (
            MiniMaxM31ImageProcessor(max_size=(672, 672))
            if m31
            else transformers.MiniMaxM3VLImageProcessor()
        )
        hf_processor = transformers.MiniMaxM3VLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=transformers.MiniMaxM3VLVideoProcessor(),
        )
        config = _Config(
            model_type="minimax_m3_vl",
            architectures=["MiniMaxM3SparseForConditionalGeneration"],
            vision_config=_Config(spatial_merge_size=2),
        )
        processor = MiniMaxM3VLProcessor(config, args, hf_processor, "default")
        processor.feature_dtype = feature_dtype
        processor._refresh_processor_fingerprint()
        self.addCleanup(processor.shutdown)
        return processor

    def _run_mm(self, proc, images, prompt):
        return _run(proc.process_mm_data_async(images, None, prompt, _NO_VIDEO))

    def test_minimax_m3_and_m31_bit_exact_text_and_tokenized_prompts(self):
        img_a, img_b = _png_bytes(320, 224, 11), _png_bytes(448, 280, 12)
        img_tok = "]<]image[>["

        for m31 in (False, True):
            with self.subTest(m31=m31):
                uncached = self._build_minimax(m31=m31, cache_mb=0)
                cached = self._build_minimax(m31=m31, cache_mb=64)

                # Turn 1 (single image): reuse admission retains 0 entries
                prompt1 = f"describe {img_tok}"
                want1 = self._run_mm(uncached, [img_a], prompt1)
                got1 = self._run_mm(cached, [img_a], prompt1)
                _assert_outputs_bit_exact(self, got1, want1)
                self.assertEqual(len(cached.mm_preprocess_cache), 0)

                # Turn 2 (resend img_a + new img_b): both admitted
                prompt2 = f"describe {img_tok} then {img_tok}"
                want2 = self._run_mm(uncached, [img_a, img_b], prompt2)
                got2 = self._run_mm(cached, [img_a, img_b], prompt2)
                _assert_outputs_bit_exact(self, got2, want2)
                self.assertEqual(len(cached.mm_preprocess_cache), 2)

                # Turn 3 (cache hit on tokenized list[int] prompt AND already-expanded prompt)
                prompt2_ids = uncached._tokenizer.encode(prompt2)
                with patch.object(
                    cached._processor,
                    "image_processor",
                    side_effect=AssertionError(
                        "cache hit must not call image_processor"
                    ),
                ):
                    got3_ids = self._run_mm(cached, [img_a, img_b], prompt2_ids)
                    got3_expanded = self._run_mm(
                        cached, [img_a, img_b], list(got3_ids.input_ids)
                    )

                want3_ids = self._run_mm(uncached, [img_a, img_b], prompt2_ids)
                _assert_outputs_bit_exact(self, got3_ids, want3_ids)
                _assert_outputs_bit_exact(self, got3_expanded, want3_ids)
                for prev_item, hit_item in zip(got2.mm_items, got3_ids.mm_items):
                    self.assertEqual(
                        (prev_item.identity, prev_item.feature.data_ptr()),
                        (hit_item.identity, hit_item.feature.data_ptr()),
                    )

    def test_minimax_m3_per_item_max_long_side_pixel_key_isolation(self):
        raw, img_tok = _png_bytes(640, 448, 21), "]<]image[>["
        uncached = self._build_minimax(m31=True, cache_mb=0)
        cached = self._build_minimax(m31=True, cache_mb=64, admission=ADMIT_ALL)
        prompt = f"describe {img_tok} then {img_tok} and {img_tok}"
        images = [
            ImageData(url=raw, max_long_side_pixel=252),
            ImageData(url=raw, max_long_side_pixel=448),
            ImageData(url=raw),
        ]
        want = self._run_mm(uncached, images, prompt)
        got_miss = self._run_mm(cached, images, prompt)
        got_hit = self._run_mm(cached, images, prompt)

        _assert_outputs_bit_exact(self, got_miss, want)
        _assert_outputs_bit_exact(self, got_hit, want)
        self.assertEqual(len(cached.mm_preprocess_cache), 3)
        self.assertEqual(len({item.identity for item in got_hit.mm_items}), 3)
        self.assertEqual(
            [item.identity for item in got_miss.mm_items],
            [item.identity for item in got_hit.mm_items],
        )

        # invalid max_long_side_pixel must still raise ValueError
        with self.assertRaises(ValueError):
            self._run_mm(
                cached,
                [ImageData(url=raw, max_long_side_pixel=0)],
                f"describe {img_tok}",
            )

    def test_minimax_m3_rejects_unmatched_video_markers_and_honors_worker_limit(self):
        img_a, img_b = _png_bytes(320, 224, 23), _png_bytes(320, 224, 24)
        img_tok, vid_tok = "]<]image[>[", "]<]video[>["
        cached = self._build_minimax(m31=False, cache_mb=64, admission=ADMIT_ALL)
        mixed_str = f"describe {img_tok} and {vid_tok}"
        for bad_prompt in (mixed_str, cached._tokenizer.encode(mixed_str)):
            with self.subTest(prompt_type=type(bad_prompt).__name__):
                with self.assertRaises(ValueError):
                    self._run_mm(cached, [img_a], bad_prompt)

        # with mm_processor_worker_num=1, concurrent misses must not overlap on io threads
        self.assertIsNone(cached.mm_processor_executor)
        lock, active, max_active = threading.Lock(), 0, 0
        orig_preprocess = cached._processor.image_processor.preprocess

        def tracked_preprocess(*args, **kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.03)
                return orig_preprocess(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        async def run_two():
            return await asyncio.gather(
                cached.process_mm_data_async(
                    [img_a], None, f"describe {img_tok}", _NO_VIDEO
                ),
                cached.process_mm_data_async(
                    [img_b], None, f"describe {img_tok}", _NO_VIDEO
                ),
            )

        with patch.object(
            cached._processor.image_processor,
            "preprocess",
            side_effect=tracked_preprocess,
        ):
            outs = _run(run_two())
        self.assertEqual((len(outs), max_active), (2, 1))


class TestGenericBaseProcessorImageCache(_CacheTestCase):
    def _init_proc(self, cls, cfg, hf, cache_mb: int):
        args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
        proc = cls(cfg, args, hf, "default")
        self.addCleanup(proc.shutdown)
        return proc

    def _assert_pretokenized_framed_parity(
        self,
        uncached: BaseMultimodalProcessor,
        cached: BaseMultimodalProcessor,
        img: bytes,
        prompt: str,
        framed_tokens: tuple[str, ...],
        call_fn=None,
    ):
        call_fn = call_fn or (
            lambda p, imgs, text: p.process_mm_data_async(imgs, text, _NO_VIDEO)
        )
        prompt_ids = uncached._tokenizer.encode(prompt, add_special_tokens=False)
        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            want = _run(call_fn(uncached, [img], prompt_ids))
            got_miss = _run(call_fn(cached, [img], prompt_ids))
            with patch.object(
                cached._processor,
                "_process_images",
                side_effect=AssertionError("cache hit must not call _process_images"),
            ):
                got_hit = _run(call_fn(cached, [img], prompt_ids))
        for tok in framed_tokens:
            self.assertIn(
                uncached._tokenizer.convert_tokens_to_ids(tok), want.input_ids
            )
        self.assertEqual(
            (len(got_miss.mm_items), len(got_miss.mm_items[0].offsets)), (1, 1)
        )
        _assert_outputs_bit_exact(self, got_miss, want)
        _assert_outputs_bit_exact(self, got_hit, want)

    def _run_generic_parity(
        self,
        *,
        uncached: BaseMultimodalProcessor,
        cached: BaseMultimodalProcessor,
        images: list[bytes],
        prompt: str,
        call_fn=None,
    ):
        call_fn = call_fn or (
            lambda p, imgs, text: p.process_mm_data_async(imgs, text, _NO_VIDEO)
        )
        want = _run(call_fn(uncached, images, prompt))
        got_miss = _run(call_fn(cached, images, prompt))
        _assert_outputs_bit_exact(self, got_miss, want)
        self.assertEqual(len(cached.mm_preprocess_cache), len(images))

        with patch.object(
            cached._processor,
            "_process_images",
            side_effect=AssertionError("cache hit must not call _process_images"),
        ):
            got_hit = _run(call_fn(cached, images, prompt))

        _assert_outputs_bit_exact(self, got_hit, want)
        self.assertEqual(
            [item.identity for item in got_miss.mm_items],
            [item.identity for item in got_hit.mm_items],
        )
        for item in got_hit.mm_items:
            self.assertIsNotNone(item.identity)
            self.assertIsNotNone(item.pad_value)
        _assert_cache_detached(self, cached.mm_preprocess_cache)
        return got_miss, got_hit

    def test_gemma3_default_and_pan_and_scan_bit_exact(self):
        img1, img2 = _png_bytes(448, 224, 31), _png_bytes(224, 448, 32)
        for do_pan_and_scan in (False, True):
            with self.subTest(do_pan_and_scan=do_pan_and_scan):
                self._run_generic_parity(
                    uncached=_build_gemma3_processor(
                        self,
                        cache_mb=0,
                        admission=ADMIT_ALL,
                        do_pan_and_scan=do_pan_and_scan,
                    ),
                    cached=_build_gemma3_processor(
                        self,
                        cache_mb=64,
                        admission=ADMIT_ALL,
                        do_pan_and_scan=do_pan_and_scan,
                    ),
                    images=[img1, img2],
                    prompt="describe <start_of_image> and <start_of_image> click",
                )

    def test_gemma4_with_image_position_ids_bit_exact(self):
        img1, img2 = _png_bytes(320, 240, 41), _png_bytes(240, 360, 42)
        got_miss, _ = self._run_generic_parity(
            uncached=_build_gemma4_processor(self, cache_mb=0, admission=ADMIT_ALL),
            cached=_build_gemma4_processor(self, cache_mb=64, admission=ADMIT_ALL),
            images=[img1, img2],
            prompt="describe <|image|> and <|image|> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                image_data=imgs, audio_data=None, input_text=text, request_obj=_NO_VIDEO
            ),
        )
        self.assertIn("image_position_ids", got_miss.mm_items[0].model_specific_data)

    def test_cohere2_vision_multitile_bit_exact(self):
        img1, img2 = _png_bytes(1200, 800, 51), _png_bytes(500, 1400, 52)

        def build(cache_mb):
            tok = _make_tokenizer(
                "<|START_OF_IMG|> <|END_OF_IMG|> <|IMG_PATCH|> <|IMG_LINE_BREAK|>".split()
            )
            _bind_tok(
                tok,
                {
                    "boi_token": "<|START_OF_IMG|>",
                    "eoi_token": "<|END_OF_IMG|>",
                    "image_token": "<|IMG_PATCH|>",
                    "img_line_break_token": "<|IMG_LINE_BREAK|>",
                },
                ("image_token",),
            )
            hf = transformers.Cohere2VisionProcessor(
                image_processor=transformers.Cohere2VisionImageProcessor(),
                tokenizer=tok,
                patch_size=2,
            )
            cfg = _Config(
                model_type="cohere2_vision",
                architectures=["Cohere2VisionForConditionalGeneration"],
            )
            return self._init_proc(Cohere2VisionSGLangImageProcessor, cfg, hf, cache_mb)

        uncached, cached = build(0), build(64)
        got_miss, _ = self._run_generic_parity(
            uncached=uncached,
            cached=cached,
            images=[img1, img2],
            prompt="describe <|IMG_PATCH|> and <|IMG_PATCH|> click",
        )
        self.assertEqual(len(got_miss.mm_items), 11)
        self.assertEqual(len({item.identity for item in got_miss.mm_items}), 11)
        self._assert_pretokenized_framed_parity(
            uncached,
            cached,
            _png_bytes(224, 224, 53),
            "describe <|IMG_PATCH|> click",
            ("<|START_OF_IMG|>", "<|IMG_LINE_BREAK|>", "<|END_OF_IMG|>"),
        )

    def test_mllama4_multitile_bit_exact(self):
        img1, img2 = _png_bytes(1200, 800, 61), _png_bytes(500, 1400, 62)

        def build(cache_mb):
            tok = _make_tokenizer(
                "<|image|> <|image_start|> <|image_end|> <|patch|> <|tile_x_separator|> <|tile_y_separator|>".split()
            )
            hf = transformers.Llama4Processor(
                image_processor=transformers.Llama4ImageProcessor(),
                tokenizer=tok,
                patch_size=14,
                pixel_shuffle_ratio=0.5,
            )
            cfg = _Config(
                model_type="llama4",
                architectures=["Llama4ForConditionalGeneration"],
                boi_token_index=tok.convert_tokens_to_ids("<|image_start|>"),
                eoi_token_index=tok.convert_tokens_to_ids("<|image_end|>"),
                image_token_index=tok.convert_tokens_to_ids("<|patch|>"),
            )
            return self._init_proc(Mllama4ImageProcessor, cfg, hf, cache_mb)

        got_miss, _ = self._run_generic_parity(
            uncached=build(0),
            cached=build(64),
            images=[img1, img2],
            prompt="describe <|image|> and <|image|> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(imgs, text),
        )
        self.assertEqual(len(got_miss.mm_items), 24)
        self.assertEqual(len({item.identity for item in got_miss.mm_items}), 24)

    def test_pixtral_unpadded_multi_row_offsets_bit_exact(self):
        img1, img2 = _png_bytes(1200, 800, 71), _png_bytes(500, 1400, 72)

        def build(cache_mb):
            tok = _make_tokenizer(["[IMG]", "[IMG_BREAK]", "[IMG_END]", "<pad>"])
            hf = transformers.PixtralProcessor(
                image_processor=transformers.PixtralImageProcessor(),
                tokenizer=tok,
                patch_size=16,
                spatial_merge_size=1,
            )
            cfg = _Config(
                model_type="pixtral",
                architectures=["PixtralForConditionalGeneration"],
                image_token_index=tok.convert_tokens_to_ids("[IMG]"),
                vision_config=_Config(
                    image_size=1024, patch_size=16, spatial_merge_size=1
                ),
            )
            return self._init_proc(PixtralProcessor, cfg, hf, cache_mb)

        uncached, cached = build(0), build(64)
        got_miss, _ = self._run_generic_parity(
            uncached=uncached,
            cached=cached,
            images=[img1, img2],
            prompt="describe [IMG] and [IMG] click",
        )
        self.assertEqual(len(got_miss.mm_items), 2)
        self.assertEqual(tuple(got_miss.mm_items[0].feature.shape), (1, 3, 688, 1024))
        self.assertEqual(tuple(got_miss.mm_items[1].feature.shape), (1, 3, 1024, 368))
        self.assertGreater(len(got_miss.mm_items[0].offsets), 1)
        # 1-row image emits [IMG]*W[IMG_END]: pre-tokenized list[int] must keep [IMG_END]
        self._assert_pretokenized_framed_parity(
            uncached,
            cached,
            _png_bytes(64, 16, 73),
            "describe [IMG] click",
            ("[IMG_END]",),
        )

    def test_lfm2_vl_naflex_multitile_bit_exact(self):
        img1, img2 = _png_bytes(1200, 800, 81), _png_bytes(500, 1400, 82)

        def build(cache_mb):
            specials = [
                "<image>",
                "<|image_start|>",
                "<|image_end|>",
                "<|img_thumbnail|>",
            ] + [f"<|img_row_{r}_col_{c}|>" for r in range(1, 10) for c in range(1, 10)]
            tok = _make_tokenizer(specials)
            hf = transformers.Lfm2VlProcessor(
                image_processor=transformers.Lfm2VlImageProcessor(), tokenizer=tok
            )
            cfg = _Config(
                model_type="lfm2_vl",
                architectures=["Lfm2VlForConditionalGeneration"],
                image_token_id=tok.convert_tokens_to_ids("<image>"),
            )
            return self._init_proc(Lfm2VlImageProcessor, cfg, hf, cache_mb)

        uncached, cached = build(0), build(64)
        lfm_call = lambda p, imgs, text: p.process_mm_data_async(
            imgs, None, text, _NO_VIDEO
        )
        got_miss, _ = self._run_generic_parity(
            uncached=uncached,
            cached=cached,
            images=[img1, img2],
            prompt="describe <image> and <image> click",
            call_fn=lfm_call,
        )
        self.assertEqual(len(got_miss.mm_items), 11)
        self.assertIn("pixel_attention_mask", got_miss.mm_items[0].model_specific_data)
        self.assertIn("spatial_shapes", got_miss.mm_items[0].model_specific_data)
        # 224x224 single-tile emits <|image_start|><image>*N<|image_end|>: keep framing
        self._assert_pretokenized_framed_parity(
            uncached,
            cached,
            _png_bytes(224, 224, 83),
            "describe <image> click",
            ("<|image_start|>", "<|image_end|>"),
            call_fn=lfm_call,
        )

    def test_lfm3_vl_dynamic_resolution_bit_exact(self):
        img1, img2 = _png_bytes(168, 112, 91), _png_bytes(112, 224, 92)

        def build(cache_mb):
            tok = _make_tokenizer(["<|image|>", "<|video|>"])
            _bind_tok(
                tok,
                {"image_token": "<|image|>", "video_token": "<|video|>"},
                ("image_token", "video_token"),
            )
            hf = transformers.Qwen2VLProcessor(
                image_processor=transformers.Qwen2VLImageProcessor(),
                tokenizer=tok,
                video_processor=transformers.Qwen2VLVideoProcessor(),
            )
            _bind_tok(hf, {"image_token": "<|image|>", "video_token": "<|video|>"})
            hf.image_token_id, hf.video_token_id = (
                tok.image_token_id,
                tok.video_token_id,
            )
            cfg = _Config(
                model_type="lfm3_vl",
                architectures=["Lfm3VlForConditionalGeneration"],
                image_token_id=tok.image_token_id,
                video_token_id=tok.video_token_id,
            )
            return self._init_proc(Lfm3VlImageProcessor, cfg, hf, cache_mb)

        cached_proc = build(64)
        self._run_generic_parity(
            uncached=build(0),
            cached=cached_proc,
            images=[img1, img2],
            prompt="describe <|image|> and <|image|> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                imgs, None, text, _NO_VIDEO
            ),
        )
        # adjacent bare placeholders merge into one token run; artifacts split it cleanly
        adjacent = _run(
            cached_proc.process_mm_data_async(
                [img1, img2], None, "describe <|image|><|image|> click", _NO_VIDEO
            )
        )
        self.assertEqual(len(adjacent.mm_items), 2)
        self.assertEqual(
            adjacent.mm_items[0].offsets[0][1] + 1, adjacent.mm_items[1].offsets[0][0]
        )


class TestGenericPreprocessCacheSafetyAndOomGates(_CacheTestCase):
    def _build_gemma3(self, **kwargs) -> Gemma3SGLangImageProcessor:
        return _build_gemma3_processor(self, **kwargs)

    def _run_gemma3(self, proc, images, prompt: str = "describe <start_of_image>"):
        return _run(proc.process_mm_data_async(images, prompt, _NO_VIDEO))

    def test_zero_retention_for_unique_single_turn_images_under_reuse_admission(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ON_REUSE)
        for seed in range(5):
            self._run_gemma3(proc, [_png_bytes(112, 112, 100 + seed)])
        stats = proc.mm_preprocess_cache.stats()
        self.assertEqual(
            (stats["entries"], stats["size_bytes"], stats["declined"]), (0, 0, 5)
        )

    def test_budget_is_split_across_tokenizer_workers_and_strictly_bounded(self):
        proc = self._build_gemma3(
            cache_mb=8, admission=ADMIT_ALL, tokenizer_worker_num=4
        )
        worker_budget = 2 * 1024 * 1024
        self.assertEqual(proc.mm_preprocess_cache.max_size_bytes, worker_budget)
        for seed in range(6):
            self._run_gemma3(proc, [_png_bytes(224, 224, 200 + seed)])
        stats = proc.mm_preprocess_cache.stats()
        self.assertLessEqual(stats["size_bytes"], worker_budget)
        self.assertGreater(stats["evictions"], 0)

    def test_key_sensitivity_to_bytes_kwargs_and_processor_config(self):
        proc_a = self._build_gemma3(
            cache_mb=64, admission=ADMIT_ALL, image_seq_length=4
        )
        proc_b = self._build_gemma3(
            cache_mb=64, admission=ADMIT_ALL, image_seq_length=8
        )
        proc_c = self._build_gemma3(
            cache_mb=64, admission=ADMIT_ALL, image_seq_length=4, do_pan_and_scan=True
        )
        self.assertNotEqual(proc_a.processor_fingerprint, proc_b.processor_fingerprint)
        self.assertNotEqual(proc_a.processor_fingerprint, proc_c.processor_fingerprint)

        raw_1, raw_2 = _png_bytes(112, 112, 301), _png_bytes(112, 112, 302)
        outs = [
            self._run_gemma3(proc_a, [ImageData(url=raw_1, detail="low")]),
            self._run_gemma3(proc_a, [ImageData(url=raw_1, detail="high")]),
            self._run_gemma3(proc_a, [ImageData(url=raw_2, detail="low")]),
        ]
        self.assertEqual(len(proc_a.mm_preprocess_cache), 3)
        self.assertEqual(len({o.mm_items[0].identity for o in outs}), 3)

    def test_device_feature_never_stored_in_cache_and_zero_d2h_when_unretained(self):
        device_tensor = torch.empty((4, 4), device="meta")
        host_tensor = torch.ones((4, 4), dtype=torch.float32)
        grid = {"grid": torch.tensor([[1, 2, 2]])}

        with patch(
            "sglang.srt.multimodal.media_artifacts.base.copy_to_host",
            side_effect=AssertionError("unretained miss must not copy D2H"),
        ):
            unretained = _fake_artifact("a", device_tensor, msd=grid, retain=False)
        self.assertIsNone(unretained.cache_value())

        with patch(
            "sglang.srt.multimodal.media_artifacts.base.copy_to_host",
            return_value=host_tensor,
        ) as mock_copy:
            retained = _fake_artifact("a", device_tensor, msd=grid, retain=True)
        mock_copy.assert_called_once()
        # request still receives device tensor; cache stores only CPU host copy
        self.assertEqual(retained.feature.device.type, "meta")
        cached = retained.cache_value()
        self.assertIsNotNone(cached)
        self.assertEqual(cached.feature.device.type, "cpu")
        cache = MultimodalPreprocessCache(
            max_size_bytes=1024 * 1024, admission=ADMIT_ALL
        )
        self.assertFalse(cache.put("raw-device", retained))
        self.assertTrue(cache.put("host-copy", cached))

    def test_gemma4_partial_hit_mixes_cpu_hit_and_device_miss_under_cuda_ipc(self):
        # warm image A into the CPU cache, then submit same-resolution [A, B]
        # under cuda_ipc where fresh miss B keeps device pixel_values and
        # device image_position_ids while hit A serves CPU tensors from cache
        img_a = _png_bytes(320, 240, 410)
        img_b = _png_bytes(320, 240, 411)
        uncached = _build_gemma4_processor(self, cache_mb=0, admission=ADMIT_ALL)
        want = asyncio.run(
            uncached.process_mm_data_async(
                image_data=[img_a, img_b],
                audio_data=None,
                input_text="describe <|image|> and <|image|> click",
                request_obj=_NO_VIDEO,
            )
        )
        cached = _build_gemma4_processor(
            self, cache_mb=64, admission=ADMIT_ALL, mm_feature_transport="cuda_ipc"
        )
        self.assertTrue(cached.keep_mm_features_on_device)
        self.assertTrue(cached._feature_transport.use_cuda_ipc)

        host_by_device_id: dict[int, torch.Tensor] = {}
        wrapped_device_ids: list[int] = []
        miss_batch_sizes: list[int] = []
        orig_process_images = cached._processor._process_images

        def device_process_images(images, **kwargs):
            miss_batch_sizes.append(len(images))
            processed, replacements = orig_process_images(images, **kwargs)
            for key in ("pixel_values", "image_position_ids"):
                tensor = processed.get(key)
                if isinstance(tensor, torch.Tensor):
                    meta = torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
                    host_by_device_id[id(meta)] = tensor.clone()
                    processed[key] = meta
            return processed, replacements

        def fake_copy_to_host(tensor: torch.Tensor) -> torch.Tensor:
            return (
                tensor if tensor.device.type == "cpu" else host_by_device_id[id(tensor)]
            )

        def fake_prepare_for_transport(mm_items):
            for item in mm_items:
                if (
                    isinstance(item.feature, torch.Tensor)
                    and item.feature.device.type != "cpu"
                ):
                    wrapped_device_ids.append(id(item.feature))
            return mm_items

        with (
            patch.object(
                cached, "_inline_base_gpu_context", side_effect=contextlib.nullcontext
            ),
            patch.object(
                cached,
                "_prepare_mm_items_for_transport",
                side_effect=fake_prepare_for_transport,
            ),
            patch.object(
                cached._processor, "_process_images", side_effect=device_process_images
            ),
            patch(
                "sglang.srt.multimodal.media_artifacts.base.copy_to_host",
                side_effect=fake_copy_to_host,
            ),
        ):
            warm = _run(
                cached.process_mm_data_async(
                    image_data=[img_a],
                    audio_data=None,
                    input_text="describe <|image|>",
                    request_obj=_NO_VIDEO,
                )
            )
            self.assertEqual(miss_batch_sizes, [1])
            self.assertEqual(len(cached.mm_preprocess_cache), 1)
            self.assertEqual(warm.mm_items[0].feature.device.type, "meta")
            self.assertEqual(len(wrapped_device_ids), 1)

            miss_batch_sizes.clear()
            wrapped_device_ids.clear()
            partial = _run(
                cached.process_mm_data_async(
                    image_data=[img_a, img_b],
                    audio_data=None,
                    input_text="describe <|image|> and <|image|> click",
                    request_obj=_NO_VIDEO,
                )
            )

        # only B missed; A served CPU tensors from cache while B stayed on device
        self.assertEqual(miss_batch_sizes, [1])
        self.assertEqual(len(cached.mm_preprocess_cache), 2)
        self.assertEqual(partial.input_ids, want.input_ids)
        self.assertEqual(
            [i.offsets for i in partial.mm_items], [i.offsets for i in want.mm_items]
        )
        hit_item, miss_item = partial.mm_items
        for t in (
            hit_item.feature,
            hit_item.model_specific_data["image_position_ids"],
        ):
            self.assertEqual(t.device.type, "cpu")
        self.assertTrue(torch.equal(hit_item.feature, want.mm_items[0].feature))
        self.assertTrue(
            torch.equal(
                hit_item.model_specific_data["image_position_ids"],
                want.mm_items[0].model_specific_data["image_position_ids"],
            )
        )
        for t in (
            miss_item.feature,
            miss_item.model_specific_data["image_position_ids"],
        ):
            self.assertEqual(t.device.type, "meta")
        self.assertEqual(wrapped_device_ids, [id(miss_item.feature)])
        for got_t, want_t in (
            (host_by_device_id[id(miss_item.feature)], want.mm_items[1].feature),
            (
                host_by_device_id[
                    id(miss_item.model_specific_data["image_position_ids"])
                ],
                want.mm_items[1].model_specific_data["image_position_ids"],
            ),
        ):
            self.assertTrue(torch.equal(got_t, want_t))
        _assert_cache_detached(self, cached.mm_preprocess_cache)

    def test_paired_shm_rebind_and_demote_updates_all_artifact_items(self):
        cache = MultimodalPreprocessCache(
            max_size_bytes=1024 * 1024, admission=ADMIT_ALL
        )
        t0, t1 = (
            torch.arange(16, dtype=torch.float32),
            torch.arange(16, 32, dtype=torch.float32),
        )
        shm0, shm1 = t0.clone(), t1.clone()
        w0, w1 = weakref.ref(t0), weakref.ref(t1)
        art = build_image_artifact(
            MediaArtifactInput(
                "sha256:" + "d" * 64, "sha256:" + "d" * 64, Modality.IMAGE, None
            ),
            [(t0, {"tile": 0}, 1), (t1, {"tile": 1}, 1)],
            max_cache_size_bytes=1024 * 1024,
        )
        self.assertTrue(cache.put("multi", art))
        del art

        self.assertTrue(cache.replace_feature_tensor(t0, shm0))
        del t0
        gc.collect()
        self.assertIsNone(w0())
        got = cache.get("multi")
        self.assertIs(got.feature, shm0)
        self.assertIs(got.items[0].feature, shm0)
        self.assertIs(got.items[1].feature, t1)
        del got

        self.assertTrue(cache.replace_feature_tensor(t1, shm1))
        del t1
        gc.collect()
        self.assertIsNone(w1())
        mm_items = build_image_mm_items([cache.get("multi")], [(0, 1), (2, 3)])
        self.assertIs(mm_items[0].feature, shm0)
        self.assertIs(mm_items[1].feature, shm1)

        self.assertTrue(cache.demote_feature_tensor(shm0))
        demoted = cache.get("multi")
        self.assertIsNot(demoted.items[0].feature, shm0)
        self.assertIs(demoted.feature, demoted.items[0].feature)
        self.assertTrue(torch.equal(demoted.items[0].feature, shm0))
        self.assertIs(demoted.items[1].feature, shm1)
        cache.pop("multi")
        self.assertEqual(cache._tensor_keys, {})

    def test_gpu_oom_cpu_fallback_does_not_pollute_cache_or_reuse_gpu_identity(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        raw = _png_bytes(112, 112, 401)
        orig_process_images = proc._processor._process_images
        calls: list[str | None] = []
        fail_cuda = True

        def maybe_oom_on_cuda(images, **kwargs):
            calls.append(kwargs.get("device"))
            if kwargs.pop("device", None) == "cuda:0" and fail_cuda:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return orig_process_images(images, **kwargs)

        with (
            patch.object(proc, "_processor_call_device", return_value="cuda:0"),
            patch.object(
                proc,
                "_temporary_fast_processor_cuda_pool",
                side_effect=lambda _dev: contextlib.nullcontext(),
            ),
            patch.object(
                proc._processor, "_process_images", side_effect=maybe_oom_on_cuda
            ),
        ):
            fallback_out = self._run_gemma3(proc, [raw])
            self.assertEqual(calls, ["cuda:0", "cpu"])
            self.assertEqual(len(proc.mm_preprocess_cache), 0)
            fail_cuda = False
            gpu_out = self._run_gemma3(proc, [raw])
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        self.assertNotEqual(
            fallback_out.mm_items[0].identity, gpu_out.mm_items[0].identity
        )
        self.assertNotEqual(
            fallback_out.mm_items[0].pad_value, gpu_out.mm_items[0].pad_value
        )

        # decode_fallback also marks the artifact uncacheable and hashes actual pixels
        primary = _fake_artifact("b", torch.ones((2, 2)), retain=True)
        fallback_a = _fake_artifact(
            "b", torch.ones((2, 2)), retain=True, decode_fallback=True
        )
        fallback_b = _fake_artifact(
            "b", torch.zeros((2, 2)), retain=True, decode_fallback=True
        )
        self.assertIsNone(fallback_a.cache_value())
        self.assertEqual(
            len(
                {primary.feature_hash, fallback_a.feature_hash, fallback_b.feature_hash}
            ),
            3,
        )

    def test_pil_exif_orientation_separates_cache_keys_and_preserves_rotation(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[:16, :, 0], pixels[16:, :, 2] = 255, 255

        def pil_with_orientation(orientation: int) -> Image.Image:
            img = Image.fromarray(pixels.copy())
            exif = img.getexif()
            exif[ExifTags.Base.Orientation] = orientation
            img.info["exif"] = exif.tobytes()
            return img

        img_ori1, img_ori3 = pil_with_orientation(1), pil_with_orientation(3)
        self.assertNotEqual(
            snapshot_media(img_ori1).content_digest,
            snapshot_media(img_ori3).content_digest,
        )
        self.assertNotEqual(
            fast_uncached_media_identity(img_ori1, artifact_key="k"),
            fast_uncached_media_identity(img_ori3, artifact_key="k"),
        )

        uncached = self._build_gemma3(cache_mb=0, admission=ADMIT_ALL)
        cached = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        prompt = "describe <start_of_image> and <start_of_image>"
        want = self._run_gemma3(uncached, [img_ori1, img_ori3], prompt)
        got = self._run_gemma3(cached, [img_ori1, img_ori3], prompt)
        _assert_outputs_bit_exact(self, got, want)
        self.assertFalse(torch.equal(got.mm_items[0].feature, got.mm_items[1].feature))
        self.assertEqual(len(cached.mm_preprocess_cache), 2)
        self.assertNotEqual(got.mm_items[0].identity, got.mm_items[1].identity)

        # live getexif() mutations (JPEG 3->1 reset and PIL 1->3 set) must update
        # both snapshot's live EXIF object and raw info['exif']
        buf = io.BytesIO()
        img_ori3.save(buf, format="JPEG", exif=img_ori3.info["exif"])
        jpeg_reset = Image.open(io.BytesIO(buf.getvalue()))
        jpeg_reset.getexif()[ExifTags.Base.Orientation] = 1
        pil_live_3 = Image.fromarray(pixels.copy())
        pil_live_3.getexif()[ExifTags.Base.Orientation] = 3
        for img, want_ori in ((jpeg_reset, 1), (pil_live_3, 3)):
            snap = snapshot_media(img)
            self.assertEqual(
                snap.data.getexif().get(ExifTags.Base.Orientation), want_ori
            )
            self.assertEqual(
                snap.data.copy().getexif().get(ExifTags.Base.Orientation), want_ori
            )
        _assert_outputs_bit_exact(
            self,
            self._run_gemma3(cached, [jpeg_reset, pil_live_3], prompt),
            self._run_gemma3(uncached, [jpeg_reset, pil_live_3], prompt),
        )

    def test_skip_compute_hash_assigns_fresh_identity_on_cache_hit(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        raw = _png_bytes(112, 112, 455)
        with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
            first = self._run_gemma3(proc, [raw])
            proc.finalize_cache_identities(first)
            self.assertEqual(len(proc.mm_preprocess_cache), 1)
            with patch.object(
                proc._processor,
                "_process_images",
                side_effect=AssertionError("cache hit must not call _process_images"),
            ):
                second = self._run_gemma3(proc, [raw])
            proc.finalize_cache_identities(second)

            # fallback under SGLANG_MM_SKIP_COMPUTE_HASH=1 must skip tensor hashing
            with patch(
                "sglang.srt.multimodal.media_artifacts.base.resolve_multimodal_item_hashes",
                side_effect=AssertionError("skip-hash fallback must not hash tensors"),
            ):
                meta = torch.empty((4, 4), device="meta")
                fallback_a = _fake_artifact(
                    "c", meta, decode_fallback=True, cacheable=False
                )
                fallback_b = _fake_artifact("c", meta, cacheable=False)
            self.assertNotEqual(fallback_a.feature_hash, fallback_b.feature_hash)
        self.assertNotEqual(first.mm_items[0].identity, second.mm_items[0].identity)
        self.assertNotEqual(first.mm_items[0].pad_value, second.mm_items[0].pad_value)

    def test_trusted_content_hash_via_context_skips_reading_source(self):
        proc = self._build_gemma3(
            cache_mb=64, admission=ADMIT_ALL, trust_mm_content_hashes=True
        )
        raw = _png_bytes(112, 112, 501)
        digest = snapshot_media(raw).content_digest
        first = self._run_gemma3(proc, [raw])
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        with proc.using_mm_content_hashes([digest]):
            second = self._run_gemma3(proc, ["unread-source-not-fetched"])
        _assert_outputs_bit_exact(self, second, first)
        self.assertEqual(
            second.mm_items[0].feature.data_ptr(), first.mm_items[0].feature.data_ptr()
        )

    def test_error_releases_all_inflight_claims(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        good = _png_bytes(112, 112, 601)
        with self.assertRaises(ValueError):
            self._run_gemma3(
                proc,
                [b"not-a-valid-image", good],
                "describe <start_of_image> and <start_of_image>",
            )
        self.assertEqual(proc.mm_preprocess_cache.stats()["inflight"], 0)
        # subsequent request for good image succeeds cleanly without hanging
        self.assertEqual(len(self._run_gemma3(proc, [good]).mm_items), 1)

    def test_unaudited_and_custom_processors_keep_cache_disabled(self):
        for cls in (
            EmbeddingGemma2SGLangProcessor,
            Gemma3nSGLangProcessor,
            Nemotron35RerankerProcessor,
            MllamaImageProcessor,
            WhisperProcessor,
            LlavaImageProcessor,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertFalse(cls.uses_preprocess_cache)
                self.assertFalse(cls.generic_image_preprocess_cache)


if __name__ == "__main__":
    unittest.main()
