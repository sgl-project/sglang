"""Unit tests for generic multimodal preprocess caching across VLM processors."""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import transformers
from PIL import ExifTags, Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Glm4vImageProcessor as HfGlm4vImageProcessor
from transformers import (
    Glm4vProcessor,
    Glm4vVideoProcessor,
    Glm5NextImageProcessor,
    Glm5NextProcessor,
    Glm5NextVideoProcessor,
    MiniMaxM3VLImageProcessor,
)
from transformers import MiniMaxM3VLProcessor as HfMiniMaxM3VLProcessor
from transformers import (
    MiniMaxM3VLVideoProcessor,
    PreTrainedTokenizerFast,
)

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
    tok.boi_token = "<start_of_image>"
    tok.eoi_token = "<end_of_image>"
    tok.image_token = "<image_soft_token>"
    tok.boi_token_id = tok.convert_tokens_to_ids("<start_of_image>")
    tok.eoi_token_id = tok.convert_tokens_to_ids("<end_of_image>")
    tok.image_token_id = tok.convert_tokens_to_ids("<image_soft_token>")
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
        test_case.assertEqual(item.modality, want.modality)
        test_case.assertEqual(item.offsets, want.offsets)
        test_case.assertEqual(item.feature.dtype, want.feature.dtype)
        test_case.assertEqual(item.feature.shape, want.feature.shape)
        test_case.assertTrue(torch.equal(item.feature, want.feature))
        test_case.assertEqual(
            set(item.model_specific_data.keys()),
            set(want.model_specific_data.keys()),
        )
        for key, want_val in want.model_specific_data.items():
            got_val = item.model_specific_data[key]
            if isinstance(want_val, torch.Tensor):
                test_case.assertTrue(torch.equal(got_val, want_val), key)
            else:
                test_case.assertEqual(got_val, want_val, key)
    if expected.mrope_positions is None:
        test_case.assertIsNone(actual.mrope_positions)
    else:
        test_case.assertTrue(
            torch.equal(actual.mrope_positions, expected.mrope_positions)
        )
    if expected.mrope_position_delta is None:
        test_case.assertIsNone(actual.mrope_position_delta)
    else:
        test_case.assertTrue(
            torch.equal(actual.mrope_position_delta, expected.mrope_position_delta)
        )


def _assert_detached_cpu_storage(test_case: unittest.TestCase, value) -> None:
    if isinstance(value, torch.Tensor):
        test_case.assertEqual(value.device.type, "cpu")
        test_case.assertEqual(value.untyped_storage().nbytes(), value.nbytes)
    elif isinstance(value, dict):
        for child in value.values():
            _assert_detached_cpu_storage(test_case, child)
    elif isinstance(value, (list, tuple)):
        for child in value:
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
        [
            "<|image>",
            "<image|>",
            "<|image|>",
            "<|video|>",
            "<|audio|>",
            "<|audio>",
            "<audio|>",
        ]
    )
    for attr, token in (
        ("boi_token", "<|image>"),
        ("eoi_token", "<image|>"),
        ("image_token", "<|image|>"),
        ("video_token", "<|video|>"),
        ("boa_token", "<|audio>"),
        ("eoa_token", "<audio|>"),
        ("audio_token", "<|audio|>"),
    ):
        setattr(tok, attr, token)
    for attr, token in (
        ("image_token_id", "<|image|>"),
        ("video_token_id", "<|video|>"),
        ("audio_token_id", "<|audio|>"),
        ("boi_token_id", "<|image>"),
        ("eoi_token_id", "<image|>"),
    ):
        setattr(tok, attr, tok.convert_tokens_to_ids(token))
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


class TestGlm4vPreprocessCache(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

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
            [
                "<|image|>",
                "<|video|>",
                "<|begin_of_image|>",
                "<|end_of_image|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
            ]
        )
        if variant == "glm5_next":
            hf_processor = Glm5NextProcessor(
                image_processor=Glm5NextImageProcessor(),
                tokenizer=tokenizer,
                video_processor=Glm5NextVideoProcessor(),
            )
            model_type = "glm5_next"
        else:
            hf_processor = Glm4vProcessor(
                image_processor=HfGlm4vImageProcessor(),
                tokenizer=tokenizer,
                video_processor=Glm4vVideoProcessor(),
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
        img_a = _png_bytes(112, 84, 1)
        img_b = _png_bytes(140, 112, 2)
        img_c = _png_bytes(84, 168, 3)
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
                    ([img_a], f"describe {img_tok}"),
                    ([img_a, img_b], f"describe {img_tok} then {img_tok}"),
                    (
                        [img_a, img_b, img_c],
                        f"describe {img_tok} then {img_tok} and {img_tok}",
                    ),
                    (
                        [img_a, img_b, img_c],
                        f"compare {img_tok} and {img_tok} then {img_tok}",
                    ),
                ]
                expected_ip_counts = [[1], [2], [1], []]
                expected_entries = [0, 2, 3, 3]
                identities: dict[bytes, bytes] = {}
                prev_output = None

                with patch.object(
                    cached._processor.image_processor,
                    "preprocess",
                    side_effect=counted_preprocess,
                ):
                    for images, prompt, want_calls, want_entries in zip(
                        [t[0] for t in turns],
                        [t[1] for t in turns],
                        expected_ip_counts,
                        expected_entries,
                    ):
                        call_counts.clear()
                        req = _NO_VIDEO
                        want = asyncio.run(
                            uncached.process_mm_data_async(images, prompt, req)
                        )
                        got = asyncio.run(
                            cached.process_mm_data_async(images, prompt, req)
                        )
                        _assert_outputs_bit_exact(self, got, want)
                        self.assertEqual(call_counts, want_calls)
                        self.assertEqual(len(cached.mm_preprocess_cache), want_entries)
                        for raw, item in zip(images, got.mm_items):
                            self.assertIsNotNone(item.identity)
                            self.assertIsNotNone(item.pad_value)
                            self.assertEqual(
                                identities.setdefault(raw, item.identity), item.identity
                            )
                            self.assertEqual(item.feature.dtype, torch.bfloat16)
                        prev_output = got

                # cache hit reuses cached CPU tensor storage directly without copies
                hit_output = asyncio.run(
                    cached.process_mm_data_async(turns[-1][0], turns[-1][1], _NO_VIDEO)
                )
                for prev_item, hit_item in zip(
                    prev_output.mm_items, hit_output.mm_items
                ):
                    self.assertEqual(
                        prev_item.feature.data_ptr(), hit_item.feature.data_ptr()
                    )

                for entry in cached.mm_preprocess_cache._entries.values():
                    for item in entry.value.items:
                        _assert_detached_cpu_storage(self, item.feature)
                        _assert_detached_cpu_storage(self, item.model_specific_data)

    def test_glm4v_pretokenized_prompt_and_dtype_refresh(self):
        img_a = _png_bytes(112, 84, 7)
        img_tok = "<|begin_of_image|><|image|><|end_of_image|>"
        uncached = self._build_glm(variant="glm4v", cache_mb=0)
        cached = self._build_glm(variant="glm4v", cache_mb=64, admission=ADMIT_ALL)
        prompt_ids = uncached._encode_image_prompt(f"describe {img_tok} click")

        req = _NO_VIDEO
        want = asyncio.run(uncached.process_mm_data_async([img_a], prompt_ids, req))
        got = asyncio.run(cached.process_mm_data_async([img_a], prompt_ids, req))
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
            with self.assertRaisesRegex(ValueError, "no <|image|> placeholder"):
                asyncio.run(
                    cached.process_mm_data_async([img_unused], "describe screen", req)
                )
            no_img_ids = uncached._encode_image_prompt("describe screen")
            with self.assertRaisesRegex(ValueError, "no <|image|> placeholder"):
                asyncio.run(cached.process_mm_data_async([img_unused], no_img_ids, req))
        self.assertEqual(len(cached.mm_preprocess_cache), 0)

        # unmatched video markers with image-only inputs must be rejected, not left in ids
        vid_tok = "<|begin_of_video|><|video|><|end_of_video|>"
        mixed_str = f"describe {img_tok} and {vid_tok}"
        mixed_ids = uncached._encode_image_prompt(mixed_str)
        for bad_prompt in (mixed_str, mixed_ids):
            with self.subTest(prompt_type=type(bad_prompt).__name__):
                with self.assertRaises(ValueError):
                    asyncio.run(cached.process_mm_data_async([img_a], bad_prompt, req))


class TestMiniMaxM3PreprocessCache(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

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
            else MiniMaxM3VLImageProcessor()
        )
        hf_processor = HfMiniMaxM3VLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=MiniMaxM3VLVideoProcessor(),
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

    def test_minimax_m3_and_m31_bit_exact_text_and_tokenized_prompts(self):
        img_a = _png_bytes(320, 224, 11)
        img_b = _png_bytes(448, 280, 12)
        img_tok = "]<]image[>["

        for m31 in (False, True):
            with self.subTest(m31=m31):
                uncached = self._build_minimax(m31=m31, cache_mb=0)
                cached = self._build_minimax(m31=m31, cache_mb=64)
                req = _NO_VIDEO

                # Turn 1 (single image): reuse admission retains 0 entries
                prompt1 = f"describe {img_tok}"
                want1 = asyncio.run(
                    uncached.process_mm_data_async([img_a], None, prompt1, req)
                )
                got1 = asyncio.run(
                    cached.process_mm_data_async([img_a], None, prompt1, req)
                )
                _assert_outputs_bit_exact(self, got1, want1)
                self.assertEqual(len(cached.mm_preprocess_cache), 0)

                # Turn 2 (resend img_a + new img_b): both admitted
                prompt2 = f"describe {img_tok} then {img_tok}"
                want2 = asyncio.run(
                    uncached.process_mm_data_async([img_a, img_b], None, prompt2, req)
                )
                got2 = asyncio.run(
                    cached.process_mm_data_async([img_a, img_b], None, prompt2, req)
                )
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
                    got3_ids = asyncio.run(
                        cached.process_mm_data_async(
                            [img_a, img_b], None, prompt2_ids, req
                        )
                    )
                    # already-expanded tokenized prompt also matches bit-for-bit
                    got3_expanded = asyncio.run(
                        cached.process_mm_data_async(
                            [img_a, img_b], None, list(got3_ids.input_ids), req
                        )
                    )

                want3_ids = asyncio.run(
                    uncached.process_mm_data_async(
                        [img_a, img_b], None, prompt2_ids, req
                    )
                )
                _assert_outputs_bit_exact(self, got3_ids, want3_ids)
                _assert_outputs_bit_exact(self, got3_expanded, want3_ids)
                for prev_item, hit_item in zip(got2.mm_items, got3_ids.mm_items):
                    self.assertEqual(prev_item.identity, hit_item.identity)
                    self.assertEqual(
                        prev_item.feature.data_ptr(), hit_item.feature.data_ptr()
                    )

    def test_minimax_m3_per_item_max_long_side_pixel_key_isolation(self):
        raw = _png_bytes(640, 448, 21)
        img_tok = "]<]image[>["
        uncached = self._build_minimax(m31=True, cache_mb=0)
        cached = self._build_minimax(m31=True, cache_mb=64, admission=ADMIT_ALL)
        req = _NO_VIDEO

        item_small = ImageData(url=raw, max_long_side_pixel=252)
        item_med = ImageData(url=raw, max_long_side_pixel=448)
        item_default = ImageData(url=raw)

        prompt = f"describe {img_tok} then {img_tok} and {img_tok}"
        images = [item_small, item_med, item_default]
        want = asyncio.run(uncached.process_mm_data_async(images, None, prompt, req))
        got_miss = asyncio.run(cached.process_mm_data_async(images, None, prompt, req))
        got_hit = asyncio.run(cached.process_mm_data_async(images, None, prompt, req))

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
            asyncio.run(
                cached.process_mm_data_async(
                    [ImageData(url=raw, max_long_side_pixel=0)],
                    None,
                    f"describe {img_tok}",
                    req,
                )
            )

    def test_minimax_m3_rejects_unmatched_video_markers_and_honors_worker_limit(self):
        img_a = _png_bytes(320, 224, 23)
        img_b = _png_bytes(320, 224, 24)
        img_tok = "]<]image[>["
        vid_tok = "]<]video[>["
        cached = self._build_minimax(m31=False, cache_mb=64, admission=ADMIT_ALL)
        mixed_str = f"describe {img_tok} and {vid_tok}"
        mixed_ids = cached._tokenizer.encode(mixed_str)
        for bad_prompt in (mixed_str, mixed_ids):
            with self.subTest(prompt_type=type(bad_prompt).__name__):
                with self.assertRaises(ValueError):
                    asyncio.run(
                        cached.process_mm_data_async(
                            [img_a], None, bad_prompt, _NO_VIDEO
                        )
                    )

        # with mm_processor_worker_num=1, concurrent misses must not overlap on io threads
        self.assertIsNone(cached.mm_processor_executor)
        lock = threading.Lock()
        active = 0
        max_active = 0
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
            outs = asyncio.run(run_two())
        self.assertEqual(len(outs), 2)
        self.assertEqual(max_active, 1)


class TestGenericBaseProcessorImageCache(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _run_generic_parity(
        self,
        *,
        uncached: BaseMultimodalProcessor,
        cached: BaseMultimodalProcessor,
        images: list[bytes],
        prompt: str,
        call_fn,
    ):
        want = asyncio.run(call_fn(uncached, images, prompt))
        got_miss = asyncio.run(call_fn(cached, images, prompt))
        _assert_outputs_bit_exact(self, got_miss, want)
        self.assertEqual(len(cached.mm_preprocess_cache), len(images))

        with patch.object(
            cached._processor,
            "_process_images",
            side_effect=AssertionError("cache hit must not call _process_images"),
        ):
            got_hit = asyncio.run(call_fn(cached, images, prompt))

        _assert_outputs_bit_exact(self, got_hit, want)
        self.assertEqual(
            [item.identity for item in got_miss.mm_items],
            [item.identity for item in got_hit.mm_items],
        )
        for item in got_hit.mm_items:
            self.assertIsNotNone(item.identity)
            self.assertIsNotNone(item.pad_value)
        for entry in cached.mm_preprocess_cache._entries.values():
            for item in entry.value.items:
                _assert_detached_cpu_storage(self, item.feature)
                _assert_detached_cpu_storage(self, item.model_specific_data)
        return got_miss, got_hit

    def test_gemma3_default_and_pan_and_scan_bit_exact(self):
        img1 = _png_bytes(448, 224, 31)
        img2 = _png_bytes(224, 448, 32)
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
                    call_fn=lambda p, imgs, text: p.process_mm_data_async(
                        imgs, text, _NO_VIDEO
                    ),
                )

    def test_gemma4_with_image_position_ids_bit_exact(self):
        img1 = _png_bytes(320, 240, 41)
        img2 = _png_bytes(240, 360, 42)

        got_miss, _ = self._run_generic_parity(
            uncached=_build_gemma4_processor(self, cache_mb=0, admission=ADMIT_ALL),
            cached=_build_gemma4_processor(self, cache_mb=64, admission=ADMIT_ALL),
            images=[img1, img2],
            prompt="describe <|image|> and <|image|> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                image_data=imgs,
                audio_data=None,
                input_text=text,
                request_obj=_NO_VIDEO,
            ),
        )
        self.assertIn("image_position_ids", got_miss.mm_items[0].model_specific_data)

    def test_cohere2_vision_multitile_bit_exact(self):
        img1 = _png_bytes(1200, 800, 51)
        img2 = _png_bytes(500, 1400, 52)

        def build(cache_mb):
            args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
            tok = _make_tokenizer(
                [
                    "<|START_OF_IMG|>",
                    "<|END_OF_IMG|>",
                    "<|IMG_PATCH|>",
                    "<|IMG_LINE_BREAK|>",
                ]
            )
            tok.boi_token = "<|START_OF_IMG|>"
            tok.eoi_token = "<|END_OF_IMG|>"
            tok.image_token = "<|IMG_PATCH|>"
            tok.img_line_break_token = "<|IMG_LINE_BREAK|>"
            tok.image_token_id = tok.convert_tokens_to_ids("<|IMG_PATCH|>")
            hf = transformers.Cohere2VisionProcessor(
                image_processor=transformers.Cohere2VisionImageProcessor(),
                tokenizer=tok,
                patch_size=2,
            )
            cfg = _Config(
                model_type="cohere2_vision",
                architectures=["Cohere2VisionForConditionalGeneration"],
            )
            proc = Cohere2VisionSGLangImageProcessor(cfg, args, hf, "default")
            self.addCleanup(proc.shutdown)
            return proc

        got_miss, _ = self._run_generic_parity(
            uncached=build(0),
            cached=build(64),
            images=[img1, img2],
            prompt="describe <|IMG_PATCH|> and <|IMG_PATCH|> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                imgs, text, _NO_VIDEO
            ),
        )
        self.assertEqual(len(got_miss.mm_items), 11)
        self.assertEqual(len({item.identity for item in got_miss.mm_items}), 11)

    def test_mllama4_multitile_bit_exact(self):
        img1 = _png_bytes(1200, 800, 61)
        img2 = _png_bytes(500, 1400, 62)

        def build(cache_mb):
            args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
            tok = _make_tokenizer(
                [
                    "<|image|>",
                    "<|image_start|>",
                    "<|image_end|>",
                    "<|patch|>",
                    "<|tile_x_separator|>",
                    "<|tile_y_separator|>",
                ]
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
            proc = Mllama4ImageProcessor(cfg, args, hf, "default")
            self.addCleanup(proc.shutdown)
            return proc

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
        img1 = _png_bytes(1200, 800, 71)
        img2 = _png_bytes(500, 1400, 72)

        def build(cache_mb):
            args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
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
            proc = PixtralProcessor(cfg, args, hf, "default")
            self.addCleanup(proc.shutdown)
            return proc

        got_miss, _ = self._run_generic_parity(
            uncached=build(0),
            cached=build(64),
            images=[img1, img2],
            prompt="describe [IMG] and [IMG] click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                imgs, text, _NO_VIDEO
            ),
        )
        self.assertEqual(len(got_miss.mm_items), 2)
        self.assertEqual(tuple(got_miss.mm_items[0].feature.shape), (1, 3, 688, 1024))
        self.assertEqual(tuple(got_miss.mm_items[1].feature.shape), (1, 3, 1024, 368))
        self.assertGreater(len(got_miss.mm_items[0].offsets), 1)

    def test_lfm2_vl_naflex_multitile_bit_exact(self):
        img1 = _png_bytes(1200, 800, 81)
        img2 = _png_bytes(500, 1400, 82)

        def build(cache_mb):
            args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
            specials = [
                "<image>",
                "<|image_start|>",
                "<|image_end|>",
                "<|img_thumbnail|>",
            ] + [f"<|img_row_{r}_col_{c}|>" for r in range(1, 10) for c in range(1, 10)]
            tok = _make_tokenizer(specials)
            hf = transformers.Lfm2VlProcessor(
                image_processor=transformers.Lfm2VlImageProcessor(),
                tokenizer=tok,
            )
            cfg = _Config(
                model_type="lfm2_vl",
                architectures=["Lfm2VlForConditionalGeneration"],
                image_token_id=tok.convert_tokens_to_ids("<image>"),
            )
            proc = Lfm2VlImageProcessor(cfg, args, hf, "default")
            self.addCleanup(proc.shutdown)
            return proc

        got_miss, _ = self._run_generic_parity(
            uncached=build(0),
            cached=build(64),
            images=[img1, img2],
            prompt="describe <image> and <image> click",
            call_fn=lambda p, imgs, text: p.process_mm_data_async(
                imgs, None, text, _NO_VIDEO
            ),
        )
        self.assertEqual(len(got_miss.mm_items), 11)
        self.assertIn("pixel_attention_mask", got_miss.mm_items[0].model_specific_data)
        self.assertIn("spatial_shapes", got_miss.mm_items[0].model_specific_data)

    def test_lfm3_vl_dynamic_resolution_bit_exact(self):
        img1 = _png_bytes(168, 112, 91)
        img2 = _png_bytes(112, 224, 92)

        def build(cache_mb):
            args = _publish_args(cache_mb=cache_mb, admission=ADMIT_ALL)
            tok = _make_tokenizer(["<|image|>", "<|video|>"])
            tok.image_token = "<|image|>"
            tok.video_token = "<|video|>"
            tok.image_token_id = tok.convert_tokens_to_ids("<|image|>")
            tok.video_token_id = tok.convert_tokens_to_ids("<|video|>")
            hf = transformers.Qwen2VLProcessor(
                image_processor=transformers.Qwen2VLImageProcessor(),
                tokenizer=tok,
                video_processor=transformers.Qwen2VLVideoProcessor(),
            )
            hf.image_token = "<|image|>"
            hf.video_token = "<|video|>"
            hf.image_token_id = tok.image_token_id
            hf.video_token_id = tok.video_token_id
            cfg = _Config(
                model_type="lfm3_vl",
                architectures=["Lfm3VlForConditionalGeneration"],
                image_token_id=tok.convert_tokens_to_ids("<|image|>"),
                video_token_id=tok.convert_tokens_to_ids("<|video|>"),
            )
            proc = Lfm3VlImageProcessor(cfg, args, hf, "default")
            self.addCleanup(proc.shutdown)
            return proc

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
        adjacent = asyncio.run(
            cached_proc.process_mm_data_async(
                [img1, img2],
                None,
                "describe <|image|><|image|> click",
                _NO_VIDEO,
            )
        )
        self.assertEqual(len(adjacent.mm_items), 2)
        self.assertEqual(
            adjacent.mm_items[0].offsets[0][1] + 1,
            adjacent.mm_items[1].offsets[0][0],
        )


class TestGenericPreprocessCacheSafetyAndOomGates(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _build_gemma3(self, **kwargs) -> Gemma3SGLangImageProcessor:
        return _build_gemma3_processor(self, **kwargs)

    def test_zero_retention_for_unique_single_turn_images_under_reuse_admission(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ON_REUSE)
        req = _NO_VIDEO
        for seed in range(5):
            asyncio.run(
                proc.process_mm_data_async(
                    [_png_bytes(112, 112, 100 + seed)],
                    "describe <start_of_image>",
                    req,
                )
            )
        stats = proc.mm_preprocess_cache.stats()
        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["size_bytes"], 0)
        self.assertEqual(stats["declined"], 5)

    def test_budget_is_split_across_tokenizer_workers_and_strictly_bounded(self):
        proc = self._build_gemma3(
            cache_mb=8, admission=ADMIT_ALL, tokenizer_worker_num=4
        )
        expected_worker_budget = 2 * 1024 * 1024
        self.assertEqual(
            proc.mm_preprocess_cache.max_size_bytes, expected_worker_budget
        )
        req = _NO_VIDEO
        for seed in range(6):
            asyncio.run(
                proc.process_mm_data_async(
                    [_png_bytes(224, 224, 200 + seed)],
                    "describe <start_of_image>",
                    req,
                )
            )
        stats = proc.mm_preprocess_cache.stats()
        self.assertLessEqual(stats["size_bytes"], expected_worker_budget)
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

        raw_1 = _png_bytes(112, 112, 301)
        raw_2 = _png_bytes(112, 112, 302)
        req = _NO_VIDEO
        out_1 = asyncio.run(
            proc_a.process_mm_data_async(
                [ImageData(url=raw_1, detail="low")], "describe <start_of_image>", req
            )
        )
        out_1_high = asyncio.run(
            proc_a.process_mm_data_async(
                [ImageData(url=raw_1, detail="high")], "describe <start_of_image>", req
            )
        )
        out_2 = asyncio.run(
            proc_a.process_mm_data_async(
                [ImageData(url=raw_2, detail="low")], "describe <start_of_image>", req
            )
        )
        self.assertEqual(len(proc_a.mm_preprocess_cache), 3)
        self.assertEqual(
            len(
                {
                    out_1.mm_items[0].identity,
                    out_1_high.mm_items[0].identity,
                    out_2.mm_items[0].identity,
                }
            ),
            3,
        )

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
            warm = asyncio.run(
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
            partial = asyncio.run(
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
        self.assertEqual(hit_item.feature.device.type, "cpu")
        self.assertEqual(
            hit_item.model_specific_data["image_position_ids"].device.type, "cpu"
        )
        self.assertTrue(torch.equal(hit_item.feature, want.mm_items[0].feature))
        self.assertTrue(
            torch.equal(
                hit_item.model_specific_data["image_position_ids"],
                want.mm_items[0].model_specific_data["image_position_ids"],
            )
        )
        self.assertEqual(miss_item.feature.device.type, "meta")
        self.assertEqual(
            miss_item.model_specific_data["image_position_ids"].device.type, "meta"
        )
        self.assertEqual(wrapped_device_ids, [id(miss_item.feature)])
        self.assertTrue(
            torch.equal(
                host_by_device_id[id(miss_item.feature)], want.mm_items[1].feature
            )
        )
        self.assertTrue(
            torch.equal(
                host_by_device_id[
                    id(miss_item.model_specific_data["image_position_ids"])
                ],
                want.mm_items[1].model_specific_data["image_position_ids"],
            )
        )
        for entry in cached.mm_preprocess_cache._entries.values():
            for item in entry.value.items:
                _assert_detached_cpu_storage(self, item.feature)
                _assert_detached_cpu_storage(self, item.model_specific_data)

    def test_gpu_oom_cpu_fallback_does_not_pollute_cache_or_reuse_gpu_identity(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        raw = _png_bytes(112, 112, 401)
        orig_process_images = proc._processor._process_images
        calls: list[str | None] = []
        fail_cuda = True

        def maybe_oom_on_cuda(images, **kwargs):
            calls.append(kwargs.get("device"))
            if kwargs.get("device") == "cuda:0":
                if fail_cuda:
                    raise torch.OutOfMemoryError("CUDA out of memory")
                kwargs.pop("device", None)
                return orig_process_images(images, **kwargs)
            kwargs.pop("device", None)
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
            fallback_out = asyncio.run(
                proc.process_mm_data_async(
                    [raw],
                    "describe <start_of_image>",
                    _NO_VIDEO,
                )
            )
            self.assertEqual(calls, ["cuda:0", "cpu"])
            self.assertEqual(len(proc.mm_preprocess_cache), 0)

            fail_cuda = False
            gpu_out = asyncio.run(
                proc.process_mm_data_async(
                    [raw],
                    "describe <start_of_image>",
                    _NO_VIDEO,
                )
            )
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        # CPU OOM fallback item identity must not collide with the primary GPU identity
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
        pixels[:16, :, 0] = 255
        pixels[16:, :, 2] = 255

        def pil_with_orientation(orientation: int) -> Image.Image:
            img = Image.fromarray(pixels.copy())
            exif = img.getexif()
            exif[ExifTags.Base.Orientation] = orientation
            img.info["exif"] = exif.tobytes()
            return img

        img_ori1 = pil_with_orientation(1)
        img_ori3 = pil_with_orientation(3)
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
        want = asyncio.run(
            uncached.process_mm_data_async([img_ori1, img_ori3], prompt, _NO_VIDEO)
        )
        got = asyncio.run(
            cached.process_mm_data_async([img_ori1, img_ori3], prompt, _NO_VIDEO)
        )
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
        snap_reset = snapshot_media(jpeg_reset)
        self.assertEqual(snap_reset.data.getexif().get(ExifTags.Base.Orientation), 1)
        self.assertEqual(
            snap_reset.data.copy().getexif().get(ExifTags.Base.Orientation), 1
        )

        pil_live_3 = Image.fromarray(pixels.copy())
        pil_live_3.getexif()[ExifTags.Base.Orientation] = 3
        snap_live_3 = snapshot_media(pil_live_3)
        self.assertEqual(snap_live_3.data.getexif().get(ExifTags.Base.Orientation), 3)
        self.assertEqual(
            snap_live_3.data.copy().getexif().get(ExifTags.Base.Orientation), 3
        )

        want_live = asyncio.run(
            uncached.process_mm_data_async([jpeg_reset, pil_live_3], prompt, _NO_VIDEO)
        )
        got_live = asyncio.run(
            cached.process_mm_data_async([jpeg_reset, pil_live_3], prompt, _NO_VIDEO)
        )
        _assert_outputs_bit_exact(self, got_live, want_live)

    def test_skip_compute_hash_assigns_fresh_identity_on_cache_hit(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        raw = _png_bytes(112, 112, 455)
        with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
            first = asyncio.run(
                proc.process_mm_data_async(
                    [raw], "describe <start_of_image>", _NO_VIDEO
                )
            )
            proc.finalize_cache_identities(first)
            self.assertEqual(len(proc.mm_preprocess_cache), 1)
            with patch.object(
                proc._processor,
                "_process_images",
                side_effect=AssertionError("cache hit must not call _process_images"),
            ):
                second = asyncio.run(
                    proc.process_mm_data_async(
                        [raw], "describe <start_of_image>", _NO_VIDEO
                    )
                )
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
        req = _NO_VIDEO
        first = asyncio.run(
            proc.process_mm_data_async([raw], "describe <start_of_image>", req)
        )
        self.assertEqual(len(proc.mm_preprocess_cache), 1)

        with proc.using_mm_content_hashes([digest]):
            second = asyncio.run(
                proc.process_mm_data_async(
                    ["unread-source-not-fetched"],
                    "describe <start_of_image>",
                    req,
                )
            )
        _assert_outputs_bit_exact(self, second, first)
        self.assertEqual(
            second.mm_items[0].feature.data_ptr(), first.mm_items[0].feature.data_ptr()
        )

    def test_error_releases_all_inflight_claims(self):
        proc = self._build_gemma3(cache_mb=64, admission=ADMIT_ALL)
        good = _png_bytes(112, 112, 601)
        req = _NO_VIDEO
        with self.assertRaises(ValueError):
            asyncio.run(
                proc.process_mm_data_async(
                    [b"not-a-valid-image", good],
                    "describe <start_of_image> and <start_of_image>",
                    req,
                )
            )
        self.assertEqual(proc.mm_preprocess_cache.stats()["inflight"], 0)
        # subsequent request for good image succeeds cleanly without hanging
        out = asyncio.run(
            proc.process_mm_data_async([good], "describe <start_of_image>", req)
        )
        self.assertEqual(len(out.mm_items), 1)

    def test_unaudited_and_custom_processors_keep_cache_disabled(self):
        for cls in (
            EmbeddingGemma2SGLangProcessor,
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
