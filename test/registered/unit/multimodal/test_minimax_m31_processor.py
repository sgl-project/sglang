"""M3.1 media resize, per-request limits, and token expansion."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import torch
from PIL import Image
from transformers import MiniMaxM3VLImageProcessor, ProcessorMixin

from sglang.srt.models.minimax_vl_common import _stack_pixel_values
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.minimax_m3_vl import (
    MiniMaxM3VLProcessor,
    _compute_sampled_frame_indices,
    preprocess_for_encoder,
)
from sglang.srt.multimodal.processors.minimax_m31_media import (
    MiniMaxM31ImageProcessor,
    MiniMaxM31VideoProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

FACTOR = 28
# From the MiniMax-M3.1 checkpoint's preprocessor_config.json.
M3_VL_PREPROCESSOR = {
    "patch_size": 14,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "max_pixels": 451584,
    "size": {"height": 672, "width": 672},
}


def _image(width, height, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


class FakeDecoder:
    def __init__(self, num_frames, fps, height, width):
        self.num_frames = num_frames
        self.avg_fps = fps
        self.frame_shape = (height, width)
        self.get_frames_as_tensor = Mock(
            side_effect=lambda indices: torch.zeros(
                len(indices), height, width, 3, dtype=torch.uint8
            )
        )

    def __len__(self):
        return self.num_frames


class TestMiniMaxM31Resize(CustomTestCase):
    def test_rectangular_image_matches_checkpoint_resize(self):
        image = _image(500, 900, seed=42)
        processor = MiniMaxM31ImageProcessor(max_size=(672, 672))
        actual = processor(images=[image], return_tensors="pt")
        expected = MiniMaxM3VLImageProcessor()(
            images=[image.resize((392, 672), Image.Resampling.BICUBIC)],
            do_resize=False,
            return_tensors="pt",
        )
        self.assertEqual(actual.image_grid_thw.tolist(), [[1, 48, 28]])
        self.assertEqual(processor.get_number_of_image_patches(900, 500), 48 * 28)
        torch.testing.assert_close(actual.pixel_values, expected.pixel_values)


class _ProcessorCase(CustomTestCase):
    def setUp(self):
        self.image_processor = MiniMaxM31ImageProcessor(max_size=(672, 672))
        processor = object.__new__(MiniMaxM3VLProcessor)
        processor._tokenizer = None
        processor.IM_TOKEN_ID = 10
        processor.VIDEO_TOKEN_ID = 11
        processor.IM_START_TOKEN_ID = 12
        processor.IM_END_TOKEN_ID = 13
        processor.mm_tokens = None
        processor.image_config = {}
        processor.video_config = {}
        processor.video_fps = 1.0
        processor.video_frame_max_size = None
        processor.video_max_frames = None
        processor._processor = SimpleNamespace(
            image_processor=self.image_processor,
            video_processor=SimpleNamespace(
                patch_size=14, merge_size=2, max_size=(672, 672)
            ),
        )
        processor.process_and_combine_mm_data_async = AsyncMock(
            return_value=([], [1, 2, 3], {})
        )
        self.processor = processor

    def run_processor(self, images=(), image_data=None, videos=(), video_data=None):
        self.processor.load_mm_data = AsyncMock(
            return_value=SimpleNamespace(images=list(images), videos=list(videos))
        )
        asyncio.run(
            self.processor.process_mm_data_async(
                image_data=image_data,
                audio_data=None,
                input_text="prompt",
                request_obj=SimpleNamespace(video_data=video_data),
            )
        )
        call = self.processor.process_and_combine_mm_data_async.call_args
        return call.kwargs["base_output"], call.kwargs


class TestImageLimits(_ProcessorCase):
    def test_image_is_resized_the_same_alone_or_mixed(self):
        """An image without max_long_side_pixel gets the same pixels whether or not
        another image in the request sets it."""
        plain = _image(1920, 1080, seed=1)
        alone, _ = self.run_processor([plain], [ImageData(url="a")])
        mixed, _ = self.run_processor(
            [plain, _image(1500, 1000)],
            [ImageData(url="a"), ImageData(url="b", max_long_side_pixel=252)],
        )
        self.assertTrue(np.array_equal(mixed.images[0], alone.images[0]))

    def test_server_max_pixels_keeps_hf_resize(self):
        """With a server image max_pixels, an image without max_long_side_pixel gets
        the HF processor's pixels; one with the option still follows the size spec."""
        # Built the way get_processor loads this checkpoint: its stored size never
        # drove the resize and is dropped there.
        image_processor = MiniMaxM3VLImageProcessor(
            **{**M3_VL_PREPROCESSOR, "size": None}
        )
        self.processor._processor.image_processor = image_processor
        self.processor.image_config = {"max_pixels": 200704}
        plain = _image(1920, 1080, seed=1)
        output, _ = self.run_processor(
            [plain, _image(1500, 1000)],
            [ImageData(url="a"), ImageData(url="b", max_long_side_pixel=252)],
        )
        # A per-call pixel cap goes through size; max_pixels only applies at init.
        expected = image_processor(
            images=[plain],
            return_tensors="pt",
            size={
                "shortest_edge": image_processor.size["shortest_edge"],
                "longest_edge": 200704,
            },
        )
        actual = image_processor(
            images=[output.images[0]], return_tensors="pt", do_resize=False
        )
        self.assertTrue(torch.equal(actual.pixel_values, expected.pixel_values))
        self.assertEqual(output.images[1].size, (252, 168))


class TestVideoLimits(_ProcessorCase):
    def test_video_options(self):
        for item, fps, size in (
            ("v", 1.0, (308, 448)),
            (VideoData(url="v", preprocess_kwargs={"fps": 0.2}), 0.2, (308, 448)),
            (
                VideoData(
                    url="v", preprocess_kwargs={"fps": 5}, max_long_side_pixel=252
                ),
                5.0,
                (168, 252),
            ),
        ):
            with self.subTest(item=item):
                output, kwargs = self.run_processor(
                    videos=[FakeDecoder(30, 10.0, 300, 450)], video_data=[item]
                )
                expected = _compute_sampled_frame_indices(30, 10.0, fps)
                self.assertEqual(
                    kwargs["video_metadata"][0]["frames_indices"], expected
                )
                self.assertEqual(
                    tuple(output.videos[0].shape), (len(expected), 3, *size)
                )
        for item in (
            VideoData(url="v", preprocess_kwargs={"fps": 0.1}),
            VideoData(url="v", preprocess_kwargs={"fps": 5.5}),
            VideoData(url="v", preprocess_kwargs={"fps": 0}),
            VideoData(url="v", preprocess_kwargs={"fps": True}),
            VideoData(url="v", max_long_side_pixel=0),
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.run_processor(
                    videos=[FakeDecoder(30, 10.0, 56, 56)], video_data=[item]
                )

    def test_video_pixel_limit_rejects_before_decode(self):
        # 60 s at fps=5 -> 301 frames of 1008x1008 > MAX_VIDEO_PIXELS.
        decoder = FakeDecoder(num_frames=1800, fps=30.0, height=1008, width=1008)
        decoder.get_frames_as_tensor.side_effect = AssertionError(
            "Frames must not be decoded"
        )
        with self.assertRaises(ValueError):
            self.run_processor(
                videos=[decoder],
                video_data=[
                    VideoData(
                        url="v", preprocess_kwargs={"fps": 5}, max_long_side_pixel=1008
                    )
                ],
            )


class TestMiniMaxM31Processor(CustomTestCase):
    def setUp(self):
        self.processor = object.__new__(MiniMaxM3VLProcessor)
        self.processor._tokenizer = None
        self.processor.IM_TOKEN_ID = 10
        self.processor.VIDEO_TOKEN_ID = 11
        self.processor.IM_START_TOKEN_ID = 12
        self.processor.IM_END_TOKEN_ID = 13
        self.processor.image_config = {}
        self.processor.video_config = {}
        self.image = [12, 10, 10, 13]
        self.video = [20, 12, 11, 11, 13, 21, 12, 11, 11, 13]
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text, **kw: {
            "image": self.image,
            "video": self.video,
        }[text]
        tokenizer.decode.side_effect = AssertionError("Text must not be decoded")
        self.processor._processor = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=Mock(return_value={"image_grid_thw": [[1, 2, 4]]}),
            video_processor=Mock(return_value={"video_grid_thw": [[2, 2, 4]]}),
        )
        self.processor._image_placeholder_text = lambda grid: "image"
        self.processor._video_placeholder_text = lambda grid, timestamps: "video"

    def process(self, ids, **kwargs):
        return self.processor.process_mm_data(None, input_ids=ids, **kwargs)[
            "input_ids"
        ][0].tolist()

    def test_processor_without_replace_hooks_expands_token_ids(self):
        """A checkpoint processor that defines its own __call__ but not the optional
        replace_image_token hook must still expand token-ID image prompts."""
        del self.processor._image_placeholder_text
        hf_processor = object.__new__(ProcessorMixin)
        hf_processor.tokenizer = Mock(encode=Mock(return_value=self.image))
        hf_processor.image_processor = Mock(
            return_value={"image_grid_thw": [[1, 2, 4]]}, merge_size=2
        )
        self.processor._processor = hf_processor
        self.assertEqual(
            self.process([101, 10, 103], images=[object()]),
            [101] + self.image + [103],
        )

    def test_resized_images_are_not_resized_again(self):
        """An image already resized for the request keeps its size; the processor's
        672 cap would otherwise shrink 1008x672 to 672x448."""
        self.processor._processor.image_processor = MiniMaxM31ImageProcessor(
            max_size=(672, 672)
        )
        result = self.processor.process_mm_data(
            None, images=[_image(1008, 672)], input_ids=[10], images_resized=True
        )
        self.assertEqual(result["image_grid_thw"].tolist(), [[1, 48, 72]])

    def test_epd_rebuild_matches_colocated_expansion(self):
        """EPD prompts expand like colocated ones, and encoder rows split per item and video frame."""
        self.processor._video_placeholder_text = lambda grid, timestamps: "video"
        ids = [101, 10, 102, 11, 103]
        output = self.processor.get_validated_mm_data(
            ids,
            {
                Modality.IMAGE: torch.zeros(2, 1),
                Modality.VIDEO: torch.zeros(4, 1),
            },
            img_grid_thw=torch.tensor([[1, 2, 4]]),
            video_grid_thw=torch.tensor([[2, 2, 4]]),
        )
        self.assertEqual(
            output.input_ids, self.process(ids, images=[object()], videos=[object()])
        )
        self.assertEqual(
            [item.offsets for item in output.mm_items],
            [[(2, 3)], [(8, 9), (13, 14)]],
        )


class TestMiniMaxM31FeatureTransportDtype(CustomTestCase):
    def test_model_dtype_transport_keeps_encoder_input(self):
        """Features cast to the model dtype before transport must reach the vision
        encoder bit for bit as the fp32 features did, at half the bytes."""
        processor = object.__new__(MiniMaxM3VLProcessor)
        processor._tokenizer = None
        processor.feature_dtype = torch.bfloat16
        pixel_values = torch.randn(
            256, 1176, generator=torch.Generator().manual_seed(0)
        )
        item = SimpleNamespace(feature=pixel_values.clone())
        processor._postprocess_mm_items_before_transport([item], images=None)

        self.assertEqual(item.feature.dtype, torch.bfloat16)
        weight = torch.empty(1, dtype=torch.bfloat16)
        vision_tower = SimpleNamespace(
            vision_model=SimpleNamespace(
                embeddings=SimpleNamespace(
                    patch_embedding=SimpleNamespace(weight=weight)
                )
            ),
            dtype=torch.bfloat16,
        )
        self.assertTrue(
            torch.equal(
                _stack_pixel_values(vision_tower, [item]),
                _stack_pixel_values(
                    vision_tower, [SimpleNamespace(feature=pixel_values)]
                ),
            )
        )


class TestMiniMaxM31EncoderPreprocessing(CustomTestCase):
    def test_encoder_images_keep_per_item_resize(self):
        """The encoder must honor each image's max_long_side_pixel like the colocated path."""
        image = _image(500, 900)
        output = preprocess_for_encoder(
            [{"type": "image", "image": image, "max_long_side_pixel": 448}, image],
            Modality.IMAGE,
            processor=SimpleNamespace(
                image_processor=MiniMaxM31ImageProcessor(max_size=(672, 672))
            ),
            mm_process_config={},
        )
        self.assertEqual(output["image_grid_thw"].tolist(), [[1, 32, 18], [1, 64, 36]])


class TestMiniMaxM31Placeholders(CustomTestCase):
    def test_only_m3_media_tokens_are_placeholders(self):
        """User text such as "<image>" must not count as a media placeholder."""

        def fake_base_init(self, *args, **kwargs):
            self.video_config = {}

        tokenizer = Mock(convert_tokens_to_ids=Mock(return_value=1))
        with patch.object(BaseMultimodalProcessor, "__init__", fake_base_init):
            processor = MiniMaxM3VLProcessor(
                None, None, SimpleNamespace(tokenizer=tokenizer)
            )
        prompt = (
            "<image> <|image|> <|image_pad|> <video> <|video|> ]<]image[>[ ]<]video[>["
        )
        self.assertEqual(
            processor.mm_tokens.get_combined_regex().findall(prompt),
            ["]<]image[>[", "]<]video[>["],
        )


class TestVisionTokenBlocks(CustomTestCase):
    def test_blocked_grouped_fn_equals_whole(self):
        """Blocking the ViT MLP and projector must not change the output (up to GEMM rounding)."""
        from sglang.srt.models.minimax_vl_common import _run_in_token_blocks

        torch.manual_seed(0)
        x = torch.randn(1, 1000, 16)
        linear = torch.nn.Linear(16, 8)

        def merge(t):  # folds each run of 4 consecutive tokens, like the patch merger
            return linear(t).unflatten(-2, (-1, 4)).mean(-2)

        # 1000 tokens in blocks of 64 leave an uneven last block of 40.
        torch.testing.assert_close(_run_in_token_blocks(merge, x, 64), merge(x))


class TestMiniMaxM31EpdPullCacheAndDecodeMetadata(_ProcessorCase):
    def _build_m31_processor(self, image_config=None, video_config=None):
        import base64
        import io

        self.setUp()
        image_processor = self.image_processor
        processor = self.processor
        processor.IM_TOKEN_ID = 10
        processor.VIDEO_TOKEN_ID = 11
        processor.IM_START_TOKEN_ID = 12
        processor.IM_END_TOKEN_ID = 13
        processor.image_config = dict(image_config or {})
        processor.video_config = dict(video_config or {})
        processor.video_fps = 1.0
        processor.video_frame_max_size = None
        processor.video_max_frames = None
        processor.feature_dtype = torch.bfloat16
        processor.processor_fingerprint = None
        processor.io_executor = None

        tok_map = {
            MiniMaxM3VLProcessor.IMAGE_TOKEN: 10,
            MiniMaxM3VLProcessor.VIDEO_TOKEN: 11,
            MiniMaxM3VLProcessor.IMAGE_START_TOKEN: 12,
            MiniMaxM3VLProcessor.IMAGE_END_TOKEN: 13,
        }

        def _encode(text, add_special_tokens=False):
            tokens = []
            idx = 0
            while idx < len(text):
                matched = False
                for tok_str, tok_id in sorted(
                    tok_map.items(), key=lambda kv: -len(kv[0])
                ):
                    if text.startswith(tok_str, idx):
                        tokens.append(tok_id)
                        idx += len(tok_str)
                        matched = True
                        break
                if not matched:
                    tokens.append(200 + (ord(text[idx]) % 50))
                    idx += 1
            return tokens

        tokenizer = SimpleNamespace(
            encode=_encode,
            convert_tokens_to_ids=lambda t: tok_map.get(t, 999),
        )
        processor._tokenizer = tokenizer
        processor._processor = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=image_processor,
            video_processor=MiniMaxM31VideoProcessor(max_size=(672, 672)),
        )
        processor.mm_tokens = SimpleNamespace(
            image_token=MiniMaxM3VLProcessor.IMAGE_TOKEN,
            image_token_id=10,
            video_token=MiniMaxM3VLProcessor.VIDEO_TOKEN,
            video_token_id=11,
        )

        def _load_single(src, modality):
            if isinstance(src, Image.Image):
                return src
            if isinstance(src, ImageData):
                src = src.url
            if isinstance(src, bytes):
                return Image.open(io.BytesIO(src)).convert("RGB")
            if isinstance(src, str) and src.startswith("data:image/"):
                raw = base64.b64decode(src.split(",", 1)[1])
                return Image.open(io.BytesIO(raw)).convert("RGB")
            raise ValueError(f"Unsupported test media source: {type(src)}")

        processor._load_single_item = _load_single

        async def _load_mm_data(prompt, image_data=None, video_data=None, **kw):
            imgs = [_load_single(item, Modality.IMAGE) for item in (image_data or [])]
            return SimpleNamespace(images=imgs, videos=[])

        async def _combine(base_output, mm_tokens=None, video_metadata=None, **kw):
            prompt_ids = kw.get("input_ids") or _encode(
                "hi ]<]image[>[ ]<]image[>[ bye"
            )
            res = processor.process_mm_data(
                None,
                images=base_output.images,
                input_ids=prompt_ids,
                images_resized=kw.get("images_resized", False),
            )
            out_ids = res["input_ids"][0].tolist()
            grids = res["image_grid_thw"]
            pix = res["pixel_values"].to(processor.feature_dtype)
            from sglang.srt.managers.req_types import MultimodalDataItem
            from sglang.srt.multimodal.processors.minimax_m3_vl import _media_token_runs

            runs = _media_token_runs(out_ids, processor.IM_TOKEN_ID)
            items = []
            offset = 0
            for idx, run in enumerate(runs):
                patch_cnt = int(grids[idx].prod().item())
                items.append(
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=pix[offset : offset + patch_cnt],
                        offsets=[run],
                        model_specific_data={"image_grid_thw": grids[idx : idx + 1]},
                    )
                )
                offset += patch_cnt
            return items, res["input_ids"][0], res

        processor.load_mm_data = _load_mm_data
        processor.process_and_combine_mm_data_async = _combine
        return processor

    @staticmethod
    def _png_data_url(width: int, height: int, seed: int = 0) -> str:
        import base64
        import io

        img = _image(width, height, seed=seed)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def test_colocated_decode_metadata_and_epd_share_exact_hash_and_tokens(self):
        from sglang.srt.multimodal.cache import snapshot_media

        colocated = self._build_m31_processor()
        decode_meta = self._build_m31_processor(
            video_config={"fps": 2.0, "max_frames": 64}
        )
        epd_enc = self._build_m31_processor()

        img_a = self._png_data_url(500, 900, seed=7)
        img_b = ImageData(
            url=self._png_data_url(1500, 1000, seed=11), max_long_side_pixel=252
        )
        sources = [img_a, img_b]
        digests = [snapshot_media(s).content_digest for s in sources]
        prompt_ids = [101, 10, 102, 10, 103]

        full_out = asyncio.run(
            colocated.process_mm_data_async(
                image_data=sources,
                audio_data=None,
                input_text=list(prompt_ids),
                request_obj=SimpleNamespace(mm_content_hashes=digests, video_data=None),
            )
        )

        # Decode metadata path must NEVER decode pixels or touch image_processor.__call__
        decode_meta.load_mm_data = AsyncMock(
            side_effect=AssertionError("decode metadata must not load pixels")
        )
        meta_out = asyncio.run(
            decode_meta.process_mm_metadata_async(
                image_data=sources,
                audio_data=None,
                input_text=list(prompt_ids),
                request_obj=SimpleNamespace(mm_content_hashes=digests, video_data=None),
            )
        )
        self.assertIsNotNone(meta_out)
        self.assertEqual(
            colocated._ensure_processor_fingerprint(),
            decode_meta._ensure_processor_fingerprint(),
        )
        self.assertEqual(meta_out.input_ids, full_out.input_ids)
        self.assertEqual(meta_out.padded_input_ids, full_out.padded_input_ids)

        # EPD identity + preprocess + build_epd_image_output must match bit-for-bit
        epd_grids = []
        epd_hashes = []
        for idx, (src, dig) in enumerate(zip(sources, digests)):
            snap, plan, grid, item_hash = epd_enc.epd_image_identity(src, dig)
            epd_grids.append(grid)
            epd_hashes.append(item_hash)
            pix, grid_thw = epd_enc.epd_preprocess_image(snap, plan)
            self.assertEqual(grid_thw.tolist(), [grid])
            torch.testing.assert_close(pix, full_out.mm_items[idx].feature)

        epd_out = epd_enc.build_epd_image_output(
            prompt_ids,
            torch.tensor(epd_grids, dtype=torch.long),
            epd_hashes,
            owners=[0, 1],
            hidden_size=64,
            dtype=torch.bfloat16,
            cache_keys=[f"ns:{h:x}" for h in epd_hashes],
        )
        self.assertEqual(epd_out.input_ids, full_out.input_ids)
        self.assertEqual(epd_out.padded_input_ids, full_out.padded_input_ids)
        for full_it, meta_it, epd_it in zip(
            full_out.mm_items, meta_out.mm_items, epd_out.mm_items
        ):
            self.assertEqual(full_it.hash, meta_it.hash)
            self.assertEqual(full_it.hash, epd_it.hash)
            self.assertEqual(full_it.pad_value, meta_it.pad_value)
            self.assertEqual(full_it.pad_value, epd_it.pad_value)
            self.assertEqual(full_it.offsets, meta_it.offsets)
            self.assertEqual(full_it.offsets, epd_it.offsets)
            self.assertIsNone(meta_it.feature)

        # Mismatched content hash is rejected cleanly on both metadata and EPD identity
        with self.assertRaisesRegex(ValueError, "content hash"):
            epd_enc.epd_image_identity(img_a, digests[1])

    def test_language_only_skips_vision_tower_unless_adaptive_dispatch(self):
        from sglang.srt.models import minimax_m3_vl as m3_model_mod

        fake_cfg = SimpleNamespace(
            vision_config={"hidden_size": 64, "image_size": 56, "patch_size": 14},
            text_config=SimpleNamespace(hidden_size=128, vocab_size=256),
            projector_hidden_size=128,
            encoder_only=False,
            language_only=True,
            language_model_only=False,
        )
        for model_cls in (m3_model_mod.MiniMaxM3SparseForConditionalGeneration,):
            with (
                patch.object(
                    m3_model_mod,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        pp_group=SimpleNamespace(is_last_rank=False),
                        enable_dp_lm_head=False,
                    ),
                ),
                patch.object(
                    m3_model_mod,
                    "get_mm",
                    return_value=SimpleNamespace(mm_enable_dp_encoder=False),
                ),
                patch.object(
                    m3_model_mod, "get_num_fused_shared_experts", return_value=0
                ),
                patch.object(
                    m3_model_mod.CLIPVisionConfig,
                    "from_dict",
                    return_value=SimpleNamespace(hidden_size=64),
                ),
                patch.object(
                    m3_model_mod, "MiniMaxM3Model", return_value=torch.nn.Identity()
                ),
                patch.object(
                    m3_model_mod,
                    "MiniMaxVLVisionModel",
                    side_effect=lambda *a, **kw: torch.nn.Linear(4, 4),
                ),
                patch.object(
                    m3_model_mod, "LogitsProcessor", return_value=torch.nn.Identity()
                ),
            ):
                with patch.object(
                    m3_model_mod,
                    "get_disagg",
                    return_value=SimpleNamespace(
                        enable_adaptive_dispatch_to_encoder=False
                    ),
                ):
                    lang_only_model = model_cls(fake_cfg, quant_config=None)
                    self.assertIsNone(lang_only_model.vision_tower)
                    with self.assertRaisesRegex(RuntimeError, "--language-only"):
                        lang_only_model._require_vision_tower()

                with patch.object(
                    m3_model_mod,
                    "get_disagg",
                    return_value=SimpleNamespace(
                        enable_adaptive_dispatch_to_encoder=True
                    ),
                ):
                    adaptive_model = model_cls(fake_cfg, quant_config=None)
                    self.assertIsNotNone(adaptive_model.vision_tower)

    def test_get_processor_preserves_m31_image_processor_under_pil_backend(self):
        import json
        import tempfile
        from pathlib import Path

        from sglang.srt.hf_transformers import processor as proc_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "preprocessor_config.json").write_text(
                json.dumps(
                    {
                        "processor_class": "AbabProcessor",
                        "auto_map": {
                            "AutoImageProcessor": "image_processor.ImageProcessor",
                            "AutoProcessor": "processing_abab.LlavaProcessor",
                        },
                        "size": [672, 672],
                        "patch_size": 14,
                        "img_token_compression_config": {
                            "spatial_merge_size": 2,
                            "temporal_patch_size": 2,
                        },
                    }
                )
            )
            from transformers import PreTrainedTokenizerFast

            fake_cfg = SimpleNamespace(model_type="minimax_m3_vl")
            fake_tok = Mock(spec=PreTrainedTokenizerFast)
            fake_tok.chat_template = None
            fake_tok.get_added_vocab.return_value = {}
            with (
                patch.object(
                    proc_mod.AutoConfig, "from_pretrained", return_value=fake_cfg
                ),
                patch.object(proc_mod, "get_tokenizer", return_value=fake_tok),
                patch.object(
                    proc_mod.AutoImageProcessor, "from_pretrained"
                ) as auto_img_mock,
            ):
                loaded = proc_mod.get_processor(
                    tmpdir,
                    trust_remote_code=True,
                    image_processor_backend="pil",
                )
            auto_img_mock.assert_not_called()
            self.assertIsInstance(loaded.image_processor, MiniMaxM31ImageProcessor)
            self.assertEqual(loaded.image_processor.merge_size, 2)


if __name__ == "__main__":
    unittest.main()
