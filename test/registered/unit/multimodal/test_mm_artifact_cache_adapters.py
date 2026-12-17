import asyncio
import base64
import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from PIL import Image

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache import MultimodalPreprocessCache
from sglang.srt.multimodal.deepseek_v41_image_processing import patchify_image
from sglang.srt.multimodal.inkling2.image_processing import Inkling2ImageProcessor
from sglang.srt.multimodal.inkling2.processor import (
    Inkling2ImagePreprocessArtifact,
    Inkling2MultimodalProcessor,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.deepseek_v41 import (
    DeepseekV41ImagePreprocessArtifact,
    DeepseekV41ImageProcessor,
)
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImagePreprocessArtifact,
    Glm4vImageProcessor,
)
from sglang.srt.multimodal.processors.minimax_m3_vl import (
    MiniMaxM3ImagePreprocessArtifact,
    MiniMaxM3VLProcessor,
)
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID as INKLING_IMAGE_TOKEN_ID


def _png_data_url(
    width: int, height: int, color: tuple[int, ...], mode: str = "RGB"
) -> str:
    buf = io.BytesIO()
    Image.new(mode, (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class _StubTokenizer:
    def __init__(self, special_map: dict[str, int]):
        self._special = special_map

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    matched = (tok, tid)
                    break
            if matched is not None:
                ids.append(matched[1])
                i += len(matched[0])
            else:
                ids.append(ord(text[i]) % 90 + 10)
                i += 1
        return ids

    def decode(self, ids: list[int]) -> str:
        rev = {v: k for k, v in self._special.items()}
        return "".join(rev.get(i, "x") for i in ids)


class _StubImageProcessor:
    def __init__(self, patch_size: int = 14, merge_size: int = 2):
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.calls: list[list[tuple[int, int]]] = []

    def __call__(self, images, return_tensors="pt", **kwargs):
        sizes = [img.size for img in images]
        self.calls.append(sizes)
        grids = []
        chunks = []
        for w, h in sizes:
            gh = max(
                self.merge_size,
                (h // self.patch_size) // self.merge_size * self.merge_size,
            )
            gw = max(
                self.merge_size,
                (w // self.patch_size) // self.merge_size * self.merge_size,
            )
            grids.append([1, gh, gw])
            n_patches = gh * gw
            chunks.append(
                torch.full((n_patches, 4), float(w + h), dtype=torch.float32)
            )
        return {
            "pixel_values": torch.cat(chunks, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


def _make_m3_processor() -> tuple[MiniMaxM3VLProcessor, _StubImageProcessor]:
    proc = object.__new__(MiniMaxM3VLProcessor)
    ip = _StubImageProcessor(patch_size=14, merge_size=2)
    tok = _StubTokenizer(
        {
            "]<]image[>[": 1001,
            "]<]start of image[>[": 1002,
            "]<]end of image[>[": 1003,
            "]<]video[>[": 1004,
        }
    )
    proc._processor = SimpleNamespace(image_processor=ip, tokenizer=tok)
    proc._tokenizer = tok
    proc.image_config = {}
    proc.video_config = {}
    proc.IM_TOKEN_ID = 1001
    proc.IM_START_TOKEN_ID = 1002
    proc.IM_END_TOKEN_ID = 1003
    proc.VIDEO_TOKEN_ID = 1004
    proc.mm_tokens = MultimodalSpecialTokens(
        image_token="]<]image[>[",
        image_token_id=1001,
        video_token="]<]video[>[",
        video_token_id=1004,
    )
    proc.server_args = SimpleNamespace()
    proc.hf_config = SimpleNamespace(architectures=[])
    proc.__dict__["feature_dtype"] = torch.bfloat16
    proc._pixel_values_dtype = torch.bfloat16
    proc.io_executor = ThreadPoolExecutor(max_workers=2)
    proc.mm_processor_executor = None
    proc.mm_preprocess_cache = MultimodalPreprocessCache(max_size_bytes=64 * 1024 * 1024)
    proc.processor_fingerprint = "sha256:" + "a" * 64
    proc.trust_mm_content_hashes = False
    proc._resolve_processor = lambda p=None: (proc._processor, False)
    proc._prepare_mm_items_for_transport = lambda items: items
    return proc, ip


def _make_glm4v_processor() -> tuple[Glm4vImageProcessor, _StubImageProcessor]:
    proc = object.__new__(Glm4vImageProcessor)
    ip = _StubImageProcessor(patch_size=14, merge_size=2)
    tok = _StubTokenizer({"<|image|>": 2001, "<|video|>": 2002})
    proc._processor = SimpleNamespace(image_processor=ip, tokenizer=tok)
    proc._tokenizer = tok
    proc.hf_config = SimpleNamespace(
        architectures=[],
        vision_config=SimpleNamespace(spatial_merge_size=2),
        text_config=SimpleNamespace(),
    )
    proc.image_config = {}
    proc.video_config = {}
    proc.disable_fast_image_processor = False
    proc._pixel_values_dtype = torch.bfloat16
    proc.IMAGE_TOKEN = "<|image|>"
    proc.IM_TOKEN_ID = 2001
    proc.VIDEO_TOKEN_ID = 2002
    proc.mm_tokens = MultimodalSpecialTokens(
        image_token="<|image|>",
        image_token_id=2001,
        video_token="<|video|>",
        video_token_id=2001,
    )
    proc.io_executor = ThreadPoolExecutor(max_workers=2)
    proc.mm_processor_executor = None
    proc.mm_preprocess_cache = MultimodalPreprocessCache(max_size_bytes=64 * 1024 * 1024)
    proc.processor_fingerprint = "sha256:" + "b" * 64
    proc.trust_mm_content_hashes = False
    proc._resolve_processor = lambda p=None: (proc._processor, False)
    proc._prepare_mm_items_for_transport = lambda items: items
    return proc, ip


class _CountingInkling2ImageProcessor(Inkling2ImageProcessor):
    def __init__(self):
        super().__init__()
        self.calls: list[int] = []

    def preprocess(self, images, *args, **kwargs):
        self.calls.append(len(images))
        return super().preprocess(images, *args, **kwargs)


def _make_inkling2_processor() -> (
    tuple[Inkling2MultimodalProcessor, _CountingInkling2ImageProcessor]
):
    proc = object.__new__(Inkling2MultimodalProcessor)
    ip = _CountingInkling2ImageProcessor()
    proc.image_processor = ip
    proc.hf_config = SimpleNamespace(architectures=[])
    proc.IMAGE_TOKEN_ID = INKLING_IMAGE_TOKEN_ID
    proc._tokenizer = _StubTokenizer({"<img/>": INKLING_IMAGE_TOKEN_ID})
    proc.io_executor = ThreadPoolExecutor(max_workers=2)
    proc.mm_processor_executor = None
    proc.mm_preprocess_cache = MultimodalPreprocessCache(max_size_bytes=64 * 1024 * 1024)
    proc.processor_fingerprint = "sha256:" + "c" * 64
    proc.trust_mm_content_hashes = False
    return proc, ip


def _make_dsv41_processor() -> tuple[DeepseekV41ImageProcessor, list[tuple[int, int]]]:
    proc = object.__new__(DeepseekV41ImageProcessor)
    calls: list[tuple[int, int]] = []

    def _counting_patchify(image, args):
        calls.append(image.size)
        return patchify_image(image, args)

    proc.hf_config = SimpleNamespace(
        architectures=[],
        image_token_id=3001,
        vision_patch_size=14,
        vision_max_wh_ratio=None,
        vision_min_pixels=0,
        vision_downsample_ratio=3,
        vision_max_n_token=256,
    )
    proc.server_args = SimpleNamespace(base_gpu_id=0)
    proc._feature_transport = SimpleNamespace(keep_mm_features_on_device=False)
    proc.image_token_id = 3001
    proc._processor = _StubTokenizer({"<image>": 3001})
    proc._tokenizer = proc._processor
    proc.mm_tokens = MultimodalSpecialTokens(
        image_token="<image>",
        image_token_id=3001,
    )
    proc.preprocess_backend = "cpu"
    proc.cpu_patchify = _counting_patchify
    proc.io_executor = ThreadPoolExecutor(max_workers=2)
    proc.mm_processor_executor = None
    proc.mm_preprocess_cache = MultimodalPreprocessCache(max_size_bytes=64 * 1024 * 1024)
    proc.processor_fingerprint = "sha256:" + "d" * 64
    proc.trust_mm_content_hashes = False
    proc.validate_mm_data = lambda data: None
    proc._prepare_mm_items_for_transport = lambda items: items
    return proc, calls


class TestMultimodalArtifactCacheAdapters(unittest.TestCase):
    def _assert_cache_off_on_parity(
        self,
        proc,
        off_out: MultimodalProcessorOutput,
        on_out: MultimodalProcessorOutput,
    ) -> None:
        proc.finalize_cache_identities(off_out)
        proc.finalize_cache_identities(on_out)
        self.assertEqual(off_out.input_ids, on_out.input_ids)
        self.assertEqual(len(off_out.mm_items), len(on_out.mm_items))
        for off_item, on_item in zip(off_out.mm_items, on_out.mm_items):
            off_item.set_pad_value()
            on_item.set_pad_value()
            self.assertEqual(off_item.offsets, on_item.offsets)
            self.assertEqual(off_item.feature.dtype, on_item.feature.dtype)
            self.assertEqual(off_item.feature.shape, on_item.feature.shape)
            self.assertTrue(torch.equal(off_item.feature, on_item.feature))
            self.assertEqual(off_item.identity, on_item.identity)
            self.assertEqual(off_item.pad_values, on_item.pad_values)
        off_padded = MultimodalProcessorOutput.build_padded_input_ids(
            off_out.input_ids, off_out.mm_items
        )
        on_padded = MultimodalProcessorOutput.build_padded_input_ids(
            on_out.input_ids, on_out.mm_items
        )
        self.assertEqual(off_padded, on_padded)

    def test_m3_cache_hit_partial_hit_and_max_long_side_isolation(self):
        proc, ip = _make_m3_processor()
        try:
            img_a = _png_data_url(560, 280, (255, 0, 0))
            img_b = _png_data_url(280, 280, (0, 255, 0))
            req = SimpleNamespace(video_data=None, audio_data=None)

            # 1. Cold miss populates cache
            out1 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    audio_data=None,
                    input_text="hi ]<]image[>[",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 1)
            self.assertEqual(out1.mm_items[0].feature.dtype, torch.bfloat16)

            # 2. Identical second request hits cache (no extra image_processor call)
            out2 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    audio_data=None,
                    input_text="hi ]<]image[>[",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 1)
            self.assertEqual(out1.input_ids, out2.input_ids)
            self.assertEqual(out1.mm_items[0].identity, out2.mm_items[0].identity)

            # 3. Same image with different max_long_side_pixel must NOT collide
            out3 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a, max_long_side_pixel=280)],
                    audio_data=None,
                    input_text="hi ]<]image[>[",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 2)
            self.assertNotEqual(out1.input_ids, out3.input_ids)
            self.assertNotEqual(out1.mm_items[0].identity, out3.mm_items[0].identity)

            # 4. Partial hit [img_a, img_b]: only img_b is preprocessed, order preserved
            out4 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a), ImageData(url=img_b)],
                    audio_data=None,
                    input_text="a ]<]image[>[ b ]<]image[>[",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 3)
            self.assertEqual(len(ip.calls[-1]), 1)
            self.assertEqual(len(out4.mm_items), 2)
            self.assertEqual(out4.mm_items[0].identity, out1.mm_items[0].identity)
            self.assertNotEqual(out4.mm_items[0].identity, out4.mm_items[1].identity)

            # Verify identity & pad_values match uncached MultimodalDataItem exactly
            uncached_item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=out1.mm_items[0].feature.clone(),
                offsets=list(out1.mm_items[0].offsets),
                model_specific_data=dict(out1.mm_items[0].model_specific_data),
            )
            uncached_out = MultimodalProcessorOutput(
                input_ids=list(out1.input_ids),
                mm_items=[uncached_item],
                im_token_id=proc.IM_TOKEN_ID,
            )
            self._assert_cache_off_on_parity(proc, uncached_out, out1)
            self._assert_cache_off_on_parity(proc, uncached_out, out2)
        finally:
            proc.io_executor.shutdown(wait=True)

    def test_glm4v_cache_hit_partial_hit_and_missing_placeholder(self):
        proc, ip = _make_glm4v_processor()
        try:
            img_a = _png_data_url(280, 280, (10, 20, 30))
            img_b = _png_data_url(560, 280, (40, 50, 60))
            req = SimpleNamespace(video_data=None, audio_data=None)

            out1 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    input_text="describe <|image|>",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 1)
            self.assertEqual(out1.mm_items[0].feature.dtype, torch.bfloat16)

            # Exact hit
            out2 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    input_text="describe <|image|>",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 1)

            # Verify GLM-4V feature dtype + identity + pad_values match uncached path
            uncached_item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=out1.mm_items[0].feature.clone(),
                offsets=list(out1.mm_items[0].offsets),
                model_specific_data=dict(out1.mm_items[0].model_specific_data),
            )
            uncached_out = MultimodalProcessorOutput(
                input_ids=list(out1.input_ids),
                mm_items=[uncached_item],
                im_token_id=proc.IM_TOKEN_ID,
            )
            self._assert_cache_off_on_parity(proc, uncached_out, out1)
            self._assert_cache_off_on_parity(proc, uncached_out, out2)

            # Partial hit [img_a, img_b]
            out3 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a), ImageData(url=img_b)],
                    input_text="1 <|image|> 2 <|image|>",
                    request_obj=req,
                )
            )
            self.assertEqual(len(ip.calls), 2)
            self.assertEqual(len(ip.calls[-1]), 1)
            self.assertEqual(len(out3.mm_items), 2)
            self.assertEqual(out3.mm_items[0].identity, out1.mm_items[0].identity)

            # Missing placeholder raises ValueError
            with self.assertRaises(ValueError):
                asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[ImageData(url=img_a)],
                        input_text="no placeholder here",
                        request_obj=req,
                    )
                )
        finally:
            proc.io_executor.shutdown(wait=True)

    def test_inkling2_cache_hit_partial_hit_and_rgba_parity(self):
        proc, ip = _make_inkling2_processor()
        try:
            # Semi-transparent RGBA image verifies checkerboard overlay parity with assemble()
            img_rgba = _png_data_url(80, 40, (200, 100, 50, 128), mode="RGBA")
            img_rgb = _png_data_url(40, 40, (30, 140, 220), mode="RGB")
            ids_one = [11, INKLING_IMAGE_TOKEN_ID, 22]
            ids_two = [11, INKLING_IMAGE_TOKEN_ID, 22, INKLING_IMAGE_TOKEN_ID, 33]

            expected = proc.assemble(ids_one, [ImageData(url=img_rgba)])
            self.assertEqual(ip.calls, [1])

            req1 = SimpleNamespace(input_ids=ids_one, video_data=None)
            out1 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_rgba)],
                    request_obj=req1,
                )
            )
            self.assertEqual(ip.calls, [1, 1])
            self._assert_cache_off_on_parity(proc, expected, out1)
            self.assertTrue(
                torch.equal(
                    out1.mm_items[0].model_specific_data["vision_grid_thw"],
                    expected.mm_items[0].model_specific_data["vision_grid_thw"],
                )
            )

            # Second identical request hits cache
            out2 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_rgba)],
                    request_obj=req1,
                )
            )
            self.assertEqual(ip.calls, [1, 1])
            self._assert_cache_off_on_parity(proc, expected, out2)

            # Partial hit [img_rgba, img_rgb]: only img_rgb preprocessed
            req2 = SimpleNamespace(input_ids=ids_two, video_data=None)
            out3 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_rgba), ImageData(url=img_rgb)],
                    request_obj=req2,
                )
            )
            self.assertEqual(ip.calls, [1, 1, 1])
            self.assertEqual(len(out3.mm_items), 2)
            self.assertEqual(out3.mm_items[0].identity, out1.mm_items[0].identity)
            self.assertNotEqual(out3.mm_items[0].identity, out3.mm_items[1].identity)

            # Mismatched placeholder count raises ValueError before preprocessing
            req_bad = SimpleNamespace(input_ids=[11, 22], video_data=None)
            with self.assertRaises(ValueError):
                asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[ImageData(url=img_rgb)],
                        request_obj=req_bad,
                    )
                )
        finally:
            proc.io_executor.shutdown(wait=True)

    def test_deepseek_v41_cache_hit_partial_hit_and_placeholder_check(self):
        proc, calls = _make_dsv41_processor()
        try:
            img_a = _png_data_url(84, 42, (20, 80, 180))
            img_b = _png_data_url(42, 42, (180, 40, 20))
            req = SimpleNamespace()

            out1 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    input_text=[10, 3001, 20],
                    request_obj=req,
                )
            )
            self.assertEqual(calls, [(84, 42)])

            # Cache hit
            out2 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a)],
                    input_text=[10, 3001, 20],
                    request_obj=req,
                )
            )
            self.assertEqual(calls, [(84, 42)])

            # Verify Cache Off vs Cache On (Cold + Hit) full parity
            saved_cache = proc.mm_preprocess_cache
            proc.mm_preprocess_cache = None
            try:
                off_out = asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[ImageData(url=img_a)],
                        input_text=[10, 3001, 20],
                        request_obj=req,
                    )
                )
            finally:
                proc.mm_preprocess_cache = saved_cache
            self._assert_cache_off_on_parity(proc, off_out, out1)
            self._assert_cache_off_on_parity(proc, off_out, out2)

            # Partial hit [img_a, img_b]
            out3 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[ImageData(url=img_a), ImageData(url=img_b)],
                    input_text=[10, 3001, 20, 3001, 30],
                    request_obj=req,
                )
            )
            self.assertEqual(calls, [(84, 42), (84, 42), (42, 42)])
            self.assertEqual(len(out3.mm_items), 2)
            self.assertEqual(out3.mm_items[0].identity, out1.mm_items[0].identity)
            self.assertNotEqual(out3.mm_items[0].identity, out3.mm_items[1].identity)

            # Placeholder mismatch raises ValueError
            with self.assertRaises(ValueError):
                asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[ImageData(url=img_a)],
                        input_text=[10, 20],
                        request_obj=req,
                    )
                )
        finally:
            proc.io_executor.shutdown(wait=True)

    def test_artifact_cache_value_retains_cpu_tensors(self):
        cpu_tensor = torch.ones((4, 4), dtype=torch.bfloat16)
        m3_art = MiniMaxM3ImagePreprocessArtifact(
            content_digest="sha256:" + "0" * 64,
            artifact_key="sha256:" + "1" * 64,
            feature_hash=123,
            feature=cpu_tensor,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        self.assertTrue(m3_art.has_feature)
        self.assertIs(m3_art.cache_value(), m3_art)

        glm_art = Glm4vImagePreprocessArtifact(
            content_digest="sha256:" + "0" * 64,
            artifact_key="sha256:" + "2" * 64,
            feature_hash=456,
            feature=cpu_tensor,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        self.assertTrue(glm_art.has_feature)
        self.assertIs(glm_art.cache_value(), glm_art)

        ink_art = Inkling2ImagePreprocessArtifact(
            content_digest="sha256:" + "0" * 64,
            artifact_key="sha256:" + "3" * 64,
            feature_hash=789,
            legacy_hash=789,
            num_tokens=2,
            feature=cpu_tensor,
            vision_grid_thw=torch.tensor([[1, 1, 2]]),
            vision_original_thw=torch.tensor([[1, 40, 80]]),
        )
        self.assertTrue(ink_art.has_feature)
        self.assertIs(ink_art.cache_value(), ink_art)

        dsv41_art = DeepseekV41ImagePreprocessArtifact(
            content_digest="sha256:" + "0" * 64,
            artifact_key="sha256:" + "4" * 64,
            feature_hash=999,
            num_tokens=10,
            feature=cpu_tensor,
            model_specific_data={"n_vit_h": 3, "n_vit_w": 6},
        )
        self.assertTrue(dsv41_art.has_feature)
        self.assertIs(dsv41_art.cache_value(), dsv41_art)

    def test_is_preprocessed_input_inherits_base_format_check(self):
        precomputed = {"format": "precomputed_embedding", "feature": torch.zeros(1, 4)}
        processor_out = {"format": "processor_output", "pixel_values": torch.zeros(1, 4)}
        raw_url = {"url": "https://example.com/a.png"}
        for cls in (
            MiniMaxM3VLProcessor,
            Glm4vImageProcessor,
            DeepseekV41ImageProcessor,
        ):
            self.assertTrue(cls._is_preprocessed_input(precomputed))
            self.assertTrue(cls._is_preprocessed_input(processor_out))
            self.assertFalse(cls._is_preprocessed_input(raw_url))
            self.assertFalse(cls._is_preprocessed_input(ImageData(url="a.png")))


if __name__ == "__main__":
    unittest.main()
