"""Ascend image decoding, resize parity and processor cache ownership."""

import asyncio
import base64
import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image, PngImagePlugin

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
    AscendImagePreprocessor,
    _resize_filters,
    decode_rgb,
    materialize_image_npu,
    normalize_patches,
    prepare_image_npu,
)
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    PACKED_PATCHES_KEY,
    patchify_image,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import (
    DeepseekV41ImageProcessor,
)
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN
from sglang.srt.runtime_context import get_device, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


# Vision settings from the V4.1 checkpoint.
VISION_CONFIG = dict(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
)
SIZES = {"wide": (640, 320), "tall": (320, 640)}


def _png(name):
    buffer = io.BytesIO()
    Image.new("RGB", SIZES[name], (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class TestNpuImageDecode(CustomTestCase):
    @staticmethod
    def _encode(fmt, mode="RGB", **kwargs):
        image = Image.frombytes("RGB", (64, 32), bytes(range(256)) * 24)
        buffer = io.BytesIO()
        image.convert(mode).save(buffer, fmt, **kwargs)
        return buffer.getvalue()

    def test_rgb_matches_pillow(self):
        for fmt in ("JPEG", "PNG"):
            with self.subTest(fmt=fmt):
                data = self._encode(fmt)
                pixels = decode_rgb(data)
                self.assertEqual(pixels.shape, (32, 64, 3))
                self.assertTrue(pixels.flags.c_contiguous)
                with Image.open(io.BytesIO(data)) as image:
                    self.assertEqual(pixels.tobytes(), image.tobytes())

    def test_png_decoder_only_handles_plain_rgb_png(self):
        data = self._encode("PNG")
        decode_png = Mock()
        for error in (ValueError, RuntimeError):
            decode_png.side_effect = error("unsupported PNG")
            self.assertIsNone(decode_rgb(data, decode_png=decode_png))
            decode_png.assert_called_once_with(data)
            decode_png.reset_mock()

        jpeg = self._encode("JPEG")
        pixels = decode_rgb(jpeg, decode_png=decode_png)
        with Image.open(io.BytesIO(jpeg)) as image:
            self.assertEqual(pixels.tobytes(), image.tobytes())
        decode_png.assert_not_called()

    def test_defer_to_shared_loader(self):
        decode_png = Mock()
        xmp = PngImagePlugin.PngInfo()
        xmp.add_itxt("XML:com.adobe.xmp", '<rdf:Description tiff:Orientation="6"/>')
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        for data in (
            self._encode("JPEG", exif=exif),
            self._encode("PNG", exif=exif),
            self._encode("PNG", pnginfo=xmp),
            self._encode("PNG", transparency=(0, 1, 2)),
            self._encode("PNG", "RGBA"),
            self._encode("JPEG", "L"),
            self._encode("BMP"),
            b"invalid",
        ):
            self.assertIsNone(decode_rgb(data, decode_png=decode_png))
        decode_png.assert_not_called()

    def test_missing_codec(self):
        with patch("torchvision.io.decode_image", side_effect=RuntimeError):
            self.assertIsNone(decode_rgb(self._encode("JPEG")))


class TestDeepseekV41ImageResize(CustomTestCase):
    config = SimpleNamespace(**VISION_CONFIG)

    def test_npu_resize_filter_storage_and_reuse(self):
        device = torch.device("cpu")
        x, y, same = (13, 17), (31, 19), (23, 23)
        horizontal, vertical = _resize_filters(x, y, device, 1)
        tensors = [t for tap in horizontal + vertical for t in tap]
        self.assertTrue(all(t.is_contiguous() for t in tensors))
        self.assertEqual(len({t.untyped_storage().data_ptr() for t in tensors}), 1)
        self.assertIs(_resize_filters(x, y, device, 1)[0], horizontal)
        self.assertIsNot(_resize_filters(x, y, device, 2)[0], horizontal)
        first, second = _resize_filters(x, x, device, 1)
        self.assertEqual(first[0][1].data_ptr(), second[0][1].data_ptr())
        self.assertEqual(first[0][1].shape, (1, 17, 1))
        self.assertEqual(second[0][1].shape, (17, 1, 1))
        self.assertEqual(_resize_filters(same, same, device, 1), (None, None))
        self.assertIsNone(_resize_filters(same, y, device, 1)[0])
        self.assertIsNone(_resize_filters(x, same, device, 1)[1])

    def test_npu_fixed_point_resize_matches_pil(self):
        for w, h in [
            (1, 1),
            (1, 17),
            (574, 424),
            (1000, 667),
            (1000, 714),
            (714, 1000),
            (800, 800),
            (1008, 672),
            (1920, 1080),
            (2400, 1700),
        ]:
            with self.subTest(size=(w, h)):
                raw = bytes(range(256)) * ((w * h * 3 + 255) // 256)
                image = Image.frombytes("RGB", (w, h), raw[: w * h * 3])
                expected, *grid = patchify_image(image, self.config)
                pixels, plan, h0, w0, lh, lw = prepare_image_npu(image, self.config)
                self.assertEqual(grid, [h0, w0, lh, lw])
                for arch22 in (True, False):
                    with patch(
                        "sglang.srt.hardware_backend.npu.utils.is_npu_arch22",
                        return_value=arch22,
                    ):
                        actual = materialize_image_npu(pixels, plan)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_npu_bicubic_rounds_and_clips_high_contrast_edges(self):
        # A sharp step produces both negative and above-white filter outputs.
        # Odd dimensions also exercise asymmetric padding.
        image = Image.new("RGB", (315, 213), "black")
        dx, dy = image.width // 4, image.height // 4
        image.paste("white", (dx, dy, image.width - dx, image.height - dy))
        pixels, plan, *_ = prepare_image_npu(image, self.config)
        original = pixels.clone()
        expected, *_ = patchify_image(image, self.config)
        actual = materialize_image_npu(pixels, plan)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(pixels, original))

    def test_rgb_staging_skips_conversion_and_owns_its_pixels(self):
        image = Image.new("RGB", (640, 480), (10, 120, 200))
        with patch.object(image, "convert", wraps=image.convert) as convert:
            pixels, *_ = prepare_image_npu(image, self.config)
            convert.assert_not_called()
        # The caller can reuse the image after handing the tensor to a worker.
        image.putpixel((0, 0), (0, 0, 0))
        self.assertEqual(pixels[0, 0].tolist(), [10, 120, 200])
        pixels[0, 1].zero_()
        self.assertEqual(image.getpixel((1, 0)), (10, 120, 200))

    def test_non_rgb_staging_uses_pillow_conversion(self):
        for mode in ("L", "RGBA", "CMYK"):
            with self.subTest(mode=mode):
                image = Image.new("RGB", (640, 480), (10, 120, 200)).convert(mode)
                pixels, *_ = prepare_image_npu(image, self.config)
                self.assertEqual(
                    tuple(pixels[0, 0].tolist()), image.convert("RGB").getpixel((0, 0))
                )

    def test_npu_large_downscale_stays_on_cpu(self):
        image = Image.new("RGB", (3200, 2400))
        self.assertIsNone(prepare_image_npu(image, self.config))


class TestParallelImagePreparation(unittest.IsolatedAsyncioTestCase):
    async def prepare(self, images, build):
        entries = [SimpleNamespace(media=image) for image in images]
        return await AscendImagePreprocessor.prepare_batch(
            entries, lambda batch: [build(entry) for entry in batch]
        )

    async def test_placeholder_order_across_groups(self):
        second_done = threading.Event()

        def build(entry):
            if entry.media == 0:
                self.assertTrue(second_done.wait(timeout=5))
            if entry.media == 1:
                second_done.set()
            return entry.media

        images = list(range(9))
        self.assertEqual(await self.prepare(images, build), images)

    async def test_shared_lazy_image_is_not_loaded_concurrently(self):
        shared = object()
        with patch("asyncio.to_thread", wraps=asyncio.to_thread) as worker:
            images = [shared, shared]
            self.assertEqual(await self.prepare(images, lambda e: e.media), images)
        worker.assert_awaited_once()

    async def test_worker_error_propagates(self):
        def build(entry):
            raise ValueError("bad image")

        with self.assertRaisesRegex(ValueError, "bad image"):
            await self.prepare([1, 2], build)


class TestAscendImageProcessor(CustomTestCase):
    def setUp(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        # These tests start from token IDs and need only the image placeholder.
        backend = Tokenizer(models.WordLevel({"text": 0, IMAGE_TOKEN: 1}))
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            image_processor_backend="pil",
            mm_process_config={},
        )
        publish(args, role="tokenizer")
        self.config = SimpleNamespace(
            image_token_id=self.image_token_id, **VISION_CONFIG
        )
        self.processor = DeepseekV41ImageProcessor(
            self.config, args, self.tokenizer, "default"
        )

    def _prompt(self, *names):
        images = [ImageData(url=_png(name)) for name in names]
        return [0, *([self.image_token_id] * len(names)), 0], images

    def _process(self, prompt, images):
        return asyncio.run(
            self.processor.process_mm_data_async(images, prompt, request_obj=None)
        )

    def test_compact_pil_transport_preserves_offsets_and_separates_identity(self):
        ids, images = self._prompt("wide", "tall")
        ordinary = self._process(ids, images)
        with get_device().override(device="npu"):
            self.processor = DeepseekV41ImageProcessor(
                self.config, self.processor.server_args, self.tokenizer, "default"
            )
        ids, images = self._prompt("wide", "tall")
        compact = self._process(ids, images)
        self.assertEqual(ordinary.input_ids, compact.input_ids)
        self.assertEqual(len(compact.mm_items), 2)
        for old, new in zip(ordinary.mm_items, compact.mm_items, strict=True):
            self.assertEqual(old.offsets, new.offsets)
            self.assertEqual(new.model_specific_data, old.model_specific_data)
            self.assertEqual(new.feature.dtype, torch.uint8)
            self.assertEqual(new.feature.nbytes * 2, old.feature.nbytes)
            self.assertTrue(torch.equal(normalize_patches(new.feature), old.feature))
            old.set_pad_value()
            new.set_pad_value()
            self.assertNotEqual(old.identity, new.identity)

    def _use_npu_processor(self, *, cache_mb=0, device_resize=False, extension=None):
        from transformers import PretrainedConfig

        reset_context()
        args = ServerArgs(
            model_path="dummy",
            image_processor_backend="auto",
            mm_process_config={},
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission="all",
        )
        publish(args, role="tokenizer")
        with (
            get_device().override(device="npu"),
            envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(device_resize),
            patch(
                "sglang.srt.multimodal.processors.deepseek_v41.load_rust_extension",
                return_value=extension,
                side_effect=ImportError if extension is None else None,
            ),
        ):
            self.processor = DeepseekV41ImageProcessor(
                PretrainedConfig(**vars(self.config)), args, self.tokenizer, "default"
            )

    def test_npu_auto_uses_byte_patches_when_rust_is_unavailable(self):
        self._use_npu_processor()
        result = self._process(*self._prompt("wide"))
        self.assertEqual(result.mm_items[0].feature.dtype, torch.uint8)
        self.assertNotIn(GPU_PLAN_KEY, result.mm_items[0].model_specific_data)

    def test_npu_rust_decode_on_miss(self):
        ids, images = self._prompt("wide")
        reference = self._process(ids, images)
        patches = reference.mm_items[0].feature
        resize = Mock(return_value=patches.view(torch.uint16).flatten().numpy())
        rgb = torch.tensor([10, 120, 200], dtype=torch.uint8).repeat(320 * 640)
        decode_png = Mock(return_value=(320, 640, rgb.numpy()))
        extension = SimpleNamespace(
            dsv41=SimpleNamespace(resize_patchify=resize),
            common=SimpleNamespace(image_decode_rgb=decode_png),
        )
        for budget in (0, 32):
            self._use_npu_processor(cache_mb=budget, extension=extension)
            decode_png.reset_mock()
            for _ in range(2):
                result = self._process(ids, images)
                self.assertEqual(result.input_ids, reference.input_ids)
                item = result.mm_items[0]
                self.assertEqual(
                    bool(item.model_specific_data.get(PACKED_PATCHES_KEY)), bool(budget)
                )
                actual = normalize_patches(item.feature) if budget else item.feature
                torch.testing.assert_close(actual, patches, rtol=0, atol=0)
            self.assertEqual(decode_png.call_count, 1 if budget else 2)
            pixels = resize.call_args.args[0]
            self.assertEqual(pixels.shape, (320, 640, 3))
            self.assertEqual(pixels[0, 0].tolist(), [10, 120, 200])
            self.processor.clear_preprocess_cache()

            if not budget:
                self._check_uncached_decode_batches(images, decode_png)

    def _check_uncached_decode_batches(self, images, decode_png):
        prepare = self.processor.prepare_media_artifacts_without_cache
        build = self.processor._run_preprocess_and_build_artifact_batch
        limit = self.processor.uncached_media_batch_size
        decoded = []

        async def record(entries):
            decoded.append(decode_png.call_count)
            return await build(entries)

        decode_png.reset_mock()
        sources = images * (limit + 1)
        with patch.object(
            self.processor, "_run_preprocess_and_build_artifact_batch", record
        ):
            artifacts = asyncio.run(prepare(sources))
        self.assertEqual(len(artifacts), len(sources))
        self.assertEqual(decoded, [limit, limit + 1])

        hashes = [None] * limit + ["sha256:" + "0" * 64]
        with self.assertRaisesRegex(ValueError, rf"media_data\[{limit}\]"):
            asyncio.run(prepare(sources, content_hashes=hashes))

    def test_npu_cached_rgb_plan_is_request_local(self):
        ids, images = self._prompt("wide")
        ref = self._process(ids, images)
        self._use_npu_processor(cache_mb=32, device_resize=True)
        first = self._process(ids, images).mm_items[0]
        self.assertEqual(first.feature.dtype, torch.uint8)
        self.assertEqual(tuple(first.feature.shape), (320, 640, 3))
        first.model_specific_data[GPU_PLAN_KEY].clear()
        result = self._process(ids, images)
        self.assertEqual(result.input_ids, ref.input_ids)
        item = result.mm_items[0]
        self.assertEqual(first.cache_key, item.cache_key)
        actual = materialize_image_npu(
            item.feature, item.model_specific_data[GPU_PLAN_KEY]
        )
        torch.testing.assert_close(actual, ref.mm_items[0].feature, rtol=0, atol=0)
        self.processor.clear_preprocess_cache()


if __name__ == "__main__":
    unittest.main()
