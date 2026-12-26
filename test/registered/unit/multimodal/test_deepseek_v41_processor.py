"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""

import asyncio
import base64
import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
    AscendImagePreprocessor,
    _resize_filters,
    decode_rgb,
    materialize_image_npu,
    normalize_patches,
    prepare_image_npu,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    PACKED_PATCHES_KEY,
    image_token_types,
    materialize_image_gpu,
    patchify_image,
    plan_image_grid,
    prepare_image_gpu,
    unpack_patches,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import (
    DeepseekV41ImageProcessor,
    _pack_patches,
)
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN, DeepSeekRecipe
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
SIZES = {"wide": (640, 320), "tall": (320, 640), "square": (560, 560)}


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


def _png(name):
    buffer = io.BytesIO()
    Image.new("RGB", SIZES[name], (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _image(name):
    return {"type": "image_url", "image_url": {"url": _png(name)}}


def _text(value):
    return {"type": "text", "text": value}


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
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        for data in (
            self._encode("JPEG", exif=exif),
            self._encode("PNG", exif=exif),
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
    # The public Flash-1017 vision configuration permits these aspect ratios.
    config = SimpleNamespace(
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )

    def test_narrow_image_retains_one_pixel_of_content(self):
        for size in ((1, 50_000), (100_000, 1)):
            with self.subTest(size=size):
                image = Image.new("RGB", size, "white")
                pixels, plan, lh, lw = prepare_image_gpu(image, self.config)
                self.assertEqual(
                    min(plan["resize_h"], plan["resize_w"]),
                    1,
                    "The resize would discard the source image",
                )
                pil_patches, _, _, pil_lh, pil_lw = patchify_image(image, self.config)
                self.assertEqual((lh, lw), (pil_lh, pil_lw))
                self.assertEqual(
                    (pil_patches[:, 0] == 1).sum().item(),
                    max(plan["resize_h"], plan["resize_w"]),
                )
                # CPU and CUDA normalization can differ by one BF16 step
                # at the gray padding value.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan),
                    pil_patches,
                    rtol=0,
                    atol=2**-15,
                )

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

    def test_one_pixel_wide_image_resize_preserves_pixel_values(self):
        """Resize a varying column to detect errors hidden by constant colors."""
        rng = torch.Generator().manual_seed(2026)
        for height in (20_000, 50_000):
            with self.subTest(height=height):
                rgb = torch.randint(
                    256, (height, 1, 3), generator=rng, dtype=torch.uint8
                )
                image = Image.fromarray(rgb.numpy())
                pixels, plan, _, _ = prepare_image_gpu(image, self.config)
                expected, *_ = patchify_image(image, self.config)
                # Allow one uint8 level after interpolation and BF16 rounding.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan), expected, rtol=0, atol=3 / 256
                )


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


class TestDeepseekV41ImageProcessor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())
        cls.image_token_id = cls.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        cls.recipe = DeepSeekRecipe.from_hf_tokenizer("dsv41", cls.tokenizer)

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            image_processor_backend="pil",
            mm_process_config={},
        )
        publish(args, role="tokenizer")
        # Vision values from the V4.1 checkpoint config.
        self.config = SimpleNamespace(
            image_token_id=self.image_token_id,
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            vision_min_pixels=295936,
            vision_max_wh_ratio=None,
        )
        self.processor = DeepseekV41ImageProcessor(
            self.config, args, self.tokenizer, "default"
        )

    def _prompt(self, content, tools=None):
        message = {"role": "system", "content": content}
        if tools:
            message["tools"] = tools
        urls = []
        ids = self.recipe.encode(
            {
                "messages": [message, {"role": "user", "content": "hi"}],
                "thinking": False,
                "tool_choice": "auto",
            },
            image_urls=urls,
        )
        return ids, [ImageData(url=url) for url in urls]

    def _process(self, prompt, images):
        return asyncio.run(
            self.processor.process_mm_data_async(images, prompt, request_obj=None)
        )

    def _expanded(self, name):
        width, height = SIZES[name]
        llm_h, llm_w, best_height, best_width = plan_image_grid(
            width, height, self.config
        )
        return len(image_token_types(llm_h, llm_w)), best_height // 14, best_width // 14

    def test_compact_pil_transport_preserves_offsets_and_separates_identity(self):
        ids, images = self._prompt([_image("wide"), _image("tall")])
        ordinary = self._process(ids, images)
        args = ServerArgs(
            model_path="dummy",
            device="npu",
            image_processor_backend="pil",
            mm_process_config={},
        )
        self.processor = DeepseekV41ImageProcessor(
            self.config, args, self.tokenizer, "default"
        )
        ids, images = self._prompt([_image("wide"), _image("tall")])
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

    def test_tokenized_prompt_counts_placeholders_by_id(self):
        """Text that spells the image token is not an image placeholder: the prompt
        keeps it, and each image expands at its own placeholder in order. A
        request's images are patchified in one worker call; one call per image
        put the request behind every other request's work for each image."""
        literal = f"literal {IMAGE_TOKEN}"
        tool = {"function": {"name": "create_ticket", "parameters": {"type": "object"}}}
        for names, content, tools in (
            (["wide"], [_text("see"), _image("wide"), _text(literal)], [tool]),
            (["wide"], [_text("see"), _image("wide"), _text(literal)], None),
            (
                ["tall", "wide", "square"],
                [
                    _image("tall"),
                    _text("one"),
                    _image("wide"),
                    _text("two"),
                    _image("square"),
                    _text(f"{literal} {literal}"),
                ],
                [tool],
            ),
        ):
            with self.subTest(names=names, tools=bool(tools)):
                ids, images = self._prompt(content, tools)
                self.assertEqual(ids.count(self.image_token_id), len(names))
                with patch.object(
                    asyncio, "to_thread", wraps=asyncio.to_thread
                ) as to_thread:
                    output = self._process(ids, images)
                self.assertEqual(to_thread.call_count, 1)
                expected_ids, expected_offsets, expected_grids = [], [], []
                expanded = iter(self._expanded(name) for name in names)
                for token_id in ids:
                    if token_id != self.image_token_id:
                        expected_ids.append(token_id)
                        continue
                    count, vit_h, vit_w = next(expanded)
                    start = len(expected_ids)
                    expected_ids += [self.image_token_id] * count
                    expected_offsets.append([(start, start + count - 1)])
                    expected_grids.append({"n_vit_h": vit_h, "n_vit_w": vit_w})
                self.assertEqual(output.input_ids, expected_ids)
                self.assertEqual(
                    [item.offsets for item in output.mm_items], expected_offsets
                )
                self.assertEqual(
                    [item.model_specific_data for item in output.mm_items],
                    expected_grids,
                )
        ids, images = self._prompt([_image("wide"), _text(literal)])
        with self.assertRaisesRegex(
            ValueError, "1 image placeholders but 2 image inputs"
        ):
            self._process(ids, images * 2)

    def _use_npu_processor(self, *, cache_mb=0, device_resize=False, extension=None):
        from transformers import PretrainedConfig

        reset_context()
        args = ServerArgs(
            model_path="dummy",
            device="npu",
            image_processor_backend="auto",
            mm_process_config={},
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission="all",
        )
        publish(args, role="tokenizer")
        with (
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
        result = self._process(*self._prompt([_image("wide")]))
        self.assertEqual(result.mm_items[0].feature.dtype, torch.uint8)
        self.assertNotIn(GPU_PLAN_KEY, result.mm_items[0].model_specific_data)

    def test_npu_rust_decode_on_miss(self):
        ids, images = self._prompt([_image("wide")])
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
        ids, images = self._prompt([_image("wide")])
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

    def test_each_image_moves_to_the_device_before_the_next_is_prepared(self):
        """With features kept on the device, the worker copies each image to the
        device as soon as it is prepared. Copying them after the whole request was
        prepared held a host copy of every image at once, and ran the copies on
        the event loop."""
        live, peak, copy_threads = [0], [0], []
        prepare = self.processor.cpu_patchify

        class StagedPatches:
            def __init__(self, patches):
                self.patches = patches
                live[0] += 1

            def to(self, device):
                peak[0] = max(peak[0], live[0])
                live[0] -= 1
                copy_threads.append(threading.current_thread())
                return self.patches

        def staged_patchify(image, config):
            patches, *grid = prepare(image, config)
            return (StagedPatches(patches), *grid)

        ids, images = self._prompt([_image("tall"), _image("wide"), _image("square")])
        with (
            patch.object(self.processor, "cpu_patchify", staged_patchify),
            patch.object(
                DeepseekV41ImageProcessor,
                "keep_mm_features_on_device",
                new_callable=PropertyMock,
                return_value=True,
            ),
        ):
            output = self._process(ids, images)
        self.assertEqual(len(output.mm_items), 3)
        self.assertEqual(len(copy_threads), 3)
        self.assertEqual(peak[0], 1)
        self.assertNotIn(threading.current_thread(), copy_threads)

    def test_text_prompt_counts_placeholders_by_spelling(self):
        """A text prompt has only spellings, so each one needs an image."""
        output = self._process(f"see {IMAGE_TOKEN}", [ImageData(url=_png("wide"))])
        self.assertEqual(len(output.mm_items), 1)
        with self.assertRaisesRegex(ValueError, "2 image placeholders but 1 image"):
            self._process(
                f"see {IMAGE_TOKEN} literal {IMAGE_TOKEN}",
                [ImageData(url=_png("wide"))],
            )

    def test_text_prompt_rejects_images_without_placeholders(self):
        for placeholders in (0, 1):
            with self.subTest(placeholders=placeholders):
                prompt = "see " + IMAGE_TOKEN * placeholders
                images = [ImageData(url=_png(name)) for name in ("wide", "tall")]
                with self.assertRaisesRegex(
                    ValueError, f"{placeholders} image placeholders but 2 image inputs"
                ):
                    self._process(prompt, images)

    def test_conversation_resending_screenshots_matches_the_uncached_output(self):
        """With the preprocess cache on, every turn of a conversation that resends
        its screenshots gets the uncached output; a screenshot is patchified on
        first sight and when first resent, then served from the cache."""
        args = ServerArgs(
            model_path="dummy",
            image_processor_backend="pil",
            mm_process_config={},
            mm_preprocess_cache_size_mb=64,
        )
        publish(args, role="tokenizer")
        values = dict(vars(self.config))
        config = SimpleNamespace(**values, to_dict=lambda: values)
        cached = DeepseekV41ImageProcessor(config, args, self.tokenizer, "default")
        self.addCleanup(cached.shutdown)
        patchify = cached._patchify
        patchified = []

        def record(image):
            patchified.append(image.size)
            return patchify(image)

        cached._patchify = record
        turns = (["wide"], ["wide", "tall"], ["wide", "tall", "square"])
        identities = {}
        for names in turns:
            with self.subTest(names=names):
                patchified.clear()
                ids, images = self._prompt([_image(name) for name in names])
                expected = self._process(ids, images)
                output = asyncio.run(
                    cached.process_mm_data_async(images, ids, request_obj=None)
                )
                self.assertEqual(output.input_ids, expected.input_ids)
                for name, item, want in zip(names, output.mm_items, expected.mm_items):
                    self.assertEqual(item.offsets, want.offsets)
                    is_packed = bool(item.model_specific_data.get(PACKED_PATCHES_KEY))
                    self.assertEqual(is_packed, len(names) > 1)
                    expected_meta = dict(want.model_specific_data)
                    if is_packed:
                        expected_meta[PACKED_PATCHES_KEY] = True
                        self.assertEqual(item.feature.dtype, torch.uint8)
                        restored = unpack_patches(item.feature, want.feature.dtype)
                    else:
                        restored = item.feature
                    self.assertEqual(item.model_specific_data, expected_meta)
                    self.assertTrue(torch.equal(restored, want.feature))
                    # Set here, so no scheduler rank hashes the patches.
                    self.assertIsNotNone(item.identity)
                    self.assertEqual(
                        identities.setdefault(name, item.identity), item.identity
                    )
                self.assertEqual(
                    patchified,
                    {1: [SIZES["wide"]], 2: [SIZES["wide"], SIZES["tall"]]}.get(
                        len(names), [SIZES["square"]]
                    ),
                )
        # All three are cached, as uint8 at half the bytes of their bf16 patches.
        bf16_bytes = sum(item.feature.nbytes for item in expected.mm_items)
        stats = cached.mm_preprocess_cache.stats()
        self.assertEqual(stats["entries"], 3)
        self.assertLess(stats["size_bytes"], 0.6 * bf16_bytes)
        # Cache hits hand out the cached uint8 tensor directly without host copies.
        ids, images = self._prompt([_image(name) for name in turns[-1]])
        hit_output = asyncio.run(
            cached.process_mm_data_async(images, ids, request_obj=None)
        )
        for prev_item, hit_item in zip(output.mm_items, hit_output.mm_items):
            self.assertEqual(prev_item.feature.data_ptr(), hit_item.feature.data_ptr())
        cached.clear_preprocess_cache()
        self.assertEqual(cached.mm_preprocess_cache.stats()["entries"], 0)
        self.assertEqual(cached.mm_preprocess_cache.stats()["size_bytes"], 0)

    def test_only_patches_normalized_from_uint8_are_packed(self):
        pixels = torch.arange(256, dtype=torch.uint8)
        unpacked = unpack_patches(pixels)
        self.assertTrue(torch.equal(_pack_patches(unpacked), pixels))
        if torch.cuda.is_available():
            self.assertTrue(torch.equal(unpack_patches(pixels.cuda()).cpu(), unpacked))
        for value in (0.0, 2.0, -2.0, float("nan")):
            patches = torch.tensor([value], dtype=torch.bfloat16)
            self.assertIsNone(_pack_patches(patches))
        self.assertIsNone(_pack_patches(unpacked.float()))

    def test_cache_off_skips_artifact_cache_path(self):
        ids, images = self._prompt([_image("wide")])
        self.assertFalse(self.processor.mm_preprocess_cache.enabled)
        self.assertFalse(self.processor._uses_artifact_cache(images))

        def fail_if_called(*args, **kwargs):
            raise AssertionError("cache-off path must not enter artifact caching")

        self.processor._process_cached_images = fail_if_called
        output = self._process(ids, images)
        self.assertEqual(len(output.mm_items), 1)
        self.assertEqual(output.mm_items[0].feature.dtype, torch.bfloat16)
        self.assertNotIn(PACKED_PATCHES_KEY, output.mm_items[0].model_specific_data)

    def test_model_get_image_feature_unpacks_packed_patches_identically(self):
        """DeepseekV4ForCausalLM.get_image_feature restores packed uint8 patches
        bit-identically to the uncached bfloat16 patch tensor."""
        args = ServerArgs(
            model_path="dummy",
            image_processor_backend="pil",
            mm_process_config={},
            mm_preprocess_cache_size_mb=64,
            mm_preprocess_cache_admission="all",
        )
        publish(args, role="tokenizer")
        values = dict(vars(self.config))
        config = SimpleNamespace(**values, to_dict=lambda: values)
        cached = DeepseekV41ImageProcessor(config, args, self.tokenizer, "default")
        self.addCleanup(cached.shutdown)

        ids, images = self._prompt([_image("wide")])
        uncached_out = self._process(ids, images)
        cached_out = asyncio.run(
            cached.process_mm_data_async(images, ids, request_obj=None)
        )
        self.assertEqual(cached_out.mm_items[0].feature.dtype, torch.uint8)
        self.assertTrue(
            cached_out.mm_items[0].model_specific_data.get(PACKED_PATCHES_KEY)
        )

        seen_patches = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden = 8

        class _StubModel:
            config = SimpleNamespace(vision_downsample_ratio=3, hidden_size=hidden)
            image_start = torch.zeros(hidden, device=device, dtype=torch.bfloat16)
            image_newline = torch.zeros(hidden, device=device, dtype=torch.bfloat16)
            image_end = torch.zeros(hidden, device=device, dtype=torch.bfloat16)

            def vision(self, patches, h, w):
                seen_patches.append(patches.cpu())
                return patches

            def aligner(self, x, h, w):
                r = self.config.vision_downsample_ratio
                n = ((h + r - 1) // r) * ((w + r - 1) // r)
                return torch.zeros((n, hidden), device=x.device, dtype=x.dtype)

        stub = _StubModel()
        DeepseekV4ForCausalLM.get_image_feature(stub, uncached_out.mm_items)
        DeepseekV4ForCausalLM.get_image_feature(stub, cached_out.mm_items)
        self.assertEqual(len(seen_patches), 2)
        self.assertTrue(torch.equal(seen_patches[0], seen_patches[1]))

    def test_cached_processing_accepts_embedding_request_without_mm_content_hashes(
        self,
    ):
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        args = ServerArgs(
            model_path="dummy",
            image_processor_backend="pil",
            mm_process_config={},
            mm_preprocess_cache_size_mb=64,
            mm_preprocess_cache_admission="all",
        )
        publish(args, role="tokenizer")
        values = dict(vars(self.config))
        config = SimpleNamespace(**values, to_dict=lambda: values)
        cached = DeepseekV41ImageProcessor(config, args, self.tokenizer, "default")
        self.addCleanup(cached.shutdown)

        ids, images = self._prompt([_image("wide")])
        embedding_req = EmbeddingReqInput(input_ids=ids, image_data=images)
        self.assertFalse(hasattr(embedding_req, "mm_content_hashes"))
        output = asyncio.run(
            cached.process_mm_data_async(images, ids, request_obj=embedding_req)
        )
        self.assertEqual(len(output.mm_items), 1)
        self.assertEqual(output.mm_items[0].feature.dtype, torch.uint8)

    def test_empty_tokenized_prompt_rejects_images_before_loading(self):
        images = [ImageData(url=_png("wide"))]
        with self.assertRaisesRegex(
            ValueError, "0 image placeholders but 1 image input"
        ):
            self._process([], images)


if __name__ == "__main__":
    unittest.main()
