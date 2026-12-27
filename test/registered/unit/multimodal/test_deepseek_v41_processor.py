"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""

import asyncio
import base64
import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
from PIL import Image

from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    PACKED_PATCHES_KEY,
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
            model_path="dummy", image_processor_backend="pil", mm_process_config={}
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
        patch_size = self.config.vision_patch_size
        count = llm_h * (llm_w + 1) + 2
        return count, best_height // patch_size, best_width // patch_size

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
                original = ids.copy()
                with (
                    patch.object(self.tokenizer, "decode", side_effect=AssertionError),
                    patch.object(
                        asyncio, "to_thread", wraps=asyncio.to_thread
                    ) as to_thread,
                ):
                    output = self._process(ids, images)
                self.assertEqual(ids, original)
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

        self.processor.prepare_media_artifacts = fail_if_called
        output = self._process(ids, images)
        self.assertEqual(len(output.mm_items), 1)
        self.assertEqual(output.mm_items[0].feature.dtype, torch.bfloat16)
        self.assertNotIn(PACKED_PATCHES_KEY, output.mm_items[0].model_specific_data)

    def test_model_get_image_feature_unpacks_packed_patches_identically(self):
        """Cached and uncached patches must yield the same rows and delimiters."""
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

        start_marker, newline, end_marker = -1, -2, -3

        class _StubModel:
            use_data_parallel = False
            _encode_spans = DeepseekV4ForCausalLM._encode_spans
            config = SimpleNamespace(vision_downsample_ratio=3, hidden_size=hidden)
            image_start, image_newline, image_end = (
                torch.full((hidden,), value, device=device, dtype=torch.bfloat16)
                for value in (start_marker, newline, end_marker)
            )

            def vision(self, patches, h, w):
                seen_patches.append(patches.cpu())
                return patches

            def aligner(self, x, h, w):
                r = self.config.vision_downsample_ratio
                n = ((h + r - 1) // r) * ((w + r - 1) // r)
                values = torch.arange(n, device=x.device, dtype=torch.float32)
                return values[:, None].expand(-1, hidden)

        stub = _StubModel()
        height, width, _, _ = plan_image_grid(*SIZES["wide"], self.config)
        # Each row, including the last one, ends with a newline.
        expected = [start_marker]
        for row in range(height):
            expected.extend(range(row * width, (row + 1) * width))
            expected.append(newline)
        expected.append(end_marker)
        expected = torch.tensor(expected, device=device, dtype=torch.bfloat16)
        for output in (uncached_out, cached_out):
            (span,) = DeepseekV4ForCausalLM.get_image_feature(stub, output.mm_items)
            start, end = output.mm_items[0].offsets[0]
            self.assertEqual(span.shape, (end - start + 1, hidden))
            torch.testing.assert_close(
                span, expected[:, None].expand_as(span), rtol=0, atol=0
            )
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
