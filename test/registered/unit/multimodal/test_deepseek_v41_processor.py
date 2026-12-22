"""DeepSeek-V4.1 image placeholders and preprocess-cache reuse."""

import asyncio
import base64
import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
from PIL import Image
from transformers import PretrainedConfig

from sglang.srt.multimodal.deepseek_v41_image_processing import (
    image_token_types,
    materialize_image_gpu,
    patchify_image,
    plan_image_grid,
    prepare_image_gpu,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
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
        self.config = PretrainedConfig(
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
                self.processor.mm_preprocess_cache.clear()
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

    def test_empty_tokenized_prompt_rejects_images_before_loading(self):
        images = [ImageData(url=_png("wide"))]
        with self.assertRaisesRegex(
            ValueError, "0 image placeholders but 1 image input"
        ):
            self._process([], images)

    def test_cached_path_matches_uncached(self):
        """The preprocess cache must compose the same request as the uncached path."""
        ids, images = self._prompt([_image("wide"), _text("and"), _image("tall")])
        cached = self._process(ids, images)
        with patch.object(self.processor.mm_preprocess_cache, "max_size_bytes", 0):
            uncached = self._process(ids, images)
        self.assertEqual(cached.input_ids, uncached.input_ids)
        for cached_item, uncached_item in zip(
            cached.mm_items, uncached.mm_items, strict=True
        ):
            self.assertEqual(cached_item.offsets, uncached_item.offsets)
            self.assertEqual(
                cached_item.model_specific_data, uncached_item.model_specific_data
            )
            torch.testing.assert_close(cached_item.feature, uncached_item.feature)

    def test_repeated_image_skips_patchify(self):
        """A cache hit reuses the patches and places them at the new prompt's offset."""
        with patch.object(
            self.processor, "cpu_patchify", wraps=self.processor.cpu_patchify
        ) as patchify:
            first = self._process(*self._prompt([_image("square")]))
            second = self._process(*self._prompt([_text("again"), _image("square")]))
        patchify.assert_called_once()
        (first_item,), (second_item,) = first.mm_items, second.mm_items
        self.assertIsNotNone(first_item.identity)
        self.assertEqual(first_item.identity, second_item.identity)
        self.assertNotEqual(first_item.offsets, second_item.offsets)
        torch.testing.assert_close(first_item.feature, second_item.feature)


if __name__ == "__main__":
    unittest.main()
