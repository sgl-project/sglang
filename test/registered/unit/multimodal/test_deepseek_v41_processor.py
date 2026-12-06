"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""

import asyncio
import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal import deepseek_v41_image_processing
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    gpu_preprocessing_mode,
    image_token_types,
    num_image_tokens,
    plan_image_grid,
    prepare_image_gpu,
    preprocess_on_gpu,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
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
        return len(image_token_types(llm_h, llm_w)), best_height // 14, best_width // 14

    def test_tokenized_prompt_counts_placeholders_by_id(self):
        """Text that spells the image token is not an image placeholder: the prompt
        keeps it, and each image expands at its own placeholder in order."""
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
                output = self._process(ids, images)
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
        with self.assertRaisesRegex(ValueError, "placeholders and images must match"):
            self._process(ids, images * 2)

    def test_text_prompt_counts_placeholders_by_spelling(self):
        """A text prompt has only spellings, so each one needs an image."""
        output = self._process(f"see {IMAGE_TOKEN}", [ImageData(url=_png("wide"))])
        self.assertEqual(len(output.mm_items), 1)
        with self.assertRaisesRegex(ValueError, "2 image placeholders but 1 image"):
            self._process(
                f"see {IMAGE_TOKEN} literal {IMAGE_TOKEN}",
                [ImageData(url=_png("wide"))],
            )

    def test_epd_prefill_rebuilds_the_colocated_layout(self):
        """From the encoder's grids, an EPD prefill builds the prompt and image
        offsets the colocated processor builds, and takes the encoder rows in
        image order."""
        names = ["tall", "wide", "square"]
        ids, images = self._prompt(
            [_image("tall"), _text("one"), _image("wide"), _image("square")]
        )
        local = self._process(ids, images)
        grids = [[1, *plan_image_grid(*SIZES[name], self.config)[:2]] for name in names]
        rows = sum(num_image_tokens(lh, lw) for _, lh, lw in grids)
        remote = self.processor.get_validated_mm_data(
            ids,
            {Modality.IMAGE: torch.arange(rows).unsqueeze(1)},
            img_grid_thw=torch.tensor(grids),
        )
        self.assertEqual(remote.input_ids, local.input_ids)
        self.assertEqual(
            [item.offsets for item in remote.mm_items],
            [item.offsets for item in local.mm_items],
        )
        embedded = torch.cat([item.precomputed_embeddings for item in remote.mm_items])
        self.assertEqual(embedded.flatten().tolist(), list(range(rows)))

    def test_encoder_patchifies_like_the_colocated_processor(self):
        """An EPD encoder feeds the ViT the patches and patch grids colocated
        serving feeds it, so both produce the same embeddings."""
        names = ["tall", "wide"]
        ids, images = self._prompt([_image(name) for name in names])
        local = self._process(ids, images)
        model = SimpleNamespace(
            config=self.config, _encoder_patchify=self.processor.cpu_patchify
        )
        encoded = DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
            model,
            [Image.new("RGB", SIZES[name], (10, 120, 200)) for name in names],
            Modality.IMAGE,
            None,
        )
        # The encoder server reads the aggregate feature before the items.
        self.assertEqual(len(encoded["pixel_values"]), len(names))
        for remote, colocated in zip(encoded.mm_items, local.mm_items):
            self.assertTrue(torch.equal(remote.feature, colocated.feature))
            self.assertEqual(remote.model_specific_data, colocated.model_specific_data)
        for (_, lh, lw), colocated in zip(
            encoded["image_grid_thw"].tolist(), local.mm_items
        ):
            start, end = colocated.offsets[0]
            self.assertEqual(num_image_tokens(lh, lw), end - start + 1)

    def test_a_gpu_decoded_image_plans_like_its_pil_image(self):
        """A JPEG decoded on the GPU arrives as a CHW tensor; it gets the pixels
        and resize plan its PIL decode would get."""
        for width, height in SIZES.values():
            pixels = np.random.default_rng(0).integers(
                0, 256, (height, width, 3), dtype=np.uint8
            )
            from_pil = prepare_image_gpu(Image.fromarray(pixels), self.config)
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)
            from_tensor = prepare_image_gpu(tensor, self.config)
            self.assertIs(from_tensor[0], tensor)
            self.assertTrue(torch.equal(from_pil[0], from_tensor[0]))
            self.assertEqual(from_pil[1:], from_tensor[1:])

    def test_encoder_preprocesses_jpegs_decoded_on_the_gpu_there(self):
        """In ``jpeg`` mode a GPU-decoded JPEG (a CHW tensor) keeps its pixels
        and a resize plan for the GPU; a PIL image gets the colocated CPU
        patches."""
        size = SIZES["wide"]
        pil = Image.new("RGB", size, (10, 120, 200))
        decoded = torch.from_numpy(np.array(pil)).permute(2, 0, 1)
        model = SimpleNamespace(
            config=self.config, _encoder_patchify=self.processor.cpu_patchify
        )
        with patch.object(deepseek_v4, "gpu_preprocessing_mode", return_value="jpeg"):
            encoded = DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
                model, [pil, decoded], Modality.IMAGE, None, use_gpu_preprocessing=True
            )
        on_cpu, on_gpu = encoded.mm_items
        self.assertNotIn(GPU_PLAN_KEY, on_cpu.model_specific_data)
        patches, *_ = self.processor.cpu_patchify(pil, self.config)
        self.assertTrue(torch.equal(on_cpu.feature, patches))
        self.assertIs(on_gpu.feature, decoded)
        _, plan, _, _ = prepare_image_gpu(pil, self.config)
        self.assertEqual(on_gpu.model_specific_data[GPU_PLAN_KEY], plan)
        self.assertEqual(
            encoded["image_grid_thw"][0].tolist(), encoded["image_grid_thw"][1].tolist()
        )


class TestDeepseekV41PreprocessingDevice(CustomTestCase):
    """Colocated serving and an EPD encoder ask the same question, so both make
    the same embeddings."""

    def _mode(self, cuda=True, decoder=True, **server_args):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", **server_args), role="tokenizer")
        with (
            patch.object(deepseek_v41_image_processing, "is_cuda", return_value=cuda),
            patch.object(
                deepseek_v41_image_processing,
                "_gpu_jpeg_decoder_available",
                return_value=decoder,
            ),
        ):
            return gpu_preprocessing_mode()

    def test_cuda_with_nvimagecodec_preprocesses_jpegs_on_the_gpu(self):
        self.assertEqual(self._mode(), "jpeg")
        self.assertEqual(self._mode(decoder=False), "cpu")
        self.assertEqual(self._mode(cuda=False), "cpu")

    def test_pil_backend_and_deterministic_inference_keep_the_cpu(self):
        self.assertEqual(self._mode(image_processor_backend="pil"), "cpu")
        self.assertEqual(self._mode(enable_deterministic_inference=True), "cpu")

    def test_the_environment_variable_overrides(self):
        with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(False):
            self.assertEqual(self._mode(), "cpu")
        with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(True):
            self.assertEqual(self._mode(cuda=False, decoder=False), "all")
            self.assertEqual(self._mode(image_processor_backend="pil"), "cpu")

    def test_only_gpu_decoded_images_continue_on_the_gpu_in_jpeg_mode(self):
        pil, tensor = Image.new("RGB", (4, 4)), torch.zeros(3, 4, 4, dtype=torch.uint8)
        self.assertTrue(preprocess_on_gpu(tensor, "jpeg"))
        self.assertFalse(preprocess_on_gpu(pil, "jpeg"))
        self.assertTrue(preprocess_on_gpu(pil, "all"))
        self.assertFalse(preprocess_on_gpu(pil, "cpu"))


if __name__ == "__main__":
    unittest.main()
