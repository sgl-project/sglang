"""Qwen-VL image placeholder counting with sglang's ``<image>`` sentinel.

A chat-templated prompt already carries one native vision placeholder per image,
so a literal ``<image>`` in its text (code, MMMU questions) is not an image slot.
A raw ``/generate`` prompt without native tokens uses ``<image>`` as one.
"""

import asyncio
import unittest

from PIL import Image
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLConfig,
    Qwen2VLImageProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
)

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.processors.paddleocr_vlm import PaddleOCRVLImageProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

VOCAB = [
    "<unk>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
    "<pad>",
]
VISION_START, IMAGE_PAD = 1, 2
NATIVE_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
CHAT_PROMPT = (
    "<|im_start|>user\nThis Roman portrait mummy <image> is from the 1st century AD."
    f"{NATIVE_IMAGE}Which technique was used?<|im_end|>\n<|im_start|>assistant\n"
)
RAW_PROMPT = "<image>\nDescribe the image."


class TestQwenVLImageSentinel(CustomTestCase):
    def _processor(self, processor_cls=QwenVLImageProcessor):
        backend = Tokenizer(
            WordLevel({token: i for i, token in enumerate(VOCAB)}, unk_token=VOCAB[0])
        )
        backend.pre_tokenizer, backend.decoder = WhitespaceSplit(), decoders.Fuse()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token=VOCAB[0],
            pad_token=VOCAB[-1],
            additional_special_tokens=VOCAB[1:-1],
        )
        hf_processor = Qwen2VLProcessor(
            image_processor=Qwen2VLImageProcessor(),
            video_processor=Qwen2VLVideoProcessor(),
            tokenizer=tokenizer,
        )
        hf_config = Qwen2_5_VLConfig(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            vision_start_token_id=VISION_START,
            image_token_id=IMAGE_PAD,
            vision_end_token_id=3,
            video_token_id=4,
            vision_config={"spatial_merge_size": 2, "tokens_per_second": 2},
        )
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        processor = processor_cls(hf_config, server_args, hf_processor, None)
        self.addCleanup(processor.shutdown)
        return processor

    def _process(self, prompt, *, artifact_fast_path):
        processor = self._processor()
        # False is the path of qwen4_exp, Omni and requests with video or audio.
        processor.uses_media_artifacts_without_cache = artifact_fast_path
        images = [Image.new("RGB", (56, 56))]
        return asyncio.run(
            processor.process_mm_data_async(
                images, prompt, GenerateReqInput(text=prompt, image_data=images)
            )
        )

    def _assert_one_image(self, output):
        self.assertEqual(len(output.mm_items), 1)
        self.assertEqual(output.input_ids.count(VISION_START), 1)
        # A 56x56 image is 2x2 merged patches.
        self.assertEqual(output.input_ids.count(IMAGE_PAD), 4)

    def test_literal_image_text_in_chat_prompt_is_not_an_image(self):
        """A literal <image> beside a native placeholder must not reject the request."""
        for fast_path in (True, False):
            with self.subTest(artifact_fast_path=fast_path):
                output = self._process(CHAT_PROMPT, artifact_fast_path=fast_path)
                self._assert_one_image(output)

    def test_sentinel_marks_the_image_in_a_raw_prompt(self):
        """A /generate prompt with <image> and no native token gets its image."""
        for fast_path in (True, False):
            with self.subTest(artifact_fast_path=fast_path):
                output = self._process(RAW_PROMPT, artifact_fast_path=fast_path)
                self._assert_one_image(output)

    def test_raw_prompt_with_more_sentinels_than_images_is_rejected(self):
        """A missing image must stay an error, not a reply without any image."""
        with self.assertRaisesRegex(ValueError, "2 image placeholders but 1 image"):
            self._process("<image> <image> Compare them.", artifact_fast_path=True)

    def test_other_placeholders_keep_literal_image_text(self):
        """PaddleOCR-VL has its own placeholders, so <image> stays text for it."""
        processor = self._processor(PaddleOCRVLImageProcessor)
        prompt = f"{processor.mm_tokens.image_token}Copy the <image> tag."
        self.assertEqual(
            processor._normalize_prompt_for_fast_path(prompt, expected_image_count=1),
            prompt,
        )


if __name__ == "__main__":
    unittest.main()
