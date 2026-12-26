"""Unit tests for how Qwen-VL counts image placeholders in a prompt."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.test.test_utils import CustomTestCase

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def _qwen_vl_processor():
    def fake_base_init(self, hf_config, server_args, _processor, *args, **kwargs):
        self.hf_config = hf_config
        self._processor = _processor
        self._tokenizer = _processor.tokenizer
        self.skip_tokenizer_init = False
        self.disable_fast_image_processor = True
        # Read by the decode-slot setup at the end of QwenVLImageProcessor.__init__.
        self.requested_mm_decode_slots = 1
        self.mm_processor_worker_num = 1

    hf_config = SimpleNamespace(
        model_type="qwen3_vl",
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    tokenizer = Mock(convert_ids_to_tokens=Mock(return_value=["<|video_pad|>"]))
    with patch.object(BaseMultimodalProcessor, "__init__", fake_base_init):
        return QwenVLImageProcessor(
            hf_config, None, SimpleNamespace(tokenizer=tokenizer)
        )


def _load(processor, prompt, num_images):
    images = [Image.new("RGB", (8, 8)) for _ in range(num_images)]
    with ThreadPoolExecutor(max_workers=1) as processor.io_executor:
        return asyncio.run(
            processor.load_mm_data(
                prompt=prompt,
                multimodal_tokens=processor.mm_tokens,
                image_data=images,
            )
        )


class TestQwenVLImagePlaceholders(CustomTestCase):
    def setUp(self):
        self.processor = _qwen_vl_processor()

    def test_image_text_in_a_chat_prompt_is_not_a_placeholder(self):
        """Prompt text such as source code holding "<image>" must not count as an
        image slot when the chat template's placeholders match the images."""
        prompt = (
            '<|im_start|>user\nDEFAULT_IMAGE_TOKEN = "<image>"'
            f"{IMAGE_PLACEHOLDER}What is this?<|im_end|>\n"
        )
        output = _load(self.processor, prompt, num_images=1)
        self.assertEqual(len(output.images), 1)
        self.assertIn('DEFAULT_IMAGE_TOKEN = "<image>"', output.input_text)

    def test_image_marker_still_marks_an_image(self):
        """A /generate prompt that marks its image with "<image>" must keep loading it."""
        output = _load(self.processor, "<image>\n Tell me what you see.", num_images=1)
        self.assertEqual(len(output.images), 1)

    def test_image_text_does_not_hide_a_placeholder_mismatch(self):
        """Extra chat-template placeholders must still be a client error when the
        prompt also holds "<image>" text."""
        prompt = f'"<image>"{IMAGE_PLACEHOLDER}{IMAGE_PLACEHOLDER}What is this?'
        with self.assertRaisesRegex(ValueError, "image placeholders but 1 image"):
            _load(self.processor, prompt, num_images=1)

    def test_fast_path_keeps_image_text_when_placeholders_match(self):
        """The cached-image path must keep "<image>" prompt text verbatim when the
        chat template's placeholders match the images."""
        prompt = f'DEFAULT_IMAGE_TOKEN = "<image>"{IMAGE_PLACEHOLDER}What is this?'
        self.assertEqual(
            self.processor._normalize_prompt_for_fast_path(
                prompt, expected_image_count=1
            ),
            prompt,
        )

    def test_fast_path_uses_image_marker_only_when_needed(self):
        """The cached-image path must rewrite a "<image>" marker the images need,
        and still reject a prompt whose placeholders do not match."""
        normalize = self.processor._normalize_prompt_for_fast_path
        self.assertEqual(
            normalize("<image>\n Tell me.", expected_image_count=1),
            f"{IMAGE_PLACEHOLDER}\n Tell me.",
        )
        self.assertIsNone(
            normalize(
                f"<image>{IMAGE_PLACEHOLDER}{IMAGE_PLACEHOLDER}",
                expected_image_count=1,
            )
        )


if __name__ == "__main__":
    unittest.main()
