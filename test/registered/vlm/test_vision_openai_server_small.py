"""
Small (<20 GiB) vision/audio OpenAI server tests on 1-gpu-small (5090, 32 GiB).
Larger (>20 GiB) models live in test_vision_openai_server_a.py (1-gpu-large).

Usage:
python3 -m unittest test_vision_openai_server_small.TestLlavaServer.test_mixed_batch
"""

import re
import unittest

import openai
from PIL import Image

from sglang.test.ci.ci_register import declare_models, register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.test.vlm_utils import (
    IMAGE_MAN_IRONING_URL,
    AudioOpenAITestMixin,
    ImageOpenAITestMixin,
    TestOpenAIMLLMServerBase,
    VideoOpenAITestMixin,
    resolve_media_url,
)
from sglang.utils import encode_image_base64

register_cuda_ci(est_time=683, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=683, stage="extra-a", runner_config="1-gpu-small-amd")
# Skip prefetching weights for temporarily skipped test classes below.
declare_models(
    skip_models=[
        "openbmb/MiniCPM-V-4",
        "openbmb/MiniCPM-o-2_6",
        "zai-org/GLM-4.1V-9B-Thinking",
    ]
)


class TestLlavaServer(ImageOpenAITestMixin):
    model = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
    # llava's CPU preprocessing times out after REQUEST_TIMEOUT (default 10 s);
    # the server's startup warmup image overruns that on some CI runners.
    extra_env = {"REQUEST_TIMEOUT": "60"}


class TestLfm2VlServer(ImageOpenAITestMixin):
    model = "LiquidAI/LFM2.5-VL-1.6B"


class TestQwen25VLServer(ImageOpenAITestMixin, VideoOpenAITestMixin):
    model = "Qwen/Qwen2.5-VL-7B-Instruct"
    extra_args = [
        "--mem-fraction-static=0.75",
        "--cuda-graph-max-bs-decode=4",
    ]


class TestQwen2VLContextLengthServer(CustomTestCase):
    # --context-length 300 is calibrated to this model's mm-token expansion:
    # it must sit above the warmup image's expanded length but below the test
    # image's. A cheaper VLM needs the bound recalibrated, not just swapped.
    @classmethod
    def setUpClass(cls):
        cls.model = "Qwen/Qwen2-VL-7B-Instruct"
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.api_key = "sk-123456"
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            api_key=cls.api_key,
            other_args=[
                "--context-length",
                "300",
                "--mem-fraction-static",
                "0.75",
                "--cuda-graph-max-bs-decode",
                "4",
            ],
        )
        cls.base_url += "/v1"

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def test_single_image_chat_completion(self):
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        with self.assertRaises(openai.BadRequestError) as cm:
            client.chat.completions.create(
                model="default",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": resolve_media_url(IMAGE_MAN_IRONING_URL)
                                },
                            },
                            {
                                "type": "text",
                                "text": "Give a lengthy description of this picture",
                            },
                        ],
                    },
                ],
                temperature=0,
            )

        assert (
            "Multimodal prompt is too long after expanding multimodal tokens."
            in str(cm.exception)
        )


# flaky
# class TestMllamaServer(ImageOpenAITestMixin):
#     model = "meta-llama/Llama-3.2-11B-Vision-Instruct"


class TestInternVL25Server(ImageOpenAITestMixin):
    model = "OpenGVLab/InternVL2_5-2B"
    extra_args = [
        "--cuda-graph-max-bs-decode=4",
    ]


@unittest.skip("temporarily disabled: NaN in next_token_logits")
class TestMiniCPMV4Server(ImageOpenAITestMixin):
    model = "openbmb/MiniCPM-V-4"
    extra_args = [
        "--cuda-graph-max-bs-decode=4",
    ]


@unittest.skip("temporarily disabled: NaN in next_token_logits")
class TestMiniCPMo26Server(ImageOpenAITestMixin, AudioOpenAITestMixin):
    model = "openbmb/MiniCPM-o-2_6"
    extra_args = [
        "--cuda-graph-max-bs-decode=4",
    ]


class TestGemma3itServer(ImageOpenAITestMixin):
    model = "google/gemma-3-4b-it"
    extra_args = [
        "--cuda-graph-max-bs-decode=4",
    ]


@unittest.skip(
    "Disabling this test to speed up CI. Prefer to test it within nightly test."
)
class TestGLM41VServer(ImageOpenAITestMixin, VideoOpenAITestMixin):
    model = "zai-org/GLM-4.1V-9B-Thinking"
    extra_args = [
        "--reasoning-parser=glm45",
    ]


class TestQwen2AudioServer(AudioOpenAITestMixin):
    model = "Qwen/Qwen2-Audio-7B-Instruct"
    extra_args = [
        "--mem-fraction-static=0.75",
        "--cuda-graph-max-bs-decode=4",
    ]


class TestDeepseekOCRServer(TestOpenAIMLLMServerBase):
    model = "deepseek-ai/DeepSeek-OCR"
    trust_remote_code = False
    extra_args = [
        "--dtype=float16",  # as on the cookbook page
        "--mem-fraction-static=0.70",
        "--cuda-graph-max-bs-decode=4",
    ]

    def verify_single_image_response_for_ocr(self, response):
        """Verify DeepSeek-OCR grounding output with coordinates"""
        assert response.choices[0].message.role == "assistant"
        text = response.choices[0].message.content
        assert isinstance(text, str)

        # DeepSeek-OCR uses grounding format, outputs coordinates
        assert "text" in text.lower(), f"OCR text: {text}, should contain 'text'"

        # Verify coordinate format [[x1, y1, x2, y2]]
        coord_pattern = r"\[\[[\d\s,]+\]\]"
        assert re.search(coord_pattern, text), (
            f"OCR text: {text}, should contain coordinate format [[x1, y1, x2, y2]]"
        )

        # Verify basic response fields
        assert response.id
        assert response.created
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0
        assert response.usage.total_tokens > 0

    def _check_ocr(self, scale: int):
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        # Keep fetching the OCR fixture out of the server's media request deadline.
        image_path = self.get_or_download_file(
            "https://raw.githubusercontent.com/sgl-project/sgl-test-files/refs/heads/main/images/ocr-text.png"
        )
        with Image.open(image_path) as image:
            page = image.resize((image.width * scale, image.height * scale))
        image_url = f"data:image/png;base64,{encode_image_base64(page)}"

        response = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                        {
                            "type": "text",
                            "text": "<|grounding|>Convert the document to markdown.",
                        },
                    ],
                },
            ],
            temperature=0,
            **(self.get_vision_request_kwargs()),
        )

        self.verify_single_image_response_for_ocr(response)

    def test_single_image_chat_completion(self):
        self._check_ocr(scale=1)

    def test_tiled_image_chat_completion(self):
        """An image above 640 px is also encoded as local tiles.

        A dtype mismatch there raises in the prefill forward and stops the server.
        """
        self._check_ocr(scale=2)


# Delete the mixin classes so that they are not collected by pytest
del (
    TestOpenAIMLLMServerBase,
    ImageOpenAITestMixin,
    VideoOpenAITestMixin,
    AudioOpenAITestMixin,
)


if __name__ == "__main__":
    unittest.main()
