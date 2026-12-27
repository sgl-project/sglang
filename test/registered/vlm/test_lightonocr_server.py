"""LightOnOCR serves pages of different sizes together.

The processor keeps each page's aspect ratio, so an A4 page and a Letter page get
different widths. They still share one tensor twice: in the vision encoder, which
runs the pages of concurrent requests in one call, and in the processor, when one
request holds both.
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

import openai
from PIL import Image, ImageDraw, ImageFont

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.vlm_utils import TestOpenAIMLLMServerBase
from sglang.utils import encode_image_base64

register_cuda_ci(est_time=70, stage="extra-a", runner_config="1-gpu-small")

PAGE_SIZES = {"A4": (827, 1169), "Letter": (850, 1100)}


class TestLightOnOCRServer(TestOpenAIMLLMServerBase):
    model = "lightonai/LightOnOCR-2-1B"
    trust_remote_code = False
    extra_args = [
        "--mem-fraction-static=0.7",
        "--cuda-graph-max-bs-decode=16",
    ]

    @staticmethod
    def _page(number: int, size) -> dict:
        page = Image.new("RGB", size, "white")
        ImageDraw.Draw(page).multiline_text(
            (80, 80),
            f"Invoice number {number}\nPayment is due within thirty days.",
            fill="black",
            font=ImageFont.load_default(size=32),
            spacing=24,
        )
        url = f"data:image/png;base64,{encode_image_base64(page)}"
        return {"type": "image_url", "image_url": {"url": url}}

    def _read(self, *pages: dict) -> str:
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.chat.completions.create(
            model="default",
            messages=[{"role": "user", "content": list(pages)}],
            temperature=0,
            max_tokens=128,
        )
        return response.choices[0].message.content

    def test_concurrent_pages_of_different_sizes(self):
        """Such a batch must not stop the server or mix up the pages."""
        numbers = [40213 + 1379 * i for i in range(16)]
        sizes = list(PAGE_SIZES.values()) * 8
        pages = [self._page(number, size) for number, size in zip(numbers, sizes)]

        with ThreadPoolExecutor(len(pages)) as pool:
            texts = list(pool.map(self._read, pages))

        for expected, text in zip(numbers, texts):
            self.assertEqual([n for n in numbers if str(n) in text], [expected], text)

    def test_one_request_with_pages_of_different_sizes(self):
        text = self._read(
            self._page(51872, PAGE_SIZES["A4"]), self._page(93046, PAGE_SIZES["Letter"])
        )

        self.assertIn("51872", text)
        self.assertIn("93046", text)


del TestOpenAIMLLMServerBase


if __name__ == "__main__":
    unittest.main()
