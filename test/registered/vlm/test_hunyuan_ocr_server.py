"""End-to-end OpenAI-API coverage for HunyuanOCR.

A wrong XD-RoPE row still decodes fluent text, so each case asserts reading order
or which image a text belongs to, not just that some text came back.
"""

import base64
import io
import unittest
from concurrent.futures import ThreadPoolExecutor

import openai
from PIL import Image, ImageDraw, ImageFont

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.vlm_utils import TestOpenAIMLLMServerBase

register_cuda_ci(est_time=70, stage="base-b", runner_config="1-gpu-small")

# The official "structured_parse" task prompt: extract the text in the image.
EXTRACT_TEXT_PROMPT = "提取图中的文字。"


def _font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _image_part(lines: list[str], size=(640, 480)) -> dict:
    width, height = size
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    line_height = height // (len(lines) + 1)
    font = _font(min(line_height // 2, width // 12))
    for index, line in enumerate(lines):
        draw.text((48, line_height * index + line_height // 2), line, "black", font)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


class TestHunyuanOCRServer(TestOpenAIMLLMServerBase):
    model = "tencent/HunyuanOCR"
    trust_remote_code = False
    extra_args = [
        "--context-length=8192",
        "--mem-fraction-static=0.7",
        "--cuda-graph-max-bs-decode=4",
    ]

    def _ocr(self, image_parts: list[dict]) -> str:
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        # The official client: an empty system turn, the images, then the task prompt.
        response = client.chat.completions.create(
            model="default",
            messages=[
                {"role": "system", "content": ""},
                {
                    "role": "user",
                    "content": [
                        *image_parts,
                        {"type": "text", "text": EXTRACT_TEXT_PROMPT},
                    ],
                },
            ],
            temperature=0,
            max_tokens=128,
            extra_body={"repetition_penalty": 1.08},
        )
        self.assertEqual(response.choices[0].finish_reason, "stop")
        return response.choices[0].message.content

    def _assert_in_order(self, text: str, expected: list[str]):
        found = [text.find(item) for item in expected]
        self.assertNotIn(-1, found, f"{expected} -> {text!r}")
        self.assertEqual(found, sorted(found), f"{expected} -> {text!r}")

    def test_lines_come_back_in_reading_order(self):
        lines = ["ALPHA 111", "BRAVO 222", "CHARLIE 333", "DELTA 444"]

        text = self._ocr([_image_part(lines)])

        self._assert_in_order(text, ["111", "222", "333", "444"])
        self.assertIn("charlie", text.lower())

    def test_two_images_keep_their_own_text(self):
        first = _image_part(["ECHO 555", "GOLF 777"])
        second = _image_part(["FOXTROT 666", "HOTEL 888"], size=(480, 640))

        text = self._ocr([first, second])

        self._assert_in_order(text, ["555", "777", "666", "888"])

    def test_concurrent_requests_of_different_sizes(self):
        """Images of different sizes prefilled in one batch must not bleed across."""
        cases = [
            (["INDIA 1010", "JULIET 2020"], (640, 360)),
            (["KILO 3030", "LIMA 4040"], (800, 320)),
            (["MIKE 5050", "NOVEMBER 6060"], (512, 512)),
            (["OSCAR 7070", "PAPA 8080"], (320, 800)),
        ]
        parts = [[_image_part(lines, size)] for lines, size in cases]

        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            results = list(pool.map(self._ocr, parts))

        for (lines, _), text in zip(cases, results):
            self._assert_in_order(text, [line.split()[1] for line in lines])


del TestOpenAIMLLMServerBase


if __name__ == "__main__":
    unittest.main()
