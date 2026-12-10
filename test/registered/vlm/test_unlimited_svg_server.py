import base64
import io
import re
import unittest
from xml.etree import ElementTree

import openai
from PIL import Image, ImageDraw

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.vlm_utils import TestOpenAIMLLMServerBase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

# 1 BOS + 1057 image tokens for one 2048x2048 view without crops
# (32 x (32 + 1) + 1) + 2 tokens for " SVG:".
PROMPT_TOKENS = 1060


def _shapes_png() -> str:
    img = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((80, 80, 360, 300), fill="#1f77b4")
    draw.ellipse((440, 120, 720, 400), fill="#d62728")
    draw.polygon([(160, 540), (400, 380), (640, 540)], fill="#2ca02c")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class TestUnlimitedSVGServer(TestOpenAIMLLMServerBase):
    model = "baidu/Unlimited-SVG"
    trust_remote_code = False
    extra_args = [
        "--revision=b639846504cd82058351bd2db65da17c4a848b6c",
        "--mem-fraction-static=0.7",
        "--cuda-graph-max-bs-decode=4",
    ]

    def test_model_card_payload_returns_svg(self):
        """The model card's payload repeats <image> in its text;
        it must reach one 2048x2048 view with a single placeholder and return SVG."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{_shapes_png()}"
                            },
                        },
                        {"type": "text", "text": "<image> SVG:"},
                    ],
                }
            ],
            temperature=0,
            max_tokens=2048,
        )

        self.assertEqual(response.usage.prompt_tokens, PROMPT_TOKENS)
        self.assertEqual(response.choices[0].finish_reason, "stop", response.usage)
        text = response.choices[0].message.content
        self.assertTrue(text.lstrip().startswith("<svg"), text[:200])
        match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
        self.assertIsNotNone(match, text[-200:])
        try:
            root = ElementTree.fromstring(match.group())
        except ElementTree.ParseError as error:
            self.fail(f"{error}: {match.group()}")
        self.assertEqual(root.tag.rsplit("}", 1)[-1], "svg")


del TestOpenAIMLLMServerBase


if __name__ == "__main__":
    unittest.main()
