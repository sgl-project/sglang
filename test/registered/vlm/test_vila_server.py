"""Exercise the VILA1.5 AWQ checkpoint through the OpenAI chat endpoint."""

import base64
import io
import unittest

from openai import OpenAI
from PIL import Image

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.vlm_utils import TestOpenAIMLLMServerBase

register_cuda_ci(est_time=180, stage="extra-a", runner_config="1-gpu-large")


class TestVILA15Server(TestOpenAIMLLMServerBase):
    model = "Efficient-Large-Model/VILA1.5-3b-AWQ"
    extra_args = [
        "--revision",
        "f18f59ccac0b45f92e70a490e6f88ab5ebadef23",
        "--quantization",
        "awq",
    ]
    trust_remote_code = False
    process = None

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            super().tearDownClass()

    def test_image_order_changes_chat_answer(self):
        with OpenAI(base_url=self.base_url, api_key=self.api_key) as client:
            for colors in [("red",), ("blue", "red")]:
                with self.subTest(colors=colors):
                    images = []
                    for color in colors:
                        with io.BytesIO() as buffer:
                            Image.new("RGB", (192, 96), color).save(
                                buffer, format="PNG"
                            )
                            encoded = base64.b64encode(buffer.getvalue()).decode()
                        images.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{encoded}"
                                },
                            }
                        )

                    answer = (
                        client.chat.completions.create(
                            model=self.model,
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        *images,
                                        {
                                            "type": "text",
                                            "text": "What color is the first image? Answer with one color.",
                                        },
                                    ],
                                }
                            ],
                            temperature=0,
                            max_tokens=16,
                        )
                        .choices[0]
                        .message.content
                    )
                    self.assertIsNotNone(answer)
                    self.assertRegex(answer.lower(), rf"\b{colors[0]}\b")
                    if len(colors) == 2:
                        self.assertNotRegex(answer.lower(), rf"\b{colors[1]}\b")


del TestOpenAIMLLMServerBase


if __name__ == "__main__":
    unittest.main()
