"""End-to-end OpenAI API server tests for Molmo2."""

import base64
import io
import os
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

import openai
from PIL import Image, ImageDraw

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.vlm_utils import TestOpenAIMLLMServerBase

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-large")


def _encode_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_scene_url(size: tuple[int, int] = (512, 512), swap: bool = False) -> str:
    w, h = size
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    left_box = (w // 12, h // 4, w // 12 + w // 4, h // 4 + h // 2)
    right_box = (2 * w // 3, h // 4, 2 * w // 3 + w // 4, h // 4 + h // 2)
    if not swap:
        draw.rectangle(left_box, fill=(30, 90, 220))
        draw.ellipse(right_box, fill=(220, 40, 40))
    else:
        draw.ellipse(left_box, fill=(220, 40, 40))
        draw.rectangle(right_box, fill=(30, 90, 220))
    return _encode_png(img)


class TestMolmo2Server(TestOpenAIMLLMServerBase):
    model = os.environ.get("SGLANG_TEST_MOLMO2_MODEL", "allenai/Molmo2-8B")
    trust_remote_code = False
    extra_args = [
        "--dtype=bfloat16",
        "--context-length=8192",
        "--mem-fraction-static=0.45",
        "--max-running-requests=8",
    ]

    def test_single_image_description_and_grounding(self):
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        url = _make_scene_url((512, 512))

        desc = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What shapes and colors appear in this image?",
                        },
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            temperature=0,
            max_tokens=64,
        )
        ans = desc.choices[0].message.content.lower()
        self.assertGreater(desc.usage.prompt_tokens, 500)
        self.assertTrue("red" in ans or "circle" in ans, f"Unexpected desc: {ans!r}")

        # Pointing/grounding with stop=">" + no_stop_trim=True (reuses RadixCache image prefix)
        gnd = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Point to the red circle."},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            temperature=0,
            max_tokens=48,
            stop=[">"],
            extra_body={"no_stop_trim": True},
        )
        pt_text = gnd.choices[0].message.content
        m = re.search(r'(\d{1,4})\s+(\d{1,4})["\s>]', pt_text)
        self.assertIsNotNone(m, f"Expected point coords in {pt_text!r}")

    def test_multi_image_and_concurrent_batch_and_text(self):
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        u1 = _make_scene_url((640, 360), swap=False)
        u2 = _make_scene_url((360, 640), swap=True)

        multi = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Compare Image 1 and Image 2 briefly.",
                        },
                        {"type": "image_url", "image_url": {"url": u1}},
                        {"type": "image_url", "image_url": {"url": u2}},
                    ],
                }
            ],
            temperature=0,
            max_tokens=48,
        )
        self.assertGreater(multi.usage.completion_tokens, 0)

        def _ask(u: str) -> str:
            r = client.chat.completions.create(
                model="default",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Name the two colors visible."},
                            {"type": "image_url", "image_url": {"url": u}},
                        ],
                    }
                ],
                temperature=0,
                max_tokens=32,
            )
            return r.choices[0].message.content.lower()

        with ThreadPoolExecutor(max_workers=2) as pool:
            outs = list(pool.map(_ask, [u1, u2]))
        for o in outs:
            self.assertTrue(
                "red" in o or "blue" in o, f"Unexpected batch output: {o!r}"
            )

        txt = client.chat.completions.create(
            model="default",
            messages=[
                {"role": "user", "content": "What is 2 + 2? Reply with one digit."}
            ],
            temperature=0,
            max_tokens=8,
        )
        self.assertIn("4", txt.choices[0].message.content)


del TestOpenAIMLLMServerBase


if __name__ == "__main__":
    unittest.main()
