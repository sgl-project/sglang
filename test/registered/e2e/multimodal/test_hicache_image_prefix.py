"""Public cache accounting and answer correctness on a HiCache-enabled VLM."""

import base64
import io
import unittest
import uuid

import requests
from PIL import Image

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=65, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=65, stage="base-b", runner_config="1-gpu-small-amd")


def _image_turn(color):
    buf = io.BytesIO()
    Image.new("RGB", (448, 448), color).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Name the color of the latest image. One word."},
        ],
    }


class TestHiCacheImagePrefix(DefaultServerBase):
    model = "Qwen/Qwen2.5-VL-3B-Instruct"
    other_args = [
        "--enable-hierarchical-cache",
        "--enable-cache-report",
        "--attention-backend=triton",
        "--page-size=16",
        "--max-total-tokens=4096",
        "--context-length=2048",
        "--cuda-graph-max-bs-decode=1",
    ]

    def chat(self, messages, salt):
        response = requests.post(
            self.base_url + "/v1/chat/completions",
            json=dict(
                model=self.model,
                messages=messages,
                cache_salt=salt,
                temperature=0,
                max_tokens=8,
            ),
            timeout=90,
        )
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"], result["usage"]

    def test_append_replace_and_tenant_isolation(self):
        red, blue = _image_turn("red"), _image_turn("blue")
        salt = uuid.uuid4().hex
        answer, first = self.chat([red], salt)
        self.assertIn("red", answer.lower())
        _, replay = self.chat([red], salt)
        history = [red, {"role": "assistant", "content": answer}, blue]
        cold_answer, cold_append = self.chat(history, uuid.uuid4().hex)
        warm_answer, append = self.chat(history, salt)
        self.assertEqual(cold_append["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(warm_answer, cold_answer)
        replaced, change = self.chat([blue], salt)
        isolated, cold = self.chat([blue], uuid.uuid4().hex)
        for value in (replaced, isolated):
            self.assertIn("blue", value.lower())

        image_tokens = first["prompt_tokens_details"]["image_tokens"]
        text_tokens = first["prompt_tokens"] - image_tokens
        self.assertGreater(image_tokens, text_tokens)
        hit = replay["prompt_tokens_details"]["cached_tokens"]
        self.assertGreaterEqual(hit, image_tokens)
        self.assertGreaterEqual(append["prompt_tokens_details"]["cached_tokens"], hit)
        self.assertLessEqual(
            append["prompt_tokens_details"]["cached_tokens"],
            append["prompt_tokens"] - image_tokens,
        )
        self.assertLessEqual(
            change["prompt_tokens_details"]["cached_tokens"], text_tokens
        )
        self.assertEqual(cold["prompt_tokens_details"]["cached_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
