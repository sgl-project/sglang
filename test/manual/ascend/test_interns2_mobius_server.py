"""Run against a Mobius server with radix caching disabled."""

import base64
import io
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

URL = os.getenv("MOBIUS_URL", "http://127.0.0.1:18146")


def post(path, **payload):
    response = requests.post(URL + path, json=payload, timeout=300)
    response.raise_for_status()
    return response.json()


def generate(ids, count):
    result = post(
        "/generate",
        input_ids=ids,
        sampling_params={"max_new_tokens": count, "temperature": 0, "ignore_eos": True},
    )
    return result["output_ids"]


class TestMobiusServer(unittest.TestCase):
    def test_recurrent_decode(self):
        prompts = [
            "The numbers from one to ten are 1, 2, 3, 4,",
            "The alphabet starts with A, B, C, D,",
        ]
        prefixes = [post("/tokenize", prompt=text)["tokens"] for text in prompts]
        outputs = [generate(ids, 8) for ids in prefixes]
        self.assertNotEqual(*outputs)
        for ids, output in zip(prefixes, outputs):
            self.assertEqual(len(output), 8)
            for step in (1, 4, 7):
                self.assertEqual(generate(ids + output[:step], 1), [output[step]])
        with ThreadPoolExecutor(2) as pool:
            repeated = list(pool.map(generate, reversed(prefixes), [8, 8]))
        self.assertEqual(repeated, outputs[::-1])

    def test_vision(self):
        model = requests.get(URL + "/v1/models", timeout=30).json()["data"][0]["id"]
        for color in ("red", "blue"):
            buf = io.BytesIO()
            Image.new("RGB", (224, 224), color).save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Name the color in one English word."},
            ]
            response = post(
                "/v1/chat/completions",
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=16,
                temperature=0,
                chat_template_kwargs={"enable_thinking": False},
            )
            answer = response["choices"][0]["message"]["content"]
            self.assertEqual(answer.strip().lower().rstrip("."), color)


if __name__ == "__main__":
    unittest.main()
