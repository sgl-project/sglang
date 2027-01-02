import base64
import os
import tempfile
import time
import unittest
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import requests

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_npu_ci(
    est_time=600,
    suite="full-test-1-npu-a3",
    nightly=True,
)


_COLORS = ("blue", "green", "red")  # OpenCV uses BGR.


def _frame(color):
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    frame[:, :, _COLORS.index(color)] = 255
    return frame


def _image_url(color, fmt):
    ok, data = cv2.imencode(f".{fmt}", _frame(color))
    if not ok:
        raise RuntimeError(f"Could not encode {fmt}")
    return f"data:image/{fmt};base64,{base64.b64encode(data).decode()}"


def _video_url(first, last):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "color.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (256, 256)
        )
        if not writer.isOpened():
            raise RuntimeError("OpenCV needs an MPEG-4 encoder")
        try:
            for color in (first, last):
                frame = _frame(color)
                for _ in range(8):
                    writer.write(frame)
        finally:
            writer.release()
        return f"data:video/mp4;base64,{base64.b64encode(path.read_bytes()).decode()}"


class TestNVILA8B(DefaultServerBase):
    model = os.getenv("NVILA_MODEL_PATH", "Efficient-Large-Model/NVILA-8B-hf")
    other_args = [
        "--trust-remote-code",
        "--enable-multimodal",
        "--attention-backend",
        "ascend",
        "--image-processor-backend",
        "pil",
        "--mm-preprocessing-device",
        "cpu",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--mem-fraction-static",
        "0.65",
        "--context-length",
        "8192",
        "--max-running-requests",
        "1",
    ]

    def _check_colors(self, modality, question, cases):
        key = f"{modality}_url"
        seconds = 0.0
        tokens = 0
        for i, (url, color) in enumerate(cases):
            content = [
                {"type": key, key: {"url": url}},
                {
                    "type": "text",
                    "text": f"{question} Answer only red, green, or blue.",
                },
            ]
            start = time.perf_counter()
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0,
                    "max_tokens": 12,
                },
                timeout=180,
            )
            elapsed = time.perf_counter() - start
            response.raise_for_status()
            result = response.json()
            answer = result["choices"][0]["message"]["content"]
            self.assertEqual(answer.lower().strip(" .!\n"), color)
            if i:  # Exclude the first request for each modality from timing.
                seconds += elapsed
                tokens += result["usage"]["completion_tokens"]
        print(
            f"{modality}: {seconds / (len(cases) - 1):.3f} s/request, {tokens / seconds:.2f} output tokens/s"
        )

    def test_image(self):
        self._check_colors(
            "image",
            "What color fills the entire frame?",
            [(_image_url(c, fmt), c) for fmt in ("png", "jpeg") for c in _COLORS],
        )

    def test_video(self):
        # Reversing a clip changes the answer even though the colors are identical.
        self._check_colors(
            "video",
            "What color fills the last frame of the video?",
            [(_video_url(a, b), b) for a, b in permutations(_COLORS, 2)],
        )


if __name__ == "__main__":
    unittest.main()
