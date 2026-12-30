import base64
import os
import tempfile
import time
import unittest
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


def _media_url(modality, color):
    # OpenCV takes BGR. Use the same frames for both input paths.
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    frame[:, :, ("blue", "green", "red").index(color)] = 255
    if modality == "image":
        ok, data = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("Could not encode PNG")
        mime = "image/png"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "color.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (256, 256)
            )
            if not writer.isOpened():
                raise RuntimeError("OpenCV needs an MPEG-4 encoder")
            try:
                for _ in range(16):
                    writer.write(frame)
            finally:
                writer.release()
            data = path.read_bytes()
        mime = "video/mp4"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class TestNVILA8B(DefaultServerBase):
    model = os.getenv("NVILA_MODEL_PATH", "Efficient-Large-Model/NVILA-8B-hf")
    other_args = [
        "--trust-remote-code",
        "--enable-multimodal",
        "--attention-backend",
        "ascend",
        "--image-processor-backend",
        "pil",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--mem-fraction-static",
        "0.65",
        "--context-length",
        "8192",
        "--max-running-requests",
        "1",
    ]

    def _check_colors(self, modality):
        key = f"{modality}_url"
        seconds = 0.0
        tokens = 0
        colors = ("green", "red", "blue")
        for i, color in enumerate(colors):
            content = [
                {"type": key, key: {"url": _media_url(modality, color)}},
                {
                    "type": "text",
                    "text": "What color fills the entire frame? Answer only red, green, or blue.",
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
            f"{modality}: {seconds / (len(colors) - 1):.3f} s/request, {tokens / seconds:.2f} output tokens/s"
        )

    def test_image(self):
        self._check_colors("image")

    def test_video(self):
        self._check_colors("video")


if __name__ == "__main__":
    unittest.main()
