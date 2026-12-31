"""TP>1 image requests reuse the tokenizer-owned NPU IPC feature pool."""

import base64
import io
import os
import tempfile
import time
import unittest
from typing import ClassVar

import requests
from PIL import Image

from sglang.test.ascend.test_ascend_utils import (
    QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=400, suite="extra-b-test-2-npu-a3")


def _solid_color_data_url(color: str) -> str:
    image = Image.new("RGB", (448, 448), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


class TestNpuIpcTransport(CustomTestCase):
    model = QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH
    base_url = DEFAULT_URL_FOR_TEST
    other_args: ClassVar[list[str]] = [
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--enable-multimodal",
        "--log-level",
        "debug",
        "--mem-fraction-static",
        "0.7",
        "--mm-feature-transport",
        "npu_ipc",
        "--tp-size",
        "2",
        "--trust-remote-code",
    ]
    process = None
    stdout_file = None
    stderr_file = None
    stdout_path = None
    stderr_path = None

    @classmethod
    def setUpClass(cls):
        cls.stdout_file = tempfile.NamedTemporaryFile(
            mode="w+", encoding="utf-8", delete=False, suffix=".stdout.log"
        )
        cls.stderr_file = tempfile.NamedTemporaryFile(
            mode="w+", encoding="utf-8", delete=False, suffix=".stderr.log"
        )
        cls.stdout_path = cls.stdout_file.name
        cls.stderr_path = cls.stderr_file.name
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=cls.other_args,
            return_stdout_stderr=(cls.stdout_file, cls.stderr_file),
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)
            cls.process = None
        for log_file in (cls.stdout_file, cls.stderr_file):
            if log_file is not None and not log_file.closed:
                log_file.close()
        for log_path in (cls.stdout_path, cls.stderr_path):
            if log_path is not None and os.path.exists(log_path):
                os.remove(log_path)
        cls.stdout_path = cls.stderr_path = None

    def _read_server_logs(self) -> str:
        chunks = []
        for path in (self.stdout_path, self.stderr_path):
            with open(path, encoding="utf-8") as log_file:
                chunks.append(log_file.read())
        return "\n".join(chunks)

    def _wait_for_log_markers(
        self, markers: tuple[str, ...], timeout: float = 30
    ) -> str:
        deadline = time.monotonic() + timeout
        while True:
            logs = self._read_server_logs()
            missing = [marker for marker in markers if marker not in logs]
            if not missing:
                return logs
            if time.monotonic() >= deadline:
                self.fail(
                    f"Missing NPU IPC log markers {missing}.\n"
                    f"Captured logs:\n{logs[-4000:]}"
                )
            time.sleep(0.2)

    def _ask_colors(self, colors: list[str]) -> str:
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _solid_color_data_url(color)},
            }
            for color in colors
        ]
        content.append(
            {
                "type": "text",
                "text": (
                    "Name the main color of each image in order. "
                    "Only give the English color names."
                ),
            }
        )
        response = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": 16,
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].lower()

    def test_two_image_requests_reuse_pool_mapping(self):
        for colors in (["red", "blue"], ["green", "yellow"]):
            answer = self._ask_colors(colors)
            position = 0
            for color in colors:
                found = answer.find(color, position)
                self.assertGreaterEqual(found, 0, (colors, answer))
                position = found + len(color)

        logs = self._wait_for_log_markers(
            (
                "Using NPU IPC for multimodal features",
                "NPU IPC multimodal feature pools reserve",
                "[MmItemMemoryPool] init:",
            )
        )
        for failure in (
            "falling back to non-IPC transport",
            "acl.rt.value_wait failed",
            "acl.rt.value_write failed",
        ):
            self.assertNotIn(failure, logs)


if __name__ == "__main__":
    unittest.main()
