"""DeepSeek-V4-Flash-Vision-Exp end-to-end tests on Ascend A3 NPUs.

Covers the three acceptance dimensions:
- functional: multi-image + long-text chunked prefill end to end;
- accuracy: MMMU-Pro via sgl-eval against the reference threshold;
- performance: image prefill + decode throughput smoke benchmark.

Set ``DEEPSEEK_V4_FLASH_VISION_EXP_MODEL_PATH`` to the local checkpoint
directory. The default is the Hugging Face repository id.
"""

import base64
import io
import os
import time
import unittest

import requests
from PIL import Image

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.kits.eval_accuracy_kit import _run_accuracy_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=3600, suite="full-test-8-npu-a3", nightly=True)

MODEL_PATH = os.environ.get(
    "DEEPSEEK_V4_FLASH_VISION_EXP_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
)

SERVER_ARGS = [
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--page-size",
    128,
    "--tp-size",
    8,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--mem-fraction-static",
    0.8,
    "--max-running-requests",
    32,
    "--max-prefill-tokens",
    32768,
    # Small chunks force image blocks to land on chunk boundaries.
    "--chunked-prefill-size",
    2048,
    "--cuda-graph-bs-decode",
    "1",
    "2",
    "4",
    "8",
    "16",
]

ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
}


def _image_data_url(width, height, color):
    image = Image.new("RGB", (width, height), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class TestDeepseekV4FlashVisionExpNPU(CustomTestCase):
    model = MODEL_PATH

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL_PATH,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 4,
            other_args=SERVER_ARGS,
            env={**os.environ, **ENVS},
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process and cls.process.poll() is None:
            kill_process_tree(cls.process.pid)

    def _chat(self, content, max_tokens=16):
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": MODEL_PATH,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()

    def test_multiple_images_long_text_chunked_prefill(self):
        long_text = "The quick brown fox jumps over the lazy dog. " * 400
        content = [
            {"type": "text", "text": long_text + " Image A:"},
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(1024, 768, (200, 30, 30))},
            },
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(480, 960, (30, 30, 200))},
            },
            {"type": "text", "text": " Describe the colors in the two images."},
        ]
        body = self._chat(content, max_tokens=32)
        message = body["choices"][0]["message"]
        text = message.get("content") or message.get("reasoning_content") or ""
        self.assertTrue(text.strip(), "Empty response for multi-image request")
        self.assertGreater(body["usage"]["prompt_tokens"], 2000)

    def test_mmmu_pro_accuracy(self):
        threshold = float(os.environ.get("DSV4_VISION_MMMU_PRO_THRESHOLD", "0.5"))
        num_examples = int(os.environ.get("DSV4_VISION_MMMU_PRO_EXAMPLES", "100"))
        num_threads = int(os.environ.get("DSV4_VISION_MMMU_PRO_THREADS", "32"))
        max_tokens = int(os.environ.get("DSV4_VISION_MMMU_PRO_MAX_TOKENS", "32768"))
        _run_accuracy_eval(
            self,
            eval_name="mmmu_pro",
            score_threshold=threshold,
            num_examples=num_examples,
            num_threads=num_threads,
            max_tokens=max_tokens,
        )

    def test_image_request_throughput(self):
        content = [
            {"type": "text", "text": "What color is this image?"},
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(640, 480, (20, 180, 20))},
            },
        ]
        started = time.perf_counter()
        body = self._chat(content, max_tokens=16)
        elapsed = time.perf_counter() - started
        completion_tokens = body["usage"]["completion_tokens"]
        self.assertGreater(completion_tokens, 0)
        print(
            f"image request latency={elapsed:.3f}s "
            f"completion_tokens={completion_tokens} "
            f"tps={completion_tokens / max(elapsed, 1e-6):.2f}"
        )


if __name__ == "__main__":
    unittest.main()
