import base64
import io
import os
import unittest
from types import SimpleNamespace

import requests
from PIL import Image

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_VISION_EXP_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=7200, suite="extra-c-acc-test-16-npu-a3", nightly=True)

ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_BUFFSIZE": "1000",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "SGLANG_SET_CPU_AFFINITY": "1",
}

OTHER_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "dsv4",
    "--mm-attention-backend",
    "ascend_attn",
    "--enable-multimodal",
    "--device",
    "npu",
    "--tp-size",
    8,
    "--mem-fraction-static",
    0.8,
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
]


class TestDeepSeekV4FlashVisionExp8PMMMU(CustomTestCase):
    model = DEEPSEEK_V4_FLASH_VISION_EXP_MODEL_PATH
    base_url = DEFAULT_URL_FOR_TEST
    envs = ENVS
    other_args = OTHER_ARGS
    mmmu_accuracy = 0.2
    server_timeout = 3000

    @classmethod
    def setUpClass(cls):
        os.environ["OPENAI_API_KEY"] = "EMPTY"
        env = os.environ.copy()
        env.update(cls.envs)
        cls.process = popen_launch_server(
            cls.model,
            base_url=cls.base_url,
            timeout=cls.server_timeout,
            other_args=cls.other_args,
            env=env,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_mmmu_accuracy(self):
        metrics = run_sgl_eval(
            SimpleNamespace(
                base_url=self.base_url,
                model=self.model,
                eval_name="mmmu",
                num_examples=100,
                num_threads=64,
                max_tokens=30,
                temperature=1.0,
                top_p=0.95,
            )
        )
        print(f"sgl-eval mmmu metrics: {metrics}")
        self.assertGreaterEqual(metrics["score"], self.mmmu_accuracy)

    def test_multimodal_chat_completion_sanity(self):
        buffer = io.BytesIO()
        Image.new("RGB", (448, 448), color="red").save(buffer, format="PNG")
        image_url = (
            "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": "What color is this image?"},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 64,
                "separate_reasoning": True,
            },
            timeout=180,
        )
        self.assertEqual(response.status_code, 200, response.text)
        message = response.json()["choices"][0]["message"]
        answer = (message.get("content") or "") + (
            message.get("reasoning_content") or ""
        )
        self.assertTrue(answer.strip(), message)


if __name__ == "__main__":
    unittest.main()
