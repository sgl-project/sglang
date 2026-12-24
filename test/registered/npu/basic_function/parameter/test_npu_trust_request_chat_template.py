import unittest

import requests
from transformers import AutoTokenizer

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="extra-b-test-1-npu-a3")


class TestNpuTrustRequestChatTemplate(CustomTestCase):
    """Verify request-supplied chat template validation and rendering on NPU."""

    model = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
    messages = [{"role": "user", "content": "The capital of France is"}]
    custom_template = (
        "{{ bos_token }}Custom prompt: {{ messages[0]['content'] }}\nAnswer:"
    )

    def _launch_server(self, trust):
        other_args = [
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        if trust:
            other_args.append("--trust-request-chat-template")

        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )
        self.addCleanup(process.wait, timeout=10)
        self.addCleanup(kill_process_tree, process.pid)

    def _chat_completion(self, use_custom_template=False):
        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": 0,
            "max_tokens": 4,
            "return_input_ids_in_sglext": True,
        }
        if use_custom_template:
            payload["chat_template_kwargs"] = {"chat_template": self.custom_template}

        return requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json=payload,
            timeout=60,
        )

    def test_custom_template_rejected_by_default(self):
        self._launch_server(trust=False)

        response = self._chat_completion()
        self.assertEqual(response.status_code, 200, response.text)

        response = self._chat_completion(use_custom_template=True)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("--trust-request-chat-template", response.text)
        print(f"Default server rejection (HTTP 400): {response.text}")

    def test_custom_template_applied_when_trusted(self):
        self._launch_server(trust=True)
        tokenizer = AutoTokenizer.from_pretrained(self.model)

        response = self._chat_completion()
        self.assertEqual(response.status_code, 200, response.text)
        default_input_ids = response.json()["sglext"]["input_ids"]

        response = self._chat_completion(use_custom_template=True)
        self.assertEqual(response.status_code, 200, response.text)
        custom_input_ids = response.json()["sglext"]["input_ids"]

        message = self.messages[0]["content"]
        expected_prompt = f"{tokenizer.bos_token}Custom prompt: {message}\nAnswer:"
        expected_input_ids = tokenizer.encode(
            expected_prompt, add_special_tokens=False
        )
        self.assertEqual(custom_input_ids, expected_input_ids)
        self.assertNotEqual(custom_input_ids, default_input_ids)
        print(f"Default prompt token IDs: {default_input_ids}")
        print(f"Custom prompt token IDs: {custom_input_ids}")
        print(f"Expected prompt token IDs: {expected_input_ids}")


if __name__ == "__main__":
    unittest.main()
