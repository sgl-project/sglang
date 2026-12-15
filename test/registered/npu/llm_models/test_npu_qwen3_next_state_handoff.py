import unittest

import requests
from transformers import AutoTokenizer

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import (
    QWEN3_NEXT_80B_A3B_INSTRUCT_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=1800, suite="full-test-8-npu-a3", nightly=True)


class TestQwen3NextStateHandoff(CustomTestCase):
    """Testcase: Verify the GDN prefill->decode state handoff on Qwen3-Next.

    GigaChat 3.5 bridges sgl-kernel-npu's chunk-kernel state layout
    ([N, H, K, V]) to the [N, H, V, K] pool read by the decode kernel. That
    bridge is model-independent, so exercise it on an existing NPU GDN model:
    tokens produced by decode must agree with a fresh prefill of the same
    prefix. With a transposed state the continuation diverges immediately,
    while a fresh-prefill-only check cannot see the writeback/readback layout.

    [Test Category] Model
    [Test Target] Qwen/Qwen3-Next-80B-A3B-Instruct
    """

    model = QWEN3_NEXT_80B_A3B_INSTRUCT_WEIGHTS_PATH
    other_args = [
        "--trust-remote-code",
        "--attention-backend",
        "ascend",
        "--tp-size",
        "8",
        "--mem-fraction-static",
        "0.85",
        "--disable-radix-cache",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=2400,
            other_args=cls.other_args,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _generate(self, input_ids, max_new_tokens):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": 0,
                },
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()["output_ids"]

    def test_prefill_decode_state_handoff(self):
        tokenizer = AutoTokenizer.from_pretrained(
            self.model, trust_remote_code=True
        )
        prompt_ids = tokenizer("The capital of France is", add_special_tokens=False)[
            "input_ids"
        ]

        decoded = self._generate(prompt_ids, 6)
        self.assertGreaterEqual(len(decoded), 6)

        matches = 0
        checks = 0
        for prefix_len in range(1, 6):
            checks += 1
            next_id = self._generate(prompt_ids + decoded[:prefix_len], 1)[0]
            matches += int(next_id == decoded[prefix_len])

        # One mismatch is allowed for bf16 prefill/decode kernel noise; a
        # transposed recurrent state mismatches almost every step.
        self.assertGreaterEqual(
            matches,
            checks - 1,
            "Decode and prefill disagree on the continuation "
            f"(matches={matches}/{checks}, decoded={decoded}); the GDN "
            "prefill->decode state handoff layout is broken.",
        )


if __name__ == "__main__":
    unittest.main()
