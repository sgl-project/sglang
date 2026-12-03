"""Check greedy token parity with the published XPress checkpoint."""

import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=180, stage="extra-a", runner_config="1-gpu-small")


class TestXPressServer(CustomTestCase):
    def _generate(self, prompts, extra_args):
        process = popen_launch_server(
            "Qwen/Qwen3-8B",
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--dtype",
                "bfloat16",
                "--attention-backend",
                "flashinfer",
                "--enable-deterministic-inference",
                "--chunked-prefill-size",
                "4096",
                "--max-running-requests",
                "2",
                "--mem-fraction-static",
                "0.7",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                *extra_args,
            ],
        )
        try:
            outputs = []
            for prompt in prompts:
                # Keep prefill at BS=1 in both launches so scheduler packing
                # never changes the prefill inputs for the comparison.
                response = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "text": prompt,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 32,
                            "ignore_eos": True,
                        },
                    },
                    timeout=120,
                )
                response.raise_for_status()
                outputs.append(response.json())
            return outputs
        finally:
            terminate_and_kill_process_tree(process)

    def test_greedy_token_parity_with_target(self):
        prompts = (
            "List the months of the year in order: January, February,",
            "Complete the Python function:\n\ndef fibonacci(n):\n",
        )
        reference = self._generate(prompts, [])
        speculative = self._generate(
            prompts,
            [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                "UIUC-SSAIL/Qwen3-8B-XPress-b16",
                "--speculative-num-draft-tokens",
                "16",
            ],
        )
        for prompt, expected, actual in zip(
            prompts, reference, speculative, strict=True
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(len(expected["output_ids"]), 32)
                self.assertEqual(actual["output_ids"], expected["output_ids"])
                self.assertGreater(actual["meta_info"]["spec_verify_ct"], 0)
        self.assertGreater(
            sum(out["meta_info"]["spec_num_correct_drafts"] for out in speculative),
            0,
        )


if __name__ == "__main__":
    unittest.main()
