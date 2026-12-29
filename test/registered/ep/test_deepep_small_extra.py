import json
import os
import tempfile
import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_MLA,
    DEFAULT_MODEL_NAME_FOR_TEST_MLA_NEXTN,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=380, stage="extra-b", runner_config="4-gpu-h100")


class TestHybridDPTP(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST_MLA
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--attn-dp-size",
                "2",
                "--moe-a2a-backend",
                "deepep",
                "--cuda-graph-max-bs-decode",
                "128",
                "--max-running-requests",
                "256",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(metrics)

        self.assertGreater(metrics["score"], 0.60)


class TestTBOWithTPAttn(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST_MLA
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--moe-a2a-backend",
                "deepep",
                "--enable-two-batch-overlap",
                "--cuda-graph-max-bs-decode",
                "128",
                "--max-running-requests",
                "512",
                "--mem-fraction-static",  # temp fix as DeepEP buffer is too large.
                "0.7",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(metrics)

        self.assertGreater(metrics["score"], 0.60)


# There exists bug when using MTP + TBO + attn_tp_size > 1, currently skip that case.
# @unittest.skip("covered in TestMTPWithTPAttnAndTBO")
class TestTBOWithTPAttnAndDenseDP(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST_MLA
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--moe-dense-tp-size",
                "1",
                "--moe-a2a-backend",
                "deepep",
                "--enable-two-batch-overlap",
                "--cuda-graph-max-bs-decode",
                "128",
                "--max-running-requests",
                "512",
                "--mem-fraction-static",  # temp fix as DeepEP buffer is too large.
                "0.7",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(metrics)

        self.assertGreater(metrics["score"], 0.60)


class TestAdaptiveMTPWithTBOAndTPAttn(CustomTestCase):
    """Adaptive tiers must keep two-batch overlap working when they are swapped.

    One candidate per batch-size slot, so load alone moves steps 3 -> 5 -> 3."""

    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST_MLA
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        config_path = os.path.join(cls.tmp.name, "adaptive.json")
        with open(config_path, "w") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [3], "warmup_batches": 0},
                    "8": {"candidate_steps": [5], "warmup_batches": 0},
                },
                f,
            )
        cls.log_path = os.path.join(cls.tmp.name, "server.log")
        log = open(cls.log_path, "w")
        cls.addClassCleanup(log.close)
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--moe-a2a-backend",
                "deepep",
                "--enable-two-batch-overlap",
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-draft-model-path",
                DEFAULT_MODEL_NAME_FOR_TEST_MLA_NEXTN,
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
                "--speculative-adaptive",
                "--speculative-adaptive-config",
                config_path,
                "--cuda-graph-max-bs-decode",
                "32",
                "--max-running-requests",
                "32",
                "--mem-fraction-static",
                "0.7",
            ],
            return_stdout_stderr=(log, log),
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def _generate(self, batch_size: int) -> None:
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": ["Count from 1 to 400: 1, 2, 3,"] * batch_size,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 64,
                    "ignore_eos": True,
                },
            },
            timeout=180,
        )
        self.assertEqual(response.status_code, 200, response.text)

    def test_gsm8k_after_tier_switches(self):
        self._generate(4)
        start = os.path.getsize(self.log_path)
        self._generate(16)
        self._generate(4)
        with open(self.log_path) as f:
            f.seek(start)
            self.assertRegex(f.read(), r"(?s)steps 3 -> 5.*steps 5 -> 3")

        metrics = run_eval(gsm8k_completion_args(self.base_url, self.model))
        print(metrics)
        self.assertGreater(metrics["score"], 0.60)


if __name__ == "__main__":
    unittest.main()
