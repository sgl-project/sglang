"""End-to-end SHM PD smoke test on two CUDA GPUs without an RDMA NIC."""

import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_cuda_ci(est_time=150, stage="base-b", runner_config="2-gpu-large")


class TestShmPD(PDDisaggregationServerBase):
    use_rdma = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = "Qwen/Qwen3-0.6B"
        cls.transfer_backend = ["--disaggregation-transfer-backend", "shm"]
        cls.rdma_devices = []
        cls.extra_prefill_args = [
            "--dtype",
            "bfloat16",
            "--disaggregation-enable-kv-checksum",
        ]
        cls.extra_decode_args = [
            *cls.extra_prefill_args,
            "--disaggregation-decode-enable-radix-cache",
        ]
        cls.launch_all()

    def test_repeated_prefix_and_multiple_slots(self):
        prefix = "The quick brown fox jumps over the lazy dog. " * 256
        answers = []
        for suffix in (
            "Paris is the capital of",
            "Two plus two equals",
            "Paris is the capital of",
        ):
            response = requests.post(
                self.lb_url + "/generate",
                json={
                    "text": prefix + suffix,
                    "sampling_params": {
                        "temperature": 0,
                        "ignore_eos": True,
                        "max_new_tokens": 8,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            self.assertEqual(result["meta_info"]["completion_tokens"], 8)
            self.assertTrue(result["text"])
            answers.append(result["text"])
        self.assertEqual(answers[0], answers[2])


if __name__ == "__main__":
    unittest.main()
