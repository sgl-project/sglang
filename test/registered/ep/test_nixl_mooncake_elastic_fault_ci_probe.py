"""Single-test NIXL A2A + Mooncake Elastic fault probe for draft validation."""

import os
import subprocess
import time
import unittest
from types import SimpleNamespace

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import get_rdma_devices_args
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_MLA_FP8_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    try_cached_model,
)

register_cuda_ci(est_time=600, stage="extra-b", runner_config="8-gpu-h200")

os.environ.setdefault("DEFAULT_MODEL_CACHE_DIR", "/mnt/qjh000/models")
TEST_MODEL = os.environ.get(
    "NIXL_EP_TEST_MODEL", try_cached_model(DEFAULT_MLA_FP8_MODEL_NAME_FOR_TEST)
)
os.environ.setdefault("SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK", "1024")
IB_DEVICES = get_rdma_devices_args()


class TestNixlMooncakeElasticFault(CustomTestCase):
    # The scheduler title is embedded in the full command line on rerun-test
    # workers, so avoid anchoring the pkill pattern to the whole argv string.
    pkill_process = "sglang::scheduler_DP1_TP1_EP1"

    @classmethod
    def setUpClass(cls):
        cls.model = TEST_MODEL
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--moe-a2a-backend",
                "nixl",
                "--deepep-mode",
                "low_latency",
                "--tp",
                "8",
                "--attn-dp-size",
                "8",
                "--elastic-ep-backend",
                "mooncake",
                "--mooncake-ib-device",
                IB_DEVICES,
                "--enable-eplb",
                "--ep-num-redundant-experts",
                "24",
                "--moe-dense-tp-size",
                "1",
                "--enable-dp-lm-head",
                "--mem-fraction-static",
                "0.78",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        cls.process.wait(timeout=15)
        time.sleep(2)

    def test_gsm8k_fault_1(self):
        subprocess.run(["pkill", "-f", self.pkill_process], check=True)
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "Hello",
                "sampling_params": {"max_new_tokens": 1},
                "routed_dp_rank": 0,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        metrics = run_sgl_eval(
            SimpleNamespace(
                base_url=self.base_url,
                model=self.model,
                eval_name="gsm8k",
                max_tokens=512,
                num_examples=200,
                num_threads=128,
            )
        )
        print(metrics)
        self.assertGreater(metrics["score"], 0.60)


if __name__ == "__main__":
    unittest.main()
