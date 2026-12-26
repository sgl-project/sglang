import os
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    popen_launch_server,
    write_github_step_summary,
)

register_amd_ci(
    est_time=4800,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-qwen35-triton-dcp",
    nightly=True,
)
register_cuda_ci(est_time=4800, stage="nightly", runner_config="4-gpu-b200")

QWEN35_MODEL_PATH = os.environ.get("QWEN3_5_MODEL_PATH", "Qwen/Qwen3.5-397B-A17B-FP8")
SERVER_LAUNCH_TIMEOUT = 4800
TP_SIZE = 4
DCP_SIZE = 4
GSM8K_ACCURACY_THRESHOLD = 0.90


class TestQwen35TritonDCPGsm8k(CustomTestCase):
    """Qwen3.5 Triton DCP (TP4/DCP4) full GSM8K accuracy."""

    attention_args = ["--attention-backend", "triton"]
    summary_name = "qwen3.5-triton-dcp4"

    @classmethod
    def setUpClass(cls):
        cls.model = QWEN35_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST

        other_args = [
            "--trust-remote-code",
            "--tp",
            str(TP_SIZE),
            "--dcp-size",
            str(DCP_SIZE),
            *cls.attention_args,
            "--context-length",
            "1048576",
            "--json-model-override-args",
            (
                '{"rope_scaling":{"rope_type":"yarn","factor":4.0,'
                '"original_max_position_embeddings":262144}}'
            ),
        ]
        env = os.environ.copy()
        if torch.version.hip:
            env["SGLANG_USE_AITER"] = "1"
            env["HSA_NO_SCRATCH_RECLAIM"] = "1"

        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=other_args,
            env=env,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            api="completion",
            max_tokens=512,
            num_examples=1319,
            num_threads=32,
            num_shots=5,
        )
        metrics = run_eval(args)
        print(f"{metrics=}")

        if is_in_ci():
            write_github_step_summary(
                f'### test_a_gsm8k ({self.summary_name})\n{metrics["score"]=:.3f}\n'
            )
        self.assertGreater(metrics["score"], GSM8K_ACCURACY_THRESHOLD)


@unittest.skipIf(torch.version.hip, "TRTLLM MHA is CUDA-only")
class TestQwen35TrtllmMhaDecodeDCPGsm8k(TestQwen35TritonDCPGsm8k):
    """TRTLLM MHA DCP decode with Triton prefill (TP4/DCP4)."""

    attention_args = [
        "--prefill-attention-backend",
        "triton",
        "--decode-attention-backend",
        "trtllm_mha",
    ]
    summary_name = "qwen3.5-trtllm-mha-decode-dcp4"


if __name__ == "__main__":
    unittest.main()
