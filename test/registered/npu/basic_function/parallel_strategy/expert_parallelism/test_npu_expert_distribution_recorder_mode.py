import glob
import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import (
    QWEN3_30B_A3B_INSTRUCT_2507_WEIGHTS_PATH,
    run_command,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    admin_post,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="extra-b-test-2-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="nightly-test-2-npu-a3", nightly=True)


class TestExpertDistributionRecorderModeStatic(CustomTestCase):
    """Testcase: Verify set the parameter --expert-distribution-recorder-mode，
    will generate .pt file and the inference request successfully.

    [Test Category] Parameter
    [Test Target] --expert-distribution-recorder-mode
    """

    expert_distribution_recorder_mode = "stat"
    enable_eplb = True

    a2a_args = [
        "--moe-a2a-backend",
        "ascend_ops",
        "--moe-ascend-ops-config",
        '{"prefill": "alltoallv", "decode": "low_latency"}',
    ]
    # Extra env vars only needed by subclasses whose A2A backend still depends on DeepEP.
    extra_env = {}

    path = "/tmp/pt"

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            QWEN3_30B_A3B_INSTRUCT_2507_WEIGHTS_PATH,
            DEFAULT_URL_FOR_TEST,
            DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--attention-backend",
                "ascend",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--mem-fraction-static",
                "0.8",
                "--tp-size",
                "2",
                "--expert-parallel-size",
                "2",
                *(["--enable-eplb"] if cls.enable_eplb else []),
                *cls.a2a_args,
                "--expert-distribution-recorder-mode",
                cls.expert_distribution_recorder_mode,
                *ADMIN_LAUNCH_ARGS_FOR_TEST,
            ],
            env={
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
                "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1",
                "HCCL_BUFFSIZE": "1024",
                "SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR": f"{cls.path}",
                "TRANSFORMERS_VERBOSITY": "error",
                **cls.extra_env,
            },
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        run_command(f"rm -rf {cls.path}")

    def test_recorder_mode(self):
        # Start recording
        admin_post(
            f"{DEFAULT_URL_FOR_TEST}/start_expert_distribution_record",
        )

        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 32,
                },
            },
        )
        self.assertEqual(
            response.status_code, 200, "The request status code is not 200."
        )
        self.assertIn(
            "Paris", response.text, "The inference result does not include Paris."
        )

        # Stop recording
        admin_post(
            f"{DEFAULT_URL_FOR_TEST}/stop_expert_distribution_record",
        )

        # Export the .pt file
        admin_post(
            f"{DEFAULT_URL_FOR_TEST}/dump_expert_distribution_record",
        )

        # Check distribution_recorder_files
        distribution_recorder_suffixes = ["*.pt"]
        distribution_recorder_files = []
        for suffix in distribution_recorder_suffixes:
            distribution_recorder_files.extend(
                glob.glob(os.path.join(self.path, "**", suffix), recursive=True)
            )
        self.assertGreater(
            len(distribution_recorder_files),
            0,
            msg=f"No distribution recorder",
        )


class TestExpertDistributionRecorderModeStatApprox(
    TestExpertDistributionRecorderModeStatic
):
    # stat_approx still relies on DeepEP's normal-mode dispatch statistics.
    a2a_args = ["--moe-a2a-backend", "deepep", "--deepep-mode", "normal"]
    extra_env = {"DEEPEP_HYBRID_DEPLOYMENT": "1"}
    expert_distribution_recorder_mode = "stat_approx"


class TestExpertDistributionRecorderPerPass(TestExpertDistributionRecorderModeStatic):
    expert_distribution_recorder_mode = "per_pass"
    enable_eplb = False


class TestExpertDistributionRecorderPerToken(TestExpertDistributionRecorderModeStatic):
    expert_distribution_recorder_mode = "per_token"
    enable_eplb = False


if __name__ == "__main__":
    unittest.main()
