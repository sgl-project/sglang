import os
import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.npu_eval_accuracy_kit import NPUGSM8KMixin
from sglang.test.ascend.test_ascend_utils import IQUEST_Q1_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(
    est_time=900,
    suite="full-test-16-npu-a3",
    nightly=True,
)


class TestIQuestQ1(NPUGSM8KMixin, CustomTestCase):
    """Test IQuestLab/IQuest-Q1 on Ascend A3.

    [Test Category] Model
    [Test Target] IQuestLab/IQuest-Q1
    """

    model = IQUEST_Q1_WEIGHTS_PATH

    gsm8k_score_threshold = 0.80
    gsm8k_num_examples = 20
    gsm8k_backend = "sgl_eval"
    gsm8k_thinking = True
    gsm8k_max_tokens = 512

    process = None

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST

        # Server environment
        env = os.environ.copy()

        env["HCCL_BUFFSIZE"] = "1024"
        env["SGLANG_SET_CPU_AFFINITY"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        # Keep consistent with the manual serving configuration.
        env.pop("PYTORCH_NPU_ALLOC_CONF", None)

        print(f"Model path: {cls.model}", flush=True)
        print(f"Base URL: {cls.base_url}", flush=True)

        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=3600,
            device="npu",
            env=env,
            other_args=[
                # Model configuration
                "--trust-remote-code",
                "--dtype",
                "bfloat16",

                # Attention backend
                "--attention-backend",
                "ascend",

                # Parallel configuration
                "--tp-size",
                "16",
                "--dp-size",
                "1",
                "--pp-size",
                "1",
                "--ep-size",
                "1",
                # Memory and scheduling
                "--mem-fraction-static",
                "0.95",
                "--context-length",
                "2048",
                "--chunked-prefill-size",
                "2048",
                "--max-running-requests",
                "16",

                # Disable unsupported optimization paths
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--disable-custom-all-reduce",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            kill_process_tree(cls.process.pid)


if __name__ == "__main__":
    unittest.main()
