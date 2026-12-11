"""KDA and Inkling hybrid models with DSPARK speculative decoding on the unified
memory pool keep the static pools' GSM8K accuracy and acceptance length.
Kimi-Linear verifies through KDA scratch, Inkling-Small and Inkling-2-Mini
through their short-conv and sliding-window writers; on the unified pool each
writes its per-step scratch into request entries."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_parity_kit import UnifiedPoolParityMixin
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dcp"))
from test_kimi_linear_dcp_dspark4 import _write_dummy_qwen3_dspark_draft  # noqa: E402

register_cuda_ci(est_time=2400, stage="weekly", runner_config="4-gpu-b200")

INKLING_SMALL_MODEL = os.environ.get(
    "INKLING_SMALL_TEST_MODEL_PATH", "thinkingmachines/Inkling-Small-NVFP4"
)
INKLING_SMALL_DSPARK_DRAFT = os.environ.get(
    "INKLING_SMALL_DSPARK_DRAFT_PATH", "RadixArk/Inkling-Small-DSpark"
)
INKLING2_MINI_MODEL = os.environ.get(
    "INKLING2_MINI_TEST_MODEL_PATH", "thinkingmachines/Inkling-2-Mini"
)


class TestKimiLinearDSparkUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    """Kimi-Linear has no draft checkpoint; a dummy-weight DSPARK draft still
    drives KDA verify, so accuracy is the signal and acceptance stays near 1."""

    model = "moonshotai/Kimi-Linear-48B-A3B-Instruct"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._draft_root = tempfile.mkdtemp(prefix="kimi_linear_dspark_draft_")
        cls.other_args = [
            "--trust-remote-code",
            "--tp",
            "4",
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            _write_dummy_qwen3_dspark_draft(Path(cls._draft_root)),
            "--speculative-draft-load-format",
            "dummy",
            "--random-seed",
            "0",
            "--mem-fraction-static",
            "0.8",
        ]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._draft_root, ignore_errors=True)
        super().tearDownClass()


class TestInklingSmallDSparkUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    model = INKLING_SMALL_MODEL
    other_args = [
        "--tp",
        "4",
        "--trust-remote-code",
        "--quantization",
        "modelopt_fp4",
        "--attention-backend",
        "fa4",
        "--page-size",
        "128",
        "--fp4-gemm-backend",
        "flashinfer_trtllm",
        "--moe-runner-backend",
        "flashinfer_trtllm_routed",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        INKLING_SMALL_DSPARK_DRAFT,
        "--speculative-draft-attention-backend",
        "fa4",
        "--mem-fraction-static",
        "0.8",
    ]


class TestInkling2MiniDSparkUnifiedParity(UnifiedPoolParityMixin, CustomTestCase):
    model = INKLING2_MINI_MODEL
    other_args = [
        "--tp",
        "1",
        "--attention-backend",
        "fa4",
        "--dtype",
        "bfloat16",
        "--page-size",
        "128",
        "--speculative-algorithm",
        "DSPARK",
    ]


if __name__ == "__main__":
    unittest.main()
