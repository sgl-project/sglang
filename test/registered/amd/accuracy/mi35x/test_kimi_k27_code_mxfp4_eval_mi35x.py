"""MI35x Kimi-K2.7-Code-MXFP4 aiter MLA backend accuracy tests (4-GPU)

Tests Kimi-K2.7-Code-MXFP4 with the aiter unified attention backend on MI35x.
This model uses mixed quantization: mxfp4 for MoE layers and fp8 per-channel
for attention projections (q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj,
o_proj). The per-channel fp8 detection fix ensures the correct kernel path is
selected for each layer type.

Registry: nightly-test-4-gpu-amd-mi35x-kimi-k27-code-mxfp4-aiter-mla suite
"""

import os
import unittest
from dataclasses import dataclass
from typing import List, Optional

from sglang.test.amd.gsm8k import check_few_shot_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_amd_ci(
    est_time=7200,
    suite="nightly-test-4-gpu-amd-mi35x-kimi-k27-code-mxfp4-aiter-mla",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


@dataclass
class ModelConfig:
    """Configuration for a model variant to test."""

    model_path: str
    tp_size: int = 4
    accuracy_threshold: float = 0.94
    other_args: Optional[List[str]] = None
    env_vars: Optional[dict] = None
    timeout: Optional[int] = None
    variant: Optional[str] = None

    def __post_init__(self):
        if self.other_args is None:
            self.other_args = []
        if self.env_vars is None:
            self.env_vars = {}

    def get_display_name(self) -> str:
        if self.variant:
            return f"{self.model_path} ({self.variant})"
        return self.model_path


def get_kimi_k27_code_mxfp4_models() -> List[ModelConfig]:
    """Get Kimi-K2.7-Code-MXFP4 model configurations for MI35x."""
    common_kwargs = {
        "model_path": "amd/Kimi-K2.7-Code-MXFP4",
        "tp_size": 4,
        "accuracy_threshold": 0.94,
        "timeout": 3600,
    }
    common_args = [
        "--attention-backend",
        "aiter",
        "--disable-radix-cache",
        "--mem-fraction-static",
        "0.90",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--trust-remote-code",
        "--watchdog-timeout",
        "1200",
        "--enable-aiter-allreduce-fusion",
    ]

    return [
        ModelConfig(
            **common_kwargs,
            variant="default",
            other_args=common_args,
        ),
    ]


class TestKimiK27CodeMXFP4AiterMlaEvalMI35x(unittest.TestCase):
    """Kimi-K2.7-Code-MXFP4 aiter MLA backend accuracy tests on MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = get_kimi_k27_code_mxfp4_models()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "1319"))

    def test_kimi_k27_code_mxfp4_accuracy(self):
        """Test Kimi-K2.7-Code-MXFP4 with GSM8K completion benchmark."""
        check_few_shot_models(self, "Kimi-K2.7-Code-MXFP4 aiter MLA (MI35x)")


if __name__ == "__main__":
    unittest.main()
