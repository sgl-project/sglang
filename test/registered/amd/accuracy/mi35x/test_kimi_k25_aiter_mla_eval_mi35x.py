"""MI35x Kimi-K2.5 aiter MLA backend accuracy tests (4-GPU)

Tests moonshotai/Kimi-K2.5 with the aiter unified attention backend on MI35x,
covering both default and FP8 KV cache configurations.

The FP8 KV cache variant validates the fix for assertion failure
`q_scale.has_value() && kv_scale.has_value()` in aiter ASM MLA decode
when layer.k_scale is None (the RadixAttention default).

NOTE: TP must be <= 4 for Kimi-K2.5 with the aiter MLA kernel.
Kimi-K2.5 has num_attention_heads=64; with tp_size=8 that gives
64/8 = 8 heads per GPU, but the aiter ASM MLA kernel requires
heads_per_gpu % 16 == 0. With tp_size=4: 64/4 = 16 heads, which
satisfies the constraint. (DeepSeek-R1/V3 has 128 heads so TP=8
yields 128/8 = 16 heads and works fine.)

Registry: nightly-test-8-gpu-amd-mi35x-kimi-k25-aiter-mla suite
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
    suite="nightly-test-8-gpu-amd-mi35x-kimi-k25-aiter-mla",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


@dataclass
class ModelConfig:
    """Configuration for a model variant to test."""

    model_path: str
    tp_size: int = 4
    accuracy_threshold: float = 0.92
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


def get_kimi_k25_models() -> List[ModelConfig]:
    """Get Kimi-K2.5 model configurations for MI35x."""
    common_kwargs = {
        "model_path": "moonshotai/Kimi-K2.5",
        # TP=4 required: Kimi-K2.5 has 64 attn heads; aiter ASM MLA needs
        # heads_per_gpu % 16 == 0 → 64/4=16 works, 64/8=8 does not.
        "tp_size": 4,
        "accuracy_threshold": 0.92,
        "timeout": 3600,
    }
    common_args = [
        "--attention-backend",
        "aiter",
        "--chunked-prefill-size",
        "131072",
        "--disable-radix-cache",
        "--mem-fraction-static",
        "0.68",
        "--max-running-requests",
        "64",
        "--trust-remote-code",
        "--watchdog-timeout",
        "1200",
    ]
    common_env = {"SGLANG_AITER_MLA_PERSIST": "1"}

    return [
        ModelConfig(
            **common_kwargs,
            variant="default",
            other_args=common_args,
            env_vars=common_env,
        ),
        # FP8 KV cache — validates the k_scale None fallback fix in
        # aiter ASM MLA decode (all 4 mla_decode_fwd call sites).
        ModelConfig(
            **common_kwargs,
            variant="fp8kv",
            other_args=common_args
            + [
                "--kv-cache-dtype",
                "fp8_e4m3",
            ],
            env_vars=common_env,
        ),
    ]


class TestKimiK25AiterMlaEvalMI35x(unittest.TestCase):
    """Kimi-K2.5 aiter MLA backend accuracy tests on MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = get_kimi_k25_models()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "1319"))

    def test_kimi_k25_accuracy(self):
        """Test Kimi-K2.5 with GSM8K completion benchmark (default & fp8kv)."""
        check_few_shot_models(self, "Kimi-K2.5 aiter MLA (MI35x)")


if __name__ == "__main__":
    unittest.main()
