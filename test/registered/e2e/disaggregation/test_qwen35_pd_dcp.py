import os
import unittest

import requests
import torch
from transformers import AutoTokenizer

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_cuda_ci(est_time=600, stage="weekly", runner_config="4-gpu-b200")

QWEN35_MODEL = os.environ.get("QWEN3_5_MODEL_PATH", "Qwen/Qwen3.5-27B")
PHYSICAL_PAGE_SIZE = 16
CHUNKED_PREFILL_SIZE = 8192
LONG_CONTEXT_TOKENS = int(os.environ.get("SGLANG_TEST_PD_LONG_CONTEXT_TOKENS", "32768"))
LONG_CONTEXT_DEPTHS = tuple(
    float(value)
    for value in os.environ.get("SGLANG_TEST_PD_NIAH_DEPTHS", "0.1,0.5,0.9").split(",")
)
NIAH_KEY = "739391"

COMMON_ARGS = [
    "--attention-backend",
    "triton",
    "--dtype",
    "bfloat16",
    "--random-seed",
    "0",
    "--page-size",
    str(PHYSICAL_PAGE_SIZE),
    "--cuda-graph-backend-prefill",
    "disabled",
    "--mem-fraction-static",
    "0.75",
    "--disable-multimodal",
]
PREFILL_ARGS = [
    "--chunked-prefill-size",
    str(CHUNKED_PREFILL_SIZE),
    "--hybrid-cache-checkpoints-level",
    "3",
    "--disable-decode-cuda-graph",
]
DECODE_ARGS = [
    "--dcp-size",
    "2",
    "--cuda-graph-max-bs-decode",
    "32",
]


def _has_four_gpus() -> bool:
    return torch.cuda.is_available() and torch.cuda.device_count() >= 4


def _build_niah_prompt_ids(tokenizer, target_tokens: int, depth: float, key: str):
    needle = f"\nThe secret passkey for this document is {key}. Remember {key}.\n"
    filler = (
        "The quick brown fox jumps over the lazy dog while clouds drift "
        "across the quiet valley. "
    )
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    prefix = tokenizer.encode(
        "<|im_start|>user\nRead the following text carefully and extract the "
        "6-digit secret passkey.\n",
        add_special_tokens=False,
    )
    suffix = tokenizer.encode(
        "\nWhat is the 6-digit secret passkey? Reply with ONLY the 6 digits."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        add_special_tokens=False,
    )
    body_budget = max(256, target_tokens - len(prefix) - len(suffix) - len(needle_ids))
    reps = (body_budget // len(filler_ids)) + 1
    body = (filler_ids * reps)[:body_budget]
    split = int(len(body) * depth)
    return prefix + body[:split] + needle_ids + body[split:] + suffix


def _generate(*, base_url: str, payload: dict):
    response = requests.post(base_url + "/generate", json=payload, timeout=600)
    response.raise_for_status()
    return response.json()


@unittest.skipUnless(
    _has_four_gpus(),
    "Qwen3.5 GQA/Hybrid-Linear PD+DCP acceptance requires at least four GPUs",
)
class TestQwen35PDDCP2(GSM8KMixin, PDDisaggregationServerBase):
    """Heterogeneous non-MLA (GQA + GDN) PD disaggregation: TP2/DCP1 -> TP2/DCP2."""

    model = QWEN35_MODEL
    gsm8k_score_threshold = 0.90
    gsm8k_num_examples = 200
    gsm8k_num_threads = 16
    gsm8k_num_shots = 5
    prefill_tp_size = 2
    decode_tp_size = 2
    decode_base_gpu_id = 2
    extra_prefill_args = COMMON_ARGS + PREFILL_ARGS
    extra_decode_args = COMMON_ARGS + DECODE_ARGS

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model, trust_remote_code=True)
        cls.launch_all()

    def test_long_context_needle_and_prefix_resend(self):
        for depth in LONG_CONTEXT_DEPTHS:
            prompt_ids = _build_niah_prompt_ids(
                self.tokenizer, LONG_CONTEXT_TOKENS, depth, NIAH_KEY
            )
            with self.subTest(depth=depth, pass_idx=0):
                out = _generate(
                    base_url=self.base_url,
                    payload={
                        "input_ids": prompt_ids,
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
                    },
                )
                self.assertIn(NIAH_KEY, out["text"])
            if depth == 0.5:
                # Re-send exact prompt to verify radix/hybrid checkpoint reuse + DCP relayout.
                with self.subTest(depth=depth, pass_idx=1):
                    out2 = _generate(
                        base_url=self.base_url,
                        payload={
                            "input_ids": prompt_ids,
                            "sampling_params": {
                                "temperature": 0.0,
                                "max_new_tokens": 16,
                            },
                        },
                    )
                    self.assertIn(NIAH_KEY, out2["text"])


if __name__ == "__main__":
    unittest.main()
