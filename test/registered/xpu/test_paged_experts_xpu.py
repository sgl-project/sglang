"""Paged experts on XPU match the unpaged model: prompt and greedy decode logprobs of each prompt,
prefill planned on the host and decode captured, on XPU's default MoE kernel and on triton.

Prompts go one at a time: XPU has no batch-invariant mode here, so a batch's logprobs depend on
how the scheduler groups its prefills, paged or not."""

import json
import unittest

import requests

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_xpu_ci(est_time=420, suite="extra-test-1-gpu-xpu")

PROMPTS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "The ocean's waves crash against the shore in an endless rhythm,",
]
SERVER_ARGS = [
    "--attention-backend",
    "intel_xpu",
    "--cuda-graph-backend-decode",
    "full",
    "--cuda-graph-max-bs-decode",
    "1",
    "--disable-prefill-cuda-graph",
    "--skip-server-warmup",
    "--max-total-tokens",
    "4096",
    # gpt-oss-20b's unpaged weights take 0.6 of a 24 GB B60; the token cap bounds the KV pool.
    "--mem-fraction-static",
    "0.7",
    "--disable-radix-cache",
]
# 16 slots: a multiple of 8, as XPU's default MoE kernel needs, and fewer than the experts.
PAGED_ARGS = ["--enable-paged-experts", "--paged-experts-num-resident", "16"]
_FOUR_LAYERS = ["--json-model-override-args", json.dumps({"num_hidden_layers": 4})]


class _PagedMatchesUnpaged:
    model: str
    server_args = ()

    @classmethod
    def setUpClass(cls):
        # One after the other: the two servers do not both fit one card.
        cls.reference = _serve_and_score(cls.model, [*cls.server_args])
        cls.paged = _serve_and_score(cls.model, [*cls.server_args, *PAGED_ARGS])

    def test_matches_unpaged(self):
        for prompt, ref, got in zip(PROMPTS, self.reference, self.paged):
            with self.subTest(prompt=prompt[:30]):
                self.assertEqual(got, ref)


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuBf16(_PagedMatchesUnpaged, CustomTestCase):
    """Unquantized experts on XPU's default kernel (sgl-kernel-xpu)."""

    model = "Qwen/Qwen3-30B-A3B"
    server_args = _FOUR_LAYERS


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuBf16Triton(_PagedMatchesUnpaged, CustomTestCase):
    model = "Qwen/Qwen3-30B-A3B"
    server_args = [*_FOUR_LAYERS, "--moe-runner-backend", "triton"]


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuMxfp4(_PagedMatchesUnpaged, CustomTestCase):
    """MXFP4 experts (16 of 32 resident), loaded from one tensor per layer and repacked."""

    model = DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE


def _serve_and_score(model, other_args):
    process = popen_launch_server(
        model,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=SERVER_ARGS + other_args,
    )
    try:
        return [_generate(prompt) for prompt in PROMPTS]
    finally:
        terminate_and_kill_process_tree(process)


def _generate(prompt):
    """Prompt logprobs and greedy decode (token, logprob) pairs."""
    meta = requests.post(
        DEFAULT_URL_FOR_TEST + "/generate",
        json={
            "text": prompt,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 16,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": 0,
        },
    ).json()["meta_info"]
    return (
        [lp for lp, _, _ in meta["input_token_logprobs"]],
        [(tok, lp) for lp, tok, _ in meta["output_token_logprobs"]],
    )


if __name__ == "__main__":
    unittest.main(verbosity=3)
