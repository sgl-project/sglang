"""Prefill context parallelism for Qwen4-Exp (QSA + GDN) on Intel XPU.

With CP-TP group sharing each rank scores and attends its zigzag query rows
through the QSA indexer and sparse attention, while the GDN and MoE layers keep
their TP partition. A CP2 server must reproduce the prompt logprobs of a
single-XPU server at every position, including positions past the indexer
budget and chunks over a cached prefix.

The model is the tiny random checkpoint of sglang.test.xpu.tiny_qwen4_exp.
"""

import shutil
import tempfile
import unittest

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.test.xpu.tiny_qwen4_exp import INDEXER_BUDGET, build_tiny_qwen4_exp

register_xpu_ci(est_time=400, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
_SKIP_REASON = f"Prefill CP needs 2 XPUs, found {_XPU_DEVICE_COUNT}"

# Short, under the indexer budget, and past it over 3 and 6 chunks.
PROMPT_LENGTHS = (7, 1000, 3001, 6000)
COMMON_ARGS = [
    "--device",
    "xpu",
    "--trust-remote-code",
    "--disable-radix-cache",
    "--cuda-graph-backend-decode",
    "disabled",
    "--context-length",
    "8192",
    "--mem-fraction-static",
    "0.5",
]
# Measured on Arc Pro B60: CP2 differs from TP1 by a mean of at most 0.0034 per
# prompt (bf16 noise; HF bf16 vs fp32 is 0.004). Halving the CP attention
# output moves the mean to 0.017-0.052.
MAX_MEAN_LOGPROB_DELTA = 0.008


def _prompt_logprobs(base_url: str) -> dict[int, list[float]]:
    result = {}
    for length in PROMPT_LENGTHS:
        response = requests.post(
            base_url + "/generate",
            json={
                "input_ids": [100 + (i * 7919) % 50000 for i in range(length)],
                "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                "return_logprob": True,
                "logprob_start_len": 0,
            },
            timeout=600,
        )
        response.raise_for_status()
        meta = response.json()["meta_info"]
        # Entry i scores token i + 1 from the query at position i.
        result[length] = [item[0] for item in meta["input_token_logprobs"][1:]] + [
            meta["output_token_logprobs"][0][0]
        ]
    return result


def _collect(model_path: str, other_args: list[str]) -> tuple[dict, dict]:
    process = popen_launch_server(
        model_path,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=COMMON_ARGS + other_args,
    )
    try:
        info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=60).json()
        return _prompt_logprobs(DEFAULT_URL_FOR_TEST), info
    finally:
        terminate_and_kill_process_tree(process)


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 2 or is_in_ci(), _SKIP_REASON)
class TestXpuQsaPrefillCp(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if _XPU_DEVICE_COUNT < 2:
            raise RuntimeError(_SKIP_REASON)
        cls.model_dir = tempfile.mkdtemp(prefix="qwen4-exp-tiny-")
        build_tiny_qwen4_exp(cls.model_dir)
        cls.reference, _ = _collect(cls.model_dir, ["--tp-size", "1"])
        cls.cp, cls.cp_info = _collect(
            cls.model_dir,
            [
                "--tp-size",
                "2",
                "--attn-cp-size",
                "2",
                "--enable-prefill-cp",
                "--cp-strategy",
                "zigzag",
                # Prompts past 1024 tokens span several chunks, so later chunks
                # attend over a prefix written by earlier CP chunks.
                "--chunked-prefill-size",
                "1024",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.model_dir, ignore_errors=True)

    def test_cp_tp_group_sharing_is_derived(self):
        # Without it the server would silently serve the prompt unsharded.
        self.assertTrue(self.cp_info["enable_cp_tp_group_sharing"])

    def test_cp_matches_single_xpu(self):
        for length in PROMPT_LENGTHS:
            with self.subTest(prompt_tokens=length):
                deltas = [
                    abs(ref - cp)
                    for ref, cp in zip(self.reference[length], self.cp[length])
                ]
                self.assertEqual(len(deltas), length)
                within, past = deltas[:INDEXER_BUDGET], deltas[INDEXER_BUDGET:]
                self.assertLess(sum(within) / len(within), MAX_MEAN_LOGPROB_DELTA)
                if past:
                    self.assertLess(sum(past) / len(past), MAX_MEAN_LOGPROB_DELTA)


if __name__ == "__main__":
    unittest.main()
