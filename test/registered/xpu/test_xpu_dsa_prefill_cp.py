"""Interleave prefill context parallelism for DSA attention on Intel XPU.

Each CP rank holds every second token of a prompt, so its queries are strided
and must attend through their own top-k key rows. A CP2 server must reproduce
the prompt logprobs of a single-XPU server at every position, including
positions with more keys than index_topk and chunks over a cached prefix.
"""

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

register_xpu_ci(est_time=300, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
_SKIP_REASON = f"Prefill CP needs 2 XPUs, found {_XPU_DEVICE_COUNT}"

# Random weights, 8 heads (the XPU sparse MLA kernel fuses 8 heads), real
# kv_lora_rank 512 and index_topk 2048.
MODEL = "yujiepan/glm-5.1-tiny-random"
INDEX_TOPK = 2048
# Short, at the top-k boundary, and past it.
PROMPT_LENGTHS = (7, 1000, INDEX_TOPK + 1, 3001)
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
# Measured on Arc Pro B60 against TP1. While a query has at most INDEX_TOPK keys,
# TP2 differs by at most 0.003, and strided queries through the dense causal
# kernel were off by up to 0.12. Past it, near-tied index scores can swap a key
# at the top-k cut even for TP2 (max 0.03, mean 0.001), while attending to every
# key instead of the top-k moved the mean by 0.035.
MAX_DELTA_WITHIN_TOPK = 0.01
MAX_MEAN_DELTA_PAST_TOPK = 0.003


def _prompt_ids(length: int) -> list[int]:
    return [100 + (i * 7919) % 50000 for i in range(length)]


def _prompt_logprobs(base_url: str) -> dict[int, list[float]]:
    result = {}
    for length in PROMPT_LENGTHS:
        response = requests.post(
            base_url + "/generate",
            json={
                "input_ids": _prompt_ids(length),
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


def _collect(other_args: list[str]) -> dict[int, list[float]]:
    process = popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=COMMON_ARGS + other_args,
    )
    try:
        return _prompt_logprobs(DEFAULT_URL_FOR_TEST)
    finally:
        terminate_and_kill_process_tree(process)


_reference: dict[int, list[float]] = {}


def _single_xpu_reference() -> dict[int, list[float]]:
    if not _reference:
        _reference.update(_collect(["--tp-size", "1"]))
    return _reference


class _XpuDsaInterleavePrefillCpBase:
    graph_args: list[str] = []

    @classmethod
    def setUpClass(cls):
        if _XPU_DEVICE_COUNT < 2:
            raise RuntimeError(_SKIP_REASON)
        cls.reference = _single_xpu_reference()
        cls.cp = _collect(
            [
                "--tp-size",
                "2",
                "--attn-cp-size",
                "2",
                "--enable-prefill-cp",
                "--cp-strategy",
                "interleave",
                # The 3001-token prompt spans 3 chunks, so later chunks attend
                # over a prefix written by earlier CP chunks.
                "--chunked-prefill-size",
                "1024",
                *cls.graph_args,
            ]
        )

    def test_cp_matches_single_xpu_at_every_position(self):
        for length in PROMPT_LENGTHS:
            with self.subTest(prompt_tokens=length):
                deltas = [
                    abs(ref - cp)
                    for ref, cp in zip(self.reference[length], self.cp[length])
                ]
                self.assertEqual(len(deltas), length)
                # The query at position i attends to i + 1 keys.
                within, past = deltas[:INDEX_TOPK], deltas[INDEX_TOPK:]
                worst = max(range(len(within)), key=within.__getitem__)
                self.assertLess(
                    within[worst], MAX_DELTA_WITHIN_TOPK, f"worst position {worst}"
                )
                if past:
                    self.assertLess(sum(past) / len(past), MAX_MEAN_DELTA_PAST_TOPK)


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 2 or is_in_ci(), _SKIP_REASON)
class TestXpuDsaInterleavePrefillCp(_XpuDsaInterleavePrefillCpBase, CustomTestCase):
    pass


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 2 or is_in_ci(), _SKIP_REASON)
class TestXpuDsaInterleavePrefillCpBreakablePrefillGraph(
    _XpuDsaInterleavePrefillCpBase, CustomTestCase
):
    # CP-local graph segments replay around the eager indexer and attention.
    # Buckets cover a 1,024-token chunk and the shorter ones.
    graph_args = [
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-bs-prefill",
        "256",
        "512",
        "1024",
    ]


if __name__ == "__main__":
    unittest.main()
