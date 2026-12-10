"""PD with interleave prefill CP for DSA attention on Intel XPU.

Prefill runs TP2 with interleave CP2, so each rank computes every second
token's KV and index key and all-gathers the rest. Decode runs on its own XPU
and sees only the transferred KV and index-key cache, so its output logprobs
match a single-XPU server only if both caches hold every prompt token. Past
index_topk the decode indexer picks keys from the transferred index keys.

Requirements: 3 XPUs (prefill TP2 on 0-1, decode on 2) and Mooncake built
with XPU/TENT support (docker/xpu.Dockerfile).
"""

import unittest

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_xpu_ci(est_time=600, suite="nightly-kernel-main-test-4-gpu-xpu", nightly=True)

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
_SKIP_REASON = f"DSA prefill CP PD needs 3 XPUs, found {_XPU_DEVICE_COUNT}"

# Random weights, 8 heads, real kv_lora_rank 512 and index_topk 2048.
MODEL = "yujiepan/glm-5.1-tiny-random"
INDEX_TOPK = 2048
# Short, at the top-k boundary, and past it.
PROMPT_LENGTHS = (7, 1000, INDEX_TOPK + 1, 3001)
MAX_NEW_TOKENS = 8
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
PREFILL_ARGS = COMMON_ARGS + [
    "--attn-cp-size",
    "2",
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    # The 3001-token prompt spans 3 chunks, so later chunks attend over a
    # prefix written by earlier CP chunks.
    "--chunked-prefill-size",
    "1024",
]
MAX_LOGPROB_DELTA = 0.01


def _prompt_ids(length: int) -> list[int]:
    return [100 + (i * 7919) % 50000 for i in range(length)]


def _generate(base_url: str, length: int) -> list[tuple[float, int]]:
    response = requests.post(
        base_url + "/generate",
        json={
            "input_ids": _prompt_ids(length),
            "sampling_params": {"temperature": 0, "max_new_tokens": MAX_NEW_TOKENS},
            "return_logprob": True,
        },
        timeout=600,
    )
    response.raise_for_status()
    return [
        (logprob, token_id)
        for logprob, token_id, _ in response.json()["meta_info"][
            "output_token_logprobs"
        ]
    ]


def _single_xpu_reference() -> dict[int, list[tuple[float, int]]]:
    process = popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=COMMON_ARGS + ["--tp-size", "1"],
    )
    try:
        return {
            length: _generate(DEFAULT_URL_FOR_TEST, length) for length in PROMPT_LENGTHS
        }
    finally:
        terminate_and_kill_process_tree(process)


class _DsaInterleavePrefillCpPDXpuMixin:
    model = MODEL
    prefill_tp_size = 2
    decode_tp_size = 1
    decode_base_gpu_id = 2
    use_rdma = False
    extra_prefill_env = {"MC_USE_TENT": "1"}
    extra_decode_env = {"MC_USE_TENT": "1"}
    extra_prefill_args = PREFILL_ARGS
    extra_decode_args = COMMON_ARGS

    @classmethod
    def setUpClass(cls):
        if _XPU_DEVICE_COUNT < 3:
            raise RuntimeError(_SKIP_REASON)
        # The reference server takes the load balancer's port, so run it first.
        cls.reference = _single_xpu_reference()
        super().setUpClass()
        cls.transfer_backend = ["--disaggregation-transfer-backend", "mooncake"]
        cls.rdma_devices = []
        cls.launch_all()

    def test_decode_matches_single_xpu(self):
        for length in PROMPT_LENGTHS:
            with self.subTest(prompt_tokens=length):
                reference = self.reference[length]
                output = _generate(self.lb_url, length)
                self.assertEqual(
                    [token_id for _, token_id in output],
                    [token_id for _, token_id in reference],
                )
                deltas = [
                    abs(ref - got) for (ref, _), (got, _) in zip(reference, output)
                ]
                self.assertLess(max(deltas), MAX_LOGPROB_DELTA, deltas)


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 3 or is_in_ci(), _SKIP_REASON)
class TestDisaggregationDsaInterleavePrefillCpXpu(
    _DsaInterleavePrefillCpPDXpuMixin, PDDisaggregationServerBase
):
    pass


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 3 or is_in_ci(), _SKIP_REASON)
class TestDisaggregationDsaInterleavePrefillCpBreakablePrefillGraphXpu(
    _DsaInterleavePrefillCpPDXpuMixin, PDDisaggregationServerBase
):
    # Buckets cover a 1,024-token chunk and the shorter ones.
    extra_prefill_args = PREFILL_ARGS + [
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-bs-prefill",
        "256",
        "512",
        "1024",
    ]


if __name__ == "__main__":
    unittest.main()
