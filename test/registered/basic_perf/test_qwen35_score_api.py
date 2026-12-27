"""Nightly sequential HTTP scoring measurements for both Qwen3.5 model sizes.

Report latency and throughput without regression bounds until the workload is
qualified on the Nightly runner.
"""

import asyncio
import math
import unittest

import requests
from transformers import AutoTokenizer

from sglang.srt.utils import find_local_repo_dir
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.perf_bench_kit import check_perf, reported
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    _run_api_benchmark_requests,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=600, stage="nightly", runner_config="1-gpu-large")

MODELS = (
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
)
ANCHOR = "<|object_ref_start|>"
NUM_REQUESTS = 100


def _payloads(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    labels = [encode(label) for label in (" yes", " no")]
    if any(len(label) != 1 for label in labels):
        raise ValueError("Each scoring label must encode to one token")
    (anchor_id,) = encode(ANCHOR)
    query = encode("Judge whether the following passages describe an animal. " * 16)
    items = [
        encode(f"Passage {i}: " + sentence * 20)
        for i, sentence in enumerate(
            ("A cat sleeps on a warm chair. ", "A table stands beside the window. ") * 5
        )
    ]
    pointwise = dict(
        query=query,
        items=items,
        label_token_ids=[label[0] for label in labels],
        apply_softmax=True,
    )
    setwise = dict(
        pointwise,
        items=[
            [token for item in items[start : start + 5] for token in (*item, anchor_id)]
            for start in (0, 5)
        ],
        score_extraction_token=ANCHOR,
    )
    return (("pointwise", pointwise), ("setwise", setwise))


def _valid_scores(body, *, setwise):
    if not isinstance(body, dict):
        return False
    scores = body.get("scores")
    if not isinstance(scores, list) or len(scores) != (2 if setwise else 10):
        return False
    if setwise:
        if any(not isinstance(group, list) or len(group) != 5 for group in scores):
            return False
        scores = [row for group in scores for row in group]
    return all(
        isinstance(row, list)
        and len(row) == 2
        and all(
            type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
            for value in row
        )
        and math.isclose(sum(row), 1.0, abs_tol=1e-4)
        for row in scores
    )


def _load_tokenizer(model_id, revision):
    local_dir = find_local_repo_dir(model_id, revision=revision)
    if local_dir:
        return AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


class TestQwen35ScorePerformance(CustomTestCase):
    def test_score_latency_and_throughput(self):
        for model_id, revision in MODELS:
            payloads = _payloads(_load_tokenizer(model_id, revision))
            for enable_mis in (False, True):
                with self.subTest(model=model_id, enable_mis=enable_mis):
                    self._measure(model_id, revision, payloads, enable_mis)

    def _measure(self, model_id, revision, payloads, enable_mis):
        args = [
            "--revision",
            revision,
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "flashinfer",
            "--linear-attn-prefill-backend",
            "triton",
            "--disable-radix-cache",
            "--chunked-prefill-size",
            "-1",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
        ]
        if enable_mis:
            args.append("--enable-mis")
        process = popen_launch_server(
            model_id,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )
        try:
            for mode, payload in payloads:
                with self.subTest(mode=mode):
                    setwise = mode == "setwise"

                    def validate(body):
                        return _valid_scores(body, setwise=setwise)

                    response = requests.post(
                        f"{DEFAULT_URL_FOR_TEST}/v1/score", json=payload, timeout=30
                    )
                    response.raise_for_status()
                    self.assertTrue(validate(response.json()), "Invalid warmup scores")
                    result = asyncio.run(
                        _run_api_benchmark_requests(
                            base_url=DEFAULT_URL_FOR_TEST,
                            endpoint="/v1/score",
                            test_requests=[payload] * NUM_REQUESTS,
                            num_requests=NUM_REQUESTS,
                            response_validator=validate,
                        )
                    )
                    self.assertEqual(result["successful_requests"], NUM_REQUESTS)
                    check_perf(
                        self,
                        reported("avg_latency_ms", result["avg_latency_ms"], unit="ms"),
                        reported("p95_latency_ms", result["p95_latency_ms"], unit="ms"),
                        reported("throughput", result["throughput"], unit="req/s"),
                        suffix=f"_{model_id.rsplit('/', 1)[-1]}_{mode}_mis{int(enable_mis)}",
                    )
        finally:
            terminate_and_kill_process_tree(process)


if __name__ == "__main__":
    unittest.main()
