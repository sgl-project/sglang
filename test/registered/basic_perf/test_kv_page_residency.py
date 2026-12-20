"""Compare runs on one H100. Apply this harness to both checkouts.

Set KV_PAGE_BASELINE=1 on the baseline. KV_PAGE_WORKLOAD selects shared
(nightly), cold, long or hicache. Keep the raw JSON lines for paired analysis.
"""

import json
import os
import unittest
from collections import Counter
from contextlib import contextmanager

import requests
import torch
from prometheus_client.parser import text_string_to_metric_families
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.perf_bench_kit import check_perf, reported
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    CustomTestCase,
    run_bench_server_traffic,
)

# Provisional pending an H100 timing run.
register_cuda_ci(est_time=900, stage="nightly", runner_config="1-gpu-large")

# Groups, prompts per group, shared tokens, private tokens, cache capacity.
WORKLOADS = {
    "shared": (8, 24, 1024, 256, 16384),
    "cold": (192, 1, 128, 512, 16384),
    "long": (6, 32, 4096, 512, 32768),
    "hicache": (16, 16, 2048, 256, 16384),
}
LIFETIME = "sglang:kv_cache_page_lifetime_seconds_count"
IDLE = "sglang:kv_cache_page_idle_before_evict_seconds_count"
GAP = "sglang:kv_cache_page_reuse_gap_seconds_count"
EVICTED = "sglang:evicted_tokens_total"
RESTORED = "sglang:load_back_tokens_total"
FIELDS = (
    "request_throughput",
    "output_throughput",
    "median_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "median_itl_ms",
    "p99_itl_ms",
)


def snapshot(url):
    totals = Counter()
    response = requests.get(url + "/metrics", timeout=30)
    response.raise_for_status()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in (LIFETIME, IDLE, GAP, EVICTED, RESTORED):
                totals[sample.name] += sample.value
    return totals


class TestKVPageResidency(CustomTestCase):
    def test_serving(self):
        workload = os.getenv("KV_PAGE_WORKLOAD", "shared")
        groups, prompts, shared, private, capacity = WORKLOADS[workload]
        modes = {"off": None, "standard": 0}
        if os.getenv("KV_PAGE_BASELINE") != "1":
            modes.update(sampled=0.01, full=1)
        print(os.getenv("GITHUB_SHA"), torch.__version__, torch.cuda.get_device_name())
        for repeat in range(2):
            for mode in reversed(modes) if repeat else modes:
                rate = modes[mode]
                args = [
                    "--max-total-tokens",
                    str(capacity),
                    "--max-running-requests",
                    "4",
                    "--page-size",
                    "1",
                    "--random-seed",
                    "42",
                ]
                if workload == "hicache":
                    args.extend(["--enable-hierarchical-cache", "--hicache-ratio", "4"])
                if rate is not None:
                    args.append("--enable-metrics")
                if rate:
                    args.extend(
                        [
                            "--enable-kv-cache-page-metrics",
                            "--kv-cache-page-metrics-sample-rate",
                            str(rate),
                        ]
                    )
                counts = Counter()

                @contextmanager
                def measure(url):
                    before = snapshot(url)
                    yield
                    counts.update(snapshot(url))
                    counts.subtract(before)

                def configure(traffic):
                    traffic.gsp_num_groups = groups
                    traffic.gsp_prompts_per_group = prompts
                    traffic.gsp_system_prompt_len = shared
                    traffic.gsp_question_len = private
                    traffic.gsp_output_len = 32
                    traffic.max_concurrency = 4
                    traffic.warmup_requests = 0
                    traffic.flush_cache = True

                result = run_bench_server_traffic(
                    model=DEFAULT_MODEL_NAME_FOR_TEST,
                    num_prompts=groups * prompts,
                    request_rate=float("inf"),
                    other_server_args=args,
                    dataset_name="generated-shared-prefix",
                    configure_traffic=configure,
                    need_warmup=True,
                    seed=42,
                    measurement_context=measure if rate is not None else None,
                )
                label = f"_{workload}_{mode}_{repeat}"
                values = {key: result[key] for key in FIELDS}
                print(json.dumps([label, args, values, counts]))
                if rate is not None:
                    self.assertGreater(counts[EVICTED], 0)
                    if workload == "hicache":
                        self.assertGreater(counts[RESTORED], 0)
                    values["evicted_tokens_per_second"] = (
                        counts[EVICTED] / result["duration"]
                    )
                if rate:
                    self.assertGreater(counts[LIFETIME], 0)
                    self.assertEqual(counts[IDLE], counts[LIFETIME])
                    if workload != "cold":
                        self.assertGreater(counts[GAP], 0)
                else:
                    self.assertNotIn(LIFETIME, counts)
                check_perf(
                    self,
                    *(reported(key, value) for key, value in values.items()),
                    suffix=label,
                )


if __name__ == "__main__":
    unittest.main()
