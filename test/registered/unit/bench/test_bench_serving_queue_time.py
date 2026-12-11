"""Client-side queue time (arrival -> dispatch) for bench_serving --max-concurrency.

The concurrency semaphore is acquired *before* the request function takes its
start_time, so the wait for a permit never reaches TTFT/E2E/ITL or the default
goodput SLOs. These tests pin the additive accounting: queue_time is recorded and
reported, and every pre-existing metric keeps its dispatch-referenced value.

CPU only: a stub HTTP server plus direct calls into calculate_metrics /
calculate_goodput. No GPU, no weights, no sglang server.
"""

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from argparse import Namespace
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.goodput import GOODPUT_SLO_METRICS, calculate_goodput
from sglang.benchmark.serving import (
    RequestFuncOutput,
    benchmark,
    calculate_metrics,
    set_global_args,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

# Fixed stub service time, paid after the request is dispatched.
SERVICE_S = 0.2
NUM_PROMPTS = 4

_QUEUE_METRIC_FIELDS = (
    "mean_queue_time_ms",
    "median_queue_time_ms",
    "p99_queue_time_ms",
    "max_queue_time_ms",
)


class _ServerHandler(BaseHTTPRequestHandler):
    """Records each POST arrival, then sleeps a fixed service time before answering."""

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.arrivals.append((body["messages"][0]["content"], time.monotonic()))
        time.sleep(self.server.service_s)
        message = {"role": "assistant", "content": "hi"}
        choice = {"index": 0, "message": message, "finish_reason": "length"}
        usage = {"completion_tokens": 1, "prompt_tokens": 1}
        payload = json.dumps({"choices": [choice], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _output(ttft=0.5, latency=0.53, queue_time=None, start_time=0.0):
    output = RequestFuncOutput()
    output.success = True
    output.prompt_len = 8
    output.output_len = 1
    output.generated_text = "hi"
    output.ttft = ttft
    output.latency = latency
    output.start_time = start_time
    output.queue_time = queue_time
    return output


class TestQueueTimePlumbing(CustomTestCase):
    """End-to-end through benchmark(): does the permit wait reach the report?"""

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ServerHandler)
        self.server.arrivals = []
        self.server.service_s = SERVICE_S
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.output_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.output_dir.cleanup)

    def _run(self, max_concurrency, goodput=None):
        set_global_args(
            Namespace(
                backend="vllm-chat",
                dataset_name="custom",
                num_prompts=NUM_PROMPTS,
                warmup_requests=0,
                disable_stream=True,
                disable_ignore_eos=True,
                print_requests=False,
                tokenizer="",
                header=None,
                cache_report=False,
                plot_throughput=False,
                goodput=goodput,
                sharegpt_output_len=None,
                random_input_len=None,
                random_output_len=None,
                random_range_ratio=None,
                output_file=os.path.join(self.output_dir.name, "result.jsonl"),
                output_details=False,
            )
        )
        rows = [
            DatasetRow(prompt=f"p{i}", prompt_len=1, output_len=1)
            for i in range(NUM_PROMPTS)
        ]
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        return asyncio.run(
            benchmark(
                backend="vllm-chat",
                api_url=base_url + "/v1/chat/completions",
                base_url=base_url,
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=rows,
                # Open loop: every request is released at once, so any spacing
                # observed at the socket can only come from the client.
                request_rate=float("inf"),
                max_concurrency=max_concurrency,
                disable_tqdm=True,
                lora_names=None,
                lora_request_distribution=None,
                lora_zipf_alpha=None,
                extra_request_body={},
                profile=False,
                warmup_requests=0,
            )
        )

    def test_binding_cap_reports_queue_time_and_leaves_ttft_alone(self):
        result = self._run(max_concurrency=1)

        self.assertEqual(result["completed"], NUM_PROMPTS)
        self.assertEqual(len(self.server.arrivals), NUM_PROMPTS)
        queue_times = sorted(result["queue_times"])
        self.assertEqual(len(queue_times), NUM_PROMPTS)
        # The first request dispatches immediately; the last waits for the three
        # ahead of it (~3 * SERVICE_S).
        self.assertLess(queue_times[0], SERVICE_S / 2)
        self.assertGreater(queue_times[-1], 2 * SERVICE_S)
        self.assertGreater(result["max_queue_time_ms"], 2 * SERVICE_S * 1000)
        self.assertGreater(result["mean_queue_time_ms"], 0.0)
        # TTFT stays at the service time even though the run is 4x longer: the
        # queueing is reported separately, never folded into TTFT/E2E.
        self.assertLess(result["max_queue_time_ms"] / 1000, result["duration"])
        self.assertLess(result["p99_ttft_ms"], 2 * SERVICE_S * 1000)
        self.assertLess(result["p99_e2e_latency_ms"], 2 * SERVICE_S * 1000)
        self.assertGreater(result["duration"], (NUM_PROMPTS - 1) * SERVICE_S)
        for key in _QUEUE_METRIC_FIELDS:
            self.assertIn(key, result)

    def test_uncapped_run_has_negligible_queue_time(self):
        capped = self._run(max_concurrency=1)
        uncapped = self._run(max_concurrency=None)

        self.assertLess(uncapped["max_queue_time_ms"], SERVICE_S * 1000 / 2)
        self.assertGreater(capped["max_queue_time_ms"], 2 * SERVICE_S * 1000)
        # Same service time, same TTFT: the cap moved queue_time, not TTFT.
        self.assertLess(
            abs(capped["median_ttft_ms"] - uncapped["median_ttft_ms"]),
            SERVICE_S * 1000 / 4,
        )
        self.assertGreater(capped["duration"], 2 * uncapped["duration"])

    def test_queue_time_slo_is_opt_in_and_ttft_slo_stays_blind(self):
        result = self._run(
            max_concurrency=1, goodput=[("ttft", 10000.0), ("queue_time", 100.0)]
        )

        self.assertEqual(result["slo_attainment_by_metric"]["ttft"], 1.0)
        self.assertLess(result["slo_attainment_by_metric"]["queue_time"], 1.0)
        self.assertLess(result["slo_attainment"], 1.0)


class TestQueueTimeAccounting(CustomTestCase):
    """Deterministic accounting checks, no server and no sleeps."""

    def test_queue_time_is_an_allowed_slo_key(self):
        self.assertIn("queue_time", GOODPUT_SLO_METRICS)
        for legacy in ("ttft", "tpot", "e2el"):
            self.assertIn(legacy, GOODPUT_SLO_METRICS)

    def test_metrics_are_unchanged_when_queue_time_is_added(self):
        outputs = [_output(start_time=float(i)) for i in range(4)]
        without, _ = calculate_metrics(
            input_requests=None,
            outputs=outputs,
            dur_s=1.0,
            tokenizer=_Tokenizer(),
            backend="vllm-chat",
        )
        for i, output in enumerate(outputs):
            output.queue_time = i * SERVICE_S
        with_queue, _ = calculate_metrics(
            input_requests=None,
            outputs=outputs,
            dur_s=1.0,
            tokenizer=_Tokenizer(),
            backend="vllm-chat",
        )

        def legacy_fields(metrics):
            return {
                k: v
                for k, v in asdict(metrics).items()
                if k not in _QUEUE_METRIC_FIELDS
            }

        self.assertEqual(legacy_fields(without), legacy_fields(with_queue))
        self.assertEqual(without.mean_queue_time_ms, 0.0)
        self.assertAlmostEqual(
            with_queue.mean_queue_time_ms, 1000 * SERVICE_S * 1.5, places=6
        )
        self.assertAlmostEqual(
            with_queue.max_queue_time_ms, 1000 * SERVICE_S * 3, places=6
        )
        self.assertAlmostEqual(
            with_queue.median_queue_time_ms, 1000 * SERVICE_S * 1.5, places=6
        )

    def test_ttft_slo_cannot_see_a_four_second_backlog(self):
        # The CPU mock's overloaded arm: 500 ms service, ~4 s of client queueing,
        # and a TTFT SLO that still reports 100% attainment.
        outputs = [_output(queue_time=4.0)]
        goodput = calculate_goodput(
            outputs=outputs, goodput_slos={"ttft": 600.0}, dur_s=5.39
        )
        self.assertEqual(goodput.slo_attainment, 1.0)
        self.assertEqual(goodput.slo_attainment_by_metric["ttft"], 1.0)

    def test_queue_time_slo_exposes_the_same_backlog(self):
        outputs = [_output(queue_time=4.0)]
        goodput = calculate_goodput(
            outputs=outputs, goodput_slos={"queue_time": 600.0}, dur_s=5.39
        )
        self.assertEqual(goodput.slo_attainment, 0.0)
        self.assertEqual(goodput.slo_attainment_by_metric["queue_time"], 0.0)

    def test_absent_queue_time_keeps_the_legacy_slo_verdict(self):
        # Backends/callers that never record an arrival time must not change the
        # verdict of an existing SLO set, nor fail a queue_time SLO spuriously.
        outputs = [_output(queue_time=None)]
        legacy = calculate_goodput(
            outputs=outputs, goodput_slos={"ttft": 600.0, "e2el": 600.0}, dur_s=1.0
        )
        self.assertEqual(legacy.slo_attainment, 1.0)
        queued = calculate_goodput(
            outputs=outputs, goodput_slos={"queue_time": 600.0}, dur_s=1.0
        )
        self.assertEqual(queued.slo_attainment, 1.0)

    def test_default_output_has_no_queue_time(self):
        self.assertIsNone(RequestFuncOutput().queue_time)


if __name__ == "__main__":
    unittest.main()
