"""Regression tests for server_traffic's benchmark() run, against a stub server."""

import argparse
import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from sglang.benchmark import traffic_requests
from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.server_traffic import benchmark
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import set_global_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

# Gap between the two trace rows; far above the stub server's response time.
TRACE_GAP_MS = 400.0


class _ServerHandler(BaseHTTPRequestHandler):
    """Records the prompt and arrival time of every chat request, and every
    cache flush."""

    def do_POST(self):  # noqa: N802
        arrival = time.monotonic()
        if self.path.startswith("/flush_cache"):
            self.server.flushes.append(self.path)
            self.send_response(200)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.arrivals.append((body["messages"][0]["content"], arrival))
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


class _BenchmarkRunTestCase(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ServerHandler)
        self.server.arrivals = []
        self.server.flushes = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.output_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.output_dir.cleanup)

    def _run(self, rows, backend, use_trace_timestamps=False, **extra_args):
        args = TrafficArgs(
            backend=backend,
            dataset_name="custom",
            num_prompts=len(rows),
            warmup_requests=0,
            disable_stream=True,
            disable_ignore_eos=True,
            output_file=os.path.join(self.output_dir.name, "result.jsonl"),
            **extra_args,
        )
        return self._benchmark(rows, backend, use_trace_timestamps, args)

    def _benchmark(self, rows, backend, use_trace_timestamps, args):
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        return asyncio.run(
            benchmark(
                backend=backend,
                api_url=base_url + "/v1/chat/completions",
                base_url=base_url,
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=rows,
                request_rate=float("inf"),
                max_concurrency=None,
                disable_tqdm=True,
                lora_names=None,
                lora_request_distribution=None,
                lora_zipf_alpha=None,
                extra_request_body={},
                profile=False,
                warmup_requests=0,
                use_trace_timestamps=use_trace_timestamps,
                args=args,
            )
        )


class TestServerTrafficTraceTimestamps(_BenchmarkRunTestCase):
    def test_requests_are_sent_at_their_trace_timestamps(self):
        """With use_trace_timestamps, benchmark() must send each request at its trace
        offset, not all at once at the request rate while reporting a "trace" run."""
        rows = [
            DatasetRow(
                prompt="late", prompt_len=1, output_len=1, timestamp=TRACE_GAP_MS
            ),
            DatasetRow(prompt="early", prompt_len=1, output_len=1, timestamp=0.0),
        ]

        result = self._run(rows, backend="vllm-chat", use_trace_timestamps=True)

        self.assertEqual(result["request_rate"], "trace")
        self.assertEqual(result["completed"], 2)
        (first, first_arrival), (second, second_arrival) = self.server.arrivals
        self.assertEqual([first, second], ["early", "late"])
        self.assertGreaterEqual(
            second_arrival - first_arrival, TRACE_GAP_MS / 1000.0 * 0.75
        )


class TestServerTrafficCiCacheFlush(_BenchmarkRunTestCase):
    def test_ci_flag_is_read_as_the_declared_boolean(self):
        """In CI an sglang backend's cache is flushed before the measured run;
        SGLANG_IS_IN_CI must count for every spelling the declared boolean takes."""
        row = DatasetRow(prompt="p", prompt_len=1, output_len=1)
        for value, flushes in [("yes", 1), ("0", 0)]:
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"SGLANG_IS_IN_CI": value}),
            ):
                self.server.flushes.clear()
                self._run([row], backend="sglang-oai-chat")
                self.assertEqual(len(self.server.flushes), flushes)


class TestServerTrafficSteadyState(_BenchmarkRunTestCase):
    def test_ratio_adds_a_steady_state_report(self):
        rows = [
            DatasetRow(prompt=f"p{i}", prompt_len=1, output_len=1) for i in range(4)
        ]

        result = self._run(rows, backend="vllm-chat")
        self.assertNotIn("steady_state", result)

        result = self._run(
            rows, backend="vllm-chat", steady_state_concurrency_ratio=0.5
        )
        steady_state = result["steady_state"]
        self.assertEqual(steady_state["concurrency_ratio"], 0.5)
        self.assertIsNotNone(steady_state["total_input"])
        with open(os.path.join(self.output_dir.name, "result.jsonl")) as f:
            records = [json.loads(line) for line in f]
        self.assertEqual(records[-1]["steady_state"], steady_state)


class TestServerTrafficOutputDetails(_BenchmarkRunTestCase):
    def test_e2e_latencies_keep_failed_request_slots(self):
        """A response can fail validation after the client has timed it."""
        replies = {
            "a": traffic_requests.RequestFuncOutput(
                success=True, latency=0.12, ttft=0.05, output_len=1
            ),
            "b": traffic_requests.RequestFuncOutput(
                success=False, latency=0.08, error="invalid response"
            ),
            "c": traffic_requests.RequestFuncOutput(
                success=True, latency=0.32, ttft=0.05, output_len=1
            ),
        }
        rows = [DatasetRow(prompt=p, prompt_len=1, output_len=1) for p in replies]

        async def reply(request_func_input, pbar):
            return replies[request_func_input.prompt]

        with patch.dict(traffic_requests.ASYNC_REQUEST_FUNCS, {"vllm-chat": reply}):
            result = self._run(rows, backend="vllm-chat", output_details=True)
            self._run(rows, backend="vllm-chat", output_details=False)

        with open(os.path.join(self.output_dir.name, "result.jsonl")) as f:
            details, summary = map(json.loads, f)

        self.assertEqual(details["completed"], 2)
        self.assertAlmostEqual(details["mean_e2e_latency_ms"], 220.0)
        self.assertEqual(details["errors"], ["", "invalid response", ""])
        self.assertEqual(details["e2e_latencies"], [0.12, None, 0.32])
        self.assertEqual(result["e2e_latencies"], details["e2e_latencies"])
        self.assertNotIn("e2e_latencies", summary)


class TestTrafficArgs(CustomTestCase):
    def test_defaults_are_the_cli_defaults(self):
        parser = argparse.ArgumentParser()
        TrafficArgs.add_cli_args(parser)
        parsed = TrafficArgs.from_cli_args(parser.parse_args([]))
        # The CLI default is a list, the dataclass's a tuple.
        parsed.profile_activities = tuple(parsed.profile_activities)
        self.assertEqual(parsed, TrafficArgs())


class TestServerTrafficDeprecatedGlobalArgs(_BenchmarkRunTestCase):
    def test_benchmark_without_args_uses_set_global_args(self):
        output_file = os.path.join(self.output_dir.name, "legacy.jsonl")
        legacy = argparse.Namespace(
            dataset_name="custom", disable_stream=True, output_file=output_file
        )
        row = DatasetRow(prompt="p", prompt_len=1, output_len=1)
        with patch.object(traffic_requests, "_global_args", None):
            with self.assertWarns(FutureWarning):
                set_global_args(legacy)
            result = self._benchmark([row], "vllm-chat", False, args=None)
        self.assertEqual(result["completed"], 1)
        self.assertTrue(os.path.exists(output_file))


if __name__ == "__main__":
    unittest.main()
