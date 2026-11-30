"""Regression tests for bench_serving's benchmark() run, against a stub server."""

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.serving import benchmark, set_global_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=18, suite="base-a-test-cpu")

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
        prompt = body["messages"][0]["content"]
        self.server.arrivals.append((prompt, arrival))
        self.server.completion_limits[prompt] = body.get("max_completion_tokens")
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
        self.server.completion_limits = {}
        self.server.flushes = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.output_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.output_dir.cleanup)

    def _run(self, rows, backend, use_trace_timestamps=False):
        set_global_args(
            Namespace(
                backend=backend,
                dataset_name="custom",
                num_prompts=len(rows),
                warmup_requests=0,
                disable_stream=True,
                disable_ignore_eos=True,
                print_requests=False,
                tokenizer="",
                header=None,
                cache_report=False,
                plot_throughput=False,
                goodput=None,
                sharegpt_output_len=None,
                random_input_len=None,
                random_output_len=None,
                random_range_ratio=None,
                output_file=os.path.join(self.output_dir.name, "result.jsonl"),
                output_details=False,
            )
        )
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
            )
        )


class TestBenchServingTraceTimestamps(_BenchmarkRunTestCase):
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


class TestBenchServingOpenAIBudget(_BenchmarkRunTestCase):
    def test_replay_keeps_completion_limits_from_jsonl(self):
        from sglang.benchmark.datasets.openai_dataset import sample_openai_requests

        trace_path = os.path.join(self.output_dir.name, "requests.jsonl")
        fixtures = [
            ("modern", {"max_completion_tokens": 7}),
            ("legacy", {"max_tokens": 9}),
            ("both", {"max_completion_tokens": 11, "max_tokens": 13}),
            ("null", {"max_completion_tokens": None, "max_tokens": 15}),
            ("default", {}),
        ]
        with open(trace_path, "w", encoding="utf-8") as trace:
            for prompt, options in fixtures:
                record = {"messages": [{"role": "user", "content": prompt}], **options}
                trace.write(json.dumps(record) + "\n")

        class ChatTokenizer(_Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return self.encode(messages[0]["content"])

        rows = sample_openai_requests(trace_path, len(fixtures), ChatTokenizer())
        result = self._run(rows, backend="vllm-chat")

        self.assertEqual(result["completed"], len(fixtures))
        self.assertEqual(
            self.server.completion_limits,
            {"modern": 7, "legacy": 9, "both": 11, "null": 15, "default": 256},
        )
        overridden = sample_openai_requests(
            trace_path, len(fixtures), ChatTokenizer(), fixed_output_len=19
        )
        self.assertEqual([row.output_len for row in overridden], [19] * len(fixtures))


class TestBenchServingCiCacheFlush(_BenchmarkRunTestCase):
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


if __name__ == "__main__":
    unittest.main()
