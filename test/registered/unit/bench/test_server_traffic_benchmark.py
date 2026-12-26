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
from sglang.benchmark.traffic_requests import server_accept_length, set_global_args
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
        prompt = body["prompt"] if "prompt" in body else body["messages"][0]["content"]
        self.server.arrivals.append((prompt, arrival))
        message = {"role": "assistant", "content": "hi"}
        choice = {"index": 0, "message": message, "finish_reason": "length"}
        usage = {"completion_tokens": 1, "prompt_tokens": 1}
        reply = self.server.replies.get(prompt, {"choices": [choice], "usage": usage})
        if body.get("stream"):
            content_type = "text/event-stream"
            payload = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in reply)
            payload += b"data: [DONE]\n\n"
        else:
            content_type = "application/json"
            payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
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
        self.server.replies = {}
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
            use_trace_timestamps=use_trace_timestamps,
            warmup_requests=0,
            disable_tqdm=True,
            disable_stream=True,
            disable_ignore_eos=True,
            output_file=os.path.join(self.output_dir.name, "result.jsonl"),
            **extra_args,
        )
        return self._benchmark(rows, args)

    def _benchmark(self, rows, args):
        backend = args.backend if args else "vllm-chat"
        extra_body = args.extra_request_body if args else None
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        return asyncio.run(
            benchmark(
                api_url=base_url + traffic_requests.BACKEND_API_PATHS[backend],
                base_url=base_url,
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=rows,
                extra_request_body=json.loads(extra_body) if extra_body else {},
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


class TestServerTrafficSpecTokens(_BenchmarkRunTestCase):
    def test_spec_details_follow_requests(self):
        single = {"spec_verify_ct": 3, "spec_correct_drafts_histogram": [1, 2]}
        multiple = [single, {"spec_verify_ct": 0}]
        extension = {
            "spec_tokens_details": single,
            "cached_tokens_details": {"device": 1},
        }
        trailer = {"choices": [], "sglext": extension}
        rows = [
            DatasetRow("stream", 1, 1, extra_request_body={"stream": True}),
            DatasetRow("missing", 1, 1),
            DatasetRow("failed", 1, 1, extra_request_body={"stream": True}),
            DatasetRow(
                "off", 1, 1, extra_request_body={"return_spec_tokens_details": False}
            ),
            DatasetRow("multi", 1, 1, extra_request_body={"n": 2}),
        ]
        for backend in ("sglang-oai", "sglang-oai-chat"):
            with self.subTest(backend=backend):
                chat = backend == "sglang-oai-chat"
                chunk = {"delta": {"content": "hi"}} if chat else {"text": "hi"}
                choice = {"message": {"content": "hi"}} if chat else {"text": "hi"}
                first = {"choices": [chunk]}
                self.server.replies = {
                    "stream": [
                        first,
                        trailer,
                        {"choices": [], "usage": {"completion_tokens": 1}},
                    ],
                    "missing": {"choices": [choice]},
                    "failed": [first, trailer, {"error": {"message": "failed"}}],
                    "off": {"choices": [choice], "sglext": extension},
                    "multi": {
                        "choices": [dict(choice, index=i) for i in range(2)],
                        "sglext": {"spec_tokens_details": multiple},
                    },
                }
                result = self._run(
                    rows,
                    backend,
                    output_details=True,
                    cache_report=chat,
                    extra_request_body='{"return_spec_tokens_details":true}',
                )
                self.assertEqual(result["completed"], 4, result["errors"])
                self.assertIn("failed", result["errors"][2])
                with open(os.path.join(self.output_dir.name, "result.jsonl")) as f:
                    saved = json.loads(f.readlines()[-1])
                self.assertEqual(
                    saved["spec_tokens_details"], [single, None, None, None, multiple]
                )
                if chat:
                    self.assertEqual(saved["cached_tokens"][0], 1)
                else:
                    self.assertNotIn("cached_tokens", saved)

    def test_spec_details_are_opt_in(self):
        row = DatasetRow("p", 1, 1)
        result = self._run([row], "sglang-oai-chat", output_details=True)
        self.assertNotIn("spec_tokens_details", result)

        row.extra_request_body["return_spec_tokens_details"] = True
        result = self._run([row], "sglang-oai-chat")
        self.assertEqual(result["spec_tokens_details"], [None])
        with open(os.path.join(self.output_dir.name, "result.jsonl")) as f:
            for line in f:
                self.assertNotIn("spec_tokens_details", json.loads(line))


class TestServerAcceptLength(CustomTestCase):
    def test_mean_over_reporting_ranks_and_over_decode_workers(self):
        def worker(*lengths):
            states = [{"avg_spec_accept_length": length} for length in lengths]
            return {"internal_states": states + [{}]}

        self.assertEqual(server_accept_length(worker(2.0, 3.0)), 2.5)
        router = {"prefill": [worker(9.0)], "decode": [worker(2.0), worker(4.0)]}
        self.assertEqual(server_accept_length(router), 3.0)
        self.assertIsNone(server_accept_length(worker()))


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
            backend="vllm-chat",
            dataset_name="custom",
            warmup_requests=0,
            disable_tqdm=True,
            disable_stream=True,
            output_file=output_file,
        )
        row = DatasetRow(prompt="p", prompt_len=1, output_len=1)
        with patch.object(traffic_requests, "_global_args", None):
            with self.assertWarns(FutureWarning):
                set_global_args(legacy)
            result = self._benchmark([row], args=None)
        self.assertEqual(result["completed"], 1)
        self.assertTrue(os.path.exists(output_file))


if __name__ == "__main__":
    unittest.main()
