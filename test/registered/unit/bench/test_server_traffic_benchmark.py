"""Regression tests for server_traffic's benchmark() run, against a stub server."""

import argparse
import asyncio
import itertools
import json
import os
import random
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sglang.benchmark import traffic_requests
from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.datasets.generated_shared_prefix import (
    sample_generated_shared_prefix_requests,
)
from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset
from sglang.benchmark.options import LoraArgs
from sglang.benchmark.server_traffic import benchmark, get_request
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    async_request_openai_chat_completions,
    async_request_openai_completions,
    async_request_trt_llm,
    server_accept_length,
    set_global_args,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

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
        self.server.models.append(body["model"])
        if body.get("stream"):
            framed = self.headers.get("x-sglext-ids-framed") == "1"
            sglext_prefix = "event: sglext_ids\n" if framed else ""
            stream_body = (
                'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"sglext":{"cached_tokens_details":'
                '{"device":2,"host":1,"storage":0}}}\n\n'
                + sglext_prefix
                + 'data: {"choices":[],"sglext":{"output_ids":[[7]]}}\n\n'
                'data: {"choices":[],"usage":'
                '{"prompt_tokens":4,"completion_tokens":1}}\n\n'
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(stream_body)
            return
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

    def get_vocab(self):
        return {f"v{i}": i for i in range(64)}

    def decode(self, ids):
        return " ".join(f"v{i}" for i in ids)


class _BenchmarkRunTestCase(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ServerHandler)
        self.server.arrivals = []
        self.server.models = []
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
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        return asyncio.run(
            benchmark(
                api_url=base_url + "/v1/chat/completions",
                base_url=base_url,
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=rows,
                extra_request_body={},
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


class TestServerTrafficLoraSampling(_BenchmarkRunTestCase):
    def test_dataset_cache_does_not_change_adapter_assignments(self):
        """Cold and warm dataset caches must send the same prompts to each adapter."""
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        cache = Path(self.output_dir.name) / "dataset.pkl"
        cache.unlink(missing_ok=True)
        runs = []
        for _ in range(2):
            random.seed(42)
            np.random.seed(42)
            with patch(
                "sglang.benchmark.datasets.generated_shared_prefix.get_gen_prefix_cache_path",
                return_value=cache,
            ):
                rows = sample_generated_shared_prefix_requests(
                    num_groups=2,
                    prompts_per_group=16,
                    system_prompt_len=16,
                    question_len=8,
                    output_len=8,
                    range_ratio=1.0,
                    tokenizer=_Tokenizer(),
                    seed=42,
                )
            self.server.arrivals.clear()
            self.server.models.clear()
            result = self._run(
                rows,
                backend="vllm-chat",
                lora_name=["adapter-a", "adapter-b", "adapter-c"],
                seed=42,
                max_concurrency=1,
            )
            self.assertEqual(result["completed"], len(rows))
            runs.append((list(self.server.arrivals), list(self.server.models)))
        self.assertEqual(
            [prompt for prompt, _ in runs[0][0]],
            [prompt for prompt, _ in runs[1][0]],
        )
        self.assertEqual(runs[0][1], runs[1][1])


class TestLoraSampling(CustomTestCase):
    def test_uniform_adapter_choice_does_not_replay_dataset_sampling(self):
        """Uniform adapters must not replay the groups selected by SPEED-Bench."""
        self.addCleanup(random.setstate, random.getstate())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speed-bench.jsonl"
            with path.open("w") as f:
                for group in range(3):
                    for row in range(256):
                        f.write(json.dumps({"turns": [f"{group} {row}"]}) + "\n")

            random.seed(42)
            rows = SpeedBenchDataset(
                dataset_path=str(path),
                category=None,
                output_len=8,
                num_requests=16,
            ).load(_Tokenizer())

        names = [f"adapter-{i}" for i in range(3)]
        args = LoraArgs(lora_name=names, lora_request_distribution="uniform")
        adapters = list(itertools.islice(args.sample_lora_names(seed=42), len(rows)))
        groups = [int(row.prompt.split()[0]) for row in rows]
        adapter_indices = [names.index(adapter) for adapter in adapters]
        self.assertEqual(len(rows), 16)
        self.assertNotEqual(adapter_indices, groups)

    def test_skewed_adapter_choice_is_not_correlated_with_request_gaps(self):
        """Adapter rank must not determine the following Poisson request gap."""
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(42)
        names = [f"adapter-{i}" for i in range(4)]
        args = LoraArgs(lora_name=names, lora_request_distribution="skewed")
        samples = args.sample_lora_names(seed=42)
        rows = [DatasetRow(prompt="p", prompt_len=1, output_len=1)] * 4000
        adapter_indices = []
        gaps = []

        async def record_gap(delay):
            gaps.append(delay)

        async def collect():
            async for _ in get_request(rows, request_rate=10):
                adapter_indices.append(names.index(next(samples)))

        with patch("sglang.benchmark.server_traffic.asyncio.sleep", new=record_gap):
            asyncio.run(collect())

        self.assertEqual(len(adapter_indices), len(rows))
        self.assertEqual(len(gaps), len(rows))
        correlation = np.corrcoef(adapter_indices, gaps)[0, 1]
        # Identical seeded streams produce about 0.90 for this fixed workload.
        self.assertLess(abs(correlation), 0.1)

    def test_sampling_is_independent_of_global_rng_draws(self):
        """Adapter draws must neither consume nor depend on request-timing RNG state."""
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        for distribution in ("uniform", "skewed", "distinct"):
            with self.subTest(distribution=distribution):
                args = LoraArgs(
                    lora_name=["adapter-a", "adapter-b", "adapter-c"],
                    lora_request_distribution=distribution,
                )
                reference = list(itertools.islice(args.sample_lora_names(seed=42), 32))
                samples = args.sample_lora_names(seed=42)
                actual = []
                for _ in reference:
                    random.random()
                    np.random.random()
                    python_state = random.getstate()
                    numpy_state = np.random.get_state()
                    actual.append(next(samples))
                    self.assertEqual(random.getstate(), python_state)
                    np.testing.assert_equal(np.random.get_state(), numpy_state)
                self.assertEqual(actual, reference)
                other_seed = list(itertools.islice(args.sample_lora_names(seed=43), 32))
                if distribution == "distinct":
                    self.assertEqual(actual[:6], args.lora_name * 2)
                    self.assertEqual(actual, other_seed)
                else:
                    self.assertNotEqual(actual, other_seed)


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


class TestServerTrafficSseFraming(_BenchmarkRunTestCase):
    def test_framed_sglext_ids_stream_passes_warmup_and_cache_report(self):
        """Named sglext_ids SSE events must not break streaming warmup or overwrite
        earlier sglext cache details."""
        args = TrafficArgs(
            backend="sglang-oai-chat",
            dataset_name="custom",
            num_prompts=1,
            warmup_requests=1,
            cache_report=True,
            header=["x-sglext-ids-framed=1"],
            disable_tqdm=True,
            disable_stream=False,
            disable_ignore_eos=True,
            output_file=os.path.join(self.output_dir.name, "framed.jsonl"),
        )
        row = DatasetRow(prompt="hello", prompt_len=2, output_len=8)
        result = asyncio.run(
            benchmark(
                api_url=f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions",
                base_url=f"http://127.0.0.1:{self.server.server_port}",
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=[row],
                extra_request_body={
                    "return_output_ids_in_sglext": True,
                    "stream_options": {"include_usage": True},
                },
                args=args,
            )
        )
        self.assertEqual(len(self.server.arrivals), 2)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["generated_texts"], ["hi"])
        self.assertEqual(result["input_lens"], [4])
        self.assertEqual(result["output_lens"], [1])
        self.assertEqual(result["cached_tokens"], [3])

    def test_sse_metadata_comments_and_non_sse_fallbacks(self):
        """SSE comment, event, id, retry, and empty data lines are skipped while
        raw JSON responses and non-SSE error text remain intact."""
        raw_response = {"content_type": "text/event-stream", "body": b""}

        class _RawHandler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", raw_response["content_type"])
                self.end_headers()
                self.wfile.write(raw_response["body"])

            def log_message(self, fmt, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RawHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        def make_req(path, *, disable_stream=False):
            return RequestFuncInput(
                prompt="hello",
                api_url=base + path,
                prompt_len=1,
                output_len=8,
                model="dummy-model",
                lora_name="",
                image_data=None,
                extra_request_body={},
                args=TrafficArgs(
                    disable_stream=disable_stream, disable_ignore_eos=True
                ),
            )

        raw_response["body"] = (
            b": keep-alive\n:\n"
            b"id: 1\nid\n"
            b"retry: 1000\nretry\n"
            b"data:\ndata: \ndata\n"
            b"event:sglext_ids\nevent\n"
            b'data:{"choices":[{"index":0,"delta":{"content":"hi "}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"content":"there"}}]}\n\n'
            b"event: sglext_ids\r\n"
            b'data: {"choices":[],"sglext":{"output_ids":[[7]]}}\r\n\r\n'
            b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        chat_out = asyncio.run(
            async_request_openai_chat_completions(make_req("/v1/chat/completions"))
        )
        self.assertTrue(chat_out.success, chat_out.error)
        self.assertEqual(chat_out.generated_text, "hi there")
        self.assertEqual(chat_out.output_len, 2)
        self.assertGreater(chat_out.ttft, 0.0)
        self.assertEqual(len(chat_out.itl), 1)

        raw_response["content_type"] = "application/json"
        raw_response["body"] = (
            b'{"choices":[{"index":0,"text":"ok"}],"usage":{"completion_tokens":1}}'
        )
        comp_out = asyncio.run(
            async_request_openai_completions(
                make_req("/v1/completions", disable_stream=True)
            )
        )
        self.assertTrue(comp_out.success, comp_out.error)
        self.assertEqual(comp_out.generated_text, "ok")
        self.assertEqual(comp_out.output_len, 1)

        raw_response["content_type"] = "text/plain"
        raw_response["body"] = b"Error: upstream unavailable\n"
        for fn, path in (
            (async_request_openai_chat_completions, "/v1/chat/completions"),
            (async_request_trt_llm, "/v2/models/ensemble/generate_stream"),
        ):
            err_out = asyncio.run(fn(make_req(path)))
            self.assertFalse(err_out.success)


if __name__ == "__main__":
    unittest.main()
