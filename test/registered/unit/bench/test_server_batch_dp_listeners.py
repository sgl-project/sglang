"""Unit tests for server_batch against fake servers: spreading a /generate over
per-DP-rank listeners, and connecting with --base-url alone."""

import argparse
import io
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import requests

from sglang.benchmark import server_batch
from sglang.benchmark.endpoint import BenchEndpoint
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=14, suite="base-a-test-cpu")

BATCH_SIZE = 5
INPUT_LEN = 4


class _Counters:
    """The node's /metrics counters, which every listener adds to."""

    def __init__(self):
        self.lock = threading.Lock()
        self.prompt_tokens = 0  # a fresh server, its startup warmup skipped
        self.cached_tokens = 0

    def add(self, prompt_tokens, cached_tokens):
        with self.lock:
            self.prompt_tokens += prompt_tokens
            self.cached_tokens += cached_tokens

    def text(self):
        with self.lock:
            return (
                f'sglang:prompt_tokens_total{{model_name="m"}} {self.prompt_tokens}\n'
                f'sglang:cached_tokens_total{{model_name="m"}} {self.cached_tokens}\n'
            )


class _FakeListener:
    """One HTTP listener. A streamed /generate gives prompt j as many output
    tokens as its first token id, so every chunk names its prompt, and hits
    the cache for half of its prompt. A finished /generate reaches the shared
    counters after `metrics_delay`; only `serves_metrics` serves /metrics.
    A streamed /generate is not answered until every party of `stream_barrier`
    has sent its request."""

    def __init__(
        self,
        counters,
        *,
        first_chunk_delay=0.0,
        chunk_delay=0.0,
        keepalives=0,
        status=200,
        metrics_delay=0.0,
        serves_metrics=False,
        stream_barrier=None,
    ):
        self.first_chunk_delay = first_chunk_delay
        self.chunk_delay = chunk_delay
        self.status = status
        self.server_info = {}
        self.requests = []
        self.completed_streams = 0
        listener = self

        def count(body):
            prompt = sum(len(ids) for ids in body["input_ids"])
            cached = sum(len(ids) // 2 for ids in body["input_ids"]) * body["stream"]
            threading.Timer(metrics_delay, counters.add, (prompt, cached)).start()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                listener.requests.append(("GET", self.path, None))
                if self.path == "/server_info":
                    self._reply(200, listener.server_info)
                elif self.path == "/metrics" and serves_metrics:
                    data = counters.text().encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._reply(404, {})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"null")
                listener.requests.append(("POST", self.path, body))
                if self.path != "/generate":
                    return self._reply(200, {})
                if listener.status != 200:
                    return self._reply(listener.status, {"error": "failed"})
                if not body["stream"]:
                    count(body)
                    return self._reply(200, [{"text": ""}] * len(body["input_ids"]))
                if stream_barrier is not None:
                    stream_barrier.wait(timeout=10)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(listener.first_chunk_delay)
                lengths = [ids[0] for ids in body["input_ids"]]
                try:
                    for step in range(1, max(lengths) + 1):
                        for index, n in enumerate(lengths):
                            if step > n:
                                continue
                            finish = {"type": "length"} if step == n else None
                            chunk = {
                                "index": index,
                                "meta_info": {
                                    "completion_tokens": step,
                                    "finish_reason": finish,
                                },
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                        time.sleep(listener.chunk_delay)
                    # SSE comments, one client read block each, before the end.
                    for _ in range(keepalives):
                        self.wfile.write(b": " + b"x" * 508 + b"\n\n")
                        self.wfile.flush()
                        time.sleep(listener.chunk_delay)
                    self.wfile.write(b"data: [DONE]\n\n")
                    listener.completed_streams += 1
                    count(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def generate_bodies(self, *, stream):
        return [
            body
            for method, path, body in self.requests
            if path == "/generate" and body["stream"] == stream
        ]


class _IndexRecorder(server_batch.BatchStreamRecorder):
    """Also keeps each batch index's last completion token count."""

    def __init__(self, batch_size):
        super().__init__(batch_size)
        self.tokens_by_index = [0] * batch_size

    def record_chunk(self, *, index, completion_tokens, finish_type, now):
        super().record_chunk(
            index=index,
            completion_tokens=completion_tokens,
            finish_type=finish_type,
            now=now,
        )
        self.tokens_by_index[index] = completion_tokens


def _server_info(dp_listeners, max_running_requests=64):
    # No DP sizes in the internal state, as a server with per-rank listeners
    # may report it.
    info = {
        "tokenizer_path": "fake-tokenizer",
        "internal_states": [
            {
                "effective_max_running_requests_per_dp": max_running_requests,
                "memory_usage": {"token_capacity": 1_000_000},
                "last_gen_throughput": 1.0,
            }
        ],
    }
    if dp_listeners:
        info["dp_listeners"] = dp_listeners
    return info


class TestDpListenerSplit(CustomTestCase):
    def setUp(self):
        self.counters = _Counters()
        self.listeners = []
        self.recorders = []

    def tearDown(self):
        for listener in self.listeners:
            listener.close()

    def _listener(self, **kwargs):
        listener = _FakeListener(self.counters, **kwargs)
        self.listeners.append(listener)
        return listener

    def _make_recorder(self, batch_size):
        recorder = _IndexRecorder(batch_size)
        self.recorders.append(recorder)
        return recorder

    def _run(self, base, **bench_kwargs):
        """run_benchmark_internal against `base`; prompt g's tokens are g + 1."""
        # A retried test method runs again without setUp.
        self.recorders = []
        prompts = [
            SimpleNamespace(prompt=[g + 1] * INPUT_LEN) for g in range(BATCH_SIZE)
        ]
        bench_args = server_batch.ServerBatchArgs(
            base_url=base.url,
            batch_size=(BATCH_SIZE,),
            input_len=(INPUT_LEN,),
            output_len=(BATCH_SIZE,),
            skip_warmup=True,
            result_filename="",
            **bench_kwargs,
        )
        with (
            patch.object(
                server_batch,
                "acquire_endpoint",
                lambda *args: BenchEndpoint(base_url=base.url),
            ),
            patch.object(server_batch, "get_tokenizer", lambda path: SimpleNamespace()),
            patch.object(server_batch, "_load_dataset_rows", lambda *a, **k: prompts),
            patch.object(server_batch, "BatchStreamRecorder", self._make_recorder),
        ):
            results, _ = server_batch.run_benchmark_internal(
                SimpleNamespace(admin_api_key=None), bench_args
            )
        return results

    def test_batch_spreads_over_listeners(self):
        delay = 0.5
        # Neither sub-batch streams until both are open, so sub-batches sent one
        # after the other fail the batch.
        both_open = threading.Barrier(2)
        rank0 = self._listener(
            first_chunk_delay=delay, serves_metrics=True, stream_barrier=both_open
        )
        # Rank 1's requests reach /metrics late: its warmup during the batch,
        # its batch after the batch ends.
        rank1 = self._listener(
            first_chunk_delay=delay, metrics_delay=0.3, stream_barrier=both_open
        )
        # Per rank, 3 running requests hold a batch of 5 spread over 2 ranks.
        rank0.server_info = _server_info(
            [{"dp_rank": 1, "url": rank1.url}, {"dp_rank": 0, "url": rank0.url}],
            max_running_requests=3,
        )
        # Only the base URL is on the proxy bypass list, not the listener
        # addresses the server publishes.
        rank0.url = rank0.url.replace("127.0.0.1", "localhost")
        proxy_env = {"http_proxy": "http://127.0.0.1:9", "no_proxy": "localhost"}
        proxy_env.update({k.upper(): v for k, v in proxy_env.items()})

        with patch.dict(os.environ, proxy_env):
            (result,) = self._run(rank0, cache_hit_rate=0.5)

        # Prompt i goes to listener i % 2, its cache prefix warmed there first.
        for listener, prompts in ((rank0, [0, 2, 4]), (rank1, [1, 3])):
            (sent,) = listener.generate_bodies(stream=True)
            self.assertEqual(sent["input_ids"], [[g + 1] * INPUT_LEN for g in prompts])
            (warmed,) = listener.generate_bodies(stream=False)
            self.assertEqual(warmed["input_ids"], [[g + 1] * 2 for g in prompts])
        # Control and metrics requests go to the base URL only.
        self.assertEqual({path for _, path, _ in rank1.requests}, {"/generate"})
        self.assertIn(("POST", "/flush_cache", None), rank0.requests)

        # Chunks land under their batch index; timings span both sub-batches.
        (recorder,) = self.recorders
        self.assertEqual(recorder.tokens_by_index, [1, 2, 3, 4, 5])
        self.assertEqual(result.total_output_tokens, 15)
        self.assertGreaterEqual(result.last_ttft, delay)
        self.assertAlmostEqual(
            result.input_throughput, BATCH_SIZE * INPUT_LEN / result.last_ttft
        )
        # The before/after /metrics delta brackets exactly the batch.
        self.assertEqual(result.cache_hit_rate, 0.5)

    def test_single_listener_sends_one_request(self):
        base = self._listener(serves_metrics=True)
        base.server_info = _server_info([])

        (result,) = self._run(base)

        (sent,) = base.generate_bodies(stream=True)
        self.assertEqual(
            sent["input_ids"], [[g + 1] * INPUT_LEN for g in range(BATCH_SIZE)]
        )
        self.assertEqual(self.recorders[0].tokens_by_index, [1, 2, 3, 4, 5])
        self.assertEqual(result.total_output_tokens, 15)
        self.assertEqual(result.cache_hit_rate, 0.5)

    def test_dataset_uses_the_parsed_seed(self):
        made = []

        def fake_dataset(**kwargs):
            made.append(kwargs)
            return SimpleNamespace(load=lambda **_: [])

        bench_args = server_batch.ServerBatchArgs(
            dataset_name="generated-shared-prefix", seed=7
        )
        with patch.object(server_batch, "GeneratedSharedPrefixDataset", fake_dataset):
            server_batch._load_dataset_rows(
                bench_args, BATCH_SIZE, INPUT_LEN, 4, tokenizer=None, model_id=None
            )

        self.assertEqual(made[-1]["seed"], 7)

    def test_failed_sub_batch_fails_the_batch(self):
        # Rank 0 alone would stream for about 30 s.
        rank0 = self._listener(chunk_delay=0.2, keepalives=150)
        rank1 = self._listener(status=500)
        rank0.server_info = _server_info(
            [{"dp_rank": 0, "url": rank0.url}, {"dp_rank": 1, "url": rank1.url}]
        )

        with self.assertRaises(requests.HTTPError):
            self._run(rank0)
        # The failure stopped rank 0's stream instead of waiting for its end.
        self.assertEqual(rank0.completed_streams, 0)


class TestConnectWithBaseUrl(CustomTestCase):
    def setUp(self):
        self.server = _FakeListener(_Counters(), serves_metrics=True)
        self.server.server_info = {**_server_info([]), "model_path": "served-model"}

    def tearDown(self):
        self.server.close()

    def _cli_main(self, *model_args):
        """cli_main against the fake server; the model path saved with the results."""
        argv = [
            "server_batch",
            *model_args,
            "--base-url",
            self.server.url,
            "--batch-size",
            str(BATCH_SIZE),
            "--input-len",
            str(INPUT_LEN),
            "--skip-warmup",
            "--result-filename",
            "",
            "--pydantic-result-filename",
            "unused.json",
        ]
        prompts = [
            SimpleNamespace(prompt=[g + 1] * INPUT_LEN) for g in range(BATCH_SIZE)
        ]
        saved = {}
        with (
            patch.object(sys, "argv", argv),
            patch.object(server_batch, "get_tokenizer", lambda path: SimpleNamespace()),
            patch.object(server_batch, "_load_dataset_rows", lambda *a, **k: prompts),
            patch.object(
                server_batch,
                "save_results_as_pydantic_models",
                lambda results, **kwargs: saved.update(kwargs),
            ),
        ):
            server_batch.cli_main()
        return saved["model_path"]

    def test_base_url_alone_takes_the_server_model(self):
        self.assertEqual(self._cli_main(), "served-model")
        (sent,) = self.server.generate_bodies(stream=True)
        self.assertEqual(len(sent["input_ids"]), BATCH_SIZE)

    def test_explicit_model_path_wins(self):
        # Resolving a model path would look it up on the Hugging Face Hub.
        with patch.object(ServerArgs, "resolve_once", lambda self: None):
            self.assertEqual(self._cli_main("--model-path", "given"), "given")

    def test_launch_still_requires_a_model(self):
        with (
            patch.object(sys, "argv", ["server_batch", "--batch-size", "1"]),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as raised,
        ):
            server_batch.cli_main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--model-path is required unless --base-url", stderr.getvalue())


class TestUniformDpCapacityAdmission(unittest.TestCase):
    def test_cli_uniform_input_representations_obey_per_rank_capacity(self):
        for cap, expected in ((1500, 0), (2000, 1)):
            for input_list in ([], ["--input-len-list", "900"]):
                for listeners in (
                    [],
                    ["http://localhost:30000", "http://localhost:30001"],
                ):
                    with self.subTest(
                        cap=cap, input_list=input_list, listeners=listeners
                    ):
                        self.assertEqual(
                            self._admit(cap, input_list, listeners), expected
                        )

    def test_unknown_or_disabled_capacity_can_still_admit(self):
        self.assertEqual(self._admit(1500, router=True), 1)
        self.assertEqual(self._admit(1500, ["--skip-token-capacity-check"]), 1)

    @staticmethod
    def _admit(capacity, extra_args=(), listeners=(), *, router=False):
        states = [
            {
                "dp_size": 2,
                "effective_max_running_requests_per_dp": 4,
                "memory_usage": {"token_capacity": capacity},
            }
            for _ in range(2)
        ]
        info = {"internal_states": states}
        if router:
            info = {"router_manager": {"ready": True}}

        parser = argparse.ArgumentParser()
        server_batch.ServerBatchArgs.add_cli_args(parser)
        args = server_batch.ServerBatchArgs.from_cli_args(
            parser.parse_args(
                [
                    "--base-url",
                    "http://localhost:30000",
                    "--local-tokenizer-path",
                    "unused",
                    "--skip-warmup",
                    "--dataset-name",
                    "random-ids",
                    "--batch-size",
                    "3",
                    "--input-len",
                    "900",
                    "--output-len",
                    "100",
                    *extra_args,
                ]
            )
        )
        endpoint = SimpleNamespace(base_url=args.base_url, close=lambda: None)
        with (
            patch.object(server_batch, "acquire_endpoint", return_value=endpoint),
            patch.object(server_batch, "get_server_info", return_value=info),
            patch.object(server_batch, "dp_listener_urls", return_value=listeners),
            patch.object(server_batch, "get_tokenizer"),
            patch.object(server_batch, "run_one_case") as run_case,
        ):
            server_batch.run_benchmark_internal(
                SimpleNamespace(admin_api_key=None), args
            )
        return run_case.call_count


if __name__ == "__main__":
    unittest.main()
