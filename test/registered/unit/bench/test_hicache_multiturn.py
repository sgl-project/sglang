"""CPU regressions for the HiCache multi-turn benchmark."""

import asyncio
import json
import sys
import threading
import unittest
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmark" / "hicache"))
try:
    import bench_multiturn as bench
finally:
    sys.path.pop(0)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if len(self.server.requests) == self.server.fail_at:
            self.send_error(503, "test overload")
            return
        if self.path == "/generate":
            chunk = {
                "output_ids": [42],
                "meta_info": {"prompt_tokens": 8, "cached_tokens": 2},
            }
        else:
            chunk = {
                "choices": [{"delta": {"content": "answer"}}],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            }
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


class _Tokenizer:
    vocab_size = 16
    decode = staticmethod(str)


class TestHiCacheMultiturn(CustomTestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def make_workload(self, fmt="sglang", barrier=False, clients=1, parallel=1):
        self.server.requests = []
        self.server.fail_at = None
        with patch.object(sys, "argv", ["bench", "--model-path", "test"]):
            args = bench.parse_args()
        args.host, args.port = self.server.server_address
        args.num_clients = clients
        args.num_rounds = 3
        args.request_length = 4
        args.output_length = 1
        args.request_rate = 1000
        args.disable_random_sample = True
        args.enable_round_barrier = barrier
        args.max_parallel = parallel
        args.api_format = fmt
        args.ready_queue_policy = "fifo"
        if clients == 2:
            args.min_rounds, args.max_rounds = 1, 3
        with (
            patch.object(bench, "get_tokenizer", return_value=_Tokenizer()),
            patch.object(bench.random, "randint", side_effect=[1, 3]),
        ):
            workload = bench.WorkloadGenerator(args)
        if barrier:
            workload._pause_between_rounds = lambda: None
        return workload

    def run_bounded(self, workload):
        result = Future()

        def run():
            try:
                result.set_result(workload.run())
            except Exception as exc:
                result.set_exception(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), "workload failed to stop")
        return result.result(timeout=0)

    def test_failed_turn(self):
        """A failed turn must neither strand workers nor yield partial metrics."""
        for fmt in ("sglang", "openai"):
            for barrier in (False, True):
                for turn in (1, 2, 3):
                    with self.subTest(fmt=fmt, barrier=barrier, turn=turn):
                        workload = self.make_workload(fmt, barrier)
                        self.server.fail_at = turn
                        with self.assertRaisesRegex(
                            RuntimeError, f"client 0, turn {turn}.*test overload"
                        ):
                            self.run_bounded(workload)
                        self.assertEqual(len(self.server.requests), turn)
                        self.assertEqual(workload.completed_requests, turn - 1)

    def test_success(self):
        """Drain the last response before calculating per-round metrics."""
        for fmt, parallel in (("sglang", 1), ("openai", 2)):
            for barrier in (False, True):
                workload = self.make_workload(
                    fmt, barrier, clients=2, parallel=parallel
                )
                data = self.run_bounded(workload)
                summary = data["summary"]
                self.assertEqual(summary["total_requests"], 4)
                duration = workload.finished_time - workload.start_time
                self.assertAlmostEqual(summary["throughput"] * duration, 4)
                self.assertEqual(summary["cache_hit_rate"], 0.25)
                if barrier:
                    for i, count in enumerate((2, 1, 1)):
                        metrics = data["round"][f"round_{i}"]
                        self.assertEqual(metrics["request_count"], count)
                        self.assertEqual(metrics["cache_hit_rate"], 0.25)
                last = self.server.requests[-1]
                if fmt == "openai":
                    self.assertEqual(
                        [m["role"] for m in last["messages"]],
                        ["user", "assistant", "user", "assistant", "user"],
                    )
                else:
                    self.assertEqual(last["input_ids"].count(42), 2)

    def test_failure_interrupts_pacing(self):
        """A long request interval must not delay failure or admit another client."""
        workload = self.make_workload(clients=2)
        workload.distribution = "uniform"
        self.server.fail_at = 1
        with patch.object(bench.random, "uniform", return_value=60):
            with self.assertRaisesRegex(RuntimeError, "client 0, turn 1"):
                self.run_bounded(workload)
        self.assertEqual(len(self.server.requests), 1)

    def test_followup_error(self):
        """A rejected follow-up must notify the sender even at max parallelism."""
        workload = self.make_workload("openai")
        with patch.object(
            workload.tokenizer, "decode", side_effect=ValueError("bad input")
        ):
            with self.assertRaisesRegex(RuntimeError, "client 0, turn 1.*bad input"):
                self.run_bounded(workload)
        self.assertEqual(len(self.server.requests), 1)

    def test_cancel_pending_peer(self):
        """A request error must interrupt a peer blocked on a response."""
        workload = self.make_workload(barrier=True, clients=2, parallel=2)
        started = asyncio.Event()
        cancelled = threading.Event()

        async def request(payload, url, pbar):
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            raise ValueError("client transport failed")

        workload.request_func = request
        with self.assertRaisesRegex(RuntimeError, "client 1, turn 1.*transport failed"):
            self.run_bounded(workload)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(workload.sent_requests, 2)


if __name__ == "__main__":
    unittest.main()
