"""Unit tests for peak output token throughput accounting in bench_serving.

Under speculative decoding (or non-streaming / batched SSE responses), each
streaming chunk can carry multiple output tokens, so `len(output.itl) + 1`
counts chunks rather than tokens. `calculate_metrics` weights each chunk by
the request's mean tokens per chunk (`output.output_len / len(token_times)`
when reported by the server, falling back to the retokenized output length
when the server omitted usage).
"""

import asyncio
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_metrics import calculate_metrics
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    RequestFuncOutput,
    async_request_openai_chat_completions,
    async_request_openai_completions,
    async_request_sglang_generate,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _make_output(
    *,
    start_time: float,
    ttft: float,
    itl: list[float],
    output_len: int,
    generated_text: str | None = None,
    output_len_reported: bool = True,
    success: bool = True,
) -> RequestFuncOutput:
    latency = ttft + sum(itl)
    if generated_text is None:
        generated_text = " ".join(["tok"] * output_len) if success else ""
    return RequestFuncOutput(
        generated_text=generated_text,
        prompt_len=16,
        output_len=output_len if success else 0,
        latency=latency if success else 0.0,
        ttft=ttft if success else 0.0,
        itl=list(itl) if success else [],
        success=success,
        error="" if success else "simulated failure",
        start_time=start_time,
        output_len_reported=output_len_reported,
    )


def _run_sse_request(
    request_fn, path: str, chunks: list[dict], *, chunk_delay_s: float = 0.0
) -> RequestFuncOutput:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                if chunk_delay_s:
                    time.sleep(chunk_delay_s)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    server = HTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = RequestFuncInput(
            prompt="hi",
            api_url=f"http://127.0.0.1:{port}{path}",
            prompt_len=1,
            output_len=128,
            model="dummy-model",
            lora_name="",
            image_data=None,
            extra_request_body={},
            args=TrafficArgs(disable_stream=False, disable_ignore_eos=True),
        )
        return asyncio.run(request_fn(req))
    finally:
        server.shutdown()
        server.server_close()


class TestBenchServingPeakOutputThroughput(CustomTestCase):
    def test_bundled_chunks_count_tokens_not_chunks(self):
        # 40 reported output tokens delivered in 10 chunks (4 tokens/chunk)
        # evenly across two 1-second buckets. generated_text deliberately has
        # only 2 words to verify reported completion_tokens takes precedence
        # over retokenization.
        out = _make_output(
            start_time=10.0,
            ttft=0.1,
            itl=[0.2] * 9,
            output_len=40,
            generated_text="two words",
            output_len_reported=True,
        )
        metrics, output_lens = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=2.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-oai",
        )
        self.assertEqual(output_lens, [40])
        self.assertAlmostEqual(metrics.output_throughput, 20.0)
        # Before the fix this reported 5.0 (chunks/s) instead of 20.0 (tok/s).
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 20.0)

    def test_one_token_per_chunk_unchanged(self):
        out = _make_output(
            start_time=0.0,
            ttft=0.1,
            itl=[0.1] * 4,
            output_len=5,
        )
        metrics, _ = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_WordTokenizer(),
            backend="sglang",
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 5.0)

    def test_non_streaming_single_chunk_counts_all_tokens(self):
        out = _make_output(
            start_time=5.0,
            ttft=0.3,
            itl=[],
            output_len=12,
        )
        metrics, _ = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-oai-chat",
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 12.0)

    def test_zero_output_tokens_contributes_zero(self):
        out = _make_output(
            start_time=1.0,
            ttft=0.05,
            itl=[],
            output_len=0,
        )
        metrics, _ = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-embedding",
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 0.0)

    def test_mixed_failed_and_concurrent_requests(self):
        failed = _make_output(
            start_time=0.0, ttft=0.0, itl=[], output_len=0, success=False
        )
        # 2 chunks in bucket 0, 2 chunks in bucket 1 -> 12 tokens/chunk => 24 tok/s
        req_a = _make_output(
            start_time=100.0,
            ttft=0.2,
            itl=[0.4, 0.5, 0.4],
            output_len=48,
        )
        # 2 chunks in bucket 1 only -> 5 tokens/chunk => 10 tok/s in bucket 1
        req_b = _make_output(
            start_time=101.0,
            ttft=0.1,
            itl=[0.2],
            output_len=10,
        )
        metrics, output_lens = calculate_metrics(
            input_requests=None,
            outputs=[failed, req_a, req_b],
            dur_s=2.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-oai",
        )
        self.assertEqual(output_lens, [0, 48, 10])
        # Bucket 0: 24 tok/s (req_a); Bucket 1: 24 + 10 = 34 tok/s (req_a + req_b).
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 34.0)

    def test_early_stop_without_usage_falls_back_to_retokenized_len(self):
        # Requested max_tokens=128, but server stopped at EOS after 2 tokens
        # without emitting usage. Peak throughput must use retokenized length
        # (2), not the requested max_tokens (128).
        out = _make_output(
            start_time=1.0,
            ttft=0.1,
            itl=[0.1],
            output_len=128,
            generated_text="hello world",
            output_len_reported=False,
        )
        metrics, _ = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-oai-chat",
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 2.0)

    def test_chat_stream_without_usage_marks_unreported(self):
        out = _run_sse_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            [
                {"choices": [{"index": 0, "delta": {"content": "hello "}}]},
                {"choices": [{"index": 0, "delta": {"content": "world"}}]},
            ],
        )
        self.assertTrue(out.success, msg=out.error)
        self.assertFalse(out.output_len_reported)
        self.assertEqual(out.output_len, 128)
        metrics, _ = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_WordTokenizer(),
            backend="sglang-oai-chat",
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 2.0)

    def test_completions_stream_error_frame_fails_request(self):
        out = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            [
                {"choices": [{"index": 0, "text": "partial "}]},
                {"error": {"message": "backend failure", "type": "server_error"}},
            ],
        )
        self.assertFalse(out.success)
        self.assertIn("backend failure", out.error)

    def test_native_stream_without_completion_tokens_and_token_only_timing(self):
        # Without completion_tokens, each text chunk must still record ITL and
        # leave output_len_reported=False so peak throughput retokenizes.
        out_no_usage = _run_sse_request(
            async_request_sglang_generate,
            "/generate",
            [
                {"text": "a", "meta_info": {}},
                {"text": "a b", "meta_info": {}},
                {"text": "a b c", "meta_info": {}},
            ],
            chunk_delay_s=0.01,
        )
        self.assertTrue(out_no_usage.success, msg=out_no_usage.error)
        self.assertFalse(out_no_usage.output_len_reported)
        self.assertEqual(len(out_no_usage.itl), 2)

        # Token-only stream (--skip-tokenizer-init: empty text, increasing
        # completion_tokens) must still record TTFT and ITL deltas.
        out_token_only = _run_sse_request(
            async_request_sglang_generate,
            "/generate",
            [
                {"text": "", "meta_info": {"completion_tokens": 1}},
                {"text": "", "meta_info": {"completion_tokens": 2}},
            ],
            chunk_delay_s=0.01,
        )
        self.assertTrue(out_token_only.success, msg=out_token_only.error)
        self.assertTrue(out_token_only.output_len_reported)
        self.assertEqual(out_token_only.output_len, 2)
        self.assertGreater(out_token_only.ttft, 0.0)
        self.assertEqual(len(out_token_only.itl), 1)


if __name__ == "__main__":
    unittest.main()
