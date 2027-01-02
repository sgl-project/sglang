"""Unit tests for server_traffic streaming with reasoning chunks.

Reasoning models (DeepSeek-R1, MiMo, Qwen3 reasoning, Kimi-K2, ...) stream
chain-of-thought in fields such as OpenAI's `delta.reasoning_content` and vLLM
Kimi's `delta.reasoning`. Reading only `delta.content` would report zero
TTFT / ITL and an empty `generated_text` (0 output tokens).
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
    async_request_openai_chat_completions,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _SSEHandler(BaseHTTPRequestHandler):
    """Streams a fixed sequence of OpenAI-compatible SSE chunks per test."""

    chunks: list = []
    chunk_delay_s: float = 0.02

    def do_POST(self):  # noqa: N802 (BaseHTTPRequestHandler interface)
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for chunk in self.chunks:
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(self.chunk_delay_s)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):  # silence access logs
        return


class _JSONHandler(BaseHTTPRequestHandler):
    response_body: dict = {}
    request_bodies: list = []

    def do_POST(self):  # noqa: N802 (BaseHTTPRequestHandler interface)
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.request_bodies.append(json.loads(self.rfile.read(length)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.response_body).encode())
        self.wfile.flush()

    def log_message(self, fmt, *args):
        return


def _make_chunk(
    content=None, reasoning_content=None, reasoning=None, completion_tokens=None
):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    chunk = {"choices": [{"index": 0, "delta": delta}]}
    if completion_tokens is not None:
        chunk["usage"] = {"completion_tokens": completion_tokens}
    return chunk


def _make_response(content=None, reasoning_content=None, completion_tokens=1):
    message = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": "length"}],
        "usage": {"completion_tokens": completion_tokens},
    }


class _StrictStringTokenizer:
    def encode(self, text, add_special_tokens=False):
        if not isinstance(text, str):
            raise ValueError("text input must be of type `str`")
        return text.split()


class TestServerTrafficReasoningStream(CustomTestCase):
    def _run(self, chunks):
        port = _free_port()

        class Handler(_SSEHandler):
            pass

        Handler.chunks = list(chunks)
        server = HTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = RequestFuncInput(
                prompt="hello",
                api_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                prompt_len=1,
                output_len=64,
                model="dummy-model",
                lora_name="",
                image_data=None,
                extra_request_body={},
                args=TrafficArgs(disable_stream=False, disable_ignore_eos=True),
            )
            return asyncio.run(async_request_openai_chat_completions(req))
        finally:
            server.shutdown()
            server.server_close()

    def test_reasoning_only_stream_populates_metrics(self):
        chunks = [
            _make_chunk(reasoning_content="Let "),
            _make_chunk(reasoning_content="me "),
            _make_chunk(reasoning_content="think."),
            _make_chunk(completion_tokens=3),
        ]
        out = self._run(chunks)

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "Let me think.")
        self.assertGreater(out.ttft, 0.0)
        self.assertEqual(len(out.itl), 2, msg="should record ITL for chunks 2..N")
        for v in out.itl:
            self.assertGreater(v, 0.0)
        self.assertEqual(out.text_chunks, ["me ", "think."])
        self.assertEqual(out.output_len, 3)

    def test_reasoning_then_content_accounts_both(self):
        chunks = [
            _make_chunk(reasoning_content="step1 "),
            _make_chunk(reasoning_content="step2 "),
            _make_chunk(content="answer "),
            _make_chunk(content="here"),
            _make_chunk(completion_tokens=4),
        ]
        out = self._run(chunks)

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "step1 step2 answer here")
        self.assertGreater(out.ttft, 0.0)
        self.assertEqual(len(out.itl), 3)
        self.assertEqual(out.text_chunks, ["step2 ", "answer ", "here"])
        self.assertEqual(out.output_len, 4)

    def test_single_delta_preserves_reasoning_before_content(self):
        chunks = [
            _make_chunk(content="answer", reasoning_content="thought "),
            _make_chunk(completion_tokens=2),
        ]
        out = self._run(chunks)

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "thought answer")
        self.assertGreater(out.ttft, 0.0)
        self.assertEqual(out.output_len, 2)

    def test_interrupted_choice_stays_failed_after_usage_and_done(self):
        """An interrupted choice fails the request even after usage and [DONE]."""
        for reason in ("abort", "server_interrupted"):
            with self.subTest(reason=reason):
                out = self._run(
                    [
                        _make_chunk(content="partial"),
                        {
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "stop"},
                                {"index": 1, "delta": {}, "finish_reason": reason},
                            ]
                        },
                        {"choices": [], "usage": {"completion_tokens": 3}},
                    ]
                )
                self.assertFalse(out.success)
                self.assertIn(reason, out.error)
                self.assertEqual(out.generated_text, "partial")
                self.assertEqual(out.output_len, 3)

    def test_usage_only_stream_chunk_does_not_break(self):
        chunks = [
            _make_chunk(reasoning_content="thinking"),
            {"choices": [], "usage": {"completion_tokens": 1}},
        ]
        out = self._run(chunks)

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "thinking")
        self.assertGreater(out.ttft, 0.0)
        self.assertEqual(out.output_len, 1)


class TestServerTrafficReasoningNonStream(CustomTestCase):
    def _run(self, response_body):
        port = _free_port()

        class Handler(_JSONHandler):
            pass

        Handler.response_body = response_body
        Handler.request_bodies = []
        server = HTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = RequestFuncInput(
                prompt="hello",
                api_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                prompt_len=1,
                output_len=64,
                model="dummy-model",
                lora_name="",
                image_data=None,
                extra_request_body={},
                args=TrafficArgs(disable_stream=True),
            )
            return (
                asyncio.run(async_request_openai_chat_completions(req)),
                Handler.request_bodies,
            )
        finally:
            server.shutdown()
            server.server_close()

    def test_interrupted_response_is_excluded_from_throughput(self):
        """Partial text stays available, but its tokens do not count toward throughput."""
        response = _make_response(content="partial", completion_tokens=3)
        response["choices"][0]["finish_reason"] = "server_interrupted"
        interrupted, _ = self._run(response)
        complete, _ = self._run(_make_response(content="ok"))

        self.assertIn("server_interrupted", interrupted.error)
        self.assertEqual(interrupted.generated_text, "partial")
        metrics, lengths = calculate_metrics(
            input_requests=None,
            outputs=[interrupted, complete],
            dur_s=1.0,
            tokenizer=_StrictStringTokenizer(),
            backend="sglang-oai-chat",
        )
        self.assertEqual(metrics.completed, 1)
        self.assertEqual(lengths, [0, 1])
        self.assertEqual(metrics.output_throughput, 1)

    def test_reasoning_only_non_stream_metrics_retokenize_text(self):
        out, request_bodies = self._run(
            _make_response(
                content=None,
                reasoning_content="Let me think.",
                completion_tokens=3,
            )
        )

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "Let me think.")
        self.assertEqual(out.output_len, 3)
        self.assertFalse(request_bodies[0]["stream"])

        metrics, output_lens = calculate_metrics(
            input_requests=None,
            outputs=[out],
            dur_s=1.0,
            tokenizer=_StrictStringTokenizer(),
            backend="sglang-oai-chat",
        )
        self.assertEqual(metrics.completed, 1)
        self.assertEqual(output_lens, [3])
        self.assertEqual(metrics.total_output_retokenized, 3)

    def test_reasoning_then_content_non_stream_accounts_both(self):
        out, _ = self._run(
            _make_response(
                content="answer",
                reasoning_content="thought ",
                completion_tokens=2,
            )
        )

        self.assertTrue(out.success, msg=f"request failed: {out.error}")
        self.assertEqual(out.generated_text, "thought answer")
        self.assertGreater(out.ttft, 0.0)
        self.assertEqual(out.output_len, 2)


if __name__ == "__main__":
    unittest.main()
