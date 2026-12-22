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
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from sglang.benchmark.cache_report import calculate_cache_report
from sglang.benchmark.steady_state import calculate_steady_state_metrics
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_metrics import calculate_metrics
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    RequestFuncOutput,
    async_request_openai_chat_completions,
    async_request_openai_completions,
    async_request_openai_embeddings,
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
    latency: float | None = None,
    generated_text: str | None = None,
    extra_generated_texts: list[str] | None = None,
    text_chunks: list | None = None,
    output_len_reported: bool = True,
    success: bool = True,
) -> RequestFuncOutput:
    total_latency = ttft + sum(itl) if latency is None else latency
    if generated_text is None:
        generated_text = " ".join(["tok"] * output_len) if success else ""
    return RequestFuncOutput(
        generated_text=generated_text,
        extra_generated_texts=list(extra_generated_texts or ()),
        text_chunks=list(text_chunks or ()),
        prompt_len=16,
        output_len=output_len if success else 0,
        latency=total_latency if success else 0.0,
        ttft=ttft if success else 0.0,
        itl=list(itl) if success else [],
        success=success,
        error="" if success else "simulated failure",
        start_time=start_time,
        output_len_reported=output_len_reported,
    )


def _tool_call(name: str | None = None, arguments=None, *, index: int = 0) -> dict:
    func = {}
    if name is not None:
        func["name"] = name
    if arguments is not None:
        func["arguments"] = arguments
    call = {"index": index, "function": func}
    if name is not None:
        call.update({"id": f"call_{index}", "type": "function"})
    return call


def _serve_and_run(
    handler_cls,
    request_fn,
    path: str,
    *,
    prompt="hi",
    extra_request_body: dict | None = None,
    disable_stream: bool = False,
    cache_report: bool = False,
) -> RequestFuncOutput:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = RequestFuncInput(
            prompt=prompt,
            api_url=f"http://127.0.0.1:{server.server_port}{path}",
            prompt_len=1,
            output_len=128,
            model="dummy-model",
            lora_name="",
            image_data=None,
            extra_request_body=dict(extra_request_body or {}),
            args=TrafficArgs(
                disable_stream=disable_stream,
                disable_ignore_eos=True,
                cache_report=cache_report,
            ),
        )
        return asyncio.run(request_fn(req))
    finally:
        server.shutdown()
        server.server_close()


def _run_sse_request(
    request_fn,
    path: str,
    chunks: list[dict],
    *,
    prompt="hi",
    extra_request_body: dict | None = None,
    disable_stream: bool = False,
    chunk_delay_s: float = 0.0,
    send_done: bool = True,
    cache_report: bool = False,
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
            if send_done:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    return _serve_and_run(
        _Handler,
        request_fn,
        path,
        prompt=prompt,
        extra_request_body=extra_request_body,
        disable_stream=disable_stream,
        cache_report=cache_report,
    )


def _run_json_request(
    request_fn,
    path: str,
    response_body: dict,
    *,
    prompt="hi",
    extra_request_body: dict | None = None,
    disable_stream: bool = False,
    delay_s: float = 0.0,
    cache_report: bool = False,
) -> RequestFuncOutput:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if delay_s:
                time.sleep(delay_s)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_body).encode())
            self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    return _serve_and_run(
        _Handler,
        request_fn,
        path,
        prompt=prompt,
        extra_request_body=extra_request_body,
        disable_stream=disable_stream,
        cache_report=cache_report,
    )


class TestBenchServingCacheReport(CustomTestCase):
    def test_openai_usage_without_cache_tiers(self):
        usage = {"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 6}}
        chat = _run_json_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            {"choices": [{"message": {"content": "hello"}}], "usage": usage},
            disable_stream=True,
            cache_report=True,
        )
        stream = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            [{"choices": [{"text": "hello"}]}, {"choices": [], "usage": usage}],
            cache_report=True,
        )
        for output in (chat, stream):
            self.assertTrue(output.success, output.error)
            self.assertEqual(output.cached_tokens, 6)
            self.assertIsNone(output.cached_tokens_details)
        report = calculate_cache_report([chat, stream])
        self.assertEqual(report["cache_hit_rate_pct"], 75.0)
        self.assertIsNone(report["device_cached_tokens"])
        self.assertIsNone(report["host_cached_tokens"])

    def test_final_usage_preserves_streamed_cache_tiers(self):
        details = {"device": 3, "host": 2, "storage": 1}
        out = _run_sse_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            [
                {
                    "choices": [{"delta": {"content": "hello"}}],
                    "sglext": {"cached_tokens_details": details},
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
                },
            ],
            cache_report=True,
        )
        self.assertTrue(out.success, out.error)
        self.assertEqual(out.cached_tokens, 6)
        self.assertEqual(out.cached_tokens_details, details)


class TestBenchServingPeakOutputThroughput(CustomTestCase):
    def test_bundled_chunks_count_tokens_not_chunks(self):
        # 40 reported output tokens in 10 chunks (4 tok/chunk) across 2 buckets;
        # reported completion_tokens takes precedence over retokenization.
        out = _make_output(
            start_time=10.0,
            ttft=0.1,
            itl=[0.2] * 9,
            output_len=40,
            generated_text="two words",
            output_len_reported=True,
        )
        metrics, output_lens = calculate_metrics(
            None, [out], 2.0, _WordTokenizer(), "sglang-oai"
        )
        self.assertEqual(output_lens, [40])
        self.assertAlmostEqual(metrics.output_throughput, 20.0)
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 20.0)

    def test_one_token_per_chunk_and_non_streaming(self):
        one_per = _make_output(start_time=0.0, ttft=0.1, itl=[0.1] * 4, output_len=5)
        m1, _ = calculate_metrics(None, [one_per], 1.0, _WordTokenizer(), "sglang")
        self.assertAlmostEqual(m1.max_output_tokens_per_s, 5.0)

        non_stream = _make_output(start_time=5.0, ttft=0.3, itl=[], output_len=12)
        m2, _ = calculate_metrics(
            None, [non_stream], 1.0, _WordTokenizer(), "sglang-oai-chat"
        )
        self.assertAlmostEqual(m2.max_output_tokens_per_s, 12.0)

    def test_embedding_endpoint_contributes_zero(self):
        out = _run_json_request(
            async_request_openai_embeddings,
            "/v1/embeddings",
            {"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        )
        self.assertTrue(out.success, msg=out.error)
        self.assertTrue(out.output_len_reported)
        self.assertEqual(out.output_len, 0)
        metrics, _ = calculate_metrics(
            None, [out], 1.0, _WordTokenizer(), "sglang-embedding"
        )
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 0.0)

    def test_mixed_failed_and_concurrent_requests(self):
        failed = _make_output(
            start_time=0.0, ttft=0.0, itl=[], output_len=0, success=False
        )
        req_a = _make_output(
            start_time=100.0, ttft=0.2, itl=[0.4, 0.5, 0.4], output_len=48
        )
        req_b = _make_output(start_time=101.0, ttft=0.1, itl=[0.2], output_len=10)
        metrics, output_lens = calculate_metrics(
            None, [failed, req_a, req_b], 2.0, _WordTokenizer(), "sglang-oai"
        )
        self.assertEqual(output_lens, [0, 48, 10])
        # Bucket 0: 24 tok/s (req_a); Bucket 1: 24 + 10 = 34 tok/s (req_a + req_b).
        self.assertAlmostEqual(metrics.max_output_tokens_per_s, 34.0)

    def test_early_stop_without_usage_and_usage_only_completion_bucket(self):
        early_eos = _make_output(
            start_time=1.0,
            ttft=0.1,
            itl=[0.1],
            output_len=128,
            generated_text="hello world",
            output_len_reported=False,
        )
        m_eos, _ = calculate_metrics(
            None, [early_eos], 1.0, _WordTokenizer(), "sglang-oai-chat"
        )
        self.assertAlmostEqual(m_eos.max_output_tokens_per_s, 2.0)

        # Usage-only response (ttft=0, itl=[], latency=1.3s) lands in bucket 1,
        # not bucket 0 alongside the earlier 3-token request.
        earlier = _make_output(start_time=10.0, ttft=0.1, itl=[0.1, 0.1], output_len=3)
        usage_only = _make_output(
            start_time=10.0,
            ttft=0.0,
            itl=[],
            latency=1.3,
            output_len=8,
            generated_text="",
            output_len_reported=True,
        )
        m_usage, _ = calculate_metrics(
            None, [earlier, usage_only], 2.0, _WordTokenizer(), "sglang-oai-chat"
        )
        self.assertAlmostEqual(m_usage.max_output_tokens_per_s, 8.0)

    def test_retokenized_itl_zero_token_and_multi_segment_chunks(self):
        out = _make_output(
            start_time=0.0,
            ttft=0.1,
            itl=[0.05, 0.15, 0.02],
            text_chunks=["   ", "a b", ("c", "d")],
            output_len=5,
            generated_text="first a b c d",
        )
        metrics, _ = calculate_metrics(
            None, [out], 1.0, _WordTokenizer(), "sglang-oai-chat", accept_length=2.0
        )
        # First two chunks roll into 2 tokens -> [0.1, 0.1]; third splits 0.02 across 2 -> [0.01, 0.01].
        self.assertAlmostEqual(metrics.mean_itl_ms, 55.0)

    def test_chat_stream_without_usage_and_malformed_or_error_frames(self):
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
        m, _ = calculate_metrics(None, [out], 1.0, _WordTokenizer(), "sglang-oai-chat")
        self.assertAlmostEqual(m.max_output_tokens_per_s, 2.0)

        err = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            [
                {"choices": [{"index": 0, "text": "partial "}]},
                {"error": {"message": "backend failure", "type": "server_error"}},
            ],
        )
        self.assertFalse(err.success)
        self.assertIn("backend failure", err.error)

        for bad in [
            _run_sse_request(
                async_request_openai_chat_completions,
                "/v1/chat/completions",
                [],
                send_done=False,
            ),
            _run_sse_request(
                async_request_openai_chat_completions,
                "/v1/chat/completions",
                [{"choices": [{}]}],
            ),
            _run_sse_request(
                async_request_openai_completions,
                "/v1/completions",
                [{"choices": [{}], "usage": {"completion_tokens": 9}}],
            ),
            _run_sse_request(
                async_request_openai_completions,
                "/v1/completions",
                [{"choices": [{"index": 0, "text": "ok"}]}, {"choices": [{}]}],
            ),
            _run_json_request(
                async_request_openai_chat_completions,
                "/v1/chat/completions",
                {
                    "choices": [
                        {"index": 0},
                        {"index": 1, "message": {"role": "assistant", "content": "ok"}},
                    ]
                },
                extra_request_body={"stream": False},
            ),
        ]:
            self.assertFalse(bad.success)

    def test_native_stream_without_completion_tokens_and_token_only_timing(self):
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

    def test_chat_extra_request_body_stream_override(self):
        non_stream = _run_json_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi there"},
                    }
                ],
                "usage": {"completion_tokens": 16},
            },
            extra_request_body={"stream": False},
            disable_stream=False,
            delay_s=0.02,
        )
        self.assertTrue(non_stream.success, msg=non_stream.error)
        self.assertEqual(non_stream.generated_text, "hi there")
        self.assertTrue(non_stream.output_len_reported)
        self.assertEqual(non_stream.output_len, 16)
        self.assertGreater(non_stream.ttft, 0.0)
        self.assertEqual(non_stream.ttft, non_stream.latency)

        # Reverse override: --disable-stream with extra_request_body stream=True.
        stream = _run_sse_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            [
                {"choices": [{"index": 0, "delta": {"content": "hello "}}]},
                {"choices": [{"index": 0, "delta": {"content": "world"}}]},
            ],
            extra_request_body={"stream": True},
            disable_stream=True,
            chunk_delay_s=0.01,
        )
        self.assertTrue(stream.success, msg=stream.error)
        self.assertEqual(stream.generated_text, "hello world")
        self.assertEqual(len(stream.itl), 1)

    def test_completions_echo_strips_prompt_prefix_from_fallback_peak(self):
        long_prompt = " ".join(f"p{i}" for i in range(20)) + " "
        out = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            [
                {"choices": [{"index": 0, "text": long_prompt + "hello "}]},
                {"choices": [{"index": 0, "text": "world"}]},
            ],
            prompt=long_prompt,
            extra_request_body={"echo": True},
            chunk_delay_s=0.01,
        )
        self.assertTrue(out.success, msg=out.error)
        self.assertFalse(out.output_len_reported)
        self.assertEqual(out.generated_text, "hello world")
        m, _ = calculate_metrics(None, [out], 1.0, _WordTokenizer(), "sglang-oai")
        self.assertAlmostEqual(m.max_output_tokens_per_s, 2.0)

        # Prompt split across two chunks must still be stripped cleanly.
        mid = len(long_prompt) // 2
        out_frag = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            [
                {"choices": [{"index": 0, "text": long_prompt[:mid]}]},
                {"choices": [{"index": 0, "text": long_prompt[mid:] + "answer"}]},
            ],
            prompt=long_prompt,
            extra_request_body={"echo": True},
        )
        self.assertTrue(out_frag.success, msg=out_frag.error)
        self.assertEqual(out_frag.generated_text, "answer")
        self.assertEqual(out_frag.itl, [])

    def test_chat_tool_only_and_multi_choice_keep_choice0_isolated(self):
        out_stream = _run_sse_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [_tool_call("get_weather", "")],
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [_tool_call(arguments='{"city": "NYC"}')]
                            },
                        }
                    ]
                },
            ],
            chunk_delay_s=0.01,
        )
        self.assertTrue(out_stream.success, msg=out_stream.error)
        self.assertFalse(out_stream.output_len_reported)
        self.assertGreater(out_stream.ttft, 0.0)
        self.assertEqual(len(out_stream.itl), 1)
        self.assertEqual(out_stream.generated_text, "")
        self.assertEqual(
            out_stream.extra_generated_texts, ["get_weather", '{"city": "NYC"}']
        )
        m, _ = calculate_metrics(
            None, [out_stream], 1.0, _WordTokenizer(), "sglang-oai-chat"
        )
        self.assertAlmostEqual(m.max_output_tokens_per_s, 3.0)
        ss_tool = calculate_steady_state_metrics(
            [out_stream], _WordTokenizer(), concurrency_ratio=1.0
        )
        self.assertAlmostEqual(
            ss_tool.total_output_retokenized, float(m.total_output_retokenized)
        )
        self.assertAlmostEqual(ss_tool.total_output_retokenized, 3.0)

        # Tool-only choice 0 + text-bearing choice 1 must not promote choice 1
        # into generated_text (preserving multi-turn replay isolation), while
        # retokenizing both choices independently.
        out_mix = _run_json_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [_tool_call("search", {"q": "sglang"})],
                        },
                    },
                    {
                        "index": 1,
                        "message": {"role": "assistant", "content": "SECONDARY"},
                    },
                ]
            },
            extra_request_body={"stream": False},
        )
        self.assertTrue(out_mix.success, msg=out_mix.error)
        self.assertEqual(out_mix.generated_text, "")
        self.assertEqual(
            out_mix.extra_generated_texts, ["SECONDARY", "search", '{"q": "sglang"}']
        )

    def test_streaming_multi_choice_continuous_usage_sums_and_prefers_aggregate(self):
        chunks = [
            {
                "choices": [{"index": idx, "text": "a "}],
                "usage": {"completion_tokens": s},
            }
            for s in range(1, 33)
            for idx in (0, 1)
        ]
        out_comp = _run_sse_request(
            async_request_openai_completions,
            "/v1/completions",
            chunks,
            extra_request_body={
                "n": 2,
                "stream_options": {
                    "include_usage": False,
                    "continuous_usage_stats": True,
                },
            },
        )
        self.assertTrue(out_comp.success, msg=out_comp.error)
        self.assertTrue(out_comp.output_len_reported)
        self.assertEqual(out_comp.output_len, 64)
        m, _ = calculate_metrics(None, [out_comp], 1.0, _WordTokenizer(), "sglang-oai")
        self.assertAlmostEqual(m.max_output_tokens_per_s, 64.0)
        self.assertEqual(m.total_output_retokenized, 64)
        ss_comp = calculate_steady_state_metrics(
            [out_comp, RequestFuncOutput(success=False, generated_text="ignored")],
            _WordTokenizer(),
            concurrency_ratio=1.0,
        )
        self.assertAlmostEqual(ss_comp.total_output_retokenized, 64.0)
        self.assertAlmostEqual(
            ss_comp.total_output_retokenized, float(m.total_output_retokenized)
        )

        # Final choices=[] aggregate frame (15 != 5+7) must override per-choice sum.
        out_agg = _run_sse_request(
            async_request_openai_chat_completions,
            "/v1/chat/completions",
            [
                {
                    "choices": [{"index": 0, "delta": {"content": "x"}}],
                    "usage": {"completion_tokens": 5},
                },
                {
                    "choices": [{"index": 1, "delta": {"content": "y"}}],
                    "usage": {"completion_tokens": 7},
                },
                {"choices": [], "usage": {"completion_tokens": 15}},
            ],
            extra_request_body={
                "n": 2,
                "stream_options": {
                    "include_usage": True,
                    "continuous_usage_stats": True,
                },
            },
        )
        self.assertTrue(out_agg.success, msg=out_agg.error)
        self.assertTrue(out_agg.output_len_reported)
        self.assertEqual(out_agg.output_len, 15)

    def test_all_sse_error_chat_run_reports_zero_metrics_and_preserves_errors(self):
        outputs = [
            _run_sse_request(
                async_request_openai_chat_completions,
                "/v1/chat/completions",
                [
                    {
                        "error": {
                            "message": f"backend failure {idx}",
                            "type": "server_error",
                        }
                    }
                ],
            )
            for idx in range(2)
        ]
        for idx, out in enumerate(outputs):
            self.assertFalse(out.success)
            self.assertIn(f"backend failure {idx}", out.error)

        with self.assertWarnsRegex(UserWarning, "All requests failed"):
            metrics, output_lens = calculate_metrics(
                None, outputs, 1.0, _WordTokenizer(), "sglang-oai-chat"
            )

        self.assertEqual(metrics.completed, 0)
        self.assertEqual(output_lens, [0, 0])
        self.assertEqual(metrics.mean_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.median_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.std_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.p90_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.p95_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.p99_e2e_latency_ms, 0.0)
        self.assertEqual(metrics.concurrency, 0.0)
        self.assertEqual(metrics.max_output_tokens_per_s, 0.0)
        self.assertEqual(metrics.max_concurrent_requests, 0)


if __name__ == "__main__":
    unittest.main()
