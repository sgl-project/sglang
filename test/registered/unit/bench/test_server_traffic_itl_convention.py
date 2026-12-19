import asyncio
import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_metrics import calculate_metrics
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    RequestFuncOutput,
    _runs_to_max_tokens,
    _TokenTimer,
    async_request_openai_chat_completions,
    async_request_openai_completions,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _stream(chunks, gap, output_len=None, exact=True):
    # The first chunk sets the TTFT; text_chunks and itl hold every later chunk.
    tokens = sum(len(c.split()) for c in chunks)
    return RequestFuncOutput(
        success=True,
        generated_text=" ".join(chunks),
        output_len=tokens if output_len is None else output_len,
        output_len_exact=exact,
        latency=gap * len(chunks),
        ttft=gap,
        itl=[gap] * (len(chunks) - 1),
        text_chunks=chunks[1:],
    )


def _metrics(output, backend, accept_length=2.0):
    metrics, _ = calculate_metrics(
        input_requests=None,
        outputs=[output],
        dur_s=1.0,
        tokenizer=WhitespaceTokenizer(),
        backend=backend,
        accept_length=accept_length,
    )
    return metrics


class TestITLConvention(unittest.TestCase):
    def test_multi_token_chunks_are_divided_for_every_backend(self):
        # Twelve tokens in four chunks of three, 30 ms apart.
        spec = _stream(["a b c", "d e f", "g h i", "j k l"], gap=0.03)
        for backend in ("sglang-oai", "sglang-oai-chat", "vllm", "vllm-chat"):
            with self.subTest(backend=backend):
                metrics = _metrics(spec, backend)
                self.assertEqual(metrics.itl_convention, "per-token")
                self.assertAlmostEqual(metrics.median_itl_ms, 10.0)

    def test_single_token_chunks_stay_per_chunk(self):
        plain = _stream(list("abcdefghijkl"), gap=0.01)
        for backend in ("sglang-oai", "vllm"):
            with self.subTest(backend=backend):
                metrics = _metrics(plain, backend)
                self.assertEqual(metrics.itl_convention, "per-chunk")
                self.assertAlmostEqual(metrics.median_itl_ms, 10.0)

    def test_requested_max_of_an_early_stop_is_not_a_token_count(self):
        # No usage block, so output_len is still the requested max of 64.
        for chunks in (list("abcdefghijkl"), ["a b c", "d e f", "g h i"]):
            output = _stream(chunks, gap=0.03, output_len=64, exact=False)
            with self.subTest(chunks=chunks):
                metrics = _metrics(output, "vllm")
                self.assertEqual(metrics.itl_convention, "per-chunk")
                self.assertAlmostEqual(metrics.median_itl_ms, 30.0)

    def test_zero_token_chunk_carries_its_gap(self):
        output = RequestFuncOutput(
            success=True,
            generated_text="x a b c",
            # Raised past the gate's 2-token allowance so the run is split.
            output_len=7,
            output_len_exact=True,
            latency=0.1,
            ttft=0.01,
            itl=[0.03, 0.01, 0.03],
            text_chunks=["a", " ", "b c"],
        )
        for backend in ("vllm", "sglang-oai"):
            with self.subTest(backend=backend):
                metrics = _metrics(output, backend, accept_length=None)
                self.assertEqual(metrics.itl_convention, "per-token")
                self.assertAlmostEqual(metrics.max_itl_ms, 30.0)
                self.assertAlmostEqual(metrics.median_itl_ms, 20.0)

    def test_tokens_without_text_stay_per_chunk(self):
        # completion_tokens counts an EOS or stop token that streams no text.
        for extra in (1, 2):
            plain = _stream(list("abcdefghijkl"), gap=0.01, output_len=12 + extra)
            with self.subTest(extra=extra):
                metrics = _metrics(plain, "vllm")
                self.assertEqual(metrics.itl_convention, "per-chunk")
                self.assertAlmostEqual(metrics.median_itl_ms, 10.0)

    def test_one_long_stop_string_does_not_relabel_the_run(self):
        plain = [_stream(list("abcdefghijkl"), gap=0.01) for _ in range(9)]
        stopped = _stream(list("abcdefghijkl"), gap=0.01, output_len=18)
        metrics, _ = calculate_metrics(
            None, plain + [stopped], 1.0, WhitespaceTokenizer(), "vllm"
        )
        self.assertEqual(metrics.itl_convention, "per-chunk")

    def test_gaps_without_matching_text_stay_as_recorded(self):
        spec = _stream(["a b c", "d e f", "g h i", "j k l"], gap=0.03)
        native = RequestFuncOutput(
            success=True,
            generated_text="a b c d",
            output_len=4,
            output_len_exact=True,
            latency=0.04,
            ttft=0.01,
            itl=[0.01, 0.01, 0.01],
            text_chunks=["b c d"],
        )
        metrics, _ = calculate_metrics(
            None, [spec, native], 1.0, WhitespaceTokenizer(), "vllm"
        )
        self.assertEqual(metrics.itl_convention, "per-token")
        self.assertAlmostEqual(metrics.median_itl_ms, 10.0)

    def test_warning_names_the_per_chunk_median(self):
        spec = _stream(["a b c", "d e f", "g h i", "j k l"], gap=0.03)
        plain = _stream(list("abcdefghijkl"), gap=0.01)
        for output, expected in ((spec, True), (plain, False)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _metrics(output, "vllm")
            self.assertEqual("3.00x larger median" in out.getvalue(), expected)

    def test_native_backend_split_is_labelled_per_token(self):
        output = RequestFuncOutput(success=True, generated_text="a b c d")
        timer = _TokenTimer(output, start=0.0)
        timer.record()
        timer.record(num_tokens=3)
        output.output_len = 4
        self.assertTrue(output.multi_token_chunks)
        self.assertEqual(_metrics(output, "sglang").itl_convention, "per-token")

    def test_only_a_request_without_stop_runs_to_max_tokens(self):
        self.assertTrue(_runs_to_max_tokens({"ignore_eos": True}))
        self.assertFalse(_runs_to_max_tokens({"ignore_eos": False}))
        self.assertFalse(_runs_to_max_tokens({"ignore_eos": True, "stop": ["\n"]}))
        self.assertFalse(
            _runs_to_max_tokens({"ignore_eos": True, "stop_token_ids": [2]})
        )


class _StreamHandler(BaseHTTPRequestHandler):
    """Streams two text chunks, carrying usage only when the server is told to."""

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        chat = self.path.endswith("/chat/completions")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for text in ("a", "b c"):
            choice = {"delta": {"content": text}} if chat else {"text": text}
            data = {"choices": [choice]}
            if self.server.usage:
                data["usage"] = {"completion_tokens": 3}
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, fmt, *args):
        pass


class TestOutputLenExact(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _request(self, func, path, usage, ignore_eos):
        self.server.usage = usage
        args = TrafficArgs(
            backend="vllm", disable_tqdm=True, disable_ignore_eos=not ignore_eos
        )
        request = RequestFuncInput(
            prompt="hi",
            api_url=f"http://127.0.0.1:{self.server.server_port}{path}",
            prompt_len=1,
            output_len=64,
            model="dummy-model",
            lora_name="",
            image_data=None,
            extra_request_body={},
            args=args,
        )
        return asyncio.run(func(request))

    def test_usage_or_ignore_eos_makes_output_len_exact(self):
        for func, path in (
            (async_request_openai_completions, "/v1/completions"),
            (async_request_openai_chat_completions, "/v1/chat/completions"),
        ):
            for usage, ignore_eos, output_len, exact in (
                (True, False, 3, True),
                (False, True, 64, True),
                (False, False, 64, False),
            ):
                with self.subTest(path=path, usage=usage, ignore_eos=ignore_eos):
                    output = self._request(func, path, usage, ignore_eos)
                    self.assertTrue(output.success, output.error)
                    self.assertEqual(output.output_len, output_len)
                    self.assertEqual(output.output_len_exact, exact)


if __name__ == "__main__":
    unittest.main()
