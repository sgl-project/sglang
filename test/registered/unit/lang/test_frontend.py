"""Regression tests for the sglang.lang frontend, run against stub backends."""

import contextlib
import copy
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import httpx

import sglang as sgl
from sglang.lang.backend import openai as openai_backend
from sglang.lang.backend.anthropic import Anthropic
from sglang.lang.backend.base_backend import BaseBackend
from sglang.lang.backend.runtime_endpoint import Runtime, RuntimeEndpoint
from sglang.lang.chat_template import get_chat_template
from sglang.lang.interpreter import StreamExecutor
from sglang.lang.ir import SglSamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.utils import http_request

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _SglangServerHandler(BaseHTTPRequestHandler):
    """Serves the routes an SGLang server has; every other route is a 404."""

    def _reply(self, status, payload=None):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload or {}).encode())

    def do_GET(self):  # noqa: N802
        if self.path == "/get_model_info":
            self._reply(200, {"model_path": "stub-model"})
        else:
            self._reply(404)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        self.server.posts.append((self.path, body))
        if self.path in ("/generate", "/start_profile"):
            self._reply(200, {"text": "", "meta_info": {}})
        else:
            self._reply(404)

    def log_message(self, fmt, *args):
        pass


class _StubServerTestCase(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _SglangServerHandler)
        self.server.posts = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"


class TestRuntimeEndpointJoin(_StubServerTestCase):
    def test_concate_and_append_join_appends_the_fork_texts(self):
        """join(mode="concate_and_append") must work against an SGLang server, which
        has no route for merging the forks' KV caches."""

        @sgl.function
        def program(s):
            s += "A"
            forks = s.fork(2)
            forks += lambda i: f"[{i}]"
            forks.join(mode="concate_and_append")

        state = program.run(backend=RuntimeEndpoint(self.base_url))

        self.assertIsNone(state.error())
        self.assertEqual(state.text(), "A[0][1]")


class TestRuntimeStartProfile(_StubServerTestCase):
    def test_profile_options_reach_the_server(self):
        """Runtime.start_profile must take the options Engine.start_profile takes
        (offline_throughput passes them to either backend) and send them on."""
        runtime = Runtime.__new__(Runtime)
        runtime.pid = None
        runtime.endpoint = RuntimeEndpoint(self.base_url)

        runtime.start_profile(num_steps=3, activities=["CPU", "GPU"])

        self.assertEqual(
            self.server.posts,
            [("/start_profile", {"num_steps": 3, "activities": ["CPU", "GPU"]})],
        )


@unittest.skipUnless(shutil.which("openssl"), "needs the openssl CLI for a test CA")
class TestHttpRequestCustomCA(_StubServerTestCase):
    def setUp(self):
        super().setUp()
        cert_dir = tempfile.TemporaryDirectory()
        self.addCleanup(cert_dir.cleanup)
        self.ca_path = os.path.join(cert_dir.name, "cert.pem")
        key_path = os.path.join(cert_dir.name, "key.pem")
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1"]
            + ["-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"]
            + ["-keyout", key_path, "-out", self.ca_path],
            check=True,
            capture_output=True,
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.ca_path, key_path)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.url = f"https://127.0.0.1:{self.server.server_port}/generate"

    def test_streaming_request_trusts_the_given_ca_bundle(self):
        """A server whose certificate is signed by the CA passed as `verify` must be
        reachable for streaming requests, as it is for plain ones."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                res = http_request(
                    self.url, json={}, stream=stream, verify=self.ca_path
                )
                self.assertEqual(res.status_code, 200)


_USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def _sse(chunks):
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return "".join(lines + ["data: [DONE]\n\n"]).encode()


class _FakeTiktoken:
    """Stands in for the encoding tiktoken would download."""

    _mergeable_ranks = {b"7": 7}
    _special_tokens = {"<|endoftext|>": 0}

    def decode(self, token_ids):
        return "7"

    def encode(self, text):
        return [7]


class _OpenAIBackendTestCase(CustomTestCase):
    """Runs the OpenAI backend on the real SDK client over a canned transport."""

    def setUp(self):
        self.bodies = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        is_chat = request.url.path.endswith("/chat/completions")
        base = {"id": "c", "created": 0, "model": body["model"]}
        if body.get("stream"):
            kind = "chat.completion.chunk" if is_chat else "text_completion"
            piece = {"delta": {"content": "7"}} if is_chat else {"text": "7"}
            chunks = [
                {**base, "object": kind, "choices": [{"index": 0, **piece}]},
                {**base, "object": kind, "choices": [], "usage": _USAGE},
            ]
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(chunks)
            )
        if is_chat:
            message = {"role": "assistant", "content": "A: yes"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            kind = "chat.completion"
        else:
            choice = {"index": 0, "text": "7", "finish_reason": "stop"}
            kind = "text_completion"
        return httpx.Response(
            200, json={**base, "object": kind, "choices": [choice], "usage": _USAGE}
        )

    def _backend(self, model_name, is_chat_model):
        fake_tiktoken = SimpleNamespace(encoding_for_model=lambda _: _FakeTiktoken())
        with patch.object(openai_backend, "tiktoken", fake_tiktoken):
            return openai_backend.OpenAI(
                model_name,
                is_chat_model=is_chat_model,
                api_key="test",
                max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(self._handle)),
            )


class TestOpenAIBackendAccounting(_OpenAIBackendTestCase):
    def test_select_adds_to_the_completion_token_total(self):
        """select must add its completion tokens to the running usage, not replace
        the total with the count of its last step."""
        backend = self._backend("gpt-3.5-turbo-instruct", is_chat_model=False)

        @sgl.function
        def program(s):
            s += "q" + sgl.gen("a", max_tokens=4)
            s += sgl.select("c", choices=["yes", "no"])

        program.run(backend=backend, use_thread=False)

        self.assertEqual(len(self.bodies), 2)
        self.assertEqual(backend.token_usage.completion_tokens, 2)

    def test_bound_function_keeps_api_speculative_execution(self):
        """bind() must return a function that still runs with the
        num_api_spec_tokens it was declared with."""
        backend = self._backend("gpt-4", is_chat_model=True)

        @sgl.function(num_api_spec_tokens=8)
        def program(s, question):
            s += sgl.user(question)
            s += sgl.assistant("A: " + sgl.gen("v", stop="\n"))

        state = program.bind(question="q").run(backend=backend, use_thread=False)

        self.assertEqual(state["v"], "yes")


class _FakeAnthropicMessages:
    """Records what each call was sent and answers "hi"."""

    def __init__(self):
        self.calls = []

    def _record(self, system, messages):
        self.calls.append({"system": system, "messages": copy.deepcopy(messages)})

    def create(self, *, model, system, messages, **kwargs):
        self._record(system, messages)
        return SimpleNamespace(content=[SimpleNamespace(text="hi")])

    @contextlib.contextmanager
    def stream(self, *, model, system, messages, **kwargs):
        self._record(system, messages)
        yield SimpleNamespace(text_stream=iter(["h", "i"]))


class TestAnthropicBackendSystemMessage(CustomTestCase):
    """The system prompt must stay in the program's chat history, so every turn of
    a conversation is sent with it and state.messages() still shows it."""

    SYSTEM = {"role": "system", "content": "be brief"}

    def setUp(self):
        self.backend = Anthropic("claude-test", api_key="test")
        self.backend.client = SimpleNamespace(messages=_FakeAnthropicMessages())
        self.calls = self.backend.client.messages.calls

    def test_every_turn_is_sent_with_the_system_prompt(self):
        @sgl.function
        def program(s):
            s += sgl.system(self.SYSTEM["content"])
            s += sgl.user("q1")
            s += sgl.assistant(sgl.gen("a1"))
            s += sgl.user("q2")
            s += sgl.assistant(sgl.gen("a2"))

        state = program.run(backend=self.backend, use_thread=False)

        self.assertEqual([call["system"] for call in self.calls], ["be brief"] * 2)
        self.assertEqual(
            [m["role"] for m in self.calls[1]["messages"]],
            ["user", "assistant", "user"],
        )
        self.assertEqual(state.messages()[0], self.SYSTEM)

    def test_streaming_keeps_the_system_prompt(self):
        executor = StreamExecutor(
            self.backend, {}, SglSamplingParams(), None, stream=False, use_thread=False
        )
        executor.submit(sgl.system(self.SYSTEM["content"]))
        executor.submit(sgl.user("q"))

        pieces = self.backend.generate_stream(
            executor, sampling_params=SglSamplingParams(max_new_tokens=4)
        )

        self.assertEqual("".join(text for text, _ in pieces), "hi")
        self.assertEqual(self.calls[0]["system"], "be brief")
        self.assertEqual(executor.messages()[0], self.SYSTEM)


class _PrefixCacheBackend(BaseBackend):
    """Completion backend that records the prefixes run_batch asks to cache."""

    def __init__(self):
        super().__init__()
        self.chat_template = get_chat_template("default")
        self.cached_prefixes = []

    def get_chat_template(self):
        return self.chat_template

    def cache_prefix(self, prefix_str):
        self.cached_prefixes.append(prefix_str)

    def generate(self, s, sampling_params):
        return "ok", {}


class TestRunBatchPrefixTracing(CustomTestCase):
    """run_batch traces the program with valueless arguments to find a common
    prefix; a program the trace cannot follow must still run."""

    # Longer than the 64 characters below which a prefix is not worth caching.
    INTRO = "You are a careful assistant. " + "Read the question, then answer it.\n" * 2
    STYLES = {"short": "Answer briefly.\n", "long": "Answer in detail.\n"}

    def _run_batch(self, program, batch):
        backend = _PrefixCacheBackend()
        states = program.run_batch(batch, backend=backend, num_threads=1)
        return backend, [state.text() for state in states]

    def test_dict_lookup_keyed_by_argument(self):
        @sgl.function
        def program(s, style, question):
            s += self.INTRO
            s += self.STYLES[style] + "Q: " + question + "\nA: " + sgl.gen("a")

        backend, texts = self._run_batch(
            program,
            [
                {"style": "short", "question": "1+1?"},
                {"style": "long", "question": "2+2?"},
            ],
        )
        self.assertEqual(
            texts,
            [
                self.INTRO + "Answer briefly.\nQ: 1+1?\nA: ok",
                self.INTRO + "Answer in detail.\nQ: 2+2?\nA: ok",
            ],
        )
        # The constant text before the failing statement is still pre-cached.
        self.assertEqual(backend.cached_prefixes, [self.INTRO])

    def test_arithmetic_on_argument(self):
        @sgl.function
        def program(s, index, question):
            s += self.INTRO
            s += "Question " + str(index + 1) + ": " + question + "\nA: " + sgl.gen("a")

        backend, texts = self._run_batch(
            program,
            [{"index": 0, "question": "1+1?"}, {"index": 1, "question": "2+2?"}],
        )
        self.assertEqual(
            texts,
            [
                self.INTRO + "Question 1: 1+1?\nA: ok",
                self.INTRO + "Question 2: 2+2?\nA: ok",
            ],
        )
        self.assertEqual(backend.cached_prefixes, [self.INTRO])


if __name__ == "__main__":
    unittest.main()
