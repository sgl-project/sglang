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
from sglang.lang.backend.runtime_endpoint import Runtime, RuntimeEndpoint
from sglang.lang.choices import (
    ChoicesDecision,
    ChoicesSamplingMethod,
    greedy_token_selection,
    token_length_normalized,
    unconditional_likelihood_normalized,
)
from sglang.lang.interpreter import StreamExecutor
from sglang.lang.ir import SglSamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.utils import http_request

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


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
        and send them on."""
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


class _CapturingChoicesMethod(ChoicesSamplingMethod):
    def __init__(self, requires_unconditional_logprobs=False):
        self._requires_unconditional_logprobs = requires_unconditional_logprobs
        self.kwargs = None

    @property
    def requires_unconditional_logprobs(self):
        return self._requires_unconditional_logprobs

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return ChoicesDecision(decision=kwargs["choices"][0], meta_info=kwargs)


class _FakeSelectEndpoint(RuntimeEndpoint):
    def __init__(
        self,
        tokenizations,
        conditional_logprobs,
        unconditional_logprobs=None,
        token_texts=None,
    ):
        self.tokenizations = tokenizations
        self.conditional_logprobs = conditional_logprobs
        self.unconditional_logprobs = unconditional_logprobs or {}
        self.token_texts = token_texts or {}
        self.requests = []

    def _response_for_ids(self, token_ids, logprob_start_len, logprobs):
        if not isinstance(logprob_start_len, int) or logprob_start_len < 0:
            entries = []
        else:
            entries = [
                [
                    None if pos == logprob_start_len else logprobs.get(token_id, -1.0),
                    token_id,
                    self.token_texts.get(token_id, f"<{token_id}>"),
                ]
                for pos, token_id in enumerate(token_ids)
                if pos >= logprob_start_len
            ]
        return {
            "meta_info": {
                "input_token_logprobs": entries,
                "output_token_logprobs": [],
            }
        }

    def _generate_http_request(self, s, data):
        self.requests.append(data)
        if isinstance(data.get("text"), str):
            return {
                "meta_info": {
                    "prompt_tokens": len(self.tokenizations[data["text"]]),
                }
            }
        if "input_ids" in data:
            return [
                self._response_for_ids(
                    token_ids,
                    data.get("logprob_start_len"),
                    self.unconditional_logprobs,
                )
                for token_ids in data["input_ids"]
            ]
        return [
            self._response_for_ids(
                self.tokenizations[text],
                data.get("logprob_start_len"),
                self.conditional_logprobs,
            )
            for text in data["text"]
        ]


class TestRuntimeEndpointSelect(CustomTestCase):
    def test_select_scores_only_choice_tokens(self):
        prompt = "Here is red red"
        prompt_ids = [10, 11, 12, 12]
        choices = [" yes", " no idea"]
        endpoint = _FakeSelectEndpoint(
            tokenizations={
                prompt: prompt_ids,
                prompt + choices[0]: prompt_ids + [20, 21],
                prompt + choices[1]: prompt_ids + [30, 31],
            },
            conditional_logprobs={12: -6.0, 20: -1.0, 21: -0.05, 30: -2.0, 31: -0.05},
            token_texts={12: " red"},
        )
        executor = SimpleNamespace(text_=prompt, images_=[])

        decision = endpoint.select(
            executor,
            choices=choices,
            temperature=0,
            choices_method=token_length_normalized,
        )

        self.assertEqual(decision.decision, choices[0])
        self.assertEqual(
            decision.meta_info["normalized_prompt_logprobs"],
            [-0.525, -1.025],
        )
        self.assertEqual(
            [
                [entry[1] for entry in entries]
                for entries in decision.meta_info["input_token_logprobs"]
            ],
            [[20, 21], [30, 31]],
        )
        self.assertEqual(
            endpoint.requests[1]["text"],
            [prompt] + [prompt + choice for choice in choices],
        )

    def test_select_unconditional_logprobs_use_choice_ids(self):
        prompt = "Q:"
        prompt_ids = [1, 2]
        choices = [" yes", " no idea"]
        endpoint = _FakeSelectEndpoint(
            tokenizations={
                prompt: prompt_ids,
                prompt + choices[0]: prompt_ids + [10, 11],
                prompt + choices[1]: prompt_ids + [20, 21, 22],
            },
            conditional_logprobs={
                10: -1.0,
                11: -1.0,
                20: -2.0,
                21: -0.05,
                22: -0.05,
            },
            unconditional_logprobs={
                10: -0.5,
                11: -1.5,
                20: -1.0,
                21: -0.05,
                22: -0.4,
            },
        )
        executor = SimpleNamespace(text_=prompt, images_=[])

        decision = endpoint.select(
            executor,
            choices=choices,
            temperature=0,
            choices_method=unconditional_likelihood_normalized,
        )

        self.assertEqual(decision.decision, choices[0])
        self.assertAlmostEqual(
            decision.meta_info["normalized_unconditional_prompt_logprobs"][0],
            -0.25,
        )
        self.assertAlmostEqual(
            decision.meta_info["normalized_unconditional_prompt_logprobs"][1],
            -0.55,
        )
        self.assertEqual(endpoint.requests[2]["input_ids"], [[10, 11], [20, 21, 22]])
        self.assertEqual(endpoint.requests[2]["logprob_start_len"], 0)

    def test_select_widens_window_for_token_healing(self):
        prompt = "prefix"
        prompt_ids = [1, 2, 3, 4]
        choices = ["?", "ing"]
        endpoint = _FakeSelectEndpoint(
            tokenizations={
                prompt: prompt_ids,
                prompt + choices[0]: [1, 2, 3, 41],
                prompt + choices[1]: [1, 2, 52, 53],
            },
            conditional_logprobs={41: -0.4, 52: -0.2, 53: -0.1},
        )
        method = _CapturingChoicesMethod()
        executor = SimpleNamespace(text_=prompt, images_=[])

        endpoint.select(
            executor,
            choices=choices,
            temperature=0,
            choices_method=method,
        )

        self.assertEqual(
            [request["logprob_start_len"] for request in endpoint.requests[1:]],
            [2, 0],
        )
        self.assertEqual(
            [
                [entry[1] for entry in entries]
                for entries in method.kwargs["input_token_logprobs"]
            ],
            [[41], [52, 53]],
        )
        self.assertEqual(
            [
                entry[0]
                for entries in method.kwargs["input_token_logprobs"]
                for entry in entries
            ],
            [-0.4, -0.2, -0.1],
        )

    def test_select_handles_empty_choice_and_zero_logprob(self):
        prompt = "Q"
        prompt_ids = [1]
        choices = ["", " x", " y"]
        endpoint = _FakeSelectEndpoint(
            tokenizations={
                prompt: prompt_ids,
                prompt + choices[0]: prompt_ids,
                prompt + choices[1]: prompt_ids + [10],
                prompt + choices[2]: prompt_ids + [20],
            },
            conditional_logprobs={10: 0.0, 20: -1.0},
        )
        executor = SimpleNamespace(text_=prompt, images_=[])

        decision = endpoint.select(
            executor,
            choices=choices,
            temperature=0,
            choices_method=token_length_normalized,
        )

        self.assertEqual(decision.decision, choices[1])
        self.assertEqual(
            decision.meta_info["normalized_prompt_logprobs"],
            [float("-inf"), 0.0, -1.0],
        )
        self.assertEqual(decision.meta_info["input_token_logprobs"][0], [])
        greedy_decision = greedy_token_selection(
            choices=choices,
            normalized_prompt_logprobs=decision.meta_info["normalized_prompt_logprobs"],
            input_token_logprobs=decision.meta_info["input_token_logprobs"],
            output_token_logprobs=decision.meta_info["output_token_logprobs"],
        )
        self.assertEqual(greedy_decision.decision, choices[1])


if __name__ == "__main__":
    unittest.main()
