"""The `/generate` schema gate (`entrypoints/api_contract.py`): the typed media
contract that replaced the raw_json passthrough, checked without a server, and
where the route applies it. Also how `serve_generate_request` writes a stream,
and the typed `options` check on the Ollama routes."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.utils.json_response import dumps_json
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGenerateContract(CustomTestCase):
    def test_unknown_media_hint_is_rejected(self):
        """A hint the schema does not name used to be silently dropped."""
        error = generate_contract_error(
            {
                "text": "hi",
                "image_data": {"url": "u", "max_dynamic_patc": 4},
            }  # codespell:ignore patc
        )
        self.assertIsNotNone(error)
        self.assertIn("unknown field", error)

    def test_preprocessed_inputs_are_not_an_http_shape(self):
        """processor_output / precomputed_embedding carry tensors: Engine-only."""
        error = generate_contract_error(
            {"input_ids": [1, 2], "image_data": [{"format": "processor_output"}]}
        )
        self.assertIsNotNone(error)

    def test_mixed_list_shapes_are_rejected(self):
        error = generate_contract_error({"text": "hi", "image_data": ["a", ["b"]]})
        self.assertIsNotNone(error)

    def test_sampling_params_follow_the_schema(self):
        self.assertIsNone(
            generate_contract_error(
                {"text": "hi", "sampling_params": {"beam_width": 2, "n": 2}}
            )
        )
        bad = {"temperatur": 1}  # codespell:ignore temperatur
        error = generate_contract_error({"text": "hi", "sampling_params": bad})
        self.assertIsNotNone(error)
        self.assertIn("unknown field", error)


class TestAbortRoute(CustomTestCase):
    def test_exact_cleanup_is_internal_only(self):
        app = FastAPI()
        app.add_api_route("/abort_request", http_server.abort_request, methods=["POST"])
        schema = app.openapi()
        body = schema["paths"]["/abort_request"]["post"]["requestBody"]
        ref = body["content"]["application/json"]["schema"]["$ref"]
        fields = schema["components"]["schemas"][ref.split("/")[-1]]["properties"]
        self.assertEqual(set(fields), {"rid", "abort_all"})

        manager = Mock()
        state = SimpleNamespace(tokenizer_manager=manager)
        with (
            patch.object(http_server, "_global_state", state),
            TestClient(app) as client,
        ):
            response = client.post(
                "/abort_request", json={"rid": "job", "exact_match": True}
            )
            self.assertEqual(response.status_code, 422)
            manager.abort_request.assert_not_called()
            response = client.post("/abort_request", json={"rid": "job"})
            self.assertEqual(response.status_code, 200)
            manager.abort_request.assert_called_once_with(rid="job", abort_all=False)
            response = client.post("/abort_request", json={"abort_all": True})
            self.assertEqual(response.status_code, 200)
            manager.abort_request.assert_called_with(rid="", abort_all=True)


class TestGenerateRouteGate(CustomTestCase):
    def test_route_checks_the_contract_and_serve_does_not(self):
        """`/generate` refuses a contract violation before serving it;
        `serve_generate_request`, which routes with their own parser call,
        serves it without decoding and checking the body again."""
        served = []

        class FakeTokenizerManager:
            async def generate_request(self, obj, request):
                served.append(obj)
                yield {"text": "ok"}

        bad = {"temperatur": 1}  # codespell:ignore temperatur
        body = {"text": "hi", "sampling_params": bad}

        async def admitted(request: Request):
            obj = GenerateReqInput(**(await request.json()))
            return await http_server.serve_generate_request(obj, request)

        app = FastAPI()
        app.add_api_route("/generate", http_server.generate_request, methods=["POST"])
        app.add_api_route("/admitted", admitted, methods=["POST"])
        prior_state = http_server.get_global_state()
        http_server.set_global_state(
            SimpleNamespace(tokenizer_manager=FakeTokenizerManager())
        )
        try:
            client = TestClient(app)
            response = client.post("/generate", json=body)
            self.assertEqual(response.status_code, 400)
            self.assertIn("unknown field", response.json()["error"])
            self.assertEqual(served, [])

            response = client.post("/admitted", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"text": "ok"})
            self.assertEqual(len(served), 1)
        finally:
            http_server._global_state = prior_state

    def test_route_drops_the_parsed_body_before_serving(self):
        """The stream holds `request` to the end; its cached body must not
        keep the prompt list alive."""
        cached = []

        class FakeTokenizerManager:
            async def generate_request(self, obj, request):
                cached.append("_json" in request.__dict__)
                yield {"text": "ok"}

        app = FastAPI()
        app.add_api_route("/generate", http_server.generate_request, methods=["POST"])
        prior_state = http_server.get_global_state()
        http_server.set_global_state(
            SimpleNamespace(tokenizer_manager=FakeTokenizerManager())
        )
        try:
            response = TestClient(app).post("/generate", json={"input_ids": [1, 2]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(cached, [False])
        finally:
            http_server._global_state = prior_state


class TestOllamaOptionsGate(CustomTestCase):
    def test_ollama_routes_refuse_wrong_typed_options(self):
        """A fractional `num_predict` on `/api/chat` or `/api/generate` used to
        reach the scheduler as `max_new_tokens` and stop the server."""
        served = []

        class FakeTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2]

        class FakeTokenizerManager:
            served_model_name = "m"
            tokenizer = FakeTokenizer()

            async def generate_request(self, obj, request):
                served.append(obj)
                yield {"text": "ok", "meta_info": {}}

        bodies = {
            "/api/chat": {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            },
            "/api/generate": {"model": "m", "prompt": "hi"},
        }
        app = FastAPI()
        app.add_api_route("/api/chat", http_server.ollama_chat, methods=["POST"])
        app.add_api_route(
            "/api/generate", http_server.ollama_generate, methods=["POST"]
        )
        app.state.ollama_serving = OllamaServing(FakeTokenizerManager())
        client = TestClient(app, raise_server_exceptions=False)
        for route, body in bodies.items():
            with self.subTest(route=route):
                served.clear()
                body = {**body, "stream": False}
                response = client.post(
                    route, json={**body, "options": {"num_predict": 0.5}}
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("expected i64", response.text)
                self.assertEqual(served, [])

                # Keys the schema does not name are still ignored.
                options = {"num_predict": 8, "stop": ["a"], "num_ctx": 4096}
                response = client.post(route, json={**body, "options": options})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    served[0].sampling_params, {"max_new_tokens": 8, "stop": ["a"]}
                )

        # Initialization skips generation but still validates options.
        for prompt, stream in (("", False), ("   ", True)):
            with self.subTest(prompt=prompt, stream=stream):
                served.clear()
                body = {"model": "m", "prompt": prompt, "stream": stream}
                response = client.post(
                    "/api/generate", json={**body, "options": {"num_predict": 8}}
                )
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["done"])

                response = client.post(
                    "/api/generate", json={**body, "options": {"num_predict": 0.5}}
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("expected i64", response.text)

                # This JSON integer overflows when decoded as a float.
                response = client.post(
                    "/api/generate", json={**body, "options": {"temperature": 10**309}}
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(served, [])


class TestGenerateStreamWrites(CustomTestCase):
    def test_last_event_of_a_single_request_carries_done(self):
        """A client may stop reading at a request's finishing event, so a single
        request's last event, and an error event, are written with [DONE]."""

        def out(text, finish_reason=None):
            return {"text": text, "meta_info": {"finish_reason": finish_reason}}

        def event(item):
            return b"data: " + dumps_json(item) + b"\n\n"

        done = b"data: [DONE]\n\n"
        token = out("a")
        finish = out("ab", {"type": "stop", "matched": 2})
        abort = out("a", {"type": "abort", "message": "aborted"})
        error = {
            "error": {
                "message": "bad",
                "type": "invalid_request_error",
                "code": 400,
                "retryable": False,
            }
        }

        class Request:
            headers = {}

            def __init__(self, disconnected):
                self.disconnected = disconnected

            async def is_disconnected(self):
                return self.disconnected

        class TokenizerManager:
            def __init__(self, outs, normalize):
                self.outs = outs
                self.normalize = normalize

            async def generate_request(self, obj, request):
                if self.normalize:
                    obj.normalize_batch_and_arguments()
                for item in self.outs:
                    if isinstance(item, Exception):
                        raise item
                    yield item

            def create_abort_task(self, obj):
                return None

        async def writes(obj, outs, normalize=True, disconnected=False):
            http_server.set_global_state(
                SimpleNamespace(tokenizer_manager=TokenizerManager(outs, normalize))
            )
            response = await http_server.serve_generate_request(
                obj, Request(disconnected)
            )
            sent = []

            async def send(message):
                if message.get("body"):
                    sent.append(message["body"])

            await response.stream_response(send)
            return sent

        single = {"text": "hi", "stream": True}
        batch = {"text": ["hi", "yo"], "stream": True}
        n2 = {"text": "hi", "stream": True, "sampling_params": {"n": 2}}
        cases = [
            (
                "single",
                single,
                [token, token, finish],
                {},
                [event(token), event(token), event(finish) + done],
            ),
            ("abort", single, [token, abort], {}, [event(token), event(abort) + done]),
            (
                "batch",
                batch,
                [token, finish, finish],
                {},
                [event(token), event(finish), event(finish), done],
            ),
            ("n > 1", n2, [finish, finish], {}, [event(finish), event(finish), done]),
            # A tokenizer manager that normalizes a copy leaves is_single unset.
            (
                "unnormalized",
                single,
                [finish],
                {"normalize": False},
                [event(finish), done],
            ),
            (
                "error",
                single,
                [token, ValueError("bad")],
                {},
                [event(token), event(error) + done],
            ),
            (
                "disconnect",
                single,
                [token, ValueError("disconnected")],
                {"disconnected": True},
                [event(token)],
            ),
        ]
        prior_state = http_server.get_global_state()
        try:
            for name, body, outs, kwargs, expected in cases:
                with self.subTest(name):
                    obj = GenerateReqInput(**body)
                    self.assertEqual(asyncio.run(writes(obj, outs, **kwargs)), expected)
        finally:
            http_server._global_state = prior_state


if __name__ == "__main__":
    unittest.main()
