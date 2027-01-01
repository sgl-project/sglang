"""The `/generate` schema gate (`entrypoints/api_contract.py`): the typed media
contract that replaced the raw_json passthrough, checked without a server, and
where the route applies it. Also how `serve_generate_request` writes a stream,
and how `finish_reason_str` projects the native finish_reason to the /v1 shape."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.api_contract import generate_contract_error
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


class TestGenerateFinishReasonStr(CustomTestCase):
    """`finish_reason_str=True` returns the /v1-shape finish_reason.

    `/generate` serializes the native finish object into
    `meta_info.finish_reason` ({"type": "length", "length": 16,
    "ignored_stop": null}), while the /v1/* endpoints answer with the type
    string ("stop"/"length"). A request that opts in gets the /v1 shape from
    the native endpoint, with the object preserved verbatim under
    `meta_info.finish_reason_detail`; the default is untouched."""

    LENGTH = {"type": "length", "length": 16, "ignored_stop": None}

    @staticmethod
    def _finish_doc(body, outs):
        """Run `serve_generate_request` over fake outputs; return the
        (parsed) non-streaming response document."""

        class TokenizerManager:
            async def generate_request(self, obj, request):
                for item in outs:
                    yield item

        class Request:
            headers = {}

            async def is_disconnected(self):
                return False

        async def run():
            response = await http_server.serve_generate_request(
                GenerateReqInput(**body), Request()
            )
            return response.body

        prior_state = http_server.get_global_state()
        try:
            http_server.set_global_state(
                SimpleNamespace(tokenizer_manager=TokenizerManager())
            )
            return json.loads(asyncio.run(run()))
        finally:
            http_server._global_state = prior_state

    @staticmethod
    def _stream_bytes(body, outs):
        """Run `serve_generate_request` in streaming mode over fake outputs;
        return the concatenated SSE bytes."""

        class TokenizerManager:
            async def generate_request(self, obj, request):
                obj.normalize_batch_and_arguments()
                for item in outs:
                    yield item

            def create_abort_task(self, obj):
                return None

        class Request:
            headers = {}

            async def is_disconnected(self):
                return False

        async def writes():
            response = await http_server.serve_generate_request(
                GenerateReqInput(**body), Request()
            )
            sent = []

            async def send(message):
                if message.get("body"):
                    sent.append(message["body"])

            await response.stream_response(send)
            return sent

        prior_state = http_server.get_global_state()
        try:
            http_server.set_global_state(
                SimpleNamespace(tokenizer_manager=TokenizerManager())
            )
            return b"".join(asyncio.run(writes()))
        finally:
            http_server._global_state = prior_state

    def test_flag_projects_to_the_v1_shape(self):
        body = {"text": "hi", "finish_reason_str": True}
        doc = self._finish_doc(
            body,
            [{"text": "ok", "meta_info": {"id": "r", "finish_reason": self.LENGTH}}],
        )
        self.assertEqual(doc["meta_info"]["finish_reason"], "length")
        self.assertEqual(doc["meta_info"]["finish_reason_detail"], self.LENGTH)

    def test_default_keeps_the_native_object(self):
        body = {"text": "hi"}
        doc = self._finish_doc(
            body,
            [{"text": "ok", "meta_info": {"id": "r", "finish_reason": self.LENGTH}}],
        )
        self.assertEqual(doc["meta_info"]["finish_reason"], self.LENGTH)
        self.assertNotIn("finish_reason_detail", doc["meta_info"])

    def test_batch_rows_are_projected_individually(self):
        rows = [
            {"text": "a", "meta_info": {"id": "r0", "finish_reason": self.LENGTH}},
            {
                "text": "b",
                "meta_info": {
                    "id": "r1",
                    "finish_reason": {"type": "stop", "matched": 2},
                },
            },
        ]
        doc = self._finish_doc({"text": ["a", "b"], "finish_reason_str": True}, [rows])
        self.assertEqual(doc[0]["meta_info"]["finish_reason"], "length")
        self.assertEqual(doc[1]["meta_info"]["finish_reason"], "stop")
        self.assertEqual(doc[1]["meta_info"]["finish_reason_detail"]["matched"], 2)

    def test_stream_chunks_are_projected(self):
        """Interim null chunks pass through untouched; the finishing chunk
        projects to its type string with the object preserved verbatim, and
        the single-request [DONE] ride-along keys off the projected (non-null)
        value. Covers length and abort -- a streamed abort is a yielded dict,
        not a raise, so it projects to "abort" like any other finish object."""

        def out(text, finish_reason=None):
            return {"text": text, "meta_info": {"finish_reason": finish_reason}}

        def event(item):
            return b"data: " + dumps_json(item) + b"\n\n"

        token = out("a")
        for finish_obj, type_str in [
            (self.LENGTH, "length"),
            ({"type": "abort", "message": "aborted"}, "abort"),
        ]:
            with self.subTest(type_str):
                expected_finish = out("ab", type_str)
                expected_finish["meta_info"]["finish_reason_detail"] = finish_obj
                baked = self._stream_bytes(
                    {"text": "hi", "stream": True, "finish_reason_str": True},
                    [token, out("ab", finish_obj)],
                )
                # Byte-exact: interim null untouched, finish projected, [DONE]
                # ride-along on the finishing event.
                self.assertEqual(
                    baked,
                    event(token) + event(expected_finish) + b"data: [DONE]\n\n",
                )

    def test_the_route_serves_and_the_contract_gate_admits_the_field(self):
        """The field must reach `serve_generate_request` through the real
        route (contract gate + dataclass decode), not just via direct
        construction; and the subset-schema gate must keep admitting it
        (unknown top-level fields are ignored today; a future strict DENY
        would 400 this flag and show up here)."""
        self.assertIsNone(
            generate_contract_error({"text": "hi", "finish_reason_str": True})
        )

        length = self.LENGTH
        served = []

        class FakeTokenizerManager:
            async def generate_request(self, obj, request):
                served.append(obj)
                yield {
                    "text": "ok",
                    "meta_info": {"finish_reason": length},
                }

        app = FastAPI()
        app.add_api_route("/generate", http_server.generate_request, methods=["POST"])
        prior_state = http_server.get_global_state()
        http_server.set_global_state(
            SimpleNamespace(tokenizer_manager=FakeTokenizerManager())
        )
        try:
            response = TestClient(app).post(
                "/generate", json={"text": "hi", "finish_reason_str": True}
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(served[0].finish_reason_str)
            self.assertEqual(response.json()["meta_info"]["finish_reason"], "length")
            self.assertEqual(
                response.json()["meta_info"]["finish_reason_detail"], self.LENGTH
            )
        finally:
            http_server._global_state = prior_state

    def test_projection_leaves_the_source_output_untouched(self):
        """The tokenizer manager schedules `write_record(obj, out)` on the same
        `out` it yields, so the projection must not mutate that dict in place --
        otherwise `--export-metrics-to-file` would record the projected shape and
        the extra finish_reason_detail key for opted-in requests only."""
        source = {
            "text": "ok",
            "meta_info": {"id": "r", "finish_reason": dict(self.LENGTH)},
        }
        original_meta = source["meta_info"]
        projected = http_server._project_finish_reason_str(source)
        self.assertEqual(projected["meta_info"]["finish_reason"], "length")
        self.assertEqual(projected["meta_info"]["finish_reason_detail"], self.LENGTH)
        # The source object the metrics exporter reads is unchanged.
        self.assertIs(source["meta_info"], original_meta)
        self.assertEqual(source["meta_info"]["finish_reason"], self.LENGTH)
        self.assertNotIn("finish_reason_detail", source["meta_info"])
        self.assertIsNot(projected, source)
        self.assertIsNot(projected["meta_info"], source["meta_info"])

    def test_projection_leaves_batch_source_rows_untouched(self):
        stop = {"type": "stop", "matched": 2}
        rows = [
            {"text": "a", "meta_info": {"finish_reason": dict(self.LENGTH)}},
            {"text": "b", "meta_info": {"finish_reason": dict(stop)}},
        ]
        projected = http_server._project_finish_reason_str(rows)
        self.assertEqual(projected[0]["meta_info"]["finish_reason"], "length")
        self.assertEqual(projected[1]["meta_info"]["finish_reason"], "stop")
        self.assertEqual(rows[0]["meta_info"]["finish_reason"], self.LENGTH)
        self.assertEqual(rows[1]["meta_info"]["finish_reason"], stop)
        self.assertNotIn("finish_reason_detail", rows[0]["meta_info"])
        self.assertIsNot(projected, rows)

    def test_metrics_export_sees_the_native_finish_reason(self):
        """Seam-level regression for the review flag: the tokenizer manager
        schedules write_record(obj, out) on the same `out` it yields
        (tokenizer_manager.py:3308-3322). The projection must leave that dict
        native so --export-metrics-to-file records the object, not the string."""
        source = {
            "text": "ok",
            "meta_info": {"id": "r", "finish_reason": dict(self.LENGTH)},
        }
        recorded = {}

        async def write_record(obj, out):
            recorded.update(out["meta_info"])

        class TokenizerManager:
            async def generate_request(self, obj, request):
                asyncio.create_task(write_record(obj, source))
                yield source

        class Request:
            headers = {}

            async def is_disconnected(self):
                return False

        async def run():
            resp = await http_server.serve_generate_request(
                GenerateReqInput(**{"text": "hi", "finish_reason_str": True}),
                Request(),
            )
            await asyncio.sleep(0)  # let the scheduled write_record task run
            return resp.body

        prior_state = http_server.get_global_state()
        try:
            http_server.set_global_state(
                SimpleNamespace(tokenizer_manager=TokenizerManager())
            )
            doc = json.loads(asyncio.run(run()))
        finally:
            http_server._global_state = prior_state
        self.assertEqual(doc["meta_info"]["finish_reason"], "length")
        self.assertEqual(doc["meta_info"]["finish_reason_detail"], self.LENGTH)
        self.assertEqual(recorded["finish_reason"], self.LENGTH)
        self.assertNotIn("finish_reason_detail", recorded)

    def test_projection_is_idempotent_and_type_missing_safe(self):
        already = {
            "meta_info": {
                "finish_reason": "length",
                "finish_reason_detail": dict(self.LENGTH),
            }
        }
        self.assertIs(http_server._project_finish_reason_str(already), already)
        no_type = {"meta_info": {"finish_reason": {"length": 16}}}
        out = http_server._project_finish_reason_str(no_type)
        self.assertIsNone(out["meta_info"]["finish_reason"])
        self.assertEqual(out["meta_info"]["finish_reason_detail"], {"length": 16})
        self.assertEqual(no_type["meta_info"]["finish_reason"], {"length": 16})


if __name__ == "__main__":
    unittest.main()
