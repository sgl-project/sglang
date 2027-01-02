import unittest
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from unittest import mock

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import sglang.srt.entrypoints.http_server as http_server
from sglang.srt.observability import http_request_metrics
from sglang.srt.observability.http_request_metrics import (
    _get_normalized_http_method_for_metrics,
    add_http_request_metrics_middleware,
    init_http_request_metrics,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

UNKNOWN_PATH = "/__no_such_route__"


class TestGetNormalizedHttpMethodForMetrics(CustomTestCase):
    def test_standard_methods_keep_their_labels(self):
        for method in "GET HEAD POST PUT DELETE CONNECT OPTIONS TRACE PATCH".split():
            with self.subTest(method=method):
                self.assertEqual(
                    _get_normalized_http_method_for_metrics(method), method
                )

    def test_arbitrary_methods_share_one_label(self):
        for method in ("get", ""):
            with self.subTest(method=method):
                self.assertEqual(
                    _get_normalized_http_method_for_metrics(method), "__unknown__"
                )


class TestPrometheusMiddlewareLabels(CustomTestCase):
    @contextmanager
    def _metrics_client(self):
        from fastapi import APIRouter, FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from prometheus_client import CollectorRegistry, Counter, Gauge, make_asgi_app

        registry = CollectorRegistry()
        app = FastAPI()

        @app.get("/v1/models/{model_id}")
        def get_model(model_id: str):
            return {"model_id": model_id}

        app.mount("/metrics", make_asgi_app(registry=registry))
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
        with (
            mock.patch(
                "prometheus_client.Counter", partial(Counter, registry=registry)
            ),
            mock.patch("prometheus_client.Gauge", partial(Gauge, registry=registry)),
            mock.patch(
                "sglang.srt.observability.http_request_metrics._http_request_metrics",
                None,
            ),
        ):
            init_http_request_metrics()
            add_http_request_metrics_middleware(app)

            # POST has a later full match. Other unsupported methods must
            # keep the first partial match on /v1/loads/{shard}.
            loads = APIRouter()
            loads.add_api_route("/{shard}", lambda: None, methods=["GET"])
            loads.add_api_route("/all", lambda: None, methods=["POST"])
            parent = APIRouter()
            parent.include_router(loads, prefix="/loads")
            app.include_router(parent, prefix="/v1")
            app.add_api_route("/v1/loads/reset", lambda: None, methods=["POST"])

            with TestClient(
                app, root_path="/root", base_url="http://testserver/root/"
            ) as client:
                yield client, registry

    def test_request_labels_are_bounded_for_unhandled_paths_and_methods(self):
        with self._metrics_client() as (client, registry):
            for i in (1, 2):
                method = f"SCANTOKEN{i}"
                self.assertEqual(client.get(f"/scanner/probe-{i}").status_code, 404)
                self.assertEqual(client.request(method, "/x").status_code, 404)
                self.assertEqual(
                    client.request(method, "/v1/loads/all").status_code, 405
                )

        self._assert_metrics(
            registry,
            {
                ("__unhandled__", "GET", "404"): 2,
                ("__unhandled__", "__unknown__", "404"): 2,
                ("/v1/loads/{shard}", "__unknown__", "405"): 2,
            },
        )

    def test_registered_routes_use_their_templates(self):
        with self._metrics_client() as (client, registry):
            self.assertEqual(client.post("/v1/models/test-model").status_code, 405)
            self.assertEqual(
                client.options(
                    "/v1/models/test-model",
                    headers={
                        "Origin": "https://example.com",
                        "Access-Control-Request-Method": "GET",
                    },
                ).status_code,
                200,
            )
            self.assertEqual(client.get("/v1/loads/first").status_code, 200)
            self.assertEqual(client.get("/v1/loads/second").status_code, 200)
            self.assertEqual(client.post("/v1/loads/all").status_code, 200)
            self.assertEqual(client.post("/v1/loads/reset").status_code, 200)
            self.assertEqual(client.get("/metrics/").status_code, 200)

        self._assert_metrics(
            registry,
            {
                ("/v1/models/{model_id}", "POST", "405"): 1,
                ("/v1/models/{model_id}", "OPTIONS", "200"): 1,
                ("/v1/loads/{shard}", "GET", "200"): 2,
                ("/v1/loads/all", "POST", "200"): 1,
                ("/v1/loads/reset", "POST", "200"): 1,
                ("/metrics", "GET", "200"): 1,
            },
        )

    def _assert_metrics(self, registry, expected_responses):
        samples = [sample for metric in registry.collect() for sample in metric.samples]

        def values(name, *labels):
            return {
                tuple(sample.labels[label] for label in labels): sample.value
                for sample in samples
                if sample.name == name
            }

        expected_requests = defaultdict(int)
        for (endpoint, method, _), count in expected_responses.items():
            expected_requests[endpoint, method] += count

        self.assertEqual(
            values("sglang:http_responses_total", "endpoint", "method", "status_code"),
            expected_responses,
        )
        self.assertEqual(
            values("sglang:http_requests_total", "endpoint", "method"),
            expected_requests,
        )
        self.assertEqual(
            values("sglang:http_requests_active", "endpoint", "method"),
            dict.fromkeys(expected_requests, 0),
        )


class TestHttpRequestMetrics(CustomTestCase):
    def test_module_level_app_records_requests(self):
        # Tokenizer workers re-import http_server and serve its module-level app,
        # so the middleware must be on it, while the metrics must wait for
        # init_http_request_metrics().
        self.assertIsNone(http_request_metrics._http_request_metrics)

        http_request_metrics.init_http_request_metrics()
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.addCleanup(reset_context)
        TestClient(http_server.app).get(UNKNOWN_PATH)

        self.assertEqual(
            1.0,
            REGISTRY.get_sample_value(
                "sglang:http_requests_total",
                {"endpoint": "__unhandled__", "method": "GET"},
            ),
        )


if __name__ == "__main__":
    unittest.main()
