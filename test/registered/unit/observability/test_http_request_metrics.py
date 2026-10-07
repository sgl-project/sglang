from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest
from functools import partial
from unittest import mock

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import sglang.srt.entrypoints.http_server as http_server
from sglang.srt.observability import http_request_metrics
from sglang.srt.observability.http_request_metrics import (
    _get_normalized_fastapi_request_path_for_metrics,
    _get_normalized_http_method_for_metrics,
    add_http_request_metrics_middleware,
    init_http_request_metrics,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase

UNKNOWN_PATH = "/__no_such_route__"


def _make_request(app, path: str, method: str = "GET"):
    from starlette.requests import Request

    return Request(
        {
            "type": "http",
            "app": app,
            "method": method,
            "path": path,
            "root_path": "",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "headers": [],
            "query_string": b"",
        }
    )


class TestGetNormalizedFastapiRequestPathForMetrics(CustomTestCase):
    def test_handled_path_returns_route_path(self):
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/v1/models/{model_id}")
        def get_model(model_id: str):
            return {"model_id": model_id}

        path, is_handled_path = _get_normalized_fastapi_request_path_for_metrics(
            _make_request(app, "/v1/models/test-model")
        )

        self.assertEqual(path, "/v1/models/{model_id}")
        self.assertTrue(is_handled_path)

    def test_matched_route_without_path_collapses_to_single_metric_label(self):
        """A matching route without a template must not expose client paths."""
        from fastapi import FastAPI
        from starlette.routing import Match

        app = FastAPI()
        route = mock.Mock(spec=["matches"])
        route.matches.return_value = (Match.FULL, {})
        app.router.routes.insert(0, route)

        for request_path in ("/scanner/probe-1", "/scanner/probe-2"):
            with self.subTest(request_path=request_path):
                path, is_handled_path = (
                    _get_normalized_fastapi_request_path_for_metrics(
                        _make_request(app, request_path)
                    )
                )
                self.assertEqual(path, "__unhandled__")
                self.assertFalse(is_handled_path)

    def test_partial_match_uses_route_path_for_wrong_method(self):
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/v1/models/{model_id}")
        def get_model(model_id: str):
            return {"model_id": model_id}

        path, is_handled_path = _get_normalized_fastapi_request_path_for_metrics(
            _make_request(app, "/v1/models/test-model", method="POST")
        )

        self.assertEqual(path, "/v1/models/{model_id}")
        self.assertTrue(is_handled_path)

    def test_full_match_takes_priority_over_earlier_partial_match(self):
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/v1/models/{model_id}")
        def get_model(model_id: str):
            return {"model_id": model_id}

        @app.post("/v1/models/special")
        def create_special_model():
            return {}

        path, is_handled_path = _get_normalized_fastapi_request_path_for_metrics(
            _make_request(app, "/v1/models/special", method="POST")
        )

        self.assertEqual(path, "/v1/models/special")
        self.assertTrue(is_handled_path)

    def test_included_routers_preserve_templates_and_match_priority(self):
        """Router wrappers retain labels even without the module-level iterator."""
        from fastapi import APIRouter, FastAPI, routing

        app = FastAPI()
        router = APIRouter()

        @router.get("/models/{model_id}")
        def get_model(model_id: str):
            return {"model_id": model_id}

        @router.post("/models/special")
        def create_special_model():
            return {}

        parent_router = APIRouter(prefix="/service")
        parent_router.include_router(router, prefix="/v1")
        app.include_router(parent_router, prefix="/api")

        @app.post("/api/service/v1/models/direct")
        def create_direct_model():
            return {}

        route_path = "/api/service/v1/models/{model_id}"
        context_iterators = [None]
        if hasattr(routing, "iter_route_contexts"):
            context_iterators.append(routing.iter_route_contexts)
        for context_iterator in context_iterators:
            with (
                self.subTest(module_iterator=context_iterator is not None),
                mock.patch.object(
                    routing, "iter_route_contexts", context_iterator, create=True
                ),
            ):
                for request_path, method, expected_path, handled in (
                    ("/api/service/v1/models/first", "GET", route_path, True),
                    ("/api/service/v1/models/second", "GET", route_path, True),
                    ("/api/service/v1/models/first", "POST", route_path, True),
                    (
                        "/api/service/v1/models/special",
                        "POST",
                        "/api/service/v1/models/special",
                        True,
                    ),
                    (
                        "/api/service/v1/models/direct",
                        "POST",
                        "/api/service/v1/models/direct",
                        True,
                    ),
                    ("/api/service/v1/scanner/probe", "GET", "__unhandled__", False),
                ):
                    with self.subTest(path=request_path, method=method):
                        self.assertEqual(
                            _get_normalized_fastapi_request_path_for_metrics(
                                _make_request(app, request_path, method)
                            ),
                            (expected_path, handled),
                        )


class TestGetNormalizedHttpMethodForMetrics(CustomTestCase):
    def test_standard_methods_keep_their_labels(self):
        for method in (
            "GET",
            "HEAD",
            "POST",
            "PUT",
            "DELETE",
            "CONNECT",
            "OPTIONS",
            "TRACE",
            "PATCH",
        ):
            with self.subTest(method=method):
                self.assertEqual(
                    _get_normalized_http_method_for_metrics(method), method
                )

    def test_arbitrary_methods_share_one_label(self):
        for method in ("SCAN-probe-1", "SCAN-probe-2", "get", ""):
            with self.subTest(method=method):
                self.assertEqual(
                    _get_normalized_http_method_for_metrics(method), "__unknown__"
                )


class TestPrometheusMiddlewareLabels(CustomTestCase):
    def test_request_labels_are_bounded_for_unhandled_paths_and_methods(self):
        from fastapi import APIRouter, FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.testclient import TestClient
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

            router = APIRouter()

            @router.get("/loads/{shard}")
            def get_loads(shard: str):
                return {"shard": shard}

            app.include_router(router, prefix="/v1")

            with TestClient(app) as client:
                self.assertEqual(client.get("/scanner/probe-1").status_code, 404)
                self.assertEqual(client.get("/scanner/probe-2").status_code, 404)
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
                self.assertEqual(client.request("SCANTOKEN1", "/x").status_code, 404)
                self.assertEqual(client.request("SCANTOKEN2", "/x").status_code, 404)
                self.assertEqual(client.get("/v1/loads/first").status_code, 200)
                self.assertEqual(client.get("/v1/loads/second").status_code, 200)
                self.assertEqual(client.post("/v1/loads/first").status_code, 405)
                self.assertEqual(client.get("/metrics/").status_code, 200)

        samples = [sample for metric in registry.collect() for sample in metric.samples]
        request_labels = {
            (sample.labels["endpoint"], sample.labels["method"])
            for sample in samples
            if sample.name == "sglang:http_requests_total"
        }
        self.assertEqual(
            request_labels,
            {
                ("__unhandled__", "GET"),
                ("/v1/models/{model_id}", "POST"),
                ("/v1/models/{model_id}", "OPTIONS"),
                ("/v1/loads/{shard}", "GET"),
                ("/v1/loads/{shard}", "POST"),
                ("__unhandled__", "__unknown__"),
                ("/metrics", "GET"),
            },
        )

        response_labels = {
            (
                sample.labels["endpoint"],
                sample.labels["method"],
                sample.labels["status_code"],
            )
            for sample in samples
            if sample.name == "sglang:http_responses_total"
        }
        self.assertEqual(
            response_labels,
            {
                ("__unhandled__", "GET", "404"),
                ("/v1/models/{model_id}", "POST", "405"),
                ("/v1/models/{model_id}", "OPTIONS", "200"),
                ("/v1/loads/{shard}", "GET", "200"),
                ("/v1/loads/{shard}", "POST", "405"),
                ("__unhandled__", "__unknown__", "404"),
                ("/metrics", "GET", "200"),
            },
        )

        active_labels = {
            (sample.labels["endpoint"], sample.labels["method"])
            for sample in samples
            if sample.name == "sglang:http_requests_active"
        }
        self.assertEqual(active_labels, request_labels)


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
