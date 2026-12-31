import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.disaggregation.encoder import http_server as encoder_http
from sglang.srt.disaggregation.encoder.receiver import EncoderBootstrapServer
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.engine_info_bootstrap_server import (
    EngineInfoBootstrapServer,
)
from sglang.srt.entrypoints.http_server import app
from sglang.srt.model_executor.model_runner_components.remote_instance_weight_transporter import (
    RemoteInstanceWeightTransporter,
)
from sglang.srt.runtime_context import get_context, get_parallel, get_server_args
from sglang.srt.utils.auth import AUTH_LEVELS, _iter_leaf_routes, undeclared_routes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Declared routes neither imported app has: the dumper's (registered under
# DUMPER_SERVER_PORT=reuse), the metrics mount (added at launch) and the Rust
# server's routes under it, and the Rust server's relay.
SERVED_ELSEWHERE = {
    "/dumper/{method}",
    "/metrics",
    "/metrics/",
    "/metrics/{path:path}",
    "/internal/peer",
}

# Routes only the diffusion server serves; its app needs the diffusion extra, so
# python/sglang/multimodal_gen/test/unit/test_http_server_auth.py checks that
# app declares every route it serves.
SERVED_BY_DIFFUSION = {
    "/get_weights_checksum",
    "/liveness",
    "/models",
    "/openpi/policy",
    "/rollout/generate",
    "/stats",
    "/update_weights_from_tensor_checker",
    "/v1/actions/generations",
    "/v1/actions/metadata",
    "/v1/actions/realtime",
    "/v1/actions/sessions/{session_id:path}",
    "/v1/images/edits",
    "/v1/images/generations",
    "/v1/images/{image_id}/content",
    "/v1/list_loras",
    "/v1/merge_lora_weights",
    "/v1/meshes",
    "/v1/meshes/{mesh_id}",
    "/v1/meshes/{mesh_id}/content",
    "/v1/model_info",
    "/v1/realtime_video/generate",
    "/v1/set_lora",
    "/v1/unmerge_lora_weights",
    "/v1/videos",
    "/v1/videos/{video_id}",
    "/v1/videos/{video_id}/content",
}


class TestAuthLevels(CustomTestCase):
    """An undeclared route is NORMAL at runtime, so sglang's own must be declared."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.disaggregation.encoder.http_server import app as encoder_app

        with patch("threading.Thread.start"):
            engine = EngineInfoBootstrapServer("127.0.0.1", 0)
            encoder = EncoderBootstrapServer("127.0.0.1", 0, health_check_interval=0)
        cls.apps = (app, encoder_app, engine.app, encoder.app)

    def test_every_route_declares_its_level(self):
        for served in self.apps:
            self.assertEqual(undeclared_routes(served), [])

    def test_every_declared_route_is_served(self):
        served = {
            prefix + route.path
            for served_app in self.apps
            for prefix, route in _iter_leaf_routes(served_app.routes)
        }
        self.assertLessEqual(
            set(AUTH_LEVELS) - served, SERVED_ELSEWHERE | SERVED_BY_DIFFUSION
        )

    def test_api_key_middleware_is_outermost_on_the_module_level_app(self):
        for served in self.apps:
            self.assertEqual(
                served.user_middleware[0].cls.__name__, "_ApiKeyASGIMiddleware"
            )


class TestBootstrapAuth(CustomTestCase):
    admin_key = "bootstrap-admin"
    headers = {"Authorization": f"Bearer {admin_key}"}
    metadata = {
        "tp_rank": 0,
        "transfer_engine_info": {
            "session_id": "seed-session",
            "weights_info_dict": {"weight": [1, 2, 3]},
        },
    }

    def make_servers(self, key):
        with patch("threading.Thread.start"):
            engine = EngineInfoBootstrapServer("127.0.0.1", 0, admin_api_key=key)
            encoder = EncoderBootstrapServer(
                "127.0.0.1",
                0,
                urls=["http://encoder:30000"],
                health_check_interval=0,
                admin_api_key=key,
            )
        return engine, encoder

    def test_unauthorized_requests_preserve_registration_state(self):
        for key, status in ((None, 403), (self.admin_key, 401)):
            engine, encoder = self.make_servers(key)
            engine.transfer_engine_info[0] = ("original", {})
            with (
                TestClient(engine.app) as ec,
                TestClient(encoder.app) as cc,
            ):
                requests = (
                    (ec, "PUT", "/register_transfer_engine_info", self.metadata),
                    (ec, "GET", "/get_transfer_engine_info?rank=0", None),
                    (
                        cc,
                        "POST",
                        "/register_encoder_url",
                        {"url": "http://new-encoder:30000"},
                    ),
                    (
                        cc,
                        "DELETE",
                        "/unregister_encoder_url",
                        {"url": "http://encoder:30000"},
                    ),
                    (cc, "GET", "/list_encoder_urls", None),
                )
                headers_to_reject = [{}, {"Authorization": "Bearer user-key"}]
                if key is None:
                    headers_to_reject.append(self.headers)
                for headers in headers_to_reject:
                    for client, method, path, body in requests:
                        with self.subTest(
                            key_configured=bool(key), path=path, headers=headers
                        ):
                            response = client.request(
                                method, path, json=body, headers=headers
                            )
                            self.assertEqual(response.status_code, status)
                self.assertEqual(ec.get("/health").status_code, 200)
                self.assertEqual(cc.get("/health").status_code, 200)
            with self.subTest(key_configured=bool(key), state="engine"):
                self.assertEqual(engine.get_transfer_engine_info(0), ("original", {}))
            with self.subTest(key_configured=bool(key), state="encoder"):
                self.assertEqual(encoder.list_urls(), ["http://encoder:30000"])

    def test_authorized_registration_round_trip(self):
        engine, encoder = self.make_servers(self.admin_key)
        with TestClient(engine.app) as ec, TestClient(encoder.app) as cc:
            self.assertEqual(
                ec.put(
                    "/register_transfer_engine_info",
                    json=self.metadata,
                    headers=self.headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                ec.get("/get_transfer_engine_info?rank=0", headers=self.headers).json(),
                {
                    "rank": 0,
                    "remote_instance_transfer_engine_info": [
                        "seed-session",
                        {"weight": [1, 2, 3]},
                    ],
                },
            )
            self.assertEqual(
                cc.post(
                    "/register_encoder_url",
                    json={"url": "http://new-encoder:30000"},
                    headers=self.headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                cc.request(
                    "DELETE",
                    "/unregister_encoder_url",
                    json={"url": "http://encoder:30000"},
                    headers=self.headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                cc.get("/list_encoder_urls", headers=self.headers).json(),
                {"encoder_urls": ["http://new-encoder:30000"]},
            )

    def test_http_server_proxy_forwards_admin_key_to_bootstrap(self):
        engine, _ = self.make_servers(self.admin_key)
        engine.transfer_engine_info[0] = ("seed-session", {"weight": [1, 2, 3]})
        client = TestClient(app)
        with TestClient(engine.app) as bootstrap_client:

            def _forward_get(url, *, params=None, headers=None, timeout=None):
                return bootstrap_client.get(
                    urlsplit(url).path, params=params, headers=headers
                )

            with get_context().override_server_args(
                admin_api_key=self.admin_key, engine_info_bootstrap_port=6789
            ):
                fake_state = SimpleNamespace(
                    tokenizer_manager=SimpleNamespace(server_args=get_server_args())
                )
                with (
                    patch.object(http_server, "_global_state", fake_state),
                    patch.object(http_server.requests, "get", side_effect=_forward_get),
                ):
                    self.assertEqual(
                        client.get(
                            "/remote_instance_transfer_engine_info?rank=0"
                        ).status_code,
                        401,
                    )
                    ok = client.get(
                        "/remote_instance_transfer_engine_info?rank=0",
                        headers=self.headers,
                    )
                    self.assertEqual(ok.status_code, 200)
                    self.assertEqual(
                        ok.json(),
                        {
                            "rank": 0,
                            "remote_instance_transfer_engine_info": [
                                "seed-session",
                                {"weight": [1, 2, 3]},
                            ],
                        },
                    )

            # A proxy whose key differs from bootstrap's is refused by bootstrap.
            with get_context().override_server_args(
                admin_api_key="other-admin", engine_info_bootstrap_port=6789
            ):
                fake_state = SimpleNamespace(
                    tokenizer_manager=SimpleNamespace(server_args=get_server_args())
                )
                with (
                    patch.object(http_server, "_global_state", fake_state),
                    patch.object(http_server.requests, "get", side_effect=_forward_get),
                ):
                    refused = client.get(
                        "/remote_instance_transfer_engine_info?rank=0",
                        headers={"Authorization": "Bearer other-admin"},
                    )
                    self.assertEqual(refused.status_code, 400)

    def test_weight_transporter_sends_admin_key_to_bootstrap(self):
        for client_key, expected in (
            (self.admin_key, ("seed-session", {"weight": [1, 2, 3]})),
            ("wrong-key", None),
            (None, None),
        ):
            with self.subTest(client_key=client_key):
                engine, _ = self.make_servers(self.admin_key)
                with TestClient(engine.app) as bootstrap_client:

                    def _forward_put(url, *, json=None, headers=None, timeout=None):
                        return bootstrap_client.put(
                            urlsplit(url).path, json=json, headers=headers
                        )

                    with (
                        get_context().override_server_args(
                            admin_api_key=client_key,
                            engine_info_bootstrap_port=6789,
                        ),
                        get_parallel().override(tp_rank=0, dist_init_addr=None),
                        patch("requests.put", side_effect=_forward_put),
                    ):
                        transporter = RemoteInstanceWeightTransporter(
                            get_model=lambda: None,
                            gpu_id=0,
                            session_id="seed-session",
                            weight_info={"weight": (1, 2, 3)},
                        )
                        transporter._register_to_engine_info_bootstrap()

                self.assertEqual(engine.get_transfer_engine_info(0), expected)

    def test_encoder_client_registers_unregisters_and_stops_on_auth_error(self):
        class _InlineThread:
            def __init__(self, *, target, daemon=True, name=None):
                self._target = target

            def start(self):
                self._target()

        _, encoder = self.make_servers(self.admin_key)
        with TestClient(encoder.app) as bootstrap_client:

            def _forward_post(url, *, json=None, headers=None, timeout=None):
                return bootstrap_client.post(
                    urlsplit(url).path, json=json, headers=headers
                )

            def _forward_delete(url, *, json=None, headers=None, timeout=None):
                return bootstrap_client.request(
                    "DELETE", urlsplit(url).path, json=json, headers=headers
                )

            with (
                get_context().override_server_args(
                    host="127.0.0.1",
                    port=30001,
                    encoder_register_urls=["http://127.0.0.1:8997"],
                    admin_api_key=self.admin_key,
                ),
                patch.object(encoder_http.threading, "Thread", _InlineThread),
                patch.object(
                    encoder_http.http_requests, "post", side_effect=_forward_post
                ),
                patch.object(
                    encoder_http.http_requests, "delete", side_effect=_forward_delete
                ),
            ):
                encoder_http._register_encoder_url_with_bootstrap()
                self.assertEqual(
                    encoder.list_urls(),
                    ["http://encoder:30000", "http://127.0.0.1:30001"],
                )
                encoder_http._unregister_encoder_url_from_bootstrap()
                self.assertEqual(encoder.list_urls(), ["http://encoder:30000"])

        for server_key, client_key in (
            (self.admin_key, "wrong-key"),
            (None, self.admin_key),
        ):
            with self.subTest(server_key=bool(server_key), client_key=client_key):
                _, encoder = self.make_servers(server_key)
                attempts = []
                with TestClient(encoder.app) as bootstrap_client:

                    def _counting_post(url, *, json=None, headers=None, timeout=None):
                        attempts.append(url)
                        return bootstrap_client.post(
                            urlsplit(url).path, json=json, headers=headers
                        )

                    with (
                        get_context().override_server_args(
                            host="127.0.0.1",
                            port=30001,
                            encoder_register_urls=["http://127.0.0.1:8997"],
                            admin_api_key=client_key,
                        ),
                        patch.object(encoder_http.threading, "Thread", _InlineThread),
                        patch.object(
                            encoder_http.http_requests,
                            "post",
                            side_effect=_counting_post,
                        ),
                        patch.object(
                            encoder_http.time,
                            "sleep",
                            side_effect=AssertionError("must not retry 401/403"),
                        ),
                    ):
                        encoder_http._register_encoder_url_with_bootstrap()

                self.assertEqual(len(attempts), 1)
                self.assertEqual(encoder.list_urls(), ["http://encoder:30000"])


class TestUnhandledError(CustomTestCase):
    def test_unhandled_error_announces_the_close(self):
        """uvicorn closes the socket after an unhandled exception. When the 500 did
        not say so, a pooling proxy reused the socket and another client's request
        failed."""
        served = FastAPI(exception_handlers=app.exception_handlers)

        @served.get("/unhandled")
        async def unhandled():
            raise AttributeError("unhandled")

        client = TestClient(served, raise_server_exceptions=False)
        response = client.get("/unhandled")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers.get("connection"), "close")


if __name__ == "__main__":
    unittest.main()
