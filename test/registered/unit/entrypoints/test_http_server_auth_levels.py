import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.disaggregation.encoder.receiver import EncoderBootstrapServer
from sglang.srt.entrypoints.engine_info_bootstrap_server import (
    EngineInfoBootstrapServer,
)
from sglang.srt.entrypoints.http_server import app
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
        cls.apps = (app, encoder_app, engine._server.config.app, encoder.app)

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
        self.assertEqual(app.user_middleware[0].cls.__name__, "_ApiKeyASGIMiddleware")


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
                TestClient(engine._server.config.app) as ec,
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
        with TestClient(engine._server.config.app) as ec, TestClient(encoder.app) as cc:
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
