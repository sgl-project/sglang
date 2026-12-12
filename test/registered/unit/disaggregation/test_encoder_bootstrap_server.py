"""Unit tests for EncoderBootstrapServer auth middleware and URL validation."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from sglang.srt.disaggregation.encoder import http_server as encoder_http_server
from sglang.srt.disaggregation.encoder.receiver import (
    EncoderBootstrapServer,
    _normalize_and_validate_encoder_url,
)
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel, undeclared_routes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_bootstrap_server(
    *,
    api_key=None,
    admin_api_key=None,
):
    with patch.object(EncoderBootstrapServer, "_run_server", return_value=None):
        server = EncoderBootstrapServer(
            host="127.0.0.1",
            port=0,
            urls=[],
            health_check_interval=0,
            api_key=api_key,
            admin_api_key=admin_api_key,
        )
    server.thread.join(timeout=2)
    return server, TestClient(server.app)


class TestValidateEncoderUrl(CustomTestCase):
    def test_valid_and_normalized_urls(self):
        cases = [
            ("http://127.0.0.1:30000", "http://127.0.0.1:30000"),
            ("https://encoder-0.internal:30000", "https://encoder-0.internal:30000"),
            ("http://[::1]:30000", "http://[::1]:30000"),
            ("grpc://10.0.0.5:50051", "grpc://10.0.0.5:50051"),
            ("http://proxy.internal:8080/enc0", "http://proxy.internal:8080/enc0"),
            ("HTTP://127.0.0.1:30000", "http://127.0.0.1:30000"),
            ("HTTPS://encoder-0.internal:30000/", "https://encoder-0.internal:30000"),
            ("http://127.0.0.1:30000///", "http://127.0.0.1:30000"),
            ("http://proxy.internal:8080/enc0/", "http://proxy.internal:8080/enc0"),
        ]
        for raw, expected in cases:
            with self.subTest(url=raw):
                normalized, err = _normalize_and_validate_encoder_url(raw)
                self.assertIsNone(err)
                self.assertEqual(normalized, expected)

    def test_invalid_urls(self):
        invalid = [
            None,
            "",
            123,
            ["http://127.0.0.1:30000"],
            {"url": "http://127.0.0.1:30000"},
            "file:///etc/passwd",
            "ftp://127.0.0.1:21",
            "grpcs://10.0.0.5:50051",
            "http:127.0.0.1:30000",
            "http://",
            "http://[::1",
            "http://[::1]:bad",
            "http://user:pass@127.0.0.1:30000",
            "http://127.0.0.1:30000?foo=bar",
            "http://127.0.0.1:30000?",
            "http://127.0.0.1:30000#frag",
            "http://127.0.0.1:30000#",
            "http://127.0.0.1:30000\\evil",
            "http://127.0.0.1:30000\r\nX-Injected: 1",
            "http://127.0.0.1:30000 ",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:0",
            "http://127.0.0.1:30000/../admin",
            "http://127.0.0.1:30000/" + "a" * 2048,
        ]
        for url in invalid:
            with self.subTest(url=url):
                normalized, err = _normalize_and_validate_encoder_url(url)
                self.assertIsNone(normalized)
                self.assertIsInstance(err, str)
                self.assertTrue(len(err) > 0)


class TestEncoderBootstrapServerAuthAndValidation(CustomTestCase):
    def test_all_bootstrap_routes_declared_as_admin_optional(self):
        server, _ = _make_bootstrap_server()
        self.assertEqual(undeclared_routes(server.app), [])
        for path in (
            "/list_encoder_urls",
            "/register_encoder_url",
            "/unregister_encoder_url",
        ):
            self.assertEqual(AUTH_LEVELS[path], AuthLevel.ADMIN_OPTIONAL)

    def test_no_keys_allows_register_list_unregister(self):
        server, client = _make_bootstrap_server()
        url = "http://127.0.0.1:30001"

        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(
            client.post("/register_encoder_url", json={"url": url}).status_code, 200
        )
        resp = client.get("/list_encoder_urls")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"encoder_urls": [url]})

        self.assertEqual(
            client.request(
                "DELETE", "/unregister_encoder_url", json={"url": url}
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), [])

    def test_api_key_only_protects_routes_but_allows_health(self):
        server, client = _make_bootstrap_server(api_key="user-secret")
        url = "http://127.0.0.1:30001"
        ok_headers = {"Authorization": "Bearer user-secret"}
        bad_headers = {"Authorization": "Bearer wrong-secret"}

        self.assertEqual(client.get("/health").status_code, 200)
        for headers in ({}, bad_headers):
            self.assertEqual(
                client.post(
                    "/register_encoder_url", json={"url": url}, headers=headers
                ).status_code,
                401,
            )
            self.assertEqual(
                client.request(
                    "DELETE",
                    "/unregister_encoder_url",
                    json={"url": url},
                    headers=headers,
                ).status_code,
                401,
            )
            self.assertEqual(
                client.get("/list_encoder_urls", headers=headers).status_code, 401
            )
        self.assertEqual(server.list_urls(), [])

        self.assertEqual(
            client.post(
                "/register_encoder_url", json={"url": url}, headers=ok_headers
            ).status_code,
            200,
        )
        self.assertEqual(
            client.get("/list_encoder_urls", headers=ok_headers).json(),
            {"encoder_urls": [url]},
        )
        self.assertEqual(
            client.request(
                "DELETE",
                "/unregister_encoder_url",
                json={"url": url},
                headers=ok_headers,
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), [])

    def test_admin_key_only_protects_routes_but_allows_health(self):
        server, client = _make_bootstrap_server(admin_api_key="admin-secret")
        url = "http://127.0.0.1:30001"
        ok_headers = {"Authorization": "Bearer admin-secret"}

        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(
            client.post("/register_encoder_url", json={"url": url}).status_code, 401
        )
        self.assertEqual(client.get("/list_encoder_urls").status_code, 401)
        self.assertEqual(
            client.request(
                "DELETE", "/unregister_encoder_url", json={"url": url}
            ).status_code,
            401,
        )
        self.assertEqual(server.list_urls(), [])

        self.assertEqual(
            client.post(
                "/register_encoder_url", json={"url": url}, headers=ok_headers
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), [url])

    def test_both_keys_requires_admin_key_and_rejects_api_key(self):
        server, client = _make_bootstrap_server(
            api_key="user-secret", admin_api_key="admin-secret"
        )
        url = "http://127.0.0.1:30001"
        user_headers = {"Authorization": "Bearer user-secret"}
        admin_headers = {"Authorization": "Bearer admin-secret"}

        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(
            client.post(
                "/register_encoder_url", json={"url": url}, headers=user_headers
            ).status_code,
            401,
        )
        self.assertEqual(
            client.get("/list_encoder_urls", headers=user_headers).status_code, 401
        )
        self.assertEqual(
            client.request(
                "DELETE",
                "/unregister_encoder_url",
                json={"url": url},
                headers=user_headers,
            ).status_code,
            401,
        )
        self.assertEqual(server.list_urls(), [])

        self.assertEqual(
            client.post(
                "/register_encoder_url", json={"url": url}, headers=admin_headers
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), [url])

    def test_malformed_urls_rejected_with_400_on_register_and_unregister(self):
        server, client = _make_bootstrap_server()
        bad_payloads = [
            {},
            {"url": ""},
            {"url": 123},
            {"url": ["http://127.0.0.1:30001"]},
            {"url": "file:///etc/passwd"},
            {"url": "grpcs://127.0.0.1:50051"},
            {"url": "http://127.0.0.1:30001?foo=bar"},
            {"url": "http://127.0.0.1:30001#frag"},
            {"url": "http://user:pass@127.0.0.1:30001"},
            {"url": "http://127.0.0.1:30001\r\nX-Injected: 1"},
            {"url": "http://[::1"},
            {"url": "http://127.0.0.1:99999"},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                reg_resp = client.post("/register_encoder_url", json=payload)
                self.assertEqual(reg_resp.status_code, 400)
                unreg_resp = client.request(
                    "DELETE", "/unregister_encoder_url", json=payload
                )
                self.assertEqual(unreg_resp.status_code, 400)
        self.assertEqual(server.list_urls(), [])

    def test_register_and_unregister_normalize_scheme_and_trailing_slash(self):
        server, client = _make_bootstrap_server()
        self.assertEqual(
            client.post(
                "/register_encoder_url", json={"url": "HTTP://127.0.0.1:30001/"}
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), ["http://127.0.0.1:30001"])
        self.assertEqual(
            client.request(
                "DELETE",
                "/unregister_encoder_url",
                json={"url": "http://127.0.0.1:30001"},
            ).status_code,
            200,
        )
        self.assertEqual(server.list_urls(), [])

    def test_non_loopback_without_keys_logs_warning(self):
        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.uvicorn.Server"
            ) as mock_uvicorn_server,
            patch(
                "sglang.srt.disaggregation.encoder.receiver.logger.warning"
            ) as mock_warn,
        ):
            mock_uvicorn_server.return_value.run.return_value = None
            server = EncoderBootstrapServer(
                host="0.0.0.0", port=0, urls=[], health_check_interval=0
            )
            server.thread.join(timeout=2)
        self.assertTrue(
            any(
                "non-loopback host" in str(call.args[0])
                for call in mock_warn.call_args_list
            )
        )


class TestEncoderHttpServerBootstrapAuthHeaders(CustomTestCase):
    def _run_register_and_unregister(self, *, api_key, admin_api_key):
        serving = SimpleNamespace(
            host="127.0.0.1",
            port=30001,
            ssl_certfile=None,
            api_key=api_key,
            admin_api_key=admin_api_key,
        )
        disagg = SimpleNamespace(encoder_register_urls=["http://127.0.0.1:8997"])
        done = threading.Event()

        def fake_post(*args, **kwargs):
            done.set()
            return SimpleNamespace(status_code=200, text="OK")

        fake_delete = Mock(return_value=SimpleNamespace(status_code=200, text="OK"))
        with (
            patch.object(encoder_http_server, "get_serving", return_value=serving),
            patch.object(encoder_http_server, "get_disagg", return_value=disagg),
            patch.object(
                encoder_http_server.http_requests, "post", side_effect=fake_post
            ) as mock_post,
            patch.object(
                encoder_http_server.http_requests, "delete", fake_delete
            ) as mock_delete,
        ):
            encoder_http_server._register_encoder_url_with_bootstrap()
            self.assertTrue(done.wait(timeout=5))
            encoder_http_server._unregister_encoder_url_from_bootstrap()
        return mock_post.call_args.kwargs["headers"], mock_delete.call_args.kwargs[
            "headers"
        ]

    def test_prefers_admin_api_key_over_api_key(self):
        reg_h, unreg_h = self._run_register_and_unregister(
            api_key="user-k", admin_api_key="admin-k"
        )
        self.assertEqual(reg_h, {"Authorization": "Bearer admin-k"})
        self.assertEqual(unreg_h, {"Authorization": "Bearer admin-k"})

    def test_uses_api_key_when_admin_key_unset(self):
        reg_h, unreg_h = self._run_register_and_unregister(
            api_key="user-k", admin_api_key=None
        )
        self.assertEqual(reg_h, {"Authorization": "Bearer user-k"})
        self.assertEqual(unreg_h, {"Authorization": "Bearer user-k"})

    def test_sends_no_auth_header_when_no_keys_configured(self):
        reg_h, unreg_h = self._run_register_and_unregister(
            api_key=None, admin_api_key=None
        )
        self.assertEqual(reg_h, {})
        self.assertEqual(unreg_h, {})

    def test_falls_back_to_api_key_on_401_when_both_keys_configured(self):
        serving = SimpleNamespace(
            host="127.0.0.1",
            port=30001,
            ssl_certfile=None,
            api_key="user-k",
            admin_api_key="admin-k",
        )
        disagg = SimpleNamespace(encoder_register_urls=["http://127.0.0.1:8997"])
        done = threading.Event()
        post_headers = []
        delete_headers = []

        def fake_post(*args, **kwargs):
            post_headers.append(kwargs["headers"])
            if kwargs["headers"] == {"Authorization": "Bearer admin-k"}:
                return SimpleNamespace(status_code=401, text="Unauthorized")
            done.set()
            return SimpleNamespace(status_code=200, text="OK")

        def fake_delete(*args, **kwargs):
            delete_headers.append(kwargs["headers"])
            if kwargs["headers"] == {"Authorization": "Bearer admin-k"}:
                return SimpleNamespace(status_code=401, text="Unauthorized")
            return SimpleNamespace(status_code=200, text="OK")

        with (
            patch.object(encoder_http_server, "get_serving", return_value=serving),
            patch.object(encoder_http_server, "get_disagg", return_value=disagg),
            patch.object(
                encoder_http_server.http_requests, "post", side_effect=fake_post
            ),
            patch.object(
                encoder_http_server.http_requests, "delete", side_effect=fake_delete
            ),
        ):
            encoder_http_server._register_encoder_url_with_bootstrap()
            self.assertTrue(done.wait(timeout=5))
            encoder_http_server._unregister_encoder_url_from_bootstrap()

        expected = [
            {"Authorization": "Bearer admin-k"},
            {"Authorization": "Bearer user-k"},
        ]
        self.assertEqual(post_headers, expected)
        self.assertEqual(delete_headers, expected)


if __name__ == "__main__":
    unittest.main()
