"""Unit tests for request/response correlation helpers and header propagation."""

import asyncio
import unittest
from types import SimpleNamespace

from sglang.srt.observability.request_correlation import (
    MAX_CORRELATION_ID_LEN,
    RESPONSE_REQUEST_ID_HEADER,
    RequestCorrelationMiddleware,
    apply_request_correlation,
    attach_correlation_headers,
    extract_correlation_headers,
    extract_request_correlation,
    normalize_correlation_id,
    resolve_response_request_id,
    trace_id_from_traceparent,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DummyResponse:
    def __init__(self, headers=None):
        self.headers = dict(headers or {})


class TestRequestCorrelation(unittest.TestCase):
    def test_normalize_correlation_id_bounds_and_trimming(self):
        self.assertIsNone(normalize_correlation_id(None))
        self.assertIsNone(normalize_correlation_id(123))
        self.assertIsNone(normalize_correlation_id(""))
        self.assertIsNone(normalize_correlation_id("   "))
        self.assertEqual(normalize_correlation_id("  req-123  "), "req-123")
        exact_max = "x" * MAX_CORRELATION_ID_LEN
        self.assertEqual(normalize_correlation_id(exact_max), exact_max)
        self.assertIsNone(normalize_correlation_id("x" * (MAX_CORRELATION_ID_LEN + 1)))
        # Reject non-ASCII and control characters unsafe for HTTP headers
        self.assertIsNone(normalize_correlation_id("resp_😀"))
        self.assertIsNone(normalize_correlation_id("bad\r\nheader"))
        self.assertIsNone(normalize_correlation_id("bad\x7fdel"))

    def test_trace_id_from_traceparent(self):
        valid = "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01"
        self.assertEqual(
            trace_id_from_traceparent(valid),
            "4bf92f3577b34da6a3ce929d0e0e4736",
        )
        # Reject all-zero trace ID, all-zero parent ID, and invalid version ff
        self.assertIsNone(
            trace_id_from_traceparent(
                "00-00000000000000000000000000000000-00f067aa0ba902b7-01"
            )
        )
        self.assertIsNone(
            trace_id_from_traceparent(
                "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01"
            )
        )
        self.assertIsNone(
            trace_id_from_traceparent(
                "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
            )
        )
        self.assertIsNone(trace_id_from_traceparent("invalid"))
        self.assertIsNone(trace_id_from_traceparent(None))

    def test_extract_correlation_headers_precedence_and_case_insensitivity(self):
        req_id, trace_id = extract_correlation_headers(
            {
                "X-Client-Request-Id": "client-fallback",
                "Request-Id": "mid-priority",
                "X-Request-ID": "top-priority",
                "TraceParent": "00-abcdef0123456789abcdef0123456789-1111111111111111-01",
            }
        )
        self.assertEqual(req_id, "top-priority")
        self.assertEqual(trace_id, "abcdef0123456789abcdef0123456789")

        req_id2, _ = extract_correlation_headers(
            {"x-client-request-id": "only-client-id"}
        )
        self.assertEqual(req_id2, "only-client-id")

    def test_apply_request_correlation_populates_target_without_clobbering(self):
        obj = SimpleNamespace(
            external_request_id=None,
            response_id=None,
            trace_id=None,
        )
        raw_req = SimpleNamespace(
            headers={
                "x-request-id": "req-uuid-1",
                "traceparent": "00-1234567890abcdef1234567890abcdef-fedcba9876543210-01",
            }
        )
        req_id, trace_id = apply_request_correlation(
            obj, raw_req, response_id="resp_abc"
        )
        self.assertEqual(req_id, "req-uuid-1")
        self.assertEqual(trace_id, "1234567890abcdef1234567890abcdef")
        self.assertEqual(obj.external_request_id, "req-uuid-1")
        self.assertEqual(obj.response_id, "resp_abc")
        self.assertEqual(obj.trace_id, "1234567890abcdef1234567890abcdef")

        # Subsequent call with different headers preserves already-recorded fields
        other_req = SimpleNamespace(headers={"x-request-id": "other-id"})
        req_id_after, _ = apply_request_correlation(
            obj, other_req, response_id="resp_other"
        )
        self.assertEqual(req_id_after, "req-uuid-1")
        self.assertEqual(obj.external_request_id, "req-uuid-1")
        self.assertEqual(obj.response_id, "resp_abc")

        # overwrite=True enforces authoritative HTTP headers over public body fields
        spoofed = SimpleNamespace(
            external_request_id="spoofed-body-id",
            response_id=None,
            trace_id="a" * 32,
        )
        req_id_ow, trace_id_ow = apply_request_correlation(
            spoofed, raw_req, overwrite=True
        )
        self.assertEqual(req_id_ow, "req-uuid-1")
        self.assertEqual(trace_id_ow, "1234567890abcdef1234567890abcdef")
        self.assertEqual(spoofed.external_request_id, "req-uuid-1")
        self.assertEqual(spoofed.trace_id, "1234567890abcdef1234567890abcdef")

        # overwrite=True with no correlation headers clears untrusted body values
        apply_request_correlation(spoofed, SimpleNamespace(headers={}), overwrite=True)
        self.assertIsNone(spoofed.external_request_id)
        self.assertIsNone(spoofed.trace_id)

    def test_attach_correlation_headers_echoes_client_or_fallback(self):
        resp = _DummyResponse()
        attach_correlation_headers(
            resp, request_id="client-req-7", fallback_id="srv-rid-9"
        )
        self.assertEqual(resp.headers[RESPONSE_REQUEST_ID_HEADER], "client-req-7")

        resp_fallback = _DummyResponse()
        attach_correlation_headers(
            resp_fallback, request_id=None, fallback_id=["batch-0", "batch-1"]
        )
        self.assertEqual(resp_fallback.headers[RESPONSE_REQUEST_ID_HEADER], "batch-0")

        # Existing header is preserved
        resp_existing = _DummyResponse(headers={"X-Request-Id": "already-set"})
        attach_correlation_headers(
            resp_existing, request_id="new-id", fallback_id="fallback"
        )
        self.assertEqual(resp_existing.headers["X-Request-Id"], "already-set")

    def test_extract_request_correlation_none_safe(self):
        self.assertEqual(extract_request_correlation(None), (None, None))
        self.assertIsNone(resolve_response_request_id(None, None))

    def test_asgi_middleware_echoes_request_id_on_error_and_preserves_handler_id(self):
        sent_messages: list[dict] = []

        async def error_app(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 400,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": b"{}"})

        mw = RequestCorrelationMiddleware(error_app)

        async def run_case(req_headers, custom_app=None):
            sent_messages.clear()
            target = RequestCorrelationMiddleware(custom_app) if custom_app else mw

            async def send(msg):
                sent_messages.append(msg)

            async def receive():
                return {"type": "http.request", "body": b""}

            await target({"type": "http", "headers": req_headers}, receive, send)

        asyncio.run(run_case([(b"x-request-id", b"err-req-99")]))
        self.assertIn((b"x-request-id", b"err-req-99"), sent_messages[0]["headers"])

        # Handler-set x-request-id is not duplicated
        async def handler_sets_id(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"X-Request-Id", b"from-handler")],
                }
            )
            await send({"type": "http.response.body", "body": b"ok"})

        asyncio.run(
            run_case([(b"x-request-id", b"from-client")], custom_app=handler_sets_id)
        )
        req_id_headers = [
            v for k, v in sent_messages[0]["headers"] if k.lower() == b"x-request-id"
        ]
        self.assertEqual(req_id_headers, [b"from-handler"])


if __name__ == "__main__":
    unittest.main()
