from typing import Dict, Optional, Tuple

from sglang.srt.constants import ROUTING_KEY_HEADER


class RefCountedGauge:
    def __init__(self, gauge):
        self._gauge = gauge
        self._refcount: Dict[str, int] = {}

    def inc(self, key: str):
        if key in self._refcount:
            self._refcount[key] += 1
        else:
            self._refcount[key] = 1
            self._gauge.inc()

    def dec(self, key: str):
        if key in self._refcount:
            self._refcount[key] -= 1
            if self._refcount[key] == 0:
                del self._refcount[key]
                self._gauge.dec()


class _HttpRequestMetrics:
    def __init__(self):
        from prometheus_client import Counter, Gauge

        self.requests_total = Counter(
            name="sglang:http_requests_total",
            documentation="Total number of HTTP requests by endpoint and method",
            labelnames=["endpoint", "method"],
        )

        self.responses_total = Counter(
            name="sglang:http_responses_total",
            documentation="Total number of HTTP responses by endpoint and status code",
            labelnames=["endpoint", "status_code", "method"],
        )

        self.requests_active = Gauge(
            name="sglang:http_requests_active",
            documentation="Number of currently active HTTP requests",
            labelnames=["endpoint", "method"],
            multiprocess_mode="livesum",
        )

        self.routing_keys_active = RefCountedGauge(
            Gauge(
                name="sglang:routing_keys_active",
                documentation="Number of unique routing keys with active requests",
                multiprocess_mode="livesum",
            )
        )


_http_request_metrics: Optional[_HttpRequestMetrics] = None


def init_http_request_metrics():
    # Call after PROMETHEUS_MULTIPROC_DIR is set: prometheus_client picks its
    # value backend on import.
    global _http_request_metrics
    if _http_request_metrics is None:
        _http_request_metrics = _HttpRequestMetrics()


def add_http_request_metrics_middleware(app):
    """Records nothing until init_http_request_metrics() runs in this process."""
    # Fix: replace BaseHTTPMiddleware's call_next with a pure ASGI version
    # that passes `receive` through, so request.is_disconnected() keeps working.
    from sglang.srt.utils.http_middleware_patch import patch_app_http_middleware

    patch_app_http_middleware(app)

    @app.middleware("http")
    async def track_http_status_code(request, call_next):
        metrics = _http_request_metrics
        if metrics is None:
            return await call_next(request)

        # Route templates keep arbitrary client paths out of metric labels.
        path, is_handled_path = _get_normalized_fastapi_request_path_for_metrics(
            request
        )
        method = _get_normalized_http_method_for_metrics(request.method)

        routing_key = request.headers.get(ROUTING_KEY_HEADER)

        metrics.requests_total.labels(endpoint=path, method=method).inc()
        metrics.requests_active.labels(endpoint=path, method=method).inc()
        if routing_key:
            metrics.routing_keys_active.inc(routing_key)

        try:
            response = await call_next(request)

            metrics.responses_total.labels(
                endpoint=path,
                method=method,
                status_code=str(response.status_code),
            ).inc()

            return response
        finally:
            metrics.requests_active.labels(endpoint=path, method=method).dec()
            if routing_key:
                metrics.routing_keys_active.dec(routing_key)


def _iter_metric_routes(routes):
    from fastapi import routing

    # Newer FastAPI versions keep included routers as wrappers without a path.
    # Resolve their route contexts to retain templates and inclusion prefixes.
    iter_route_contexts = getattr(routing, "iter_route_contexts", None)
    for route in routes:
        if hasattr(route, "path"):
            yield route
        elif iter_route_contexts is not None:
            yield from iter_route_contexts([route])
        elif hasattr(route, "effective_route_contexts"):
            # FastAPI 0.137.0/0.137.1 has wrappers but no module-level helper.
            yield from route.effective_route_contexts()
        else:
            yield route


# https://github.com/blueswen/fastapi-observability/blob/132a3c576f8b09e5311c68bd553215013bc75685/fastapi_app/utils.py#L98
def _get_fastapi_request_path(request) -> Tuple[str, bool]:
    from starlette.routing import Match

    metric_routes = _iter_metric_routes(request.app.routes)
    matched_route = None
    for route in metric_routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            matched_route = route
            break
        if match == Match.PARTIAL and matched_route is None:
            matched_route = route

    if matched_route is not None:
        route_path = getattr(matched_route, "path", None)
        if route_path is not None:
            return route_path, True
    return request.url.path, False


def _get_normalized_fastapi_request_path_for_metrics(request) -> Tuple[str, bool]:
    """Return a route path suitable for metrics labels.

    Matched routes with a path template use that template. Unknown paths and
    matched routes without a path template are collapsed to a single label
    to prevent unbounded cardinality growth.
    """
    path, is_handled_path = _get_fastapi_request_path(request)
    if not is_handled_path:
        # Collapse arbitrary unknown paths to prevent unbounded cardinality growth.
        path = "__unhandled__"
    return path, is_handled_path


_METRIC_HTTP_METHODS = frozenset(
    {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "CONNECT", "TRACE"}
)


def _get_normalized_http_method_for_metrics(method: str) -> str:
    return method if method in _METRIC_HTTP_METHODS else "__unknown__"
