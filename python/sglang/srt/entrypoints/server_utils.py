# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""HTTP server helpers: Prometheus and uvicorn setup, server info, health-check servers."""

from __future__ import annotations

import logging
import os
import re
import socket
import tempfile
import threading
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional
from urllib.parse import urlparse

from starlette.routing import Mount

from sglang.srt.environ import envs
from sglang.srt.observability.func_timer import enable_func_timer
from sglang.srt.runtime_context import describe_kv_events_publisher
from sglang.srt.server_args import redact_server_args_secrets

logger = logging.getLogger(__name__)


# Temporary directory for prometheus multiprocess mode
# Cleaned up automatically when this object is garbage collected
prometheus_multiproc_dir: tempfile.TemporaryDirectory


def set_prometheus_multiproc_dir():
    # Set prometheus multiprocess directory
    # sglang uses prometheus multiprocess mode
    # we need to set this before importing prometheus_client
    # https://prometheus.github.io/client_python/multiprocess/
    global prometheus_multiproc_dir

    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        logger.debug("User set PROMETHEUS_MULTIPROC_DIR detected.")
        prometheus_multiproc_dir = tempfile.TemporaryDirectory(
            dir=os.environ["PROMETHEUS_MULTIPROC_DIR"]
        )
    else:
        prometheus_multiproc_dir = tempfile.TemporaryDirectory()
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = prometheus_multiproc_dir.name
    logger.debug(f"PROMETHEUS_MULTIPROC_DIR: {os.environ['PROMETHEUS_MULTIPROC_DIR']}")


def add_prometheus_middleware(app):
    from sglang.srt.observability.prometheus_exposition import (
        PrometheusExpositionProcess,
        make_offloaded_metrics_app,
    )

    renderer = PrometheusExpositionProcess()
    metrics_route = Mount("/metrics", make_offloaded_metrics_app(renderer))

    # Workaround for 307 Redirect for /metrics
    metrics_route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(metrics_route)
    # Callers with a lifespan await renderer.aclose() on shutdown; otherwise the
    # helper exits when this process does.
    return renderer


class UvicornAccessLogFilter(logging.Filter):
    """Filter uvicorn access logs by request path.

    Notes:
    - Uvicorn access records usually provide `request_line` like: "GET /metrics HTTP/1.1".
    - We defensively fall back to parsing `record.getMessage()` if needed.
    """

    def __init__(self, excluded_path_prefixes=None):
        super().__init__()
        excluded_path_prefixes = excluded_path_prefixes or []
        # Normalize once: drop empty prefixes, stringify, keep as tuple (fast iteration, immutable).
        self.excluded_path_prefixes = tuple(str(p) for p in excluded_path_prefixes if p)

    def filter(self, record: logging.LogRecord) -> bool:
        path = None

        request_line = getattr(record, "request_line", None)
        if request_line:
            parts = str(request_line).split()
            if len(parts) >= 2:
                path = parts[1]

        if not path:
            # Fallback for non-standard formatters/records
            try:
                msg = record.getMessage()
            except Exception:
                msg = None
            if msg:
                q1 = msg.find('"')
                q2 = msg.find('"', q1 + 1) if q1 != -1 else -1
                if q1 != -1 and q2 != -1:
                    rl = msg[q1 + 1 : q2]
                    parts = rl.split()
                    if len(parts) >= 2:
                        path = parts[1]

        if not path:
            return True

        # Strip query string for matching
        path = str(path)
        # Some proxies/clients may emit absolute-form request-target in logs:
        # e.g. "GET https://example.com/metrics HTTP/1.1" -> extract "/metrics".
        if "://" in path:
            try:
                path = urlparse(path).path or path
            except Exception:
                # If parsing fails, fall back to the raw value.
                pass
        path = path.split("?", 1)[0]
        return not any(
            path.startswith(prefix) for prefix in self.excluded_path_prefixes
        )


def set_uvicorn_logging_configs(server_args=None):
    from uvicorn.config import LOGGING_CONFIG

    LOGGING_CONFIG["formatters"]["default"]["fmt"] = (
        "[%(asctime)s] %(levelprefix)s %(message)s"
    )
    LOGGING_CONFIG["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    LOGGING_CONFIG["formatters"]["access"]["fmt"] = (
        '[%(asctime)s] %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    LOGGING_CONFIG["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"

    _configure_uvicorn_access_log_filter(LOGGING_CONFIG, server_args)


def _configure_uvicorn_access_log_filter(
    uvicorn_logging_config: dict, server_args=None
):
    """Configure uvicorn access log path filter into uvicorn LOGGING_CONFIG.

    This optionally filters uvicorn access logs (e.g., suppress noisy /metrics polling).

    Args:
        uvicorn_logging_config: The dict-like LOGGING_CONFIG from uvicorn.
        server_args: Parsed server args object that may contain:
            - uvicorn_access_log_exclude_prefixes (list[str] | tuple[str] | None)
    """
    # Optionally filter uvicorn access logs (e.g., suppress noisy /metrics polling).
    if server_args is None:
        return

    filter_name = "sglang_uvicorn_access_path_filter"

    excluded_prefixes = getattr(
        server_args, "uvicorn_access_log_exclude_prefixes", None
    )
    if not excluded_prefixes:
        return

    # Normalize: accept list/tuple; treat a single string as one prefix (not an iterable of chars).
    if isinstance(excluded_prefixes, str):
        excluded_prefixes = [excluded_prefixes]

    # De-duplicate while keeping order; drop empty prefixes.
    excluded_prefixes = [p for p in excluded_prefixes if p]
    excluded_prefixes = list(dict.fromkeys(excluded_prefixes))
    if not excluded_prefixes:
        return

    uvicorn_logging_config.setdefault("filters", {})
    uvicorn_logging_config["filters"][filter_name] = {
        "()": "sglang.srt.entrypoints.server_utils.UvicornAccessLogFilter",
        "excluded_path_prefixes": excluded_prefixes,
    }

    # Attach filter to access handler and/or uvicorn.access logger (best-effort across uvicorn versions).
    handlers = uvicorn_logging_config.get("handlers", {})
    if "access" in handlers:
        filters_list = handlers["access"].setdefault("filters", [])
        if not isinstance(filters_list, list):
            filters_list = list(filters_list)
            handlers["access"]["filters"] = filters_list
        if filter_name not in filters_list:
            filters_list.append(filter_name)

    loggers_cfg = uvicorn_logging_config.get("loggers", {})
    if "uvicorn.access" in loggers_cfg:
        filters_list = loggers_cfg["uvicorn.access"].setdefault("filters", [])
        if not isinstance(filters_list, list):
            filters_list = list(filters_list)
            loggers_cfg["uvicorn.access"]["filters"] = filters_list
        if filter_name not in filters_list:
            filters_list.append(filter_name)


def build_server_info(server_args, scheduler_info: Dict[str, Any]) -> Dict[str, Any]:
    """Build server metadata shared by HTTP and native gRPC.

    Callers add transport-specific fields and serialize the result.
    """
    result = redact_server_args_secrets(server_args.resolved_dict())
    result["launch_command"] = server_args.launch_command
    result.update(scheduler_info)
    result["kv_events"] = describe_kv_events_publisher(server_args)
    # A PD prefill answers a request naming no bootstrap host and asking for at
    # most one token by itself; sgl-router reads this before sending one.
    result["prefill_answers_alone"] = (
        server_args.disaggregation_transfer_backend != "fake"
    )
    return result


def build_model_info_fields(
    model_config, server_args, mm_processor=None
) -> Dict[str, Any]:
    """The `/model_info` fields that describe the loaded model: its
    modalities, `model_type`, `architectures` and, when the model has an
    embedding spec, its resolved embedding plan.

    Shared by the HTTP server and the Rust frontend's launch configuration.
    Only the multimodal processor knows whether the model takes video, so
    `has_video_understanding` is reported only where the caller holds one;
    a client reads an absent field as "no claim", never as "no video".
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.configs.embedding_model_spec import resolved_embedding_plan

    result = {
        "has_image_understanding": model_config.is_image_understandable_model,
        "has_audio_understanding": model_config.is_audio_understandable_model,
        "model_type": getattr(model_config.hf_config, "model_type", None),
        "architectures": getattr(model_config.hf_config, "architectures", None),
        # "hf_config": model_config.hf_config.to_dict(),
    }
    if not model_config.is_multimodal:
        result["has_video_understanding"] = False
    elif mm_processor is not None:
        result["has_video_understanding"] = mm_processor.supports_video_input()
    embedding_model_spec = getattr(model_config, "embedding_model_spec", None)
    if embedding_model_spec is not None:
        result["embedding"] = resolved_embedding_plan(
            embedding_model_spec,
            config=resolving_view(server_args),
            model_config=model_config,
        )
    if getattr(server_args, "enable_mongrel_kv_dir", None) is not None:
        from sglang.srt.mem_cache.mongrelkv import describe_mongrel_kv_capabilities

        result["mongrel_kv"] = describe_mongrel_kv_capabilities(
            model_config=model_config,
            server_args=server_args,
        )
    return result


def make_metrics_only_asgi_app():
    """Return ``(asgi_app, renderer)`` serving offloaded Prometheus ``/metrics`` alone (GET/HEAD).

    Every other path — including ``/metrics/`` and subpaths, OpenAPI docs,
    health probes, and inference routes — returns 404 with no redirects.
    ASGI lifespan shutdown closes the exposition helper subprocess.
    """
    from sglang.srt.observability.prometheus_exposition import (
        PrometheusExpositionProcess,
        make_offloaded_metrics_app,
    )

    renderer = PrometheusExpositionProcess()
    prometheus_app = make_offloaded_metrics_app(renderer)

    async def metrics_only_app(scope, receive, send):
        scope_type = scope["type"]
        if scope_type == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await renderer.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope_type != "http":
            return

        if scope["path"] != "/metrics":
            body = b"Not Found"
            await send(
                {
                    "type": "http.response.start",
                    "status": 404,
                    "headers": [
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        method = scope["method"]
        if method not in ("GET", "HEAD"):
            body = b"Method Not Allowed"
            await send(
                {
                    "type": "http.response.start",
                    "status": 405,
                    "headers": [
                        (b"allow", b"GET, HEAD"),
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        if method == "HEAD":
            # Forward response headers verbatim while suppressing body bytes.
            async def send_head(message):
                if message["type"] == "http.response.body":
                    await send(
                        {
                            "type": "http.response.body",
                            "body": b"",
                            "more_body": False,
                        }
                    )
                else:
                    await send(message)

            await prometheus_app(scope, receive, send_head)
            return

        await prometheus_app(scope, receive, send)

    return metrics_only_app, renderer


@dataclass(frozen=True)
class DedicatedMetricsServerHandle:
    """Bound port, worker thread, and exposition renderer for a metrics server."""

    port: int
    thread: threading.Thread
    renderer: Any


def reserve_metrics_socket(host: str, port: int) -> socket.socket:
    """Bind ``host:port`` for the dedicated metrics server before model load.

    Mirrors ``http_server._reserve_http_socket`` (``SO_REUSEADDR``, bound
    without ``listen()`` so ``connect()`` gets ``ECONNREFUSED`` until uvicorn
    starts, and non-inheritable so ``spawn``-ed child processes never hold the
    descriptor). Deliberate differences from ``_reserve_http_socket``:

    1. Fails fast on ``OSError`` with a message naming ``--metrics-server-port``
       instead of warning and falling back, so an occupied metrics port fails
       launch before model load.
    2. Clears ``IPV6_V6ONLY`` on wildcard ``::`` so both IPv4 and IPv6 scrapers
       can reach the metrics port (matching the Rust frontend's listener and
       multi-worker uvicorn on dual-stack hosts).
    3. Resolves non-IP hostnames explicitly via ``_get_addrinfos_for_bind`` and
       binds the first resolved address family (matching ``try_bind_socket``,
       rather than returning ``None`` or binding every address a hostname
       resolves to; pass a literal IP such as ``0.0.0.0`` or ``::`` for
       explicit wildcard binding).

    Note: on Linux, a non-listening ``SO_REUSEADDR`` bind blocks pickers that
    probe without ``SO_REUSEADDR`` (such as ``get_free_port_below_ephemeral``),
    so random port allocation skips it; deterministic derived ports checked via
    ``is_port_available`` (which sets ``SO_REUSEADDR``) still rely on
    ``PortArgs.init_new``'s explicit collision check.
    """
    import ipaddress

    from sglang.srt.utils.network import NetworkAddress, _get_addrinfos_for_bind

    def _bind_one(
        family: int,
        socktype: int,
        proto: int,
        sockaddr: tuple,
        *,
        dual_stack_v6: bool,
    ) -> socket.socket:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.set_inheritable(False)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6 and dual_stack_v6:
                try:
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                except OSError as err:
                    logger.warning(
                        f"Could not clear IPV6_V6ONLY on metrics socket "
                        f"{sockaddr}: {err}; IPv4 scrapers may not reach it"
                    )
            sock.bind(sockaddr)
            return sock
        except BaseException:
            sock.close()
            raise

    display_addr = NetworkAddress(host, port).to_host_port_str()
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        try:
            return _bind_one(
                family,
                socket.SOCK_STREAM,
                0,
                (host, port),
                dual_stack_v6=(family == socket.AF_INET6 and ip_obj.is_unspecified),
            )
        except OSError as err:
            raise OSError(
                err.errno,
                f"Could not bind --metrics-server-port on {display_addr}: "
                f"{err.strerror or err}",
            ) from err

    last_err: Optional[OSError] = None
    for family, socktype, proto, _, sockaddr in _get_addrinfos_for_bind(host, port):
        try:
            is_v6_unspecified = (
                family == socket.AF_INET6
                and isinstance(sockaddr[0], str)
                and ipaddress.ip_address(sockaddr[0]).is_unspecified
            )
            return _bind_one(
                family,
                socktype,
                proto,
                sockaddr,
                dual_stack_v6=is_v6_unspecified,
            )
        except OSError as err:
            last_err = err

    raise OSError(
        last_err.errno if last_err is not None else None,
        f"Could not bind --metrics-server-port on {display_addr}: "
        f"{(last_err.strerror or last_err) if last_err is not None else 'no address resolved'}",
    ) from last_err


@contextmanager
def dedicated_metrics_server(
    host: str,
    port: int,
    *,
    reserved_socket: Optional[socket.socket] = None,
    startup_timeout: float = 10.0,
    shutdown_timeout: float = 5.0,
) -> Iterator[DedicatedMetricsServerHandle]:
    """Run a metrics-only HTTP server in a daemon thread with bounded cleanup.

    Uses ``reserved_socket`` if pre-bound during startup, otherwise binds the
    listening socket synchronously before starting the thread so bind failures
    (such as ``EADDRINUSE``) raise before the main API server starts.
    """
    import asyncio

    import uvicorn

    from sglang.srt.utils.network import NetworkAddress

    sock = (
        reserved_socket
        if reserved_socket is not None
        else reserve_metrics_socket(host, port)
    )
    bound_port = sock.getsockname()[1]
    ready = threading.Event()
    startup_error: list[BaseException] = []

    class _MetricsUvicornServer(uvicorn.Server):
        def install_signal_handlers(self) -> None:
            # The main process owns SIGINT/SIGTERM; never register from a helper thread.
            return

        async def startup(self, sockets=None) -> None:
            await super().startup(sockets=sockets)
            if self.started:
                ready.set()

    metrics_app, renderer = make_metrics_only_asgi_app()
    config = uvicorn.Config(
        metrics_app,
        host=host,
        port=bound_port,
        timeout_keep_alive=envs.SGLANG_TIMEOUT_KEEP_ALIVE.get(),
        loop="asyncio",
        log_config=None,
        log_level="warning",
        access_log=False,
    )
    server = _MetricsUvicornServer(config=config)

    def run_server() -> None:
        try:
            asyncio.run(server.serve(sockets=[sock]))
        except BaseException as exc:
            startup_error.append(exc)
            logger.error(f"Dedicated metrics server failed: {exc}")
        finally:
            ready.set()
            logger.info(
                f"Dedicated metrics server stopped at "
                f"{NetworkAddress(host, bound_port).to_host_port_str()}"
            )

    thread = threading.Thread(
        target=run_server, daemon=True, name="metrics-http-server"
    )
    thread.start()

    if not ready.wait(timeout=startup_timeout):
        server.should_exit = True
        thread.join(timeout=shutdown_timeout)
        with suppress(OSError):
            sock.close()
        raise TimeoutError(
            f"Dedicated metrics server did not start within {startup_timeout}s on "
            f"{NetworkAddress(host, bound_port).to_host_port_str()}"
        )

    if startup_error or not server.started:
        server.should_exit = True
        thread.join(timeout=shutdown_timeout)
        with suppress(OSError):
            sock.close()
        if startup_error:
            raise startup_error[0]
        raise RuntimeError(
            f"Dedicated metrics server failed to start on "
            f"{NetworkAddress(host, bound_port).to_host_port_str()}"
        )

    logger.info(
        f"Dedicated metrics server started at "
        f"{NetworkAddress(host, bound_port).to_host_port_str()}"
    )
    try:
        yield DedicatedMetricsServerHandle(
            port=bound_port, thread=thread, renderer=renderer
        )
    finally:
        server.should_exit = True
        thread.join(timeout=shutdown_timeout)
        if thread.is_alive():
            logger.warning(
                f"Dedicated metrics server thread did not exit within {shutdown_timeout}s"
            )
            helper = renderer._helper
            if helper is not None and helper.proc.returncode is None:
                with suppress(ProcessLookupError, OSError):
                    helper.proc.terminate()
        with suppress(OSError):
            sock.close()


def launch_dummy_health_check_server(
    host, port, enable_metrics, *, mount_metrics: bool = True
):
    import asyncio

    import uvicorn
    from fastapi import FastAPI, Response

    from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
    from sglang.srt.utils.network import NetworkAddress

    app = FastAPI(**fastapi_telemetry_disabled_kwargs())

    @app.get("/ping")
    async def ping():
        """Could be used by the checkpoint-engine update script to confirm the server is up."""
        return Response(status_code=200)

    @app.get("/health")
    async def health():
        """Check the health of the http server."""
        return Response(status_code=200)

    @app.get("/health_generate")
    async def health_generate():
        """Check the health of the http server."""
        return Response(status_code=200)

    # Add prometheus middleware
    if enable_metrics:
        if mount_metrics:
            add_prometheus_middleware(app)
        enable_func_timer()

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        timeout_keep_alive=envs.SGLANG_TIMEOUT_KEEP_ALIVE.get(),
        loop="auto",
        log_config=None,
        log_level="warning",
    )
    server = uvicorn.Server(config=config)

    # Run server in a background daemon thread with its own event loop
    # This prevents blocking the main thread while still serving health checks
    def run_server():
        try:
            asyncio.run(server.serve())
        except Exception as e:
            logger.error(f"Dummy health check server failed to start: {e}")
            raise
        finally:
            logger.info(
                f"Dummy health check server stopped at {NetworkAddress(host, port).to_host_port_str()}"
            )

    thread = threading.Thread(
        target=run_server, daemon=True, name="health-check-server"
    )
    thread.start()
    logger.info(
        f"Dummy health check server started in background thread at {NetworkAddress(host, port).to_host_port_str()}"
    )
