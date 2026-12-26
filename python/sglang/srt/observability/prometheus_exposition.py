"""Serve Prometheus ``/metrics`` without blocking the HTTP event loop.

``prometheus_client.make_asgi_app`` renders the multiprocess registry inline: tens
of milliseconds of pure Python that hold the GIL, during which the tokenizer
manager streams no tokens to any client. A scraper polling every second then
shows up as a periodic inter-token stall on every running request. Here a
long-lived helper process runs the same ``MultiProcessCollector`` on
``PROMETHEUS_MULTIPROC_DIR`` and the endpoint only awaits its pipe.

NaN-valued samples ("no data" gauges, e.g. ``sglang:fwd_occupancy``) are
dropped from the replies: JSON-based scrapers reject NaN.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import sys
from typing import List, Optional, Tuple
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)

# Covers a cold helper start (importing prometheus_client) plus one render, which
# takes tens of milliseconds; a helper that misses it is treated as hung.
_EXCHANGE_TIMEOUT_S = 5.0
# Waiting for the pipe outlasts one stuck exchange, so callers queued behind a
# silent helper are served by its replacement instead of failing with it.
_LOCK_TIMEOUT_S = 2 * _EXCHANGE_TIMEOUT_S
# A header announcing more than this is a desynchronized pipe, not a page.
_MAX_FRAME_BYTES = 256 << 20

# The helper imports only prometheus_client: importing sglang would pull in torch.
# Replies go out on a dedicated pipe (fd in argv[1]); the helper's stdout and stderr
# are the server's, so nothing it prints (even a sitecustomize at interpreter start)
# can desynchronize the framing.
_HELPER_SOURCE = """
import json, math, os, struct, sys
out = os.fdopen(int(sys.argv[1]), "wb")
from prometheus_client import CollectorRegistry, multiprocess
from prometheus_client.exposition import _bake_output

class _NanFilteringRegistry:
    # NaN is a "no data" sentinel some gauges carry (e.g. sglang:fwd_occupancy);
    # JSON-based scrapers reject it, so drop those samples from the reply only
    # -- the multiprocess files keep the marker for other readers.
    def __init__(self, registry):
        self._registry = registry

    def collect(self):
        for metric in self._registry.collect():
            samples = [
                s
                for s in metric.samples
                if not (isinstance(s.value, float) and math.isnan(s.value))
            ]
            if not samples:
                continue
            metric.samples = samples
            yield metric

    def restricted_registry(self, names):
        # _bake_output calls this for name[]-filtered scrapes.
        return _NanFilteringRegistry(self._registry.restricted_registry(names))

registry = CollectorRegistry()
multiprocess.MultiProcessCollector(registry)
registry = _NanFilteringRegistry(registry)
inp = sys.stdin.buffer
while True:
    size = inp.read(4)
    if len(size) < 4:
        break
    request = json.loads(inp.read(struct.unpack("<I", size)[0]))
    status, headers, body = _bake_output(
        registry, request["accept"], request["accept_encoding"], request["params"], False
    )
    meta = json.dumps({"status": status, "headers": headers}).encode()
    out.write(struct.pack("<II", len(meta), len(body)) + meta + body)
    out.flush()
"""

Rendered = Tuple[str, List[Tuple[str, str]], bytes]


def _retrieve_outcome(task: asyncio.Future) -> None:
    """Done callback for a task nobody awaits: an exception it ends with is not
    reported as never retrieved."""
    if not task.cancelled():
        task.exception()


class _Helper:
    """A running helper: requests on its stdin, replies on ``reader``."""

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        reader: asyncio.StreamReader,
        transport: asyncio.ReadTransport,
    ) -> None:
        self.proc = proc
        self.reader = reader
        self.transport = transport

    @classmethod
    async def start(cls) -> _Helper:
        read_fd, write_fd = os.pipe()
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                _HELPER_SOURCE,
                str(write_fd),
                stdin=asyncio.subprocess.PIPE,
                pass_fds=(write_fd,),
            )
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
        reader = asyncio.StreamReader()
        try:
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader),
                os.fdopen(read_fd, "rb", buffering=0),
            )
        except BaseException:
            proc.kill()
            raise
        return cls(proc, reader, transport)

    def kill(self) -> None:
        if self.proc.returncode is None:
            self.proc.kill()
        self.transport.close()


class PrometheusExpositionProcess:
    """Renders the multiprocess registry in a helper process, one request at a time.

    The helper starts on the first request and exits when its stdin closes: on
    ``aclose()`` or with this process. An exchange that raises or misses
    ``_EXCHANGE_TIMEOUT_S`` kills the helper, fails that request, and the next
    request starts a new one. A request waits at most ``_LOCK_TIMEOUT_S`` for the
    pipe and leaves nothing behind if it gives up there, so callers that time out
    against a slow helper do not pile up exchanges. A caller that is cancelled
    mid-exchange leaves that one exchange running, so a healthy helper is kept. The
    helper belongs to the event loop and process that started it; another loop or a
    forked child starts its own.
    """

    def __init__(self) -> None:
        # Same startup check as MultiProcessCollector, which now runs in the helper.
        path = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        if not path or not os.path.isdir(path):
            raise ValueError(
                f"env PROMETHEUS_MULTIPROC_DIR is not set or not a directory: {path!r}"
            )
        self._helper: Optional[_Helper] = None
        self._lock: Optional[asyncio.Lock] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pid: Optional[int] = None

    async def render(self, accept: str, accept_encoding: str, params: dict) -> Rendered:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._pid != os.getpid():
            # A new event loop or a forked child: never touch the old helper, whose
            # pipes belong to another loop or are shared with the parent.
            self._loop, self._pid = loop, os.getpid()
            self._lock, self._helper = asyncio.Lock(), None
        lock = self._lock
        # Bounded; a caller that gives up or is cancelled here leaves nothing behind.
        await asyncio.wait_for(lock.acquire(), _LOCK_TIMEOUT_S)
        try:
            task = loop.create_task(
                self._exchange_owned(lock, accept, accept_encoding, params)
            )
        except BaseException:
            lock.release()
            raise
        # A reply nobody awaits is not reported as unhandled.
        task.add_done_callback(_retrieve_outcome)
        # Only the exchange that owns the pipe is shielded: a cancelled caller
        # leaves, and the exchange finishes and keeps the pipe in sync.
        return await asyncio.shield(task)

    async def aclose(self) -> None:
        """Stops the helper; the next ``render`` would start a new one."""
        helper, self._helper = self._helper, None
        if (
            helper is None
            or self._pid != os.getpid()
            or self._loop is not asyncio.get_running_loop()
        ):
            return
        if helper.proc.returncode is None:
            helper.proc.stdin.close()
            try:
                await asyncio.wait_for(helper.proc.wait(), _EXCHANGE_TIMEOUT_S)
            except asyncio.TimeoutError:
                helper.proc.kill()
                await helper.proc.wait()
        helper.transport.close()

    async def _exchange_owned(
        self, lock: asyncio.Lock, accept: str, accept_encoding: str, params: dict
    ) -> Rendered:
        """One exchange by the caller that acquired ``lock``; releases it."""
        try:
            return await asyncio.wait_for(
                self._exchange(accept, accept_encoding, params),
                _EXCHANGE_TIMEOUT_S,
            )
        except BaseException as exc:
            # The pipe may hold a partial reply; never reuse it.
            helper, self._helper = self._helper, None
            if helper is not None:
                helper.kill()
            logger.warning(
                "Prometheus metrics helper pid %s dropped after %r; "
                "the next scrape starts a new one",
                helper.proc.pid if helper is not None else None,
                exc,
            )
            raise
        finally:
            lock.release()

    async def _exchange(
        self, accept: str, accept_encoding: str, params: dict
    ) -> Rendered:
        if self._helper is not None and self._helper.proc.returncode is not None:
            self._helper.kill()  # exited between requests: release its pipe
            self._helper = None
        if self._helper is None:
            self._helper = await _Helper.start()
        helper = self._helper
        request = json.dumps(
            {"accept": accept, "accept_encoding": accept_encoding, "params": params}
        ).encode()
        helper.proc.stdin.write(struct.pack("<I", len(request)) + request)
        await helper.proc.stdin.drain()
        meta_size, body_size = struct.unpack("<II", await helper.reader.readexactly(8))
        if max(meta_size, body_size) > _MAX_FRAME_BYTES:
            raise ValueError(
                f"bad frame from metrics helper: meta {meta_size} B, body {body_size} B"
            )
        meta = json.loads(await helper.reader.readexactly(meta_size))
        body = await helper.reader.readexactly(body_size)
        return meta["status"], [tuple(h) for h in meta["headers"]], body


def make_offloaded_metrics_app(renderer: PrometheusExpositionProcess):
    """ASGI app equivalent to ``prometheus_client.make_asgi_app`` for the
    multiprocess registry, rendered by ``renderer``. A failed render answers 503; a
    client that leaves while its render waits for the helper's pipe gives up its
    place."""

    async def metrics_app(scope, receive, send):
        assert scope.get("type") == "http"
        # As make_asgi_app does; a client that is already gone gets nothing.
        message = await receive()
        if message.get("type") != "http.request":
            return
        headers = scope.get("headers", [])
        accept = ",".join(v.decode() for k, v in headers if k.lower() == b"accept")
        accept_encoding = ",".join(
            v.decode() for k, v in headers if k.lower() == b"accept-encoding"
        )
        params = parse_qs(scope.get("query_string", b"").decode())
        render = asyncio.ensure_future(renderer.render(accept, accept_encoding, params))
        # A server that does not cancel the handler when the client leaves (uvicorn)
        # says so only through the next message, http.disconnect.
        gone = asyncio.ensure_future(receive())
        gone.add_done_callback(_retrieve_outcome)
        try:
            await asyncio.wait({render, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not render.done() and gone.result().get("type") != "http.disconnect":
                await asyncio.wait({render})
        finally:
            gone.cancel()
            left = not render.done()
            if left:
                # The client left or this handler was cancelled. A render still
                # waiting for the pipe leaves nothing behind, so callers that gave
                # up during an outage are not served ahead of live ones after it;
                # an exchange that owns the pipe finishes in its own shielded task.
                render.cancel()
                render.add_done_callback(_retrieve_outcome)
        if left:
            return
        try:
            status, response_headers, body = render.result()
        except Exception as exc:
            # The renderer logged and dropped the helper; the next scrape retries.
            status, response_headers = (
                "503 Service Unavailable",
                [("Content-Type", "text/plain; charset=utf-8")],
            )
            body = f"metrics render failed: {exc!r}\n".encode()
        await send(
            {
                "type": "http.response.start",
                "status": int(status.split(" ")[0]),
                "headers": [(k.encode(), v.encode()) for k, v in response_headers],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return metrics_app
