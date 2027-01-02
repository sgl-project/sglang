"""Pure-ASGI middleware that zstd-compresses whole response bodies.

Gated on `SGLANG_ENABLE_RESPONSE_COMPRESSION` and a request `Accept-Encoding`
that lists zstd.
"""

import asyncio

import zstandard
from starlette.datastructures import Headers, MutableHeaders

# Smaller bodies gain too little to pay for the trip to the executor.
_COMPRESS_MIN_BYTES = 64 * 1024


def _accepts_zstd(scope) -> bool:
    accept_encoding = ",".join(Headers(scope=scope).getlist("accept-encoding"))
    for coding in accept_encoding.split(","):
        name, sep, params = coding.partition(";")
        if name.strip().lower() != "zstd":
            continue
        if not sep:
            return True
        params = params.strip().lower()
        if not params.startswith("q="):
            return False
        try:
            return float(params[2:]) > 0
        except ValueError:
            return False
    return False


def _zstd_compress(body: bytes) -> bytes:
    return zstandard.ZstdCompressor().compress(body)


class ResponseCompressionMiddleware:
    """Compress response body per request header `Accept-Encoding`."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not _accepts_zstd(scope):
            return await self.app(scope, receive, send)

        # Hold the start until the first body: only a whole body is compressed.
        initial_message = None
        initial_headers = None
        started = False

        async def wrapped_send(message):
            nonlocal initial_message, initial_headers, started
            if started:
                return await send(message)
            if message["type"] == "http.response.start":
                # ASGI header names are lowercase; prometheus_client's app capitalizes them.
                headers = MutableHeaders(
                    raw=[(name.lower(), value) for name, value in message["headers"]]
                )
                content_type = (
                    headers.get("content-type", "").partition(";")[0].strip().lower()
                )
                if "content-encoding" in headers or content_type == "text/event-stream":
                    started = True
                    return await send(message)
                initial_message = message
                initial_headers = headers
                return
            if initial_message is None:
                return await send(message)
            started = True
            body = message.get("body", b"")
            if (
                message["type"] != "http.response.body"
                or message.get("more_body", False)
                or len(body) < _COMPRESS_MIN_BYTES
            ):
                await send(initial_message)
                return await send(message)

            # Compress off the event loop by releasing the GIL around the C compress.
            body = await asyncio.get_running_loop().run_in_executor(
                None, _zstd_compress, body
            )
            initial_headers["content-encoding"] = "zstd"
            initial_headers["content-length"] = str(len(body))
            initial_headers.add_vary_header("Accept-Encoding")
            await send({**initial_message, "headers": initial_headers.raw})
            await send({**message, "body": body})

        await self.app(scope, receive, wrapped_send)
