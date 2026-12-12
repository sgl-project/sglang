"""HTTP delivery of local and remote activation-monitor scores."""

import asyncio
from contextlib import asynccontextmanager
from functools import wraps

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from yarl import URL

LOCAL_SCORES = "/_internal/monitor_scores"


class ScoreStream(StreamingResponse):
    def __init__(
        self, content, release, *, status_code=200, media_type="text/event-stream"
    ):
        super().__init__(content, status_code=status_code, media_type=media_type)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.release()


def mount_score_routes(app, scores, score_stream, route, max_streams, max_snapshots):
    # A query parameter also accepts IDs containing slashes or an empty string.
    async def lookup(
        rid: str,
        stream: bool = False,
        since: str | None = None,
        limit: int = 4096,
        scope: str = "output",
    ):
        if stream:
            return await score_stream(rid, since or "0", limit, scope)
        return await scores(rid, since, limit, scope)

    handlers = [
        ("/v1/monitor_scores/{rid}", scores),
        ("/v1/monitor_scores/{rid}/stream", score_stream),
        ("/v1/monitor_scores", lookup),
    ]
    if route is None:
        for path, handler in handlers:
            app.get(path)(handler)
        return

    import aiohttp

    @asynccontextmanager
    async def lifespan(app):
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=5),
        ) as client:
            app.state.score_client = client
            yield

    # An outbound stream must leave capacity for reads coming from other scorers.
    streams = asyncio.Semaphore(max_streams)
    snapshots = asyncio.Semaphore(max_snapshots)

    def routed(handler):
        @wraps(handler)
        async def read(rid, **params):
            try:
                address = await route.remote_address(rid)
            except (OSError, ValueError) as error:
                raise HTTPException(503, "Scorer membership unavailable") from error
            if address is None:
                return await handler(rid=rid, **params)
            stream = params.get("stream", handler is score_stream)
            query = {k: v for k, v in params.items() if v is not None}
            query.update(rid=rid, stream=str(stream).lower())
            host, port = address
            url = URL.build(scheme="http", host=host, port=port, path=LOCAL_SCORES)
            slots = streams if stream else snapshots
            if stream and slots.locked():
                raise HTTPException(503, "Too many active score streams")
            await slots.acquire()
            try:
                # Bound the wait for headers; an active SSE stream can stay open.
                async with asyncio.timeout(5):
                    upstream = await app.state.score_client.get(
                        url, params=query, allow_redirects=False
                    )
            except BaseException as error:
                slots.release()
                if isinstance(error, (aiohttp.ClientError, OSError)):
                    raise HTTPException(503, "Owning scorer unavailable") from error
                raise

            async def release():
                upstream.close()
                slots.release()

            return ScoreStream(
                upstream.content.iter_any(),
                release,
                status_code=upstream.status,
                media_type=upstream.content_type,
            )

        return read

    router = APIRouter(lifespan=lifespan)
    router.get(LOCAL_SCORES, include_in_schema=False)(lookup)
    for path, handler in handlers:
        router.get(path)(routed(handler))
    app.include_router(router)
