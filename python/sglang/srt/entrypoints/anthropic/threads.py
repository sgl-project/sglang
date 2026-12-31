"""Anthropic message threads (beta ``message-threads-2026-08-12``) on ``/v1/messages``.

https://platform.claude.com/docs/en/build-with-claude/message-threads

Off unless ``--anthropic-thread-cache-mb`` is set. Conversations stay in this process, so
after a restart, expiry, eviction or on another replica a ``continue`` answers
``thread_not_found`` and the client sends the whole conversation again.
"""

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict, deque
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional, Union

import msgspec
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicMessage,
    AnthropicMessagesRequest,
)
from sglang.srt.utils.json_response import dumps_json, loads_json

logger = logging.getLogger(__name__)

# Anthropic asks clients to plan for 5 minutes and keeps a thread at most 1 hour.
_IDLE_SECONDS = 600
_MAX_THREADS = 1024
_THREAD_BETA = "message-threads-2026-08-12"
# Anthropic's fixed fields that this server reads: every continue must repeat them.
_FIXED_FIELDS = {"model", "tool_choice", "thinking", "output_config"}

_Serve = Callable[
    [AnthropicMessagesRequest, Request],
    Awaitable[Union[JSONResponse, StreamingResponse]],
]


class _Thread(msgspec.Struct):
    system: Any
    tools: Any
    messages: list[AnthropicMessage]  # the last reply included
    fixed: dict[str, Any]
    size: int  # JSON bytes received and replied, what the budget counts
    stored_at: float
    in_flight: bool = False


class AnthropicThreads:
    def __init__(self, max_bytes: int):
        self._max_bytes = max_bytes
        # Keyed by (client, reply id), oldest first.
        self._threads: OrderedDict[tuple[bytes, str], _Thread] = OrderedDict()
        self._bytes = 0
        self._continued: deque[tuple[bytes, str]] = deque(maxlen=_MAX_THREADS)
        self._timer: Optional[asyncio.TimerHandle] = None

    async def handle(
        self, request: AnthropicMessagesRequest, raw_request: Request, serve: _Serve
    ) -> Union[JSONResponse, StreamingResponse]:
        """Answer a request carrying ``thread``; ``serve`` runs a stateless one."""
        kind = request.thread.get("type")
        if not self._max_bytes or kind not in ("create", "continue"):
            return _error(
                400,
                "invalid_request_error",
                "This server does not support this thread request. "
                "Send the full conversation without thread.",
                "thread_unsupported_request",
            )
        # One client cannot continue another's thread; only the digest is kept.
        client = hashlib.sha256(
            dumps_json(
                [
                    raw_request.headers.get("authorization"),
                    raw_request.headers.get("x-api-key"),
                    request.cache_salt,
                ]
            )
        ).digest()
        betas = sorted(
            beta.strip()
            for header in raw_request.headers.getlist("anthropic-beta")
            for beta in header.split(",")
        )
        if _THREAD_BETA not in betas:
            return _error(
                400,
                "invalid_request_error",
                f"Set anthropic-beta: {_THREAD_BETA} to use message threads.",
            )
        fixed = request.model_dump(include=_FIXED_FIELDS) | {"anthropic-beta": betas}
        size = len(await raw_request.body())
        full = request.model_copy(update={"thread": None})
        parent, held = None, None

        if kind == "continue":
            previous = request.thread.get("previous_message_id")
            if not isinstance(previous, str) or not previous.startswith("msg_"):
                return _error(
                    400,
                    "invalid_request_error",
                    "thread.previous_message_id must be the id of a response.",
                )
            if request.model_fields_set & {"system", "tools"}:
                return _error(
                    400,
                    "invalid_request_error",
                    "A thread keeps the system and tools it was created with; "
                    "leave them out of a continue request.",
                )
            if not request.messages or request.messages[0].role == "assistant":
                return _error(
                    400,
                    "invalid_request_error",
                    "A continue request sends only the messages after the previous response.",
                )
            self._trim()
            parent = (client, previous)
            if parent in self._continued:
                return _error(
                    400,
                    "invalid_request_error",
                    "This response was already continued.",
                    "thread_already_continued",
                )
            held = self._threads.get(parent)
            if held is None:
                return _error(
                    404,
                    "not_found_error",
                    "No thread state was found for the requested previous_message_id. "
                    "Replay the full conversation with thread create to start a new Thread.",
                    "thread_not_found",
                )
            if held.in_flight:
                return _error(
                    400,
                    "invalid_request_error",
                    "Another continue request from this response is still running.",
                    "thread_continue_in_flight",
                )
            changed = sorted(name for name in fixed if fixed[name] != held.fixed[name])
            if changed:
                return _error(
                    400,
                    "invalid_request_error",
                    "These fields differ from the request that created the thread: "
                    + ", ".join(changed),
                    "thread_fingerprint_mismatch",
                )
            full.system, full.tools = held.system, held.tools
            full.messages = held.messages + request.messages
            size += held.size
            held.in_flight = True

        def remember(reply: dict[str, Any]) -> None:
            self._remember(client, parent, full, fixed, size, reply)

        def release() -> None:
            # A turn that failed or was dropped leaves the thread continuable.
            if held is not None:
                held.in_flight = False

        streaming = False
        try:
            response = await serve(full, raw_request)
            if isinstance(response, StreamingResponse):
                streaming = True
                response.body_iterator = _record_stream(
                    response.body_iterator, remember, release
                )
            elif response.status_code == 200:
                remember(loads_json(response.body))
        finally:
            # A stream releases the thread itself, when it ends.
            if not streaming:
                release()
        return response

    def _remember(
        self,
        client: bytes,
        parent: Optional[tuple[bytes, str]],
        request: AnthropicMessagesRequest,
        fixed: dict[str, Any],
        size: int,
        reply: dict[str, Any],
    ) -> None:
        """The client has the whole reply: use up its parent and store the new state."""
        if parent is not None:
            self._drop(parent)
            self._continued.append(parent)
        content = reply["content"]
        # Anthropic stores no reply whose tool call max_tokens cut off.
        if reply["stop_reason"] == "max_tokens" and any(
            block["type"] == "tool_use" for block in content
        ):
            return
        size += len(dumps_json(content))
        if size > self._max_bytes:
            return
        message = AnthropicMessage(role="assistant", content=content)
        self._threads[client, reply["id"]] = _Thread(
            request.system,
            request.tools,
            [*request.messages, message],
            fixed,
            size,
            time.monotonic(),
        )
        self._bytes += size
        self._trim()
        self._expire_later()

    def _expire_later(self) -> None:
        """Drop idle threads even if no other request arrives."""
        if self._timer is None and self._threads:
            oldest = next(iter(self._threads.values()))
            self._timer = asyncio.get_running_loop().call_later(
                oldest.stored_at + _IDLE_SECONDS - time.monotonic(), self._on_timer
            )

    def _on_timer(self) -> None:
        self._timer = None
        self._trim()
        self._expire_later()

    def _trim(self) -> None:
        expired = time.monotonic() - _IDLE_SECONDS
        while self._threads:
            key, oldest = next(iter(self._threads.items()))
            if (
                oldest.stored_at > expired
                and self._bytes <= self._max_bytes
                and len(self._threads) <= _MAX_THREADS
            ):
                return
            self._drop(key)

    def _drop(self, key: tuple[bytes, str]) -> None:
        held = self._threads.pop(key, None)
        if held is not None:
            self._bytes -= held.size


async def _record_stream(
    frames: AsyncGenerator[str, None],
    remember: Callable[[dict[str, Any]], None],
    release: Callable[[], None],
) -> AsyncGenerator[str, None]:
    """Pass the SSE frames through and rebuild the reply the client assembles from them."""
    reply: dict[str, Any] = {"content": [], "stop_reason": None}
    pieces: dict[tuple[int, str], list[str]] = {}
    failed = False
    try:
        async for frame in frames:
            event = loads_json(frame.partition("\ndata: ")[2])
            kind = event["type"]
            if kind == "message_start":
                reply["id"] = event["message"]["id"]
            elif kind == "content_block_start":
                reply["content"].append(event["content_block"])
            elif kind == "content_block_delta":
                delta = event["delta"]
                del delta["type"]
                for field, piece in delta.items():
                    pieces.setdefault((event["index"], field), []).append(piece)
            elif kind == "message_delta":
                reply["stop_reason"] = event["delta"]["stop_reason"]
            elif kind == "error":
                failed = True
            elif kind == "message_stop" and not failed:
                # Stored before the client sees message_stop, so it can continue at once.
                try:
                    for (index, field), parts in pieces.items():
                        block = reply["content"][index]
                        if field == "partial_json":
                            block["input"] = loads_json("".join(parts))
                        else:
                            block[field] = "".join(parts)
                    remember(reply)
                except ValueError as e:
                    logger.warning("Message thread not stored: %s", type(e).__name__)
            yield frame
    finally:
        release()
        await frames.aclose()


def _error(
    status_code: int, error_type: str, message: str, error_code: Optional[str] = None
) -> JSONResponse:
    error: dict[str, Any] = {"type": error_type, "message": message}
    if error_code is not None:
        error["details"] = {"error_code": error_code}
    return JSONResponse(
        status_code=status_code, content={"type": "error", "error": error}
    )
