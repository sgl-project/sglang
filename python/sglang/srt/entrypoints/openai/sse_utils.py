"""SSE chunk building utilities for OpenAI chat completions streaming."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, AsyncIterator, List, Optional, TypeVar, Union

import msgspec
from fastapi import HTTPException

_TChunk = TypeVar("_TChunk")

_SSE_DATA_B = b"data: "
_SSE_NL_B = b"\n\n"


class StreamDelta(msgspec.Struct, omit_defaults=True):
    """Delta content for streaming responses.

    OpenAI Python SDK's ChoiceDelta does not declare reasoning_content; it is
    surfaced via pydantic `extra`, so a missing key makes
    `data.reasoning_content` raise AttributeError on the client. It is required
    and serialized as null, except under the K3 streaming format, which passes
    UNSET: there a present reasoning_content must be a string.
    """

    reasoning_content: Union[Optional[str], msgspec.UnsetType]
    role: Optional[str] = None
    content: Optional[str] = None


class ToolCallStreamDelta(StreamDelta):
    """A delta that also carries raw tool-call entries, which only the web
    search loop forwards; ordinary deltas have no such field to encode."""

    tool_calls: Optional[List[dict]] = None


class StreamChoice(msgspec.Struct):
    """A single choice in a streaming response. No omit_defaults: the
    finish_reason key has to appear on every frame."""

    index: int
    delta: StreamDelta
    logprobs: Optional[dict] = None
    finish_reason: Optional[str] = None
    matched_stop: Union[None, int, str] = None
    usage: Union[dict, msgspec.UnsetType] = msgspec.UNSET
    internal_content: Union[list[dict], msgspec.UnsetType] = msgspec.UNSET


class StreamChunk(msgspec.Struct, omit_defaults=True):
    """A complete streaming chunk."""

    id: str
    object: str
    created: int
    model: str
    choices: List[StreamChoice]
    usage: Optional[dict] = None


_stream_encoder = msgspec.json.Encoder()


def build_sse_content(
    chunk_id: str,
    created: int,
    model: str,
    index: int,
    role: Optional[str] = None,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    tool_calls: Optional[List[dict]] = None,
    finish_reason: Optional[str] = None,
    logprobs: Optional[dict] = None,
    matched_stop: Union[None, int, str] = None,
    usage: Optional[dict] = None,
    internal_content: Optional[list[dict]] = None,
    choice_usage: Optional[dict] = None,
    omit_null_reasoning: bool = False,
) -> str:
    """Build an SSE chunk string for content/reasoning updates.

    Args:
        chunk_id: Request ID for this chunk
        created: Unix timestamp
        model: Model name
        index: Choice index
        role: Message role (usually "assistant")
        content: Text content delta
        reasoning_content: Reasoning/thinking content delta
        tool_calls: Raw tool-call delta entries
        finish_reason: Finish reason if done
        logprobs: Log probabilities if requested
        matched_stop: Stop token/string that was matched
        usage: Token usage statistics

    Returns:
        SSE-formatted string "data: {...}\\n\\n"
    """
    if reasoning_content is None and omit_null_reasoning:
        reasoning_content = msgspec.UNSET
    if tool_calls is None:
        delta = StreamDelta(
            role=role, content=content, reasoning_content=reasoning_content
        )
    else:
        delta = ToolCallStreamDelta(
            role=role,
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )
    choice = StreamChoice(
        index=index,
        delta=delta,
        logprobs=logprobs,
        finish_reason=finish_reason,
        matched_stop=matched_stop,
        usage=choice_usage if choice_usage is not None else msgspec.UNSET,
        internal_content=internal_content
        if internal_content is not None
        else msgspec.UNSET,
    )
    chunk = StreamChunk(
        id=chunk_id,
        object="chat.completion.chunk",
        created=created,
        model=model,
        choices=[choice],
        usage=usage,
    )
    return (_SSE_DATA_B + _stream_encoder.encode(chunk) + _SSE_NL_B).decode()


def maybe_raise_prestream_503(
    out_or_items: Any,
    *,
    stream_started: bool,
    tokenizer_manager: Any,
    rid: Any,
    abort_siblings: bool = False,
) -> None:
    """Raise genuine HTTP 503 before the first SSE chunk if scheduler aborted with 503."""
    if stream_started:
        return
    items = out_or_items if isinstance(out_or_items, list) else [out_or_items]
    for item in items:
        if not isinstance(item, dict):
            continue
        meta_info = item.get("meta_info") or {}
        finish_reason = meta_info.get("finish_reason")
        if (
            isinstance(finish_reason, dict)
            and finish_reason.get("type") == "abort"
            and finish_reason.get("status_code") == HTTPStatus.SERVICE_UNAVAILABLE
            and meta_info.get("completion_tokens", 0) == 0
        ):
            if abort_siblings or isinstance(rid, list):
                rids = rid if isinstance(rid, list) else [rid]
                for r in rids:
                    if r:
                        tokenizer_manager.abort_request(r)
            raise HTTPException(
                status_code=int(HTTPStatus.SERVICE_UNAVAILABLE),
                detail=finish_reason.get("message", "Generation aborted."),
            )


async def prepull_sse_stream(
    stream_gen: AsyncIterator[_TChunk],
) -> AsyncIterator[_TChunk]:
    """Pull the first chunk before returning StreamingResponse so pre-stream errors raise HTTP status."""
    try:
        first_chunk = await stream_gen.__anext__()
    except StopAsyncIteration:

        async def _empty_stream() -> AsyncIterator[_TChunk]:
            if False:
                yield first_chunk  # pragma: no cover

        return _empty_stream()

    async def _prepend_first_chunk() -> AsyncIterator[_TChunk]:
        try:
            yield first_chunk
            async for chunk in stream_gen:
                yield chunk
        finally:
            aclose = getattr(stream_gen, "aclose", None)
            if aclose is not None:
                await aclose()

    return _prepend_first_chunk()
