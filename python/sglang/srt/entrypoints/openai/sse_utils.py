"""SSE chunk building utilities for OpenAI chat completions streaming."""

from __future__ import annotations

from http import HTTPStatus
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Iterable,
    List,
    Optional,
    Protocol,
    TypeVar,
    Union,
    runtime_checkable,
)

import msgspec
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from sglang.srt.managers.io_struct import GenerateReqInput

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


@runtime_checkable
class _AsyncClosable(Protocol):
    async def aclose(self) -> Any: ...


@runtime_checkable
class _SupportsExactAbort(Protocol):
    def abort_request(self, rid: str = "", *, exact_match: bool = False) -> Any: ...


async def aclose_async_iterator(stream: Any) -> None:
    if isinstance(stream, _AsyncClosable):
        await stream.aclose()


class ClosingStreamingResponse(StreamingResponse):
    """Close ``body_iterator`` however and whenever streaming terminates.

    Starlette leaves ``body_iterator`` suspended when a send fails or when the
    client disconnects before body iteration begins, and on ASGI spec >= 2.4 it
    also skips the background task.
    """

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await aclose_async_iterator(self.body_iterator)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await aclose_async_iterator(self.body_iterator)


def _expected_batch_and_sample_count(obj: GenerateReqInput) -> int:
    batch_size = 1
    text = obj.text
    input_ids = obj.input_ids
    input_embeds = obj.input_embeds
    if isinstance(text, list):
        batch_size = len(text)
    elif isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
        batch_size = len(input_ids)
    elif (
        isinstance(input_embeds, list)
        and input_embeds
        and isinstance(input_embeds[0], list)
        and input_embeds[0]
        and isinstance(input_embeds[0][0], list)
    ):
        batch_size = len(input_embeds)

    sample_num = 1
    sampling_params = obj.sampling_params
    if isinstance(sampling_params, dict):
        if (sampling_params.get("beam_width") or 1) <= 1:
            sample_num = sampling_params.get("n") or 1
    elif (
        isinstance(sampling_params, list)
        and sampling_params
        and isinstance(sampling_params[0], dict)
    ):
        if (sampling_params[0].get("beam_width") or 1) <= 1:
            sample_num = sampling_params[0].get("n") or 1
    return max(1, batch_size * sample_num)


def resolve_exact_owned_rids(
    obj: Any,
    observed_rids: Iterable[str] = (),
) -> list[str]:
    """Return the exact concrete RIDs owned by ``obj`` without prefix wildcards."""
    owned: list[str] = []
    seen: set[str] = set()

    def _add(candidate: Any) -> None:
        if isinstance(candidate, str) and candidate and candidate not in seen:
            seen.add(candidate)
            owned.append(candidate)

    if isinstance(obj, GenerateReqInput):
        rid = obj.rid
        if isinstance(rid, list):
            for item in rid:
                _add(item)
        elif isinstance(rid, str) and rid:
            if vars(obj).get("is_single") is True:
                _add(rid)
            else:
                expanded = _expected_batch_and_sample_count(obj)
                if expanded > 1:
                    for idx in range(expanded):
                        _add(f"{rid}_{idx}")
                else:
                    _add(rid)

    for item in observed_rids:
        _add(item)
    return owned


class ExactOwnedRequestAborter(msgspec.Struct):
    """Idempotently aborts only the exact RIDs owned by one generation request."""

    tokenizer_manager: Any
    request_obj: Any
    observed_rids: list[str] = msgspec.field(default_factory=list)
    aborted_rids: set[str] = msgspec.field(default_factory=set)

    def observe(self, out_or_items: Any) -> None:
        items = out_or_items if isinstance(out_or_items, list) else (out_or_items,)
        for item in items:
            if not isinstance(item, dict):
                continue
            meta_info = item.get("meta_info")
            if isinstance(meta_info, dict):
                rid = meta_info.get("id")
                if isinstance(rid, str) and rid and rid not in self.observed_rids:
                    self.observed_rids.append(rid)

    def abort(self) -> None:
        if not isinstance(self.tokenizer_manager, _SupportsExactAbort):
            return
        for rid in resolve_exact_owned_rids(self.request_obj, self.observed_rids):
            if rid not in self.aborted_rids:
                self.aborted_rids.add(rid)
                self.tokenizer_manager.abort_request(rid, exact_match=True)


def maybe_raise_prestream_503(
    out_or_items: Any,
    *,
    stream_started: bool,
    aborter: Optional[ExactOwnedRequestAborter] = None,
    tokenizer_manager: Any = None,
    request_obj: Any = None,
) -> None:
    """Raise HTTP 503 before the first SSE chunk if scheduler aborted with 503."""
    if aborter is not None:
        aborter.observe(out_or_items)
    if stream_started:
        return
    items = out_or_items if isinstance(out_or_items, list) else (out_or_items,)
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
            effective_aborter = aborter
            if effective_aborter is None and tokenizer_manager is not None:
                effective_aborter = ExactOwnedRequestAborter(
                    tokenizer_manager=tokenizer_manager,
                    request_obj=request_obj,
                )
                effective_aborter.observe(out_or_items)
            if effective_aborter is not None:
                effective_aborter.abort()
            raise HTTPException(
                status_code=int(HTTPStatus.SERVICE_UNAVAILABLE),
                detail=finish_reason.get("message", "Generation aborted."),
            )


class _PrepulledSSEStream(AsyncIterator[_TChunk]):
    """Async iterator yielding a pre-pulled first chunk followed by ``stream_gen``."""

    __slots__ = (
        "_first_chunk",
        "_has_first",
        "_stream_gen",
        "_closed",
        "_completed",
        "_on_abort",
    )

    def __init__(
        self,
        first_chunk: Optional[_TChunk],
        stream_gen: AsyncIterator[_TChunk],
        *,
        has_first: bool,
        on_abort: Optional[Callable[[], None]] = None,
    ) -> None:
        self._first_chunk = first_chunk
        self._has_first = has_first
        self._stream_gen = stream_gen
        self._closed = not has_first
        self._completed = not has_first
        self._on_abort = on_abort

    def __aiter__(self) -> _PrepulledSSEStream[_TChunk]:
        return self

    async def __anext__(self) -> _TChunk:
        if self._closed:
            raise StopAsyncIteration
        if self._has_first:
            self._has_first = False
            chunk = self._first_chunk
            self._first_chunk = None
            return chunk  # type: ignore[return-value]
        try:
            return await self._stream_gen.__anext__()
        except StopAsyncIteration:
            self._completed = True
            await self.aclose()
            raise
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._first_chunk = None
        try:
            await aclose_async_iterator(self._stream_gen)
        finally:
            if not self._completed and self._on_abort is not None:
                self._on_abort()


async def prepull_sse_stream(
    stream_gen: AsyncIterator[_TChunk],
    *,
    on_abort: Optional[Callable[[], None]] = None,
) -> AsyncIterator[_TChunk]:
    """Pull the first chunk before returning StreamingResponse so pre-stream errors raise HTTP status."""
    try:
        first_chunk = await stream_gen.__anext__()
    except StopAsyncIteration:
        await aclose_async_iterator(stream_gen)
        return _PrepulledSSEStream(
            None,
            stream_gen,
            has_first=False,
        )
    except BaseException:
        try:
            await aclose_async_iterator(stream_gen)
        finally:
            if on_abort is not None:
                on_abort()
        raise

    return _PrepulledSSEStream(
        first_chunk,
        stream_gen,
        has_first=True,
        on_abort=on_abort,
    )
