"""Ergo serving glue for the ``ergo`` chat encoding spec: CONTROL-token prompt
encoding and token-level output parsing."""

from __future__ import annotations

import json
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Optional

import msgspec
from fastapi import HTTPException

from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import FunctionResponse, ToolCall
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks
    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionRequest,
        ResponsesRequest,
        Tool,
    )
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TOKEN_CACHE_MAX_TOKENS = 1 << 18
_TOKEN_CACHE_MIN_CHARS = 512
_TOKEN_CACHE_MAX_TEXT_BYTES = 16 << 20
_TOKEN_CACHE_MAX_ENTRY_BYTES = 1 << 20


class _TokenCache(msgspec.Struct):
    entries: OrderedDict[bytes, tuple[int, ...]] = msgspec.field(
        default_factory=OrderedDict
    )
    tokens: int = 0
    text_bytes: int = 0


_TOKEN_CACHES: weakref.WeakKeyDictionary[ErgoTokenizer, _TokenCache] = (
    weakref.WeakKeyDictionary()
)
_TOKEN_CACHE_LOCK = threading.Lock()


def _encode_text(tokenizer: ErgoTokenizer, text: str) -> list[int]:
    max_tokens = _TOKEN_CACHE_MAX_TOKENS
    if max_tokens <= 0 or len(text) < _TOKEN_CACHE_MIN_CHARS:
        return tokenizer.encode(text)
    if len(text) > _TOKEN_CACHE_MAX_ENTRY_BYTES:
        return tokenizer.encode(text)
    key = text.encode("utf-8")
    text_bytes = sys.getsizeof(key)
    if text_bytes > _TOKEN_CACHE_MAX_ENTRY_BYTES:
        return tokenizer.encode(text)
    with _TOKEN_CACHE_LOCK:
        cache = _TOKEN_CACHES.setdefault(tokenizer, _TokenCache())
        while cache.tokens > max_tokens:
            evicted_text, evicted = cache.entries.popitem(last=False)
            cache.tokens -= len(evicted)
            cache.text_bytes -= sys.getsizeof(evicted_text)
        if key in cache.entries:
            cache.entries.move_to_end(key)
            return list(cache.entries[key])
    ids = tokenizer.encode(text)
    if 0 < len(ids) <= max_tokens:
        with _TOKEN_CACHE_LOCK:
            if key not in cache.entries:
                cache.entries[key] = tuple(ids)
                cache.tokens += len(ids)
                cache.text_bytes += text_bytes
            while (
                cache.tokens > max_tokens
                or cache.text_bytes > _TOKEN_CACHE_MAX_TEXT_BYTES
            ):
                evicted_text, evicted = cache.entries.popitem(last=False)
                cache.tokens -= len(evicted)
                cache.text_bytes -= sys.getsizeof(evicted_text)
    return ids


_TEXT_PARSING_ERROR = (
    "Ergo reasoning and tool calls are framed by CONTROL token ids, which decoded "
    "text does not carry"
)


class ErgoChatEncodingAdapter:
    collects_openai_media = False
    history_tool_call_arguments = "strict"
    renders_response_format = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE
    native_encoder = None

    def __init__(
        self,
        *,
        tokenizer: ErgoTokenizer,
        reasoning_parser: Optional[str],
        tool_call_parser: Optional[str],
        chat_hooks: ChatOutputHooks,
    ):
        if (reasoning_parser, tool_call_parser) != ADAPTER_OUTPUT_PARSERS["ergo"]:
            # Decoded text never shows the framing, so no text parser can stand in.
            raise ValueError(
                "Ergo output is framed by CONTROL token ids that only the ergo parsers "
                f"read; got --reasoning-parser {reasoning_parser!r} and "
                f"--tool-call-parser {tool_call_parser!r}. Leave both unset."
            )
        self._tokenizer = tokenizer
        self._hooks = chat_hooks

    @property
    def output(self) -> ErgoChatEncodingAdapter:
        return self

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        return None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        return encode_messages(
            messages,
            tokenizer=self._tokenizer,
            tools=tools,
            thinking=thinking,
            continue_final_message=request.continue_final_message,
        )

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[Optional[str], str, Optional[list[ToolCall]], dict[str, Any]]:
        delta = self._new_chat_parser(request).feed(output_ids, final=True)
        if not delta.tool_calls:
            return delta.reasoning or None, delta.content, None, finish_reason
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        return (
            delta.reasoning or None,
            delta.content,
            self._chat_tool_calls(delta.tool_calls, request),
            finish_reason,
        )

    def stream_chat_chunks(
        self,
        *,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        parser_dict: dict[int, Any],
        has_tool_calls: dict[int, bool],
        choice_logprobs: Optional[dict],
        finish_reason_type: Optional[str],
        usage: Optional[dict[str, Any]],
    ) -> list[str]:
        if index not in parser_dict:
            parser_dict[index] = self._new_chat_parser(request)
        parser = parser_dict[index]
        delta = parser.feed(
            select_new_output_ids(
                output_ids=content["output_ids"],
                num_consumed_tokens=parser.num_consumed_tokens,
                completion_tokens=content["meta_info"]["completion_tokens"],
                finish_reason_type=finish_reason_type,
                incremental=get_serving().incremental_streaming_output,
            ),
            final=finish_reason_type is not None,
        )
        if delta.tool_calls:
            has_tool_calls[index] = True
        return token_output_sse_chunks(
            chunk_id=content["meta_info"]["id"],
            created=created,
            model=request.model,
            index=index,
            usage=usage,
            logprobs=choice_logprobs,
            reasoning=delta.reasoning,
            content=delta.content,
            tool_calls=self._chat_tool_calls(delta.tool_calls, request),
        )

    def parse_responses_output(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        output_ids: list[int],
        finish_reason: Optional[dict[str, Any]],
        separate_reasoning: bool,
        parse_tool_calls: bool,
    ) -> tuple[str, str, list[ToolCallItem]]:
        delta = ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=require_reasoning,
            parse_tool_calls=parse_tool_calls,
            separate_reasoning=separate_reasoning,
        ).feed(output_ids, final=True)
        return delta.reasoning, delta.content, _tool_call_items(delta.tool_calls)

    def new_responses_stream(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        separate_reasoning: bool,
        parse_tool_calls: bool,
    ) -> ErgoResponsesStream:
        return ErgoResponsesStream(
            ErgoOutputParser(
                self._tokenizer,
                starts_in_reasoning=require_reasoning,
                parse_tool_calls=parse_tool_calls,
                separate_reasoning=separate_reasoning,
            )
        )

    def separate_reasoning_text(self, text: str) -> tuple[str, str]:
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def parse_function_call_text(
        self, text: str, tools: list[Tool]
    ) -> tuple[str, list[ToolCallItem]]:
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def _new_chat_parser(self, request: ChatCompletionRequest) -> ErgoOutputParser:
        # The prompt opened a reasoning block iff thinking was requested for a
        # new assistant turn; a continued one is left where the client ended it.
        return ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=self._hooks.thinking_requested(request)
            and not continues_final_assistant(
                last_role=request.messages[-1].role,
                continue_final_message=request.continue_final_message,
            ),
            parse_tool_calls=self._hooks.tool_call_parsing_active(request),
            separate_reasoning=request.separate_reasoning,
        )

    def _chat_tool_calls(
        self, calls: tuple[ErgoToolCall, ...], request: ChatCompletionRequest
    ) -> list[ToolCall]:
        history_tool_calls_count = self._hooks.history_tool_calls_count(request)
        return [
            ToolCall(
                id=self._hooks.tool_call_id(
                    ToolCallItem(tool_index=call.index, name=call.name, parameters=""),
                    history_tool_calls_count,
                ),
                index=call.index,
                function=FunctionResponse(name=call.name, arguments=call.arguments),
            )
            for call in calls
        ]


class ErgoResponsesStream:
    def __init__(self, parser: ErgoOutputParser):
        self._parser = parser
        self._incremental = get_serving().incremental_streaming_output

    def step(
        self, chunk: dict[str, Any], finish_reason: Optional[dict[str, Any]]
    ) -> tuple[str, str, list[ToolCallItem]]:
        delta = self._parser.feed(
            select_new_output_ids(
                output_ids=chunk.get("output_ids") or [],
                num_consumed_tokens=self._parser.num_consumed_tokens,
                completion_tokens=chunk["meta_info"]["completion_tokens"],
                finish_reason_type=finish_reason["type"] if finish_reason else None,
                incremental=self._incremental,
            ),
            final=finish_reason is not None,
        )
        return delta.reasoning, delta.content, _tool_call_items(delta.tool_calls)


def _tool_call_items(calls: tuple[ErgoToolCall, ...]) -> list[ToolCallItem]:
    return [
        ToolCallItem(tool_index=call.index, name=call.name, parameters=call.arguments)
        for call in calls
    ]


# Opens a conversation whose client sent no system turn.
DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)


_ASSISTANT_LABEL = "Assistant"
_SPEAKER_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": _ASSISTANT_LABEL,
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}


def continues_final_assistant(
    *, last_role: Optional[str], continue_final_message: bool
) -> bool:
    """Whether generation resumes the trailing assistant message, which leaves
    the prompt outside any reasoning block."""
    return continue_final_message and last_role == "assistant"


def encode_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: ErgoTokenizer,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    thinking: bool = True,
    continue_final_message: bool = False,
) -> list[int]:
    """Encode OpenAI-style messages and open the assistant turn to generate.

    With ``thinking`` the new assistant turn opens inside a reasoning block, so
    the model reasons before it answers; without it the block is closed empty
    and the model answers directly. A continued final assistant message is left
    unterminated instead, encoded like any history turn.
    """
    protocol = tokenizer.control_protocol
    if protocol is None:
        raise ValueError(
            "This Ergo checkpoint's tokenizer has no CONTROL pieces to frame a chat "
            "with; it serves /generate and /v1/completions only."
        )
    ordered_messages = _order_tool_results([dict(message) for message in messages])
    if not any(message["role"] in ("system", "developer") for message in messages):
        ordered_messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    continues_last = continues_final_assistant(
        last_role=ordered_messages[-1]["role"],
        continue_final_message=continue_final_message,
    )

    encoded: list[int] = []
    # Tool definitions go on the first system turn only.
    pending_tools = list(tools or [])
    for index, message in enumerate(ordered_messages):
        role = message["role"]
        if role not in _SPEAKER_LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        if encoded:
            encoded += _encode_text(tokenizer, "\n")
        encoded += _encode_text(tokenizer, _SPEAKER_LABELS[role])
        encoded.append(protocol.open_id)
        if role == "assistant":
            encoded += _encode_assistant_body(message, tokenizer)
        else:
            text = _content_to_text(message.get("content"), role=role)
            if role in ("system", "developer") and pending_tools:
                # One string: a system prompt ending in "\n" must merge with the
                # block's leading "\n" into one token, as in the training data.
                text += _format_tool_definitions(pending_tools)
                pending_tools = []
            encoded += _encode_text(tokenizer, text)
        if not (continues_last and index == len(ordered_messages) - 1):
            encoded.append(protocol.close_id)

    if not continues_last:
        encoded += _encode_text(tokenizer, "\n" + _ASSISTANT_LABEL)
        encoded.append(protocol.open_id)
        encoded.append(protocol.reasoning_open_id)
        if not thinking:
            encoded.append(protocol.reasoning_close_id)
    return encoded


def _order_tool_results(messages: list[dict]) -> list[dict]:
    """Put each run of tool messages in the order of the calls they answer.

    The protocol carries no call id: the n-th CodeExecutor turn answers the n-th
    call of the preceding Assistant turn, while clients may send results in
    completion order. Results matching no call keep their order after the rest.
    """
    ordered: list[dict] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        ordered.append(message)
        index += 1
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        call_positions = {
            call.get("id"): position
            for position, call in enumerate(message["tool_calls"])
        }
        run_start = index
        while index < len(messages) and messages[index]["role"] in ("tool", "function"):
            index += 1
        ordered.extend(
            sorted(
                messages[run_start:index],
                key=lambda result: call_positions.get(
                    result.get("tool_call_id"), len(call_positions)
                ),
            )
        )
    return ordered


def _encode_assistant_body(
    message: Mapping[str, Any], tokenizer: ErgoTokenizer
) -> list[int]:
    protocol = tokenizer.control_protocol
    encoded: list[int] = []
    encoded.append(protocol.reasoning_open_id)
    encoded += _encode_text(
        tokenizer,
        _content_to_text(message.get("reasoning_content"), role="assistant reasoning"),
    )
    encoded.append(protocol.reasoning_close_id)
    encoded += _encode_text(
        tokenizer, _content_to_text(message.get("content"), role="assistant")
    )
    for call in message.get("tool_calls") or []:
        encoded.append(protocol.function_open_id)
        encoded += _encode_text(
            tokenizer,
            json.dumps(
                _tool_call_payload(call), ensure_ascii=False, separators=(",", ":")
            ),
        )
        encoded.append(protocol.function_close_id)
    return encoded


def _content_to_text(content: Any, *, role: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"Ergo {role} content must be a string or a list of parts")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif part.get("type") == "text":
            parts.append(part["text"])
        else:
            raise ValueError(
                f"Ergo {role} content supports text parts only, got {part.get('type')!r}"
            )
    return "".join(parts)


def _tool_call_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    function = call["function"]
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Ergo assistant tool call arguments must be a JSON object")
    return {"name": function["name"], "arguments": arguments}


def _format_tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    """Render full tool definitions in the Ergo system-message format."""
    payload = json.dumps(
        [_tool_definition(tool) for tool in tools],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the tool name, description, and complete parameters schema."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump()
    if not isinstance(tool, Mapping):
        raise ValueError("Ergo tool definitions must be objects")
    function = tool.get("function") or {}
    name = function.get("name")
    description = function.get("description") or ""
    parameters = function.get("parameters")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError(f"tool {name!r}: parameters must be a JSON object")
    parameters = dict(parameters)
    if "type" not in parameters:
        parameters = {"type": "object", **parameters}
    if "properties" not in parameters:
        items = list(parameters.items())
        at = list(parameters).index("type") + 1
        parameters = dict([*items[:at], ("properties", {}), *items[at:]])
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


# Arbitrary; enough preceding tokens for SentencePiece to keep word-boundary spaces.
_DECODE_CONTEXT_TOKENS = 5


class ErgoToolCall(msgspec.Struct, frozen=True):
    index: int
    name: str
    # JSON object text.
    arguments: str


class ErgoOutputDelta(msgspec.Struct, frozen=True):
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[ErgoToolCall, ...] = ()


class ErgoOutputParser:
    """One choice's generated ids split into reasoning, content and tool calls."""

    def __init__(
        self,
        tokenizer: ErgoTokenizer,
        *,
        starts_in_reasoning: bool,
        parse_tool_calls: bool,
        separate_reasoning: bool = True,
    ):
        """Without ``separate_reasoning``, reasoning text is emitted inline in content."""
        self._tokenizer = tokenizer
        self._protocol = tokenizer.control_protocol
        self._end_ids = (self._protocol.close_id, tokenizer.eos_token_id)
        self._parse_tool_calls = parse_tool_calls
        self._separate_reasoning = separate_reasoning
        self._in_reasoning = starts_in_reasoning
        self._payload_ids: Optional[list[int]] = None
        self._num_tool_calls = 0
        self._ended = False
        self._decode_context_ids: list[int] = []
        self._undecoded_ids: list[int] = []
        self.num_consumed_tokens = 0

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> ErgoOutputDelta:
        """``final`` flushes text held back for an incomplete character or tool
        call."""
        self.num_consumed_tokens += len(token_ids)
        reasoning: list[str] = []
        content: list[str] = []
        reasoning_target = reasoning if self._separate_reasoning else content
        tool_calls: list[ErgoToolCall] = []
        for token_id in token_ids:
            if self._ended:
                break
            if token_id in self._end_ids:
                self._ended = True
            elif self._in_reasoning:
                self._feed_reasoning(token_id, reasoning_target)
            elif self._payload_ids is not None:
                self._feed_payload(token_id, content, tool_calls)
            elif token_id == self._protocol.reasoning_open_id:
                content.append(self._flush_text())
                self._in_reasoning = True
            elif token_id == self._protocol.function_open_id:
                content.append(self._flush_text())
                self._payload_ids = []
            elif token_id != self._protocol.function_close_id:
                content.append(self._decode_text([token_id]))
        if final or self._ended:
            self._finish(reasoning_target, content)
        return ErgoOutputDelta(
            reasoning="".join(reasoning),
            content="".join(content),
            tool_calls=tuple(tool_calls),
        )

    def _feed_reasoning(self, token_id: int, reasoning: list[str]) -> None:
        # Every other id, CONTROL or not, stays in the block: only the close exits.
        if token_id == self._protocol.reasoning_close_id:
            reasoning.append(self._flush_text())
            self._in_reasoning = False
        elif token_id != self._protocol.reasoning_open_id:
            reasoning.append(self._decode_text([token_id]))

    def _feed_payload(
        self, token_id: int, content: list[str], tool_calls: list[ErgoToolCall]
    ) -> None:
        if token_id != self._protocol.function_close_id:
            self._payload_ids.append(token_id)
            return
        payload = self._tokenizer.decode(self._payload_ids)
        self._payload_ids = None
        call = self._parse_tool_call(payload)
        if call is None:
            content.append(payload)
        else:
            tool_calls.append(call)
            self._num_tool_calls += 1

    def _parse_tool_call(self, payload: str) -> Optional[ErgoToolCall]:
        """None for a payload that stays content."""
        if not self._parse_tool_calls:
            return None
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("name"), str)
            or not isinstance(value.get("arguments"), dict)
        ):
            return None
        return ErgoToolCall(
            index=self._num_tool_calls,
            name=value["name"],
            arguments=json.dumps(value["arguments"], ensure_ascii=False),
        )

    def _finish(self, reasoning: list[str], content: list[str]) -> None:
        text = self._flush_text()
        if self._in_reasoning:
            # A block cut off by max_tokens stays reasoning; it is never content.
            reasoning.append(text)
        else:
            content.append(text)
        if self._payload_ids is not None:
            content.append(self._tokenizer.decode(self._payload_ids))
            self._payload_ids = None
        self._ended = True

    def _decode_text(self, token_ids: Sequence[int]) -> str:
        """The text ``token_ids`` add to the current span, decoded with the
        span's preceding ids as context."""
        self._undecoded_ids += token_ids
        context_text = self._tokenizer.decode(self._decode_context_ids)
        text = self._tokenizer.decode(self._decode_context_ids + self._undecoded_ids)
        # A character split across byte-fallback tokens decodes to U+FFFD until
        # its last token arrives.
        if text.endswith("�"):
            return ""
        self._decode_context_ids = (self._decode_context_ids + self._undecoded_ids)[
            -_DECODE_CONTEXT_TOKENS:
        ]
        self._undecoded_ids = []
        return text[len(context_text) :]

    def _flush_text(self) -> str:
        """End the current text span, releasing an incomplete character as is."""
        context_text = self._tokenizer.decode(self._decode_context_ids)
        text = self._tokenizer.decode(self._decode_context_ids + self._undecoded_ids)
        self._decode_context_ids = []
        self._undecoded_ids = []
        return text[len(context_text) :]
