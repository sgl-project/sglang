"""Inkling serving glue: prompt rendering and token-level output parsing for the
Chat Completions and Responses APIs."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    OPENAI_CHAT_WIRE,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    FunctionResponse,
    ResponsesRequest,
    Tool,
    ToolCall,
    ToolChoice,
)
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.inkling_output import (
    InklingOutputDelta,
    InklingOutputParser,
    InklingToolCall,
)
from sglang.srt.parser.inkling_renderer import (
    InklingToolPrefill,
    check_served_tokenizer,
    check_tool_call_author_name_mode,
    load_tml_renderers,
    parse_inkling_tool_prefill,
    render_inkling_assistant_prefix,
    render_inkling_messages,
)
from sglang.srt.runtime_context import get_serving

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks

# inkling2 shares Inkling's token format; only its auto-choice constraints differ.
_TOKEN_TOOL_CALL_PARSERS = frozenset({"inkling", "inkling2"})


class InklingChatEncodingAdapter:
    collects_openai_media = True
    history_tool_call_arguments = "strict"
    renders_response_format = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE
    native_encoder = None

    def __init__(
        self,
        *,
        tokenizer: Any,
        reasoning_parser: str | None,
        tool_call_parser: str | None,
        chat_hooks: ChatOutputHooks,
        spec: str = "inkling",
        tool_call_author_name_mode: str = "tool_name",
    ):
        # Validate the frozen effort default at startup,
        # so configuration errors fail before requests.
        self._default_reasoning_effort = get_default_reasoning_effort()
        load_tml_renderers(spec)
        if tokenizer is not None:
            check_served_tokenizer(tokenizer, spec=spec)
        self._spec = spec
        check_tool_call_author_name_mode(tool_call_author_name_mode, spec=spec)
        self._tool_call_author_name_mode = tool_call_author_name_mode
        if spec == "inkling2":
            logger.info(
                "Inkling2 tool-call header mode: %s", tool_call_author_name_mode
            )
        reasoning_is_token = reasoning_parser == "inkling"
        tool_call_is_token = tool_call_parser in _TOKEN_TOOL_CALL_PARSERS
        self._token_output = reasoning_is_token or tool_call_is_token
        if self._token_output and not (
            (reasoning_parser is None or reasoning_is_token)
            and (tool_call_parser is None or tool_call_is_token)
        ):
            # The token parser emits Inkling calls while constraints would come
            # from the other parser's format.
            raise ValueError(
                "Inkling token parsing requires --reasoning-parser inkling and "
                f"--tool-call-parser one of {sorted(_TOKEN_TOOL_CALL_PARSERS)} "
                f"(or unset), got {reasoning_parser!r} and {tool_call_parser!r}"
            )
        self._separate_reasoning = bool(reasoning_parser)
        self._hooks = chat_hooks

    @property
    def output(self) -> Optional[InklingChatEncodingAdapter]:
        return self if self._token_output else None

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        if request.input_ids is not None:
            # Precomputed prompts bypass encode_messages.
            try:
                self._validated_tool_prefill(request)
            except ValueError as exc:
                return str(exc)
        return None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: list[dict] | None,
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        # Inkling's thinking is effort-conditioned and the handler collects its
        # media, so `thinking` and `image_data` are not read.
        reasoning_effort = parse_reasoning_effort(request.reasoning_effort)
        if reasoning_effort is None:
            reasoning_effort = self._default_reasoning_effort
        assistant_prefix = _pop_assistant_prefix(messages, request)
        tool_choice = request.tool_choice
        if isinstance(tool_choice, ToolChoice):
            tool_choice = tool_choice.model_dump()
        prompt_ids = render_inkling_messages(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=request.parallel_tool_calls,
            reasoning_effort=reasoning_effort,
            spec=self._spec,
            tool_call_author_name_mode=self._tool_call_author_name_mode,
        )
        if assistant_prefix is not None:
            prefill = self._validated_tool_prefill(request)
            if prefill is None:
                prompt_ids += render_inkling_assistant_prefix(
                    assistant_prefix, spec=self._spec
                )
            else:
                prompt_ids += prefill.ids
        return prompt_ids

    def _validated_tool_prefill(
        self, request: ChatCompletionRequest
    ) -> InklingToolPrefill | None:
        prefill = self._tool_prefill(request)
        if prefill is None:
            return None
        parser = FunctionCallParser(request.tools, self._spec)
        parser.validate_tool_call_prefill(request)
        if not request.parallel_tool_calls:
            end = load_tml_renderers(self._spec).tokenizer.encode_special("end_message")
            stops = request.stop_token_ids or []
            if end not in stops:
                request.stop_token_ids = [*stops, end]
        return prefill

    def _tool_prefill(
        self, request: ChatCompletionRequest
    ) -> InklingToolPrefill | None:
        if not (
            request.continue_final_message
            and request.messages
            and request.tools
            and request.tool_choice == "auto"
            and self._token_output
            and self._hooks.tool_call_parsing_active(request)
        ):
            return None
        message = request.messages[-1].model_dump()
        if not _is_continuable_message(message):
            return None
        names = {tool.function.name for tool in request.tools}
        return parse_inkling_tool_prefill(
            message["content"],
            names,
            spec=self._spec,
            tool_call_author_name_mode=self._tool_call_author_name_mode,
            assistant_name=message.get("name"),
        )

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[str | None, str, list[ToolCall] | None, dict[str, Any]]:
        parsed = _finish(
            parser=self._new_output_parser(request),
            token_ids=output_ids,
            finish_reason=finish_reason,
            keep_matched_stop=request.no_stop_trim,
        )
        if not parsed.tool_calls:
            return parsed.reasoning or None, parsed.content, None, finish_reason
        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
        tool_calls = [
            self._tool_call(call, history_tool_calls_cnt) for call in parsed.tool_calls
        ]
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        return parsed.reasoning or None, parsed.content, tool_calls, finish_reason

    def stream_chat_chunks(
        self,
        *,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        parser_dict: dict,
        has_tool_calls: dict[int, bool],
        choice_logprobs: dict | None,
        finish_reason_type: str | None,
        usage: dict[str, Any] | None,
    ) -> list[str]:
        if index not in parser_dict:
            parser_dict[index] = self._new_output_parser(request)
        parser = parser_dict[index]
        new_output_ids = select_new_output_ids(
            output_ids=content["output_ids"],
            num_consumed_tokens=parser.num_consumed_tokens,
            completion_tokens=content["meta_info"]["completion_tokens"],
            finish_reason_type=finish_reason_type,
            incremental=get_serving().incremental_streaming_output,
        )
        if finish_reason_type is None:
            delta = parser.feed(new_output_ids)
        else:
            delta = _finish(
                parser=parser,
                token_ids=new_output_ids,
                finish_reason=content["meta_info"]["finish_reason"],
                keep_matched_stop=request.no_stop_trim,
            )

        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
        if delta.tool_calls:
            has_tool_calls[index] = True
        chunks = []
        for kind, value in delta.segments or (("", ""),):
            chunks.extend(
                token_output_sse_chunks(
                    chunk_id=content["meta_info"]["id"],
                    created=created,
                    model=request.model,
                    index=index,
                    usage=usage,
                    logprobs=choice_logprobs,
                    reasoning=value if kind == "reasoning" else "",
                    content=value if kind == "content" else "",
                    tool_calls=(
                        [self._tool_call(value, history_tool_calls_cnt)]
                        if kind == "tool_call"
                        else []
                    ),
                )
            )
            choice_logprobs = None
        return chunks

    def parse_responses_output(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        output_ids: list[int],
        finish_reason: dict[str, Any] | None,
        separate_reasoning: bool,
        parse_tool_calls: bool,
        tools: list[Tool],
    ) -> tuple[str, str, list[ToolCallItem]]:
        parser = InklingOutputParser(
            separate_reasoning=separate_reasoning,
            parse_tool_calls=parse_tool_calls,
            spec=self._spec,
        )
        delta = _finish(
            parser=parser,
            token_ids=output_ids,
            finish_reason=finish_reason,
            keep_matched_stop=False,
        )
        return delta.reasoning, delta.content, _tool_call_items(delta)

    def new_responses_stream(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        separate_reasoning: bool,
        parse_tool_calls: bool,
        tools: list[Tool],
    ) -> InklingResponsesStream:
        return InklingResponsesStream(
            separate_reasoning=separate_reasoning,
            parse_tool_calls=parse_tool_calls,
            spec=self._spec,
        )

    def _new_output_parser(self, request: ChatCompletionRequest) -> InklingOutputParser:
        return InklingOutputParser(
            separate_reasoning=self._separate_reasoning and request.separate_reasoning,
            parse_tool_calls=self._hooks.tool_call_parsing_active(request),
            stream_reasoning=request.stream_reasoning,
            tool_prefill=self._tool_prefill(request),
            stream_prefill=request.stream,
            continues_text_block=bool(
                request.continue_final_message
                and request.messages
                and _is_continuable_message(request.messages[-1].model_dump())
            ),
            spec=self._spec,
        )

    def _tool_call(
        self, call: InklingToolCall, history_tool_calls_cnt: int
    ) -> ToolCall:
        if call.name is None:
            return ToolCall(
                index=call.index, function=FunctionResponse(arguments=call.arguments)
            )
        call_item = _tool_item(call)
        return ToolCall(
            id=self._hooks.tool_call_id(call_item, history_tool_calls_cnt),
            index=call.index,
            function=FunctionResponse(name=call.name, arguments=call.arguments),
        )


class InklingResponsesStream:
    def __init__(
        self,
        *,
        separate_reasoning: bool,
        parse_tool_calls: bool,
        spec: str = "inkling",
    ):
        self._parser = InklingOutputParser(
            separate_reasoning=separate_reasoning,
            parse_tool_calls=parse_tool_calls,
            spec=spec,
        )
        self._incremental = get_serving().incremental_streaming_output

    def _step_delta(
        self, chunk: dict[str, Any], finish_reason: dict[str, Any] | None
    ) -> InklingOutputDelta:
        new_output_ids = select_new_output_ids(
            output_ids=chunk.get("output_ids") or [],
            num_consumed_tokens=self._parser.num_consumed_tokens,
            completion_tokens=chunk["meta_info"]["completion_tokens"],
            finish_reason_type=finish_reason["type"] if finish_reason else None,
            incremental=self._incremental,
        )
        if finish_reason is None:
            delta = self._parser.feed(new_output_ids)
        else:
            delta = _finish(
                parser=self._parser,
                token_ids=new_output_ids,
                finish_reason=finish_reason,
                keep_matched_stop=False,
            )
        return delta

    def step(
        self, chunk: dict[str, Any], finish_reason: dict[str, Any] | None
    ) -> tuple[str, str, list[ToolCallItem]]:
        delta = self._step_delta(chunk, finish_reason)
        return delta.reasoning, delta.content, _tool_call_items(delta)

    def step_segments(
        self, chunk: dict[str, Any], finish_reason: dict[str, Any] | None
    ) -> tuple[tuple[str, str | ToolCallItem], ...]:
        delta = self._step_delta(chunk, finish_reason)
        return tuple(
            (kind, _tool_item(value) if kind == "tool_call" else value)
            for kind, value in delta.segments
        )


def _finish(
    *,
    parser: InklingOutputParser,
    token_ids: list[int],
    finish_reason: dict[str, Any] | None,
    keep_matched_stop: bool,
) -> InklingOutputDelta:
    finish_reason = finish_reason or {}
    if finish_reason.get("type") == "abort":
        return parser.abort(token_ids)
    return parser.finish(
        token_ids,
        matched_stop=finish_reason.get("matched"),
        keep_matched_stop=keep_matched_stop,
    )


def _tool_item(call: InklingToolCall) -> ToolCallItem:
    return ToolCallItem(
        tool_index=call.index, name=call.name, parameters=call.arguments
    )


def _tool_call_items(delta: InklingOutputDelta) -> list[ToolCallItem]:
    return [_tool_item(call) for call in delta.tool_calls]


def _pop_assistant_prefix(
    messages: list[dict[str, Any]],
    request: ChatCompletionRequest,
) -> str | None:
    """Pops only a continuable text turn; callers pass a message-list copy."""
    if not request.continue_final_message or not messages:
        return None
    if not _is_continuable_message(messages[-1]):
        return None
    return messages.pop()["content"]


def _is_continuable_message(message: dict[str, Any]) -> bool:
    return (
        message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
        and not message.get("tool_calls")
        and not message.get("reasoning_content")
    )


def parse_reasoning_effort(
    value: str | float | None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Inkling reasoning_effort must not be a boolean")
    if isinstance(value, (int, float)):
        parsed = float(value)
        if not math.isfinite(parsed) or not 0.0 <= parsed <= 0.99:
            raise ValueError("Inkling reasoning_effort must be in [0.0, 0.99]")
        return parsed
    _EFFORT_MAP = {
        "none": 0.0,
        "minimal": 0.1,
        "low": 0.2,
        "medium": 0.7,
        "high": 0.9,
        "xhigh": 0.99,
        "max": 0.99,
    }
    if value in _EFFORT_MAP:
        return _EFFORT_MAP[value]
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid Inkling reasoning_effort: {value!r}") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 0.99:
        raise ValueError("Inkling reasoning_effort must be in [0.0, 0.99]")
    return parsed


def get_default_reasoning_effort() -> float:
    from sglang.srt.environ import envs

    val = envs.SGLANG_INKLING_DEFAULT_REASONING_EFFORT.get()
    if not val:
        return 0.9
    try:
        parsed = float(val)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "SGLANG_INKLING_DEFAULT_REASONING_EFFORT must be numeric"
        ) from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 0.99:
        raise ValueError(
            "SGLANG_INKLING_DEFAULT_REASONING_EFFORT must be in [0.0, 0.99]"
        )
    return parsed
