"""Ergo serving glue for the ``ergo`` chat encoding spec: CONTROL-token prompt
encoding and token-level output parsing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.entrypoints.openai import encoding_ergo
from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import FunctionResponse, ToolCall
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.parser.ergo_output import ErgoOutputParser, ErgoToolCall
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks
    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionRequest,
        ResponsesRequest,
        Tool,
    )
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = (
    "Ergo reasoning and tool calls are framed by CONTROL token ids, which decoded "
    "text does not carry"
)


class ErgoChatEncodingAdapter:
    # Text-only: image parts render as a placeholder, so there is no media.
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
        return encoding_ergo.encode_messages(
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
        raise ValueError(_TEXT_PARSING_ERROR)

    def parse_function_call_text(
        self, text: str, tools: list[Tool]
    ) -> tuple[str, list[ToolCallItem]]:
        raise ValueError(_TEXT_PARSING_ERROR)

    def _new_chat_parser(self, request: ChatCompletionRequest) -> ErgoOutputParser:
        # The prompt opened a reasoning block iff thinking was requested for a
        # new assistant turn; a continued one is left where the client ended it.
        return ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=self._hooks.thinking_requested(request)
            and not encoding_ergo.continues_final_assistant(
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
