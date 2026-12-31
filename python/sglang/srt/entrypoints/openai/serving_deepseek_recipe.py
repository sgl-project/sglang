"""DeepSeek-V4 / V4.1 serving glue for the ``dsv4`` / ``dsv41`` chat encoding
specs: prompt encoding and output parsing through deepseek-recipe under SGLang's
request semantics."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional, Union

from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    NativePrompt,
    NativeProtocol,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import (
    JSON_RESPONSE_FORMATS,
    Function,
    FunctionResponse,
    Tool,
    ToolCall,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.parser.deepseek_recipe_output import (
    DeepSeekRecipeOutputParser,
    RecipeToolCall,
    RecipeToolCallDelta,
    parse_output_text,
    whole_tool_calls,
)
from sglang.srt.parser.deepseek_recipe_renderer import (
    BUDGET_TIER,
    DeepSeekRecipe,
    loaded_tools,
    parse_effort_budget,
)
from sglang.srt.parser.jinja_template_utils import fold_thinking_parts
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks
    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionRequest,
        ResponsesRequest,
    )

DEFAULT_EFFORT_ENVS = {
    "dsv4": envs.SGLANG_DSV4_REASONING_EFFORT,
    "dsv41": envs.SGLANG_DSV41_REASONING_EFFORT,
}
# V4 renders deferred tools up front and never loads one mid-conversation.
NATIVE_TOOL_LOADING_SPEC = "dsv41"
NATIVE_EFFORT_FIELDS: dict[str, str] = {
    "responses": "reasoning",
    "messages": "output_config",
}


class DeepSeekRecipeChatEncodingAdapter:
    # recipe sorts tool results by call order, so images come from its render.
    collects_openai_media = False
    # recipe serializes object arguments itself.
    history_tool_call_arguments = "lenient"
    renders_response_format = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE

    def __init__(
        self,
        *,
        chat_encoding_spec: str,
        tokenizer: Any,
        reasoning_parser: Optional[str],
        tool_call_parser: Optional[str],
        chat_hooks: ChatOutputHooks,
        default_chat_template_kwargs: Optional[dict[str, Any]],
    ):
        self._spec = chat_encoding_spec
        self.deepseek_recipe = DeepSeekRecipe.from_hf_tokenizer(
            chat_encoding_spec, tokenizer
        )
        raw = (DEFAULT_EFFORT_ENVS[chat_encoding_spec].get() or "").strip()
        self._default_effort = _numeric_effort(raw) if raw else None
        # Encoded at boot, so a bad server default fails startup, not requests.
        defaults = default_chat_template_kwargs or {}
        self._encode(
            {"messages": [{"role": "user", "content": ""}], "thinking": True},
            effort=defaults.get("reasoning_effort"),
        )
        # recipe parses the output once a DeepSeek parser is configured; other
        # parsers keep the text path.
        reasoning_name, tool_name = ADAPTER_OUTPUT_PARSERS[chat_encoding_spec]
        self._tool_parser_enabled = tool_call_parser == tool_name
        self._token_output = (
            reasoning_parser == reasoning_name or self._tool_parser_enabled
        )
        if self._token_output and (
            reasoning_parser not in (None, reasoning_name)
            or tool_call_parser not in (None, tool_name)
        ):
            raise ValueError(
                f"--reasoning-parser {reasoning_name} and --tool-call-parser "
                f"{tool_name} cannot be mixed with other parsers, got "
                f"{reasoning_parser!r} and {tool_call_parser!r}"
            )
        self._separate_reasoning = reasoning_parser is not None
        self._hooks = chat_hooks

    @property
    def output(self) -> Optional[DeepSeekRecipeChatEncodingAdapter]:
        return self if self._token_output else None

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        return None

    @property
    def native_encoder(self) -> Optional[DeepSeekRecipeChatEncodingAdapter]:
        return self if self._spec == NATIVE_TOOL_LOADING_SPEC else None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        # The wire request: the handler's message dumps carry None for unset fields.
        wire = request.model_dump(exclude_unset=True, by_alias=True, mode="json")
        wire_messages = _normalize_messages(wire["messages"])
        continue_final = request.continue_final_message
        task_prefix = None
        last = _trailing_assistant_turn(wire_messages)
        if last is not None:
            if not continue_final:
                wire_messages[-1] = {"role": "user", "content": last["content"]}
            elif request.task is not None:
                # A task renders its own tail, so the prefix follows it.
                wire_messages.pop()
                task_prefix = last["content"]
                continue_final = False
            else:
                wire_messages[-1] = last
        body = {
            "messages": wire_messages,
            "thinking": thinking,
            "continue_final_message": continue_final,
            "response_format": wire.get("response_format"),
            # Also without request tools: it decides which message-declared tools show.
            "tool_choice": wire.get("tool_choice"),
        }
        if tools is not None:
            # `model_dump` adds None for unset fields, which recipe renders as values.
            body["tools"] = [
                {k: v for k, v in tool.items() if v is not None}
                | {
                    "function": {
                        k: v for k, v in tool["function"].items() if v is not None
                    }
                }
                for tool in tools
            ]
        body = {key: value for key, value in body.items() if value is not None}
        image_urls = []
        prompt_ids = self._encode(
            body,
            effort=request.reasoning_effort,
            task=request.task,
            image_urls=image_urls,
        )
        image_data.extend(ImageData(url=url) for url in image_urls)
        if task_prefix:
            prompt_ids += self.deepseek_recipe.encode_text(task_prefix)
        return prompt_ids

    def encode_native(
        self,
        *,
        protocol: NativeProtocol,
        body: dict[str, Any],
        thinking: bool,
        effort: Union[str, int, float, None],
        response_schema: Optional[dict[str, Any]],
        resolved_input_prefix: int = 0,
    ) -> NativePrompt:
        tier, budget = self._effort(effort)
        if protocol == "messages":
            body = {
                **body,
                "thinking": {"type": "enabled" if thinking else "disabled"},
            }
        # recipe reads an effort as a request to think.
        if thinking and tier is not None:
            field = NATIVE_EFFORT_FIELDS[protocol]
            body = {**body, field: {**body.get(field, {}), "effort": tier}}
        conversation, namespace_names, resolved_search_results = (
            self.deepseek_recipe.convert_native(
                protocol,
                body,
                thinking=thinking,
                response_schema=response_schema,
                resolved_input_prefix=resolved_input_prefix,
            )
        )
        tools = [
            Tool(
                type="function",
                function=Function(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.parameters,
                    strict=tool.strict,
                ),
            )
            for tool in loaded_tools(conversation)
        ]
        return NativePrompt(
            prompt_ids=self.deepseek_recipe.encode_conversation(
                conversation, effort_budget=budget
            ),
            tools=tools,
            image_data=[
                ImageData(url=url)
                for url in self.deepseek_recipe.image_urls(conversation)
            ],
            namespace_names=namespace_names,
            resolved_search_results=resolved_search_results,
        )

    def _encode(
        self,
        body: dict[str, Any],
        *,
        effort: Union[str, int, float, None],
        task: Optional[str] = None,
        image_urls: Optional[list[str]] = None,
    ) -> list[int]:
        tier, budget = self._effort(effort)
        if budget is None and tier is not None:
            body["reasoning_effort"] = tier
        return self.deepseek_recipe.encode(
            body, task=task, effort_budget=budget, image_urls=image_urls
        )

    def _effort(
        self, effort: Union[str, int, float, None]
    ) -> tuple[Optional[str], Optional[int]]:
        """The named tier recipe renders and, for a V4.1 integer budget, the budget
        that replaces the tier's line."""
        effort = _numeric_effort(effort)
        if effort is None or effort == "none":
            effort = self._default_effort
        if effort is None or isinstance(effort, str):
            return effort, None
        if self._spec != "dsv41":
            raise ValueError(
                f"DeepSeek-V4 reasoning_effort must be a named tier, got {effort!r}"
            )
        return BUDGET_TIER, parse_effort_budget(effort)

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[Optional[str], str, Optional[list[ToolCall]], dict[str, Any]]:
        delta = self._new_output_parser(request).finish(
            output_ids, finish_reason, keep_matched_stop=request.no_stop_trim
        )
        calls = whole_tool_calls(delta)
        if not calls:
            return delta.reasoning or None, delta.content, None, finish_reason
        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
        tool_calls = [
            ToolCall(
                id=self._tool_call_id(call.index, call.name, history_tool_calls_cnt),
                index=call.index,
                function=FunctionResponse(name=call.name, arguments=call.arguments),
            )
            for call in calls
        ]
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        return delta.reasoning or None, delta.content, tool_calls, finish_reason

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
            delta = parser.finish(
                new_output_ids,
                content["meta_info"]["finish_reason"],
                keep_matched_stop=request.no_stop_trim,
            )

        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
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
            tool_calls=[
                ToolCall(
                    # The first piece of a call names it; later pieces extend its
                    # arguments.
                    id=(
                        self._tool_call_id(
                            piece.index, piece.name, history_tool_calls_cnt
                        )
                        if piece.name is not None
                        else None
                    ),
                    index=piece.index,
                    function=FunctionResponse(
                        name=piece.name, arguments=piece.arguments
                    ),
                )
                for piece in delta.tool_calls
            ],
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
        tools: list[Tool],
    ) -> tuple[str, str, list[ToolCallItem]]:
        parser = self._new_responses_parser(
            request, require_reasoning, separate_reasoning, parse_tool_calls, tools
        )
        delta = parser.finish(output_ids, finish_reason or {"type": "stop"})
        return delta.reasoning, delta.content, _tool_call_items(whole_tool_calls(delta))

    def new_responses_stream(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        separate_reasoning: bool,
        parse_tool_calls: bool,
        tools: list[Tool],
    ) -> DeepSeekRecipeResponsesStream:
        return DeepSeekRecipeResponsesStream(
            self._new_responses_parser(
                request, require_reasoning, separate_reasoning, parse_tool_calls, tools
            )
        )

    def separate_reasoning_text(self, text: str) -> tuple[str, str]:
        delta = parse_output_text(self.deepseek_recipe, text, parse_tool_calls=False)
        return delta.reasoning, delta.content

    def parse_function_call_text(
        self, text: str, tools: list[Tool]
    ) -> tuple[str, list[ToolCallItem]]:
        if not tools:
            return text, []  # as the text parsers: nothing to call
        delta = parse_output_text(
            self.deepseek_recipe,
            text,
            parse_tool_calls=True,
            thinking=False,
            callable_names=(
                None
                if envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get()
                else frozenset(tool.function.name for tool in tools)
            ),
        )
        # When forwarding is enabled, unknown calls use index -1.
        indices = {tool.function.name: i for i, tool in enumerate(tools)}
        calls = [
            ToolCallItem(
                tool_index=indices.get(call.name, -1),
                name=call.name,
                parameters=call.arguments,
            )
            for call in whole_tool_calls(delta)
        ]
        return delta.content, calls

    def _suppresses_calls(
        self, *, tool_choice: Any, has_tools: bool, parse_json_output: bool
    ) -> bool:
        """Whether to consume the DSML the model emits although the request disables
        its declared tools. A JSON answer can contain those spellings as data."""
        return (
            self._tool_parser_enabled
            and tool_choice == "none"
            and has_tools
            and not parse_json_output
        )

    def _new_output_parser(
        self, request: ChatCompletionRequest
    ) -> DeepSeekRecipeOutputParser:
        response_format = request.response_format
        parse_json_output = (
            response_format is not None
            and response_format.type in JSON_RESPONSE_FORMATS
        )
        suppress_calls = self._suppresses_calls(
            tool_choice=request.tool_choice,
            has_tools=bool(self._hooks.effective_tools(request)),
            parse_json_output=parse_json_output,
        )
        continued = None
        if request.continue_final_message and request.messages[-1].role == "assistant":
            [last] = _normalize_messages(
                [
                    request.messages[-1].model_dump(
                        exclude_unset=True, by_alias=True, mode="json"
                    )
                ]
            )
            # Any content type: recipe continues a list as it does a string.
            continued = {key: last[key] for key in last if key != "tool_calls"}
        parse_tool_calls = request.task is None and (
            suppress_calls or self._hooks.tool_call_parsing_active(request)
        )
        callable_names = None
        if parse_tool_calls:
            tools = (
                (request.tools or [])
                if request._drops_unlisted_tool_calls
                else self._hooks.effective_tools(request)
            )
            callable_names = _callable_names(tools, request.tool_choice)
        return DeepSeekRecipeOutputParser(
            self.deepseek_recipe,
            thinking_stage=self.deepseek_recipe.parse_start(
                thinking=self._hooks.thinking_requested(request),
                task=request.task,
                continued=continued,
            ),
            parse_tool_calls=parse_tool_calls,
            parse_json_output=parse_json_output,
            separate_reasoning=self._separate_reasoning and request.separate_reasoning,
            stream_reasoning=request.stream_reasoning,
            stop=_stop_strings(request.stop),
            callable_names=callable_names,
        )

    def _new_responses_parser(
        self,
        request: ResponsesRequest,
        require_reasoning: bool,
        separate_reasoning: bool,
        parse_tool_calls: bool,
        tools: list[Tool],
    ) -> DeepSeekRecipeOutputParser:
        native = request._tool_state.chat_tools is not None
        # A JSON answer must be read as JSON, or a call marker spelled in one of
        # its strings ends it.
        parse_json_output = request.has_json_schema_constraint()
        suppress_calls = not native and self._suppresses_calls(
            tool_choice=request.tool_choice,
            has_tools=bool(request.tools),
            parse_json_output=parse_json_output,
        )
        return DeepSeekRecipeOutputParser(
            self.deepseek_recipe,
            thinking_stage=self.deepseek_recipe.parse_start(thinking=require_reasoning),
            parse_tool_calls=parse_tool_calls or suppress_calls,
            parse_json_output=parse_json_output,
            separate_reasoning=separate_reasoning,
            stop=_stop_strings(request.stop),
            callable_names=_callable_names(tools, request.tool_choice),
        )

    def _tool_call_id(self, index: int, name: str, history_tool_calls_cnt: int) -> str:
        return self._hooks.tool_call_id(
            ToolCallItem(tool_index=index, name=name, parameters=""),
            history_tool_calls_cnt,
        )


class DeepSeekRecipeResponsesStream:
    def __init__(self, parser: DeepSeekRecipeOutputParser):
        self._parser = parser
        self._incremental = get_serving().incremental_streaming_output

    def step(
        self, chunk: dict[str, Any], finish_reason: Optional[dict[str, Any]]
    ) -> tuple[str, str, list[ToolCallItem]]:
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
            delta = self._parser.finish(new_output_ids, finish_reason)
        return delta.reasoning, delta.content, _tool_call_items(delta.tool_calls)


def thinking_kwargs_as_thinking(
    chat_template_kwargs: Optional[dict[str, Any]],
    reasoning_effort: Union[str, int, float, None] = None,
) -> Optional[dict[str, Any]]:
    """`chat_template_kwargs` with the checkpoint template's thinking aliases
    (`thinking_mode`, then `enable_thinking`) folded into `thinking`, the one key
    the prompt and the grammar read. `reasoning_effort="none"`, top-level or in
    the kwargs, turns thinking off ahead of them, as vLLM's V4.1 renderer does."""
    if (
        reasoning_effort == "none"
        or (chat_template_kwargs or {}).get("reasoning_effort") == "none"
    ):
        return {**(chat_template_kwargs or {}), "thinking": False}
    if not chat_template_kwargs:
        return chat_template_kwargs
    mode = chat_template_kwargs.get("thinking_mode")
    if mode in ("thinking", "chat"):
        thinking = mode == "thinking"
    elif chat_template_kwargs.get("thinking") is not None:
        return chat_template_kwargs
    elif chat_template_kwargs.get("enable_thinking") is not None:
        thinking = bool(chat_template_kwargs["enable_thinking"])
    else:
        return chat_template_kwargs
    return {**chat_template_kwargs, "thinking": thinking}


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """As `_process_messages` renders them: a null content is "", and thinking parts,
    which recipe rejects, are the turn's reasoning_content."""
    return [
        fold_thinking_parts(
            message
            if message.get("content") is not None
            else {**message, "content": ""}
        )
        for message in messages
    ]


def _trailing_assistant_turn(
    messages: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """The trailing text turn SGLang continues or, without continue_final_message,
    re-sends as a user turn (as `_handle_last_assistant_message`), without the
    tool calls SGLang discards."""
    last = messages[-1] if messages else None
    if last is None or last["role"] != "assistant":
        return None
    content = last.get("content")
    if isinstance(content, list) and all(part["type"] == "text" for part in content):
        # As recipe joins text parts.
        content = "\n\n".join(part["text"] for part in content)
    if not isinstance(content, str):
        return None
    turn = {key: value for key, value in last.items() if key != "tool_calls"}
    return {**turn, "content": content}


def _numeric_effort(
    effort: Union[str, int, float, None],
) -> Union[str, int, float, None]:
    """A numeric string effort ("30", "0.3") as the number it spells."""
    if isinstance(effort, str) and re.fullmatch(r"\d+(\.\d+)?", effort.strip()):
        return float(effort) if "." in effort else int(effort)
    return effort


def _stop_strings(stop: Union[str, list[str], None]) -> list[str]:
    return [stop] if isinstance(stop, str) else stop or []


def _callable_names(tools: list[Tool], tool_choice: Any) -> Optional[frozenset[str]]:
    """The names the parser may return, or None to forward unknown calls.
    `none`, which a request with no loaded tool resolves to, allows no call."""
    if tool_choice == "none" or not tools:
        return frozenset()
    if envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
        return None
    return frozenset(tool.function.name for tool in tools)


def _tool_call_items(
    calls: Sequence[Union[RecipeToolCall, RecipeToolCallDelta]],
) -> list[ToolCallItem]:
    return [
        ToolCallItem(tool_index=call.index, name=call.name, parameters=call.arguments)
        for call in calls
    ]
