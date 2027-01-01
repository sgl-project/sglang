# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM's OpenAIServingResponses
"""Handler for /v1/responses requests"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import AsyncExitStack
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Iterator,
    Optional,
    Union,
)

import jinja2
import msgspec
import openai.types.responses as openai_responses_types
from fastapi import Request
from openai.types.responses import (
    ResponseFunctionWebSearch,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_content_part_added_event import (
    PartReasoningText as ResponseReasoningTextAddedPart,
)
from openai.types.responses.response_content_part_done_event import (
    PartReasoningText as ResponseReasoningTextDonePart,
)
from openai.types.responses.response_custom_tool_call import ResponseCustomToolCall
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai.types.responses.response_function_web_search import (
    ActionOpenPage,
    ActionSearch,
)
from openai.types.responses.response_output_text import Logprob, LogprobTopLogprob
from openai.types.responses.response_reasoning_item import (
    Content as ResponseReasoningTextContent,
)
from openai.types.responses.response_reasoning_item import (
    Summary as ResponseReasoningSummary,
)
from openai.types.responses.response_reasoning_summary_part_added_event import (
    Part as ResponseReasoningSummaryAddedPart,
)
from openai.types.responses.response_reasoning_summary_part_done_event import (
    Part as ResponseReasoningSummaryDonePart,
)
from openai_harmony import Message as OpenAIMessage
from pydantic import BaseModel, TypeAdapter

from sglang.srt.entrypoints.context import (
    ConversationContext,
    HarmonyContext,
    SimpleContext,
    StreamingHarmonyContext,
)
from sglang.srt.entrypoints.harmony_utils import (
    get_developer_message,
    get_stop_tokens_for_assistant_actions,
    get_system_message,
    get_user_message,
    parse_output_message,
    parse_remaining_state,
    parse_response_input,
    render_for_completion,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageParam,
    ChatCompletionRequest,
    Function,
    MessageProcessingResult,
    PromptTokenUsageInfo,
    RequestResponseMetadata,
    ResponseOutputMessage,
    ResponsesLifecycleEvent,
    ResponsesRequest,
    ResponsesResponse,
    ResponseTool,
    ResponseToolSearchCall,
    ResponseToolSearchCallEvent,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
    UsageInfo,
    has_answer_grammar,
)
from sglang.srt.entrypoints.openai.responses_adapters import (
    custom_tool_description,
    custom_tool_names,
    custom_tool_parameters,
    decode_custom_tool_input,
    decode_custom_tool_input_prefix,
    decode_reasoning_state,
    encode_custom_tool_input,
    encode_reasoning_state,
    label_developer_content,
    namespace_function_names,
    namespace_functions,
    response_tool_name,
    tool_search_output_tools,
)
from sglang.srt.entrypoints.openai.responses_tools.beam import (
    BeamToolAdapter,
    ResponseToolChoiceError,
)
from sglang.srt.entrypoints.openai.responses_tools.minicpm import MiniCPMToolAdapter
from sglang.srt.entrypoints.openai.serving_base import request_chat_template_error
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    _incomplete_tool_call_indices,
    _InlineThinkSplitter,
)
from sglang.srt.entrypoints.openai.tool_server import MCPToolServer, ToolServer
from sglang.srt.entrypoints.openai.utils import to_openai_style_logprobs
from sglang.srt.entrypoints.search.web_tools import (
    RESPONSES_WEB_TOOL_TYPES,
    WebToolBudget,
    WebToolConfig,
    append_web_tool_turn,
    build_builtin_chat_tools,
    check_external_web_access,
    execute_web_tool_calls,
    extract_responses_web_tool_config,
    parse_tool_arguments,
)
from sglang.srt.function_call import muse_glimmer_format as muse
from sglang.srt.function_call.core_types import ToolCallItem, ToolCallParseError
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.parser.reasoning_parser import MuseGlimmerDetector, ReasoningParser
from sglang.srt.parser.response_template import (
    ResponseTemplateReasoningDetector,
    ResponseTemplateToolDetector,
    grammar_holds_calls,
)
from sglang.srt.runtime_context import get_disagg, get_serving
from sglang.srt.sampling.sampling_params import (
    set_request_reasoning_end_token_ids,
)
from sglang.srt.utils import random_uuid
from sglang.srt.utils.json_response import ORJSONResponse, dumps_json, loads_json

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import NativePrompt
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.parser.template_manager import TemplateManager

logger = logging.getLogger(__name__)


class _MediaInputValidationError(ValueError):
    pass


class _ReplayedCallError(ValueError):
    pass


class _StoredCall(msgspec.Struct, frozen=True, kw_only=True):
    """What a stored call to a namespace member was made against."""

    name: str
    """The name the model called the member by."""
    member: tuple[str, str]
    """Its namespace and the name the request gave it there."""
    definition: Function


# Output items the caller has to answer before the conversation can go on.
CLIENT_CALL_ITEMS = (
    "function_call",
    "custom_tool_call",
    "shell_call",
    "tool_search_call",
)
TOOL_SEARCH = "tool_search"
TOOL_SEARCH_ITEMS = ("tool_search_call", "tool_search_output")
APPLY_PATCH = "apply_patch"
NAMESPACE_MEMBERS_ERROR = (
    "namespace tools must list function tools, each with a type and a name"
)


def _complete_function_arguments(raw: Any) -> bool:
    """Whether ``function_call`` arguments are usable as a call: absent or blank
    (a call without arguments), a dict, or a string holding a JSON object."""
    if raw is None or isinstance(raw, dict):
        return True
    if not isinstance(raw, str):
        return False
    if not raw.strip():
        return True
    try:
        return isinstance(loads_json(raw), dict)
    except json.JSONDecodeError:
        return False


def _invalid_function_call_arguments(items: Any) -> Optional[str]:
    """Reject caller-supplied ``function_call`` arguments that are not a JSON
    object, instead of rendering them as ``{}`` later. The server marks the calls
    it emits with such arguments ``incomplete`` (or ``in_progress`` for a harmony
    call cut off mid-stream), so string arguments on those stay lenient."""
    if isinstance(items, str):
        return None
    for index, item in enumerate(items):
        if isinstance(item, BaseModel):
            item = item.model_dump()
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        raw = item.get("arguments")
        if isinstance(raw, str) and item.get("status") in (
            "incomplete",
            "in_progress",
        ):
            continue
        if _complete_function_arguments(raw):
            continue
        return (
            f"input[{index}] (call_id={item.get('call_id')!r}): function_call "
            "arguments must be a valid JSON object"
        )
    return None


def _json_identity(value: Any) -> Any:
    """`value` so that equality is recipe's for tool definitions: `true` is not
    `1` and `1` is not `1.0`, while key order and the sign of a zero do not count."""
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if isinstance(value, dict):
        return {key: _json_identity(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_identity(item) for item in value]
    return type(value), value


def _holds_function_tools(members: Any) -> bool:
    return isinstance(members, list) and all(
        isinstance(member, dict)
        and member.get("type") == "function"
        and isinstance(member.get("name"), str)
        for member in members
    )


def _rendered_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """`tool` as the served encoding can render it: a custom tool other than
    apply_patch, which it renders itself, as the single-string function shim."""
    if tool["type"] != "custom" or tool["name"] == APPLY_PATCH:
        return tool
    shim = {
        "type": "function",
        "name": tool["name"],
        "description": custom_tool_description(
            tool.get("description"), tool.get("format")
        ),
        "parameters": custom_tool_parameters(),
        "strict": tool.get("strict"),
        "defer_loading": tool.get("defer_loading"),
    }
    return {k: v for k, v in shim.items() if v is not None}


def _tool_search_call(
    item_id: str, call_id: str, arguments: str
) -> ResponseToolSearchCall:
    """A search call reports object arguments; one whose arguments are not a JSON
    object is incomplete."""
    try:
        parsed = json.loads(arguments)
    except ValueError:
        parsed = None
    complete = isinstance(parsed, dict)
    return ResponseToolSearchCall(
        id=item_id,
        call_id=call_id,
        arguments=parsed if complete else {},
        status="completed" if complete else "incomplete",
    )


def _build_output_text_logprobs(meta_info: dict) -> list[Logprob]:
    """Reshape decoded ``meta_info`` logprobs into the Responses logprob type,
    covering every generated token."""
    decoded = to_openai_style_logprobs(
        output_token_logprobs=meta_info.get("output_token_logprobs"),
        output_top_logprobs=meta_info.get("output_top_logprobs"),
    )
    top_lists = decoded.top_logprobs or []
    logprobs: list[Logprob] = []
    for index, (token, logprob) in enumerate(
        zip(decoded.tokens, decoded.token_logprobs)
    ):
        top_entry = top_lists[index] if index < len(top_lists) else None
        top_logprobs = [
            LogprobTopLogprob(
                token=top_token,
                logprob=top_logprob,
                bytes=list(top_token.encode("utf-8")),
            )
            for top_token, top_logprob in (top_entry or {}).items()
        ]
        logprobs.append(
            Logprob(
                token=token,
                logprob=logprob,
                bytes=list(token.encode("utf-8")),
                top_logprobs=top_logprobs,
            )
        )
    return logprobs


def _should_emit_normal_text_as_message(
    text: str, *, any_tool_call_in_progress: bool
) -> bool:
    """Whether ``text`` should open / extend a user-visible message item.

    qwen3-coder separates adjacent tool-call blocks with ``\\n``, which the
    streaming detector cannot tell from real content -- so whitespace arriving
    while a call is open is treated as a separator.
    """
    if not text:
        return False
    if any_tool_call_in_progress and not text.strip():
        return False
    return True


_RESPONSE_OUTPUT = TypeAdapter(ResponsesResponse.model_fields["output"].annotation)
_TOOL_OUTPUT_MEDIA_PART_TYPES = (
    "input_image",
    "image_url",
    "video_url",
    "audio_url",
    "input_audio",
)

_TOOL_ADAPTERS = {
    "beam": BeamToolAdapter,
    "minicpm5_moe": MiniCPMToolAdapter,
}


class _WebToolState(msgspec.Struct):
    """Usage and outcome accumulated across the web tool loop's turns."""

    created_time: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: Any = None
    sampling_params: dict[str, Any] = {}
    # A terminal refusal or a call beyond the request's total budget.
    refused_call: bool = False
    # This request's claim on its response id; None leaves that id's stored
    # response to whoever does own it.
    stream_owner: Any = None

    def add_turn(self, meta_info: dict[str, Any]) -> int:
        """Add one turn's usage, returning the tokens it generated."""
        turn_completion_tokens = meta_info.get("completion_tokens", 0)
        self.prompt_tokens += meta_info.get("prompt_tokens", 0)
        self.completion_tokens += turn_completion_tokens
        self.cached_tokens += meta_info.get("cached_tokens", 0)
        self.reasoning_tokens += meta_info.get("reasoning_tokens", 0)
        self.finish_reason = meta_info.get("finish_reason")
        return turn_completion_tokens


def _builtin_response_tools(config: WebToolConfig) -> list[ResponseTool]:
    """The built-in web tools as the function tools the turns render and parse."""
    return [
        ResponseTool(
            type="function",
            name=tool.function.name,
            description=tool.function.description,
            parameters=tool.function.parameters,
        )
        for tool in build_builtin_chat_tools(config)
    ]


def _builtin_tool_names(config: WebToolConfig) -> set[str]:
    return {
        name
        for name in (config.search_tool_name, config.fetch_tool_name)
        if name is not None
    }


def _web_search_item(
    config: WebToolConfig, call: ResponseFunctionToolCall, status: str
) -> ResponseFunctionWebSearch:
    """The web_search_call item a built-in call is reported as."""
    try:
        args = parse_tool_arguments(call.arguments or "")
    except (TypeError, ValueError):
        args = {}
    action = (
        ActionSearch(type="search", query=str(args.get("query") or ""))
        if config.kind_for_name(call.name) == "search"
        else ActionOpenPage(type="open_page", url=str(args.get("url") or ""))
    )
    return ResponseFunctionWebSearch(
        id=f"ws_{random_uuid()}",
        action=action,
        status=status,
        type="web_search_call",
    )


def _is_pending_web_search(item: Any) -> bool:
    """Whether the item only announces a call a later one reports the outcome of."""
    return isinstance(item, ResponseFunctionWebSearch) and item.status == "in_progress"


def _replayed_turn_text(items: list) -> tuple[Optional[str], Optional[str]]:
    """The assistant content and reasoning the next turn replays."""
    content = "".join(
        part.text
        for item in items
        if isinstance(item, ResponseOutputMessage)
        for part in item.content or []
        if isinstance(part, ResponseOutputText)
    )
    reasoning = "\n".join(
        part.text
        for item in items
        if isinstance(item, ResponseReasoningItem)
        for part in item.content or []
    )
    return content or None, reasoning or None


def _buffered_item_events(
    item: Any, wants_summary: bool
) -> tuple[dict, list[tuple[str, dict]]]:
    """How one finished output item opens, and the events its body produces: the
    delta and done pair the ordinary stream emits for the same item."""
    if isinstance(item, ResponseFunctionToolCall):
        arguments = item.arguments or ""
        done = {"arguments": arguments, "name": item.name}
        if "namespace" in (item.model_extra or {}):
            done["namespace"] = item.model_extra["namespace"]
        return item.model_dump() | {"arguments": "", "status": "in_progress"}, [
            ("response.function_call_arguments.delta", {"delta": arguments}),
            ("response.function_call_arguments.done", done),
        ]
    if isinstance(item, ResponseCustomToolCall):
        payload = item.input or ""
        return item.model_dump() | {"input": ""}, [
            ("response.custom_tool_call_input.delta", {"delta": payload}),
            ("response.custom_tool_call_input.done", {"input": payload}),
        ]
    if isinstance(item, ResponseReasoningItem):
        # A summary request reports the same text under the summary event names.
        part_event, text_event, where, part_type = (
            (
                "response.reasoning_summary_part",
                "response.reasoning_summary_text",
                {"summary_index": 0},
                "summary_text",
            )
            if wants_summary
            else (
                "response.content_part",
                "response.reasoning_text",
                {"content_index": 0},
                "reasoning_text",
            )
        )
        text = "".join(part.text for part in item.content or [])
        part = {"type": part_type, "text": ""}
        opening = item.model_dump() | {
            "summary": [],
            "content": [],
            "status": "in_progress",
        }
        return opening, [
            (f"{part_event}.added", where | {"part": part}),
            (f"{text_event}.delta", where | {"delta": text}),
            (f"{text_event}.done", where | {"text": text}),
            (f"{part_event}.done", where | {"part": part | {"text": text}}),
        ]
    if isinstance(item, ResponseOutputMessage):
        body: list[tuple[str, dict]] = []
        for content_index, part in enumerate(item.content or []):
            where = {"content_index": content_index}
            blank = part.model_copy(update={"text": ""}).model_dump()
            body.append(("response.content_part.added", where | {"part": blank}))
            if part.text:
                body.append(
                    (
                        "response.output_text.delta",
                        where | {"delta": part.text, "logprobs": []},
                    )
                )
            body += [
                (
                    "response.output_text.done",
                    where | {"text": part.text, "logprobs": []},
                ),
                ("response.content_part.done", where | {"part": part.model_dump()}),
            ]
        return item.model_dump() | {"content": [], "status": "in_progress"}, body
    return item.model_dump(), []


def _web_tool_item_events(
    item: Any, send_event, emitted_items: list, *, wants_summary: bool
) -> Iterator[str]:
    """The SSE events one finished output item of the web tool loop produces."""
    if isinstance(item, ResponseFunctionWebSearch):
        # A dispatched call is reported twice; the second updates the first's item.
        index = next(
            (i for i, prev in enumerate(emitted_items) if prev.id == item.id), None
        )
        if index is None:
            index = len(emitted_items)
            emitted_items.append(item)
            yield from send_event(
                "response.output_item.added",
                output_index=index,
                item=item.model_dump(),
            )
        else:
            emitted_items[index] = item
        call = {"output_index": index, "item_id": item.id}
        if item.status == "in_progress":
            yield from send_event("response.web_search_call.in_progress", **call)
            yield from send_event("response.web_search_call.searching", **call)
            return
        if item.status == "completed":
            yield from send_event("response.web_search_call.completed", **call)
    else:
        index = len(emitted_items)
        emitted_items.append(item)
        # A turn is buffered, so each item's text arrives as one delta; a client
        # accumulating the ordinary stream's delta events still sees it all.
        opening, body = _buffered_item_events(item, wants_summary)
        yield from send_event(
            "response.output_item.added", output_index=index, item=opening
        )
        for event_type, fields in body:
            yield from send_event(
                event_type, output_index=index, item_id=item.id, **fields
            )
    yield from send_event(
        "response.output_item.done", output_index=index, item=item.model_dump()
    )


class OpenAIServingResponses(OpenAIServingChat):
    """Handler for /v1/responses requests"""

    def __init__(
        self,
        tokenizer_manager: TokenizerManager,
        template_manager: TemplateManager,
        *,
        enable_prompt_tokens_details: bool = False,
        tool_server: Optional[ToolServer] = None,
    ) -> None:
        super().__init__(tokenizer_manager, template_manager)

        # template_manager is already set by parent class; reasoning_parser comes
        # from the parent, which reads the manager's control-plane overlay.
        self.enable_prompt_tokens_details = enable_prompt_tokens_details

        # Parent OpenAIServingChat.__init__ already populated default_sampling_params.
        if not isinstance(self.default_sampling_params, dict):
            self.default_sampling_params = {}

        self.supports_browsing = (
            tool_server.has_tool("browser") if tool_server else False
        )
        self.supports_code_interpreter = (
            tool_server.has_tool("python") if tool_server else False
        )
        self.tool_server = tool_server
        self._tool_adapter_cls = _TOOL_ADAPTERS.get(
            self.tokenizer_manager.model_config.hf_config.model_type
        )
        # Get from model config
        self.use_harmony = (
            self.tokenizer_manager.model_config.hf_config.model_type == "gpt_oss"
        )

        if self.use_harmony:
            # OpenAI models have two EOS-like tokens: <|return|> and <|call|>.
            # We need to add them to the stop token ids.
            if "stop_token_ids" not in self.default_sampling_params:
                self.default_sampling_params["stop_token_ids"] = []
            self.default_sampling_params["stop_token_ids"].extend(
                get_stop_tokens_for_assistant_actions()
            )

        # Response storage for background and retrieval operations
        # Note: In production, this should use a proper storage backend (Redis, database)
        # with TTL/expiration to prevent memory leaks
        self.response_store: dict[str, ResponsesResponse] = {}
        self.response_store_lock = asyncio.Lock()
        self._active_stream_owners: dict[str, object] = {}

        # Message storage for conversation continuity
        # Note: In production, this should use a proper storage backend (Redis, database)
        # with TTL/expiration to prevent memory leaks
        self.msg_store: dict[str, Union[list[dict], list[OpenAIMessage]]] = {}
        # The namespace member calls in each stored history, by call id.
        self.call_store: dict[str, dict[str, _StoredCall]] = {}

        self.background_tasks: dict[str, asyncio.Task] = {}
        self.enable_response_store = get_serving().enable_response_store
        self.is_disaggregated = get_disagg().disaggregation_mode != "null"

    @staticmethod
    def _has_response_tool(request: ResponsesRequest, *tool_types: str) -> bool:
        return any(tool.type in tool_types for tool in (request.tools or []))

    # error helpers dedicated for v1/responses
    def create_error_response(
        self,
        message: str,
        err_type: str = "invalid_request_error",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        nested_error = {
            "message": message,
            "type": err_type,
            "param": param,
            "code": status_code,
        }
        return ORJSONResponse(content={"error": nested_error}, status_code=status_code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        return json.dumps(
            {
                "error": {
                    "message": message,
                    "type": err_type,
                    "param": None,
                    "code": status_code,
                }
            }
        )

    def _request_id_prefix(self) -> str:
        return "resp_"

    def _response_store_disabled_error(self, param: str) -> ORJSONResponse:
        return self.create_error_response(
            "Response store is disabled. Stateful Responses require "
            "--enable-response-store on a standalone server; response storage "
            "is unavailable in PD mode.",
            param=param,
        )

    def _known_model_names(self) -> set[str]:
        """Model ids a caller may address, mirroring what ``/v1/models`` lists."""
        names = {self.tokenizer_manager.served_model_name}
        registry = getattr(self.tokenizer_manager, "lora_registry", None)
        if registry is not None:
            names.update(registry.get_all_adapters().keys())
        return names

    def _validate_model(self, model: Optional[str]) -> Optional[ORJSONResponse]:
        """Reject an unknown ``model``, as the Responses API does.

        ``None`` means "whatever is loaded". A LoRA adapter may be addressed
        either by name or through the ``base-model:adapter`` form.
        """
        if model is None:
            return None
        base_model, _ = self._parse_model_parameter(model)
        known = self._known_model_names()
        if model in known or base_model in known:
            return None
        return self.create_error_response(
            message=f"The model '{model}' does not exist",
            err_type="invalid_request_error",
            status_code=HTTPStatus.NOT_FOUND,
            param="model",
        )

    async def create_responses(
        self,
        request: ResponsesRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[AsyncGenerator[str, None], ResponsesResponse, ORJSONResponse]:
        # Validate model
        if not self.tokenizer_manager:
            return self.create_error_response("Model not loaded")
        template_error = request_chat_template_error(
            request.chat_template_kwargs, self.default_chat_template_kwargs
        )
        if template_error is not None:
            return self.create_error_response(
                template_error, param="chat_template_kwargs"
            )
        if not self.enable_response_store and request.previous_response_id is not None:
            return self._response_store_disabled_error("previous_response_id")

        # Handle the previous response ID
        prev_response_id = request.previous_response_id
        if prev_response_id is not None:
            if not prev_response_id.startswith("resp_"):
                return self._make_invalid_id_error(prev_response_id)
            async with self.response_store_lock:
                prev_response = self.response_store.get(prev_response_id)
            if prev_response is None:
                return self._make_not_found_error(prev_response_id)
        else:
            prev_response = None

        arguments_error = _invalid_function_call_arguments(request.input)
        if arguments_error is not None:
            return self.create_error_response(arguments_error, param="input")

        tool_adapter = None
        if self._tool_adapter_cls is not None:
            try:
                request, tool_adapter = self._tool_adapter_cls.from_request(
                    request,
                    tool_call_parser=self.tool_call_parser,
                    input_items=self._response_input_history(request),
                )
            except ResponseToolChoiceError as exc:
                return self.create_error_response(str(exc), param="tool_choice")
            except ValueError as exc:
                return self.create_error_response(str(exc), param="tools")
        elif any(tool.type == "shell" for tool in request.tools):
            return self.create_error_response(
                "Shell tools are not supported by this model", param="tools"
            )

        if not self.enable_response_store and request.background:
            return self._response_store_disabled_error("background")
        if request.background and not request.store:
            return self.create_error_response(
                "background=true requires store=true.", param="store"
            )

        model_error = self._validate_model(request.model)
        if model_error is not None:
            return model_error
        if request.model is None:
            # ``model`` is optional here and means "whatever is loaded", but the
            # chat request a turn renders and the response body both need a name.
            request = request.model_copy(
                update={"model": self.tokenizer_manager.served_model_name}
            )

        # FIXME: If the engine is dead, raise an error
        # This is required for the streaming case

        # Such a request's callable tools are known once its history renders,
        # so `_make_request` checks its tool_choice instead.
        native = self._renders_natively(request)
        if native:
            tools_error = self._native_tools_error(request)
            if tools_error is not None:
                return self.create_error_response(tools_error, param="tools")

        try:
            web_tool_config = self._web_tool_config(request)
        except ValueError as e:
            return self.create_error_response(str(e), param="tools")

        # ``tool_choice="required"`` needs a tool the parser can actually force,
        # which an exhausted web budget leaves the request without.
        if (
            not native
            and not (web_tool_config is not None and web_tool_config.max_calls)
            and request.tool_choice == "required"
            and not any(
                tool.type in ("function", "custom") for tool in (request.tools or [])
            )
        ):
            return self.create_error_response(
                'tool_choice="required" requires at least one tool with '
                'type="function" or type="custom"; other built-in tool types '
                "cannot be forced."
            )

        tool_choice = request.effective_tool_choice()
        if (
            not native
            and isinstance(tool_choice, dict)
            and not any(
                tool.type in ("function", "custom") and tool.name == tool_choice["name"]
                for tool in request.tools or []
            )
        ):
            return self.create_error_response(
                f"Tool {tool_choice['name']!r} is not declared in tools",
                param="tool_choice",
            )

        # harmony emits raw tokens; per-token logprobs aren't wired there.
        if self.use_harmony and request.is_include_output_logprobs():
            return self.create_error_response(
                "logprobs are not supported with gpt-oss models", param="logprobs"
            )
        # streaming skips the logprobs build path; reject so the include doesn't silently no-op.
        if request.stream and request.is_include_output_logprobs():
            return self.create_error_response(
                "logprobs are not supported in streaming mode", param="logprobs"
            )
        # harmony output opens with <|channel|>analysis<|message|>, so a whole-output
        # json_schema forces "{" at the first token and the harmony parse then fails.
        if self.use_harmony and request.has_json_schema_constraint():
            return self.create_error_response(
                "structured output (text.format) is not supported with gpt-oss models",
                param="text",
            )

        if web_tool_config is not None:
            rejection = self._reject_web_tool_request(request, native=native)
            if rejection is not None:
                return rejection
            return await self._create_web_tool_response(
                request,
                prev_response,
                raw_request,
                config=web_tool_config,
                tool_adapter=tool_adapter,
            )

        if (
            self.use_harmony
            and self.tool_server is not None
            and self.is_disaggregated
            and self._has_response_tool(
                request, "web_search", "web_search_preview", "code_interpreter"
            )
        ):
            return self.create_error_response(
                "built-in tools (web_search, code_interpreter) are not supported "
                "with prefill-decode disaggregation",
                param="tools",
            )

        try:
            model_name = request.model
            tokenizer = self.tokenizer_manager.tokenizer
            processed_messages: Optional[MessageProcessingResult] = None

            if self.use_harmony:
                messages, request_prompts, engine_prompts = (
                    self._make_request_with_harmony(request, prev_response)
                )
                require_reasoning = self._is_thinking_enabled_for_request(request)
            else:
                (
                    messages,
                    request_prompts,
                    engine_prompts,
                    processed_messages,
                ) = await self._make_request(
                    request, prev_response, tokenizer, tool_adapter=tool_adapter
                )
                require_reasoning = processed_messages.require_reasoning

        except _MediaInputValidationError as e:
            return self.create_error_response(str(e))
        except _ReplayedCallError as e:
            return self.create_error_response(str(e), param="input")
        except ResponseToolChoiceError as e:
            return self.create_error_response(str(e), param="tool_choice")
        except (ValueError, TypeError, RuntimeError, jinja2.TemplateError) as e:
            logger.exception("Error in preprocessing prompt inputs")
            return self.create_error_response(f"{e} {e.__cause__}")

        request_metadata = RequestResponseMetadata(request_id=request.request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        if (
            self.tool_server is not None
            and isinstance(self.tool_server, MCPToolServer)
            and (request.background or request.stream)
            and request.tools
            and any(
                tool.type in ("web_search", "web_search_preview", "code_interpreter")
                for tool in request.tools
            )
        ):
            return self.create_error_response(
                "MCP tool server is not supported in background mode and streaming mode"
            )

        # Schedule the request and get the result generator
        generators: list[AsyncGenerator[Any, None]] = []
        tool_list = []
        if self.use_harmony:
            if self.supports_browsing and self._has_response_tool(
                request, "web_search", "web_search_preview"
            ):
                tool_list.append("browser")
            if self.supports_code_interpreter and self._has_response_tool(
                request, "code_interpreter"
            ):
                tool_list.append("python")
        async with AsyncExitStack() as exit_stack:
            try:
                if self.tool_server is not None:
                    tool_session_ctxs: dict[str, Any] = {
                        tool_name: exit_stack.enter_async_context(
                            self.tool_server.get_tool_session(tool_name)
                        )
                        for tool_name in tool_list
                    }
                    tool_sessions = {}
                    for tool_name in tool_list:
                        tool_sessions[tool_name] = await tool_session_ctxs[tool_name]
                else:
                    assert len(tool_list) == 0
                    tool_sessions = {}
                for i, engine_prompt in enumerate(engine_prompts):
                    sampling_params = self._turn_sampling_params(
                        request, processed_messages
                    )

                    context: ConversationContext
                    if self.use_harmony:
                        context_cls = (
                            StreamingHarmonyContext
                            if request.stream
                            else HarmonyContext
                        )
                        context = context_cls(
                            messages,
                            tool_sessions,
                            max_tool_calls=request.max_tool_calls,
                            max_output_tokens=request.max_output_tokens,
                        )
                    else:
                        context = SimpleContext()

                    adapted_request = self._adapted_request(
                        request,
                        engine_prompt=engine_prompt,
                        processed_messages=processed_messages,
                        sampling_params=sampling_params,
                        raw_request=raw_request,
                        stream=request.stream,
                        # background+stream streams on this connection, so don't detach.
                        background=request.background and not request.stream,
                        require_reasoning=require_reasoning,
                    )

                    generator = self._generate_with_builtin_tools(
                        request.request_id,
                        request_prompts[i],
                        adapted_request,
                        sampling_params,
                        context,
                        raw_request=raw_request,
                    )
                    generators.append(generator)
            except ValueError as e:
                return self.create_error_response(str(e))

            assert len(generators) == 1
            (result_generator,) = generators
            try:
                self._set_turn_parser_context(
                    request, adapted_request, processed_messages
                )
            except ValueError as e:
                return self.create_error_response(str(e))

            # Store the input messages
            persist = self.enable_response_store and bool(request.store)
            if persist:
                if self.use_harmony:
                    self.msg_store[request.request_id] = messages[2:]
                else:
                    async with self.response_store_lock:
                        if not self._is_response_id_active(request.request_id):
                            self._store_history(request, [])

            if request.background and not request.stream and persist:
                created_time = int(time.time())
                response = ResponsesResponse.from_request(
                    request,
                    sampling_params,
                    model_name=model_name,
                    created_time=created_time,
                    output=[],
                    status="queued",
                    usage=None,
                )
                async with self.response_store_lock:
                    self.response_store[response.id] = response

                # Run the request in the background
                task = asyncio.create_task(
                    self._run_background_request(
                        request,
                        sampling_params,
                        result_generator,
                        context,
                        model_name,
                        tokenizer,
                        request_metadata,
                        created_time,
                        require_reasoning=require_reasoning,
                        tool_adapter=tool_adapter,
                    ),
                    name=f"create_{response.id}",
                )

                # For cleanup
                self.background_tasks[response.id] = task
                task.add_done_callback(
                    lambda _: self.background_tasks.pop(response.id, None)
                )
                return response

            if request.stream:
                if self.use_harmony:
                    return self.responses_stream_generator(
                        request,
                        sampling_params,
                        result_generator,
                        context,
                        model_name,
                        tokenizer,
                        request_metadata,
                        require_reasoning=require_reasoning,
                    )
                return self.responses_stream_generator_non_harmony(
                    request,
                    sampling_params,
                    result_generator,
                    model_name,
                    tokenizer,
                    request_metadata,
                    require_reasoning=require_reasoning,
                    tool_adapter=tool_adapter,
                )
            try:
                result: Union[
                    ORJSONResponse, ResponsesResponse
                ] = await self.responses_full_generator(
                    request,
                    sampling_params,
                    result_generator,
                    context,
                    model_name,
                    tokenizer,
                    request_metadata,
                    require_reasoning=require_reasoning,
                    tool_adapter=tool_adapter,
                )
                return result
            except Exception as e:
                return self.create_error_response(str(e))
        return self.create_error_response("Unknown error")

    def _turn_sampling_params(
        self,
        request: ResponsesRequest,
        processed_messages: Optional[MessageProcessingResult],
    ) -> dict[str, Any]:
        """Engine sampling parameters for one generation turn."""
        # Leave the default budget unset so the scheduler clamps max_new_tokens
        # against the real (post-expansion) input length, mirroring the Chat
        # Completions path. Pre-computing it here under-counted multimodal
        # prompts (image tokens are only expanded engine-side), so
        # default_max_tokens was overestimated and triggered spurious
        # context-length 400s. See issue #29287.
        sampling_params = request.to_sampling_params(
            None,
            self.default_sampling_params,
            stop=processed_messages.stop if processed_messages else request.stop,
            tool_call_constraint=(
                processed_messages.tool_call_constraint if processed_messages else None
            ),
            tool_call_constraint_covers_answer=(
                processed_messages is not None
                and processed_messages.tool_call_constraint_covers_answer
            ),
        )
        sampling_params = self._resolve_speculative_sampling_defaults(
            request, sampling_params
        )
        if processed_messages is not None:
            set_request_reasoning_end_token_ids(
                sampling_params, processed_messages.reasoning_end_token_ids
            )
        self._set_answer_frame_off(sampling_params)
        # _process_messages set skip_special_tokens on a chat_request we then
        # discard, so re-apply it to the engine sampling dict.
        if (
            processed_messages is not None
            and not processed_messages.skip_special_tokens
        ):
            sampling_params["skip_special_tokens"] = False
        if processed_messages is not None and processed_messages.uses_response_template:
            sampling_params["spaces_between_special_tokens"] = False
        return sampling_params

    def _set_turn_parser_context(
        self,
        request: ResponsesRequest,
        adapted_request: GenerateReqInput,
        processed_messages: Optional[MessageProcessingResult],
    ) -> None:
        """Hand the response parsers the grammar one turn renders under."""
        if processed_messages is not None and processed_messages.uses_response_template:
            self._set_response_parser_context(
                request,
                adapted_request,
                tool_call_constraint=processed_messages.tool_call_constraint,
                tools=(
                    self._response_tools_to_chat_tools(request)
                    if self.tool_call_parser and request.tool_choice != "none"
                    else []
                ),
                template_tool_call_grammar=processed_messages.template_tool_call_grammar,
                message_start_tool_call_constraint=(
                    processed_messages.message_start_tool_call_constraint
                ),
            )
        # Match the tokenizer manager's effective sampling parameters.
        request._answer_grammar = has_answer_grammar(
            {
                **(get_serving().preferred_sampling_params or {}),
                **adapted_request.sampling_params,
            }
        )

    def _adapted_request(
        self,
        request: ResponsesRequest,
        *,
        engine_prompt: Any,
        processed_messages: Optional[MessageProcessingResult],
        sampling_params: dict[str, Any],
        raw_request: Optional[Request],
        stream: bool,
        background: bool,
        require_reasoning: bool,
    ) -> GenerateReqInput:
        """The engine request one generation turn runs."""
        prompt_kwargs = (
            {"text": engine_prompt}
            if isinstance(engine_prompt, str)
            else {"input_ids": engine_prompt}
        )
        logprob_kwargs = (
            {
                "return_logprob": True,
                "logprob_start_len": -1,
                "top_logprobs_num": request.top_logprobs or 0,
                "return_text_in_logprobs": True,
            }
            if request.is_include_output_logprobs()
            else {}
        )
        return GenerateReqInput(
            **prompt_kwargs,
            **logprob_kwargs,
            image_data=processed_messages.image_data if processed_messages else None,
            video_data=processed_messages.video_data if processed_messages else None,
            audio_data=processed_messages.audio_data if processed_messages else None,
            modalities=processed_messages.modalities if processed_messages else None,
            sampling_params=sampling_params,
            stream=stream,
            rid=request.request_id,
            session_id=request.session_id,
            extra_key=request.extra_key,
            cache_salt=request.cache_salt,
            bootstrap_host=request.bootstrap_host,
            bootstrap_port=request.bootstrap_port,
            bootstrap_room=request.bootstrap_room,
            routed_dp_rank=self.extract_routed_dp_rank_from_header(
                raw_request, request.routed_dp_rank
            ),
            disagg_prefill_dp_rank=request.disagg_prefill_dp_rank,
            background=background,
            require_reasoning=require_reasoning,
        )

    async def _make_request(
        self,
        request: ResponsesRequest,
        prev_response: Optional[ResponsesResponse],
        tokenizer: Any,
        *,
        tool_adapter=None,
        messages: Optional[list] = None,
        hidden_tool_names: Optional[set[str]] = None,
    ):
        native = self._renders_natively(request)
        if messages is None:
            messages = (
                []
                if native
                else self._construct_input_messages(
                    request, prev_response, tool_adapter=tool_adapter
                )
            )

        chat_template_kwargs = request.chat_template_kwargs
        if self.uses_qwen4_thinking_kwargs and request._enable_thinking_from_effort:
            # Let Chat resolve the toggle from the original thinking inputs.
            chat_template_kwargs = dict(chat_template_kwargs or {})
            chat_template_kwargs.pop("enable_thinking", None)
        chat_tools = self._response_tools_to_chat_tools(request)
        chat_request = ChatCompletionRequest(
            model=request.model,
            messages=messages,
            stream=request.stream,
            tools=chat_tools or None,
            tool_choice=(
                self._chat_tool_choice(request.effective_tool_choice())
                if chat_tools
                else "none"
            ),
            parallel_tool_calls=(
                request.parallel_tool_calls
                if request.parallel_tool_calls is not None
                else True
            ),
            stop=request.stop,
            reasoning_effort=(
                request.reasoning.effort
                if request.reasoning
                and (
                    not self.uses_qwen4_thinking_kwargs
                    or "effort" in request.reasoning.model_fields_set
                )
                else None
            ),
            chat_template_kwargs=chat_template_kwargs,
            # Only for a frame whose template states the format: other renderers
            # and parsers read response_format, which /v1/responses never set.
            response_format=(
                request.chat_response_format()
                if self._template_states_response_format
                else None
            ),
        )
        chat_request._template_tools = self._response_tools_to_template_tools(request)
        if hidden_tool_names:
            # The prompt shows fewer tools than the parser accepts, so a call to
            # a hidden tool is parsed and dropped rather than leaked as markup.
            # Namespaces keep their nesting and their own ``defer_loading``:
            # only the built-ins, which are plain functions, drop out.
            chat_request._drops_unlisted_tool_calls = True
            template_tools = chat_request._template_tools
            if template_tools is None:
                template_tools = [tool.model_dump() for tool in chat_tools]
            chat_request._template_tools = [
                tool
                for tool in template_tools
                if (tool.get("function") or {}).get("name") not in hidden_tool_names
            ]
        self._prepare_reasoning_effort(chat_request)
        if fn := getattr(self._encoding_adapter, "joined_assistant_indices", None):
            chat_request._joined_assistant_indices = fn(messages)
        if native:
            self._prepare_native_responses_prompt(request, chat_request)

        media_error = self._validate_media_content(chat_request)
        if media_error:
            raise _MediaInputValidationError(media_error)
        if (ea := self._encoding_adapter) is not None:
            if err := ea.validate_request(chat_request):
                raise _MediaInputValidationError(err)

        is_multimodal = self.tokenizer_manager.model_config.is_multimodal
        processed_messages = self._process_messages(
            chat_request,
            is_multimodal,
            output_constrained=request.has_json_schema_constraint(),
            answer_json_schema=request._json_schema_from_text_format(request.text),
        )
        request._answer_or_tools_constrained = chat_request._answer_or_tools_constrained
        # ``_process_messages`` merges server defaults into the temporary Chat
        # request before rendering. Response parsing happens later from the
        # original request, so carry over the exact template kwargs that selected
        # the wire-format delimiters.
        request.chat_template_kwargs = (
            dict(chat_request.chat_template_kwargs)
            if chat_request.chat_template_kwargs is not None
            else None
        )
        if self.uses_qwen4_thinking_kwargs:
            request._enable_thinking_from_effort = False
            request._inline_reasoning_open = bool(chat_request._inline_reasoning_open)

        _, engine_prompt = self._engine_prompt(processed_messages, is_multimodal)
        request_prompts = [engine_prompt]
        engine_prompts = [engine_prompt]

        return messages, request_prompts, engine_prompts, processed_messages

    def _make_request_with_harmony(
        self,
        request: ResponsesRequest,
        prev_response: Optional[ResponsesResponse],
    ):
        tool_choice = request.effective_tool_choice()
        if tool_choice != "auto":
            requirement = (
                "restrict the recipient to the named tool"
                if isinstance(tool_choice, dict)
                else "require a tool recipient"
                if tool_choice == "required"
                else "exclude tool recipients"
            )
            raise ValueError(
                f"Harmony tool_choice={request.tool_choice!r} cannot {requirement}: "
                "recipient-header decoding constraints are not implemented; "
                "use tool_choice='auto'."
            )
        messages = self._construct_input_messages_with_harmony(request, prev_response)
        prompt_token_ids = render_for_completion(messages)
        engine_prompt = prompt_token_ids
        return messages, [prompt_token_ids], [engine_prompt]

    @staticmethod
    def _build_response(
        request, sampling_params, *, output, status, tool_adapter=None, **kwargs
    ):
        error = None
        if tool_adapter is not None and tool_adapter.builtins:
            fields = tool_adapter.response(
                {
                    "output": [item.model_dump() for item in output],
                    "status": status,
                }
            )
            output = _RESPONSE_OUTPUT.validate_python(fields["output"])
            status, error = fields["status"], fields.get("error")
        response = ResponsesResponse.from_request(
            request, sampling_params, output=output, status=status, **kwargs
        )
        response.error = error
        return response

    async def responses_full_generator(
        self,
        request: ResponsesRequest,
        sampling_params: Any,
        result_generator: AsyncIterator[Any],
        context: ConversationContext,
        model_name: str,
        tokenizer: Any,
        request_metadata: RequestResponseMetadata,
        created_time: Optional[int] = None,
        *,
        require_reasoning: bool,
        output_items: Optional[list] = None,
        tool_adapter=None,
    ) -> Union[ResponsesResponse, ORJSONResponse]:
        if created_time is None:
            created_time = int(time.time())

        try:
            async for _ in result_generator:
                pass
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")
        except ValueError as e:
            return self.create_error_response(str(e))

        status = "completed"
        finish_reason = None
        refused_tool_call = False
        if self.use_harmony:
            assert isinstance(context, HarmonyContext)
            output = (
                output_items
                if output_items is not None
                else self._make_response_output_items_with_harmony(context)
            )
            # num_reasoning_tokens isn't wired through HarmonyContext yet; stays 0.
            num_prompt_tokens = context.num_prompt_tokens
            num_generated_tokens = context.num_output_tokens
            num_cached_tokens = context.num_cached_tokens
            num_reasoning_tokens = context.num_reasoning_tokens
            finish_reason = context.finish_reason
            status = self._status_from_finish_reason(finish_reason)
            if status == "completed" and context.ends_with_unexecuted_tool_call():
                status = "incomplete"
                refused_tool_call = context.remaining_output_tokens != 0
        else:
            assert isinstance(context, SimpleContext)
            final_res = context.last_output
            assert final_res is not None

            num_reasoning_tokens = 0
            meta_info = None
            if isinstance(final_res, dict) and isinstance(
                final_res.get("meta_info"), dict
            ):
                meta_info = final_res["meta_info"]
            elif hasattr(final_res, "meta_info"):
                meta_info = final_res.meta_info

            output_logprobs = (
                _build_output_text_logprobs(meta_info)
                if request.is_include_output_logprobs() and isinstance(meta_info, dict)
                else None
            )
            try:
                output = self._make_response_output_items(
                    request,
                    self._settle_response_template_stop(
                        final_res["text"],
                        (
                            meta_info.get("finish_reason")
                            if isinstance(meta_info, dict)
                            else None
                        ),
                        request,
                        final_res["text"],
                    ),
                    output_logprobs=output_logprobs,
                    require_reasoning=require_reasoning,
                    output_ids=final_res.get("output_ids"),
                    finish_reason=meta_info.get("finish_reason") if meta_info else None,
                )
            except ToolCallParseError as e:
                logger.warning("Request %s: %s", request.request_id, e)
                return self.create_error_response(
                    str(e), err_type=e.error_type, status_code=500
                )

            if meta_info is not None:
                num_prompt_tokens = meta_info.get("prompt_tokens", 0)
                num_generated_tokens = meta_info.get("completion_tokens", 0)
                num_cached_tokens = meta_info.get("cached_tokens", 0)
                num_reasoning_tokens = meta_info.get("reasoning_tokens", 0)
                finish_reason = meta_info.get("finish_reason")
                status = self._status_from_finish_reason(finish_reason)
            elif isinstance(final_res, dict) and (
                final_res.get("prompt_token_ids") is not None
                or final_res.get("output_ids") is not None
            ):
                prompt_token_ids = final_res.get("prompt_token_ids") or []
                output_token_ids = final_res.get("output_ids") or []
                num_prompt_tokens = len(prompt_token_ids)
                num_generated_tokens = len(output_token_ids)
                num_cached_tokens = final_res.get("num_cached_tokens", 0)
            elif hasattr(final_res, "prompt_token_ids") and hasattr(
                final_res, "outputs"
            ):
                # Fallback calculation if meta_info not available
                num_prompt_tokens = (
                    len(final_res.prompt_token_ids) if final_res.prompt_token_ids else 0
                )
                num_generated_tokens = (
                    len(final_res.outputs[0].token_ids)
                    if final_res.outputs and final_res.outputs[0].token_ids
                    else 0
                )
                num_cached_tokens = getattr(final_res, "num_cached_tokens", 0)
            else:
                # Final fallback
                num_prompt_tokens = 0
                num_generated_tokens = 0
                num_cached_tokens = 0
                num_reasoning_tokens = 0

        usage = UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
            reasoning_tokens=num_reasoning_tokens,
        )
        if self.enable_prompt_tokens_details and num_cached_tokens:
            usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=num_cached_tokens
            )
        request_metadata.final_usage_info = usage

        response = self._build_response(
            request,
            sampling_params,
            tool_adapter=tool_adapter,
            model_name=model_name,
            created_time=created_time,
            output=output,
            status=status,
            usage=usage,
        )

        if refused_tool_call:
            # Incomplete because a call was refused, not because output was cut.
            response.incomplete_details = None

        response.error = self._error_from_finish_reason(finish_reason) or response.error
        if self.enable_response_store and request.store:
            async with self.response_store_lock:
                stored_response = self.response_store.get(response.id)
                # If the response is already cancelled, don't update it
                if stored_response is None or stored_response.status != "cancelled":
                    self.response_store[response.id] = response
                    if self.use_harmony:
                        self.msg_store[response.id] = (
                            self.msg_store.get(response.id, []) + context.messages
                            if isinstance(context, StreamingHarmonyContext)
                            else context.messages[2:]
                        )
                    else:
                        self._store_history(request, response.output)

        return response

    @staticmethod
    def _wants_reasoning_summary(request: ResponsesRequest) -> bool:
        return request.reasoning is not None and request.reasoning.summary is not None

    @classmethod
    def _make_reasoning_item(
        cls,
        request: ResponsesRequest,
        text: str,
        *,
        item_id: str,
        status: Optional[str],
    ) -> ResponseReasoningItem:
        """Build a reasoning item, mirroring the trace into ``summary`` when the
        caller opted in via ``reasoning.summary``; the full trace stays in
        ``content``."""
        wants_summary = cls._wants_reasoning_summary(request)
        return ResponseReasoningItem(
            id=item_id,
            type="reasoning",
            summary=(
                [ResponseReasoningSummary(type="summary_text", text=text)]
                if wants_summary
                else []
            ),
            content=[ResponseReasoningTextContent(type="reasoning_text", text=text)],
            encrypted_content=(
                encode_reasoning_state(text)
                if request.is_include_encrypted_reasoning()
                else None
            ),
            status=status,
        )

    @staticmethod
    def _make_tool_call_item(
        name: str,
        arguments: str,
        custom_names: set[str],
        tool_names: dict[str, dict[str, str]],
        *,
        client_tool_search: bool = False,
    ) -> Union[
        ResponseFunctionToolCall, ResponseCustomToolCall, ResponseToolSearchCall
    ]:
        """A call against a ``custom`` tool reports its freeform payload rather
        than the JSON arguments of the shim function tool. A call against a
        namespace member reports ``namespace`` and the bare function ``name``."""
        call_id = f"call_{random_uuid()[:24]}"
        if client_tool_search and name == TOOL_SEARCH:
            return _tool_search_call(f"tsc_{random_uuid()[:8]}", call_id, arguments)
        if name in custom_names:
            return ResponseCustomToolCall(
                type="custom_tool_call",
                id=f"ctc_{random_uuid()[:8]}",
                call_id=call_id,
                **response_tool_name(name, tool_names),
                input=decode_custom_tool_input(arguments),
            )
        return ResponseFunctionToolCall(
            arguments=arguments,
            call_id=call_id,
            type="function_call",
            **response_tool_name(name, tool_names),
            id=f"fc_{random_uuid()[:8]}",
            status="completed",
        )

    @staticmethod
    def _status_from_finish_reason(finish_reason: Any) -> str:
        reason = None
        if isinstance(finish_reason, dict):
            reason = finish_reason.get("type")
        elif isinstance(finish_reason, str):
            reason = finish_reason
        if reason == "length":
            return "incomplete"
        if reason in ("abort", "error"):
            return "failed"
        return "completed"

    @classmethod
    def _error_from_finish_reason(cls, finish_reason: Any) -> Optional[dict]:
        if cls._status_from_finish_reason(finish_reason) != "failed":
            return None
        message = (
            finish_reason.get("message") if isinstance(finish_reason, dict) else None
        )
        return {"code": "server_error", "message": message or "Generation aborted"}

    def _is_thinking_enabled_for_request(self, request: ResponsesRequest) -> bool:
        if not self.reasoning_parser:
            return False
        # an explicit toggle wins; the key differs by family (enable_thinking vs thinking).
        ctk = request.chat_template_kwargs or {}
        thinking_toggles = (ctk.get("enable_thinking"), ctk.get("thinking"))
        if any(toggle is False for toggle in thinking_toggles):
            return False
        if any(toggle is True for toggle in thinking_toggles):
            return True
        effort = request.reasoning.effort if request.reasoning is not None else None
        if self.reasoning_parser == "hunyuan":
            return effort not in (None, "none", "no_think")
        if self.template_manager.force_reasoning:
            return True
        config = self.template_manager.reasoning_config
        if config is None:
            # Parser-only models (DeepSeek-R1, …) carry the thinking default in
            # the detector itself.
            detector = getattr(self, "_reasoning_detector", None)
            mode = getattr(detector, "reasoning_default", None) if detector else None
            if mode is None or mode == "always":
                return mode == "always"
            if mode == "mistral":
                return effort is not None and effort != "none"
            if mode in ("thinking", "enable_thinking"):
                return effort != "none"
            if mode in ("explicit_thinking", "explicit_enable_thinking"):
                return False
            return False
        if config.special_case == "always":
            return True
        if config.special_case == "mistral":
            return effort is not None and effort != "none"
        if config.toggle_param is None or config.default_enabled is None:
            return False
        if effort == "none":
            return False
        return bool(config.default_enabled)

    def _make_response_output_items(
        self,
        request: ResponsesRequest,
        final_output: Any,
        output_logprobs: Optional[list] = None,
        *,
        require_reasoning: bool,
        output_ids: Optional[list[int]] = None,
        finish_reason: Optional[dict[str, Any]] = None,
    ):
        chat_tools = self._response_tools_to_chat_tools(request)
        encoding_output = self._encoding_output()
        if encoding_output is not None:
            required_json = self._uses_required_tool_json(request, chat_tools)
            parse_args = dict(
                request=request,
                require_reasoning=require_reasoning,
                output_ids=output_ids or [],
                finish_reason=finish_reason,
                separate_reasoning=bool(self.reasoning_parser),
                parse_tool_calls=(
                    self._tool_call_parsing_enabled(request, chat_tools)
                    and not required_json
                ),
                tools=chat_tools,
            )
            seg_fn = getattr(encoding_output, "parse_responses_segments", None)
            if not required_json and seg_fn is not None:
                items = []
                for kind, val, seg_lp in seg_fn(
                    **parse_args, output_logprobs=output_logprobs
                ):
                    if kind == "tool_call":
                        for it in items:
                            if isinstance(it, ResponseOutputMessage):
                                it.phase = "commentary"
                    r = val if kind == "reasoning" else None
                    c = val if kind == "content" else None
                    cs = [val] if kind == "tool_call" else []
                    items.extend(self._output_items(request, r, c, cs, set(), seg_lp))
                return items
            out_fn = encoding_output.parse_responses_output
            reasoning_content, content, calls = out_fn(**parse_args)
            if required_json and content:
                content, calls = self._parse_required_tool_json(content)
            incomplete_calls = set()
        elif self.reasoning_parser == "muse" and self.tool_call_parser in (
            None,
            "muse",
        ):
            return self._muse_output_items(
                request, final_output, chat_tools, output_logprobs
            )
        else:
            reasoning_content, content, calls, incomplete_calls = (
                self._parse_text_output(
                    request,
                    final_output,
                    chat_tools,
                    require_reasoning=require_reasoning,
                    finish_reason=finish_reason,
                )
            )
        return self._output_items(
            request,
            reasoning_content,
            content,
            calls,
            incomplete_calls,
            output_logprobs,
        )

    def _muse_output_items(
        self,
        request: ResponsesRequest,
        final_output: str,
        chat_tools: list[Tool],
        output_logprobs: Optional[list],
    ) -> list:
        # A turn-wide parse puts all thoughts and updates before all
        # calls. Feed one Muse message at a time through the stream
        # detectors so even a truncated tool body stays in its channel.
        parser = (
            FunctionCallParser(
                chat_tools, "muse", tool_choice=request.effective_tool_choice()
            )
            if self.tool_call_parser and self._tool_parsing_active(request, chat_tools)
            else None
        )
        reasoner = ReasoningParser(
            "muse", request=request, tool_call_parser_active=parser is not None
        )
        items = []
        last_text = None
        messages = final_output.split(muse.EOM)
        for index, message in enumerate(messages):
            last = index == len(messages) - 1
            thought, text = reasoner.parse_stream_chunk(
                message if last else message + muse.EOM
            )
            if last:
                end_thought, end_text = reasoner.parse_stream_end()
                thought = (thought or "") + (end_thought or "")
                text = (text or "") + (end_text or "")
            calls = []
            if parser is not None:
                text, calls = parser.parse_stream_chunk(text or "")
                if last:
                    tail, more_calls = parser.parse_stream_end()
                    text += tail
                    calls.extend(more_calls)
            for item in self._output_items(request, thought, text, calls, set(), None):
                if isinstance(item, ResponseOutputMessage):
                    if reasoner.detector.is_commentary:
                        item.phase = "commentary"
                    last_text = item.content[0]
                elif calls:
                    # As in the stream, text ahead of a call is not final.
                    for earlier in items:
                        if isinstance(earlier, ResponseOutputMessage):
                            earlier.phase = "commentary"
                items.append(item)
            reasoner.detector.end_message()
        # Logprobs cover the entire generation. Return them once.
        if last_text is not None:
            last_text.logprobs = output_logprobs
        return items

    def _parse_text_output(
        self,
        request: ResponsesRequest,
        final_output: Any,
        chat_tools: list[Tool],
        *,
        require_reasoning: bool,
        finish_reason: Optional[dict[str, Any]] = None,
    ) -> tuple[Optional[str], Any, list[ToolCallItem], set[int]]:
        """The reasoning, content and calls, and the indices of calls the
        output cut off."""
        tool_parsing = self._tool_parsing_active(request, chat_tools)
        inline_reasoning_prefix = ""
        if self.reasoning_parser:
            reasoning_parser = ReasoningParser(
                model_type=self.reasoning_parser,
                stream_reasoning=False,
                # A template that prefills <think> forces the parser open even
                # when the request itself did not ask for reasoning, same as chat.
                force_reasoning=(
                    self.template_manager.force_reasoning or require_reasoning
                ),
                request=request,
                tokenizer=self.tokenizer_manager.tokenizer,
                eos_token_ids=self.tokenizer_manager.model_config.hf_eos_token_id,
                tool_call_parser_active=bool(self.tool_call_parser and tool_parsing),
            )
            reasoning_content, content = reasoning_parser.parse_non_stream(
                final_output, finish_reason=finish_reason
            )
            tool_parsing = tool_parsing and not self._answer_started(reasoning_parser)
        else:
            reasoning_content = None
            content = final_output
            if (
                content
                and tool_parsing
                and self.tool_call_parser
                and request._inline_reasoning_open
            ):
                head, sep, tail = content.partition(self._inline_think_tokens()[1])
                if sep:
                    inline_reasoning_prefix = head + sep
                    content = tail
                else:
                    inline_reasoning_prefix = content
                    content = ""

        tool_choice = request.effective_tool_choice()
        is_required = tool_choice == "required" or isinstance(tool_choice, dict)
        calls: list[ToolCallItem] = []
        parsed_via_native = False
        detector_owns_format = False
        incomplete_calls = set()
        if content and self.tool_call_parser and tool_parsing:
            parser = FunctionCallParser(
                chat_tools,
                self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_choice=tool_choice,
                prefix=request._response_parser_prefix,
                constrained=grammar_holds_calls(
                    request._response_parser_tool_grammar,
                    request._response_parser_grammar_start,
                ),
                answer_or_tools=request._answer_or_tools_constrained,
                strip_answer_framing=self.reasoning_parser != "kimi_k3",
            )
            detector_owns_format = self._tool_parser_owns_format(parser)
            should_try_native = not is_required or detector_owns_format
            if should_try_native and parser.has_tool_call(content):
                try:
                    content, calls = parser.parse_non_stream(
                        content, preserve_incomplete=True
                    )
                    parser.raise_for_unparsed_call(finish_reason)
                    incomplete_calls = _incomplete_tool_call_indices(parser)
                    parsed_via_native = bool(calls)
                except ToolCallParseError:
                    raise
                except Exception as e:
                    logger.error("Tool call parsing error: %s", e)
            elif request._answer_or_tools_constrained and should_try_native:
                content = parser.strip_answer_outer_markers(content)

        if (
            content
            and tool_parsing
            and is_required
            and not parsed_via_native
            and not detector_owns_format
        ):
            content, calls = self._parse_required_tool_json(content)
        if inline_reasoning_prefix:
            content = inline_reasoning_prefix + (content or "")
        return reasoning_content, content, calls, incomplete_calls

    def _output_items(
        self,
        request: ResponsesRequest,
        reasoning_content: Optional[str],
        content: Any,
        calls: list[ToolCallItem],
        incomplete_calls: set[int],
        output_logprobs: Optional[list],
    ) -> list:
        """Output items for the reasoning, the content and the calls."""
        output_items = []
        if reasoning_content:
            output_items.append(
                self._make_reasoning_item(
                    request,
                    reasoning_content,
                    item_id=f"rs_{random_uuid()}",
                    status="completed",
                )
            )
        if content:
            output_text = ResponseOutputText(
                text=content,
                annotations=[],
                type="output_text",
                # logprobs cover all generated tokens, not just the stripped content.
                logprobs=output_logprobs,
            )
            message = ResponseOutputMessage(
                phase="commentary" if calls else "final_answer",
                id=f"msg_{random_uuid()}",
                content=[output_text],
                role="assistant",
                status="completed",
                type="message",
            )
            output_items.append(message)
        custom_names = self._custom_tool_names(request)
        tool_names = request._tool_state.names
        if self.tool_call_parser == "muse":
            tool_names = {
                call_name: {"namespace": namespace, "name": name}
                for call_name, (namespace, name) in namespace_function_names(
                    request.tools
                ).items()
            }
        client_tool_search = self._client_tool_search(request)
        for call in calls:
            item = self._make_tool_call_item(
                call.name,
                call.parameters,
                custom_names,
                tool_names,
                client_tool_search=client_tool_search,
            )
            if isinstance(item, ResponseFunctionToolCall) and (
                call.tool_index in incomplete_calls
                or not _complete_function_arguments(item.arguments)
            ):
                item.status = "incomplete"
            self._record_called_name(request, item.call_id, call.name)
            output_items.append(item)
        return output_items

    @staticmethod
    def _parse_required_tool_json(content: str) -> tuple[str, list[ToolCallItem]]:
        calls = []
        try:
            tool_call_data = loads_json(content)
            if isinstance(tool_call_data, dict):
                tool_call_data = [tool_call_data]
            if isinstance(tool_call_data, list):
                for tool in tool_call_data:
                    if not isinstance(tool, dict) or "name" not in tool:
                        continue
                    arguments = json.dumps(
                        tool.get("parameters", {}), ensure_ascii=False
                    )
                    calls.append(
                        ToolCallItem(
                            tool_index=len(calls),
                            name=tool["name"],
                            parameters=arguments,
                        )
                    )
                content = ""
        except Exception as e:
            logger.error("Required tool JSON parse error: %s", e)
        return content, calls

    def _make_response_output_items_with_harmony(
        self,
        context: HarmonyContext,
    ):
        output_items = []
        num_init_messages = (
            0
            if isinstance(context, StreamingHarmonyContext)
            else context.num_init_messages
        )
        for index, msg in enumerate(
            context.messages[num_init_messages:], num_init_messages
        ):
            items = parse_output_message(msg)
            if index in context.unexecuted_tool_calls:
                for item in items:
                    item.status = "failed"
            output_items.extend(items)
        for item in output_items:
            if isinstance(
                item, ResponseFunctionToolCall
            ) and not _complete_function_arguments(item.arguments):
                item.status = "incomplete"
        # Handle the generation stopped in the middle (if any).
        last_items = parse_remaining_state(context.parser)
        if last_items:
            output_items.extend(last_items)
        return output_items

    def _tool_call_parsing_enabled(
        self, request: ResponsesRequest, chat_tools: list[Tool]
    ) -> bool:
        if request._tool_state.chat_tools is not None:
            # The model may call a tool it cannot call now, under `none` or before
            # the tool loads; parsing drops the call, where skipping it leaks markup.
            return bool(self.tool_call_parser)
        return bool(
            chat_tools and self.tool_call_parser and request.tool_choice != "none"
        )

    @staticmethod
    def _tool_parsing_active(request: ResponsesRequest, chat_tools: list) -> bool:
        return bool(
            chat_tools
            and request.tool_choice != "none"
            and not request._response_parser_json_response_format
        )

    @staticmethod
    def _tool_parser_owns_format(parser: FunctionCallParser) -> bool:
        return parser.owns_tool_format()

    def _uses_required_tool_json(
        self, request: ResponsesRequest, chat_tools: list[Tool]
    ) -> bool:
        """Whether required/named tool output is constrained to the generic JSON
        array, rather than to the configured detector's native framing."""
        tool_choice = request.effective_tool_choice()
        if not chat_tools or not (
            tool_choice == "required" or isinstance(tool_choice, dict)
        ):
            return False
        if not self.tool_call_parser:
            return True
        probe = FunctionCallParser(
            chat_tools,
            self.tool_call_parser,
            tokenizer=self.tokenizer_manager.tokenizer,
            tool_choice=tool_choice,
        )
        return not self._tool_parser_owns_format(probe)

    @staticmethod
    def _chat_tool_choice(tool_choice: Any) -> Any:
        """Nest an ``effective_tool_choice()`` result the way chat expects:
        ``{"type":"function","name":X}`` -> ``{...,"function":{"name":X}}``."""
        if not isinstance(tool_choice, dict):
            return tool_choice
        return {"type": "function", "function": {"name": tool_choice["name"]}}

    def _renders_natively(self, request: ResponsesRequest) -> bool:
        """Whether the served encoding renders the request in its own wire form,
        which tool search, namespace tools and deferred tools take."""
        return self.native_tool_loading and (
            any(
                tool.type in (TOOL_SEARCH, "namespace")
                or (tool.type in ("function", "custom") and tool.defer_loading)
                for tool in request.tools
            )
            or any(
                isinstance(item, dict) and item.get("type") in TOOL_SEARCH_ITEMS
                for item in self._history_items(request)
            )
        )

    def _history_items(self, request: ResponsesRequest) -> list:
        """The input history, before `previous_response_id` is known to exist."""
        stored = self.msg_store.get(request.previous_response_id) or []
        return list(stored) + (request.input if isinstance(request.input, list) else [])

    def _native_tools_error(self, request: ResponsesRequest) -> Optional[str]:
        # A name keeps the kind it first has, which its calls are reported as.
        kinds = {
            tool.name: tool.type
            for tool in request.tools
            if tool.type in ("function", "custom")
        }
        deferred: dict[str, ResponseTool] = {}
        for tool in request.tools:
            if tool.type in ("custom", "namespace") and not tool.name:
                return f"{tool.type} tools must have a name"
            if (
                tool.type in ("function", "custom")
                and tool.defer_loading
                and _json_identity(deferred.setdefault(tool.name, tool))
                != _json_identity(tool)
            ):
                return (
                    f"tools defers {tool.name!r} more than once, with different "
                    "definitions"
                )
            if (
                tool.type == TOOL_SEARCH
                and tool.model_extra.get("execution") != "client"
            ):
                return (
                    'tool_search requires execution "client": this server runs no '
                    "searches"
                )
            if tool.type == "namespace" and not _holds_function_tools(tool.tools):
                return NAMESPACE_MEMBERS_ERROR
        for item in self._history_items(request):
            if not isinstance(item, dict) or item.get("type") != "tool_search_output":
                continue
            try:
                tools = tool_search_output_tools(item)
            except ValueError as exc:
                return str(exc)
            for tool in tools:
                if tool["type"] == "namespace":
                    if not _holds_function_tools(tool.get("tools")):
                        return NAMESPACE_MEMBERS_ERROR
                    continue
                # The served encoding renders no other custom tool.
                if tool["type"] == "custom" and tool["name"] != APPLY_PATCH:
                    return (
                        f"tool_search_output can load only the {APPLY_PATCH!r} "
                        "custom tool"
                    )
                kind = kinds.setdefault(tool["name"], tool["type"])
                if kind != tool["type"]:
                    return (
                        f"tool_search_output returns {tool['name']!r} as a "
                        f"{tool['type']} tool, but it is a {kind} tool"
                    )
        return None

    def _prepare_native_responses_prompt(
        self, request: ResponsesRequest, chat_request: ChatCompletionRequest
    ) -> None:
        """Render the request's own wire form into `chat_request`, whose tools and
        choice become the ones the history has loaded."""
        choice = request.effective_tool_choice()
        history = self._response_input_history(request)
        stored = len(self.msg_store.get(request.previous_response_id) or [])
        calls = self.call_store.get(request.previous_response_id) or {}
        items, history_indices = [], []
        for index, item in enumerate(history):
            item = self._native_input_item(item)
            if item is not None:
                items.append(item)
                history_indices.append(index)
        body = {
            "input": items,
            "tools": [
                _rendered_tool(tool.model_dump(exclude_unset=True))
                for tool in request.tools
            ],
        }
        if request.instructions:
            body["instructions"] = request.instructions
        if choice == "none":
            body["tool_choice"] = "none"
        resolved_prefix = sum(index < stored for index in history_indices)
        prompt = self.prepare_native_prompt(
            chat_request,
            protocol="responses",
            body=body,
            resolved_input_prefix=resolved_prefix,
        )
        canonical = list(history)
        for input_index, tools in prompt.resolved_search_results.items():
            index = history_indices[input_index]
            item = dict(canonical[index])
            item["tools"] = tools
            canonical[index] = item
        request._continued = canonical, calls
        replay_error = self._stored_calls_error(calls, prompt)
        if replay_error is not None:
            raise _ReplayedCallError(replay_error)
        tools = prompt.tools
        request._tool_state = msgspec.structs.replace(
            request._tool_state,
            chat_tools=tools,
            names={
                call_name: {"namespace": namespace, "name": name}
                for call_name, (namespace, name) in prompt.namespace_names.items()
            },
            discovered_custom_names=frozenset(
                tool["name"]
                for item in body["input"]
                if isinstance(item, dict) and item.get("type") == "tool_search_output"
                for tool in item["tools"]
                if tool["type"] == "custom"
            ),
        )
        if isinstance(choice, dict):
            name = self._native_chosen_name(
                request, choice=choice, namespace_names=prompt.namespace_names
            )
            chat_request.tool_choice = ToolChoice(
                function=ToolChoiceFuncName(name=name)
            )
        elif choice == "required" and not tools:
            raise ResponseToolChoiceError(
                'tool_choice="required" needs a tool the model can call'
            )
        else:
            chat_request.tool_choice = choice if tools else "none"

    def _native_chosen_name(
        self,
        request: ResponsesRequest,
        *,
        choice: dict[str, Any],
        namespace_names: dict[str, tuple[str, str]],
    ) -> str:
        tools = request._tool_state.chat_tools
        name = choice["name"]
        if "namespace" in choice:
            # Recipe registers each distinct definition once, in conversion order, and
            # an exact relist reuses it, so this forces the last registered one.
            member = (choice["namespace"], name)
            name = next(
                (
                    tool.function.name
                    for tool in reversed(tools)
                    if namespace_names.get(tool.function.name) == member
                ),
                None,
            )
        if not any(tool.function.name == name for tool in tools):
            raise ResponseToolChoiceError(
                f"Tool {choice['name']!r} is not declared in tools without "
                "defer_loading or loaded by a tool_search_output"
            )
        kind = "custom" if name in self._custom_tool_names(request) else "function"
        if choice["type"] != kind:
            raise ResponseToolChoiceError(
                f"tool_choice names {choice['name']!r} as a {choice['type']} tool, "
                f"but it is a {kind} tool"
            )
        return name

    @classmethod
    def _native_input_item(cls, item: Any) -> Any:
        if isinstance(item, BaseModel):
            item = item.model_dump(exclude_none=True)
        if isinstance(item, dict) and item.get("type") == "reasoning":
            # recipe reads only `content`; keep the text SGLang replays from a
            # summary or a store=false client's state.
            message = cls._normalize_response_message_for_chat(item)
            if message is None:
                return None
            return {
                "type": "reasoning",
                "content": [
                    {"type": "reasoning_text", "text": message["reasoning_content"]}
                ],
            }
        return item

    @staticmethod
    def _record_called_name(request: ResponsesRequest, call_id: str, name: str) -> None:
        """Keep the name the model called a namespace member by: the item reports
        its namespace and own name, which several call names can share."""
        if request._tool_state.chat_tools is not None and (
            name in request._tool_state.names
        ):
            request._called_tool_names[call_id] = name

    @staticmethod
    def _stored_calls_error(
        calls: dict[str, _StoredCall], prompt: NativePrompt
    ) -> Optional[str]:
        """Why a stored namespace member call no longer stands for what the model
        called: recipe names a member's definitions in conversion order, so other
        tools can move a name. A call the client sends back carries no such record
        and binds by its name alone."""
        definitions = {tool.function.name: tool.function for tool in prompt.tools}
        offered = set(prompt.namespace_names.values())
        for call in calls.values():
            member = prompt.namespace_names.get(call.name)
            if member is None:
                # The member is gone like any tool a continuation stops offering.
                if call.member not in offered:
                    continue
                problem = "no longer load under that name"
            elif member != call.member:
                problem = f"give to {'.'.join(member)}"
            elif _json_identity(
                definitions.get(call.name, call.definition)
            ) != _json_identity(call.definition):
                problem = "give a different definition"
            else:
                continue
            return (
                f"The stored response called {'.'.join(call.member)} as "
                f"{call.name!r}, which this request's tools and search results "
                f"{problem}; declare the tools the call was made with"
            )
        return None

    def _snapshot_continued_history(self, request: ResponsesRequest) -> None:
        """Read the history and stored calls this request continues once, and keep
        them on the request: a response it continues can finish while this one
        runs, and that answer is not one this request ever saw."""
        if request._continued is None:
            request._continued = (
                self._response_input_history(request),
                self.call_store.get(request.previous_response_id) or {},
            )

    def _store_history(self, request: ResponsesRequest, output: list) -> None:
        """Store what a continuation of the response replays: the history and
        stored calls the request continued, as it first read them, and `output`.
        A response it continued while that one ran adds nothing on completing, and
        an earlier response of the same id leaves nothing behind."""
        self._snapshot_continued_history(request)
        history, calls = request._continued
        calls = dict(calls)
        definitions = {
            tool.function.name: tool.function
            for tool in request._tool_state.chat_tools or []
        }
        for call_id, name in request._called_tool_names.items():
            member = request._tool_state.names[name]
            calls[call_id] = _StoredCall(
                name=name,
                member=(member["namespace"], member["name"]),
                definition=definitions[name],
            )
        self.msg_store[request.request_id] = history + self._replayed_output_items(
            request, output
        )
        self.call_store[request.request_id] = calls

    @staticmethod
    def _replayed_output_items(request: ResponsesRequest, output: list) -> list[dict]:
        """`output` as the history a later request replays: a namespace member's
        call under the name the model called it by."""
        items = []
        for item in output:
            item = item.model_dump(exclude_none=True)
            called_name = request._called_tool_names.get(item.get("call_id"))
            if called_name is not None:
                item = {**item, "name": called_name}
                del item["namespace"]
            items.append(item)
        return items

    @staticmethod
    def _custom_tool_names(request: ResponsesRequest) -> set[str]:
        tools = request.tools
        if request._tool_state.chat_tools is not None:
            # A deferred declaration counts once a search result has loaded it.
            tools = [tool for tool in tools if not tool.defer_loading]
        return custom_tool_names(tools) | request._tool_state.discovered_custom_names

    @staticmethod
    def _client_tool_search(request: ResponsesRequest) -> bool:
        return request._tool_state.chat_tools is not None and any(
            tool.type == TOOL_SEARCH for tool in request.tools
        )

    def _response_tools_to_chat_tools(self, request: ResponsesRequest) -> list[Tool]:
        if request._tool_state.chat_tools is not None:
            return list(request._tool_state.chat_tools)
        # ``function`` and ``custom`` tools flow to chat; built-ins go through
        # harmony. A custom tool is shimmed into a single-string function tool.
        chat_tools = []
        is_muse = self.tool_call_parser == "muse"
        for tool in request.tools:
            if is_muse and tool.type == "namespace" and tool.name:
                # Members are called as ``<namespace>.<function>``; register those
                # names so the tool-call parser accepts the calls.
                for member in namespace_functions(tool):
                    chat_tools.append(
                        Tool(
                            type="function",
                            function=Function(
                                name=f"{tool.name}.{member['name']}",
                                description=member.get("description"),
                                parameters=member.get("parameters"),
                                strict=bool(member.get("strict", False)),
                                defer_loading=member.get("defer_loading"),
                            ),
                        )
                    )
                continue
            if tool.type == "function":
                description, parameters = tool.description, tool.parameters
            elif tool.type == "custom" and tool.name:
                description = custom_tool_description(tool.description, tool.format)
                parameters = custom_tool_parameters()
            else:
                continue
            chat_tools.append(
                Tool(
                    type="function",
                    function=Function(
                        name=tool.name,
                        description=description,
                        parameters=parameters,
                        strict=tool.strict,
                        defer_loading=tool.defer_loading if is_muse else None,
                    ),
                )
            )
        return chat_tools

    def _response_tools_to_template_tools(
        self,
        request: ResponsesRequest,
    ) -> Optional[list[dict]]:
        """Tools for Muse's chat template when the request has namespace tools:
        namespaces stay nested, so the template can render namespace metadata and
        namespace-level ``defer_loading``. None keeps the flattened tool list."""
        if self.tool_call_parser != "muse" or not any(
            tool.type == "namespace" for tool in request.tools
        ):
            return None
        template_tools: list[dict] = []
        for tool in request.tools:
            if tool.type == "namespace" and tool.name:
                namespace = {
                    "type": "namespace",
                    "name": tool.name,
                    "description": tool.description or "",
                    "tools": [dict(member) for member in namespace_functions(tool)],
                }
                if tool.defer_loading is not None:
                    namespace["defer_loading"] = tool.defer_loading
                template_tools.append(namespace)
            elif tool.type in ("function", "custom") and tool.name:
                function = {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
                if tool.type == "custom":
                    function["description"] = custom_tool_description(
                        tool.description, tool.format
                    )
                    function["parameters"] = custom_tool_parameters()
                if tool.defer_loading is not None:
                    function["defer_loading"] = tool.defer_loading
                template_tools.append({"type": "function", "function": function})
        return template_tools

    @staticmethod
    def _normalize_response_content_part_for_chat(content_part: Any) -> Any:
        # Default detail=\"auto\" and lift flat min/max_dynamic_patch onto
        # image_url so the image preprocessor sees them.
        if hasattr(content_part, "model_dump"):
            content_part = content_part.model_dump(exclude_none=True)
        if not isinstance(content_part, dict):
            return content_part

        part_type = content_part.get("type")
        if part_type in ("input_text", "output_text"):
            return {"type": "text", "text": content_part.get("text", "")}

        if part_type == "input_image":
            image_url = content_part.get("image_url")
            if isinstance(image_url, dict):
                image_url_obj = image_url.copy()
            else:
                image_url_obj = {"url": image_url}
            if not image_url_obj.get("detail"):
                image_url_obj["detail"] = content_part.get("detail") or "auto"
            for key in (
                "min_dynamic_patch",
                "max_dynamic_patch",
                "max_long_side_pixel",
            ):
                if key in content_part and key not in image_url_obj:
                    image_url_obj[key] = content_part[key]
            return {"type": "image_url", "image_url": image_url_obj}

        if part_type == "text":
            return content_part

        if part_type == "image_url":
            image_url = content_part.get("image_url")
            if isinstance(image_url, str):
                image_url = {
                    "url": image_url,
                    "detail": content_part.get("detail", "auto"),
                }
            elif isinstance(image_url, dict):
                image_url = image_url.copy()
                if not image_url.get("detail"):
                    image_url["detail"] = content_part.get("detail") or "auto"
            return {**content_part, "image_url": image_url}

        return content_part

    @classmethod
    def _tool_output_for_chat(cls, output: Any, *, keep_media: bool = True) -> Any:
        """``output`` may be a string or an array of content parts (OpenAI allows
        both). Text-only arrays flatten to a string; arrays with images keep
        their parts so the chat template renders the images. Without
        ``keep_media`` (a text-only model, where media validation would reject
        the images) every array flattens to its text."""
        if not isinstance(output, list):
            return output
        parts = [p for p in output if isinstance(p, dict)]
        if not keep_media or not any(
            p.get("type") in ("input_image", "image_url") for p in parts
        ):
            return "".join(p.get("text", "") for p in parts)
        # Other parts keep only their text, as in the string path above, so
        # parts chat validation rejects (input_file, untyped, refusal) drop out.
        # NOTE: adjacent text parts merge with "" like the string path; chat
        # templates join separate text parts with " " or render each one apart.
        chat_parts = []
        skipped_image = False
        for part in parts:
            part_type = part.get("type")
            if part_type == "input_image" and not part.get("image_url"):
                skipped_image = True  # A file_id-only image has no URL to load.
            elif part_type in _TOOL_OUTPUT_MEDIA_PART_TYPES:
                chat_parts.append(cls._normalize_response_content_part_for_chat(part))
            elif "text" in part:
                if chat_parts and chat_parts[-1]["type"] == "text":
                    text = chat_parts[-1]["text"] + part["text"]
                    chat_parts[-1] = {"type": "text", "text": text}
                else:
                    chat_parts.append({"type": "text", "text": part["text"]})
        if skipped_image and not any(
            p["type"] != "text" or p["text"] for p in chat_parts
        ):
            raise _MediaInputValidationError(
                "function_call_output has no usable content: its image has no "
                "image_url, and file_id images are not supported."
            )
        return chat_parts

    @staticmethod
    def _chat_tool_call_message(message: dict, name: Any, arguments: str) -> dict:
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": message.get("call_id") or message.get("id"),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        }

    @classmethod
    def _normalize_response_message_for_chat(
        cls,
        message: Any,
        *,
        tool_call_parser: Optional[str] = None,
        keep_media: bool = True,
    ) -> Any:
        """Convert one Responses-API input item to a chat-completions message."""
        if hasattr(message, "model_dump"):
            message = message.model_dump(exclude_none=True)
        if not isinstance(message, dict):
            return message

        # Most chat templates only recognize system/user/assistant/tool; collapse
        # ``developer`` to ``system`` at the boundary, labelled so the instruction
        # tier survives the collapse.
        if message.get("role") == "developer":
            message = {
                **message,
                "role": "system",
                "content": label_developer_content(message.get("content")),
            }

        msg_type = message.get("type")
        if msg_type == "function_call":
            # Coerce ``arguments`` to a valid JSON-object string so the chat
            # template's unconditional ``loads_json`` survives truncated or
            # dict-shaped echoes.
            raw = message.get("arguments")
            if isinstance(raw, str):
                try:
                    parsed = loads_json(raw) if raw else None
                except json.JSONDecodeError:
                    parsed = None
                if not isinstance(parsed, dict):
                    raw = "{}"
            elif isinstance(raw, dict):
                raw = dumps_json(raw).decode("utf-8")
            else:
                raw = "{}"
            name = message.get("name")
            if tool_call_parser == "muse" and message.get("namespace"):
                name = f"{message['namespace']}.{name}"
            return cls._chat_tool_call_message(message, name, raw)
        if msg_type == "custom_tool_call":
            # Replay through the same single-string shim the tool was offered as.
            return cls._chat_tool_call_message(
                message,
                message.get("name"),
                encode_custom_tool_input(message.get("input") or ""),
            )
        if msg_type in ("function_call_output", "custom_tool_call_output"):
            return {
                "role": "tool",
                "tool_call_id": message.get("call_id"),
                "content": cls._tool_output_for_chat(
                    message.get("output", ""), keep_media=keep_media
                ),
            }
        # Reasoning items render as {role: assistant, reasoning_content};
        # empty ones drop instead of injecting an empty assistant block.
        if msg_type == "reasoning":
            # Prefer ``summary``; fall back to ``content`` only when summary
            # is empty, since clients often populate both with the same text.
            def _collect(parts):
                out: list[str] = []
                for entry in parts or []:
                    if isinstance(entry, dict):
                        text = entry.get("text")
                        if text:
                            out.append(text)
                return out

            text_parts = _collect(message.get("summary"))
            if not text_parts:
                text_parts = _collect(message.get("content"))
            if not text_parts:
                # A store=false client may replay only the opaque blob.
                restored = decode_reasoning_state(message.get("encrypted_content"))
                if restored:
                    text_parts = [restored]
            if not text_parts:
                return None
            return {
                "role": "assistant",
                "reasoning_content": "\n".join(text_parts),
            }
        if msg_type == "web_search_call":
            return None
        if msg_type not in (None, "message"):
            raise ValueError(f"Unsupported Responses API input item type: {msg_type!r}")

        content = message.get("content")
        if not isinstance(content, list):
            return {
                k: v
                for k, v in message.items()
                if v is not None and k not in ("id", "status", "type")
            }

        return {
            k: v
            for k, v in {
                **message,
                "content": [
                    cls._normalize_response_content_part_for_chat(part)
                    for part in content
                ],
            }.items()
            if v is not None and k not in ("id", "status", "type")
        }

    @staticmethod
    def _merge_consecutive_assistant_messages(
        messages: list,
    ) -> list:
        """Collapse runs of consecutive ``assistant`` dicts into one entry,
        joining ``content`` and concatenating ``tool_calls`` and
        ``reasoning_content`` so a logical turn renders as a single block."""
        merged: list = []
        for msg in messages:
            if (
                isinstance(msg, dict)
                and msg.get("role") == "assistant"
                and merged
                and isinstance(merged[-1], dict)
                and merged[-1].get("role") == "assistant"
                and (
                    merged[-1].get("phase") == msg.get("phase")
                    or set(merged[-1]) == {"role", "reasoning_content"}
                    or (
                        merged[-1].get("phase") == "commentary"
                        and set(msg) == {"role", "tool_calls"}
                    )
                )
            ):
                prev = merged[-1] = dict(merged[-1])
                if msg.get("phase") is not None:
                    prev["phase"] = msg["phase"]
                # Lift mixed str/list content to list parts so non-text parts
                # (e.g. image_url) survive when the two sides differ in shape.
                new_content = msg.get("content")
                if new_content is not None and new_content != "":
                    prev_content = prev.get("content")
                    if prev_content is None or prev_content == "":
                        prev["content"] = new_content
                    elif isinstance(prev_content, str) and isinstance(new_content, str):
                        sep = "\n\n" if prev_content and new_content else ""
                        prev["content"] = prev_content + sep + new_content
                    else:

                        def _as_parts(c):
                            if isinstance(c, list):
                                return list(c)
                            if isinstance(c, str) and c:
                                return [{"type": "text", "text": c}]
                            return []

                        prev["content"] = _as_parts(prev_content) + _as_parts(
                            new_content
                        )
                new_calls = msg.get("tool_calls")
                if new_calls:
                    prev_calls = prev.get("tool_calls") or []
                    prev["tool_calls"] = prev_calls + list(new_calls)
                new_reasoning = msg.get("reasoning_content")
                if new_reasoning:
                    prev_reasoning = prev.get("reasoning_content")
                    prev["reasoning_content"] = (
                        f"{prev_reasoning}\n{new_reasoning}"
                        if prev_reasoning
                        else new_reasoning
                    )
                continue
            merged.append(msg)
        return merged

    def _response_input_history(self, request: ResponsesRequest) -> list:
        history = (
            list(self.msg_store[request.previous_response_id])
            if request.previous_response_id is not None
            else []
        )
        if isinstance(request.input, str):
            history.append({"role": "user", "content": request.input})
        else:
            history.extend(request.input)
        return history

    def _construct_input_messages(
        self,
        request: ResponsesRequest,
        prev_response: Optional[ResponsesResponse] = None,
        *,
        tool_adapter=None,
    ) -> list[ChatCompletionMessageParam]:
        messages: list[ChatCompletionMessageParam] = []
        if request.instructions:
            messages.append(
                {
                    "role": "system",
                    "content": request.instructions,
                }
            )

        for input_item in self._response_input_history(request):
            if tool_adapter is not None:
                input_item = tool_adapter.input_item(input_item)
            normalized = self._normalize_response_message_for_chat(
                input_item,
                tool_call_parser=self.tool_call_parser,
                keep_media=self.tokenizer_manager.model_config.is_multimodal,
            )
            if normalized is not None:
                messages.append(normalized)

        # One Responses-API assistant turn maps to multiple input items
        # (message + function_call(s)); collapse them into one chat message
        # so chat templates render a single assistant block per turn.
        if getattr(self, "chat_encoding_spec", None) != "ergo":
            messages = self._merge_consecutive_assistant_messages(messages)

        # Preserve the history prefix when a later instruction is appended.
        if self.supports_inline_system:
            return messages

        # Most chat templates expect a single leading ``system`` message;
        # coalesce any ``instructions`` + interleaved ``developer`` entries.
        system_chunks: list[str] = []
        other_msgs: list = []
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "system":
                content = m.get("content")
                if isinstance(content, str):
                    system_chunks.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            text = part.get("text")
                            if isinstance(text, str):
                                system_chunks.append(text)
            else:
                other_msgs.append(m)
        if system_chunks:
            return [
                {"role": "system", "content": "\n\n".join(system_chunks)}
            ] + other_msgs
        return other_msgs

    def _construct_input_messages_with_harmony(
        self,
        request: ResponsesRequest,
        prev_response: Optional[ResponsesResponse],
    ) -> list[OpenAIMessage]:
        messages: list[OpenAIMessage] = []
        reasoning_effort = request.reasoning.effort if request.reasoning else None
        tool_types = [tool.type for tool in request.tools]
        enable_browser = (
            any(t in tool_types for t in ("web_search", "web_search_preview"))
            and self.tool_server is not None
        )
        enable_code_interpreter = (
            "code_interpreter" in tool_types and self.tool_server is not None
        )
        sys_msg = get_system_message(
            reasoning_effort=reasoning_effort,
            browser_description=(
                self.tool_server.get_tool_description("browser")
                if self.tool_server and enable_browser
                else None
            ),
            python_description=(
                self.tool_server.get_tool_description("python")
                if self.tool_server and enable_code_interpreter
                else None
            ),
        )
        messages.append(sys_msg)
        dev_msg = get_developer_message(request.instructions, request.tools)
        messages.append(dev_msg)
        if prev_response is not None:
            messages.extend(self.msg_store[prev_response.id])
        # Append the new input.
        # Responses API supports simple text inputs without chat format.
        if isinstance(request.input, str):
            messages.append(get_user_message(request.input))
        else:
            if prev_response is not None:
                prev_outputs = list(prev_response.output)
            else:
                prev_outputs = []
            for response_msg in request.input:
                messages.append(parse_response_input(response_msg, prev_outputs))
                item_type = (
                    response_msg.get("type")
                    if isinstance(response_msg, dict)
                    else response_msg.type
                )
                if item_type in ("function_call", "custom_tool_call"):
                    prev_outputs.append(response_msg)
        return messages

    async def _run_background_request(
        self,
        request: ResponsesRequest,
        sampling_params: Any,
        result_generator: AsyncIterator[Any],
        context: ConversationContext,
        model_name: str,
        tokenizer: Any,
        request_metadata: RequestResponseMetadata,
        created_time: Optional[int] = None,
        *,
        require_reasoning: bool,
        tool_adapter=None,
    ):
        try:
            # Update the status to "in_progress"
            async with self.response_store_lock:
                stored_response = self.response_store.get(request.request_id)
                assert stored_response is not None
                stored_response.status = "in_progress"

            response = await self.responses_full_generator(
                request,
                sampling_params,
                result_generator,
                context,
                model_name,
                tokenizer,
                request_metadata,
                created_time,
                require_reasoning=require_reasoning,
                tool_adapter=tool_adapter,
            )
        except Exception as e:
            logger.exception("Background request failed for %s", request.request_id)
            response = self.create_error_response(str(e))

        if isinstance(response, ORJSONResponse):
            # If the request has failed, update the status to "failed"
            response_id = request.request_id
            error_payload = self._error_from_json_response(response)
            async with self.response_store_lock:
                stored_response = self.response_store.get(response_id)
                assert stored_response is not None
                if stored_response.status not in ("completed", "cancelled"):
                    stored_response.status = "failed"
                    stored_response.error = error_payload

    @staticmethod
    def _error_from_json_response(response: ORJSONResponse) -> dict[str, str]:
        try:
            payload = loads_json(response.body)
        except (TypeError, ValueError):
            return {"code": "server_error", "message": ""}
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            payload = payload["error"]
        if not isinstance(payload, dict):
            return {"code": "server_error", "message": ""}
        code = payload.get("type") or payload.get("code")
        return {
            "code": code if isinstance(code, str) and code else "server_error",
            "message": str(payload.get("message") or ""),
        }

    async def retrieve_responses(
        self,
        response_id: str,
    ) -> Union[ResponsesResponse, ORJSONResponse]:
        if not self.enable_response_store:
            return self._response_store_disabled_error("response_id")
        if not response_id.startswith("resp_"):
            return self._make_invalid_id_error(response_id)

        async with self.response_store_lock:
            response = self.response_store.get(response_id)

        if response is None:
            return self._make_not_found_error(response_id)
        return response

    async def cancel_responses(
        self,
        response_id: str,
    ) -> Union[ResponsesResponse, ORJSONResponse]:
        if not self.enable_response_store:
            return self._response_store_disabled_error("response_id")
        if not response_id.startswith("resp_"):
            return self._make_invalid_id_error(response_id)

        async with self.response_store_lock:
            response = self.response_store.get(response_id)
            if response is None:
                return self._make_not_found_error(response_id)

            prev_status = response.status
            if prev_status not in ("queued", "in_progress"):
                # already terminal; a second cancel is a no-op, return as-is.
                return response

            # Update the status to "cancelled"
            response.status = "cancelled"

        # The response_id is the same as the rid used when submitting the request
        self.tokenizer_manager.abort_request(rid=response_id)

        if task := self.background_tasks.get(response_id):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                logger.exception("Background task for %s was cancelled", response_id)
        return response

    def _make_invalid_id_error(self, response_id: str):
        return self.create_error_response(
            message=(
                f"Invalid 'response_id': '{response_id}'. "
                "Expected an ID that begins with 'resp'."
            ),
            err_type="invalid_request_error",
            param="response_id",
        )

    def _make_not_found_error(self, response_id: str):
        return self.create_error_response(
            message=f"Response with id '{response_id}' not found.",
            err_type="invalid_request_error",
            status_code=HTTPStatus.NOT_FOUND,
            param="response_id",
        )

    async def responses_stream_generator(
        self,
        request: ResponsesRequest,
        sampling_params: Any,
        result_generator: AsyncIterator[StreamingHarmonyContext],
        context: StreamingHarmonyContext,
        model_name: str,
        tokenizer: Any,
        request_metadata: RequestResponseMetadata,
        created_time: Optional[int] = None,
        *,
        require_reasoning: bool,
    ) -> AsyncGenerator[str, None]:
        created_time = created_time or int(time.time())
        sequence_number = 0
        emitted_items = []
        active_item = None
        active_model = None
        num_messages = 0

        def _send_event(event_type: str, **fields):
            nonlocal sequence_number
            payload = {"type": event_type, "sequence_number": sequence_number, **fields}
            sequence_number += 1
            return f"event: {event_type}\ndata: {dumps_json(payload).decode()}\n\n"

        def _update_item(item, *, done=False, status="completed"):
            nonlocal active_item, active_model
            if item.type == "reasoning":
                item = self._make_reasoning_item(
                    request,
                    "\n".join(part.text for part in item.content or []),
                    item_id=item.id,
                    status=item.status,
                )
            snapshot = item.model_dump()
            output_index = len(emitted_items)
            if active_item is None:
                active_item = dict(snapshot)
                if "status" in active_item:
                    active_item["status"] = "in_progress"
                for field in ("content", "summary"):
                    if field in active_item:
                        active_item[field] = []
                for field in ("arguments", "code"):
                    if field in active_item:
                        active_item[field] = ""
                if "encrypted_content" in active_item:
                    active_item["encrypted_content"] = None
                yield _send_event(
                    "response.output_item.added",
                    output_index=output_index,
                    item=active_item,
                )
                if item.type in ("web_search_call", "code_interpreter_call"):
                    yield _send_event(
                        f"response.{item.type}.in_progress",
                        output_index=output_index,
                        item_id=active_item["id"],
                    )
            elif active_item["type"] != snapshot["type"]:
                raise ValueError(
                    f"Harmony changed item type before closing the previous item, rid={request.request_id}"
                )

            snapshot["id"] = active_item["id"]
            if "call_id" in active_item:
                snapshot["call_id"] = active_item["call_id"]
            active_model = type(item).model_validate(snapshot)
            common = {"output_index": output_index, "item_id": active_item["id"]}

            for field in ("content", "summary"):
                parts = snapshot.get(field) or []
                if not parts:
                    continue
                is_summary = field == "summary"
                event_prefix = (
                    "response.reasoning_summary_text"
                    if is_summary
                    else "response.output_text"
                    if item.type == "message"
                    else "response.reasoning_text"
                )
                index_key = "summary_index" if is_summary else "content_index"
                part_prefix = (
                    "response.reasoning_summary_part"
                    if is_summary
                    else "response.content_part"
                    if item.type == "message"
                    else None
                )
                for index, part in enumerate(parts):
                    part_fields = {**common, index_key: index}
                    if index == len(active_item[field]):
                        empty_part = {**part, "text": ""}
                        active_item[field].append(empty_part)
                        if part_prefix:
                            yield _send_event(
                                f"{part_prefix}.added", **part_fields, part=empty_part
                            )
                    previous_text = active_item[field][index]["text"]
                    if not part["text"].startswith(previous_text):
                        raise ValueError(
                            f"Harmony rewrote previously emitted text, rid={request.request_id}"
                        )
                    delta = part["text"][len(previous_text) :]
                    if delta:
                        extra = (
                            {"logprobs": []}
                            if item.type == "message" and not is_summary
                            else {}
                        )
                        yield _send_event(
                            f"{event_prefix}.delta", **part_fields, delta=delta, **extra
                        )
                    active_item[field][index] = part
                    if done:
                        extra = (
                            {"logprobs": []}
                            if item.type == "message" and not is_summary
                            else {}
                        )
                        yield _send_event(
                            f"{event_prefix}.done",
                            **part_fields,
                            text=part["text"],
                            **extra,
                        )
                        if part_prefix:
                            yield _send_event(
                                f"{part_prefix}.done", **part_fields, part=part
                            )

            for field, event_prefix in (
                ("arguments", "response.function_call_arguments"),
                ("code", "response.code_interpreter_call_code"),
            ):
                if field not in snapshot:
                    continue
                value = snapshot[field] or ""
                previous_value = active_item[field] or ""
                if not value.startswith(previous_value):
                    raise ValueError(
                        f"Harmony rewrote previously emitted tool input, rid={request.request_id}"
                    )
                delta = value[len(previous_value) :]
                if delta:
                    yield _send_event(f"{event_prefix}.delta", **common, delta=delta)
                active_item[field] = value
                if done:
                    yield _send_event(
                        f"{event_prefix}.done", **common, **{field: value}
                    )

            if done:
                if "status" in snapshot:
                    snapshot["status"] = status
                if item.type == "function_call" and not _complete_function_arguments(
                    snapshot["arguments"]
                ):
                    snapshot["status"] = "incomplete"
                if status == "completed" and item.type in (
                    "web_search_call",
                    "code_interpreter_call",
                ):
                    action = (
                        "searching"
                        if item.type == "web_search_call"
                        else "interpreting"
                    )
                    yield _send_event(f"response.{item.type}.{action}", **common)
                    yield _send_event(f"response.{item.type}.completed", **common)
                completed_item = type(item).model_validate(snapshot)
                yield _send_event(
                    "response.output_item.done",
                    output_index=output_index,
                    item=completed_item.model_dump(),
                )
                emitted_items.append(completed_item)
                active_item = None
                active_model = None

        initial_response = ResponsesResponse.from_request(
            request,
            sampling_params,
            model_name=model_name,
            created_time=created_time,
            output=[],
            status="in_progress",
            usage=None,
        ).model_dump()
        initial_response["tools"] = []
        yield _send_event("response.created", response=initial_response)
        yield _send_event("response.in_progress", response=initial_response)

        async for ctx in result_generator:
            for index, message in enumerate(ctx.messages[num_messages:], num_messages):
                status = "failed" if index in ctx.unexecuted_tool_calls else "completed"
                for item in parse_output_message(message):
                    for event in _update_item(item, done=True, status=status):
                        yield event
            num_messages = len(ctx.messages)
            for item in parse_remaining_state(ctx.parser):
                for event in _update_item(item):
                    yield event

        if active_model is not None:
            status = (
                "incomplete"
                if self._status_from_finish_reason(context.finish_reason) != "completed"
                else "completed"
            )
            for event in _update_item(active_model, done=True, status=status):
                yield event

        async def empty_async_generator():
            for _ in ():
                yield

        final_response = await self.responses_full_generator(
            request,
            sampling_params,
            empty_async_generator(),
            context,
            model_name,
            tokenizer,
            request_metadata,
            created_time=created_time,
            require_reasoning=require_reasoning,
            output_items=emitted_items,
        )
        response_dict = final_response.model_dump()
        response_dict["tools"] = []
        yield _send_event(f"response.{final_response.status}", response=response_dict)

    def _is_response_id_active(self, response_id: str) -> bool:
        if response_id in self._active_stream_owners:
            return True
        stored = self.response_store.get(response_id)
        return stored is not None and stored.status in ("queued", "in_progress")

    async def responses_stream_generator_non_harmony(
        self,
        request: ResponsesRequest,
        sampling_params: Any,
        result_generator: AsyncIterator[Any],
        model_name: str,
        tokenizer: Any,
        request_metadata: RequestResponseMetadata,
        created_time: Optional[int] = None,
        *,
        require_reasoning: bool,
        tool_adapter=None,
    ) -> AsyncGenerator[str, None]:
        pending: list[dict] = []
        can_call_tools = (
            bool(self._response_tools_to_chat_tools(request))
            and request.effective_tool_choice() != "none"
        )
        response_id = request.request_id
        stream_owner = await self._claim_response_id(request)
        try:
            async for event in self._responses_stream_generator_non_harmony(
                request,
                sampling_params,
                result_generator,
                model_name,
                request_metadata,
                created_time,
                require_reasoning=require_reasoning,
                tool_adapter=tool_adapter,
                stream_owner=stream_owner,
            ):
                if not event:
                    continue
                if not can_call_tools:
                    yield event
                    continue
                payload = loads_json(event.split("data: ", 1)[1])
                event_type = payload["type"]
                item_type = payload.get("item", {}).get("type")
                opens_item = event_type == "response.output_item.added"
                if pending or (
                    opens_item
                    and item_type == "message"
                    and payload["item"].get("phase") != "commentary"
                ):
                    pending.append(payload)
                    tool_follows = opens_item and item_type in CLIENT_CALL_ITEMS
                    terminal = event_type in (
                        "response.completed",
                        "response.incomplete",
                        "response.failed",
                    )
                    if tool_follows or terminal:
                        phase = "commentary" if tool_follows else "final_answer"
                        for buffered in pending:
                            if buffered.get("item", {}).get("type") == "message":
                                buffered["item"]["phase"] = phase
                            yield f"event: {buffered['type']}\ndata: {dumps_json(buffered).decode()}\n\n"
                        pending.clear()
                else:
                    yield event
        finally:
            self._release_response_claim(response_id, stream_owner)

    async def _responses_stream_generator_non_harmony(
        self,
        request: ResponsesRequest,
        sampling_params: Any,
        result_generator: AsyncIterator[Any],
        model_name: str,
        request_metadata: RequestResponseMetadata,
        created_time: Optional[int] = None,
        *,
        require_reasoning: bool,
        tool_adapter=None,
        stream_owner: object | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a /v1/responses response as typed OpenAI SSE events for
        non-harmony models. Each engine chunk is run through the reasoning
        and function-call parsers; leftover text becomes
        ``response.output_text.delta``.
        """

        created_time = created_time or int(time.time())
        sequence_number = 0

        translate_event = (
            tool_adapter.event if tool_adapter and tool_adapter.builtins else None
        )

        def _send_event(event):
            nonlocal sequence_number
            if hasattr(event, "sequence_number"):
                event.sequence_number = sequence_number
            event_type = getattr(event, "type", "unknown")
            payload = event.model_dump()
            if isinstance(getattr(event, "item", None), ResponseOutputMessage):
                payload["item"] = event.item.model_dump()
            if translate_event is not None:
                # An event the adapter suppresses takes no sequence number.
                payload = translate_event(payload)
                if payload is None:
                    return ""
                event_type = payload["type"]
            sequence_number += 1
            return f"event: {event_type}\ndata: {dumps_json(payload).decode()}\n\n"

        initial_response = ResponsesResponse.from_request(
            request,
            sampling_params,
            model_name=model_name,
            created_time=created_time,
            output=[],
            status="in_progress",
            usage=None,
        )
        for event_type in ("response.created", "response.in_progress"):
            yield _send_event(
                ResponsesLifecycleEvent(type=event_type, response=initial_response)
            )

        chat_tools = self._response_tools_to_chat_tools(request)
        custom_names = self._custom_tool_names(request)
        namespace_names = (
            namespace_function_names(request.tools)
            if self.tool_call_parser == "muse"
            else {}
        )
        tool_choice = request.effective_tool_choice()
        required_json = self._uses_required_tool_json(request, chat_tools)
        client_tool_search = self._client_tool_search(request)
        encoding_output = self._encoding_output()
        token_stream = (
            encoding_output.new_responses_stream(
                request=request,
                require_reasoning=require_reasoning,
                separate_reasoning=bool(self.reasoning_parser),
                parse_tool_calls=(
                    self._tool_call_parsing_enabled(request, chat_tools)
                    and not required_json
                ),
                tools=chat_tools,
            )
            if encoding_output is not None
            else None
        )
        tool_parser: Optional[Union[FunctionCallParser, JsonArrayParser]] = None
        if required_json:
            tool_parser = JsonArrayParser()
        elif (
            token_stream is None
            and self._tool_call_parsing_enabled(request, chat_tools)
            and not request._response_parser_json_response_format
        ):
            tool_parser = FunctionCallParser(
                chat_tools,
                self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_choice=tool_choice,
                prefix=request._response_parser_prefix,
                constrained=grammar_holds_calls(
                    request._response_parser_tool_grammar,
                    request._response_parser_grammar_start,
                ),
                answer_or_tools=request._answer_or_tools_constrained,
                strip_answer_framing=self.reasoning_parser != "kimi_k3",
            )
        reasoning_parser_obj: Optional[ReasoningParser] = None
        if token_stream is None and self.reasoning_parser:
            reasoning_parser_obj = ReasoningParser(
                model_type=self.reasoning_parser,
                stream_reasoning=True,
                # A template that prefills <think> forces the parser open even
                # when the request itself did not ask for reasoning, same as chat.
                force_reasoning=(
                    self.template_manager.force_reasoning or require_reasoning
                ),
                request=request,
                tokenizer=self.tokenizer_manager.tokenizer,
                eos_token_ids=self.tokenizer_manager.model_config.hf_eos_token_id,
                tool_call_parser_active=isinstance(tool_parser, FunctionCallParser),
            )
        inline_think_splitter = (
            _InlineThinkSplitter(self._inline_think_tokens()[1], True)
            if (
                token_stream is None
                and reasoning_parser_obj is None
                and tool_parser is not None
                and request._inline_reasoning_open
            )
            else None
        )

        detector = reasoning_parser_obj.detector if reasoning_parser_obj else None
        muse = detector if isinstance(detector, MuseGlimmerDetector) else None
        current_output_index = -1
        reasoning_state = {
            "open": False,
            "item_id": "",
            "output_index": -1,
            "text": "",
        }
        message_state = {
            "open": False,
            "item_id": "",
            "output_index": -1,
            "text": "",
        }
        tool_call_states: dict[int, dict[str, Any]] = {}
        # Items closed during the stream, in wire order. Feeds the final
        # ``response.completed`` snapshot and the stored response.
        emitted_items: list = []

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        total_tokens_meta = 0
        reasoning_tokens_meta = 0
        finish_reason: Optional[dict[str, Any]] = None
        # Template parsers can finalize what an aborted generation produced.
        flushes_on_abort = (
            reasoning_parser_obj is not None
            and isinstance(
                reasoning_parser_obj.detector, ResponseTemplateReasoningDetector
            )
        ) or (
            tool_parser is not None
            and not isinstance(tool_parser, JsonArrayParser)
            and isinstance(tool_parser.detector, ResponseTemplateToolDetector)
        )
        incremental = get_serving().incremental_streaming_output
        generated_parts: list[str] = []

        def _open_reasoning_item() -> str:
            nonlocal current_output_index
            current_output_index += 1
            item_id = f"rs_{random_uuid()}"
            reasoning_state.update(
                open=True,
                item_id=item_id,
                output_index=current_output_index,
                text="",
            )
            return item_id

        wants_summary = self._wants_reasoning_summary(request)

        def _close_reasoning_item():
            if not reasoning_state["open"]:
                return []
            text = reasoning_state["text"]
            completed_item = self._make_reasoning_item(
                request,
                text,
                item_id=reasoning_state["item_id"],
                status="completed",
            )
            events: list = []
            if wants_summary:
                events.append(
                    _send_event(
                        openai_responses_types.ResponseReasoningSummaryTextDoneEvent(
                            type="response.reasoning_summary_text.done",
                            item_id=reasoning_state["item_id"],
                            sequence_number=-1,
                            output_index=reasoning_state["output_index"],
                            summary_index=0,
                            text=text,
                        )
                    )
                )
                events.append(
                    _send_event(
                        openai_responses_types.ResponseReasoningSummaryPartDoneEvent(
                            type="response.reasoning_summary_part.done",
                            item_id=reasoning_state["item_id"],
                            sequence_number=-1,
                            output_index=reasoning_state["output_index"],
                            summary_index=0,
                            part=ResponseReasoningSummaryDonePart(
                                type="summary_text", text=text
                            ),
                        )
                    )
                )
            else:
                events.append(
                    _send_event(
                        openai_responses_types.ResponseReasoningTextDoneEvent(
                            type="response.reasoning_text.done",
                            item_id=reasoning_state["item_id"],
                            sequence_number=-1,
                            output_index=reasoning_state["output_index"],
                            content_index=0,
                            text=text,
                        )
                    )
                )
                events.append(
                    _send_event(
                        openai_responses_types.ResponseContentPartDoneEvent(
                            type="response.content_part.done",
                            item_id=reasoning_state["item_id"],
                            sequence_number=-1,
                            output_index=reasoning_state["output_index"],
                            content_index=0,
                            part=ResponseReasoningTextDonePart(
                                type="reasoning_text", text=text
                            ),
                        )
                    )
                )
            events += [
                _send_event(
                    openai_responses_types.ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        sequence_number=-1,
                        output_index=reasoning_state["output_index"],
                        item=completed_item,
                    )
                ),
            ]
            emitted_items.append(completed_item)
            reasoning_state["open"] = False
            return events

        def _open_message_item() -> str:
            nonlocal current_output_index
            current_output_index += 1
            item_id = f"msg_{random_uuid()}"
            message_state.update(
                open=True,
                phase="commentary" if muse and muse.is_commentary else "final_answer",
                item_id=item_id,
                output_index=current_output_index,
                text="",
            )
            return item_id

        def _close_message_item():
            if not message_state["open"]:
                return []
            text = message_state["text"]
            text_content = openai_responses_types.ResponseOutputText(
                type="output_text", text=text, annotations=[], logprobs=None
            )
            completed_item = ResponseOutputMessage(
                id=message_state["item_id"],
                type="message",
                role="assistant",
                content=[text_content],
                status="completed",
                phase=message_state["phase"],
            )
            events = [
                _send_event(
                    openai_responses_types.ResponseTextDoneEvent(
                        type="response.output_text.done",
                        sequence_number=-1,
                        output_index=message_state["output_index"],
                        content_index=0,
                        text=text,
                        logprobs=[],
                        item_id=message_state["item_id"],
                    )
                ),
                _send_event(
                    openai_responses_types.ResponseContentPartDoneEvent(
                        type="response.content_part.done",
                        sequence_number=-1,
                        item_id=message_state["item_id"],
                        output_index=message_state["output_index"],
                        content_index=0,
                        part=text_content,
                    )
                ),
                _send_event(
                    openai_responses_types.ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        sequence_number=-1,
                        output_index=message_state["output_index"],
                        item=completed_item,
                    )
                ),
            ]
            emitted_items.append(completed_item)
            message_state["open"] = False
            return events

        def _namespace_field(state: dict) -> dict:
            return {"namespace": state["namespace"]} if state["namespace"] else {}

        def _close_tool_call_state(tool_index: int):
            state = tool_call_states.get(tool_index)
            if state is None or state.get("done"):
                return []
            arguments = state["arguments"]
            events: list = []
            done_event = openai_responses_types.ResponseOutputItemDoneEvent
            if state["search"]:
                completed_item = _tool_search_call(
                    state["item_id"], state["call_id"], arguments
                )
                done_event = ResponseToolSearchCallEvent
            elif state["custom"]:
                payload = decode_custom_tool_input(arguments)
                # Deltas cannot be retracted, so a payload that no longer
                # extends what was already streamed defers to the streamed text.
                if not payload.startswith(state["payload"]):
                    payload = state["payload"] or payload
                remainder = payload[len(state["payload"]) :]
                if remainder:
                    state["payload"] = payload
                    events.append(
                        _send_event(
                            openai_responses_types.ResponseCustomToolCallInputDeltaEvent(
                                type="response.custom_tool_call_input.delta",
                                sequence_number=-1,
                                item_id=state["item_id"],
                                output_index=state["output_index"],
                                delta=remainder,
                            )
                        )
                    )
                completed_item = ResponseCustomToolCall(
                    type="custom_tool_call",
                    id=state["item_id"],
                    call_id=state["call_id"],
                    **response_tool_name(state["name"], request._tool_state.names),
                    input=payload,
                )
                events.append(
                    _send_event(
                        openai_responses_types.ResponseCustomToolCallInputDoneEvent(
                            type="response.custom_tool_call_input.done",
                            sequence_number=-1,
                            item_id=state["item_id"],
                            output_index=state["output_index"],
                            input=payload,
                        )
                    )
                )
            else:
                item_status = (
                    "incomplete"
                    if tool_index in _incomplete_tool_call_indices(tool_parser)
                    or not _complete_function_arguments(arguments)
                    else "completed"
                )
                completed_item = ResponseFunctionToolCall(
                    arguments=arguments,
                    call_id=state["call_id"],
                    **response_tool_name(state["name"], request._tool_state.names),
                    type="function_call",
                    id=state["item_id"],
                    status=item_status,
                    **_namespace_field(state),
                )
                events.append(
                    _send_event(
                        openai_responses_types.ResponseFunctionCallArgumentsDoneEvent(
                            type="response.function_call_arguments.done",
                            sequence_number=-1,
                            item_id=state["item_id"],
                            output_index=state["output_index"],
                            arguments=arguments,
                            **response_tool_name(
                                state["name"], request._tool_state.names
                            ),
                        )
                    )
                )
            events.append(
                _send_event(
                    done_event(
                        type="response.output_item.done",
                        sequence_number=-1,
                        output_index=state["output_index"],
                        item=completed_item,
                    )
                )
            )
            emitted_items.append(completed_item)
            state["done"] = True
            return events

        is_arr = isinstance(tool_parser, JsonArrayParser)
        step_segments = None if is_arr else getattr(token_stream, "step_segments", None)
        seg: Any = None

        async def _iter_segments(src):
            nonlocal seg
            async for raw in src:
                c = raw if isinstance(raw, dict) else getattr(raw, "last_output", None)
                if not isinstance(c, dict):
                    continue
                fr = (c.get("meta_info") or {}).get("finish_reason") or finish_reason
                for i, seg in enumerate(step_segments(c, fr) or (None,)):
                    yield c if i == 0 else {}

        if step_segments is not None:
            result_generator = _iter_segments(result_generator)

        async def _parsed_chunks():
            nonlocal prompt_tokens, completion_tokens, cached_tokens
            nonlocal total_tokens_meta, reasoning_tokens_meta, finish_reason
            stream_offset = 0
            flushed = False
            async for ctx in result_generator:
                if isinstance(ctx, dict):
                    chunk = ctx
                else:
                    chunk = getattr(ctx, "last_output", None)
                if not isinstance(chunk, dict):
                    continue
                meta = chunk.get("meta_info") or {}
                prompt_tokens = meta.get("prompt_tokens", prompt_tokens)
                completion_tokens = meta.get("completion_tokens", completion_tokens)
                cached_tokens = meta.get("cached_tokens", cached_tokens)
                total_tokens_meta = meta.get("total_tokens", total_tokens_meta)
                reasoning_tokens_meta = meta.get(
                    "reasoning_tokens", reasoning_tokens_meta
                )
                finish_reason = meta.get("finish_reason") or finish_reason

                token_calls: list[ToolCallItem] = []
                if step_segments is not None:
                    if seg is None:
                        continue
                    kind, val = seg
                    reasoning_chunk = val if kind == "reasoning" else None
                    delta = val if kind == "content" else ""
                    token_calls = [val] if kind == "tool_call" else []
                    flush = False
                elif token_stream is not None:
                    reasoning_chunk, delta, token_calls = token_stream.step(
                        chunk, finish_reason
                    )
                    flush = False
                else:
                    text = chunk.get("text", "") or ""
                    if incremental:
                        delta = text
                        if (
                            request._response_parser_grammar_start is not None
                            or request._response_parser_tool_grammar
                        ):
                            generated_parts.append(delta)
                    else:
                        delta = text[stream_offset:]
                        stream_offset = len(text)
                    if finish_reason is not None:
                        generated = "".join(generated_parts) if incremental else text
                        delta = self._settle_response_template_stop(
                            delta, finish_reason, request, generated
                        )
                    if not delta and finish_reason is None:
                        continue
                    # finish_reason is sticky, so it would otherwise re-flush.
                    flush = (
                        not flushed
                        and finish_reason is not None
                        and (finish_reason.get("type") != "abort" or flushes_on_abort)
                    )
                    flushed = flushed or flush

                    if reasoning_parser_obj is not None:
                        if muse is not None:
                            messages, delta = muse.split_streaming_messages(delta)
                            for message in messages:
                                part = reasoning_parser_obj.parse_stream_chunk(message)
                                yield (*part, [], False, True)
                                muse.end_message()
                        reasoning_chunk, delta = (
                            reasoning_parser_obj.parse_stream_chunk(delta)
                        )
                        if flush:
                            end_reasoning, end_normal = (
                                reasoning_parser_obj.parse_stream_end(finish_reason)
                            )
                            if end_reasoning:
                                reasoning_chunk = (
                                    reasoning_chunk or ""
                                ) + end_reasoning
                            if end_normal:
                                delta = (delta or "") + end_normal
                    else:
                        reasoning_chunk = None
                yield reasoning_chunk, delta, token_calls, flush, False

        try:
            async for (
                reasoning_chunk,
                delta,
                token_calls,
                flush,
                ended,
            ) in _parsed_chunks():
                if reasoning_chunk:
                    if not reasoning_state["open"]:
                        if message_state["open"]:
                            for ev in _close_message_item():
                                yield ev
                        for tool_index in list(tool_call_states):
                            for ev in _close_tool_call_state(tool_index):
                                yield ev
                        item_id = _open_reasoning_item()
                        yield _send_event(
                            openai_responses_types.ResponseOutputItemAddedEvent(
                                type="response.output_item.added",
                                sequence_number=-1,
                                output_index=reasoning_state["output_index"],
                                item=ResponseReasoningItem(
                                    id=item_id,
                                    type="reasoning",
                                    summary=[],
                                    content=[],
                                    status="in_progress",
                                ),
                            )
                        )
                        # Clients that opt into ``reasoning.summary`` render
                        # off the ``reasoning_summary_text.*`` event stream,
                        # so mirror the trace into a summary part.
                        if wants_summary:
                            yield _send_event(
                                openai_responses_types.ResponseReasoningSummaryPartAddedEvent(
                                    type="response.reasoning_summary_part.added",
                                    item_id=item_id,
                                    output_index=reasoning_state["output_index"],
                                    summary_index=0,
                                    part=ResponseReasoningSummaryAddedPart(
                                        type="summary_text", text=""
                                    ),
                                    sequence_number=-1,
                                )
                            )
                        else:
                            yield _send_event(
                                openai_responses_types.ResponseContentPartAddedEvent(
                                    type="response.content_part.added",
                                    item_id=item_id,
                                    output_index=reasoning_state["output_index"],
                                    content_index=0,
                                    part=ResponseReasoningTextAddedPart(
                                        type="reasoning_text", text=""
                                    ),
                                    sequence_number=-1,
                                )
                            )
                    reasoning_state["text"] += reasoning_chunk
                    if wants_summary:
                        yield _send_event(
                            openai_responses_types.ResponseReasoningSummaryTextDeltaEvent(
                                type="response.reasoning_summary_text.delta",
                                item_id=reasoning_state["item_id"],
                                output_index=reasoning_state["output_index"],
                                summary_index=0,
                                delta=reasoning_chunk,
                                sequence_number=-1,
                            )
                        )
                    else:
                        yield _send_event(
                            openai_responses_types.ResponseReasoningTextDeltaEvent(
                                type="response.reasoning_text.delta",
                                item_id=reasoning_state["item_id"],
                                output_index=reasoning_state["output_index"],
                                content_index=0,
                                delta=reasoning_chunk,
                                sequence_number=-1,
                            )
                        )

                inline_prefix = ""
                if inline_think_splitter is not None:
                    inline_prefix, delta = inline_think_splitter.feed(
                        delta, finishing=finish_reason is not None
                    )
                    if not inline_think_splitter.in_reasoning:
                        inline_think_splitter = None

                if not (inline_prefix or delta or flush or token_calls or ended):
                    continue

                # Each segment is (text, calls); segments are in generation
                # order.
                if inline_think_splitter is not None:
                    segments = [(inline_prefix, [])] if inline_prefix else []
                elif isinstance(tool_parser, JsonArrayParser):
                    results = tool_parser.parse_streaming_segments(delta, chat_tools)
                    if flush:
                        results.append(tool_parser.finish(chat_tools))
                    segments = [(r.normal_text, r.calls) for r in results]
                elif token_stream is not None:
                    segments = [(delta, token_calls)]
                elif tool_parser is not None and not self._answer_started(
                    reasoning_parser_obj
                ):
                    segments = tool_parser.parse_stream_segments(
                        delta, finished=flush, finish_reason=finish_reason
                    )
                else:
                    segments = [(delta, [])]
                if inline_prefix and inline_think_splitter is None:
                    segments = [(inline_prefix, []), *segments]

                def _emit_tool_calls(calls):
                    nonlocal current_output_index
                    if calls:
                        if reasoning_state["open"]:
                            for ev in _close_reasoning_item():
                                yield ev
                        if message_state["open"]:
                            for ev in _close_message_item():
                                yield ev

                    if calls:
                        for item in emitted_items:
                            if isinstance(item, ResponseOutputMessage):
                                item.phase = "commentary"

                    for call in calls:
                        tool_index = call.tool_index
                        state = tool_call_states.get(tool_index)
                        if state is None or state.get("done"):
                            # Close other open calls first, so their
                            # output_item.done precedes the next added.
                            for other_index in list(tool_call_states):
                                if other_index != tool_index:
                                    for ev in _close_tool_call_state(other_index):
                                        yield ev
                            current_output_index += 1
                            name = call.name or ""
                            is_custom = name in custom_names
                            is_search = client_tool_search and name == TOOL_SEARCH
                            namespace, name = namespace_names.get(name, (None, name))
                            prefix = (
                                "ctc" if is_custom else "tsc" if is_search else "fc"
                            )
                            state = {
                                "item_id": f"{prefix}_{random_uuid()[:8]}",
                                "call_id": f"call_{random_uuid()[:24]}",
                                "output_index": current_output_index,
                                "name": name,
                                "namespace": namespace,
                                "arguments": "",
                                "custom": is_custom,
                                "search": is_search,
                                "payload": "",
                                "added": False,
                                "done": False,
                            }
                            tool_call_states[tool_index] = state
                            self._record_called_name(
                                request, state["call_id"], call.name or ""
                            )
                        if not state["added"]:
                            state["added"] = True
                            added_event = (
                                openai_responses_types.ResponseOutputItemAddedEvent
                            )
                            if state["search"]:
                                # Search arguments are reported whole when it completes.
                                added_item = ResponseToolSearchCall(
                                    id=state["item_id"],
                                    call_id=state["call_id"],
                                    arguments={},
                                    status="in_progress",
                                )
                                added_event = ResponseToolSearchCallEvent
                            elif state["custom"]:
                                added_item = ResponseCustomToolCall(
                                    type="custom_tool_call",
                                    id=state["item_id"],
                                    call_id=state["call_id"],
                                    **response_tool_name(
                                        state["name"], request._tool_state.names
                                    ),
                                    input="",
                                )
                            else:
                                added_item = ResponseFunctionToolCall(
                                    arguments="",
                                    call_id=state["call_id"],
                                    **response_tool_name(
                                        state["name"], request._tool_state.names
                                    ),
                                    type="function_call",
                                    id=state["item_id"],
                                    status="in_progress",
                                    **_namespace_field(state),
                                )
                            yield _send_event(
                                added_event(
                                    type="response.output_item.added",
                                    sequence_number=-1,
                                    output_index=state["output_index"],
                                    item=added_item,
                                )
                            )
                        if call.parameters:
                            state["arguments"] += call.parameters
                            if state["custom"]:
                                # The payload is a JSON string value inside the
                                # shim arguments, so un-escape what has arrived
                                # so far and stream only the new suffix.
                                decoded = decode_custom_tool_input_prefix(
                                    state["arguments"]
                                )
                                if decoded.startswith(state["payload"]) and len(
                                    decoded
                                ) > len(state["payload"]):
                                    delta = decoded[len(state["payload"]) :]
                                    state["payload"] = decoded
                                    yield _send_event(
                                        openai_responses_types.ResponseCustomToolCallInputDeltaEvent(
                                            type="response.custom_tool_call_input.delta",
                                            sequence_number=-1,
                                            item_id=state["item_id"],
                                            output_index=state["output_index"],
                                            delta=delta,
                                        )
                                    )
                            elif not state["search"]:
                                yield _send_event(
                                    openai_responses_types.ResponseFunctionCallArgumentsDeltaEvent(
                                        type="response.function_call_arguments.delta",
                                        sequence_number=-1,
                                        item_id=state["item_id"],
                                        output_index=state["output_index"],
                                        delta=call.parameters,
                                    )
                                )

                def _emit_normal_text():
                    if normal_text and _should_emit_normal_text_as_message(
                        normal_text,
                        any_tool_call_in_progress=any(
                            not s.get("done") for s in tool_call_states.values()
                        ),
                    ):
                        if reasoning_state["open"]:
                            for ev in _close_reasoning_item():
                                yield ev
                        for tool_index in list(tool_call_states):
                            for ev in _close_tool_call_state(tool_index):
                                yield ev
                        if not message_state["open"]:
                            item_id = _open_message_item()
                            yield _send_event(
                                openai_responses_types.ResponseOutputItemAddedEvent(
                                    type="response.output_item.added",
                                    sequence_number=-1,
                                    output_index=message_state["output_index"],
                                    item=ResponseOutputMessage(
                                        id=item_id,
                                        type="message",
                                        role="assistant",
                                        content=[],
                                        status="in_progress",
                                        phase=message_state["phase"],
                                    ),
                                )
                            )
                            yield _send_event(
                                openai_responses_types.ResponseContentPartAddedEvent(
                                    type="response.content_part.added",
                                    sequence_number=-1,
                                    output_index=message_state["output_index"],
                                    item_id=message_state["item_id"],
                                    content_index=0,
                                    part=openai_responses_types.ResponseOutputText(
                                        type="output_text",
                                        text="",
                                        annotations=[],
                                        logprobs=None,
                                    ),
                                )
                            )
                        message_state["text"] += normal_text
                        yield _send_event(
                            openai_responses_types.ResponseTextDeltaEvent(
                                type="response.output_text.delta",
                                sequence_number=-1,
                                content_index=0,
                                output_index=message_state["output_index"],
                                item_id=message_state["item_id"],
                                delta=normal_text,
                                logprobs=[],
                            )
                        )

                # The parser's (text, calls) tuple is unordered, but positions
                # are recoverable: continuing arguments precede this segment's
                # text, a newly opened call follows it. Classify first --
                # emitting mutates tool_call_states.
                def _is_continuing(call):
                    state = tool_call_states.get(call.tool_index)
                    return state is not None and not state.get("done")

                for normal_text, tool_calls in segments:
                    continuing = [c for c in tool_calls if _is_continuing(c)]
                    opening = [c for c in tool_calls if not _is_continuing(c)]

                    for ev in _emit_tool_calls(continuing):
                        yield ev
                    for ev in _emit_normal_text():
                        yield ev
                    for ev in _emit_tool_calls(opening):
                        yield ev
                if ended:
                    for ev in _close_reasoning_item():
                        yield ev
                    for ev in _close_message_item():
                        yield ev
        except Exception as e:
            logger.exception(
                "Error while streaming /v1/responses %s", request.request_id
            )
            failed = ResponsesResponse.from_request(
                request,
                sampling_params,
                model_name=model_name,
                created_time=created_time,
                output=[],
                status="failed",
                usage=None,
            )
            failed.error = {
                "code": (
                    e.error_type
                    if isinstance(e, ToolCallParseError)
                    else "server_error"
                ),
                "message": str(e),
            }
            await self._store_claimed_response(request, failed, stream_owner)
            yield _send_event(
                ResponsesLifecycleEvent(type="response.failed", response=failed)
            )
            return

        for ev in _close_reasoning_item():
            yield ev
        for ev in _close_message_item():
            yield ev
        for tool_index in list(tool_call_states):
            for ev in _close_tool_call_state(tool_index):
                yield ev

        final_output_items = list(emitted_items)

        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens_meta or (prompt_tokens + completion_tokens),
            reasoning_tokens=reasoning_tokens_meta,
        )
        if self.enable_prompt_tokens_details and cached_tokens:
            usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=cached_tokens
            )
        request_metadata.final_usage_info = usage

        final_response = self._build_response(
            request,
            sampling_params,
            tool_adapter=tool_adapter,
            model_name=model_name,
            created_time=created_time,
            output=final_output_items,
            status=self._status_from_finish_reason(finish_reason),
            usage=usage,
        )
        final_response.error = (
            self._error_from_finish_reason(finish_reason) or final_response.error
        )
        await self._store_claimed_response(
            request, final_response, stream_owner, history=final_response.output
        )

        yield _send_event(
            ResponsesLifecycleEvent(
                type=f"response.{final_response.status}", response=final_response
            )
        )

    async def _generate_with_builtin_tools(
        self,
        request_id: str,
        request_prompt: Any,
        adapted_request: GenerateReqInput,
        sampling_params: dict[str, Any],
        context: ConversationContext,
        raw_request: Optional[Request] = None,
    ) -> AsyncGenerator[Any, None]:
        """Generate with builtin tool support for harmony-based models."""
        while True:
            # Generate using SGLang's tokenizer manager
            generator = self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            )

            async for res in generator:
                context.append_output(res)
                # NOTE(woosuk): The stop condition is handled by the engine.
                yield context

            if not context.need_builtin_tool_call():
                # The model did not ask for a tool call we run, so we're done.
                break

            if self.is_disaggregated:
                raise ValueError(
                    "built-in tool calls are not supported with prefill-decode "
                    "disaggregation"
                )

            # Call the tool and update the context with the result.
            tool_output = await context.call_tool()
            context.append_output(tool_output)

            assert isinstance(context, HarmonyContext)
            prompt_token_ids = context.render_for_completion()
            room = max(
                self.tokenizer_manager.max_req_len
                - len(prompt_token_ids)
                - self.tokenizer_manager.num_reserved_tokens,
                1,
            )
            remaining = context.remaining_output_tokens
            if remaining is not None:
                room = min(room, remaining)
            # Override even a spent floor, or the tokenizer manager reapplies it.
            preferred = self.tokenizer_manager.preferred_sampling_params or {}
            minimum = (
                sampling_params.get("min_new_tokens", preferred.get("min_new_tokens"))
                or 0
            )
            remaining_min = max(0, minimum - context.num_output_tokens)
            adapted_request = GenerateReqInput(
                input_ids=prompt_token_ids,
                sampling_params={
                    **sampling_params,
                    "max_new_tokens": room,
                    "min_new_tokens": min(room, remaining_min),
                },
                stream=adapted_request.stream,
                rid=request_id,
                session_id=adapted_request.session_id,
                extra_key=adapted_request.extra_key,
                cache_salt=adapted_request.cache_salt,
                return_logprob=adapted_request.return_logprob,
                logprob_start_len=adapted_request.logprob_start_len,
                top_logprobs_num=adapted_request.top_logprobs_num,
                return_text_in_logprobs=adapted_request.return_text_in_logprobs,
                return_hidden_states=adapted_request.return_hidden_states,
                background=adapted_request.background,
                require_reasoning=adapted_request.require_reasoning,
            )

    def _web_tool_config(self, request: ResponsesRequest) -> Optional[WebToolConfig]:
        """Validate Harmony browser options or configure the native web tool loop."""
        if self.use_harmony:
            for tool in request.tools:
                if tool.type == "web_fetch":
                    raise ValueError(
                        "web_fetch tool type is not supported with gpt-oss Harmony models; "
                        "use web_search instead."
                    )
                if tool.type not in ("web_search", "web_search_preview"):
                    continue
                if not self.supports_browsing:
                    raise ValueError(
                        "web_search requires a browser backend. Configure a native "
                        "provider on the SGLang server with "
                        "SGLANG_WEB_SEARCH_PROVIDER=epochal (optional EPOCHAL_API_KEY) "
                        "or EXA_API_KEY, or configure a browser MCP tool server."
                    )
                extra = tool.model_extra or {}
                check_external_web_access(extra.get("external_web_access"))
                if extra.get("filters"):
                    raise ValueError(
                        "web_search filters are not supported by the built-in browser tool"
                    )
            return None
        if request.tool_choice == "none":
            return None
        # A forced client tool is the only call the turn can make.
        if isinstance(request.effective_tool_choice(), dict):
            return None
        # A request without a web tool reaches the ordinary path, which answers
        # a malformed history itself: this scan must not raise ahead of it.
        if not any(tool.type in RESPONSES_WEB_TOOL_TYPES for tool in request.tools):
            return None
        return extract_responses_web_tool_config(
            request.tools,
            self._client_tool_names(request),
            max_tool_calls=request.max_tool_calls,
        )

    def _client_tool_names(self, request: ResponsesRequest) -> set[str]:
        """Tool names the caller declares, top-level and on a history message: a
        built-in alias may take none of them, or the server would run a call the
        client meant for itself."""
        names = {
            tool.name
            for tool in request.tools
            if tool.type in ("function", "custom") and tool.name
        }
        for item in self._history_items(request):
            if not isinstance(item, dict):
                continue
            tools = item.get("tools")
            if not tools:
                continue
            if not isinstance(tools, list):
                raise ValueError("an input message's 'tools' must be a list")
            for tool in tools:
                if not isinstance(tool, dict):
                    raise ValueError("an input message's tools must be objects")
                function = tool.get("function")
                if function is not None and not isinstance(function, dict):
                    raise ValueError(
                        "an input message tool's 'function' must be an object"
                    )
                name = (function or {}).get("name")
                if name:
                    names.add(name)
        return names

    def _reject_web_tool_request(
        self, request: ResponsesRequest, *, native: bool
    ) -> Optional[ORJSONResponse]:
        """The error response for a request the built-in web tools cannot serve."""
        unservable = self._reject_unservable_web_tools(
            "built-in web tools", plural=True, param="tools"
        )
        if unservable is not None:
            return unservable
        if request.background:
            return self.create_error_response(
                "built-in web tools are not supported in background mode",
                param="background",
            )
        # A turn spends this budget directly, so a negative one is refused here
        # rather than by the sampling params of a stream already under way.
        if request.max_output_tokens is not None and request.max_output_tokens < 0:
            return self.create_error_response(
                "max_output_tokens must not be negative",
                param="max_output_tokens",
            )
        if request.is_include_output_logprobs():
            return self.create_error_response(
                "message.output_text.logprobs cannot be combined with built-in "
                "web tools: the answer takes several generations, the server's "
                "own web tool calls among them, and the logprobs would report "
                "the tokens of one of them.",
                param="include",
            )
        if native:
            return self.create_error_response(
                "built-in web tools cannot be combined with tool_search, namespace "
                "or deferred tools: the server re-renders the prompt on each turn.",
                param="tools",
            )
        return None

    def _web_tool_error_response(
        self, request: ResponsesRequest, e: Exception
    ) -> ORJSONResponse:
        """The error response a failed web tool turn answers with."""
        if isinstance(e, ToolCallParseError):
            logger.warning("Request %s: %s", request.request_id, e)
            return self.create_error_response(
                str(e), err_type=e.error_type, status_code=500
            )
        if isinstance(e, ResponseToolChoiceError):
            return self.create_error_response(str(e), param="tool_choice")
        if isinstance(e, (_ReplayedCallError, _MediaInputValidationError)):
            return self.create_error_response(str(e), param="input")
        logger.exception("Request %s: built-in web tools failed", request.request_id)
        return self.create_error_response(str(e))

    async def _create_web_tool_response(
        self,
        request: ResponsesRequest,
        prev_response: Optional[ResponsesResponse],
        raw_request: Optional[Request],
        *,
        config: WebToolConfig,
        tool_adapter,
    ) -> Union[AsyncGenerator[str, None], ResponsesResponse, ORJSONResponse]:
        """Answer a request, running the built-in web tools between its turns."""
        first_request, hidden_tool_names = self._web_turn_inputs(
            request, config, allow_builtins=bool(config.max_calls), continuation=False
        )
        try:
            messages = list(
                self._construct_input_messages(
                    request, prev_response, tool_adapter=tool_adapter
                )
            )
            # The first prompt is built before the stream opens, so an input a
            # turn cannot render is a 400 rather than a failed stream.
            _, _, engine_prompts, processed_messages = await self._make_request(
                first_request,
                None,
                self.tokenizer_manager.tokenizer,
                messages=messages,
                hidden_tool_names=hidden_tool_names,
            )
        except (ValueError, TypeError, RuntimeError, jinja2.TemplateError) as e:
            return self._web_tool_error_response(request, e)

        request_metadata = RequestResponseMetadata(request_id=request.request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        state = _WebToolState(created_time=int(time.time()))
        # The history is read before generation, as the ordinary path does, but
        # published with the response: a failed stream must leave an id it does
        # not own exactly as it found it.
        if self.enable_response_store and request.store:
            async with self.response_store_lock:
                self._snapshot_continued_history(request)

        turns = self._web_tool_turns(
            request,
            raw_request,
            messages=messages,
            config=config,
            state=state,
            first_turn=(first_request, engine_prompts, processed_messages),
        )
        driver_args = dict(
            state=state, tool_adapter=tool_adapter, request_metadata=request_metadata
        )
        if request.stream:
            return self._stream_web_tool_response(request, turns, **driver_args)
        return await self._collect_web_tool_response(request, turns, **driver_args)

    def _web_turn_inputs(
        self,
        request: ResponsesRequest,
        config: WebToolConfig,
        *,
        allow_builtins: bool,
        continuation: bool,
    ) -> tuple[ResponsesRequest, Optional[set[str]]]:
        """The request one turn runs, and the built-ins it hides from the prompt.

        A wrap-up turn hides the built-ins it has no budget for but still parses
        their calls, which would otherwise leak as raw markup. Only the first
        turn honors a forced choice: a continuation would call a tool again
        instead of answering, and its grammar would force the very call this
        loop then refuses. A first turn with no web budget drops the built-ins
        instead, so the call its grammar forces is one the client can be given.
        """
        user_tools = [
            tool for tool in request.tools if tool.type not in RESPONSES_WEB_TOOL_TYPES
        ]
        forces_client_tool = (
            not allow_builtins
            and not continuation
            and request.tool_choice == "required"
            and any(tool.type in ("function", "custom") for tool in user_tools)
        )
        if forces_client_tool:
            return request.model_copy(update={"tools": user_tools}), None
        update: dict[str, Any] = {"tools": user_tools + _builtin_response_tools(config)}
        if continuation or not allow_builtins:
            update["tool_choice"] = "auto"
        return (
            request.model_copy(update=update),
            None if allow_builtins else _builtin_tool_names(config),
        )

    async def _web_tool_turns(
        self,
        request: ResponsesRequest,
        raw_request: Optional[Request],
        *,
        messages: list,
        config: WebToolConfig,
        state: _WebToolState,
        first_turn: tuple[ResponsesRequest, list, MessageProcessingResult],
    ) -> AsyncGenerator[Any, None]:
        """Yield each turn's output items, running the web calls in between.

        A dispatched call is yielded twice, ``in_progress`` and then with its
        outcome, so a streaming caller can report a search while it runs. The
        first turn keeps the request its prompt was prepared from: rendering
        resolves template state onto it.
        """
        budget = WebToolBudget(parallel_tool_calls=request.parallel_tool_calls)
        max_turns = config.max_calls
        builtin_names = _builtin_tool_names(config)
        remaining_tokens = request.max_output_tokens
        first_request, engine_prompts, processed_messages = first_turn

        for turn in range(max_turns + 1):
            allow_builtins = turn < max_turns and not budget.exhausted(config)
            if turn:
                turn_request, hidden_tool_names = self._web_turn_inputs(
                    request, config, allow_builtins=allow_builtins, continuation=True
                )
                prepared = None
            else:
                turn_request, hidden_tool_names = first_request, None
                prepared = (engine_prompts, processed_messages)
            items, turn_tokens = await self._run_web_tool_turn(
                turn_request,
                raw_request,
                messages=messages,
                hidden_tool_names=hidden_tool_names,
                remaining_tokens=remaining_tokens,
                state=state,
                prepared=prepared,
            )
            if remaining_tokens is not None:
                remaining_tokens -= turn_tokens

            web_calls, visible = [], []
            for item in items:
                is_builtin = (
                    isinstance(item, ResponseFunctionToolCall)
                    and item.name in builtin_names
                    # A namespace member carries the same bare name; only the
                    # server's own un-namespaced call is its to run.
                    and "namespace" not in (item.model_extra or {})
                )
                (web_calls if is_builtin else visible).append(item)
            for item in visible:
                yield item

            if not self._dispatches_web_calls(
                web_calls,
                visible,
                state=state,
                allow_builtins=allow_builtins,
                remaining_tokens=remaining_tokens,
            ):
                # A call the server will not run is reported, never answered.
                state.refused_call = state.refused_call or bool(web_calls)
                for call in web_calls:
                    yield _web_search_item(config, call, "failed")
                return

            call_specs = [
                (call.call_id, call.name, call.arguments or "{}") for call in web_calls
            ]
            pending = [
                _web_search_item(config, call, "in_progress") for call in web_calls
            ]
            # The per-turn cap limits announcements. A later turn can retry.
            headroom = config.max_calls - budget.total_used
            for item in pending[: budget.turn_limit(headroom)]:
                yield item
            executions = await execute_web_tool_calls(
                self.web_search_backend, call_specs, config, budget=budget
            )
            for item, execution in zip(pending, executions):
                status = "failed" if execution.error else "completed"
                yield item.model_copy(update={"status": status})
            if len(web_calls) > headroom and budget.exhausted(config):
                state.refused_call = True
            content, reasoning = _replayed_turn_text(visible)
            append_web_tool_turn(
                messages,
                content=content,
                # Only K2 templates replay empty reasoning; others report None.
                reasoning_content=(
                    reasoning
                    if reasoning or self.reasoning_parser != "k2_horizon"
                    else ""
                ),
                builtin_calls=call_specs,
                executions=executions,
            )

    def _dispatches_web_calls(
        self,
        web_calls: list[ResponseFunctionToolCall],
        visible: list[Any],
        *,
        state: _WebToolState,
        allow_builtins: bool,
        remaining_tokens: Optional[int],
    ) -> bool:
        """Whether this turn's built-in calls run: a turn the engine cut short can
        carry a call the model never committed to, and a turn that also calls a
        client tool ends the loop for the caller to answer."""
        return (
            bool(web_calls)
            and allow_builtins
            and not any(item.type in CLIENT_CALL_ITEMS for item in visible)
            and all(call.status != "incomplete" for call in web_calls)
            and self._status_from_finish_reason(state.finish_reason) == "completed"
            and not (remaining_tokens is not None and remaining_tokens <= 0)
        )

    async def _run_web_tool_turn(
        self,
        turn_request: ResponsesRequest,
        raw_request: Optional[Request],
        *,
        messages: list,
        hidden_tool_names: Optional[set[str]],
        remaining_tokens: Optional[int],
        state: _WebToolState,
        prepared: Optional[tuple[list, MessageProcessingResult]] = None,
    ) -> tuple[list, int]:
        """Generate one turn, returning its output items and the tokens it took."""
        tokenizer = self.tokenizer_manager.tokenizer
        if prepared is None:
            _, _, engine_prompts, processed_messages = await self._make_request(
                turn_request,
                None,
                tokenizer,
                messages=messages,
                hidden_tool_names=hidden_tool_names,
            )
        else:
            engine_prompts, processed_messages = prepared
        sampling_params = self._turn_sampling_params(turn_request, processed_messages)
        if remaining_tokens is not None:
            # A zero budget stays zero, as it does without the web tools: the
            # loop ends before a turn can run on a spent budget.
            sampling_params["max_new_tokens"] = remaining_tokens
        state.sampling_params = sampling_params
        adapted_request = self._adapted_request(
            turn_request,
            engine_prompt=engine_prompts[0],
            processed_messages=processed_messages,
            sampling_params=sampling_params,
            raw_request=raw_request,
            stream=False,
            background=False,
            require_reasoning=processed_messages.require_reasoning,
        )
        self._set_turn_parser_context(turn_request, adapted_request, processed_messages)

        final_res = None
        async for res in self.tokenizer_manager.generate_request(
            adapted_request, raw_request
        ):
            final_res = res
        if final_res is None:
            raise RuntimeError(
                f"built-in web tools produced no output, rid={turn_request.request_id}"
            )

        turn_tokens = state.add_turn(final_res.get("meta_info") or {})
        text = final_res.get("text", "")
        # _reject_web_tool_request refuses output logprobs upfront, so no turn
        # here carries any.
        items = self._make_response_output_items(
            turn_request,
            self._settle_response_template_stop(
                text, state.finish_reason, turn_request, text
            ),
            output_logprobs=None,
            require_reasoning=processed_messages.require_reasoning,
            output_ids=final_res.get("output_ids"),
            finish_reason=state.finish_reason,
        )
        return items, turn_tokens

    async def _collect_web_tool_response(
        self,
        request: ResponsesRequest,
        turns: AsyncGenerator[Any, None],
        *,
        state: _WebToolState,
        tool_adapter,
        request_metadata: RequestResponseMetadata,
    ) -> Union[ResponsesResponse, ORJSONResponse]:
        output_items = []
        state.stream_owner = await self._claim_response_id(request)
        try:
            async for item in turns:
                if not _is_pending_web_search(item):
                    output_items.append(item)
        except (ValueError, TypeError, RuntimeError, jinja2.TemplateError) as e:
            return self._web_tool_error_response(request, e)
        else:
            return await self._finish_web_tool_response(
                request,
                state=state,
                output_items=output_items,
                tool_adapter=tool_adapter,
                request_metadata=request_metadata,
            )
        finally:
            self._release_response_claim(request.request_id, state.stream_owner)

    async def _stream_web_tool_response(
        self,
        request: ResponsesRequest,
        turns: AsyncGenerator[Any, None],
        *,
        state: _WebToolState,
        tool_adapter,
        request_metadata: RequestResponseMetadata,
    ) -> AsyncGenerator[str, None]:
        sequence_number = 0
        emitted_items: list[Any] = []
        translate_event = (
            tool_adapter.event if tool_adapter and tool_adapter.builtins else None
        )

        def send_event(event_type: str, **fields) -> Iterator[str]:
            """The SSE frame for one event, or nothing when the adapter drops it."""
            nonlocal sequence_number
            payload = {"type": event_type, "sequence_number": sequence_number, **fields}
            if translate_event is not None:
                # An event the adapter suppresses takes no sequence number.
                payload = translate_event(payload)
                if payload is None:
                    return
                event_type = payload["type"]
            sequence_number += 1
            yield f"event: {event_type}\ndata: {dumps_json(payload).decode()}\n\n"

        def lifecycle_response(status: str, output: list) -> ResponsesResponse:
            return ResponsesResponse.from_request(
                request,
                state.sampling_params,
                model_name=request.model,
                created_time=state.created_time,
                output=output,
                status=status,
                usage=None,
            )

        try:
            # The claim is taken here, not where the generator was built: one the
            # server never streams must leave the id to the next request.
            state.stream_owner = await self._claim_response_id(request)
            initial = lifecycle_response("in_progress", []).model_dump()
            for event_type in ("response.created", "response.in_progress"):
                for frame in send_event(event_type, response=initial):
                    yield frame

            async for item in turns:
                for event in _web_tool_item_events(
                    item,
                    send_event,
                    emitted_items,
                    wants_summary=self._wants_reasoning_summary(request),
                ):
                    yield event
        except Exception as e:
            logger.exception(
                "Request %s: built-in web tool stream failed", request.request_id
            )
            final_response = lifecycle_response("failed", emitted_items)
            final_response.error = {
                "code": (
                    e.error_type
                    if isinstance(e, ToolCallParseError)
                    else "server_error"
                ),
                "message": str(e),
            }
            await self._store_claimed_response(
                request, final_response, state.stream_owner
            )
        else:
            final_response = await self._finish_web_tool_response(
                request,
                state=state,
                output_items=emitted_items,
                tool_adapter=tool_adapter,
                request_metadata=request_metadata,
            )
        finally:
            self._release_response_claim(request.request_id, state.stream_owner)
        for frame in send_event(
            f"response.{final_response.status}", response=final_response.model_dump()
        ):
            yield frame

    async def _finish_web_tool_response(
        self,
        request: ResponsesRequest,
        *,
        state: _WebToolState,
        output_items: list,
        tool_adapter,
        request_metadata: RequestResponseMetadata,
    ) -> ResponsesResponse:
        usage = UsageInfo(
            prompt_tokens=state.prompt_tokens,
            completion_tokens=state.completion_tokens,
            total_tokens=state.prompt_tokens + state.completion_tokens,
            reasoning_tokens=state.reasoning_tokens,
        )
        if self.enable_prompt_tokens_details and state.cached_tokens:
            usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=state.cached_tokens
            )
        request_metadata.final_usage_info = usage

        status = self._status_from_finish_reason(state.finish_reason)
        refused_call = state.refused_call and status == "completed"
        response = self._build_response(
            request,
            state.sampling_params,
            tool_adapter=tool_adapter,
            model_name=request.model,
            created_time=state.created_time,
            output=output_items,
            status="incomplete" if refused_call else status,
            usage=usage,
        )
        if refused_call:
            # Incomplete because a call was refused, not because output was cut.
            response.incomplete_details = None
        response.error = self._error_from_finish_reason(state.finish_reason) or (
            response.error
        )
        await self._store_claimed_response(
            request, response, state.stream_owner, history=response.output
        )
        return response

    async def _claim_response_id(self, request: ResponsesRequest) -> Any:
        """Claim this request's response id, or None when it stores nothing or
        another request already answers under that id: only the holder stores."""
        if not (self.enable_response_store and request.store):
            return None
        async with self.response_store_lock:
            if self._is_response_id_active(request.request_id):
                return None
            owner = object()
            self._active_stream_owners[request.request_id] = owner
            return owner

    async def _store_claimed_response(
        self,
        request: ResponsesRequest,
        response: ResponsesResponse,
        owner: Any,
        *,
        history: Optional[list] = None,
    ) -> None:
        """Keep a claimed response retrievable, failed ones included, unless this
        request no longer holds that id, or the response under it was cancelled
        or is one another request is still running."""
        if owner is None:
            return
        async with self.response_store_lock:
            stored = self.response_store.get(response.id)
            if self._active_stream_owners.get(response.id) is not owner or (
                stored is not None
                and stored.status in ("queued", "in_progress", "cancelled")
            ):
                return
            self.response_store[response.id] = response
            if history is not None:
                self._store_history(request, history)

    def _release_response_claim(self, response_id: str, owner: Any) -> None:
        """Drop a claim on a response id once the request holding it is done."""
        if owner is not None and self._active_stream_owners.get(response_id) is owner:
            del self._active_stream_owners[response_id]
