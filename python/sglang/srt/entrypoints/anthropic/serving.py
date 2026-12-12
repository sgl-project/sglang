"""Handler for Anthropic Messages API requests.

Converts Anthropic requests to OpenAI ChatCompletion format, delegates to
OpenAIServingChat for processing, and converts responses back to Anthropic format.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional, Union

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicContentBlock,
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicCustomTool,
    AnthropicError,
    AnthropicErrorResponse,
    AnthropicMessage,
    AnthropicMessageEndDelta,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicStreamEvent,
    AnthropicUsage,
    AnthropicWebFetchTool,
    AnthropicWebSearchTool,
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    ErrorEvent,
    InputJsonDelta,
    McpToolReference,
    McpToolsetReference,
    MessageDeltaEvent,
    MessageStartEvent,
    MessageStopEvent,
    ServerToolUseBlock,
    SignatureDelta,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolDefinition,
    ToolReferenceBlock,
    ToolUseBlock,
    WebFetchToolResultBlock,
    WebSearchToolResultBlock,
    is_server_tool,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamResponse,
    ResponseFormat,
    StreamOptions,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.entrypoints.search.web_tools import (
    DEFAULT_MAX_FETCH_CHARS,
    WebToolBudget,
    WebToolConfig,
    append_web_tool_turn,
    build_builtin_chat_tools,
    execute_web_tool_calls,
    split_web_tool_calls,
)
from sglang.srt.observability.req_time_stats import monotonic_time

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

logger = logging.getLogger(__name__)

# Map OpenAI finish reasons to Anthropic stop reasons. Only the four
# values in ``AnthropicMessagesResponse.stop_reason``'s Literal are valid
# on the wire; ``content_filter`` and ``abort`` have no perfect mapping
# so they fall through to the ``end_turn`` default with a WARNING at the
# call site so operators don't lose the safety/abort signal in logs.
STOP_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
}

ERROR_TYPE_MAP = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    408: "request_timeout_error",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "overloaded_error",
    504: "api_error",
}


def _cached_prompt_tokens(usage) -> int:
    prompt_tokens_details = getattr(usage, "prompt_tokens_details", None)
    return getattr(prompt_tokens_details, "cached_tokens", 0) or 0


def _anthropic_input_tokens(usage) -> int:
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    cached = _cached_prompt_tokens(usage)
    if cached > prompt:
        # Upstream telemetry bug: cached cannot exceed the prompt it caches.
        # Clamping silently here would hide the discrepancy from billing
        # dashboards, so make it visible at WARNING level.
        logger.warning(
            "Cached tokens (%d) exceed prompt tokens (%d); clamping "
            "input_tokens to 0. This usually indicates an upstream "
            "telemetry bug.",
            cached,
            prompt,
        )
    return max(prompt - cached, 0)


def _anthropic_usage_from_openai(
    usage,
    *,
    include_input: bool,
    include_output: bool,
    force_zero_output: bool = False,
) -> AnthropicUsage:
    if usage is None:
        return AnthropicUsage(
            input_tokens=0 if include_input else None,
            output_tokens=0 if include_output else None,
        )

    usage_fields: dict[str, int] = {}
    cached_tokens = _cached_prompt_tokens(usage)
    if include_input:
        usage_fields["input_tokens"] = _anthropic_input_tokens(usage)
        if cached_tokens:
            usage_fields["cache_read_input_tokens"] = cached_tokens
    if include_output:
        usage_fields["output_tokens"] = (
            0 if force_zero_output else (getattr(usage, "completion_tokens", 0) or 0)
        )
    return AnthropicUsage(**usage_fields)


def _extract_system_text(
    content: Union[str, list[AnthropicContentBlock]],
) -> Optional[str]:
    """Flatten a system message's content to a trimmed string, or ``None``."""
    if isinstance(content, str):
        return content.strip() or None
    texts = []
    for block in content:
        if isinstance(block, BaseModel) and getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
        elif isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text", "")
        else:
            continue
        text = (text or "").strip()
        if text:
            texts.append(text)
    return "\n".join(texts) if texts else None


def _block_types(request: AnthropicMessagesRequest) -> set[str]:
    """The block types of the request's system and messages, tool result contents
    included."""
    types = set()
    for content in [request.system, *(message.content for message in request.messages)]:
        for block in content if isinstance(content, list) else []:
            types.add(block.type)
            if block.type == "tool_result" and isinstance(block.content, list):
                types.update(item.type for item in block.content)
    return types


def _without_cleared_messages(
    request: AnthropicMessagesRequest,
) -> AnthropicMessagesRequest:
    """`request` without the turn-scoped system messages (`clear_at:
    "next_user_message"`) that a later user message has cleared."""
    last_user = max(
        (
            index
            for index, message in enumerate(request.messages)
            if message.role == "user"
        ),
        default=-1,
    )
    rendered = []
    for index, message in enumerate(request.messages):
        if message.clear_at is not None and message.role != "system":
            raise ValueError(
                f"messages.{index}.clear_at: clear_at is only permitted on role "
                "'system' messages"
            )
        if message.clear_at == "next_user_message":
            _check_turn_scoped(index=index, messages=request.messages)
            if index < last_user:
                continue
        rendered.append(message)
    return request.model_copy(update={"messages": rendered})


def _check_turn_scoped(index: int, messages: list[AnthropicMessage]) -> None:
    scope = "a turn-scoped system message (clear_at: 'next_user_message')"
    message = messages[index]
    if message.output_config is not None:
        raise ValueError(f"messages.{index}: output_config is not permitted on {scope}")
    for position, block in enumerate(
        message.content if isinstance(message.content, list) else []
    ):
        if block.type != "text":
            raise ValueError(f"messages.{index}: {scope} supports text blocks only")
        if block.cache_control is not None:
            raise ValueError(
                f"messages.{index}.content.{position}: cache_control is not "
                f"permitted on {scope}"
            )
    # Consecutive system messages are placed as one group.
    before = next(
        (m.role for m in reversed(messages[:index]) if m.role != "system"), None
    )
    after = next((m.role for m in messages[index + 1 :] if m.role != "system"), None)
    if before != "user" or after == "user":
        raise ValueError(
            f"messages.{index}: {scope} must follow a user message and either end "
            "messages or precede an assistant message"
        )


def _declare_inline_tools(
    request: AnthropicMessagesRequest,
) -> AnthropicMessagesRequest:
    """`request` with each custom tool a `tool_addition` block defines by value
    declared in `tools` as deferred, and the block naming it by reference. A
    definition of a tool already offered unchanged is dropped."""
    tools = list(request.tools or [])
    declared = {tool.name: tool for tool in tools}
    offered = {tool.name for tool in tools if not tool.defer_loading}
    unresolved: dict[str, str] = {}
    messages = []
    for index, message in enumerate(request.messages):
        if isinstance(message.content, str):
            messages.append(message)
            continue
        blocks = []
        for position, block in enumerate(message.content):
            where = f"messages.{index}.content.{position}"
            for name in _referenced_tool_names(block):
                if name in declared:
                    offered.add(name)
                else:
                    unresolved.setdefault(name, where)
            if block.type == "tool_addition" and block.tool.type != "tool_reference":
                if message.role != "system":
                    raise ValueError(
                        f"{where}: tool_addition blocks can only be in system messages"
                    )
                tool = _inline_custom_tool(where=where, target=block.tool)
                # Declaring the tool makes it resolvable from the first message on.
                if tool.name in unresolved:
                    raise ValueError(
                        f"{unresolved[tool.name]}: tool reference {tool.name!r} "
                        f"precedes the tool_definition that defines it at {where}"
                    )
                earlier = declared.setdefault(tool.name, tool)
                if earlier is tool:
                    tools.append(tool)
                elif is_server_tool(earlier) or _definition(earlier) != _definition(
                    tool
                ):
                    raise ValueError(
                        f"{where}: tool_definition "
                        f"reuses the name {tool.name!r} with a different "
                        "definition; replacing a tool mid-conversation is not "
                        "supported"
                    )
                if tool.name in offered:
                    continue
                offered.add(tool.name)
                block = block.model_copy(
                    update={"tool": ToolReferenceBlock(name=tool.name)}
                )
            blocks.append(block)
        # recipe renders a system message left without blocks as an empty turn.
        if blocks or not message.content:
            messages.append(message.model_copy(update={"content": blocks}))
    return request.model_copy(update={"tools": tools, "messages": messages})


def _referenced_tool_names(block: AnthropicContentBlock) -> list[Optional[str]]:
    if block.type == "tool_addition" and block.tool.type == "tool_reference":
        return [block.tool.name or block.tool.tool_name]
    if block.type == "tool_reference":
        return [block.tool_name or block.name]
    if block.type == "tool_result" and isinstance(block.content, list):
        return [name for item in block.content for name in _referenced_tool_names(item)]
    return []


def _inline_custom_tool(
    where: str, target: Union[McpToolReference, McpToolsetReference, ToolDefinition]
) -> AnthropicCustomTool:
    if target.type != "tool_definition":
        raise ValueError(
            f"{where}: tool_addition with a {target.type} is not supported; this "
            "server runs no MCP connector"
        )
    kind = target.definition.get("type")
    if kind not in (None, "custom"):
        raise ValueError(
            f"{where}: tool_definition supports custom tools only, got a "
            f"definition of type {kind!r}"
        )
    tool = AnthropicCustomTool.model_validate(target.definition)
    if tool.defer_loading:
        raise ValueError(
            f"{where}: a tool_definition with defer_loading is not supported; "
            "declare the tool in tools and add it by reference"
        )
    return tool.model_copy(update={"defer_loading": True})


def _definition(tool: AnthropicCustomTool) -> dict[str, Any]:
    return tool.model_dump(exclude={"type", "defer_loading"})


def _text_from_search_result(item: dict[str, Any]) -> str:
    search_parts = []
    title = item.get("title")
    if title:
        search_parts.append(f"Title: {title}")

    source = item.get("source")
    if isinstance(source, dict):
        source_text = source.get("url") or source.get("text")
        if source_text:
            search_parts.append(f"Source: {source_text}")
    elif source:
        search_parts.append(f"Source: {source}")

    content = item.get("content")
    content_parts = []
    if isinstance(content, str):
        content_parts.append(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and part.get("text"):
                content_parts.append(part["text"])
    if content_parts:
        search_parts.append("Content: " + "\n".join(content_parts))

    return "\n".join(search_parts)


def _native_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [native for native in map(_native_block, blocks) if native is not None]


def _native_block(block: dict[str, Any]) -> Optional[dict[str, Any]]:
    """`block` with SGLang's accepted aliases spelled as deepseek-recipe reads them;
    None for a search result without text."""
    kind = block["type"]
    if kind == "search_result":
        # deepseek-recipe has no search result block; it reads as on the Chat path.
        text = _text_from_search_result(block)
        return {"type": "text", "text": text} if text else None
    if kind == "tool_result":
        content = block.get("content")
        fields = {
            "type": kind,
            "tool_use_id": block.get("tool_use_id") or block.get("id"),
            "content": (
                _native_blocks(content) if isinstance(content, list) else content
            ),
            "is_error": block.get("is_error"),
        }
        return {key: value for key, value in fields.items() if value is not None}
    if kind == "tool_reference":
        return {"type": kind, "tool_name": block.get("tool_name") or block.get("name")}
    if kind == "tool_addition":
        tool = block["tool"]
        name = tool.get("name") or tool.get("tool_name")
        return {"type": kind, "tool": {"type": "tool_reference", "name": name}}
    return block


def _native_message(message: AnthropicMessage) -> dict[str, Any]:
    data = message.model_dump(exclude_none=True)
    if isinstance(data["content"], list):
        data["content"] = _native_blocks(data["content"])
    return data


def _wrap_sse_event(data: str, event_type: str) -> str:
    """Format an Anthropic SSE event with event type and data lines."""
    return f"event: {event_type}\ndata: {data}\n\n"


def _scrub_error_message(message: str, status_code: int) -> str:
    """Return a safe outward-facing error message.

    5xx is always generic — never echo upstream ``str(e)`` payloads, which
    may contain stack frames, file paths, or PII. 4xx keeps the original
    message (truncated and with obvious traceback lines stripped) so
    callers see the real validation failure.
    """
    if status_code >= 500:
        return "Internal server error"
    if not message:
        return "Request failed"
    safe_lines = [
        ln
        for ln in message.splitlines()
        if not ln.startswith("Traceback") and 'File "/' not in ln
    ]
    cleaned = "\n".join(safe_lines).strip()
    if len(cleaned) > 500:
        cleaned = cleaned[:500] + "…"
    return cleaned or "Request failed"


class AnthropicServing:
    """Handler for Anthropic Messages API requests.

    Acts as a translation layer between Anthropic's Messages API and SGLang's
    OpenAI-compatible chat completion infrastructure.
    """

    def __init__(self, openai_serving_chat: OpenAIServingChat):
        self.openai_serving_chat = openai_serving_chat
        self._merge_inline_system = not openai_serving_chat.supports_inline_system

    def _extract_web_tool_config(
        self, anthropic_request: AnthropicMessagesRequest
    ) -> WebToolConfig | None:
        if not anthropic_request.tools:
            return None
        if self.openai_serving_chat.web_search_backend is None:
            return None

        enable_search = False
        enable_fetch = False
        explicit_fetch = False
        search_allowed: list[str] = []
        search_blocked: list[str] = []
        fetch_allowed: list[str] = []
        fetch_blocked: list[str] = []
        location: dict[str, Any] | None = None
        max_search_uses: int | None = None
        max_fetch_uses: int | None = None
        max_fetch_chars = DEFAULT_MAX_FETCH_CHARS
        existing_names: set[str] = set()

        def _extend_unique(target: list[str], values: list[str] | None) -> None:
            for d in values or []:
                if d not in target:
                    target.append(d)

        for tool in anthropic_request.tools:
            if isinstance(tool, AnthropicWebSearchTool):
                enable_search = True
                enable_fetch = True
                _extend_unique(search_allowed, tool.allowed_domains)
                _extend_unique(search_blocked, tool.blocked_domains)
                if tool.user_location is not None and location is None:
                    location = tool.user_location
                if tool.max_uses is not None:
                    max_search_uses = (
                        tool.max_uses
                        if max_search_uses is None
                        else min(max_search_uses, tool.max_uses)
                    )
            elif isinstance(tool, AnthropicWebFetchTool):
                enable_fetch = True
                explicit_fetch = True
                _extend_unique(fetch_allowed, tool.allowed_domains)
                _extend_unique(fetch_blocked, tool.blocked_domains)
                if tool.max_uses is not None:
                    max_fetch_uses = (
                        tool.max_uses
                        if max_fetch_uses is None
                        else min(max_fetch_uses, tool.max_uses)
                    )
                if tool.max_content_tokens is not None and tool.max_content_tokens > 0:
                    max_fetch_chars = min(max_fetch_chars, tool.max_content_tokens * 4)
            elif not is_server_tool(tool):
                existing_names.add(tool.name)

        if not (enable_search or enable_fetch):
            return None
        err = self.openai_serving_chat._validate_native_web_search(
            endpoint="web_search"
        )
        if err is not None:
            raise ValueError(err)

        # If web_fetch was enabled implicitly via web_search, inherit search's
        # domain policy; when declared explicitly, keep its policy independent.
        effective_fetch_allowed = fetch_allowed if explicit_fetch else search_allowed
        effective_fetch_blocked = fetch_blocked if explicit_fetch else search_blocked

        search_name, fetch_name = WebToolConfig.pick_non_colliding_names(existing_names)
        return WebToolConfig(
            enable_search=enable_search,
            enable_fetch=enable_fetch,
            search_tool_name=search_name,
            fetch_tool_name=fetch_name,
            search_allowed_domains=search_allowed or None,
            search_blocked_domains=search_blocked or None,
            fetch_allowed_domains=effective_fetch_allowed or None,
            fetch_blocked_domains=effective_fetch_blocked or None,
            location=location,
            max_search_uses=max_search_uses,
            max_fetch_uses=max_fetch_uses,
            max_fetch_chars=max_fetch_chars,
        )

    @staticmethod
    def _anthropic_web_result_block(ex):
        if ex.kind == "search":
            if ex.error:
                return WebSearchToolResultBlock(
                    tool_use_id=ex.call_id,
                    content={
                        "type": "web_search_tool_result_error",
                        "error_code": ex.error_code or "unavailable",
                    },
                )
            items = [
                {
                    "type": "web_search_result",
                    "url": r.get("url") or "",
                    "title": r.get("title") or "",
                    "page_age": r.get("published_at"),
                    "snippet": r.get("snippet") or (r.get("highlights") or [""])[0],
                }
                for r in ex.results
            ]
            return WebSearchToolResultBlock(tool_use_id=ex.call_id, content=items)

        if ex.error:
            return WebFetchToolResultBlock(
                tool_use_id=ex.call_id,
                content={
                    "type": "web_fetch_tool_result_error",
                    "error_code": ex.error_code or "url_not_accessible",
                },
            )
        page = ex.results[0] if ex.results else {}
        return WebFetchToolResultBlock(
            tool_use_id=ex.call_id,
            content={
                "type": "web_fetch_result",
                "url": page.get("final_url") or page.get("url") or ex.url or "",
                "content": {
                    "type": "document",
                    "title": page.get("title") or "",
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": page.get("text") or ex.formatted_output,
                    },
                },
            },
        )

    async def handle_messages(
        self,
        request: AnthropicMessagesRequest,
        raw_request: Request,
    ) -> Union[JSONResponse, StreamingResponse]:
        """Main entry point for /v1/messages endpoint."""
        try:
            web_tool_config = self._extract_web_tool_config(request)
            chat_request = self._convert_to_chat_completion_request(
                request, web_tool_config=web_tool_config
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Error converting Anthropic request: %s", e)
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )

        if web_tool_config is not None:
            if request.stream:
                return await self._handle_streaming_with_web_search(
                    chat_request, request, raw_request, web_tool_config=web_tool_config
                )
            return await self._handle_non_streaming_with_web_search(
                chat_request, request, raw_request, web_tool_config=web_tool_config
            )

        if request.stream:
            return await self._handle_streaming(chat_request, request, raw_request)
        else:
            return await self._handle_non_streaming(chat_request, request, raw_request)

    def _convert_to_chat_completion_request(
        self,
        anthropic_request: AnthropicMessagesRequest,
        *,
        web_tool_config=None,
    ) -> ChatCompletionRequest:
        """Convert an Anthropic Messages request to an OpenAI ChatCompletion request."""
        anthropic_request = _declare_inline_tools(
            _without_cleared_messages(anthropic_request)
        )
        block_types = _block_types(anthropic_request)
        if "tool_removal" in block_types:
            raise ValueError(
                "tool_removal blocks are not supported; a tool cannot be withdrawn "
                "mid-conversation"
            )
        native = self.openai_serving_chat.native_tool_loading and (
            bool(block_types & {"tool_reference", "tool_addition"})
            or any(
                not is_server_tool(tool) and tool.defer_loading
                for tool in anthropic_request.tools or []
            )
        )
        if not native and "tool_addition" in block_types:
            raise ValueError("tool_addition blocks are not supported by this model")
        openai_messages = []

        def _convert_anthropic_image_source_to_openai_part(
            source: Any,
        ) -> Optional[dict]:
            # Source may arrive as a Pydantic model (typed ImageBlock.source)
            # or as a raw dict when parsed from a nested tool_result payload.
            if isinstance(source, BaseModel):
                source = source.model_dump(exclude_none=True)
            if not isinstance(source, dict):
                return None

            source_type = source.get("type")
            if source_type == "base64":
                media_type = source.get("media_type", "image/png")
                data = source.get("data", "")
                if not data:
                    return None
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{data}",
                    },
                }

            url = source.get("url")
            if url:
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": url,
                    },
                }

            return None

        def _convert_tool_result_content(
            content: Any,
        ) -> tuple[list[Union[str, list[dict]]], str]:
            if isinstance(content, list):
                tool_content_parts = []
                tool_text_parts = []

                for raw_item in content:
                    # Items may be typed Pydantic blocks (after request
                    # validation) or raw dicts (from legacy callers). Coerce
                    # to dict so the existing key-based logic still works.
                    if isinstance(raw_item, BaseModel):
                        item = raw_item.model_dump(exclude_none=True)
                    elif isinstance(raw_item, dict):
                        item = raw_item
                    else:
                        continue

                    item_type = item.get("type")
                    if item_type == "text":
                        text = item.get("text", "")
                        if text:
                            tool_text_parts.append(text)
                            tool_content_parts.append({"type": "text", "text": text})
                    elif item_type == "image":
                        image_part = _convert_anthropic_image_source_to_openai_part(
                            item.get("source")
                        )
                        if image_part is not None:
                            tool_content_parts.append(image_part)
                    elif item_type == "tool_reference":
                        # Anthropic uses `tool_name`; the SGLang chat template
                        # matches on `name`. Translate at the boundary.
                        ref_name = item.get("tool_name") or item.get("name")
                        if ref_name:
                            tool_content_parts.append(
                                {"type": "tool_reference", "name": ref_name}
                            )
                    elif item_type == "search_result":
                        search_text = _text_from_search_result(item)
                        if search_text:
                            tool_text_parts.append(search_text)
                            tool_content_parts.append(
                                {"type": "text", "text": search_text}
                            )

                tool_text = "\n".join(tool_text_parts)
                # GLM templates expand references only at the start of a tool
                # message, so isolate reference runs without changing part order.
                tool_content_groups: list[list[dict]] = []
                for part in tool_content_parts:
                    is_reference = part["type"] == "tool_reference"
                    if (
                        not tool_content_groups
                        or (tool_content_groups[-1][0]["type"] == "tool_reference")
                        != is_reference
                    ):
                        tool_content_groups.append([])
                    tool_content_groups[-1].append(part)

                tool_contents: list[Union[str, list[dict]]] = []
                for group in tool_content_groups:
                    if len(group) == 1 and group[0]["type"] == "text":
                        tool_contents.append(group[0]["text"])
                    else:
                        tool_contents.append(group)
                return tool_contents or [""], tool_text

            tool_text = str(content) if content else ""
            return [tool_text], tool_text

        def _convert_assistant_thinking_blocks(
            blocks: list[AnthropicContentBlock],
        ) -> tuple[Optional[str], Optional[str]]:
            """Reconstruct prior-turn thinking as ``(reasoning_content, text)``.

            At most one is set: encoders that frame the reasoning channel take
            it as ``reasoning_content``, everything else gets it re-wrapped and
            spliced into content.

            ``redacted_thinking`` carries encrypted bytes that no local
            parser can interpret, so we raise rather than silently drop it.
            On non-reasoning models (no detector configured) the rewrap is
            best-effort: we log a warning and drop the thinking text so a
            history echo doesn't 400 the whole request — the prior thinking
            is opaque context the model didn't need anyway.
            """
            if any(block.type == "redacted_thinking" for block in blocks):
                raise ValueError("Anthropic redacted_thinking history is not supported")

            thinking_parts = [
                block.thinking
                for block in blocks
                if block.type == "thinking" and block.thinking
            ]
            if not thinking_parts:
                return None, None

            reasoning_text = "\n".join(thinking_parts)
            if self.openai_serving_chat.supports_native_reasoning_history():
                return reasoning_text, None

            try:
                return None, self.openai_serving_chat.wrap_reasoning_history(
                    reasoning_text
                )
            except ValueError as e:
                logger.warning(
                    "Dropping prior-turn thinking history (%d blocks): %s",
                    len(thinking_parts),
                    e,
                )
                return None, None

        system_parts: list[str] = []
        if anthropic_request.system:
            if isinstance(anthropic_request.system, str):
                if anthropic_request.system.strip():
                    system_parts.append(anthropic_request.system)
            else:
                for block in anthropic_request.system:
                    if block.type == "text" and block.text:
                        system_parts.append(block.text)

        # sgl-router's /v1/messages (protocol/anthropic/request.rs) places
        # inline system text the same way; keep the two in step.
        leading_system = 0
        if self._merge_inline_system:
            for msg in anthropic_request.messages:
                if msg.role != "system":
                    break
                leading_system += 1
                text = _extract_system_text(msg.content)
                if text:
                    system_parts.append(text)

        if system_parts:
            openai_messages.append(
                {"role": "system", "content": "\n".join(system_parts)}
            )

        def _emit_user_message(parts: list[dict]) -> None:
            """Append accumulated parts as a user message, then clear them.

            Used to flush content collected BEFORE a tool_result so the
            wire order stays user(pre) → tool → user(post). Without this
            flush, text/image parts that appeared before a tool_result
            block would be moved AFTER the tool message at end of loop.
            """
            if not parts:
                return
            if len(parts) == 1 and parts[0]["type"] == "text":
                openai_messages.append({"role": "user", "content": parts[0]["text"]})
            else:
                openai_messages.append({"role": "user", "content": list(parts)})
            parts.clear()

        def _attach_inline_system(text: Optional[str]) -> None:
            if not text:
                return
            note = f"<system>{text}</system>"
            prev = openai_messages[-1] if openai_messages else None
            if prev is not None and prev.get("role") in ("user", "tool"):
                content = prev.get("content")
                if isinstance(content, str):
                    prev["content"] = f"{content}\n\n{note}" if content else note
                    return
                if isinstance(content, list):
                    content.append({"type": "text", "text": note})
                    return
            openai_messages.append({"role": "user", "content": note})

        adapter = getattr(self.openai_serving_chat, "encoding_adapter", None)
        joined_fn = getattr(adapter, "joined_assistant_indices", None)
        # Convert messages
        for index, msg in enumerate(anthropic_request.messages):
            if msg.role == "system" and self._merge_inline_system:
                if index >= leading_system:
                    _attach_inline_system(_extract_system_text(msg.content))
                continue
            if isinstance(msg.content, str):
                openai_messages.append({"role": msg.role, "content": msg.content})
                continue

            # Complex content with blocks
            openai_msg = {"role": msg.role}
            content_parts: list[dict] = []
            tool_calls: list[dict] = []
            use_join = msg.role == "assistant" and joined_fn is not None
            if use_join:

                def _flush_asst() -> None:
                    nonlocal openai_msg, content_parts, tool_calls
                    if content_parts:
                        c0 = content_parts[0]
                        t1 = len(content_parts) == 1 and c0["type"] == "text"
                        openai_msg["content"] = c0["text"] if t1 else content_parts
                    if tool_calls:
                        openai_msg["tool_calls"] = tool_calls
                    openai_messages.append(openai_msg)
                    openai_msg, content_parts, tool_calls = (
                        {"role": "assistant"},
                        [],
                        [],
                    )

            if msg.role == "assistant" and not use_join:
                reasoning_content, reasoning_history = (
                    _convert_assistant_thinking_blocks(msg.content)
                )
                if reasoning_content is not None:
                    openai_msg["reasoning_content"] = reasoning_content
                if reasoning_history is not None:
                    content_parts.append({"type": "text", "text": reasoning_history})

            for block in msg.content:
                # ``thinking``/``redacted_thinking`` blocks are surfaced via
                # the reasoning-history reconstruction above; skip them here
                # to avoid double-injecting their text into the prompt.
                if block.type in ("thinking", "redacted_thinking"):
                    if use_join:
                        rc, rh = _convert_assistant_thinking_blocks([block])
                        if rc is not None:
                            if content_parts or tool_calls:
                                _flush_asst()
                            prev = openai_msg.get("reasoning_content")
                            val = f"{prev}\n{rc}" if prev else rc
                            openai_msg["reasoning_content"] = val
                        if rh is not None:
                            if tool_calls:
                                _flush_asst()
                            content_parts.append({"type": "text", "text": rh})
                    continue

                if block.type in (
                    "server_tool_use",
                    "web_search_tool_result",
                    "web_fetch_tool_result",
                ):
                    continue

                # ``is not None`` (not truthy) so an empty-string text block
                # still produces a placeholder text part — without it, an
                # assistant turn whose only content is "" vanishes and
                # subsequent user→user pairs trip strict chat templates.
                if block.type == "text" and block.text is not None:
                    if use_join and tool_calls:
                        _flush_asst()
                    content_parts.append({"type": "text", "text": block.text})

                elif block.type == "image" and block.source:
                    image_part = _convert_anthropic_image_source_to_openai_part(
                        block.source
                    )
                    if image_part is not None:
                        content_parts.append(image_part)

                elif block.type == "search_result":
                    search_text = _text_from_search_result(block.model_dump())
                    if search_text:
                        content_parts.append({"type": "text", "text": search_text})

                elif block.type == "tool_use":
                    tool_call = {
                        "id": block.id or f"call_{uuid.uuid4().hex}",
                        "type": "function",
                        "function": {
                            "name": block.name or "",
                            "arguments": json.dumps(block.input or {}),
                        },
                    }
                    tool_calls.append(tool_call)

                elif block.type == "tool_result":
                    tool_contents, tool_text = _convert_tool_result_content(
                        block.content
                    )

                    # Use tool_use_id (per spec) with fallback to id
                    tool_call_id = block.tool_use_id or block.id or ""

                    # Tool results from user become separate tool messages.
                    # Flush any pending text/image first so the wire order
                    # is preserved (a tool_result that arrived AFTER a text
                    # block must come AFTER that text in OpenAI form too).
                    if msg.role == "user":
                        _emit_user_message(content_parts)
                        for tool_content in tool_contents:
                            openai_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": tool_content,
                                }
                            )
                    else:
                        content_parts.append(
                            {
                                "type": "text",
                                "text": f"Tool result: {tool_text}",
                            }
                        )

            # Attach tool calls to assistant messages
            if tool_calls:
                openai_msg["tool_calls"] = tool_calls

            # Attach content
            if content_parts:
                if len(content_parts) == 1 and content_parts[0]["type"] == "text":
                    openai_msg["content"] = content_parts[0]["text"]
                else:
                    openai_msg["content"] = content_parts
                openai_messages.append(openai_msg)
            elif tool_calls:
                openai_messages.append(openai_msg)
            elif msg.role == "user":
                # User turn that was entirely tool_results — the tool
                # messages were already emitted above, nothing left.
                continue
            else:
                # Assistant turn with no content and no tool_calls: emit
                # an empty-string placeholder so strict templates still
                # see a valid role-alternation sequence.
                openai_msg["content"] = ""
                openai_messages.append(openai_msg)

        # Build ChatCompletionRequest
        request_data = {
            "messages": openai_messages,
            "model": anthropic_request.model,
            "max_tokens": anthropic_request.max_tokens,
            "stream": anthropic_request.stream or False,
            "cache_salt": anthropic_request.cache_salt,
            **anthropic_request.pd_routing_kwargs(),
        }

        if anthropic_request.temperature is not None:
            request_data["temperature"] = anthropic_request.temperature
        if anthropic_request.top_p is not None:
            request_data["top_p"] = anthropic_request.top_p
        if anthropic_request.top_k is not None:
            request_data["top_k"] = anthropic_request.top_k
        if anthropic_request.stop_sequences is not None:
            request_data["stop"] = anthropic_request.stop_sequences

        # Enable usage in stream so we can report it
        if anthropic_request.stream:
            request_data["stream_options"] = StreamOptions(
                include_usage=True,
                continuous_usage_stats=True,
            )

        chat_request = ChatCompletionRequest(**request_data)
        chat_request._is_anthropic_messages = True
        if joined_fn is not None:
            chat_request._joined_assistant_indices = joined_fn(openai_messages)

        if anthropic_request.thinking is not None:
            if anthropic_request.thinking.budget_tokens is not None:
                logger.warning(
                    "Anthropic thinking.budget_tokens=%d is accepted for "
                    "SDK compatibility but the local backend has no "
                    "equivalent hard-cap knob — the budget is not enforced",
                    anthropic_request.thinking.budget_tokens,
                )
            # The backend has no adaptive throttle, so ``adaptive`` runs as ``enabled``.
            enabled = anthropic_request.thinking.type != "disabled"
            display = anthropic_request.thinking.display
            if display in ("omitted", "updates"):
                logger.warning(
                    "Anthropic thinking.display=%r is accepted for "
                    "SDK compatibility but reasoning text will still be "
                    "emitted to the client",
                    display,
                )
            self.openai_serving_chat.apply_reasoning_enabled(chat_request, enabled)

        # Claude 4.7 ``output_config``: map ``effort`` onto the OpenAI
        # ``reasoning_effort`` knob. ``xhigh`` collapses to ``max`` because
        # the OpenAI Literal does not include the Anthropic-only ``xhigh``.
        # ``task_budget`` is a soft hint forwarded as a custom param so the
        # model can see it without it becoming a hard cap (``max_tokens``
        # is still the hard cap).
        if anthropic_request.output_config is not None:
            oc = anthropic_request.output_config
            if oc.format is not None:
                chat_request.response_format = ResponseFormat(
                    type="json_schema",
                    json_schema={
                        "name": "response",
                        "schema": oc.format.schema_,
                        "strict": True,
                    },
                )
            if oc.effort is not None:
                chat_request.reasoning_effort = (
                    "max" if oc.effort == "xhigh" else oc.effort
                )
            if oc.task_budget is not None:
                # Custom params are silently ignored by backends that
                # don't recognise them; logging it makes the propagation
                # visible.
                logger.info(
                    "Anthropic output_config.task_budget hint: %d %s",
                    oc.task_budget.total,
                    oc.task_budget.type,
                )

        # ``betas`` is the Anthropic SDK's opt-in feature list (e.g.
        # ``["thinking-2025-08-04"]``). The local backend has no
        # equivalent beta system; accept-and-log so requests don't 400.
        if anthropic_request.betas:
            logger.info(
                "Anthropic request opted into betas %s — no-op locally",
                anthropic_request.betas,
            )

        # Convert tools. Deferred tools stay in the list with defer_loading=True;
        # the chat template hides them from the initial <tools> block and renders
        # them on demand when a tool_reference block names them.
        if anthropic_request.tools:
            converted_tools = []
            for tool in anthropic_request.tools:
                if is_server_tool(tool):
                    if web_tool_config is not None and isinstance(
                        tool, (AnthropicWebSearchTool, AnthropicWebFetchTool)
                    ):
                        continue
                    # Anthropic server-side tools (web_search_*, computer_*,
                    # bash_*, text_editor_*) have no client-side input_schema
                    # because Anthropic provides the implementation. We can't
                    # forward them to the OpenAI tools array (which requires a
                    # schema), so skip with a visible log.
                    logger.info(
                        "Skipping built-in Anthropic server tool %r (type=%r): "
                        "no native support in the OpenAI-compatible backend",
                        tool.name,
                        tool.type,
                    )
                    continue

                # Custom tools always have a validated input_schema
                # (enforced at Pydantic parse time). Pass no description when the
                # client sent none, as the OpenAI path does.
                function = {"name": tool.name}
                if tool.description is not None:
                    function["description"] = tool.description
                function["parameters"] = tool.input_schema
                function["strict"] = tool.strict
                converted_tools.append(
                    Tool(
                        type="function",
                        defer_loading=tool.defer_loading,
                        function=function,
                    )
                )

            if web_tool_config is not None:
                converted_tools.extend(build_builtin_chat_tools(web_tool_config))

            if converted_tools:
                chat_request.tools = converted_tools

        # Convert tool choice. ``any``/``tool`` express a hard requirement
        # ("the model MUST call a tool"); if every requested tool was a
        # server-side Anthropic built-in that we just skipped, there is
        # no tool the model could call. Silently downgrading to "no tool"
        # would deceive the caller, so raise an explicit 400.
        if anthropic_request.tool_choice is not None:
            chat_request.parallel_tool_calls = (
                not anthropic_request.tool_choice.disable_parallel_tool_use
            )
            tc_type = anthropic_request.tool_choice.type
            if tc_type == "none":
                chat_request.tool_choice = "none"
            elif chat_request.tools:
                if tc_type == "auto":
                    chat_request.tool_choice = "auto"
                elif tc_type == "any":
                    chat_request.tool_choice = "required"
                elif tc_type == "tool":
                    tool_name = anthropic_request.tool_choice.name
                    # ``Tool.function`` is a ``Function`` Pydantic model, not
                    # a dict — access by attribute. A dict ``.get`` would
                    # AttributeError and surface as a 500 instead of the
                    # intended 400 / happy path.
                    if not any(
                        t.function.name == tool_name for t in chat_request.tools
                    ):
                        raise ValueError(
                            f"tool_choice references tool {tool_name!r} but it "
                            f"is not in the forwarded tools list "
                            f"(server-side Anthropic tools cannot be selected)"
                        )
                    chat_request.tool_choice = ToolChoice(
                        type="function",
                        function=ToolChoiceFuncName(name=tool_name),
                    )
            elif tc_type in ("any", "tool"):
                raise ValueError(
                    f"tool_choice={tc_type!r} requires at least one custom "
                    f"tool; all supplied tools were server-side Anthropic "
                    f"built-ins which the OpenAI-compatible backend cannot "
                    f"invoke"
                )
        elif chat_request.tools:
            chat_request.tool_choice = "auto"

        if native:
            self._prepare_native_prompt(anthropic_request, chat_request)
        return chat_request

    def _prepare_native_prompt(
        self,
        anthropic_request: AnthropicMessagesRequest,
        chat_request: ChatCompletionRequest,
    ) -> None:
        """Render the request's own wire form into `chat_request`, whose tools
        become the ones the history has loaded."""
        body = {
            "messages": [
                _native_message(message) for message in anthropic_request.messages
            ],
            # recipe reads a tool with a `type` as a server tool.
            "tools": [
                tool.model_dump(exclude_none=True, exclude={"type"})
                for tool in anthropic_request.tools or []
                if not is_server_tool(tool)
            ],
        }
        system = anthropic_request.system
        if system:
            body["system"] = (
                system
                if isinstance(system, str)
                else [block.model_dump(exclude_none=True) for block in system]
            )
        if anthropic_request.output_config is not None:
            body["output_config"] = anthropic_request.output_config.model_dump(
                exclude_none=True, by_alias=True
            )
        choice = anthropic_request.tool_choice
        if choice is not None and choice.type == "none":
            body["tool_choice"] = {"type": "none"}
        tools = self.openai_serving_chat.prepare_native_prompt(
            chat_request, protocol="messages", body=body
        ).tools
        if (
            choice is not None
            and choice.type == "tool"
            and not any(tool.function.name == choice.name for tool in tools)
        ):
            raise ValueError(
                f"tool_choice names {choice.name!r}, a deferred tool no "
                "tool_reference or tool_addition block has loaded"
            )

    async def _handle_non_streaming(
        self,
        chat_request: ChatCompletionRequest,
        anthropic_request: AnthropicMessagesRequest,
        raw_request: Request,
    ) -> JSONResponse:
        """Handle non-streaming Anthropic request by delegating to OpenAI handler."""
        # ``monotonic_time`` is ``time.perf_counter`` under the hood; the
        # downstream stats layer subtracts other ``perf_counter`` samples
        # from this, so they must come from the same clock.
        received_time = monotonic_time()

        # Validate
        error_msg = self.openai_serving_chat._validate_request(chat_request)
        if error_msg:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=error_msg,
            )

        try:
            # Convert to internal request
            adapted_request, processed_request = (
                self.openai_serving_chat._convert_to_internal_request(
                    chat_request, raw_request
                )
            )
            adapted_request.received_time = received_time

            # Get response from OpenAI handler
            response = await self.openai_serving_chat._chat_completion_response(
                adapted_request, processed_request, raw_request
            )
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )
        except HTTPException as e:
            logger.warning(
                "Non-streaming request rejected: %s %s", e.status_code, e.detail
            )
            return self._error_response(
                status_code=e.status_code,
                error_type=ERROR_TYPE_MAP.get(e.status_code, "api_error"),
                message=_scrub_error_message(str(e.detail), e.status_code),
            )
        except Exception as e:
            logger.exception("Error processing Anthropic request: %s", e)
            return self._error_response(
                status_code=500,
                error_type="api_error",
                message="Internal server error",
                exception_name=type(e).__name__,
            )

        # Check for error responses from OpenAI handler
        if not isinstance(response, ChatCompletionResponse):
            # It's an error response (ORJSONResponse)
            return self._convert_openai_error_response(response)

        # Convert to Anthropic response
        anthropic_response = self._convert_response(response)
        return JSONResponse(content=anthropic_response.model_dump(exclude_none=True))

    async def _iter_web_search_turns(
        self,
        chat_request: ChatCompletionRequest,
        raw_request: Request,
        *,
        web_tool_config: WebToolConfig,
        received_time: float,
    ) -> AsyncGenerator[tuple[Any, list, list, bool], None]:
        """Yield ``(response_or_err, executions, client_calls, is_final)`` per turn."""
        backend = self.openai_serving_chat.web_search_backend
        user_tools = [
            t
            for t in (chat_request.tools or [])
            if not web_tool_config.kind_for_name(t.function.name)
        ]
        builtin_tools = build_builtin_chat_tools(web_tool_config)
        working_messages = list(chat_request.messages)
        budget = WebToolBudget()
        remaining_tokens = chat_request.max_completion_tokens

        for turn in range(web_tool_config.max_turns + 1):
            allow_builtins = turn < web_tool_config.max_turns and not budget.exhausted(
                web_tool_config
            )
            turn_tools = user_tools + (builtin_tools if allow_builtins else [])
            turn_tool_choice = (
                chat_request.tool_choice
                if turn == 0 and allow_builtins
                else ("auto" if turn_tools else "none")
            )
            turn_updates: dict[str, Any] = {
                "messages": working_messages,
                "tools": turn_tools or None,
                "tool_choice": turn_tool_choice,
                "stream": False,
            }
            if remaining_tokens is not None:
                turn_updates["max_completion_tokens"] = remaining_tokens
                turn_updates["max_tokens"] = None
            turn_req = chat_request.model_copy(update=turn_updates)
            adapted_request, processed_request = (
                self.openai_serving_chat._convert_to_internal_request(
                    turn_req, raw_request
                )
            )
            adapted_request.received_time = received_time
            response = await self.openai_serving_chat._chat_completion_response(
                adapted_request, processed_request, raw_request
            )
            if not isinstance(response, ChatCompletionResponse):
                yield response, [], [], True
                return

            if remaining_tokens is not None and response.usage is not None:
                remaining_tokens -= response.usage.completion_tokens or 0

            if not response.choices:
                yield response, [], [], True
                return

            choice = response.choices[0]
            tool_calls = list(choice.message.tool_calls or [])
            builtin_calls, client_calls = split_web_tool_calls(
                web_tool_config, tool_calls
            )
            if (
                not builtin_calls
                or not allow_builtins
                or client_calls
                or (remaining_tokens is not None and remaining_tokens <= 0)
            ):
                yield response, [], client_calls, True
                return

            call_specs = [
                (tc.id, tc.function.name or "", tc.function.arguments or "{}")
                for tc in builtin_calls
            ]
            executions = await execute_web_tool_calls(
                backend, call_specs, web_tool_config, budget=budget
            )
            yield response, executions, [], False

            append_web_tool_turn(
                working_messages,
                content=choice.message.content,
                reasoning_content=choice.message.reasoning_content,
                builtin_calls=call_specs,
                executions=executions,
            )

    async def _handle_non_streaming_with_web_search(
        self,
        chat_request: ChatCompletionRequest,
        anthropic_request: AnthropicMessagesRequest,
        raw_request: Request,
        *,
        web_tool_config: WebToolConfig,
    ) -> JSONResponse:
        received_time = monotonic_time()
        error_msg = self.openai_serving_chat._validate_request(chat_request)
        if error_msg:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=error_msg,
            )

        content_blocks: list[AnthropicContentBlock] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_cache_read = 0
        stop_reason = "end_turn"
        model_name = anthropic_request.model

        try:
            async for (
                response,
                executions,
                client_calls,
                is_final,
            ) in self._iter_web_search_turns(
                chat_request,
                raw_request,
                web_tool_config=web_tool_config,
                received_time=received_time,
            ):
                if not isinstance(response, ChatCompletionResponse):
                    return self._convert_openai_error_response(response)

                model_name = response.model
                if response.usage is not None:
                    u = _anthropic_usage_from_openai(
                        response.usage, include_input=True, include_output=True
                    )
                    total_input_tokens += u.input_tokens or 0
                    total_output_tokens += u.output_tokens or 0
                    total_cache_read += u.cache_read_input_tokens or 0

                if not response.choices:
                    break
                choice = response.choices[0]
                if choice.message.reasoning_content:
                    content_blocks.append(
                        ThinkingBlock(thinking=choice.message.reasoning_content)
                    )
                if choice.message.content:
                    content_blocks.append(TextBlock(text=choice.message.content))

                for ex in executions:
                    public_name = "web_search" if ex.kind == "search" else "web_fetch"
                    content_blocks.append(
                        ServerToolUseBlock(
                            id=ex.call_id, name=public_name, input=ex.arguments
                        )
                    )
                    content_blocks.append(self._anthropic_web_result_block(ex))

                if is_final:
                    for tc in client_calls:
                        try:
                            tool_input = json.loads(tc.function.arguments)
                        except (json.JSONDecodeError, TypeError):
                            tool_input = {}
                        content_blocks.append(
                            ToolUseBlock(
                                id=tc.id, name=tc.function.name, input=tool_input
                            )
                        )
                    stop_reason = (
                        "tool_use"
                        if client_calls
                        else STOP_REASON_MAP.get(
                            choice.finish_reason or "stop", "end_turn"
                        )
                    )
                    break
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )
        except Exception as e:
            logger.exception("Error processing Anthropic web search request: %s", e)
            return self._error_response(
                status_code=500,
                error_type="api_error",
                message="Internal server error",
                exception_name=type(e).__name__,
            )

        if not content_blocks:
            content_blocks.append(TextBlock(text=""))

        usage = AnthropicUsage(
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cache_read_input_tokens=total_cache_read or None,
        )
        anthropic_response = AnthropicMessagesResponse(
            id=f"msg_{uuid.uuid4().hex}",
            content=content_blocks,
            model=model_name,
            stop_reason=stop_reason,
            usage=usage,
        )
        return JSONResponse(content=anthropic_response.model_dump(exclude_none=True))

    async def _handle_streaming_with_web_search(
        self,
        chat_request: ChatCompletionRequest,
        anthropic_request: AnthropicMessagesRequest,
        raw_request: Request,
        *,
        web_tool_config: WebToolConfig,
    ) -> Union[StreamingResponse, JSONResponse]:
        received_time = monotonic_time()
        error_msg = self.openai_serving_chat._validate_request(chat_request)
        if error_msg:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=error_msg,
            )

        async def _stream() -> AsyncGenerator[str, None]:
            def _emit(event: AnthropicStreamEvent) -> str:
                return _wrap_sse_event(
                    event.model_dump_json(exclude_none=True), event.type
                )

            msg_id = f"msg_{uuid.uuid4().hex}"
            block_index = 0
            total_input_tokens = 0
            total_output_tokens = 0
            total_cache_read = 0
            stop_reason = "end_turn"
            started = False

            try:
                async for (
                    response,
                    executions,
                    client_calls,
                    is_final,
                ) in self._iter_web_search_turns(
                    chat_request,
                    raw_request,
                    web_tool_config=web_tool_config,
                    received_time=received_time,
                ):
                    if not isinstance(response, ChatCompletionResponse):
                        err_resp = self._convert_openai_error_response(response)
                        err_msg = "Upstream generation error"
                        try:
                            err_body = json.loads(err_resp.body)
                            err_msg = (
                                err_body.get("error", {}).get("message") or err_msg
                            )
                        except Exception:
                            pass
                        if not started:
                            started = True
                            yield _emit(
                                MessageStartEvent(
                                    message=AnthropicMessagesResponse(
                                        id=msg_id,
                                        content=[],
                                        model=anthropic_request.model,
                                        usage=AnthropicUsage(
                                            input_tokens=0, output_tokens=0
                                        ),
                                    )
                                )
                            )
                        yield _emit(
                            ErrorEvent(
                                error=AnthropicError(type="api_error", message=err_msg)
                            )
                        )
                        yield _emit(MessageStopEvent())
                        return

                    if response.usage is not None:
                        u = _anthropic_usage_from_openai(
                            response.usage, include_input=True, include_output=True
                        )
                        total_input_tokens += u.input_tokens or 0
                        total_output_tokens += u.output_tokens or 0
                        total_cache_read += u.cache_read_input_tokens or 0

                    if not started:
                        started = True
                        yield _emit(
                            MessageStartEvent(
                                message=AnthropicMessagesResponse(
                                    id=msg_id,
                                    content=[],
                                    model=response.model,
                                    usage=AnthropicUsage(
                                        input_tokens=total_input_tokens,
                                        output_tokens=0,
                                        cache_read_input_tokens=total_cache_read
                                        or None,
                                    ),
                                )
                            )
                        )

                    if not response.choices:
                        break
                    choice = response.choices[0]

                    if choice.message.reasoning_content:
                        yield _emit(
                            ContentBlockStartEvent(
                                index=block_index,
                                content_block=ThinkingBlock(thinking=""),
                            )
                        )
                        yield _emit(
                            ContentBlockDeltaEvent(
                                index=block_index,
                                delta=ThinkingDelta(
                                    thinking=choice.message.reasoning_content
                                ),
                            )
                        )
                        yield _emit(ContentBlockStopEvent(index=block_index))
                        block_index += 1

                    if choice.message.content:
                        yield _emit(
                            ContentBlockStartEvent(
                                index=block_index,
                                content_block=TextBlock(text=""),
                            )
                        )
                        yield _emit(
                            ContentBlockDeltaEvent(
                                index=block_index,
                                delta=TextDelta(text=choice.message.content),
                            )
                        )
                        yield _emit(ContentBlockStopEvent(index=block_index))
                        block_index += 1

                    for ex in executions:
                        public_name = (
                            "web_search" if ex.kind == "search" else "web_fetch"
                        )
                        yield _emit(
                            ContentBlockStartEvent(
                                index=block_index,
                                content_block=ServerToolUseBlock(
                                    id=ex.call_id, name=public_name, input={}
                                ),
                            )
                        )
                        yield _emit(
                            ContentBlockDeltaEvent(
                                index=block_index,
                                delta=InputJsonDelta(
                                    partial_json=json.dumps(ex.arguments)
                                ),
                            )
                        )
                        yield _emit(ContentBlockStopEvent(index=block_index))
                        block_index += 1

                        yield _emit(
                            ContentBlockStartEvent(
                                index=block_index,
                                content_block=self._anthropic_web_result_block(ex),
                            )
                        )
                        yield _emit(ContentBlockStopEvent(index=block_index))
                        block_index += 1

                    if is_final:
                        for tc in client_calls:
                            yield _emit(
                                ContentBlockStartEvent(
                                    index=block_index,
                                    content_block=ToolUseBlock(
                                        id=tc.id, name=tc.function.name, input={}
                                    ),
                                )
                            )
                            if tc.function.arguments:
                                yield _emit(
                                    ContentBlockDeltaEvent(
                                        index=block_index,
                                        delta=InputJsonDelta(
                                            partial_json=tc.function.arguments
                                        ),
                                    )
                                )
                            yield _emit(ContentBlockStopEvent(index=block_index))
                            block_index += 1

                        stop_reason = (
                            "tool_use"
                            if client_calls
                            else STOP_REASON_MAP.get(
                                choice.finish_reason or "stop", "end_turn"
                            )
                        )
                        break

                yield _emit(
                    MessageDeltaEvent(
                        delta=AnthropicMessageEndDelta(stop_reason=stop_reason),
                        usage=AnthropicUsage(
                            input_tokens=total_input_tokens,
                            output_tokens=total_output_tokens,
                            cache_read_input_tokens=total_cache_read or None,
                        ),
                    )
                )
                yield _emit(MessageStopEvent())
            except Exception as e:
                logger.exception("Error streaming Anthropic web search request: %s", e)
                yield _emit(
                    ErrorEvent(error=AnthropicError(type="api_error", message=str(e)))
                )
                yield _emit(MessageStopEvent())

        return StreamingResponse(_stream(), media_type="text/event-stream")

    async def _handle_streaming(
        self,
        chat_request: ChatCompletionRequest,
        anthropic_request: AnthropicMessagesRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, JSONResponse]:
        """Handle streaming Anthropic request."""
        received_time = monotonic_time()

        # Validate
        error_msg = self.openai_serving_chat._validate_request(chat_request)
        if error_msg:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=error_msg,
            )

        try:
            adapted_request, processed_request = (
                self.openai_serving_chat._convert_to_internal_request(
                    chat_request, raw_request
                )
            )
            adapted_request.received_time = received_time
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )
        except Exception as e:
            logger.exception("Error converting streaming request: %s", e)
            return self._error_response(
                status_code=500,
                error_type="api_error",
                message="Internal server error",
                exception_name=type(e).__name__,
            )

        return StreamingResponse(
            self._generate_anthropic_stream(
                adapted_request,
                processed_request,
                anthropic_request,
                raw_request,
            ),
            media_type="text/event-stream",
            background=self.openai_serving_chat.tokenizer_manager.create_abort_task(
                adapted_request
            ),
        )

    async def _generate_anthropic_stream(
        self,
        adapted_request,
        processed_request: ChatCompletionRequest,
        anthropic_request: AnthropicMessagesRequest,
        raw_request: Request,
    ) -> AsyncGenerator[str, None]:
        """Convert OpenAI chat stream to Anthropic event stream."""
        openai_stream = self.openai_serving_chat._generate_chat_stream(
            adapted_request, processed_request, raw_request
        )

        content_block_index = 0
        content_block_open = False
        content_block_type: Optional[str] = None
        captured_thinking_signature: str = ""
        finish_reason: Optional[str] = None
        final_usage: Optional[AnthropicUsage] = None
        message_started = False
        had_content_delta = False
        message_id = f"msg_{uuid.uuid4().hex}"
        model = anthropic_request.model

        def _message_start_event(usage) -> MessageStartEvent:
            return MessageStartEvent(
                message=AnthropicMessagesResponse(
                    id=message_id,
                    content=[],
                    model=model,
                    usage=_anthropic_usage_from_openai(
                        usage,
                        include_input=True,
                        include_output=True,
                        force_zero_output=True,
                    ),
                ),
            )

        def _emit(event: AnthropicStreamEvent) -> str:
            return _wrap_sse_event(
                event.model_dump_json(exclude_none=True),
                event.type,
            )

        def _close_content_block_events() -> list[AnthropicStreamEvent]:
            nonlocal content_block_index, content_block_open
            nonlocal content_block_type, captured_thinking_signature

            events: list[AnthropicStreamEvent] = []
            if not content_block_open:
                return events

            # Only emit signature_delta when a real signature is available.
            # Anthropic's spec treats absence as "unsigned thinking"; an
            # empty-string signature would fail downstream verifiers.
            if content_block_type == "thinking" and captured_thinking_signature:
                events.append(
                    ContentBlockDeltaEvent(
                        index=content_block_index,
                        delta=SignatureDelta(
                            signature=captured_thinking_signature,
                        ),
                    )
                )

            events.append(ContentBlockStopEvent(index=content_block_index))
            content_block_open = False
            content_block_type = None
            content_block_index += 1
            captured_thinking_signature = ""
            return events

        def _ensure_content_block_events(
            block_type: str,
            content_block: AnthropicContentBlock,
            force_new: bool = False,
        ) -> list[AnthropicStreamEvent]:
            """Open a content_block, closing the prior one if needed.

            ``force_new=True`` closes an existing block even when its type
            matches — required when a stream emits two consecutive
            ``tool_use`` blocks: each tool needs its own
            ``content_block_start``/``stop`` pair and its own
            ``content_block_index``, otherwise the second tool's
            ``input_json_delta`` chunks would append to the first tool's
            JSON arguments and corrupt both tool calls.
            """
            nonlocal content_block_open, content_block_type

            events: list[AnthropicStreamEvent] = []
            if content_block_open and (force_new or content_block_type != block_type):
                events.extend(_close_content_block_events())
            if not content_block_open:
                events.append(
                    ContentBlockStartEvent(
                        index=content_block_index,
                        content_block=content_block,
                    )
                )
                content_block_open = True
                content_block_type = block_type
            return events

        def _ensure_message_started(usage) -> list[str]:
            """Emit message_start exactly once. Returns SSE frames to yield."""
            nonlocal message_started
            if message_started:
                return []
            message_started = True
            return [_emit(_message_start_event(usage))]

        def _build_error_event(error_type: str, message: str) -> ErrorEvent:
            return ErrorEvent(
                error=AnthropicError(type=error_type, message=message),
            )

        def _flush_on_error(error_type: str, message: str) -> list[str]:
            """Build a self-contained terminal SSE sequence on error.

            Guarantees that whatever events we emit on the failure path
            leave the wire in a valid state: message_start (if not yet
            sent), close any open content block, then ErrorEvent and
            MessageStopEvent. Strict SDK clients reject streams whose
            content_block_start has no matching content_block_stop, so
            the close step is mandatory even on the error path.
            """
            frames: list[str] = []
            frames.extend(_ensure_message_started(None))
            for event in _close_content_block_events():
                frames.append(_emit(event))
            frames.append(_emit(_build_error_event(error_type, message)))
            frames.append(_emit(MessageStopEvent()))
            return frames

        def _parse_upstream_error(data_str: str) -> Optional[tuple[str, str]]:
            """Detect an OpenAI handler streaming-error envelope.

            ``OpenAIServingChat.create_streaming_error_response`` emits
            ``data: {"error": {"object":"error","message":"...",
            "type":"BadRequestError","code":400}}``; the regular
            ChatCompletionStreamResponse validator rejects it. Pull the
            type/message out so the Anthropic client sees the real
            failure instead of a generic 'Stream processing error'.
            """
            try:
                payload = json.loads(data_str)
            except (json.JSONDecodeError, ValueError):
                return None
            if not isinstance(payload, dict):
                return None
            err = payload.get("error")
            if not isinstance(err, dict):
                return None
            upstream_message = err.get("message") or "Upstream error"
            code = err.get("code")
            error_type = (
                ERROR_TYPE_MAP.get(code, "api_error")
                if isinstance(code, int)
                else "api_error"
            )
            return error_type, str(upstream_message)

        # Pre-first-chunk errors from the OpenAI generator (e.g. tokenization
        # failure that raises ValueError before any chunk is yielded) would
        # otherwise abort the StreamingResponse with no envelope at all and
        # the client would see a half-open SSE / TCP close. Catch them here
        # and emit a clean Anthropic error sequence instead.
        try:
            stream_iter = openai_stream.__aiter__()
        except Exception as e:
            logger.exception("Failed to open OpenAI stream: %s", e)
            for frame in _flush_on_error("api_error", "Internal server error"):
                yield frame
            return

        while True:
            try:
                sse_line = await stream_iter.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.CancelledError:
                raise
            except ValueError as e:
                # _generate_chat_stream re-raises ValueError when its own
                # ``stream_started`` flag is still False — surface as a
                # proper Anthropic error event rather than aborting the
                # StreamingResponse generator.
                logger.warning("OpenAI stream raised before first chunk: %s", e)
                for frame in _flush_on_error(
                    "invalid_request_error", str(e) or "Request failed"
                ):
                    yield frame
                return
            except Exception as e:
                logger.exception("OpenAI stream raised mid-flight: %s", e)
                for frame in _flush_on_error("api_error", "Internal server error"):
                    yield frame
                return

            if not sse_line.startswith("data: "):
                continue

            data_str = sse_line[6:].strip()

            if data_str == "[DONE]":
                for frame in _ensure_message_started(None):
                    yield frame

                # No content AND no finish_reason: the backend dropped the
                # stream silently. Surface as api_error so clients see the
                # failure instead of a fake empty success. If finish_reason
                # IS set we trust the backend's signal — a legitimate empty
                # completion (max_tokens=1 stop, content filter, etc.)
                # deserves a normal message_delta/message_stop pair, not
                # an error that triggers SDK retry loops.
                if not had_content_delta and finish_reason is None:
                    logger.warning(
                        "Stream produced no content and no finish_reason "
                        "before [DONE]; emitting api_error event"
                    )
                    yield _emit(
                        _build_error_event("api_error", "Backend produced no content")
                    )
                    yield _emit(MessageStopEvent())
                    continue

                # Close any open content block
                for event in _close_content_block_events():
                    yield _emit(event)

                # Emit message_delta with stop_reason and usage
                effective_finish = finish_reason or "stop"
                if effective_finish not in STOP_REASON_MAP:
                    logger.warning(
                        "Unmapped streaming finish_reason %r; defaulting to end_turn",
                        effective_finish,
                    )
                stop_reason = STOP_REASON_MAP.get(effective_finish, "end_turn")
                yield _emit(
                    MessageDeltaEvent(
                        delta=AnthropicMessageEndDelta(stop_reason=stop_reason),
                        usage=final_usage or AnthropicUsage(output_tokens=0),
                    )
                )

                yield _emit(MessageStopEvent())
                continue

            # Parse the OpenAI chunk
            try:
                chunk = ChatCompletionStreamResponse.model_validate_json(data_str)
            except (ValidationError, json.JSONDecodeError, UnicodeDecodeError) as e:
                # First check whether this is the OpenAI handler's
                # streaming error envelope (validator rejects it because
                # it lacks id/choices/created/model). Forwarding the real
                # type/message keeps the failure debuggable instead of
                # collapsing every backend error into "Stream processing
                # error".
                upstream = _parse_upstream_error(data_str)
                if upstream is not None:
                    error_type, error_message = upstream
                    logger.warning(
                        "Forwarding upstream stream error (%s): %s",
                        error_type,
                        error_message,
                    )
                    for frame in _flush_on_error(error_type, error_message):
                        yield frame
                    return

                logger.warning(
                    "Failed to parse Anthropic stream chunk (%s): %s",
                    type(e).__name__,
                    data_str[:200],
                )
                for frame in _flush_on_error("api_error", "Stream processing error"):
                    yield frame
                return

            if chunk.usage is not None:
                final_usage = _anthropic_usage_from_openai(
                    chunk.usage,
                    include_input=False,
                    include_output=True,
                )

            # Usage-only chunk (empty choices with usage info)
            if not chunk.choices and chunk.usage:
                for frame in _ensure_message_started(chunk.usage):
                    yield frame
                continue

            if not chunk.choices:
                continue

            choice = chunk.choices[0]

            # Capture finish_reason on this chunk but DO NOT short-circuit:
            # some OpenAI-compatible backends pack the final content token
            # (or last tool-args fragment) into the same chunk as
            # finish_reason. Skipping delta processing would silently drop
            # that payload — sometimes the whole completion if it was a
            # one-token reply. Fall through to the delta handlers below.
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

            delta = choice.delta

            # Defer message_start until the first chunk carrying real prompt
            # usage or content. OpenAI streams emit a role-only chunk before
            # usage is available; emitting message_start there would ship
            # input_tokens=0 to the client.
            has_delta_payload = bool(
                delta.reasoning_content
                or delta.tool_calls
                or (delta.content is not None and delta.content != "")
                or chunk.usage
            )
            # A finish-only chunk carries no usage; the usage summary or
            # [DONE] starts the message instead.
            if has_delta_payload and not message_started:
                yield _emit(_message_start_event(chunk.usage))
                message_started = True

            if (
                not has_delta_payload
                and delta.role == "assistant"
                and (delta.content is None or delta.content == "")
            ):
                continue

            # Handle reasoning content deltas
            if delta.reasoning_content:
                for event in _ensure_content_block_events(
                    "thinking",
                    ThinkingBlock(thinking=""),
                ):
                    yield _emit(event)

                yield _emit(
                    ContentBlockDeltaEvent(
                        index=content_block_index,
                        delta=ThinkingDelta(thinking=delta.reasoning_content),
                    )
                )
                had_content_delta = True

            # Handle tool call deltas
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    tc_id = tc.id
                    tc_func = tc.function

                    # New tool call: always close the previous block (even if
                    # it was also tool_use — each tool needs its own index)
                    # and start a fresh one.
                    if tc_func and tc_func.name:
                        for event in _ensure_content_block_events(
                            "tool_use",
                            ToolUseBlock(
                                id=tc_id or f"toolu_{uuid.uuid4().hex}",
                                name=tc_func.name,
                                input={},
                            ),
                            force_new=True,
                        ):
                            yield _emit(event)
                        # A zero-argument tool call may never emit an
                        # input_json_delta; the tool_use start block itself is
                        # still meaningful content because it carries id/name.
                        had_content_delta = True

                        if tc_func.arguments:
                            yield _emit(
                                ContentBlockDeltaEvent(
                                    index=content_block_index,
                                    delta=InputJsonDelta(
                                        partial_json=tc_func.arguments,
                                    ),
                                )
                            )
                            had_content_delta = True

                    elif tc_func and tc_func.arguments:
                        # Continuing arguments for current tool call
                        if content_block_type != "tool_use":
                            logger.warning(
                                "Dropping tool_call argument delta with no "
                                "open tool_use block: %r",
                                (tc_func.arguments or "")[:100],
                            )
                            continue
                        yield _emit(
                            ContentBlockDeltaEvent(
                                index=content_block_index,
                                delta=InputJsonDelta(
                                    partial_json=tc_func.arguments,
                                ),
                            )
                        )
                        had_content_delta = True

            # Handle text content deltas
            if delta.content is not None and delta.content != "":
                for event in _ensure_content_block_events(
                    "text",
                    TextBlock(text=""),
                ):
                    yield _emit(event)

                yield _emit(
                    ContentBlockDeltaEvent(
                        index=content_block_index,
                        delta=TextDelta(text=delta.content),
                    )
                )
                had_content_delta = True

    def _convert_response(
        self, response: ChatCompletionResponse
    ) -> AnthropicMessagesResponse:
        """Convert an OpenAI ChatCompletionResponse to an Anthropic Messages response."""
        if not response.choices:
            return AnthropicMessagesResponse(
                content=[TextBlock(text="")],
                model=response.model,
                stop_reason="end_turn",
                usage=AnthropicUsage(input_tokens=0, output_tokens=0),
            )

        choice = response.choices[0]
        content: list[AnthropicContentBlock] = []

        # Add reasoning content as a thinking block. signature is omitted
        # entirely when the backend doesn't provide one — empty strings
        # would fail downstream Anthropic signature verifiers.
        if choice.message.reasoning_content:
            content.append(ThinkingBlock(thinking=choice.message.reasoning_content))

        # Add text content
        if choice.message.content:
            content.append(TextBlock(text=choice.message.content))

        # Add tool calls
        if choice.message.tool_calls:
            for tool_call in choice.message.tool_calls:
                raw_args = tool_call.function.arguments
                try:
                    tool_input = json.loads(raw_args)
                except (json.JSONDecodeError, TypeError):
                    # Surface invalid tool arguments so an empty-dict
                    # tool call is never indistinguishable from a real
                    # one when something downstream goes wrong.
                    logger.warning(
                        "Tool %r emitted invalid JSON arguments: %r — "
                        "defaulting to empty input",
                        tool_call.function.name,
                        (raw_args or "")[:200],
                    )
                    tool_input = {}

                content.append(
                    ToolUseBlock(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        input=tool_input,
                    )
                )

        # Map stop reason
        finish_reason = choice.finish_reason or "stop"
        if finish_reason not in STOP_REASON_MAP:
            logger.warning(
                "Unmapped OpenAI finish_reason %r; defaulting to end_turn",
                finish_reason,
            )
        stop_reason = STOP_REASON_MAP.get(finish_reason, "end_turn")

        # Anthropic requires ``content`` to contain at least one block.
        # Empty string completions (max_tokens=1 stop, content filter, etc.)
        # would otherwise ship ``content=[]`` and break strict SDK parsers.
        if not content:
            content.append(TextBlock(text=""))

        return AnthropicMessagesResponse(
            id=f"msg_{uuid.uuid4().hex}",
            content=content,
            model=response.model,
            stop_reason=stop_reason,
            usage=_anthropic_usage_from_openai(
                response.usage,
                include_input=True,
                include_output=True,
            ),
        )

    def _convert_openai_error_response(self, response) -> JSONResponse:
        """Forward an upstream OpenAI-handler error as an Anthropic error.

        The original error message is preserved for 4xx (after light
        sanitization) so callers see the real validation failure. For 5xx
        we always return a generic ``"Internal server error"`` to avoid
        leaking ``str(e)`` payloads that the OpenAI handler builds from
        raw exceptions (paths, tracebacks, prompt fragments, etc.).
        """
        status_code = getattr(response, "status_code", 500)
        body = getattr(response, "body", b"") or b""
        error_type = ERROR_TYPE_MAP.get(status_code, "api_error")

        upstream_message: Optional[str] = None
        try:
            payload = json.loads(body.decode("utf-8")) if body else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Non-JSON body (HTML gateway error, plain text, ...). Use a
            # bounded slice of the raw body so the client still has a
            # useful hint instead of a generic placeholder.
            try:
                upstream_message = body.decode("utf-8", errors="replace")[:500]
            except Exception:
                upstream_message = None
        else:
            if isinstance(payload, dict):
                error_payload = payload.get("error", payload)
                if isinstance(error_payload, dict):
                    upstream_message = error_payload.get("message") or payload.get(
                        "message"
                    )
                    # Honor the upstream error.type only for 4xx; 5xx is
                    # normalized below.
                    if status_code < 500:
                        upstream_type = error_payload.get("type")
                        if isinstance(upstream_type, str) and upstream_type:
                            error_type = upstream_type
                elif isinstance(error_payload, str):
                    upstream_message = error_payload
                elif isinstance(payload.get("message"), str):
                    upstream_message = payload["message"]

        message = _scrub_error_message(upstream_message or "", status_code)
        return self._error_response(
            status_code=status_code,
            error_type=error_type,
            message=message,
        )

    def _error_response(
        self,
        status_code: int,
        error_type: str,
        message: str,
        exception_name: Optional[str] = None,
    ) -> JSONResponse:
        """Create an Anthropic-format error response.

        ``error.type`` is restricted to Anthropic's documented enum so strict
        SDK clients (anthropic-sdk-python / -typescript) keep parsing the
        response into their typed error classes. ``exception_name`` — when
        provided — is logged at WARNING level so operators can still grep
        server-side, but it never reaches the wire.
        """
        if exception_name:
            logger.warning(
                "Anthropic error response %s (exception=%s): %s",
                error_type,
                exception_name,
                message,
            )
        error_resp = AnthropicErrorResponse(
            error=AnthropicError(type=error_type, message=message)
        )
        return JSONResponse(
            status_code=status_code,
            content=error_resp.model_dump(),
        )

    async def handle_count_tokens(
        self,
        request: AnthropicCountTokensRequest,
        raw_request: Request,
    ) -> JSONResponse:
        """Handle /v1/messages/count_tokens endpoint.

        Converts the request to a ChatCompletionRequest, applies the chat
        template via the OpenAI handler to tokenize, and returns the count.
        """
        try:
            # Build a minimal AnthropicMessagesRequest so we can reuse conversion
            messages_request = AnthropicMessagesRequest(
                model=request.model,
                messages=request.messages,
                max_tokens=1,  # dummy, not used for counting
                system=request.system,
                thinking=request.thinking,
                tools=request.tools,
                tool_choice=request.tool_choice,
                output_config=request.output_config,
            )
            chat_request = self._convert_to_chat_completion_request(messages_request)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Error converting count_tokens request: %s", e)
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )

        try:
            is_multimodal = (
                self.openai_serving_chat.tokenizer_manager.model_config.is_multimodal
            )
            processed = self.openai_serving_chat._process_messages(
                chat_request, is_multimodal
            )

            if isinstance(processed.prompt_ids, list):
                input_tokens = len(processed.prompt_ids)
            else:
                # prompt_ids is a string (multimodal case) — tokenize it
                tokenizer = self.openai_serving_chat.tokenizer_manager.tokenizer
                input_tokens = len(tokenizer.encode(processed.prompt_ids))

            return JSONResponse(
                content=AnthropicCountTokensResponse(
                    input_tokens=input_tokens
                ).model_dump()
            )
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            return self._error_response(
                status_code=400,
                error_type="invalid_request_error",
                message=str(e),
            )
        except Exception as e:
            logger.exception("Error counting tokens: %s", e)
            return self._error_response(
                status_code=500,
                error_type="api_error",
                message="Internal server error",
                exception_name=type(e).__name__,
            )
