"""Pydantic models for Anthropic Messages API protocol.

Mirrors the shape of the official Anthropic Python SDK
(``anthropic-sdk-python``): ``ContentBlock``, ``Tool``, ``MessageStreamEvent``
and ``ContentBlockDelta`` are discriminated unions over the ``type`` field,
so each variant carries only the fields it actually uses.
"""

import uuid
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (
    BaseModel,
    Discriminator,
    Field,
    NonNegativeInt,
    Tag,
    field_validator,
    model_validator,
)

from sglang.srt.entrypoints.openai.protocol import PDRoutingFields


class AnthropicError(BaseModel):
    """Error structure for Anthropic API."""

    type: str
    message: str


class AnthropicErrorResponse(BaseModel):
    """Error response structure for Anthropic API."""

    type: Literal["error"] = "error"
    error: AnthropicError


class AnthropicUsage(BaseModel):
    """Token usage information.

    ``input_tokens``/``output_tokens`` are ``Optional`` because Anthropic's
    streaming ``message_delta`` event omits ``input_tokens`` (the spec
    requires it only on ``message_start``). Non-streaming responses set both.
    """

    input_tokens: Optional[NonNegativeInt] = None
    output_tokens: Optional[NonNegativeInt] = None
    cache_creation_input_tokens: Optional[NonNegativeInt] = None
    cache_read_input_tokens: Optional[NonNegativeInt] = None


# ---------- Content blocks (discriminated by ``type``) ----------


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str
    cache_control: Optional[dict[str, Any]] = None


class ImageBlock(BaseModel):
    type: Literal["image"] = "image"
    # Kept loosely typed for compat with both base64 and URL sources; the
    # serving layer normalises to OpenAI ``image_url`` parts.
    source: Optional[Union[dict[str, Any], str]] = None


class ToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: Optional[str] = None
    # Some legacy payloads use ``id`` instead of ``tool_use_id``.
    id: Optional[str] = None
    content: Optional[Union[str, list["AnthropicContentBlock"]]] = None
    is_error: Optional[bool] = None


class ToolReferenceBlock(BaseModel):
    """sglang extension: references a deferred-loaded tool by name."""

    type: Literal["tool_reference"] = "tool_reference"
    name: Optional[str] = None
    # Anthropic-style payloads sometimes use ``tool_name``; accept both.
    tool_name: Optional[str] = None
    id: Optional[str] = None


class McpToolReference(BaseModel):
    type: Literal["mcp_tool_reference"]
    server_name: str
    name: str


class McpToolsetReference(BaseModel):
    type: Literal["mcp_toolset_reference"]
    server_name: str


class ToolDefinition(BaseModel):
    """A tool given by value: `definition` is a `tools` entry."""

    type: Literal["tool_definition"]
    definition: dict[str, Any]


class ToolAdditionBlock(BaseModel):
    """Anthropic beta block: a ``system`` message offers a tool from its position
    on. Rendered through deepseek-recipe, which reads only a ``tool_reference``
    target."""

    type: Literal["tool_addition"] = "tool_addition"
    tool: Annotated[
        Union[
            ToolReferenceBlock, McpToolReference, McpToolsetReference, ToolDefinition
        ],
        Field(discriminator="type"),
    ]
    cache_control: Optional[dict[str, Any]] = None


class ToolRemovalBlock(BaseModel):
    """Anthropic beta block: a ``system`` message withdraws a tool."""

    type: Literal["tool_removal"] = "tool_removal"
    tool: Annotated[
        Union[ToolReferenceBlock, McpToolReference, McpToolsetReference],
        Field(discriminator="type"),
    ]
    cache_control: Optional[dict[str, Any]] = None


class SearchResultBlock(BaseModel):
    type: Literal["search_result"] = "search_result"
    # ``source`` here is a URL/identifier string (unlike ImageBlock.source).
    source: Optional[Union[str, dict[str, Any]]] = None
    title: Optional[str] = None
    content: Optional[list[dict[str, Any]]] = None


class ServerToolUseBlock(BaseModel):
    """A web tool call the server ran itself, reported to the caller."""

    type: Literal["server_tool_use"] = "server_tool_use"
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class WebSearchToolResultBlock(BaseModel):
    type: Literal["web_search_tool_result"] = "web_search_tool_result"
    tool_use_id: str
    # A list of ``web_search_result`` items, or one error object.
    content: Union[list[dict[str, Any]], dict[str, Any]]


class WebFetchToolResultBlock(BaseModel):
    type: Literal["web_fetch_tool_result"] = "web_fetch_tool_result"
    tool_use_id: str
    content: dict[str, Any]


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: Optional[str] = None


class RedactedThinkingBlock(BaseModel):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: Optional[str] = None


AnthropicContentBlock = Annotated[
    Union[
        TextBlock,
        ImageBlock,
        ToolUseBlock,
        ToolResultBlock,
        ServerToolUseBlock,
        WebSearchToolResultBlock,
        WebFetchToolResultBlock,
        ToolReferenceBlock,
        ToolAdditionBlock,
        ToolRemovalBlock,
        SearchResultBlock,
        ThinkingBlock,
        RedactedThinkingBlock,
    ],
    Field(discriminator="type"),
]


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: Union[str, list[AnthropicContentBlock]]
    clear_at: Optional[Literal["next_user_message", "never"]] = None
    output_config: Optional[dict[str, Any]] = None


# ---------- Tools (discriminated by ``type`` family) ----------


class AnthropicCustomTool(BaseModel):
    """Custom tool defined by the API user — requires ``input_schema``."""

    type: Optional[Literal["custom"]] = None  # absent or explicit "custom"
    name: str
    description: Optional[str] = None
    input_schema: dict[str, Any]
    strict: bool = False
    defer_loading: Optional[bool] = None

    @field_validator("input_schema")
    @classmethod
    def _ensure_object_schema(cls, v):
        if not isinstance(v, dict):
            raise ValueError("input_schema must be a dictionary")
        if "type" not in v:
            v["type"] = "object"
        return v


class AnthropicWebSearchTool(BaseModel):
    """Anthropic ``web_search_*`` server tool family.

    No client-side ``input_schema`` — Anthropic provides the backing
    search implementation. Tag format is ``web_search_YYYYMMDD``.
    """

    type: str = Field(pattern=r"^web_search_\d{8}$")
    name: Literal["web_search"] = "web_search"
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    max_uses: Optional[int] = Field(default=None, ge=1)
    allowed_domains: Optional[list[str]] = None
    blocked_domains: Optional[list[str]] = None
    user_location: Optional[dict[str, Any]] = None


class AnthropicWebFetchTool(BaseModel):
    """Anthropic ``web_fetch_*`` server tool family.

    Declared on its own, it allows page fetching without web search.
    """

    type: str = Field(pattern=r"^web_fetch_\d{8}$")
    name: Literal["web_fetch"] = "web_fetch"
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    max_uses: Optional[int] = Field(default=None, ge=1)
    allowed_domains: Optional[list[str]] = None
    blocked_domains: Optional[list[str]] = None
    max_content_tokens: Optional[int] = Field(default=None, ge=1)


class AnthropicComputerTool(BaseModel):
    """Anthropic ``computer_*`` server tool family."""

    type: str = Field(pattern=r"^computer_\d{8}$")
    name: Literal["computer"] = "computer"
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    display_width_px: Optional[int] = None
    display_height_px: Optional[int] = None
    display_number: Optional[int] = None


class AnthropicBashTool(BaseModel):
    """Anthropic ``bash_*`` tool family, run by the client."""

    type: str = Field(pattern=r"^bash_\d{8}$")
    name: Literal["bash"] = "bash"
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    strict: bool = False


class AnthropicTextEditorTool(BaseModel):
    """Anthropic ``text_editor_*`` tool family, run by the client."""

    type: str = Field(pattern=r"^text_editor_\d{8}$")
    name: Literal["str_replace_editor", "str_replace_based_edit_tool"]
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    strict: bool = False

    @property
    def is_legacy(self) -> bool:
        """Before text_editor_20250429: undo_edit exists, insert reads new_str."""
        return self.type < "text_editor_20250429"

    @model_validator(mode="after")
    def _check_name_matches_version(self):
        expected = (
            "str_replace_editor" if self.is_legacy else "str_replace_based_edit_tool"
        )
        if self.name != expected:
            raise ValueError(f"{self.type} requires the name {expected!r}")
        return self


class AnthropicMemoryTool(BaseModel):
    """Anthropic ``memory_*`` tool family, run by the client."""

    type: str = Field(pattern=r"^memory_\d{8}$")
    name: Literal["memory"] = "memory"
    description: Optional[str] = None
    defer_loading: Optional[bool] = None
    strict: bool = False


def _tool_discriminator(v) -> str:
    """Pick the right tool variant from a dict or model instance.

    Pydantic discriminators don't accept ``None`` as a tag, and custom
    tools allow ``type`` to be absent. Map missing/``custom`` to
    ``"custom"`` and prefix-match server-tool families.
    """
    if isinstance(v, dict):
        t = v.get("type")
    else:
        t = getattr(v, "type", None)
    if not t or t == "custom":
        return "custom"
    if t.startswith("web_search_"):
        return "web_search"
    if t.startswith("web_fetch_"):
        return "web_fetch"
    if t.startswith("computer_"):
        return "computer"
    if t.startswith("bash_"):
        return "bash"
    if t.startswith("text_editor_"):
        return "text_editor"
    if t.startswith("memory_"):
        return "memory"
    return "custom"


AnthropicTool = Annotated[
    Union[
        Annotated[AnthropicCustomTool, Tag("custom")],
        Annotated[AnthropicWebSearchTool, Tag("web_search")],
        Annotated[AnthropicWebFetchTool, Tag("web_fetch")],
        Annotated[AnthropicComputerTool, Tag("computer")],
        Annotated[AnthropicBashTool, Tag("bash")],
        Annotated[AnthropicTextEditorTool, Tag("text_editor")],
        Annotated[AnthropicMemoryTool, Tag("memory")],
    ],
    Discriminator(_tool_discriminator),
]


def is_server_tool(tool) -> bool:
    """Return True for Anthropic built-in tools this server cannot offer."""
    return isinstance(
        tool,
        (AnthropicWebSearchTool, AnthropicWebFetchTool, AnthropicComputerTool),
    )


def _string(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _view_range() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 2,
        "maxItems": 2,
        "description": "view: [start_line, end_line] of a file; -1 ends at the last line",
    }


def _insert_line() -> dict[str, Any]:
    return {
        "type": "integer",
        "description": "insert: line after which to insert; 0 is the start of the file",
    }


def _file_command_schema(
    commands: list[str], properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"command": {"type": "string", "enum": commands}, **properties},
        "required": required,
    }


def _bash_schema(tool: AnthropicBashTool) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "command": _string("The bash command to run; required unless restarting"),
            "restart": {
                "type": "boolean",
                "description": "Set to true to restart the bash session",
            },
        },
    }


def _text_editor_schema(tool: AnthropicTextEditorTool) -> dict[str, Any]:
    commands = ["view", "create", "str_replace", "insert"]
    properties = {
        "path": _string("Path of the file or directory"),
        "view_range": _view_range(),
        "file_text": _string("create: content of the new file"),
        "old_str": _string("str_replace: text to replace; must match exactly once"),
        "new_str": _string("str_replace: replacement text"),
        "insert_line": _insert_line(),
    }
    if tool.is_legacy:
        commands.append("undo_edit")
        properties["new_str"] = _string(
            "str_replace: replacement text; insert: text to insert"
        )
    else:
        properties["insert_text"] = _string("insert: text to insert")
    return _file_command_schema(commands, properties, ["command", "path"])


def _memory_schema(tool: AnthropicMemoryTool) -> dict[str, Any]:
    return _file_command_schema(
        ["view", "create", "str_replace", "insert", "delete", "rename"],
        {
            "path": _string("Path under /memories; every command but rename"),
            "view_range": _view_range(),
            "file_text": _string("create: content of the new file"),
            "old_str": _string("str_replace: text to replace"),
            "new_str": _string("str_replace: replacement text; omit to delete"),
            "insert_line": _insert_line(),
            "insert_text": _string("insert: text to insert"),
            "old_path": _string("rename: current path"),
            "new_path": _string("rename: new path"),
        },
        ["command"],
    )


# Anthropic-defined tools the client executes: (default description, input schema).
_CLIENT_TOOLS = {
    AnthropicBashTool: ("Run a command in a persistent bash session.", _bash_schema),
    AnthropicTextEditorTool: (
        "View, create and edit text files.",
        _text_editor_schema,
    ),
    AnthropicMemoryTool: (
        "Store and retrieve information in the /memories directory.",
        _memory_schema,
    ),
}


def is_client_tool(tool) -> bool:
    """Return True for Anthropic-defined tools the client executes."""
    return type(tool) in _CLIENT_TOOLS


def as_custom_tool(tool) -> "AnthropicTool":
    """`tool` with an Anthropic-defined client tool spelled as the custom tool
    Anthropic expands it to; any other tool is returned unchanged."""
    client_tool = _CLIENT_TOOLS.get(type(tool))
    if client_tool is None:
        return tool
    description, schema = client_tool
    return AnthropicCustomTool(
        name=tool.name,
        description=tool.description or description,
        input_schema=schema(tool),
        strict=tool.strict,
        defer_loading=tool.defer_loading,
    )


class AnthropicToolChoice(BaseModel):
    """Tool choice strategy."""

    type: Literal["auto", "any", "tool", "none"]
    name: Optional[str] = None
    disable_parallel_tool_use: bool = False


class AnthropicThinkingParam(BaseModel):
    """Anthropic extended-thinking control on the request.

    Mirrors the SDK's ``thinking_config_{enabled,disabled,adaptive}_param.py``
    variants. ``budget_tokens`` and ``display="omitted"``/``"updates"`` are
    accepted for SDK compatibility but not enforced; the serving layer logs them.
    Some Anthropic-compatible clients omit ``budget_tokens`` on ``enabled``.
    """

    type: Literal["enabled", "disabled", "adaptive"]
    budget_tokens: Optional[int] = None
    display: Optional[Literal["summarized", "omitted", "updates"]] = None

    @model_validator(mode="after")
    def _validate_thinking_shape(self):
        # Cross-field rules mirror the SDK's three discriminated variants.
        if self.type == "enabled":
            if self.budget_tokens is not None and self.budget_tokens < 1024:
                raise ValueError(
                    "thinking.budget_tokens must be >= 1024 (got {})".format(
                        self.budget_tokens
                    )
                )
        elif self.type == "disabled":
            if self.budget_tokens is not None:
                raise ValueError(
                    "thinking.budget_tokens is not allowed when "
                    "thinking.type is 'disabled'"
                )
            if self.display is not None:
                raise ValueError(
                    "thinking.display is not allowed when thinking.type is 'disabled'"
                )
        elif self.type == "adaptive":
            if self.budget_tokens is not None:
                raise ValueError(
                    "thinking.budget_tokens is not allowed when "
                    "thinking.type is 'adaptive'"
                )
        return self


class AnthropicTaskBudget(BaseModel):
    """Claude 4.7 ``output_config.task_budget`` — soft hint, not a hard cap.

    Mirrors ``BetaTokenTaskBudgetParam`` in the Anthropic SDK: ``total``
    and ``type`` are required; ``remaining`` is the client-tracked
    countdown used for compaction. The hard cap on generation is still
    ``max_tokens``; we never enforce ``task_budget`` ourselves.
    """

    type: Literal["tokens"]
    total: int = Field(gt=0)
    remaining: Optional[int] = Field(default=None, ge=0)


class AnthropicJSONOutputFormat(BaseModel):
    type: Literal["json_schema"]
    schema_: dict[str, Any] = Field(alias="schema")


class AnthropicOutputConfig(BaseModel):
    """Claude 4.7 ``output_config`` block.

    ``effort`` maps to the OpenAI ``reasoning_effort`` knob (``xhigh`` →
    ``max`` because the OpenAI Literal does not include ``xhigh``).
    ``task_budget`` is propagated as a custom-param hint.
    """

    effort: Optional[Literal["minimal", "low", "medium", "high", "xhigh", "max"]] = None
    task_budget: Optional[AnthropicTaskBudget] = None
    format: Optional[AnthropicJSONOutputFormat] = None


class AnthropicCountTokensRequest(BaseModel):
    """Anthropic count_tokens API request."""

    model: str
    messages: list[AnthropicMessage]
    system: Optional[Union[str, list[AnthropicContentBlock]]] = None
    thinking: Optional[AnthropicThinkingParam] = None
    tool_choice: Optional[AnthropicToolChoice] = None
    tools: Optional[list[AnthropicTool]] = None
    # Claude 4.7 / SDK-compatibility fields; betas is accepted but ignored.
    output_config: Optional[AnthropicOutputConfig] = None
    betas: Optional[list[str]] = None


class AnthropicCountTokensResponse(BaseModel):
    """Anthropic count_tokens API response."""

    input_tokens: int


class AnthropicMessagesRequest(PDRoutingFields):
    """Anthropic Messages API request."""

    model: str
    messages: list[AnthropicMessage]
    max_tokens: int
    metadata: Optional[dict[str, Any]] = None
    stop_sequences: Optional[list[str]] = None
    stream: Optional[bool] = False
    system: Optional[Union[str, list[AnthropicContentBlock]]] = None
    temperature: Optional[float] = None
    thinking: Optional[AnthropicThinkingParam] = None
    tool_choice: Optional[AnthropicToolChoice] = None
    tools: Optional[list[AnthropicTool]] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    cache_salt: Optional[str] = None
    # Claude 4.7 fields. The Anthropic SDK / Claude Code attach these even
    # when targeting non-Anthropic backends, so the schema must accept them.
    output_config: Optional[AnthropicOutputConfig] = None
    betas: Optional[list[str]] = None

    @field_validator("model")
    @classmethod
    def _validate_model(cls, v):
        if not v:
            raise ValueError("Model is required")
        return v

    @field_validator("max_tokens")
    @classmethod
    def _validate_max_tokens(cls, v):
        if v <= 0:
            raise ValueError("max_tokens must be positive")
        return v


# ---------- Stream deltas ----------
# Content-block deltas (discriminated by ``type``) vs message-end delta
# (separate model; the wire format does not put ``type`` inside its payload).


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    text: str


class InputJsonDelta(BaseModel):
    type: Literal["input_json_delta"] = "input_json_delta"
    partial_json: str


class ThinkingDelta(BaseModel):
    type: Literal["thinking_delta"] = "thinking_delta"
    thinking: str


class SignatureDelta(BaseModel):
    type: Literal["signature_delta"] = "signature_delta"
    signature: str


AnthropicContentDelta = Annotated[
    Union[TextDelta, InputJsonDelta, ThinkingDelta, SignatureDelta],
    Field(discriminator="type"),
]


class AnthropicMessageEndDelta(BaseModel):
    """Delta carried on ``message_delta`` events.

    Anthropic's protocol does NOT put a ``type`` field inside this delta
    payload — the SSE ``event:`` header already says ``message_delta``.
    Stop reason and stop sequence are the only fields.
    """

    stop_reason: Optional[
        Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]
    ] = None
    stop_sequence: Optional[str] = None


# ---------- Stream events (discriminated by ``type``) ----------


class MessageStartEvent(BaseModel):
    type: Literal["message_start"] = "message_start"
    message: "AnthropicMessagesResponse"


class MessageDeltaEvent(BaseModel):
    type: Literal["message_delta"] = "message_delta"
    delta: AnthropicMessageEndDelta
    usage: AnthropicUsage


class MessageStopEvent(BaseModel):
    type: Literal["message_stop"] = "message_stop"


class ContentBlockStartEvent(BaseModel):
    type: Literal["content_block_start"] = "content_block_start"
    index: int
    content_block: AnthropicContentBlock


class ContentBlockDeltaEvent(BaseModel):
    type: Literal["content_block_delta"] = "content_block_delta"
    index: int
    delta: AnthropicContentDelta


class ContentBlockStopEvent(BaseModel):
    type: Literal["content_block_stop"] = "content_block_stop"
    index: int


class PingEvent(BaseModel):
    type: Literal["ping"] = "ping"


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    error: AnthropicError


AnthropicStreamEvent = Annotated[
    Union[
        MessageStartEvent,
        MessageDeltaEvent,
        MessageStopEvent,
        ContentBlockStartEvent,
        ContentBlockDeltaEvent,
        ContentBlockStopEvent,
        PingEvent,
        ErrorEvent,
    ],
    Field(discriminator="type"),
]


class AnthropicMessagesResponse(BaseModel):
    """Anthropic Messages API response."""

    id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex}")
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[AnthropicContentBlock]
    model: str
    stop_reason: Optional[
        Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]
    ] = None
    stop_sequence: Optional[str] = None
    usage: Optional[AnthropicUsage] = None


# Resolve forward references for nested types.
ToolResultBlock.model_rebuild()
MessageStartEvent.model_rebuild()
