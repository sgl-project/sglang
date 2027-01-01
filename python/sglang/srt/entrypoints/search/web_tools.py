# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic built-in web_search and web_fetch tools for SGLang entrypoints."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any, Callable, Literal
from urllib.parse import urlparse

import meteorjson
import msgspec

from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicWebFetchTool,
    AnthropicWebSearchTool,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    ChatCompletionRequest,
    Function,
    FunctionResponse,
    Tool,
    ToolCall,
    WebSearchOptions,
)
from sglang.srt.entrypoints.search.base import SearchClientError
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.entrypoints.search.base import SearchClient

logger = logging.getLogger(__name__)

BUILTIN_WEB_SEARCH_NAME = "web_search"
BUILTIN_WEB_FETCH_NAME = "web_fetch"
MAX_FETCH_CHARS = 12_000
MAX_SNIPPET_CHARS = 1_000

_CONTEXT_SIZE_TO_NUM_RESULTS = {"low": 5, "medium": 10, "high": 20}

RESPONSES_WEB_TOOL_TYPES = ("web_search", "web_search_preview", "web_fetch")

MISSING_BACKEND_ERROR = (
    "Built-in web search is not available on this server: set "
    "SGLANG_WEB_SEARCH_PROVIDER (or a provider API key) to enable it."
)

MISSING_TOOL_PARSER_ERROR = (
    "Built-in web_search requires --tool-call-parser to be configured on the "
    "SGLang server."
)


class WebToolConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Names and filters for one request's server-executed web tools."""

    # None leaves that tool undeclared: a Responses request can ask for one alone.
    search_tool_name: str | None = BUILTIN_WEB_SEARCH_NAME
    fetch_tool_name: str | None = BUILTIN_WEB_FETCH_NAME
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    # A web_fetch declared beside web_search carries its own filters, which
    # web_search neither widens nor lets empty its own results.
    fetch_allowed_domains: list[str] | None = None
    fetch_blocked_domains: list[str] | None = None
    location: str | dict[str, Any] | None = None
    num_results: int | None = None
    # Responses ``max_tool_calls``; None takes the server-wide cap, 0 allows none.
    max_tool_calls: int | None = None
    # Anthropic ``max_uses``: one cap per tool, under the request's cap.
    max_search_uses: int | None = None
    max_fetch_uses: int | None = None
    # Anthropic ``max_content_tokens`` may only lower this page-text cap.
    max_fetch_chars: int = MAX_FETCH_CHARS

    @property
    def max_calls(self) -> int:
        """The operator's cap is the hard upper bound; a request only lowers it."""
        server_cap = max(1, envs.SGLANG_WEB_SEARCH_MAX_CALLS.get())
        if self.max_tool_calls is None:
            return server_cap
        return min(max(0, self.max_tool_calls), server_cap)

    def domains_for(
        self, kind: Literal["search", "fetch"]
    ) -> tuple[list[str] | None, list[str] | None]:
        """The allowlist and blocklist one tool runs under. A fetch filter the
        request set is the whole fetch policy; only a fetch with no filter of its
        own takes the search ones, so a page web_search may link to still stays
        out of an implicit fetch."""
        if kind == "fetch" and (
            self.fetch_allowed_domains is not None
            or self.fetch_blocked_domains is not None
        ):
            return self.fetch_allowed_domains, self.fetch_blocked_domains
        return self.allowed_domains, self.blocked_domains

    @property
    def enabled_kinds(self) -> tuple[Literal["search", "fetch"], ...]:
        """The tools the request declared, which are the ones a turn may call."""
        names = (("search", self.search_tool_name), ("fetch", self.fetch_tool_name))
        return tuple(kind for kind, name in names if name is not None)

    def kind_for_name(self, name: str | None) -> Literal["search", "fetch"] | None:
        if name is not None and name == self.search_tool_name:
            return "search"
        if name is not None and name == self.fetch_tool_name:
            return "fetch"
        return None

    def name_can_grow_into_builtin(self, partial_name: str) -> bool:
        return any(
            name is not None and name.startswith(partial_name)
            for name in (self.search_tool_name, self.fetch_tool_name)
        )


class WebToolBudget(msgspec.Struct):
    """Per-request counters capping server-executed web tool calls."""

    total_used: int = 0
    search_used: int = 0
    fetch_used: int = 0
    parallel_tool_calls: bool | None = True

    def turn_limit(self, count: int) -> int:
        return min(count, 1) if self.parallel_tool_calls is False else count

    def limit_error(
        self, config: WebToolConfig, kind: Literal["search", "fetch"]
    ) -> str | None:
        """Why this call cannot run: the request's cap, then the tool's own."""
        if self.total_used >= config.max_calls:
            return f"Maximum web tool call limit ({config.max_calls}) exceeded."
        if kind == "search":
            limit, used = config.max_search_uses, self.search_used
        else:
            limit, used = config.max_fetch_uses, self.fetch_used
        if limit is not None and used >= limit:
            return f"Maximum web_{kind} call limit ({limit}) exceeded."
        return None

    def consume(self, kind: Literal["search", "fetch"]) -> None:
        self.total_used += 1
        if kind == "search":
            self.search_used += 1
        else:
            self.fetch_used += 1

    def exhausted(self, config: WebToolConfig) -> bool:
        """Whether no tool the request declared can run another call."""
        return all(
            self.limit_error(config, kind) is not None for kind in config.enabled_kinds
        )


class WebToolExecution(msgspec.Struct, frozen=True, kw_only=True):
    """Outcome of one server-executed web_search or web_fetch call."""

    call_id: str
    formatted_output: str
    results: list[dict[str, Any]] = []
    error: str | None = None
    # Anthropic's result blocks report a code, not a message.
    error_code: str | None = None


class WebToolSession(msgspec.Struct, frozen=True, kw_only=True):
    """Built-in web tool state a chat request carries from routing to execution."""

    config: WebToolConfig
    user_tools: list[Tool]
    builtin_tools: list[Tool]
    # Every tool the caller can answer, message-scoped ones included, while
    # ``user_tools`` holds only the top-level ones the prompt renders itself.
    client_tool_names: set[str]
    # internal turns always ask for usage; the caller may not have
    client_include_usage: bool
    continuous_usage_stats: bool = False


def _pick_non_colliding_name(preferred: str, taken_names: set[str]) -> str:
    if preferred not in taken_names:
        return preferred
    candidate = f"__sglang_{preferred}"
    suffix = 1
    while candidate in taken_names:
        suffix += 1
        candidate = f"__sglang_{preferred}_{suffix}"
    return candidate


def _domain_matches(host: str, rules: list[str]) -> bool:
    """``host`` is already lowercased and root-dot-stripped by the caller."""
    for rule in rules:
        rule = rule.lower().strip().lstrip(".").rstrip(".")
        if rule and (host == rule or host.endswith("." + rule)):
            return True
    return False


def _check_url_policy(
    url: str,
    allowed_domains: list[str] | None,
    blocked_domains: list[str] | None,
) -> str | None:
    try:
        parsed = urlparse(url)
        # .hostname and .port each re-parse the netloc, so each raises on its own
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return f"URL {url!r} is not a parseable URL."
    if (parsed.scheme or "").lower() not in ("http", "https") or not host:
        return f"URL {url!r} must be a valid http(s) URL."
    if port == 0:
        return f"URL {url!r} has no reachable port."
    if parsed.username is not None or parsed.password is not None:
        return f"URL {url!r} must not carry credentials."
    try:
        is_public = ipaddress.ip_address(host).is_global
    except ValueError:
        # A name resolves on the backend's network, so only an IP literal is judged.
        is_public = True
    if not is_public:
        return f"URL {url!r} must name a public host."
    if allowed_domains and not _domain_matches(host, allowed_domains):
        return f"URL {url!r} is not in allowed_domains."
    if blocked_domains and _domain_matches(host, blocked_domains):
        return f"URL {url!r} is blocked by blocked_domains."
    return None


def collect_existing_tool_names(request: ChatCompletionRequest) -> set[str]:
    """Tool names the request already declares, top-level and message-scoped."""
    names = {tool.function.name for tool in request.tools or []}
    for message in request.messages:
        if isinstance(message, ChatCompletionMessageGenericParam):
            names.update(tool.function.name for tool in message.tools or [])
    return names


def _filter_domains(filters: Any, key: str) -> list[str]:
    """``filters.allowed_domains`` / ``filters.blocked_domains`` from a Responses
    tool declaration. A malformed list is rejected, never quietly emptied: that
    would search or fetch the domains the client ruled out."""
    if filters is None:
        return []
    if not isinstance(filters, dict):
        raise ValueError("web tool 'filters' must be an object")
    domains = filters.get(key)
    if domains is None:
        return []
    if not isinstance(domains, list) or not all(
        isinstance(domain, str) and domain.strip() for domain in domains
    ):
        raise ValueError(f"web tool '{key}' must be a list of non-empty strings")
    return domains


def _validated_num_results(search_context_size: Any) -> int | None:
    if search_context_size is None:
        return None
    num_results = (
        _CONTEXT_SIZE_TO_NUM_RESULTS.get(search_context_size)
        if isinstance(search_context_size, str)
        else None
    )
    if num_results is None:
        raise ValueError(
            "web tool 'search_context_size' must be one of "
            f"{sorted(_CONTEXT_SIZE_TO_NUM_RESULTS)}"
        )
    return num_results


def check_external_web_access(external_web_access: Any) -> None:
    """A cached-only request is refused: the backend always reaches the live web."""
    if external_web_access is None:
        return
    if not isinstance(external_web_access, bool):
        raise ValueError("web tool 'external_web_access' must be a boolean")
    if not external_web_access:
        raise ValueError(
            "web tool 'external_web_access': false is not supported; this "
            "server's web tools always query the live web"
        )


def extract_responses_web_tool_config(
    tools: list[Any],
    existing_names: set[str],
    *,
    max_tool_calls: int | None = None,
) -> WebToolConfig | None:
    """Build a WebToolConfig from Responses API ``tools``, or None if it declares
    neither web tool. ``web_search`` also offers ``web_fetch``, so the model can
    open the pages it found. Raises ValueError on an option this server cannot
    honor."""
    wants_search = False
    fetch_declared = False
    search_domains: list[str] = []
    fetch_domains: list[str] = []
    search_blocked: list[str] = []
    fetch_blocked: list[str] = []
    location: str | dict[str, Any] | None = None
    num_results: int | None = None

    for tool in tools:
        if tool.type not in RESPONSES_WEB_TOOL_TYPES:
            continue
        extra = tool.model_extra or {}
        check_external_web_access(extra.get("external_web_access"))
        filters = extra.get("filters")
        domains = _filter_domains(filters, "allowed_domains")
        blocked = _filter_domains(filters, "blocked_domains")
        if tool.type == "web_fetch":
            fetch_declared = True
            fetch_domains += [d for d in domains if d not in fetch_domains]
            fetch_blocked += [d for d in blocked if d not in fetch_blocked]
            continue
        wants_search = True
        search_domains += [d for d in domains if d not in search_domains]
        search_blocked += [d for d in blocked if d not in search_blocked]
        if location is None:
            location = extra.get("user_location")
        if num_results is None:
            num_results = _validated_num_results(extra.get("search_context_size"))

    if not (wants_search or fetch_declared):
        return None

    taken = set(existing_names)
    search_name = None
    if wants_search:
        search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
        taken.add(search_name)
    return WebToolConfig(
        search_tool_name=search_name,
        fetch_tool_name=_pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken),
        allowed_domains=search_domains or None,
        blocked_domains=search_blocked or None,
        fetch_allowed_domains=fetch_domains or None,
        fetch_blocked_domains=fetch_blocked or None,
        location=location,
        num_results=num_results,
        max_tool_calls=max_tool_calls,
    )


def extract_chat_web_tool_config(
    web_search_options: WebSearchOptions,
    existing_names: set[str],
) -> WebToolConfig:
    """Build a WebToolConfig from Chat Completions ``web_search_options``."""
    location = web_search_options.user_location
    if isinstance(location, dict) and isinstance(location.get("approximate"), dict):
        location = location["approximate"]
    taken = set(existing_names)
    search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
    taken.add(search_name)
    return WebToolConfig(
        search_tool_name=search_name,
        fetch_tool_name=_pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken),
        # Kept as given: an allowlist of junk matches no host, which blocks
        # every fetch rather than quietly widening what the caller allowed.
        allowed_domains=web_search_options.allowed_domains or None,
        blocked_domains=web_search_options.blocked_domains or None,
        location=location,
        num_results=_CONTEXT_SIZE_TO_NUM_RESULTS.get(
            web_search_options.search_context_size
        ),
    )


def extract_anthropic_web_tool_config(
    tools: list[Any],
    existing_names: set[str],
) -> WebToolConfig | None:
    """Build a WebToolConfig from Anthropic Messages ``tools``, or None if it
    declares neither web tool; ``web_search`` alone never fetches a page."""
    search: AnthropicWebSearchTool | None = None
    fetch: AnthropicWebFetchTool | None = None
    for tool in tools:
        if isinstance(tool, AnthropicWebSearchTool):
            search = tool
        elif isinstance(tool, AnthropicWebFetchTool):
            fetch = tool
    if search is None and fetch is None:
        return None

    declared = [tool for tool in (search, fetch) if tool is not None]
    # an uncapped tool leaves the request to the server's cap
    max_uses = [tool.max_uses for tool in declared]
    taken = set(existing_names)
    search_name = fetch_name = None
    if search is not None:
        search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
        taken.add(search_name)
    if fetch is not None:
        fetch_name = _pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken)
    return WebToolConfig(
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        allowed_domains=(search.allowed_domains if search else None) or None,
        blocked_domains=(search.blocked_domains if search else None) or None,
        # a fetch without its own filters stays inside the search ones
        fetch_allowed_domains=(fetch.allowed_domains if fetch else None) or None,
        fetch_blocked_domains=(fetch.blocked_domains if fetch else None) or None,
        location=search.user_location if search else None,
        max_tool_calls=None if None in max_uses else sum(max_uses),
        max_search_uses=search.max_uses if search else None,
        max_fetch_uses=fetch.max_uses if fetch else None,
        # the fetch truncates characters, ~4 per Anthropic token
        max_fetch_chars=(
            min(fetch.max_content_tokens * 4, MAX_FETCH_CHARS)
            if fetch is not None and fetch.max_content_tokens is not None
            else MAX_FETCH_CHARS
        ),
    )


def build_builtin_chat_tools(config: WebToolConfig) -> list[Tool]:
    """Synthesize OpenAI-format Tool schemas for the built-in web tools."""

    def tool(name: str, description: str, argument: str, doc: str) -> Tool:
        return Tool(
            type="function",
            function=Function(
                name=name,
                description=description,
                parameters={
                    "type": "object",
                    "properties": {argument: {"type": "string", "description": doc}},
                    "required": [argument],
                    "additionalProperties": False,
                },
            ),
        )

    declared = (
        (
            config.search_tool_name,
            "Search the live web and return ranked titles, URLs, and text snippets.",
            "query",
            "The web search query.",
        ),
        (
            config.fetch_tool_name,
            "Fetch and read the text contents of a web page by URL.",
            "url",
            "The full http(s) URL to fetch.",
        ),
    )
    return [tool(*spec) for spec in declared if spec[0] is not None]


def split_web_tool_calls(
    config: WebToolConfig,
    tool_calls: list[ToolCall],
) -> tuple[list[ToolCall], list[ToolCall]]:
    """Partition parsed ToolCall objects into (builtin_calls, client_calls)."""
    is_builtin = [
        config.kind_for_name(call.function.name) is not None for call in tool_calls
    ]
    return (
        [call for call, builtin in zip(tool_calls, is_builtin) if builtin],
        [call for call, builtin in zip(tool_calls, is_builtin) if not builtin],
    )


class _StreamedCall(msgspec.Struct):
    """One accumulating tool call, with the frames held until it is judged."""

    id: str | None = None
    name: str = ""
    arguments: str = ""
    frames: list[dict[str, Any]] = []
    internal: list[dict[str, Any]] = []
    # None until the name can no longer grow into a built-in one.
    is_builtin: bool | None = None


class WebToolCallStreamFilter:
    """Split a turn's streamed tool-call deltas into client and built-in calls.

    A name arrives in pieces, so a delta is held until the name it accumulates
    can no longer grow into a built-in one; frames are then released in source
    order with the caller's own calls renumbered from 0 over the hidden ones.
    ``visible_call_id(position, name)`` renames a released call whose id counts
    the hidden ones, as the Kimi-K2 ``functions.<name>:<idx>`` ids do.
    """

    def __init__(
        self,
        config: WebToolConfig,
        client_tool_names: set[str],
        *,
        visible_call_id: Callable[[int, str], str] | None = None,
    ):
        self._config = config
        self._client_tool_names = client_tool_names
        self._visible_call_id = visible_call_id
        self._calls: dict[int, _StreamedCall] = {}
        self._client_indices: dict[int, int] = {}

    def feed(
        self,
        tool_call_deltas: list[dict[str, Any]],
        *,
        internal_content: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Accumulate one chunk's deltas, returning the client-visible frames.

        ``internal_content`` is token provenance that travels with the deltas
        it describes, so a hidden call takes its own out of sight.
        """
        if internal_content and tool_call_deltas:
            # One chunk opens at most one call, so its tokens belong to the
            # first delta it carries.
            first = self._call(tool_call_deltas[0])
            first.internal.extend(internal_content)
        for delta in tool_call_deltas:
            call = self._call(delta)
            if delta.get("id"):
                call.id = delta["id"]
            function = delta.get("function") or {}
            call.name += function.get("name") or ""
            call.arguments += function.get("arguments") or ""
            call.frames.append(delta)
            # arguments end the name
            if call.is_builtin is None and (
                function.get("arguments")
                or not self._config.name_can_grow_into_builtin(call.name)
            ):
                call.is_builtin = self._config.kind_for_name(call.name) is not None
        return self._release()

    def flush(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Release calls no argument delta ever closed; an undeclared name
        still a prefix of a built-in one is an unfinished internal call."""
        for call in self._calls.values():
            if call.is_builtin is None:
                call.is_builtin = call.name not in self._client_tool_names and (
                    not call.name or self._config.name_can_grow_into_builtin(call.name)
                )
        return self._release()

    def builtin_calls(self) -> list[tuple[str, str, str]]:
        """``(call_id, tool_name, raw_arguments)`` per runnable built-in call;
        a name the model never finished is hidden but never run."""
        return [
            (call.id or f"call_{uuid.uuid4().hex[:24]}", call.name, call.arguments)
            for _, call in sorted(self._calls.items())
            if self._config.kind_for_name(call.name) is not None
        ]

    def has_client_calls(self) -> bool:
        return any(call.is_builtin is False for call in self._calls.values())

    def _call(self, delta: dict[str, Any]) -> _StreamedCall:
        return self._calls.setdefault(delta.get("index", 0), _StreamedCall())

    def _release(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        visible: list[dict[str, Any]] = []
        internal: list[dict[str, Any]] = []
        for index, call in sorted(self._calls.items()):
            if call.is_builtin is None:
                break
            if not call.is_builtin:
                visible.extend(
                    self._renumber(index, call, frame) for frame in call.frames
                )
                internal.extend(call.internal)
            call.frames = []
            call.internal = []
        return visible, internal or None

    def _renumber(
        self, index: int, call: _StreamedCall, delta: dict[str, Any]
    ) -> dict[str, Any]:
        if index not in self._client_indices:
            self._client_indices[index] = len(self._client_indices)
        position = self._client_indices[index]
        renumbered = {**delta, "index": position}
        if delta.get("id") and self._visible_call_id is not None:
            renumbered["id"] = self._visible_call_id(position, call.name)
        return renumbered


def _replayable_arguments(raw_arguments: str) -> str:
    """``raw_arguments`` if a chat template can render it, else an empty object.

    The renderers reject arguments that are not a JSON object; replaying those
    would fail the next turn instead of letting the model read the tool error.
    """
    try:
        parse_tool_arguments(raw_arguments)
    except Exception:
        return "{}"
    return raw_arguments or "{}"


def append_web_tool_turn(
    messages: list[Any],
    *,
    content: str | None,
    reasoning_content: str | None,
    builtin_calls: list[tuple[str, str, str]],
    executions: list[WebToolExecution],
) -> None:
    """Append the assistant + tool messages the next turn renders.

    ``reasoning_content`` is replayed as given: an empty string is what a
    preserved-reasoning template (Kimi-K2) requires back as a string.
    """
    messages.append(
        ChatCompletionMessageGenericParam(
            role="assistant",
            content=content or None,
            reasoning_content=reasoning_content,
            tool_calls=[
                ToolCall(
                    id=call_id,
                    type="function",
                    function=FunctionResponse(
                        name=name, arguments=_replayable_arguments(arguments)
                    ),
                )
                for call_id, name, arguments in builtin_calls
            ],
        )
    )
    for execution in executions:
        messages.append(
            ChatCompletionMessageGenericParam(
                role="tool",
                tool_call_id=execution.call_id,
                content=execution.formatted_output,
            )
        )


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _format_search_output(query: str, results: list[dict[str, Any]]) -> str:
    if not results:
        return f"Search results for: {query}\nNo results found."
    lines = [f"Search results for: {query}"]
    for position, item in enumerate(results, start=1):
        highlights = [str(h) for h in item.get("highlights") or [] if h]
        snippet = "\n".join(highlights) or str(
            item.get("summary") or item.get("text") or ""
        )
        lines.append(f"\n[{position}] {item.get('title') or '(untitled)'}")
        if item.get("url"):
            lines.append(f"URL: {item['url']}")
        if snippet:
            lines.append(f"Snippet: {_truncate(snippet, MAX_SNIPPET_CHARS)}")
    return "\n".join(lines)


def _format_fetch_output(url: str, page: dict[str, Any]) -> str:
    final_url = page.get("final_url") or page.get("url") or url
    text = page["text"]
    return f"Page: {page.get('title') or '(untitled)'}\nURL: {final_url}\n\n{text}"


def parse_tool_arguments(raw_arguments: str) -> dict[str, Any]:
    stripped = raw_arguments.strip()
    if not stripped:
        return {}
    parsed = meteorjson.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed


def _exception_message(exc: BaseException) -> str:
    """TimeoutError and friends stringify to ``""``."""
    return str(exc) or type(exc).__name__


def _backend_error_code(exc: BaseException) -> str:
    status_code = exc.status_code if isinstance(exc, SearchClientError) else None
    return _status_error_code(status_code) or "unavailable"


def _status_error_code(status_code: Any) -> str | None:
    """The Anthropic error code a provider HTTP status maps to, None without one."""
    if status_code is None:
        return None
    return "too_many_requests" if status_code == 429 else "unavailable"


def _failed(call_id: str, message: str, error_code: str) -> WebToolExecution:
    return WebToolExecution(
        call_id=call_id,
        formatted_output=message,
        error=message,
        error_code=error_code,
    )


def _failed_backend_call(
    call_id: str, tool: str, exc: BaseException
) -> WebToolExecution:
    """An error body quotes the request, and a page URL can carry a signed
    query, so only the exception type and status reach the log."""
    detail = type(exc).__name__
    if isinstance(exc, SearchClientError) and exc.status_code:
        detail = f"{detail} (HTTP {exc.status_code})"
    logger.warning("Web tool call %s (%s) failed: %s", call_id, tool, detail)
    return _failed(
        call_id, f"{tool} failed: {_exception_message(exc)}", _backend_error_code(exc)
    )


async def _execute_search(
    backend: SearchClient, call_id: str, args: dict[str, Any], config: WebToolConfig
) -> WebToolExecution:
    query = str(args.get("query") or "").strip()
    if not query:
        return _failed(
            call_id,
            "web_search requires a non-empty 'query' argument.",
            "invalid_tool_input",
        )
    allowed_domains, blocked_domains = config.domains_for("search")
    try:
        data = await backend.search(
            query,
            num_results=config.num_results,
            domains=allowed_domains,
            exclude_domains=blocked_domains,
            location=config.location,
        )
    except Exception as exc:
        return _failed_backend_call(call_id, "web_search", exc)

    results = list(data.get("results") or [])
    if allowed_domains or blocked_domains:
        results = [
            result
            for result in results
            if _check_url_policy(
                str(result.get("url") or ""), allowed_domains, blocked_domains
            )
            is None
        ]
    return WebToolExecution(
        call_id=call_id,
        formatted_output=_format_search_output(query, results),
        results=results,
    )


async def _execute_fetch(
    backend: SearchClient, call_id: str, args: dict[str, Any], config: WebToolConfig
) -> WebToolExecution:
    url = str(args.get("url") or "").strip()
    if not url:
        return _failed(
            call_id,
            "web_fetch requires a non-empty 'url' argument.",
            "invalid_tool_input",
        )
    allowed_domains, blocked_domains = config.domains_for("fetch")
    policy_error = _check_url_policy(url, allowed_domains, blocked_domains)
    if policy_error:
        return _failed(call_id, policy_error, "url_not_allowed")
    try:
        data = await backend.contents([url])
    except Exception as exc:
        return _failed_backend_call(call_id, "web_fetch", exc)

    results = list(data.get("results") or [])
    page = dict(results[0]) if results else {}
    redirect_error = _check_url_policy(
        str(page.get("final_url") or page.get("url") or url),
        allowed_domains,
        blocked_domains,
    )
    if redirect_error:
        return _failed(call_id, redirect_error, "url_not_allowed")
    # a page the backend could not read carries ``error`` and no text; the
    # value may be an empty string, which is still a failure
    page_error = page.get("error")
    if page_error is not None:
        return _failed(
            call_id,
            f"web_fetch failed: {page_error or 'unknown error'}",
            # a status is the provider's own failure, not an unreachable page
            _status_error_code(page.get("status_code")) or "url_not_accessible",
        )
    text = str(page.get("text") or "")
    if not text.strip():
        return _failed(
            call_id, "web_fetch returned no page contents.", "url_not_accessible"
        )
    page["text"] = _truncate(text, config.max_fetch_chars)
    return WebToolExecution(
        call_id=call_id,
        formatted_output=_format_fetch_output(url, page),
        results=[page],
    )


def refused_web_call(call_id: str) -> WebToolExecution:
    return _failed(call_id, "The server did not run this web tool call.", "unavailable")


async def execute_web_tool_calls(
    backend: SearchClient,
    calls: list[tuple[str, str, str]],
    config: WebToolConfig,
    *,
    budget: WebToolBudget | None = None,
) -> list[WebToolExecution]:
    """Run built-in web calls concurrently, refusing the ones over budget."""

    async def run(call_id: str, tool_name: str, raw_arguments: str) -> WebToolExecution:
        try:
            args = parse_tool_arguments(raw_arguments)
        except Exception as exc:
            return _failed(
                call_id,
                f"Invalid tool arguments for {tool_name}: {_exception_message(exc)}",
                "invalid_tool_input",
            )
        if config.kind_for_name(tool_name) == "search":
            return await _execute_search(backend, call_id, args, config)
        return await _execute_fetch(backend, call_id, args, config)

    results: list[WebToolExecution | None] = [None] * len(calls)
    runnable: list[tuple[int, str, str, str]] = []
    limit = budget.turn_limit(len(calls)) if budget is not None else len(calls)
    for position, (call_id, tool_name, raw_arguments) in enumerate(calls):
        kind = config.kind_for_name(tool_name)
        if kind is None:
            raise ValueError(f"Tool {tool_name!r} is not a built-in web tool")
        if position >= limit:
            results[position] = refused_web_call(call_id)
            continue
        limit_error = budget.limit_error(config, kind) if budget is not None else None
        if limit_error is not None:
            results[position] = _failed(call_id, limit_error, "max_uses_exceeded")
            continue
        if budget is not None:
            budget.consume(kind)
        runnable.append((position, call_id, tool_name, raw_arguments))

    executed = await asyncio.gather(*(run(*call[1:]) for call in runnable))
    for (position, *_), execution in zip(runnable, executed):
        results[position] = execution
    return [execution for execution in results if execution is not None]


# A URL as an answer writes one: markdown brackets, double quotes, backticks
# and the parentheses around a link end it, while a pair balanced inside the
# URL stays part of it (``/report(2)``, Wikipedia's ``(disambiguation)``), so a
# result is cited by its whole URL and not as the prefix of a deeper page the
# answer links instead. An apostrophe is valid in a path (``King's_College``);
# a wrapping single quote is stripped with sentence punctuation after the match.
# A trailing English possessive (``page's``) is not part of the cited URL unless
# that longer spelling is itself a returned source (``McDonald's``).
_URL_CHAR = r"[^\s<>\"`\[\]()\\{}]"
_ANSWER_URL = re.compile(rf"https?://(?:{_URL_CHAR}|\({_URL_CHAR}*\))+")
_URL_TRAILING_PUNCTUATION = ".,;:!?'"


def build_url_citations(
    executions: list[WebToolExecution], answer: str
) -> list[dict[str, Any]]:
    """``url_citation`` annotations for the sources ``answer`` quotes by URL.

    An annotation names the span of the answer it belongs to, so a result the
    answer never spells out is not reported as a citation of text citing it.
    """
    spans: dict[str, tuple[int, int]] = {}
    for match in _ANSWER_URL.finditer(answer):
        url = match.group().rstrip(_URL_TRAILING_PUNCTUATION)
        if url and url not in spans:
            spans[url] = (match.start(), match.start() + len(url))
    titles: dict[str, str] = {}
    for execution in executions:
        if execution.error:
            continue
        for item in execution.results:
            url = item.get("final_url") or item.get("url")
            if url and url not in titles:
                titles[url] = item.get("title") or url
    citations = []
    for url, title in titles.items():
        span = spans.get(url)
        if span is None:
            possessive = url + "'s"
            # ``McDonald's`` is a source of its own; ``page's ranking`` is not.
            if possessive in spans and possessive not in titles:
                start, _ = spans[possessive]
                span = (start, start + len(url))
        if span is None:
            continue
        citations.append(
            {
                "type": "url_citation",
                "url_citation": {
                    "url": url,
                    "title": title,
                    "start_index": span[0],
                    "end_index": span[1],
                },
            }
        )
    return sorted(citations, key=lambda c: c["url_citation"]["start_index"])
