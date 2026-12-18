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
    # A web_fetch tool declared beside web_search carries its own allowlist,
    # which web_search must not widen; blocked_domains covers both tools.
    fetch_allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    location: str | dict[str, Any] | None = None
    num_results: int | None = None
    # Responses ``max_tool_calls``; None takes the server-wide cap, and 0
    # allows no built-in call at all.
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

    def allowed_domains_for(self, kind: Literal["search", "fetch"]) -> list[str] | None:
        """A fetch takes its own allowlist only when the request set one; a
        config that names just ``allowed_domains`` still restricts both tools."""
        if kind == "fetch" and self.fetch_allowed_domains is not None:
            return self.fetch_allowed_domains
        return self.allowed_domains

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


def _domain_matches(host: str, rule: str) -> bool:
    host = host.lower().strip().rstrip(".")
    rule = rule.lower().strip().lstrip(".").rstrip(".")
    if not host or not rule:
        return False
    return host == rule or host.endswith("." + rule)


def _is_public_host(host: str) -> bool:
    """A name resolves on the backend's network, so only an IP literal is judged."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return address.is_global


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
    if not _is_public_host(host):
        return f"URL {url!r} must name a public host."
    if allowed_domains and not any(_domain_matches(host, d) for d in allowed_domains):
        return f"URL {url!r} is not in allowed_domains."
    if blocked_domains and any(_domain_matches(host, d) for d in blocked_domains):
        return f"URL {url!r} is blocked by blocked_domains."
    return None


def collect_existing_tool_names(request: ChatCompletionRequest) -> set[str]:
    """Tool names the request already declares, top-level and message-scoped."""
    names = {tool.function.name for tool in request.tools or []}
    for message in request.messages:
        if isinstance(message, ChatCompletionMessageGenericParam):
            names.update(tool.function.name for tool in message.tools or [])
    return names


def _filter_allowed_domains(filters: Any) -> list[str]:
    """``filters.allowed_domains`` from a Responses tool declaration."""
    if not isinstance(filters, dict):
        return []
    return [d for d in (filters.get("allowed_domains") or []) if isinstance(d, str)]


def extract_responses_web_tool_config(
    tools: list[Any],
    existing_names: set[str],
    *,
    max_tool_calls: int | None = None,
) -> WebToolConfig | None:
    """Build a WebToolConfig from Responses API ``tools``, or None if it declares
    neither web tool. ``web_search`` also offers ``web_fetch``, so the model can
    open the pages it found; a declared ``web_fetch`` keeps its own allowlist."""
    wants_search = False
    fetch_declared = False
    search_domains: list[str] = []
    fetch_domains: list[str] = []
    location: str | dict[str, Any] | None = None
    num_results: int | None = None

    for tool in tools:
        if tool.type not in RESPONSES_WEB_TOOL_TYPES:
            continue
        extra = tool.model_extra or {}
        domains = _filter_allowed_domains(extra.get("filters"))
        if tool.type == "web_fetch":
            fetch_declared = True
            fetch_domains += [d for d in domains if d not in fetch_domains]
            continue
        wants_search = True
        search_domains += [d for d in domains if d not in search_domains]
        if location is None:
            location = extra.get("user_location")
        if num_results is None:
            num_results = _CONTEXT_SIZE_TO_NUM_RESULTS.get(
                extra.get("search_context_size")
            )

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
        fetch_allowed_domains=fetch_domains or None,
        location=location,
        num_results=num_results,
        max_tool_calls=max_tool_calls,
    )


def extract_chat_web_tool_config(
    web_search_options: WebSearchOptions,
    existing_names: set[str],
) -> WebToolConfig:
    """Build a WebToolConfig from Chat Completions ``web_search_options``."""
    user_location = web_search_options.user_location
    location: str | dict[str, Any] | None = None
    if isinstance(user_location, dict):
        approximate = user_location.get("approximate")
        location = approximate if isinstance(approximate, dict) else user_location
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
    blocked = [
        domain for tool in declared for domain in (tool.blocked_domains or []) if domain
    ]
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
        # a fetch without its own allowlist stays inside the search one
        fetch_allowed_domains=(fetch.allowed_domains if fetch else None) or None,
        blocked_domains=list(dict.fromkeys(blocked)) or None,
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


def _builtin_tool(
    name: str, description: str, argument: str, argument_doc: str
) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    argument: {"type": "string", "description": argument_doc}
                },
                "required": [argument],
                "additionalProperties": False,
            },
        ),
    )


def build_builtin_chat_tools(config: WebToolConfig) -> list[Tool]:
    """Synthesize OpenAI-format Tool schemas for the built-in web tools."""
    tools = []
    if config.search_tool_name is not None:
        tools.append(
            _builtin_tool(
                config.search_tool_name,
                "Search the live web and return ranked titles, URLs, and text snippets.",
                "query",
                "The web search query.",
            )
        )
    if config.fetch_tool_name is not None:
        tools.append(
            _builtin_tool(
                config.fetch_tool_name,
                "Fetch and read the text contents of a web page by URL.",
                "url",
                "The full http(s) URL to fetch.",
            )
        )
    return tools


def split_web_tool_calls(
    config: WebToolConfig,
    tool_calls: list[ToolCall],
) -> tuple[list[ToolCall], list[ToolCall]]:
    """Partition parsed ToolCall objects into (builtin_calls, client_calls)."""
    builtin_calls: list[ToolCall] = []
    client_calls: list[ToolCall] = []
    for call in tool_calls:
        if config.kind_for_name(call.function.name):
            builtin_calls.append(call)
        else:
            client_calls.append(call)
    return builtin_calls, client_calls


class WebToolCallStreamFilter:
    """Split a turn's streamed tool-call deltas into client and built-in calls.

    A tool name arrives in pieces, so a delta is held back until the name it
    accumulates can no longer grow into a built-in one. Frames are released in
    source order, and the caller's own calls are renumbered from 0 over the
    built-in ones removed between them.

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
        self._calls: dict[int, dict[str, Any]] = {}
        self._held_frames: dict[int, list[dict[str, Any]]] = {}
        self._held_internal: dict[int, list[dict[str, Any]]] = {}
        self._is_builtin: dict[int, bool] = {}
        self._client_indices: dict[int, int] = {}

    def feed(
        self,
        tool_call_deltas: list[dict[str, Any]],
        *,
        internal_content: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Accumulate one chunk's deltas, returning the client-visible frames.

        ``internal_content`` is the chunk's token provenance, which travels
        with the deltas it describes: a held-back opening carries it until the
        call it opened is released, and a hidden call takes it out of sight.
        """
        if internal_content and tool_call_deltas:
            # One chunk opens at most one call, so its tokens belong to the
            # first delta it carries.
            first_index = tool_call_deltas[0].get("index", 0)
            self._held_internal.setdefault(first_index, []).extend(internal_content)
        for delta in tool_call_deltas:
            index = delta.get("index", 0)
            call = self._calls.setdefault(
                index, {"id": None, "name": "", "arguments": ""}
            )
            if delta.get("id"):
                call["id"] = delta["id"]
            function = delta.get("function") or {}
            if function.get("name"):
                call["name"] += function["name"]
            if function.get("arguments"):
                call["arguments"] += function["arguments"]
            self._held_frames.setdefault(index, []).append(delta)
            # arguments end the name
            if index not in self._is_builtin and (
                function.get("arguments")
                or not self._config.name_can_grow_into_builtin(call["name"])
            ):
                self._is_builtin[index] = (
                    self._config.kind_for_name(call["name"]) is not None
                )
        return self._release()

    def flush(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Release calls no argument delta ever closed.

        An undeclared name that is still a prefix of a built-in one is an
        unfinished internal call, dropped rather than streamed out truncated.
        """
        for index, call in self._calls.items():
            if index in self._is_builtin:
                continue
            name = call["name"]
            self._is_builtin[index] = name not in self._client_tool_names and (
                not name or self._config.name_can_grow_into_builtin(name)
            )
        return self._release()

    def builtin_calls(self) -> list[tuple[str, str, str]]:
        """``(call_id, tool_name, raw_arguments)`` per runnable built-in call.

        A name the model never finished is hidden like a built-in one but
        running it would raise instead of answering, so it is dropped.
        """
        return [
            (
                self._calls[index]["id"] or f"call_{uuid.uuid4().hex[:24]}",
                self._calls[index]["name"],
                self._calls[index]["arguments"],
            )
            for index in sorted(self._calls)
            if self._config.kind_for_name(self._calls[index]["name"]) is not None
        ]

    def has_client_calls(self) -> bool:
        return any(not builtin for builtin in self._is_builtin.values())

    def _release(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        visible: list[dict[str, Any]] = []
        internal: list[dict[str, Any]] = []
        for index in sorted(self._calls):
            if index not in self._is_builtin:
                break
            held = self._held_frames.pop(index, [])
            held_internal = self._held_internal.pop(index, [])
            if not self._is_builtin[index]:
                visible.extend(self._renumber(index, delta) for delta in held)
                internal.extend(held_internal)
        return visible, internal or None

    def _renumber(self, index: int, delta: dict[str, Any]) -> dict[str, Any]:
        if index not in self._client_indices:
            self._client_indices[index] = len(self._client_indices)
        position = self._client_indices[index]
        renumbered = {**delta, "index": position}
        if delta.get("id") and self._visible_call_id is not None:
            renumbered["id"] = self._visible_call_id(
                position, self._calls[index]["name"]
            )
        return renumbered


def _replayable_arguments(raw_arguments: str) -> str:
    """``raw_arguments`` if a chat template can render it, else an empty object.

    A model may emit arguments that are not a JSON object, and the template
    renderers reject those; replaying them would fail the next turn instead of
    letting the model recover from the tool error it is about to read.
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
    preserved-reasoning template (Kimi-K2) requires, and None is what every
    other parser reports.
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


def _best_snippet(result: dict[str, Any]) -> str:
    highlights = result.get("highlights") or []
    if highlights:
        return "\n".join(str(h) for h in highlights if h)
    for field_name in ("summary", "text"):
        value = result.get(field_name)
        if value:
            return str(value)
    return ""


def _format_search_output(query: str, results: list[dict[str, Any]]) -> str:
    lines = [f"Search results for: {query}"]
    if not results:
        lines.append("No results found.")
        return "\n".join(lines)
    for position, item in enumerate(results, start=1):
        url = item.get("url") or ""
        snippet = _truncate(_best_snippet(item), MAX_SNIPPET_CHARS)
        lines.append(f"\n[{position}] {item.get('title') or '(untitled)'}")
        if url:
            lines.append(f"URL: {url}")
        if snippet:
            lines.append(f"Snippet: {snippet}")
    return "\n".join(lines)


def _format_fetch_output(url: str, page: dict[str, Any] | None) -> str:
    if not page:
        return f"No page contents returned for {url}."
    final_url = page.get("final_url") or page.get("url") or url
    text = _truncate(str(page.get("text") or ""), MAX_FETCH_CHARS)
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


def _failure_detail(exc: BaseException) -> str:
    """An error body quotes the request, and a page URL can carry a signed query."""
    detail = type(exc).__name__
    if isinstance(exc, SearchClientError) and exc.status_code:
        detail = f"{detail} (HTTP {exc.status_code})"
    return detail


def _backend_error_code(exc: BaseException) -> str:
    if isinstance(exc, SearchClientError) and exc.status_code == 429:
        return "too_many_requests"
    return "unavailable"


def _failed(call_id: str, message: str, error_code: str) -> WebToolExecution:
    return WebToolExecution(
        call_id=call_id,
        formatted_output=message,
        error=message,
        error_code=error_code,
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
    allowed_domains = config.allowed_domains_for("search")
    try:
        data = await backend.search(
            query,
            num_results=config.num_results,
            domains=allowed_domains,
            exclude_domains=config.blocked_domains,
            location=config.location,
        )
    except Exception as exc:
        logger.warning("Web search call %s failed: %s", call_id, _failure_detail(exc))
        return _failed(
            call_id,
            f"web_search failed: {_exception_message(exc)}",
            _backend_error_code(exc),
        )

    results = list(data.get("results") or [])
    if allowed_domains or config.blocked_domains:
        results = [
            result
            for result in results
            if _check_url_policy(
                str(result.get("url") or ""), allowed_domains, config.blocked_domains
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
    allowed_domains = config.allowed_domains_for("fetch")
    policy_error = _check_url_policy(url, allowed_domains, config.blocked_domains)
    if policy_error:
        return _failed(call_id, policy_error, "url_not_allowed")
    try:
        data = await backend.contents([url])
    except Exception as exc:
        logger.warning("Web fetch call %s failed: %s", call_id, _failure_detail(exc))
        return _failed(
            call_id,
            f"web_fetch failed: {_exception_message(exc)}",
            _backend_error_code(exc),
        )

    results = list(data.get("results") or [])
    page = dict(results[0]) if results else None
    if page is None:
        return WebToolExecution(
            call_id=call_id, formatted_output=_format_fetch_output(url, None)
        )
    redirect_error = _check_url_policy(
        str(page.get("final_url") or page.get("url") or url),
        allowed_domains,
        config.blocked_domains,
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
            "url_not_accessible",
        )
    if page.get("text"):
        page["text"] = _truncate(str(page["text"]), config.max_fetch_chars)
    return WebToolExecution(
        call_id=call_id,
        formatted_output=_format_fetch_output(url, page),
        results=[page],
    )


async def _execute_web_tool_call(
    backend: SearchClient,
    call_id: str,
    tool_name: str,
    raw_arguments: str,
    config: WebToolConfig,
) -> WebToolExecution:
    kind = config.kind_for_name(tool_name)
    try:
        args = parse_tool_arguments(raw_arguments)
    except Exception as exc:
        return _failed(
            call_id,
            f"Invalid tool arguments for {tool_name}: {_exception_message(exc)}",
            "invalid_tool_input",
        )
    if kind == "search":
        return await _execute_search(backend, call_id, args, config)
    return await _execute_fetch(backend, call_id, args, config)


async def execute_web_tool_calls(
    backend: SearchClient,
    calls: list[tuple[str, str, str]],
    config: WebToolConfig,
    *,
    budget: WebToolBudget | None = None,
) -> list[WebToolExecution]:
    """Run built-in web calls concurrently, refusing the ones over budget."""
    results: list[WebToolExecution | None] = [None] * len(calls)
    runnable: list[tuple[int, str, str, str]] = []
    for position, (call_id, tool_name, raw_arguments) in enumerate(calls):
        kind = config.kind_for_name(tool_name)
        if kind is None:
            raise ValueError(f"Tool {tool_name!r} is not a built-in web tool")
        limit_error = budget.limit_error(config, kind) if budget is not None else None
        if limit_error is not None:
            results[position] = _failed(call_id, limit_error, "max_uses_exceeded")
            continue
        if budget is not None:
            budget.consume(kind)
        runnable.append((position, call_id, tool_name, raw_arguments))

    executed = await asyncio.gather(
        *(
            _execute_web_tool_call(backend, call_id, tool_name, raw_arguments, config)
            for _, call_id, tool_name, raw_arguments in runnable
        )
    )
    for (position, _, _, _), execution in zip(runnable, executed):
        results[position] = execution
    return [execution for execution in results if execution is not None]


def build_url_citations(
    executions: list[WebToolExecution], answer: str
) -> list[dict[str, Any]]:
    """``url_citation`` annotations for the sources ``answer`` quotes by URL.

    An annotation names the span of the answer it belongs to, so a source the
    answer never spells out cannot become one: every result a search returned
    would otherwise be reported as a citation of text that never cites it.
    """
    titles: dict[str, str] = {}
    for execution in executions:
        if execution.error:
            continue
        for item in execution.results:
            url = item.get("final_url") or item.get("url")
            if url and url not in titles:
                titles[url] = item.get("title") or url
    spans = _answer_url_spans(answer)
    citations = [
        {
            "type": "url_citation",
            "url_citation": {
                "url": url,
                "title": title,
                "start_index": span[0],
                "end_index": span[1],
            },
        }
        for url, title in titles.items()
        if (span := spans.get(url)) is not None
    ]
    return sorted(citations, key=lambda c: c["url_citation"]["start_index"])


# A URL as an answer writes one: markdown brackets, quotes and the parentheses
# around a link end it, while a pair balanced inside the URL stays part of it
# (``/report(2)``, Wikipedia's ``(disambiguation)``), so a result is cited by
# its whole URL and not as the prefix of a deeper page the answer links instead.
_URL_CHAR = r"[^\s<>\"'`\[\]()\\{}]"
_ANSWER_URL = re.compile(rf"https?://(?:{_URL_CHAR}|\({_URL_CHAR}*\))+")
_URL_SENTENCE_PUNCTUATION = ".,;:!?"


def _answer_url_spans(answer: str) -> dict[str, tuple[int, int]]:
    """Where ``answer`` first spells out each complete URL it names."""
    spans: dict[str, tuple[int, int]] = {}
    for match in _ANSWER_URL.finditer(answer):
        url = match.group().rstrip(_URL_SENTENCE_PUNCTUATION)
        if url and url not in spans:
            spans[url] = (match.start(), match.start() + len(url))
    return spans
