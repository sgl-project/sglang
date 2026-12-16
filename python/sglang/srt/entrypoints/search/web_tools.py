# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic built-in web_search and web_fetch tools for SGLang entrypoints."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import uuid
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import meteorjson
import msgspec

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
DEFAULT_MAX_FETCH_CHARS = 12_000
DEFAULT_MAX_SNIPPET_CHARS = 1_000

_CONTEXT_SIZE_TO_NUM_RESULTS = {
    "low": 5,
    "medium": 10,
    "high": 20,
}

MISSING_BACKEND_ERROR = (
    "Built-in web search is not available on this server: set "
    "SGLANG_WEB_SEARCH_PROVIDER (or a provider API key) to enable it."
)

MISSING_TOOL_PARSER_ERROR = (
    "Built-in web_search requires --tool-call-parser to be configured on the "
    "SGLang server."
)


class WebToolConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Configuration for server-executed web_search and web_fetch tools."""

    enable_search: bool = False
    enable_fetch: bool = False
    search_tool_name: str = BUILTIN_WEB_SEARCH_NAME
    fetch_tool_name: str = BUILTIN_WEB_FETCH_NAME
    search_allowed_domains: list[str] | None = None
    search_blocked_domains: list[str] | None = None
    fetch_allowed_domains: list[str] | None = None
    fetch_blocked_domains: list[str] | None = None
    location: str | dict[str, Any] | None = None
    num_results: int | None = None
    max_fetch_chars: int = DEFAULT_MAX_FETCH_CHARS

    @property
    def effective_max_calls(self) -> int:
        return max(1, envs.SGLANG_WEB_SEARCH_MAX_CALLS.get())

    def kind_for_name(self, name: str | None) -> Literal["search", "fetch"] | None:
        if not name:
            return None
        if self.enable_search and name == self.search_tool_name:
            return "search"
        if self.enable_fetch and name == self.fetch_tool_name:
            return "fetch"
        return None

    def name_can_grow_into_builtin(self, partial_name: str) -> bool:
        """Can a streamed, still-incomplete tool name still become a built-in one?"""
        enabled = []
        if self.enable_search:
            enabled.append(self.search_tool_name)
        if self.enable_fetch:
            enabled.append(self.fetch_tool_name)
        return any(name.startswith(partial_name) for name in enabled)


class WebToolBudget(msgspec.Struct):
    """Per-request counter capping server-executed web tool calls."""

    total_used: int = 0

    def limit_error(self, config: WebToolConfig) -> str | None:
        if self.exhausted(config):
            return (
                f"Maximum web tool call limit ({config.effective_max_calls}) exceeded."
            )
        return None

    def consume(self) -> None:
        self.total_used += 1

    def exhausted(self, config: WebToolConfig) -> bool:
        return self.total_used >= config.effective_max_calls


class WebToolExecution(msgspec.Struct, frozen=True, kw_only=True):
    """Outcome of one server-executed web_search or web_fetch call."""

    call_id: str
    kind: Literal["search", "fetch"]
    tool_name: str
    arguments: dict[str, Any]
    formatted_output: str
    query: str | None = None
    url: str | None = None
    results: list[dict[str, Any]] = []
    error: str | None = None
    error_code: str | None = None
    status_code: int | None = None


class WebToolSession(msgspec.Struct, frozen=True, kw_only=True):
    """Built-in web tool state a chat request carries from routing to execution."""

    config: WebToolConfig
    user_tools: list[Tool]
    builtin_tools: list[Tool]
    # The caller's own stream_options.include_usage: internal turns always ask
    # for usage so the token budget can be tracked, the caller may not have.
    client_include_usage: bool
    continuous_usage_stats: bool = False

    @property
    def client_tool_names(self) -> set[str]:
        return {tool.function.name for tool in self.user_tools}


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


def _allowlist_exhausted(
    allowed_domains: list[str] | None, blocked_domains: list[str] | None
) -> bool:
    if not allowed_domains or not blocked_domains:
        return False
    return all(
        any(_domain_matches(d, b) for b in blocked_domains) for d in allowed_domains
    )


def _names_a_public_address(host: str) -> bool:
    """Whether a host is safe to hand a fetch backend.

    Only an IP literal can be judged here; a name resolves on the backend's
    network, not ours, so a name is left to the backend.
    """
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
        # .hostname and .port each re-parse the netloc, so each raises on its own.
        # A trailing dot is the same host, and hides an IP literal from
        # ipaddress.ip_address: "127.0.0.1." must not read as a public name.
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
    if not _names_a_public_address(host):
        return f"URL {url!r} must name a public host."
    if allowed_domains and not any(_domain_matches(host, d) for d in allowed_domains):
        return f"URL {url!r} is not in allowed_domains."
    if blocked_domains and any(_domain_matches(host, d) for d in blocked_domains):
        return f"URL {url!r} is blocked by blocked_domains."
    return None


def collect_existing_tool_names(request: ChatCompletionRequest) -> set[str]:
    """Collect declared tool names from both top-level and message-scoped tools."""
    names = {tool.function.name for tool in request.tools or []}
    for msg in request.messages:
        if isinstance(msg, ChatCompletionMessageGenericParam):
            names.update(tool.function.name for tool in msg.tools or [])
    return names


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
    # Entries pass through unnormalized: an allowlist of junk matches no host
    # and blocks everything, the safe reading of a malformed filter.
    allowed = web_search_options.allowed_domains or None
    blocked = web_search_options.blocked_domains or None
    taken = set(existing_names)
    search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
    taken.add(search_name)
    fetch_name = _pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken)
    return WebToolConfig(
        enable_search=True,
        enable_fetch=True,
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        search_allowed_domains=allowed,
        search_blocked_domains=blocked,
        fetch_allowed_domains=allowed,
        fetch_blocked_domains=blocked,
        location=location,
        num_results=_CONTEXT_SIZE_TO_NUM_RESULTS.get(
            web_search_options.search_context_size
        ),
    )


def build_builtin_chat_tools(config: WebToolConfig) -> list[Tool]:
    """Synthesize OpenAI-format Tool schemas for enabled built-in web tools."""
    tools: list[Tool] = []
    if config.enable_search:
        tools.append(
            Tool(
                type="function",
                function=Function(
                    name=config.search_tool_name,
                    description=(
                        "Search the live web and return ranked titles, URLs, "
                        "and text snippets."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The web search query.",
                            }
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
            )
        )
    if config.enable_fetch:
        tools.append(
            Tool(
                type="function",
                function=Function(
                    name=config.fetch_tool_name,
                    description=(
                        "Fetch and read the text contents of a web page by URL."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The full http(s) URL to fetch.",
                            }
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                ),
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
    for tc in tool_calls:
        if config.kind_for_name(tc.function.name):
            builtin_calls.append(tc)
        else:
            client_calls.append(tc)
    return builtin_calls, client_calls


class WebToolCallStreamFilter:
    """Split a turn's streamed tool-call deltas into client and built-in calls.

    A tool name arrives in pieces, so a delta is held back until the name it
    accumulates can no longer grow into a built-in one (or its arguments start,
    which ends the name). Classifying on the first piece would leak ``"web_"``
    into the client stream and still run the call server-side. Frames are
    released in source order, so a later call never overtakes an earlier one
    whose name is still growing, and the caller sees its own calls numbered
    from 0 with the built-in ones between them removed.
    """

    def __init__(self, config: WebToolConfig, client_tool_names: set[str]):
        self._config = config
        self._client_tool_names = client_tool_names
        self._calls: dict[int, dict[str, Any]] = {}
        self._held_frames: dict[int, list[dict[str, Any]]] = {}
        self._is_builtin: dict[int, bool] = {}
        self._client_indices: dict[int, int] = {}

    def feed(self, tool_call_deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Accumulate one chunk's deltas, returning the client-visible frames."""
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
            if index not in self._is_builtin and (
                function.get("arguments")
                or not self._config.name_can_grow_into_builtin(call["name"])
            ):
                self._is_builtin[index] = (
                    self._config.kind_for_name(call["name"]) is not None
                )
        return self._release()

    def flush(self) -> list[dict[str, Any]]:
        """Release calls whose name no argument delta ever closed.

        A name the caller never declared and that is still a prefix of a
        built-in one is an unfinished internal call, not a client call: it is
        dropped rather than streamed out truncated.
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
        """``(call_id, tool_name, raw_arguments)`` for every runnable built-in call.

        A name the model never finished is hidden like a built-in one but is
        not one: running it would raise instead of answering, so it is dropped.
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

    def _release(self) -> list[dict[str, Any]]:
        """Emit held frames up to the first call whose kind is still unknown."""
        visible: list[dict[str, Any]] = []
        for index in sorted(self._calls):
            if index not in self._is_builtin:
                break
            held = self._held_frames.pop(index, [])
            if not self._is_builtin[index]:
                visible.extend(self._renumber(index, delta) for delta in held)
        return visible

    def _renumber(self, index: int, delta: dict[str, Any]) -> dict[str, Any]:
        if index not in self._client_indices:
            self._client_indices[index] = len(self._client_indices)
        visible = dict(delta)
        visible["index"] = self._client_indices[index]
        return visible


def append_web_tool_turn(
    messages: list[Any],
    *,
    content: str | None,
    reasoning_content: str | None,
    builtin_calls: list[tuple[str, str, str]],
    executions: list[WebToolExecution],
) -> None:
    """Append validated assistant + tool turn messages for subsequent chat turns."""
    messages.append(
        ChatCompletionMessageGenericParam(
            role="assistant",
            content=content or None,
            reasoning_content=reasoning_content or None,
            tool_calls=[
                ToolCall(
                    id=call_id,
                    type="function",
                    function=FunctionResponse(name=name, arguments=args_str),
                )
                for call_id, name, args_str in builtin_calls
            ],
        )
    )
    for ex in executions:
        messages.append(
            ChatCompletionMessageGenericParam(
                role="tool",
                tool_call_id=ex.call_id,
                content=ex.formatted_output,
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
    for field_name in ("snippet", "summary", "text"):
        val = result.get(field_name)
        if val:
            return str(val)
    return ""


def _format_search_output(query: str, results: list[dict[str, Any]]) -> str:
    lines = [f"Search results for: {query}"]
    if not results:
        lines.append("No results found.")
        return "\n".join(lines)
    for idx, item in enumerate(results, start=1):
        title = item.get("title") or "(untitled)"
        url = item.get("url") or ""
        snippet = _truncate(_best_snippet(item), DEFAULT_MAX_SNIPPET_CHARS)
        lines.append(f"\n[{idx}] {title}")
        if url:
            lines.append(f"URL: {url}")
        if snippet:
            lines.append(f"Snippet: {snippet}")
    return "\n".join(lines)


def _format_fetch_output(
    url: str, page: dict[str, Any] | None, *, max_chars: int
) -> str:
    if not page:
        return f"No page contents returned for {url}."
    title = page.get("title") or "(untitled)"
    final_url = page.get("final_url") or page.get("url") or url
    text = _truncate(str(page.get("text") or ""), max_chars)
    return f"Page: {title}\nURL: {final_url}\n\n{text}"


def parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        raw = raw_args.strip()
        if not raw:
            return {}
        parsed = meteorjson.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return parsed
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def _exception_message(exc: BaseException) -> str:
    """A non-empty message; TimeoutError and friends stringify to ``""``."""
    return str(exc) or type(exc).__name__


def _failure_detail(exc: BaseException) -> str:
    """The kind of failure, with no vendor text.

    An error body quotes the request, and a page URL can carry credentials or
    a signed query, so neither belongs in a log line.
    """
    detail = type(exc).__name__
    if isinstance(exc, SearchClientError) and exc.status_code:
        detail = f"{detail} (HTTP {exc.status_code})"
    return detail


def _classify_backend_error(
    kind: Literal["search", "fetch"], exc: Exception
) -> tuple[str, int | None]:
    status_code = exc.status_code if isinstance(exc, SearchClientError) else None
    if status_code == 429:
        return "too_many_requests", status_code
    return ("unavailable" if kind == "search" else "url_not_accessible"), status_code


async def _execute_search(
    backend: SearchClient,
    *,
    call_id: str,
    tool_name: str,
    args: dict[str, Any],
    config: WebToolConfig,
) -> WebToolExecution:
    query = str(args.get("query") or "").strip()
    if not query:
        err = "web_search requires a non-empty 'query' argument."
        return WebToolExecution(
            call_id=call_id,
            kind="search",
            tool_name=tool_name,
            arguments=args,
            formatted_output=err,
            query="",
            error=err,
            error_code="invalid_arguments",
        )
    if _allowlist_exhausted(
        config.search_allowed_domains, config.search_blocked_domains
    ):
        return WebToolExecution(
            call_id=call_id,
            kind="search",
            tool_name=tool_name,
            arguments={"query": query},
            formatted_output=_format_search_output(query, []),
            query=query,
            results=[],
        )
    try:
        data = await backend.search(
            query,
            num_results=config.num_results,
            domains=config.search_allowed_domains,
            exclude_domains=config.search_blocked_domains,
            location=config.location,
        )
        raw_results = list(data.get("results") or [])
        if config.search_allowed_domains or config.search_blocked_domains:
            results = [
                r
                for r in raw_results
                if _check_url_policy(
                    str(r.get("url") or ""),
                    config.search_allowed_domains,
                    config.search_blocked_domains,
                )
                is None
            ]
        else:
            results = raw_results
        return WebToolExecution(
            call_id=call_id,
            kind="search",
            tool_name=tool_name,
            arguments={"query": query},
            formatted_output=_format_search_output(query, results),
            query=query,
            results=results,
        )
    except Exception as exc:
        err = f"web_search failed: {_exception_message(exc)}"
        error_code, status_code = _classify_backend_error("search", exc)
        logger.warning("Web search call %s failed: %s", call_id, _failure_detail(exc))
        return WebToolExecution(
            call_id=call_id,
            kind="search",
            tool_name=tool_name,
            arguments={"query": query},
            formatted_output=err,
            query=query,
            error=err,
            error_code=error_code,
            status_code=status_code,
        )


async def _execute_fetch(
    backend: SearchClient,
    *,
    call_id: str,
    tool_name: str,
    args: dict[str, Any],
    config: WebToolConfig,
) -> WebToolExecution:
    url = str(args.get("url") or "").strip()
    if not url:
        err = "web_fetch requires a non-empty 'url' argument."
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments=args,
            formatted_output=err,
            url="",
            error=err,
            error_code="invalid_arguments",
        )
    policy_err = _check_url_policy(
        url, config.fetch_allowed_domains, config.fetch_blocked_domains
    )
    if policy_err:
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=policy_err,
            url=url,
            error=policy_err,
            error_code="url_not_allowed",
        )
    try:
        data = await backend.contents([url])
        results = list(data.get("results") or [])
        page = dict(results[0]) if results else None
        if page is not None:
            final_url = str(page.get("final_url") or page.get("url") or url)
            final_err = _check_url_policy(
                final_url, config.fetch_allowed_domains, config.fetch_blocked_domains
            )
            if final_err:
                return WebToolExecution(
                    call_id=call_id,
                    kind="fetch",
                    tool_name=tool_name,
                    arguments={"url": url},
                    formatted_output=final_err,
                    url=url,
                    error=final_err,
                    error_code="url_not_allowed",
                )
            # A page the backend could not read carries ``error`` and no text.
            # The value may be an empty string, which is still a failure.
            page_error = page.get("error")
            if page_error is not None:
                message = str(page_error) or "Web fetch failed"
                return WebToolExecution(
                    call_id=call_id,
                    kind="fetch",
                    tool_name=tool_name,
                    arguments={"url": url},
                    formatted_output=f"web_fetch failed: {message}",
                    url=url,
                    error=message,
                    error_code="url_not_accessible",
                )
            if page.get("text"):
                page["text"] = _truncate(str(page["text"]), config.max_fetch_chars)
            results = [page]
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=_format_fetch_output(
                url, page, max_chars=config.max_fetch_chars
            ),
            url=url,
            results=results,
        )
    except Exception as exc:
        err = f"web_fetch failed: {_exception_message(exc)}"
        error_code, status_code = _classify_backend_error("fetch", exc)
        logger.warning("Web fetch call %s failed: %s", call_id, _failure_detail(exc))
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=err,
            url=url,
            error=err,
            error_code=error_code,
            status_code=status_code,
        )


async def execute_web_tool_call(
    backend: SearchClient,
    *,
    call_id: str,
    tool_name: str,
    raw_arguments: str | dict[str, Any] | None,
    config: WebToolConfig,
) -> WebToolExecution:
    """Execute one built-in ``web_search`` or ``web_fetch`` call against ``backend``."""
    kind = config.kind_for_name(tool_name)
    if kind is None:
        raise ValueError(f"Tool {tool_name!r} is not an enabled built-in web tool")

    try:
        args = parse_tool_arguments(raw_arguments)
    except Exception as exc:
        err = f"Invalid tool arguments for {tool_name}: {_exception_message(exc)}"
        return WebToolExecution(
            call_id=call_id,
            kind=kind,
            tool_name=tool_name,
            arguments={},
            formatted_output=err,
            error=err,
            error_code="invalid_arguments",
        )

    if kind == "search":
        return await _execute_search(
            backend, call_id=call_id, tool_name=tool_name, args=args, config=config
        )
    return await _execute_fetch(
        backend, call_id=call_id, tool_name=tool_name, args=args, config=config
    )


async def execute_web_tool_calls(
    backend: SearchClient,
    calls: list[tuple[str, str, str | dict[str, Any] | None]],
    config: WebToolConfig,
    *,
    budget: WebToolBudget | None = None,
) -> list[WebToolExecution]:
    """Execute one or more built-in web calls concurrently, enforcing call budgets."""
    pending_slots: list[tuple[int, str, str, str | dict[str, Any] | None]] = []
    results: list[WebToolExecution | None] = [None] * len(calls)

    for idx, (call_id, tool_name, raw_args) in enumerate(calls):
        kind = config.kind_for_name(tool_name)
        if kind is None:
            raise ValueError(f"Tool {tool_name!r} is not an enabled built-in web tool")
        if budget is not None:
            limit_err = budget.limit_error(config)
            if limit_err is not None:
                results[idx] = WebToolExecution(
                    call_id=call_id,
                    kind=kind,
                    tool_name=tool_name,
                    arguments={},
                    formatted_output=limit_err,
                    error=limit_err,
                    error_code="max_uses_exceeded",
                )
                continue
            budget.consume()
        pending_slots.append((idx, call_id, tool_name, raw_args))

    if pending_slots:
        executed = await asyncio.gather(
            *(
                execute_web_tool_call(
                    backend,
                    call_id=call_id,
                    tool_name=tool_name,
                    raw_arguments=raw_args,
                    config=config,
                )
                for _, call_id, tool_name, raw_args in pending_slots
            )
        )
        for (idx, _, _, _), ex in zip(pending_slots, executed):
            results[idx] = ex

    return [r for r in results if r is not None]


def build_url_citations(executions: list[WebToolExecution]) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions ``url_citation`` annotations from executions."""
    seen: set[str] = set()
    citations: list[dict[str, Any]] = []
    for ex in executions:
        if ex.error:
            continue
        for item in ex.results:
            url = item.get("final_url") or item.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            citations.append(
                {
                    "type": "url_citation",
                    "url_citation": {
                        "url": url,
                        "title": item.get("title") or url,
                    },
                }
            )
    return citations
