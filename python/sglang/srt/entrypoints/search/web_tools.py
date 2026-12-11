# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic built-in web_search and web_fetch tools for SGLang entrypoints."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import orjson
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    Function,
    FunctionResponse,
    Tool,
    ToolCall,
)
from sglang.srt.entrypoints.search.base import SearchClientError
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.entrypoints.search.base import SearchClient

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
    "Built-in web search is not available on this server "
    "(disabled via SGLANG_WEB_SEARCH_PROVIDER, or replaced by --tool-server)."
)

MISSING_TOOL_PARSER_ERROR = (
    "Native web_search for non-GPT-OSS models requires --tool-call-parser to "
    "be configured on the SGLang server."
)


@dataclass
class WebToolConfig:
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
    max_search_uses: int | None = None
    max_fetch_uses: int | None = None
    max_total_calls: int | None = None
    max_fetch_chars: int = DEFAULT_MAX_FETCH_CHARS

    @property
    def effective_max_calls(self) -> int:
        env_cap = max(1, envs.SGLANG_WEB_SEARCH_MAX_CALLS.get())
        if self.max_total_calls is not None and self.max_total_calls > 0:
            return min(self.max_total_calls, env_cap)
        return env_cap

    @property
    def max_turns(self) -> int:
        return self.effective_max_calls

    def kind_for_name(self, name: str | None) -> Literal["search", "fetch"] | None:
        if not name:
            return None
        if self.enable_search and name == self.search_tool_name:
            return "search"
        if self.enable_fetch and name == self.fetch_tool_name:
            return "fetch"
        return None

    @staticmethod
    def pick_non_colliding_names(existing_names: set[str]) -> tuple[str, str]:
        taken = set(existing_names)
        search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
        taken.add(search_name)
        fetch_name = _pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken)
        return search_name, fetch_name


@dataclass
class WebToolBudget:
    """Per-request call counter enforcing total and per-kind web tool limits."""

    total_used: int = 0
    search_used: int = 0
    fetch_used: int = 0

    def limit_error(
        self, kind: Literal["search", "fetch"], config: WebToolConfig
    ) -> str | None:
        if self.total_used >= config.effective_max_calls:
            return (
                f"Maximum web tool call limit ({config.effective_max_calls}) exceeded."
            )
        if (
            kind == "search"
            and config.max_search_uses is not None
            and self.search_used >= config.max_search_uses
        ):
            return f"Maximum web_search uses ({config.max_search_uses}) exceeded."
        if (
            kind == "fetch"
            and config.max_fetch_uses is not None
            and self.fetch_used >= config.max_fetch_uses
        ):
            return f"Maximum web_fetch uses ({config.max_fetch_uses}) exceeded."
        return None

    def consume(self, kind: Literal["search", "fetch"]) -> None:
        self.total_used += 1
        if kind == "search":
            self.search_used += 1
        else:
            self.fetch_used += 1

    def exhausted(self, config: WebToolConfig) -> bool:
        if self.total_used >= config.effective_max_calls:
            return True
        search_open = (
            config.enable_search and self.limit_error("search", config) is None
        )
        fetch_open = config.enable_fetch and self.limit_error("fetch", config) is None
        return not (search_open or fetch_open)


@dataclass
class WebToolExecution:
    """Outcome of one server-executed web_search or web_fetch call."""

    call_id: str
    kind: Literal["search", "fetch"]
    tool_name: str
    arguments: dict[str, Any]
    formatted_output: str
    query: str | None = None
    url: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    status_code: int | None = None


def _pick_non_colliding_name(preferred: str, taken_names: set[str]) -> str:
    if preferred not in taken_names:
        return preferred
    candidate = f"__sglang_{preferred}"
    suffix = 1
    while candidate in taken_names:
        suffix += 1
        candidate = f"__sglang_{preferred}_{suffix}"
    return candidate


def _num_results_from_context_size(context_size: Any) -> int | None:
    if isinstance(context_size, str):
        return _CONTEXT_SIZE_TO_NUM_RESULTS.get(context_size.strip().lower())
    return None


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


def _check_url_policy(
    url: str,
    allowed_domains: list[str] | None,
    blocked_domains: list[str] | None,
) -> str | None:
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return f"URL {url!r} must be a valid http(s) URL."
    if allowed_domains and not any(_domain_matches(host, d) for d in allowed_domains):
        return f"URL {url!r} is not in allowed_domains."
    if blocked_domains and any(_domain_matches(host, d) for d in blocked_domains):
        return f"URL {url!r} is blocked by blocked_domains."
    return None


def collect_existing_tool_names(request: Any) -> set[str]:
    """Collect declared tool names from both top-level and message-scoped tools."""
    names: set[str] = set()
    for tool in getattr(request, "tools", None) or []:
        fn = getattr(tool, "function", None)
        if fn is not None and getattr(fn, "name", None):
            names.add(fn.name)
    for msg in getattr(request, "messages", None) or []:
        msg_tools = (
            msg.get("tools") if isinstance(msg, dict) else getattr(msg, "tools", None)
        )
        for tool in msg_tools or []:
            fn = (
                tool.get("function")
                if isinstance(tool, dict)
                else getattr(tool, "function", None)
            )
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            if name:
                names.add(name)
    return names


def extract_responses_web_tool_config(
    tools: list[Any],
    existing_names: set[str],
    *,
    max_tool_calls: int | None = None,
) -> WebToolConfig | None:
    """Build a WebToolConfig from Responses API ``tools`` declarations."""
    enable_search = False
    enable_fetch = False
    search_allowed: list[str] = []
    fetch_allowed: list[str] = []
    location: str | dict[str, Any] | None = None
    num_results: int | None = None

    for tool in tools or []:
        t_type = getattr(tool, "type", None)
        if t_type not in ("web_search", "web_search_preview", "web_fetch"):
            continue
        raw = tool.model_dump(exclude_none=True)
        filters = raw.get("filters")
        domains = (
            [d for d in (filters.get("allowed_domains") or []) if isinstance(d, str)]
            if isinstance(filters, dict)
            else []
        )
        if t_type in ("web_search", "web_search_preview"):
            enable_search = True
            enable_fetch = True
            for d in domains:
                if d not in search_allowed:
                    search_allowed.append(d)
                if d not in fetch_allowed:
                    fetch_allowed.append(d)
        elif t_type == "web_fetch":
            enable_fetch = True
            for d in domains:
                if d not in fetch_allowed:
                    fetch_allowed.append(d)

        if raw.get("user_location") is not None and location is None:
            location = raw["user_location"]
        if num_results is None:
            num_results = _num_results_from_context_size(raw.get("search_context_size"))

    if not (enable_search or enable_fetch):
        return None

    search_name, fetch_name = WebToolConfig.pick_non_colliding_names(existing_names)
    return WebToolConfig(
        enable_search=enable_search,
        enable_fetch=enable_fetch,
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        search_allowed_domains=search_allowed or None,
        fetch_allowed_domains=fetch_allowed or None,
        location=location,
        num_results=num_results,
        max_total_calls=max_tool_calls,
    )


def extract_chat_web_tool_config(
    web_search_options: Any,
    existing_names: set[str],
) -> WebToolConfig | None:
    """Build a WebToolConfig from Chat Completions ``web_search_options``."""
    if web_search_options is None:
        return None
    raw = (
        web_search_options.model_dump(exclude_none=True)
        if hasattr(web_search_options, "model_dump")
        else dict(web_search_options)
    )
    user_location = raw.get("user_location")
    location = None
    if isinstance(user_location, dict):
        if isinstance(user_location.get("approximate"), dict):
            location = user_location["approximate"]
        else:
            location = user_location
    allowed = [d for d in (raw.get("allowed_domains") or []) if isinstance(d, str)]
    blocked = [d for d in (raw.get("blocked_domains") or []) if isinstance(d, str)]
    search_name, fetch_name = WebToolConfig.pick_non_colliding_names(existing_names)
    return WebToolConfig(
        enable_search=True,
        enable_fetch=True,
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        search_allowed_domains=allowed or None,
        search_blocked_domains=blocked or None,
        fetch_allowed_domains=allowed or None,
        fetch_blocked_domains=blocked or None,
        location=location,
        num_results=_num_results_from_context_size(raw.get("search_context_size")),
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
        parsed = orjson.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return parsed
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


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
        err = f"web_search failed: {exc}"
        error_code, status_code = _classify_backend_error("search", exc)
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
            if page.get("text"):
                page["text"] = _truncate(str(page["text"]), config.max_fetch_chars)
            results = [page]
        err = None
        error_code = None
        if page and page.get("status") == "error":
            err = str(page.get("text") or "Page could not be fetched.")
            error_code = "url_not_accessible"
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
            error=err,
            error_code=error_code,
        )
    except Exception as exc:
        err = f"web_fetch failed: {exc}"
        error_code, status_code = _classify_backend_error("fetch", exc)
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
        err = f"Invalid tool arguments for {tool_name}: {exc}"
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
            limit_err = budget.limit_error(kind, config)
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
            budget.consume(kind)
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
