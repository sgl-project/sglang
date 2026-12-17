# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import models as tokenizer_models
from tokenizers import pre_tokenizers
from transformers import PreTrainedTokenizerFast
from utils import make_serving

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionResponse,
    PromptTokensDetails,
    ToolCall,
    UsageInfo,
    WebSearchOptions,
)
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    normalize_assistant_tool_call_arguments,
)
from sglang.srt.entrypoints.search.base import SearchClientError
from sglang.srt.entrypoints.search.epochal_client import EpochalClient
from sglang.srt.entrypoints.search.web_tools import (
    WebToolBudget,
    WebToolCallStreamFilter,
    WebToolConfig,
    _check_url_policy,
    build_url_citations,
    execute_web_tool_calls,
    extract_chat_web_tool_config,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CLIENT_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object"}},
}

QWEN_TOOL_CALL_CHUNKS = (
    "Let me look it up.",
    "\n<tool_call>\n",
    '{"name": "web_search", ',
    '"arguments": {"query": "sglang"}}',
    "\n</tool_call>",
)
QWEN_TOOL_CALL_MARKUP = "".join(QWEN_TOOL_CALL_CHUNKS)

# Renders the three things a continuation turn needs: the tools the prompt
# advertises, an assistant turn's tool calls, and the results replayed to it.
_TOOL_REPLAY_TEMPLATE = (
    "{%- for tool in tools or [] %}<tool>{{ tool.function.name }}</tool>{% endfor %}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{%- for call in m.tool_calls or [] %}<call>{{ call.function.name }}</call>"
    "{% endfor %}{% endfor %}<|assistant|>"
)


def _replay_tokenizer():
    backend = BackendTokenizer(
        tokenizer_models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="<|end|>"
    )
    tokenizer.chat_template = _TOOL_REPLAY_TEMPLATE
    return tokenizer


@asynccontextmanager
async def mock_search_backend(*, redirect_fetch_to=None, fetch_status="success"):
    """An EpochalClient wired to a local server, plus the requests it saw."""
    seen: list[tuple[str, dict]] = []

    async def handle_search(request: web.Request):
        seen.append((request.path, await request.json()))
        return web.json_response(
            {
                "request_id": "req_search_1",
                "results": [
                    {
                        "title": "SGLang Docs",
                        "url": "https://docs.sglang.io/web-search",
                        "snippet": "Native web search works on all models.",
                    },
                    {
                        "title": "Blocked Domain",
                        "url": "https://blocked.example/secret",
                        "snippet": "Should be filtered out when disallowed.",
                    },
                ],
            }
        )

    async def handle_fetch(request: web.Request):
        body = await request.json()
        seen.append((request.path, body))
        if fetch_status == "error":
            return web.json_response(
                {
                    "request_id": "req_fetch_1",
                    "status": "error",
                    "page_error": {"message": "Forbidden", "http_status_code": 403},
                }
            )
        return web.json_response(
            {
                "request_id": "req_fetch_1",
                "status": "success",
                "url": body["url"],
                "final_url": redirect_fetch_to or body["url"],
                "title": "SGLang Docs",
                "content": "Full page body: built-in web_search and web_fetch.",
            }
        )

    app = web.Application()
    app.router.add_post("/v1/search", handle_search)
    app.router.add_post("/v1/fetch", handle_fetch)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    client = EpochalClient("test-key", base_url=f"http://127.0.0.1:{port}")
    try:
        yield client, seen
    finally:
        await client.close()
        await runner.cleanup()


async def run_web_tool(backend, tool_name, arguments, *, config=None, budget=None):
    executions = await execute_web_tool_calls(
        backend,
        [("c1", tool_name, json.dumps(arguments))],
        config or WebToolConfig(),
        budget=budget,
    )
    return executions[0]


def _sse(frame: dict) -> str:
    # StreamDelta always serializes reasoning_content, so every real child frame
    # carries the key, null when the step had nothing to report.
    delta = {"reasoning_content": None, **(frame.get("delta") or {})}
    choice = {
        "index": 0,
        "delta": delta,
        "logprobs": frame.get("logprobs"),
        "finish_reason": frame.get("finish_reason"),
    }
    # The K3 wire puts a turn's token ids on its own frames and the usage of an
    # interrupted turn on its end choice, with no usage chunk of its own.
    for key in ("internal_content", "usage"):
        if frame.get(f"choice_{key}") is not None:
            choice[key] = frame[f"choice_{key}"]
    payload = {
        "id": "child",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "x",
        "choices": [choice],
    }
    if frame.get("usage") is not None:
        payload["usage"] = frame["usage"]
    return f"data: {json.dumps(payload)}\n\n"


def _call_delta(index, name, *, call_id=None, arguments=None, role=False) -> dict:
    function = {"name": name}
    if arguments is not None:
        function["arguments"] = arguments
    delta = {"tool_calls": [{"index": index, "function": function}]}
    if call_id is not None:
        delta["tool_calls"][0].update(id=call_id, type="function")
    if role:
        delta["role"] = "assistant"
    return {"delta": delta}


def _search_call_frame(index: int = 0, name: str = "web_search") -> dict:
    return _call_delta(
        index, name, call_id=f"call_{name}", arguments='{"query":"sglang"}', role=True
    )


def _end_frame(finish_reason="tool_calls", prompt=10, completion=5) -> dict:
    return {
        "finish_reason": finish_reason,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def _child_stream(turns: list[list[dict]]):
    """A _generate_chat_stream stub replaying one scripted turn per call.

    It honors ``stream_options.include_usage`` exactly as the real stream does,
    so a turn whose usage the loop needs is only reported when asked for.
    """

    def fake_stream(adapted, processed, raw, wire=None):
        frames = turns.pop(0)
        include_usage = bool(
            processed.stream_options and processed.stream_options.include_usage
        )

        async def generate():
            for frame in frames:
                if frame.get("usage") is not None and not include_usage:
                    frame = {k: v for k, v in frame.items() if k != "usage"}
                yield _sse(frame)
            yield "data: [DONE]\n\n"

        return generate()

    return fake_stream


def _qwen_replay_stream(turn_outputs: list[list[str]]):
    """A _generate_chat_stream stub that runs the real Qwen parser per turn.

    It mirrors the child stream's frames: the parser's normal text and its
    tool-call deltas, then one terminal finish_reason frame.
    """

    def fake_stream(adapted, processed, raw, wire=None):
        chunks = turn_outputs.pop(0)
        parser = FunctionCallParser(processed.tools or [], "qwen")

        async def generate():
            yield _sse({"delta": {"role": "assistant"}})
            saw_call = False
            for position, chunk in enumerate(chunks):
                for text, calls in parser.parse_stream_segments(
                    chunk, finished=position == len(chunks) - 1
                ):
                    if text:
                        yield _sse({"delta": {"content": text}})
                    for call in calls:
                        saw_call = True
                        function = {"arguments": call.parameters or ""}
                        delta = {"index": call.tool_index, "function": function}
                        if call.name:
                            function["name"] = call.name
                            delta["id"] = f"call_{call.tool_index}"
                            delta["type"] = "function"
                        yield _sse({"delta": {"tool_calls": [delta]}})
            yield _sse(_end_frame("tool_calls" if saw_call else "stop", 10, 8))
            yield "data: [DONE]\n\n"

        return generate()

    return fake_stream


async def _collect(response) -> list[str]:
    frames = []
    async for item in response.body_iterator:
        frames.append(item.decode() if isinstance(item, bytes) else item)
    return frames


def _deltas(frames: list[str]) -> list[dict]:
    return [
        json.loads(frame[6:])
        for frame in frames
        if frame.startswith("data: ") and frame.strip() != "data: [DONE]"
    ]


def _choices(payloads: list[dict]):
    for payload in payloads:
        yield from payload.get("choices") or []


def _finish_reasons(payloads: list[dict]) -> list[str]:
    return [
        choice["finish_reason"]
        for choice in _choices(payloads)
        if choice["finish_reason"] is not None
    ]


def _streamed_calls(payloads: list[dict]) -> list[dict]:
    calls = []
    for choice in _choices(payloads):
        calls.extend(choice["delta"].get("tool_calls") or [])
    return calls


def _streamed_content(payloads: list[dict]) -> str:
    return "".join(
        choice["delta"].get("content") or "" for choice in _choices(payloads)
    )


def _converting_turn():
    """A _convert_to_internal_request stub that still renders the history.

    It runs the step _apply_jinja_template runs before the template sees the
    messages, so a turn the loop appends has to be one a template can render.
    """
    seen: list[ChatCompletionRequest] = []

    def convert(req, raw):
        for message in req.messages:
            normalize_assistant_tool_call_arguments(message.model_dump())
        seen.append(req)
        return SimpleNamespace(rid=req.rid or "rid-web-tools"), req

    convert.seen = seen
    return convert


def _last_usage(payloads: list[dict]) -> dict | None:
    usage = None
    for payload in payloads:
        if payload.get("usage"):
            usage = payload["usage"]
    return usage


class TestWebToolPolicyAndExecution(unittest.IsolatedAsyncioTestCase):
    def test_chat_options_extraction(self):
        cfg = extract_chat_web_tool_config(
            WebSearchOptions(
                search_context_size="low",
                user_location={
                    "type": "approximate",
                    "approximate": {"country": "GB"},
                },
                allowed_domains=["example.com"],
            ),
            {"web_search"},
        )
        self.assertEqual(cfg.num_results, 5)
        self.assertEqual(cfg.location, {"country": "GB"})
        self.assertEqual(cfg.allowed_domains, ["example.com"])
        # A caller tool already named web_search pushes the built-in aside.
        self.assertEqual(cfg.search_tool_name, "__sglang_web_search")
        self.assertEqual(cfg.fetch_tool_name, "web_fetch")

    async def test_domain_filtering_redirects_and_call_budget(self):
        async with mock_search_backend(
            redirect_fetch_to="https://evil.example/redirected"
        ) as (client, seen):
            cfg = WebToolConfig(allowed_domains=["docs.sglang.io"])
            # A parallel batch of 2 under a cap of 1 runs only the first.
            with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
                execs = await execute_web_tool_calls(
                    client,
                    [
                        ("c1", "web_search", '{"query": "sglang"}'),
                        ("c2", "web_search", '{"query": "second"}'),
                    ],
                    cfg,
                    budget=WebToolBudget(),
                )
            self.assertIsNone(execs[0].error)
            self.assertEqual(
                [r["url"] for r in execs[0].results],
                ["https://docs.sglang.io/web-search"],
            )
            self.assertIn("Maximum web tool call limit (1)", execs[1].error)
            self.assertEqual(len(seen), 1)

            # The disallowed host a fetch redirects to is rejected too.
            redirected = await run_web_tool(
                client,
                "web_fetch",
                {"url": "https://docs.sglang.io/web-search"},
                config=cfg,
            )
            self.assertIn("not in allowed_domains", redirected.error)
            self.assertEqual(redirected.results, [])

    async def test_unparseable_url_is_a_tool_error_not_a_request_failure(self):
        """urlparse raises on a bracketed host; it must not escape the gather."""
        execs = await execute_web_tool_calls(
            Mock(),
            [
                ("c1", "web_fetch", '{"url": "http://[::1"}'),
                ("c2", "web_fetch", '{"url": "http://[bad]/path"}'),
            ],
            WebToolConfig(),
        )
        self.assertTrue(all("not a parseable URL" in ex.error for ex in execs))

    def test_url_policy_rejects_credentials_bad_ports_and_private_hosts(self):
        """A URL the backend would fetch for us must be public and bare."""
        for url in (
            "https://user:pass@docs.sglang.io/page",
            "https://docs.sglang.io:99999/page",
            "https://docs.sglang.io:0/page",
            "http://127.0.0.1/admin",
            "http://127.0.0.1./admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(_check_url_policy(url, None, None))
        self.assertIsNone(
            _check_url_policy("https://docs.sglang.io:8443/x", None, None)
        )

    async def test_unreadable_page_is_a_failure_not_a_citable_result(self):
        """A page the backend could not read carries ``error`` and no text.

        The value may be an empty string, which is still a failure.
        """
        async with mock_search_backend(fetch_status="error") as (client, _):
            reported = await run_web_tool(
                client, "web_fetch", {"url": "https://docs.sglang.io/web-search"}
            )
        self.assertIn("HTTP 403: Forbidden", reported.error)

        class BlankErrorBackend:
            async def contents(self, urls):
                return {"results": [{"url": urls[0], "text": "", "error": ""}]}

        blank = await run_web_tool(
            BlankErrorBackend(), "web_fetch", {"url": "https://docs.sglang.io/page"}
        )
        self.assertIn("web_fetch failed", blank.error)
        self.assertEqual(blank.results, [])
        self.assertEqual(build_url_citations([reported, blank], "any answer"), [])

    async def test_failure_log_carries_no_vendor_detail(self):
        """A vendor error body quotes the URL, signed query and all."""
        secret_url = "https://docs.sglang.io/doc?sig=SUPERSECRETTOKEN"

        class FailingBackend:
            async def search(self, query, **kwargs):
                raise SearchClientError(
                    f"Search API request failed with status 400: bad url {secret_url}",
                    status_code=400,
                )

        with self.assertLogs(
            "sglang.srt.entrypoints.search.web_tools", level="WARNING"
        ) as logs:
            execution = await run_web_tool(
                FailingBackend(), "web_search", {"query": "sglang"}
            )
        logged = "\n".join(logs.output)
        self.assertNotIn("SUPERSECRETTOKEN", logged)
        self.assertIn("HTTP 400", logged)
        self.assertIn("web_search failed", execution.error)

    def test_stream_filter_keeps_client_calls_in_source_order(self):
        """An earlier call whose name is still growing holds back the later ones."""
        stream_filter = WebToolCallStreamFilter(
            WebToolConfig(), {"weather", "web_stats"}
        )
        self.assertEqual(
            stream_filter.feed(
                [{"index": 0, "function": {"name": "web_"}}],
                internal_content=[{"token_ids": [1, 2]}],
            ),
            ([], None),
        )
        for index, name in ((1, "weather"), (2, "web_search")):
            self.assertEqual(
                stream_filter.feed(
                    [{"index": index, "function": {"name": name, "arguments": "{}"}}],
                    internal_content=[{"token_ids": [index]}],
                ),
                ([], None),
            )
        released, internal = stream_filter.feed(
            [{"index": 0, "function": {"name": "stats", "arguments": "{}"}}],
            internal_content=[{"token_ids": [3]}],
        )
        self.assertEqual(
            [(frame["index"], frame["function"].get("name")) for frame in released],
            [(0, "web_"), (0, "stats"), (1, "weather")],
        )
        # The held openings' token ids travel with the calls they opened, and
        # the hidden web_search call's never reach the caller.
        self.assertEqual(
            internal, [{"token_ids": [1, 2]}, {"token_ids": [3]}, {"token_ids": [1]}]
        )
        self.assertTrue(stream_filter.has_client_calls())
        self.assertEqual(
            [name for _, name, _ in stream_filter.builtin_calls()], ["web_search"]
        )

    def test_stream_filter_never_flushes_a_truncated_internal_name(self):
        """A name no caller declared that could still be internal is dropped."""
        config = extract_chat_web_tool_config(WebSearchOptions(), {"web_search"})
        stream_filter = WebToolCallStreamFilter(config, {"web_search"})
        stream_filter.feed([{"index": 0, "id": "call_a", "function": {}}])
        stream_filter.feed([{"index": 1, "function": {"name": "__sglang_"}}])
        self.assertEqual(stream_filter.flush(), ([], None))
        self.assertFalse(stream_filter.has_client_calls())


class TestChatCompletionsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_chat_serving(self, backend):
        serving = make_serving(model_type="qwen2")
        chat = OpenAIServingChat(serving.tokenizer_manager, serving.template_manager)
        # Web search needs the model's own chat template: a named conversation
        # template cannot render the tool results it replays.
        chat.template_manager.chat_template_name = None
        chat.web_search_backend = backend
        chat.tool_call_parser = "qwen"
        chat._convert_to_internal_request = _converting_turn()
        return chat

    def _web_request(self, **overrides) -> ChatCompletionRequest:
        return ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Search sglang"}],
            web_search_options={},
            **overrides,
        )

    @staticmethod
    def _tool_call_response(
        response_id: str, name: str, arguments: str, usage: UsageInfo
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=response_id,
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=f"call_{response_id}",
                                function=FunctionResponse(
                                    name=name, arguments=arguments
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=usage,
        )

    @staticmethod
    def _replay_responses(chat, responses: list[ChatCompletionResponse]):
        async def fake_chat_resp(adapted, processed, raw, wire=None):
            return responses.pop(0)

        chat._chat_completion_response = fake_chat_resp
        return responses

    async def test_non_streaming_search_fetch_and_required_tool_choice(self):
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            request_logger = Mock(log_requests=True, log_requests_level=2)
            chat.tokenizer_manager.request_logger = request_logger
            self._replay_responses(
                chat,
                [
                    self._tool_call_response(
                        "1",
                        "web_search",
                        '{"query": "sglang"}',
                        UsageInfo(
                            prompt_tokens=10,
                            completion_tokens=5,
                            total_tokens=15,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
                        ),
                    ),
                    self._tool_call_response(
                        "2",
                        "web_fetch",
                        '{"url": "https://docs.sglang.io/web-search"}',
                        UsageInfo(
                            prompt_tokens=20,
                            completion_tokens=6,
                            total_tokens=26,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=10),
                        ),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-3",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    content=(
                                        "Web search works: "
                                        "https://docs.sglang.io/web-search"
                                    ),
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=30, completion_tokens=8, total_tokens=38
                        ),
                    ),
                ],
            )
            seen_turn_reqs: list[ChatCompletionRequest] = []
            adapted_requests: list[SimpleNamespace] = []

            def checking_convert(req, raw):
                # Every turn message must still be a model _apply_jinja_template
                # can dump, including the ones turn 2+ appends.
                for msg in req.messages:
                    msg.model_dump()
                seen_turn_reqs.append(req)
                adapted = SimpleNamespace(rid="rid-web-tools")
                adapted_requests.append(adapted)
                return adapted, req

            chat._convert_to_internal_request = checking_convert

            resp = await chat.handle_request(
                ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "What is SGLang search?"}],
                    web_search_options={
                        "search_context_size": "medium",
                        "allowed_domains": ["docs.sglang.io"],
                    },
                    tool_choice="required",
                ),
                None,
            )
            answer = "Web search works: https://docs.sglang.io/web-search"
            self.assertEqual(resp.choices[0].message.content, answer)
            self.assertIsNone(resp.choices[0].message.tool_calls)
            url = "https://docs.sglang.io/web-search"
            self.assertEqual(
                resp.choices[0].message.annotations,
                [
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "url": url,
                            "title": "SGLang Docs",
                            "start_index": answer.index(url),
                            "end_index": len(answer),
                        },
                    }
                ],
            )
            self.assertEqual(resp.usage.prompt_tokens, 60)
            self.assertEqual(resp.usage.completion_tokens, 19)
            self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 14)
            self.assertEqual(resp.usage.completion_tokens_details.reasoning_tokens, 0)
            self.assertEqual([path for path, _ in seen], ["/v1/search", "/v1/fetch"])
            self.assertEqual(
                [t.function.name for t in seen_turn_reqs[0].tools],
                ["web_search", "web_fetch"],
            )
            # The base handler's bookkeeping survives the web search route.
            request_logger.log_openai_received_request.assert_called_once()
            self.assertTrue(
                all(
                    isinstance(adapted.received_time, float)
                    for adapted in adapted_requests[1:]
                )
            )

    async def test_two_turn_answer_runs_the_real_conversion(self):
        """Both turns are converted for real, so the prompt the model reads and
        the budget it gets are what the conversion actually produces: the
        results replayed as a tool turn, no tool block once the cap is spent,
        and a ceiling the first turn's tokens already paid for."""
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            # Only generation and the search backend are stubs here.
            del chat._convert_to_internal_request
            chat.template_manager.jinja_template_content_format = "string"
            chat.tokenizer_manager.tokenizer = _replay_tokenizer()
            rendered: list[str] = []
            render = chat.tokenizer_manager.tokenizer.apply_chat_template

            def capture(messages, **kwargs):
                prompt = render(messages, **kwargs)
                rendered.append(prompt)
                return prompt

            chat.tokenizer_manager.tokenizer.apply_chat_template = capture
            turns = [QWEN_TOOL_CALL_MARKUP, "Grounded: https://docs.sglang.io/page"]
            adapted: list = []

            def generate(adapted_request, raw_request):
                adapted.append(adapted_request)
                text = turns.pop(0)

                async def one_response():
                    yield {
                        "text": text,
                        "output_ids": [1, 2, 3],
                        "meta_info": {
                            "id": adapted_request.rid,
                            "prompt_tokens": 10 * len(adapted),
                            "completion_tokens": 7,
                            "cached_tokens": 2,
                            "weight_version": "v",
                            "finish_reason": {"type": "stop", "matched": None},
                        },
                        "index": 0,
                    }

                return one_response()

            chat.tokenizer_manager.generate_request = generate
            with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
                response = await chat.handle_request(
                    self._web_request(max_completion_tokens=40, min_tokens=5), None
                )

            self.assertIn("<tool>web_search</tool>", rendered[0])
            # The wrap-up prompt replays the results and advertises no tool.
            self.assertIn("<call>web_search</call>", rendered[1])
            self.assertIn("docs.sglang.io/web-search", rendered[1])
            self.assertNotIn("<tool>", rendered[1])
            self.assertEqual([path for path, _ in seen], ["/v1/search"])

            params = adapted[1].sampling_params
            SamplingParams(**params).verify(vocab_size=10_000)
            self.assertEqual(
                (params["min_new_tokens"], params["max_new_tokens"]), (0, 33)
            )
            self.assertEqual({request.rid for request in adapted}, {adapted[0].rid})

            self.assertEqual(
                response.choices[0].message.content,
                "Grounded: https://docs.sglang.io/page",
            )
            self.assertIsNone(response.choices[0].message.tool_calls)
            self.assertEqual(response.choices[0].finish_reason, "stop")
            self.assertEqual(
                (response.usage.prompt_tokens, response.usage.completion_tokens),
                (30, 14),
            )

    async def test_non_streaming_hides_internal_calls_the_budget_cut_off(self):
        """A turn that only called web tools after the cap is not a tool-call turn."""
        chat = self._make_chat_serving(Mock())
        self._replay_responses(
            chat,
            [
                self._tool_call_response(
                    "1",
                    "web_search",
                    '{"query": "sglang"}',
                    UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
                )
            ],
        )
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            resp = await chat.handle_request(
                self._web_request(max_completion_tokens=4), None
            )
        self.assertIsNone(resp.choices[0].message.tool_calls)
        self.assertEqual(resp.choices[0].finish_reason, "length")

    @staticmethod
    def _mixed_call_response(search_id: str, client_id: str) -> ChatCompletionResponse:
        """One turn calling a built-in web tool and one of the caller's."""
        return ChatCompletionResponse(
            id="chatcmpl-1",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=search_id,
                                index=0,
                                function=FunctionResponse(
                                    name="web_search", arguments='{"query":"x"}'
                                ),
                            ),
                            ToolCall(
                                id=client_id,
                                index=1,
                                function=FunctionResponse(
                                    name="get_weather", arguments='{"city":"SF"}'
                                ),
                            ),
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
        )

    async def test_non_streaming_renumbers_surviving_client_calls(self):
        """The caller's call must not keep the index a dropped call left behind."""
        chat = self._make_chat_serving(Mock())
        self._replay_responses(
            chat, [self._mixed_call_response("call_ws", "call_user")]
        )
        result = await chat.handle_request(self._web_request(tools=[CLIENT_TOOL]), None)
        surviving = result.choices[0].message.tool_calls
        self.assertEqual([call.function.name for call in surviving], ["get_weather"])
        self.assertEqual([call.index for call in surviving], [0])
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")

    async def test_empty_reasoning_survives_both_web_loops(self):
        """A K2 tool-only turn reports reasoning_content="", not None.

        Its preserved-reasoning template raises "Assistant thinking fields must
        be strings" on the replay, so the empty string has to reach the next
        turn as one; see test_serving_chat.test_empty_reasoning_response_replays.
        """
        for stream in (False, True):
            with self.subTest(stream=stream):
                async with mock_search_backend() as (client, _):
                    chat = self._make_chat_serving(client)
                    if stream:
                        chat._generate_chat_stream = _child_stream(
                            [
                                [
                                    {"delta": {"reasoning_content": ""}},
                                    _search_call_frame(),
                                    _end_frame("tool_calls"),
                                ],
                                [{"delta": {"content": "done"}}, _end_frame("stop")],
                            ]
                        )
                        await _collect(
                            await chat.handle_request(
                                self._web_request(stream=True), None
                            )
                        )
                    else:
                        search = self._tool_call_response(
                            "1",
                            "web_search",
                            '{"query": "sglang"}',
                            UsageInfo(
                                prompt_tokens=5, completion_tokens=4, total_tokens=9
                            ),
                        )
                        search.choices[0].message.reasoning_content = ""
                        self._replay_responses(
                            chat,
                            [
                                search,
                                ChatCompletionResponse(
                                    id="chatcmpl-2",
                                    model="x",
                                    choices=[
                                        ChatCompletionResponseChoice(
                                            index=0,
                                            message=ChatMessage(
                                                role="assistant", content="done"
                                            ),
                                            finish_reason="stop",
                                        )
                                    ],
                                    usage=UsageInfo(
                                        prompt_tokens=6,
                                        completion_tokens=2,
                                        total_tokens=8,
                                    ),
                                ),
                            ],
                        )
                        await chat.handle_request(self._web_request(), None)
                replayed = chat._convert_to_internal_request.seen[-1].messages
                self.assertEqual(replayed[-2].reasoning_content, "")

    async def test_non_streaming_replays_arguments_a_template_can_render(self):
        """The model can name a built-in tool with arguments that are no object.

        Replaying them verbatim made the next turn's render raise "Assistant
        tool call function.arguments must be a JSON object", losing the whole
        request after the search had already run.
        """
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            self._replay_responses(
                chat,
                [
                    self._tool_call_response(
                        "1",
                        "web_search",
                        '["sglang"]',
                        UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-2",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(role="assistant", content="sorry"),
                                finish_reason="stop",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=6, completion_tokens=2, total_tokens=8
                        ),
                    ),
                ],
            )
            result = await chat.handle_request(self._web_request(), None)
        self.assertEqual(result.choices[0].message.content, "sorry")
        self.assertEqual(seen, [])
        replayed = chat._convert_to_internal_request.seen[-1].messages
        self.assertEqual(replayed[-2].tool_calls[0].function.arguments, "{}")
        self.assertIn("Invalid tool arguments", replayed[-1].content)

    async def test_wrap_up_turn_debits_the_floor_and_sees_message_tools(self):
        """The wrap-up turn is still one request: its budget and tools carry over.

        A floor the first turns already met would exceed the ceiling left for
        this one, which SamplingParams.verify rejects, and a client tool the
        caller declared in a system message is still one the model may call.
        """
        chat = self._make_chat_serving(Mock())
        merged = chat._merge_builtin_web_tools(
            ChatCompletionRequest(
                model="x",
                messages=[
                    {"role": "system", "content": "sys", "tools": [CLIENT_TOOL]},
                    {"role": "user", "content": "hi"},
                ],
                web_search_options={},
                min_tokens=32,
                max_completion_tokens=64,
            )
        )
        turn = chat._web_turn_request(
            merged,
            messages=merged.messages,
            allow_builtins=False,
            remaining_tokens=24,
            remaining_min_tokens=0,
            rid="rid-web-tools",
        )
        self.assertEqual(turn.rid, "rid-web-tools")
        self.assertEqual(turn.tool_choice, "auto")
        params = turn.to_sampling_params(stop=[], model_generation_config={})
        SamplingParams(**params).verify(vocab_size=10_000)
        self.assertEqual((params["min_new_tokens"], params["max_new_tokens"]), (0, 24))

    async def test_streaming_keeps_the_parsers_completion_verdict(self):
        """A turn whose call the parser never closed reports "stop", not a call.

        Running it anyway spends a search on truncated arguments and buys
        another generation the model never asked for.
        """
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            chat._generate_chat_stream = _child_stream(
                [[_search_call_frame(), _end_frame("stop")]]
            )
            frames = await _collect(
                await chat.handle_request(self._web_request(stream=True), None)
            )
        payloads = _deltas(frames)
        self.assertEqual(seen, [])
        self.assertEqual(_streamed_calls(payloads), [])
        self.assertEqual(_finish_reasons(payloads), ["stop"])

    async def test_kimi_k2_ids_number_only_the_calls_the_caller_sees(self):
        """K2 ids carry the call's ordinal, and the caller replays no hidden one.

        Counting the hidden search gave the first visible call ":1", which the
        caller's one-call history then hands to the next call as well.
        """
        for stream in (False, True):
            with self.subTest(stream=stream):
                chat = self._make_chat_serving(Mock())
                chat.tool_call_parser = "kimi_k2"
                if stream:
                    chat._generate_chat_stream = _child_stream(
                        [
                            [
                                _search_call_frame(),
                                _call_delta(
                                    1,
                                    "get_weather",
                                    call_id="functions.get_weather:1",
                                    arguments='{"city":"SF"}',
                                ),
                                _end_frame("tool_calls"),
                            ]
                        ]
                    )
                    payloads = _deltas(
                        await _collect(
                            await chat.handle_request(
                                self._web_request(tools=[CLIENT_TOOL], stream=True),
                                None,
                            )
                        )
                    )
                    ids = [
                        call["id"] for call in _streamed_calls(payloads) if "id" in call
                    ]
                else:
                    self._replay_responses(
                        chat,
                        [
                            self._mixed_call_response(
                                "functions.web_search:0", "functions.get_weather:1"
                            )
                        ],
                    )
                    result = await chat.handle_request(
                        self._web_request(tools=[CLIENT_TOOL]), None
                    )
                    ids = [call.id for call in result.choices[0].message.tool_calls]
                self.assertEqual(ids, ["functions.get_weather:0"])

    async def test_non_streaming_abort_runs_no_search(self):
        """A turn the engine cut short never asked for the call it was parsed with."""
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            aborted = self._tool_call_response(
                "1",
                "web_search",
                '{"query": "sglang"}',
                UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
            )
            aborted.choices[0].finish_reason = "abort"
            remaining = self._replay_responses(chat, [aborted])
            resp = await chat.handle_request(self._web_request(), None)
            self.assertEqual(seen, [])
            self.assertEqual(remaining, [])
            self.assertIsNone(resp.choices[0].message.tool_calls)
            self.assertEqual(resp.choices[0].finish_reason, "abort")

    async def test_usage_keeps_multimodal_and_explicit_zero_cached_tokens(self):
        chat = self._make_chat_serving(Mock())
        self._replay_responses(
            chat,
            [
                ChatCompletionResponse(
                    id="chatcmpl-1",
                    model="x",
                    choices=[
                        ChatCompletionResponseChoice(
                            index=0,
                            message=ChatMessage(role="assistant", content="done"),
                            finish_reason="stop",
                        )
                    ],
                    usage=UsageInfo(
                        prompt_tokens=30,
                        completion_tokens=4,
                        total_tokens=34,
                        prompt_tokens_details=PromptTokensDetails(
                            cached_tokens=0, image_tokens=7, audio_tokens=3
                        ),
                    ),
                )
            ],
        )
        result = await chat.handle_request(self._web_request(), None)
        details = result.usage.prompt_tokens_details
        self.assertEqual(details.cached_tokens, 0)
        self.assertEqual(details.image_tokens, 7)
        self.assertEqual(details.audio_tokens, 3)

    async def test_streaming_hides_internal_calls_split_across_name_deltas(self):
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            chat._generate_chat_stream = _child_stream(
                [
                    [
                        # The built-in name arrives in two pieces, and a client
                        # tool call shares the turn at index 1.
                        _call_delta(0, "web_", call_id="call_ws", role=True),
                        _call_delta(0, "search", arguments='{"query":"x"}'),
                        _call_delta(
                            1,
                            "get_weather",
                            call_id="call_user",
                            arguments='{"city":"SF"}',
                        ),
                        _end_frame(),
                    ]
                ]
            )
            response = await chat.handle_request(
                self._web_request(
                    tools=[CLIENT_TOOL],
                    stream=True,
                    stream_options={"include_usage": True},
                ),
                None,
            )
            frames = await _collect(response)
            self.assertEqual(frames[-1], "data: [DONE]\n\n")
            payloads = _deltas(frames)
            # Only the client's call reaches the caller, renumbered to 0.
            streamed = _streamed_calls(payloads)
            self.assertEqual(len(streamed), 1)
            self.assertEqual(streamed[0]["index"], 0)
            self.assertEqual(streamed[0]["function"]["name"], "get_weather")
            self.assertEqual(_finish_reasons(payloads), ["tool_calls"])
            self.assertEqual(_last_usage(payloads)["completion_tokens"], 5)
            # A turn that also called a client tool runs no web tool.
            self.assertEqual(seen, [])

    async def test_streaming_runs_web_tools_and_counts_terminal_usage_once(self):
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            chat._generate_chat_stream = _child_stream(
                [
                    [
                        dict(
                            _search_call_frame(),
                            usage={"prompt_tokens": 10, "completion_tokens": 2},
                        ),
                        _end_frame(prompt=10, completion=5),
                    ],
                    [
                        {"delta": {"role": "assistant", "content": "Grounded "}},
                        {"delta": {"content": "answer."}},
                        _end_frame("stop", prompt=25, completion=7),
                    ],
                ]
            )
            response = await chat.handle_request(
                self._web_request(stream=True, stream_options={"include_usage": True}),
                None,
            )
            frames = await _collect(response)
            self.assertEqual(frames[-1], "data: [DONE]\n\n")
            self.assertEqual(sum(1 for f in frames if f.strip() == "data: [DONE]"), 1)
            payloads = _deltas(frames)
            self.assertEqual(_streamed_calls(payloads), [])
            self.assertEqual(_streamed_content(payloads), "Grounded answer.")
            # Terminal usage per turn only: 10+25 prompt, 5+7 completion.
            usage = _last_usage(payloads)
            self.assertEqual(usage["prompt_tokens"], 35)
            self.assertEqual(usage["completion_tokens"], 12)
            self.assertEqual([path for path, _ in seen], ["/v1/search"])
            # The streamed id is the engine rid every turn runs under, so
            # posting it to /abort_request reaches whichever is generating.
            converted = chat._convert_to_internal_request.seen
            engine_rid = converted[0].rid
            self.assertTrue(engine_rid)
            self.assertEqual({payload["id"] for payload in payloads}, {engine_rid})
            self.assertEqual([req.rid for req in converted[1:]], [engine_rid])
            self.assertIsNotNone(response.background)

    async def test_streaming_keeps_held_call_token_ids_and_end_choice_usage(self):
        """A client tool named like the start of a built-in one is held until
        its arguments arrive: the token ids of the opening it held travel with
        it. The turn is then interrupted, which reports the tokens it did
        spend on the end choice and sends no usage chunk of its own."""
        web_tool = {
            "type": "function",
            "function": {"name": "web", "parameters": {"type": "object"}},
        }
        chat = self._make_chat_serving(Mock())
        chat._generate_chat_stream = _child_stream(
            [
                [
                    dict(
                        _call_delta(
                            0, "web", call_id="call_web", arguments="", role=True
                        ),
                        choice_internal_content=[{"token_ids": [11, 12]}],
                    ),
                    dict(
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": "{}"}}
                                ]
                            }
                        },
                        choice_internal_content=[{"token_ids": [13]}],
                    ),
                    {
                        "finish_reason": "server_interrupted",
                        "choice_usage": {"prompt_tokens": 10, "completion_tokens": 4},
                    },
                ]
            ]
        )
        response = await chat.handle_request(
            self._web_request(
                tools=[web_tool],
                stream=True,
                stream_options={
                    "include_usage": True,
                    "include_internal_content": True,
                },
            ),
            None,
        )
        payloads = _deltas(await _collect(response))
        self.assertEqual(
            [call["function"].get("name") for call in _streamed_calls(payloads)],
            ["web", None],
        )
        self.assertEqual(
            [
                choice["internal_content"]
                for choice in _choices(payloads)
                if choice.get("internal_content")
            ],
            [[{"token_ids": [11, 12]}, {"token_ids": [13]}]],
        )
        self.assertEqual(_finish_reasons(payloads), ["server_interrupted"])
        usage = _last_usage(payloads)
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (10, 4))

    async def test_streaming_token_budget_holds_without_include_usage(self):
        """Internal turns report usage even when the caller asked for none."""
        chat = self._make_chat_serving(Mock())
        turns = [[_search_call_frame(), _end_frame(prompt=10, completion=16)]]
        chat._generate_chat_stream = _child_stream(turns)
        response = await chat.handle_request(
            self._web_request(stream=True, max_tokens=16), None
        )
        frames = await _collect(response)
        payloads = _deltas(frames)
        # The one scripted turn is the only turn: the budget hit zero.
        self.assertEqual(turns, [])
        self.assertEqual(_finish_reasons(payloads), ["length"])
        # The caller did not ask for usage, so no usage chunk is forwarded.
        self.assertTrue(all(payload.get("usage") is None for payload in payloads))
        self.assertEqual(frames[-1], "data: [DONE]\n\n")

    async def test_streaming_abort_runs_no_search(self):
        """An aborted turn runs no tool and keeps "abort", even mixed with a
        client call the parser recovered from the same truncated output."""
        client_call = _call_delta(
            1, "get_weather", call_id="call_user", arguments='{"city":"SF"}'
        )
        for label, extra_frames in (
            ("built-in only", []),
            ("mixed with a client call", [client_call]),
        ):
            with self.subTest(label):
                chat = self._make_chat_serving(Mock())
                turns = [[_search_call_frame(), *extra_frames, _end_frame("abort")]]
                chat._generate_chat_stream = _child_stream(turns)
                response = await chat.handle_request(
                    self._web_request(tools=[CLIENT_TOOL], stream=True), None
                )
                frames = await _collect(response)
                self.assertEqual(turns, [])
                self.assertEqual(_finish_reasons(_deltas(frames)), ["abort"])
                self.assertEqual(frames[-1], "data: [DONE]\n\n")

    async def test_streaming_discards_a_name_the_model_never_finished(self):
        """A truncated internal name is hidden, and must not be dispatched.

        Running it raises, which used to reach the caller as an SSE error
        instead of the answer the turn actually produced.
        """
        chat = self._make_chat_serving(Mock())
        chat._generate_chat_stream = _child_stream(
            [
                [
                    _call_delta(0, "__sglang_", call_id="call_truncated", role=True),
                    _end_frame(completion=3),
                ]
            ]
        )
        response = await chat.handle_request(
            self._web_request(
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                stream=True,
            ),
            None,
        )
        payloads = _deltas(await _collect(response))
        self.assertEqual([p for p in payloads if "error" in p], [])
        self.assertEqual(_streamed_calls(payloads), [])
        self.assertEqual(_finish_reasons(payloads), ["stop"])

    async def test_streaming_continuous_usage_counts_the_running_turn(self):
        chat = self._make_chat_serving(Mock())
        chat._generate_chat_stream = _child_stream(
            [
                [
                    {
                        "delta": {"role": "assistant", "content": "hi"},
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    },
                    _end_frame("stop", prompt=4, completion=2),
                ]
            ]
        )
        response = await chat.handle_request(
            self._web_request(
                stream=True,
                stream_options={"include_usage": True, "continuous_usage_stats": True},
            ),
            None,
        )
        payloads = _deltas(await _collect(response))
        content_frames = [
            payload
            for payload in payloads
            if any(
                choice["delta"].get("content")
                for choice in payload.get("choices") or []
            )
        ]
        self.assertEqual(len(content_frames), 1)
        self.assertEqual(content_frames[0]["usage"]["completion_tokens"], 1)
        # Every delta keeps the key the documented reasoning SDK loop reads.
        self.assertTrue(
            all(
                "reasoning_content" in choice["delta"] for choice in _choices(payloads)
            ),
            payloads,
        )

    async def test_streaming_first_event_failure_keeps_its_http_status(self):
        """Nothing is on the wire yet, so the caller gets the engine's status."""
        chat = self._make_chat_serving(Mock())

        def failing_stream(adapted, processed, raw, wire=None):
            async def generate():
                yield (
                    'data: {"error": {"message": "Engine is unavailable", '
                    '"type": "ServiceUnavailable", "code": 503}}\n\n'
                )
                yield "data: [DONE]\n\n"

            return generate()

        chat._generate_chat_stream = failing_stream
        response = await chat.handle_request(self._web_request(stream=True), None)
        self.assertEqual(response.status_code, 503)

    async def test_streaming_turn_failure_after_output_ends_the_stream(self):
        """A later turn that cannot be converted still closes the SSE stream."""
        chat = self._make_chat_serving(Mock())
        converted = []

        def convert(req, raw):
            converted.append(req)
            if len(converted) > 1:
                raise ValueError("This model's maximum context length is 4096 tokens")
            return SimpleNamespace(rid="rid-web-tools"), req

        chat._convert_to_internal_request = convert
        chat._generate_chat_stream = _child_stream(
            [[_search_call_frame(), _end_frame()]]
        )
        response = await chat.handle_request(self._web_request(stream=True), None)
        frames = await _collect(response)
        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        errors = [p["error"] for p in _deltas(frames) if "error" in p]
        self.assertEqual(len(errors), 1)
        self.assertIn("maximum context length", errors[0]["message"])

    async def test_turn_zero_failure_maps_to_an_http_error(self):
        """The base handler's exception mapping still covers the web search route."""
        chat = self._make_chat_serving(Mock())

        def convert(req, raw):
            raise ValueError("This model's maximum context length is 4096 tokens")

        chat._convert_to_internal_request = convert
        response = await chat.handle_request(self._web_request(stream=True), None)
        self.assertEqual(response.status_code, 400)

    async def test_unservable_web_search_requests_are_rejected(self):
        """No query may leave the server for a request the loop cannot run."""
        no_backend = await self._make_chat_serving(None).handle_request(
            self._web_request(), None
        )
        self.assertEqual(no_backend.status_code, 400)

        # Turn 2+ re-renders the prompt, which precomputed ids cannot carry.
        with_input_ids = await self._make_chat_serving(Mock()).handle_request(
            self._web_request(input_ids=[1, 2, 3]), None
        )
        self.assertEqual(with_input_ids.status_code, 400)
        self.assertEqual(json.loads(bytes(with_input_ids.body))["param"], "input_ids")

        # A conversation template raises "Unknown role: tool" on the render
        # that replays the results, after the search has already run.
        conversation_template = self._make_chat_serving(Mock())
        conversation_template.template_manager.chat_template_name = "chatml"
        rejected = await conversation_template.handle_request(self._web_request(), None)
        self.assertEqual(rejected.status_code, 400)

        # Per-generation echoes would carry the suppressed calls' own tokens,
        # or report one hidden turn of an answer that took several.
        for field, value in (
            ("logprobs", True),
            ("return_output_ids_in_sglext", True),
            ("return_prompt_token_ids", True),
            ("return_cached_tokens_details", True),
            ("return_hidden_states", True),
        ):
            with self.subTest(field):
                response = await self._make_chat_serving(Mock()).handle_request(
                    self._web_request(**{field: value}), None
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(json.loads(bytes(response.body))["param"], field)

        # The same echoes asked for through the supported header, or by the
        # server's own default, are applied after the body is validated.
        headers = SimpleNamespace(
            headers={"x-sglext-return-output-ids": "1"}, state=SimpleNamespace()
        )
        by_header = await self._make_chat_serving(Mock()).handle_request(
            self._web_request(), headers
        )
        self.assertEqual(by_header.status_code, 400)
        self.assertEqual(
            json.loads(bytes(by_header.body))["param"], "return_output_ids_in_sglext"
        )
        with get_context().override_server_args(return_output_ids=True):
            by_default = await self._make_chat_serving(Mock()).handle_request(
                self._web_request(), None
            )
        self.assertEqual(by_default.status_code, 400)

    def _wrap_up_turn_request(self, chat, user_tools):
        merged = chat._merge_builtin_web_tools(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                tools=user_tools,
                web_search_options={},
            )
        )
        return chat._web_turn_request(
            merged,
            messages=merged.messages,
            allow_builtins=False,
            remaining_tokens=None,
            remaining_min_tokens=0,
            rid="rid-web-tools",
        )

    def test_wrap_up_turn_keeps_the_qwen_parser_on(self):
        """The last turn hides the built-ins but still parses a call for one.

        With no caller tools, dropping the built-ins left the request with no
        tools at all, which switches the parser off: a <tool_call> the model
        writes anyway reached the caller as raw markup inside content.
        """
        chat = self._make_chat_serving(Mock())
        for label, user_tools in (
            ("no caller tools", None),
            ("caller tools", [CLIENT_TOOL]),
        ):
            with self.subTest(label):
                turn = self._wrap_up_turn_request(chat, user_tools)
                prompt_tools = (
                    [] if turn.tool_choice == "none" else chat._prompt_tools(turn) or []
                )
                self.assertNotIn(
                    "web_search", [tool["function"]["name"] for tool in prompt_tools]
                )
                # The parser still knows the built-ins the prompt hides.
                self.assertIn("web_search", [t.function.name for t in turn.tools])
                self.assertTrue(chat._tool_call_parsing_active(turn))
                effective_tools = chat._effective_tools(turn)
                parser = FunctionCallParser(effective_tools, "qwen")
                self.assertTrue(parser.has_tool_call(QWEN_TOOL_CALL_MARKUP))
                text, _ = parser.parse_non_stream(QWEN_TOOL_CALL_MARKUP)
                self.assertNotIn("<tool_call>", text)

                stream_parser = FunctionCallParser(effective_tools, "qwen")
                streamed = ""
                for chunk in QWEN_TOOL_CALL_CHUNKS:
                    chunk_text, _ = stream_parser.parse_stream_chunk(chunk)
                    streamed += chunk_text
                tail, _ = stream_parser.parse_stream_end()
                self.assertNotIn("<tool_call>", streamed + tail)

    async def test_streaming_wrap_up_never_spills_a_built_in_call_into_content(self):
        """The cap is spent and the model calls web_search once more anyway.

        The wrap-up turn used to drop the built-in tools from the request, so
        the parser met a name it did not know mid-call, discarded what it had
        buffered and streamed the rest of the call - arguments and all - as
        content.
        """
        async with mock_search_backend() as (client, seen):
            chat = self._make_chat_serving(client)
            chat._generate_chat_stream = _qwen_replay_stream(
                [list(QWEN_TOOL_CALL_CHUNKS), list(QWEN_TOOL_CALL_CHUNKS)]
            )
            with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
                response = await chat.handle_request(
                    self._web_request(tools=[CLIENT_TOOL], stream=True), None
                )
                frames = await _collect(response)
            payloads = _deltas(frames)
            self.assertEqual(
                _streamed_content(payloads), "Let me look it up.Let me look it up."
            )
            self.assertEqual(_streamed_calls(payloads), [])
            # One turn ran the search; the wrap-up turn's call was dropped.
            self.assertEqual([path for path, _ in seen], ["/v1/search"])
            self.assertEqual(_finish_reasons(payloads), ["stop"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
