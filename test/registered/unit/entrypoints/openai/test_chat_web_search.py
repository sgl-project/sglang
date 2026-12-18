# SPDX-License-Identifier: Apache-2.0
"""Chat Completions ``web_search_options``: the server-side web tool loop."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import models as tokenizer_models
from tokenizers import pre_tokenizers
from transformers import PreTrainedTokenizerFast
from utils import make_serving

from sglang.srt.entrypoints.openai.kimi_k3_wire import KimiK3WireResponse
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
    _WebTokenBudget,
    normalize_assistant_tool_call_arguments,
)
from sglang.srt.entrypoints.search.web_tools import (
    WebToolBudget,
    WebToolCallStreamFilter,
    WebToolConfig,
    WebToolExecution,
    _check_url_policy,
    append_web_tool_turn,
    build_url_citations,
    execute_web_tool_calls,
    extract_chat_web_tool_config,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

DOC_URL = "https://docs.sglang.io/web-search"
CLIENT_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object"}},
}

# Renders the three things a continuation turn needs: the tools the prompt
# advertises, an assistant turn's tool calls, and the results replayed to it.
_TOOL_REPLAY_TEMPLATE = (
    "{%- for tool in tools or [] %}<tool>{{ tool.function.name }}</tool>{% endfor %}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{%- for call in m.tool_calls or [] %}<call>{{ call.function.name }}</call>"
    "{% endfor %}{% endfor %}<|assistant|>"
)


class FakeBackend:
    """The configured SearchClient, recording what the loop asked it for.

    The real client over HTTP is covered by test_native_web_search.py.
    """

    def __init__(self, *, final_url: str | None = None):
        self.calls: list[tuple[str, str]] = []
        self._final_url = final_url

    async def search(self, query, **kwargs):
        self.calls.append(("search", query))
        return {
            "results": [
                {"title": "SGLang Docs", "url": DOC_URL, "summary": "Web search."},
                {"title": "Blocked", "url": "https://blocked.example/x", "text": "no"},
            ]
        }

    async def contents(self, urls):
        self.calls.append(("fetch", urls[0]))
        page = {"url": urls[0], "title": "SGLang Docs", "text": "Full page body."}
        return {"results": [{**page, "final_url": self._final_url or urls[0]}]}


def _sse(frame: dict) -> str:
    """One child-stream frame, shaped the way _generate_chat_stream writes it."""
    # StreamDelta always serializes reasoning_content, so every real child frame
    # carries the key, null when the step had nothing to report.
    choice = {
        "index": 0,
        "delta": {"reasoning_content": None, **(frame.get("delta") or {})},
        "logprobs": None,
        "finish_reason": frame.get("finish_reason"),
    }
    payload = {"id": "child", "object": "chat.completion.chunk", "choices": [choice]}
    if frame.get("usage") is not None:
        payload["usage"] = frame["usage"]
    return f"data: {json.dumps(payload)}\n\n"


def _call_delta(index, name, *, call_id=None, arguments=None) -> dict:
    function = {"name": name}
    if arguments is not None:
        function["arguments"] = arguments
    call = {"index": index, "function": function}
    if call_id is not None:
        call.update(id=call_id, type="function")
    return {"delta": {"tool_calls": [call]}}


def _end_frame(finish_reason="tool_calls", prompt=10, completion=5) -> dict:
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    return {"finish_reason": finish_reason, "usage": usage}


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


async def _stream_out(response) -> tuple[list[dict], list[dict], list[str]]:
    """The (payloads, choices, raw frames) a streaming response wrote."""
    frames = [
        chunk.decode() if isinstance(chunk, bytes) else chunk
        async for chunk in response.body_iterator
    ]
    payloads = [
        json.loads(frame[6:])
        for frame in frames
        if frame.startswith("data: ") and frame.strip() != "data: [DONE]"
    ]
    choices = [c for payload in payloads for c in payload.get("choices") or []]
    return payloads, choices, frames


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


class TestWebTools(unittest.IsolatedAsyncioTestCase):
    """The request-independent contract of the built-in web tools."""

    def test_chat_options_become_a_config_with_non_colliding_names(self):
        config = extract_chat_web_tool_config(
            WebSearchOptions(
                search_context_size="low",
                user_location={"type": "approximate", "approximate": {"country": "GB"}},
                allowed_domains=["example.com"],
            ),
            {"web_search"},
        )
        self.assertEqual(config.num_results, 5)
        self.assertEqual(config.location, {"country": "GB"})
        self.assertEqual(config.allowed_domains, ["example.com"])
        # A caller tool already named web_search pushes the built-in aside.
        self.assertEqual(config.search_tool_name, "__sglang_web_search")
        self.assertEqual(config.fetch_tool_name, "web_fetch")

    def test_a_url_the_backend_fetches_must_be_public_and_bare(self):
        for url in (
            "https://user:pass@docs.sglang.io/page",
            "https://docs.sglang.io:99999/page",
            "https://docs.sglang.io:0/page",
            "http://127.0.0.1/admin",
            "http://127.0.0.1./admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
            "ftp://docs.sglang.io/x",
            "http://[bad]/path",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(_check_url_policy(url, None, None))
        self.assertIsNone(
            _check_url_policy("https://docs.sglang.io:8443/x", None, None)
        )
        self.assertIsNotNone(_check_url_policy(DOC_URL, ["other.example"], None))
        self.assertIsNotNone(_check_url_policy(DOC_URL, None, ["sglang.io"]))

    async def test_the_budget_caps_the_calls_and_the_policy_filters_results(self):
        backend = FakeBackend(final_url="https://evil.example/redirected")
        config = WebToolConfig(allowed_domains=["docs.sglang.io"])
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            executions = await execute_web_tool_calls(
                backend,
                [
                    ("c1", "web_search", '{"query": "sglang"}'),
                    ("c2", "web_search", '{"query": "second"}'),
                ],
                config,
                budget=WebToolBudget(),
            )
        # A disallowed host is dropped from the results the model reads.
        self.assertEqual([result["url"] for result in executions[0].results], [DOC_URL])
        self.assertIn("Maximum web tool call limit (1)", executions[1].error)
        self.assertEqual(backend.calls, [("search", "sglang")])

        # The host a fetch redirects to is judged like the one it asked for.
        redirected = await execute_web_tool_calls(
            backend, [("c3", "web_fetch", json.dumps({"url": DOC_URL}))], config
        )
        self.assertIn("not in allowed_domains", redirected[0].error)
        self.assertEqual(redirected[0].results, [])

    def test_a_source_is_cited_where_the_answer_spells_out_its_whole_url(self):
        """A pair of parentheses balanced inside a URL belongs to it.

        Cutting the URL at ``(`` cited ``/report``, a different page the same
        search returned, instead of the ``/report(2)`` the answer names.
        """
        execution = WebToolExecution(
            call_id="c1",
            formatted_output="",
            results=[
                {"url": "https://example.org/report(2)", "title": "deep"},
                {"url": "https://example.org/report", "title": "shallow"},
            ],
        )
        for answer, cited in (
            ("See https://example.org/report(2) now.", "https://example.org/report(2)"),
            ("[t](https://example.org/report(2))", "https://example.org/report(2)"),
            ("(https://example.org/report)", "https://example.org/report"),
            ("Ends https://example.org/report.", "https://example.org/report"),
        ):
            with self.subTest(answer):
                citations = build_url_citations([execution], answer)
                self.assertEqual(len(citations), 1, citations)
                span = citations[0]["url_citation"]
                self.assertEqual(span["url"], cited)
                self.assertEqual(answer[span["start_index"] : span["end_index"]], cited)
        # A result the answer never names has no span to point at.
        self.assertEqual(build_url_citations([execution], "no url here"), [])

    def test_a_replayed_turn_is_one_a_chat_template_accepts(self):
        """The model may name a built-in tool with arguments that are no object.

        Replaying them verbatim made the next render raise "Assistant tool call
        function.arguments must be a JSON object", losing the whole request
        after the search had run. The empty reasoning string is what a
        preserved-reasoning template (Kimi-K2) requires back as a string.
        """
        messages: list = []
        append_web_tool_turn(
            messages,
            content=None,
            reasoning_content="",
            builtin_calls=[("c1", "web_search", '["sglang"]')],
            executions=[
                WebToolExecution(call_id="c1", formatted_output="Invalid arguments")
            ],
        )
        assistant, tool = messages
        self.assertEqual(assistant.tool_calls[0].function.arguments, "{}")
        self.assertEqual(assistant.reasoning_content, "")
        normalize_assistant_tool_call_arguments(assistant.model_dump())
        self.assertEqual((tool.role, tool.content), ("tool", "Invalid arguments"))

    def test_a_held_back_opening_keeps_its_tokens_and_a_stub_name_is_dropped(self):
        """A call is held until its name can no longer grow into a built-in one.

        Its opening's token ids used to stay with the frame that held it rather
        than the call, and a name the model never finished was dispatched, which
        raised instead of answering.
        """
        stream_filter = WebToolCallStreamFilter(WebToolConfig(), {"weather"})
        self.assertEqual(
            stream_filter.feed(
                [{"index": 0, "id": "c0", "function": {"name": "web_"}}],
                internal_content=[{"token_ids": [1, 2]}],
            ),
            ([], None),
        )
        released, internal = stream_filter.feed(
            [{"index": 0, "function": {"name": "hook", "arguments": "{}"}}],
            internal_content=[{"token_ids": [3]}],
        )
        self.assertEqual([frame["index"] for frame in released], [0, 0])
        self.assertEqual(internal, [{"token_ids": [1, 2]}, {"token_ids": [3]}])

        truncated = WebToolCallStreamFilter(WebToolConfig(), set())
        truncated.feed([{"index": 0, "function": {"name": "web_fet"}}])
        self.assertEqual(truncated.flush(), ([], None))
        self.assertFalse(truncated.has_client_calls())
        self.assertEqual(truncated.builtin_calls(), [])

    def test_the_usage_headers_count_every_turn_of_a_k3_answer(self):
        """A multi-turn body reports its own counts: the first turn's prefill
        is only part of what the answer cost."""
        usage = UsageInfo(
            prompt_tokens=60,
            completion_tokens=19,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=14),
        )
        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Usage"):
            headers = KimiK3WireResponse(created=0, tokenizer=None).usage_headers(usage)
        self.assertEqual(
            headers, {"X-Usage-Prompt-Tokens": "60", "X-Usage-Cached-Tokens": "14"}
        )


class TestChatWebSearch(unittest.IsolatedAsyncioTestCase):
    """/v1/chat/completions requests that run the web tool loop."""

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

    async def test_a_search_and_fetch_answer_runs_the_real_conversion(self):
        """Every turn is converted for real, so the prompt the model reads and
        the budget it gets are what the conversion produces: the results
        replayed as a tool turn, no tool block once the cap is spent, a ceiling
        the earlier turns already paid for, and one rid for all of them."""
        backend = FakeBackend()
        chat = self._make_chat_serving(backend)
        # Only generation and the search backend are stubs here.
        del chat._convert_to_internal_request
        chat.template_manager.jinja_template_content_format = "string"
        words = BackendTokenizer(
            tokenizer_models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        )
        words.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=words, unk_token="[UNK]", eos_token="<|end|>"
        )
        tokenizer.chat_template = _TOOL_REPLAY_TEMPLATE
        chat.tokenizer_manager.tokenizer = tokenizer
        rendered: list[str] = []
        render = tokenizer.apply_chat_template

        def capture(messages, **kwargs):
            rendered.append(render(messages, **kwargs))
            return rendered[-1]

        tokenizer.apply_chat_template = capture
        call = '<tool_call>\n{{"name": "{0}", "arguments": {1}}}\n</tool_call>'
        turns = [
            call.format("web_search", '{"query": "sglang"}'),
            call.format("web_fetch", json.dumps({"url": DOC_URL})),
            f"Grounded: {DOC_URL}",
        ]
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
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(2):
            response = await chat.handle_request(
                self._web_request(max_completion_tokens=40, min_tokens=5), None
            )

        self.assertEqual(backend.calls, [("search", "sglang"), ("fetch", DOC_URL)])
        self.assertIn("<tool>web_search</tool>", rendered[0])
        # The wrap-up prompt replays the results and advertises no tool.
        self.assertIn("<call>web_fetch</call>", rendered[2])
        self.assertIn("Full page body.", rendered[2])
        self.assertNotIn("<tool>", rendered[2])

        params = adapted[2].sampling_params
        SamplingParams(**params).verify(vocab_size=10_000)
        self.assertEqual((params["min_new_tokens"], params["max_new_tokens"]), (0, 26))
        self.assertEqual({request.rid for request in adapted}, {adapted[0].rid})

        choice = response.choices[0]
        self.assertEqual(choice.message.content, f"Grounded: {DOC_URL}")
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(choice.finish_reason, "stop")
        self.assertEqual(choice.message.annotations[0]["url_citation"]["url"], DOC_URL)
        self.assertEqual(
            (response.usage.prompt_tokens, response.usage.completion_tokens), (60, 21)
        )

    async def test_streaming_hides_the_web_turn_and_keeps_the_callers_own_call(self):
        backend = FakeBackend()
        chat = self._make_chat_serving(backend)
        chat._generate_chat_stream = _child_stream(
            [
                [
                    # An empty reasoning delta is the K2 thinking frame, and the
                    # built-in name arrives in two pieces.
                    {"delta": {"role": "assistant", "reasoning_content": ""}},
                    _call_delta(0, "web_", call_id="call_ws"),
                    _call_delta(0, "search", arguments='{"query":"sglang"}'),
                    _end_frame("tool_calls", prompt=10, completion=5),
                ],
                [
                    {"delta": {"content": "Grounded "}},
                    {"delta": {"content": "answer."}},
                    _call_delta(
                        1, "get_weather", call_id="call_user", arguments='{"city":"SF"}'
                    ),
                    _end_frame("tool_calls", prompt=25, completion=7),
                ],
            ]
        )
        response = await chat.handle_request(
            self._web_request(
                tools=[CLIENT_TOOL], stream=True, stream_options={"include_usage": True}
            ),
            None,
        )
        payloads, choices, frames = await _stream_out(response)

        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        self.assertEqual(sum(frame.strip() == "data: [DONE]" for frame in frames), 1)
        self.assertEqual(backend.calls, [("search", "sglang")])
        self.assertEqual(
            "".join(choice["delta"].get("content") or "" for choice in choices),
            "Grounded answer.",
        )
        # Only the caller's call reaches it, renumbered over the hidden one.
        streamed = [
            c for choice in choices for c in choice["delta"].get("tool_calls") or []
        ]
        self.assertEqual(
            [(call["index"], call["function"].get("name")) for call in streamed],
            [(0, "get_weather")],
        )
        roles = [choice["delta"].get("role") for choice in choices]
        self.assertEqual(roles.count("assistant"), 1)
        self.assertEqual(choices[0]["delta"]["reasoning_content"], "")
        # Every delta keeps the key the documented reasoning SDK loop reads.
        self.assertTrue(
            all("reasoning_content" in choice["delta"] for choice in choices), payloads
        )
        self.assertEqual(
            [choice["finish_reason"] for choice in choices if choice["finish_reason"]],
            ["tool_calls"],
        )
        usage = [payload["usage"] for payload in payloads if payload.get("usage")][-1]
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (35, 12))
        # The streamed id is the engine rid every turn runs under, so posting
        # it to /abort_request reaches whichever turn is generating.
        converted = chat._convert_to_internal_request.seen
        self.assertEqual({payload["id"] for payload in payloads}, {converted[0].rid})
        self.assertEqual([request.rid for request in converted[1:]], [converted[0].rid])
        self.assertIsNotNone(response.background)

    async def test_a_turn_the_parser_never_closed_runs_no_web_tool(self):
        """Only the parser's own verdict runs a call: running one anyway spends
        a search on truncated arguments and buys an unasked-for generation."""
        for finish_reason in ("stop", "abort"):
            with self.subTest(finish_reason):
                backend = FakeBackend()
                chat = self._make_chat_serving(backend)
                turns = [
                    [
                        _call_delta(0, "web_search", call_id="c", arguments='{"q":1}'),
                        _end_frame(finish_reason),
                    ]
                ]
                chat._generate_chat_stream = _child_stream(turns)
                _, choices, frames = await _stream_out(
                    await chat.handle_request(self._web_request(stream=True), None)
                )
                self.assertEqual((backend.calls, turns), ([], []))
                self.assertEqual(
                    [c["finish_reason"] for c in choices if c["finish_reason"]],
                    [finish_reason],
                )
                self.assertEqual(frames[-1], "data: [DONE]\n\n")

    def test_the_wrap_up_turn_hides_the_built_ins_but_keeps_the_parser_on(self):
        """The last turn may not call a built-in tool, yet still has to parse
        one: dropping them from the request switched the parser off, and a
        <tool_call> the model wrote anyway reached the caller as raw markup."""
        chat = self._make_chat_serving(Mock())
        for label, user_tools in (("no tools", None), ("caller tools", [CLIENT_TOOL])):
            with self.subTest(label):
                merged = chat._merge_builtin_web_tools(
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=user_tools,
                        web_search_options={},
                    )
                )
                turn = chat._web_turn_request(
                    merged,
                    messages=merged.messages,
                    allow_builtins=False,
                    tokens=_WebTokenBudget(remaining_tokens=24, remaining_min_tokens=0),
                    rid="rid-web-tools",
                )
                prompt_tools = (
                    [] if turn.tool_choice == "none" else chat._prompt_tools(turn) or []
                )
                self.assertNotIn(
                    "web_search", [tool["function"]["name"] for tool in prompt_tools]
                )
                self.assertIn("web_search", [tool.function.name for tool in turn.tools])
                self.assertTrue(chat._tool_call_parsing_active(turn))

    async def test_kimi_k2_ids_number_only_the_calls_the_caller_sees(self):
        """K2 ids carry the call's ordinal, and the caller replays no hidden
        one: counting the hidden search gave the first visible call ":1", which
        the caller's one-call history then handed to the next call as well."""
        chat = self._make_chat_serving(Mock())
        chat.tool_call_parser = "kimi_k2"
        calls = [
            ToolCall(
                id=f"functions.{name}:{index}",
                index=index,
                function=FunctionResponse(name=name, arguments="{}"),
            )
            for index, name in enumerate(("web_search", "get_weather"))
        ]

        async def one_mixed_turn(adapted, processed, raw, wire=None):
            return ChatCompletionResponse(
                id="chatcmpl-1",
                model="x",
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", tool_calls=calls),
                        finish_reason="tool_calls",
                    )
                ],
                usage=UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
            )

        chat._chat_completion_response = one_mixed_turn
        result = await chat.handle_request(self._web_request(tools=[CLIENT_TOOL]), None)
        # A turn that also called a client tool runs no web tool of its own.
        self.assertEqual(
            [(call.id, call.index) for call in result.choices[0].message.tool_calls],
            [("functions.get_weather:0", 0)],
        )
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")

    async def test_a_request_the_loop_cannot_run_is_rejected_upfront(self):
        """No query may leave the server for a request the loop cannot serve,
        and nothing it asked for may be dropped once an answer is under way."""
        no_backend = await self._make_chat_serving(None).handle_request(
            self._web_request(), None
        )
        self.assertEqual(no_backend.status_code, 400)

        # Turn 2+ re-renders the prompt, which precomputed ids cannot carry.
        with_input_ids = await self._make_chat_serving(Mock()).handle_request(
            self._web_request(input_ids=[1, 2, 3]), None
        )
        self.assertEqual(json.loads(bytes(with_input_ids.body))["param"], "input_ids")

        # A conversation template raises "Unknown role: tool" on the render
        # that replays the results, after the search has already run.
        conversation_template = self._make_chat_serving(Mock())
        conversation_template.template_manager.chat_template_name = "chatml"
        rejected = await conversation_template.handle_request(self._web_request(), None)
        self.assertEqual(rejected.status_code, 400)

        # Per-generation echoes would carry the suppressed calls' own tokens,
        # or report one hidden turn of an answer that took several.
        for field in (
            "logprobs",
            "return_output_ids_in_sglext",
            "return_prompt_token_ids",
            "return_hidden_states",
        ):
            with self.subTest(field):
                response = await self._make_chat_serving(Mock()).handle_request(
                    self._web_request(**{field: True}), None
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(json.loads(bytes(response.body))["param"], field)

        # The same echo asked for through the supported header, or by the
        # server's own default, is applied after the body is validated.
        raw_request = SimpleNamespace(
            headers={"x-sglext-return-output-ids": "1"}, state=SimpleNamespace()
        )
        by_header = await self._make_chat_serving(Mock()).handle_request(
            self._web_request(), raw_request
        )
        self.assertEqual(
            json.loads(bytes(by_header.body))["param"], "return_output_ids_in_sglext"
        )
        with get_context().override_server_args(return_output_ids=True):
            by_default = await self._make_chat_serving(Mock()).handle_request(
                self._web_request(), None
            )
        self.assertEqual(by_default.status_code, 400)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
