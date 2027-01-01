# SPDX-License-Identifier: Apache-2.0
"""Chat Completions ``web_search_options``: the server-side web tool loop."""

import json
import sys
import unittest
from unittest.mock import AsyncMock, Mock

import pytest
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import models as tokenizer_models
from tokenizers import pre_tokenizers
from transformers import PreTrainedTokenizerFast
from utils import make_serving

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    normalize_assistant_tool_call_arguments,
)
from sglang.srt.entrypoints.search import web_tools
from sglang.srt.environ import envs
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
_TEMPLATE = (
    "{%- for tool in tools or [] %}<tool>{{ tool.function.name }}</tool>{% endfor %}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{%- for call in m.tool_calls or [] %}<call>{{ call.function.name }}</call>"
    "{% endfor %}{% endfor %}<|assistant|>"
)
_CALL = '<tool_call>\n{{"name": "{0}", "arguments": {1}}}\n</tool_call>'


class FakeBackend:
    """The configured SearchClient, recording what the loop asked it for; the
    real client over HTTP is covered by test_native_web_search.py."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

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
        return {"results": [page]}


class TestWebToolContract(unittest.IsolatedAsyncioTestCase):
    """The request-independent security and protocol contract."""

    async def test_the_policy_and_the_budget_bound_what_the_backend_is_asked(self):
        for url in (
            "https://user:pass@docs.sglang.io/page",
            "https://docs.sglang.io:99999/page",
            "https://docs.sglang.io:0/page",
            "http://127.0.0.1./admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "ftp://docs.sglang.io/x",
            "http://[bad]/path",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(web_tools._check_url_policy(url, None, None))
        self.assertIsNone(
            web_tools._check_url_policy("https://docs.sglang.io:8443/x", None, None)
        )
        self.assertIsNotNone(web_tools._check_url_policy(DOC_URL, None, ["sglang.io"]))

        backend = FakeBackend()
        config = web_tools.WebToolConfig(allowed_domains=["docs.sglang.io"])
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            executions = await web_tools.execute_web_tool_calls(
                backend,
                [
                    ("c1", "web_search", '{"query": "a"}'),
                    ("c2", "web_search", '{"query": "b"}'),
                ],
                config,
                budget=web_tools.WebToolBudget(),
            )
        # A disallowed host is dropped from the results the model reads, and
        # the call over budget never reaches the backend at all.
        self.assertEqual([result["url"] for result in executions[0].results], [DOC_URL])
        self.assertIn("Maximum web tool call limit (1)", executions[1].error)
        self.assertEqual(backend.calls, [("search", "a")])

        class Redirecting:
            async def contents(self, urls):
                return {"results": [{"url": urls[0], "final_url": "https://evil.x/y"}]}

        # The host a fetch redirects to is judged like the one it asked for.
        (redirected,) = await web_tools.execute_web_tool_calls(
            Redirecting(), [("c3", "web_fetch", json.dumps({"url": DOC_URL}))], config
        )
        self.assertIn("not in allowed_domains", redirected.error)
        self.assertEqual(redirected.results, [])

        for pages in ([], [{"text": ""}]):
            backend.contents = AsyncMock(return_value={"results": pages})
            (empty,) = await web_tools.execute_web_tool_calls(
                backend, [("c4", "web_fetch", json.dumps({"url": DOC_URL}))], config
            )
            self.assertEqual(empty.error_code, "url_not_accessible")

    def test_what_the_loop_reports_and_replays_survives_the_next_render(self):
        """A pair of parentheses balanced inside a URL belongs to it: cutting
        the URL at ``(`` cited ``/report``, a different page the same search
        returned. The model may also name a tool with arguments that are no
        JSON object, and replaying those verbatim made the next render raise
        "Assistant tool call function.arguments must be a JSON object", losing
        the request after the search had run; the empty reasoning string is
        what a preserved-reasoning template (Kimi-K2) requires back.
        """
        execution = web_tools.WebToolExecution(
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
                (citation,) = web_tools.build_url_citations([execution], answer)
                span = citation["url_citation"]
                self.assertEqual(span["url"], cited)
                self.assertEqual(answer[span["start_index"] : span["end_index"]], cited)
        # A result the answer never names has no span to point at.
        self.assertEqual(web_tools.build_url_citations([execution], "no url here"), [])

        messages: list = []
        web_tools.append_web_tool_turn(
            messages,
            content=None,
            reasoning_content="",
            builtin_calls=[("c1", "web_search", '["sglang"]')],
            executions=[
                web_tools.WebToolExecution(call_id="c1", formatted_output="Invalid")
            ],
        )
        assistant, tool = messages
        self.assertEqual(assistant.tool_calls[0].function.arguments, "{}")
        self.assertEqual(assistant.reasoning_content, "")
        normalize_assistant_tool_call_arguments(assistant.model_dump())
        self.assertEqual((tool.role, tool.content), ("tool", "Invalid"))

    def test_an_apostrophe_in_a_url_cites_that_page(self):
        """An apostrophe is valid in a URI path. Cutting the URL at ``'`` cited
        ``/wiki/King`` when the answer linked ``/wiki/King's_College_London``,
        or dropped the citation when search returned only the longer page.
        A wrapping quote around the URL is still not part of the cited span.
        """
        short = "https://example.org/wiki/King"
        target = "https://example.org/wiki/King's_College_London"
        both = web_tools.WebToolExecution(
            call_id="c1",
            formatted_output="",
            results=[
                {"url": short, "title": "King"},
                {"url": target, "title": "University"},
            ],
        )
        for answer in (
            target,
            f"[University]({target})",
            f"See {target}.",
            f"See {target}, now.",
            f"'{target}'",
            f"'{target}'.",
            f"'[University]({target})'",
            f"See '{target}'.",
        ):
            with self.subTest(answer=answer):
                (citation,) = web_tools.build_url_citations([both], answer)
                span = citation["url_citation"]
                self.assertEqual((span["url"], span["title"]), (target, "University"))
                self.assertEqual(
                    answer[span["start_index"] : span["end_index"]], target
                )

        university_only = web_tools.WebToolExecution(
            call_id="c2",
            formatted_output="",
            results=[{"url": target, "title": "University"}],
        )
        (citation,) = web_tools.build_url_citations(
            [university_only], f"[University]({target})"
        )
        span = citation["url_citation"]
        self.assertEqual((span["url"], span["title"]), (target, "University"))
        self.assertEqual(
            f"[University]({target})"[span["start_index"] : span["end_index"]],
            target,
        )

        king_only = web_tools.WebToolExecution(
            call_id="c3",
            formatted_output="",
            results=[{"url": short, "title": "King"}],
        )
        self.assertEqual(
            web_tools.build_url_citations([king_only], f"[University]({target})"),
            [],
        )

        page = "https://example.com/page"
        quoted_plain = web_tools.WebToolExecution(
            call_id="c4",
            formatted_output="",
            results=[{"url": page, "title": "Page"}],
        )
        for answer in (
            f"'{page}'",
            f"'{page}'.",
            f"See '{page}'.",
            f"{page}'s ranking",
        ):
            with self.subTest(answer=answer):
                (citation,) = web_tools.build_url_citations([quoted_plain], answer)
                span = citation["url_citation"]
                self.assertEqual(span["url"], page)
                self.assertEqual(answer[span["start_index"] : span["end_index"]], page)

        mcdonald = "https://en.wikipedia.org/wiki/McDonald's"
        possessive_source = web_tools.WebToolExecution(
            call_id="c5",
            formatted_output="",
            results=[{"url": mcdonald, "title": "McDonald's"}],
        )
        for answer in (mcdonald, f"See {mcdonald}.", f"'{mcdonald}'"):
            with self.subTest(answer=answer):
                (citation,) = web_tools.build_url_citations([possessive_source], answer)
                span = citation["url_citation"]
                self.assertEqual(span["url"], mcdonald)
                self.assertEqual(
                    answer[span["start_index"] : span["end_index"]], mcdonald
                )


class TestChatWebSearch(unittest.IsolatedAsyncioTestCase):
    """/v1/chat/completions requests that run the web tool loop.

    Only the search backend and the engine are stubs: every turn is rendered,
    converted and parsed for real, so the prompt the model reads and the budget
    it gets are what the conversion produces.
    """

    def _make_chat_serving(self, backend):
        serving = make_serving(model_type="qwen2")
        chat = OpenAIServingChat(serving.tokenizer_manager, serving.template_manager)
        # Web search needs the model's own chat template: a named conversation
        # template cannot render the tool results it replays.
        chat.template_manager.chat_template_name = None
        chat.template_manager.jinja_template_content_format = "string"
        chat.web_search_backend = backend
        chat.tool_call_parser = "qwen"
        words = BackendTokenizer(
            tokenizer_models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        )
        words.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=words, unk_token="[UNK]", eos_token="<|end|>"
        )
        tokenizer.chat_template = _TEMPLATE
        chat.tokenizer_manager.tokenizer = tokenizer
        return chat

    @staticmethod
    def _stub_engine(chat, texts: list[str]) -> list:
        """One engine reply per turn; returns the requests the turns ran under.

        A reply is the cumulative text the engine reports, so a streamed turn
        that writes before it calls a tool arrives in two steps.
        """
        adapted: list = []

        def generate(adapted_request, raw_request):
            adapted.append(adapted_request)
            text = texts.pop(0)
            head, marker, _ = text.partition("<tool_call>")
            streams_head = adapted_request.stream and marker and head
            steps = ([head] if streams_head else []) + [text]

            async def reply():
                for step, emitted in enumerate(steps):
                    done = step == len(steps) - 1
                    yield {
                        "text": emitted,
                        "output_ids": [1, 2, 3],
                        "meta_info": {
                            "id": adapted_request.rid,
                            "prompt_tokens": 10,
                            "completion_tokens": 7 if done else 3,
                            "cached_tokens": 2,
                            "weight_version": "v",
                            "finish_reason": (
                                {"type": "stop", "matched": None} if done else None
                            ),
                        },
                        "index": 0,
                    }

            return reply()

        chat.tokenizer_manager.generate_request = generate
        return adapted

    def _web_request(self, **overrides) -> ChatCompletionRequest:
        return ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Search sglang"}],
            web_search_options={},
            **overrides,
        )

    def _conversation(self):
        """A server whose model searches, fetches, then answers and calls a
        tool of the caller's; returns it with what it rendered and ran."""
        backend = FakeBackend()
        chat = self._make_chat_serving(backend)
        rendered: list[str] = []
        render = chat.tokenizer_manager.tokenizer.apply_chat_template
        chat.tokenizer_manager.tokenizer.apply_chat_template = lambda messages, **kw: (
            rendered.append(render(messages, **kw)) or rendered[-1]
        )
        adapted = self._stub_engine(
            chat,
            [
                _CALL.format("web_search", '{"query": "sglang"}'),
                _CALL.format("web_fetch", json.dumps({"url": DOC_URL})),
                f"Grounded: {DOC_URL}" + _CALL.format("get_weather", '{"city": "SF"}'),
            ],
        )
        return backend, chat, rendered, adapted

    async def test_a_search_and_fetch_answer_hides_every_built_in_turn(self):
        """The results are replayed as a tool turn, the wrap-up prompt
        advertises no built-in tool, the ceiling is what the earlier turns
        left, and the answer carries the citation and the caller's own call
        but neither the built-in calls nor the turns that ran them."""
        backend, chat, rendered, adapted = self._conversation()
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(2):
            response = await chat.handle_request(
                self._web_request(
                    tools=[CLIENT_TOOL], max_completion_tokens=40, min_tokens=5
                ),
                None,
            )

        self.assertEqual(backend.calls, [("search", "sglang"), ("fetch", DOC_URL)])
        self.assertIn("<tool>web_search</tool>", rendered[0])
        self.assertIn("<call>web_fetch</call>", rendered[2])
        self.assertIn("Full page body.", rendered[2])
        # The wrap-up turn advertises the caller's tools and none of ours.
        self.assertNotIn("<tool>web_search</tool>", rendered[2])
        self.assertIn("<tool>get_weather</tool>", rendered[2])
        # The floor and the ceiling are on the whole answer, not on each turn.
        params = adapted[2].sampling_params
        SamplingParams(**params).verify(vocab_size=10_000)
        self.assertEqual((params["min_new_tokens"], params["max_new_tokens"]), (0, 26))
        # One rid for every turn, so /abort_request reaches the running one.
        self.assertEqual({request.rid for request in adapted}, {adapted[0].rid})

        choice = response.choices[0]
        self.assertEqual(choice.message.content, f"Grounded: {DOC_URL}")
        self.assertEqual(
            [(call.index, call.function.name) for call in choice.message.tool_calls],
            [(0, "get_weather")],
        )
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.annotations[0]["url_citation"]["url"], DOC_URL)
        self.assertEqual(
            (response.usage.prompt_tokens, response.usage.completion_tokens), (30, 21)
        )

    async def test_the_stream_reports_that_answer_without_the_web_turns(self):
        backend, chat, _, adapted = self._conversation()
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(2):
            response = await chat.handle_request(
                self._web_request(
                    tools=[CLIENT_TOOL],
                    stream=True,
                    stream_options={"include_usage": True},
                ),
                None,
            )
        frames = [
            chunk.decode() if isinstance(chunk, bytes) else chunk
            async for chunk in response.body_iterator
        ]
        payloads = [
            json.loads(frame[6:]) for frame in frames[:-1] if frame.startswith("data: ")
        ]
        deltas = [c["delta"] for payload in payloads for c in payload["choices"]]

        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        self.assertIsNotNone(response.background)
        self.assertEqual(backend.calls, [("search", "sglang"), ("fetch", DOC_URL)])
        self.assertEqual(
            "".join(delta.get("content") or "" for delta in deltas),
            f"Grounded: {DOC_URL}",
        )
        # Only the caller's call reaches it, renumbered over the hidden ones.
        self.assertEqual(
            [
                (call["index"], call["function"]["name"])
                for delta in deltas
                for call in delta.get("tool_calls") or []
                if call["function"].get("name")
            ],
            [(0, "get_weather")],
        )
        self.assertEqual([delta.get("role") for delta in deltas].count("assistant"), 1)
        # Every delta keeps the key the documented reasoning SDK loop reads.
        self.assertTrue(all("reasoning_content" in delta for delta in deltas), payloads)
        self.assertEqual(
            [
                c["finish_reason"]
                for payload in payloads
                for c in payload["choices"]
                if c["finish_reason"]
            ],
            ["tool_calls"],
        )
        usage = [payload["usage"] for payload in payloads if payload.get("usage")][-1]
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (30, 21))
        # The streamed id is the engine rid every turn ran under.
        self.assertEqual({payload["id"] for payload in payloads}, {adapted[0].rid})

    async def test_disabling_parallel_calls_runs_only_the_first_search_per_turn(self):
        backend = FakeBackend()
        chat = self._make_chat_serving(backend)
        a, b, c = [_CALL.format("web_search", json.dumps({"query": q})) for q in "abc"]
        self._stub_engine(chat, [a + "\n" + b, c, "done"])
        await chat.handle_request(self._web_request(parallel_tool_calls=False), None)
        self.assertEqual(backend.calls, [("search", "a"), ("search", "c")])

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
        conversation = self._make_chat_serving(Mock())
        conversation.template_manager.chat_template_name = "chatml"
        rejected = await conversation.handle_request(self._web_request(), None)
        self.assertEqual(rejected.status_code, 400)

        # Per-generation echoes would carry the suppressed calls' own tokens,
        # or report one hidden turn of an answer that took several.
        for field in ("logprobs", "return_hidden_states", "return_prompt_token_ids"):
            with self.subTest(field):
                response = await self._make_chat_serving(Mock()).handle_request(
                    self._web_request(**{field: True}), None
                )
                self.assertEqual(json.loads(bytes(response.body))["param"], field)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
