# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest

import orjson
from sglang.srt.entrypoints.openai.protocol import (
    MessageProcessingResult,
    ResponsesRequest,
    ResponsesResponse,
)
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.web_tools import extract_responses_web_tool_config
from sglang.test.ci.ci_register import register_cpu_ci
from test_chat_web_search import start_mock_search_server
from utils import make_serving

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestResponsesWebToolConfigExtraction(unittest.TestCase):
    def test_collision_aliasing_and_filters(self):
        req = ResponsesRequest(
            model="x",
            input="hello",
            tools=[
                {
                    "type": "function",
                    "name": "web_search",
                    "parameters": {"type": "object"},
                },
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["docs.sglang.io"]},
                    "user_location": {"country": "US"},
                    "search_context_size": "high",
                },
            ],
        )
        cfg = extract_responses_web_tool_config(req.tools, {"web_search"})
        self.assertIsNotNone(cfg)
        self.assertTrue(cfg.enable_search)
        self.assertTrue(cfg.enable_fetch)
        self.assertNotEqual(cfg.search_tool_name, "web_search")
        self.assertEqual(cfg.fetch_tool_name, "web_fetch")
        self.assertEqual(cfg.search_allowed_domains, ["docs.sglang.io"])
        self.assertEqual(cfg.fetch_allowed_domains, ["docs.sglang.io"])
        self.assertEqual(cfg.num_results, 20)


class TestResponsesAllModelsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_non_harmony_serving(self, backend, *, tool_call_parser="qwen"):
        serving = make_serving(model_type="qwen2")
        serving.web_search_backend = backend
        serving.tool_call_parser = tool_call_parser
        serving._process_messages = lambda chat_req, is_mm, output_constrained=False: (
            MessageProcessingResult(
                prompt=json.dumps(
                    {
                        "messages": [
                            m.model_dump() if hasattr(m, "model_dump") else m
                            for m in chat_req.messages
                        ],
                        "tools": [t.function.name for t in (chat_req.tools or [])],
                    }
                ),
                prompt_ids=[1, 2, 3],
                image_data=None,
                video_data=None,
                audio_data=None,
                modalities=[],
                stop=[],
                tool_call_constraint=None,
                skip_special_tokens=True,
                require_reasoning=False,
            )
        )
        return serving

    async def test_non_streaming_search_then_fetch_then_answer(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient(
                "test-key", config=EpochalSearchConfig(num_results=5), base_url=base_url
            )
            try:
                serving = self._make_non_harmony_serving(client)
                turn_outputs = [
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang"}}\n</tool_call>',
                    '<tool_call>\n{"name": "web_fetch", "arguments": {"url": "https://docs.sglang.io/web-search"}}\n</tool_call>',
                    "SGLang supports both web_search and web_fetch across all models.",
                ]
                prompts_seen: list[dict] = []
                orig_process = serving._process_messages

                def record_process(chat_req, is_mm, output_constrained=False):
                    prompts_seen.append(
                        {
                            "messages": [
                                m.model_dump() if hasattr(m, "model_dump") else m
                                for m in chat_req.messages
                            ],
                            "tools": [t.function.name for t in (chat_req.tools or [])],
                        }
                    )
                    return orig_process(
                        chat_req, is_mm, output_constrained=output_constrained
                    )

                serving._process_messages = record_process

                def fake_generate(adapted_request, raw_request):
                    text = turn_outputs.pop(0)

                    async def _gen():
                        yield {
                            "text": text,
                            "meta_info": {
                                "prompt_tokens": 10,
                                "completion_tokens": 5,
                                "cached_tokens": 0,
                                "reasoning_tokens": 0,
                                "finish_reason": {"type": "stop"},
                            },
                        }

                    return _gen()

                serving.tokenizer_manager.generate_request.side_effect = fake_generate

                req = ResponsesRequest(
                    model="x",
                    input="Does SGLang support built-in web search?",
                    tools=[{"type": "web_search"}],
                    store=True,
                )
                resp = await serving.create_responses(req)
                self.assertIsInstance(
                    resp,
                    ResponsesResponse,
                    msg=getattr(resp, "body", b"").decode(errors="replace"),
                )
                self.assertEqual(resp.status, "completed")
                self.assertEqual(
                    [item.type for item in resp.output],
                    ["web_search_call", "web_search_call", "message"],
                )
                self.assertEqual(resp.output[0].action.type, "search")
                self.assertEqual(resp.output[0].action.query, "sglang")
                self.assertEqual(resp.output[1].action.type, "open_page")
                self.assertEqual(
                    resp.output[1].action.url, "https://docs.sglang.io/web-search"
                )
                self.assertIn(
                    "web_search and web_fetch",
                    resp.output[2].content[0].text,
                )
                self.assertEqual(resp.usage.prompt_tokens, 30)
                self.assertEqual(resp.usage.completion_tokens, 15)
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
                self.assertIn("web_search", prompts_seen[0]["tools"])
                self.assertIn("web_fetch", prompts_seen[0]["tools"])
                self.assertIn(
                    "Native web search works",
                    prompts_seen[1]["messages"][-1]["content"],
                )
                self.assertIn(
                    "Full page body",
                    prompts_seen[2]["messages"][-1]["content"],
                )

                replayed = serving._normalize_response_message_for_chat(
                    resp.output[0].model_dump()
                )
                self.assertIsNone(replayed)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_emits_web_search_call_events_without_leaking_function_calls(
        self,
    ):
        runner, base_url, _ = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                serving = self._make_non_harmony_serving(client)
                turn_outputs = [
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang"}}\n</tool_call>',
                    "Final grounded answer.",
                ]
                seen_streams: list[bool] = []

                def fake_generate(adapted_request, raw_request):
                    seen_streams.append(adapted_request.stream)
                    text = turn_outputs.pop(0)

                    async def _gen():
                        yield {
                            "text": text,
                            "meta_info": {
                                "prompt_tokens": 12,
                                "completion_tokens": 4,
                                "cached_tokens": 0,
                                "reasoning_tokens": 0,
                                "finish_reason": {"type": "stop"},
                            },
                        }

                    return _gen()

                serving.tokenizer_manager.generate_request.side_effect = fake_generate

                req = ResponsesRequest(
                    model="x",
                    input="What is SGLang?",
                    tools=[{"type": "web_search"}],
                    stream=True,
                )
                stream = await serving.create_responses(req)
                events = []
                async for frame in stream:
                    data_line = next(
                        line[6:]
                        for line in frame.splitlines()
                        if line.startswith("data: ")
                    )
                    events.append(orjson.loads(data_line))

                # Each turn must generate non-streaming so incremental deltas cannot
                # truncate tool-call markup before parsing.
                self.assertEqual(seen_streams, [False, False])
                types = [e["type"] for e in events]
                self.assertEqual(types[0], "response.created")
                self.assertEqual(types[1], "response.in_progress")
                self.assertIn("response.web_search_call.in_progress", types)
                self.assertIn("response.web_search_call.searching", types)
                self.assertIn("response.web_search_call.completed", types)
                self.assertIn("response.output_text.delta", types)
                self.assertEqual(types[-1], "response.completed")
                self.assertEqual(
                    [e["sequence_number"] for e in events], list(range(len(events)))
                )
                for e in events:
                    item = e.get("item")
                    if isinstance(item, dict):
                        self.assertNotEqual(item.get("type"), "function_call")
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_validation_and_token_budget_exhaustion(self):
        serving_no_backend = self._make_non_harmony_serving(None)
        req = ResponsesRequest(model="x", input="hi", tools=[{"type": "web_search"}])
        res = await serving_no_backend.create_responses(req)
        body = orjson.loads(res.body)
        self.assertEqual(res.status_code, 400)
        self.assertIn("SGLANG_WEB_SEARCH_PROVIDER", body["error"]["message"])

        client = EpochalClient("test-key")
        try:
            serving_no_parser = self._make_non_harmony_serving(
                client, tool_call_parser=None
            )
            res2 = await serving_no_parser.create_responses(req)
            body2 = orjson.loads(res2.body)
            self.assertEqual(res2.status_code, 400)
            self.assertIn("--tool-call-parser", body2["error"]["message"])

            serving = self._make_non_harmony_serving(client)
            serving.enable_response_store = True
            bg_req = ResponsesRequest(
                model="x",
                input="hi",
                tools=[{"type": "web_search"}],
                background=True,
            )
            bg_res = await serving.create_responses(bg_req)
            self.assertEqual(bg_res.status_code, 400)
            self.assertIn("background", orjson.loads(bg_res.body)["error"]["message"])

            # Exhausting max_output_tokens on turn 0 terminates incomplete without
            # looping or executing tool calls.
            def fake_exhausted(adapted_request, raw_request):
                async def _gen():
                    yield {
                        "text": '<tool_call>\n{"name": "web_search", "arguments": {"query": "x"}}\n</tool_call>',
                        "meta_info": {
                            "prompt_tokens": 10,
                            "completion_tokens": 20,
                            "cached_tokens": 0,
                            "reasoning_tokens": 0,
                            "finish_reason": {"type": "length"},
                        },
                    }

                return _gen()

            serving.tokenizer_manager.generate_request.side_effect = fake_exhausted
            capped_req = ResponsesRequest(
                model="x",
                input="hi",
                tools=[{"type": "web_search"}],
                max_output_tokens=20,
            )
            capped_res = await serving.create_responses(capped_req)
            self.assertIsInstance(capped_res, ResponsesResponse)
            self.assertEqual(capped_res.status, "incomplete")
            self.assertEqual(serving.tokenizer_manager.generate_request.call_count, 1)
        finally:
            await client.close()


if __name__ == "__main__":
    sys.exit(unittest.main())
