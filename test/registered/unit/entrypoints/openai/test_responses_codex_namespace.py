# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import unittest
from unittest.mock import Mock

from utils import (
    engine_chunk,
    event_payloads,
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
from sglang.srt.entrypoints.openai.responses_tools.beam import BeamToolAdapter
from sglang.srt.entrypoints.openai.responses_tools.minicpm import MiniCPMToolAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


CODEX_MULTI_AGENT_NAMESPACE = {
    "type": "namespace",
    "name": "multi_agent_v1",
    "description": "Multi-agent tools",
    "tools": [
        {
            "type": "function",
            "name": "spawn_agent",
            "description": "Spawn a subagent",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
        {
            "type": "function",
            "name": "wait_agent",
            "description": "Wait for subagents to complete",
            "parameters": {
                "type": "object",
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"}},
                    "timeout_ms": {"type": "integer"},
                },
                "required": ["targets"],
            },
        },
    ],
}


def _make_minicpm_serving():
    serving = make_serving(model_type="minicpm5_moe")
    serving.tool_call_parser = "minicpm5"
    serving.reasoning_parser = None
    return serving


class CodexNamespaceAdapterTestCase(CustomTestCase):
    def test_create_responses_translates_tools_only_for_adapted_models(self):
        seen = {}

        async def stop(request, prev_response, tokenizer, *, tool_adapter=None):
            seen["tools"] = [tool.name for tool in request.tools]
            seen["adapter"] = tool_adapter
            raise ValueError("stop before generation")

        for model_type, tool_names, adapter_cls in (
            (
                "minicpm5_moe",
                ["multi_agent_v1__spawn_agent", "multi_agent_v1__wait_agent"],
                MiniCPMToolAdapter,
            ),
            (
                "beam",
                ["multi_agent_v1__spawn_agent", "multi_agent_v1__wait_agent"],
                BeamToolAdapter,
            ),
            ("llama", ["multi_agent_v1"], type(None)),
            ("minicpm3", ["multi_agent_v1"], type(None)),
        ):
            with self.subTest(model_type=model_type):
                serving = make_serving(model_type=model_type)
                serving._make_request = stop
                request = ResponsesRequest(
                    model="x",
                    input="Ask a subagent to calculate 1+1.",
                    tools=[CODEX_MULTI_AGENT_NAMESPACE],
                    store=False,
                )
                asyncio.run(serving.create_responses(request))
                self.assertEqual(seen["tools"], tool_names)
                self.assertIsInstance(seen["adapter"], adapter_cls)

    def test_search_results_merge_precedence_and_collisions(self):
        serving = _make_minicpm_serving()
        spawn, wait = CODEX_MULTI_AGENT_NAMESPACE["tools"]
        first = {**CODEX_MULTI_AGENT_NAMESPACE, "tools": [spawn]}
        second = {
            **CODEX_MULTI_AGENT_NAMESPACE,
            "tools": [{**spawn, "description": "later"}, wait],
        }
        request = ResponsesRequest(
            model="x",
            input=[
                {"role": "user", "content": "Find tools."},
                {"type": "tool_search_call", "call_id": "ts_1", "arguments": {}},
                {"type": "tool_search_output", "tools": [first]},
                {"type": "tool_search_output", "tools": [second]},
            ],
            tools=[{"type": "tool_search"}],
            tool_choice={
                "type": "function",
                "namespace": "multi_agent_v1",
                "name": "wait_agent",
            },
        )
        original = request.model_dump()
        translated, adapter = MiniCPMToolAdapter.from_request(
            request, tool_call_parser="minicpm5"
        )
        functions = [t for t in translated.tools if t.type == "function"]
        self.assertEqual(
            [t.name for t in functions],
            ["multi_agent_v1__spawn_agent", "multi_agent_v1__wait_agent"],
        )
        self.assertEqual(functions[0].description.split("\n")[-1], spawn["description"])
        self.assertEqual(
            translated.tool_choice,
            {"type": "function", "name": "multi_agent_v1__wait_agent"},
        )
        self.assertEqual(request.model_dump(), original)
        self.assertEqual(translated._tool_state.public_tools, request.tools)
        self.assertEqual(
            serving._construct_input_messages(translated, tool_adapter=adapter),
            [{"role": "user", "content": "Find tools."}],
        )

        custom = {"type": "custom", "name": "execute", "format": {"type": "text"}}
        search_custom = {
            "type": "tool_search_output",
            "tools": [
                {
                    **CODEX_MULTI_AGENT_NAMESPACE,
                    "tools": [
                        {**spawn, "parameters": {"type": "object", "properties": {}}},
                        wait,
                        custom,
                    ],
                }
            ],
        }
        declared_req = ResponsesRequest(
            model="x",
            input=[search_custom, search_custom],
            tools=[{**CODEX_MULTI_AGENT_NAMESPACE, "tools": [spawn]}],
        )
        merged, _ = MiniCPMToolAdapter.from_request(
            declared_req, tool_call_parser="minicpm5"
        )
        self.assertEqual(
            [(t.type, t.name) for t in merged.tools],
            [
                ("function", "multi_agent_v1__spawn_agent"),
                ("function", "multi_agent_v1__wait_agent"),
                ("custom", "multi_agent_v1__execute"),
            ],
        )
        self.assertEqual(merged.tools[0].parameters, spawn["parameters"])
        self.assertEqual(merged._tool_state.public_tools, declared_req.tools)

        for colliding in (
            [{"type": "function", "name": "multi_agent_v1__execute"}],
            [
                {
                    **CODEX_MULTI_AGENT_NAMESPACE,
                    "tools": [{"type": "function", "name": "execute"}],
                }
            ],
            [CODEX_MULTI_AGENT_NAMESPACE, CODEX_MULTI_AGENT_NAMESPACE],
        ):
            with self.subTest(colliding=colliding):
                with self.assertRaises(ValueError):
                    MiniCPMToolAdapter.from_request(
                        ResponsesRequest(
                            model="x", input=[search_custom], tools=colliding
                        ),
                        tool_call_parser="minicpm5",
                    )

    def test_xml_namespace_roundtrip(self):
        serving = _make_minicpm_serving()
        serving.reasoning_parser = "qwen3"
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        serving.template_manager.jinja_template_content_format = "string"
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        serving.tokenizer_manager.abort_request = Mock()
        expected_msg = "Calculate 1+1 (ignore </function> literal)"
        xml_head = (
            '<think>Spawning.</think>\n\n<function name="multi_agent_v1__spawn_agent">'
        )
        xml_full = (
            f"{xml_head}"
            f'<param name="message"><![CDATA[{expected_msg}]]></param>'
            "</function>"
        )

        async def generate(*args, **kwargs):
            yield engine_chunk(xml_head, 4)
            yield engine_chunk(xml_full, 12, finish=True)

        serving.tokenizer_manager.generate_request.side_effect = generate

        async def run():
            for stream in (False, True):
                with self.subTest(stream=stream):
                    req = ResponsesRequest(
                        model="x",
                        input=[
                            {"role": "user", "content": "Spawn a subagent."},
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_1",
                                "name": "spawn_agent",
                                "namespace": "multi_agent_v1",
                                "arguments": '{"message": "prev"}',
                            },
                            {
                                "type": "function_call_output",
                                "call_id": "call_1",
                                "output": '{"agent_id":"a0"}',
                            },
                        ],
                        tools=[CODEX_MULTI_AGENT_NAMESPACE],
                        store=False,
                        stream=stream,
                    )
                    resp = await serving.create_responses(req)
                    call_args = serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                    assistant_msgs = [
                        m for m in call_args.args[0] if m.get("role") == "assistant"
                    ]
                    self.assertEqual(
                        assistant_msgs[0]["tool_calls"][0]["function"]["name"],
                        "multi_agent_v1__spawn_agent",
                    )
                    if stream:
                        payloads = event_payloads([ev async for ev in resp])
                        added = [
                            p["item"]
                            for p in payloads
                            if p["type"] == "response.output_item.added"
                            and p["item"]["type"] == "function_call"
                        ]
                        self.assertEqual(
                            [(it["namespace"], it["name"]) for it in added],
                            [("multi_agent_v1", "spawn_agent")],
                        )
                        dumped = [
                            p for p in payloads if p["type"] == "response.completed"
                        ][0]["response"]
                    else:
                        dumped = resp.model_dump()
                    calls = [
                        it for it in dumped["output"] if it["type"] == "function_call"
                    ]
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["namespace"], "multi_agent_v1")
                    self.assertEqual(calls[0]["name"], "spawn_agent")
                    self.assertEqual(
                        json.loads(calls[0]["arguments"]), {"message": expected_msg}
                    )
                    self.assertEqual(dumped["tools"][0]["type"], "namespace")
                    self.assertEqual(dumped["tools"][0]["name"], "multi_agent_v1")

        asyncio.run(run())

    def test_stored_search_tools_match_full_replay_for_named_calls(self):
        serving = _make_minicpm_serving()
        serving.enable_response_store = True
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        serving.template_manager.jinja_template_content_format = "string"
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        serving.tokenizer_manager.abort_request = Mock()
        generated = []

        async def generate(*args, **kwargs):
            generated.append(args)
            text = (
                "Ready."
                if len(generated) == 1
                else '[{"name":"multi_agent_v1__wait_agent","parameters":{"targets":["a1"]}}]'
            )
            yield engine_chunk(text, finish=True)

        serving.tokenizer_manager.generate_request.side_effect = generate
        first_input = [
            {"role": "user", "content": "Find the agent tools."},
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "tools": [CODEX_MULTI_AGENT_NAMESPACE],
            },
        ]
        search_tools = [{"type": "tool_search"}]
        choice = {
            "type": "function",
            "namespace": "multi_agent_v1",
            "name": "wait_agent",
        }

        async def run_request(request):
            response = await serving.create_responses(request)
            if request.stream:
                payloads = event_payloads([ev async for ev in response])
                completed = [p for p in payloads if p["type"] == "response.completed"]
                self.assertEqual(len(completed), 1)
                return completed[0]["response"]
            self.assertFalse(
                hasattr(response, "status_code"), getattr(response, "body", None)
            )
            return response.model_dump()

        async def run():
            first = await run_request(
                ResponsesRequest(
                    model="x", input=first_input, tools=search_tools, store=True
                )
            )
            response_id = first["id"]
            history = list(serving.msg_store[response_id])
            for stream in (False, True):
                with self.subTest(stream=stream):
                    next_input = [{"role": "user", "content": "Wait for a1."}]
                    replay = await run_request(
                        ResponsesRequest(
                            model="x",
                            input=[*first_input, *first["output"], *next_input],
                            tools=search_tools,
                            tool_choice=choice,
                            store=False,
                            stream=stream,
                        )
                    )
                    replay_call = serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                    stored = await run_request(
                        ResponsesRequest(
                            model="x",
                            input=next_input,
                            previous_response_id=response_id,
                            tools=search_tools,
                            tool_choice=choice,
                            store=False,
                            stream=stream,
                        )
                    )
                    self.assertEqual(
                        serving.tokenizer_manager.tokenizer.apply_chat_template.call_args,
                        replay_call,
                    )
                    for response in (replay, stored):
                        calls = [
                            it
                            for it in response["output"]
                            if it["type"] == "function_call"
                        ]
                        self.assertEqual(len(calls), 1)
                        self.assertEqual(calls[0]["namespace"], "multi_agent_v1")
                        self.assertEqual(calls[0]["name"], "wait_agent")
                        self.assertEqual(
                            json.loads(calls[0]["arguments"]), {"targets": ["a1"]}
                        )
                        self.assertEqual(response["tools"], first["tools"])
                    self.assertEqual(serving.msg_store[response_id], history)
            self.assertEqual(len(generated), 5)

        asyncio.run(run())

    def test_previous_response_errors_are_checked_before_loading_history(self):
        serving = _make_minicpm_serving()
        serving.enable_response_store = True
        for response_id, status in (("invalid", 400), ("resp_missing", 404)):
            with self.subTest(response_id=response_id):
                request = ResponsesRequest(
                    model="x",
                    input="Continue.",
                    previous_response_id=response_id,
                    tools=[{"type": "tool_search"}],
                    tool_choice={
                        "type": "function",
                        "namespace": "files",
                        "name": "read",
                    },
                )
                response = asyncio.run(serving.create_responses(request))
                self.assertEqual(response.status_code, status)
        serving.enable_response_store = False
        response = asyncio.run(
            serving.create_responses(
                ResponsesRequest(
                    model="x", input="Continue.", previous_response_id="resp_missing"
                )
            )
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            json.loads(response.body)["error"]["param"], "previous_response_id"
        )


if __name__ == "__main__":
    unittest.main()
