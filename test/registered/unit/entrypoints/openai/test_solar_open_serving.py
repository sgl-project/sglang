"""CPU coverage of the Solar Open tool-call IDs at the serving boundary."""

import json
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

from utils import StreamFixture, engine_chunk, find_completed_event, make_serving

from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSolarOpenServing(CustomTestCase):
    def setUp(self):
        self.server = SimpleNamespace(
            tool_call_parser="solar_open",
            tokenizer_manager=SimpleNamespace(tokenizer=None),
        )
        self.server._process_tool_call_id = MethodType(
            OpenAIServingChat._process_tool_call_id, self.server
        )
        self.tools = [function_tool(name="example", parameters={"type": "object"})]

    def test_model_generated_id_is_replayed(self):
        result = OpenAIServingChat._process_tool_calls(
            self.server,
            "<|tool_calls|><|tool_call:begin|>a1b2c3d4e5<|tool_call:name|>example"
            "<|tool_call:args|>{}<|tool_call:end|><|calls|>",
            self.tools,
            {"type": "stop"},
            tool_choice="auto",
        )
        self.assertEqual(len(result.tool_calls), 1)
        call = result.tool_calls[0]
        self.assertEqual(call.id, "a1b2c3d4e5")
        self.assertEqual(json.loads(call.function.arguments), {})
        item = OpenAIServingResponses._make_tool_call_item(
            call.function.name, call.function.arguments, set(), {}, call_id=call.id
        )
        self.assertEqual(item.call_id, call.id)

    def test_required_json_fallback_id_matches_checkpoint_format(self):
        result = OpenAIServingChat._process_tool_calls(
            self.server,
            '[{"name":"example","parameters":{}}]',
            self.tools,
            {"type": "stop"},
            tool_choice="required",
        )
        self.assertEqual(len(result.tool_calls), 1)
        self.assertRegex(result.tool_calls[0].id, r"^[a-z0-9]{10}$")

    def test_responses_native_id_survives_streaming_and_replay(self):
        serving = make_serving(model_type="solar_open")
        serving.reasoning_parser = "solar_open"
        serving.tool_call_parser = "solar_open"
        request = ResponsesRequest(
            model="x",
            input="Call example",
            stream=True,
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "example",
                    "parameters": {"type": "object"},
                }
            ],
            tool_choice="auto",
        )
        raw = (
            "<|think|>Plan.<|end|><|begin|>assistant<|tool_calls|>"
            "<|tool_call:begin|>a1b2c3d4e5<|tool_call:name|>example"
            "<|tool_call:args|>{}<|tool_call:end|><|calls|>"
        )
        items = serving._make_response_output_items(
            request, raw, tokenizer=Mock(), require_reasoning=True
        )
        call = next(item for item in items if item.type == "function_call")
        self.assertEqual(call.call_id, "a1b2c3d4e5")
        events = StreamFixture(serving, request, require_reasoning=True).run(
            [engine_chunk(raw[:60]), engine_chunk(raw, 2, finish=True)]
        )
        output = find_completed_event(events)["response"]["output"]
        stream_call = next(item for item in output if item["type"] == "function_call")
        self.assertEqual(stream_call["call_id"], call.call_id)
        self.assertEqual(stream_call["arguments"], call.arguments)
        replay = OpenAIServingResponses._normalize_response_message_for_chat(
            {"type": "function_call_output", "call_id": call.call_id, "output": "ok"}
        )
        self.assertEqual(replay["tool_call_id"], call.call_id)

    def test_responses_required_json_without_think_block(self):
        serving = make_serving(model_type="solar_open")
        serving.reasoning_parser = "solar_open"
        serving.tool_call_parser = "solar_open"
        request = ResponsesRequest(
            model="x",
            input="Call example",
            stream=True,
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "example",
                    "parameters": {"type": "object"},
                }
            ],
            tool_choice="required",
        )
        raw = '[{"name":"example","parameters":{"value":"literal <|end|>"}}]'
        items = serving._make_response_output_items(
            request, raw, tokenizer=Mock(), require_reasoning=True
        )
        self.assertEqual(len(items), 1)
        call = items[0]
        self.assertEqual(call.type, "function_call")
        self.assertEqual(json.loads(call.arguments), {"value": "literal <|end|>"})
        self.assertRegex(call.call_id, r"^[a-z0-9]{10}$")
        events = StreamFixture(serving, request, require_reasoning=True).run(
            [engine_chunk(raw[:20]), engine_chunk(raw, 2, finish=True)]
        )
        output = find_completed_event(events)["response"]["output"]
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["type"], "function_call")
        self.assertEqual(
            json.loads(output[0]["arguments"]), {"value": "literal <|end|>"}
        )
        self.assertRegex(output[0]["call_id"], r"^[a-z0-9]{10}$")


if __name__ == "__main__":
    unittest.main()
