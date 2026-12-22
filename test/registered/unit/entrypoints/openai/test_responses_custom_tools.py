import asyncio
import unittest
from unittest.mock import Mock

from utils import (
    StreamFixture,
    engine_chunk,
    event_payloads,
    event_types,
    find_completed_event,
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.responses_adapters import (
    decode_custom_tool_input,
    decode_custom_tool_input_prefix,
    decode_reasoning_state,
    encode_custom_tool_input,
    encode_reasoning_state,
)
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CUSTOM_TOOL = {
    "type": "custom",
    "name": "emit_command",
    "description": "Emit a shell command.",
    "format": {"type": "text"},
}


def _custom_request(**kwargs) -> ResponsesRequest:
    payload = {
        "model": "x",
        "input": "run pwd",
        "tools": [CUSTOM_TOOL],
        "tool_choice": "required",
        "store": False,
    }
    payload.update(kwargs)
    return ResponsesRequest(**payload)


class CustomToolAdapterTestCase(CustomTestCase):
    def test_payload_survives_encode_decode(self):
        for payload in ("pwd", 'echo "hi"', "a\nb\tc", "naïve 😀", "{not json}"):
            self.assertEqual(
                decode_custom_tool_input(encode_custom_tool_input(payload)), payload
            )
        self.assertEqual(decode_custom_tool_input("pwd"), "pwd")

    def test_prefix_decode_tracks_a_growing_buffer(self):
        payload = 'echo "a\nb" 😀'
        arguments = encode_custom_tool_input(payload)
        seen = ""
        for end in range(len(arguments) + 1):
            prefix = decode_custom_tool_input_prefix(arguments[:end])
            # Monotonic, and never runs ahead of the finished value.
            self.assertTrue(prefix.startswith(seen), (seen, prefix))
            self.assertTrue(payload.startswith(prefix), (payload, prefix))
            seen = prefix
        self.assertEqual(seen, payload)
        self.assertEqual(decode_custom_tool_input_prefix('{"city": "Beijing"}'), "")


class CustomToolShimTestCase(CustomTestCase):
    def test_named_choice_must_match_the_declared_tool_type(self):
        serving = make_serving()
        serving._make_request = Mock(side_effect=AssertionError("unexpected rendering"))
        for declared, chosen in (("function", "custom"), ("custom", "function")):
            for stream in (False, True):
                with self.subTest(declared=declared, chosen=chosen, stream=stream):
                    request = _custom_request(
                        tools=[{"type": declared, "name": "lookup"}],
                        tool_choice={"type": chosen, "name": "lookup"},
                        stream=stream,
                    )
                    result = asyncio.run(serving.create_responses(request))
                    self.assertEqual(result.status_code, 400)
                    self.assertIn(b"tool_choice", result.body)
        serving.tokenizer_manager.generate_request.assert_not_called()

    def test_named_custom_tool_is_accepted_behind_a_tool_adapter(self):
        for model_type in ("beam", "minicpm5_moe"):
            with self.subTest(model_type=model_type):
                serving = make_serving(model_type=model_type)
                serving._make_request = Mock(side_effect=ValueError("rendering"))
                request = _custom_request(
                    tool_choice={"type": "custom", "name": "emit_command"}
                )
                asyncio.run(serving.create_responses(request))
                serving._make_request.assert_called_once()

    def test_custom_tool_becomes_a_single_string_function_tool(self):
        request = _custom_request()
        (tool,) = make_serving()._response_tools_to_chat_tools(request)
        self.assertEqual(tool.function.name, "emit_command")
        self.assertEqual(list(tool.function.parameters["properties"]), ["input"])
        self.assertEqual(tool.function.parameters["required"], ["input"])

        nameless = ResponsesRequest(
            model="x", input="hi", tools=[{"type": "custom"}], store=False
        )
        self.assertEqual(make_serving()._response_tools_to_chat_tools(nameless), [])

    def test_required_tool_choice_accepts_a_custom_tool(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None
        request = _custom_request()
        output_items = serving._make_response_output_items(
            request,
            '[{"name": "emit_command", "parameters": {"input": "pwd"}}]',
            tokenizer=Mock(),
            require_reasoning=False,
        )
        (item,) = output_items
        self.assertEqual(item.type, "custom_tool_call")
        self.assertEqual(item.name, "emit_command")
        self.assertEqual(item.input, "pwd")
        self.assertTrue(item.call_id)

    def test_named_choice_parses_json_in_full_and_stream_responses(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None
        for tool_type in ("function", "custom"):
            for nested in (False, True):
                with self.subTest(tool_type=tool_type, nested=nested):
                    name = "emit_command"
                    choice = {"type": tool_type}
                    choice.update(
                        {"function": {"name": name}} if nested else {"name": name}
                    )
                    request = _custom_request(
                        tools=[{"type": tool_type, "name": name}],
                        tool_choice=choice,
                        stream=True,
                    )
                    raw = '[{"name":"emit_command","parameters":{"input":"pwd"}}]'
                    (item,) = serving._make_response_output_items(
                        request, raw, tokenizer=Mock(), require_reasoning=False
                    )
                    self.assertEqual(
                        item.type,
                        f"{tool_type}_tool_call"
                        if tool_type == "custom"
                        else "function_call",
                    )
                    events = StreamFixture(serving, request).run(
                        [engine_chunk(raw[:30]), engine_chunk(raw, 2, finish=True)]
                    )
                    (stream_item,) = find_completed_event(events)["response"]["output"]
                    self.assertEqual(stream_item["type"], item.type)
                    self.assertEqual(stream_item["name"], name)
                    field = "input" if tool_type == "custom" else "arguments"
                    self.assertEqual(stream_item[field], getattr(item, field))
                    self.assertNotIn("response.output_text.delta", event_types(events))

    def test_named_choice_rejects_an_undeclared_tool_before_generation(self):
        serving = make_serving()
        for stream in (False, True):
            request = _custom_request(
                tool_choice={"type": "custom", "name": "missing"}, stream=stream
            )
            result = asyncio.run(serving.create_responses(request))
            self.assertEqual(result.status_code, 400)
            self.assertIn(b"tool_choice", result.body)
        serving.tokenizer_manager.generate_request.assert_not_called()


class CustomToolReplayTestCase(CustomTestCase):
    def test_custom_tool_call_replays_through_the_shim(self):
        message = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "custom_tool_call",
                "call_id": "call_1",
                "name": "emit_command",
                "input": "pwd",
            }
        )
        self.assertEqual(message["role"], "assistant")
        (call,) = message["tool_calls"]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["function"]["name"], "emit_command")
        self.assertEqual(decode_custom_tool_input(call["function"]["arguments"]), "pwd")

    def test_custom_tool_call_output_becomes_a_tool_message(self):
        message = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": "/workspace",
            }
        )
        self.assertEqual(
            message,
            {"role": "tool", "tool_call_id": "call_1", "content": "/workspace"},
        )

        parts = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": [{"type": "output_text", "text": "/work"}, {"text": "space"}],
            }
        )
        self.assertEqual(parts["content"], "/workspace")

        with_image = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "output_text", "text": "/work"},
                    {"text": "space"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA"},
                ],
            }
        )
        ChatCompletionMessageGenericParam(**with_image)
        self.assertEqual(
            with_image["content"],
            [
                {"type": "text", "text": "/workspace"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"},
                },
            ],
        )


class CustomToolStreamTestCase(CustomTestCase):
    def _stream(self, chunks):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None
        request = _custom_request(stream=True)
        return StreamFixture(serving, request).run(chunks)

    def test_input_deltas_reconstruct_the_final_payload(self):
        emitted = '[{"name": "emit_command", "parameters": {"input": "pwd"}}]'
        chunks = [engine_chunk(emitted[:i], i) for i in range(1, len(emitted))] + [
            engine_chunk(emitted, len(emitted), finish=True)
        ]

        events = self._stream(chunks)
        pairs = list(zip(event_types(events), event_payloads(events)))
        deltas = "".join(
            p["delta"] for t, p in pairs if t == "response.custom_tool_call_input.delta"
        )
        done = [p for t, p in pairs if t == "response.custom_tool_call_input.done"]

        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["input"], "pwd")
        self.assertEqual(deltas, "pwd")

        added = [p for t, p in pairs if t == "response.output_item.added"]
        item_done = [p for t, p in pairs if t == "response.output_item.done"]
        self.assertEqual(len(added), 1)
        self.assertEqual(len(item_done), 1)
        self.assertEqual(added[0]["item"]["type"], "custom_tool_call")
        self.assertEqual(added[0]["item"]["id"], item_done[0]["item"]["id"])

        final = find_completed_event(events)["response"]
        (item,) = [i for i in final["output"] if i["type"] == "custom_tool_call"]
        self.assertEqual(item["name"], "emit_command")
        self.assertEqual(item["input"], "pwd")
        self.assertTrue(item["call_id"])
        self.assertNotIn(
            "response.function_call_arguments.delta", [t for t, _ in pairs]
        )


GLM47_CALL = (
    "<tool_call>emit_command"
    "<arg_key>input</arg_key><arg_value>pwd</arg_value>"
    "</tool_call>"
)


class ReasoningEncryptedContentTestCase(CustomTestCase):
    def test_state_survives_encode_decode(self):
        for text in ("", "step one\nstep two", "naïve 😀"):
            self.assertEqual(decode_reasoning_state(encode_reasoning_state(text)), text)
        self.assertIsNone(decode_reasoning_state("not-ours"))
        self.assertIsNone(decode_reasoning_state(None))

    def test_blob_only_reasoning_item_replays(self):
        message = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "reasoning",
                "summary": [],
                "content": [],
                "encrypted_content": encode_reasoning_state("because the sky"),
            }
        )
        self.assertEqual(
            message, {"role": "assistant", "reasoning_content": "because the sky"}
        )

    def test_non_streaming_reasoning_item_carries_the_blob(self):
        serving = make_serving()
        serving.reasoning_parser = "deepseek-r1"
        serving.tool_call_parser = None
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            include=["reasoning.encrypted_content"],
        )
        output_items = serving._make_response_output_items(
            request,
            "because</think>answer",
            tokenizer=Mock(),
            require_reasoning=True,
        )
        self.assertEqual(
            decode_reasoning_state(output_items[0].encrypted_content), "because"
        )


class DeveloperMessageTestCase(CustomTestCase):
    def test_developer_block_follows_instructions_in_the_system_message(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            store=False,
            instructions="Respond in English.",
            input=[
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {"type": "input_text", "text": "Reply with exactly OK."}
                    ],
                },
                {"role": "user", "content": "Reply with exactly NO."},
            ],
        )
        messages = serving._construct_input_messages(request, None)
        self.assertEqual(
            messages[0],
            {
                "role": "system",
                "content": (
                    "Respond in English.\n\n"
                    "Developer instructions:\nReply with exactly OK."
                ),
            },
        )
        self.assertEqual(messages[1]["role"], "user")


if __name__ == "__main__":
    unittest.main()
