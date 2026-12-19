"""Namespace request/output contracts, using existing CPU serving fixtures."""

import asyncio
import json
import sys
from unittest.mock import Mock, patch

import pytest
from utils import engine_chunk, event_payloads, make_serving

from sglang.srt.entrypoints.openai.protocol import (
    Function,
    MessageProcessingResult,
    RequestResponseMetadata,
    ResponsesRequest,
    ResponseTool,
    ResponseToolState,
    Tool,
)
from sglang.srt.entrypoints.openai.responses_tools.beam import (
    flat_namespace_tool_name,
    flatten_response_tools,
)
from sglang.srt.parser.beam import BeamReasoningDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def namespace(kind="function", name="weather", namespace="office"):
    return {
        "type": "namespace",
        "name": namespace,
        "description": "Office tools",
        "tools": [
            {
                "type": kind,
                "name": name,
                "description": "Forecast",
                **(
                    {
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        }
                    }
                    if kind == "function"
                    else {}
                ),
            }
        ],
    }


def flatten(tools):
    return flatten_response_tools([ResponseTool.model_validate(t) for t in tools])


@pytest.mark.parametrize(
    "tools",
    [
        [namespace(), namespace()],
        [namespace(), {"type": "function", "name": "office__weather"}],
        [namespace(name="c", namespace="a__b"), namespace(name="b__c", namespace="a")],
        [
            {
                **namespace(),
                "tools": [{"type": "namespace", "name": "nested", "tools": []}],
            }
        ],
    ],
)
def test_ambiguous_or_unsupported_namespace_rejected(tools):
    with pytest.raises(ValueError):
        flatten(tools)


@pytest.mark.parametrize(
    "tools,choice",
    [
        (
            [{"type": "function", "name": "office__weather"}],
            {"type": "function", "namespace": "office", "name": "weather"},
        ),
        ([namespace()], {"type": "function", "name": "office__weather"}),
    ],
)
def test_named_choice_matches_public_namespace(tools, choice):
    response = asyncio.run(
        make_serving(model_type="beam").create_responses(
            ResponsesRequest(input="hi", tools=tools, tool_choice=choice)
        )
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"]["param"] == "tool_choice"


@pytest.mark.parametrize("name", [None, "", 1])
def test_replayed_call_requires_name(name):
    call = {"type": "function_call", "call_id": "call_x"}
    if name is not None:
        call["name"] = name
    response = asyncio.run(
        make_serving(model_type="beam").create_responses(
            ResponsesRequest(model="x", input=[call])
        )
    )
    assert response.status_code == 400
    assert "require a name" in json.loads(response.body)["error"]["message"]


def test_namespace_mapping_preserves_extra_tool_options():
    tool = namespace()
    tool["tools"][0]["vendor_option"] = "kept"
    flat, _ = flatten([tool])
    assert flat[0]["vendor_option"] == "kept"
    assert flat[0]["description"] == "Namespace office: Office tools\n\nForecast"


@pytest.mark.parametrize(
    "stream,kind,choice",
    [
        (False, "function", "auto"),
        (False, "custom", "named"),
        (True, "function", "named"),
        (True, "custom", "auto"),
    ],
)
def test_namespace_beam_generation_and_continuation(stream, kind, choice):
    nsname = "n" * 128
    serving = make_serving(model_type="beam")
    serving.enable_response_store = True
    serving.reasoning_parser = serving.tool_call_parser = "beam"
    serving._reasoning_detector = BeamReasoningDetector()
    tokenizer = serving.tokenizer_manager.tokenizer
    tokenizer.response_template = None
    tokenizer.init_kwargs = {}
    tokenizer.decode.return_value = "<|start|>assistant"
    captured = []
    field, value = ("city", "Paris") if kind == "function" else ("input", "hello")
    raw = (
        "<|channel|>analysis<|message|>Check.<|end|>"
        f"<|start|>assistant to={nsname}__weather<|channel|>analysis <|constrain|>xml<|message|>"
        f'<rfl:parameter name="{field}">{value}</rfl:parameter><|call|>'
    )

    async def generate(adapted, raw_request):
        for index in range(1, len(raw) + 1) if stream else [len(raw)]:
            yield engine_chunk(raw[:index], index, finish=index == len(raw))

    def render(chat_request, is_multimodal):
        captured.append(chat_request)
        return MessageProcessingResult(
            prompt="<|start|>assistant",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

    serving.tokenizer_manager.generate_request = generate

    async def run():
        tool_choice = (
            {"type": kind, "name": "weather", "namespace": nsname}
            if choice == "named"
            else "auto"
        )
        request = ResponsesRequest(
            model="x",
            stream=stream,
            store=True,
            input="Check weather",
            tools=[namespace(kind, namespace=nsname)],
            tool_choice=tool_choice,
        )
        response = await serving.create_responses(request)
        if stream:
            events = event_payloads([e async for e in response])
            assert all(
                e["response"]["tool_choice"] == tool_choice
                for e in events
                if "response" in e
            )
            response = next(
                e["response"] for e in events if e["type"] == "response.completed"
            )
            calls = [
                e["item"]
                for e in events
                if e["type"]
                in ("response.output_item.added", "response.output_item.done")
                and e["item"]["type"] in ("function_call", "custom_tool_call")
            ]
            assert all(
                c["name"] == "weather" and c["namespace"] == nsname for c in calls
            )
        else:
            assert response.output[-1].name == "weather"
            assert response.output[-1].namespace == nsname
            response = response.model_dump()
        call = response["output"][-1]
        assert response["tool_choice"] == tool_choice
        assert call["name"] == "weather" and call["namespace"] == nsname
        assert call["type"] == (
            "function_call" if kind == "function" else "custom_tool_call"
        )
        assert response["tools"][0]["type"] == "namespace"
        output = {
            "type": f"{call['type']}_output",
            "call_id": call["call_id"],
            "output": "Sunny",
        }
        # Stored response objects expose public names; replay works without tools.
        stored = await serving.retrieve_responses(response["id"])
        assert stored.tool_choice == tool_choice
        assert stored.output[-1].namespace == nsname
        assert stored.output[-1].name == "weather"
        for continuation in (
            {"previous_response_id": response["id"], "input": [output]},
            {"input": [call, output]},
        ):
            result = await serving.create_responses(
                ResponsesRequest(model="x", store=False, **continuation)
            )
            assert result.status == "completed"
            messages = captured[-1].messages
            replay = next(m for m in messages if getattr(m, "tool_calls", None))
            assert replay.tool_calls[0].function.name == f"{nsname}__weather"
            assert messages[-1].content == "Sunny"

    with patch.object(serving, "_apply_conversation_template", side_effect=render):
        asyncio.run(run())


@pytest.fixture
def minicpm_serving(monkeypatch):
    serving = make_serving(model_type="minicpm5_moe")
    serving.tool_call_parser = "minicpm5"
    serving.enable_response_store = True
    offered = []

    async def generate(adapted, raw_request):
        yield engine_chunk("Hello", finish=True)

    def render(chat_request, is_multimodal):
        offered.append([t.function.name for t in chat_request.tools or []])
        return MessageProcessingResult(
            prompt="hi",
            prompt_ids=[1],
            image_data=None,
            video_data=None,
            audio_data=None,
            modalities=[],
            stop=[],
        )

    monkeypatch.setattr(serving, "_apply_conversation_template", render)
    monkeypatch.setattr(serving.tokenizer_manager, "generate_request", generate)
    return serving, offered


@pytest.mark.parametrize("stored", [False, True])
def test_minicpm_search_only_exposes_loaded_members(minicpm_serving, stored):
    """A named choice can use a deferred member only after search has returned it."""
    serving, offered = minicpm_serving
    weather, clock = namespace(), namespace(name="clock")
    declared = {
        **weather,
        "tools": weather["tools"] + clock["tools"],
        "defer_loading": True,
    }
    choice = {"type": "function", "name": "clock", "namespace": "office"}

    def search(result):
        return {
            "type": "tool_search_output",
            "call_id": "find_" + result["tools"][0]["name"],
            "tools": [result],
        }

    user = {"role": "user", "content": "Hi"}
    first_input = [search(weather), user]

    async def run():
        first = await serving.create_responses(
            ResponsesRequest(model="x", tools=[declared], input=first_input, store=True)
        )
        assert offered[-1] == ["office__weather"]
        assert len(first.model_dump()["tools"][0]["tools"]) == 2
        previous = first.id if stored else None
        history = [] if stored else first_input

        async def named(items):
            return await serving.create_responses(
                ResponsesRequest(
                    model="x",
                    tools=[declared],
                    input=history + items,
                    previous_response_id=previous,
                    tool_choice=choice,
                    store=False,
                )
            )

        missing = await named([user])
        assert missing.status_code == 400
        assert json.loads(missing.body)["error"]["param"] == "tool_choice"
        response = await named([search(clock), user])
        assert response.status == "completed"
        assert offered[-1] == ["office__weather", "office__clock"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "invalid",
    [
        {"type": "function", "name": "f"},
        1,
        [42],
        [{"type": "namespace", "name": "n", "tools": [42]}],
    ],
)
def test_minicpm_invalid_search_tools_returns_400(invalid):
    """Malformed search output is a request error, even if no tools were declared."""
    serving = make_serving(model_type="minicpm5_moe")
    response = asyncio.run(
        serving.create_responses(
            ResponsesRequest(
                model="x",
                input=[
                    {"type": "tool_search_output", "call_id": "find", "tools": invalid},
                    {"role": "user", "content": "Hi"},
                ],
            )
        )
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"]["param"] == "tools"


def test_minicpm_text_stream_skips_tool_event_translation(minicpm_serving, monkeypatch):
    """Pure text streams preserve the SSE lifecycle without visiting the tools hook."""
    from sglang.srt.entrypoints.openai.responses_tools.beam import BeamToolAdapter

    serving, _ = minicpm_serving

    def unexpected(*args):
        pytest.fail("pure text SSE should not invoke the built-in tool translator")

    monkeypatch.setattr(BeamToolAdapter, "event", unexpected)

    async def run():
        stream = await serving.create_responses(
            ResponsesRequest(model="x", stream=True, input="Hi")
        )
        events = event_payloads([event async for event in stream])
        assert (
            "".join(
                event["delta"]
                for event in events
                if event["type"] == "response.output_text.delta"
            )
            == "Hello"
        )
        assert events[-1]["type"] == "response.completed"
        assert [event["sequence_number"] for event in events] == list(
            range(len(events))
        )

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_namespace_tools_reach_a_generic_template(stream):
    """Namespace tools (Codex's multi-agent tools) must reach a model without its own
    namespace support as flat tools, and its calls must report the public namespace."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    captured = []
    raw = (
        "Spawning.\n<tool_call>\n<function=multi_agent_v1__spawn_agent>\n"
        "<parameter=message>\ncount files\n</parameter>\n</function>\n</tool_call>"
    )

    async def generate(adapted, raw_request):
        for index in range(1, len(raw) + 1) if stream else [len(raw)]:
            yield engine_chunk(raw[:index], index, finish=index == len(raw))

    def render(chat_request, is_multimodal):
        captured.append(chat_request)
        return MessageProcessingResult(
            prompt="<|im_start|>assistant\n",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

    serving.tokenizer_manager.generate_request = generate
    tools = [
        {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
        namespace(name="spawn_agent", namespace="multi_agent_v1"),
    ]

    async def run():
        response = await serving.create_responses(
            ResponsesRequest(
                model="x", stream=stream, store=False, input="Go", tools=tools
            )
        )
        if stream:
            events = event_payloads([e async for e in response])
            response = next(
                e["response"] for e in events if e["type"] == "response.completed"
            )
        else:
            response = response.model_dump()
        assert [t.function.name for t in captured[-1].tools] == [
            "exec_command",
            "multi_agent_v1__spawn_agent",
        ]
        call = response["output"][-1]
        assert call["type"] == "function_call"
        assert call["name"] == "spawn_agent" and call["namespace"] == "multi_agent_v1"
        assert json.loads(call["arguments"]) == {"message": "count files"}
        await serving.create_responses(
            ResponsesRequest(
                model="x",
                store=False,
                tools=tools,
                input=[
                    call,
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": "3",
                    },
                ],
            )
        )
        replay = next(
            m for m in captured[-1].messages if getattr(m, "tool_calls", None)
        )
        assert replay.tool_calls[0].function.name == "multi_agent_v1__spawn_agent"

    with patch.object(serving, "_apply_conversation_template", side_effect=render):
        asyncio.run(run())


def test_namespace_fallback_skips_native_and_harmony_and_rejects_deferred():
    """Native-namespace renderers and Harmony skip the Beam flattening fallback;
    replayed calls with a namespace still flatten when the new turn has only flat
    tools; deferred namespace tools are rejected on generic renderers."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    tools = [namespace(name="lookup", namespace="crm")]

    # Deferred namespace tool / member is rejected on generic templates.
    async def check_deferred():
        for bad in [
            [
                {
                    "type": "namespace",
                    "name": "crm",
                    "defer_loading": True,
                    "tools": [
                        {
                            "type": "function",
                            "name": "lookup",
                            "parameters": {"type": "object"},
                        }
                    ],
                }
            ],
            [
                {
                    "type": "namespace",
                    "name": "crm",
                    "tools": [
                        {
                            "type": "function",
                            "name": "lookup",
                            "defer_loading": True,
                            "parameters": {"type": "object"},
                        }
                    ],
                }
            ],
        ]:
            resp = await serving.create_responses(
                ResponsesRequest(model="x", store=False, input="Go", tools=bad)
            )
            assert resp.status_code == 400

        # Harmony and native-namespace renderers skip BeamToolAdapter fallback.
        serving_harmony = make_serving()
        serving_harmony.use_harmony = True
        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.BeamToolAdapter.from_request"
        ) as mock_beam:
            with patch.object(
                serving_harmony,
                "_make_request_with_harmony",
                side_effect=RuntimeError("stop-after-gate"),
            ):
                resp = await serving_harmony.create_responses(
                    ResponsesRequest(model="x", store=False, input="Go", tools=tools)
                )
                assert b"stop-after-gate" in resp.body
            mock_beam.assert_not_called()

        serving_native = make_serving()
        with patch.object(serving_native, "_renders_natively", return_value=True):
            with patch(
                "sglang.srt.entrypoints.openai.serving_responses.BeamToolAdapter.from_request"
            ) as mock_beam:
                with patch.object(
                    serving_native,
                    "_native_tools_error",
                    return_value="stop-after-gate",
                ):
                    resp = await serving_native.create_responses(
                        ResponsesRequest(
                            model="x", store=False, input="Go", tools=tools
                        )
                    )
                    assert resp.status_code == 400
                mock_beam.assert_not_called()

    asyncio.run(check_deferred())

    # Replay with namespace when the next turn offers only a flat tool.
    replayed = serving._normalize_response_message_for_chat(
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "namespace": "crm",
            "arguments": "{}",
        },
        namespace_call_name=flat_namespace_tool_name,
    )
    assert replayed["tool_calls"][0]["function"]["name"] == "crm__lookup"


def _replayed_call(name="lookup", namespace="crm"):
    return {
        "type": "function_call",
        "call_id": "call_1",
        "name": name,
        "namespace": namespace,
        "arguments": "{}",
    }


def _replayed_name(serving, call):
    messages = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "crm__lookup",
                    "parameters": {"type": "object"},
                }
            ],
            input=[
                call,
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
            ],
        )
    )
    return messages[0]["tool_calls"][0]["function"]["name"]


def test_native_renderer_replays_the_member_name_it_declares():
    """A renderer with a wire form of its own names namespace members itself, so a
    replay reuses that call name: the model called `crm::lookup`, and a generic
    `crm__lookup` would stand for a different tool."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    encoder = Mock()
    encoder.namespace_call_name.side_effect = lambda namespace, name: (
        f"{namespace}::{name}"
    )
    serving._encoding_adapter = Mock(native_encoder=encoder)
    assert _replayed_name(serving, _replayed_call()) == "crm::lookup"


def test_deepseek_recipe_names_members_the_way_it_replays_them():
    """The dsv41 encoder spells a member `namespace::member`, the name the model
    writes in a call and the name `test_serving_deepseek_recipe` renders."""
    from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
        DeepSeekRecipeChatEncodingAdapter,
    )

    name = DeepSeekRecipeChatEncodingAdapter.namespace_call_name
    assert name(object(), "crm", "lookup") == "crm::lookup"


def test_replayed_member_alias_colliding_with_a_new_declaration_is_rejected():
    """Two turns whose tool set changes: the first called `crm.lookup`; the next
    drops the namespace and declares an unrelated top-level `crm__lookup`. Replaying
    the call under that flat name would attribute the earlier call and its result to
    the new tool, so the request is rejected rather than misattributed."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    history = [
        _replayed_call(),
        {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
    ]
    response = asyncio.run(
        serving.create_responses(
            ResponsesRequest(
                model="x",
                store=False,
                tools=[
                    {
                        "type": "function",
                        "name": "crm__lookup",
                        "parameters": {"type": "object"},
                    }
                ],
                input=history,
            )
        )
    )
    assert response.status_code == 400
    assert "crm__lookup" in json.loads(response.body)["error"]["message"]


def test_replayed_member_alias_guard_keeps_the_ordinary_continuation():
    """The guard fires only on a real clash: the member still declared, or an
    unrelated tool set, both leave the replayed call standing for what it called."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    history = [_replayed_call()]

    def request_with(tools):
        return ResponsesRequest(model="x", store=False, tools=tools, input=history)

    colliding = request_with(
        [{"type": "function", "name": "crm__lookup", "parameters": {"type": "object"}}]
    )
    assert serving._replayed_call_collision(colliding) is not None

    declared = request_with([namespace(name="lookup", namespace="crm")])
    assert serving._replayed_call_collision(declared) is None

    unrelated = request_with(
        [{"type": "function", "name": "clock", "parameters": {"type": "object"}}]
    )
    assert serving._replayed_call_collision(unrelated) is None


def _text_streams_before_the_turn_ends(serving, request) -> bool:
    """Whether a text delta reaches the consumer while the turn is still running:
    the phase buffer holds text until it knows whether a call follows."""

    async def run():
        released, seen = asyncio.Event(), []

        async def result_generator():
            yield engine_chunk("Hello", 1)
            await released.wait()
            yield engine_chunk("Hello world", 2, finish=True)

        stream = serving.responses_stream_generator_non_harmony(
            request,
            sampling_params={},
            result_generator=result_generator(),
            model_name="x",
            tokenizer=Mock(),
            request_metadata=RequestResponseMetadata(request_id=request.request_id),
            require_reasoning=False,
        )
        events = stream.__aiter__()
        while True:
            try:
                event = await asyncio.wait_for(events.__anext__(), timeout=10)
            except StopAsyncIteration:
                break
            except TimeoutError:
                return False
            seen.append(event)
            payload = json.loads(event.split("data: ", 1)[1])
            if payload.get("type") == "response.output_text.delta":
                released.set()
        return any("response.output_text.delta" in event for event in seen)

    return asyncio.run(run())


def test_stream_with_tool_choice_none_does_not_buffer_text():
    """A natively rendered request under tool_choice='none' keeps its parser to drop
    stray calls, but no call can reach the client, so text must not wait."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    request = ResponsesRequest(
        model="x", stream=True, store=False, input="Hi", tool_choice="none"
    )
    request._tool_state = ResponseToolState(
        chat_tools=[
            Tool(
                type="function",
                function=Function(name="lookup", parameters={"type": "object"}),
            )
        ]
    )
    assert _text_streams_before_the_turn_ends(serving, request)


def test_stream_skips_the_phase_buffer_when_no_call_can_reach_the_client():
    """Under tool_choice='none', or with no tool loaded to call, every message is
    the final answer, so the stream must not hold text waiting for its phase."""
    serving = make_serving()
    serving.tool_call_parser = "qwen3_coder"
    tool = Tool(
        type="function",
        function=Function(name="lookup", parameters={"type": "object"}),
    )

    def request_with(choice, chat_tools):
        request = ResponsesRequest(
            model="x", store=False, input="Hi", tool_choice=choice
        )
        request._tool_state = ResponseToolState(chat_tools=chat_tools)
        return request

    assert not serving._can_emit_tool_calls(request_with("none", [tool]), [tool])
    assert not serving._can_emit_tool_calls(request_with("auto", []), [])
    assert serving._can_emit_tool_calls(request_with("auto", [tool]), [tool])


def test_namespace_only_streaming_without_tool_parser_does_not_buffer():
    """With namespace-only tools, tool_choice='auto', and no tool_call_parser,
    streaming must yield text deltas while the turn is still running: the phase
    buffer flushes ahead of `response.completed`, so only a generator that waits
    after its first chunk can tell buffering from streaming."""
    serving = make_serving()
    serving.tool_call_parser = None
    request = ResponsesRequest(
        model="x",
        stream=True,
        store=False,
        input="Hi",
        tools=[namespace(name="lookup", namespace="crm")],
    )
    # What the generic renderer is offered once the namespace is flattened.
    request._tool_state = ResponseToolState(
        chat_tools=[
            Tool(
                type="function",
                function=Function(name="crm__lookup", parameters={"type": "object"}),
            )
        ]
    )
    assert _text_streams_before_the_turn_ends(serving, request)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
