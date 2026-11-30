import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from utils import (
    StreamFixture,
    collect_stream_events,
    engine_chunk,
    event_payloads,
    event_types,
    find_completed_event,
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import (
    RequestResponseMetadata,
    ResponsesRequest,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


RESPONSE_TEMPLATE = {
    "start_anchor": "<assistant>",
    "fields": {
        "content": {"content": "text"},
        "tool_calls": {
            "open_pattern": r"<call:(?P<name>\w+)>",
            "close": "</call>",
            "content": "json",
            "repeats": True,
            "transform": {
                "type": "function",
                "function": {
                    "name": "{name}",
                    "arguments": "{content}",
                },
            },
        },
    },
}


class NonHarmonyStreamTestCase(CustomTestCase):
    def test_reasoning_content_part_lifecycle_matches_terminal_output(self):
        for finish_reason, status, suffix in (
            ({"type": "stop"}, "completed", "</think>answer"),
            ({"type": "length"}, "incomplete", ""),
            (
                {"type": "abort", "status_code": 503, "message": "Worker unavailable"},
                "failed",
                "",
            ),
        ):
            with self.subTest(status=status):
                serving = make_serving()
                serving.reasoning_parser = "deepseek-v41"
                serving.tool_call_parser = None
                request = ResponsesRequest(
                    model="x", input="hi", stream=True, store=False
                )
                chunks = [engine_chunk("<think>wo"), engine_chunk("<think>work")]
                terminal_chunk = engine_chunk("<think>work" + suffix, 4, finish=True)
                terminal_chunk["meta_info"]["finish_reason"] = finish_reason
                chunks.append(terminal_chunk)
                events = StreamFixture(serving, request, require_reasoning=True).run(
                    chunks
                )
                payloads = event_payloads(events)
                self.assertEqual(payloads[-1]["type"], f"response.{status}")
                output = payloads[-1]["response"]["output"]
                reasoning = output[0]
                self.assertEqual(reasoning["type"], "reasoning")
                item_events = [
                    p for p in payloads if p.get("item_id") == reasoning["id"]
                ]
                types = [p["type"] for p in item_events]
                self.assertEqual(types[0], "response.content_part.added")
                self.assertEqual(
                    types[-2:],
                    ["response.reasoning_text.done", "response.content_part.done"],
                )
                self.assertEqual(types.count("response.content_part.added"), 1)
                self.assertEqual(types.count("response.content_part.done"), 1)
                self.assertEqual(
                    item_events[0]["part"], {"type": "reasoning_text", "text": ""}
                )
                self.assertEqual(item_events[-1]["part"], reasoning["content"][0])
                self.assertEqual(item_events[-2]["text"], "work")
                self.assertEqual(
                    "".join(
                        p["delta"]
                        for p in item_events
                        if p["type"] == "response.reasoning_text.delta"
                    ),
                    "work",
                )
                self.assertTrue(
                    all(
                        p["output_index"] == 0 and p["content_index"] == 0
                        for p in item_events
                    )
                )
                done = [
                    p["item"]
                    for p in payloads
                    if p["type"] == "response.output_item.done"
                ]
                self.assertEqual(done, output)
                self.assertEqual(
                    [p["sequence_number"] for p in payloads], list(range(len(payloads)))
                )

    def test_emits_typed_sse_events_in_order(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        request = ResponsesRequest(model="x", input="hi", stream=True, store=False)
        fixture = StreamFixture(serving, request)
        events = fixture.run(
            [
                engine_chunk("Hel", 1),
                engine_chunk("Hello", 2),
                engine_chunk("Hello world", 4, finish=True),
            ]
        )

        types = event_types(events)
        self.assertEqual(types[0], "response.created")
        self.assertEqual(types[1], "response.in_progress")
        for ev in (
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
        ):
            self.assertIn(ev, types)
        self.assertEqual(types[-1], "response.completed")

        seqs = [p["sequence_number"] for p in event_payloads(events)]
        self.assertEqual(seqs, list(range(len(seqs))))

        for payload in event_payloads(events):
            if payload["type"] in (
                "response.output_item.added",
                "response.output_item.done",
            ):
                self.assertEqual(payload["item"]["phase"], "final_answer")
        self.assertEqual(
            find_completed_event(events)["response"]["output"][0]["phase"],
            "final_answer",
        )

    def test_truncated_and_aborted_streams_have_matching_terminal_events(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True), role="tokenizer"
        )
        serving = make_serving()
        for finish_reason, status in (
            ({"type": "length"}, "incomplete"),
            (
                {"type": "abort", "status_code": 503, "message": "Worker unavailable"},
                "failed",
            ),
        ):
            with self.subTest(status=status):
                request = ResponsesRequest(
                    model="x", input="hi", stream=True, store=True
                )
                chunk = engine_chunk("partial answer", finish=True)
                chunk["meta_info"]["finish_reason"] = finish_reason
                events = StreamFixture(serving, request).run([chunk])
                terminal = event_payloads(events)[-1]
                self.assertEqual(terminal["type"], f"response.{status}")
                self.assertEqual(terminal["response"]["status"], status)
                self.assertNotIn("response.completed", event_types(events))
                stored = serving.response_store[request.request_id]
                self.assertEqual(stored.status, status)
                if status == "incomplete":
                    self.assertEqual(
                        terminal["response"]["incomplete_details"],
                        {"reason": "max_output_tokens"},
                    )
                else:
                    self.assertEqual(
                        terminal["response"]["error"]["message"], "Worker unavailable"
                    )
                self.assertEqual(
                    [p["sequence_number"] for p in event_payloads(events)],
                    list(range(len(events))),
                )

    def test_required_native_parser_matches_full_response(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = "hunyuan"
        serving.tokenizer_manager.tokenizer.get_vocab.return_value = {"<tool_sep>": 1}
        raw = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "</tool_call></tool_calls>"
        )
        for choice in ("required", {"type": "function", "name": "get_weather"}):
            with self.subTest(choice=choice):
                request = ResponsesRequest(
                    model="x",
                    input="hi",
                    stream=True,
                    store=False,
                    tool_choice=choice,
                    tools=[
                        {
                            "type": "function",
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        }
                    ],
                )
                (full_item,) = serving._make_response_output_items(
                    request,
                    raw,
                    serving.tokenizer_manager.tokenizer,
                    require_reasoning=False,
                )
                events = StreamFixture(serving, request).run(
                    [
                        engine_chunk(raw[:i], i, finish=i == len(raw))
                        for i in range(1, len(raw) + 1)
                    ]
                )
                (stream_item,) = find_completed_event(events)["response"]["output"]
                self.assertEqual(stream_item["type"], "function_call")
                self.assertEqual(stream_item["name"], full_item.name)
                self.assertEqual(stream_item["arguments"], full_item.arguments)
                deltas = "".join(
                    p["delta"]
                    for p in event_payloads(events)
                    if p["type"] == "response.function_call_arguments.delta"
                )
                self.assertEqual(deltas, full_item.arguments)

    def test_detector_selected_tool_parser_matches_full_and_streamed_arguments(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = "iquest_q1"
        arguments = '{"city":"北京"}'
        for choice, raw in (
            ({"type": "function", "name": "get_weather"}, arguments),
            ("required", '[{"name":"get_weather","parameters":' + arguments + "}]"),
        ):
            with self.subTest(choice=choice):
                request = ResponsesRequest(
                    model="x",
                    input="weather?",
                    stream=True,
                    store=False,
                    tool_choice=choice,
                    tools=[
                        {
                            "type": "function",
                            "name": "get_weather",
                            "parameters": {"type": "object"},
                        }
                    ],
                )
                (full_item,) = serving._make_response_output_items(
                    request,
                    raw,
                    serving.tokenizer_manager.tokenizer,
                    require_reasoning=False,
                )
                events = StreamFixture(serving, request).run(
                    [
                        engine_chunk(raw[:i], i, finish=i == len(raw))
                        for i in range(1, len(raw) + 1)
                    ]
                )
                (stream_item,) = find_completed_event(events)["response"]["output"]
                for item in (full_item.model_dump(), stream_item):
                    self.assertEqual(item["type"], "function_call")
                    self.assertEqual(item["name"], "get_weather")
                    self.assertEqual(json.loads(item["arguments"]), {"city": "北京"})
                    self.assertTrue(item["call_id"])
                deltas = "".join(
                    p["delta"]
                    for p in event_payloads(events)
                    if p["type"] == "response.function_call_arguments.delta"
                )
                self.assertEqual(deltas, stream_item["arguments"])

    def test_reasoning_parser_flushed_at_stream_end(self):
        """Bug regression: the stream loop never drained text the reasoning
        parser held back as a possible marker prefix, so a response whose text
        genuinely ends with e.g. "<|e" lost that tail on /v1/responses (chat
        flushes via parse_stream_end; responses did not)."""
        serving = make_serving()
        serving.reasoning_parser = "muse"
        serving.tool_call_parser = None

        request = ResponsesRequest(model="x", input="hi", stream=True, store=False)
        text = (
            " to=self<|message|>think<|eom|>"
            "<|start|>assistant to=user<|message|>Answer<|e"
        )
        fixture = StreamFixture(serving, request)
        events = fixture.run(
            [
                engine_chunk(text[:30], 4),
                engine_chunk(text, 9, finish=True),
            ]
        )

        streamed = "".join(
            p["delta"]
            for ev, p in zip(event_types(events), event_payloads(events))
            if ev == "response.output_text.delta"
        )
        self.assertEqual(streamed, "Answer<|e")


class HarmonyStreamLifecycleTestCase(CustomTestCase):
    def test_truncated_harmony_arguments_close_the_emitted_item(self):
        from openai_harmony import Role

        from sglang.srt.entrypoints.context import StreamingHarmonyContext

        serving = make_serving()
        serving.use_harmony = True
        request = ResponsesRequest(model="x", input="hi", stream=True, store=False)
        context = Mock(spec=StreamingHarmonyContext)
        context.messages = []
        context.parser = SimpleNamespace(
            current_content='{"city":',
            current_role=Role.ASSISTANT,
            current_channel="commentary",
            current_recipient="functions.lookup",
        )
        context.num_prompt_tokens = 5
        context.num_output_tokens = 3
        context.num_cached_tokens = 0
        context.num_reasoning_tokens = 0
        context.finish_reason = {"type": "length"}

        async def generate():
            yield context

        events = asyncio.run(
            collect_stream_events(
                serving.responses_stream_generator(
                    request,
                    {},
                    generate(),
                    context,
                    "x",
                    Mock(),
                    RequestResponseMetadata(request_id=request.request_id),
                    require_reasoning=False,
                )
            )
        )
        payloads = event_payloads(events)
        self.assertEqual(payloads[-1]["type"], "response.incomplete")
        self.assertEqual(
            payloads[-1]["response"]["incomplete_details"],
            {"reason": "max_output_tokens"},
        )
        output = payloads[-1]["response"]["output"]
        self.assertEqual(output[0]["arguments"], '{"city":')
        self.assertEqual(output[0]["status"], "incomplete")
        added = next(
            p["item"] for p in payloads if p["type"] == "response.output_item.added"
        )
        done = next(
            p["item"] for p in payloads if p["type"] == "response.output_item.done"
        )
        self.assertEqual(added["id"], done["id"])
        self.assertEqual(done, output[0])
        self.assertEqual(added["call_id"], done["call_id"])

    def test_split_and_coalesced_messages_preserve_stream_items(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True), role="tokenizer"
        )
        from openai_harmony import Message, Role, StreamState

        from sglang.srt.entrypoints.context import StreamingHarmonyContext

        reasoning = Message.from_role_and_content(Role.ASSISTANT, "plan").with_channel(
            "analysis"
        )
        commentary = Message.from_role_and_content(
            Role.ASSISTANT, "checking"
        ).with_channel("commentary")
        call = (
            Message.from_role_and_content(Role.ASSISTANT, '{"city":"Beijing"}')
            .with_channel("commentary")
            .with_recipient("functions.lookup")
        )
        code = (
            Message.from_role_and_content(Role.ASSISTANT, "print(42)")
            .with_channel("commentary")
            .with_recipient("python")
        )
        search = (
            Message.from_role_and_content(Role.ASSISTANT, '{"query":"weather"}')
            .with_channel("commentary")
            .with_recipient("browser.search")
        )
        final = Message.from_role_and_content(Role.ASSISTANT, "answer").with_channel(
            "final"
        )
        snapshots = [
            ([], "analysis", None, "pl"),
            ([reasoning], "commentary", None, "checking"),
            ([reasoning, commentary], "commentary", "functions.lookup", '{"city":'),
            ([reasoning, commentary, call], "commentary", "python", "print("),
            ([reasoning, commentary, call, code, search], "final", None, "ans"),
            ([reasoning, commentary, call, code, search, final], None, None, ""),
        ]
        for chunks in (snapshots, [snapshots[0], snapshots[-1]]):
            with self.subTest(chunk_count=len(chunks)):
                serving = make_serving()
                serving.use_harmony = True
                request = ResponsesRequest(
                    model="x",
                    input="hi",
                    stream=True,
                    store=True,
                    include=["reasoning.encrypted_content"],
                    reasoning={"summary": "auto"},
                )
                context = StreamingHarmonyContext.__new__(StreamingHarmonyContext)
                context.num_init_messages = 2
                context.num_prompt_tokens = 5
                context.num_output_tokens = 10
                context.num_cached_tokens = 0
                context.num_reasoning_tokens = 0
                context.finish_reason = {"type": "stop"}
                context.last_tok = None
                context.encoding = Mock()

                async def generate():
                    for messages, channel, recipient, text in chunks:
                        context.parser = SimpleNamespace(
                            messages=messages,
                            current_role=Role.ASSISTANT,
                            current_channel=channel,
                            current_recipient=recipient,
                            current_content=text,
                            last_content_delta=text,
                            state=StreamState.CONTENT,
                        )
                        yield context

                events = asyncio.run(
                    collect_stream_events(
                        serving.responses_stream_generator(
                            request,
                            {},
                            generate(),
                            context,
                            "x",
                            Mock(),
                            RequestResponseMetadata(request_id=request.request_id),
                            require_reasoning=False,
                        )
                    )
                )
                payloads = event_payloads(events)
                output = find_completed_event(events)["response"]["output"]
                self.assertEqual(
                    [item["type"] for item in output],
                    [
                        "reasoning",
                        "message",
                        "function_call",
                        "code_interpreter_call",
                        "web_search_call",
                        "message",
                    ],
                )
                added = [
                    p for p in payloads if p["type"] == "response.output_item.added"
                ]
                done = [p for p in payloads if p["type"] == "response.output_item.done"]
                self.assertEqual([p["output_index"] for p in added], list(range(6)))
                self.assertEqual([p["output_index"] for p in done], list(range(6)))
                self.assertEqual(
                    [p["item"]["id"] for p in added], [i["id"] for i in output]
                )
                self.assertEqual(len({i["id"] for i in output}), 6)
                self.assertEqual([p["item"] for p in done], output)
                self.assertEqual(
                    [p["sequence_number"] for p in payloads], list(range(len(payloads)))
                )
                for index, field, event_type in (
                    (0, "content", "response.reasoning_text.delta"),
                    (1, "content", "response.output_text.delta"),
                    (2, "arguments", "response.function_call_arguments.delta"),
                    (5, "content", "response.output_text.delta"),
                ):
                    text = "".join(
                        p["delta"]
                        for p in payloads
                        if p["type"] == event_type and p["output_index"] == index
                    )
                    expected = output[index][field]
                    self.assertEqual(
                        text, expected[0]["text"] if field == "content" else expected
                    )
                self.assertEqual(output[1]["phase"], "commentary")
                self.assertEqual(output[5]["phase"], "final_answer")
                self.assertTrue(output[0]["encrypted_content"])
                self.assertEqual(output[3]["code"], "print(42)")
                for event_type in (
                    "response.code_interpreter_call_code.done",
                    "response.code_interpreter_call.completed",
                    "response.web_search_call.completed",
                ):
                    self.assertIn(event_type, event_types(events))
                self.assertEqual(
                    serving.response_store[request.request_id].model_dump()["output"],
                    output,
                )


class MultiToolCallStreamingOrderTestCase(CustomTestCase):
    """The wire order of message / function_call items across tool-call deltas."""

    def setUp(self):
        from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

        self.serving = make_serving()
        self.serving.tool_call_parser = "qwen3_coder"
        self.serving.reasoning_parser = None

        det = Qwen3CoderDetector()
        s, e = det.tool_call_start_token, det.tool_call_end_token
        fp, fe = det.tool_call_prefix, det.function_end_token
        pp, pe = det.parameter_prefix, det.parameter_end_token
        self.weather = f"{s}{fp}get_weather>{pp}city>Beijing{pe}{fe}{e}"
        self.time = f"{s}{fp}get_time>{pp}tz>UTC{pe}{fe}{e}"
        # a prefix of ``weather`` that stops mid-arguments
        self.weather_head = f"{s}{fp}get_weather>{pp}city>Beij"

    def _seq(self, texts, *names):
        """Stream cumulative ``texts`` (last one final) and return (type, payload)."""
        request = ResponsesRequest(
            model="x",
            input="weather and time",
            store=False,
            tools=[
                {"type": "function", "name": n, "parameters": {"type": "object"}}
                for n in names
            ],
        )
        chunks = [engine_chunk(t) for t in texts]
        chunks.append(engine_chunk(texts[-1], finish=True))
        return StreamFixture(self.serving, request).run_seq(chunks)

    @staticmethod
    def _added(seq):
        return [
            (p["output_index"], p["item"].get("type"))
            for t, p in seq
            if t == "response.output_item.added"
        ]

    @staticmethod
    def _done_calls(seq):
        return [
            p["item"]
            for t, p in seq
            if t == "response.output_item.done"
            and p["item"].get("type") == "function_call"
        ]

    def test_prior_tool_call_done_before_next_added(self):
        full = self.weather + "\n" + self.time
        seq = self._seq(
            [self.weather, self.weather + "\n", full], "get_weather", "get_time"
        )

        def position(pred):
            return next(i for i, (t, p) in enumerate(seq) if pred(t, p))

        done0 = position(
            lambda t, p: t == "response.output_item.done" and p["output_index"] == 0
        )
        added1 = position(
            lambda t, p: t == "response.output_item.added" and p["output_index"] == 1
        )
        self.assertLess(done0, added1)

        items = self._done_calls(seq)
        self.assertEqual(sorted(i["name"] for i in items), ["get_time", "get_weather"])

    def test_prose_before_tool_call_keeps_message_first(self):
        """Prose and a tool-call start in one delta: the message item must come
        first, since the prose preceded the call."""
        # One delta spanning prose + the whole call, as spec decoding or
        # --stream-interval > 1 produces.
        seq = self._seq(["Let me check." + self.weather], "get_weather")

        added = self._added(seq)
        message_index = next(i for i, kind in added if kind == "message")
        call_index = next(i for i, kind in added if kind == "function_call")
        self.assertLess(message_index, call_index)

        # The call must not be split across two items by the reordering.
        self.assertEqual(len([k for _, k in added if k == "function_call"]), 1)

    def test_call_tail_prose_and_next_call_in_one_delta(self):
        """One delta closing tool1, carrying prose, and opening tool2 needs both
        orders at once: tool1's trailing "}" must be drained before the prose
        closes every open item, and tool2 must land after the message."""
        seq = self._seq(
            [self.weather_head, self.weather + "Here you go." + self.time],
            "get_weather",
            "get_time",
        )

        items = self._done_calls(seq)
        # No duplicate item invented for the already-closed call, and no call
        # left nameless by being reopened from an args-only fragment.
        self.assertEqual(len(items), 2)
        self.assertTrue(all(i["name"] for i in items))
        self.assertEqual(items[0]["arguments"], '{"city": "Beijing"}')


class NonHarmonyStreamChunkBufferingTestCase(CustomTestCase):
    """Chunk-list buffering for reasoning, message, and standard tool calls."""

    def tearDown(self):
        reset_context()

    @staticmethod
    def _normalize_payload(payload: dict) -> dict:
        """Strip random IDs and timestamps so two runs can be compared directly."""
        clone = json.loads(json.dumps(payload))

        def _scrub(obj):
            if isinstance(obj, list):
                for item in obj:
                    _scrub(item)
                return
            if not isinstance(obj, dict):
                return
            for key in ("id", "item_id", "call_id"):
                val = obj.get(key)
                if isinstance(val, str) and "_" in val:
                    obj[key] = val.split("_", 1)[0] + "_ID"
            if "created_at" in obj:
                obj["created_at"] = 0
            for val in obj.values():
                _scrub(val)

        _scrub(clone)
        return clone

    def test_interleaved_items_incremental_and_cumulative_parity(self):
        from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector

        det = Qwen3CoderDetector()
        s, e = det.tool_call_start_token, det.tool_call_end_token
        fp, fe = det.tool_call_prefix, det.function_end_token
        pp, pe = det.parameter_prefix, det.parameter_end_token
        call1 = f"{s}{fp}get_weather>{pp}city>Beijing{pe}{fe}{e}"
        call2 = f"{s}{fp}get_time>{pp}tz>UTC{pe}{fe}{e}"

        raw_deltas = [
            "<think>",
            "first ",
            "thought",
            "</think>",
            "Checking ",
            "now.",
            call1[:18],
            call1[18:],
            "\n",
            call2[:15],
            call2[15:],
            "Final ",
            "answer.",
        ]

        runs = {}
        for incremental in (False, True):
            with self.subTest(incremental=incremental):
                reset_context()
                publish(
                    ServerArgs(
                        model_path="dummy",
                        incremental_streaming_output=incremental,
                    ),
                    role="tokenizer",
                )
                serving = make_serving()
                serving.reasoning_parser = "deepseek-v41"
                serving.tool_call_parser = "qwen3_coder"
                serving.enable_response_store = True

                request = ResponsesRequest(
                    model="x",
                    input="weather and time",
                    stream=True,
                    store=True,
                    reasoning={"summary": "auto"},
                    tools=[
                        {
                            "type": "function",
                            "name": "get_weather",
                            "parameters": {"type": "object"},
                        },
                        {
                            "type": "function",
                            "name": "get_time",
                            "parameters": {"type": "object"},
                        },
                    ],
                )

                chunks = []
                acc = ""
                for idx, delta in enumerate(raw_deltas, start=1):
                    acc += delta
                    chunks.append(engine_chunk(delta if incremental else acc, idx))
                chunks.append(
                    engine_chunk(
                        "" if incremental else acc,
                        len(raw_deltas) + 1,
                        finish=True,
                    )
                )

                events = StreamFixture(serving, request, require_reasoning=True).run(
                    chunks
                )
                payloads = event_payloads(events)
                runs[incremental] = [self._normalize_payload(p) for p in payloads]

                completed = find_completed_event(events)["response"]
                output = completed["output"]
                self.assertEqual(
                    [item["type"] for item in output],
                    [
                        "reasoning",
                        "message",
                        "function_call",
                        "function_call",
                        "message",
                    ],
                )
                self.assertEqual(output[0]["content"][0]["text"], "first thought")
                self.assertEqual(output[0]["summary"][0]["text"], "first thought")
                self.assertEqual(output[1]["content"][0]["text"], "Checking now.")
                self.assertEqual(output[2]["name"], "get_weather")
                self.assertEqual(output[2]["arguments"], '{"city": "Beijing"}')
                self.assertEqual(output[3]["name"], "get_time")
                self.assertEqual(output[3]["arguments"], '{"tz": "UTC"}')
                self.assertEqual(output[4]["content"][0]["text"], "Final answer.")

                # Verify persisted response store matches streamed output.
                self.assertEqual(
                    serving.response_store[request.request_id].model_dump()["output"],
                    output,
                )

                # Verify per-item deltas reconstruct each done item exactly.
                for index, field, delta_type in (
                    (0, "summary", "response.reasoning_summary_text.delta"),
                    (1, "content", "response.output_text.delta"),
                    (2, "arguments", "response.function_call_arguments.delta"),
                    (3, "arguments", "response.function_call_arguments.delta"),
                    (4, "content", "response.output_text.delta"),
                ):
                    joined = "".join(
                        p["delta"]
                        for p in payloads
                        if p["type"] == delta_type and p["output_index"] == index
                    )
                    expected = output[index][field]
                    self.assertEqual(
                        joined,
                        expected[0]["text"] if isinstance(expected, list) else expected,
                    )

        self.assertEqual(runs[False], runs[True])

    def test_reopened_reasoning_and_message_items_do_not_bleed(self):
        class _AlternatingReasoningParser:
            def __init__(self, *args, **kwargs):
                self.detector = None
                self._steps = iter(
                    [
                        ("first ", ""),
                        ("thought", ""),
                        ("", "first "),
                        ("", "answer"),
                        ("second ", ""),
                        ("thought", ""),
                        ("", "second "),
                        ("", "answer"),
                    ]
                )

            def parse_stream_chunk(self, _text):
                return next(self._steps, ("", ""))

            def parse_stream_end(self):
                return "", ""

        reset_context()
        publish(
            ServerArgs(model_path="dummy", incremental_streaming_output=True),
            role="tokenizer",
        )
        serving = make_serving()
        serving.reasoning_parser = "deepseek-v41"
        serving.tool_call_parser = None
        request = ResponsesRequest(
            model="x",
            input="hi",
            stream=True,
            store=False,
            reasoning={"summary": "auto"},
        )
        chunks = [engine_chunk(f"t{i}", i) for i in range(1, 9)] + [
            engine_chunk("", 9, finish=True)
        ]

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.ReasoningParser",
            _AlternatingReasoningParser,
        ):
            events = StreamFixture(serving, request, require_reasoning=True).run(chunks)

        output = find_completed_event(events)["response"]["output"]
        self.assertEqual(
            [item["type"] for item in output],
            ["reasoning", "message", "reasoning", "message"],
        )
        self.assertEqual(output[0]["content"][0]["text"], "first thought")
        self.assertEqual(output[0]["summary"][0]["text"], "first thought")
        self.assertEqual(output[1]["content"][0]["text"], "first answer")
        self.assertEqual(output[2]["content"][0]["text"], "second thought")
        self.assertEqual(output[2]["summary"][0]["text"], "second thought")
        self.assertEqual(output[3]["content"][0]["text"], "second answer")

    def test_streaming_buffers_chunks_without_materializing_cumulative_strings(self):
        piece = "a" * 64
        num_pieces = 64
        expected_payload = piece * num_pieces

        cases = (
            (
                "message",
                None,
                None,
                False,
                [],
                None,
                [piece] * num_pieces,
                "response.output_text.delta",
                "message_state",
            ),
            (
                "reasoning",
                "deepseek-v41",
                None,
                True,
                [],
                None,
                ["<think>"] + [piece] * num_pieces + ["</think>", "ok"],
                "response.reasoning_text.delta",
                "reasoning_state",
            ),
            (
                "function_call",
                None,
                None,
                False,
                [
                    {
                        "type": "function",
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"body": {"type": "string"}},
                        },
                    }
                ],
                "required",
                ['[{"name": "write_file", "parameters": {"body": "']
                + [piece] * num_pieces
                + ['"}}]'],
                "response.function_call_arguments.delta",
                "tool_call_states",
            ),
        )

        for (
            case_name,
            reasoning_parser,
            tool_call_parser,
            require_reasoning,
            tools,
            tool_choice,
            deltas,
            delta_event_type,
            state_var,
        ) in cases:
            with self.subTest(kind=case_name):
                reset_context()
                publish(
                    ServerArgs(
                        model_path="dummy",
                        incremental_streaming_output=True,
                    ),
                    role="tokenizer",
                )
                serving = make_serving()
                serving.reasoning_parser = reasoning_parser
                serving.tool_call_parser = tool_call_parser

                req_kwargs = {
                    "model": "x",
                    "input": "hi",
                    "stream": True,
                    "store": False,
                }
                if tools:
                    req_kwargs["tools"] = tools
                if tool_choice is not None:
                    req_kwargs["tool_choice"] = tool_choice
                request = ResponsesRequest(**req_kwargs)
                request_metadata = RequestResponseMetadata(
                    request_id=request.request_id
                )

                chunks = [engine_chunk(d, idx) for idx, d in enumerate(deltas, start=1)]
                chunks.append(engine_chunk("", len(deltas) + 1, finish=True))

                async def run_and_inspect():
                    async def source():
                        for ch in chunks:
                            yield ch

                    gen = serving._responses_stream_generator_non_harmony(
                        request,
                        sampling_params={},
                        result_generator=source(),
                        model_name="x",
                        tokenizer=Mock(),
                        request_metadata=request_metadata,
                        require_reasoning=require_reasoning,
                    )
                    events = []
                    delta_count = 0
                    max_state_str_len = 0
                    while True:
                        try:
                            ev = await gen.__anext__()
                        except StopAsyncIteration:
                            break
                        events.append(ev)
                        if f"event: {delta_event_type}\n" in ev:
                            delta_count += 1
                            frame = gen.ag_frame
                            self.assertIsNotNone(frame)
                            state = frame.f_locals[state_var]
                            if state_var == "tool_call_states":
                                state = state[0]
                            for val in state.values():
                                if isinstance(val, str):
                                    max_state_str_len = max(max_state_str_len, len(val))
                    return events, delta_count, max_state_str_len

                events, delta_count, max_state_str_len = asyncio.run(run_and_inspect())
                self.assertGreaterEqual(delta_count, num_pieces // 2)
                # Chunk-list buffering must never materialize the growing
                # multi-KiB cumulative string inside the live state dict.
                self.assertLess(max_state_str_len, 256)

                output = find_completed_event(events)["response"]["output"]
                if case_name == "message":
                    self.assertEqual(output[0]["content"][0]["text"], expected_payload)
                elif case_name == "reasoning":
                    self.assertEqual(output[0]["content"][0]["text"], expected_payload)
                    self.assertEqual(output[1]["content"][0]["text"], "ok")
                else:
                    self.assertEqual(output[0]["type"], "function_call")
                    self.assertEqual(
                        json.loads(output[0]["arguments"]),
                        {"body": expected_payload},
                    )


if __name__ == "__main__":
    unittest.main()
