import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import orjson
import pytest
from fastapi.responses import ORJSONResponse
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai_harmony import Author, Conversation, Message, Role
from pydantic import ValidationError
from transformers.utils.chat_template_utils import _compile_jinja_template
from utils import (
    MockTemplateManager,
    MockTokenizerManager,
    StreamFixture,
    engine_chunk,
    event_payloads,
    make_serving,
)
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.context import (
    HarmonyContext,
    SimpleContext,
    StreamingHarmonyContext,
)
from sglang.srt.entrypoints.harmony_utils import get_encoding, parse_remaining_state
from sglang.srt.entrypoints.openai import encoding_dsv32, serving_ergo
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    ChatCompletionRequest,
    MessageProcessingResult,
    RequestResponseMetadata,
    ResponsesRequest,
    ResponsesResponse,
)
from sglang.srt.entrypoints.openai.serving_responses import (
    OpenAIServingResponses,
    _MediaInputValidationError,
)
from sglang.srt.function_call.core_types import ToolCallParseError
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    process_content_for_template_format,
)
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.template_detection import ReasoningToggleConfig
from sglang.srt.runtime_context import (
    get_context,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_override

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class InputMessageConstructionTestCase(CustomTestCase):
    @staticmethod
    def _history_call(arguments, **extra):
        return {
            "type": "function_call",
            "call_id": "call_weather",
            "name": "weather",
            "arguments": arguments,
            **extra,
        }

    def test_fresh_invalid_function_arguments_return_input_error(self):
        for arguments in (
            '{"city": "Beij',
            "[]",
            '"city"',
            "1",
            "true",
            "null",
            [],
            1,
            False,
        ):
            for stream, use_harmony in ((False, False), (True, False), (False, True)):
                with self.subTest(
                    arguments=arguments, stream=stream, use_harmony=use_harmony
                ):
                    serving = make_serving()
                    serving.use_harmony = use_harmony
                    status = (
                        {} if isinstance(arguments, str) else {"status": "incomplete"}
                    )
                    request = ResponsesRequest(
                        model="x",
                        input=[
                            {"role": "user", "content": "weather?"},
                            self._history_call(arguments, **status),
                        ],
                        stream=stream,
                        store=False,
                    )
                    response = asyncio.run(serving.create_responses(request))
                    self.assertIsInstance(response, ORJSONResponse)
                    self.assertEqual(response.status_code, 400)
                    error = orjson.loads(response.body)["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertEqual(error["param"], "input")
                    self.assertEqual(
                        error["message"],
                        "input[1] (call_id='call_weather'): function_call "
                        "arguments must be a valid JSON object",
                    )
                    serving.tokenizer_manager.generate_request.assert_not_called()

    def test_accepted_function_arguments_reach_rendering(self):
        class Rendered(Exception):
            pass

        for arguments, extra, expected in (
            ('{ "city": "Beijing" }', {}, '{ "city": "Beijing" }'),
            ("{}", {}, "{}"),
            ("", {}, "{}"),
            ("  ", {}, "{}"),
            (None, {}, "{}"),
            ({"city": "Beijing"}, {}, '{"city":"Beijing"}'),
            # A truncated call this server emitted, echoed back by a stateless client.
            ('{"city": "Beij', {"status": "incomplete"}, "{}"),
            ('{"city": "Beij', {"status": "in_progress"}, "{}"),
        ):
            for use_harmony in (False, True):
                with self.subTest(arguments=arguments, use_harmony=use_harmony):
                    serving = make_serving()
                    serving.use_harmony = use_harmony
                    request = ResponsesRequest(
                        model="x",
                        input=[self._history_call(arguments, **extra)],
                        store=False,
                    )
                    target = (
                        "_make_request_with_harmony" if use_harmony else "_make_request"
                    )
                    with patch.object(serving, target, side_effect=Rendered):
                        with self.assertRaises(Rendered):
                            asyncio.run(serving.create_responses(request))
                    if not use_harmony:
                        messages = serving._construct_input_messages(request)
                        self.assertEqual(
                            messages[0]["tool_calls"][0]["function"]["arguments"],
                            expected,
                        )

    def test_harmony_truncated_call_echo_reaches_rendering(self):
        class Rendered(Exception):
            pass

        parser = Mock(
            current_content='{"city": "Beij',
            current_role=Role.ASSISTANT,
            current_recipient="functions.weather",
            current_channel="commentary",
        )
        (item,) = parse_remaining_state(parser)
        serving = make_serving()
        serving.use_harmony = True
        request = ResponsesRequest(model="x", input=[item.model_dump()], store=False)
        with patch.object(serving, "_make_request_with_harmony", side_effect=Rendered):
            with self.assertRaises(Rendered):
                asyncio.run(serving.create_responses(request))

    def test_harmony_malformed_call_is_marked_incomplete(self):
        for arguments, status in (('{"city": "Beij', "incomplete"), ("{}", None)):
            with self.subTest(arguments=arguments):
                message = (
                    Message.from_role_and_content(Role.ASSISTANT, arguments)
                    .with_channel("commentary")
                    .with_recipient("functions.weather")
                )
                context = Mock(
                    messages=[message],
                    num_init_messages=0,
                    parser=Mock(current_content=""),
                )
                (item,) = make_serving()._make_response_output_items_with_harmony(
                    context
                )
                self.assertEqual(item.status, status)

    @staticmethod
    def _streamed_calls(parser, text, finish, tools):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = parser
        request = ResponsesRequest(
            model="x", input="weather?", tools=tools, stream=True, store=False
        )
        last = engine_chunk(text, finish=True)
        last["meta_info"]["finish_reason"] = {"type": finish}
        events = StreamFixture(serving, request).run_seq(
            [engine_chunk(text[: len(text) // 2]), last]
        )
        calls = [
            payload["item"]
            for kind, payload in events
            if kind == "response.output_item.done"
            and payload["item"]["type"] == "function_call"
        ]
        return serving, calls

    def test_streamed_malformed_call_echo_reaches_rendering(self):
        class Rendered(Exception):
            pass

        text = (
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0"
            '<|tool_call_argument_begin|>{"city": "Beij'
        )
        tools = [{"type": "function", "name": "weather"}]
        # Cut off by the token limit, or malformed JSON the model ended normally.
        for finish in ("length", "stop"):
            with self.subTest(finish=finish):
                serving, (call,) = self._streamed_calls("kimi_k2", text, finish, tools)
                self.assertEqual(call["arguments"], '{"city": "Beij')
                self.assertEqual(call["status"], "incomplete")

                # A stateless client replays the streamed call with its result.
                replay = ResponsesRequest(
                    model="x",
                    input=[
                        {"role": "user", "content": "weather?"},
                        call,
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": "Error: arguments are not valid JSON",
                        },
                    ],
                    tools=tools,
                    store=False,
                )
                with patch.object(serving, "_make_request", side_effect=Rendered):
                    with self.assertRaises(Rendered):
                        asyncio.run(serving.create_responses(replay))

    def test_streamed_finished_call_stays_completed_when_next_is_cut_off(self):
        # The parser still holds the second call when the token limit hits.
        text = (
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0"
            '<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|>'
            "<|tool_call_begin|>functions.weather:1"
        )
        tools = [{"type": "function", "name": "weather"}]
        _, (call,) = self._streamed_calls("kimi_k2", text, "length", tools)
        self.assertEqual(call["arguments"], '{"city": "Paris"}')
        self.assertEqual(call["status"], "completed")

    def test_streamed_call_closed_before_length_stays_completed(self):
        text = (
            '<|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|>'
            '<|open|>argument key="city" type="string"<|sep|>Beijing'
            "<|close|>argument<|sep|><|close|>call<|sep|>"
        )
        tools = [{"type": "function", "name": "weather"}]
        _, (call,) = self._streamed_calls("kimi_k3", text, "length", tools)
        self.assertEqual(call["arguments"], '{"city": "Beijing"}')
        self.assertEqual(call["status"], "completed")

    def test_stored_invalid_arguments_keep_legacy_fallback(self):
        class Rendered(Exception):
            pass

        for arguments in ('{"city": "Beij', "[]", "null", [], False):
            with self.subTest(arguments=arguments):
                serving = make_serving()
                serving.enable_response_store = True
                serving.response_store["resp_prev"] = Mock(id="resp_prev", output=[])
                serving.msg_store["resp_prev"] = [self._history_call(arguments)]
                request = ResponsesRequest(
                    model="x", previous_response_id="resp_prev", input="continue"
                )
                with patch.object(serving, "_make_request", side_effect=Rendered):
                    with self.assertRaises(Rendered):
                        asyncio.run(serving.create_responses(request))
                messages = serving._construct_input_messages(request)
                self.assertEqual(
                    messages[0]["tool_calls"][0]["function"]["arguments"], "{}"
                )

    def test_previous_response_replays_assistant_text_not_instructions(self):
        serving = make_serving()
        prev_response = Mock(id="resp_prev")
        prev_response.output = [
            ResponseReasoningItem(
                id="rs_prev", summary=[], type="reasoning", content=None, status=None
            ),
            ResponseOutputMessage(
                id="msg_prev",
                content=[
                    ResponseOutputText(
                        text="first answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                    ResponseOutputText(
                        text="second answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
        ]
        serving.msg_store["resp_prev"] = [
            {"role": "user", "content": "old input"},
            *[item.model_dump(exclude_none=True) for item in prev_response.output],
        ]

        request = ResponsesRequest(
            model="x",
            instructions="Be brief",
            previous_response_id="resp_prev",
            input="new input",
            store=False,
        )

        messages = serving._construct_input_messages(request, prev_response)

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "old input"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "first answer part"},
                        {"type": "text", "text": "second answer part"},
                    ],
                },
                {"role": "user", "content": "new input"},
            ],
        )

    def test_stored_tool_turn_matches_client_replay_without_old_instructions(self):
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True), role="tokenizer"
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                serving = make_serving()
                serving.reasoning_parser = "deepseek-r1"
                serving.tool_call_parser = None
                request = ResponsesRequest(
                    model="x",
                    input="old input",
                    instructions="OLD INSTRUCTION",
                    tools=[{"type": "function", "name": "lookup"}],
                    tool_choice="required",
                    store=True,
                    stream=stream,
                )
                chunk = engine_chunk(
                    '<think>secret plan</think>[{"name":"lookup","parameters":{}}]',
                    finish=True,
                )
                if stream:
                    StreamFixture(serving, request).run([chunk])
                    response = serving.response_store[request.request_id]
                else:
                    context = SimpleContext()
                    context.append_output(chunk)

                    async def empty():
                        if False:
                            yield

                    response = asyncio.run(
                        serving.responses_full_generator(
                            request,
                            {},
                            empty(),
                            context,
                            "x",
                            Mock(),
                            RequestResponseMetadata(request_id=request.request_id),
                            require_reasoning=False,
                        )
                    )
                call = next(
                    item for item in response.output if item.type == "function_call"
                )
                result = {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": "answer 42",
                }
                for instructions in ("NEW INSTRUCTION", None):
                    followup = ResponsesRequest(
                        model="x",
                        previous_response_id=response.id,
                        input=[result],
                        instructions=instructions,
                        store=False,
                    )
                    explicit = ResponsesRequest(
                        model="x",
                        input=[{"role": "user", "content": "old input"}]
                        + [item.model_dump() for item in response.output]
                        + [result],
                        instructions=instructions,
                        store=False,
                    )
                    messages = serving._construct_input_messages(followup, response)
                    self.assertEqual(
                        messages, serving._construct_input_messages(explicit)
                    )
                    self.assertNotIn("OLD INSTRUCTION", str(messages))
                    self.assertIn("secret plan", str(messages))
                    self.assertIn(call.call_id, str(messages))
                self.assertEqual(
                    [item["type"] for item in serving.msg_store[response.id][1:]],
                    ["reasoning", "function_call"],
                )

    def test_harmony_instructions_are_rebuilt_for_each_request(self):
        serving = make_serving()
        serving.use_harmony = True
        previous = Mock(id="resp_previous", output=[])
        first = ResponsesRequest(
            model="x", input="old input", instructions="OLD INSTRUCTION"
        )
        messages = serving._construct_input_messages_with_harmony(first, None)
        serving.msg_store[previous.id] = messages[2:]
        for instructions in ("NEW INSTRUCTION", None):
            request = ResponsesRequest(
                model="x",
                input="next",
                instructions=instructions,
                previous_response_id=previous.id,
            )
            actual = serving._construct_input_messages_with_harmony(request, previous)
            expected = serving._construct_input_messages_with_harmony(request, None)
            self.assertEqual(actual[:2], expected[:2])
            self.assertEqual(actual[2:], messages[2:] + expected[2:])

    def test_replay_keeps_commentary_with_ordered_tool_calls(self):
        """Splitting commentary from its calls inserts an assistant sampling
        boundary before those calls, so replay must preserve one logical turn."""
        for call_count in (1, 2):
            with self.subTest(call_count=call_count):
                serving = make_serving()
                calls = [
                    {
                        "type": "function_call",
                        "call_id": f"call_{index}",
                        "name": f"tool_{index}",
                        "arguments": f'{{"index":{index}}}',
                    }
                    for index in range(call_count)
                ]
                outputs = [
                    {
                        "type": "function_call_output",
                        "call_id": f"call_{index}",
                        "output": f"result {index}",
                    }
                    for index in range(call_count)
                ]
                request = ResponsesRequest(
                    model="x",
                    input=[
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "plan"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": "working",
                            "phase": "commentary",
                        },
                        *calls,
                        *outputs,
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "conclusion"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": "answer",
                            "phase": "final_answer",
                        },
                    ],
                    store=False,
                )

                messages = serving._construct_input_messages(request)

                self.assertEqual(
                    messages,
                    [
                        {
                            "role": "assistant",
                            "reasoning_content": "plan",
                            "phase": "commentary",
                            "content": "working",
                            "tool_calls": [
                                {
                                    "id": f"call_{index}",
                                    "type": "function",
                                    "function": {
                                        "name": f"tool_{index}",
                                        "arguments": f'{{"index":{index}}}',
                                    },
                                }
                                for index in range(call_count)
                            ],
                        },
                        *[
                            {
                                "role": "tool",
                                "tool_call_id": f"call_{index}",
                                "content": f"result {index}",
                            }
                            for index in range(call_count)
                        ],
                        {
                            "role": "assistant",
                            "reasoning_content": "conclusion",
                            "phase": "final_answer",
                            "content": "answer",
                        },
                    ],
                )

        boundary_request = ResponsesRequest(
            model="x",
            input=[
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "intermediate",
                    "phase": "commentary",
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "done",
                    "phase": "final_answer",
                },
            ],
            store=False,
        )
        self.assertEqual(
            serving._construct_input_messages(boundary_request),
            [
                {
                    "role": "assistant",
                    "content": "intermediate",
                    "phase": "commentary",
                },
                {"role": "assistant", "content": "done", "phase": "final_answer"},
            ],
        )

    def test_replay_preserves_post_tool_text_and_ergo_order(self):
        ks = "open close reasoning_open reasoning_close function_open function_close"
        ids = (99, 100, 1, 2, 3, 4)
        proto = SimpleNamespace(**{f"{k}_id": v for k, v in zip(ks.split(), ids)})
        tok = SimpleNamespace(control_protocol=proto, encode=lambda s: [s] if s else [])
        fmt = lambda xs: "".join(f"<{x}>" if isinstance(x, int) else x for x in xs)
        em = serving_ergo.encode_messages
        enc = lambda ms, **kw: fmt(em(ms, tokenizer=tok, **kw))
        C, F = "commentary", "final_answer"
        ce, A = "\nCodeExecutor<99>", "\nAssistant<99>"
        st = lambda t: {"type": "summary_text", "text": t}
        r = lambda t: {"type": "reasoning", "summary": [st(t)]}
        mk = {"type": "message", "role": "assistant"}
        m = lambda t, p=None: {**mk, "content": t, **({"phase": p} if p else {})}
        ck = {"type": "function_call", "arguments": "{}"}
        c = lambda i, n="f": {**ck, "call_id": i, "name": n}
        o = lambda i, t: {"type": "function_call_output", "call_id": i, "output": t}
        base, srv = dict(model="x", store=False), make_serving()
        ds_it = [{"role": "user", "content": "hi"}, c("c1"), m("B"), o("c1", "ok")]
        srv.msg_store["p0"] = ds_it[:-1]
        ds_kw = ({"input": ds_it}, {"previous_response_id": "p0", "input": ds_it[-1:]})
        enc_ds, fn_m = encoding_dsv32.encode_messages, srv._construct_input_messages
        for kw in ds_kw:
            ms = [{"role": "system", "content": ""}]
            ms.extend(fn_m(ResponsesRequest(**base, **kw)))
            for tm in ("chat", "thinking"):
                self.assertIn("ok", enc_ds(ms, thinking_mode=tm))
        pairs = (("system", "s"), ("user", "u"), ("assistant", "a"), ("assistant", "b"))
        raw = [{"role": k, "content": v} for k, v in pairs]
        pay = {"model": "x", "messages": raw, "_joined_assistant_indices": [3]}
        cr = ChatCompletionRequest.model_validate(pay)
        ji0 = cr._joined_assistant_indices
        self.assertEqual(ji0, frozenset())
        self.assertNotIn("_joined_assistant_indices", cr.model_dump())
        cmsgs = [x.model_dump() for x in cr.messages]
        want = f"System<99>s<100>\nUser<99>u<100>{A}<1><2>a<100>{A}<1><2>b"
        for cont, tail in ((True, ""), (False, f"<100>{A}<1>")):
            out = enc(cmsgs, continue_final_message=cont, joined_indices=ji0)
            self.assertEqual(out, want + tail)
        fn_d = {"name": "f", "arguments": "{}"}
        tc = [{"id": "c1", "type": "function", "function": fn_d}]
        split = [raw[0], {"role": "assistant", "tool_calls": tc}, raw[2]]
        split.append({"role": "tool", "tool_call_id": "c1", "content": "r"})
        self.assertRaisesRegex(
            ValueError, "requires 1 results; got 0", em, split, tokenizer=tok
        )
        srv.chat_encoding_spec = "ergo"
        f0 = '{"name":"f","arguments":{}}'
        f1, f2 = f0.replace('"f"', '"f1"'), f0.replace('"f"', '"f2"')
        c1 = [r("R"), m("A", C), c("c1"), m("B", F), o("c1", "r")]
        c2 = [r("R"), c("c1"), m("B"), o("c1", "r")]
        c3 = [r("R1"), m("A", C), c("c1"), r("R2"), m("B", F), o("c1", "r")]
        c4 = [m("A", C), c("c1", "f1"), m("B", C), c("c2", "f2"), m("D", F)]
        c4 += [o("c2", "2"), o("c1", "1")]
        c5 = [m("a", C), m("b", F)]
        e1 = f"{A}<1>R<2>A<3>{f0}<4>B<100>{ce}r<100>"
        e2 = f"{A}<1>R<2><3>{f0}<4>B<100>{ce}r<100>"
        e3 = f"{A}<1>R1<2>A<3>{f0}<4><1>R2<2>B<100>{ce}r<100>"
        e4 = f"{A}<1><2>A<3>{f1}<4>B<3>{f2}<4>D<100>{ce}1<100>{ce}2<100>"
        e5 = f"{A}<1><2>a<100>{A}<1><2>b<100>"
        cases = ((c1, e1), (c2, e2), (c3, e3), (c4, e4), (c5, e5))
        for i, (it, exp) in enumerate(cases):
            srv.msg_store[f"r{i}"] = it[:-1]
            modes = ({"instructions": "s", "input": it}, {"input": it})
            modes += ({"previous_response_id": f"r{i}", "input": it[-1:]},)
            for kw in modes:
                ms = fn_m(ResponsesRequest(**base, **kw))
                ji = serving_ergo.ErgoChatEncodingAdapter.joined_assistant_indices(ms)
                got = fmt(em(ms, tokenizer=tok, joined_indices=ji)[4:-3])
                self.assertEqual(got, exp)
        vocab = {10: b'{"name":"f",', 11: b'"arguments":{"a":"hi', 12: b"ST", 13: b"OP"}
        vocab |= {14: b"\xc3", 15: b"\xa9", 16: b"hi ", 17: b"a", 18: b'"}}'}
        dec_n, eq = [0], self.assertEqual

        def _dec(xs):
            dec_n[0] += 1
            return b"".join(vocab.get(x, b"") for x in xs).decode("utf-8", "replace")

        dtok = SimpleNamespace(control_protocol=proto, eos_token_id=101, decode=_dec)
        kw_a = dict(tokenizer=dtok, reasoning_parser="ergo", tool_call_parser="ergo")
        adp = serving_ergo.ErgoChatEncodingAdapter(**kw_a, chat_hooks=None)
        kw_p = dict(request=None, require_reasoning=False, parse_tool_calls=True)
        fr_s, lps = {"type": "stop", "matched": "STOP"}, [f"lp{i}" for i in range(5)]
        ps_kw = {**kw_p, "output_ids": [3, 10, 11, 12, 13], "finish_reason": fr_s}
        segs = adp.parse_responses_segments(**ps_kw, output_logprobs=lps)
        raw_arg = '{"name":"f","arguments":{"a":"hi'
        eq(segs, (("content", raw_arg, ["lp1", "lp2"]),))
        kw_o = dict(starts_in_reasoning=False, parse_tool_calls=True)
        p_u8 = serving_ergo.ErgoOutputParser(dtok, **kw_o, stop=("é",))
        eq(p_u8.feed([3, 10, 11, 14]).segments, ())
        d_u8 = p_u8.finish([15], {"type": "stop", "matched": "é"})
        eq((d_u8.content, [pos for _, pos in p_u8._spans[-1]]), (raw_arg, [1, 2]))
        p_s = serving_ergo.ErgoOutputParser(dtok, **kw_o, stop=("aé",))
        out_s = "".join(p_s.feed([t]).content for t in (16, 17, 14))
        eq(out_s + p_s.finish([15], {"type": "stop", "matched": "aé"}).content, "hi ")
        dec_n[0], fr_l = 0, {"type": "length"}
        s0_kw = {**kw_p, "output_ids": [3, 10, 11, 11, 11], "finish_reason": fr_l}
        eq((adp.parse_responses_segments(**s0_kw)[0][0], dec_n[0]), ("content", 1))
        tc_kw = {**kw_p, "output_ids": [3, 10, 11, 18, 4], "finish_reason": fr_l}
        tc = adp.parse_responses_segments(**tc_kw)[0]
        eq((tc[0], tc[1].tool_index, tc[1].name), ("tool_call", 0, "f"))
        eq(tc[1].parameters, '{"a": "hi"}')
        kw_r = dict(starts_in_reasoning=True, parse_tool_calls=False)
        pr = serving_ergo.ErgoOutputParser(dtok, **kw_r, stream_reasoning=False)
        eq((pr.feed([16]).reasoning, pr.feed([2]).reasoning), ("", "hi "))
        eq((pr.feed([1, 17]).reasoning, pr.finish([], fr_l).reasoning), ("", "a"))
        from sglang.srt.entrypoints.ollama import protocol as op
        from sglang.srt.entrypoints.ollama import serving as osrv
        from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

        et, seen_ids = object.__new__(ErgoTokenizer), []
        et.control_protocol, et.encode = proto, lambda s: [ord(s[0])] if s else []

        async def _gen(req, _raw):
            seen_ids.append(req.input_ids)
            yield {"text": "ok", "meta_info": {}}

        om = SimpleNamespace(served_model_name="m", tokenizer=et, generate_request=_gen)
        ms = [{"role": "user", "content": "x"}]
        os = osrv.OllamaServing(om)
        for tk, tail in ((None, [99, 1]), (False, [99, 1, 2]), (True, [99, 1])):
            oreq = op.OllamaChatRequest(model="m", messages=ms, stream=False, think=tk)
            res = asyncio.run(os.handle_chat(oreq, None))
            eq((res.message.content, seen_ids[-1][-len(tail) :]), ("ok", tail))


class ResponseTemplateRequiredToolTestCase(CustomTestCase):
    # Every field is delimited, so the template gives no field to the JSON.
    TEMPLATE = {
        "start_anchor": "<assistant>",
        "fields": {
            "thinking": {"open": "<think>", "close": "</think>"},
            "content": {"open": "<answer>", "close": "</answer>"},
            "tool_calls": {
                "open_pattern": r"<call:(?P<name>\w+)>",
                "close": "</call>",
                "content": "json",
                "repeats": True,
                "transform": {
                    "type": "function",
                    "function": {"name": "{name}", "arguments": "{content}"},
                },
            },
        },
    }

    # A call after the reasoning, closed by the tool closer detokenization keeps.
    _CALL = (
        '<think>Check the forecast.</think><call:get_weather>{"city": "Paris"}</call>'
    )
    _BEAM = {"reasoning_parser": "beam", "tool_call_parser": "beam"}

    @staticmethod
    def _output(text, matched):
        return {
            "text": text,
            "meta_info": {
                "prompt_tokens": 3,
                "completion_tokens": 9,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": matched},
            },
        }

    def _respond(
        self,
        stream,
        *,
        output,
        reasoning_parser="response_template",
        tool_call_parser="response_template",
        **request_fields,
    ):
        serving = make_serving()
        serving.default_chat_template_kwargs = None
        serving.reasoning_parser = reasoning_parser
        serving.tool_call_parser = tool_call_parser
        serving._reasoning_detector = (
            ReasoningParser.DetectorMap[reasoning_parser](
                response_template=self.TEMPLATE
            )
            if reasoning_parser
            else None
        )
        # Always-on reasoning: the output grammar starts after the reasoning.
        serving.template_manager.reasoning_config = (
            ReasoningToggleConfig(special_case="always") if reasoning_parser else None
        )
        tokenizer = serving.tokenizer_manager.tokenizer
        tokenizer.response_template = self.TEMPLATE
        tokenizer.encode.side_effect = lambda literal, **_: (
            [7] if literal == "</call>" else [1, 2, 3]
        )
        tokenizer.decode.return_value = "<assistant>"

        async def fake_generate(
            request_id, request_prompt, adapted_request, sampling_params, context, **_
        ):
            self.sampling_params = sampling_params
            for item in output if isinstance(output, list) else [output]:
                context.append_output(item)
                yield context

        serving._generate_with_builtin_tools = fake_generate
        request_fields.setdefault(
            "tools",
            [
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
        request = ResponsesRequest(
            model="x",
            input="Weather?",
            stream=stream,
            store=False,
            **request_fields,
        )
        rendered = MessageProcessingResult(
            prompt="<assistant>",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

        async def respond():
            response = await serving.create_responses(request)
            if isinstance(response, ORJSONResponse):
                return response
            if stream:
                events = [event async for event in response]
                return event_payloads(events)[-1]["response"]
            return response.model_dump()

        with patch.object(
            serving, "_apply_conversation_template", return_value=rendered
        ):
            return asyncio.run(respond())

    def test_call_ended_by_another_stop_token_is_complete(self):
        """A complete call ended by a stop token other than its closer must not be
        dropped."""
        output = self._output(self._CALL.removesuffix("</call>"), matched=2)
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(
                    stream, output=output, **self._BEAM, tool_choice="required"
                )

                self.assertEqual(
                    [item["type"] for item in response["output"]],
                    ["reasoning", "function_call"],
                )
                call = response["output"][1]
                self.assertEqual(orjson.loads(call["arguments"]), {"city": "Paris"})

    def test_automatic_call_needs_a_grammar_from_the_message_start(self):
        """A single automatic call must not go unenforced when output may skip the
        reasoning."""
        fields = {
            **self.TEMPLATE["fields"],
            "thinking": {"open_pattern": r"<think>\s*", "close": "</think>"},
        }
        self.TEMPLATE = {**self.TEMPLATE, "fields": fields}

        response = self._respond(
            False,
            output=self._output(self._CALL, matched=7),
            **self._BEAM,
            parallel_tool_calls=False,
        )

        self.assertEqual(response.status_code, 400)

    def test_json_answer_admits_only_declared_calls(self):
        """Before a JSON answer, the grammar must admit only calls to declared
        tools."""
        constraint = {"text": {"format": {"type": "json_object"}}}
        call = self._output(self._CALL, matched=7)
        answer = self._output(
            '<think>Check the forecast.</think><answer>{"a": 1}', matched=2
        )
        self._respond(
            False,
            output=answer,
            reasoning_parser="beam",
            tool_call_parser="response_template",
            **constraint,
        )
        grammar = Grammar.from_structural_tag(self.sampling_params["structural_tag"])
        self.assertTrue(_is_grammar_accept_string(grammar, call["text"]))
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, call["text"].replace("get_weather", "delete_all")
            )
        )
        self.assertEqual(
            self._respond(
                False,
                output=answer,
                **self._BEAM,
                parallel_tool_calls=False,
                **constraint,
            ).status_code,
            400,
        )

    def test_kept_tool_closer_after_json_answer_is_trimmed_incrementally(self):
        """A kept tool closer must not leak into a JSON answer opened in an earlier
        increment."""
        make_serving()
        enter_override(
            self, get_context().override_server_args(incremental_streaming_output=True)
        )
        last = self._output(": 1}</call>", matched=7)
        first = {
            **last,
            "text": '<think>Check the forecast.</think><answer>{"a"',
            "meta_info": {**last["meta_info"], "finish_reason": None},
        }

        response = self._respond(
            True,
            output=[first, last],
            **self._BEAM,
            text={"format": {"type": "json_object"}},
        )

        message = response["output"][-1]
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["content"][0]["text"], '{"a": 1}')

    def test_flat_tool_with_a_stray_function_field_is_served(self):
        """A tool field the parser does not read must not fail the response."""
        tool = {
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
            "function": False,
        }
        output = self._output(
            "<think>Check the forecast.</think><answer>Sunny.", matched=2
        )
        response = self._respond(False, output=output, **self._BEAM, tools=[tool])

        self.assertEqual(response["output"][-1]["type"], "message")
        self.assertEqual(response["output"][-1]["content"][0]["text"], "Sunny.")

    def test_tool_markup_inside_an_answer_is_answer_data(self):
        """Tool markup inside a text or JSON answer must stay in the answer, never
        become a call, whether the opener arrives split or together with the
        answer and whether or not a reasoning parser separates the reasoning. A
        call instead of the answer stays a call."""
        reasoning = "<think>Check the forecast.</think>"
        markup = self._CALL.removeprefix(reasoning)
        payload = orjson.dumps({"note": markup}).decode()
        call = self._output(self._CALL, matched=7)
        text_answer = "A call looks like " + markup.removesuffix("</call>") + "."
        for answer, response_format, reasoning_parsers in (
            (text_answer, {}, ("beam", None)),
            # Without a reasoning parser, JSON output starts at the first token.
            (payload, {"text": {"format": {"type": "json_object"}}}, ("beam",)),
        ):
            text = reasoning + "<answer>" + answer
            whole = self._output(text, matched=2)
            cut = text.index("<answer>") + len("<ans")
            first = {
                **whole,
                "text": text[:cut],
                "meta_info": {**whole["meta_info"], "finish_reason": None},
            }
            split = [first, {**whole, "text": text[cut:]}]
            for reasoning_parser in reasoning_parsers:
                if reasoning_parser:
                    answered = [("reasoning", None), ("message", answer)]
                    called = [("reasoning", None), ("function_call", "get_weather")]
                else:
                    answered = [("message", text)]
                    called = [("message", reasoning), ("function_call", "get_weather")]
                for stream, output in (
                    (False, whole),
                    (True, whole),
                    (True, split),
                    (False, call),
                    (True, call),
                ):
                    with self.subTest(
                        answer=answer,
                        reasoning_parser=reasoning_parser,
                        stream=stream,
                        split=output is split,
                        call=output is call,
                    ):
                        if output is split:
                            make_serving()
                            enter_override(
                                self,
                                get_context().override_server_args(
                                    incremental_streaming_output=True
                                ),
                            )
                        response = self._respond(
                            stream,
                            output=output,
                            reasoning_parser=reasoning_parser,
                            tool_call_parser="beam",
                            **response_format,
                        )

                        self.assertEqual(
                            [
                                (
                                    item["type"],
                                    item["content"][0]["text"]
                                    if item["type"] == "message"
                                    else item.get("name"),
                                )
                                for item in response["output"]
                            ],
                            called if output is call else answered,
                        )


class InputItemNormalizationTestCase(CustomTestCase):
    def test_function_call_output_keeps_media_parts(self):
        video = {"type": "video_url", "video_url": {"url": "https://x/clip.mp4"}}
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Screenshot captured."},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA"},
                    video,
                ],
            }
        )

        ChatCompletionMessageGenericParam(**normalized)
        self.assertEqual(
            normalized["content"],
            [
                {"type": "text", "text": "Screenshot captured."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"},
                },
                video,
            ],
        )

    def test_function_call_output_with_image_drops_parts_chat_rejects(self):
        image = {"type": "input_image", "image_url": "data:image/png;base64,AA"}
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Page 1 preview."},
                    {
                        "type": "input_file",
                        "file_data": "data:application/pdf;base64,JVBE",
                        "filename": "report.pdf",
                    },
                    {"type": "input_image", "file_id": "file-123"},
                    {"type": "refusal", "refusal": "no"},
                    {"note": "untyped"},
                    {"type": "tool_reference"},
                    image,
                ],
            }
        )

        ChatCompletionMessageGenericParam(**normalized)
        self.assertEqual(
            normalized["content"],
            [
                {"type": "text", "text": "Page 1 preview."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"},
                },
            ],
        )

    def test_function_call_output_with_only_a_file_id_image_is_rejected(self):
        file_id_image = {"type": "input_image", "file_id": "file-123"}
        for output in [
            [file_id_image],
            [file_id_image, {"type": "input_text", "text": ""}],
        ]:
            with self.subTest(output=output):
                with self.assertRaises(_MediaInputValidationError):
                    OpenAIServingResponses._normalize_response_message_for_chat(
                        {
                            "type": "function_call_output",
                            "call_id": "call_abc",
                            "output": output,
                        }
                    )

        kept = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [{"type": "input_text", "text": "No screen."}, file_id_image],
            }
        )
        self.assertEqual(kept["content"], [{"type": "text", "text": "No screen."}])

    def test_function_call_output_image_flattens_on_a_text_only_model(self):
        request = ResponsesRequest(
            model="m",
            input=[
                {"type": "message", "role": "user", "content": "Take a screenshot."},
                {
                    "type": "function_call",
                    "call_id": "call_abc",
                    "name": "screenshot",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_abc",
                    "output": [
                        {"type": "input_text", "text": "Screenshot captured."},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AA",
                        },
                    ],
                },
            ],
        )

        # Media validation would turn a kept image into a 400 on this model.
        messages = make_serving(is_multimodal=False)._construct_input_messages(request)
        self.assertEqual(messages[-1]["content"], "Screenshot captured.")

    def test_function_call_output_with_a_malformed_image_url_fails_validation(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [{"type": "image_url", "image_url": ["data:,"]}],
            }
        )

        # Chat validation turns this into a 400; a crash here would be a 500.
        with self.assertRaises(ValidationError):
            ChatCompletionMessageGenericParam(**normalized)

    def test_tool_output_image_keeps_its_slot_before_a_user_image(self):
        template = (
            Path(__file__).resolve().parents[5]
            / "examples/chat_template/tool_chat_template_llama4_pythonic.jinja"
        ).read_text()
        screenshot, photo = "data:image/png;base64,AA", "data:image/png;base64,BB"
        items = [
            {"type": "message", "role": "user", "content": "Take a screenshot."},
            {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "screenshot",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Screenshot captured."},
                    {"type": "input_image", "image_url": screenshot},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Compare it with my photo."},
                    {"type": "input_image", "image_url": photo},
                ],
            },
        ]
        content_format = detect_jinja_template_content_format(template)
        image_data = []
        messages = [
            process_content_for_template_format(
                OpenAIServingResponses._normalize_response_message_for_chat(item),
                content_format,
                image_data,
                [],
                [],
                [],
            )
            for item in items
        ]
        prompt = _compile_jinja_template(template).render(
            messages=messages, bos_token="", add_generation_prompt=True
        )

        # The loader fills placeholders with image_data in order, so the n-th
        # <|image|> must sit in the turn that carried the n-th image.
        placeholder_turns = [
            chunk.rsplit("<|header_start|>", 1)[1].split("<|header_end|>")[0]
            for chunk in prompt.split("<|image|>")[:-1]
        ]
        self.assertEqual(placeholder_turns, ["ipython", "user"])
        self.assertEqual([image.url for image in image_data], [screenshot, photo])


class MultimodalRequestTestCase(CustomTestCase):
    def test_multimodal_token_first_specs_route_through_prompt_ids(self):
        """Bug regression: token-first encoders leave prompt == "" with
        non-empty prompt_ids; forwarding the empty text 400s in
        _tokenize_texts, so the multimodal branch must forward prompt_ids."""
        for spec in ("inkling", "kimi_k3"):
            with self.subTest(spec=spec):
                serving = make_serving(is_multimodal=True)
                serving.chat_encoding_spec = spec
                serving._process_messages = Mock(
                    return_value=MessageProcessingResult(
                        prompt="",
                        prompt_ids=[4, 5, 6],
                        image_data=None,
                        audio_data=None,
                        video_data=None,
                        modalities=[],
                        stop=[],
                    )
                )
                request = ResponsesRequest(model="x", input="hi", store=False)

                _, request_prompts, engine_prompts, _ = asyncio.run(
                    serving._make_request(
                        request, None, serving.tokenizer_manager.tokenizer
                    )
                )

                self.assertEqual(engine_prompts, [[4, 5, 6]])
                self.assertEqual(request_prompts, [[4, 5, 6]])


class OutputItemsTestCase(CustomTestCase):
    def setUp(self):
        # qwen3_coder is the default for this class; the one no-native-parser
        # case overrides it.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.serving = make_serving()
        self.serving.tool_call_parser = "qwen3_coder"

    def _function_tool_request(self):
        return ResponsesRequest(
            model="x",
            input="weather?",
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

    def test_qwen4_call_unfinished_at_a_natural_stop_raises_the_typed_error(self):
        serving = self.serving
        output = "On it. <tool_call>\n<function=get_weather>\n<parameter=city>\nPar"
        with patch.object(serving, "tool_call_parser", "qwen4"):
            with self.assertRaises(ToolCallParseError) as raised:
                serving._make_response_output_items(
                    self._function_tool_request(),
                    output,
                    tokenizer=Mock(),
                    require_reasoning=False,
                    finish_reason={"type": "stop", "matched": None},
                )
            self.assertEqual(raised.exception.error_type, "incomplete_tool_call")

            output_items = serving._make_response_output_items(
                self._function_tool_request(),
                output,
                tokenizer=Mock(),
                require_reasoning=False,
                finish_reason={"type": "length"},
            )
        (message,) = output_items
        self.assertEqual(message.content[0].text, "On it. ")

    def test_k2_output_parser_reuses_effective_template_effort(self):
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            TokenizeRequest,
        )
        from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize

        serving = self.serving
        serving.reasoning_parser = "k2_horizon"
        serving.template_manager.chat_template_name = None
        tokenizer = serving.tokenizer_manager.tokenizer
        tokenizer.apply_chat_template.return_value = [4, 5, 6]
        tokenize = OpenAIServingTokenize.__new__(OpenAIServingTokenize)
        tokenize.chat_serving = serving
        tokenize.tokenizer_manager = serving.tokenizer_manager

        low = {"reasoning_effort": "low"}
        for defaults, template_kwargs, native_effort in (
            (low, {}, "medium"),
            (low, {"reasoning_effort": None}, "medium"),
            ({}, low, None),
            ({"reasoning_effort": "high"}, low, "medium"),
        ):
            with self.subTest(defaults=defaults, template_kwargs=template_kwargs):
                serving.default_chat_template_kwargs = defaults
                request = ResponsesRequest(
                    model="IFM/K2-Horizon-7B",
                    input="hi",
                    chat_template_kwargs=template_kwargs,
                    reasoning={"effort": native_effort} if native_effort else None,
                    store=False,
                )

                asyncio.run(serving._make_request(request, None, tokenizer))

                render_call = tokenizer.apply_chat_template.call_args
                self.assertEqual(render_call.kwargs["reasoning_effort"], "low")
                output_items = serving._make_response_output_items(
                    request,
                    "work</ifm|think_faster>\nanswer",
                    tokenizer=tokenizer,
                    require_reasoning=True,
                )
                self.assertEqual(output_items[0].content[0].text, "work")
                self.assertEqual(output_items[1].content[0].text, "\nanswer")

                chat_fields = dict(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    chat_template_kwargs=template_kwargs,
                    reasoning_effort=native_effort,
                )
                for prepare, request_type in (
                    (serving._convert_to_internal_request, ChatCompletionRequest),
                    (
                        lambda req: asyncio.run(tokenize._tokenize_chat_request(req)),
                        TokenizeRequest,
                    ),
                ):
                    tokenizer.apply_chat_template.reset_mock()
                    prepare(request_type(**chat_fields))
                    self.assertEqual(
                        tokenizer.apply_chat_template.call_args.kwargs[
                            "reasoning_effort"
                        ],
                        "low",
                    )


class Qwen4ThinkingTestCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        tokenizer_manager = MockTokenizerManager()
        tokenizer_manager.server_args.reasoning_parser = "qwen4"
        template_manager = MockTemplateManager()
        template_manager.chat_template_name = None
        self.serving = OpenAIServingResponses(tokenizer_manager, template_manager)
        self.tokenizer = tokenizer_manager.tokenizer
        self.tokenizer.apply_chat_template.return_value = "rendered"

    def _request(self, effort=None, template=None):
        body = {"model": "x", "input": "hi", "store": False}
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        if template is not None:
            body["chat_template_kwargs"] = template
        return ResponsesRequest.model_validate(body)

    def test_resolves_request_effort_and_template_overrides(self):
        """Effort-derived toggles must not conflict with an explicit override."""
        # (reasoning.effort, request kwargs, server kwargs, result)
        cases = (
            (None, {}, {}, None),
            (None, {}, {"enable_thinking": False}, "off"),
            (None, {}, {"reasoning_effort": "low"}, "low"),
            ("none", {}, {"reasoning_effort": "high"}, "off"),
            ("high", {}, {"enable_thinking": False}, "high"),
            (
                "low",
                {"reasoning_effort": "off"},
                {"reasoning_effort": "high"},
                "off",
            ),
            (
                "none",
                {"reasoning_effort": "high"},
                {"enable_thinking": False},
                "high",
            ),
            ("none", {"enable_thinking": True}, {}, "high"),
            ("high", {"enable_thinking": False}, {}, "off"),
        )
        for effort, template, defaults, expected in cases:
            with self.subTest(effort=effort, template=template, defaults=defaults):
                self.serving.default_chat_template_kwargs = defaults
                request = self._request(effort, template)
                _, _, _, processed = asyncio.run(
                    self.serving._make_request(request, None, self.tokenizer)
                )

                rendered = self.tokenizer.apply_chat_template.call_args.kwargs
                for kwargs in (rendered, request.chat_template_kwargs):
                    self.assertEqual(kwargs.get("reasoning_effort"), expected)
                    self.assertIs(
                        kwargs.get("enable_thinking"),
                        None if expected is None else expected != "off",
                    )
                self.assertIs(processed.require_reasoning, expected != "off")

    def test_explicit_toggle_conflicts_with_template_effort(self):
        """Conflicts must survive translation to the temporary Chat request."""
        cases = (
            (None, {"enable_thinking": False, "reasoning_effort": "high"}),
            (None, {"enable_thinking": True, "reasoning_effort": "off"}),
            ("none", {"enable_thinking": False, "reasoning_effort": "high"}),
        )
        self.serving.default_chat_template_kwargs = {"reasoning_effort": "low"}
        for effort, template in cases:
            with self.subTest(effort=effort, template=template):
                request = self._request(effort, template)
                with self.assertRaisesRegex(
                    ValueError, "Conflicting thinking settings for Qwen4"
                ):
                    asyncio.run(
                        self.serving._make_request(request, None, self.tokenizer)
                    )

    def test_explicit_thinking_conflict_returns_bad_request(self):
        request = self._request(
            template={"enable_thinking": True, "reasoning_effort": "off"}
        )
        response = asyncio.run(self.serving.create_responses(request))
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Conflicting thinking settings for Qwen4", response.body)

    WEATHER_TOOLS = [
        {
            "type": "function",
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
    ]
    UNFINISHED_WEATHER_CALL = (
        "On it. <tool_call>\n<function=get_weather>\n<parameter=city>\nPar"
    )

    def _stream_store_request(self, *, request_id=None, with_tools=True):
        kwargs = {
            "model": "x",
            "input": "weather?",
            "store": True,
            "stream": True,
        }
        if with_tools:
            kwargs["tools"] = self.WEATHER_TOOLS
        if request_id is not None:
            kwargs["request_id"] = request_id
        return ResponsesRequest(**kwargs)

    async def _run_non_harmony_stream(self, request, gen):
        return [
            ev
            async for ev in self.serving._responses_stream_generator_non_harmony(
                request,
                {},
                gen,
                "x",
                self.tokenizer,
                RequestResponseMetadata(request_id=request.request_id),
                created_time=0,
                require_reasoning=False,
            )
        ]

    def test_reasoning_summary_only_effort_forwarding(self):
        """Qwen4 keeps server default effort when reasoning omits effort, while
        non-Qwen4 opt-in models retain Pydantic's default effort='medium'."""
        self.serving.default_chat_template_kwargs = {"reasoning_effort": "low"}
        for reasoning, expected in (
            ({"summary": "auto"}, "low"),
            ({"effort": "medium", "summary": "auto"}, "high"),
        ):
            with self.subTest(qwen4=True, reasoning=reasoning):
                req = ResponsesRequest.model_validate(
                    {
                        "model": "x",
                        "input": "hi",
                        "store": False,
                        "reasoning": reasoning,
                    }
                )
                asyncio.run(self.serving._make_request(req, None, self.tokenizer))
                self.assertEqual(
                    self.tokenizer.apply_chat_template.call_args.kwargs[
                        "reasoning_effort"
                    ],
                    expected,
                )

        tm = MockTokenizerManager()
        tm.server_args.reasoning_parser = None
        template_manager = MockTemplateManager()
        template_manager.chat_template_name = None
        non_qwen4 = OpenAIServingResponses(tm, template_manager)
        self.assertFalse(non_qwen4.uses_qwen4_thinking_kwargs)
        tm.tokenizer.apply_chat_template.return_value = "rendered"
        req = ResponsesRequest.model_validate(
            {
                "model": "x",
                "input": "hi",
                "store": False,
                "reasoning": {"summary": "auto"},
            }
        )
        asyncio.run(non_qwen4._make_request(req, None, tm.tokenizer))
        self.assertTrue(
            tm.tokenizer.apply_chat_template.call_args.kwargs.get("enable_thinking")
        )

    def test_streamed_tool_call_parse_error_persists_failed_response_in_store(self):
        """A streamed response.failed with store=True must be retrievable from response_store."""
        self.serving.enable_response_store = True
        self.serving.tool_call_parser = "qwen4"
        self.serving.reasoning_parser = None
        request = self._stream_store_request()

        async def result_gen():
            yield {
                "text": self.UNFINISHED_WEATHER_CALL,
                "meta_info": {
                    "id": request.request_id,
                    "prompt_tokens": 5,
                    "completion_tokens": 10,
                    "finish_reason": {"type": "stop", "matched": None},
                },
            }

        async def run():
            events = await self._run_non_harmony_stream(request, result_gen())
            return event_payloads(events), await self.serving.retrieve_responses(
                request.request_id
            )

        payloads, stored = asyncio.run(run())
        self.assertEqual(payloads[-1]["type"], "response.failed")
        self.assertEqual(
            payloads[-1]["response"]["error"]["code"], "incomplete_tool_call"
        )
        self.assertIsInstance(stored, ResponsesResponse)
        self.assertEqual(stored.status, "failed")
        self.assertEqual(stored.error["code"], "incomplete_tool_call")

    def test_duplicate_request_id_stream_failure_preserves_live_background_response(
        self,
    ):
        """A duplicate-ID streaming retry must not overwrite a live background response."""
        self.serving.enable_response_store = True
        self.serving.tool_call_parser = "qwen4"
        self.serving.reasoning_parser = None

        bg_request = ResponsesRequest(
            model="x", input="first", store=True, background=True
        )
        live_response = ResponsesResponse.from_request(
            bg_request,
            {},
            model_name="x",
            created_time=0,
            output=[],
            status="in_progress",
            usage=None,
        )
        self.serving.response_store[bg_request.request_id] = live_response
        retry_request = self._stream_store_request(
            request_id=bg_request.request_id, with_tools=False
        )

        async def duplicate_id_gen():
            raise ValueError(f"Duplicate request id {bg_request.request_id}")
            yield  # pragma: no cover

        async def run():
            events = await self._run_non_harmony_stream(
                retry_request, duplicate_id_gen()
            )
            return event_payloads(events), await self.serving.retrieve_responses(
                bg_request.request_id
            )

        payloads, stored = asyncio.run(run())
        self.assertEqual(payloads[-1]["type"], "response.failed")
        self.assertIs(stored, live_response)
        self.assertEqual(stored.status, "in_progress")
        self.assertIsNone(stored.error)

    def test_duplicate_request_id_retry_cannot_claim_live_foreground_stream_store_slot(
        self,
    ):
        """A duplicate-ID retry failing first must not claim an active foreground stream's slot."""
        self.serving.enable_response_store = True
        self.serving.tool_call_parser = "qwen4"
        self.serving.reasoning_parser = None

        orig_request = self._stream_store_request()
        retry_request = self._stream_store_request(
            request_id=orig_request.request_id, with_tools=False
        )

        async def run():
            started, release = asyncio.Event(), asyncio.Event()

            async def orig_gen():
                started.set()
                await release.wait()
                yield {
                    "text": self.UNFINISHED_WEATHER_CALL,
                    "meta_info": {
                        "id": orig_request.request_id,
                        "prompt_tokens": 5,
                        "completion_tokens": 10,
                        "finish_reason": {"type": "stop", "matched": None},
                    },
                }

            async def duplicate_id_gen():
                raise ValueError(f"Duplicate request id {orig_request.request_id}")
                yield  # pragma: no cover

            orig_task = asyncio.create_task(
                self._run_non_harmony_stream(orig_request, orig_gen())
            )
            await started.wait()

            retry_events = await self._run_non_harmony_stream(
                retry_request, duplicate_id_gen()
            )
            self.assertNotIn(orig_request.request_id, self.serving.response_store)

            release.set()
            orig_events = await orig_task
            stored = await self.serving.retrieve_responses(orig_request.request_id)
            return event_payloads(retry_events), event_payloads(orig_events), stored

        retry_payloads, orig_payloads, stored = asyncio.run(run())
        self.assertEqual(retry_payloads[-1]["type"], "response.failed")
        self.assertEqual(
            retry_payloads[-1]["response"]["error"]["code"], "server_error"
        )
        self.assertEqual(orig_payloads[-1]["type"], "response.failed")
        self.assertEqual(
            orig_payloads[-1]["response"]["error"]["code"], "incomplete_tool_call"
        )
        self.assertIsInstance(stored, ResponsesResponse)
        self.assertEqual(stored.status, "failed")
        self.assertEqual(stored.error["code"], "incomplete_tool_call")
        self.assertEqual(self.serving._active_stream_owners, {})

    def test_background_tool_call_parse_error_persists_typed_error(self):
        """Background failure must keep the typed error and never clobber cancelled state."""
        self.serving.enable_response_store = True
        for initial_status, expected_status, expected_code in (
            ("queued", "failed", "incomplete_tool_call"),
            ("cancelled", "cancelled", None),
        ):
            with self.subTest(initial_status=initial_status):
                request = ResponsesRequest(
                    model="x", input="weather?", store=True, background=True
                )
                stored = ResponsesResponse.from_request(
                    request,
                    {},
                    model_name="x",
                    created_time=0,
                    output=[],
                    status=initial_status,
                    usage=None,
                )
                self.serving.response_store[request.request_id] = stored

                async def fake_full(*_args, **_kwargs):
                    if initial_status == "cancelled":
                        self.serving.response_store[
                            request.request_id
                        ].status = "cancelled"
                    return self.serving.create_error_response(
                        "Incomplete Qwen4 tool call",
                        err_type="incomplete_tool_call",
                        status_code=500,
                    )

                with patch.object(
                    self.serving, "responses_full_generator", side_effect=fake_full
                ):
                    asyncio.run(
                        self.serving._run_background_request(
                            request,
                            {},
                            Mock(),
                            SimpleContext(),
                            "x",
                            self.tokenizer,
                            RequestResponseMetadata(request_id=request.request_id),
                            created_time=0,
                            require_reasoning=False,
                        )
                    )

                final = self.serving.response_store[request.request_id]
                self.assertEqual(final.status, expected_status)
                if expected_code is None:
                    self.assertIsNone(final.error)
                else:
                    self.assertEqual(final.error["code"], expected_code)
                    self.assertIn("Incomplete Qwen4 tool call", final.error["message"])


STORE_DISABLED_MESSAGE = (
    "Response store is disabled. Stateful Responses require "
    "--enable-response-store on a standalone server; response storage "
    "is unavailable in PD mode."
)
STORE_PD_MESSAGE = (
    "--enable-response-store is not supported with "
    "--disaggregation-mode=prefill or decode; response storage must "
    "remain disabled in PD mode."
)


@pytest.fixture(autouse=True)
def isolated_response_config():
    reset_context()
    yield
    reset_context()


@pytest.fixture
def response_serving():
    def build(enabled=False, mode="null", harmony=False):
        reset_context()
        publish(
            ServerArgs(
                model_path="dummy",
                enable_response_store=enabled,
                disaggregation_mode=mode,
            ),
            role="tokenizer",
        )
        serving = make_serving()
        serving.use_harmony = harmony
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        serving.template_manager.jinja_template_content_format = "string"
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        serving.tokenizer_manager.abort_request = Mock()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        async def generate(*args, **kwargs):
            chunk = engine_chunk("ok", finish=True)
            if harmony:
                chunk["output_ids"] = get_encoding().render_conversation(
                    Conversation.from_messages(
                        [
                            Message.from_role_and_content(
                                Role.ASSISTANT, "ok"
                            ).with_channel("final")
                        ]
                    )
                )
                chunk["meta_info"]["completion_tokens"] = len(chunk["output_ids"])
            yield chunk

        serving.tokenizer_manager.generate_request = Mock(side_effect=generate)
        return serving

    return build


async def create_response_result(serving, request):
    result = await serving.create_responses(request)
    if request.stream:
        payloads = event_payloads([event async for event in result])
        assert payloads[0]["type"] == "response.created"
        assert payloads[-1]["type"] == "response.completed"
        return ResponsesResponse.model_validate(payloads[-1]["response"])
    return result


def assert_response_error(response, param, message=STORE_DISABLED_MESSAGE, status=400):
    assert response.status_code == status
    assert orjson.loads(response.body) == {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": status,
        }
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_response_store_persistence_and_continuation(response_serving, stream, enabled):
    serving = response_serving(enabled=enabled, harmony=not stream)

    async def run():
        first = await create_response_result(
            serving, ResponsesRequest(model="x", input="first", stream=stream)
        )
        assert first.status == "completed"
        assert first.output[0].content[0].text == "ok"
        assert first.store is True
        assert not serving.background_tasks
        if not enabled:
            assert not serving.response_store and not serving.msg_store
            return
        assert serving.response_store[first.id].output == first.output
        history = list(serving.msg_store[first.id])
        assert len(history) == 2
        second = await create_response_result(
            serving,
            ResponsesRequest(
                model="x",
                input="next",
                previous_response_id=first.id,
                store=False,
                stream=stream,
            ),
        )
        if serving.use_harmony:
            generated_request = (
                serving.tokenizer_manager.generate_request.call_args.args[0]
            )
            prompt = get_encoding().decode(generated_request.input_ids)
        else:
            prompt = str(
                serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.args[
                    0
                ]
            )
        assert all(text in prompt for text in ("first", "ok", "next"))
        assert second.status == "completed"
        assert second.output[0].content[0].text == "ok"
        assert second.store is False
        assert set(serving.response_store) == {first.id}
        assert set(serving.msg_store) == {first.id}
        assert serving.msg_store[first.id] == history

    asyncio.run(run())


@pytest.mark.parametrize(
    "outcome", ["success", "failure", "cancel_queued", "cancel_running"]
)
def test_background_task_lifecycle(response_serving, outcome):
    serving = response_serving(enabled=True)
    original_generate = serving.tokenizer_manager.generate_request

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def generate(*args, **kwargs):
            entered.set()
            await release.wait()
            if outcome == "failure":
                raise ValueError("generation failed")
            async for chunk in original_generate(*args, **kwargs):
                yield chunk

        serving.tokenizer_manager.generate_request = generate
        request = ResponsesRequest(model="x", input="hi", background=True)
        queued = await serving.create_responses(request)
        assert queued.status == "queued"
        assert serving.response_store[queued.id] is queued
        assert request.request_id in serving.msg_store
        task = serving.background_tasks[queued.id]
        if outcome != "cancel_queued":
            await entered.wait()
            assert (await serving.retrieve_responses(queued.id)).status == "in_progress"
        if outcome.startswith("cancel"):
            cancelled = await serving.cancel_responses(queued.id)
            assert cancelled.status == "cancelled"
            serving.tokenizer_manager.abort_request.assert_called_once_with(
                rid=queued.id
            )
            assert task.done()
            if outcome == "cancel_queued":
                assert task.cancelled()
        else:
            release.set()
            await task
            assert serving.response_store[queued.id].status == (
                "failed" if outcome == "failure" else "completed"
            )
        assert not serving.background_tasks

    asyncio.run(run())


INLINE_SYSTEM_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}"
)


@pytest.mark.parametrize(
    "encoding_spec, chat_template_name, jinja_template, preserve",
    [
        ("kimi_k3", None, None, True),
        ("dsv32", None, INLINE_SYSTEM_TEMPLATE, False),
        (None, None, INLINE_SYSTEM_TEMPLATE, True),
        (None, "llama-3", INLINE_SYSTEM_TEMPLATE, False),
        (None, None, "{{ messages[0]['content'] }}", False),
    ],
)
def test_inline_instruction_keeps_history_prefix(
    encoding_spec, chat_template_name, jinja_template, preserve
):
    """An appended developer instruction stays in place when the renderer supports
    inline system; hoisting it rewrites the prompt prefix and defeats KV reuse."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = jinja_template
    template_manager = MockTemplateManager()
    template_manager.chat_template_name = chat_template_name
    with patch.object(
        OpenAIServingResponses,
        "_resolve_chat_encoding_spec",
        return_value=encoding_spec,
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)
    history = [
        {"role": "user", "content": "Existing conversation"},
        {"role": "assistant", "content": "Previous answer"},
    ]
    appended = [
        {"role": "developer", "content": "New instruction"},
        {"role": "user", "content": "Next turn"},
    ]
    before = serving._construct_input_messages(
        ResponsesRequest(model="x", instructions="Stable instructions", input=history)
    )
    after = serving._construct_input_messages(
        ResponsesRequest(
            model="x", instructions="Stable instructions", input=history + appended
        )
    )
    if preserve:
        assert after[: len(before)] == before
        assert after[len(before)]["role"] == "system"
        assert "New instruction" in after[len(before)]["content"]
    else:
        assert [m["role"] for m in after].count("system") == 1
        assert "New instruction" in after[0]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_completion_preserves_cancelled_response(response_serving, stream):
    serving = response_serving(enabled=True, harmony=not stream)
    request = ResponsesRequest(model="x", input="hi", stream=stream)
    cancelled = ResponsesResponse.from_request(
        request,
        {},
        model_name="x",
        created_time=0,
        output=[],
        status="cancelled",
        usage=None,
    )
    serving.response_store[request.request_id] = cancelled
    serving.msg_store[request.request_id] = ["original"]
    if stream:
        StreamFixture(serving, request).run([engine_chunk("ok", finish=True)])
    else:
        messages = serving._construct_input_messages_with_harmony(request, None)
        context = HarmonyContext(messages, {})

        async def generate():
            async for chunk in serving.tokenizer_manager.generate_request():
                context.append_output(chunk)
                yield context

        response = asyncio.run(
            serving.responses_full_generator(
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
        assert response.status == "completed"
    assert serving.response_store[request.request_id] is cancelled
    assert serving.msg_store[request.request_id] == ["original"]


def _harmony_turn_ids(message):
    # The parser starts inside the prompt's open assistant header.
    return get_encoding().render_conversation(Conversation.from_messages([message]))[2:]


def _harmony_turn_chunks(output_ids, *, stream, prompt_tokens=5, cached_tokens=0):
    # A stream delivers cumulative output_ids; a full response delivers one chunk.
    sizes = range(1, len(output_ids) + 1) if stream else [len(output_ids)]
    for size in sizes:
        chunk = engine_chunk(None, size, finish=size == len(output_ids))
        chunk["output_ids"] = output_ids[:size]
        chunk["meta_info"].update(
            prompt_tokens=prompt_tokens, cached_tokens=cached_tokens
        )
        yield chunk


def test_streaming_harmony_context_continues_after_tool_output():
    """A streamed turn that follows a builtin tool result is parsed from its
    first token, and usage sums the output tokens of both turns."""
    call_ids = _harmony_turn_ids(
        Message.from_role_and_content(Role.ASSISTANT, "print(1)")
        .with_channel("commentary")
        .with_recipient("python")
    )
    final_ids = _harmony_turn_ids(
        Message.from_role_and_content(Role.ASSISTANT, "ok").with_channel("final")
    )
    tool_output = Message.from_author_and_content(
        Author.new(Role.TOOL, "python"), "1"
    ).with_recipient("assistant")

    context = StreamingHarmonyContext([], {})
    for chunk in _harmony_turn_chunks(call_ids, stream=True):
        context.append_output(chunk)
    context.append_output([tool_output])
    context.render_for_completion()
    for chunk in _harmony_turn_chunks(final_ids, stream=True):
        context.append_output(chunk)

    final = context.messages[-1]
    assert final.channel == "final"
    assert final.content[0].text == "ok"
    assert context.num_output_tokens == len(call_ids) + len(final_ids)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
