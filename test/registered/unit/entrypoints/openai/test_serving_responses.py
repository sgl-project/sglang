import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import meteorjson
import pytest
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai_harmony import Author, Conversation, Message, Role, ToolNamespaceConfig
from pydantic import ValidationError
from transformers.utils.chat_template_utils import _compile_jinja_template
from utils import (
    MockTemplateManager,
    MockTokenizerManager,
    StreamFixture,
    collect_stream_events,
    engine_chunk,
    event_payloads,
    event_types,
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
from sglang.srt.entrypoints.tool import Tool
from sglang.srt.parser.conversation import generate_chat_conv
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
from sglang.srt.utils.json_response import ORJSONResponse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_override

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class RequestChatTemplateTrustTestCase(CustomTestCase):
    def test_request_chat_template_needs_trust(self):
        reset_context()
        self.addCleanup(reset_context)
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            chat_template_kwargs={"chat_template": "{{ messages }}"},
        )
        response = asyncio.run(make_serving().create_responses(request))
        self.assertEqual(response.status_code, 400)
        error = meteorjson.loads(response.body)["error"]
        self.assertIn("--trust-request-chat-template", error["message"])
        self.assertEqual(error["param"], "chat_template_kwargs")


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
                    error = meteorjson.loads(response.body)["error"]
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
                    unexecuted_tool_calls=set(),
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
                self.assertEqual(meteorjson.loads(call["arguments"]), {"city": "Paris"})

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
        payload = meteorjson.dumps({"note": markup}).decode()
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

    def test_qwen4_thinking_and_error_store(self):
        srv, act = self.serving, Mock(return_value="p")
        srv.uses_qwen4_thinking_kwargs = srv.enable_response_store = True
        srv.tool_call_parser, srv.template_manager.chat_template_name = "qwen4", None
        srv.default_chat_template_kwargs = {"reasoning_effort": "low"}
        tok = Mock(chat_template="t", apply_chat_template=act)
        tok.encode, srv.tokenizer_manager.tokenizer = (lambda *_, **__: [1]), tok
        r = ResponsesRequest(model="m", input="hi", reasoning={"summary": "auto"})
        asyncio.run(srv._make_request(r, None, tok))
        eff = act.call_args.kwargs["reasoning_effort"]
        srv.uses_qwen4_thinking_kwargs, srv.default_chat_template_kwargs = False, {}
        asyncio.run(srv._make_request(r, None, tok))
        req, ls = self._function_tool_request(), srv.response_store
        req.stream, req.store, rid = True, True, req.request_id
        c = engine_chunk("<tool_call>\n<function=get_weather>\n<parameter=c>", finish=1)
        evs = event_payloads(StreamFixture(srv, req).run([c]))
        err = (evs[-1]["response"]["error"]["code"], ls[rid].status)
        lv = ResponsesResponse.from_request(req, {}, "m", 1, [], "in_progress", None)
        ls[rid] = lv
        StreamFixture(srv, req).run([c])
        for inp, out in (("first", "A"), ("second", "B")):
            rr = ResponsesRequest(request_id="rep", model="m", input=inp, stream=True)
            srv._store_history(rr, [])
            StreamFixture(srv, rr).run([engine_chunk(out, finish=True)])
        fup = ResponsesRequest(model="m", previous_response_id="rep", input="next")
        h = [m["content"] for m in srv._construct_input_messages(fup)]
        q = "<tool_call>\n<function=get_weather>\n<parameter=c>P</parameter></think>OK"
        req._inline_reasoning_open = True
        ns = srv._make_response_output_items(req, q, tok, require_reasoning=False)[0]
        ch = [engine_chunk(q[:-6]), engine_chunk(q, finish=True)]
        st = event_payloads(StreamFixture(srv, req).run(ch))[-1]["response"]
        t1, t2 = ns.content[0].text, st["output"][0]["content"][0]["text"]
        got = (eff, act.call_args.kwargs["enable_thinking"], *err, ls[rid], t1, t2)
        self.assertEqual(got, ("low", True, "incomplete_tool_call", "failed", lv, q, q))
        self.assertEqual(h, ["second", [{"type": "text", "text": "B"}], "next"])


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
    assert meteorjson.loads(response.body) == {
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
    """An appended developer instruction stays in place: as a system message when the
    renderer supports inline system, else as a labelled user turn. Hoisting it into
    the leading system message rewrites the prompt prefix and defeats KV reuse."""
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
    assert after[: len(before)] == before
    assert after[len(before)]["role"] == ("system" if preserve else "user")
    if preserve:
        assert (
            after[len(before)]["content"] == "Developer instructions:\nNew instruction"
        )
        assert after[len(before) + 1]["content"] == "Next turn"
    else:
        assert [m["role"] for m in after] == ["system", "user", "assistant", "user"]
        assert (
            after[len(before)]["content"]
            == "Developer instructions:\nNew instruction\n\nUser message:\nNext turn"
        )


def test_late_system_and_tool_interleaved_instruction_on_non_inline():
    """On non-inline templates, a late explicit system update keeps a System
    instructions label, and a developer update between a function call and its
    output stays after the tool output so call/result remain contiguous."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = "{{ messages[0]['content'] }}"
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    late_sys = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable",
            input=[
                {"role": "user", "content": "Existing"},
                {"role": "assistant", "content": "Answer"},
                {"role": "system", "content": "System update"},
                {"role": "user", "content": "Next"},
            ],
        )
    )
    assert [m["role"] for m in late_sys] == ["system", "user", "assistant", "user"]
    assert (
        late_sys[-1]["content"]
        == "System instructions:\nSystem update\n\nUser message:\nNext"
    )

    tool_interleaved = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable",
            input=[
                {"role": "user", "content": "Run"},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "ls",
                    "arguments": "{}",
                },
                {"role": "developer", "content": "Keep brief"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                {"role": "user", "content": "Done"},
            ],
        )
    )
    assert [m["role"] for m in tool_interleaved] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert (
        tool_interleaved[-1]["content"]
        == "Developer instructions:\nKeep brief\n\nUser message:\nDone"
    )


def test_late_instruction_and_user_message_keep_their_boundary():
    """A folded turn marks where the user's own words start, in string and multipart
    content alike, so the instruction is not read as part of the user's request.
    Multipart keeps one text part: a template renders adjacent parts with nothing
    between them, so a separate label part would glue the two texts together."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = INLINE_SYSTEM_TEMPLATE
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    merged = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {"role": "user", "content": "Existing"},
                {"role": "assistant", "content": "Answer"},
                {"role": "developer", "content": "Prefer short answers"},
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What changed?"}],
                },
            ],
        )
    )
    assert merged[-1]["content"] == [
        {
            "type": "text",
            "text": "Developer instructions:\nPrefer short answers"
            "\n\nUser message:\nWhat changed?",
        }
    ]

    # An image first in the user's content stays under its label, not the instruction.
    leading_image = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {"role": "user", "content": "Existing"},
                {"role": "assistant", "content": "Answer"},
                {"role": "developer", "content": "Prefer short answers"},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": "http://x/y.png"},
                        {"type": "input_text", "text": "What is this?"},
                    ],
                },
            ],
        )
    )
    assert leading_image[-1]["content"] == [
        {
            "type": "text",
            "text": "Developer instructions:\nPrefer short answers\n\nUser message:",
        },
        {
            "type": "image_url",
            "image_url": {"url": "http://x/y.png", "detail": "auto"},
        },
        {"type": "text", "text": "What is this?"},
    ]


def test_late_instruction_between_user_messages_keeps_one_user_turn():
    """A developer update that lands between two user messages folds into one user
    turn: templates that alternate user/assistant reject two user turns in a row."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = INLINE_SYSTEM_TEMPLATE
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    merged = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {"role": "user", "content": "Environment context"},
                {"role": "developer", "content": "New instruction"},
                {"role": "user", "content": "Question"},
            ],
        )
    )
    assert [m["role"] for m in merged] == ["system", "user"]
    assert merged[-1]["content"] == (
        "Environment context\n\nDeveloper instructions:\nNew instruction"
        "\n\nUser message:\nQuestion"
    )


def test_late_system_image_keeps_chat_content_parts():
    """A late system update carrying only an image is labelled with a chat ``text``
    part: a Responses ``input_text`` part makes the rendered request invalid."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager(is_multimodal=True)
    tokenizer_manager.tokenizer.chat_template = INLINE_SYSTEM_TEMPLATE
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    merged = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {"role": "user", "content": "Existing"},
                {"role": "assistant", "content": "Answer"},
                {
                    "role": "system",
                    "content": [{"type": "input_image", "image_url": "http://x/y.png"}],
                },
                {"role": "user", "content": "Look"},
            ],
        )
    )
    assert merged[-1]["content"] == [
        {"type": "text", "text": "System instructions:"},
        {
            "type": "image_url",
            "image_url": {"url": "http://x/y.png", "detail": "auto"},
        },
        {"type": "text", "text": "User message:\nLook"},
    ]
    # The rendered request is what /v1/responses validates: an ``input_text`` part
    # here would fail it, and the turn would come back as a 400.
    ChatCompletionRequest(model="x", messages=merged)


def test_late_instruction_keeps_each_turn_media_in_place():
    """A user turn with media of its own is not folded into the user turn before it:
    a model that places media at placeholders written in the text counts them per
    turn, so folding would drop the later image into the earlier turn's placeholder.
    Text-only turns still fold, which is what alternation-strict templates need."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager(is_multimodal=True)
    tokenizer_manager.tokenizer.chat_template = INLINE_SYSTEM_TEMPLATE
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    def image_urls(message):
        content = message.get("content")
        if not isinstance(content, list):
            return []
        return [
            part["image_url"]["url"]
            for part in content
            if part.get("type") == "image_url"
        ]

    merged = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Look <image>"},
                        {"type": "input_image", "image_url": "http://x/a.png"},
                    ],
                },
                {"role": "developer", "content": "Prefer short answers"},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": "http://x/b.png"},
                        {"type": "input_text", "text": "What is this?"},
                    ],
                },
            ],
        )
    )
    users = [m for m in merged if m["role"] == "user"]
    assert len(users) == 2
    assert image_urls(users[0]) == ["http://x/a.png"]
    assert image_urls(users[1]) == ["http://x/b.png"]

    text_only = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            instructions="Stable instructions",
            input=[
                {"role": "user", "content": "Environment context"},
                {"role": "developer", "content": "Prefer short answers"},
                {"role": "user", "content": "Question"},
            ],
        )
    )
    assert [m["role"] for m in text_only] == ["system", "user"]


def test_late_instruction_before_a_media_turn_keeps_the_image_in_its_own_turn():
    """The reverse direction: a text-only user turn, an instruction, then a user turn
    that carries an image. What decides the fold is the content being placed, and that
    content has media, so the turns stay separate and the image keeps a placeholder of
    its own after the earlier turn's text, rather than landing on one that turn already
    had or in front of it. Folding here would move the image either way."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager(is_multimodal=True)
    tokenizer_manager.tokenizer.chat_template = INLINE_SYSTEM_TEMPLATE
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    def image_urls(message):
        content = message.get("content")
        if not isinstance(content, list):
            return []
        return [
            part["image_url"]["url"]
            for part in content
            if part.get("type") == "image_url"
        ]

    def with_first_turn(first_text):
        return serving._construct_input_messages(
            ResponsesRequest(
                model="x",
                instructions="Stable instructions",
                input=[
                    {"role": "user", "content": first_text},
                    {"role": "developer", "content": "Prefer short answers"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": "http://x/b.png"},
                            {"type": "input_text", "text": "What is this?"},
                        ],
                    },
                ],
            )
        )

    # A plain first turn, and one whose text already carries a placeholder of its own.
    for first_text in ("Environment context", "Look <image>"):
        merged = with_first_turn(first_text)
        assert [m["role"] for m in merged] == ["system", "user", "user"]
        assert merged[1]["content"] == first_text
        assert image_urls(merged[1]) == []
        assert image_urls(merged[2]) == ["http://x/b.png"]

        # DeepSeek-VL2 places media at placeholders written in the text, so the
        # rendered turns show where the image actually sits.
        conv = generate_chat_conv(
            ChatCompletionRequest(model="x", messages=merged), "deepseek-vl2"
        )
        assert [image.url for image in conv.image_data] == ["http://x/b.png"]
        user_turns = [
            content for role, content in conv.messages if role == conv.roles[0]
        ]
        assert len(user_turns) == 2
        assert user_turns[0] == first_text
        assert user_turns[1].count("<image>") == 1
        assert user_turns[1].index("<image>") < user_turns[1].index("What is this?")


def test_late_instruction_folds_into_a_user_turn_that_has_media():
    """An instruction carries no media of its own, so it folds into the user turn
    before it even when that turn has an image: the fold cannot move that image out of
    the placeholder that came with it, and templates that alternate roles reject two
    user turns in a row. Skipping the fold left exactly that when the instruction was
    the last item, or when an assistant turn came next."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager(is_multimodal=True)
    tokenizer_manager.tokenizer.chat_template = "{{ messages[0]['content'] }}"
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value=None
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    def with_input(*items):
        return serving._construct_input_messages(
            ResponsesRequest(
                model="x",
                store=False,
                instructions="Stable instructions",
                input=list(items),
            )
        )

    image_turn = {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Look <image>"},
            {"type": "input_image", "image_url": "http://x/a.png"},
        ],
    }
    instruction = {"role": "developer", "content": "Prefer short answers"}

    last = with_input(image_turn, instruction)
    assert [m["role"] for m in last] == ["system", "user"]
    assert last[-1]["content"] == [
        {"type": "text", "text": "Look <image>"},
        {
            "type": "image_url",
            "image_url": {"url": "http://x/a.png", "detail": "auto"},
        },
        {"type": "text", "text": "Developer instructions:\nPrefer short answers"},
    ]

    before_an_answer = with_input(
        image_turn, instruction, {"role": "assistant", "content": "Seen"}
    )
    assert [m["role"] for m in before_an_answer] == ["system", "user", "assistant"]

    # A model that places media at placeholders written in the text counts them per
    # turn, so the folded turn must still hold one placeholder for the one image it
    # carried, and the instruction must read as the block that follows it.
    conv = generate_chat_conv(
        ChatCompletionRequest(model="x", messages=last), "deepseek-vl2"
    )
    assert [image.url for image in conv.image_data] == ["http://x/a.png"]
    user_turn = next(
        content for role, content in conv.messages if role == conv.roles[0]
    )
    assert user_turn.count("<image>") == 1
    assert user_turn.index("<image>") < user_turn.index("Prefer short answers")


def test_late_instruction_after_tool_result_keeps_the_dsv32_prefix():
    """dsv32 renders an assistant thinking block only after the last user message, so
    an instruction that arrives after a tool result goes in as a system message: a
    user turn would move that boundary, rewrite the earlier assistant block and force
    the tool result to be re-prefilled while a background command runs."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = "{{ messages[0]['content'] }}"
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    history = [
        {"role": "user", "content": "Run"},
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "thinking about results"}],
        },
        {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok " * 2000},
    ]
    update = [{"role": "developer", "content": "Prefer short answers"}]

    def messages_with(extra):
        return serving._construct_input_messages(
            ResponsesRequest(
                model="x",
                store=False,
                instructions="Stable instructions",
                input=history + extra,
            )
        )

    before, after = messages_with([]), messages_with(update)
    assert [m["role"] for m in after] == [
        "system",
        "user",
        "assistant",
        "tool",
        "system",
    ]

    def render(messages, thinking_mode="thinking"):
        return encoding_dsv32.encode_messages(
            messages, thinking_mode=thinking_mode, drop_thinking=False
        )

    for mode, marker in (
        ("thinking", encoding_dsv32.thinking_start_token),
        ("chat", encoding_dsv32.thinking_end_token),
    ):
        prefix, prompt = render(before, mode), render(after, mode)
        expected_prefix = prefix.removesuffix(f"\n\n{marker}")
        assert prompt.startswith(expected_prefix)
        assert prompt.endswith(
            f"</function_results>\n\nDeveloper instructions:\nPrefer short answers\n\n{marker}"
        )
    assert "thinking about results" in render(after, "thinking")

    # Replaying the next tool turn must keep that earlier developer update as a
    # system message so the first call's reasoning and prefix stay intact.
    next_turn = update + [
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "thinking about next step"}],
        },
        {"type": "function_call", "call_id": "c2", "name": "pwd", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "/tmp"},
    ]
    replayed = messages_with(next_turn)
    assert [m["role"] for m in replayed] == [
        "system",
        "user",
        "assistant",
        "tool",
        "system",
        "assistant",
        "tool",
    ]
    for mode, marker in (
        ("thinking", encoding_dsv32.thinking_start_token),
        ("chat", encoding_dsv32.thinking_end_token),
    ):
        turn1, turn2 = render(after, mode), render(replayed, mode)
        assert turn2.startswith(turn1)
        assert turn2.endswith(f"</function_results>\n\n{marker}")
    replayed_thinking = render(replayed, "thinking")
    assert "thinking about results" in replayed_thinking
    assert "thinking about next step" in replayed_thinking


def test_late_instruction_after_a_plain_reply_keeps_the_generation_marker():
    """A plain assistant reply is invalid past the dsv32 thinking boundary: the encoder
    rejects an assistant turn after the last user one that carries neither reasoning nor
    a call. So an instruction that follows such a reply stays a user turn, which also
    keeps it inside the user message instead of in front of the next answer. Where the
    earlier assistant turn does render a thinking block, the instruction still goes in
    as a system message, so the reasoning and the reusable prefix survive."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = "{{ messages[0]['content'] }}"
    template_manager = MockTemplateManager()
    with patch.object(
        OpenAIServingResponses, "_resolve_chat_encoding_spec", return_value="dsv32"
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)

    update = {"role": "developer", "content": "Prefer short answers"}
    plain_history = [
        {"role": "user", "content": "Run"},
        {"role": "assistant", "content": "Done"},
    ]
    reasoned_history = [
        {"role": "user", "content": "Run"},
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "thinking it over"}],
        },
        {"role": "assistant", "content": "Done"},
    ]

    def messages_with(history, *, with_update=True):
        return serving._construct_input_messages(
            ResponsesRequest(
                model="x",
                store=False,
                instructions="Stable instructions",
                input=history + ([update] if with_update else []),
            )
        )

    def render(messages, thinking_mode="thinking"):
        return encoding_dsv32.encode_messages(
            messages, thinking_mode=thinking_mode, drop_thinking=False
        )

    plain = messages_with(plain_history)
    assert [m["role"] for m in plain] == ["system", "user", "assistant", "user"]
    assert plain[-1]["content"] == "Developer instructions:\nPrefer short answers"
    # The instruction sits inside the user turn, ahead of the marker the encoder writes
    # for the answer that follows it. As a system message it would have trailed that
    # marker, and the encoder rejects the plain reply outright in thinking mode.
    assert render(plain).endswith(encoding_dsv32.thinking_start_token)
    assert render(plain, "chat").endswith(encoding_dsv32.thinking_end_token)

    reasoned = messages_with(reasoned_history)
    assert [m["role"] for m in reasoned] == ["system", "user", "assistant", "system"]
    without = messages_with(reasoned_history, with_update=False)
    prompt = render(reasoned)
    assert prompt.startswith(render(without))
    assert "thinking it over" in prompt

    # On replay after a reasoned text reply, dsv32 only re-opens <think> after a
    # completed tool result, so the developer update becomes a user turn to keep
    # the assistant boundary intact (never gluing "Prefer short answersplan</think>").
    replayed_reasoned = serving._construct_input_messages(
        ResponsesRequest(
            model="x",
            store=False,
            instructions="Stable instructions",
            input=reasoned_history
            + [
                update,
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "plan"}],
                },
                {"role": "assistant", "content": "Next"},
            ],
        )
    )
    assert [m["role"] for m in replayed_reasoned] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    replayed_prompt = render(replayed_reasoned)
    assert "Prefer short answersplan</think>" not in replayed_prompt
    assert (
        "<｜User｜>Developer instructions:\nPrefer short answers<｜Assistant｜><think>plan</think>Next"
        in replayed_prompt
    )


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


class _FakeBrowserTool(Tool):
    """Records the browser calls a response actually dispatched."""

    def __init__(self):
        self.calls = []

    async def get_result(self, context):
        recipient = context.messages[-1].recipient
        self.calls.append(recipient)
        return [
            Message.from_author_and_content(
                Author.new(Role.TOOL, recipient), "search results"
            ).with_recipient("assistant")
        ]


class _FakeToolServer:
    def __init__(self, browser):
        self.browser = browser

    def has_tool(self, tool_name):
        return tool_name == "browser"

    def get_tool_description(self, tool_name):
        return ToolNamespaceConfig.browser()

    @asynccontextmanager
    async def get_tool_session(self, tool_name):
        yield self.browser


def _browsing_serving(browser, *turns, stream=False):
    """A gpt-oss stack that renders one Harmony turn per generation request."""
    serving = make_serving(model_type="gpt_oss")
    serving.use_harmony = True
    serving.supports_browsing = True
    serving.tool_server = _FakeToolServer(browser)
    remaining = list(turns)

    async def generate_request(adapted_request, raw_request=None):
        for chunk in _harmony_turn_chunks(remaining.pop(0), stream=stream):
            yield chunk

    serving.tokenizer_manager.generate_request = generate_request
    return serving


def _browser_call_ids(recipient, arguments):
    return _harmony_turn_ids(
        Message.from_role_and_content(
            Role.ASSISTANT, meteorjson.dumps(arguments).decode()
        )
        .with_channel("analysis")
        .with_recipient(recipient)
    )


def _browse_request(**fields):
    fields.setdefault("tools", [{"type": "web_search"}])
    return ResponsesRequest(model="x", input="what is sglang?", store=False, **fields)


def test_a_tool_call_replayed_from_history_is_not_dispatched():
    """A follow-up replays a previous response that can itself end in a refused
    browser.search; only a call this request generated may be dispatched, and a
    replayed one is not charged to this request's max_tool_calls either."""
    history = [
        Message.from_role_and_content(Role.USER, "what is sglang?"),
        Message.from_role_and_content(Role.ASSISTANT, '{"query": "sglang"}')
        .with_channel("analysis")
        .with_recipient("browser.search"),
    ]
    context = HarmonyContext(history, {"browser": Mock()}, max_tool_calls=0)
    assert not context.need_builtin_tool_call()

    # A turn that hits its token cap before completing a message changes nothing.
    context.append_output(
        {"output_ids": [], "meta_info": {"finish_reason": {"type": "length"}}}
    )
    assert not context.need_builtin_tool_call()
    assert context.unexecuted_tool_calls == set()
    assert not context.ends_with_unexecuted_tool_call()


def test_harmony_browser_result_continues_a_non_streaming_response():
    """The parser cannot resume past the <|call|> that ended a tool-call turn,
    so the turn after a tool result has to start on a fresh one."""
    browser = _FakeBrowserTool()
    serving = _browsing_serving(
        browser,
        _browser_call_ids("browser.search", {"query": "sglang"}),
        _harmony_turn_ids(
            Message.from_role_and_content(
                Role.ASSISTANT, "Here is the answer."
            ).with_channel("final")
        ),
    )

    response = asyncio.run(serving.create_responses(_browse_request()))

    assert not isinstance(response, ORJSONResponse)
    assert response.status == "completed"
    assert [(item.type, item.status) for item in response.output] == [
        ("web_search_call", "completed"),
        ("message", "completed"),
    ]
    assert browser.calls == ["browser.search"]


def test_an_undispatched_tool_call_is_not_reported_as_completed():
    """A call the server refuses - the request never declared the tool, or it
    spent its max_tool_calls budget - must not come back as a completed call
    with no answer behind it."""
    for fields in ({"tools": []}, {"max_tool_calls": 0}):
        browser = _FakeBrowserTool()
        serving = _browsing_serving(
            browser, _browser_call_ids("browser.search", {"query": "sglang"})
        )

        response = asyncio.run(serving.create_responses(_browse_request(**fields)))

        assert not isinstance(response, ORJSONResponse), fields
        assert response.status == "incomplete", fields
        # Nothing was truncated, so there is no output-cap reason to report.
        assert response.incomplete_details is None, fields
        assert [(item.type, item.status) for item in response.output] == [
            ("web_search_call", "failed")
        ], fields
        assert browser.calls == [], fields


def test_streaming_stops_at_max_tool_calls_without_claiming_completion():
    """max_tool_calls=1 against a model that searches and then opens a page:
    the second call never runs, so the stream must not report it completed."""
    browser = _FakeBrowserTool()
    serving = _browsing_serving(
        browser,
        _browser_call_ids("browser.search", {"query": "sglang"}),
        _browser_call_ids("browser.open", {"cursor": 1}),
        stream=True,
    )
    request = _browse_request(stream=True, max_tool_calls=1)

    async def collect():
        return await collect_stream_events(await serving.create_responses(request))

    events = asyncio.run(collect())
    types = event_types(events)
    final_response = event_payloads(events)[-1]["response"]

    assert types.count("response.web_search_call.completed") == 1
    assert types[-1] == "response.incomplete"
    assert final_response["status"] == "incomplete"
    assert final_response["incomplete_details"] is None
    assert [(item["type"], item["status"]) for item in final_response["output"]] == [
        ("web_search_call", "completed"),
        ("web_search_call", "failed"),
    ]
    assert browser.calls == ["browser.search"]


def test_web_search_filters_are_rejected_instead_of_dropped():
    """The built-in browser cannot honor filters.allowed_domains, so a request
    carrying one must fail instead of searching the whole web."""
    serving = _browsing_serving(_FakeBrowserTool())
    request = _browse_request(
        tools=[{"type": "web_search", "filters": {"allowed_domains": ["sglang.io"]}}]
    )

    response = asyncio.run(serving.create_responses(request))

    assert isinstance(response, ORJSONResponse)
    assert response.status_code == 400
    error = meteorjson.loads(response.body)["error"]
    assert error["param"] == "tools"
    assert "filters" in error["message"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
