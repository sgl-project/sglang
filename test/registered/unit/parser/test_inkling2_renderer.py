"""Chat rendering and response parsing across token boundaries."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.parser.inkling_output import (
    InklingOutputDelta,
    InklingOutputParser,
    native_byte_ids,
)
from sglang.srt.parser.inkling_renderer import (
    load_tml_renderers,
    render_inkling_messages,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=14, suite="base-a-test-cpu")


def _ids(*parts, spec="inkling2"):
    """Spellings are specials, bytes are raw byte tokens."""
    native = load_tml_renderers(spec).tokenizer
    ids = []
    for part in parts:
        if isinstance(part, list):
            ids.extend(part)
        elif isinstance(part, bytes):
            ids.extend(native_byte_ids(spec)[byte] for byte in part)
        elif part.startswith("<|") and part.endswith("|>"):
            ids.append(native.encode_special(part[2:-2]))
        else:
            ids.extend(native.encode_ordinary(part))
    return ids


def _parse(output_ids, *, spec="inkling2", per_token=False):
    parser = InklingOutputParser(
        separate_reasoning=True, parse_tool_calls=True, spec=spec
    )
    chunks = [[token_id] for token_id in output_ids] if per_token else [output_ids]
    delta = InklingOutputDelta()
    for chunk in chunks:
        delta = delta.merge(parser.feed(chunk))
    return delta.merge(parser.finish())


def _served_tokenizer(*, ordinary=None, shift=None):
    """The checkpoint tokenizer as the adapter sees it: only encode(), as on the
    tiktoken tokenizer wrapper."""
    native = load_tml_renderers("inkling2").tokenizer

    def encode(text, add_special_tokens):
        if text.startswith("<|") and text.endswith("|>"):
            return [native.encode_special(text[2:-2]) + (text == shift)]
        return list((ordinary or native.encode_ordinary)(text))

    return SimpleNamespace(encode=encode)


@pytest.fixture(scope="module")
def served():
    return _served_tokenizer()


@pytest.fixture
def serving_context():
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    yield
    reset_context()


def _inkling2_serving(tokenizer):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

    serving = object.__new__(OpenAIServingChat)
    serving.chat_encoding_spec = "inkling2"
    serving.reasoning_parser = "inkling"
    serving.tool_call_parser = "inkling2"
    serving.supports_inline_system = False
    serving.tokenizer_manager = Mock(tokenizer=tokenizer)
    serving._encoding_adapter = serving._build_chat_encoding_adapter()
    return serving


def _stream_chat(adapter, request, chunks, *, incremental):
    """Streams each chunk of output ids as one Chat step, the last stopping on its
    final token; returns each step's SSE deltas."""
    from sglang.srt.runtime_context import get_context

    output_ids = [token_id for chunk in chunks for token_id in chunk]
    finish = {"type": "stop", "matched": output_ids[-1]}
    parser_dict, steps = {}, []
    with get_context().override_server_args(incremental_streaming_output=incremental):
        for index, chunk in enumerate(chunks):
            sent = sum(len(previous) for previous in chunks[: index + 1])
            finish_reason = finish if index == len(chunks) - 1 else None
            lines = adapter.stream_chat_chunks(
                content={
                    "output_ids": chunk if incremental else output_ids[:sent],
                    "meta_info": {
                        "id": "chatcmpl-1",
                        "completion_tokens": sent,
                        "finish_reason": finish_reason,
                    },
                },
                index=0,
                request=request,
                created=0,
                parser_dict=parser_dict,
                has_tool_calls={},
                choice_logprobs=None,
                finish_reason_type=finish_reason and finish_reason["type"],
                usage=None,
            )
            steps.append(
                [
                    json.loads(line[len("data: ") :])["choices"][0]["delta"]
                    for line in lines
                ]
            )
    return steps


_THINKING_CALL_OUTPUT = (
    "<|message_model|>",
    "<|content_thinking|>",
    "plan",
    "<|end_message|>",
    "<|message_model|>",
    "weather",
    "<|content_invoke_tool_json|>",
    '{"name":"weather","args":{"city":"SF"}}',
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)
_WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "weather", "parameters": {"type": "object"}},
}


def _message(kind, body, *, name=None, closed=True):
    return (
        "<|message_model|>",
        *([name] if name else []),
        f"<|content_{kind}|>",
        body,
        *(["<|end_message|>"] if closed else []),
    )


def _call(body, *, closed=True):
    return _message("invoke_tool_json", body, name="lookup", closed=closed)


_END_SAMPLING = ("<|content_model_end_sampling|>",)
_LITERAL = '<|end_message|><|content_invoke_tool_json|> 中文 "quote" \\ tail'
_NESTED_ARGS = {"q": '} " {[\\', "list": [1, {"a": "]"}], "empty": {}}
_MALFORMED_CALLS = [
    '{"name":"lookup","args":{"key":"<|end_message|>"}',
    '{"name":"lookup","args":[]}',
    '{"name":7,"args":{}}',
    '"<|content_invoke_tool_json|>"',
    '{"name":"other","args":{"id":0}}',
    '{"name":"look\\up","args":{}}',
]


def _client_calls(parser, tool_calls):
    """Rejoins call pieces by index as a client does: the names, and the arguments
    of the calls the parser accepted. A rejected call's arguments never parse."""
    from sglang.srt.entrypoints.openai.serving_chat import (
        _incomplete_tool_call_indices,
    )

    calls = {}
    for piece in tool_calls:
        if piece.name is None:
            calls[piece.index][1] += piece.arguments
        else:
            calls[piece.index] = [piece.name, piece.arguments]
    assert sorted(calls) == list(range(len(calls)))
    incomplete = _incomplete_tool_call_indices(parser)
    for index in incomplete:
        with pytest.raises(json.JSONDecodeError):
            json.loads(calls[index][1])
    names = [name for name, _ in calls.values()]
    return names, [
        json.loads(arguments)
        for index, (_, arguments) in sorted(calls.items())
        if index not in incomplete
    ]


@pytest.mark.parametrize("stream_tool_calls", [False, True])
@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize(
    "blocks, reasoning, content, calls",
    [
        pytest.param(
            [_message("thinking", "🦉中文"), _message("text", "answer"), _END_SAMPLING],
            "🦉中文",
            "answer",
            [],
            id="unicode-reasoning",
        ),
        pytest.param(
            [
                _call('{"name":"lookup","args":{"id":1}}'),
                _message("thinking", "Consider 雪"),
                _message("text", "First 中文"),
                _call('{"name":"lookup","args":{"id":2}}'),
                _message("text", "Last"),
                _END_SAMPLING,
            ],
            "Consider 雪",
            "First 中文Last",
            [{"id": 1}, {"id": 2}],
            id="interleaved",
        ),
        pytest.param(
            [
                _message(kind, body)
                for kind, body in [
                    ("text", ""),
                    ("text", "One"),
                    ("text", ""),
                    ("text", "二"),
                    ("thinking", ""),
                    ("thinking", "Why"),
                    ("thinking", ""),
                    ("thinking", "雪"),
                    ("text", ""),
                ]
            ]
            + [_END_SAMPLING],
            "Why雪",
            "One二",
            [],
            id="adjacent-and-empty",
        ),
        pytest.param(
            [
                _call('{"name":"lookup","args":'),
                _message("tool_error", "Failed"),
                _call('{"name":"lookup","args":{}}'),
                _message("text", "Recovered"),
                _END_SAMPLING,
            ],
            "",
            '{"name":"lookup","args":FailedRecovered',
            [{}],
            id="tool-recovery",
        ),
        pytest.param(
            [
                _message("thinking", "Consider " + _LITERAL),
                _message("text", "Literal answer: " + _LITERAL),
                _call(
                    json.dumps(
                        {"name": "lookup", "args": {"key": _LITERAL}},
                        ensure_ascii=False,
                    )
                ),
                _END_SAMPLING,
            ],
            "Consider " + _LITERAL,
            "Literal answer: " + _LITERAL,
            [{"key": _LITERAL}],
            id="literal-framing",
        ),
        pytest.param(
            [
                _call(json.dumps({"name": "lookup", "args": _NESTED_ARGS})),
                _END_SAMPLING,
            ],
            "",
            "",
            [_NESTED_ARGS],
            id="nested-arguments",
        ),
        *(
            pytest.param(
                [
                    _call(body),
                    _call('{"name":"lookup","args":{"id":1}}'),
                    _call('{"name":"lookup","args":{"id":2}}', closed=False),
                ],
                "",
                body,
                [{"id": 1}, {"id": 2}],
                id=f"malformed-call-{index}",
            )
            for index, body in enumerate(_MALFORMED_CALLS)
        ),
        # Names the reference parser rejects under an empty header.
        *(
            pytest.param(
                [
                    _message("invoke_tool_json", body),
                    _call('{"name":"lookup","args":{"id":1}}'),
                ],
                "",
                body,
                [{"id": 1}],
                id=f"rejected-name-{index}",
            )
            for index, body in enumerate(
                ['{"name":"","args":{"id":0}}', '{"name":"\\ud800","args":{"id":0}}']
            )
        ),
    ],
)
def test_blocks_parse_identically_at_every_token_boundary(
    blocks, reasoning, content, calls, stream_reasoning, stream_tool_calls
):
    """Every split and per-token feed yields the batch result: ordered calls,
    literal marker spellings as text, and malformed calls recovering as text.
    Streamed calls rejoin into the same calls under their header's name."""
    token_ids = _ids(*(piece for block in blocks for piece in block))
    boundaries = [[split, len(token_ids)] for split in range(len(token_ids) + 1)]
    boundaries.append(list(range(1, len(token_ids) + 1)))
    for ends in boundaries:
        parser = InklingOutputParser(
            separate_reasoning=True,
            parse_tool_calls=True,
            stream_reasoning=stream_reasoning,
            stream_tool_calls=stream_tool_calls,
            spec="inkling2",
        )
        delta, start = InklingOutputDelta(), 0
        for end in ends[:-1]:
            delta = delta.merge(parser.feed(token_ids[start:end]))
            start = end
        delta = delta.merge(parser.finish(token_ids[start:]))
        assert (delta.reasoning, delta.content) == (reasoning, content), ends
        names, arguments = _client_calls(parser, delta.tool_calls)
        assert set(names) <= {"lookup"} and arguments == calls, ends
        assert parser.finish() == InklingOutputDelta()


@pytest.mark.parametrize("spec", ["inkling", "inkling2"])
def test_leading_ignored_special_keeps_the_header_author(spec):
    """TMLv0 skips a special such as <|begin_of_text|>, and any text after it,
    before a header; that header still decides the author, so non-model text
    never streams."""
    for prefix in (("<|begin_of_text|>",), ("<|begin_of_text|>", "noise")):
        for role in ("model", "user", "system", "tool"):
            output_ids = _ids(
                *prefix,
                f"<|message_{role}|>",
                "<|content_text|>",
                "echoed text",
                "<|end_message|>",
                spec=spec,
            )
            for per_token in (False, True):
                parsed = _parse(output_ids, spec=spec, per_token=per_token)
                assert (parsed.reasoning, parsed.content) == (
                    "",
                    "echoed text" if role == "model" else "",
                ), (prefix, role, per_token)


@pytest.mark.parametrize("spec", ["inkling", "inkling2"])
def test_end_message_before_a_header_is_skipped(spec):
    """Before any header TMLv0 skips <|end_message|> too, so it closes nothing
    and the text after it is still pre-header text, not headerless model output."""
    output_ids = _ids(
        "<|begin_of_text|>", "noise", "<|end_message|>", "echoed text", spec=spec
    )
    for per_token in (False, True):
        assert _parse(output_ids, spec=spec, per_token=per_token).content == ""


@pytest.mark.parametrize("spec", ["inkling", "inkling2"])
def test_renders_and_parses_off_the_creating_thread(spec):
    """Prompts render on executor threads and outputs parse on the event loop,
    so neither may depend on the thread that first loaded tml-renderers."""
    messages = [{"role": "user", "content": "Weather in SF?"}]
    prompt_ids = render_inkling_messages(messages, tools=[_WEATHER_TOOL], spec=spec)
    parser = InklingOutputParser(
        separate_reasoning=True, parse_tool_calls=True, spec=spec
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        rendered = executor.submit(
            render_inkling_messages, messages, tools=[_WEATHER_TOOL], spec=spec
        ).result()
        parsed = executor.submit(
            parser.finish, _ids(*_THINKING_CALL_OUTPUT, spec=spec)
        ).result()
    assert rendered == prompt_ids
    assert parsed.reasoning == "plan"
    assert [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls] == [
        ("weather", {"city": "SF"})
    ]


@pytest.mark.parametrize("incremental", [False, True])
def test_held_reasoning_streams_only_at_the_thinking_boundary(
    serving_context, served, incremental
):
    """Bug regression: with stream_reasoning=False, invalid bytes inside thinking
    streamed partial reasoning chunks before the block closed."""
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    adapter = _inkling2_serving(served)._encoding_adapter
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "q"}],
        stream_reasoning=False,
    )
    chunks = [
        _ids("<|message_model|>", "<|content_thinking|>", "left", b"\xff"),
        _ids("mid", b"\xff\xfe"),
        _ids("right", "<|end_message|>"),
        _ids(
            "<|message_model|>", "<|content_text|>", "A", "<|end_message|>",
            "<|content_model_end_sampling|>",
        ),
    ]  # fmt: skip
    per_chunk = [
        (
            "".join(d.get("reasoning_content") or "" for d in deltas),
            "".join(d.get("content") or "" for d in deltas),
        )
        for deltas in _stream_chat(adapter, request, chunks, incremental=incremental)
    ]
    assert per_chunk == [("", ""), ("", ""), ("left�mid��right", ""), ("", "A")]


@pytest.mark.parametrize("incremental", [False, True])
def test_streams_call_arguments_as_they_are_sampled(
    serving_context, served, incremental
):
    """A Chat stream names a call once its payload reaches the arguments, then
    sends them as they are sampled. Their closing brace waits for the call to
    parse, and goes out before the text sampled after the call."""
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    adapter = _inkling2_serving(served)._encoding_adapter
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "weather?"}],
        tools=[_WEATHER_TOOL],
    )
    chunks = [
        _ids(
            "<|message_model|>", "weather", "<|content_invoke_tool_json|>",
            '{"name":"weather",',
        ),
        _ids('"args":{"city":"San'),
        _ids(' Francisco"'),
        _ids(
            "}}", "<|end_message|>", *_message("text", "Done"),
            "<|content_model_end_sampling|>",
        ),
    ]  # fmt: skip
    sent = []
    for deltas in _stream_chat(adapter, request, chunks, incremental=incremental):
        sent.append([])
        for delta in deltas:
            for call in delta.get("tool_calls") or []:
                # Only a call's first piece carries its id and name.
                assert (call["id"] is None) == (call["function"]["name"] is None)
                sent[-1].append(
                    (call["function"]["name"], call["function"]["arguments"])
                )
            if delta.get("content"):
                sent[-1].append(("content", delta["content"]))
    assert sent == [
        [],
        [("weather", ""), (None, '{"city":"San')],
        [(None, ' Francisco"')],
        [(None, "}"), ("content", "Done")],
    ]


_CALL_OPENING = (
    "<|message_model|>",
    "weather",
    "<|content_invoke_tool_json|>",
    '{"name":"weather","args":{"city":"',
)


def _continue_call(adapter, prefix, **kwargs):
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": prefix},
    ]
    request = ChatCompletionRequest(
        model="m",
        messages=messages,
        tools=[_WEATHER_TOOL],
        continue_final_message=True,
        **kwargs,
    )
    prompt = adapter.encode_messages(
        messages=messages,
        request=request,
        tools=[_WEATHER_TOOL],
        thinking=False,
        image_data=[],
    )
    return request, prompt


@pytest.mark.parametrize("incremental", [False, True])
def test_streams_tool_prefill_from_first_sampled_token(
    serving_context, served, incremental
):
    adapter = _inkling2_serving(served)._encoding_adapter
    opening = (*_message("thinking", "private"), *_CALL_OPENING)
    end = _ids("<|end_message|>")
    request, prompt = _continue_call(
        adapter, "".join(opening), stream=True, stop_token_ids=[42]
    )
    expected = _ids(*opening)
    assert prompt[-len(expected) :] == expected
    assert request.stop_token_ids == [42, *end]

    city = 'S海 "X"\\}'
    body = json.dumps(city, ensure_ascii=False)[1:] + ',"days":2 }\n}'
    # One byte per step splits both UTF-8 characters and JSON escapes.
    chunks = [[token] for token in _ids(body.encode())] + [end]
    steps = _stream_chat(adapter, request, chunks, incremental=incremental)
    calls = []
    for step in steps:
        for delta in step:
            assert not delta.get("content") and not delta.get("reasoning_content")
            calls.extend(delta["tool_calls"])
    first = [c["function"] for d in steps[0] for c in d["tool_calls"]]
    assert [(f["name"], f["arguments"]) for f in first] == [
        ("weather", ""),
        (None, '{"city":"S'),
    ]
    assert {c["index"] for c in calls} == {0}
    assert calls[0]["id"]
    assert all(c["id"] is None and c["function"]["name"] is None for c in calls[1:])
    args = "".join(c["function"]["arguments"] for c in calls)
    assert calls[-1]["function"]["arguments"] == "}"
    assert json.loads(args) == {"city": city, "days": 2}


def test_non_streamed_tool_prefill_returns_one_call(serving_context, served):
    adapter = _inkling2_serving(served)._encoding_adapter
    end = _ids("<|end_message|>")
    request, _ = _continue_call(adapter, "".join(_CALL_OPENING), stop_token_ids=end)
    assert request.stop_token_ids == end
    reasoning, content, result, finish = adapter.parse_chat_response(
        request=request,
        output_ids=_ids('SF"}}') + end,
        finish_reason={"type": "stop", "matched": end[0]},
    )
    assert not reasoning and not content and finish["type"] == "tool_calls"
    assert [(c.function.name, json.loads(c.function.arguments)) for c in result] == [
        ("weather", {"city": "SF"})
    ]


def test_rejected_tool_prefill_stays_incomplete(serving_context, served):
    adapter = _inkling2_serving(served)._encoding_adapter
    request, _ = _continue_call(adapter, "".join(_CALL_OPENING), stream=True)
    parser = adapter._new_output_parser(request, stream_tool_calls=True)
    assert parser.num_consumed_tokens == 0
    assert parser.feed([]) == InklingOutputDelta()
    started = parser.feed(_ids("SF"))
    rejected = parser.finish(_ids('"},"extra":1}', "<|end_message|>"))
    assert parser.incomplete_tool_call_indices == {0}
    assert _client_calls(parser, started.merge(rejected).tool_calls) == (
        ["weather"],
        [],
    )


@pytest.mark.parametrize(
    "prefix,choice",
    [
        ("".join(_CALL_OPENING), "none"),
        ("".join(_CALL_OPENING), "required"),
        ("".join(_CALL_OPENING).replace("weather", "unoffered"), "auto"),
        ("".join(_CALL_OPENING).replace('"weather"', '"other"'), "auto"),
        ("".join(_CALL_OPENING).replace("city", r"bad\key"), "auto"),
        ("".join(_CALL_OPENING) + "not an opening", "auto"),
    ],
)
def test_unrecognized_tool_prefill_remains_text(
    serving_context, served, prefix, choice
):
    adapter = _inkling2_serving(served)._encoding_adapter
    request, prompt = _continue_call(adapter, prefix, tool_choice=choice)
    expected = _ids("<|message_model|>", "<|content_text|>", prefix)
    assert prompt[-len(expected) :] == expected
    assert not request.stop_token_ids
    parser = adapter._new_output_parser(request, stream_tool_calls=True)
    assert parser.finish(_ids("SF")) == InklingOutputDelta(content="SF")


@pytest.mark.parametrize("incremental", [False, True])
def test_abort_never_completes_an_open_tool_call(serving_context, served, incremental):
    """Bug regression: an abort while a call with complete JSON was still open
    emitted it as an executable tool call through Chat and Responses."""
    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionRequest,
        ResponsesRequest,
    )
    from sglang.srt.runtime_context import get_context

    adapter = _inkling2_serving(served)._encoding_adapter
    output_ids = _ids(*_THINKING_CALL_OUTPUT[:8])
    abort = {"type": "abort"}
    chat = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "weather?"}],
        tools=[_WEATHER_TOOL],
    )
    steps = (
        (output_ids, None),
        (output_ids[-1:] if incremental else output_ids, abort),
    )
    with get_context().override_server_args(incremental_streaming_output=incremental):
        parser_dict, lines = {}, []
        for ids, finish_reason in steps:
            lines += adapter.stream_chat_chunks(
                content={
                    "output_ids": ids,
                    "meta_info": {
                        "id": "chatcmpl-1",
                        "completion_tokens": len(output_ids),
                        "finish_reason": finish_reason,
                    },
                },
                index=0,
                request=chat,
                created=0,
                parser_dict=parser_dict,
                has_tool_calls={},
                choice_logprobs=None,
                finish_reason_type=finish_reason and finish_reason["type"],
                usage=None,
            )
        responses = adapter.new_responses_stream(
            request=ResponsesRequest(model="m", input="weather?"),
            require_reasoning=False,
            separate_reasoning=True,
            parse_tool_calls=True,
        )
        items = [
            item
            for ids, finish_reason in steps
            for item in responses.step(
                {
                    "output_ids": ids,
                    "meta_info": {"completion_tokens": len(output_ids)},
                },
                finish_reason,
            )[2]
        ]
    deltas = [
        json.loads(line[len("data: ") :])["choices"][0]["delta"] for line in lines
    ]
    arguments = "".join(
        call["function"]["arguments"]
        for delta in deltas
        for call in delta.get("tool_calls") or []
    )
    with pytest.raises(json.JSONDecodeError):
        json.loads(arguments)
    assert items == []
    assert (
        adapter.parse_chat_response(
            request=chat, output_ids=output_ids, finish_reason=abort
        )[2]
        is None
    )


@pytest.mark.parametrize("per_token", [False, True])
def test_parses_a_tool_call_with_an_anonymous_header(per_token):
    output_ids = _ids(
        "<|message_model|>",
        "<|content_invoke_tool_json|>",
        '{"name":"weather","args":{"city":"SF"}}',
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    )
    parsed = _parse(output_ids, per_token=per_token)
    assert [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls] == [
        ("weather", {"city": "SF"})
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
