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
    parse_inkling_tool_prefill,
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
_PREFILL_PAYLOAD = '{"name":"weather","args":{"city":"'


def test_rejected_tool_prefill_never_replays_prompt_as_content():
    opening = "".join(_THINKING_CALL_OUTPUT[:7]) + _PREFILL_PAYLOAD
    assert parse_inkling_tool_prefill(opening, {"unoffered"}, spec="inkling2") is None
    mismatch = opening.replace('"weather"', '"other"')
    assert parse_inkling_tool_prefill(mismatch, {"weather"}, spec="inkling2") is None
    prefill = parse_inkling_tool_prefill(opening, {"weather"}, spec="inkling2")
    for suffix in (None, '","bad":NaN}}', ""):
        parser = InklingOutputParser(
            separate_reasoning=True,
            parse_tool_calls=True,
            spec="inkling2",
            tool_prefill=prefill,
            stream_prefill=True,
        )
        started = parser.feed(_ids("Shanghai"))
        if suffix is None:
            final = parser.abort(_ids('"}}'))
        else:
            final = parser.finish(_ids(suffix, "<|end_message|>"))
            assert final.content == "Shanghai" + suffix
        assert parser.incomplete_tool_call_indices == {0}
        items = started.merge(final).tool_calls
        with pytest.raises(json.JSONDecodeError):
            json.loads("".join(item.arguments for item in items))


@pytest.mark.parametrize(
    "mode,header,parallel", [("drop_name", "", False), ("independent", "bot", True)]
)
def test_tool_prefill_stop_boundary(serving_context, served, mode, header, parallel):
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, ToolChoice
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(inkling2_tool_call_author_name_mode=mode):
        adapter = _inkling2_serving(served)._encoding_adapter
    opening = (
        "<|message_model|>",
        header,
        "<|content_invoke_tool_json|>",
        _PREFILL_PAYLOAD,
    )
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "".join(opening), "name": "bot"},
    ]
    req = ChatCompletionRequest(
        model="m",
        messages=messages,
        tools=[_WEATHER_TOOL],
        stream=parallel,
        parallel_tool_calls=parallel,
        continue_final_message=True,
    )

    def encode():
        return adapter.encode_messages(
            messages=messages.copy(),
            request=req,
            tools=[tool.model_dump(exclude_none=True) for tool in req.tools],
            thinking=False,
            image_data=[],
        )

    ids = encode()
    prefill = _ids(*opening)
    assert ids[-len(prefill) :] == prefill
    stops = [] if parallel else _ids("<|end_message|>")
    assert req.stop_token_ids == (stops or None)
    precomputed = req.model_copy(update={"input_ids": ids, "stop_token_ids": [7]})
    for _ in range(2):
        assert adapter.validate_request(precomputed) is None
        assert precomputed.stop_token_ids == [7, *stops]

    parser = adapter._new_output_parser(precomputed)
    assert parser.num_consumed_tokens == 0
    text = '海口 } "X"\\☺'
    first = InklingOutputDelta()
    for token in _ids(json.dumps(text, ensure_ascii=False)[1:-1].encode()):
        first = first.merge(parser.feed([token]))
    first = first.merge(parser.feed(_ids('"}}')))
    if req.stream:
        partial = "".join(item.arguments for item in first.tool_calls)
        assert "海口" in partial
        with pytest.raises(json.JSONDecodeError):
            json.loads(partial)
    else:
        assert not first.tool_calls
    first = first.merge(parser.feed(_ids("<|end_message|>")))
    assert not first.content and not first.reasoning
    assert not parser.incomplete_tool_call_indices
    calls = [adapter._tool_call(item, 0) for item in first.tool_calls]
    assert [call.function.name for call in calls if call.id] == ["weather"]
    assert {call.index for call in calls} == {0}
    arguments = "".join(call.function.arguments for call in calls)
    assert json.loads(arguments) == {"city": text}
    if parallel:
        parser.feed(_ids("<|message_model|>", header.encode()))
        second = parser.finish(_ids(*_THINKING_CALL_OUTPUT[6:]))
        assert not second.content
        assert [(call.index, call.name) for call in second.tool_calls] == [
            (1, "weather")
        ]
        assert json.loads(second.tool_calls[0].arguments) == {"city": "SF"}
    else:
        req.tools[0].function.strict = True
        with pytest.raises(ValueError, match="Cannot continue"):
            encode()
        req.input_ids = ids
        assert "Cannot continue" in (adapter.validate_request(req) or "")
        req.stream = True
        for choice in ("required", ToolChoice(function={"name": "weather"})):
            req.tool_choice = choice
            assert adapter.validate_request(req) is None
            assert not adapter._new_output_parser(req).feed(_ids("Hello")).tool_calls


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
_MALFORMED_CALLS = [
    '{"name":"lookup","args":{"key":"<|end_message|>"}',
    '{"name":"lookup","args":[]}',
    '{"name":7,"args":{}}',
    '"<|content_invoke_tool_json|>"',
]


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
    ],
)
def test_blocks_parse_identically_at_every_token_boundary(
    blocks, reasoning, content, calls, stream_reasoning
):
    """Every split and per-token feed yields the batch result: ordered calls,
    literal marker spellings as text, and malformed calls recovering as text."""
    token_ids = _ids(*(piece for block in blocks for piece in block))
    boundaries = [[split, len(token_ids)] for split in range(len(token_ids) + 1)]
    boundaries.append(list(range(1, len(token_ids) + 1)))
    for ends in boundaries:
        parser = InklingOutputParser(
            separate_reasoning=True,
            parse_tool_calls=True,
            stream_reasoning=stream_reasoning,
            spec="inkling2",
        )
        delta, start = InklingOutputDelta(), 0
        for end in ends[:-1]:
            delta = delta.merge(parser.feed(token_ids[start:end]))
            start = end
        delta = delta.merge(parser.finish(token_ids[start:]))
        assert (delta.reasoning, delta.content) == (reasoning, content), ends
        assert [
            (call.index, call.name, json.loads(call.arguments))
            for call in delta.tool_calls
        ] == [(index, "lookup", arguments) for index, arguments in enumerate(calls)]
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
    from sglang.srt.runtime_context import get_context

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
    output_ids = [token_id for chunk in chunks for token_id in chunk]
    finish = {"type": "stop", "matched": output_ids[-1]}
    parser_dict, per_chunk = {}, []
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
            deltas = [
                json.loads(line[len("data: ") :])["choices"][0]["delta"]
                for line in lines
            ]
            per_chunk.append(
                (
                    "".join(d.get("reasoning_content") or "" for d in deltas),
                    "".join(d.get("content") or "" for d in deltas),
                )
            )
    assert per_chunk == [("", ""), ("", ""), ("left�mid��right", ""), ("", "A")]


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
            tools=[],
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
    assert not any(
        json.loads(line[len("data: ") :])["choices"][0]["delta"].get("tool_calls")
        for line in lines
    )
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


def _kindless(body):
    return ("<|message_model|>", body, "<|end_message|>")


_PLAN = _message("thinking", "The user wants the weather in SF.")
_WEATHER_CALL = _message(
    "invoke_tool_json", '{"name":"weather","args":{"city":"SF"}}', name="weather"
)


@pytest.mark.parametrize("spec", ["inkling", "inkling2"])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize(
    "parts, reasoning, content, calls",
    [
        pytest.param(
            (*_PLAN, *_kindless("It is sunny in SF today.")),
            "The user wants the weather in SF.",
            "It is sunny in SF today.",
            [],
            id="answer after thinking",
        ),
        pytest.param(
            (*_PLAN, *_kindless("Let me check the weather."), *_WEATHER_CALL),
            "The user wants the weather in SF.",
            "Let me check the weather.",
            [("weather", {"city": "SF"})],
            id="preamble before a tool call",
        ),
        pytest.param(
            (
                *_message("text", "It is sunny in SF today."),
                *_kindless(" Expect a high of 18C."),
            ),
            "",
            "It is sunny in SF today. Expect a high of 18C.",
            [],
            id="text block continued without a kind",
        ),
    ],
)
def test_message_without_a_content_kind_is_text(
    parts, reasoning, content, calls, spec, per_token
):
    """A model message that ends with no content-kind token has no header:
    its tokens are the visible answer, and the blocks around it still parse."""
    parsed = _parse(
        _ids(*parts, *_END_SAMPLING, spec=spec), spec=spec, per_token=per_token
    )
    assert (parsed.reasoning, parsed.content) == (reasoning, content)
    assert [
        (call.name, json.loads(call.arguments)) for call in parsed.tool_calls
    ] == calls


@pytest.mark.parametrize("spec", ["inkling", "inkling2"])
@pytest.mark.parametrize("per_token", [False, True])
def test_empty_message_emits_nothing(spec, per_token):
    output_ids = _ids(
        "<|message_model|>", "<|end_message|>", *_message("text", "hi"), spec=spec
    )
    assert _parse(output_ids, spec=spec, per_token=per_token).content == "hi"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
