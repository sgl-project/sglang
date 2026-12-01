"""Ergo chat protocol: tokenizer loading, CONTROL-token prompt framing, and
token-level parsing of reasoning, content and tool calls."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import sentencepiece as spm

from sglang.srt.entrypoints.openai import chat_encoding, encoding_ergo
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Tool
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.parser.ergo_output import ErgoOutputParser, ErgoToolCall
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
_PROTOCOL_PIECES = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
_CORPUS = [
    "System User Assistant CodeExecutor the quick brown fox",
    'call {"name":"get_weather","arguments":{"city":"Paris"}} now',
    "The tool definition is: ```json [ ] ``` <ctrl1> <ctrl3> sunny 21C",
    "You are Ergo, a model built by Amazon. helpful assistant agent",
]


def _train_tokenizer(model_dir: Path, **protocol_symbols: list[str]) -> None:
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(_CORPUS * 20),
        model_prefix=str(model_dir / "tokenizer"),
        vocab_size=400,
        model_type="bpe",
        byte_fallback=True,
        # As the released tokenizers: text is tokenized exactly as written.
        add_dummy_prefix=False,
        normalization_rule_name="identity",
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        minloglevel=2,
        **protocol_symbols,
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "ErgoTokenizer"})
    )
    sp_vocab_size = spm.SentencePieceProcessor(
        model_file=str(model_dir / "tokenizer.model")
    ).vocab_size()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": sp_vocab_size + 13
            }  # arbitrary padding past the SentencePiece size
        )
    )


@pytest.fixture(scope="module")
def tokenizer():
    with tempfile.TemporaryDirectory() as model_dir:
        _train_tokenizer(Path(model_dir), control_symbols=_PROTOCOL_PIECES)
        # Loaded as the server does, from the checkpoint directory.
        yield get_tokenizer(model_dir)


def test_checkpoint_selects_ergo_tokenizer_and_encoding(tokenizer):
    assert isinstance(tokenizer, ErgoTokenizer)
    hf_config = SimpleNamespace(architectures=["ErgoForCausalLM"], model_type="llama")
    assert (
        chat_encoding.resolve_chat_encoding_spec(
            hf_config=hf_config, tokenizer=tokenizer
        )
        == "ergo"
    )


def test_get_tokenizer_forwards_hub_kwargs_and_preserves_non_ergo_loading(
    monkeypatch, tmp_path
):
    import transformers.utils

    import sglang.srt.hf_transformers.tokenizer as tok_mod

    ergo_dir = tmp_path / "ergo"
    ergo_dir.mkdir()
    _train_tokenizer(ergo_dir, control_symbols=_PROTOCOL_PIECES)

    non_ergo_cfg = tmp_path / "non_ergo_tokenizer_config.json"
    non_ergo_cfg.write_text(json.dumps({"tokenizer_class": "LlamaTokenizerFast"}))

    hub_kwargs = {
        "token": "hf_test",
        "cache_dir": str(tmp_path / "hf-cache"),
        "local_files_only": True,
        "subfolder": "tok",
        "revision": "rev1",
    }
    calls: list[tuple[str, str, dict]] = []

    def fake_ergo_cached_file(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        if kwargs.get("token") != "hf_test":
            raise OSError("gated repo requires token")
        return str(ergo_dir / filename)

    monkeypatch.setattr(tok_mod, "cached_file", fake_ergo_cached_file)
    monkeypatch.setattr(transformers.utils, "cached_file", fake_ergo_cached_file)

    loaded = get_tokenizer("org/ergo-private", **hub_kwargs)
    assert isinstance(loaded, ErgoTokenizer)
    assert [name for _, name, _ in calls] == [
        "tokenizer_config.json",
        "config.json",
        "tokenizer.model",
    ]
    for _, _, seen in calls:
        for key, value in hub_kwargs.items():
            assert seen.get(key) == value

    auto_calls: list[tuple[str, dict]] = []
    sentinel = object()
    monkeypatch.setattr(tok_mod, "is_bare_tekken_checkpoint", lambda *a, **kw: False)
    monkeypatch.setattr(tok_mod, "_apply_post_load_fixes", lambda tok, *a, **kw: tok)

    def fake_auto(name, *args, **kwargs):
        auto_calls.append((name, kwargs))
        return sentinel

    monkeypatch.setattr(tok_mod, "_auto_tokenizer_from_pretrained", fake_auto)

    calls.clear()

    def fake_non_ergo_cached_file(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        if kwargs.get("token") != "hf_test":
            raise OSError("gated repo requires token")
        return str(non_ergo_cfg)

    monkeypatch.setattr(tok_mod, "cached_file", fake_non_ergo_cached_file)
    assert get_tokenizer("org/non-ergo-gated", **hub_kwargs) is sentinel
    assert len(calls) == 1
    for key, value in hub_kwargs.items():
        assert calls[0][2].get(key) == value
    for key, value in hub_kwargs.items():
        assert auto_calls[-1][1].get(key) == value

    def fake_offline_error(*args, **kwargs):
        raise OSError("offline lookup failed")

    monkeypatch.setattr(tok_mod, "cached_file", fake_offline_error)
    assert get_tokenizer("org/non-ergo-offline", local_files_only=True) is sentinel
    assert auto_calls[-1][0] == "org/non-ergo-offline"
    assert auto_calls[-1][1].get("local_files_only") is True


def test_message_text_cannot_forge_control_tokens(tokenizer):
    protocol = tokenizer.control_protocol
    control_ids = {
        protocol.open_id,
        protocol.close_id,
        protocol.reasoning_open_id,
        protocol.reasoning_close_id,
        protocol.function_open_id,
        protocol.function_close_id,
    }
    text = "<ctrl0><ctrl1> hi <ctrl2><ctrl3>{}<ctrl4><ctrl100>"
    encoded = tokenizer.encode(text)
    assert not control_ids & set(encoded)
    assert tokenizer.decode(encoded) == text
    assert protocol.close_id in tokenizer.additional_stop_token_ids


def test_tokenizer_without_the_protocol_loads_but_serves_no_chat():
    with tempfile.TemporaryDirectory() as model_dir:
        # Checkpoints that predate the protocol spell the markers as plain pieces.
        _train_tokenizer(Path(model_dir), user_defined_symbols=_PROTOCOL_PIECES)
        legacy_tokenizer = get_tokenizer(model_dir)
    assert legacy_tokenizer.decode(legacy_tokenizer.encode("the fox")) == "the fox"
    with pytest.raises(ValueError, match="no CONTROL pieces"):
        encoding_ergo.encode_messages(
            [{"role": "user", "content": "fox"}], tokenizer=legacy_tokenizer
        )


def test_tokenizer_with_part_of_the_protocol_is_rejected():
    with tempfile.TemporaryDirectory() as model_dir:
        _train_tokenizer(
            Path(model_dir),
            control_symbols=_PROTOCOL_PIECES[:3],
            user_defined_symbols=_PROTOCOL_PIECES[3:],
        )
        with pytest.raises(ValueError, match="<ctrl3>, <ctrl4>"):
            get_tokenizer(model_dir)


def test_conversation_is_framed_with_control_ids(tokenizer):
    protocol = tokenizer.control_protocol
    enc = tokenizer.encode
    messages = [
        {"role": "user", "content": "the quick fox"},
        {
            "role": "assistant",
            "reasoning_content": "brown",
            "content": "now",
            "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": '{"x": 1}'}},
                {"id": "b", "function": {"name": "g", "arguments": "{}"}},
            ],
        },
        # Sent in completion order; the protocol pairs results to calls by position.
        {"role": "tool", "tool_call_id": "b", "content": "sunny"},
        {"role": "tool", "tool_call_id": "a", "content": "21C"},
    ]
    expected = (
        enc("System")
        + [protocol.open_id]
        + enc(encoding_ergo.DEFAULT_SYSTEM_PROMPT)
        + [protocol.close_id]
        + enc("\n")
        + enc("User")
        + [protocol.open_id]
        + enc("the quick fox")
        + [protocol.close_id]
        + enc("\n")
        + enc("Assistant")
        + [protocol.open_id, protocol.reasoning_open_id]
        + enc("brown")
        + [protocol.reasoning_close_id]
        + enc("now")
        + [protocol.function_open_id]
        + enc('{"name":"f","arguments":{"x":1}}')
        + [protocol.function_close_id, protocol.function_open_id]
        + enc('{"name":"g","arguments":{}}')
        + [protocol.function_close_id, protocol.close_id]
        + enc("\n")
        + enc("CodeExecutor")
        + [protocol.open_id]
        + enc("21C")
        + [protocol.close_id]
        + enc("\n")
        + enc("CodeExecutor")
        + [protocol.open_id]
        + enc("sunny")
        + [protocol.close_id]
        + enc("\nAssistant")
        + [protocol.open_id, protocol.reasoning_open_id]
    )
    assert encoding_ergo.encode_messages(messages, tokenizer=tokenizer) == expected


def test_thinking_off_closes_the_reasoning_block_in_the_prompt(tokenizer):
    protocol = tokenizer.control_protocol
    encoded = encoding_ergo.encode_messages(
        [
            {"role": "user", "content": "fox"},
            {"role": "assistant", "content": "the quick"},
            {"role": "user", "content": "brown"},
        ],
        tokenizer=tokenizer,
        thinking=False,
    )
    empty_block = [protocol.reasoning_open_id, protocol.reasoning_close_id]
    # A history turn without reasoning carries the empty block it was trained with.
    history_turn = (
        tokenizer.encode("Assistant")
        + [protocol.open_id]
        + empty_block
        + tokenizer.encode("the quick")
        + [protocol.close_id]
    )
    assert _subsequence_at(encoded, history_turn) is not None
    assert encoded[-3:] == [protocol.open_id] + empty_block


def _subsequence_at(sequence: list[int], part: list[int]):
    for start in range(len(sequence) - len(part) + 1):
        if sequence[start : start + len(part)] == part:
            return start
    return None


def test_tools_go_on_the_client_system_turn(tokenizer):
    protocol = tokenizer.control_protocol
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": None,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "a city"}},
                "required": ["city"],
            },
        },
    }
    definitions = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "a city"}
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    encoded = encoding_ergo.encode_messages(
        [
            {"role": "system", "content": "helpful"},
            {"role": "user", "content": "fox"},
            {"role": "system", "content": "agent"},
        ],
        tokenizer=tokenizer,
        tools=[tool],
    )
    system_turn = (
        tokenizer.encode("System")
        + [protocol.open_id]
        + tokenizer.encode(
            f"helpful\nThe tool definition is:\n\n```json\n{definitions}\n```"
        )
        + [protocol.close_id]
    )
    assert encoded[: len(system_turn)] == system_turn
    # A later system turn carries text only.
    assert tokenizer.decode(encoded).count("The tool definition is:") == 1


def test_tools_ride_on_the_default_system_turn(tokenizer):
    encoded = encoding_ergo.encode_messages(
        [{"role": "user", "content": "fox"}],
        tokenizer=tokenizer,
        tools=[_WEATHER_TOOL],
    )
    # CONTROL ids decode to nothing; the prompt and the definitions share a turn.
    assert tokenizer.decode(encoded).startswith(
        f"System{encoding_ergo.DEFAULT_SYSTEM_PROMPT}\nThe tool definition is:"
    )


def _extract_tool_definitions(block: str) -> list[dict]:
    return json.loads(block.split("```json\n", 1)[1].removesuffix("\n```"))


def test_tool_definitions_preserve_nested_array_union_and_schema_metadata():
    todowrite_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "Brief description of the task",
                        },
                        "status": {
                            "type": "string",
                            "description": "Current status of the task",
                        },
                        "priority": {
                            "type": "string",
                            "description": "Priority level of the task",
                        },
                    },
                    "required": ["content", "status", "priority"],
                    "additionalProperties": False,
                },
                "description": "The updated todo list",
            },
            "config": {"$ref": "#/$defs/config"},
        },
        "required": ["todos"],
        "additionalProperties": False,
        "$defs": {"config": {"type": "object", "properties": {}}},
    }
    task_update_schema = {
        "type": "object",
        "properties": {
            "taskId": {"type": "string"},
            "status": {
                "description": "New status for the task",
                "anyOf": [
                    {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                    },
                    {"type": "string", "const": "deleted"},
                ],
            },
        },
        "required": ["taskId"],
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": "todowrite",
                "description": "Update todos",
                "parameters": todowrite_schema,
                "strict": True,
                "extra_metadata": "ignored",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "TaskUpdate",
                "description": "Update a task",
                "parameters": task_update_schema,
            },
        },
    ]
    parsed = _extract_tool_definitions(encoding_ergo._format_tool_definitions(tools))
    assert parsed[0]["function"] == {
        "name": "todowrite",
        "description": "Update todos",
        "parameters": todowrite_schema,
    }
    assert parsed[1]["function"] == {
        "name": "TaskUpdate",
        "description": "Update a task",
        "parameters": task_update_schema,
    }
    assert json.dumps(parsed[0]["function"]["parameters"]) == json.dumps(
        todowrite_schema
    )
    assert json.dumps(parsed[1]["function"]["parameters"]) == json.dumps(
        task_update_schema
    )


def test_tool_definitions_preserve_client_order_unicode_numbers_and_compact_json():
    schema = {
        "description": "café 例子",
        "properties": {
            "z": {"default": 1e-7, "type": "number"},
            "a": {"type": "integer"},
        },
        "type": "object",
        "required": [],
    }
    definition = {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Inspect a target.",
            "parameters": schema,
        },
    }
    expected = (
        "\nThe tool definition is:\n\n```json\n"
        + json.dumps([definition], ensure_ascii=False, separators=(",", ":"))
        + "\n```"
    )
    assert encoding_ergo._format_tool_definitions([definition]) == expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (None, {"type": "object", "properties": {}}),
        ({}, {"type": "object", "properties": {}}),
        (
            {"description": "x", "required": []},
            {"type": "object", "properties": {}, "description": "x", "required": []},
        ),
        (
            {"description": "x", "type": "object", "required": []},
            {"description": "x", "type": "object", "properties": {}, "required": []},
        ),
        (
            {"properties": {"x": {"type": "string"}}, "description": "x"},
            {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "description": "x",
            },
        ),
    ],
)
def test_tool_definitions_insert_only_missing_root_defaults(schema, expected):
    tool = {
        "type": "function",
        "function": {"name": "inspect", "parameters": schema},
    }
    parsed = _extract_tool_definitions(encoding_ergo._format_tool_definitions([tool]))
    assert parsed[0]["function"]["description"] == ""
    assert json.dumps(parsed[0]["function"]["parameters"]) == json.dumps(expected)


@pytest.mark.parametrize("bad_parameters", [[], ["x"], "string", 0, False])
def test_tool_definitions_reject_non_object_parameters(bad_parameters):
    tool = {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Inspect a target.",
            "parameters": bad_parameters,
        },
    }
    with pytest.raises(ValueError, match="parameters must be a JSON object"):
        encoding_ergo._format_tool_definitions([tool])


def test_tool_definitions_accept_model_dump_and_chat_request_pipeline(tokenizer):
    from sglang.srt.runtime_context import reset_context

    raw_request = json.dumps(
        {
            "model": "dummy",
            "messages": [
                {"role": "system", "content": "helpful"},
                {"role": "user", "content": "fox"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "todowrite",
                        "description": "Update café 例子",
                        "strict": True,
                        "parameters": {
                            "description": "todo payload",
                            "properties": {
                                "todos": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "content": {"type": "string"},
                                            "status": {
                                                "anyOf": [
                                                    {
                                                        "type": "string",
                                                        "enum": ["pending", "done"],
                                                    },
                                                    {
                                                        "type": "string",
                                                        "const": "deleted",
                                                    },
                                                ]
                                            },
                                            "priority": {
                                                "type": "number",
                                                "default": 1e-7,
                                            },
                                        },
                                        "required": ["content", "status", "priority"],
                                    },
                                }
                            },
                            "type": "object",
                            "required": ["todos"],
                            "additionalProperties": False,
                            "$defs": {"meta": {"type": "object", "properties": {}}},
                        },
                    },
                }
            ],
        }
    )
    request = ChatCompletionRequest.model_validate_json(raw_request)
    expected_block = encoding_ergo._format_tool_definitions(request.tools)

    handler = _chat_handler(tokenizer)
    try:
        processed = handler._process_messages(request, False)
        decoded_prompt = tokenizer.decode(processed.prompt_ids)
        assert f"Systemhelpful{expected_block}" in decoded_prompt
        tool_json = expected_block.split("```json\n", 1)[1].removesuffix("\n```")
        assert '"strict"' not in tool_json
        assert '"description":"todo payload","properties":' in tool_json
        assert '"const":"deleted"' in tool_json
        assert '"additionalProperties":false' in tool_json
        assert '"$defs":{"meta":{"type":"object","properties":{}}}' in tool_json
        assert '"Update café 例子"' in tool_json
        assert '"default":1e-07' in tool_json
    finally:
        reset_context()


def test_continued_assistant_message_stays_open_outside_reasoning(tokenizer):
    protocol = tokenizer.control_protocol
    encoded = encoding_ergo.encode_messages(
        [
            {"role": "system", "content": "helpful"},
            {"role": "user", "content": "fox"},
            {"role": "assistant", "content": "the quick"},
        ],
        tokenizer=tokenizer,
        continue_final_message=True,
    )
    tail = (
        tokenizer.encode("Assistant")
        + [protocol.open_id, protocol.reasoning_open_id, protocol.reasoning_close_id]
        + tokenizer.encode("the quick")
    )
    assert encoded[-len(tail) :] == tail


def _generated_ids(tokenizer):
    protocol = tokenizer.control_protocol
    return (
        tokenizer.encode("the quick <ctrl2> fox")
        + [protocol.reasoning_close_id]
        + tokenizer.encode("sunny <ctrl3> café")
        + [protocol.function_open_id]
        + tokenizer.encode('{"name":"get_weather","arguments":{"city":"Paris"}}')
        + [protocol.function_close_id, protocol.close_id]
        # Past the interaction close: never part of the response.
        + tokenizer.encode("brown")
    )


def _parse_in_steps(tokenizer, token_ids, step):
    parser = ErgoOutputParser(
        tokenizer, starts_in_reasoning=True, parse_tool_calls=True
    )
    reasoning, content, tool_calls = "", "", []
    for start in range(0, len(token_ids), step):
        chunk = token_ids[start : start + step]
        delta = parser.feed(chunk, final=start + step >= len(token_ids))
        reasoning += delta.reasoning
        content += delta.content
        tool_calls += delta.tool_calls
    return reasoning, content, tool_calls


@pytest.mark.parametrize("step", [1, 3, 10_000], ids=["per_token", "chunks", "whole"])
def test_output_splits_into_reasoning_content_and_tool_calls(tokenizer, step):
    reasoning, content, tool_calls = _parse_in_steps(
        tokenizer, _generated_ids(tokenizer), step
    )
    # Marker-looking text is not a boundary.
    assert reasoning == "the quick <ctrl2> fox"
    assert content == "sunny <ctrl3> café"
    assert tool_calls == [
        ErgoToolCall(index=0, name="get_weather", arguments='{"city": "Paris"}')
    ]


def test_reasoning_cut_off_by_max_tokens_never_becomes_content(tokenizer):
    parser = ErgoOutputParser(
        tokenizer, starts_in_reasoning=True, parse_tool_calls=True
    )
    delta = parser.feed(tokenizer.encode("the quick"), final=True)
    assert (delta.reasoning, delta.content) == ("the quick", "")


def test_tool_block_stays_content_when_the_request_has_no_tools(tokenizer):
    protocol = tokenizer.control_protocol
    payload = '{"name":"get_weather","arguments":{}}'
    parser = ErgoOutputParser(
        tokenizer, starts_in_reasoning=False, parse_tool_calls=False
    )
    delta = parser.feed(
        [protocol.function_open_id]
        + tokenizer.encode(payload)
        + [protocol.function_close_id],
        final=True,
    )
    assert (delta.content, delta.tool_calls) == (payload, ())


def _chat_handler(tokenizer):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    # What the ErgoForCausalLM model override declares.
    args = ServerArgs(
        model_path="dummy",
        reasoning_parser="ergo",
        tool_call_parser="ergo",
        default_chat_template_kwargs={"thinking": True},
        grammar_backend="xgrammar",
        enable_strict_thinking=True,
    )
    publish(args, role="tokenizer")
    manager = SimpleNamespace(
        model_path="dummy",
        served_model_name="dummy",
        server_args=args,
        tokenizer=tokenizer,
        model_config=SimpleNamespace(
            is_multimodal=False,
            context_len=4096,
            hf_config=SimpleNamespace(
                model_type="ergo", architectures=["ErgoForCausalLM"], to_dict=lambda: {}
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=None,
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=False,
    )
    return OpenAIServingChat(manager, template_manager)


def test_chat_handler_frames_prompt_and_parses_output_by_token_id(tokenizer):
    from sglang.srt.runtime_context import reset_context

    protocol = tokenizer.control_protocol
    handler = _chat_handler(tokenizer)
    try:
        request = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "fox"}],
            tools=[_WEATHER_TOOL],
        )
        processed = handler._process_messages(request, False)
        assert processed.prompt_ids[-2:] == [
            protocol.open_id,
            protocol.reasoning_open_id,
        ]
        # The reasoner grammar backend holds the tool grammar until the block closes.
        assert processed.require_reasoning
        assert processed.tool_call_constraint[0] == "structural_tag"

        reasoning, content, tool_calls, finish_reason = (
            handler.encoding_adapter.parse_chat_response(
                request=request,
                output_ids=_generated_ids(tokenizer),
                finish_reason={"type": "stop", "matched": protocol.close_id},
            )
        )
        assert (reasoning, content) == ("the quick <ctrl2> fox", "sunny <ctrl3> café")
        assert [
            (call.function.name, call.function.arguments) for call in tool_calls
        ] == [("get_weather", '{"city": "Paris"}')]
        assert finish_reason["type"] == "tool_calls"

        no_thinking = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "fox"}],
            chat_template_kwargs={"thinking": False},
        )
        processed = handler._process_messages(no_thinking, False)
        assert processed.prompt_ids[-2:] == [
            protocol.reasoning_open_id,
            protocol.reasoning_close_id,
        ]
        # No block is open, so a grammar must not wait for its close.
        assert not processed.require_reasoning
        reasoning, content, _, _ = handler.encoding_adapter.parse_chat_response(
            request=no_thinking,
            output_ids=tokenizer.encode("sunny") + [protocol.close_id],
            finish_reason={"type": "stop", "matched": protocol.close_id},
        )
        assert (reasoning, content) == (None, "sunny")
    finally:
        reset_context()


def _allowed(grammar, vocab_size: int, token_id: int) -> bool:
    mask = grammar.allocate_vocab_mask(vocab_size, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)


def test_backend_rejects_a_vocab_size_the_grammar_cannot_mask(tokenizer):
    from sglang.srt.constrained.xgrammar_backend import (
        TokenizerNotSupportedError,
        XGrammarGrammarBackend,
    )

    with pytest.raises(TokenizerNotSupportedError, match="bitmasks would not match"):
        XGrammarGrammarBackend(
            tokenizer,
            vocab_size=tokenizer.model_vocab_size + 32,
            model_eos_token_ids=[tokenizer.eos_token_id],
        )


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_tool_grammar_is_anchored_on_control_ids(tokenizer, tool_choice):
    from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    protocol = tokenizer.control_protocol
    backend = XGrammarGrammarBackend(
        tokenizer,
        vocab_size=tokenizer.model_vocab_size,
        model_eos_token_ids=[tokenizer.eos_token_id],
    )
    reasoner = ReasonerGrammarBackend(
        backend,
        ReasoningParser(model_type="ergo", stream_reasoning=False, tokenizer=tokenizer),
        tokenizer,
        enable_strict_thinking=True,
    )
    _, structural_tag = FunctionCallParser(
        [Tool(**_WEATHER_TOOL)], "ergo", tokenizer=tokenizer
    ).get_structure_constraint(tool_choice)
    grammar = reasoner._make_grammar_object(
        backend.dispatch_structural_tag(structural_tag.model_dump_json()), True
    )

    def allowed(token_id: int) -> bool:
        return _allowed(grammar, tokenizer.vocab_size, token_id)

    def accepts(token_ids: list[int]) -> bool:
        for token_id in token_ids:
            if not allowed(token_id):
                return False
            grammar.accept_token(token_id)
        return True

    text_id = tokenizer.encode("fox")[0]
    # Inside the prefilled reasoning block only the close leaves it, and only
    # after at least one reasoning token.
    assert allowed(text_id) and not allowed(protocol.reasoning_close_id)
    assert not allowed(protocol.close_id) and not allowed(protocol.function_open_id)
    assert accepts(tokenizer.encode("fox"))
    assert allowed(protocol.reasoning_close_id)
    assert not allowed(protocol.close_id) and not allowed(protocol.function_open_id)
    assert accepts([protocol.reasoning_close_id])

    assert allowed(text_id) == (tool_choice == "auto")
    assert allowed(protocol.close_id) == (tool_choice == "auto")
    assert not allowed(protocol.reasoning_open_id)
    assert accepts([protocol.function_open_id])
    # Only a declared tool can be called.
    assert not accepts(tokenizer.encode('{"name":"get_time"'))


def test_tool_call_payload_cannot_be_closed_by_marker_text(tokenizer):
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
    from sglang.srt.function_call.ergo_detector import ErgoDetector

    protocol = tokenizer.control_protocol
    backend = XGrammarGrammarBackend(
        tokenizer,
        vocab_size=tokenizer.model_vocab_size,
        model_eos_token_ids=[tokenizer.eos_token_id],
    )
    grammar = backend.dispatch_structural_tag(
        ErgoDetector(tokenizer)
        .get_structural_tag(tools=[Tool(**_WEATHER_TOOL)], tool_choice="required")
        .model_dump_json()
    )
    # Schema keys out of declared order, and a value spelling the call close.
    payload = '{"name":"get_weather","arguments":{"unit":"<ctrl4>","city":"Paris"}}'
    grammar.accept_token(protocol.function_open_id)
    for token_id in tokenizer.encode(payload):
        assert not _allowed(grammar, tokenizer.vocab_size, protocol.function_close_id)
        assert _allowed(grammar, tokenizer.vocab_size, token_id)
        grammar.accept_token(token_id)
    assert _allowed(grammar, tokenizer.vocab_size, protocol.function_close_id)
    grammar.accept_token(protocol.function_close_id)
    assert _allowed(grammar, tokenizer.vocab_size, protocol.close_id)


@pytest.mark.parametrize("prefix,after", [('{"{"', ":"), ('{"text":{"a":"b"', "}")])
def test_untyped_tool_arguments_bound_whitespace(tokenizer, prefix, after):
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
    from sglang.srt.function_call.ergo_detector import ErgoDetector

    protocol = tokenizer.control_protocol
    note_tool = {
        "type": "function",
        "function": {
            "name": "Note",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
    }
    backend = XGrammarGrammarBackend(
        tokenizer,
        vocab_size=tokenizer.model_vocab_size,
        model_eos_token_ids=[tokenizer.eos_token_id],
    )
    grammar = backend.dispatch_structural_tag(
        ErgoDetector(tokenizer)
        .get_structural_tag(tools=[Tool(**note_tool)], tool_choice="required")
        .model_dump_json()
    )
    space = tokenizer.sp_model.piece_to_id("▁")

    def accept(token_ids: list[int]) -> None:
        for token_id in token_ids:
            assert _allowed(grammar, tokenizer.vocab_size, token_id)
            grammar.accept_token(token_id)

    accept([protocol.function_open_id])
    accept(tokenizer.encode('{"name":"Note","arguments":' + prefix))
    accept([space] * 4)
    assert not _allowed(grammar, tokenizer.vocab_size, space)
    accept(tokenizer.encode(after))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
