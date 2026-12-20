"""Ergo tool calls: where the tool-call grammar refuses a malformed call, and
what the output parser does with one when no grammar applies."""

import io
import json
import sys

import pytest
import sentencepiece as spm

from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import convert_json_schema_to_str
from sglang.srt.entrypoints.openai.serving_ergo import ErgoOutputParser
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

_CONTROL_PIECES = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
_TOOLS = {
    "bash": {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer"},
        },
        "required": ["command"],
    },
    "submit": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
}
_BASH = '{"name":"bash","arguments":'
_SUBMIT = '{"name":"submit","arguments":'
# id: (malformed call, corrected call), each the text between <ctrl3> and <ctrl4>.
_CALLS = {
    "broken_key_quote": (
        _BASH + '{"command":"ls","timeout_sec\\":300}}',
        _BASH + '{"command":"ls","timeout_sec":300}}',
    ),
    "stray_closing_brace": (
        _SUBMIT + '{"summary":"Done"}}}',
        _SUBMIT + '{"summary":"Done"}}',
    ),
    "arguments_not_an_object": (
        _SUBMIT + '"Done"}',
        _SUBMIT + '{"summary":"Done"}}',
    ),
    "undefined_tool": (
        '{"name":"shell","arguments":{"command":"ls"}}',
        _BASH + '{"command":"ls"}}',
    ),
}


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """A small SentencePiece model with Ergo's CONTROL pieces and byte fallback."""
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter([call for pair in _CALLS.values() for call in pair]),
        model_writer=model,
        # Room for 256 byte pieces, the control pieces, the corpus characters,
        # and a few merges; the exact size is arbitrary.
        vocab_size=320,
        model_type="bpe",
        byte_fallback=True,
        control_symbols=_CONTROL_PIECES,
        add_dummy_prefix=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        hard_vocab_limit=False,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        minloglevel=2,
    )
    path = tmp_path_factory.mktemp("ergo") / "tokenizer.model"
    path.write_bytes(model.getvalue())
    return ErgoTokenizer(str(path))


@pytest.fixture(scope="module")
def backend(tokenizer):
    return XGrammarGrammarBackend(tokenizer, tokenizer.vocab_size)


def _call_ids(tokenizer, call):
    protocol = tokenizer.control_protocol
    return [protocol.function_open_id, *tokenizer.encode(call)]


def _turn_ids(tokenizer, call):
    protocol = tokenizer.control_protocol
    return [*_call_ids(tokenizer, call), protocol.function_close_id, protocol.close_id]


def _parse(tokenizer, call):
    parser = ErgoOutputParser(
        tokenizer, starts_in_reasoning=False, parse_tool_calls=True
    )
    return parser.finish(_turn_ids(tokenizer, call))


def _grammar(tokenizer, backend, *, strict=False, level=ToolStrictLevel.OFF):
    tools = [
        function_tool(name=name, parameters=parameters, strict=strict)
        for name, parameters in _TOOLS.items()
    ]
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(level.value):
        parser = FunctionCallParser(tools, "ergo", tokenizer=tokenizer)
        constraint = parser.get_structure_constraint("auto")
    assert constraint is not None and constraint[0] == "structural_tag"
    # Serialized as the chat route puts it into sampling_params.structural_tag.
    key = convert_json_schema_to_str(constraint[1].model_dump(by_alias=True))
    return backend.dispatch_structural_tag(key)


def _accepts(grammar, token_ids):
    return grammar.copy().try_accept_tokens(token_ids)


@pytest.mark.parametrize("case", _CALLS)
def test_parser_returns_a_malformed_call_as_text(tokenizer, case):
    """A closed call that is not `{"name": str, "arguments": object}` reaches
    the client as text, and an undefined tool name is passed on as a call."""
    malformed, corrected = _CALLS[case]
    delta = _parse(tokenizer, malformed)
    if case == "undefined_tool":
        assert [call.name for call in delta.tool_calls] == ["shell"]
    else:
        assert delta.tool_calls == ()
        assert delta.content == malformed

    (call,) = _parse(tokenizer, corrected).tool_calls
    assert (call.name, json.loads(call.arguments)) == (
        json.loads(corrected)["name"],
        json.loads(corrected)["arguments"],
    )


@pytest.mark.parametrize("case", _CALLS)
def test_tool_grammar_refuses_malformed_call(tokenizer, backend, case):
    """With tools offered, an `auto` request at the default strict level takes
    a grammar that never lets a malformed call close."""
    malformed, corrected = _CALLS[case]
    grammar = _grammar(tokenizer, backend)
    assert not _accepts(grammar, _turn_ids(tokenizer, malformed))
    assert _accepts(grammar, _turn_ids(tokenizer, corrected))


def test_only_a_pinned_schema_refuses_a_broken_key(tokenizer, backend):
    """Without the tool's schema a key is free text, so a broken closing quote
    is refused only at the call end; `strict` tools and the PARAMETER level
    refuse it where it breaks."""
    malformed, _ = _CALLS["broken_key_quote"]
    broken = _call_ids(tokenizer, malformed)
    assert _accepts(_grammar(tokenizer, backend), broken)
    assert not _accepts(_grammar(tokenizer, backend, strict=True), broken)
    parameter = _grammar(tokenizer, backend, level=ToolStrictLevel.PARAMETER)
    assert not _accepts(parameter, broken)


def test_tool_grammar_leaves_text_free(tokenizer, backend):
    """Text around calls is unconstrained except for CONTROL ids: only a call
    opener, a reasoning opener, and the turn end may follow it."""
    protocol = tokenizer.control_protocol
    grammar = _grammar(tokenizer, backend)
    text = tokenizer.encode("ls")
    call = _turn_ids(tokenizer, _CALLS["stray_closing_brace"][1])[:-1]
    assert _accepts(grammar, [*text, protocol.close_id])
    assert _accepts(grammar, [*text, *call, *text, *call, protocol.close_id])
    assert _accepts(grammar, [*text, protocol.reasoning_open_id])
    for stray in (protocol.function_close_id, protocol.reasoning_close_id):
        assert not _accepts(grammar, [*text, stray])


def test_control_id_never_matches_text_inside_a_call(tokenizer, backend):
    """The output parser ends a call at the closer id, so no CONTROL id may
    stand for its spelling inside a JSON string of the call."""
    grammar = _grammar(tokenizer, backend)
    open_string = _call_ids(tokenizer, _BASH + '{"command":"ls')
    assert _accepts(grammar, open_string)
    for control_id in tokenizer.all_special_ids:
        assert not _accepts(grammar, [*open_string, control_id])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
