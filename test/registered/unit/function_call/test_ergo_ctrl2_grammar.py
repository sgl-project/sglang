"""Ergo tool grammar: a second <ctrl2> in free text must not be masked.

The model can close its reasoning block early and keep reasoning in content,
then emit <ctrl2> again. The parser drops a <ctrl2> in content, so the tool
grammar must admit it; a named tool choice must still force a call.
"""

import io
import json
import sys

import pytest
import sentencepiece as spm

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import (
    ToolChoice,
    convert_json_schema_to_str,
)
from sglang.srt.entrypoints.openai.serving_ergo import ErgoOutputParser
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.utils import strip_structural_tag_excludes
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CONTROL_PIECES = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
_CALL = '{"name":"bash","arguments":{"command":"ls"}}'
_TOOLS = [
    function_tool(
        name="bash",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    ),
]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """A small SentencePiece model with Ergo's CONTROL pieces and byte fallback."""
    corpus = [
        "thinking now brown hello world",
        "the quick brown fox jumps over the lazy dog",
        _CALL,
    ]
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus * 100),
        model_writer=model,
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
def reasoner(tokenizer):
    backend = XGrammarGrammarBackend(tokenizer, tokenizer.vocab_size)
    parser = ReasoningParser(
        model_type="ergo", stream_reasoning=False, tokenizer=tokenizer
    )
    return ReasonerGrammarBackend(
        backend, parser, tokenizer, enable_strict_thinking=True
    )


def _grammar(tokenizer, reasoner, tool_choice, *, reasoning=True):
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.OFF.value):
        parser = FunctionCallParser(_TOOLS, "ergo", tokenizer=tokenizer)
        constraint = parser.get_structure_constraint(tool_choice)
    assert constraint is not None and constraint[0] == "structural_tag"
    strip_structural_tag_excludes(constraint[1], ("<ctrl1>", "<ctrl2>"))
    tag = convert_json_schema_to_str(constraint[1].model_dump(by_alias=True))
    return reasoner._init_value_dispatch(("structural_tag", tag), reasoning)


def _allows(grammar, vocab_size, token_id):
    mask = grammar.allocate_vocab_mask(vocab_size, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)


def _accepts(grammar, token_ids):
    for token_id in token_ids:
        try:
            grammar.accept_token(token_id)
        except ValueError:
            return False
    return True


def test_auto_tool_grammar_admits_second_ctrl2_in_content(tokenizer, reasoner):
    p = tokenizer.control_protocol
    grammar = _grammar(tokenizer, reasoner, "auto")
    text = tokenizer.encode("now brown")
    assert _accepts(
        grammar,
        [*tokenizer.encode("thinking"), p.reasoning_close_id, *text],
    )
    assert _allows(grammar, tokenizer.vocab_size, p.reasoning_close_id)
    assert not _allows(grammar, tokenizer.vocab_size, p.function_close_id)
    tail = [
        p.reasoning_close_id,
        p.function_open_id,
        *tokenizer.encode(_CALL),
        p.function_close_id,
        p.close_id,
    ]
    assert _accepts(grammar, tail)
    output = [*tokenizer.encode("thinking"), p.reasoning_close_id, *text, *tail]
    delta = ErgoOutputParser(
        tokenizer, starts_in_reasoning=True, parse_tool_calls=True
    ).finish(output, {"type": "stop"})
    assert delta.content == "now brown"
    assert [(c.name, json.loads(c.arguments)) for c in delta.tool_calls] == [
        ("bash", {"command": "ls"})
    ]


def test_named_tool_choice_still_requires_a_call(tokenizer, reasoner):
    p = tokenizer.control_protocol
    choice = ToolChoice(function={"name": "bash"})
    grammar = _grammar(tokenizer, reasoner, choice, reasoning=False)
    for token_id in (p.reasoning_close_id, p.close_id, tokenizer.eos_token_id):
        assert not _allows(grammar, tokenizer.vocab_size, token_id)
    assert _allows(grammar, tokenizer.vocab_size, p.function_open_id)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
