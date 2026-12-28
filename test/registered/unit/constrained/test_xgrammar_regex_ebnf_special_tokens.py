"""User text rules exclude control tokens, but explicit token rules can name them."""

import sys
from types import SimpleNamespace

import pytest
from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    END_MESSAGE,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)
from sglang.srt.parser.reasoning_parser import InklingDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PARIS, SUFFIX, EOS, LANG, TRANSCRIBE, EMPTY = range(6)


@pytest.fixture
def backend():
    vocab = ["Paris", ", Texas", "<|im_end|>", "<|en|>", "<|transcribe|>", ""]
    info = TokenizerInfo(vocab, stop_token_ids=[EOS])
    tokenizer = SimpleNamespace(
        init_xgrammar=lambda: (info, None),
        all_special_ids=[LANG, EMPTY],
        added_tokens_decoder={
            SUFFIX: SimpleNamespace(special=False),
            TRANSCRIBE: SimpleNamespace(special=True),
        },
    )
    return XGrammarGrammarBackend(tokenizer, vocab_size=len(vocab))


def allowed_tokens(grammar):
    mask = grammar.allocate_vocab_mask(grammar.vocab_size, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    words = mask[0].tolist()
    return {i for i in range(grammar.vocab_size) if words[i // 32] & (1 << (i % 32))}


@pytest.mark.parametrize(
    "key",
    [
        ("regex", r"[^\n]{12,}"),
        ("regex", ".{12,40}"),
        ("ebnf", r"root ::= [^\n]{12,}"),
        ("ebnf", r"start: /[^\n]{12,}/"),
    ],
)
def test_eos_requires_enough_visible_text(backend, key):
    grammar = backend._init_value_dispatch(key, require_reasoning=False)
    grammar.accept_token(PARIS)
    assert allowed_tokens(grammar) == {PARIS, SUFFIX}
    grammar.accept_token(SUFFIX)
    assert EOS in allowed_tokens(grammar)
    grammar.accept_token(EOS)
    assert grammar.is_terminated()


@pytest.mark.parametrize(
    "added_only, framed", [(False, False), (True, False), (True, True)]
)
def test_lark_named_token_then_text(added_only, framed):
    """A named special token is valid only at its explicit position, even in a frame."""
    ids = INKLING_SPECIAL_TOKEN_IDS
    vocab = ["Paris", ", Texas", "<|im_end|>", "<|en|>", "<|python_tag|>"]
    python_tag = 4
    stops = [EOS]
    if framed:
        stops.append(ids[CONTENT_MODEL_END_SAMPLING])
        vocab.extend([""] * (max(ids.values()) + 1 - len(vocab)))
        for token, token_id in ids.items():
            vocab[token_id] = token
    info = TokenizerInfo(vocab, stop_token_ids=stops)
    tokenizer = SimpleNamespace(
        init_xgrammar=lambda: (info, None),
        all_special_ids=[LANG] if added_only else [LANG, python_tag],
        added_tokens_decoder={python_tag: SimpleNamespace(special=True)}
        if added_only
        else {},
    )
    backend = XGrammarGrammarBackend(tokenizer, len(vocab))
    if framed:
        backend = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=InklingDetector()), tokenizer
        )
    grammar = backend._init_value_dispatch(
        ("ebnf", r"start: <|python_tag|> /[^\n]{12,}/"), False
    )
    assert not isinstance(grammar, InvalidGrammarObject)
    if framed:
        grammar.accept_token(ids[MESSAGE_MODEL])
        grammar.accept_token(ids[CONTENT_TEXT])
    assert allowed_tokens(grammar) == {python_tag}
    grammar.accept_token(python_tag)
    grammar.accept_token(PARIS)
    assert allowed_tokens(grammar) == {PARIS, SUFFIX}
    grammar.accept_token(SUFFIX)
    if framed:
        assert ids[END_MESSAGE] in allowed_tokens(grammar)
        grammar.accept_token(ids[END_MESSAGE])
    assert EOS in allowed_tokens(grammar)
    grammar.accept_token(EOS)
    assert grammar.is_terminated()


def test_lark_unknown_named_token(backend):
    """An unknown token must report both parser failures."""
    grammar = backend.dispatch_ebnf("start: <|does_not_exist|>")
    assert isinstance(grammar, InvalidGrammarObject)
    assert grammar.error_message.startswith("Failed to compile grammar as EBNF (")
    assert "or Lark (" in grammar.error_message
    assert "unknown special token <|does_not_exist|>" in grammar.error_message


def test_lark_named_stop_token():
    """An explicit stop token must behave as it does with the original vocabulary."""
    info = TokenizerInfo(["hi", "<|im_end|>"], stop_token_ids=[1])
    backend = XGrammarGrammarBackend(
        SimpleNamespace(init_xgrammar=lambda: (info, None)), 2
    )
    source = 'start: "hi" <|im_end|>'
    grammar = backend.dispatch_ebnf(source)
    assert not isinstance(grammar, InvalidGrammarObject)
    original = backend.dispatch_full_assistant_ebnf(source)
    for g in (grammar, original):
        assert allowed_tokens(g) == {0}
        g.accept_token(0)
    assert allowed_tokens(grammar) == allowed_tokens(original)
    if original.matcher.accept_token(1):
        grammar.accept_token(1)
        assert grammar.is_terminated()
    else:
        # XGrammar 0.2.7 rejects a required stop ID even with the original vocabulary.
        assert not grammar.matcher.accept_token(1)


def test_nullable_special_token_metadata():
    """Custom tokenizers may expose no special IDs beyond their stop tokens."""
    info = TokenizerInfo(["Paris", "<|im_end|>"], stop_token_ids=[1])
    tokenizer = SimpleNamespace(
        init_xgrammar=lambda: (info, None),
        all_special_ids=None,
        added_tokens_decoder=None,
    )
    backend = XGrammarGrammarBackend(tokenizer, vocab_size=2)
    assert allowed_tokens(backend.dispatch_regex(".{12,40}")) == {0}


def test_answer_frame_preserves_user_mask(backend):
    """Empty special tokens stay masked even in an unconstrained thinking block."""
    backend.reserve_framing_tokens([LANG])
    grammar = backend.compile_framed_grammar(
        backend.dispatch_regex(".{12,40}"),
        lambda content: {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "any_tokens", "exclude_tokens": [LANG]},
                    {"type": "token", "token": LANG},
                    content,
                ],
            },
        },
    )
    assert EMPTY in grammar.ctx.tokenizer_info.special_token_ids
    assert EMPTY not in allowed_tokens(grammar)
    grammar.accept_token(LANG)
    grammar.accept_token(PARIS)
    assert allowed_tokens(grammar) == {PARIS, SUFFIX}


@pytest.mark.parametrize(
    "key",
    [
        ("internal_regex", r"<\|en\|><\|transcribe\|>"),
        ("full_assistant_ebnf", 'root ::= "<|en|><|transcribe|>"'),
    ],
)
def test_internal_grammar_can_require_control_tokens(backend, key):
    grammar = backend._init_value_dispatch(key, require_reasoning=False)
    for token in (LANG, TRANSCRIBE, EOS):
        assert allowed_tokens(grammar) == {token}
        grammar.accept_token(token)
    assert grammar.is_terminated()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
