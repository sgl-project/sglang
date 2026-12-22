"""Regression tests keeping special/EOS tokens out of user regex and EBNF grammars."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from xgrammar import TokenizerInfo, VocabType, bitmask_dtype, get_bitmask_shape

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_IM_END_ID = 5
_EN_ID = 6
_TRANSCRIBE_ID = 7
_NOTIMESTAMPS_ID = 8
_END_THINK_ID = 9


def _byte_vocab():
    return [
        b"a",
        b"b",
        "é".encode(),
        b"Paris",
        b"x",
        b"<|im_end|>",
        b"<|en|>",
        b"<|transcribe|>",
        b"<|notimestamps|>",
        b"</think>",
    ]


def _make_backend(
    special_ids=(
        _IM_END_ID,
        _EN_ID,
        _TRANSCRIBE_ID,
        _NOTIMESTAMPS_ID,
        _END_THINK_ID,
    ),
):
    vocab = _byte_vocab()
    info = TokenizerInfo(
        vocab,
        VocabType.RAW,
        vocab_size=len(vocab),
        stop_token_ids=[_IM_END_ID],
    )
    tokenizer = SimpleNamespace(
        all_special_ids=list(special_ids),
        added_tokens_decoder={
            tid: SimpleNamespace(special=True) for tid in special_ids
        },
    )
    with patch(
        "sglang.srt.constrained.xgrammar_backend.TokenizerInfo.from_huggingface",
        return_value=info,
    ):
        return XGrammarGrammarBackend(
            tokenizer=tokenizer,
            vocab_size=len(vocab),
            model_eos_token_ids=[_IM_END_ID],
        )


def _allows_token(grammar, token_id: int) -> bool:
    mask = torch.full(get_bitmask_shape(1, grammar.vocab_size), -1, dtype=bitmask_dtype)
    grammar.fill_vocab_mask(mask, 0)
    return bool((int(mask[0, token_id // 32].item()) >> (token_id % 32)) & 1)


class TestXGrammarRegexEbnfSpecialTokens(unittest.TestCase):
    def test_regex_table_cases_reject_premature_eos(self):
        backend = _make_backend()
        cases = [
            (r".+", []),
            (r"\S{2,}", [0]),
            (r"[^\n]{3,}", [0, 2]),
            (r"[^a]{2,3}", [1]),
            (r"[^a]{2,12}", [1]),
            (r"[a-z]+", []),
            (r"[^\n]{12,}", [3]),
        ]
        for pattern, prefix_ids in cases:
            with self.subTest(pattern=pattern, prefix_ids=prefix_ids):
                grammar = backend.dispatch_regex(pattern)
                if prefix_ids:
                    self.assertTrue(grammar.try_accept_tokens(prefix_ids))
                self.assertFalse(_allows_token(grammar, _IM_END_ID))

    def test_regex_and_ebnf_allow_eos_once_satisfied(self):
        backend = _make_backend()
        for key in (
            ("regex", r"[^\n]{12,}"),
            ("ebnf", r"root ::= [^\n]{12,}"),
        ):
            with self.subTest(key=key):
                grammar = backend._init_value_dispatch(key, require_reasoning=False)
                # "Paris" = 5 chars (< 12): EOS must be rejected.
                self.assertTrue(grammar.try_accept_tokens([3]))
                self.assertFalse(_allows_token(grammar, _IM_END_ID))
                # Append 7 more chars ("a" * 7) -> 12 chars total: EOS allowed.
                self.assertTrue(grammar.try_accept_tokens([0] * 7))
                self.assertTrue(_allows_token(grammar, _IM_END_ID))
                grammar.accept_token(_IM_END_ID)
                self.assertTrue(grammar.is_terminated())

    def test_unmarked_eos_stop_token_is_also_excluded(self):
        # Even if a tokenizer omits the EOS ID from all_special_ids / added_tokens_decoder,
        # stop_token_ids ensures it cannot match literal text.
        backend = _make_backend(special_ids=())
        grammar = backend.dispatch_regex(r"[^\n]{12,}")
        self.assertTrue(grammar.try_accept_tokens([3]))
        self.assertFalse(_allows_token(grammar, _IM_END_ID))

    def test_user_regex_and_ebnf_block_non_eos_special_token_text(self):
        backend = _make_backend()
        g_rx = backend.dispatch_regex(r".+")
        self.assertFalse(_allows_token(g_rx, _EN_ID))
        g_ebnf = backend.dispatch_ebnf(r"root ::= [^\n]+")
        self.assertFalse(_allows_token(g_ebnf, _EN_ID))
        # Compare against full-vocab compiler where the same special token is ordinary text.
        g_fv = backend.dispatch_full_vocab_regex(r".+")
        self.assertTrue(_allows_token(g_fv, _EN_ID))

    def test_internal_full_vocab_regex_and_ebnf_keep_special_tokens(self):
        backend = _make_backend()
        whisper_rx = r"<\|en\|><\|transcribe\|><\|notimestamps\|>.*"
        g_rx = backend._init_value_dispatch(
            ("full_vocab_regex", whisper_rx), require_reasoning=False
        )
        self.assertTrue(_allows_token(g_rx, _EN_ID))
        self.assertTrue(g_rx.try_accept_tokens([_EN_ID]))
        self.assertTrue(_allows_token(g_rx, _TRANSCRIBE_ID))
        self.assertTrue(g_rx.try_accept_tokens([_TRANSCRIBE_ID]))
        self.assertTrue(_allows_token(g_rx, _NOTIMESTAMPS_ID))

        g_ebnf = backend._init_value_dispatch(
            ("full_assistant_ebnf", 'root ::= "</think>" "a"'),
            require_reasoning=False,
        )
        self.assertTrue(_allows_token(g_ebnf, _END_THINK_ID))
        self.assertTrue(g_ebnf.try_accept_tokens([_END_THINK_ID]))
        self.assertTrue(_allows_token(g_ebnf, 0))

    def test_reset_clears_both_compilers(self):
        backend = _make_backend()
        self.assertIsNot(backend._text_grammar_compiler, backend.grammar_compiler)
        backend.dispatch_regex(r"a+")
        backend.dispatch_full_vocab_regex(r"a+")
        backend.reset()
        self.assertEqual(len(backend.cache), 0)

    def test_sampling_params_regex_allow_special_tokens_flag(self):
        default_sp = SamplingParams(regex=r"[^\n]{12,}")
        self.assertFalse(default_sp.regex_allow_special_tokens)
        whisper_sp = SamplingParams(
            regex=r"<\|en\|><\|transcribe\|><\|notimestamps\|>.*",
            regex_allow_special_tokens=True,
        )
        self.assertTrue(whisper_sp.regex_allow_special_tokens)


if __name__ == "__main__":
    unittest.main()
