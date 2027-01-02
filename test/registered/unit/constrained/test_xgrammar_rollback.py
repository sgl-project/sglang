"""Unit tests for XGrammar rollback."""

import unittest

import torch
from xgrammar import (
    GrammarCompiler,
    GrammarMatcher,
    TokenizerInfo,
    bitmask_dtype,
    get_bitmask_shape,
)

from sglang.srt.constrained.xgrammar_backend import (
    MAX_ROLLBACK_TOKENS,
    XGrammarGrammar,
    XGrammarThinkingGrammar,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordingMatcher:
    def __init__(self, accept=True):
        self.accept = accept
        self.rollbacks = []

    def is_terminated(self):
        return False

    def accept_token(self, token):
        return self.accept

    def rollback(self, k):
        self.rollbacks.append(k)


def _xgrammar_with_tokens(tokens):
    grammar = XGrammarGrammar(_RecordingMatcher(), 128, None, None)
    grammar.accepted_tokens = tokens
    return grammar


def _real_xgrammar():
    vocab_size = 128
    tokenizer = TokenizerInfo(
        [bytes([i]) for i in range(vocab_size)], stop_token_ids=127
    )
    ctx = GrammarCompiler(tokenizer).compile_grammar('root ::= "abc"')
    grammar = XGrammarGrammar(
        GrammarMatcher(ctx, max_rollback_tokens=MAX_ROLLBACK_TOKENS),
        vocab_size,
        ctx,
        127,
    )
    grammar.accept_token(ord("a"))
    return grammar


def _real_mask(grammar):
    mask = torch.full(get_bitmask_shape(1, grammar.vocab_size), -1, dtype=bitmask_dtype)
    grammar.fill_vocab_mask(mask, 0)
    return mask


class TestXGrammarGrammarRollback(CustomTestCase):
    """Verify rollback truncation, bounds handling, and current_token restoration."""

    def test_rollback_truncates_in_place(self):
        for k, expected in ((1, [10, 20, 30]), (2, [10, 20]), (4, []), (9, [])):
            with self.subTest(k=k):
                tokens = [10, 20, 30, 40]
                grammar = _xgrammar_with_tokens(tokens)
                grammar.rollback(k)
                self.assertIs(grammar.accepted_tokens, tokens)
                self.assertEqual(grammar.accepted_tokens, expected)
                self.assertEqual(grammar.matcher.rollbacks, [k])

        tokens = [10, 20, 30, 40]
        grammar = _xgrammar_with_tokens(tokens)
        for expected in ([10, 20, 30], [10, 20], [10]):
            grammar.rollback(1)
            self.assertIs(grammar.accepted_tokens, tokens)
            self.assertEqual(grammar.accepted_tokens, expected)
        self.assertEqual(grammar.matcher.rollbacks, [1, 1, 1])

    def test_zero_rollback_skips_matcher_and_preserves_tokens(self):
        tokens = [10, 20, 30]
        grammar = _xgrammar_with_tokens(tokens)
        grammar.rollback(0)
        self.assertIs(grammar.accepted_tokens, tokens)
        self.assertEqual(grammar.accepted_tokens, [10, 20, 30])
        self.assertEqual(grammar.matcher.rollbacks, [])

    def test_zero_rollback_preserves_real_matcher_state(self):
        grammar = _real_xgrammar()
        tokens = grammar.accepted_tokens
        before = _real_mask(grammar)
        grammar.rollback(0)
        self.assertIs(grammar.accepted_tokens, tokens)
        self.assertEqual(grammar.accepted_tokens, [ord("a")])
        self.assertTrue(torch.equal(_real_mask(grammar), before))

        grammar.rollback(1)
        self.assertIs(grammar.accepted_tokens, tokens)
        self.assertEqual(grammar.accepted_tokens, [])
        grammar.accept_token(ord("a"))
        self.assertEqual(grammar.accepted_tokens, [ord("a")])
        self.assertTrue(torch.equal(_real_mask(grammar), before))

    def test_negative_rollback_raises_before_matcher(self):
        tokens = [10, 20, 30]
        grammar = _xgrammar_with_tokens(tokens)
        with self.assertRaisesRegex(ValueError, "non-negative, got -1"):
            grammar.rollback(-1)
        self.assertIs(grammar.accepted_tokens, tokens)
        self.assertEqual(grammar.accepted_tokens, [10, 20, 30])
        self.assertEqual(grammar.matcher.rollbacks, [])

    def test_real_oversized_rollback_preserves_tokens_and_state(self):
        grammar = _real_xgrammar()
        tokens = grammar.accepted_tokens
        before = _real_mask(grammar)
        with self.assertRaises(RuntimeError):
            grammar.rollback(2)
        self.assertIs(grammar.accepted_tokens, tokens)
        self.assertEqual(grammar.accepted_tokens, [ord("a")])
        self.assertTrue(torch.equal(_real_mask(grammar), before))

    def test_accept_reject_and_rollback_restore_current_token(self):
        """Rejected accept_token leaves history/current_token intact; rollback restores tail."""
        matcher = _RecordingMatcher()
        grammar = XGrammarGrammar(matcher, 128, None, None)
        grammar.accept_token(10)
        grammar.accept_token(20)
        self.assertEqual(grammar.current_token, 20)

        matcher.accept = False
        with self.assertRaisesRegex(ValueError, "Tokens not accepted"):
            grammar.accept_token(30)
        self.assertEqual(
            (grammar.current_token, grammar.accepted_tokens), (20, [10, 20])
        )

        grammar.rollback(1)
        self.assertEqual(grammar.current_token, 10)
        grammar.rollback(1)
        self.assertIsNone(grammar.current_token)

        real = _real_xgrammar()
        real.rollback(1)
        self.assertEqual((real.accepted_tokens, real.current_token), ([], None))
        with self.assertRaisesRegex(ValueError, "Tokens not accepted"):
            real.accept_token(ord("z"))
        self.assertEqual((real.accepted_tokens, real.current_token), ([], None))

    def test_thinking_grammar_switch_and_rollback_restores_current_token(self):
        """Phase switch and rejection during DFS rollback restore phase and current_token."""
        matcher = _RecordingMatcher()
        base = XGrammarGrammar(matcher, 128, None, None)
        safe = bytearray(128)
        safe[10] = 1
        thinking = XGrammarThinkingGrammar(
            base, torch.zeros((1, 4), dtype=torch.int32), bytes(safe)
        )

        thinking.accept_token(10)
        self.assertEqual((thinking.phase, thinking.current_token), ("thinking", 10))
        thinking.accept_token(20)
        self.assertEqual(
            (thinking.phase, thinking._fallback_start, thinking.current_token),
            ("fallback", 1, 20),
        )
        thinking.accept_token(30)
        self.assertEqual(thinking.current_token, 30)

        thinking.rollback(1)
        self.assertEqual((thinking.phase, thinking.current_token), ("fallback", 20))
        thinking.rollback(1)
        self.assertEqual(
            (thinking.phase, thinking._fallback_start, thinking.current_token),
            ("thinking", None, 10),
        )

        matcher.accept = False
        with self.assertRaisesRegex(ValueError, "Tokens not accepted"):
            thinking.accept_token(25)
        self.assertEqual(
            (thinking.phase, thinking._fallback_start, thinking.current_token),
            ("thinking", None, 10),
        )

        thinking.rollback(1)
        self.assertEqual((thinking.current_token, thinking.accepted_tokens), (None, []))
        for bad_k in (-1, 1):
            with self.subTest(k=bad_k):
                with self.assertRaisesRegex(ValueError, "Cannot roll back"):
                    thinking.rollback(bad_k)
        self.assertIsNone(thinking.current_token)


if __name__ == "__main__":
    unittest.main()
