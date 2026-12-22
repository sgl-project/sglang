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

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    MAX_ROLLBACK_TOKENS,
    XGrammarGrammar,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordingMatcher:
    def __init__(self):
        self.rollbacks = []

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


class TestXGrammarGrammarRollback(unittest.TestCase):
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

    def test_draft_across_reasoning_rollback(self):
        inner = _real_xgrammar()
        grammar = ReasonerGrammarObject(inner, think_end_ids=[42])
        grammar.maybe_init_reasoning(True)
        args = dict(target_vocab_size=128, max_draft_tokens=2, remaining_tokens=3)
        self.assertFalse(grammar.can_plan_draft())
        self.assertIsNone(grammar.plan_draft(**args))
        grammar.accept_token(42)
        self.assertTrue(grammar.can_plan_draft())
        draft = grammar.plan_draft(**args, draft_tokens=b"bc")
        self.assertEqual(draft.tokens, tuple(b"bc"))
        self.assertEqual(draft.num_model_tokens, 2)
        self.assertEqual(inner.accepted_tokens, [ord("a")])
        grammar.rollback(1)
        self.assertFalse(grammar.can_plan_draft())
        self.assertIsNone(grammar.plan_draft(**args))
        grammar.accept_token(42)
        self.assertEqual(grammar.plan_draft(**args, draft_tokens=b"bc"), draft)
        grammar.finished = True
        self.assertFalse(grammar.can_plan_draft())
        self.assertIsNone(grammar.plan_draft(**args))

    def test_draft_after_stop_and_rollback(self):
        grammar = _real_xgrammar()
        args = dict(target_vocab_size=128, max_draft_tokens=2, remaining_tokens=3)
        for token in b"bc":
            grammar.accept_token(token)
        grammar.accept_token(127)
        self.assertFalse(grammar.finished)
        self.assertIsNone(grammar.plan_draft(**args))
        self.assertFalse(grammar.can_plan_draft())

        grammar.rollback(2)
        self.assertTrue(grammar.can_plan_draft())
        draft = grammar.plan_draft(**args, draft_tokens=b"c")
        self.assertEqual(draft.tokens, (ord("c"),))
        self.assertEqual(grammar.accepted_tokens, list(b"ab"))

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


if __name__ == "__main__":
    unittest.main()
