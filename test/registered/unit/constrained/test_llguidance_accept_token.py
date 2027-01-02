"""A rejected GuidanceGrammar.accept_token must leave the matcher usable:
traverse_tree's prune-on-reject keeps verifying siblings and rolling back on it.
"""

import json
import unittest

import torch
from llguidance import LLMatcher, LLTokenizer, grammar_from

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    GrammarRow,
)
from sglang.srt.constrained.llguidance_backend import GuidanceGrammar
from sglang.srt.sampling.grammar_mask import traverse_tree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGuidanceAcceptTokenReject(CustomTestCase):
    def setUp(self):
        self.tokenizer = LLTokenizer("byte")
        self.grammar = GuidanceGrammar(
            llguidance_tokenizer=self.tokenizer,
            serialized_grammar=grammar_from("regex", "ab|ac"),
        )

    def _tok(self, text):
        ids = self.tokenizer.tokenize_str(text)
        self.assertEqual(len(ids), 1)
        return ids[0]

    def test_rejected_token_leaves_matcher_at_current_state(self):
        grammar = self.grammar
        grammar.accept_token(self._tok("a"))
        with self.assertRaises(ValueError):
            grammar.accept_token(self._tok("x"))
        self.assertFalse(grammar.ll_matcher.is_error())
        # Still parked after "a": both continuations stay reachable.
        grammar.accept_token(self._tok("b"))
        grammar.rollback(1)
        grammar.accept_token(self._tok("c"))

    def test_traverse_tree_survives_reject_below_root(self):
        # Tree: root -> "a" -> {"x", "b"}. Mask rows all-allow, so the matcher
        # (not the parent row) rejects "x"; "a" must still roll back cleanly.
        grammar = self.grammar
        grammar.fill_vocab_mask = lambda vocab_mask, idx: None
        a, x, b = self._tok("a"), self._tok("x"), self._tok("b")
        retrieve_next_token = torch.tensor([1, 2, -1, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, -1, 3, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([0, a, x, b], dtype=torch.int64)
        bitmask = grammar.allocate_vocab_mask(self.tokenizer.vocab_size, 4, "cpu")
        bitmask.fill_(-1)

        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        self.assertFalse(grammar.ll_matcher.is_error())
        # "x" is masked off its parent row; its valid sibling "b" is not.
        self.assertEqual(int(bitmask[1, x // 32] & (1 << (x % 32))), 0)
        self.assertNotEqual(int(bitmask[1, b // 32] & (1 << (b % 32))), 0)


class TestGuidanceAcceptEosLiteral(CustomTestCase):
    """A grammar may end on a literal token that is also an EOS id."""

    def setUp(self):
        self.tokenizer = LLTokenizer("byte")
        self.eos = self.tokenizer.eos_tokens[0]
        self.grammar = GuidanceGrammar(
            llguidance_tokenizer=self.tokenizer,
            serialized_grammar=grammar_from(
                "lark", f'start: "ab" end\nend: <[{self.eos}]>'
            ),
        )

    def _accept(self, text):
        for char in text:
            self.grammar.accept_token(self.tokenizer.tokenize_str(char)[0])

    def test_closing_eos_literal_terminates(self):
        self._accept("ab")
        self.grammar.accept_token(self.eos)
        self.assertTrue(self.grammar.is_terminated())

    def test_early_eos_literal_is_rejected(self):
        self._accept("a")
        with self.assertRaises(ValueError):
            self.grammar.accept_token(self.eos)
        self.assertFalse(self.grammar.ll_matcher.is_error())


_LEXER_LIMIT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "maxLength": 5000,
                "pattern": r"^$|(^(?:\S+\s+){0,99}\S+$)",
            },
            "answer": {
                "type": "string",
                "minLength": 1,
                "maxLength": 5000,
                "pattern": r"^$|(^(?:\S+\s+){0,99}\S+$)",
            },
        },
        "required": ["question", "answer"],
        "additionalProperties": False,
    }
)


class TestGuidanceLexerErrorRecovery(CustomTestCase):
    """A mid-generation llguidance lexer error must surface on accept_token
    without crashing healthy batch siblings or poisoning cached templates."""

    def setUp(self):
        self.tokenizer = LLTokenizer("byte")
        self.eos = self.tokenizer.eos_tokens[0]
        self.serialized_schema = LLMatcher.grammar_from_json_schema(
            _LEXER_LIMIT_SCHEMA, defaults={"whitespace_flexible": True}
        )

    def _allowed_tokens(self, mask: torch.Tensor, row: int) -> list[int]:
        vocab_size = self.tokenizer.vocab_size
        return [
            t for t in range(vocab_size) if (int(mask[row, t // 32]) >> (t % 32)) & 1
        ]

    def _drive_to_lexer_error(
        self, grammar: GuidanceGrammar, *, batched: bool = True
    ) -> torch.Tensor:
        prefix = '{\n  "question": "What'
        mask = grammar.allocate_vocab_mask(self.tokenizer.vocab_size, 1, "cpu")
        for ch in prefix:
            mask.fill_(-1)
            if batched:
                grammar.fill_vocab_mask_batched([GrammarRow(0, grammar)], mask)
            else:
                grammar.fill_vocab_mask(mask, 0)
            if grammar.ll_matcher.is_error():
                return mask
            grammar.accept_token(self.tokenizer.tokenize_str(ch)[0])
        self.fail("Expected llguidance to hit its lexer expression limit")

    def test_lexer_error_in_batched_mask_raises_on_accept_and_preserves_siblings(self):
        failing = GuidanceGrammar(self.tokenizer, self.serialized_schema)
        sibling = GuidanceGrammar(self.tokenizer, grammar_from("regex", "ab|ac"))
        prefix = '{\n  "question": "What'
        mask = failing.allocate_vocab_mask(self.tokenizer.vocab_size, 2, "cpu")

        for ch in prefix:
            mask.fill_(-1)
            failing.fill_vocab_mask_batched(
                [GrammarRow(0, failing), GrammarRow(1, sibling)], mask
            )
            if failing.ll_matcher.is_error():
                break
            failing.accept_token(self.tokenizer.tokenize_str(ch)[0])

        self.assertTrue(failing.ll_matcher.is_error())
        self.assertEqual(self._allowed_tokens(mask, 0), [self.eos])
        # The healthy sibling row in the same batch stayed intact.
        self.assertFalse(sibling.ll_matcher.is_error())
        self.assertEqual(self._allowed_tokens(mask, 1), [ord("a")])
        sibling.accept_token(ord("a"))
        sibling.accept_token(ord("b"))

        # Accepting EOS (or any token) on the errored grammar raises the lexer
        # error instead of silently marking the grammar finished.
        with self.assertRaisesRegex(ValueError, "lexer error"):
            failing.accept_token(self.eos)
        self.assertFalse(failing.is_terminated())

        with self.assertRaisesRegex(ValueError, "lexer error"):
            failing.accept_token(ord("a"))
        self.assertFalse(failing.try_accept_tokens([self.eos]))

    def test_lexer_error_in_serial_fill_vocab_mask_defers_to_accept_token(self):
        failing = GuidanceGrammar(self.tokenizer, self.serialized_schema)
        mask = self._drive_to_lexer_error(failing, batched=False)

        self.assertTrue(failing.ll_matcher.is_error())
        self.assertEqual(self._allowed_tokens(mask, 0), [self.eos])
        with self.assertRaisesRegex(ValueError, "lexer error"):
            failing.accept_token(self.eos)
        self.assertFalse(failing.is_terminated())

    def test_cached_template_rebuilds_fresh_matcher_after_lexer_error(self):
        backend = BaseGrammarBackend()

        key = ("json", _LEXER_LIMIT_SCHEMA)
        req1 = GuidanceGrammar(self.tokenizer, self.serialized_schema)
        # Mirrors GrammarManager caching req.grammar.copy() before req1 decodes.
        backend.set_cache(key, req1.copy())
        # An in-flight sibling taken before req1 errors shares the old lexer.
        old_inflight, cached = backend.get_cached_or_future_value(
            key, require_reasoning=False
        )
        self.assertTrue(cached)

        self._drive_to_lexer_error(req1, batched=True)
        with self.assertRaisesRegex(ValueError, "lexer error"):
            req1.accept_token(self.eos)

        # Next request hitting the same cache key gets a rebuilt, clean matcher.
        req2, cached = backend.get_cached_or_future_value(key, require_reasoning=False)
        self.assertTrue(cached)
        mask = req2.allocate_vocab_mask(self.tokenizer.vocab_size, 1, "cpu")
        req2.fill_vocab_mask_batched([GrammarRow(0, req2)], mask)
        self.assertFalse(req2.ll_matcher.is_error())
        self.assertEqual(self._allowed_tokens(mask, 0), [ord("{")])

        # A late error from old_inflight must not poison the rebuilt template.
        old_mask = old_inflight.allocate_vocab_mask(self.tokenizer.vocab_size, 1, "cpu")
        old_inflight.fill_vocab_mask_batched([GrammarRow(0, old_inflight)], old_mask)
        self.assertTrue(old_inflight.ll_matcher.is_error())
        with self.assertRaisesRegex(ValueError, "lexer error"):
            old_inflight.accept_token(self.eos)

        cached_template = backend.cache[key]
        rebuilt_matcher = cached_template.ll_matcher
        req3, _ = backend.get_cached_or_future_value(key, require_reasoning=False)
        self.assertIs(cached_template.ll_matcher, rebuilt_matcher)
        mask3 = req3.allocate_vocab_mask(self.tokenizer.vocab_size, 1, "cpu")
        req3.fill_vocab_mask_batched([GrammarRow(0, req3)], mask3)
        self.assertFalse(req3.ll_matcher.is_error())
        self.assertEqual(self._allowed_tokens(mask3, 0), [ord("{")])


if __name__ == "__main__":
    unittest.main()
