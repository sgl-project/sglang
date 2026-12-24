"""A grammar that is too slow to match must be refused before it reaches the scheduler,
or flagged for abort when its output reaches the slow part."""

import json
import unittest
from types import SimpleNamespace

from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# Runs of one letter in every length, as real vocabularies have.
_VOCAB = ["<eos>"] + [chr(c) for c in range(32, 127)] + ["a" * n for n in range(2, 33)]
NESTED = "^((a{1,%d}){1,%d}){1,%d}$"
COSTLY = NESTED % (50, 50, 50)
# The trial at compile time ends inside the prefix.
COSTLY_BEHIND_PREFIX = "^x{500}" + COSTLY[1:]


def _schema(pattern):
    return {
        "type": "object",
        "properties": {
            "note": {"type": "string"},
            "a": {"type": "string", "pattern": pattern},
        },
        "required": ["note", "a"],
    }


class TestXGrammarCostLimit(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        info = TokenizerInfo(_VOCAB, stop_token_ids=[0])
        tokenizer = SimpleNamespace(init_xgrammar=lambda: (info, None))
        cls.backend = XGrammarGrammarBackend(tokenizer, len(_VOCAB))

    @classmethod
    def tearDownClass(cls):
        cls.backend.executor.shutdown()

    def _compile(self, key_type, spec):
        return self.backend._init_value_dispatch((key_type, spec), False)

    def assertRefused(self, grammar):
        self.assertIsInstance(grammar, InvalidGrammarObject)
        self.assertIn("too expensive", grammar.error_message)
        self.assertNotIn("/", grammar.error_message)

    def test_costly_pattern_is_refused_in_schema_and_tool_parameters(self):
        """A triply nested bounded repeat compiled in milliseconds, then each decode
        step of the request took seconds and stalled every other request."""
        tool = {
            "type": "tag",
            "begin": "<tool>",
            "content": {"type": "json_schema", "json_schema": _schema(COSTLY)},
            "end": "</tool>",
        }
        self.assertRefused(self._compile("json", json.dumps(_schema(COSTLY))))
        self.assertRefused(
            self._compile(
                "structural_tag",
                json.dumps({"type": "structural_tag", "format": tool}),
            )
        )

    def test_affordable_patterns_still_compile(self):
        for pattern in (
            NESTED % (20, 20, 20),
            r"^[^\n\r]{1,100000}$",
            # Large counts are fine when a delimiter fixes where each item ends.
            r"^(- [^\n]{0,1000}\n){1,50}$",
        ):
            with self.subTest(pattern):
                grammar = self._compile("json", json.dumps(_schema(pattern)))
                self.assertIsInstance(grammar, XGrammarGrammar)
                # The trial ran on a matcher of its own.
                self.assertEqual(grammar.accepted_tokens, [])

    def _generate(self, grammar, text, piece, max_pieces):
        """Feed `text`, then `piece` until the grammar is flagged, as decode steps do."""
        mask = grammar.allocate_vocab_mask(len(_VOCAB), 1, "cpu")
        tokens = [_VOCAB.index(char) for char in text]
        for token in tokens + [_VOCAB.index(piece)] * max_pieces:
            if grammar.error:
                break
            grammar.fill_vocab_mask(mask, 0)
            grammar.accept_token(token)

    def test_costly_part_behind_a_long_prefix_is_flagged_when_reached(self):
        """The same pattern after 500 other characters passed the trial, and the
        request stalled the server once its output got to the nested part."""
        grammar = self._compile("json", json.dumps(_schema(COSTLY_BEHIND_PREFIX)))
        self.assertIsInstance(grammar, XGrammarGrammar)
        self._generate(grammar, '{"note": "", "a": "' + "x" * 500, "a" * 8, 300)
        self.assertIn("too expensive", grammar.error)
        self.assertNotIn("/", grammar.error)

        # A long plain string has one slow call on the way, and is not flagged.
        affordable = self._compile("json", '{"type": "string", "maxLength": 50000}')
        self._generate(affordable, '"', "a" * 8, 6100)
        self.assertEqual(len(affordable.accepted_tokens), 6101)
        self.assertIsNone(affordable.error)


if __name__ == "__main__":
    unittest.main()
