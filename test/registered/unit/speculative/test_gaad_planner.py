"""CPU tests for a single GaaD draft with real XGrammar matchers."""

import unittest
from unittest.mock import Mock, patch

from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from sglang.srt.speculative.gaad_planner import plan_grammar_draft
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# Byte tokens have their byte values as IDs. "ab" can also be one token.
EOS = 127
AB = 256
PQX = 257
SLASH_C, ALL, SLASH_CAL = 258, 259, 260
VOCAB = [bytes([i]) for i in range(256)] + [b"ab", b"pqx", b"/c", b"all", b"/cal"]


requires_token_jumps = unittest.skipUnless(
    hasattr(GrammarMatcher, "find_jump_forward_tokens"),
    "requires XGrammar token-level jumps",
)


def plan(matcher, draft=(), *, width=16, remaining=32, vocab_size=len(VOCAB)):
    return plan_grammar_draft(
        matcher=matcher,
        draft_tokens=draft,
        vocab_size=vocab_size,
        max_draft_tokens=width,
        remaining_tokens=remaining,
    )


class TestGrammarDraft(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = GrammarCompiler(
            TokenizerInfo(VOCAB, stop_token_ids=EOS), max_threads=1
        )

    def matcher(self, regex):
        return GrammarMatcher(self.compiler.compile_regex(regex))

    def test_matcher_without_token_jumps(self):
        matcher = self.matcher("a[xy]cd")
        legacy = Mock(spec_set=["is_terminated", "fork"], wraps=matcher)

        self.assertEqual(plan(legacy).token_ids, ())
        legacy.fork.assert_not_called()

        # Keep only the grammar-valid model prefix, without filling in "d".
        draft = plan(legacy, b"axc!")
        self.assertEqual(draft.token_ids, tuple(b"axc"))
        self.assertEqual(draft.from_grammar, (False,) * 3)
        self.assertEqual(plan(legacy, b"aycd", remaining=3).token_ids, tuple(b"ay"))
        self.assertTrue(matcher.accept_token(ord("a")))

    @requires_token_jumps
    def test_json_uses_committed_prefix_and_respects_whitespace(self):
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
            "required": ["city", "unit"],
            "additionalProperties": False,
        }
        for whitespace, expected in [(False, b',"unit":"'), (True, b"")]:
            with self.subTest(any_whitespace=whitespace):
                ctx = self.compiler.compile_json_schema(
                    schema, any_whitespace=whitespace, separators=(",", ":")
                )
                matcher = GrammarMatcher(ctx)
                for token in '{"city":"北京"'.encode():
                    self.assertTrue(matcher.accept_token(token))

                draft = plan(matcher)
                self.assertEqual(draft.token_ids, tuple(expected))
                self.assertEqual(draft.from_grammar, (True,) * len(expected))
                self.assertEqual(plan(matcher), draft)
                self.assertTrue(matcher.accept_token(ord(",")))

    @requires_token_jumps
    def test_committed_prefix_ends_inside_utf8_character(self):
        matcher = self.matcher("北京")
        encoded = "北京".encode()
        self.assertTrue(matcher.accept_token(encoded[0]))
        self.assertEqual(plan(matcher).token_ids, tuple(encoded[1:]))

    @requires_token_jumps
    def test_standalone_planning_does_not_copy_matcher_history(self):
        for regex, expected, first in [("[xy]", b"", "x"), ("cdef", b"cd", "c")]:
            with self.subTest(regex=regex):
                matcher = self.matcher(regex)
                with patch.object(matcher, "fork", wraps=matcher.fork) as fork:
                    draft = plan(matcher, width=2)
                self.assertEqual(draft.token_ids, tuple(expected))
                fork.assert_not_called()
                self.assertTrue(matcher.accept_token(ord(first)))

    @requires_token_jumps
    def test_extend_after_model_choice(self):
        matcher = self.matcher("[xy]cd[zw]")
        self.assertEqual(plan(matcher).token_ids, ())
        draft = plan(matcher, b"x")
        self.assertEqual(draft.token_ids, tuple(b"xcd"))
        self.assertEqual(draft.from_grammar, (False, True, True))

    def test_valid_model_draft_keeps_provenance(self):
        for regex, model in [("[xy]cd[zw]", b"xcdz"), ("cpqxd[xy]", b"cpqxdy")]:
            with self.subTest(regex=regex):
                # The model can spell "pqx" even when the merged token is out of range.
                draft = plan(self.matcher(regex), model, vocab_size=PQX)
                self.assertEqual(draft.token_ids, tuple(model))
                self.assertEqual(draft.from_grammar, (False,) * len(model))

    @requires_token_jumps
    def test_rejection_replaces_only_the_invalid_suffix(self):
        matcher = self.matcher("[xy]cd[zw]")
        # z is legal after xcd, but the drafter predicted it after xce.
        for invalid in (ord("e"), EOS, -1, len(VOCAB)):
            with self.subTest(invalid=invalid):
                draft = plan(matcher, [ord("x"), ord("c"), invalid, ord("z")])
                self.assertEqual(draft.token_ids, tuple(b"xcd"))
                self.assertEqual(draft.from_grammar, (False, False, True))
        self.assertTrue(matcher.accept_token(ord("y")))

    @requires_token_jumps
    def test_model_split_preserves_the_following_choice(self):
        matcher = self.matcher("tools/call[xy]")
        for token in b"tools":
            self.assertTrue(matcher.accept_token(token))

        # XGrammar jumps to "/cal" + "l". The model's "/c" + "all"
        # is also valid, so its prediction for the next choice still applies.
        standalone = plan(matcher)
        self.assertEqual(standalone.token_ids, (SLASH_CAL, ord("l")))
        model = (SLASH_C, ALL, ord("x"))
        draft = plan(matcher, model)
        self.assertEqual(draft.token_ids, model)
        self.assertEqual(draft.from_grammar, (False,) * 3)
        self.assertEqual(plan(matcher), standalone)

    @requires_token_jumps
    def test_jump_starts_at_model_token_boundary(self):
        matcher = self.matcher("ab[xy]")
        self.assertEqual(plan(matcher).token_ids, (AB,))
        draft = plan(matcher, b"a")
        self.assertEqual(draft.token_ids, tuple(b"ab"))
        self.assertEqual(draft.from_grammar, (False, True))

    def test_token_crossing_forced_boundary(self):
        matcher = self.matcher("p[qr]x")
        # A longer vocabulary token can include the choice. Do not force "p".
        self.assertEqual(plan(matcher).token_ids, ())
        draft = plan(matcher, [PQX])
        self.assertEqual(draft.token_ids, (PQX,))
        self.assertEqual(draft.from_grammar, (False,))

    def test_invalid_model_token_stops_at_valid_prefix(self):
        matcher = self.matcher("[xy][zw]")
        for invalid in (ord("!"), EOS, -1, len(VOCAB)):
            with self.subTest(invalid=invalid):
                draft = plan(matcher, [ord("x"), invalid, ord("z")])
                self.assertEqual(draft.token_ids, (ord("x"),))

    @requires_token_jumps
    def test_model_vocabulary_bound(self):
        matcher = self.matcher("aab[xy]")
        self.assertEqual(plan(matcher, vocab_size=AB).token_ids, (ord("a"),))

    @requires_token_jumps
    def test_out_of_vocab_jump_after_model_prefix(self):
        matcher = self.matcher("cpqxd[xy]")
        # After "c", the jump starts with the out-of-vocabulary token "pqx".
        for source, origin in [(b"!pqxdy", True), (b"c!qxdy", False), (b"c", False)]:
            with self.subTest(source=source):
                draft = plan(matcher, source, vocab_size=PQX)
                self.assertEqual(draft.token_ids, (ord("c"),))
                self.assertEqual(draft.from_grammar, (origin,))

        # After the model supplies "p", the remaining jump fits the vocabulary.
        short = plan(matcher, b"cp", vocab_size=PQX)
        self.assertEqual(short.token_ids, tuple(b"cpqxd"))
        self.assertEqual(short.from_grammar, (False, False, True, True, True))

    @requires_token_jumps
    def test_full_model_budget_skips_jump(self):
        matcher = self.matcher("ab[xy]")
        with patch.object(GrammarMatcher, "find_jump_forward_tokens") as jump:
            for width, remaining, expected in [(1, 8, b"a"), (4, 3, b"ab")]:
                with self.subTest(width=width, remaining=remaining):
                    draft = plan(matcher, b"abx", width=width, remaining=remaining)
                    self.assertEqual(draft.token_ids, tuple(expected))
                    self.assertEqual(draft.from_grammar, (False,) * len(expected))
            jump.assert_not_called()

    @requires_token_jumps
    def test_budget_reserves_target_token(self):
        matcher = self.matcher("[xy]cde")
        for width, remaining, expected in [
            (0, 8, b""),
            (4, 0, b""),
            (4, 1, b""),
            (4, 2, b"x"),
            (2, 8, b"xc"),
            (4, 4, b"xcd"),
            (4, 5, b"xcde"),
        ]:
            with self.subTest(width=width, remaining=remaining):
                draft = plan(matcher, b"x", width=width, remaining=remaining)
                self.assertEqual(draft.token_ids, tuple(expected))
                self.assertEqual(len(draft.from_grammar), len(expected))

    def test_stop_token_ends_draft_without_terminating_live_matcher(self):
        matcher = self.matcher("x")
        self.assertTrue(matcher.accept_token(ord("x")))
        self.assertEqual(plan(matcher, [EOS, ord("y")]).token_ids, (EOS,))
        self.assertTrue(matcher.accept_token(EOS))
        self.assertEqual(plan(matcher, [EOS]).token_ids, ())


if __name__ == "__main__":
    unittest.main()
