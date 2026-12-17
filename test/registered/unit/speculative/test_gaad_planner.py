"""CPU tests for a single GaaD draft with real XGrammar matchers."""

import unittest
from unittest.mock import patch

from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from sglang.srt.speculative import gaad_planner
from sglang.srt.speculative.gaad_planner import GrammarDraft
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# Byte tokens have their byte values as IDs.
EOS = 127
EXTRA = [b'{"', b"pqx", b"/c", b"all", b"/cal", b"<tool_call>"]
VOCAB = [bytes([i]) for i in range(256)] + EXTRA
MERGED_OPEN, PQX, SLASH_C, ALL, SLASH_CAL, TOOL_CALL = range(256, len(VOCAB))

requires_token_jumps = unittest.skipUnless(
    hasattr(GrammarMatcher, "find_jump_forward_tokens"),
    "requires XGrammar token-level jumps",
)


def plan(matcher, draft=(), *, width=16, remaining=32, target_vocab_size=len(VOCAB)):
    return gaad_planner.plan_grammar_draft(
        matcher=matcher,
        draft_tokens=draft,
        target_vocab_size=target_vocab_size,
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

    def structural_matcher(self, fmt):
        tag = {"type": "structural_tag", "format": fmt}
        return GrammarMatcher(self.compiler.compile_structural_tag(tag))

    @patch.object(gaad_planner, "_XGRAMMAR_SUPPORTS_TOKEN_JUMPS", False)
    def test_without_token_jumps(self):
        matcher = self.matcher("a[xy]cd")
        self.assertEqual(plan(matcher), GrammarDraft((), 0))
        self.assertEqual(plan(matcher, b"axc!"), GrammarDraft(tuple(b"axc"), 3))

    @requires_token_jumps
    def test_standalone_json_whitespace(self):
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
                self.assertTrue(matcher.accept_string('{"city":"北京"'))
                with patch.object(matcher, "fork") as fork:
                    self.assertEqual(plan(matcher), GrammarDraft(tuple(expected), 0))
                    fork.assert_not_called()
                self.assertTrue(matcher.accept_token(ord(",")))

    @requires_token_jumps
    def test_committed_prefix_ends_inside_utf8_character(self):
        matcher = self.matcher("北京")
        encoded = "北京".encode()
        self.assertTrue(matcher.accept_token(encoded[0]))
        self.assertEqual(plan(matcher).tokens, tuple(encoded[1:]))

    @requires_token_jumps
    def test_free_text_before_structural_tag(self):
        tag = {
            "type": "tag",
            "begin": "<call>",
            "content": {"type": "const_string", "value": "city"},
            "end": "</call>",
        }
        matcher = self.structural_matcher(
            {"type": "triggered_tags", "triggers": ["<call>"], "tags": [tag]}
        )
        self.assertTrue(matcher.accept_string("Let me check. "))
        self.assertEqual(plan(matcher).tokens, ())
        self.assertEqual(plan(matcher, b"hi"), GrammarDraft(tuple(b"hi"), 2))
        self.assertTrue(matcher.accept_string("<call>"))
        self.assertEqual(plan(matcher, width=4).tokens, tuple(b"city"))

    @requires_token_jumps
    def test_model_supplies_explicit_token_before_jump(self):
        elements = [
            {"type": "token", "token": TOOL_CALL},
            {"type": "const_string", "value": "city"},
        ]
        matcher = self.structural_matcher({"type": "sequence", "elements": elements})
        # XGrammar 0.2.9 stops at TokenFormat. Update the standalone expectation
        # when XGrammar can jump over explicit tokens.
        self.assertEqual(plan(matcher).tokens, ())
        draft = plan(matcher, [TOOL_CALL], remaining=4)
        self.assertEqual(draft, GrammarDraft((TOOL_CALL, *b"ci"), 1))

    @requires_token_jumps
    def test_model_split_preserves_the_following_choice(self):
        """Retokenizing tools/call used to discard the model's next prediction."""
        matcher = self.matcher("tools/call[xy]")
        self.assertTrue(matcher.accept_string("tools"))
        self.assertEqual(plan(matcher).tokens, (SLASH_CAL, ord("l")))
        model = (SLASH_C, ALL, ord("x"))
        self.assertEqual(plan(matcher, model), GrammarDraft(model, 3))

    @requires_token_jumps
    def test_pruned_drafter_keeps_valid_prefix(self):
        matcher = self.matcher(r'\{"[xy]')
        # A pruned drafter may fall back to '{'. Verification rejects that
        # valid prefix when the target predicts '{"' as a single token.
        self.assertEqual(plan(matcher).tokens, (MERGED_OPEN,))
        self.assertEqual(plan(matcher, b"{"), GrammarDraft(tuple(b'{"'), 1))

    def test_token_crossing_forced_boundary(self):
        matcher = self.matcher("p[qr]x")
        # The model can cover the choice in a single token.
        self.assertEqual(plan(matcher).tokens, ())
        self.assertEqual(plan(matcher, [PQX]), GrammarDraft((PQX,), 1))

    @requires_token_jumps
    def test_rejection_drops_predictions_after_the_invalid_token(self):
        matcher = self.matcher("[xy]cd[zw]")
        # z is legal after xcd, but the drafter predicted it after another prefix.
        for invalid in (ord("e"), EOS, -1, len(VOCAB)):
            with self.subTest(invalid=invalid):
                model = [ord("x"), ord("c"), invalid, ord("z")]
                self.assertEqual(plan(matcher, model), GrammarDraft(tuple(b"xcd"), 2))
        self.assertTrue(matcher.accept_token(ord("y")))

    @requires_token_jumps
    def test_target_vocabulary_bounds_both_sources(self):
        matcher = self.matcher("cpqxd[xy]")
        # The matcher knows "pqx", but the target vocabulary ends before it.
        draft = plan(matcher, target_vocab_size=PQX)
        self.assertEqual(draft, GrammarDraft((ord("c"),), 0))
        model = [ord("c"), PQX, ord("d")]
        draft = plan(matcher, model, target_vocab_size=PQX)
        self.assertEqual(draft, GrammarDraft((ord("c"),), 1))
        draft = plan(matcher, b"cp", target_vocab_size=PQX)
        self.assertEqual(draft, GrammarDraft(tuple(b"cpqxd"), 2))

    def test_budget_reserves_bonus_token(self):
        matcher = self.matcher("[xy]cde")
        with patch.object(
            GrammarMatcher, "find_jump_forward_tokens", create=True
        ) as jump:
            self.assertEqual(plan(matcher, b"xc", remaining=1).tokens, ())
            self.assertEqual(plan(matcher, b"xc", remaining=2).tokens, (ord("x"),))
            self.assertEqual(plan(matcher, b"xc", width=0).tokens, ())
            self.assertEqual(plan(matcher, b"xcd", width=2).tokens, tuple(b"xc"))
            jump.assert_not_called()

    def test_stop_token_ends_draft_without_terminating_live_matcher(self):
        matcher = self.matcher("x")
        self.assertTrue(matcher.accept_token(ord("x")))
        self.assertEqual(plan(matcher, [EOS, ord("y")]), GrammarDraft((EOS,), 1))
        self.assertTrue(matcher.accept_token(EOS))
        self.assertEqual(plan(matcher, [EOS]).tokens, ())


if __name__ == "__main__":
    unittest.main()
