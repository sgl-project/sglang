"""Scalar matcher failures are local to one row until the commit decision."""

from unittest.mock import patch

import torch
import xgrammar as xgr

from sglang.srt.constrained import xgrammar_backend as backend
from sglang.srt.constrained.base_grammar_backend import GrammarRow
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMatcherBudget(CustomTestCase):
    def setUp(self):
        vocab = xgr.TokenizerInfo(["x", "o", "k", "ok", "<end>"], stop_token_ids=[4])
        ctx = xgr.GrammarCompiler(vocab, max_threads=1).compile_grammar('root ::= "ok"')
        self.grammar = backend.XGrammarGrammar(xgr.GrammarMatcher(ctx), 5, ctx, None)

    def test_partial_mask_and_matcher_are_discarded(self):
        g = self.grammar
        if not g.supports_work_limit:
            self.skipTest("Requires the limited scalar matcher API")
        g.work_groups = ()
        neighbor = g.copy()
        mask = torch.full((2, 1), -1, dtype=torch.int32)
        with patch.object(backend, "_MATCHER_WORK_LIMIT", 1), patch.object(
            backend, "XGRAMMAR_BATCH_MIN_SIZE", 1
        ):
            g.batch_matcher = xgr.BatchGrammarMatcher(1)
            g.fill_vocab_mask_batched([GrammarRow(0, g), GrammarRow(1, neighbor)], mask)
        self.assertEqual(mask[0].item(), 1)
        self.assertEqual(mask[1].item() & 31, 10)
        self.assertTrue(g.is_terminated())
        g.accept_token(0)
        self.assertEqual(g.accepted_tokens, [])
        self.assertTrue(neighbor.try_accept_tokens([1, 2]))

    def test_accept_exhaustion_is_terminal(self):
        if not self.grammar.supports_work_limit:
            self.skipTest("Requires the limited scalar matcher API")
        self.grammar.work_groups = ()
        with patch.object(backend, "_MATCHER_WORK_LIMIT", 1):
            self.grammar.accept_token(3)
        self.assertTrue(self.grammar.work_exhausted)
        self.assertFalse(self.grammar.try_accept_tokens([3]))
        self.assertEqual(self.grammar.accepted_tokens, [])
