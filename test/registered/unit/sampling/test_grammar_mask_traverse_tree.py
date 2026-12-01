"""traverse_tree hands the grammar Python ints (xgrammar rejects 0-d tensors) and prunes rejected draft tokens."""

import unittest
from unittest.mock import MagicMock

import torch

from sglang.srt.sampling.grammar_mask import traverse_tree
from sglang.srt.speculative.host_verify_tree import HostVerifyTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestTraverseTreePassesIntsToGrammar(unittest.TestCase):
    def _record_grammar(self):
        grammar = MagicMock()
        grammar.is_terminated.return_value = False
        accept_calls = []
        fill_calls = []

        def record_accept(token):
            if isinstance(token, torch.Tensor):
                raise TypeError(f"accept_token got torch.Tensor: {token!r}")
            accept_calls.append(token)

        def record_fill(bitmask, idx):
            if isinstance(idx, torch.Tensor):
                raise TypeError(f"fill_vocab_mask got torch.Tensor idx: {idx!r}")
            fill_calls.append(idx)

        grammar.accept_token.side_effect = record_accept
        grammar.fill_vocab_mask.side_effect = record_fill
        grammar.rollback.return_value = None
        return grammar, accept_calls, fill_calls

    def _chain(self, verify_ids_2d):
        """Row 0 of the links chain-verify algorithms actually feed traverse_tree."""
        links = HostVerifyTree.from_linear_chain(verify_ids_2d).resolve()
        return tuple(t[0] for t in links)

    def test_branching_tree_passes_ints(self):
        retrieve_next_token = torch.tensor([1, -1, 3, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, 2, -1, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([100, 11, 22, 33], dtype=torch.int64)
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)

        grammar, accept_calls, fill_calls = self._record_grammar()
        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        self.assertEqual(set(accept_calls), {11, 22, 33})
        self.assertEqual(set(fill_calls), {0, 1, 2, 3})
        for token in accept_calls:
            self.assertIsInstance(token, int)
        for idx in fill_calls:
            self.assertIsInstance(idx, int)

    def test_linear_chain_stops_at_grammar_reject(self):
        rnt, rns, draft_tokens = self._chain(torch.tensor([[100, 5, 7, 9]]))
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)
        # Disallow token 7 (node 2) in its parent's row.
        bitmask[1, 7 // 32] &= ~(1 << (7 % 32))

        grammar, accept_calls, fill_calls = self._record_grammar()
        traverse_tree(rnt, rns, draft_tokens, grammar, bitmask)

        self.assertEqual(accept_calls, [5])
        self.assertEqual(fill_calls, [0, 1])

    def _rejecting_grammar(self, poison_token):
        """Matcher that rejects one token the parent mask allowed (mask/matcher desync)."""
        grammar = MagicMock()
        grammar.is_terminated.return_value = False
        accept_calls = []
        fill_calls = []

        def record_accept(token):
            accept_calls.append(token)
            if token == poison_token:
                raise ValueError(f"Tokens not accepted: {token}")

        grammar.accept_token.side_effect = record_accept
        grammar.fill_vocab_mask.side_effect = lambda _bitmask, idx: fill_calls.append(
            idx
        )
        grammar.rollback.return_value = None
        return grammar, accept_calls, fill_calls

    def test_grammar_reject_prunes_branch_without_raising(self):
        retrieve_next_token = torch.tensor([1, -1, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, 2, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([100, 11, 22], dtype=torch.int64)
        bitmask = torch.full((3, 4), -1, dtype=torch.int32)

        grammar, accept_calls, fill_calls = self._rejecting_grammar(poison_token=11)
        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        self.assertEqual(accept_calls, [11, 22])
        self.assertEqual(fill_calls, [0, 2])
        self.assertEqual(int(bitmask[0, 11 // 32] & (1 << (11 % 32))), 0)


if __name__ == "__main__":
    unittest.main()
