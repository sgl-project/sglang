"""Unit tests for speculative verify grammar bitmask pooling and cached linear-chain links."""

from __future__ import annotations

import unittest
from typing import Optional

import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.sampling.grammar_mask import (
    _SPEC_VOCAB_MASK_POOL,
    _generate_token_bitmask,
    build_verify_grammar_mask,
    traverse_tree,
)
from sglang.srt.sampling.host_verify_tree import (
    _LINEAR_CHAIN_LINKS_CACHE,
    HostVerifyTree,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ToyTransitionGrammar(BaseGrammarObject):
    """Deterministic finite-state packed-bitmask grammar for tree traversal tests."""

    alloc_calls: int = 0

    def __init__(
        self,
        transitions: dict[tuple[int, ...], set[int]],
        terminal_prefixes: set[tuple[int, ...]] | None = None,
    ) -> None:
        super().__init__()
        self.transitions = transitions
        self.terminal_prefixes = terminal_prefixes or set()
        self.history: list[int] = []

    def accept_token(self, token: int) -> None:
        allowed = self.transitions.get(tuple(self.history), set())
        if token not in allowed:
            raise ValueError(f"Unexpected token {token} at state {self.history}")
        self.history.append(int(token))

    def rollback(self, k: int) -> None:
        if k == 1 and self.history:
            self.history.pop()
        elif k > 0:
            del self.history[-k:]

    def is_terminated(self) -> bool:
        return tuple(self.history) in self.terminal_prefixes

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        type(self).alloc_calls += 1
        width = (vocab_size + 31) // 32
        return torch.full((batch_size, width), -1, dtype=torch.int32)

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        vocab_mask.fill_(-1)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        vocab_mask[idx].fill_(0)
        for tok in self.transitions.get(tuple(self.history), set()):
            word = tok >> 5
            bit = tok & 31
            vocab_mask[idx, word] = int(vocab_mask[idx, word].item()) | (1 << bit)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        pass


class TestSpecGrammarBitmaskPool(CustomTestCase):
    def setUp(self) -> None:
        _SPEC_VOCAB_MASK_POOL.clear()
        _LINEAR_CHAIN_LINKS_CACHE.clear()
        _ToyTransitionGrammar.alloc_calls = 0

    def test_traverse_tree_branching_and_rejection_parity(self) -> None:
        transitions = {
            (): {5, 64},
            (5,): {37},
        }
        grammar = _ToyTransitionGrammar(
            transitions=transitions,
            terminal_prefixes={(5, 37)},
        )
        next_tok = torch.tensor([1, 2, -1, 4, -1, -1, -1], dtype=torch.int64)
        next_sib = torch.tensor([-1, 3, -1, 5, -1, 6, -1], dtype=torch.int64)
        draft_ids = torch.tensor([10, 5, 37, 99, 5, 130, -1], dtype=torch.int64)
        mask = grammar.allocate_vocab_mask(vocab_size=128, batch_size=7, device="cpu")

        traverse_tree(
            next_tok,
            next_sib,
            draft_ids,
            grammar,
            mask,
            vocab_size=128,
        )

        self.assertEqual(grammar.history, [])
        self.assertEqual(int(mask[0, 0].item()), 1 << 5)
        self.assertEqual(int(mask[0, 2].item()), 1 << 0)
        self.assertEqual(int(mask[1, 1].item()), 1 << (37 - 32))
        self.assertEqual(int(mask[1, 0].item()), 0)
        for untouched_row in (2, 3, 4, 5, 6):
            self.assertTrue(torch.all(mask[untouched_row] == -1))

    def test_from_block_caches_link_tensors_and_grows_cleanly(self) -> None:
        ids_small = torch.arange(24, dtype=torch.int64).reshape(4, 6)
        t1 = HostVerifyTree.from_block(ids_small)
        nt1, ns1, host1 = t1.resolve()
        self.assertEqual(nt1.shape, (4, 6))
        self.assertEqual(ns1.shape, (4, 6))
        self.assertTrue(torch.equal(nt1[0], torch.tensor([1, 2, 3, 4, 5, -1])))
        self.assertTrue(torch.all(ns1 == -1))
        self.assertTrue(torch.equal(host1, ids_small))

        ids_med = torch.arange(48, dtype=torch.int64).reshape(8, 6)
        t2 = HostVerifyTree.from_block(ids_med)
        nt2, _, _ = t2.resolve()
        self.assertEqual(nt1.data_ptr(), nt2.data_ptr())

        ids_large = torch.arange(120 * 6, dtype=torch.int64).reshape(120, 6)
        t3 = HostVerifyTree.from_block(ids_large)
        nt3, ns3, _ = t3.resolve()
        self.assertEqual(nt3.shape, (120, 6))
        self.assertTrue(torch.all(ns3 == -1))
        self.assertTrue(torch.equal(nt3[119], torch.tensor([1, 2, 3, 4, 5, -1])))

    def test_from_block_keeps_links_on_cpu_under_non_cpu_default_device(self) -> None:
        ids_cpu = torch.arange(20, dtype=torch.int64, device="cpu").reshape(4, 5)
        with torch.device("meta"):
            tree = HostVerifyTree.from_block(ids_cpu)
        nt, ns, host_ids = tree.resolve()
        self.assertEqual(nt.device.type, "cpu")
        self.assertEqual(ns.device.type, "cpu")
        self.assertEqual(host_ids.device.type, "cpu")
        self.assertEqual(nt[0].tolist(), [1, 2, 3, 4, -1])
        self.assertEqual(ns[0].tolist(), [-1, -1, -1, -1, -1])

    def test_build_verify_grammar_mask_reuses_pool_and_resets_dirty_rows(self) -> None:
        vocab_size = 256
        chain_len = 6
        transitions = {
            (): {7, 42},
            (7,): {19},
            (7, 19): {88},
        }

        saved_masks: list[torch.Tensor] = []
        for step in range(12):
            bs = 8 if step < 8 else 20
            grammar_req_idx = step % bs
            grammars: list[Optional[BaseGrammarObject]] = [None] * bs
            grammars[grammar_req_idx] = _ToyTransitionGrammar(transitions=transitions)

            verify_ids = torch.full((bs, chain_len), 99, dtype=torch.int64)
            verify_ids[grammar_req_idx] = torch.tensor(
                [1, 7, 19, 123, 88, 5], dtype=torch.int64
            )
            tree = HostVerifyTree.from_block(verify_ids)

            gmask = build_verify_grammar_mask(
                grammars=grammars,
                tree=tree,
                vocab_size=vocab_size,
                device="cpu",
            )
            self.assertIsNotNone(gmask)

            ref_grammars: list[Optional[BaseGrammarObject]] = [None] * bs
            ref_grammars[grammar_req_idx] = _ToyTransitionGrammar(
                transitions=transitions
            )
            saved_allocs = _ToyTransitionGrammar.alloc_calls
            ref_mask, _ = _generate_token_bitmask(
                ref_grammars,
                *HostVerifyTree.from_block(verify_ids).resolve(),
                vocab_size,
            )
            _ToyTransitionGrammar.alloc_calls = saved_allocs

            assert gmask is not None and ref_mask is not None
            self.assertTrue(
                torch.equal(gmask.vocab_mask, ref_mask),
                f"Mask mismatch at step={step}, grammar_req_idx={grammar_req_idx}",
            )
            saved_masks.append(gmask.vocab_mask)

        self.assertLessEqual(
            _ToyTransitionGrammar.alloc_calls, _SPEC_VOCAB_MASK_POOL.NUM_SLOTS
        )
        self.assertEqual(saved_masks[0].shape[0], 8 * chain_len)
        self.assertTrue(torch.all(saved_masks[0][6:] == -1))


if __name__ == "__main__":
    unittest.main()
