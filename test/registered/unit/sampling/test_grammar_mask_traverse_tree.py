"""Grammar-mask tree traversal: Python int args, branch pruning, DFS order, and cleanup."""

import gc
import unittest
import weakref

import torch

from sglang.srt.sampling.grammar_mask import traverse_tree
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class _FakeGrammar:
    """In-memory grammar double that enforces Python int args (xgrammar rejects
    0-d tensors) and records accept/fill/rollback history."""

    def __init__(
        self,
        *,
        rejected_token=None,
        fail_fill_idx=None,
        clear_bit=None,
        fail_rollback_token=None,
        write_mode="sentinel",
    ):
        self.path = [40]
        self.events = []
        self.fill_paths = {}
        self.accept_attempts = []
        self.rollback_count = 0
        self.rejected_token = rejected_token
        self.fail_fill_idx = fail_fill_idx
        self.clear_bit = clear_bit
        self.fail_rollback_token = fail_rollback_token
        self.write_mode = write_mode

    def accept_token(self, token):
        if type(token) is not int:
            raise TypeError(f"accept_token got non-int: {token!r}")
        self.accept_attempts.append(token)
        if token == self.rejected_token:
            raise ValueError(f"token rejected: {token}")
        self.events.append(("accept", token))
        self.path.append(token)

    def rollback(self, count):
        if count != 1:
            raise AssertionError(f"unexpected rollback count: {count}")
        assert len(self.path) > 1
        token = self.path.pop()
        self.rollback_count += 1
        self.events.append(("rollback", token))
        if token == self.fail_rollback_token:
            raise RuntimeError(f"rollback failure at {token}")

    def is_terminated(self):
        return False

    def fill_vocab_mask(self, mask, idx):
        if type(idx) is not int:
            raise TypeError(f"fill_vocab_mask got non-int idx: {idx!r}")
        self.events.append(("fill", idx))
        self.fill_paths[idx] = tuple(self.path)
        if idx == self.fail_fill_idx:
            raise RuntimeError(f"mask failure at {idx}")
        if self.write_mode == "depth_bit":
            mask[idx].fill_(-1)
            mask[idx, 0] &= ~(1 << len(self.path))
        elif self.write_mode == "sentinel":
            if self.clear_bit is not None and idx == self.clear_bit[0]:
                token = self.clear_bit[1]
                mask[idx, token // 32] &= ~(1 << (token % 32))
            mask[idx, -1] = 100 + idx


def _branching_tree():
    # Node 1 and node 4 are root children. Node 2 and node 3 are node 1's
    # children; node 5 is node 4's child. Draft tokens stay below vocab_size=96.
    next_token = torch.tensor([1, 2, -1, -1, 5, -1])
    next_sibling = torch.tensor([-1, 4, 3, -1, -1, -1])
    draft_tokens = torch.tensor([0, 10, 20, 30, 40, 50])
    mask = torch.full((6, 3), -1, dtype=torch.int32)
    return next_token, next_sibling, draft_tokens, mask


def _traverse_branching_tree(grammar):
    next_token, next_sibling, draft_tokens, mask = _branching_tree()
    traverse_tree(
        next_token,
        next_sibling,
        draft_tokens,
        grammar,
        mask,
        vocab_size=96,
    )
    return mask


class TestTraverseTree(CustomTestCase):
    def test_tree_masks_follow_path_and_restore_state(self):
        cases = (
            (
                [1, 2, 3, -1],
                [-1, -1, -1, -1],
                {0: (40,), 1: (40, 31), 2: (40, 31, 32), 3: (40, 31, 32, 63)},
            ),
            (
                [1, -1, 3, -1],
                [-1, 2, -1, -1],
                {0: (40,), 1: (40, 31), 2: (40, 32), 3: (40, 32, 63)},
            ),
        )
        for next_token, next_sibling, expected_paths in cases:
            with self.subTest(next_token=next_token, next_sibling=next_sibling):
                grammar = _FakeGrammar(write_mode="depth_bit")
                mask = torch.zeros((4, 2), dtype=torch.int32)
                traverse_tree(
                    torch.tensor(next_token),
                    torch.tensor(next_sibling),
                    torch.tensor([40, 31, 32, 63]),
                    grammar,
                    mask,
                    vocab_size=64,
                )
                expected = torch.tensor(
                    [[-1 - (1 << len(expected_paths[i])), -1] for i in range(4)],
                    dtype=torch.int32,
                )
                self.assertTrue(torch.equal(mask, expected))
                self.assertEqual(grammar.fill_paths, expected_paths)
                self.assertEqual(grammar.path, [40])
                self.assertEqual(grammar.rollback_count, 3)

    def test_block_stops_at_grammar_reject(self):
        rnt, rns, draft_tokens = tuple(
            t[0]
            for t in HostVerifyTree.from_block(torch.tensor([[100, 5, 7, 9]])).resolve()
        )
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)
        bitmask[1, 7 // 32] &= ~(1 << (7 % 32))

        grammar = _FakeGrammar(write_mode="noop")
        traverse_tree(rnt, rns, draft_tokens, grammar, bitmask)

        self.assertEqual(grammar.accept_attempts, [5])
        self.assertEqual(sorted(grammar.fill_paths), [0, 1])

    def test_rejection_and_vocab_bounds_prune_without_extra_rollback(self):
        grammar = _FakeGrammar(rejected_token=31, write_mode="depth_bit")
        mask = torch.full((6, 2), 17, dtype=torch.int32)
        traverse_tree(
            torch.tensor([1, 2, -1, -1, -1, -1]),
            torch.tensor([-1, 3, -1, 4, 5, -1]),
            torch.tensor([40, 31, 8, 31, 64, 63]),
            grammar,
            mask,
            vocab_size=64,
        )
        expected = torch.full_like(mask, 17)
        expected[0] = torch.tensor([2147483645, -1])
        expected[5] = torch.tensor([-5, -1])
        self.assertTrue(torch.equal(mask, expected))
        self.assertEqual(grammar.fill_paths, {0: (40,), 5: (40, 63)})
        self.assertEqual(grammar.accept_attempts, [31, 63])
        self.assertEqual(grammar.path, [40])
        self.assertEqual(grammar.rollback_count, 1)

    def test_dfs_order_and_bitmask_writes_are_preserved(self):
        grammar = _FakeGrammar()
        mask = _traverse_branching_tree(grammar)
        self.assertEqual(
            grammar.events,
            [
                ("fill", 0),
                ("accept", 10),
                ("fill", 1),
                ("accept", 20),
                ("fill", 2),
                ("rollback", 20),
                ("accept", 30),
                ("fill", 3),
                ("rollback", 30),
                ("rollback", 10),
                ("accept", 40),
                ("fill", 4),
                ("accept", 50),
                ("fill", 5),
                ("rollback", 50),
                ("rollback", 40),
            ],
        )
        self.assertEqual(grammar.path, [40])
        self.assertTrue(bool((mask[:, :2] == -1).all()))
        self.assertEqual(mask[:, -1].tolist(), [100, 101, 102, 103, 104, 105])

    def test_dynamically_masked_out_draft_is_skipped(self):
        grammar = _FakeGrammar(clear_bit=(1, 30))
        mask = _traverse_branching_tree(grammar)
        self.assertEqual(
            [event for event in grammar.events if event[0] == "accept"],
            [("accept", 10), ("accept", 20), ("accept", 40), ("accept", 50)],
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "fill"],
            [("fill", 0), ("fill", 1), ("fill", 2), ("fill", 4), ("fill", 5)],
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "rollback"],
            [("rollback", 20), ("rollback", 10), ("rollback", 50), ("rollback", 40)],
        )
        self.assertEqual(grammar.path, [40])
        self.assertEqual(int(mask[1, 0] & (1 << 30)), 0)

    def test_exception_rolls_back_every_accepted_ancestor(self):
        grammar = _FakeGrammar(fail_fill_idx=2)
        with self.assertRaisesRegex(RuntimeError, "mask failure at 2"):
            _traverse_branching_tree(grammar)
        self.assertEqual(
            grammar.events,
            [
                ("fill", 0),
                ("accept", 10),
                ("fill", 1),
                ("accept", 20),
                ("fill", 2),
                ("rollback", 20),
                ("rollback", 10),
            ],
        )
        self.assertEqual(grammar.path, [40])

    def test_rollback_failure_does_not_mask_traversal_exception(self):
        grammar = _FakeGrammar(fail_fill_idx=2, fail_rollback_token=20)
        with self.assertLogs("sglang.srt.sampling.grammar_mask", level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "mask failure at 2"):
                _traverse_branching_tree(grammar)
        self.assertIn(
            "Grammar rollback failed during exception cleanup", logs.output[0]
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "rollback"],
            [("rollback", 20), ("rollback", 10)],
        )
        self.assertEqual(grammar.path, [40])

    def test_traversal_releases_grammar_without_cyclic_gc(self):
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            grammar = _FakeGrammar()
            grammar_ref = weakref.ref(grammar)
            _traverse_branching_tree(grammar)
            del grammar
            self.assertIsNone(grammar_ref())

            grammar = _FakeGrammar(fail_fill_idx=2)
            grammar_ref = weakref.ref(grammar)
            try:
                _traverse_branching_tree(grammar)
            except RuntimeError as exc:
                self.assertEqual(str(exc), "mask failure at 2")
            else:
                self.fail("expected mask failure")
            del grammar
            self.assertIsNone(grammar_ref())
        finally:
            if was_enabled:
                gc.enable()


if __name__ == "__main__":
    unittest.main()
