"""HeldRoutesStore: which of a session's rows the next turn may reuse, and when the
store gives its pins on them back."""

import unittest

import torch

from sglang.srt.state_capturer.base import PinnableHostCache
from sglang.srt.state_capturer.routed_experts_store import (
    HeldRoutesStore,
    unforced_recompute_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

NUM_SLOTS = 64


class TestHeldRoutesStore(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.cache = PinnableHostCache(
            num_tokens=NUM_SLOTS,
            num_spare_rows=NUM_SLOTS,
            num_layers=2,
            topk_size=3,
            name="test",
            device="cpu",
        )
        # A GPU host registers the buffer's pages until destroy().
        self.addCleanup(self.cache.destroy)
        self.store = HeldRoutesStore(max_tokens=16, host_cache=self.cache)

    def _commit(self, key, tokens, slots, admission=None):
        """Commit the rows at `slots` for `tokens`, pinned for the store."""
        admission = admission or self.store.admit(key, token_ids=tokens, force_len=0)
        row_ids = self.cache.pin(torch.tensor(slots))
        return self.store.commit(
            key, token_ids=tokens, row_ids=row_ids, admission=admission
        )

    def _held(self, key, tokens, force_len):
        return self.store.admit(key, token_ids=tokens, force_len=force_len).row_ids

    def test_unknown_key_holds_nothing(self):
        self.assertEqual(len(self._held("s", [1, 2, 3], force_len=2)), 0)

    def test_next_turn_gets_the_rows_below_its_force_length(self):
        self.assertTrue(self._commit("s", [1, 2, 3, 4, 5], [10, 11, 12, 13]))
        held = self._held("s", [1, 2, 3, 4, 5, 6, 7], force_len=4)
        self.assertEqual(held.tolist(), [10, 11, 12, 13])
        self.assertEqual(
            self._held("s", [1, 2, 3, 4, 5], force_len=2).tolist(), [10, 11]
        )

    def test_rows_hold_only_while_the_tokens_before_them_match(self):
        self._commit("s", [1, 2, 3, 4, 5], [10, 11, 12, 13])
        self.assertEqual(
            self._held("s", [1, 2, 9, 4, 5], force_len=4).tolist(), [10, 11]
        )
        self.assertEqual(len(self._held("s", [9, 2, 3, 4, 5], force_len=4)), 0)

    def test_commit_replaces_the_key_and_unpins_its_old_rows(self):
        self._commit("s", [1, 2, 3], [10, 11])
        self._commit("s", [1, 2, 3, 4], [20, 21, 22])
        self.assertEqual(
            self._held("s", [1, 2, 3, 4], force_len=3).tolist(), [20, 21, 22]
        )
        self.assertEqual(self.cache.num_pinned_rows, 3)

    def test_commit_after_the_key_changed_drops_its_rows(self):
        """A retried turn's abandoned attempt must not overwrite the kept one."""
        stale = self.store.admit("s", token_ids=[1, 2, 3], force_len=0)
        self._commit("s", [1, 2, 3], [10, 11])
        self.assertFalse(self._commit("s", [1, 2, 3, 4], [20, 21, 22], admission=stale))
        self.assertEqual(len(self._held("s", [1, 2, 3], force_len=2)), 0)
        self.assertEqual(self.cache.num_pinned_rows, 0)

    def test_least_recently_used_keys_are_evicted_and_unpinned(self):
        self._commit("a", list(range(9)), list(range(0, 8)))
        self._commit("b", list(range(9)), list(range(8, 16)))
        self._held("a", list(range(9)), force_len=8)
        self._commit("c", list(range(5)), list(range(16, 20)))
        self.assertEqual(len(self._held("b", list(range(9)), force_len=8)), 0)
        self.assertEqual(len(self._held("a", list(range(9)), force_len=8)), 8)
        self.assertEqual(self.cache.num_pinned_rows, 12)

    def test_an_evicted_key_running_request_can_still_commit(self):
        admission = self.store.admit("a", token_ids=[1, 2], force_len=0)
        self._commit("b", list(range(17)), list(range(0, 16)))
        self.assertTrue(self._commit("a", [1, 2, 3], [20, 21], admission=admission))

    def test_rows_beyond_the_capacity_are_not_kept(self):
        self.assertTrue(self._commit("s", list(range(18)), list(range(17))))
        self.assertEqual(len(self._held("s", list(range(18)), force_len=17)), 0)
        self.assertEqual(self.cache.num_pinned_rows, 0)

    def test_commit_needs_one_row_per_token_but_the_last(self):
        admission = self.store.admit("s", token_ids=[1, 2, 3], force_len=0)
        with self.assertRaisesRegex(ValueError, "1 rows for 3 tokens"):
            self.store.commit(
                "s",
                token_ids=[1, 2, 3],
                row_ids=torch.tensor([10], dtype=torch.int32),
                admission=admission,
            )

    def test_unforced_recompute_tokens(self):
        count = unforced_recompute_tokens
        self.assertEqual(count(prefix_len=0, extend_len=8, held_end=5, force_len=5), 0)
        self.assertEqual(count(prefix_len=0, extend_len=8, held_end=3, force_len=5), 2)
        self.assertEqual(count(prefix_len=4, extend_len=8, held_end=3, force_len=5), 1)


if __name__ == "__main__":
    unittest.main()
