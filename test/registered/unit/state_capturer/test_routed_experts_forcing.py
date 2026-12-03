"""Routed-experts forcing: which requests are admitted, and that a session's next
turn replays the rows its earlier turns computed after their KV is gone."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.state_capturer import routed_experts_forcing as forcing_mod
from sglang.srt.state_capturer import routed_experts_replay as replay_mod
from sglang.srt.state_capturer.base import PinnableHostCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

NUM_SLOTS, NUM_LAYERS, TOPK = 64, 2, 3


class TestRoutedExpertsForcing(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.cache = PinnableHostCache(
            num_tokens=NUM_SLOTS,
            num_spare_rows=2 * NUM_SLOTS,
            num_layers=NUM_LAYERS,
            topk_size=TOPK,
            name="test",
            device="cpu",
        )
        # A GPU host registers the buffer's pages until destroy().
        self.addCleanup(self.cache.destroy)
        self.forcing = forcing_mod.RoutedExpertsForcing(
            max_tokens=NUM_SLOTS, host_cache=self.cache
        )
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros(4, NUM_SLOTS, dtype=torch.int64)
        )
        capturer = SimpleNamespace(has_host_cache=True, host_cache=self.cache)
        features = SimpleNamespace(enable_replay_routed_experts_on_retraction=True)
        for patcher in (
            mock.patch.object(
                replay_mod,
                "get_resources",
                return_value=SimpleNamespace(experts_capturer=capturer),
            ),
            mock.patch.object(
                replay_mod, "get_exec", return_value=SimpleNamespace(features=features)
            ),
            mock.patch.object(
                forcing_mod, "get_parallel", return_value=SimpleNamespace(tp_rank=0)
            ),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)

    def _req(self, rid, prompt, *, start_len, req_pool_idx=0, return_rows=True):
        return SimpleNamespace(
            rid=rid,
            return_routed_experts=return_rows,
            routed_experts_start_len=start_len,
            input_embeds=None,
            origin_input_ids=list(prompt),
            output_ids=[],
            extra_key=None,
            routed_experts_forcing_state=None,
            routed_experts_replay_row_ids=None,
            kv=SimpleNamespace(
                req_pool_idx=req_pool_idx, kv_committed_len=0, holds_kv=True
            ),
        )

    def _compute(self, req, *, slots, first_position, value):
        """Run positions [first_position, +len(slots)) into `slots`, each row = value."""
        end = first_position + len(slots)
        self.pool.req_to_token[req.kv.req_pool_idx, first_position:end] = torch.tensor(
            slots
        )
        req.kv.kv_committed_len = end
        rows = torch.full((len(slots), NUM_LAYERS, TOPK), value, dtype=torch.int32)
        self.cache.write(torch.tensor(slots), rows)
        req.output_ids = list(range(100, 100 + end + 1 - len(req.origin_input_ids)))

    def _finish(self, req):
        req.output_ids_through_stop = req.output_ids
        self.forcing.commit_on_finish(req, req_to_token_pool=self.pool)
        replay_mod.unpin_replay_rows(req)

    def _values(self, row_ids):
        return self.cache.buffer[row_ids][:, 0, 0].tolist()

    def _first_turn(self):
        """A 4-token prompt and 3 output tokens: 7 tokens, 6 rows of value 1."""
        req = self._req("turn-1", [1, 2, 3, 4], start_len=0)
        self.assertIsNone(self.forcing.admit(req, key="s"))
        self._compute(req, slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._finish(req)
        return req.origin_input_ids + req.output_ids

    def test_first_turn_is_admitted_into_its_session_namespace(self):
        req = self._req("turn-1", [1, 2, 3, 4], start_len=0)
        req.extra_key = "tenant"
        self.assertIsNone(self.forcing.admit(req, key="s"))
        self.assertEqual(req.extra_key, "tenant|routed_experts_session:s")
        self.assertIsNone(req.routed_experts_replay_row_ids)
        self.assertEqual(self.cache.num_pinned_rows, 0)

    def test_request_without_returned_rows_is_refused(self):
        req = self._req("r", [1, 2, 3, 4], start_len=0, return_rows=False)
        message = self.forcing.admit(req, key="s")
        self.assertTrue(
            message.startswith(forcing_mod.REFUSED_NO_RETURN_ROUTED_EXPERTS)
        )
        self.assertEqual(
            req.routed_experts_forcing_state.meta_info(retractions=0)["refused"],
            forcing_mod.REFUSED_NO_RETURN_ROUTED_EXPERTS,
        )

    def test_request_whose_rows_the_engine_no_longer_holds_is_refused(self):
        tokens = self._first_turn()
        self.forcing.store.invalidate("s")
        req = self._req("turn-2", tokens + [5, 6], start_len=6)
        message = self.forcing.admit(req, key="s")
        self.assertEqual(
            message, f"{forcing_mod.REFUSED_ROUTES_MISSING}: held=0 requested=6"
        )
        self.assertEqual(self.forcing.refused_requests, 1)
        self.assertIsNone(req.routed_experts_replay_row_ids)

    def test_next_turn_replays_the_first_turn_rows_after_its_kv_is_gone(self):
        tokens = self._first_turn()
        self.assertEqual(self.cache.num_pinned_rows, 6)
        # A flush hands the slots to another request, which writes its own rows.
        other = self._req("other", [7, 8, 9], start_len=0, req_pool_idx=1)
        self._compute(other, slots=[10, 11, 12, 13, 14, 15], first_position=0, value=8)

        req = self._req("turn-2", tokens + [5, 6], start_len=6, req_pool_idx=2)
        self.assertIsNone(self.forcing.admit(req, key="s"))
        self.assertEqual(self._values(req.routed_experts_replay_row_ids), [1] * 6)

        batch = replay_mod.build_extend_replay(
            reqs=[req], prefix_lens=[0], extend_lens=[9]
        )
        self.assertEqual(batch.mask.tolist(), [True] * 6 + [False] * 3)
        self.assertEqual(batch.routes[:6, 0, 0].tolist(), [1] * 6)

        self.forcing.count_extend(reqs=[req], prefix_lens=[0], extend_lens=[9])
        state = req.routed_experts_forcing_state
        self.assertEqual(
            state.meta_info(retractions=0),
            {
                "held_tokens": 6,
                "forced_tokens": 6,
                "unforced_tokens": 0,
                "supplied_tokens": 0,
                "retract_snapshots": 0,
            },
        )

    def test_commit_keeps_the_held_rows_and_adds_the_computed_ones(self):
        tokens = self._first_turn()
        req = self._req("turn-2", tokens + [5, 6], start_len=6, req_pool_idx=2)
        self.forcing.admit(req, key="s")
        # The re-prefill of [0, 6) writes rows the session does not take.
        self._compute(req, slots=[20, 21, 22, 23, 24, 25], first_position=0, value=9)
        self._compute(req, slots=[26, 27, 28, 29], first_position=6, value=2)
        self._finish(req)

        tokens = req.origin_input_ids + req.output_ids
        held = self.forcing.store.admit("s", token_ids=tokens, force_len=10).row_ids
        self.assertEqual(self._values(held), [1] * 6 + [2] * 4)
        self.assertEqual(self.cache.num_pinned_rows, 10)

    def test_commit_takes_over_the_rows_a_retraction_pinned(self):
        tokens = self._first_turn()
        req = self._req("turn-2", tokens + [5, 6], start_len=6, req_pool_idx=2)
        self.forcing.admit(req, key="s")
        self._compute(req, slots=[20, 21, 22, 23, 24, 25], first_position=0, value=9)
        self._compute(req, slots=[26, 27], first_position=6, value=2)
        replay_mod.pin_replay_rows_before_release(req=req, req_to_token_pool=self.pool)
        # Resumed: every earlier position is re-prefilled, then two more are decoded.
        self._compute(req, slots=[30 + i for i in range(8)], first_position=0, value=9)
        self._compute(req, slots=[40, 41], first_position=8, value=3)
        self._finish(req)

        tokens = req.origin_input_ids + req.output_ids
        held = self.forcing.store.admit("s", token_ids=tokens, force_len=10).row_ids
        self.assertEqual(self._values(held), [1] * 6 + [2] * 2 + [3] * 2)
        self.assertEqual(self.cache.num_pinned_rows, 10)

    def test_commit_after_the_key_changed_refuses_the_next_turn(self):
        tokens = self._first_turn()
        retried = self._req("turn-2a", tokens + [5, 6], start_len=6, req_pool_idx=2)
        kept = self._req("turn-2b", tokens + [5, 6], start_len=6, req_pool_idx=3)
        self.forcing.admit(retried, key="s")
        self.forcing.admit(kept, key="s")
        for req, first_slot in ((kept, 20), (retried, 40)):
            slots = [first_slot + i for i in range(10)]
            self._compute(req, slots=slots, first_position=0, value=2)
            self._finish(req)

        self.assertEqual(self.forcing.dropped_commits, 1)
        self.assertEqual(self.cache.num_pinned_rows, 0)
        req = self._req("turn-3", tokens + [5, 6], start_len=6)
        self.assertIsNotNone(self.forcing.admit(req, key="s"))

    def test_supplied_rows_fill_what_the_engine_no_longer_holds(self):
        """After an eviction the client sends the rows back, and the session keeps them."""
        tokens = self._first_turn()
        self.forcing.store.invalidate("s")
        supplied = torch.full((6, NUM_LAYERS, TOPK), 1, dtype=torch.int32).numpy()

        req = self._req("turn-2", tokens + [5, 6], start_len=6, req_pool_idx=2)
        self.assertIsNone(self.forcing.admit(req, key="s", supplied_rows=supplied))
        self.assertEqual(self._values(req.routed_experts_replay_row_ids), [1] * 6)
        state = req.routed_experts_forcing_state
        self.assertEqual(state.meta_info(retractions=0)["supplied_tokens"], 6)

        self._compute(req, slots=[20, 21, 22, 23, 24, 25], first_position=0, value=9)
        self._compute(req, slots=[26, 27, 28, 29], first_position=6, value=2)
        self._finish(req)
        tokens = req.origin_input_ids + req.output_ids
        held = self.forcing.store.admit("s", token_ids=tokens, force_len=10).row_ids
        self.assertEqual(self._values(held), [1] * 6 + [2] * 4)
        self.assertEqual(self.cache.num_pinned_rows, 10)

    def test_supplied_rows_fill_only_the_rows_past_the_held_ones(self):
        tokens = self._first_turn()
        # The client forces two rows more than the session's last commit holds.
        supplied = torch.full((8, NUM_LAYERS, TOPK), 7, dtype=torch.int32).numpy()
        req = self._req("turn-2", tokens + [5, 6], start_len=8, req_pool_idx=2)
        self.assertIsNone(self.forcing.admit(req, key="s", supplied_rows=supplied))
        self.assertEqual(
            self._values(req.routed_experts_replay_row_ids), [1] * 6 + [7] * 2
        )
        self.assertEqual(req.routed_experts_forcing_state.supplied_tokens, 2)

    def test_supplied_rows_of_another_layout_do_not_admit(self):
        tokens = self._first_turn()
        self.forcing.store.invalidate("s")
        supplied = torch.zeros((6, NUM_LAYERS + 1, TOPK), dtype=torch.int32).numpy()
        req = self._req("turn-2", tokens + [5, 6], start_len=6, req_pool_idx=2)
        message = self.forcing.admit(req, key="s", supplied_rows=supplied)
        self.assertTrue(message.startswith(forcing_mod.REFUSED_ROUTES_MISSING))
        self.assertEqual(self.cache.num_pinned_rows, 0)

    def test_keyed_request_is_refused_when_forcing_is_off(self):
        with mock.patch.object(
            forcing_mod,
            "get_resources",
            return_value=SimpleNamespace(routed_experts_forcing=None),
        ):
            message = forcing_mod.admit_forcing_request(
                self._req("r", [1, 2], start_len=0), key="s"
            )
        self.assertTrue(message.startswith(forcing_mod.REFUSED_DISABLED))


if __name__ == "__main__":
    unittest.main()
