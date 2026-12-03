"""Routed experts replayed across retraction: which rows a retraction pins, and
how the resumed prefill replays them."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.state_capturer import routed_experts_replay as replay_mod
from sglang.srt.state_capturer import (
    routed_experts_replay_forward as replay_forward_mod,
)
from sglang.srt.state_capturer.base import PinnableHostCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

NUM_SLOTS, NUM_LAYERS, TOPK = 64, 2, 3
PROMPT_LEN = 4


def _use_host_cache(test: CustomTestCase, *, num_spare_rows: int) -> PinnableHostCache:
    """Make the replay module read `test`'s own host cache, with replay enabled."""
    cache = PinnableHostCache(
        num_tokens=NUM_SLOTS,
        num_spare_rows=num_spare_rows,
        num_layers=NUM_LAYERS,
        topk_size=TOPK,
        name="test",
        device="cpu",
    )
    # A GPU host registers the buffer's pages until destroy().
    test.addCleanup(cache.destroy)
    capturer = SimpleNamespace(has_host_cache=True, host_cache=cache)
    for patcher in (
        mock.patch.object(
            replay_mod,
            "get_resources",
            return_value=SimpleNamespace(experts_capturer=capturer),
        ),
        mock.patch.object(
            replay_mod,
            "get_exec",
            return_value=SimpleNamespace(
                features=SimpleNamespace(
                    enable_replay_routed_experts_on_retraction=True
                )
            ),
        ),
    ):
        patcher.__enter__()
        test.addCleanup(patcher.__exit__, None, None, None)
    return cache


def _rows(value: int, n: int) -> torch.Tensor:
    return torch.full((n, NUM_LAYERS, TOPK), value, dtype=torch.int32)


class TestPinReplayRowsBeforeRelease(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.cache = _use_host_cache(self, num_spare_rows=NUM_SLOTS)
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros(2, NUM_SLOTS, dtype=torch.int64)
        )
        self.req = self._req("r", req_pool_idx=0)

    def _req(self, rid, *, req_pool_idx):
        return SimpleNamespace(
            rid=rid,
            return_routed_experts=True,
            input_embeds=None,
            origin_input_ids=list(range(PROMPT_LEN)),
            output_ids=[],
            routed_experts_replay_row_ids=None,
            kv=SimpleNamespace(
                req_pool_idx=req_pool_idx, kv_committed_len=0, holds_kv=True
            ),
        )

    def _forward(self, *, slots, first_position, value, processed=True, req=None):
        """Run positions [first_position, +len(slots)) into `slots`, each row = value."""
        req = req or self.req
        end = first_position + len(slots)
        self.pool.req_to_token[req.kv.req_pool_idx, first_position:end] = torch.tensor(
            slots
        )
        req.kv.kv_committed_len = end
        if processed:
            self.cache.write(torch.tensor(slots), _rows(value, len(slots)))
            req.output_ids = list(range(end + 1 - PROMPT_LEN))

    def _retract(self, req=None):
        req = req or self.req
        replay_mod.pin_replay_rows_before_release(req=req, req_to_token_pool=self.pool)
        req.kv.kv_committed_len = 0

    def _saved_values(self, req=None):
        row_ids = (req or self.req).routed_experts_replay_row_ids
        return self.cache.buffer[row_ids][:, 0, 0].tolist()

    def test_second_retract_keeps_first_saved_rows_and_appends_the_rest(self):
        """A resumed request re-prefills its earlier positions into reused slots;
        those rows are not the ones its tokens were sampled with."""
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._retract()
        self._forward(slots=[15, 14, 13, 12, 11, 10], first_position=0, value=2)
        self._forward(slots=[20, 21], first_position=6, value=3)
        self._retract()
        self.assertEqual(self._saved_values(), [1] * 6 + [3] * 2)

    def test_allocated_but_unprocessed_position_is_not_read(self):
        """KV is committed when a forward is scheduled, before its row is written."""
        self._forward(slots=[10, 11, 12, 13, 14], first_position=0, value=1)
        self._forward(slots=[30], first_position=5, value=9, processed=False)
        self._retract()
        self.assertEqual(self._saved_values(), [1] * 5)

    def test_retract_during_resume_prefill_does_not_shrink_or_overwrite(self):
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._retract()
        output_ids = self.req.output_ids
        self._forward(slots=[40, 41], first_position=0, value=2)
        self.req.output_ids = output_ids
        self._retract()
        self.assertEqual(self._saved_values(), [1] * 6)

    def test_input_embeds_retract_drops_saved_rows(self):
        """Such a request restarts generation, so no saved row matches a token."""
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._retract()
        self.req.input_embeds = [[0.0]]
        self._forward(slots=[20, 21, 22, 23, 24, 25], first_position=0, value=2)
        self._retract()
        self.assertIsNone(self.req.routed_experts_replay_row_ids)
        self.assertEqual(self.cache.num_pinned_rows, 0)

    def test_pinned_rows_survive_other_requests_reusing_the_slots(self):
        """After a flush the slots go to whichever request is scheduled next."""
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._retract()
        other = self._req("other", req_pool_idx=1)
        self._forward(
            slots=[10, 11, 12, 13, 14, 15], first_position=0, value=8, req=other
        )
        self.assertEqual(self._saved_values(), [1] * 6)
        self.assertEqual(
            self.cache.read(torch.tensor([10, 11, 12, 13, 14, 15]))[:, 0, 0].tolist(),
            [8] * 6,
        )

    def test_requests_sharing_prefix_slots_each_keep_the_rows(self):
        shared = [10, 11, 12, 13]
        other = self._req("other", req_pool_idx=1)
        self._forward(slots=shared + [14, 15], first_position=0, value=1)
        self._forward(slots=shared, first_position=0, value=1, req=other)
        self._forward(slots=[20, 21], first_position=4, value=2, req=other)
        self._retract()
        self._retract(other)
        self.assertEqual(self.cache.num_pinned_rows, 8)

        replay_mod.unpin_replay_rows(self.req)
        self.cache.write(torch.tensor(shared), _rows(9, 4))
        self.assertEqual(self._saved_values(other), [1] * 4 + [2] * 2)

    def test_unpin_gives_every_row_back(self):
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self._retract()
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=2)
        self._forward(slots=[20, 21], first_position=6, value=3)
        self._retract()
        replay_mod.unpin_replay_rows(self.req)
        self.assertIsNone(self.req.routed_experts_replay_row_ids)
        self.assertEqual(self.cache.num_pinned_rows, 0)
        self.assertEqual(self.cache._num_free_rows, NUM_SLOTS)

    def test_retract_without_spare_rows_pins_nothing_and_warns(self):
        cache = _use_host_cache(self, num_spare_rows=4)
        self.pool.req_to_token[0, :6] = torch.tensor([10, 11, 12, 13, 14, 15])
        self.req.kv.kv_committed_len = 6
        cache.write(torch.tensor([10, 11, 12, 13, 14, 15]), _rows(1, 6))
        self.req.output_ids = list(range(7 - PROMPT_LEN))
        with self.assertLogs(replay_mod.logger, level="WARNING") as logs:
            replay_mod.pin_replay_rows_before_release(
                req=self.req, req_to_token_pool=self.pool
            )
        self.assertIn("no spare rows to pin", logs.output[0])
        self.assertIsNone(self.req.routed_experts_replay_row_ids)
        self.assertEqual(cache.num_pinned_rows, 0)

    def test_overlay_respects_start_len_and_shorter_returned_rows(self):
        self._forward(slots=[10, 11, 12, 13, 14, 15], first_position=0, value=1)
        self.cache.write(
            torch.tensor([10, 11, 12, 13, 14, 15]),
            torch.arange(6, dtype=torch.int32)[:, None, None].expand(
                6, NUM_LAYERS, TOPK
            ),
        )
        self._retract()
        returned = torch.full((3, NUM_LAYERS, TOPK), 7, dtype=torch.int32)
        out = replay_mod.overlay_replay_rows(req=self.req, rows=returned, start_len=2)
        self.assertEqual(out[:, 0, 0].tolist(), [2, 3, 4])
        returned = torch.full((8, NUM_LAYERS, TOPK), 7, dtype=torch.int32)
        out = replay_mod.overlay_replay_rows(req=self.req, rows=returned, start_len=4)
        self.assertEqual(out[:, 0, 0].tolist(), [4, 5] + [7] * 6)


class TestReplay(CustomTestCase):
    # Host-cache rows whose first id is 40, 41, ... at row ids 30, 31, ...
    ROW_IDS = torch.arange(30, 36, dtype=torch.int32)

    def _host_rows(self) -> torch.Tensor:
        rows = torch.zeros(NUM_SLOTS, NUM_LAYERS, TOPK, dtype=torch.int32)
        rows[30:36] = torch.arange(40, 46, dtype=torch.int32)[:, None, None]
        return rows

    def test_batch_rows_follow_each_request_extend_offset(self):
        """Request i's position p sits at forward row sum(extend_lens[:i]) + p - prefix."""
        batch = replay_forward_mod.build_replay_batch(
            row_ids=[None, self.ROW_IDS, self.ROW_IDS],
            rows=self._host_rows(),
            prefix_lens=[0, 2, 5],
            extend_lens=[3, 2, 4],
        )
        self.assertEqual(
            batch.mask.tolist(), [False] * 3 + [True, True] + [True] + [False] * 3
        )
        self.assertEqual(batch.routes[:, 0, 0].tolist(), [0, 0, 0, 42, 43, 45, 0, 0, 0])
        self.assertEqual(batch.padded_to(11).mask.tolist()[9:], [False, False])

    def test_no_replayed_position_recomputed_builds_nothing(self):
        self.assertIsNone(
            replay_forward_mod.build_replay_batch(
                row_ids=[self.ROW_IDS[:4], None],
                rows=self._host_rows(),
                prefix_lens=[4, 0],
                extend_lens=[2, 5],
            )
        )

    def test_batch_on_device_indexes_with_int32_whatever_the_host_dtype(self):
        batch = replay_forward_mod.build_replay_batch(
            row_ids=[self.ROW_IDS],
            rows=self._host_rows().to(torch.uint8),
            prefix_lens=[0],
            extend_lens=[6],
        )
        self.assertEqual(batch.routes.dtype, torch.uint8)
        on_device = batch.to_device("cpu")
        self.assertEqual(on_device.routes.dtype, torch.int32)
        self.assertEqual(on_device.routes[:, 0, 0].tolist(), [40, 41, 42, 43, 44, 45])

    def test_replayed_weights_equal_the_gate_weights_for_the_gate_ids(self):
        """Replaying the experts a row's gate picked must not change the MoE input."""
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logits = torch.randn(32, 64, device=device, dtype=torch.float32)
        config = TopKConfig(top_k=8, renormalize=True, scoring_func="softmax")
        out = select_experts(
            hidden_states=logits, router_logits=logits, topk_config=config
        )
        weights = replay_forward_mod._replay_routing_weights(
            logits,
            out.topk_ids,
            scoring_func=config.scoring_func,
            renormalize=config.renormalize,
            routed_scaling_factor=config.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
        )
        torch.testing.assert_close(
            weights, out.topk_weights.float(), rtol=1e-5, atol=1e-6
        )

    def test_only_masked_rows_with_a_different_set_are_rerouted(self):
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 3)
        gate_ids = torch.tensor([[0, 1]] * 3)
        gate_weights = torch.tensor([[0.7, 0.3]] * 3)
        ids, weights = replay_forward_mod.apply_replay_routing(
            topk_ids=gate_ids,
            topk_weights=gate_weights,
            router_logits=logits,
            replay_ids=torch.tensor([[1, 0], [2, 3], [2, 3]], dtype=torch.int32),
            mask=torch.tensor([True, True, False]),
            scoring_func="softmax",
            renormalize=True,
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=False,
        )
        self.assertEqual(ids.tolist(), [[0, 1], [2, 3], [0, 1]])
        self.assertEqual(weights[[0, 2]].tolist(), gate_weights[[0, 2]].tolist())
        expected = torch.softmax(torch.tensor([2.0, 1.0]), dim=0)
        torch.testing.assert_close(weights[1], expected)

    def test_replayed_extend_check_reports_rows_captured_with_other_experts(self):
        """The check reads the forward's own capture by row offset, not by slot."""
        cache = _use_host_cache(self, num_spare_rows=NUM_SLOTS)
        saved = torch.arange(6, dtype=torch.int32)[:, None, None].expand(6, 2, 3)
        cache.write(self.ROW_IDS.long(), saved)
        reqs = [
            SimpleNamespace(rid="a", routed_experts_replay_row_ids=None),
            SimpleNamespace(rid="b", routed_experts_replay_row_ids=self.ROW_IDS),
        ]
        captured = torch.zeros(7, 2, 3, dtype=torch.int32)
        captured[3:7] = saved[2:6]
        kwargs = dict(reqs=reqs, prefix_lens=[0, 2], extend_lens=[3, 4])
        with self.assertNoLogs(replay_mod.logger, level="ERROR"):
            replay_mod.check_replayed_extend(captured=captured, **kwargs)
        captured[4] = 9
        with self.assertLogs(replay_mod.logger, level="ERROR") as logs:
            replay_mod.check_replayed_extend(captured=captured, **kwargs)
        self.assertIn("1 of the 4 rows of request b", logs.output[0])


if __name__ == "__main__":
    unittest.main()
