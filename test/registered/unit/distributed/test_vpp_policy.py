"""VPP scheduling lifetimes and FIFO transport without a model or accelerator."""

import json
import unittest
from dataclasses import replace

from sglang.srt.distributed.vpp_policy import (
    PipelineControlEnvelope,
    PipelineControlKind,
    PipelineFirstPassRegistry,
    PipelinePrefixRegistry,
    PipelineRankSchedule,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestVPPPolicy(CustomTestCase):
    def test_first_pass_snapshot_cancellation_capacity_and_reset(self):
        registry = PipelineFirstPassRegistry(2, 2)
        registry.admit(0, ("request", 1, 8))
        registry.admit(1, ("request", 2, 16))
        self.assertFalse(registry.can_admit())
        with self.assertRaises(RuntimeError):
            registry.admit(2, None)
        with self.assertRaises(RuntimeError):
            registry.reset_idle()
        registry.acknowledge(0, 0)
        self.assertEqual(registry.cancel("request", 1), (0,))
        self.assertEqual(registry.snapshots, {1: ("request", 2, 16)})
        registry.acknowledge(0, 1)
        self.assertFalse(registry.acknowledgements)
        registry.admit(2, None)
        for seq in (1, 2):
            registry.acknowledge(seq, 1)
            registry.acknowledge(seq, 1)
            self.assertFalse(registry.ready())
            registry.acknowledge(seq, 0)
            self.assertEqual(registry.ready(), (seq,))
            registry.consume(seq)
        registry.reset_idle()
        registry.acknowledge(0, 1)
        self.assertFalse(registry.snapshots)
        self.assertFalse(registry.acknowledgements)
        with self.assertRaises(RuntimeError):
            registry.acknowledge(3, 1)
        with self.assertRaises(RuntimeError):
            registry.consume(1)
        with self.assertRaises(RuntimeError):
            registry.acknowledge(1, 2)
        # No tombstone set grows with total batch count.
        for seq in range(3, 10003):
            registry.admit(seq, ("request", 2, seq))
            registry.acknowledge(seq, 0)
            registry.acknowledge(seq, 1)
            registry.consume(seq)
            self.assertFalse(registry.snapshots)
            self.assertFalse(registry.acknowledgements)
        fresh_epoch = PipelineFirstPassRegistry(2, 2)
        with self.assertRaises(RuntimeError):
            fresh_epoch.acknowledge(0, 1)

    def test_control_forwarding_preserves_batch_and_runtime_identity(self):
        """Forwarded controls must still refer to the originating batch."""
        for kind in PipelineControlKind:
            with self.subTest(kind=kind):
                message = PipelineControlEnvelope(
                    protocol_version=1,
                    runtime_epoch=7,
                    layout_digest="layout",
                    kind=kind,
                    source_rank=1,
                    batch_seq=5,
                    generation=3,
                    slot_id=1,
                    payload={"rids": ["request"]},
                )
                wire = json.loads(json.dumps(message.to_dict()))
                self.assertEqual(
                    PipelineControlEnvelope.from_dict(wire).forwarded(),
                    replace(message, hops=1),
                )
                self.assertEqual(message.hops, 0)
        for invalid in (
            {"__msg_type__": "other"},
            {**wire, "kind": "unknown"},
            {**wire, "generation": None},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    PipelineControlEnvelope.from_dict(invalid)

    def test_slot_survives_cancellation_and_first_pass_until_retirement(self):
        """Cancelled work must drain before a modulo slot can be reused."""
        ranks = [PipelineRankSchedule(rank, 2, 2, 2) for rank in range(2)]
        for rank in ranks:
            rank.admit(0)
            rank.admit(1)
            rank.cancel(0)
            with self.assertRaises(RuntimeError):
                rank.retire(0)
        for tick, stage in enumerate(range(4)):
            rank = ranks[stage % 2]
            if stage:
                rank.mark_ready(0, stage)
            action = rank.next_action(tick)
            self.assertEqual((action.batch_seq, action.stage_id), (0, stage))
            self.assertIsNone(rank.next_action(tick))
            with self.assertRaises(RuntimeError):
                rank.mark_ready(0, stage)
            transition = rank.complete(action)
            self.assertTrue(transition.cancelled)
            self.assertEqual(transition.first_pass_done, stage < 2)
            self.assertEqual(transition.batch_complete, stage == 3)
            self.assertEqual(
                transition.successor_stage_id, stage + 1 if stage < 3 else None
            )
            self.assertFalse(rank.can_admit(2))
        # Rank zero learns global completion through a control message.
        with self.assertRaises(RuntimeError):
            ranks[0].retire(0)
        ranks[0].mark_completed(0)
        for rank in ranks:
            rank.retire(0)
            self.assertTrue(rank.can_admit(2))
            rank.admit(2)
            self.assertEqual(rank.slot_batch_seqs, (2, 1))
        with self.assertRaises(RuntimeError):
            ranks[0].mark_ready(0, 2)
        with self.assertRaises(RuntimeError):
            ranks[0].mark_ready(2, 1)

    def test_second_pass_priority_respects_input_readiness(self):
        """A missing second-pass activation must not stall ready first passes."""
        rank = PipelineRankSchedule(0, 2, 2, 2)
        rank.admit(0)
        rank.admit(1)
        rank.complete(rank.next_action(0))
        rank.mark_ready(0, 2)
        first_pass = rank.next_action(1, lambda batch, stage: stage == 0)
        self.assertEqual((first_pass.batch_seq, first_pass.stage_id), (1, 0))
        rank.complete(first_pass)
        rank.mark_ready(1, 2)
        second_pass = rank.next_action(2)
        self.assertEqual((second_pass.batch_seq, second_pass.stage_id), (0, 2))

    def test_prefix_commit_waits_for_every_stage_and_residency_reset(self):
        """A fast stage cannot publish KV that another stage has not produced."""
        registry = PipelinePrefixRegistry()
        entry = registry.plan("request", 1, 3, 4, 12, range(4))
        for stage in range(3):
            self.assertEqual(registry.mark_materialized("request", 1, stage, 12), 4)
        with self.assertRaises(RuntimeError):
            registry.commit("request", 1, 12)
        registry.mark_materialized("request", 1, 3, 8)
        registry.commit("request", 1, 8)
        self.assertTrue(entry.locked)
        registry.invalidate_residency("request", 1, 4)
        self.assertEqual(
            (entry.planned_end, entry.committed_end, entry.materialized_end), (8, 8, 8)
        )
        self.assertFalse(entry.locked)
        with self.assertRaises(RuntimeError):
            registry.plan("request", 1, 3, 8, 12, range(4))
        with self.assertRaises(RuntimeError):
            registry.plan("request", 1, 4, 12, 16, range(4))
        registry.plan("request", 1, 4, 8, 12, range(4))
        for stage in range(4):
            registry.mark_materialized("request", 1, stage, 12)
        registry.commit("request", 1, 12)
        self.assertFalse(entry.locked)
        new_request = registry.plan("request", 2, 0, 0, 4, range(4))
        registry.release("request", 1)
        self.assertIs(registry.get("request", 2), new_request)


if __name__ == "__main__":
    unittest.main()
