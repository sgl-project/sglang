import unittest
from types import SimpleNamespace

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    lm_head_vp_max_rows_for_group,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, rank: int, sends: list[torch.Tensor]):
        self.world_size = len(sends)
        self.rank = rank
        self.sends = sends

    def all_to_all_single(self, output: torch.Tensor, input: torch.Tensor) -> None:
        # Rank r receives chunk r of every peer's send buffer, in peer order.
        chunk = input.numel() // self.world_size
        output.copy_(
            torch.cat(
                [
                    send.reshape(-1)[self.rank * chunk : (self.rank + 1) * chunk]
                    for send in self.sends
                ]
            )
        )


class TestRowAllToAll(CustomTestCase):
    def test_returns_each_rank_its_own_rows_over_the_full_vocab(self):
        world, max_rows, shard, vocab = 4, 5, 8, 30
        local_rows = [5, 2, 0, 4]
        full = [torch.randn(max_rows, world * shard) for _ in range(world)]
        # Peer p computed vocab slice p for every rank's padded rows, rank-major.
        sends = [
            torch.cat([full[r][:, p * shard : (p + 1) * shard] for r in range(world)])
            for p in range(world)
        ]
        for softcap in (None, 30.0):
            for rank, rows in enumerate(local_rows):
                out = row_all_to_all(
                    _FakeGroup(rank, sends),
                    sends[rank],
                    local_rows=rows,
                    vocab_size=vocab,
                    softcap=softcap,
                )
                expected = full[rank][:rows, :vocab]
                if softcap:
                    expected = softcap * torch.tanh(expected / softcap)
                self.assertEqual(out.dtype, torch.float32)
                torch.testing.assert_close(out, expected)


class TestLmHeadVpMaxRows(CustomTestCase):
    def test_ranks_in_group_agree_across_dp_padding_modes(self):
        # SUM_LEN decode with attn_tp=2: each replica pads to a multiple of 2.
        counts = [3, 5, 1, 2]
        local_rows_by_replica = [4, 6]
        got = [
            lm_head_vp_max_rows_for_group(
                local_rows=local_rows,
                counts=counts,
                first_replica=0,
                replicas_per_group=2,
                attn_tp_size=2,
                is_extend_in_batch=False,
            )
            for local_rows in local_rows_by_replica
        ]
        self.assertEqual(got, [6, 6])

        # MAX_LEN decode: every replica is padded to the fleet-wide max (8).
        got = [
            lm_head_vp_max_rows_for_group(
                local_rows=8,
                counts=[3, 5, 8, 2],
                first_replica=0,
                replicas_per_group=2,
                attn_tp_size=2,
                is_extend_in_batch=False,
            )
            for _ in range(2)
        ]
        self.assertEqual(got, [8, 8])

        # Extend step with an idle rank holding a padded dummy extend bucket (256).
        got = [
            lm_head_vp_max_rows_for_group(
                local_rows=local_rows,
                counts=[1, 0, 4, 0],
                first_replica=0,
                replicas_per_group=2,
                attn_tp_size=2,
                is_extend_in_batch=True,
            )
            for local_rows in (1, 256)
        ]
        self.assertEqual(got, [2, 2])

        # Every replica in the group is idle during an extend step on another group.
        got = [
            lm_head_vp_max_rows_for_group(
                local_rows=256,
                counts=[0, 0, 4, 2],
                first_replica=0,
                replicas_per_group=2,
                attn_tp_size=2,
                is_extend_in_batch=True,
            )
            for _ in range(2)
        ]
        self.assertEqual(got, [0, 0])

        # Every replica in the group is idle during decode.
        got = [
            lm_head_vp_max_rows_for_group(
                local_rows=0,
                counts=[0, 0, 4, 2],
                first_replica=0,
                replicas_per_group=2,
                attn_tp_size=2,
                is_extend_in_batch=False,
            )
            for _ in range(2)
        ]
        self.assertEqual(got, [0, 0])

    def test_logits_processor_init_allows_none_cuda_graph_config(self):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=32))
        self.assertEqual(lp._lm_head_vp_slot_rows, 0)


if __name__ == "__main__":
    unittest.main()
