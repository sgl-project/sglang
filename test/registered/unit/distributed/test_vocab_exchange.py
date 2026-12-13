import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed.device_communicators import vocab_exchange
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    distributed_argmax,
    row_all_to_all,
)
from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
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


def _pair_stand_in(logits, vocab_start, valid_vocab, draft_nan_sentinel):
    """local_argmax_pair on finite logits, without its CUDA kernel."""
    if valid_vocab == 0:
        return torch.tensor([[float("-inf"), 2**24 - 1]]).expand(logits.shape[0], 2)
    value, index = logits[:, :valid_vocab].float().max(dim=-1)
    return torch.stack([value, (index + vocab_start).float()], dim=-1)


def _merge_stand_in(pairs):
    """merge_argmax_pairs on distinct values: the best rank's index."""
    best = pairs[..., 0].argmax(dim=0, keepdim=True)
    return pairs[..., 1].gather(0, best).T.long()


class _GatherGroup:
    def __init__(self, rank: int, peers: list[torch.Tensor]):
        self.world_size = self.size = len(peers)
        self.rank_in_group = rank
        self._peers = peers

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        torch.testing.assert_close(tensor, self._peers[self.rank_in_group])
        return torch.cat(self._peers, dim=dim)


class TestDistributedArgmax(CustomTestCase):
    def test_each_rank_gets_the_top1_of_its_own_rows(self):
        world, rows, width, vocab = 4, 3, 8, 30
        # Every rank projected the same gathered rows (rank-major blocks of 3).
        gathered = torch.randn(world * rows, world * width)
        slices = [
            VocabSlice(
                start=p * width,
                valid=max(0, min(width, vocab - p * width)),
                vocab_size=vocab,
            )
            for p in range(world)
        ]
        with (
            mock.patch.object(vocab_exchange, "local_argmax_pair", _pair_stand_in),
            mock.patch.object(vocab_exchange, "merge_argmax_pairs", _merge_stand_in),
        ):
            pairs = [
                _pair_stand_in(
                    gathered[:, p * width : (p + 1) * width], s.start, s.valid, False
                )
                for p, s in enumerate(slices)
            ]
            want = gathered[:, :vocab].argmax(dim=-1, keepdim=True)
            for distinct in (True, False):
                for rank, vocab_slice in enumerate(slices):
                    layout = LogitsLayout(
                        kind="vocab",
                        group="tp",
                        vocab=vocab_slice,
                    )
                    with self.subTest(distinct=distinct, rank=rank):
                        got = distributed_argmax(
                            gathered[:, rank * width : (rank + 1) * width],
                            layout,
                            distinct_batches=distinct,
                            group=_GatherGroup(rank, pairs),
                        )
                        expected = (
                            want[rank * rows : (rank + 1) * rows] if distinct else want
                        )
                        self.assertEqual(got.tolist(), expected.tolist())

    def test_passes_the_nan_rule_and_default_group(self):
        layout = LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(start=8, valid=5, vocab_size=30),
        )
        local = torch.randn(2, 8)
        seen = []

        def _record(logits, vocab_start, valid_vocab, draft_nan_sentinel):
            seen.append((vocab_start, valid_vocab, draft_nan_sentinel))
            return _pair_stand_in(logits, vocab_start, valid_vocab, False)

        group = _GatherGroup(0, [_pair_stand_in(local, 8, 5, False)])
        with (
            mock.patch.object(vocab_exchange, "local_argmax_pair", _record),
            mock.patch.object(vocab_exchange, "merge_argmax_pairs", _merge_stand_in),
            mock.patch.object(LogitsLayout, "process_group", return_value=group),
        ):
            for sentinel in (False, True):
                got = distributed_argmax(
                    local, layout, distinct_batches=True, draft_nan_sentinel=sentinel
                )
                self.assertEqual(
                    got.tolist(), (local[:, :5].argmax(-1, True) + 8).tolist()
                )
        self.assertEqual(seen, [(8, 5, False), (8, 5, True)])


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
