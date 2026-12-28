import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import vocab_exchange
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    distributed_argmax,
    row_all_to_all,
)
from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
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


def _pair_stand_in(logits, softcap, valid_width, col_offset):
    """softcap_row_argmax on finite logits, without its CUDA kernel."""
    value, index = logits[:, :valid_width].float().max(dim=-1)
    return torch.stack([value, (index + col_offset).float()], dim=-1)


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
        with patch.object(vocab_exchange, "softcap_row_argmax", _pair_stand_in):
            pairs = [
                _pair_stand_in(
                    gathered[:, p * width : (p + 1) * width], None, s.valid, s.start
                )
                for p, s in enumerate(slices)
            ]
            want = gathered[:, :vocab].argmax(dim=-1, keepdim=True)
            # Whole blocks, blocks padded by one row, and rows every rank shares.
            for local_rows in (rows, rows - 1, None):
                for rank, vocab_slice in enumerate(slices):
                    layout = LogitsLayout(
                        kind="vocab",
                        group="tp",
                        vocab=vocab_slice,
                        local_rows=local_rows,
                    )
                    with self.subTest(local_rows=local_rows, rank=rank):
                        got = distributed_argmax(
                            gathered[:, rank * width : (rank + 1) * width],
                            layout,
                            group=_GatherGroup(rank, pairs),
                        )
                        expected = (
                            want
                            if local_rows is None
                            else want[rank * rows : rank * rows + local_rows]
                        )
                        self.assertEqual(got.tolist(), expected.tolist())


class TestRowAllToAll(CustomTestCase):
    def test_dspark_verify_fallback_exchanges_active_and_idle_rows(self):
        from sglang.srt.speculative.dspark_components import dspark_vp_shard

        world, bucket, gamma, width = 2, 3, 2, 4
        slots, vocab = gamma + 1, world * width - 1
        target = torch.arange(world * bucket * slots * world * width).reshape(
            world, bucket, slots, world * width
        )
        draft = -target[:, :, :gamma] - 1
        target_sends = target.flatten(0, 2).float().split(width, dim=1)
        draft_sends = draft.flatten(0, 2).float().split(width, dim=1)

        for rank, bs in enumerate((0, 2)):
            exchanges = iter((target_sends, draft_sends))

            def exchange(output, input):
                sends = next(exchanges)
                torch.testing.assert_close(input, sends[rank].reshape(-1))
                _FakeGroup(rank, sends).all_to_all_single(output, input)

            group = SimpleNamespace(world_size=world, all_to_all_single=exchange)
            output = LogitsProcessorOutput(
                next_token_logits=target_sends[rank],
                next_token_logits_layout=LogitsLayout(
                    kind="vocab",
                    group="lm_head_vp",
                    vocab=VocabSlice(
                        start=rank * width, valid=width - rank, vocab_size=vocab
                    ),
                    local_rows=bucket * slots,
                ),
            )
            with (
                patch.object(LogitsLayout, "process_group", return_value=group),
                patch.object(
                    dspark_vp_shard, "vp_group_verify_plan", return_value=(False, True)
                ),
            ):
                sharded, full = dspark_vp_shard.resolve_verify_shards(
                    group,
                    output,
                    draft_sends[rank].reshape(world * bucket, gamma, width),
                    bs=bs,
                    slots=slots,
                    draft_vocab_size=vocab,
                    can_accept=False,
                    need_full_draft=bool(bs),
                )
            self.assertFalse(sharded)
            self.assertIsNone(next(exchanges, None))
            torch.testing.assert_close(full, draft[rank, :bs, :, :vocab].float())
            torch.testing.assert_close(
                output.next_token_logits,
                target[rank, :bs, :, :vocab].reshape(bs * slots, vocab).float(),
            )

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


class TestReplayLogits(CustomTestCase):
    def test_trim_preserves_peer_rows_until_materialization(self):
        sends = [torch.arange(16).reshape(8, 2).float() + offset for offset in (0, 100)]
        for rank, rows in enumerate((0, 3)):
            output = LogitsProcessorOutput(
                next_token_logits=sends[rank],
                hidden_states=torch.ones(4, 2),
                next_token_logits_layout=LogitsLayout(
                    kind="vocab",
                    group="lm_head_vp",
                    vocab=VocabSlice(start=rank * 2, valid=2, vocab_size=4),
                    local_rows=4,
                ),
            )
            replay = output.trim_to_batch(rows, is_dllm=False)
            self.assertEqual(replay.hidden_states.shape[0], rows)
            self.assertIs(replay.next_token_logits, sends[rank])
            expected = torch.cat([s[rank * 4 : rank * 4 + rows] for s in sends], dim=1)
            with patch.object(
                LogitsLayout, "process_group", return_value=_FakeGroup(rank, sends)
            ):
                torch.testing.assert_close(replay.gather_vocab_shard(), expected)
            self.assertIsNone(replay.next_token_logits_layout)
            self.assertEqual(output.next_token_logits_layout.local_rows, 4)

    def test_trim_dense_and_diffusion_logits(self):
        values = torch.arange(16).reshape(4, 4)
        output = LogitsProcessorOutput(next_token_logits=values, full_logits=values + 1)
        dense = output.trim_to_batch(2, is_dllm=False)
        torch.testing.assert_close(dense.next_token_logits, values[:2])
        self.assertIsNone(dense.full_logits)
        diffusion = output.trim_to_batch(2, is_dllm=True)
        self.assertIsNone(diffusion.next_token_logits)
        torch.testing.assert_close(diffusion.full_logits, values[:2] + 1)


def _group_max_rows(local_rows, counts, *, extend):
    return lm_head_vp_max_rows_for_group(
        local_rows=local_rows,
        counts=counts,
        first_replica=0,
        replicas_per_group=2,
        attn_tp_size=2,
        is_extend_in_batch=extend,
    )


class TestLmHeadVpMaxRows(CustomTestCase):
    def test_ranks_in_group_agree_across_dp_padding_modes(self):
        # SUM_LEN decode with attn_tp=2: each replica pads to a multiple of 2.
        counts = [3, 5, 1, 2]
        local_rows_by_replica = [4, 6]
        got = [
            _group_max_rows(local_rows, counts, extend=False)
            for local_rows in local_rows_by_replica
        ]
        self.assertEqual(got, [6, 6])

        # MAX_LEN decode: every replica is padded to the fleet-wide max (8).
        got = [_group_max_rows(8, [3, 5, 8, 2], extend=False) for _ in range(2)]
        self.assertEqual(got, [8, 8])

        # Extend step with an idle rank holding a padded dummy extend bucket (256).
        got = [
            _group_max_rows(local_rows, [1, 0, 4, 0], extend=True)
            for local_rows in (1, 256)
        ]
        self.assertEqual(got, [2, 2])

        # Every replica in the group is idle during an extend step on another group.
        got = [_group_max_rows(256, [0, 0, 4, 2], extend=True) for _ in range(2)]
        self.assertEqual(got, [0, 0])

        # Every replica in the group is idle during decode.
        got = [_group_max_rows(0, [0, 0, 4, 2], extend=False) for _ in range(2)]
        self.assertEqual(got, [0, 0])

    def test_logits_processor_init_allows_none_cuda_graph_config(self):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=32))
        self.assertEqual(lp._lm_head_vp_slot_rows, 0)


if __name__ == "__main__":
    unittest.main()
