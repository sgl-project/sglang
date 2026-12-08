import unittest

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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


if __name__ == "__main__":
    unittest.main()
