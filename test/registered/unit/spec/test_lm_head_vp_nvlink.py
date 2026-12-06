import unittest

import torch

from sglang.srt.layers.nvlink_vocab_gather import vp_all_to_all_logits
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeVPGroup:
    def __init__(self, world_size: int, rank: int, all_shards: list[torch.Tensor]):
        self.world_size = world_size
        self.rank_in_group = rank
        self._all_shards = all_shards

    def all_to_all_single(self, output: torch.Tensor, input: torch.Tensor) -> None:
        # Rank r receives chunk r from every peer p's send buffer.
        chunk = input.numel() // self.world_size
        chunks = [
            shard.contiguous().view(-1)[
                self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk
            ]
            for shard in self._all_shards
        ]
        output.copy_(torch.cat(chunks, dim=0))


class TestLmHeadVpNvlink(unittest.TestCase):
    def test_vp_all_to_all_logits(self):
        vp_size, max_tokens, vocab_shard, vocab_size = 4, 5, 8, 30
        local_counts = [5, 2, 0, 4]
        ref = [torch.randn(max_tokens, vp_size * vocab_shard) for _ in range(vp_size)]
        # Each peer p holds vocab shard p across all ranks' padded tokens.
        all_shards = [
            torch.cat(
                [
                    ref[r][:, p * vocab_shard : (p + 1) * vocab_shard]
                    for r in range(vp_size)
                ],
                dim=0,
            )
            for p in range(vp_size)
        ]
        for rank, count in enumerate(local_counts):
            group = _FakeVPGroup(vp_size, rank, all_shards)
            out = vp_all_to_all_logits(
                group,
                all_shards[rank],
                local_num_tokens=count,
                max_num_tokens=max_tokens,
                vocab_size=vocab_size,
            )
            self.assertEqual(tuple(out.shape), (count, vocab_size))
            self.assertTrue(torch.equal(out, ref[rank][:count, :vocab_size]))


if __name__ == "__main__":
    unittest.main()
