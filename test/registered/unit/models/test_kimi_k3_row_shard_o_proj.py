"""Chunked o_proj reduce-scatter must give each rank exactly the unchunked row shard."""

import unittest

import torch

from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import (
    reduce_scatter_rows_in_chunks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeReduceScatter:
    """Every rank's reduce-scatter calls, completed once all ranks issued them."""

    def __init__(self, world):
        self.world = world
        self.calls = {}

    def rank(self, rank):
        issued = iter(range(1 << 30))

        def reduce_scatter(out, partial):
            self.calls.setdefault(next(issued), []).append((rank, out, partial))

        return reduce_scatter

    def complete(self):
        for ranks in self.calls.values():
            assert len(ranks) == self.world, "a rank skipped a collective"
            total = sum(partial for _, _, partial in ranks)
            for rank, out, _ in ranks:
                out.copy_(total.view(self.world, -1, total.shape[1])[rank])


class TestReduceScatterRowsInChunks(CustomTestCase):
    def test_chunks_match_unchunked_shards(self):
        """Chunk [a, b) projects rows [a, b) of every rank's shard; a wrong row map
        sends the sum of other tokens to this rank's rows."""
        world, width, out_width = 4, 8, 6
        g = torch.Generator().manual_seed(0)
        # integer values keep every sum exact in any order
        weight = torch.randint(-3, 4, (out_width, width), generator=g).float()
        project = lambda x: x @ weight.T
        # padding rows; fewer rows a rank than chunks; one chunk
        for num_tokens, chunks in ((22, 3), (8, 3), (16, 1)):
            with self.subTest(num_tokens=num_tokens, chunks=chunks):
                xs = [
                    torch.randint(-3, 4, (num_tokens, width), generator=g).float()
                    for _ in range(world)
                ]
                fake = _FakeReduceScatter(world)
                outs = [
                    reduce_scatter_rows_in_chunks(
                        xs[rank],
                        num_tokens=num_tokens,
                        world=world,
                        chunks=chunks,
                        out_width=out_width,
                        project=project,
                        reduce_scatter=fake.rank(rank),
                        side_stream=None,
                    )
                    for rank in range(world)
                ]
                fake.complete()
                rows = -(-num_tokens // world)
                full = sum(project(x) for x in xs)
                full = torch.nn.functional.pad(
                    full, (0, 0, 0, rows * world - num_tokens)
                )
                for rank in range(world):
                    self.assertTrue(
                        torch.equal(outs[rank], full[rank * rows : (rank + 1) * rows])
                    )


if __name__ == "__main__":
    unittest.main()
