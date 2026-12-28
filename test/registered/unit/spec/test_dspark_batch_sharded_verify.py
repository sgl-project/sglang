# SPDX-License-Identifier: Apache-2.0
"""Round-trip TP4 row ownership, including padding and empty ranks."""

import unittest

import torch

from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    CYCLIC_MIN_BATCH,
    GAMMA,
    MAX_BATCH,
    STRIDE,
    WORLD,
    RequestLayout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestDSparkBatchShardedVerify(CustomTestCase):
    def test_single_owner_advances_rng_without_broadcast(self):
        from sglang.kernels.ops.speculative.dspark.dspark_accept import (
            draw_shared_uniform_samples,
        )

        # A single owner needs no process group, but must consume the
        # same draws as the unsplit sampler so later turns stay in sync.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            draft, bonus = draw_shared_uniform_samples(
                None, 1, GAMMA, torch.device("cpu")
            )
            following = torch.rand(1)
            torch.random.default_generator.manual_seed(7)
            self.assertTrue(torch.equal(draft, torch.rand(1, GAMMA)))
            self.assertTrue(torch.equal(bonus, torch.rand(1)))
            self.assertTrue(torch.equal(following, torch.rand(1)))

    def test_request_round_trip(self):
        for bs in range(1, MAX_BATCH + 1):
            with self.subTest(bs=bs):
                layouts = [
                    RequestLayout.build(
                        bs, r, cyclic=bs >= CYCLIC_MIN_BATCH, device="cpu"
                    )
                    for r in range(WORLD)
                ]
                reqs = torch.arange(bs)
                slots = torch.full((WORLD, layouts[0].capacity), -1)
                for r, layout in enumerate(layouts):
                    slots[r, : layout.size] = reqs[layout.local]
                gathered = slots.flatten()[layouts[0].decisions]
                self.assertTrue(torch.equal(gathered, reqs))
                for name, stride in (("target", STRIDE), ("draft", GAMMA)):
                    rows = torch.arange(bs * stride).reshape(bs, stride)
                    exchange = getattr(layouts[0], name)
                    sent = rows.flatten()[exchange.indices]
                    for received, layout in zip(
                        sent.split(exchange.counts.tolist()), layouts, strict=True
                    ):
                        self.assertTrue(
                            torch.equal(received, rows[layout.local].flatten())
                        )

    def test_graph_padding_is_trimmed_per_owner(self):
        for bs, padded in ((13, 16), (17, 20), (57, 64), (121, 128)):
            rows = torch.arange(padded * STRIDE).reshape(padded, STRIDE)
            rows[bs:] = -1
            for rank in range(WORLD):
                with self.subTest(bs=bs, padded=padded, rank=rank):
                    graph = RequestLayout.build(padded, rank, cyclic=True, device="cpu")
                    active = RequestLayout.build(bs, rank, cyclic=True, device="cpu")
                    sent = rows.flatten()[graph.target.indices]
                    received = sent.split(graph.target.counts.tolist())[rank]
                    self.assertTrue(
                        torch.equal(
                            received[: active.size * STRIDE],
                            rows[rank:bs:WORLD].flatten(),
                        )
                    )
                    # Unsupported sampling must recover the unpadded input
                    # order before the normal vocabulary gather.
                    self.assertTrue(
                        torch.equal(
                            sent[graph.restore[: bs * STRIDE]], rows[:bs].flatten()
                        )
                    )


if __name__ == "__main__":
    unittest.main()
