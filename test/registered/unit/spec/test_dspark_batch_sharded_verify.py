import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    _accept_coins,
    _gather_decisions,
    exchange_draft_logits,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkBatchShardedVerify(unittest.TestCase):
    def test_transpose_and_restore(self):
        world, width = 4, 13
        for bs in (16, 17, 18, 19, 43, 96, 127, 192):
            for gamma in (3, 7):
                with self.subTest(bs=bs, gamma=gamma):
                    rows = (bs + world - 1) // world
                    logits = torch.arange(bs * gamma * world * width).reshape(
                        bs, gamma, world * width
                    )
                    # Sending a column view exercises non-contiguous input.
                    columns = logits.split(width, dim=-1)
                    padded = torch.cat((logits, logits[: rows * world - bs]))
                    lengths = torch.arange(bs, dtype=torch.int32) % (gamma + 1)
                    tokens = torch.arange(bs, dtype=torch.int64) + 170000
                    answers = torch.stack((lengths, tokens), dim=1)
                    for rank in range(world):
                        owned = slice(rank * rows, (rank + 1) * rows)

                        def exchange(out, data):
                            self.assertTrue(data.is_contiguous())
                            self.assertTrue(
                                torch.equal(data, padded.chunk(world, dim=-1)[rank])
                            )
                            received = torch.cat(padded[owned].chunk(world, dim=-1))
                            out.copy_(received)

                        def gather(data, dim):
                            self.assertEqual(dim, 0)
                            self.assertEqual(data.shape, (rows, 2))
                            self.assertTrue(
                                torch.equal(data[: len(answers[owned])], answers[owned])
                            )
                            return torch.nn.functional.pad(
                                answers, (0, 0, 0, rows * world - bs)
                            )

                        group = SimpleNamespace(
                            world_size=world,
                            rank_in_group=rank,
                            all_to_all_single=exchange,
                            all_gather=gather,
                        )
                        result = exchange_draft_logits(group, columns[rank], rows)
                        self.assertTrue(
                            torch.equal(result, logits[owned].flatten(0, 1))
                        )
                        decisions = _gather_decisions(
                            group, bs, rows, lengths[owned], tokens[owned]
                        )
                        for actual, expected in zip(
                            decisions, (lengths, tokens, torch.zeros_like(lengths))
                        ):
                            self.assertTrue(actual.is_contiguous())
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_rank_zero_coins_and_rng_advance(self):
        bs, gamma = 17, 7
        coins = torch.linspace(0.01, 0.99, bs * (gamma + 1))
        group = Mock()
        group.broadcast.side_effect = lambda data, src: data.copy_(coins)
        with torch.random.fork_rng(devices=[]):
            state = torch.get_rng_state()
            torch.rand((bs, gamma), dtype=torch.float32)
            torch.rand((bs,), dtype=torch.float32)
            expected = torch.get_rng_state()
            torch.set_rng_state(state)
            accept, final = _accept_coins(group, bs, gamma, torch.device("cpu"))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected))
        self.assertEqual(group.broadcast.call_args.kwargs, {"src": 0})
        self.assertTrue(torch.equal(accept, coins[:-bs].reshape(bs, gamma)))
        self.assertTrue(torch.equal(final, coins[-bs:]))


if __name__ == "__main__":
    unittest.main()
