import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    _accept_coins,
    _gather_decisions,
    exchange_draft_logits,
    supports_batch_sharded_verify,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkBatchShardedVerify(unittest.TestCase):
    def test_dispatch_boundaries(self):
        def eligible(
            bs,
            gamma,
            *,
            world=4,
            width=50016,
            dtype=torch.bfloat16,
            filtered=None,
            **changes,
        ):
            facts = dict(
                need_top_p=True,
                need_top_k=False,
                need_min_p=False,
                any_greedy=False,
                seeded=False,
                edits_logits=False,
            )
            facts.update(changes)
            info = SimpleNamespace(
                facts=SimpleNamespace(**facts),
                request_filtered_rows=filtered,
                vocab_size=200064,
            )
            gather = NcclVocabGather(SimpleNamespace(world_size=world))
            block = SimpleNamespace(
                greedy_draft=False,
                vocab_shard=SimpleNamespace(gather=gather),
                corrected_logits=torch.empty(
                    bs, gamma, width, dtype=dtype, device="meta"
                ),
            )
            return supports_batch_sharded_verify(
                bs=bs, gamma=gamma, draft_block=block, sampling_info=info
            )

        for gamma, minimum in ((3, 32), (7, 16)):
            with self.subTest(gamma=gamma):
                self.assertFalse(eligible(minimum - 1, gamma))
                self.assertTrue(eligible(minimum, gamma))
                self.assertTrue(eligible(minimum + 1, gamma))
        self.assertFalse(eligible(96, 5))
        for changes in (
            dict(world=8),
            dict(width=50015),
            dict(dtype=torch.float16),
            dict(filtered=object()),
            dict(need_top_p=False),
            dict(need_top_k=True),
            dict(need_min_p=True),
            dict(any_greedy=True),
            dict(seeded=True),
            dict(edits_logits=True),
        ):
            with self.subTest(changes=changes):
                self.assertFalse(eligible(96, 3, **changes))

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
