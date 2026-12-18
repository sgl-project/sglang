import types
import unittest

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components.dspark_verify import (
    sample_simulated_bonus,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


def _info(temps):
    return types.SimpleNamespace(
        temperatures=torch.tensor(temps, device="cuda"),
        facts=SamplingFacts(),
    )


class TestSimulatedBonus(unittest.TestCase):
    def test_picks_row_at_correct_len(self):
        torch.manual_seed(0)
        bs, rows, vocab = 3, 6, 1000
        logits = torch.randn(bs * rows, vocab, device="cuda")
        correct_len = torch.tensor([0, 5, 2], device="cuda", dtype=torch.int32)
        greedy_bonus = torch.zeros(bs, dtype=torch.int64, device="cuda")
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=greedy_bonus,
            sampling_info=_info([1e-6] * bs),
            bs=bs,
            verify_num_draft_tokens=rows,
            seed=0,
        )
        ref = logits.view(bs, rows, vocab).argmax(-1)[
            torch.arange(bs), correct_len.long()
        ]
        self.assertEqual(out.dtype, torch.int64)
        self.assertTrue(torch.equal(out, ref))

    def test_bf16_full_vocab_low_temperature(self):
        torch.manual_seed(2)
        bs, rows, vocab = 8, 6, 129280
        logits = torch.randn(bs * rows, vocab, device="cuda", dtype=torch.bfloat16)
        correct_len = torch.randint(0, rows, (bs,), device="cuda", dtype=torch.int64)
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=torch.zeros(bs, dtype=torch.int64, device="cuda"),
            sampling_info=_info([1e-6] * bs),
            bs=bs,
            verify_num_draft_tokens=rows,
            seed=0,
        )
        picked_rows = logits.float().view(bs, rows, vocab)[
            torch.arange(bs), correct_len
        ]
        # bf16 logits can tie at the row max; any tied token is a valid argmax.
        picked = picked_rows.gather(1, out.view(-1, 1)).squeeze(1)
        self.assertTrue(torch.equal(picked, picked_rows.max(dim=-1).values))

    def test_matches_softmax_distribution(self):
        torch.manual_seed(1)
        vocab, n = 8, 200_000
        base = torch.randn(vocab, device="cuda")
        logits = base.repeat(n, 1)
        correct_len = torch.zeros(n, dtype=torch.int32, device="cuda")
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=torch.zeros(n, dtype=torch.int64, device="cuda"),
            sampling_info=_info([0.7] * n),
            bs=n,
            verify_num_draft_tokens=1,
            seed=1,
        )
        freq = torch.bincount(out, minlength=vocab).float() / n
        want = torch.softmax(base / 0.7, dim=-1)
        self.assertLess((freq - want).abs().max().item(), 5e-3)


class TestSimulatedBonusPartialsOut(unittest.TestCase):
    """out=: caller-owned partial buffers (for a launch that must not allocate) get
    the same partials, bit for bit, in their first bs rows; rows past them stay
    untouched."""

    def test_out_buffers_get_the_same_partials(self):
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
            simulated_bonus_partials_width,
        )

        g = torch.Generator(device="cuda").manual_seed(0)
        for bs, rows, vocab in ((1, 4, 1000), (5, 6, 129280), (3, 1, 4096 * 3 + 7)):
            with self.subTest(bs=bs, rows=rows, vocab=vocab):
                logits = torch.randn(
                    bs * rows, vocab, generator=g, device="cuda", dtype=torch.float32
                )
                kw = dict(
                    target_logits=logits,
                    correct_len=torch.randint(
                        0, rows, (bs,), generator=g, device="cuda"
                    ),
                    temperatures=torch.tensor(
                        [0.0, 0.7, 1.3, 1.0, 0.0][:bs], device="cuda"
                    ),
                    seed=torch.tensor([1234], device="cuda"),
                    bs=bs,
                    rows_per_request=rows,
                )
                want_val, want_idx = simulated_bonus_partials_graph(**kw)
                nsplit = simulated_bonus_partials_width(vocab)
                self.assertEqual(want_val.shape, (bs, nsplit))
                # max_bs rows, poisoned past bs
                val = torch.full((bs + 2, nsplit), -7.0, device="cuda")
                idx = torch.full((bs + 2, nsplit), -7, dtype=torch.int32, device="cuda")
                got_val, got_idx = simulated_bonus_partials_graph(**kw, out=(val, idx))
                self.assertEqual(got_val.data_ptr(), val.data_ptr())
                self.assertEqual(got_idx.data_ptr(), idx.data_ptr())
                self.assertTrue(torch.equal(got_val, want_val))
                self.assertTrue(torch.equal(got_idx, want_idx))
                self.assertTrue(bool((val[bs:] == -7.0).all()))
                self.assertTrue(bool((idx[bs:] == -7).all()))

    def test_out_buffers_of_the_wrong_width_are_refused(self):
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
            simulated_bonus_partials_width,
        )

        vocab, bs = 10000, 2
        nsplit = simulated_bonus_partials_width(vocab)
        with self.assertRaises(AssertionError):
            simulated_bonus_partials_graph(
                target_logits=torch.randn(bs, vocab, device="cuda"),
                correct_len=torch.zeros(bs, dtype=torch.int64, device="cuda"),
                temperatures=torch.ones(bs, device="cuda"),
                seed=torch.tensor([1], device="cuda"),
                bs=bs,
                rows_per_request=1,
                out=(
                    torch.empty(bs, nsplit + 1, device="cuda"),
                    torch.empty(bs, nsplit + 1, dtype=torch.int32, device="cuda"),
                ),
            )


if __name__ == "__main__":
    unittest.main()
