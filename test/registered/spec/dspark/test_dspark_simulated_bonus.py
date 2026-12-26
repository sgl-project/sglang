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

    def test_nan_row_returns_a_vocab_id(self):
        # A NaN row must not return the `vocab` sentinel: the next draft step
        # gathers the bonus from the Markov embedding on every TP rank.
        torch.manual_seed(3)
        bs, rows, vocab = 3, 6, 163840
        logits = torch.randn(bs * rows, vocab, device="cuda")
        correct_len = torch.tensor([3, 3, 3], device="cuda")
        logits[1 * rows + 3] = float("nan")
        logits[2 * rows + 3, 777] = float("nan")
        finite_argmax = int(logits[0 * rows + 3].argmax())
        for temp in (0.0, 1e-6, 0.7):
            out = sample_simulated_bonus(
                target_logits=logits,
                correct_len=correct_len,
                greedy_bonus=torch.zeros(bs, dtype=torch.int64, device="cuda"),
                sampling_info=_info([temp] * bs),
                bs=bs,
                verify_num_draft_tokens=rows,
                seed=0,
            )
            # A NaN wins at its lowest index, as torch.argmax picks it.
            self.assertEqual(out[1:].tolist(), [0, 777])
            if temp < 0.5:
                self.assertEqual(int(out[0]), finite_argmax)
            else:
                self.assertTrue(0 <= int(out[0]) < vocab)


if __name__ == "__main__":
    unittest.main()
