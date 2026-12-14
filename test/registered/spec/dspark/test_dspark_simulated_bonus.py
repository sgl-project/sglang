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


def _info(temps, need_top_p=False):
    return types.SimpleNamespace(
        temperatures=torch.tensor(temps, device="cuda"),
        facts=SamplingFacts(need_top_p=need_top_p),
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

    def test_reused_target_probs_reads_the_simulated_row(self):
        # One-hot rows: the bonus must be the hot token of the row at correct_len.
        bs, rows, vocab = 4, 6, 1000
        hot = torch.randint(0, vocab, (bs, rows), device="cuda")
        target_probs = torch.zeros(bs, rows, vocab, device="cuda")
        target_probs.scatter_(-1, hot.unsqueeze(-1), 1.0)
        correct_len = torch.tensor([0, 5, 2, 3], device="cuda", dtype=torch.int32)
        out = sample_simulated_bonus(
            target_logits=torch.randn(bs * rows, vocab, device="cuda"),
            correct_len=correct_len,
            greedy_bonus=torch.zeros(bs, dtype=torch.int64, device="cuda"),
            sampling_info=_info([1.0] * bs, need_top_p=True),
            bs=bs,
            verify_num_draft_tokens=rows,
            seed=0,
            target_probs=target_probs,
        )
        self.assertEqual(out.dtype, torch.int64)
        self.assertTrue(torch.equal(out, hot[torch.arange(bs), correct_len.long()]))

    def test_reused_target_probs_matches_their_distribution(self):
        # A top-p-truncated distribution (zeros past the nucleus) is sampled as given.
        torch.manual_seed(3)
        vocab, n = 8, 200_000
        want = torch.tensor([0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0], device="cuda")
        target_probs = want.repeat(n, 1).view(n, 1, vocab)
        out = sample_simulated_bonus(
            target_logits=torch.zeros(n, vocab, device="cuda"),
            correct_len=torch.zeros(n, dtype=torch.int32, device="cuda"),
            greedy_bonus=torch.zeros(n, dtype=torch.int64, device="cuda"),
            sampling_info=_info([1.0] * n, need_top_p=True),
            bs=n,
            verify_num_draft_tokens=1,
            seed=3,
            target_probs=target_probs,
        )
        freq = torch.bincount(out, minlength=vocab).float() / n
        self.assertEqual(freq[4:].sum().item(), 0.0)
        self.assertLess((freq - want).abs().max().item(), 5e-3)

    def test_invalid_row_raises_reused_or_rebuilt(self):
        # A row the constraints emptied must fail the draw, never yield a token.
        # On CPU: the CUDA check is a device-side assert that ends the process's context.
        bs, rows, vocab = 2, 3, 16
        correct_len = torch.tensor([1, 2], dtype=torch.int32)
        info = types.SimpleNamespace(
            temperatures=torch.ones(bs, 1),
            min_ps=torch.full((bs,), 0.1),
            facts=SamplingFacts(need_min_p=True),
        )
        for name, bad in (("nan", float("nan")), ("zero", 0.0)):
            target_probs = torch.full((bs, rows, vocab), 1.0 / vocab)
            target_probs[1, 2] = bad
            logits = torch.zeros(bs * rows, vocab)
            # No allowed token (all -inf) rebuilds to a NaN row.
            logits[1 * rows + 2] = bad if name == "nan" else float("-inf")
            for reused in (target_probs, None):
                with self.subTest(row=name, reused=reused is not None):
                    with self.assertRaisesRegex(RuntimeError, "multinomial|nan"):
                        sample_simulated_bonus(
                            target_logits=logits,
                            correct_len=correct_len,
                            greedy_bonus=torch.zeros(bs, dtype=torch.int64),
                            sampling_info=info,
                            bs=bs,
                            verify_num_draft_tokens=rows,
                            seed=0,
                            target_probs=reused,
                        )


if __name__ == "__main__":
    unittest.main()
