"""HIP race sampler, split-row argmax and draft-proposal paths.

The CUDA draft-sampling suite never enters these branches: they are gated on
``torch.version.hip``.
"""

import unittest
from unittest import mock

import numpy as np
import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd")

_IS_HIP = torch.cuda.is_available() and torch.version.hip is not None
VOCAB = 154880

if _IS_HIP:
    from sglang.kernels.ops.sampling import argmax_triton, gumbel_fused
    from sglang.kernels.ops.sampling.gumbel_fused import (
        race_sample,
        softmax_race_sample,
    )
    from sglang.kernels.ops.sampling.softmax_triton import temperature_softmax
    from sglang.srt.speculative import spec_utils
    from sglang.srt.speculative.spec_utils import fast_sample, sample_draft_proposal
    from sglang.srt.utils import set_random_seed


def _logits(rows, vocab=VOCAB, scale=3.0, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, vocab), generator=gen, device="cuda") * scale


def _temperatures(rows):
    return torch.linspace(0.6, 1.4, rows, device="cuda").unsqueeze(1)


def _uniform_probs(rows, vocab=VOCAB):
    return torch.full((rows, vocab), 1.0 / vocab, device="cuda")


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestRaceRng(CustomTestCase):
    """The race variates follow the default generator, in eager and graph replay."""

    def _draw(self, probs):
        return race_sample(probs)[1]

    def test_eager_follows_manual_seed(self):
        probs = _uniform_probs(64)
        torch.cuda.manual_seed(7)
        first, second = self._draw(probs), self._draw(probs)
        self.assertFalse(torch.equal(first, second))
        torch.cuda.manual_seed(7)
        self.assertTrue(torch.equal(self._draw(probs), first))
        self.assertTrue(torch.equal(self._draw(probs), second))

    def test_eager_follows_set_rng_state(self):
        probs = _uniform_probs(64)
        torch.cuda.manual_seed(11)
        self._draw(probs)
        state = torch.cuda.get_rng_state()
        want = self._draw(probs)
        torch.empty(1024, device="cuda").exponential_()
        torch.cuda.set_rng_state(state)
        self.assertTrue(torch.equal(self._draw(probs), want))

    def test_eager_shares_the_generator_with_torch_ops(self):
        # A race draw reserves generator offset, so the torch op after it moves too.
        torch.cuda.manual_seed(3)
        plain = torch.rand(8, device="cuda")
        torch.cuda.manual_seed(3)
        self._draw(_uniform_probs(4))
        self.assertFalse(torch.equal(torch.rand(8, device="cuda"), plain))

    def test_seeds_do_not_share_streams(self):
        probs = _uniform_probs(64)

        def draws(seed, n):
            torch.cuda.manual_seed(seed)
            return [self._draw(probs) for _ in range(n)]

        base = draws(1234, 2)
        self.assertFalse(torch.equal(draws(1234 + 2**31, 1)[0], base[0]))
        self.assertFalse(torch.equal(draws(1235, 1)[0], base[1]))
        high = draws(2**64 - 5, 2)  # a full 64-bit seed (torch.seed() range)
        self.assertFalse(torch.equal(high[0], high[1]))
        self.assertTrue(torch.equal(draws(2**64 - 5, 1)[0], high[0]))

    def test_graph_replay_draws_fresh_and_follows_set_random_seed(self):
        probs = _uniform_probs(64)
        set_random_seed(5)
        out = race_sample(probs)[1]  # eager warmup creates the graph counter
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = race_sample(probs)[1]

        def replay():
            graph.replay()
            return out.clone()

        set_random_seed(5)
        first, second = replay(), replay()
        self.assertFalse(torch.equal(first, second))
        set_random_seed(5)
        self.assertTrue(torch.equal(replay(), first))
        self.assertTrue(torch.equal(replay(), second))
        set_random_seed(6)
        self.assertFalse(torch.equal(replay(), first))
        # A plain torch reseed with another seed re-keys replays at the next eager draw.
        torch.cuda.manual_seed(5)
        self._draw(probs)
        self.assertTrue(torch.equal(replay(), first))

    def test_graph_and_eager_draw_apart(self):
        probs = _uniform_probs(64)
        set_random_seed(9)
        eager = self._draw(probs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = race_sample(probs)[1]
        set_random_seed(9)
        graph.replay()
        self.assertFalse(torch.equal(out, eager))


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestRaceSample(CustomTestCase):
    def test_frequencies_match_probs(self):
        # Every row is its own draw, so row frequencies estimate probs.
        rows, vocab = 1 << 16, 20000  # 3 splits
        p = torch.zeros(vocab, device="cuda")
        p[[0, 9000, 19999]] = torch.tensor([0.5, 0.3, 0.2], device="cuda")
        torch.cuda.manual_seed(0)
        index = race_sample(p.expand(rows, vocab).contiguous())[1].view(-1)
        counts = torch.bincount(index, minlength=vocab).float() / rows
        self.assertEqual(int(counts.count_nonzero()), 3)
        for token, want in ((0, 0.5), (9000, 0.3), (19999, 0.2)):
            sigma = (want * (1 - want) / rows) ** 0.5
            self.assertLess(abs(counts[token].item() - want), 5 * sigma)

    def test_greedy_rows_nan_and_ties(self):
        rows = 6
        probs = torch.softmax(_logits(rows), dim=-1)
        probs[1, [17, VOCAB - 1]] = 1.0  # tie across splits: first index wins
        probs[2, : VOCAB // 2] = float("nan")  # NaNs never win
        probs[3] = float("nan")
        probs[3, 12345] = 0.25
        top_ks = torch.tensor([1, 1, 1, 20, 20, 1], dtype=torch.int32, device="cuda")
        torch.cuda.manual_seed(0)
        p, index = race_sample(probs, top_ks)
        index = index.view(-1)
        self.assertEqual(index[1].item(), 17)
        self.assertGreaterEqual(index[2].item(), VOCAB // 2)
        self.assertEqual(index[3].item(), 12345)
        for row in (0, 1, 2, 5):
            finite = torch.nan_to_num(probs[row], nan=-1.0)
            self.assertEqual(index[row].item(), int(torch.argmax(finite)))
        self.assertTrue(torch.equal(p.view(-1), probs.gather(1, index[:, None])[:, 0]))

    def test_writes_positions_and_draft_tokens(self):
        rows, steps = 5, 4
        probs = torch.softmax(_logits(rows), dim=-1)
        positions = torch.arange(rows, dtype=torch.int64, device="cuda") * 10
        tokens = torch.full((rows, steps), -1, dtype=torch.int64, device="cuda")
        torch.cuda.manual_seed(2)
        _, index = race_sample(
            probs, positions=positions, draft_tokens=tokens, draft_token_column=2
        )
        self.assertTrue(torch.equal(tokens[:, 2:3], index))
        self.assertTrue(torch.all(tokens[:, [0, 1, 3]] == -1))
        want = torch.arange(rows, device="cuda") * 10 + 1
        self.assertTrue(torch.equal(positions, want))

    def test_softmax_race_matches_two_step(self):
        rows = 48
        logits, temps = _logits(rows), _temperatures(rows)
        top_ks = torch.full((rows,), 20, dtype=torch.int32, device="cuda")
        top_ks[::7] = 1
        torch.cuda.manual_seed(4)
        fused = softmax_race_sample(logits, temps, top_ks)
        self.assertIsNotNone(fused)
        torch.cuda.manual_seed(4)
        probs = temperature_softmax(logits, temps)
        two_step = (probs, *race_sample(probs, top_ks))
        for got, want in zip(fused, two_step):
            self.assertTrue(torch.equal(got, want))

    def test_softmax_race_matches_two_step_in_graph_replay(self):
        rows = 48
        logits, temps = _logits(rows), _temperatures(rows)
        softmax_race_sample(logits, temps)  # eager warmup creates the graph counter
        fused_graph, two_step_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fused_graph):
            fused = softmax_race_sample(logits, temps)
        with torch.cuda.graph(two_step_graph):
            probs = temperature_softmax(logits, temps)
            two_step = (probs, *race_sample(probs))
        for _ in range(2):
            gumbel_fused.reset_rng_state()
            fused_graph.replay()
            gumbel_fused.reset_rng_state()
            two_step_graph.replay()
            for got, want in zip(fused, two_step):
                self.assertTrue(torch.equal(got, want))

    def test_fast_sample_takes_race(self):
        probs = torch.softmax(_logits(16), dim=-1)
        torch.cuda.manual_seed(8)
        with mock.patch.object(
            gumbel_fused, "race_sample", wraps=gumbel_fused.race_sample
        ) as race:
            p, index = fast_sample(probs)
        self.assertEqual(race.call_count, 1)
        torch.cuda.manual_seed(8)
        want_p, want_index = race_sample(probs)
        self.assertTrue(torch.equal(index, want_index))
        self.assertTrue(torch.equal(p, want_p))


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestDirectOutput(CustomTestCase):
    """A matching ``out`` on another device takes the copy fallback."""

    def _other_devices(self):
        devices = [torch.device("cpu")]
        if torch.cuda.device_count() > 1:
            devices.append(torch.device("cuda", 1))
        return devices

    def test_temperature_softmax(self):
        rows = 8
        logits, temps = _logits(rows), _temperatures(rows)
        want = torch.softmax(logits / temps, dim=-1)
        for device in self._other_devices():
            with self.subTest(device=str(device)):
                out = torch.full((rows, VOCAB), -1.0, device=device)
                probs = temperature_softmax(logits, temps, out=out)
                self.assertIsNot(probs, out)
                self.assertTrue(torch.all(out == -1.0))
                torch.testing.assert_close(probs, want, rtol=2e-5, atol=1e-7)
                self.assertIs(sampling_softmax(logits, temps, out=out), out)
                torch.testing.assert_close(out, want.to(device), rtol=2e-5, atol=1e-7)

    def test_softmax_race_sample(self):
        rows = 8
        logits, temps = _logits(rows), _temperatures(rows)
        for device in self._other_devices():
            with self.subTest(device=str(device)):
                out = torch.empty((rows, VOCAB), device=device)
                self.assertIsNone(softmax_race_sample(logits, temps, out=out))

    def test_same_device_out_is_written_in_place(self):
        rows, steps = 8, 3
        logits, temps = _logits(rows), _temperatures(rows)
        buffer = torch.empty((rows, steps, VOCAB), device="cuda")
        probs = temperature_softmax(logits, temps, out=buffer[:, 1])
        self.assertEqual(probs.data_ptr(), buffer[:, 1].data_ptr())
        fused = softmax_race_sample(logits, temps, out=buffer[:, 2])
        self.assertEqual(fused[0].data_ptr(), buffer[:, 2].data_ptr())


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestDraftProposal(CustomTestCase):
    """The topk=1 draft chain: one persistent q buffer, tokens and positions
    written by the sampler, and each q the one its token was drawn from."""

    def _chain(self, logits, temps, top_ks, use_buffer):
        rows, steps = logits.shape[1], logits.shape[0]
        buffer = (
            torch.empty((rows, steps, VOCAB), device="cuda") if use_buffer else None
        )
        positions = torch.zeros(rows, dtype=torch.int64, device="cuda")
        tokens = torch.full((rows, steps), -1, dtype=torch.int64, device="cuda")
        qs = []
        for step in range(steps):
            q, p, index = sample_draft_proposal(
                logits[step],
                temps,
                top_ks,
                advance_positions=positions,
                draft_tokens=tokens,
                draft_token_column=step,
                probs_out=buffer[:, step] if use_buffer else None,
            )
            if use_buffer:
                self.assertEqual(q.data_ptr(), buffer[:, step].data_ptr())
            self.assertTrue(torch.equal(tokens[:, step : step + 1], index))
            self.assertTrue(torch.equal(p, q.gather(1, index)))
            qs.append(q)
        self.assertTrue(torch.all(positions == steps))
        return qs, tokens

    def test_persistent_buffer_matches_unbuffered_chain(self):
        rows, steps = 32, 3
        logits = torch.stack([_logits(rows, seed=s) for s in range(steps)])
        temps = _temperatures(rows)
        top_ks = torch.full((rows,), 20, dtype=torch.int32, device="cuda")
        top_ks[::5] = 1
        torch.cuda.manual_seed(21)
        qs, tokens = self._chain(logits, temps, top_ks, use_buffer=True)
        torch.cuda.manual_seed(21)
        ref_qs, ref_tokens = self._chain(logits, temps, top_ks, use_buffer=False)
        self.assertTrue(torch.equal(tokens, ref_tokens))
        for q, ref_q in zip(qs, ref_qs):
            self.assertTrue(torch.equal(q, ref_q))
        for step in range(steps):
            want = torch.softmax(logits[step] / temps, dim=-1)
            torch.testing.assert_close(qs[step], want, rtol=2e-5, atol=1e-7)
        greedy = torch.argmax(logits[:, ::5], dim=-1).T
        self.assertTrue(torch.equal(tokens[::5], greedy))

    def test_tokens_are_drawn_from_the_returned_q(self):
        rows = 32
        logits, temps = _logits(rows), _temperatures(rows)
        torch.cuda.manual_seed(13)
        q, _, index = sample_draft_proposal(logits, temps, None)
        torch.cuda.manual_seed(13)
        _, want = race_sample(q)
        self.assertTrue(torch.equal(index, want))

    def test_unfused_fallback_writes_chain(self):
        # SGLANG_OPT_USE_GUMBEL_SAMPLE=0 leaves the race; the chain is still written.
        rows = 8
        logits, temps = _logits(rows), _temperatures(rows)
        positions = torch.zeros(rows, dtype=torch.int64, device="cuda")
        tokens = torch.full((rows, 2), -1, dtype=torch.int64, device="cuda")
        with mock.patch.object(
            spec_utils.envs.SGLANG_OPT_USE_GUMBEL_SAMPLE, "get", return_value=False
        ):
            _, _, index = sample_draft_proposal(
                logits,
                temps,
                None,
                advance_positions=positions,
                draft_tokens=tokens,
                draft_token_column=1,
            )
        self.assertTrue(torch.equal(tokens[:, 1:2], index))
        self.assertTrue(torch.all(positions == 1))


def _first_argmax(x: torch.Tensor) -> torch.Tensor:
    """torch.argmax's rule, spelled out: the first NaN, else the first maximum."""
    a = x.float().cpu().numpy()
    nan = np.isnan(a)
    first_nan = nan.argmax(axis=1)
    first_max = np.where(nan, -np.inf, a).argmax(axis=1)
    return torch.from_numpy(np.where(nan.any(axis=1), first_nan, first_max))


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestRowArgmax(CustomTestCase):
    def _check(self, x):
        self.assertTrue(argmax_triton.can_row_argmax(x))
        got = sampling_argmax(x)
        self.assertEqual(got.dtype, torch.int64)
        self.assertTrue(torch.equal(got.cpu(), _first_argmax(x)))
        self.assertTrue(torch.equal(got, torch.argmax(x, dim=-1)))

    def test_random_rows(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for rows, vocab in ((1, 8192), (15, 154880), (96, 154880), (7, 262145)):
                with self.subTest(dtype=dtype, rows=rows, vocab=vocab):
                    self._check(_logits(rows, vocab).to(dtype))

    def test_ties_infs_and_nans(self):
        x = _logits(8)
        x[0, [5, 4096, VOCAB - 1]] = 100.0  # ties within and across splits
        x[1].fill_(-float("inf"))
        x[2].fill_(1.0)
        x[3, [70000, 90000]] = float("nan")  # the first NaN wins
        x[3, 10] = float("inf")
        x[4] = float("nan")
        x[5, VOCAB - 1] = float("inf")
        x[6, [0, 3]] = float("inf")
        self._check(x)
        self._check(x.bfloat16())

    def test_strided_rows(self):
        x = _logits(12, VOCAB + 64)[:, :VOCAB]
        self.assertFalse(x.is_contiguous())
        self._check(x)


if __name__ == "__main__":
    unittest.main()
