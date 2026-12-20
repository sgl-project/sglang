"""CPU unit tests for Sampler returned logprobs via F.log_softmax."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import (
    OutputLogprobProcessor,
    compute_spec_logprobs,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_sampler(
    *,
    enable_deterministic: bool = False,
    rl_on_policy_target=None,
) -> Sampler:
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = None
    s.cp_sync_group = None
    s.rl_on_policy_target = rl_on_policy_target
    s.enable_deterministic = enable_deterministic
    s.use_log_softmax_logprob = rl_on_policy_target is not None
    s.use_ascend_backend = False
    s.sampling_mask_max_tokens = 0
    s.output_logprob_processor = OutputLogprobProcessor()
    return s


def _make_sampling_info(
    batch_size: int,
    *,
    temperature: float = 1.0,
    is_all_greedy: bool = False,
    sampling_seeds=None,
):
    return SimpleNamespace(
        facts=SamplingFacts(all_greedy=is_all_greedy, any_greedy=is_all_greedy),
        is_all_greedy=is_all_greedy,
        temperatures=torch.full((batch_size, 1), temperature, dtype=torch.float32),
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        grammars=None,
        sampling_seeds=sampling_seeds,
    )


def _top_k_batch(temperature, mixed):
    # Explicit top_k=1 keeps the caller's positive temperature, unlike T=0.
    if not mixed and temperature == 1.0:
        return SamplingBatchInfo.greedy(1, vocab_size=2, device="cpu")
    ks = [1, 2] if mixed else [1]
    return SamplingBatchInfo(
        vocab_size=2,
        device="cpu",
        temperatures=torch.tensor([[temperature], [1.0]])[: len(ks)],
        top_ks=torch.tensor(ks, dtype=torch.int32),
        top_ps=torch.ones(len(ks)),
        min_ps=torch.zeros(len(ks)),
        facts=SamplingFacts.from_top_ks(1, max(ks), need_top_p=False, need_min_p=False),
    )


class TestSamplerLogprobs(unittest.TestCase):
    def test_top_k_one_logprobs_are_independent_of_batchmates(self):
        logits = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
        with (
            mock.patch.object(sampler_module, "get_exec") as config,
            torch.random.fork_rng(devices=[]),
        ):
            config.return_value.kernel.sampling_backend = "pytorch"
            for temp in (0.5, 1.0, 1.5):
                expected = torch.log_softmax(logits[0] / temp, dim=-1)
                for mixed in (True, False):
                    with self.subTest(temp=temp, mixed=mixed):
                        n = 2 if mixed else 1
                        out = LogitsProcessorOutput(
                            next_token_logits=logits[:n].clone()
                        )
                        tokens = _make_sampler().forward(
                            out,
                            _top_k_batch(temp, mixed),
                            return_logprob=True,
                            top_logprobs_nums=[2] * n,
                            token_ids_logprobs=[[1, 0]] * n,
                            positions=torch.zeros(n, dtype=torch.int64),
                        )
                        self.assertEqual(tokens[0].item(), 0)
                        torch.testing.assert_close(
                            out.next_token_logprobs[0], expected[0]
                        )
                        torch.testing.assert_close(
                            out.next_token_top_logprobs_val[0], expected
                        )
                        torch.testing.assert_close(
                            out.next_token_token_ids_logprobs_val[0], expected.flip(0)
                        )

    def test_greedy_logprob_modes_keep_argmax(self):
        logits = torch.tensor([[2.01, 1.03]])
        info = _top_k_batch(0.7, False)
        before_watermark = logits.flip(1)
        for mode in ("original", "watermark", "fsdp", "no_logprob"):
            with (
                self.subTest(mode=mode),
                mock.patch.object(
                    sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", mode == "original"
                ),
            ):
                out = LogitsProcessorOutput(next_token_logits=logits.clone())
                sampler = _make_sampler(
                    enable_deterministic=True,
                    rl_on_policy_target="fsdp" if mode == "fsdp" else None,
                )
                tokens = sampler.forward(
                    out,
                    info,
                    return_logprob=mode != "no_logprob",
                    top_logprobs_nums=[0],
                    token_ids_logprobs=[None],
                    positions=torch.zeros(1, dtype=torch.int64),
                    logprob_logits=before_watermark if mode == "watermark" else None,
                )
                self.assertEqual(tokens.item(), 0)
                if mode == "no_logprob":
                    self.assertIsNone(out.next_token_logprobs)
                    continue
                if mode == "fsdp":
                    source = (logits.bfloat16() / info.temperatures).bfloat16()
                elif mode == "watermark":
                    source = before_watermark / info.temperatures
                else:
                    source = logits
                torch.testing.assert_close(
                    out.next_token_logprobs, torch.log_softmax(source, dim=-1)[:, 0]
                )

    def test_spec_top_k_one_uses_request_temperature_for_each_position(self):
        logits = torch.tensor([[2.0, 1.0], [1.0, 3.0]])
        for mixed in (True, False):
            n = 2 if mixed else 1
            batch = SimpleNamespace(
                seq_lens=[4] * n,
                sampling_info=_top_k_batch(0.5, mixed),
                top_logprobs_nums=[2] * n,
                token_ids_logprobs=[[1, 0]] * n,
            )
            for original in (True, False):
                with (
                    self.subTest(mixed=mixed, original=original),
                    envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(original),
                ):
                    out = LogitsProcessorOutput(next_token_logits=logits.repeat(n, 1))
                    compute_spec_logprobs(
                        batch,
                        out,
                        out.next_token_logits,
                        torch.tensor([0, 1] * n),
                        width=2,
                    )
                    expected = torch.log_softmax(
                        logits if original else logits / 0.5, dim=-1
                    )
                    torch.testing.assert_close(
                        out.next_token_logprobs[0], expected.diagonal()
                    )
                    torch.testing.assert_close(
                        out.next_token_top_logprobs_val[:2], expected.topk(2).values
                    )
                    torch.testing.assert_close(
                        torch.stack(out.next_token_token_ids_logprobs_val[:2]),
                        expected.flip(1),
                    )

    def test_nondeterministic_t1_matches_log_softmax_and_greedy_bit_exact(self):
        gen = torch.Generator().manual_seed(0)
        # Include large dynamic range across rows to expose log(softmax(x)) vs F.log_softmax drift.
        logits = torch.randn((8, 2048), generator=gen, dtype=torch.float32) * 8.0
        expected_logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
        probe_ids = [list(range(0, 2048, 32)) for _ in range(logits.shape[0])]

        greedy_out = LogitsProcessorOutput(next_token_logits=logits.clone())
        _make_sampler(enable_deterministic=False).forward(
            greedy_out,
            _make_sampling_info(logits.shape[0], temperature=1.0, is_all_greedy=True),
            return_logprob=True,
            top_logprobs_nums=[0] * logits.shape[0],
            token_ids_logprobs=probe_ids,
            positions=torch.zeros(logits.shape[0], dtype=torch.int64),
        )

        sampled_out = LogitsProcessorOutput(next_token_logits=logits.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            sampled_tokens = _make_sampler(enable_deterministic=False).forward(
                sampled_out,
                _make_sampling_info(
                    logits.shape[0], temperature=1.0, is_all_greedy=False
                ),
                return_logprob=True,
                top_logprobs_nums=[0] * logits.shape[0],
                token_ids_logprobs=probe_ids,
                positions=torch.zeros(logits.shape[0], dtype=torch.int64),
            )

        expected_selected = expected_logprobs[
            torch.arange(logits.shape[0]), sampled_tokens
        ]
        self.assertTrue(
            torch.equal(sampled_out.next_token_logprobs, expected_selected),
            f"max abs diff: {(sampled_out.next_token_logprobs - expected_selected).abs().max().item()}",
        )
        for row, (got, greedy_got) in enumerate(
            zip(
                sampled_out.next_token_token_ids_logprobs_val,
                greedy_out.next_token_token_ids_logprobs_val,
                strict=True,
            )
        ):
            self.assertEqual(
                got.tolist(),
                greedy_got.tolist(),
                f"row {row} T=1.0 decode token_ids_logprobs drifted from greedy F.log_softmax",
            )

    def test_nondeterministic_low_prob_tokens_do_not_underflow_to_finfo_min(self):
        # Softmax underflows to 0.0 in fp32 when (logit - max) < -88.7, so log(probs)
        # produces -inf (clamped to finfo.min ~= -3.4e38) instead of the true logprob.
        logits = torch.tensor(
            [[0.0, -100.0, -250.0, -10.0], [10.0, -120.0, 9.0, -500.0]],
            dtype=torch.float32,
        )
        expected = torch.nn.functional.log_softmax(logits, dim=-1)
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            _make_sampler(enable_deterministic=False).forward(
                out,
                _make_sampling_info(2, temperature=1.0, is_all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=[0, 0],
                token_ids_logprobs=[[0, 1, 2, 3], [0, 1, 2, 3]],
                positions=torch.zeros(2, dtype=torch.int64),
            )

        for row in range(2):
            got = out.next_token_token_ids_logprobs_val[row]
            self.assertTrue(
                torch.equal(got, expected[row]),
                f"row {row}: got {got.tolist()}, expected {expected[row].tolist()}",
            )

    def test_nondeterministic_temperature_scaling_matches_log_softmax(self):
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 5.0
        for temp in (0.7, 1.5):
            with self.subTest(temperature=temp):
                expected = torch.nn.functional.log_softmax(logits / temp, dim=-1)
                out = LogitsProcessorOutput(next_token_logits=logits.clone())
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(123)
                    tokens = _make_sampler(enable_deterministic=False).forward(
                        out,
                        _make_sampling_info(4, temperature=temp, is_all_greedy=False),
                        return_logprob=True,
                        top_logprobs_nums=[5] * 4,
                        token_ids_logprobs=[[0, 1, 2]] * 4,
                        positions=torch.zeros(4, dtype=torch.int64),
                    )
                expected_selected = expected[torch.arange(4), tokens]
                self.assertTrue(torch.equal(out.next_token_logprobs, expected_selected))

    def test_no_log_softmax_overhead_when_return_logprob_is_false(self):
        logits = torch.randn((4, 64), dtype=torch.float32)
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        with (
            mock.patch.object(
                torch.nn.functional,
                "log_softmax",
                wraps=torch.nn.functional.log_softmax,
            ) as mock_log_softmax,
            mock.patch.object(
                sampler_module,
                "sampler_softmax",
                wraps=sampler_module.sampler_softmax,
            ) as mock_sampler_softmax,
        ):
            _make_sampler(enable_deterministic=False).forward(
                out,
                _make_sampling_info(4, temperature=0.8, is_all_greedy=False),
                return_logprob=False,
                top_logprobs_nums=[0] * 4,
                token_ids_logprobs=[None] * 4,
                positions=torch.zeros(4, dtype=torch.int64),
            )

        mock_log_softmax.assert_not_called()
        mock_sampler_softmax.assert_called_once()
        # Fused temperature argument must still be passed on the return_logprob=False path.
        self.assertIsNotNone(mock_sampler_softmax.call_args.args[1])

    def test_rl_on_policy_fsdp_preserves_bf16_log_softmax_path(self):
        gen = torch.Generator().manual_seed(11)
        logits = torch.randn((2, 128), generator=gen, dtype=torch.float32) * 3.0
        temp = 0.8
        temps = torch.full((2, 1), temp, dtype=torch.float32)
        expected_bf16 = torch.log_softmax(
            logits.bfloat16().div(temps).bfloat16(), dim=-1
        )
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            tokens = _make_sampler(
                enable_deterministic=False, rl_on_policy_target="fsdp"
            ).forward(
                out,
                _make_sampling_info(2, temperature=temp, is_all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=[0, 0],
                token_ids_logprobs=[[0, 1, 2], [0, 1, 2]],
                positions=torch.zeros(2, dtype=torch.int64),
            )

        self.assertEqual(out.next_token_logprobs.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(out.next_token_logprobs, expected_bf16[torch.arange(2), tokens])
        )

    def test_return_original_logprob_returns_unscaled_log_softmax(self):
        gen = torch.Generator().manual_seed(19)
        logits = torch.randn((3, 128), generator=gen, dtype=torch.float32) * 4.0
        expected_unscaled = torch.log_softmax(logits, dim=-1)
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        with (
            mock.patch.object(sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", True),
            mock.patch.object(
                torch.nn.functional,
                "log_softmax",
                wraps=torch.nn.functional.log_softmax,
            ) as mock_f_log_softmax,
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(7)
            tokens = _make_sampler(enable_deterministic=False).forward(
                out,
                _make_sampling_info(3, temperature=0.5, is_all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=[0] * 3,
                token_ids_logprobs=[[0, 1, 2]] * 3,
                positions=torch.zeros(3, dtype=torch.int64),
            )

        mock_f_log_softmax.assert_not_called()
        self.assertTrue(
            torch.equal(
                out.next_token_logprobs, expected_unscaled[torch.arange(3), tokens]
            )
        )


if __name__ == "__main__":
    unittest.main()
