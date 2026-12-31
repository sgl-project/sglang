"""CPU unit tests for Sampler returned logprobs via F.log_softmax."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import OutputLogprobProcessor
from sglang.srt.layers.sampler import Sampler
from sglang.srt.layers.sampling_renorm import request_top_p_renorm
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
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
    s.use_mlu_backend = False
    s.sampling_mask_max_tokens = 0
    s.output_logprob_processor = OutputLogprobProcessor()
    return s


def _make_sampling_info(
    batch_size: int,
    *,
    temperature: float = 1.0,
    is_all_greedy: bool = False,
    sampling_seeds=None,
    facts: SamplingFacts | None = None,
    top_k: int = 1024,
    top_p: float = 1.0,
    min_p: float = 0.0,
):
    if facts is None:
        facts = SamplingFacts(all_greedy=is_all_greedy, any_greedy=is_all_greedy)
    return SimpleNamespace(
        facts=facts,
        is_all_greedy=is_all_greedy,
        temperatures=torch.full((batch_size, 1), temperature, dtype=torch.float32),
        top_ks=torch.full((batch_size,), top_k, dtype=torch.int32),
        top_ps=torch.full((batch_size,), top_p, dtype=torch.float32),
        min_ps=torch.full((batch_size,), min_p, dtype=torch.float32),
        need_top_p_sampling=facts.need_top_p,
        need_top_k_sampling=facts.need_top_k,
        need_min_p_sampling=facts.need_min_p,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        grammars=None,
        sampling_seeds=sampling_seeds,
    )


def _deterministic_cpu_hash32(
    seed: torch.Tensor, positions: torch.Tensor, col_indices: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch deterministic uint32 hash for CPU seeded sampling tests."""
    h = (
        seed.to(torch.int64).view(-1, 1) * 0x9E3779B1
        ^ positions.to(torch.int64).view(-1, 1) * 0x85EBCA77
        ^ col_indices.to(torch.int64).view(1, -1) * 0xC2B2AE3D
    )
    return (h & 0xFFFFFFFF).clamp(min=1)


class TestSamplerLogprobs(unittest.TestCase):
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

    def test_rl_on_policy_filtered_sampling_skips_unused_log_softmax_bit_exact(self):
        gen = torch.Generator().manual_seed(23)
        bs, vocab = 4, 256
        logits = torch.randn((bs, vocab), generator=gen) * 3.0
        temp = 0.8
        expected_bf16 = torch.log_softmax(
            logits.bfloat16().div(torch.full((bs, 1), temp)).bfloat16(), dim=-1
        )
        positions = torch.arange(bs, dtype=torch.int64)
        seeds = torch.tensor([11, 29, 47, 83], dtype=torch.int64)
        fake_exec = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))
        cases = [
            ("top_k", SamplingFacts(need_top_k=True, max_top_k=16), 16, 1.0, 0.0),
            ("top_p", SamplingFacts(need_top_p=True), vocab, 0.9, 0.0),
            ("min_p", SamplingFacts(need_min_p=True), vocab, 1.0, 0.05),
            (
                "joint",
                SamplingFacts(
                    need_top_k=True, need_top_p=True, need_min_p=True, max_top_k=32
                ),
                32,
                0.9,
                0.05,
            ),
        ]
        sampler = _make_sampler(enable_deterministic=True, rl_on_policy_target="fsdp")

        with (
            mock.patch.object(sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", False),
            mock.patch.object(sampler_module, "get_exec", return_value=fake_exec),
            mock.patch.object(
                sampler_module,
                "multinomial_with_seed",
                sampler_module.multinomial_with_seed.__wrapped__,
            ),
            mock.patch.object(
                sampler_module, "murmur_hash32", _deterministic_cpu_hash32
            ),
        ):
            for name, facts, top_k, top_p, min_p in cases:
                for seeded in (True, False):
                    with self.subTest(scheme=name, seeded=seeded):
                        info = _make_sampling_info(
                            bs,
                            temperature=temp,
                            facts=facts,
                            top_k=top_k,
                            top_p=top_p,
                            min_p=min_p,
                            sampling_seeds=seeds if seeded else None,
                        )
                        results = {}
                        for return_lp in (False, True):
                            out = LogitsProcessorOutput(
                                next_token_logits=logits.clone()
                            )
                            with (
                                mock.patch.object(
                                    torch, "log_softmax", wraps=torch.log_softmax
                                ) as log_sm,
                                mock.patch.object(
                                    torch.nn.functional,
                                    "log_softmax",
                                    wraps=torch.nn.functional.log_softmax,
                                ) as f_log_sm,
                                torch.random.fork_rng(devices=[]),
                            ):
                                torch.manual_seed(2026)
                                tokens = sampler.forward(
                                    out,
                                    info,
                                    return_lp,
                                    [0] * bs,
                                    [None] * bs,
                                    positions,
                                )
                            self.assertEqual(log_sm.call_count, int(return_lp))
                            self.assertEqual(f_log_sm.call_count, 0)
                            results[return_lp] = (tokens, out)

                        tokens_no_lp, out_no_lp = results[False]
                        tokens_with_lp, out_with_lp = results[True]
                        self.assertIsNone(out_no_lp.next_token_logprobs)
                        self.assertTrue(torch.equal(tokens_no_lp, tokens_with_lp))
                        self.assertEqual(
                            out_with_lp.next_token_logprobs.dtype, torch.bfloat16
                        )
                        self.assertTrue(
                            torch.equal(
                                out_with_lp.next_token_logprobs,
                                expected_bf16[torch.arange(bs), tokens_with_lp],
                            )
                        )

    def test_rl_on_policy_simple_and_logprob_override_paths_preserved(self):
        gen = torch.Generator().manual_seed(31)
        bs, vocab = 3, 128
        logits = torch.randn((bs, vocab), generator=gen) * 2.5
        positions = torch.arange(bs, dtype=torch.int64)
        seeds = torch.tensor([5, 17, 61], dtype=torch.int64)
        sampler = _make_sampler(enable_deterministic=True, rl_on_policy_target="fsdp")
        fake_exec = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))

        with (
            mock.patch.object(sampler_module, "get_exec", return_value=fake_exec),
            mock.patch.object(
                sampler_module,
                "multinomial_with_seed",
                sampler_module.multinomial_with_seed.__wrapped__,
            ),
            mock.patch.object(
                sampler_module, "murmur_hash32", _deterministic_cpu_hash32
            ),
        ):
            # Unfiltered RL on-policy sampling still consumes bf16 log_softmax.
            simple_info = _make_sampling_info(bs, temperature=0.9, sampling_seeds=seeds)
            simple_tokens = []
            for return_lp in (False, True):
                out = LogitsProcessorOutput(next_token_logits=logits.clone())
                with mock.patch.object(
                    torch, "log_softmax", wraps=torch.log_softmax
                ) as log_sm:
                    simple_tokens.append(
                        sampler.forward(
                            out,
                            simple_info,
                            return_lp,
                            [0] * bs,
                            [None] * bs,
                            positions,
                        )
                    )
                self.assertEqual(log_sm.call_count, 1)
            self.assertTrue(torch.equal(*simple_tokens))

            # Filtered RL sampling with logprob_logits skips unused bf16 log_softmax.
            filtered_info = _make_sampling_info(
                bs,
                temperature=0.8,
                facts=SamplingFacts(need_top_k=True, max_top_k=16),
                top_k=16,
                sampling_seeds=seeds,
            )
            pre_wm = logits + 0.5
            expected_target = torch.nn.functional.log_softmax(
                pre_wm / filtered_info.temperatures, dim=-1
            ).clamp(min=torch.finfo(pre_wm.dtype).min)
            out_target = LogitsProcessorOutput(next_token_logits=logits.clone())
            with (
                mock.patch.object(
                    sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", False
                ),
                mock.patch.object(
                    torch, "log_softmax", wraps=torch.log_softmax
                ) as log_sm,
            ):
                tokens_target = sampler.forward(
                    out_target,
                    filtered_info,
                    True,
                    [0] * bs,
                    [None] * bs,
                    positions,
                    logprob_logits=pre_wm.clone(),
                )
            log_sm.assert_not_called()
            self.assertTrue(
                torch.equal(
                    out_target.next_token_logprobs,
                    expected_target[torch.arange(bs), tokens_target],
                )
            )

    def test_unfiltered_draw_returns_its_sampling_logprob(self):
        gen = torch.Generator().manual_seed(43)
        bs, vocab, temp = 4, 64, 0.8
        logits = torch.randn((bs, vocab), generator=gen) * 2.5
        rows = torch.tensor([1, 3])
        for path in ("standard", "rl_on_policy", "ascend"):
            rl = path == "rl_on_policy"
            sampler = _make_sampler(
                enable_deterministic=rl, rl_on_policy_target="fsdp" if rl else None
            )
            sampler.use_ascend_backend = path == "ascend"
            info = _make_sampling_info(
                bs,
                temperature=temp,
                sampling_seeds=torch.tensor([5, 17, 61, 7]) if rl else None,
            )
            info.sampling_mask_batch_indices = rows
            out = LogitsProcessorOutput(next_token_logits=logits.clone())
            with (
                self.subTest(path=path),
                mock.patch.object(
                    sampler_module,
                    "multinomial_with_seed",
                    sampler_module.multinomial_with_seed.__wrapped__,
                ),
                mock.patch.object(
                    sampler_module, "murmur_hash32", _deterministic_cpu_hash32
                ),
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(3)
                tokens = sampler.forward(
                    out, info, False, [0] * bs, [None] * bs, torch.arange(bs)
                )
                drawn_from = logits / temp
                if rl:
                    drawn_from = torch.log_softmax(
                        logits.bfloat16().div(info.temperatures).bfloat16(), dim=-1
                    ).float()
                expected = torch.log_softmax(drawn_from, dim=-1)
                torch.testing.assert_close(
                    out.sampling_mask_output.selected_logprobs,
                    expected[rows, tokens[rows].long()],
                    rtol=0,
                    atol=1e-5,
                )
                self.assertIsNone(out.sampling_mask_output.support_logprobs)

    def test_top_p_one_row_keeps_the_tail_the_kernel_drops(self):
        def renorm_without_the_last_token(probs, top_ps):
            return probs * torch.tensor([1.0, 1.0, 0.0])

        probs = torch.tensor([[0.6, 0.3, 0.1]] * 2)
        for skips in (False, True):
            with self.subTest(skips=skips):
                filtered = request_top_p_renorm(
                    probs,
                    torch.tensor([0.9, 1.0]),
                    SamplingFacts(need_top_p=True, top_p_one_skips_renorm=skips),
                    renorm_without_the_last_token,
                )
                self.assertEqual(filtered[0, 2], 0)
                self.assertEqual(torch.equal(filtered[1], probs[1]), skips)


if __name__ == "__main__":
    unittest.main()
