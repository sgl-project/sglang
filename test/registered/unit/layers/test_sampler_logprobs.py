"""Unit tests for Sampler returned logprobs."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import (
    OutputLogprobProcessor,
    compute_row_log_normalizer,
    compute_spec_logprobs,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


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
    device: str = "cpu",
    all_unit_temperature: bool = False,
    top_p: float = 1.0,
    top_k: int | None = None,
):
    need_top_p = top_p < 1.0
    need_top_k = top_k is not None
    return SimpleNamespace(
        facts=SamplingFacts(
            all_greedy=is_all_greedy,
            any_greedy=is_all_greedy,
            all_unit_temperature=all_unit_temperature,
            need_top_p=need_top_p,
            need_top_k=need_top_k,
            need_min_p=False,
        ),
        is_all_greedy=is_all_greedy,
        temperatures=torch.full(
            (batch_size, 1), temperature, dtype=torch.float32, device=device
        ),
        top_ps=torch.full((batch_size,), top_p, dtype=torch.float32, device=device),
        top_ks=torch.full(
            (batch_size,),
            top_k if top_k is not None else 1_000_000,
            dtype=torch.int32,
            device=device,
        ),
        min_ps=torch.zeros((batch_size,), dtype=torch.float32, device=device),
        need_top_p_sampling=need_top_p,
        need_top_k_sampling=need_top_k,
        need_min_p_sampling=False,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        grammars=None,
        sampling_seeds=sampling_seeds,
    )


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

    def test_compute_logprobs_from_logits_matches_reference_and_edges(self):
        proc = OutputLogprobProcessor()
        gen = torch.Generator().manual_seed(17)
        logits = torch.randn((4, 64), generator=gen, dtype=torch.float32) * 6.0
        # Include a grammar-masked -inf logit and an extreme low-prob finite logit.
        logits[0, 3] = float("-inf")
        logits[1, 5] = -250.0
        logits[2, :] += 1e8  # shift invariance
        selected = torch.tensor([3, 5, 0, 12], dtype=torch.int64)
        top_ks = [0, 3, 10, 5]
        probe_ids = [[3, 0, 3], None, [], [1, 2]]

        ref = proc.compute_logprobs(
            torch.nn.functional.log_softmax(logits, dim=-1),
            top_ks,
            probe_ids,
            selected,
        )
        got = proc.compute_logprobs_from_logits(logits, top_ks, probe_ids, selected)

        finfo_min = torch.finfo(torch.float32).min
        self.assertEqual(got.token_logprobs[0].item(), finfo_min)
        self.assertGreater(got.token_logprobs[1].item(), -1e4)
        torch.testing.assert_close(
            got.token_logprobs, ref.token_logprobs, rtol=1e-5, atol=1e-5
        )
        for i in range(4):
            self.assertEqual(
                got.top_logprobs_idx[i].tolist(), ref.top_logprobs_idx[i].tolist()
            )
            torch.testing.assert_close(
                got.top_logprobs_val[i], ref.top_logprobs_val[i], rtol=1e-5, atol=1e-5
            )
            self.assertEqual(
                got.token_ids_logprobs_idx[i], ref.token_ids_logprobs_idx[i]
            )
            torch.testing.assert_close(
                got.token_ids_logprobs_val[i],
                ref.token_ids_logprobs_val[i],
                rtol=1e-5,
                atol=1e-5,
            )

        # Empty batch must succeed without error.
        empty = proc.compute_logprobs_from_logits(
            torch.empty((0, 64), dtype=torch.float32),
            [],
            [],
            torch.empty((0,), dtype=torch.int64),
        )
        self.assertEqual(empty.token_logprobs.shape, (0,))

    def test_compute_logprobs_does_not_mutate_input_table(self):
        proc = OutputLogprobProcessor()
        logprobs = torch.tensor([[0.0, float("-inf"), -2.0]], dtype=torch.float32)
        before = logprobs.clone()
        res = proc.compute_logprobs(
            logprobs, [2], [[1, 2]], torch.tensor([1], dtype=torch.int64)
        )
        self.assertTrue(torch.equal(logprobs, before))
        self.assertEqual(res.token_logprobs[0].item(), torch.finfo(torch.float32).min)
        self.assertEqual(
            res.token_ids_logprobs_val[0][0].item(), torch.finfo(torch.float32).min
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFastOutputLogprobsCUDA(unittest.TestCase):
    def test_cuda_decode_skips_log_softmax_and_aligns_with_prefill_and_greedy(self):
        device = "cuda"
        torch.manual_seed(0)
        bs, vocab = 8, 4096
        logits = torch.randn((bs, vocab), device=device, dtype=torch.float32) * 5.0
        logits[0, 7] = float("-inf")
        logits[1, 9] = -250.0
        probe_ids = [[0, 7, 9], None, [], [1, 2, 3, 4]] * 2
        top_ks = [0, 3, 5, 12, 1, 8, 0, 4]

        # Prefill normalizer reference (exact same row_logsumexp kernel).
        pref_max, pref_lse = compute_row_log_normalizer(logits)
        finfo_min = torch.finfo(torch.float32).min

        with mock.patch.object(
            torch.nn.functional,
            "log_softmax",
            wraps=torch.nn.functional.log_softmax,
        ) as mock_log_softmax:
            greedy_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            greedy_tokens = _make_sampler(enable_deterministic=False).forward(
                greedy_out,
                _make_sampling_info(
                    bs,
                    temperature=1.0,
                    is_all_greedy=True,
                    device=device,
                    all_unit_temperature=True,
                ),
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=torch.zeros(bs, dtype=torch.int64, device=device),
            )

            sampled_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            torch.cuda.manual_seed(42)
            sampled_tokens = _make_sampler(enable_deterministic=False).forward(
                sampled_out,
                _make_sampling_info(
                    bs,
                    temperature=1.0,
                    is_all_greedy=False,
                    device=device,
                    all_unit_temperature=True,
                ),
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=torch.zeros(bs, dtype=torch.int64, device=device),
            )
            mock_log_softmax.assert_not_called()

        # T=1.0 decode, greedy decode, and prefill row_logsumexp agree bit-for-bit.
        expected_sampled = (
            (logits[torch.arange(bs, device=device), sampled_tokens] - pref_max)
            - pref_lse
        ).clamp_(min=finfo_min)
        self.assertTrue(torch.equal(sampled_out.next_token_logprobs, expected_sampled))
        expected_greedy = (
            (logits[torch.arange(bs, device=device), greedy_tokens] - pref_max)
            - pref_lse
        ).clamp_(min=finfo_min)
        self.assertTrue(torch.equal(greedy_out.next_token_logprobs, expected_greedy))
        for i in range(bs):
            self.assertTrue(
                torch.equal(
                    sampled_out.next_token_top_logprobs_val[i],
                    greedy_out.next_token_top_logprobs_val[i],
                )
            )
            self.assertTrue(
                torch.equal(
                    sampled_out.next_token_token_ids_logprobs_val[i],
                    greedy_out.next_token_token_ids_logprobs_val[i],
                )
            )

        # Sampled tokens with return_logprob=True must match return_logprob=False bit-for-bit.
        no_lp_out = LogitsProcessorOutput(next_token_logits=logits.clone())
        torch.cuda.manual_seed(42)
        no_lp_tokens = _make_sampler(enable_deterministic=False).forward(
            no_lp_out,
            _make_sampling_info(
                bs,
                temperature=1.0,
                is_all_greedy=False,
                device=device,
                all_unit_temperature=True,
            ),
            return_logprob=False,
            top_logprobs_nums=[0] * bs,
            token_ids_logprobs=[None] * bs,
            positions=torch.zeros(bs, dtype=torch.int64, device=device),
        )
        self.assertTrue(torch.equal(sampled_tokens, no_lp_tokens))

    def test_cuda_non_unit_temp_watermark_scoring_and_spec_skip_log_softmax(self):
        device = "cuda"
        torch.manual_seed(3)
        bs, vocab, width = 4, 4096, 3
        logits = torch.randn((bs, vocab), device=device, dtype=torch.float32) * 4.0
        watermark_logits = (
            torch.randn((bs, vocab), device=device, dtype=torch.float32) * 4.0
        )
        temp = 0.7
        ref_scaled = torch.nn.functional.log_softmax(logits / temp, dim=-1)
        ref_wm = torch.nn.functional.log_softmax(watermark_logits / temp, dim=-1)
        ref_unscaled = torch.nn.functional.log_softmax(logits, dim=-1)
        spec_logits = (
            torch.randn((bs * width, vocab), device=device, dtype=torch.float32) * 4.0
        )
        accept_tokens = torch.randint(0, vocab, (bs * width,), device=device)
        ref_spec = torch.nn.functional.log_softmax(spec_logits / temp, dim=-1)
        bf16_logits = logits.to(torch.bfloat16)
        ref_bf16_scaled = torch.nn.functional.log_softmax(
            bf16_logits / torch.full((bs, 1), temp, dtype=torch.float32, device=device),
            dim=-1,
        )

        with mock.patch.object(
            torch.nn.functional,
            "log_softmax",
            wraps=torch.nn.functional.log_softmax,
        ) as mock_log_softmax:
            # Non-unit temperature decode.
            out = LogitsProcessorOutput(next_token_logits=logits.clone())
            torch.cuda.manual_seed(7)
            tokens = _make_sampler(enable_deterministic=False).forward(
                out,
                _make_sampling_info(
                    bs, temperature=temp, is_all_greedy=False, device=device
                ),
                return_logprob=True,
                top_logprobs_nums=[5] * bs,
                token_ids_logprobs=[[0, 1, 2]] * bs,
                positions=torch.zeros(bs, dtype=torch.int64, device=device),
            )
            torch.testing.assert_close(
                out.next_token_logprobs,
                ref_scaled[torch.arange(bs, device=device), tokens],
                rtol=1e-5,
                atol=1e-5,
            )

            # Watermark logprob_logits path.
            wm_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            torch.cuda.manual_seed(7)
            wm_tokens = _make_sampler(enable_deterministic=False).forward(
                wm_out,
                _make_sampling_info(
                    bs, temperature=temp, is_all_greedy=False, device=device
                ),
                return_logprob=True,
                top_logprobs_nums=[4] * bs,
                token_ids_logprobs=[[1, 5]] * bs,
                positions=torch.zeros(bs, dtype=torch.int64, device=device),
                logprob_logits=watermark_logits.clone(),
            )
            torch.testing.assert_close(
                wm_out.next_token_logprobs,
                ref_wm[torch.arange(bs, device=device), wm_tokens],
                rtol=1e-5,
                atol=1e-5,
            )

            # Prefill-only scoring path.
            score_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            _make_sampler(enable_deterministic=False).compute_logprobs_only(
                score_out,
                top_logprobs_nums=[5] * bs,
                token_ids_logprobs=[[0, 2]] * bs,
                preprocess_fn=lambda x: x,
            )
            for i in range(bs):
                torch.testing.assert_close(
                    score_out.next_token_token_ids_logprobs_val[i],
                    ref_unscaled[i, [0, 2]],
                    rtol=1e-5,
                    atol=1e-5,
                )

            # Speculative verify logprobs (both inplace=True and inplace=False).
            batch = SimpleNamespace(
                seq_lens=torch.ones(bs, device=device, dtype=torch.int64),
                sampling_info=_make_sampling_info(
                    bs, temperature=temp, is_all_greedy=False, device=device
                ),
                top_logprobs_nums=[5] * bs,
                token_ids_logprobs=[[0, 3]] * bs,
            )
            for inplace in (False, True):
                spec_out = LogitsProcessorOutput(next_token_logits=None)
                src = spec_logits.clone()
                compute_spec_logprobs(
                    batch, spec_out, src, accept_tokens, width, inplace=inplace
                )
                if not inplace:
                    self.assertTrue(torch.equal(src, spec_logits))
                expected = ref_spec.gather(1, accept_tokens.view(-1, 1)).view(bs, width)
                torch.testing.assert_close(
                    spec_out.next_token_logprobs, expected, rtol=1e-5, atol=1e-5
                )
                self.assertEqual(
                    spec_out.next_token_top_logprobs_val.shape, (bs * width, 5)
                )

            # SGLANG_RETURN_ORIGINAL_LOGPROB=True skips log_softmax and returns unscaled logprobs.
            orig_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            with mock.patch.object(
                sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", True
            ):
                torch.cuda.manual_seed(7)
                orig_tokens = _make_sampler(enable_deterministic=False).forward(
                    orig_out,
                    _make_sampling_info(
                        bs, temperature=temp, is_all_greedy=False, device=device
                    ),
                    return_logprob=True,
                    top_logprobs_nums=[3] * bs,
                    token_ids_logprobs=[[0, 2]] * bs,
                    positions=torch.zeros(bs, dtype=torch.int64, device=device),
                )
            torch.testing.assert_close(
                orig_out.next_token_logprobs,
                ref_unscaled[torch.arange(bs, device=device), orig_tokens],
                rtol=1e-5,
                atol=1e-5,
            )

            # Half-precision (bf16) logits with non-unit temperature must promote safely.
            bf16_out = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
            torch.cuda.manual_seed(7)
            bf16_tokens = _make_sampler(enable_deterministic=False).forward(
                bf16_out,
                _make_sampling_info(
                    bs, temperature=temp, is_all_greedy=False, device=device
                ),
                return_logprob=True,
                top_logprobs_nums=[4] * bs,
                token_ids_logprobs=[[1, 2]] * bs,
                positions=torch.zeros(bs, dtype=torch.int64, device=device),
            )
            self.assertEqual(bf16_out.next_token_logprobs.dtype, torch.float32)
            torch.testing.assert_close(
                bf16_out.next_token_logprobs,
                ref_bf16_scaled[torch.arange(bs, device=device), bf16_tokens],
                rtol=1e-5,
                atol=1e-5,
            )

            mock_log_softmax.assert_not_called()

    def test_cuda_spec_heterogeneous_topk_and_token_ids(self):
        device = "cuda"
        torch.manual_seed(13)
        bs, vocab, width = 4, 4096, 3
        temp = 0.7
        spec_logits = (
            torch.randn((bs * width, vocab), device=device, dtype=torch.float32) * 4.0
        )
        accept_tokens = torch.randint(0, vocab, (bs * width,), device=device)
        ref_spec = torch.nn.functional.log_softmax(spec_logits / temp, dim=-1)
        top_ks = [0, 3, 5, 10]  # non-uniform and > FUSED_TOPK_MAX_K (8)
        probe_ids = [[0, 3], None, [], [1, 2, 4]]

        batch = SimpleNamespace(
            seq_lens=torch.ones(bs, device=device, dtype=torch.int64),
            sampling_info=_make_sampling_info(
                bs, temperature=temp, is_all_greedy=False, device=device
            ),
            top_logprobs_nums=top_ks,
            token_ids_logprobs=probe_ids,
        )
        spec_out = LogitsProcessorOutput(next_token_logits=None)
        with mock.patch.object(
            torch.nn.functional,
            "log_softmax",
            wraps=torch.nn.functional.log_softmax,
        ) as mock_log_softmax:
            compute_spec_logprobs(
                batch, spec_out, spec_logits.clone(), accept_tokens, width, inplace=True
            )
            mock_log_softmax.assert_not_called()

        expected_tok = ref_spec.gather(1, accept_tokens.view(-1, 1)).view(bs, width)
        torch.testing.assert_close(
            spec_out.next_token_logprobs, expected_tok, rtol=1e-5, atol=1e-5
        )
        expanded_ks = [k for k in top_ks for _ in range(width)]
        expanded_probes = [ids for ids in probe_ids for _ in range(width)]
        self.assertEqual(len(spec_out.next_token_top_logprobs_val), bs * width)
        self.assertEqual(len(spec_out.next_token_token_ids_logprobs_val), bs * width)
        for row, (k, tids) in enumerate(zip(expanded_ks, expanded_probes, strict=True)):
            self.assertEqual(spec_out.next_token_top_logprobs_val[row].numel(), k)
            if k > 0:
                ref_vals, ref_idx = ref_spec[row].topk(k)
                self.assertEqual(
                    spec_out.next_token_top_logprobs_idx[row].tolist(),
                    ref_idx.tolist(),
                )
                torch.testing.assert_close(
                    spec_out.next_token_top_logprobs_val[row],
                    ref_vals,
                    rtol=1e-5,
                    atol=1e-5,
                )
            expected_ids = [] if not tids else tids
            self.assertEqual(
                spec_out.next_token_token_ids_logprobs_idx[row], expected_ids
            )
            if expected_ids:
                torch.testing.assert_close(
                    spec_out.next_token_token_ids_logprobs_val[row],
                    ref_spec[row, expected_ids],
                    rtol=1e-5,
                    atol=1e-5,
                )
            else:
                self.assertEqual(
                    spec_out.next_token_token_ids_logprobs_val[row].numel(), 0
                )

    def test_cuda_truncated_top_p_top_k_skips_log_softmax(self):
        device = "cuda"
        torch.manual_seed(29)
        bs, vocab = 4, 4096
        temp = 0.7
        logits = torch.randn((bs, vocab), device=device, dtype=torch.float32) * 4.0
        ref_scaled = torch.nn.functional.log_softmax(logits / temp, dim=-1)
        top_ks = [0, 5, 12, 3]
        probe_ids = [[0, 7], None, [], [1, 2]]
        info = _make_sampling_info(
            bs,
            temperature=temp,
            is_all_greedy=False,
            device=device,
            top_p=0.95,
            top_k=50,
        )
        positions = torch.zeros(bs, dtype=torch.int64, device=device)
        fake_exec = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))

        with (
            mock.patch.object(sampler_module, "get_exec", return_value=fake_exec),
            mock.patch.object(
                torch.nn.functional,
                "log_softmax",
                wraps=torch.nn.functional.log_softmax,
            ) as mock_log_softmax,
        ):
            out = LogitsProcessorOutput(next_token_logits=logits.clone())
            torch.cuda.manual_seed(101)
            tokens = _make_sampler(enable_deterministic=False).forward(
                out,
                info,
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=positions,
            )
            mock_log_softmax.assert_not_called()

            no_lp_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            torch.cuda.manual_seed(101)
            no_lp_tokens = _make_sampler(enable_deterministic=False).forward(
                no_lp_out,
                info,
                return_logprob=False,
                top_logprobs_nums=[0] * bs,
                token_ids_logprobs=[None] * bs,
                positions=positions,
            )

        self.assertTrue(torch.equal(tokens, no_lp_tokens))
        torch.testing.assert_close(
            out.next_token_logprobs,
            ref_scaled[torch.arange(bs, device=device), tokens],
            rtol=1e-5,
            atol=1e-5,
        )
        for row, k in enumerate(top_ks):
            self.assertEqual(out.next_token_top_logprobs_val[row].numel(), k)
            if k > 0:
                ref_vals, _ = ref_scaled[row].topk(k)
                torch.testing.assert_close(
                    out.next_token_top_logprobs_val[row], ref_vals, rtol=1e-5, atol=1e-5
                )

    def test_cuda_deterministic_and_escape_hatch_keep_log_softmax(self):
        device = "cuda"
        logits = torch.randn((4, 256), device=device, dtype=torch.float32)
        for det, fast_env in ((True, True), (False, False)):
            with (
                self.subTest(enable_deterministic=det, fast_env=fast_env),
                envs.SGLANG_ENABLE_FAST_INPUT_LOGPROBS.override(fast_env),
                mock.patch.object(
                    torch.nn.functional,
                    "log_softmax",
                    wraps=torch.nn.functional.log_softmax,
                ) as mock_log_softmax,
            ):
                out = LogitsProcessorOutput(next_token_logits=logits.clone())
                _make_sampler(enable_deterministic=det).forward(
                    out,
                    _make_sampling_info(
                        4,
                        temperature=1.0,
                        is_all_greedy=True,
                        device=device,
                        all_unit_temperature=True,
                    ),
                    return_logprob=True,
                    top_logprobs_nums=[0] * 4,
                    token_ids_logprobs=[None] * 4,
                    positions=torch.zeros(4, dtype=torch.int64, device=device),
                )
                mock_log_softmax.assert_called_once()

    def test_cuda_peak_memory_avoids_full_vocab_materialization(self):
        device = "cuda"
        bs, vocab = 64, 131072
        one_table_bytes = bs * vocab * 4  # 32 MiB
        logits = torch.randn((bs, vocab), device=device, dtype=torch.float32)
        sampler = _make_sampler(enable_deterministic=False)
        positions = torch.zeros(bs, dtype=torch.int64, device=device)

        # Warmup Triton kernel compilation outside peak memory measurement.
        warmup = LogitsProcessorOutput(next_token_logits=logits.clone())
        sampler.forward(
            warmup,
            _make_sampling_info(
                bs, is_all_greedy=True, device=device, all_unit_temperature=True
            ),
            return_logprob=True,
            top_logprobs_nums=[5] * bs,
            token_ids_logprobs=[None] * bs,
            positions=positions,
        )
        del warmup
        torch.cuda.synchronize()

        # Greedy decode + top_k=5: zero [bs, vocab] log_softmax materialization.
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        sampler.forward(
            out,
            _make_sampling_info(
                bs, is_all_greedy=True, device=device, all_unit_temperature=True
            ),
            return_logprob=True,
            top_logprobs_nums=[5] * bs,
            token_ids_logprobs=[None] * bs,
            positions=positions,
        )
        torch.cuda.synchronize()
        greedy_extra = torch.cuda.max_memory_allocated() - base
        self.assertLess(greedy_extra, one_table_bytes // 4)
        del out

        # Sampled T=1.0 (Gumbel): at most 2 tables (probs + Gumbel q), down from 3 on main.
        sampled_info = _make_sampling_info(
            bs,
            temperature=1.0,
            is_all_greedy=False,
            device=device,
            all_unit_temperature=True,
        )
        warmup_s = LogitsProcessorOutput(next_token_logits=logits.clone())
        sampler.forward(
            warmup_s,
            sampled_info,
            return_logprob=True,
            top_logprobs_nums=[0] * bs,
            token_ids_logprobs=[None] * bs,
            positions=positions,
        )
        del warmup_s
        torch.cuda.synchronize()

        out_s = LogitsProcessorOutput(next_token_logits=logits.clone())
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        sampler.forward(
            out_s,
            sampled_info,
            return_logprob=True,
            top_logprobs_nums=[0] * bs,
            token_ids_logprobs=[None] * bs,
            positions=positions,
        )
        torch.cuda.synchronize()
        sampled_extra = torch.cuda.max_memory_allocated() - base
        self.assertLess(sampled_extra, int(one_table_bytes * 2.25))
        del out_s

        # Speculative verify (T=1.0, inplace=True): zero [bs * width, vocab] materialization.
        spec_batch = SimpleNamespace(
            seq_lens=torch.ones(bs, device=device, dtype=torch.int64),
            sampling_info=sampled_info,
            top_logprobs_nums=[5] * bs,
            token_ids_logprobs=[None] * bs,
        )
        spec_tokens = torch.zeros(bs, dtype=torch.int64, device=device)
        spec_src = logits.clone()
        spec_out = LogitsProcessorOutput(next_token_logits=None)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        compute_spec_logprobs(
            spec_batch, spec_out, spec_src, spec_tokens, width=1, inplace=True
        )
        torch.cuda.synchronize()
        spec_extra = torch.cuda.max_memory_allocated() - base
        self.assertLess(spec_extra, one_table_bytes // 4)


if __name__ == "__main__":
    unittest.main()
