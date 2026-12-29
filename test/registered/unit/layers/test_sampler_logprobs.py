"""Unit tests for Sampler returned logprobs."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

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
        logits = torch.randn((4, 64), generator=torch.Generator().manual_seed(17)) * 6.0
        logits[0, 3], logits[1, 5] = float("-inf"), -250.0
        logits[2, :] += 1e8  # shift invariance
        selected = torch.tensor([3, 5, 0, 12], dtype=torch.int64)
        top_ks, probe_ids = [0, 3, 10, 5], [[3, 0, 3], None, [], [1, 2]]

        ref = proc.compute_logprobs(
            torch.nn.functional.log_softmax(logits, dim=-1),
            top_ks,
            probe_ids,
            selected,
        )
        got = proc.compute_logprobs_from_logits(logits, top_ks, probe_ids, selected)

        self.assertEqual(got.token_logprobs[0].item(), torch.finfo(torch.float32).min)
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

        empty = proc.compute_logprobs_from_logits(
            torch.empty((0, 64)), [], [], torch.empty((0,), dtype=torch.int64)
        )
        self.assertEqual(empty.token_logprobs.shape, (0,))

    def test_compute_logprobs_does_not_mutate_input_table(self):
        proc = OutputLogprobProcessor()
        logprobs = torch.tensor([[0.0, float("-inf"), -2.0]], dtype=torch.float32)
        before = logprobs.clone()
        res = proc.compute_logprobs(
            logprobs, [2], [[1, 2]], torch.tensor([1], dtype=torch.int64)
        )
        finfo_min = torch.finfo(torch.float32).min
        self.assertTrue(torch.equal(logprobs, before))
        self.assertEqual(res.token_logprobs[0].item(), finfo_min)
        self.assertEqual(res.token_ids_logprobs_val[0][0].item(), finfo_min)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFastOutputLogprobsCUDA(unittest.TestCase):
    def _watch_log_softmax(self):
        return mock.patch.object(
            torch.nn.functional, "log_softmax", wraps=torch.nn.functional.log_softmax
        )

    def _run_sampler(
        self,
        logits: torch.Tensor,
        *,
        temp: float = 1.0,
        greedy: bool = False,
        all_unit_temp: bool = False,
        deterministic: bool = False,
        return_logprob: bool = True,
        top_ks=None,
        probe_ids=None,
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int | None = None,
        logprob_logits: torch.Tensor | None = None,
    ):
        bs, device = logits.shape[0], logits.device
        out = LogitsProcessorOutput(next_token_logits=logits.clone())
        if seed is not None:
            torch.cuda.manual_seed(seed)
        tokens = _make_sampler(enable_deterministic=deterministic).forward(
            out,
            _make_sampling_info(
                bs,
                temperature=temp,
                is_all_greedy=greedy,
                device=device,
                all_unit_temperature=all_unit_temp,
                top_p=top_p,
                top_k=top_k,
            ),
            return_logprob=return_logprob,
            top_logprobs_nums=top_ks if top_ks is not None else [0] * bs,
            token_ids_logprobs=probe_ids if probe_ids is not None else [None] * bs,
            positions=torch.zeros(bs, dtype=torch.int64, device=device),
            logprob_logits=logprob_logits,
        )
        return out, tokens

    def _assert_selected_close(self, got, ref, tokens):
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        torch.testing.assert_close(got, ref[rows, tokens], rtol=1e-5, atol=1e-5)

    def _assert_rows_close(self, out, ref, top_ks, probe_ids=None):
        self.assertEqual(len(out.next_token_top_logprobs_val), len(top_ks))
        for row, k in enumerate(top_ks):
            self.assertEqual(out.next_token_top_logprobs_val[row].numel(), k)
            if k > 0:
                ref_vals, ref_idx = ref[row].topk(k)
                self.assertEqual(
                    out.next_token_top_logprobs_idx[row].tolist(), ref_idx.tolist()
                )
                torch.testing.assert_close(
                    out.next_token_top_logprobs_val[row], ref_vals, rtol=1e-5, atol=1e-5
                )
        if probe_ids is not None:
            self.assertEqual(len(out.next_token_token_ids_logprobs_val), len(probe_ids))
            for row, tids in enumerate(probe_ids):
                expected = tids or []
                self.assertEqual(out.next_token_token_ids_logprobs_idx[row], expected)
                got = out.next_token_token_ids_logprobs_val[row]
                if expected:
                    torch.testing.assert_close(
                        got, ref[row, expected], rtol=1e-5, atol=1e-5
                    )
                else:
                    self.assertEqual(got.numel(), 0)

    def _measure_peak_extra(self, fn, *args, **kwargs) -> int:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    def test_cuda_decode_skips_log_softmax_and_aligns_with_prefill_and_greedy(self):
        torch.manual_seed(0)
        bs, vocab = 8, 4096
        logits = torch.randn((bs, vocab), device="cuda") * 5.0
        logits[0, 7], logits[1, 9] = float("-inf"), -250.0
        probe_ids = [[0, 7, 9], None, [], [1, 2, 3, 4]] * 2
        top_ks = [0, 3, 5, 12, 1, 8, 0, 4]
        pref_max, pref_lse = compute_row_log_normalizer(logits)
        finfo_min = torch.finfo(torch.float32).min

        with self._watch_log_softmax() as mock_log_softmax:
            greedy_out, greedy_tok = self._run_sampler(
                logits,
                greedy=True,
                all_unit_temp=True,
                top_ks=top_ks,
                probe_ids=probe_ids,
            )
            sampled_out, sampled_tok = self._run_sampler(
                logits,
                all_unit_temp=True,
                top_ks=top_ks,
                probe_ids=probe_ids,
                seed=42,
            )
            mock_log_softmax.assert_not_called()

        rows = torch.arange(bs, device="cuda")
        for out, tok in ((sampled_out, sampled_tok), (greedy_out, greedy_tok)):
            expected = ((logits[rows, tok] - pref_max) - pref_lse).clamp_(min=finfo_min)
            self.assertTrue(torch.equal(out.next_token_logprobs, expected))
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

        _, no_lp_tok = self._run_sampler(
            logits, all_unit_temp=True, return_logprob=False, seed=42
        )
        self.assertTrue(torch.equal(sampled_tok, no_lp_tok))

    def test_cuda_non_unit_temp_watermark_scoring_and_bf16_skip_log_softmax(self):
        torch.manual_seed(3)
        bs, vocab, temp = 4, 4096, 0.7
        logits = torch.randn((bs, vocab), device="cuda") * 4.0
        wm_logits = torch.randn((bs, vocab), device="cuda") * 4.0
        bf16_logits = logits.to(torch.bfloat16)

        ref_scaled = torch.nn.functional.log_softmax(logits / temp, dim=-1)
        ref_wm = torch.nn.functional.log_softmax(wm_logits / temp, dim=-1)
        ref_unscaled = torch.nn.functional.log_softmax(logits, dim=-1)
        ref_bf16 = torch.nn.functional.log_softmax(
            bf16_logits / torch.full((bs, 1), temp, device="cuda"), dim=-1
        )

        with self._watch_log_softmax() as mock_log_softmax:
            out, tok = self._run_sampler(
                logits, temp=temp, top_ks=[5] * bs, probe_ids=[[0, 1, 2]] * bs, seed=7
            )
            self._assert_selected_close(out.next_token_logprobs, ref_scaled, tok)

            wm_out, wm_tok = self._run_sampler(
                logits,
                temp=temp,
                top_ks=[4] * bs,
                probe_ids=[[1, 5]] * bs,
                seed=7,
                logprob_logits=wm_logits.clone(),
            )
            self._assert_selected_close(wm_out.next_token_logprobs, ref_wm, wm_tok)

            score_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            _make_sampler().compute_logprobs_only(
                score_out,
                top_logprobs_nums=[5] * bs,
                token_ids_logprobs=[[0, 2]] * bs,
                preprocess_fn=lambda x: x,
            )
            self._assert_rows_close(score_out, ref_unscaled, [5] * bs, [[0, 2]] * bs)

            with mock.patch.object(
                sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", True
            ):
                orig_out, orig_tok = self._run_sampler(
                    logits, temp=temp, top_ks=[3] * bs, probe_ids=[[0, 2]] * bs, seed=7
                )
            self._assert_selected_close(
                orig_out.next_token_logprobs, ref_unscaled, orig_tok
            )

            bf16_out, bf16_tok = self._run_sampler(
                bf16_logits, temp=temp, top_ks=[4] * bs, probe_ids=[[1, 2]] * bs, seed=7
            )
            self.assertEqual(bf16_out.next_token_logprobs.dtype, torch.float32)
            self._assert_selected_close(
                bf16_out.next_token_logprobs, ref_bf16, bf16_tok
            )

            mock_log_softmax.assert_not_called()

    def test_cuda_spec_heterogeneous_topk_token_ids_and_inplace(self):
        torch.manual_seed(13)
        bs, vocab, width, temp = 4, 4096, 3, 0.7
        spec_logits = torch.randn((bs * width, vocab), device="cuda") * 4.0
        accept_tokens = torch.randint(0, vocab, (bs * width,), device="cuda")
        ref_spec = torch.nn.functional.log_softmax(spec_logits / temp, dim=-1)
        expected_tok = ref_spec.gather(1, accept_tokens.view(-1, 1)).view(bs, width)
        cases = (
            ([5] * bs, [[0, 3]] * bs, False, True),
            ([0, 3, 5, 10], [[0, 3], None, [], [1, 2, 4]], True, False),
        )

        with self._watch_log_softmax() as mock_log_softmax:
            for top_ks, probe_ids, inplace, uniform in cases:
                batch = SimpleNamespace(
                    seq_lens=torch.ones(bs, device="cuda", dtype=torch.int64),
                    sampling_info=_make_sampling_info(
                        bs, temperature=temp, device="cuda"
                    ),
                    top_logprobs_nums=top_ks,
                    token_ids_logprobs=probe_ids,
                )
                spec_out = LogitsProcessorOutput(next_token_logits=None)
                src = spec_logits.clone()
                compute_spec_logprobs(
                    batch, spec_out, src, accept_tokens, width, inplace=inplace
                )
                if not inplace:
                    self.assertTrue(torch.equal(src, spec_logits))
                torch.testing.assert_close(
                    spec_out.next_token_logprobs, expected_tok, rtol=1e-5, atol=1e-5
                )
                if uniform:
                    self.assertEqual(
                        spec_out.next_token_top_logprobs_val.shape, (bs * width, 5)
                    )
                self._assert_rows_close(
                    spec_out,
                    ref_spec,
                    [k for k in top_ks for _ in range(width)],
                    [tids for tids in probe_ids for _ in range(width)],
                )
            mock_log_softmax.assert_not_called()

    def test_cuda_truncated_top_p_top_k_skips_log_softmax(self):
        torch.manual_seed(29)
        bs, vocab, temp = 4, 4096, 0.7
        logits = torch.randn((bs, vocab), device="cuda") * 4.0
        ref_scaled = torch.nn.functional.log_softmax(logits / temp, dim=-1)
        top_ks, probe_ids = [0, 5, 12, 3], [[0, 7], None, [], [1, 2]]
        fake_exec = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))

        with (
            mock.patch.object(sampler_module, "get_exec", return_value=fake_exec),
            self._watch_log_softmax() as mock_log_softmax,
        ):
            out, tok = self._run_sampler(
                logits,
                temp=temp,
                top_ks=top_ks,
                probe_ids=probe_ids,
                seed=101,
                top_p=0.95,
                top_k=50,
            )
            mock_log_softmax.assert_not_called()
            _, no_lp_tok = self._run_sampler(
                logits,
                temp=temp,
                return_logprob=False,
                seed=101,
                top_p=0.95,
                top_k=50,
            )

        self.assertTrue(torch.equal(tok, no_lp_tok))
        self._assert_selected_close(out.next_token_logprobs, ref_scaled, tok)
        self._assert_rows_close(out, ref_scaled, top_ks)

    def test_cuda_deterministic_keeps_log_softmax(self):
        logits = torch.randn((4, 256), device="cuda")
        ref_lp = torch.nn.functional.log_softmax(logits, dim=-1)
        with self._watch_log_softmax() as mock_log_softmax:
            out, tok = self._run_sampler(
                logits, greedy=True, all_unit_temp=True, deterministic=True
            )
            mock_log_softmax.assert_called_once()
        self.assertTrue(
            torch.equal(
                out.next_token_logprobs, ref_lp[torch.arange(4, device="cuda"), tok]
            )
        )

    def test_cuda_peak_memory_avoids_full_vocab_materialization(self):
        bs, vocab = 64, 131072
        one_table_bytes = bs * vocab * 4  # 32 MiB
        logits = torch.randn((bs, vocab), device="cuda")
        sampler = _make_sampler()
        positions = torch.zeros(bs, dtype=torch.int64, device="cuda")
        greedy_info = _make_sampling_info(
            bs, is_all_greedy=True, device="cuda", all_unit_temperature=True
        )
        sampled_info = _make_sampling_info(
            bs, is_all_greedy=False, device="cuda", all_unit_temperature=True
        )

        # Warmup Triton compilation outside peak memory measurement.
        self._run_sampler(logits, greedy=True, all_unit_temp=True, top_ks=[5] * bs)
        self._run_sampler(logits, all_unit_temp=True)

        out_g = LogitsProcessorOutput(next_token_logits=logits.clone())
        greedy_extra = self._measure_peak_extra(
            sampler.forward, out_g, greedy_info, True, [5] * bs, [None] * bs, positions
        )
        self.assertLess(greedy_extra, one_table_bytes // 4)
        del out_g

        out_s = LogitsProcessorOutput(next_token_logits=logits.clone())
        sampled_extra = self._measure_peak_extra(
            sampler.forward, out_s, sampled_info, True, [0] * bs, [None] * bs, positions
        )
        self.assertLess(sampled_extra, int(one_table_bytes * 2.25))
        del out_s

        spec_batch = SimpleNamespace(
            seq_lens=torch.ones(bs, device="cuda", dtype=torch.int64),
            sampling_info=sampled_info,
            top_logprobs_nums=[5] * bs,
            token_ids_logprobs=[None] * bs,
        )
        spec_tokens = torch.zeros(bs, dtype=torch.int64, device="cuda")
        spec_src = logits.clone()
        spec_out = LogitsProcessorOutput(next_token_logits=None)
        spec_extra = self._measure_peak_extra(
            compute_spec_logprobs,
            spec_batch,
            spec_out,
            spec_src,
            spec_tokens,
            width=1,
            inplace=True,
        )
        self.assertLess(spec_extra, one_table_bytes // 4)


if __name__ == "__main__":
    unittest.main()
