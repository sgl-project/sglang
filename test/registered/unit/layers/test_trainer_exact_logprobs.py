"""Trainer-exact FP32 logprob contract tests (CPU unit + CUDA kernel).

Under ``--enable-deterministic-inference`` or ``set_batch_invariant_mode(True)``,
every logprob path in SGLang (prefill single/chunked, decode greedy/sampled/
original/pre-watermark, speculative verify, prefill-only scoring, and direct
``batch_invariant_ops.log_softmax``) must equal ``F.log_softmax(logits.float()
/ T, dim=-1)`` computed by the canonical FP32 batch-invariant kernel bit for
bit, matching what an RL trainer recomputes.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.logprob_test_utils import finalized
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()  # must precede imports that transitively pull sgl_kernel

from sglang.srt import batch_invariant_ops
from sglang.srt.environ import envs
from sglang.srt.layers import logprob_processor
from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    OutputLogprobProcessor,
    compute_spec_logprobs,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers.req_types import TokenIdRows
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _make_sampler(*, enable_deterministic: bool) -> Sampler:
    fake_parallel = SimpleNamespace(tp_group=SimpleNamespace(device_group=None))
    fake_exec = SimpleNamespace(
        deterministic=SimpleNamespace(
            rl_on_policy_target=None,
            enable_deterministic_inference=enable_deterministic,
        ),
        kernel=SimpleNamespace(sampling_backend="pytorch"),
        features=SimpleNamespace(sampling_mask_max_tokens=0),
    )
    with (
        patch.object(sampler_module, "get_parallel", return_value=fake_parallel),
        patch.object(sampler_module, "is_dp_attention_enabled", return_value=False),
        patch.object(sampler_module, "get_exec", return_value=fake_exec),
        patch.object(
            sampler_module, "get_device", return_value=SimpleNamespace(device="cpu")
        ),
    ):
        return Sampler()


def _make_sampling_info(
    batch_size: int,
    *,
    temperatures: list[float],
    all_greedy: bool,
    sampling_seeds: list[int] | None = None,
    device: str = "cpu",
):
    seeds = (
        torch.tensor(sampling_seeds, dtype=torch.int64, device=device)
        if sampling_seeds is not None
        else None
    )
    return SimpleNamespace(
        facts=SamplingFacts(
            all_greedy=all_greedy,
            any_greedy=all_greedy,
            seeded=seeds is not None,
        ),
        temperatures=torch.tensor(
            temperatures, dtype=torch.float32, device=device
        ).view(batch_size, 1),
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        grammars=None,
        sampling_seeds=seeds,
    )


def _make_input_batch(
    seq_specs: list[tuple[int, int]],
    vocab: int,
    dtype: torch.dtype,
    device: str = "cpu",
):
    gen = torch.Generator(device=device).manual_seed(7)
    pruned_rows = []
    token_to_seq_idx = []
    sample_indices = []
    input_logprob_indices = []
    pruned_lens = []
    sample_pt = -1
    lp_pt = 0
    for idx, (extend_len, start) in enumerate(seq_specs):
        eff_start = start - 1 if extend_len == start else start
        rows = extend_len - eff_start
        pruned_rows.append(
            (torch.randn(rows, vocab, generator=gen, device=device) * 4.0).to(dtype)
        )
        token_to_seq_idx.extend([idx] * rows)
        sample_pt += rows
        sample_indices.append(sample_pt)
        n_lp = extend_len - start
        input_logprob_indices.extend([lp_pt + i for i in range(n_lp)])
        lp_pt += rows
        pruned_lens.append(n_lp)
    total_lp = len(input_logprob_indices)
    token_ids_gpu = torch.arange(total_lp, dtype=torch.int64, device=device) % vocab
    seq_token_ids = [
        [0, min(5, vocab - 1)],
        None,
        TokenIdRows(rows=[[i % vocab, (i + 3) % vocab] for i in range(pruned_lens[2])]),
    ]
    metadata = SimpleNamespace(
        sample_indices_cpu=sample_indices,
        input_logprob_indices_cpu=input_logprob_indices,
        extend_return_top_logprob=True,
        extend_token_ids_logprob=True,
        top_logprobs_nums=[3, 0, 2],
        input_candidate_selectors=None,
        extend_logprob_pruned_lens_cpu=pruned_lens,
        extend_input_logprob_token_ids_gpu=token_ids_gpu,
        token_ids_logprobs=seq_token_ids,
    )
    return (
        torch.cat(pruned_rows),
        torch.tensor(sample_indices, dtype=torch.int64, device=device),
        torch.tensor(input_logprob_indices, dtype=torch.int64, device=device),
        token_to_seq_idx,
        metadata,
    )


def _assert_fp32_bits_equal(
    test: unittest.TestCase, actual: torch.Tensor, expected: torch.Tensor, msg: str = ""
):
    test.assertEqual(actual.dtype, torch.float32, msg)
    test.assertEqual(expected.dtype, torch.float32, msg)
    test.assertTrue(
        torch.equal(
            actual.contiguous().view(torch.int32),
            expected.contiguous().view(torch.int32),
        ),
        f"{msg}: max abs diff {(actual - expected).abs().max().item():.3e}",
    )


class TestTrainerExactLogprobsCPU(CustomTestCase):
    """CPU unit regressions guarding the FP32 canonical logprob contract."""

    def test_input_logprobs_fp32_and_disables_fast_path_under_bi_mode(self):
        # Construct processor BEFORE enabling BI mode with fast input logprobs on.
        # Under BI mode it must still skip row_logsumexp and emit FP32 logprobs
        # matching F.log_softmax(logits.float(), dim=-1) bit-for-bit across chunks.
        vocab = 64
        with envs.SGLANG_ENABLE_FAST_INPUT_LOGPROBS.override(True):
            proc = InputLogprobProcessor(vocab_size=vocab)
        self.assertTrue(proc.enable_fast_input_logprobs)

        batch = _make_input_batch([(4, 0), (3, 3), (5, 1)], vocab, torch.bfloat16)
        pruned_states, sample_idx, lp_idx, t2s, meta = batch
        expected_all = F.log_softmax(pruned_states[lp_idx].float(), dim=-1)
        expected_tokens = expected_all[
            torch.arange(len(lp_idx), device="cpu"),
            meta.extend_input_logprob_token_ids_gpu,
        ]

        def fail_fast_path(*args, **kwargs):
            raise AssertionError("fast row_logsumexp path ran under BI mode")

        with (
            patch.object(
                batch_invariant_ops,
                "is_batch_invariant_mode_enabled",
                return_value=True,
            ),
            patch.object(
                logprob_processor,
                "compute_row_log_normalizer",
                side_effect=fail_fast_path,
            ),
        ):
            for chunk_size in (None, 2):
                proc.enable_logprobs_chunk = chunk_size is not None
                proc.logprobs_chunk_size = chunk_size or 10**9
                res, _ = proc.forward(
                    pruned_states=pruned_states,
                    sample_indices=sample_idx,
                    input_logprob_indices=lp_idx,
                    token_to_seq_idx=t2s,
                    lm_head=None,
                    get_logits_fn=lambda states, *a, **kw: states,
                    logits_metadata=meta,
                )
                res = finalized(res)
                label = f"chunk_size={chunk_size}"
                _assert_fp32_bits_equal(
                    self, res.token_logprobs, expected_tokens, label
                )
                # Verify top-k values equal FP32 log_softmax gathered at the returned indices.
                pt = 0
                for s, plen in enumerate(meta.extend_logprob_pruned_lens_cpu):
                    k = meta.top_logprobs_nums[s]
                    for j in range(plen):
                        if k > 0:
                            got_v = torch.tensor(
                                res.top_logprobs_val[s][j],
                                dtype=torch.float32,
                                device="cpu",
                            )
                            got_i = torch.tensor(
                                res.top_logprobs_idx[s][j],
                                dtype=torch.long,
                                device="cpu",
                            )
                            _assert_fp32_bits_equal(
                                self,
                                got_v,
                                expected_all[pt + j, got_i],
                                f"{label} topk",
                            )
                    pt += plen

    def test_sampler_paths_fp32_under_deterministic_mode(self):
        gen = torch.Generator(device="cpu").manual_seed(11)
        bs, vocab = 4, 128
        bf16_logits = (torch.randn(bs, vocab, generator=gen, device="cpu") * 4.0).to(
            torch.bfloat16
        )
        temps = [0.7, 1.0, 1.3, 0.5]
        top_ks = [4, 0, 2, 1]
        probe_ids = [[1, 7], None, [0, 127], [3]]
        positions = torch.tensor([5, 6, 7, 8], dtype=torch.int64, device="cpu")

        ref_unscaled = F.log_softmax(bf16_logits.float(), dim=-1)
        ref_scaled = F.log_softmax(
            bf16_logits.float()
            / torch.tensor(temps, dtype=torch.float32, device="cpu").view(bs, 1),
            dim=-1,
        )

        # 1. Greedy (T=0)
        out_greedy = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
        toks_g = _make_sampler(enable_deterministic=True).forward(
            out_greedy,
            _make_sampling_info(bs, temperatures=[1.0] * bs, all_greedy=True),
            return_logprob=True,
            top_logprobs_nums=top_ks,
            token_ids_logprobs=probe_ids,
            positions=positions,
        )
        _assert_fp32_bits_equal(
            self,
            out_greedy.next_token_logprobs,
            ref_unscaled[torch.arange(bs, device="cpu"), toks_g.long()],
            "greedy",
        )

        # 2. Deterministic non-greedy (T>0); use unseeded torch.multinomial on CPU
        # (seeded murmur_hash32 is a GPU kernel covered in TestTrainerExactLogprobsCUDA).
        out_det = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            toks_d = _make_sampler(enable_deterministic=True).forward(
                out_det,
                _make_sampling_info(bs, temperatures=temps, all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=positions,
            )
        _assert_fp32_bits_equal(
            self,
            out_det.next_token_logprobs,
            ref_scaled[torch.arange(bs, device="cpu"), toks_d.long()],
            "deterministic_sampled",
        )
        for i, ids in enumerate(probe_ids):
            if ids is not None:
                _assert_fp32_bits_equal(
                    self,
                    out_det.next_token_token_ids_logprobs_val[i],
                    ref_scaled[i, torch.tensor(ids, dtype=torch.long, device="cpu")],
                    f"deterministic_sampled probe row {i}",
                )

        # 2a. Truncated sampling (top_k + top_p, simple_sampling_case=False) must
        # still return full-vocab FP32 log_softmax(logits.float() / T).
        out_trunc = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
        trunc_info = _make_sampling_info(bs, temperatures=temps, all_greedy=False)
        trunc_info.facts = SamplingFacts(
            all_greedy=False, any_greedy=False, need_top_k=True, need_top_p=True
        )
        trunc_info.top_ks = torch.full((bs,), 8, dtype=torch.int32, device="cpu")
        trunc_info.top_ps = torch.full((bs,), 0.9, dtype=torch.float32, device="cpu")
        trunc_info.min_ps = torch.zeros((bs,), dtype=torch.float32, device="cpu")
        with (
            patch.object(
                sampler_module,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(sampling_backend="pytorch")
                ),
            ),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(42)
            toks_tr = _make_sampler(enable_deterministic=True).forward(
                out_trunc,
                trunc_info,
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=positions,
            )
        _assert_fp32_bits_equal(
            self,
            out_trunc.next_token_logprobs,
            ref_scaled[torch.arange(bs, device="cpu"), toks_tr.long()],
            "deterministic_truncated_topk_topp",
        )

        # 2b. Sampler(enable_deterministic=False) inside batch-invariant mode.
        out_bi = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
        with (
            patch.object(
                batch_invariant_ops,
                "is_batch_invariant_mode_enabled",
                return_value=True,
            ),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(42)
            toks_bi = _make_sampler(enable_deterministic=False).forward(
                out_bi,
                _make_sampling_info(bs, temperatures=temps, all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=positions,
            )
        _assert_fp32_bits_equal(
            self,
            out_bi.next_token_logprobs,
            ref_scaled[torch.arange(bs, device="cpu"), toks_bi.long()],
            "bi_context_sampled",
        )

        # 3. SGLANG_RETURN_ORIGINAL_LOGPROB=True
        out_orig = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
        with (
            patch.object(sampler_module, "SGLANG_RETURN_ORIGINAL_LOGPROB", True),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(42)
            toks_o = _make_sampler(enable_deterministic=True).forward(
                out_orig,
                _make_sampling_info(bs, temperatures=temps, all_greedy=False),
                return_logprob=True,
                top_logprobs_nums=top_ks,
                token_ids_logprobs=probe_ids,
                positions=positions,
            )
        _assert_fp32_bits_equal(
            self,
            out_orig.next_token_logprobs,
            ref_unscaled[torch.arange(bs, device="cpu"), toks_o.long()],
            "original_logprob",
        )

        # 4. Pre-watermark logprob_logits (greedy + sampled)
        for is_greedy, ref in ((True, ref_unscaled), (False, ref_scaled)):
            out_wm = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                toks_w = _make_sampler(enable_deterministic=True).forward(
                    out_wm,
                    _make_sampling_info(bs, temperatures=temps, all_greedy=is_greedy),
                    return_logprob=True,
                    top_logprobs_nums=top_ks,
                    token_ids_logprobs=probe_ids,
                    positions=positions,
                    logprob_logits=bf16_logits.clone(),
                )
            _assert_fp32_bits_equal(
                self,
                out_wm.next_token_logprobs,
                ref[torch.arange(bs, device="cpu"), toks_w.long()],
                f"watermark all_greedy={is_greedy}",
            )

    def test_spec_logprobs_fp32_under_deterministic_mode(self):
        gen = torch.Generator(device="cpu").manual_seed(13)
        bs, width, vocab = 3, 4, 128
        bf16_logits = (
            torch.randn(bs * width, vocab, generator=gen, device="cpu") * 4.0
        ).to(torch.bfloat16)
        accept_tokens = torch.randint(
            0, vocab, (bs * width,), generator=gen, device="cpu"
        )
        temps = torch.tensor([[0.7], [1.0], [1.5]], dtype=torch.float32, device="cpu")
        temps_exp = torch.repeat_interleave(temps, width, dim=0)
        ref_unscaled = F.log_softmax(bf16_logits.float(), dim=-1)
        ref_scaled = F.log_softmax(bf16_logits.float() / temps_exp, dim=-1)

        with patch.object(
            batch_invariant_ops,
            "is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            # Greedy (uniform top_k)
            batch_g = SimpleNamespace(
                seq_lens=[10] * bs,
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(all_greedy=True, any_greedy=True),
                    temperatures=temps,
                ),
                top_logprobs_nums=[3, 3, 3],
                token_ids_logprobs=[[0, 5], None, [127]],
            )
            out_g = LogitsProcessorOutput(next_token_logits=bf16_logits)
            compute_spec_logprobs(batch_g, out_g, bf16_logits, accept_tokens, width)
            _assert_fp32_bits_equal(
                self,
                out_g.next_token_logprobs,
                ref_unscaled.gather(1, accept_tokens.view(-1, 1)).view(bs, width),
                "spec_greedy",
            )
            _assert_fp32_bits_equal(
                self,
                out_g.next_token_top_logprobs_val,
                ref_unscaled.gather(1, out_g.next_token_top_logprobs_idx),
                "spec_greedy_topk",
            )

            # Original logprob mode (heterogeneous top_k)
            batch_o = SimpleNamespace(
                seq_lens=[10] * bs,
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(all_greedy=False, any_greedy=False),
                    temperatures=temps,
                ),
                top_logprobs_nums=[3, 0, 2],
                token_ids_logprobs=[[1, 9], None, [2]],
            )
            out_o = LogitsProcessorOutput(next_token_logits=bf16_logits)
            with envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(True):
                compute_spec_logprobs(batch_o, out_o, bf16_logits, accept_tokens, width)
            _assert_fp32_bits_equal(
                self,
                out_o.next_token_logprobs,
                ref_unscaled.gather(1, accept_tokens.view(-1, 1)).view(bs, width),
                "spec_original",
            )

            # Sampled (T > 0)
            out_s = LogitsProcessorOutput(next_token_logits=bf16_logits)
            with envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(False):
                compute_spec_logprobs(batch_o, out_s, bf16_logits, accept_tokens, width)
            _assert_fp32_bits_equal(
                self,
                out_s.next_token_logprobs,
                ref_scaled.gather(1, accept_tokens.view(-1, 1)).view(bs, width),
                "spec_sampled",
            )

    def test_scoring_paths_fp32_under_deterministic_mode(self):
        gen = torch.Generator(device="cpu").manual_seed(17)
        bf16_logits = (torch.randn(5, 64, generator=gen, device="cpu") * 4.0).to(
            torch.bfloat16
        )
        ref = F.log_softmax(bf16_logits.float(), dim=-1)
        # Built before BI mode turns on, with fast input logprobs enabled.
        with (
            envs.SGLANG_ENABLE_FAST_INPUT_LOGPROBS.override(True),
            published_topology(),
        ):
            lp = LogitsProcessor(SimpleNamespace(vocab_size=bf16_logits.shape[-1]))
        self.assertTrue(lp.input_logprob_processor.enable_fast_input_logprobs)
        lp._get_logits = lambda hidden, *a, **kw: hidden

        with patch.object(
            batch_invariant_ops,
            "is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            # 1. OutputLogprobProcessor.compute_logprobs_only
            out_only = OutputLogprobProcessor().compute_logprobs_only(
                next_token_logits=bf16_logits,
                top_logprobs_nums=[2, 0, 3, 1, 0],
                token_ids_logprobs=[[0, 3], [1], None, [63], [2, 4]],
                preprocess_fn=lambda x: x,
            )
            _assert_fp32_bits_equal(
                self,
                out_only.token_ids_logprobs_val[0],
                ref[0, [0, 3]],
                "logprobs_only",
            )
            _assert_fp32_bits_equal(
                self,
                out_only.top_logprobs_val[2],
                ref[2, out_only.top_logprobs_idx[2]],
                "logprobs_only_topk",
            )

            # 2. LogitsProcessor.compute_logprobs_for_multi_item_scoring & at_positions
            input_ids = torch.arange(5, dtype=torch.long, device="cpu")
            meta = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens_cpu=[5],
                extend_token_ids_logprob=True,
                extend_return_top_logprob=True,
                top_logprobs_nums=[2],
                token_ids_logprobs=[[0, 7]],
            )
            mis_out = lp.compute_logprobs_for_multi_item_scoring(
                input_ids,
                bf16_logits,
                None,
                meta,
                [torch.tensor([1, 3], dtype=torch.long, device="cpu")],
            )
            _assert_fp32_bits_equal(
                self,
                mis_out.input_token_ids_logprobs_val[0],
                ref[torch.tensor([0, 2], device="cpu")][:, [0, 7]],
                "mis_scoring",
            )

            pos_out = lp.compute_logprobs_at_positions(
                input_ids,
                bf16_logits,
                None,
                meta,
                [torch.tensor([1, 4], dtype=torch.long, device="cpu")],
            )
            _assert_fp32_bits_equal(
                self,
                pos_out.input_token_ids_logprobs_val[0],
                ref[torch.tensor([1, 4], device="cpu")][:, [0, 7]],
                "position_scoring",
            )

    def test_default_non_deterministic_keeps_input_dtype(self):
        # Negative branch: with deterministic inference and BI mode both off,
        # InputLogprobProcessor(enable_fast=False) preserves the logits' dtype.
        proc = InputLogprobProcessor(vocab_size=32)
        proc.enable_fast_input_logprobs = False
        batch = _make_input_batch([(3, 0), (2, 2), (4, 1)], 32, torch.bfloat16)
        pruned_states, sample_idx, lp_idx, t2s, meta = batch
        res, _ = proc.forward(
            pruned_states=pruned_states,
            sample_indices=sample_idx,
            input_logprob_indices=lp_idx,
            token_to_seq_idx=t2s,
            lm_head=None,
            get_logits_fn=lambda states, *a, **kw: states,
            logits_metadata=meta,
        )
        self.assertEqual(res.token_logprobs.dtype, torch.bfloat16)

    def test_batch_invariant_log_softmax_half_to_float_and_empty(self):
        from sglang.srt.batch_invariant_ops import batch_invariant_ops as bi_mod

        empty_rows = torch.empty((0, 64), dtype=torch.bfloat16, device="cpu")
        out_htf = bi_mod._log_softmax_batch_invariant(empty_rows, -1, True)
        self.assertEqual(out_htf.shape, (0, 64))
        self.assertEqual(out_htf.dtype, torch.float32)

        empty_cols = torch.empty((3, 0), dtype=torch.bfloat16, device="cpu")
        out_cols = bi_mod._log_softmax_batch_invariant(empty_cols, -1, False)
        self.assertEqual(out_cols.shape, (3, 0))
        self.assertEqual(out_cols.dtype, torch.bfloat16)

        scalar = torch.tensor(3.5, dtype=torch.bfloat16, device="cpu")
        out_scalar = bi_mod._log_softmax_batch_invariant(scalar, -1, True)
        self.assertEqual(out_scalar.shape, ())
        self.assertEqual(out_scalar.dtype, torch.float32)
        self.assertEqual(out_scalar.item(), 0.0)

        # Non-empty _half_to_float=True must forward dtype=torch.float32 (not assert).
        x = torch.randn(4, 32, dtype=torch.bfloat16, device="cpu")
        seen: dict = {}

        def fake_log_softmax(inp, dim=-1, *, dtype=None):
            seen["dtype"] = dtype
            return F.log_softmax(inp.float(), dim=dim).to(dtype or inp.dtype)

        with patch.object(bi_mod, "log_softmax", side_effect=fake_log_softmax):
            got = bi_mod._log_softmax_batch_invariant(x, -1, True)
        self.assertEqual(seen["dtype"], torch.float32)
        self.assertEqual(got.dtype, torch.float32)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestTrainerExactLogprobsCUDA(CustomTestCase):
    """CUDA kernel and path checks for batch-invariant FP32 logprobs."""

    def test_cuda_log_softmax_half_to_float_and_bf16_match_fp32_bitwise(self):
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

        for vocab_size in (128256, 151936):
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(vocab_size=vocab_size, dtype=dtype):
                    gen = torch.Generator(device="cuda").manual_seed(0)
                    x = (
                        torch.randn(64, vocab_size, device="cuda", generator=gen) * 4.0
                    ).to(dtype)
                    # Include a mixed-scale row where sub-FP32 (vals - max_val)
                    # rounds away mantissa bits if not upcast to FP32 before launch.
                    x[0, :5] = torch.tensor(
                        [10.0, 9.5, 9.0, 1.03125, 0.99609375],
                        dtype=dtype,
                        device="cuda",
                    )
                    x[0, 5:] = torch.tensor(-20.0, dtype=dtype, device="cuda")
                    with set_batch_invariant_mode(True):
                        ref_fp32 = F.log_softmax(x.float(), dim=-1)
                        got_htf = F.log_softmax(x, dim=-1, dtype=torch.float32)
                        got_aten_htf = torch.ops.aten._log_softmax(x, -1, True)
                        got_same = F.log_softmax(x, dim=-1)
                    _assert_fp32_bits_equal(
                        self, got_htf, ref_fp32, f"half_to_float {vocab_size} {dtype}"
                    )
                    _assert_fp32_bits_equal(
                        self,
                        got_aten_htf,
                        ref_fp32,
                        f"aten_half_to_float {vocab_size} {dtype}",
                    )
                    self.assertTrue(
                        torch.equal(got_same, ref_fp32.to(dtype)),
                        f"same-dtype {vocab_size} {dtype}: max diff "
                        f"{(got_same.float() - ref_fp32.to(dtype).float()).abs().max().item():.3e}",
                    )
                    # Verify normalization: the old BF16 sum_exp dropped tail blocks.
                    prob_sum = torch.exp(ref_fp32).sum(dim=-1)
                    torch.testing.assert_close(
                        prob_sum, torch.ones_like(prob_sum), rtol=1e-4, atol=1e-4
                    )

    def test_cuda_log_softmax_batch_invariant_and_edge_rows(self):
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

        gen = torch.Generator(device="cuda").manual_seed(42)
        x_fp32 = torch.randn(64, 151936, device="cuda", generator=gen) * 4.0
        for dtype in (torch.float32, torch.bfloat16):
            x = x_fp32.to(dtype)
            with set_batch_invariant_mode(True):
                full = F.log_softmax(x, dim=-1, dtype=torch.float32)
                for bs in (1, 3, 17):
                    sub = F.log_softmax(x[:bs], dim=-1, dtype=torch.float32)
                    _assert_fp32_bits_equal(self, sub, full[:bs], f"{dtype} bs={bs}")

        # Extreme / masked / special rows:
        # row 0: dominant logit; row 1: all negative; row 2: masked tail;
        # row 3: all -inf (must not produce NaN); row 4: [NaN, -inf] (must propagate NaN);
        # row 5: +inf (must match PyTorch NaN/-inf semantics).
        edge = torch.randn(6, 151936, device="cuda", generator=gen)
        edge[0, 7] = 1e4
        edge[1, :] = -1e4
        edge[2, 100:] = float("-inf")
        edge[3, :] = float("-inf")
        edge[4, :] = float("-inf")
        edge[4, 13] = float("nan")
        edge[5, 0] = float("inf")
        with set_batch_invariant_mode(True):
            out = F.log_softmax(edge, dim=-1)
        self.assertFalse(out[:4].isnan().any().item())
        self.assertTrue((out[3] == float("-inf")).all().item())
        self.assertTrue(
            out[4].isnan().all().item(), "[NaN, -inf] row must propagate NaN"
        )
        self.assertTrue(out[5, 0].isnan().item(), "+inf lane must be NaN")
        ref = torch.log_softmax(edge[:3].double(), dim=-1).float()
        finite = torch.isfinite(ref)
        self.assertTrue(torch.equal(torch.isfinite(out[:3]), finite))
        torch.testing.assert_close(out[:3][finite], ref[finite], atol=1e-5, rtol=1e-5)

        # float64 (USE_FP64=True via libdevice.exp/log), 1D, 3D, and non-contiguous layouts.
        x64 = torch.randn(8, 2048, device="cuda", dtype=torch.float64, generator=gen)
        x1d = torch.randn(2048, device="cuda", dtype=torch.bfloat16, generator=gen)
        x3d = torch.randn(
            2, 3, 2048, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        x_nc = torch.randn(
            2048, 8, device="cuda", dtype=torch.bfloat16, generator=gen
        ).t()
        self.assertFalse(x_nc.is_contiguous())
        with set_batch_invariant_mode(True):
            out64 = F.log_softmax(x64, dim=-1)
            out1d = F.log_softmax(x1d, dim=-1, dtype=torch.float32)
            ref1d = F.log_softmax(x1d.float(), dim=-1)
            out3d = F.log_softmax(x3d, dim=-1, dtype=torch.float32)
            ref3d = F.log_softmax(x3d.float(), dim=-1)
            out_nc = F.log_softmax(x_nc, dim=-1, dtype=torch.float32)
            ref_nc = F.log_softmax(x_nc.contiguous().float(), dim=-1)
        self.assertEqual(out64.dtype, torch.float64)
        torch.testing.assert_close(
            out64, torch.log_softmax(x64.cpu(), dim=-1).cuda(), atol=1e-12, rtol=1e-12
        )
        _assert_fp32_bits_equal(self, out1d, ref1d, "1D half_to_float")
        _assert_fp32_bits_equal(self, out3d, ref3d, "3D half_to_float")
        _assert_fp32_bits_equal(self, out_nc, ref_nc, "non-contiguous half_to_float")

    def test_cuda_all_sglang_paths_match_bi_log_softmax_bitwise(self):
        from sglang.srt.batch_invariant_ops import log_softmax as bi_log_softmax
        from sglang.srt.batch_invariant_ops import (
            set_batch_invariant_mode,
        )

        vocab = 151936
        gen = torch.Generator(device="cuda").manual_seed(23)
        bf16_logits = (torch.randn(4, vocab, device="cuda", generator=gen) * 4.0).to(
            torch.bfloat16
        )
        temps = [0.7, 1.0, 1.3, 0.5]
        temps_t = torch.tensor(temps, dtype=torch.float32, device="cuda").view(4, 1)

        with set_batch_invariant_mode(True):
            ref_unscaled = bi_log_softmax(bf16_logits.float(), dim=-1)
            ref_scaled = bi_log_softmax(bf16_logits.float() / temps_t, dim=-1)

            # InputLogprobProcessor (fast env var ON, BI forces canonical FP32 log_softmax)
            # Also exercise borrow_logprob_memory=True to ensure pinned buffer stays FP32.
            with envs.SGLANG_ENABLE_FAST_INPUT_LOGPROBS.override(True):
                proc = InputLogprobProcessor(vocab_size=vocab)
                batch = _make_input_batch(
                    [(3, 0), (2, 2), (4, 1)], vocab, torch.bfloat16, device="cuda"
                )
                pruned_states, sample_idx, lp_idx, t2s, meta = batch
                res_in, _ = proc.forward(
                    pruned_states=pruned_states,
                    sample_indices=sample_idx,
                    input_logprob_indices=lp_idx,
                    token_to_seq_idx=t2s,
                    lm_head=None,
                    get_logits_fn=lambda states, *a, **kw: states,
                    logits_metadata=meta,
                )
                from contextlib import nullcontext

                with patch.object(
                    logprob_processor,
                    "borrow_graph_pool",
                    return_value=nullcontext(),
                ):
                    res_borrow, _ = proc._forward_by_chunk(
                        pruned_states=pruned_states,
                        sample_indices=sample_idx,
                        input_logprob_indices=lp_idx,
                        token_to_seq_idx=t2s,
                        lm_head=None,
                        get_logits_fn=lambda states, *a, **kw: states,
                        logits_metadata=meta,
                        chunk_size=2,
                        borrow_logprob_memory=True,
                        borrow_logits_memory=False,
                    )
            exp_in = bi_log_softmax(pruned_states[lp_idx].float(), dim=-1)[
                torch.arange(len(lp_idx), device="cuda"),
                meta.extend_input_logprob_token_ids_gpu,
            ]
            _assert_fp32_bits_equal(self, res_in.token_logprobs, exp_in, "cuda_input")
            self.assertIsNotNone(res_borrow.input_copy_done)
            res_borrow.input_copy_done.synchronize()
            _assert_fp32_bits_equal(
                self, res_borrow.token_logprobs, exp_in.cpu(), "cuda_input_borrow"
            )

            # Sampler greedy + sampled
            positions = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda")
            out_g = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
            toks_g = _make_sampler(enable_deterministic=True).forward(
                out_g,
                _make_sampling_info(
                    4, temperatures=[1.0] * 4, all_greedy=True, device="cuda"
                ),
                return_logprob=True,
                top_logprobs_nums=[3, 0, 2, 1],
                token_ids_logprobs=[[0, 10], None, [5], [100]],
                positions=positions,
            )
            _assert_fp32_bits_equal(
                self,
                out_g.next_token_logprobs,
                ref_unscaled[torch.arange(4, device="cuda"), toks_g.long()],
                "cuda_sampler_greedy",
            )

            out_s = LogitsProcessorOutput(next_token_logits=bf16_logits.clone())
            toks_s = _make_sampler(enable_deterministic=True).forward(
                out_s,
                _make_sampling_info(
                    4,
                    temperatures=temps,
                    all_greedy=False,
                    sampling_seeds=[11, 12, 13, 14],
                    device="cuda",
                ),
                return_logprob=True,
                top_logprobs_nums=[3, 0, 2, 1],
                token_ids_logprobs=[[0, 10], None, [5], [100]],
                positions=positions,
            )
            _assert_fp32_bits_equal(
                self,
                out_s.next_token_logprobs,
                ref_scaled[torch.arange(4, device="cuda"), toks_s.long()],
                "cuda_sampler_sampled",
            )

            # compute_spec_logprobs
            accept_tokens = torch.randint(0, vocab, (4,), device="cuda", generator=gen)
            batch_spec = SimpleNamespace(
                seq_lens=[10, 10],
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(all_greedy=False, any_greedy=False),
                    temperatures=torch.tensor(
                        [[0.7], [1.3]], dtype=torch.float32, device="cuda"
                    ),
                ),
                top_logprobs_nums=[3, 3],
                token_ids_logprobs=[[0, 5], [1, 7]],
            )
            out_spec = LogitsProcessorOutput(next_token_logits=bf16_logits)
            compute_spec_logprobs(
                batch_spec, out_spec, bf16_logits, accept_tokens, width=2
            )
            spec_temps = torch.tensor([[0.7], [0.7], [1.3], [1.3]], device="cuda")
            exp_spec = (
                bi_log_softmax(bf16_logits.float() / spec_temps, dim=-1)
                .gather(1, accept_tokens.view(-1, 1))
                .view(2, 2)
            )
            _assert_fp32_bits_equal(
                self, out_spec.next_token_logprobs, exp_spec, "cuda_spec"
            )

    def test_cuda_negative_control_bi_off_differs(self):
        # Negative control: ATen log_softmax and fast row_logsumexp use different
        # reduction orders than batch_invariant_ops.log_softmax, so they must
        # differ on real 151,936-wide logits (proving the bit-exact checks discriminate).
        from sglang.srt.batch_invariant_ops import log_softmax as bi_log_softmax
        from sglang.srt.batch_invariant_ops import (
            set_batch_invariant_mode,
        )

        vocab = 151936
        gen = torch.Generator(device="cuda").manual_seed(99)
        x = (
            (torch.randn(64, vocab, device="cuda", generator=gen) * 4.0)
            .to(torch.bfloat16)
            .float()
        )
        with set_batch_invariant_mode(False):
            aten_lp = F.log_softmax(x, dim=-1)
            row_max, row_log_sum = logprob_processor.compute_row_log_normalizer(x)
            fast_tok = (x[:, 0] - row_max) - row_log_sum
        bi_lp = bi_log_softmax(x, dim=-1)
        aten_diff_rows = int(
            (aten_lp.view(torch.int32) != bi_lp.view(torch.int32))
            .any(dim=1)
            .sum()
            .item()
        )
        fast_diff_rows = int(
            (fast_tok.view(torch.int32) != bi_lp[:, 0].view(torch.int32)).sum().item()
        )
        self.assertGreater(
            aten_diff_rows, 0, "expected ATen log_softmax to differ from BI"
        )
        self.assertGreater(
            fast_diff_rows, 0, "expected fast row_logsumexp to differ from BI"
        )


if __name__ == "__main__":
    unittest.main()
