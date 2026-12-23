"""Fast input-logprob path must match the log-softmax reference.

The fast path (SGLANG_ENABLE_FAST_INPUT_LOGPROBS) computes token / top-k /
token-ids logprobs directly from logits with a per-row logsumexp normalizer,
never materializing the full-vocab log-softmax. Same math, so results must
agree with the reference path to floating-point tolerance, with identical
top-k indices, across chunk splits and heterogeneous per-sequence params.
"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.layers import logprob_processor as logprob_processor_mod
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    configure_logprob_chunk_size,
)
from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    compute_logprob_chunk_size,
    compute_row_log_normalizer,
    get_token_ids_logprobs_chunk,
    logprob_chunk_bytes_per_row,
)
from sglang.srt.lora.backend.lmhead_mixing import LoRABackendLmHeadMixing
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.logprob_test_utils import coverage_cases, finalized
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

VOCAB = 11
# Heterogeneous per-sequence parameters; uniform ones hide misalignment.
TOPK_CYCLE = [2, 0, 3]
# [] is a valid probe set distinct from None (opt-out).
TOKEN_IDS_CYCLE = [[0, 3], None, [1], []]
# start == extend_len is the zero-logprob-row shape. Order determines the cyclic
# width-3 heterogeneous coverage cases.
SEQ_SPEC_MENU = ((1, 1), (3, 0), (4, 1), (5, 5), (6, 2))
# 5 singletons + 5*5 ordered pairs + 4*5 wide cases at width 3.
EXPECTED_CASES = 50


def _build_batch(seq_specs, dtype, vocab=VOCAB):
    """seq_specs: list of (extend_len, logprob_start_len). Mirrors
    LogitsProcessor._get_pruned_states for the extend-with-logprobs path."""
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
        pruned_rows.append(torch.randn(rows, vocab).to(dtype))
        token_to_seq_idx.extend([idx] * rows)
        sample_pt += rows
        sample_indices.append(sample_pt)
        n_lp = extend_len - start
        input_logprob_indices.extend([lp_pt + i for i in range(n_lp)])
        lp_pt += rows
        pruned_lens.append(n_lp)
    metadata = SimpleNamespace(
        sample_indices_cpu=sample_indices,
        input_logprob_indices_cpu=input_logprob_indices,
        extend_return_top_logprob=True,
        extend_token_ids_logprob=True,
        top_logprobs_nums=[TOPK_CYCLE[i % 3] for i in range(len(seq_specs))],
        input_candidate_selectors=None,
        extend_logprob_pruned_lens_cpu=pruned_lens,
        extend_input_logprob_token_ids_gpu=torch.zeros(
            len(input_logprob_indices), dtype=torch.int64
        ),
        token_ids_logprobs=[
            TOKEN_IDS_CYCLE[i % len(TOKEN_IDS_CYCLE)] for i in range(len(seq_specs))
        ],
    )
    return (
        torch.cat(pruned_rows),
        torch.tensor(sample_indices, dtype=torch.int64),
        torch.tensor(input_logprob_indices, dtype=torch.int64),
        token_to_seq_idx,
        metadata,
    )


def _run(proc, batch, fast, chunk_size):
    pruned_states, sample_indices, input_logprob_indices, t2s, metadata = batch
    proc.enable_logprobs_chunk = chunk_size is not None
    proc.logprobs_chunk_size = chunk_size if chunk_size is not None else 10**9
    proc.enable_fast_input_logprobs = fast

    def get_logits_fn(states, lm_head, logits_metadata, **kwargs):
        return states

    result, sampled = proc.forward(
        pruned_states=pruned_states,
        sample_indices=sample_indices,
        input_logprob_indices=input_logprob_indices,
        token_to_seq_idx=t2s,
        lm_head=None,
        get_logits_fn=get_logits_fn,
        logits_metadata=metadata,
    )
    return finalized(result), sampled


def _assert_nested_close(test, ref, got, label, rtol, atol):
    test.assertEqual(_shape_of(ref), _shape_of(got), label)
    ref_flat = _flatten(ref)
    got_flat = _flatten(got)
    if ref_flat:
        torch.testing.assert_close(
            torch.tensor(ref_flat, dtype=torch.float64),
            torch.tensor(got_flat, dtype=torch.float64),
            rtol=rtol,
            atol=atol,
            msg=label,
        )


def _flatten(nested):
    if isinstance(nested, list):
        return [x for item in nested for x in _flatten(item)]
    return [nested]


def _shape_of(nested):
    if isinstance(nested, list):
        return [_shape_of(item) for item in nested]
    return None


def _sync_error(fn):
    """The RuntimeError torch raises if `fn` synchronizes, or None."""
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
    except RuntimeError as exc:
        return exc
    finally:
        torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
    return None


class TestFastInputLogprobs(CustomTestCase):
    def _sweep(self, dtype, rtol, atol):
        torch.manual_seed(0)
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        combos = list(coverage_cases(SEQ_SPEC_MENU, max_seqs=3))
        self.assertEqual(len(combos), EXPECTED_CASES)
        tried = 0
        for combo in combos:
            batch = _build_batch(list(combo), dtype)
            for chunk_size in (None, 1, 2, 3, 5):
                tried += 1
                ref, ref_sampled = _run(proc, batch, False, chunk_size)
                got, got_sampled = _run(proc, batch, True, chunk_size)
                label = f"specs={list(combo)} chunk={chunk_size} dtype={dtype}"
                # Top-k order comes from the same values shifted by a
                # per-row constant, so indices must match exactly.
                self.assertEqual(ref.top_logprobs_idx, got.top_logprobs_idx, label)
                self.assertEqual(
                    ref.token_ids_logprobs_idx, got.token_ids_logprobs_idx, label
                )
                _assert_nested_close(
                    self,
                    ref.top_logprobs_val,
                    got.top_logprobs_val,
                    label,
                    rtol,
                    atol,
                )
                _assert_nested_close(
                    self,
                    ref.token_ids_logprobs_val,
                    got.token_ids_logprobs_val,
                    label,
                    rtol,
                    atol,
                )
                torch.testing.assert_close(
                    ref.token_logprobs.float(),
                    got.token_logprobs.float(),
                    rtol=rtol,
                    atol=atol,
                    msg=label,
                )
                torch.testing.assert_close(ref_sampled, got_sampled, msg=label)
        self.assertGreater(tried, 100)

    def test_fast_matches_reference_fp32(self):
        self._sweep(torch.float32, rtol=1e-5, atol=1e-5)

    def test_fast_matches_float64_truth_bf16(self):
        # bf16 log_softmax rounds near-ties together, so the reference path's
        # top-k ORDER is not reproducible from raw logits; validate the fast
        # path against float64 ground truth instead. The fast path only
        # rounds at the bf16 logits themselves (normalizer is fp32), so it
        # sits much closer to the truth than bf16 resolution.
        torch.manual_seed(0)
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        for combo in coverage_cases(SEQ_SPEC_MENU, max_seqs=3):
            batch = _build_batch(list(combo), torch.bfloat16)
            pruned_states, _, input_logprob_indices, _, metadata = batch
            truth = torch.log_softmax(pruned_states.double(), dim=-1)[
                input_logprob_indices
            ]
            for chunk_size in (None, 2, 5):
                got, _ = _run(proc, batch, True, chunk_size)
                label = f"specs={list(combo)} chunk={chunk_size}"
                self._assert_rows_match_truth(got, truth, metadata, label, atol=1e-4)

    def _assert_rows_match_truth(self, got, truth, metadata, label, atol):
        pt = 0
        for s, pruned_len in enumerate(metadata.extend_logprob_pruned_lens_cpu):
            if pruned_len <= 0:
                self.assertEqual(got.top_logprobs_val[s], [], label)
                continue
            k = metadata.top_logprobs_nums[s]
            probe_ids = metadata.token_ids_logprobs[s]
            for j in range(pruned_len):
                row_truth = truth[pt + j]
                vals = got.top_logprobs_val[s][j]
                idxs = got.top_logprobs_idx[s][j]
                self.assertEqual(len(vals), k, label)
                for v, i in zip(vals, idxs):
                    self.assertAlmostEqual(
                        v, row_truth[i].item(), delta=atol, msg=label
                    )
                if probe_ids is not None:
                    probe_vals = got.token_ids_logprobs_val[s][j]
                    for v, i in zip(probe_vals, probe_ids):
                        self.assertAlmostEqual(
                            v, row_truth[i].item(), delta=atol, msg=label
                        )
            pt += pruned_len

    def test_shift_invariant_large_offset(self):
        # Regression: a large common fp32 offset must not round the log-sum
        # term away. Uniform logits at 1e8 have true logprob -log(vocab).
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            logits = torch.full((4, 1000), 1e8, dtype=torch.float32, device=device)
            row_max, row_log_sum = compute_row_log_normalizer(logits)
            logprob = (logits[:, 0].float() - row_max) - row_log_sum
            expected = -torch.log(torch.tensor(1000.0))
            torch.testing.assert_close(
                logprob.cpu(), expected.expand(4), rtol=1e-5, atol=1e-5
            )

    def test_fast_path_emits_fp32_logprobs(self):
        # Chosen dtype policy: the fast path returns fp32 token logprobs
        # regardless of logits dtype (the normalizer is fp32, so fp32 is the
        # true precision of the result), while the log_softmax path keeps
        # the logits dtype. Runs on CPU CI so the policy is pinned even
        # where the CUDA kernels never execute.
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        batch = _build_batch([(4, 1), (3, 0)], torch.bfloat16)
        got, _ = _run(proc, batch, True, None)
        self.assertEqual(got.token_logprobs.dtype, torch.float32)
        ref, _ = _run(proc, batch, False, None)
        self.assertEqual(ref.token_logprobs.dtype, torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_tiny_shapes(self):
        from sglang.srt.layers.logsumexp import row_logsumexp_topk

        for rows, cols, k in ((1, 1, 1), (3, 2, 2), (2, 3, 1), (2, 5, 5)):
            logits = torch.randn(rows, cols, device="cuda")
            got_m, got_ls, got_v, got_i = row_logsumexp_topk(logits, k)
            ref_v, ref_i = torch.topk(logits, k, dim=-1, sorted=True)
            self.assertTrue(torch.equal(got_v, ref_v.float()), (rows, cols, k))
            self.assertTrue(torch.equal(got_i, ref_i), (rows, cols, k))
            torch.testing.assert_close(
                got_m + got_ls,
                torch.logsumexp(logits.double(), dim=-1).float(),
                rtol=1e-5,
                atol=1e-5,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_run_to_run_deterministic(self):
        from sglang.srt.layers.logsumexp import row_logsumexp_topk

        torch.manual_seed(0)
        logits = torch.randn(512, 151936, dtype=torch.bfloat16, device="cuda")
        a = row_logsumexp_topk(logits, 5)
        b = row_logsumexp_topk(logits, 5)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_logsumexp_topk_matches_torch(self):
        from sglang.srt.layers.logsumexp import row_logsumexp, row_logsumexp_topk

        torch.manual_seed(0)
        for k in (1, 2, 3, 5, 8):
            for dtype in (torch.float32, torch.bfloat16):
                logits = torch.randn(64, 151936, dtype=dtype, device="cuda")
                got_m, got_ls, got_v, got_i = row_logsumexp_topk(logits, k)
                # The (max, log_sum) pair is bitwise the non-fused kernel's.
                ref_m, ref_ls = row_logsumexp(logits)
                self.assertTrue(torch.equal(got_m, ref_m), (k, dtype))
                self.assertTrue(torch.equal(got_ls, ref_ls), (k, dtype))
                ref_v, ref_i = torch.topk(logits, k, dim=-1, sorted=True)
                self.assertTrue(torch.equal(got_v, ref_v.float()), (k, dtype))
                if dtype == torch.float32:
                    # fp32 randn is tie-free w.h.p.: indices match exactly.
                    self.assertTrue(torch.equal(got_i, ref_i), (k, dtype))
                else:
                    # bf16 has value ties; indices must point at the values.
                    self.assertTrue(
                        torch.equal(logits.gather(-1, got_i).float(), got_v),
                        (k, dtype),
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_topk_tie_break_is_lowest_index(self):
        from sglang.srt.layers.logsumexp import row_logsumexp_topk

        logits = torch.zeros(1, 1000, device="cuda")
        logits[0, [7, 3, 500]] = 5.0
        _, _, _, got_i = row_logsumexp_topk(logits, 3)
        self.assertEqual(got_i[0].tolist(), [3, 7, 500])

        # -0.0 and +0.0 must share the same ranking key both within a segment
        # and across segments/blocks, breaking ties by lowest index.
        signed_zeros = torch.tensor([[-0.0, 0.0, -1.0, -2.0]], device="cuda")
        _, _, _, got_i = row_logsumexp_topk(signed_zeros, 1)
        self.assertEqual(got_i[0].tolist(), [0])
        _, _, _, got_i = row_logsumexp_topk(signed_zeros, 2)
        self.assertEqual(got_i[0].tolist(), [0, 1])

        cross_seg = torch.full((1, 20000), -1.0, device="cuda")
        cross_seg[0, 10] = -0.0
        cross_seg[0, 17000] = 0.0
        _, _, _, got_i = row_logsumexp_topk(cross_seg, 2)
        self.assertEqual(got_i[0].tolist(), [10, 17000])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_topk_inf_rows(self):
        from sglang.srt.layers.logsumexp import row_logsumexp_topk

        logits = torch.full((3, 1000), float("-inf"), device="cuda")
        logits[1, 3] = 2.5
        _, _, got_v, got_i = row_logsumexp_topk(logits.bfloat16(), 2)
        self.assertEqual(got_i[0].tolist(), [0, 1])
        self.assertEqual(got_i[1, 0].item(), 3)
        self.assertFalse(got_v.isnan().any().item())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_topk_and_logsumexp_nan_rows(self):
        from sglang.srt.layers.logsumexp import row_logsumexp, row_logsumexp_topk

        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            # All-NaN rows (both +NaN and -NaN, padded and multi-block) must
            # terminate cleanly with NaN normalizers and lowest-index NaNs.
            for cols in (5, 4096, 20000):
                for nan_val in (float("nan"), -float("nan")):
                    logits = torch.full((2, cols), nan_val, dtype=dtype, device="cuda")
                    ref_m, ref_ls = row_logsumexp(logits)
                    self.assertTrue(ref_m.isnan().all(), (dtype, cols))
                    self.assertTrue(ref_ls.isnan().all(), (dtype, cols))
                    for k in (1, 2, 4, 8):
                        if k > cols:
                            continue
                        got_m, got_ls, got_v, got_i = row_logsumexp_topk(logits, k)
                        self.assertTrue(got_m.isnan().all(), (dtype, cols, k))
                        self.assertTrue(got_ls.isnan().all(), (dtype, cols, k))
                        self.assertTrue(got_v.isnan().all(), (dtype, cols, k))
                        self.assertEqual(got_i[0].tolist(), list(range(k)))

            # Multi-block mix: NaN only in a later block (> 16384), +/-inf, and
            # a clean finite row in the same batch.
            torch.manual_seed(0)
            mixed = torch.randn(4, 20000, dtype=dtype, device="cuda")
            mixed[0, 17000] = float("nan")
            mixed[1, [3, 19000]] = -float("nan")
            mixed[2, 5] = float("inf")
            mixed[2, 18000] = float("nan")
            for k in (1, 3, 8):
                got_m, got_ls, got_v, got_i = row_logsumexp_topk(mixed, k)
                ref_m, ref_ls = row_logsumexp(mixed)
                self.assertTrue(got_m[:3].isnan().all() and ref_m[:3].isnan().all())
                self.assertTrue(got_ls[:3].isnan().all() and ref_ls[:3].isnan().all())
                self.assertTrue(torch.equal(got_m[3:], ref_m[3:]))
                self.assertTrue(torch.equal(got_ls[3:], ref_ls[3:]))
                self.assertEqual(got_i[0, 0].item(), 17000)
                self.assertTrue(got_v[0, 0].isnan().item())
                expected_row1 = [3] if k == 1 else [3, 19000]
                self.assertEqual(got_i[1, : len(expected_row1)].tolist(), expected_row1)
                self.assertTrue(got_v[1, : len(expected_row1)].isnan().all())
                self.assertEqual(got_i[2, 0].item(), 18000)
                self.assertTrue(got_v[2, 0].isnan().item())
                if k >= 2:
                    self.assertEqual(got_i[2, 1].item(), 5)
                    self.assertEqual(got_v[2, 1].item(), float("inf"))
                ref_v, _ = torch.topk(mixed[3:], k, dim=-1, sorted=True)
                self.assertTrue(torch.equal(got_v[3:], ref_v.float()))

        # Non-contiguous sliced rows with NaN exercise row/col stride handling.
        base = torch.randn(8, 20000, device="cuda", dtype=torch.bfloat16)
        base[2, 17000] = float("nan")
        view = base[::2]
        got_m, got_ls, got_v, got_i = row_logsumexp_topk(view, 4)
        self.assertTrue(got_m[1].isnan().item())
        self.assertTrue(got_ls[1].isnan().item())
        self.assertTrue(got_v[1, 0].isnan().item())
        self.assertEqual(got_i[1, 0].item(), 17000)
        self.assertFalse(got_m[0].isnan().item() or got_m[2].isnan().item())

        # Explicit signaling-NaN (sNaN) bit patterns across fp32, bf16, and fp16
        # (both finite+sNaN and +inf+sNaN rows) must canonicalize top_vals to
        # +qNaN (0x7FC00000) and propagate NaN normalizers.
        snan_specs = (
            (torch.float32, torch.int32, (0x7F800001, -0x007FFFFF)),
            (torch.bfloat16, torch.int16, (0x7F81, -0x007F)),
            (torch.float16, torch.int16, (0x7C01, -0x03FF)),
        )
        for dtype, idtype, bit_vals in snan_specs:
            for bits in bit_vals:
                snan_scalar = torch.tensor(bits, dtype=idtype, device="cuda").view(
                    dtype
                )
                snan_rows = torch.zeros(2, 20000, dtype=dtype, device="cuda")
                snan_rows[0, 17000] = snan_scalar
                snan_rows[1, 5] = float("inf")
                snan_rows[1, 17000] = snan_scalar
                ref_m, ref_ls = row_logsumexp(snan_rows)
                self.assertTrue(ref_m.isnan().all(), (dtype, hex(bits)))
                self.assertTrue(ref_ls.isnan().all(), (dtype, hex(bits)))
                got_m, got_ls, got_v, got_i = row_logsumexp_topk(snan_rows, 2)
                self.assertTrue(got_m.isnan().all(), (dtype, hex(bits)))
                self.assertTrue(got_ls.isnan().all(), (dtype, hex(bits)))
                self.assertEqual(got_i[:, 0].tolist(), [17000, 17000])
                self.assertEqual(got_i[1, 1].item(), 5)
                self.assertEqual(got_v[1, 1].item(), float("inf"))
                self.assertEqual(
                    got_v[:, 0].view(torch.int32).tolist(),
                    [0x7FC00000, 0x7FC00000],
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fast_input_logprobs_nan_logits_on_cuda(self):
        pruned_states, sample_indices, input_lp_idx, t2s, metadata = _build_batch(
            [(3, 0), (3, 0)], torch.bfloat16
        )
        pruned_states = pruned_states.cuda()
        pruned_states[1, 4] = float("nan")
        pruned_states[4, 7] = float("nan")
        metadata.extend_input_logprob_token_ids_gpu = (
            metadata.extend_input_logprob_token_ids_gpu.cuda()
        )
        batch = (
            pruned_states,
            sample_indices.cuda(),
            input_lp_idx.cuda(),
            t2s,
            metadata,
        )
        truth = torch.log_softmax(pruned_states.double(), dim=-1)
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        for chunk_size in (None, 2):
            got, got_sampled = _run(proc, batch, True, chunk_size)
            self.assertTrue(got.token_logprobs[[1, 4]].isnan().all())
            self.assertFalse(got.token_logprobs[[0, 2, 3, 5]].isnan().any())
            self.assertEqual(got.top_logprobs_idx[0][1][0], 4)
            self.assertTrue(all(math.isnan(v) for v in got.top_logprobs_val[0][1]))
            for row_idx in (0, 2):
                for v, i in zip(
                    got.top_logprobs_val[0][row_idx], got.top_logprobs_idx[0][row_idx]
                ):
                    self.assertAlmostEqual(v, truth[row_idx, i].item(), delta=1e-4)
            self.assertFalse(got_sampled.isnan().any())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_row_logsumexp_kernel_matches_reference(self):
        from sglang.srt.layers.logsumexp import row_logsumexp

        torch.manual_seed(0)
        for rows, cols in ((0, 128), (3, 0), (1, 1), (7, 1000), (64, 151936)):
            for dtype in (torch.bfloat16, torch.float32):
                logits = torch.randn(rows, cols, dtype=dtype, device="cuda") * 8
                got_max, got_log_sum = row_logsumexp(logits)
                self.assertEqual(got_max.dtype, torch.float32)
                self.assertEqual(got_log_sum.dtype, torch.float32)
                if not cols:
                    self.assertTrue((got_max == float("-inf")).all())
                    self.assertTrue((got_log_sum == 0).all())
                    continue
                self.assertTrue(torch.equal(got_max, logits.float().amax(-1)))
                ref_log_sum = torch.logsumexp(
                    logits.double() - got_max.double()[:, None], dim=-1
                ).float()
                torch.testing.assert_close(
                    ref_log_sum,
                    got_log_sum,
                    rtol=1e-4,
                    atol=1e-4,
                    msg=f"{rows}x{cols} {dtype}",
                )
        # Rows dominated by -inf (masked-vocab shapes) must stay nan-free.
        logits = torch.full((4, 1000), float("-inf"), device="cuda")
        logits[1, 3] = 2.5
        logits[2, :] = torch.randn(1000, device="cuda")
        got_max, got_log_sum = row_logsumexp(logits.bfloat16())
        self.assertEqual(got_max[0].item(), float("-inf"))
        self.assertAlmostEqual((got_max[1] + got_log_sum[1]).item(), 2.5, delta=1e-2)
        self.assertFalse(got_max.isnan().any() or got_log_sum.isnan().any())
        # Non-contiguous input (sliced rows) exercises the stride args.
        base = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
        view = base[::2]
        got_max, got_log_sum = row_logsumexp(view)
        torch.testing.assert_close(
            torch.logsumexp(view.double(), dim=-1).float(),
            got_max + got_log_sum,
            rtol=1e-4,
            atol=1e-4,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "sync detection needs CUDA")
    def test_token_ids_index_does_not_synchronize(self):
        """Indexing by a Python token-id list must not synchronize the CUDA stream."""
        if not is_pin_memory_available("cuda"):
            self.skipTest("without pinned memory the copy stays pageable")
        if (
            _sync_error(lambda: torch.tensor([1], dtype=torch.int64, device="cuda"))
            is None
        ):
            self.skipTest("sync debug mode does not flag a pageable H2D copy here")

        torch.manual_seed(0)
        logits = torch.randn(5, VOCAB, device="cuda")
        truth = torch.log_softmax(logits, dim=-1)
        for label, rows, normalizer in (
            ("fast path", logits, compute_row_log_normalizer(logits)),
            ("log-probabilities", truth, None),
        ):
            with self.subTest(label):
                vals, idxs = [], []

                def read():
                    vals.clear()
                    idxs.clear()
                    get_token_ids_logprobs_chunk(
                        rows,
                        [[0, 3], None, [1]],
                        [2, 1, 2],
                        vals,
                        idxs,
                        log_normalizer=normalizer,
                        copy_to_pinned_cpu=True,
                    )

                # Warm up: the first pinned-pool allocation can synchronize.
                read()
                self.assertIsNone(_sync_error(read))
                (first,), none, (last,) = vals
                torch.testing.assert_close(
                    first, truth[0:2, [0, 3]].cpu(), rtol=1e-5, atol=1e-5
                )
                self.assertEqual(none, [])
                torch.testing.assert_close(
                    last, truth[3:5, [1]].cpu(), rtol=1e-5, atol=1e-5
                )
                self.assertEqual(idxs, [[[0, 3]] * 2, [], [[1]] * 2])

    def test_contiguous_chunk_indices_avoid_copy(self):
        """Contiguous chunk logprob indices must slice chunk_logits as a zero-copy
        view; non-contiguous gaps must fall back to indexed gather with exact values."""
        torch.manual_seed(0)
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        proc.enable_logprobs_chunk = True
        proc.enable_fast_input_logprobs = True

        # (a) Contiguous prompt: every chunk's logprob rows form a contiguous span.
        batch_contig = _build_batch([(6, 0)], torch.float32)
        pruned, sample_idx, lp_idx, t2s, meta = batch_contig
        proc.logprobs_chunk_size = 4
        seen_chunk_ptrs = []
        seen_norm_ptrs = []

        def get_logits_contig(states, lm_head, logits_metadata, **kwargs):
            out = states.clone()
            seen_chunk_ptrs.append(out.untyped_storage().data_ptr())
            return out

        orig_norm = logprob_processor_mod.compute_row_log_normalizer

        def spy_norm(logits):
            seen_norm_ptrs.append(logits.untyped_storage().data_ptr())
            return orig_norm(logits)

        with patch.object(
            logprob_processor_mod, "compute_row_log_normalizer", side_effect=spy_norm
        ):
            res_contig, _ = proc.forward(
                pruned_states=pruned,
                sample_indices=sample_idx,
                input_logprob_indices=lp_idx,
                token_to_seq_idx=t2s,
                lm_head=None,
                get_logits_fn=get_logits_contig,
                logits_metadata=meta,
            )
        self.assertEqual(seen_norm_ptrs, seen_chunk_ptrs)
        ref_contig, _ = _run(proc, batch_contig, False, None)
        torch.testing.assert_close(
            finalized(res_contig).token_logprobs,
            ref_contig.token_logprobs,
            rtol=1e-5,
            atol=1e-5,
        )

        # (b) Mixed batch with an opt-out request between two logprob requests:
        # input_logprob_indices = [0, 1, 2, 4, 5, 6] has a gap at row 3 inside a
        # single chunk, and a 2-row chunk over rows [2..4) has only one side.
        batch_gap = _build_batch([(3, 0), (2, 2), (3, 0)], torch.float32)
        ref_gap, ref_sampled = _run(proc, batch_gap, False, None)
        for chunk_size in (2, 4, 7):
            got_gap, got_sampled = _run(proc, batch_gap, True, chunk_size)
            torch.testing.assert_close(got_sampled, ref_sampled)
            torch.testing.assert_close(
                got_gap.token_logprobs,
                ref_gap.token_logprobs,
                rtol=1e-5,
                atol=1e-5,
            )

    def test_keep_native_dtype_matches_fp32_reference_and_keeps_fp32_sampled_logits(
        self,
    ):
        """Native bf16/fp16 chunk logits on the fast input-logprob path must match
        the fp32 fast path while returning fp32 sampled logits and slicing padded vocab."""
        torch.manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                batch = _build_batch([(4, 0), (2, 2), (5, 1)], dtype)
                pruned, sample_idx, lp_idx, t2s, meta = batch
                proc = InputLogprobProcessor(vocab_size=VOCAB)
                proc.enable_logprobs_chunk = True
                proc.logprobs_chunk_size = 3
                proc.enable_fast_input_logprobs = True

                seen_flags = []

                def get_native_logits(states, lm_head, logits_metadata, **kwargs):
                    seen_flags.append(kwargs.get("keep_native_dtype", False))
                    return states

                res_native, sampled_native = proc.forward(
                    pruned_states=pruned,
                    sample_indices=sample_idx,
                    input_logprob_indices=lp_idx,
                    token_to_seq_idx=t2s,
                    lm_head=None,
                    get_logits_fn=get_native_logits,
                    logits_metadata=meta,
                    keep_native_dtype=True,
                )
                self.assertTrue(seen_flags and all(seen_flags))
                self.assertEqual(sampled_native.dtype, torch.float32)
                torch.testing.assert_close(
                    sampled_native, pruned[sample_idx].float(), rtol=0, atol=0
                )

                # Reference: same native logits upcast to fp32 before scoring.
                def get_fp32_logits(states, lm_head, logits_metadata, **kwargs):
                    return states.float()

                res_fp32, _ = proc.forward(
                    pruned_states=pruned,
                    sample_indices=sample_idx,
                    input_logprob_indices=lp_idx,
                    token_to_seq_idx=t2s,
                    lm_head=None,
                    get_logits_fn=get_fp32_logits,
                    logits_metadata=meta,
                    keep_native_dtype=False,
                )
                got = finalized(res_native)
                ref = finalized(res_fp32)
                torch.testing.assert_close(
                    got.token_logprobs,
                    ref.token_logprobs,
                    rtol=1e-4,
                    atol=1e-4,
                )
                _assert_nested_close(
                    self,
                    ref.top_logprobs_val,
                    got.top_logprobs_val,
                    f"{dtype} topk",
                    rtol=1e-4,
                    atol=1e-4,
                )
                self.assertEqual(ref.top_logprobs_idx, got.top_logprobs_idx)
                _assert_nested_close(
                    self,
                    ref.token_ids_logprobs_val,
                    got.token_ids_logprobs_val,
                    f"{dtype} token_ids",
                    rtol=1e-4,
                    atol=1e-4,
                )

        # LogitsProcessor._get_logits must keep native bf16 and trim padded vocab
        # columns when keep_native_dtype=True, and still upcast to fp32 under
        # softcapping or when keep_native_dtype=False.
        hidden, vocab, padded_vocab = 8, 13, 16
        lm_head = torch.nn.Linear(hidden, padded_vocab, bias=False).to(torch.bfloat16)
        states = torch.randn(4, hidden, dtype=torch.bfloat16)
        meta = LogitsMetadata(forward_mode=ForwardMode.EXTEND)
        with published_topology():
            lp = LogitsProcessor(
                SimpleNamespace(vocab_size=vocab, final_logit_softcapping=None)
            )
            native_out = lp._get_logits(states, lm_head, meta, keep_native_dtype=True)
            fp32_out = lp._get_logits(states, lm_head, meta, keep_native_dtype=False)
            self.assertEqual(native_out.dtype, torch.bfloat16)
            self.assertEqual(native_out.shape, (4, vocab))
            self.assertEqual(fp32_out.dtype, torch.float32)
            torch.testing.assert_close(native_out.float(), fp32_out, rtol=0, atol=0)

            lp_softcap = LogitsProcessor(
                SimpleNamespace(vocab_size=vocab, final_logit_softcapping=30.0)
            )
            with patch.object(
                logits_processor_mod,
                "fused_softcap",
                side_effect=lambda x, cap: x.div_(cap).tanh_().mul_(cap),
            ):
                softcap_out = lp_softcap._get_logits(
                    states, lm_head, meta, keep_native_dtype=True
                )
            self.assertEqual(softcap_out.dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_logits_processor_cuda_fast_input_uses_native_bf16_chunks(self):
        """End-to-end CUDA LogitsProcessor forward on bf16 LM head keeps chunk
        logits in bf16 on the fast input-logprob path while emitting fp32 sampled logits."""
        torch.manual_seed(0)
        hidden, vocab, padded_vocab, rows = 16, 37, 40, 10
        lm_head = (
            torch.nn.Linear(hidden, padded_vocab, bias=False)
            .requires_grad_(False)
            .to(device="cuda", dtype=torch.bfloat16)
        )
        states = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
        input_ids = torch.randint(0, vocab, (rows,), device="cuda")
        meta = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            extend_return_logprob=True,
            extend_return_top_logprob=True,
            extend_seq_lens=torch.tensor([rows], device="cuda"),
            extend_seq_lens_cpu=[rows],
            extend_logprob_start_lens_cpu=[0],
            extend_logprob_pruned_lens_cpu=[rows],
            extend_input_logprob_token_ids_gpu=torch.roll(input_ids, shifts=-1),
            top_logprobs_nums=[3],
            token_ids_logprobs=[None],
        )
        with published_topology():
            lp = LogitsProcessor(
                SimpleNamespace(vocab_size=vocab, final_logit_softcapping=None)
            )
            lp.input_logprob_processor.enable_logprobs_chunk = True
            lp.input_logprob_processor.logprobs_chunk_size = 4

            lp.input_logprob_processor.enable_fast_input_logprobs = False
            ref_out = lp(input_ids, states, lm_head, meta)

            lp.input_logprob_processor.enable_fast_input_logprobs = True
            seen_dtypes = []
            from sglang.srt.layers import logsumexp as logsumexp_mod

            orig_fused = logsumexp_mod.row_logsumexp_topk

            def spy_fused(logits, k):
                seen_dtypes.append(logits.dtype)
                return orig_fused(logits, k)

            with patch.object(
                logsumexp_mod,
                "row_logsumexp_topk",
                side_effect=spy_fused,
            ):
                fast_out = lp(input_ids, states, lm_head, meta)

        self.assertTrue(seen_dtypes and all(d == torch.bfloat16 for d in seen_dtypes))
        self.assertEqual(fast_out.next_token_logits.dtype, torch.float32)
        torch.testing.assert_close(
            fast_out.next_token_logits, ref_out.next_token_logits, rtol=0, atol=0
        )
        torch.testing.assert_close(
            fast_out.input_token_logprobs.float(),
            ref_out.input_token_logprobs.float(),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_configure_logprob_chunk_size_shrinks_under_tight_vram_and_syncs_lora(self):
        """Tight post-capture VRAM must shrink the default input-logprob chunk size
        uniformly across TP ranks and sync LoRA lm_head pass segmentation, while
        generous VRAM, explicit env overrides, draft workers, and DP-attn stay untouched."""

        class _DummyLoRABackend(LoRABackendLmHeadMixing):
            def __init__(self):
                self.init_lm_head_config()

        class _DummyModel(torch.nn.Module):
            def __init__(self, lp):
                super().__init__()
                self.logits_processor = lp

        vocab_size = 248320  # Qwen3.5 vocab from issue #56249

        with published_topology():
            lp = LogitsProcessor(
                SimpleNamespace(vocab_size=vocab_size, final_logit_softcapping=None)
            )
            lp.do_tensor_parallel_all_gather = True
            lp.input_logprob_processor.enable_logprobs_chunk = True
            lp.input_logprob_processor.enable_fast_input_logprobs = True
            lp.input_logprob_processor.logprobs_chunk_size = 2048
            model = _DummyModel(lp)
            lora_backend = _DummyLoRABackend()

            # 1. Generous VRAM (16 GiB): default 2048 stays unchanged, LoRA untouched.
            with (
                patch.object(
                    envs.SGLANG_LOGPROB_CHUNK_SIZE, "is_set", return_value=False
                ),
                patch.object(
                    logits_processor_mod, "get_available_gpu_memory", return_value=16.0
                ),
            ):
                resolved = configure_logprob_chunk_size(
                    model=model,
                    device="cuda",
                    gpu_id=0,
                    model_dtype=torch.bfloat16,
                    lora_backend=lora_backend,
                )
            self.assertEqual(resolved, 2048)
            self.assertEqual(lp.input_logprob_processor.logprobs_chunk_size, 2048)
            self.assertIsNone(lora_backend.lm_head_logprobs_chunk_size)

            # 2. Tight VRAM (1.8 GiB, issue #56249 repro shape): shrinks below 2048,
            # aligns to 64, fits safely inside available VRAM, and syncs LoRA passes.
            with (
                patch.object(
                    envs.SGLANG_LOGPROB_CHUNK_SIZE, "is_set", return_value=False
                ),
                patch.object(
                    logits_processor_mod, "get_available_gpu_memory", return_value=1.8
                ),
            ):
                resolved_tight = configure_logprob_chunk_size(
                    model=model,
                    device="cuda",
                    gpu_id=0,
                    model_dtype=torch.bfloat16,
                    lora_backend=lora_backend,
                )
            self.assertLess(resolved_tight, 2048)
            self.assertEqual(resolved_tight % 64, 0)
            bpr = logprob_chunk_bytes_per_row(
                vocab_size,
                keep_native_dtype=True,
                is_tp_gather=True,
                enable_fast_input_logprobs=True,
                include_logits=True,
            )
            self.assertLessEqual(resolved_tight * bpr, int(1.8 * (1 << 30)))
            self.assertEqual(
                lp.input_logprob_processor.logprobs_chunk_size, resolved_tight
            )
            self.assertEqual(lora_backend.lm_head_logprobs_chunk_size, resolved_tight)
            # LoRA pass segmentation must split on resolved_tight, not stale 2048.
            pruned_len = resolved_tight + 100
            segments = lora_backend._get_lm_head_pass_segments([1], [pruned_len])
            self.assertEqual(segments, [([1], [resolved_tight]), ([1], [100])])

            # 3. TP >= 2 collective agreement: all_reduce(MIN) overrides a higher local cap
            # so every rank uses the exact same chunk size.
            lp.input_logprob_processor.logprobs_chunk_size = 2048
            lp.input_logprob_processor.chunking_group = object()
            lora_backend.lm_head_logprobs_chunk_size = None

            def fake_all_reduce(tensor, op=None, group=None):
                self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                self.assertIs(group, lp.input_logprob_processor.chunking_group)
                tensor.fill_(256)

            with (
                patch.object(
                    envs.SGLANG_LOGPROB_CHUNK_SIZE, "is_set", return_value=False
                ),
                patch.object(
                    logits_processor_mod, "get_available_gpu_memory", return_value=16.0
                ),
                patch.object(
                    torch.distributed, "all_reduce", side_effect=fake_all_reduce
                ) as mock_ar,
            ):
                resolved_tp = configure_logprob_chunk_size(
                    model=model,
                    device="cuda",
                    gpu_id=0,
                    model_dtype=torch.bfloat16,
                    lora_backend=lora_backend,
                )
            mock_ar.assert_called_once()
            self.assertEqual(resolved_tp, 256)
            self.assertEqual(lp.input_logprob_processor.logprobs_chunk_size, 256)
            self.assertEqual(lora_backend.lm_head_logprobs_chunk_size, 256)

            # 4. Explicit SGLANG_LOGPROB_CHUNK_SIZE override, draft workers, and
            # DP-attention must all be left untouched.
            lp.input_logprob_processor.chunking_group = None
            lp.input_logprob_processor.logprobs_chunk_size = 2048
            with (
                patch.object(
                    envs.SGLANG_LOGPROB_CHUNK_SIZE, "is_set", return_value=True
                ),
                patch.object(
                    logits_processor_mod, "get_available_gpu_memory", return_value=0.5
                ),
            ):
                self.assertIsNone(
                    configure_logprob_chunk_size(
                        model=model,
                        device="cuda",
                        gpu_id=0,
                        model_dtype=torch.bfloat16,
                    )
                )
            self.assertEqual(lp.input_logprob_processor.logprobs_chunk_size, 2048)

            with (
                patch.object(
                    envs.SGLANG_LOGPROB_CHUNK_SIZE, "is_set", return_value=False
                ),
                patch.object(
                    logits_processor_mod, "get_available_gpu_memory", return_value=0.5
                ),
            ):
                self.assertIsNone(
                    configure_logprob_chunk_size(
                        model=model,
                        device="cuda",
                        gpu_id=0,
                        model_dtype=torch.bfloat16,
                        is_draft_worker=True,
                    )
                )
                lp.do_tensor_parallel_all_gather_dp_attn = True
                self.assertIsNone(
                    configure_logprob_chunk_size(
                        model=model,
                        device="cuda",
                        gpu_id=0,
                        model_dtype=torch.bfloat16,
                    )
                )
            self.assertEqual(lp.input_logprob_processor.logprobs_chunk_size, 2048)

    def test_borrow_estimate_reflects_native_dtype_budget(self):
        """Graph-pool borrow capacity check must account for 2-byte native logits
        when keep_native_dtype=True so eligible chunks borrow instead of falling back."""
        vocab = 100_000
        chunk_size = 512
        native_bpr = logprob_chunk_bytes_per_row(
            vocab,
            keep_native_dtype=True,
            is_tp_gather=False,
            enable_fast_input_logprobs=True,
            include_logits=True,
        )
        fp32_bpr = logprob_chunk_bytes_per_row(
            vocab,
            keep_native_dtype=False,
            is_tp_gather=False,
            enable_fast_input_logprobs=True,
            include_logits=True,
        )
        self.assertLess(native_bpr, fp32_bpr)
        # Pool size fits native bf16 chunk + slack, but not the fp32 estimate.
        pool_bytes = (
            chunk_size * native_bpr
            + logprob_processor_mod._GRAPH_POOL_BORROW_SLACK_BYTES
            + (1 << 20)
        )
        self.assertLess(
            pool_bytes,
            chunk_size * fp32_bpr
            + logprob_processor_mod._GRAPH_POOL_BORROW_SLACK_BYTES,
        )
        proc = InputLogprobProcessor(vocab_size=vocab)
        proc.enable_fast_input_logprobs = True
        with patch.object(
            logprob_processor_mod,
            "graph_pool_borrow_largest_run",
            return_value=pool_bytes,
        ):
            proc._active_keep_native_dtype = False
            self.assertFalse(
                proc._can_borrow_logprob_memory(
                    chunk_size=chunk_size, borrow_logits=True
                )
            )
            proc._active_keep_native_dtype = True
            self.assertTrue(
                proc._can_borrow_logprob_memory(
                    chunk_size=chunk_size, borrow_logits=True
                )
            )
        # Zero/negative available memory in chunk-size helper returns minimum 1, not default.
        self.assertEqual(
            compute_logprob_chunk_size(
                available_bytes=0, bytes_per_row=native_bpr, default_chunk_size=2048
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
