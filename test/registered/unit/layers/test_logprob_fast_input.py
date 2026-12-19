"""Fast input-logprob path must match the log-softmax reference.

The fast path (SGLANG_ENABLE_FAST_INPUT_LOGPROBS) computes token / top-k /
token-ids logprobs directly from logits with a per-row logsumexp normalizer,
never materializing the full-vocab log-softmax. Same math, so results must
agree with the reference path to floating-point tolerance, with identical
top-k indices, across chunk splits and heterogeneous per-sequence params.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    compute_row_log_normalizer,
    get_token_ids_logprobs_chunk,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.logprob_test_utils import coverage_cases, finalized
from sglang.test.test_utils import CustomTestCase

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


class TestLastCaptureAuxPruneBeforePack(CustomTestCase):
    """LAST capture + input logprobs must prune aux/pre-norm to one row per
    request before packing, and must not copy a fully contiguous pruned cat."""

    H = 4

    def _metadata(self, seq_lens, start_lens):
        return LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            extend_return_logprob=True,
            extend_seq_lens_cpu=list(seq_lens),
            extend_logprob_start_lens_cpu=list(start_lens),
        )

    def _last_idx(self, seq_lens):
        ends, total = [], 0
        for n in seq_lens:
            total += n
            ends.append(total - 1)
        return torch.tensor(ends, dtype=torch.int64)

    def test_contiguous_aux_only_no_cat_and_bit_exact(self):
        seq_lens, start_lens = [5, 4, 3], [0, 0, 0]
        total = sum(seq_lens)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                hidden = torch.randn(total, self.H, dtype=dtype)
                aux = [hidden + 10.0, hidden + 20.0, hidden + 30.0]
                metadata = self._metadata(seq_lens, start_lens)
                pruned, pruned_pre, aux_pruned, sample_indices, _, _ = (
                    LogitsProcessor._get_pruned_states(
                        None, hidden, None, aux, metadata
                    )
                )
                # Full contiguous coverage must alias hidden_states (no [T, H] cat).
                self.assertIs(pruned, hidden)
                self.assertIsNone(pruned_pre)
                expected = [layer[self._last_idx(seq_lens)] for layer in aux]
                for got, ref in zip(aux_pruned, expected):
                    self.assertTrue(torch.equal(got, ref))
                stored = LogitsProcessor._get_hidden_states_to_store(
                    None,
                    hidden,
                    None,
                    aux,
                    pruned,
                    pruned_pre,
                    aux_pruned,
                    sample_indices,
                    metadata,
                )
                self.assertTrue(torch.equal(stored, pack_aux_hidden_states(expected)))

    def test_non_contiguous_packed_aux_and_before_norm_bit_exact(self):
        seq_lens, start_lens = [6, 5, 4], [2, 0, 1]
        total = sum(seq_lens)
        last_idx = self._last_idx(seq_lens)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(2)
                hidden = torch.randn(total, self.H, dtype=dtype)
                before_norm = hidden + 100.0
                layers = [hidden + 10.0, hidden + 20.0]
                packed_aux = torch.cat(layers, dim=-1)
                metadata = self._metadata(seq_lens, start_lens)
                pruned, pruned_pre, aux_pruned, sample_indices, _, _ = (
                    LogitsProcessor._get_pruned_states(
                        None, hidden, before_norm, packed_aux, metadata
                    )
                )
                self.assertEqual(pruned.shape[0], sum(seq_lens) - sum(start_lens))
                self.assertTrue(torch.equal(pruned_pre, before_norm[last_idx]))
                self.assertTrue(torch.equal(aux_pruned, packed_aux[last_idx]))
                stored_aux = LogitsProcessor._get_hidden_states_to_store(
                    None,
                    hidden,
                    before_norm,
                    packed_aux,
                    pruned,
                    pruned_pre,
                    aux_pruned,
                    sample_indices,
                    metadata,
                )
                self.assertTrue(torch.equal(stored_aux, packed_aux[last_idx]))
                stored_pre = LogitsProcessor._get_hidden_states_to_store(
                    None,
                    hidden,
                    before_norm,
                    None,
                    pruned,
                    pruned_pre,
                    None,
                    sample_indices,
                    metadata,
                )
                self.assertTrue(torch.equal(stored_pre, before_norm[last_idx]))

    def test_non_contiguous_view_materializes_pruned_states(self):
        seq_lens, start_lens = [4, 3], [0, 0]
        base = torch.randn(sum(seq_lens) * 2, self.H)
        hidden = base[::2]
        self.assertFalse(hidden.is_contiguous())
        pruned, _, _, _, _, _ = LogitsProcessor._get_pruned_states(
            None, hidden, None, None, self._metadata(seq_lens, start_lens)
        )
        self.assertTrue(pruned.is_contiguous())
        self.assertTrue(torch.equal(pruned, hidden))

    def test_direct_unpruned_call_still_slices(self):
        # Backward compat: callers may hand _get_hidden_states_to_store
        # unpruned tensors; the shape guard must keep the old slicing.
        total, bs = 7, 3
        torch.manual_seed(3)
        hidden = torch.randn(total, self.H)
        aux = [hidden + 10.0, hidden + 20.0]
        metadata = self._metadata([7], [0])
        sample_indices = torch.tensor([0, 2, 6], dtype=torch.int64)
        stored = LogitsProcessor._get_hidden_states_to_store(
            None, hidden, None, aux, hidden, None, aux, sample_indices, metadata
        )
        expected = pack_aux_hidden_states([layer[sample_indices] for layer in aux])
        self.assertEqual(stored.shape[0], bs)
        self.assertTrue(torch.equal(stored, expected))


if __name__ == "__main__":
    unittest.main()
