"""Unit tests for sampled EAGLE draft trees (topk > 1) with rejection sampling.

Covers:
1. Startup validation and auto-resolution of unbiased ``speculative_num_draft_tokens``
   bounds ``[N_min, N_full]`` in ``speculative_hook``.
2. Without-replacement multi-sample draft proposal sampling (``sample_draft_proposal``
   with ``num_samples > 1``), positive-support alignment, mixed greedy/sampled
   batches, temperature-0 safety, and branch-salted deterministic seeds.
3. Compact zero-scatter ``draft_probs`` assembly, ``target_to_draft_id`` lookup,
   async-assert coverage (including peaked rows with ``nnz < topk`` and zeroed
   CUDA-graph filler rows), and ``draft_probs_row`` mapping for ``S = 1`` and ``S >= 2``.
4. Exact finite-state enumeration verifying lossless target distribution fidelity
   of the in-register RRSw residual recurrence with ``t2d`` reduced draft vocabs
   and deterministic last-level leaf truncation.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_utils import (
    expand_draft_branch_seeds,
    sample_draft_proposal,
    sampled_tree_draft_token_bounds,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _reference_rrsw_step(p: torch.Tensor, q: torch.Tensor, kids_toks: list[int]):
    """Exact discrete distribution emitted at one node under RRSw without replacement.

    Returns ``(accept_probs_by_child, bonus_dist)`` where ``accept_probs_by_child[i]``
    is the probability of accepting ``kids_toks[i]`` and ``bonus_dist`` is the
    unnormalized residual distribution emitted if all ``kids_toks`` are rejected.
    """
    r = p.double().clone()
    z_q = 1.0
    survive = 1.0
    accept_probs = []
    used = set()
    for tok in kids_toks:
        if tok in used or z_q <= 0.0:
            accept_probs.append(0.0)
            break
        q_raw = float(q[tok])
        if q_raw <= 0.0:
            accept_probs.append(0.0)
            break
        q_i = q.double().clone()
        for prev in used:
            q_i[prev] = 0.0
        q_i = q_i / z_q
        alpha = min(1.0, float(r[tok]) / float(q_i[tok]))
        accept_probs.append(survive * alpha)
        survive *= 1.0 - alpha
        used.add(tok)
        z_q -= q_raw
        diff = torch.clamp(r - q_i, min=0.0)
        s = float(diff.sum())
        if s > 0.0:
            r = diff / s
        else:
            break
    return accept_probs, survive * r


@patch("sglang.srt.arg_groups.speculative_hook.current_platform", CudaSRTPlatform())
class TestSampledTreeBoundsAndHook(CustomTestCase):
    def _args(self, **overrides):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            page_size=1,
            speculative_algorithm="EAGLE3",
            speculative_eagle_topk=4,
            speculative_num_steps=5,
            speculative_num_draft_tokens=60,
            speculative_use_rejection_sampling=True,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_bounds_formula(self):
        self.assertEqual(sampled_tree_draft_token_bounds(3, 1), (4, 4))
        self.assertEqual(sampled_tree_draft_token_bounds(1, 4), (2, 5))
        self.assertEqual(sampled_tree_draft_token_bounds(2, 2), (4, 7))
        self.assertEqual(sampled_tree_draft_token_bounds(5, 2), (16, 19))
        self.assertEqual(sampled_tree_draft_token_bounds(5, 4), (54, 69))
        self.assertEqual(sampled_tree_draft_token_bounds(6, 4), (70, 85))

    def test_valid_sampled_tree_configs_pass(self):
        for algo in ("EAGLE", "EAGLE3", "NEXTN"):
            for steps, topk, nd in (
                (1, 4, 5),
                (1, 4, 3),
                (5, 2, 19),
                (5, 4, 60),
                (5, 4, 69),
            ):
                with self.subTest(algo=algo, steps=steps, topk=topk, nd=nd):
                    args = self._args(
                        speculative_algorithm=algo,
                        speculative_num_steps=steps,
                        speculative_eagle_topk=topk,
                        speculative_num_draft_tokens=nd,
                    )
                    handle_speculative_decoding(args)
                    self.assertTrue(
                        resolution_result(args, "speculative_use_rejection_sampling")
                    )
                    self.assertEqual(
                        resolution_result(args, "speculative_num_draft_tokens"), nd
                    )

    def test_omitted_num_draft_tokens_defaults_to_full_tree(self):
        args = self._args(
            speculative_num_steps=5,
            speculative_eagle_topk=2,
            speculative_num_draft_tokens=None,
        )
        handle_speculative_decoding(args)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 19)

    def test_auto_choose_params_picks_valid_tree_for_llama_rs(self):
        args = self._args(
            speculative_num_steps=None,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
        handle_speculative_decoding(args)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 5)
        self.assertEqual(resolution_result(args, "speculative_eagle_topk"), 4)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 60)

    def test_invalid_configs_rejected(self):
        cases = [
            # Below N_min (biased interior pruning)
            (
                {"speculative_num_draft_tokens": 8},
                "require speculative_num_draft_tokens",
            ),
            (
                {"speculative_num_draft_tokens": 53},
                "require speculative_num_draft_tokens",
            ),
            # Above N_full
            (
                {"speculative_num_draft_tokens": 70},
                "require speculative_num_draft_tokens",
            ),
            # Block verification still gated to topk=1 in PR 1
            (
                {"speculative_use_block_verification": True},
                "requires --speculative-eagle-topk=1",
            ),
            # Unsupported platforms / topologies
            ({"device": "cpu"}, "requires CUDA or ROCm"),
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"disaggregation_mode": "decode"}, "PD-disaggregation decode"),
            # Multi-layer EAGLE remains topk=1
            ({"enable_multi_layer_eagle": True}, "multi-layer EAGLE"),
        ]
        for overrides, msg in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, msg):
                    handle_speculative_decoding(self._args(**overrides))


class TestSampleDraftProposalMultiSample(CustomTestCase):
    def test_without_replacement_law_and_support_alignment(self):
        torch.manual_seed(0)
        logits = torch.tensor([[1.2, 0.4, -0.3, -1.1, 0.8, -0.7]])
        n = 120_000
        batch_logits = logits.expand(n, -1).contiguous()
        temps = torch.ones((n, 1))
        probs, topk_p, topk_idx = sample_draft_proposal(
            batch_logits, temps, num_samples=3
        )
        # Distinct without-replacement draws in every row.
        self.assertEqual(topk_idx.shape, (n, 3))
        self.assertTrue((topk_idx[:, 0] != topk_idx[:, 1]).all())
        self.assertTrue((topk_idx[:, 0] != topk_idx[:, 2]).all())
        self.assertTrue((topk_idx[:, 1] != topk_idx[:, 2]).all())
        torch.testing.assert_close(topk_p, probs.gather(1, topk_idx))

        # Verify ordered (X_1, X_2) joint distribution matches exact WOR law.
        p0 = torch.softmax(logits[0].double(), dim=-1)
        counts = torch.zeros((6, 6), dtype=torch.float64)
        flat = topk_idx[:, 0] * 6 + topk_idx[:, 1]
        counts.view(-1).index_add_(0, flat, torch.ones(n, dtype=torch.float64))
        emp = counts / n
        expected = torch.zeros((6, 6), dtype=torch.float64)
        for i in range(6):
            for j in range(6):
                if i != j:
                    expected[i, j] = p0[i] * p0[j] / (1.0 - p0[i])
        se = (expected * (1.0 - expected) / n).sqrt().max()
        self.assertLess(float((emp - expected).abs().max()), 4.5 * float(se))

    def test_zero_prob_underflow_never_beats_positive_support(self):
        # Token 0 has prob ~1, token 1 has tiny positive prob ~exp(-40), tokens 2..5
        # underflow to exact 0.0 in fp32 softmax. Sampling must place tokens 0 and 1
        # ahead of all zero-prob tokens.
        torch.manual_seed(1)
        logits = torch.tensor([[0.0, -40.0, -200.0, -200.0, -200.0, -200.0]]).repeat(
            64, 1
        )
        probs, topk_p, topk_idx = sample_draft_proposal(
            logits, torch.ones((64, 1)), num_samples=3
        )
        self.assertTrue((probs[:, :2] > 0).all())
        self.assertTrue((probs[:, 2:] == 0).all())
        # First two slots must always be {0, 1} (positive support), never underflowed tokens.
        first_two = topk_idx[:, :2].sort(dim=-1).values
        self.assertTrue((first_two[:, 0] == 0).all())
        self.assertTrue((first_two[:, 1] == 1).all())

    def test_mixed_greedy_and_sampled_batch(self):
        # SamplingParams rewrites greedy temperature=0 to temperature=1.0, top_k=1.
        torch.manual_seed(2)
        logits = torch.tensor(
            [
                [0.1, 3.0, 2.0, 1.0, -1.0],
                [0.1, 0.2, 0.3, 0.4, 0.5],
                [-2.0, 0.5, 4.0, 2.5, 1.5],
            ]
        )
        temps = torch.ones((3, 1))
        top_ks = torch.tensor([1, TOP_K_ALL, 1], dtype=torch.int32)
        probs, topk_p, topk_idx = sample_draft_proposal(
            logits, temps, top_ks, num_samples=3
        )
        self.assertFalse(torch.isnan(probs).any())
        self.assertEqual(topk_idx[0].tolist(), [1, 2, 3])
        self.assertEqual(topk_idx[2].tolist(), [2, 3, 4])
        torch.testing.assert_close(topk_p, probs.gather(1, topk_idx))

    def test_multinomial_fallback_mixed_greedy(self):
        torch.manual_seed(3)
        logits = torch.tensor([[0.0, 5.0, 3.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
        top_ks = torch.tensor([1, TOP_K_ALL], dtype=torch.int32)
        with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False):
            probs, topk_p, topk_idx = sample_draft_proposal(
                logits, torch.ones((2, 1)), top_ks, num_samples=2
            )
        self.assertEqual(topk_idx[0].tolist(), [1, 2])
        self.assertNotEqual(topk_idx[1, 0].item(), topk_idx[1, 1].item())
        torch.testing.assert_close(topk_p, probs.gather(1, topk_idx))

    def test_expand_draft_branch_seeds(self):
        seeds = torch.tensor([101, 202], dtype=torch.int64)
        self.assertTrue(torch.equal(expand_draft_branch_seeds(seeds, 1), seeds))
        expanded = expand_draft_branch_seeds(seeds, 4)
        self.assertEqual(expanded.shape, (8,))
        # Branch 0 matches the original request seed; all 4 branches per req are distinct.
        self.assertEqual(expanded[0].item(), 101)
        self.assertEqual(expanded[4].item(), 202)
        self.assertEqual(len(set(expanded[:4].tolist())), 4)
        self.assertEqual(len(set(expanded[4:].tolist())), 4)


class TestDraftForwardAndVerifyInputSampledTree(CustomTestCase):
    def _make_worker(
        self, steps: int, topk: int, nd: int, hot_token_id=None, target_vocab=16
    ):
        worker = object.__new__(EAGLEWorkerV2)
        worker.topk = topk
        worker.speculative_num_steps = steps
        worker.speculative_num_draft_tokens = nd
        worker.device = torch.device("cpu")
        worker.hot_token_id = hot_token_id
        worker._target_worker = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=target_vocab)
        )
        worker._init_draft_probs_vocab_scatter()
        worker.use_fused_draft_sample = False
        worker.index_share_for_mtp_iteration = False
        worker.seed_dsa_topk_from_draft_extend = False
        worker._sampled_tree_indices_prealloc = torch.arange(
            nd - 1, dtype=torch.long
        ).repeat(8, 1)
        draft_vocab = hot_token_id.numel() if hot_token_id is not None else target_vocab

        def fake_forward(fb):
            n_rows = fb.input_ids.shape[0]
            logits = (
                torch.linspace(-1.0, 1.0, draft_vocab).unsqueeze(0).repeat(n_rows, 1)
            )
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=logits,
                    next_token_logits_layout=None,
                    hidden_states=torch.zeros((n_rows, 4)),
                )
            )

        worker.draft_runner = SimpleNamespace(
            canary_manager=None,
            model_config=SimpleNamespace(model_is_mrope=False),
            forward=fake_forward,
        )
        worker.draft_attn_backend = SimpleNamespace(
            attn_backends=[object() for _ in range(steps)]
        )
        return worker

    def test_draft_forward_compact_t2d_and_draft_probs_row(self):
        torch.manual_seed(0)
        hot = torch.tensor([1, 3, 5, 8, 11, 14], dtype=torch.int64)
        for steps, topk, nd in ((1, 3, 4), (1, 3, 3), (2, 2, 7), (3, 2, 9)):
            with self.subTest(steps=steps, topk=topk, nd=nd):
                bs = 2
                worker = self._make_worker(
                    steps, topk, nd, hot_token_id=hot, target_vocab=16
                )
                init_logits = torch.randn(bs, hot.numel())
                init_probs, init_p, init_idx = sample_draft_proposal(
                    init_logits, torch.ones((bs, 1)), num_samples=topk
                )
                spec_info = SimpleNamespace(
                    topk_p=init_p,
                    topk_index=init_idx,
                    hidden_states=torch.zeros((bs, 4)),
                    draft_probs=init_probs,
                )
                sampling_info = SimpleNamespace(
                    temperatures=torch.ones((bs, 1)),
                    top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32),
                    sampling_seeds=None,
                )
                fb = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=bs,
                    out_cache_loc=torch.zeros(bs * topk * steps, dtype=torch.int64),
                    positions=torch.full((bs * topk,), 5, dtype=torch.int64),
                    spec_info=spec_info,
                    sampling_info=sampling_info,
                    draft_step_fold=None,
                    mm_input_embeds=None,
                    return_logprob=False,
                )
                resolved = SimpleNamespace(speculative_use_rejection_sampling=True)
                with (
                    patch(
                        "sglang.srt.speculative.eagle_worker_v2.get_spec",
                        return_value=resolved,
                    ),
                    patch(
                        "sglang.srt.speculative.eagle_worker_v2.forward_context",
                        side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
                    ),
                    envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True),
                ):
                    parent_list, top_scores_index, draft_tokens, draft_probs = (
                        worker.draft_forward(fb, greedy=False)
                    )

                expected_r = 1 + (steps - 1) * topk
                self.assertEqual(draft_probs.shape, (bs, expected_r, hot.numel()))
                self.assertEqual(draft_tokens.shape, (bs, nd - 1))
                self.assertEqual(top_scores_index.tolist(), [list(range(nd - 1))] * bs)
                self.assertEqual(
                    parent_list.shape, (bs, 0 if steps == 1 else expected_r)
                )

                # Build EagleVerifyInput and verify draft_probs_row mapping.
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    seq_lens=torch.full((bs,), 5, dtype=torch.int64),
                    seq_lens_sum=10,
                )
                draft_input = SimpleNamespace(
                    bonus_tokens=torch.zeros((bs,), dtype=torch.int32)
                )
                target_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        attn_backend=SimpleNamespace(verify_mask=None)
                    )
                )
                dummy_tree = (
                    torch.ones((1,), dtype=torch.bool),
                    torch.zeros((bs * nd,), dtype=torch.int64),
                    torch.arange(bs * nd, dtype=torch.int64).view(bs, nd),
                    torch.full((bs, nd), -1, dtype=torch.int64),
                    torch.full((bs, nd), -1, dtype=torch.int64),
                    torch.zeros((bs * nd,), dtype=torch.int64),
                )
                with patch(
                    "sglang.srt.speculative.eagle_worker_common.build_tree_kernel_efficient",
                    return_value=dummy_tree,
                ):
                    vi = build_eagle_verify_input(
                        batch,
                        draft_input,
                        parent_list,
                        top_scores_index,
                        draft_tokens,
                        draft_probs,
                        target_worker=target_worker,
                        topk=topk,
                        num_steps=steps,
                        num_draft_tokens=nd,
                        tree_mask_mode=None,
                        device="cpu",
                        target_to_draft_id=worker.target_to_draft_id,
                    )
                self.assertIs(vi.target_to_draft_id, worker.target_to_draft_id)
                self.assertEqual(vi.draft_probs_row.shape, (bs, nd))
                self.assertTrue((vi.draft_probs_row[:, 0] == 0).all())
                if steps == 1:
                    self.assertTrue((vi.draft_probs_row[:, 1:] == -1).all())
                else:
                    for b in range(bs):
                        for r in range(expected_r):
                            u = int(parent_list[b, r].item()) + 1
                            self.assertEqual(int(vi.draft_probs_row[b, u].item()), r)

    def test_async_assert_handles_peaked_and_filler_and_catches_cold(self):
        hot = torch.tensor([1, 3, 5, 8], dtype=torch.int64)
        worker = self._make_worker(1, 3, 4, hot_token_id=hot, target_vocab=16)
        # Row 0: peaked (only 1 nonzero prob -> slots 1,2 have q==0 legitimately).
        # Row 1: zeroed CUDA-graph filler row.
        row_probs = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]])
        draft_tokens = torch.tensor([[1, 3, 5], [1, 3, 5]], dtype=torch.int64)
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            out = worker._build_verify_draft_probs([row_probs], draft_tokens)
        self.assertEqual(out.shape, (2, 1, 4))

        # Cold token (2 not in hot) on a non-filler row must raise.
        bad_tokens = torch.tensor([[2, 3, 5], [1, 3, 5]], dtype=torch.int64)
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            with self.assertRaises(RuntimeError):
                worker._build_verify_draft_probs([row_probs], bad_tokens)


class TestTreeRRSwExactnessReference(CustomTestCase):
    def test_exact_enumeration_lossless_with_reduced_vocab_and_truncation(self):
        """Exact enumeration over all ordered without-replacement draws verifies TV == 0.

        Tests both full k=3 draws and deterministic truncation to m=2 children,
        with reduced draft vocab support (hot subset of V=6) and mixed greedy target.
        """
        torch.manual_seed(7)
        V = 6
        p = torch.tensor([0.30, 0.25, 0.15, 0.12, 0.10, 0.08], dtype=torch.float64)
        # Reduced hot vocab: tokens {0, 1, 2, 3} only (tokens 4, 5 have q == 0).
        q = torch.tensor([0.45, 0.30, 0.15, 0.10, 0.0, 0.0], dtype=torch.float64)
        hot = [0, 1, 2, 3]

        for m in (2, 3):  # m=2 tests deterministic truncation of a k=3 draw
            emitted = torch.zeros(V, dtype=torch.float64)

            # Enumerate all ordered m-tuples without replacement from hot.
            def recurse(prefix, prob_prefix):
                if len(prefix) == m:
                    acc_probs, bonus = _reference_rrsw_step(p, q, prefix)
                    for tok, ap in zip(prefix, acc_probs):
                        emitted[tok] += prob_prefix * ap
                    emitted[:] += prob_prefix * bonus
                    return
                rem = 1.0 - sum(float(q[t]) for t in prefix)
                for t in hot:
                    if t not in prefix:
                        recurse(prefix + [t], prob_prefix * float(q[t]) / rem)

            recurse([], 1.0)
            tv = 0.5 * float((emitted - p).abs().sum())
            self.assertLess(tv, 1e-12, msg=f"m={m} non-zero TV={tv}")

        # Greedy one-hot target (token 5, outside hot vocab, and token 2, inside hot vocab).
        for target_tok in (2, 5):
            p_greedy = torch.zeros(V, dtype=torch.float64)
            p_greedy[target_tok] = 1.0
            acc_probs, bonus = _reference_rrsw_step(p_greedy, q, [0, 1, 2])
            out = bonus.clone()
            for tok, ap in zip([0, 1, 2], acc_probs):
                out[tok] += ap
            self.assertLess(float((out - p_greedy).abs().max()), 1e-12)


class TestEagleSampleTreeRSDispatch(CustomTestCase):
    """Verify eagle_sample routes topk > 1 RS to tree_speculative_sampling_triton."""

    def _run_dispatch(
        self,
        *,
        spec_steps=2,
        draft_token_num=7,
        draft_probs=None,
        draft_probs_row=None,
        t2d=None,
    ):
        bs, vocab = 2, 16
        info = SimpleNamespace(
            facts=SamplingFacts(),
            temperatures=torch.ones((bs, 1)),
            sampling_seeds=None,
            penalties=None,
            logit_bias=None,
        )
        vi = SimpleNamespace(
            spec_steps=spec_steps,
            draft_token_num=draft_token_num,
            max_tree_depth=spec_steps + 1,
            tree_topk=2,
            draft_token=torch.zeros(bs * draft_token_num, dtype=torch.int64),
            retrieve_index=torch.arange(bs * draft_token_num).view(bs, draft_token_num),
            retrieve_next_token=torch.full(
                (bs, draft_token_num), -1, dtype=torch.int64
            ),
            retrieve_next_sibling=torch.full(
                (bs, draft_token_num), -1, dtype=torch.int64
            ),
            draft_probs=draft_probs,
            draft_probs_row=draft_probs_row,
            target_to_draft_id=t2d,
        )
        batch = SimpleNamespace(
            device="cpu",
            seq_lens=torch.tensor([4, 4]),
            sampling_info=info,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits = torch.zeros((bs * draft_token_num, vocab))
        logits_output = SimpleNamespace(
            next_token_logits=logits, next_token_logits_layout=None
        )
        captured = {}

        class _Stop(Exception):
            pass

        def fake_tree_rs(**kwargs):
            captured.update(kwargs)
            raise _Stop

        spec_cfg = SimpleNamespace(
            speculative_use_rejection_sampling=True,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        with (
            patch.object(eagle_utils, "_is_cpu", False),
            patch.object(eagle_utils, "get_spec", return_value=spec_cfg),
            patch.object(eagle_utils, "tree_speculative_sampling_triton", fake_tree_rs),
        ):
            try:
                eagle_utils.eagle_sample(
                    vi, batch, logits_output, logits, info, watermark=False
                )
            except _Stop:
                pass
        return captured

    def test_dispatches_compact_t2d_inputs(self):
        dp = torch.full((2, 3, 5), 0.2)
        dp_row = torch.full((2, 7), -1, dtype=torch.int32)
        dp_row[:, 0] = 0
        t2d = torch.full((16,), -1, dtype=torch.int32)
        t2d[[1, 3, 5, 7, 9]] = torch.arange(5, dtype=torch.int32)
        seen = self._run_dispatch(draft_probs=dp, draft_probs_row=dp_row, t2d=t2d)
        self.assertIs(seen["draft_probs"], dp)
        self.assertIs(seen["draft_probs_row"], dp_row)
        self.assertIs(seen["target_to_draft_id"], t2d)
        self.assertEqual(seen["max_topk"], 2)

    def test_zero_step_trivial_tree_dispatches_without_draft_probs(self):
        seen = self._run_dispatch(spec_steps=0, draft_token_num=1, draft_probs=None)
        self.assertEqual(seen["draft_probs_row"].shape, (2, 1))
        self.assertTrue((seen["draft_probs_row"] == -1).all())
        self.assertIsNone(seen["target_to_draft_id"])

    def test_missing_row_map_or_bad_t2d_raises(self):
        dp = torch.full((2, 3, 5), 0.2)
        with self.assertRaises(ValueError):
            self._run_dispatch(draft_probs=dp, draft_probs_row=None, t2d=None)
        dp_row = torch.full((2, 7), -1, dtype=torch.int32)
        bad_t2d = torch.full((8,), -1, dtype=torch.int32)
        with self.assertRaises(ValueError):
            self._run_dispatch(draft_probs=dp, draft_probs_row=dp_row, t2d=bad_t2d)


if __name__ == "__main__":
    unittest.main()
