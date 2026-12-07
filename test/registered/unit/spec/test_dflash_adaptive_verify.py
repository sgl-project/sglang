"""Unit and integration tests for DFLASH training-free uniform adaptive verify widths."""

from __future__ import annotations

import contextlib
import gc
import random
import threading
import types
import unittest
import weakref
from typing import Sequence, Tuple
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dflash_adaptive_verify import (
    AdaptiveVerifyConfig,
    AdaptiveVerifyCostModel,
    DFlashAdaptiveVerifyController,
    compute_prefix_survival,
    parse_adaptive_verify_widths,
    select_uniform_verify_width,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _exact_spec_step_distribution(
    target_probs_seq: Sequence[Sequence[float]],
    draft_probs_seq: Sequence[Sequence[float]],
    verify_len: int,
) -> dict[Tuple[int, ...], float]:
    """Exact token-sequence distribution for one speculative verify step of width k."""
    assert verify_len >= 1
    vocab = len(target_probs_seq[0])
    out: dict[Tuple[int, ...], float] = {}

    def _recurse(pos: int, prefix: Tuple[int, ...], prob: float) -> None:
        if prob <= 0.0:
            return
        p = target_probs_seq[pos]
        if pos == verify_len - 1:
            for tok in range(vocab):
                seq = prefix + (tok,)
                out[seq] = out.get(seq, 0.0) + prob * p[tok]
            return
        q = draft_probs_seq[pos]
        residual = [max(0.0, p[v] - q[v]) for v in range(vocab)]
        z = sum(residual)
        for x in range(vocab):
            qx = q[x]
            if qx <= 0.0:
                continue
            alpha = min(1.0, p[x] / qx)
            _recurse(pos + 1, prefix + (x,), prob * qx * alpha)
            rej_prob = prob * qx * (1.0 - alpha)
            if rej_prob > 0.0 and z > 0.0:
                for tok in range(vocab):
                    if residual[tok] > 0.0:
                        seq = prefix + (tok,)
                        out[seq] = out.get(seq, 0.0) + rej_prob * (residual[tok] / z)

    _recurse(0, (), 1.0)
    return out


def _autoregressive_stream_distribution(
    target_probs_by_pos: Sequence[Sequence[float]],
    draft_probs_by_pos: Sequence[Sequence[float]],
    verify_len_fn,
    total_tokens: int,
) -> dict[Tuple[int, ...], float]:
    """Exact distribution over fixed-length streams under a verify-width schedule."""
    dist: dict[Tuple[int, ...], float] = {(): 1.0}
    while any(len(seq) < total_tokens for seq in dist):
        next_dist: dict[Tuple[int, ...], float] = {}
        for seq, prob in dist.items():
            pos = len(seq)
            if pos >= total_tokens:
                next_dist[seq] = next_dist.get(seq, 0.0) + prob
                continue
            rem = total_tokens - pos
            vlen = min(rem, int(verify_len_fn(pos)))
            step_dist = _exact_spec_step_distribution(
                target_probs_by_pos[pos : pos + vlen],
                draft_probs_by_pos[pos : pos + vlen],
                verify_len=vlen,
            )
            for emit, p_emit in step_dist.items():
                comb = (seq + emit)[:total_tokens]
                next_dist[comb] = next_dist.get(comb, 0.0) + prob * p_emit
        dist = next_dist
    return dist


class TestAdaptiveVerifyEnvParsing(unittest.TestCase):
    def test_empty_or_whitespace_is_disabled(self):
        self.assertEqual(parse_adaptive_verify_widths("", max_width=8), ())
        self.assertEqual(parse_adaptive_verify_widths("   ", max_width=8), ())
        self.assertEqual(parse_adaptive_verify_widths(" , , ", max_width=8), ())

    def test_unsorted_duplicates_and_auto_include_max_width(self):
        self.assertEqual(
            parse_adaptive_verify_widths("6, 4, 6, 8, 2", max_width=8),
            (2, 4, 6, 8),
        )
        # Missing block_size=8 is automatically included so low-C can use full block.
        self.assertEqual(
            parse_adaptive_verify_widths("6,4", max_width=8),
            (4, 6, 8),
        )
        # Only full width listed -> single-element tuple (adaptive pruning inactive).
        widths = parse_adaptive_verify_widths("8", max_width=8)
        self.assertEqual(widths, (8,))
        self.assertFalse(AdaptiveVerifyConfig(candidate_widths=widths).enabled)

    def test_rejects_invalid_widths(self):
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("1,4,8", max_width=8)
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("0,4,8", max_width=8)
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("-2,4,8", max_width=8)
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("4,10", max_width=8)
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("4,abc,8", max_width=8)
        with self.assertRaises(ValueError):
            parse_adaptive_verify_widths("2", max_width=1)

    def test_config_from_env_defaults_and_overrides(self):
        with envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override(""):
            cfg = AdaptiveVerifyConfig.from_env(block_size=8)
            self.assertFalse(cfg.enabled)
            self.assertEqual(cfg.candidate_widths, ())

        with (
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override("6,4,8"),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MAX_TOKENS.override(128),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS.override(4),
        ):
            cfg = AdaptiveVerifyConfig.from_env(block_size=8)
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.candidate_widths, (4, 6, 8))
            self.assertEqual(cfg.max_verify_tokens, 128)
            self.assertEqual(cfg.min_batch_size, 4)

        with envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MAX_TOKENS.override(-1):
            with self.assertRaises(ValueError):
                AdaptiveVerifyConfig.from_env(block_size=8)

        with envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS.override(0):
            with self.assertRaises(ValueError):
                AdaptiveVerifyConfig.from_env(block_size=8)


class TestAdaptiveVerifyPolicy(unittest.TestCase):
    def test_prefix_survival_monotonicity_and_sanitization(self):
        conf = [
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
            [1.5, -0.2, float("nan"), 0.5, 1.0, 0.9, float("inf")],
        ]
        surv = compute_prefix_survival(conf)
        self.assertEqual(len(surv), 2)
        for row in surv:
            self.assertEqual(len(row), 7)
            for idx, val in enumerate(row):
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)
                if idx > 0:
                    self.assertLessEqual(val, row[idx - 1] + 1e-12)
        self.assertAlmostEqual(surv[0][0], 0.9, places=9)
        self.assertAlmostEqual(surv[0][1], 0.72, places=9)
        self.assertAlmostEqual(surv[1][0], 1.0, places=9)
        self.assertAlmostEqual(surv[1][1], 0.0, places=9)

        # Tensor parity
        tensor_conf = torch.tensor([[0.9, 0.8, 0.7]], dtype=torch.float32)
        tensor_surv = compute_prefix_survival(tensor_conf)
        self.assertAlmostEqual(tensor_surv[0][2], 0.9 * 0.8 * 0.7, places=6)

    def test_high_acceptance_keeps_k_max_low_acceptance_shrinks(self):
        model = AdaptiveVerifyCostModel()
        widths = (2, 4, 6, 8)

        # High acceptance at bs=16 keeps full width K=8.
        high_conf = [[0.95] * 7] * 16
        plan_hi = select_uniform_verify_width(
            high_conf, widths, model, block_size=8, min_batch_size=2
        )
        self.assertEqual(plan_hi.width, 8)

        # Low acceptance at bs=16 shrinks aggressively.
        low_conf = [[0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]] * 16
        plan_lo = select_uniform_verify_width(
            low_conf, widths, model, block_size=8, min_batch_size=2
        )
        self.assertLessEqual(plan_lo.width, 4)
        self.assertGreater(plan_lo.predicted_tps, plan_lo.full_width_tps)

        # Moderate acceptance across concurrency sweep: low-C keeps 8, C=32 shrinks to 4.
        med_p = [0.62, 0.677, 0.619, 0.577, 0.60, 0.667, 0.833]
        for bs in (1, 4):
            plan = select_uniform_verify_width(
                [med_p] * bs, widths, model, block_size=8, min_batch_size=2
            )
            self.assertEqual(plan.width, 8)
        plan_32 = select_uniform_verify_width(
            [med_p] * 32, widths, model, block_size=8, min_batch_size=2
        )
        self.assertEqual(plan_32.width, 4)
        self.assertEqual(plan_32.total_verify_tokens, 128)
        self.assertGreater(plan_32.predicted_tps, plan_32.full_width_tps * 1.15)

    def test_batch_size_gating_and_hard_token_cap(self):
        model = AdaptiveVerifyCostModel()
        zero_conf = [[0.0] * 7]

        # min_batch_size=2 guarantees bs=1 always keeps full block_size=8.
        plan_gated = select_uniform_verify_width(
            zero_conf, (2, 4, 6, 8), model, block_size=8, min_batch_size=2
        )
        self.assertEqual(plan_gated.width, 8)

        # Lowering min_batch_size=1 allows pruning at bs=1 when acceptance is 0.
        plan_ungated = select_uniform_verify_width(
            zero_conf, (2, 4, 6, 8), model, block_size=8, min_batch_size=1
        )
        self.assertEqual(plan_ungated.width, 2)

        # Hard token budget cap overrides high confidence.
        high_conf = [[0.99] * 7] * 32
        plan_capped = select_uniform_verify_width(
            high_conf,
            (2, 4, 6, 8),
            model,
            block_size=8,
            max_verify_tokens=128,
            min_batch_size=2,
        )
        self.assertEqual(plan_capped.width, 4)
        self.assertLessEqual(plan_capped.total_verify_tokens, 128)

        # Impossible cap falls back to smallest candidate width.
        plan_floor = select_uniform_verify_width(
            high_conf,
            (4, 6, 8),
            model,
            block_size=8,
            max_verify_tokens=32,
            min_batch_size=2,
        )
        self.assertEqual(plan_floor.width, 4)

    def test_hysteresis_prevents_small_margin_oscillation(self):
        model = AdaptiveVerifyCostModel()
        # Craft survival where K=6 beats K=8 by a tiny margin (< 5%).
        conf = [[0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78]] * 16
        plan_no_hyst = select_uniform_verify_width(
            conf, (4, 6, 8), model, block_size=8, switch_hysteresis=0.0
        )
        other_width = 8 if plan_no_hyst.width != 8 else 6
        ratio = (
            plan_no_hyst.candidate_tps[plan_no_hyst.width]
            / plan_no_hyst.candidate_tps[other_width]
            - 1.0
        )
        # With hysteresis strictly larger than the margin, current_width is retained.
        plan_sticky = select_uniform_verify_width(
            conf,
            (4, 6, 8),
            model,
            block_size=8,
            current_width=other_width,
            switch_hysteresis=ratio + 0.05,
        )
        self.assertEqual(plan_sticky.width, other_width)

        # With hysteresis below the margin, controller switches to the better width.
        plan_switch = select_uniform_verify_width(
            conf,
            (4, 6, 8),
            model,
            block_size=8,
            current_width=other_width,
            switch_hysteresis=max(0.0, ratio - 0.01),
        )
        self.assertEqual(plan_switch.width, plan_no_hyst.width)

    def test_controller_ema_convergence_and_censored_observe_fallback(self):
        cfg = AdaptiveVerifyConfig(
            candidate_widths=(4, 6, 8),
            min_batch_size=2,
            sync_mode="lagged",
            ema_alpha=0.5,
            switch_hysteresis=0.0,
            log_interval=0,
        )
        ctrl = DFlashAdaptiveVerifyController(block_size=8, config=cfg, log_rank=False)

        # Censored empirical acceptance at verify_width=4 only updates slots 0..2,
        # leaving unverified tail slots 3..6 untouched.
        tail_before = list(ctrl._ema_survival[3:])
        ctrl.observe_accept_lens(torch.tensor([3, 3, 3, 3]), verify_width=4)
        self.assertEqual(ctrl._ema_survival[3:], tail_before)
        self.assertGreater(ctrl._ema_survival[0], 0.75)

        # Feed high-confidence batches -> EMA rises and bs=16 selects K=8.
        high_conf = torch.full((16, 7), 0.96)
        for _ in range(8):
            plan = ctrl.choose_width(batch_size=16, confidence=high_conf)
        self.assertEqual(plan.width, 8)

        # Feed low-confidence batches -> EMA drops and bs=16 shrinks to K=4.
        low_conf = torch.full((16, 7), 0.35)
        for _ in range(8):
            plan = ctrl.choose_width(batch_size=16, confidence=low_conf)
        self.assertEqual(plan.width, 4)

        stats = ctrl.telemetry_summary()
        self.assertEqual(stats["step_count"], 16)
        self.assertGreater(stats["verify_token_savings_pct"], 0.0)


class TestDistributionInvariance(unittest.TestCase):
    def test_exact_analytical_tvd_zero_for_static_and_dynamic_widths(self):
        target_by_pos = [
            [0.50, 0.30, 0.15, 0.05],
            [0.10, 0.60, 0.20, 0.10],
            [0.25, 0.25, 0.40, 0.10],
            [0.05, 0.15, 0.30, 0.50],
        ]
        draft_by_pos = [
            [0.80, 0.10, 0.05, 0.05],
            [0.25, 0.35, 0.30, 0.10],
            [0.10, 0.50, 0.20, 0.20],
            [0.40, 0.20, 0.20, 0.20],
        ]
        ar_dist = _autoregressive_stream_distribution(
            target_by_pos, draft_by_pos, verify_len_fn=lambda _p: 1, total_tokens=4
        )
        schedules = {
            "k=2": lambda _p: 2,
            "k=3": lambda _p: 3,
            "k=4": lambda _p: 4,
            "dynamic": lambda pos: 2 if pos % 2 == 0 else 4,
        }
        for name, fn in schedules.items():
            spec_dist = _autoregressive_stream_distribution(
                target_by_pos, draft_by_pos, verify_len_fn=fn, total_tokens=4
            )
            keys = set(ar_dist) | set(spec_dist)
            tvd = 0.5 * sum(
                abs(ar_dist.get(k, 0.0) - spec_dist.get(k, 0.0)) for k in keys
            )
            self.assertLess(tvd, 1e-12, f"Non-zero TVD={tvd} for schedule {name!r}")

    def test_monte_carlo_rejection_sampling_invariance(self):
        rng = random.Random(20261205)
        p = [0.55, 0.25, 0.15, 0.05]
        q_hi = [0.85, 0.08, 0.05, 0.02]
        q_lo = [0.30, 0.30, 0.25, 0.15]

        def _sample(probs: Sequence[float]) -> int:
            u = rng.random()
            acc = 0.0
            for idx, pr in enumerate(probs):
                acc += pr
                if u <= acc:
                    return idx
            return len(probs) - 1

        counts = [0] * len(p)
        n_trials = 40_000
        for step in range(n_trials):
            q = q_hi if (step % 2 == 0) else q_lo
            # Width depends strictly on draft distribution q, never on drawn token.
            k = 3 if max(q) > 0.6 else 1
            if k == 1:
                tok = _sample(p)
            else:
                x = _sample(q)
                if rng.random() < min(1.0, p[x] / q[x]):
                    tok = x
                else:
                    res = [max(0.0, p[v] - q[v]) for v in range(len(p))]
                    z = sum(res)
                    tok = _sample([r / z for r in res])
            counts[tok] += 1

        emp = [c / n_trials for c in counts]
        tvd = 0.5 * sum(abs(emp[i] - p[i]) for i in range(len(p)))
        self.assertLess(tvd, 0.01)


class TestDFlashWorkerV2AdaptiveVerify(unittest.TestCase):
    @staticmethod
    def _import_worker_mod():
        from sglang.srt.speculative import dflash_worker_v2 as worker_mod

        return worker_mod

    def _make_minimal_worker(self, *, block_size: int = 8):
        worker_mod = self._import_worker_mod()
        worker = types.SimpleNamespace(
            block_size=block_size,
            device=torch.device("cpu"),
            gpu_id=0,
            _target_tp_rank=0,
            selector=None,
            corrector=None,
            _is_domino=False,
            _selector_sampling_enabled=False,
            _selector_sample=None,
            _draft_probs_buf=None,
            _block_verification=False,
            _use_triton_accept_bonus=False,
            _tp_sync=types.SimpleNamespace(
                sync=lambda site, tensor: tensor,
                available_memory_gb=lambda *a, **kw: 20.0,
            ),
            _draft_feature=None,
            _draft_confidence=None,
            _acceptance_estimator=None,
            _adaptive_verify_config=AdaptiveVerifyConfig(),
            _adaptive_verify_controller=None,
            _adaptive_verify_target_states={},
        )
        worker._selector_sampling_accept = types.MethodType(
            worker_mod.DFlashWorkerV2._selector_sampling_accept, worker
        )
        worker._accept_block = types.MethodType(
            worker_mod.DFlashWorkerV2._accept_block, worker
        )
        worker._observe_acceptance = types.MethodType(
            worker_mod.DFlashWorkerV2._observe_acceptance, worker
        )
        worker._observe_adaptive_verify_accept_lens = types.MethodType(
            worker_mod.DFlashWorkerV2._observe_adaptive_verify_accept_lens, worker
        )
        worker._select_adaptive_verify_width = types.MethodType(
            worker_mod.DFlashWorkerV2._select_adaptive_verify_width, worker
        )
        worker._init_adaptive_verify_target_states = types.MethodType(
            worker_mod.DFlashWorkerV2._init_adaptive_verify_target_states, worker
        )
        worker._slice_verify_window_for_width = types.MethodType(
            worker_mod.DFlashWorkerV2._slice_verify_window_for_width, worker
        )
        worker._use_adaptive_verify_target_state = types.MethodType(
            worker_mod.DFlashWorkerV2._use_adaptive_verify_target_state, worker
        )
        return worker_mod, worker

    def test_disabled_by_default_pass_through(self):
        worker_mod, worker = self._make_minimal_worker(block_size=8)
        fake_parallel = types.SimpleNamespace(
            attn_tp_rank=0, attn_dp_enabled=False, tp_rank=0
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override(""),
            mock.patch.object(worker_mod, "get_parallel", return_value=fake_parallel),
        ):
            worker_mod.DFlashWorkerV2._init_verify_planner(worker)
        self.assertIsNone(worker._adaptive_verify_controller)
        self.assertIsNone(worker._acceptance_estimator)
        self.assertEqual(worker._adaptive_verify_target_states, {})

        batch = types.SimpleNamespace(
            return_logprob=False, has_grammar=False, hisparse_coordinator=None
        )
        self.assertEqual(worker._select_adaptive_verify_width(batch=batch, bs=32), 8)

    def test_init_planner_enables_controller_and_rejects_incompatible_modes(self):
        worker_mod, worker = self._make_minimal_worker(block_size=8)
        fake_parallel = types.SimpleNamespace(
            attn_tp_rank=0, attn_dp_enabled=False, tp_rank=0
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override("4,6,8"),
            mock.patch.object(worker_mod, "get_parallel", return_value=fake_parallel),
        ):
            worker_mod.DFlashWorkerV2._init_verify_planner(worker)
        self.assertIsNotNone(worker._adaptive_verify_controller)
        self.assertEqual(worker._adaptive_verify_config.candidate_widths, (4, 6, 8))

        # Rejects compact mode combination.
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override("4,6,8"),
            mock.patch.object(worker_mod, "get_parallel", return_value=fake_parallel),
        ):
            with self.assertRaises(ValueError):
                worker_mod.DFlashWorkerV2._init_verify_planner(worker)

        # Rejects attention DP combination.
        dp_parallel = types.SimpleNamespace(
            attn_tp_rank=0, attn_dp_enabled=True, tp_rank=0
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.override("4,6,8"),
            mock.patch.object(worker_mod, "get_parallel", return_value=dp_parallel),
        ):
            with self.assertRaises(ValueError):
                worker_mod.DFlashWorkerV2._init_verify_planner(worker)

    def test_init_adaptive_verify_target_states_captures_widths_and_restores_spec(self):
        worker_mod, worker = self._make_minimal_worker(block_size=8)
        cfg = AdaptiveVerifyConfig(candidate_widths=(4, 6, 8), log_interval=0)
        worker._adaptive_verify_config = cfg
        worker._adaptive_verify_controller = DFlashAdaptiveVerifyController(
            block_size=8, config=cfg, log_rank=False
        )

        spec_state = {"speculative_num_draft_tokens": 8}

        @contextlib.contextmanager
        def _fake_override(**kwargs):
            saved = dict(spec_state)
            spec_state.update(kwargs)
            try:
                yield
            finally:
                spec_state.clear()
                spec_state.update(saved)

        created_runners = []

        class _FakeGraphRunner:
            def __init__(
                self,
                model_runner,
                *,
                attn_backend=None,
                speculative_num_steps=None,
                speculative_num_draft_tokens=None,
            ):
                self.attn_backend = attn_backend
                self.speculative_num_draft_tokens = speculative_num_draft_tokens
                created_runners.append(self)

        base_attn = ("attn", 8)
        base_runner = ("graph", 8)
        eager_runner = ("eager",)

        def _get_attn(init_new_workspace=False):
            return (
                "attn",
                spec_state["speculative_num_draft_tokens"],
                init_new_workspace,
            )

        target_mr = types.SimpleNamespace(
            attn_backend=base_attn,
            decode_cuda_graph_runner=base_runner,
            eager_runner=eager_runner,
            init_new_workspace=False,
            _get_attention_backend=_get_attn,
            _decode_cuda_graph_runner_cls=lambda: _FakeGraphRunner,
        )
        worker._target_worker = types.SimpleNamespace(model_runner=target_mr)

        fake_spec = types.SimpleNamespace(override=_fake_override)
        with (
            mock.patch.object(worker_mod, "get_spec", return_value=fake_spec),
            mock.patch.object(worker_mod, "is_cuda", return_value=False),
        ):
            worker._init_adaptive_verify_target_states()

        self.assertEqual(
            sorted(worker._adaptive_verify_target_states.keys()), [4, 6, 8]
        )
        self.assertEqual(
            worker._adaptive_verify_target_states[8], (base_attn, base_runner)
        )
        self.assertEqual(worker._adaptive_verify_target_states[4][0], ("attn", 4, True))
        self.assertEqual(
            worker._adaptive_verify_target_states[4][1].speculative_num_draft_tokens, 4
        )
        self.assertEqual(
            worker._adaptive_verify_target_states[6][1].speculative_num_draft_tokens, 6
        )
        # Spec context restored cleanly.
        self.assertEqual(spec_state["speculative_num_draft_tokens"], 8)

        # When decode_cuda_graph_runner is eager_runner, no graph runners are built.
        created_runners.clear()
        target_mr.decode_cuda_graph_runner = eager_runner
        with (
            mock.patch.object(worker_mod, "get_spec", return_value=fake_spec),
            mock.patch.object(worker_mod, "is_cuda", return_value=False),
        ):
            worker._init_adaptive_verify_target_states()
        self.assertEqual(created_runners, [])
        self.assertIsNone(worker._adaptive_verify_target_states[4][1])

    def test_accept_block_truncated_greedy_and_observe_grading(self):
        _, worker = self._make_minimal_worker(block_size=8)
        # Batch of 2 requests; full block has 8 tokens, target only verifies width=4.
        candidates = torch.tensor(
            [
                [10, 11, 12, 13, 14, 15, 16, 17],
                [20, 21, 22, 23, 24, 25, 26, 27],
            ],
            dtype=torch.int64,
        )
        # Row 0 matches all 3 drafts (11,12,13) and gets bonus 99 at col 3.
        # Row 1 matches 1 draft (21), mismatches at col 1 -> bonus 88.
        target_predict = torch.tensor(
            [
                [11, 12, 13, 99],
                [21, 88, 23, 77],
            ],
            dtype=torch.int64,
        ).reshape(-1)

        from sglang.srt.sampling.sampling_batch_info import SamplingFacts

        accept = worker._accept_block(
            candidates=candidates,
            next_token_logits=None,
            sampling_info=types.SimpleNamespace(facts=SamplingFacts()),
            draft_input=None,
            prefix_lens=torch.tensor([100, 200], dtype=torch.int64),
            bs=2,
            target_predict=target_predict,
            verify_width=4,
        )
        self.assertEqual(accept.tokens.shape, (2, 8))
        self.assertEqual(accept.num_correct_drafts.tolist(), [3, 1])
        self.assertEqual(accept.bonus_tokens.tolist(), [99, 88])
        self.assertEqual(accept.accept_lens.tolist(), [4, 2])
        self.assertEqual(accept.tokens[0, :4].tolist(), [11, 12, 13, 99])
        self.assertEqual(accept.tokens[1, :2].tolist(), [21, 88])
        self.assertEqual(accept.new_seq_lens.tolist(), [104, 202])

        # Online acceptance estimator MUST only grade verify_width - 1 = 3 drafts.
        observed = {}

        def _record_observe(*, features, num_correct_drafts, num_graded_drafts):
            observed["num_correct_drafts"] = num_correct_drafts.tolist()
            observed["num_graded_drafts"] = num_graded_drafts.tolist()

        worker._acceptance_estimator = types.SimpleNamespace(observe=_record_observe)
        worker._draft_feature = torch.zeros((2, 7))
        worker._observe_acceptance(accept=accept, layout=None, verify_width=4)
        self.assertEqual(observed["num_correct_drafts"], [3, 1])
        self.assertEqual(observed["num_graded_drafts"], [3, 3])

    def test_selector_sampling_accept_contiguous_buffer_reuse_across_widths(self):
        worker_mod, worker = self._make_minimal_worker(block_size=8)
        bs, vocab, top_k = 3, 16, 2
        candidates = torch.arange(bs * 8, dtype=torch.int64).view(bs, 8) % vocab
        candidate_ids = torch.zeros((bs, 7, top_k), dtype=torch.int64)
        candidate_ids[..., 0] = candidates[:, 1:]
        candidate_ids[..., 1] = (candidates[:, 1:] + 1) % vocab
        q_rows = torch.zeros((bs, 7, top_k), dtype=torch.float32)
        q_rows[..., 0] = 0.8
        q_rows[..., 1] = 0.2
        worker._selector_sample = (candidate_ids, q_rows)

        seen_calls = []

        def _fake_accept_sampling(
            *,
            candidates,
            target_logits,
            draft_probs,
            sampling_info,
            draft_input,
            gamma,
            verify_num_draft_tokens,
            cutoff_verify_lens,
            block_verification,
        ):
            # Must be contiguous for Triton / CUDA split-accept kernels!
            self.assertTrue(draft_probs.is_contiguous())
            self.assertEqual(tuple(draft_probs.shape), (bs, gamma, vocab))
            seen_calls.append(
                (verify_num_draft_tokens, gamma, id(worker._draft_probs_buf))
            )
            return (
                torch.ones(bs, dtype=torch.int32),
                torch.full((bs,), 5, dtype=torch.int64),
                torch.zeros(bs, dtype=torch.int32),
            )

        from sglang.srt.sampling.sampling_batch_info import SamplingFacts

        sampling_info = types.SimpleNamespace(facts=SamplingFacts())
        with mock.patch.object(
            worker_mod, "accept_sampling", side_effect=_fake_accept_sampling
        ):
            for width in (4, 8, 4):
                logits = torch.zeros((bs * width, vocab), dtype=torch.float32)
                accept = worker._accept_block(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=sampling_info,
                    draft_input=None,
                    prefix_lens=torch.zeros(bs, dtype=torch.int64),
                    bs=bs,
                    verify_width=width,
                )
                self.assertEqual(accept.tokens.shape, (bs, 8))
                self.assertEqual(accept.accept_lens.tolist(), [2, 2, 2])
                # Buffer must be cleanly zeroed in finally after each call.
                self.assertEqual(float(worker._draft_probs_buf.abs().sum()), 0.0)

        # All 3 calls (widths 4, 8, 4) reused the exact same buffer without reallocation.
        self.assertEqual([c[:2] for c in seen_calls], [(4, 3), (8, 7), (4, 3)])
        self.assertEqual(len({c[2] for c in seen_calls}), 1)

    def test_select_width_switches_by_batch_size_and_respects_guards(self):
        _, worker = self._make_minimal_worker(block_size=8)
        cfg = AdaptiveVerifyConfig(
            candidate_widths=(4, 6, 8),
            min_batch_size=2,
            sync_mode="sync",
            switch_hysteresis=0.0,
            log_interval=0,
        )
        worker._adaptive_verify_config = cfg
        worker._adaptive_verify_controller = DFlashAdaptiveVerifyController(
            block_size=8, config=cfg, log_rank=False
        )
        worker._adaptive_verify_target_states = {
            4: ("a4", "g4"),
            6: ("a6", "g6"),
            8: ("a8", "g8"),
        }

        normal_sampling_info = types.SimpleNamespace(
            sampling_mask_batch_indices=None, watermark=None
        )
        normal_batch = types.SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            hisparse_coordinator=None,
            sampling_info=normal_sampling_info,
        )
        # bs=1 keeps K=8
        worker._draft_confidence = torch.full((1, 7), 0.50)
        self.assertEqual(
            worker._select_adaptive_verify_width(batch=normal_batch, bs=1), 8
        )

        # bs=32 with moderate confidence shrinks to K=4
        worker._draft_confidence = torch.full((32, 7), 0.60)
        self.assertEqual(
            worker._select_adaptive_verify_width(batch=normal_batch, bs=32), 4
        )

        # Guards force full width=8 without incrementing controller steps.
        steps_before = worker._adaptive_verify_controller.step_count
        for guarded in (
            types.SimpleNamespace(
                return_logprob=True,
                has_grammar=False,
                hisparse_coordinator=None,
                sampling_info=normal_sampling_info,
            ),
            types.SimpleNamespace(
                return_logprob=False,
                has_grammar=True,
                hisparse_coordinator=None,
                sampling_info=normal_sampling_info,
            ),
            types.SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                hisparse_coordinator=object(),
                sampling_info=normal_sampling_info,
            ),
            types.SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                hisparse_coordinator=None,
                sampling_info=types.SimpleNamespace(
                    sampling_mask_batch_indices=torch.tensor([0], dtype=torch.int64),
                    watermark=None,
                ),
            ),
            types.SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                hisparse_coordinator=None,
                sampling_info=types.SimpleNamespace(
                    sampling_mask_batch_indices=None,
                    watermark=object(),
                ),
            ),
        ):
            self.assertEqual(
                worker._select_adaptive_verify_width(batch=guarded, bs=32), 8
            )
        self.assertEqual(worker._adaptive_verify_controller.step_count, steps_before)

    def test_sampling_mask_capture_forces_full_width_and_avoids_gather_mismatch(self):
        _, worker = self._make_minimal_worker(block_size=8)
        cfg = AdaptiveVerifyConfig(
            candidate_widths=(4, 8),
            min_batch_size=2,
            sync_mode="sync",
            switch_hysteresis=0.0,
            log_interval=0,
        )
        worker._adaptive_verify_config = cfg
        worker._adaptive_verify_controller = DFlashAdaptiveVerifyController(
            block_size=8, config=cfg, log_rank=False
        )
        worker._adaptive_verify_target_states = {
            4: ("a4", "g4"),
            8: ("a8", "g8"),
        }

        bs, vocab, top_k = 32, 16, 4
        worker._draft_confidence = torch.full((bs, 7), 0.60)

        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative.spec_sampling_mask import (
            SpeculativeSamplingMaskCapture,
        )

        # Confirm the controller picks K=4 for this batch when no sampling mask is requested.
        plain_batch = types.SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            hisparse_coordinator=None,
            sampling_info=types.SimpleNamespace(
                sampling_mask_batch_indices=None, watermark=None
            ),
        )
        self.assertEqual(
            worker._select_adaptive_verify_width(batch=plain_batch, bs=bs), 4
        )

        # One non-greedy request asks for return_sampling_mask=True; verify must fall
        # back to block_size=8 so target_probs [bs, K, vocab] matches accept.tokens [bs, 8].
        sampling_info = types.SimpleNamespace(
            temperatures=torch.ones((bs, 1), dtype=torch.float32),
            top_ks=torch.full((bs,), top_k, dtype=torch.int32),
            top_ps=torch.ones((bs,), dtype=torch.float32),
            min_ps=torch.zeros((bs,), dtype=torch.float32),
            sampling_mask_batch_indices=torch.tensor([0], dtype=torch.int64),
            sampling_mask_top_ks=[top_k],
            sampling_support_logprobs_capture_indices=None,
            watermark=None,
            facts=SamplingFacts.from_top_ks(
                top_k, top_k, need_top_p=False, need_min_p=False
            ),
        )
        mask_batch = types.SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            hisparse_coordinator=None,
            sampling_info=sampling_info,
        )
        verify_width = worker._select_adaptive_verify_width(batch=mask_batch, bs=bs)
        logits = torch.randn((bs * verify_width, vocab), dtype=torch.float32)
        draft_input = types.SimpleNamespace(max_top_k=top_k, uniform_top_k_value=top_k)
        capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits,
            draft_input=draft_input,
            draft_token_num=verify_width,
            bs=bs,
        )
        self.assertIsNotNone(capture)
        # _accept_block always returns accept.tokens with block_size=8 columns.
        accept_tokens = torch.zeros((bs, 8), dtype=torch.int64)
        accept_lens = torch.ones((bs,), dtype=torch.int32)
        mask_output = capture.build_output(
            accept_tokens=accept_tokens, accept_lens=accept_lens
        )
        self.assertEqual(verify_width, 8)
        self.assertEqual(tuple(mask_output.token_ids.shape), (1, 8, top_k))
        self.assertEqual(tuple(mask_output.selected_logprobs.shape), (1, 8))

    def test_slice_verify_window_for_width_truncates_and_plans_read_extent(self):
        _, worker = self._make_minimal_worker(block_size=8)
        bs = 2
        draft_tokens = torch.arange(bs * 8, dtype=torch.int64).view(bs, 8)
        positions_2d = torch.arange(100, 100 + bs * 8, dtype=torch.int64).view(bs, 8)
        positions = positions_2d.reshape(-1)
        cache_loc_2d = torch.arange(200, 200 + bs * 8, dtype=torch.int64).view(bs, 8)
        cache_loc = cache_loc_2d.reshape(-1)
        ring_locs = torch.arange(300, 300 + bs * 8, dtype=torch.int64)
        orig_iter_ids = object()

        plan_calls = []

        def _fake_plan(**kwargs):
            plan_calls.append(kwargs)
            return ("planned", kwargs["read_extent"])

        worker.target_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(
                runner_ids=types.SimpleNamespace(plan=_fake_plan)
            )
        )
        batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64),
        )
        draft_input = types.SimpleNamespace(nxt_kv_lens_cpu=None)
        prefix_lens = torch.tensor([10, 20], dtype=torch.int64)

        # Full width is zero-copy pass-through.
        full_out = worker._slice_verify_window_for_width(
            verify_width=8,
            batch=batch,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            positions_2d=positions_2d,
            positions=positions,
            verify_out_cache_loc_2d=cache_loc_2d,
            verify_out_cache_loc=cache_loc,
            iteration_ids=orig_iter_ids,
            ring_block_locs=ring_locs,
        )
        self.assertIs(full_out[0], draft_tokens)
        self.assertIs(full_out[4], orig_iter_ids)
        self.assertEqual(plan_calls, [])

        # Truncated width=4 slices all tensors contiguously and plans read_extent=4.
        (
            v_tokens,
            v_pos,
            v_loc_2d,
            v_loc,
            v_iter_ids,
            v_ring,
        ) = worker._slice_verify_window_for_width(
            verify_width=4,
            batch=batch,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            positions_2d=positions_2d,
            positions=positions,
            verify_out_cache_loc_2d=cache_loc_2d,
            verify_out_cache_loc=cache_loc,
            iteration_ids=orig_iter_ids,
            ring_block_locs=ring_locs,
        )
        self.assertTrue(v_tokens.is_contiguous())
        self.assertEqual(tuple(v_tokens.shape), (2, 4))
        self.assertEqual(v_tokens.tolist(), [[0, 1, 2, 3], [8, 9, 10, 11]])
        self.assertEqual(v_pos.tolist(), [100, 101, 102, 103, 108, 109, 110, 111])
        self.assertEqual(tuple(v_loc_2d.shape), (2, 4))
        self.assertEqual(v_loc.tolist(), [200, 201, 202, 203, 208, 209, 210, 211])
        self.assertEqual(v_iter_ids, ("planned", 4))
        self.assertEqual(plan_calls[0]["read_extent"], 4)
        self.assertEqual(v_ring.tolist(), [300, 301, 302, 303, 308, 309, 310, 311])

    def test_use_adaptive_verify_target_state_swaps_and_restores_on_exception(self):
        _, worker = self._make_minimal_worker(block_size=8)
        target_mr = types.SimpleNamespace(
            attn_backend="attn_8", decode_cuda_graph_runner="graph_8"
        )
        worker._target_worker = types.SimpleNamespace(model_runner=target_mr)
        worker._adaptive_verify_target_states = {
            4: ("attn_4", "graph_4"),
            8: ("attn_8", "graph_8"),
        }

        # Normal swap + restore
        with worker._use_adaptive_verify_target_state(verify_width=4, active=True):
            self.assertEqual(target_mr.attn_backend, "attn_4")
            self.assertEqual(target_mr.decode_cuda_graph_runner, "graph_4")
        self.assertEqual(target_mr.attn_backend, "attn_8")
        self.assertEqual(target_mr.decode_cuda_graph_runner, "graph_8")

        # Inactive or full-width is a no-op
        with worker._use_adaptive_verify_target_state(verify_width=4, active=False):
            self.assertEqual(target_mr.attn_backend, "attn_8")
        with worker._use_adaptive_verify_target_state(verify_width=8, active=True):
            self.assertEqual(target_mr.attn_backend, "attn_8")

        # Exception inside context still restores original target state
        with self.assertRaises(RuntimeError):
            with worker._use_adaptive_verify_target_state(verify_width=4, active=True):
                self.assertEqual(target_mr.attn_backend, "attn_4")
                raise RuntimeError("boom")
        self.assertEqual(target_mr.attn_backend, "attn_8")
        self.assertEqual(target_mr.decode_cuda_graph_runner, "graph_8")

    def _run_tp_adaptive_verify_init(
        self,
        *,
        candidate_widths: Sequence[int] = (4, 6, 8),
        world_size: int = 2,
        has_target_graphs: bool = True,
        fail_attn_widths_by_rank: dict[int, set[int]] | None = None,
        fail_graph_widths_by_rank: dict[int, set[int]] | None = None,
        is_cuda_flag: bool = False,
        mem_gb_by_rank_width: dict[tuple[int, int], float | Exception] | None = None,
        runner_cls_override=None,
    ):
        """Run adaptive verify target-state init in lockstep across fake TP ranks."""
        worker_mod = self._import_worker_mod()
        fail_attn = fail_attn_widths_by_rank or {}
        fail_graph = fail_graph_widths_by_rank or {}
        mem_map = mem_gb_by_rank_width or {}
        mem_query_calls: list[tuple[int, bool]] = []
        attn_attempts: dict[int, list[int]] = {r: [] for r in range(world_size)}

        class _FakeAttnBackend:
            def __init__(self, rank: int, width: int):
                self.rank = rank
                self.width = width

        class _FakeGraphRunner:
            def __init__(
                self,
                model_runner,
                *,
                attn_backend=None,
                speculative_num_steps=None,
                speculative_num_draft_tokens=None,
            ):
                rank = model_runner._test_rank
                width = int(speculative_num_draft_tokens)
                graph_attempts[rank].append(width)
                if width in fail_graph.get(rank, ()):
                    raise RuntimeError(f"rank {rank} graph OOM at width={width}")
                self.rank = rank
                self.attn_backend = attn_backend
                self.speculative_num_draft_tokens = width

        tl = threading.local()

        @contextlib.contextmanager
        def _fake_override(**kwargs):
            state = getattr(tl, "spec_state", None)
            if state is None:
                state = {"speculative_num_draft_tokens": 8}
                tl.spec_state = state
            saved = dict(state)
            state.update(kwargs)
            try:
                yield
            finally:
                state.clear()
                state.update(saved)

        fake_spec = types.SimpleNamespace(override=_fake_override)
        fake_cpu_group = object()
        fake_parallel = types.SimpleNamespace(
            tp_group=types.SimpleNamespace(
                world_size=world_size, cpu_group=fake_cpu_group
            )
        )

        workers = []
        graph_attempts: dict[int, list[int]] = {r: [] for r in range(world_size)}
        created_attn_refs: dict[tuple[int, int], weakref.ref] = {}
        eager_runner = ("eager",)
        mem_idx_by_rank: dict[int, int] = {r: 0 for r in range(world_size)}
        secondary_ordered = tuple(
            sorted({int(w) for w in candidate_widths if 2 <= int(w) < 8})
        )

        def _fake_get_available_gpu_memory(
            device, gpu_id, distributed=False, empty_cache=True, cpu_group=None
        ):
            rank = int(gpu_id)
            mem_query_calls.append((rank, bool(distributed)))
            idx = mem_idx_by_rank[rank]
            mem_idx_by_rank[rank] = idx + 1
            width = secondary_ordered[idx]
            outcome = mem_map.get((rank, width), 20.0)
            if isinstance(outcome, BaseException):
                raise outcome
            return float(outcome)

        for rank in range(world_size):
            _, worker = self._make_minimal_worker(block_size=8)
            worker.gpu_id = rank
            worker._target_tp_rank = rank
            cfg = AdaptiveVerifyConfig(
                candidate_widths=tuple(candidate_widths),
                min_batch_size=2,
                sync_mode="sync",
                switch_hysteresis=0.0,
                log_interval=0,
            )
            worker._adaptive_verify_config = cfg
            worker._adaptive_verify_controller = DFlashAdaptiveVerifyController(
                block_size=8, config=cfg, log_rank=False
            )

            def _make_get_attn(r: int):
                def _get_attn(init_new_workspace=False):
                    width = int(tl.spec_state["speculative_num_draft_tokens"])
                    attn_attempts[r].append(width)
                    if width in fail_attn.get(r, ()):
                        raise RuntimeError(f"rank {r} attn OOM at width={width}")
                    backend = _FakeAttnBackend(r, width)
                    created_attn_refs[(r, width)] = weakref.ref(backend)
                    return backend

                return _get_attn

            runner_cls = (
                runner_cls_override
                if runner_cls_override is not None
                else _FakeGraphRunner
            )
            target_mr = types.SimpleNamespace(
                _test_rank=rank,
                attn_backend=("attn", 8),
                decode_cuda_graph_runner=(
                    ("graph", 8) if has_target_graphs else eager_runner
                ),
                eager_runner=eager_runner,
                init_new_workspace=False,
                _get_attention_backend=_make_get_attn(rank),
                _decode_cuda_graph_runner_cls=lambda cls=runner_cls: cls,
            )
            worker._target_worker = types.SimpleNamespace(model_runner=target_mr)
            workers.append(worker)

        all_reduce_calls: list[tuple[tuple[int, ...], object]] = []
        slots: list[torch.Tensor] = []
        lock = threading.Lock()
        start_barrier = threading.Barrier(world_size, timeout=5.0)
        end_barrier = threading.Barrier(world_size, timeout=5.0)

        def _fake_all_reduce(tensor, op=None, group=None):
            self.assertIs(op, torch.distributed.ReduceOp.MIN)
            self.assertIs(group, fake_cpu_group)
            with lock:
                slots.append(tensor)
            leader = start_barrier.wait()
            if leader == 0:
                shapes = {tuple(t.shape) for t in slots}
                self.assertEqual(len(shapes), 1)
                reduced = torch.stack([t.clone() for t in slots], dim=0).amin(dim=0)
                for t in slots:
                    t.copy_(reduced)
                all_reduce_calls.append((tuple(tensor.shape), group))
                slots.clear()
            end_barrier.wait()

        errors: list[BaseException | None] = [None] * world_size

        def _run_rank(r: int):
            try:
                workers[r]._init_adaptive_verify_target_states()
            except BaseException as exc:  # pragma: no cover - re-raised below
                errors[r] = exc
                start_barrier.abort()
                end_barrier.abort()

        with (
            mock.patch.object(worker_mod, "get_spec", return_value=fake_spec),
            mock.patch.object(worker_mod, "get_parallel", return_value=fake_parallel),
            mock.patch.object(worker_mod, "is_cuda", return_value=is_cuda_flag),
            mock.patch.object(
                worker_mod,
                "get_available_gpu_memory",
                side_effect=_fake_get_available_gpu_memory,
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(
                torch.distributed, "all_reduce", side_effect=_fake_all_reduce
            ),
            self.assertLogs(worker_mod.logger, level="WARNING") as log_cm,
        ):
            # Emit one dummy sentinel warning only if caller expects none; we
            # inspect real warnings below by filtering it out.
            worker_mod.logger.warning("__tp_sync_test_sentinel__")
            threads = [
                threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)
                self.assertFalse(thread.is_alive())

        for err in errors:
            if err is not None:
                raise err

        warnings = [
            msg for msg in log_cm.output if "__tp_sync_test_sentinel__" not in msg
        ]
        self._last_tp_init_mem_queries = mem_query_calls
        self._last_tp_init_attn_attempts = attn_attempts
        return workers, graph_attempts, created_attn_refs, all_reduce_calls, warnings

    def test_tp_sync_asymmetric_graph_failure_drops_width_and_releases_refs(self):
        workers, graph_attempts, attn_refs, all_reduce_calls, warnings = (
            self._run_tp_adaptive_verify_init(
                candidate_widths=(4, 6, 8),
                world_size=2,
                has_target_graphs=True,
                fail_graph_widths_by_rank={1: {4}},
            )
        )
        # Both ranks agree on {6, 8}; rank 0 drops width=4 cleanly.
        self.assertEqual(
            sorted(workers[0]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(
            sorted(workers[1]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(graph_attempts[0], [4, 6])
        self.assertEqual(graph_attempts[1], [4, 6])
        self.assertGreaterEqual(len(all_reduce_calls), 1)
        # Rank 0 released its dropped width=4 state reference.
        gc.collect()
        self.assertIsNone(attn_refs[(0, 4)]())
        self.assertIsNotNone(attn_refs[(0, 6)]())
        self.assertTrue(
            any(
                "dropped widths [4]" in msg and "agreed widths=[6, 8]" in msg
                for msg in warnings
            ),
            f"Expected TP disagreement warning in {warnings}",
        )

    def test_tp_sync_asymmetric_attn_failure_skips_graph_capture_on_all_ranks(self):
        workers, graph_attempts, attn_refs, _, warnings = (
            self._run_tp_adaptive_verify_init(
                candidate_widths=(4, 6, 8),
                world_size=2,
                has_target_graphs=True,
                fail_attn_widths_by_rank={1: {4}},
            )
        )
        # Pre-capture consensus prevents rank 0 from entering graph capture for width=4.
        self.assertEqual(graph_attempts[0], [6])
        self.assertEqual(graph_attempts[1], [6])
        self.assertEqual(
            sorted(workers[0]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(
            sorted(workers[1]._adaptive_verify_target_states.keys()), [6, 8]
        )
        gc.collect()
        self.assertIsNone(attn_refs[(0, 4)]())
        self.assertTrue(
            any(
                "dropped widths [4]" in msg and "agreed widths=[6, 8]" in msg
                for msg in warnings
            ),
            f"Expected TP disagreement warning in {warnings}",
        )

    def test_tp_sync_all_secondary_widths_fail_across_ranks_falls_back_to_full(self):
        workers, _, _, _, warnings = self._run_tp_adaptive_verify_init(
            candidate_widths=(4, 6, 8),
            world_size=2,
            has_target_graphs=False,
            fail_attn_widths_by_rank={0: {4}, 1: {6}},
        )
        # Intersection is {full_width} only on every rank.
        for worker in workers:
            self.assertEqual(sorted(worker._adaptive_verify_target_states.keys()), [8])

        batch = types.SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            hisparse_coordinator=None,
            sampling_info=types.SimpleNamespace(
                sampling_mask_batch_indices=None, watermark=None
            ),
        )
        for worker in workers:
            worker._draft_confidence = torch.full((32, 7), 0.50)
            self.assertEqual(
                worker._select_adaptive_verify_width(batch=batch, bs=32), 8
            )
            self.assertEqual(worker._adaptive_verify_controller.step_count, 0)
        self.assertTrue(
            any(
                "dropped widths [4, 6]" in msg and "agreed widths=[8]" in msg
                for msg in warnings
            ),
            f"Expected TP disagreement warning in {warnings}",
        )

    def test_tp_sync_deduplicates_candidate_widths_before_collectives(self):
        workers, _, _, _, _ = self._run_tp_adaptive_verify_init(
            candidate_widths=(6, 4, 4, 8, 6),
            world_size=2,
            has_target_graphs=True,
            fail_graph_widths_by_rank={1: {4}},
        )
        self.assertEqual(
            sorted(workers[0]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(
            sorted(workers[1]._adaptive_verify_target_states.keys()), [6, 8]
        )

    def test_tp_sync_single_rank_skips_distributed_collectives(self):
        workers, _, _, all_reduce_calls, warnings = self._run_tp_adaptive_verify_init(
            candidate_widths=(4, 6, 8),
            world_size=1,
            has_target_graphs=True,
        )
        self.assertEqual(
            sorted(workers[0]._adaptive_verify_target_states.keys()), [4, 6, 8]
        )
        self.assertEqual(all_reduce_calls, [])
        self.assertEqual(warnings, [])

    def test_tp_sync_symmetric_success_preserves_all_widths_without_warning(self):
        workers, graph_attempts, _, all_reduce_calls, warnings = (
            self._run_tp_adaptive_verify_init(
                candidate_widths=(4, 6, 8),
                world_size=2,
                has_target_graphs=True,
            )
        )
        for rank, worker in enumerate(workers):
            self.assertEqual(
                sorted(worker._adaptive_verify_target_states.keys()), [4, 6, 8]
            )
            self.assertEqual(graph_attempts[rank], [4, 6])
        self.assertGreaterEqual(len(all_reduce_calls), 1)
        self.assertEqual(warnings, [])

    def test_tp_sync_empty_flags_guard_skips_collective(self):
        worker_mod = self._import_worker_mod()
        with mock.patch.object(torch.distributed, "all_reduce") as mock_ar:
            self.assertEqual(
                worker_mod._reduce_tp_flag_consensus([], object()), ([], [])
            )
            mock_ar.assert_not_called()

    def test_tp_sync_asymmetric_memory_query_exception_and_low_mem_no_deadlock(self):
        # Rank 1 raises inside local GPU memory query for width=4 while rank 0
        # has plenty of VRAM; width=6 has sufficient VRAM on both ranks.
        workers, graph_attempts, _, _, warnings = self._run_tp_adaptive_verify_init(
            candidate_widths=(4, 6, 8),
            world_size=2,
            has_target_graphs=True,
            is_cuda_flag=True,
            mem_gb_by_rank_width={
                (0, 4): 10.0,
                (1, 4): RuntimeError("CUDA driver error in mem_get_info"),
                (0, 6): 10.0,
                (1, 6): 10.0,
            },
        )
        # Every memory query must run locally (distributed=False) so an
        # exception on one rank never strands peers inside a nested collective.
        self.assertTrue(
            all(not dist_flag for _, dist_flag in self._last_tp_init_mem_queries)
        )
        self.assertEqual(len(self._last_tp_init_mem_queries), 4)
        # Both ranks skip attention-backend and graph capture for width=4.
        self.assertEqual(self._last_tp_init_attn_attempts[0], [6])
        self.assertEqual(self._last_tp_init_attn_attempts[1], [6])
        self.assertEqual(graph_attempts[0], [6])
        self.assertEqual(graph_attempts[1], [6])
        self.assertEqual(
            sorted(workers[0]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(
            sorted(workers[1]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertTrue(
            any(
                "dropped widths [4]" in msg and "agreed widths=[6, 8]" in msg
                for msg in warnings
            ),
            f"Expected TP disagreement warning in {warnings}",
        )

        # Asymmetric low-VRAM (<2.0 GB on rank 1) drops width=4 cleanly too.
        workers_low, graph_attempts_low, _, _, _ = self._run_tp_adaptive_verify_init(
            candidate_widths=(4, 6, 8),
            world_size=2,
            has_target_graphs=True,
            is_cuda_flag=True,
            mem_gb_by_rank_width={
                (0, 4): 10.0,
                (1, 4): 1.0,
                (0, 6): 10.0,
                (1, 6): 10.0,
            },
        )
        self.assertEqual(self._last_tp_init_attn_attempts[0], [6])
        self.assertEqual(self._last_tp_init_attn_attempts[1], [6])
        self.assertEqual(graph_attempts_low[0], [6])
        self.assertEqual(graph_attempts_low[1], [6])
        self.assertEqual(
            sorted(workers_low[0]._adaptive_verify_target_states.keys()), [6, 8]
        )
        self.assertEqual(
            sorted(workers_low[1]._adaptive_verify_target_states.keys()), [6, 8]
        )

    def test_tp_sync_dropped_graph_runner_calls_cleanup_and_breaks_cycle_without_gc(
        self,
    ):
        cleanup_calls: list[tuple[int, int]] = []
        reset_calls: list[tuple[int, int]] = []
        runner_refs: dict[tuple[int, int], weakref.ref] = {}
        backend_refs: dict[tuple[int, int], weakref.ref] = {}

        class _FakeCudaGraph:
            def __init__(self, rank: int, width: int):
                self.rank = rank
                self.width = width

            def reset(self) -> None:
                reset_calls.append((self.rank, self.width))

        class _CyclicBackend:
            def __init__(self, runner, rank: int, width: int):
                self._cuda_graph_runner = runner
                self._rank = rank
                self._width = width
                self._graphs = {(1, None): _FakeCudaGraph(rank, width)}

            def cleanup(self) -> None:
                cleanup_calls.append((self._rank, self._width))
                for g in self._graphs.values():
                    g.reset()
                self._graphs.clear()

        class _CyclicGraphRunner:
            def __init__(
                self,
                model_runner,
                *,
                attn_backend=None,
                speculative_num_steps=None,
                speculative_num_draft_tokens=None,
            ):
                rank = model_runner._test_rank
                width = int(speculative_num_draft_tokens)
                if rank == 1 and width == 4:
                    raise RuntimeError("rank 1 OOM during width=4 capture")
                self.attn_backend = attn_backend
                self.backend = _CyclicBackend(self, rank, width)
                runner_refs[(rank, width)] = weakref.ref(self)
                backend_refs[(rank, width)] = weakref.ref(self.backend)

        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            workers, _, attn_refs, _, _ = self._run_tp_adaptive_verify_init(
                candidate_widths=(4, 6, 8),
                world_size=2,
                has_target_graphs=True,
                runner_cls_override=_CyclicGraphRunner,
            )
            # Without running cyclic GC, dropped width=4 must have had backend
            # cleanup() + graph.reset() invoked AND its runner<->backend cycle
            # broken so runner, backend, and attn_backend are freed immediately.
            self.assertEqual(cleanup_calls, [(0, 4)])
            self.assertEqual(reset_calls, [(0, 4)])
            self.assertIsNone(runner_refs[(0, 4)]())
            self.assertIsNone(backend_refs[(0, 4)]())
            self.assertIsNone(attn_refs[(0, 4)]())
            # Kept width=6 stays live on both ranks.
            self.assertIsNotNone(runner_refs[(0, 6)]())
            self.assertIsNotNone(runner_refs[(1, 6)]())
            self.assertEqual(
                sorted(workers[0]._adaptive_verify_target_states.keys()), [6, 8]
            )
            self.assertEqual(
                sorted(workers[1]._adaptive_verify_target_states.keys()), [6, 8]
            )
        finally:
            if gc_was_enabled:
                gc.enable()
            gc.collect()

    def test_tp_sync_runtime_width_broadcast_prevents_lagged_event_divergence(self):
        worker_mod = self._import_worker_mod()

        class _ControllableEvent:
            def __init__(self, ready: bool):
                self._ready = ready

            def query(self) -> bool:
                return self._ready

            def record(self) -> None:
                pass

        workers = []
        for rank in range(2):
            _, w = self._make_minimal_worker(block_size=8)
            w._target_tp_rank = rank
            cfg = AdaptiveVerifyConfig(
                candidate_widths=(4, 6, 8),
                min_batch_size=2,
                sync_mode="lagged",
                ema_alpha=0.25,
                switch_hysteresis=0.02,
                log_interval=0,
            )
            w._adaptive_verify_config = cfg
            w._adaptive_verify_controller = DFlashAdaptiveVerifyController(
                block_size=8, config=cfg, log_rank=False
            )
            w._adaptive_verify_target_states = {
                4: ("a4", "g4"),
                6: ("a6", "g6"),
                8: ("a8", "g8"),
            }
            for _ in range(10):
                w._adaptive_verify_controller._update_ema_survival(
                    [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]
                )
            workers.append(w)

        batch = types.SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            hisparse_coordinator=None,
            sampling_info=types.SimpleNamespace(
                sampling_mask_batch_indices=None, watermark=None
            ),
        )
        # Use non-zero subgroup global ranks [2, 3] to also verify src=ranks[0].
        fake_cpu_group = object()
        tl = threading.local()

        def _fake_get_parallel():
            r = tl.rank
            return types.SimpleNamespace(
                tp_rank=r,
                tp_group=types.SimpleNamespace(
                    world_size=2,
                    rank_in_group=r,
                    ranks=[2, 3],
                    cpu_group=fake_cpu_group,
                ),
            )

        broadcast_srcs: list[int] = []
        slots: dict[int, torch.Tensor] = {}
        lock = threading.Lock()
        b1 = threading.Barrier(2, timeout=5.0)
        b2 = threading.Barrier(2, timeout=5.0)

        def _fake_broadcast(tensor, src=0, group=None):
            self.assertIs(group, fake_cpu_group)
            with lock:
                slots[tl.rank] = tensor
            if b1.wait() == 0:
                self.assertEqual(src, 2)
                broadcast_srcs.append(src)
                leader_val = slots[0].clone()
                for t in slots.values():
                    t.copy_(leader_val)
                slots.clear()
            b2.wait()

        low_surv = torch.tensor(
            [0.10, 0.01, 0.001, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32
        )
        chosen: dict[int, list[int]] = {0: [], 1: []}
        errors: list[BaseException | None] = [None, None]
        ema1_before = list(workers[1]._adaptive_verify_controller._ema_survival)

        def _run_rank(r: int):
            tl.rank = r
            try:
                for step in range(1, 9):
                    ctrl = workers[r]._adaptive_verify_controller
                    ctrl._lagged_cpu_buf = low_surv.clone()
                    ctrl._lagged_valid_len = 7
                    # Simulate rank-1 lagged D2H event skew on step 3.
                    ctrl._lagged_event = _ControllableEvent(not (r == 1 and step == 3))
                    width = workers[r]._select_adaptive_verify_width(batch=batch, bs=16)
                    chosen[r].append(width)
                    workers[r]._observe_adaptive_verify_accept_lens(
                        torch.tensor([0, 0, 0, 0], dtype=torch.int32),
                        verify_width=width,
                    )
            except BaseException as exc:  # pragma: no cover - re-raised below
                errors[r] = exc
                b1.abort()
                b2.abort()

        with (
            mock.patch.object(
                worker_mod, "get_parallel", side_effect=_fake_get_parallel
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(
                torch.distributed, "broadcast", side_effect=_fake_broadcast
            ),
        ):
            threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)
                self.assertFalse(thread.is_alive())

        for err in errors:
            if err is not None:
                raise err

        # Both ranks execute the exact same width schedule (shrinking 8 -> 4).
        self.assertEqual(chosen[0], chosen[1])
        self.assertIn(8, chosen[0])
        self.assertIn(4, chosen[0])
        self.assertEqual(len(broadcast_srcs), 8)
        # Only rank 0 drives controller state and observe_accept_lens; rank 1
        # never updates its controller or stages lagged observations.
        self.assertEqual(workers[0]._adaptive_verify_controller.step_count, 8)
        self.assertEqual(workers[1]._adaptive_verify_controller.step_count, 0)
        self.assertEqual(
            workers[1]._adaptive_verify_controller._ema_survival, ema1_before
        )
        self.assertNotEqual(
            workers[0]._adaptive_verify_controller._ema_survival, ema1_before
        )

        # Single-rank (tp_size == 1) skips broadcast completely.
        single_parallel = types.SimpleNamespace(
            tp_rank=0,
            tp_group=types.SimpleNamespace(
                world_size=1, rank_in_group=0, ranks=[0], cpu_group=fake_cpu_group
            ),
        )
        with (
            mock.patch.object(worker_mod, "get_parallel", return_value=single_parallel),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "broadcast") as mock_bcast,
        ):
            workers[0]._select_adaptive_verify_width(batch=batch, bs=16)
            mock_bcast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
