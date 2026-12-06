"""Unit and integration tests for DFLASH training-free uniform adaptive verify widths."""

from __future__ import annotations

import contextlib
import random
import types
import unittest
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


if __name__ == "__main__":
    unittest.main()
