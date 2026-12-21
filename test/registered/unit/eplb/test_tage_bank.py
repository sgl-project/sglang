"""Unit tests for the token-clocked tagged-geometric multi-timescale bank."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_algorithms import deepseek
from sglang.srt.eplb.expert_distribution import _CircularBuffer
from sglang.srt.eplb.tage_bank import TageBankConfig, TokenClockedTageBank
from sglang.test.test_utils import CustomTestCase


class TestTokenClockedTageBank(CustomTestCase):
    def test_shapes_scale_conservation_and_eplb_compat(self):
        bank = TokenClockedTageBank()
        counts_3d = torch.randint(0, 20, (128, 4, 16), dtype=torch.int32)
        out_3d = bank.update(counts_3d)
        self.assertEqual(out_3d.shape, (1, 4, 16))
        self.assertEqual(out_3d.dtype, torch.float32)
        expected_layer_sums = counts_3d.float().sum(dim=(0, 2))
        self.assertTrue(
            torch.allclose(out_3d.sum(dim=(0, 2)), expected_layer_sums, rtol=1e-4)
        )

        # Compatible with aggregate-count deepseek placement solver
        p2l_ds, _, _ = deepseek.rebalance_experts(
            weight=out_3d.sum(dim=0),
            num_replicas=20,
            num_groups=4,
            num_nodes=1,
            num_gpus=4,
            enable_hierarchical=False,
        )
        self.assertEqual(p2l_ds.shape, (4, 20))

        # 2D input preserves 2D shape
        bank_2d = TokenClockedTageBank()
        counts_2d = counts_3d.sum(dim=0)
        out_2d = bank_2d.update(counts_2d)
        self.assertEqual(out_2d.shape, (4, 16))
        self.assertTrue(
            torch.allclose(out_2d.sum(dim=1), expected_layer_sums, rtol=1e-4)
        )

    def test_stationary_noise_prefers_long_horizon_and_reduces_variance(self):
        gen = torch.Generator().manual_seed(2026)
        num_experts = 32
        logits = torch.linspace(2.5, -1.5, num_experts)
        true_prob = torch.softmax(logits, dim=0)

        bank = TokenClockedTageBank()
        tage_tv = 0.0
        raw_tv = 0.0
        eval_windows = 8
        for w in range(12):
            # 128 passes, noisy 32 expert picks per pass
            picks = torch.multinomial(
                true_prob.expand(128, -1),
                num_samples=32,
                replacement=True,
                generator=gen,
            )
            win = torch.zeros((128, 1, num_experts), dtype=torch.int32)
            win[:, 0, :].scatter_add_(
                1, picks, torch.ones_like(picks, dtype=torch.int32)
            )
            out = bank.update(win)
            if w >= 4:
                pred_p = out[0, 0] / out[0, 0].sum()
                raw_p = win[:, 0].float().sum(dim=0)
                raw_p = raw_p / raw_p.sum()
                tage_tv += 0.5 * float((pred_p - true_prob).abs().sum())
                raw_tv += 0.5 * float((raw_p - true_prob).abs().sum())

        self.assertLess(tage_tv / eval_windows, raw_tv / eval_windows * 0.65)
        weights = bank.last_weights
        self.assertIsNotNone(weights)
        # Longer horizons (k >= 2) must exceed the static prior share (0.6692)
        prior = 1.0 + bank.config.long_horizon_tiebreak * torch.arange(
            bank.config.num_tables, dtype=torch.float64
        )
        prior_long_share = float((prior[2:].sum() / prior.sum()).item())
        self.assertGreater(float(weights[0, 2:].sum()), prior_long_share + 0.05)

    def test_mid_window_regime_shift_flips_to_short_horizon(self):
        num_experts = 16
        dist_a = torch.zeros(num_experts)
        dist_a[:4] = 0.25
        dist_b = torch.zeros(num_experts)
        dist_b[12:] = 0.25

        bank = TokenClockedTageBank()
        # Establish steady regime A over 4 windows
        steady_a = (dist_a.view(1, 1, -1) * 400.0).expand(128, 1, -1).clone()
        for _ in range(4):
            bank.update(steady_a)

        # Window 5 shifts abruptly from A -> B halfway through (at step 64 of 128)
        mixed = steady_a.clone()
        mixed[64:, 0, :] = dist_b * 400.0
        out = bank.update(mixed)
        pred_p = out[0, 0] / out[0, 0].sum()
        flat_p = mixed[:, 0, :].sum(dim=0)
        flat_p = flat_p / flat_p.sum()

        tv_tage = 0.5 * float((pred_p - dist_b).abs().sum())
        tv_flat = 0.5 * float((flat_p - dist_b).abs().sum())
        self.assertLess(tv_tage, 0.15)
        self.assertLess(tv_tage, tv_flat * 0.35)
        # Short table k=0 must dominate long table k=3 right after the shift
        self.assertGreater(
            float(bank.last_weights[0, 0]), float(bank.last_weights[0, -1])
        )

    def test_prefill_volume_hijack_and_idle_trickle_immunity(self):
        num_experts = 16
        prefill_dist = torch.zeros(num_experts)
        prefill_dist[:2] = 0.5
        decode_dist = torch.zeros(num_experts)
        decode_dist[8:10] = 0.5

        bank = TokenClockedTageBank()
        # Massive 100x prefill window (100,000 tokens/step)
        prefill_win = (prefill_dist.view(1, 1, -1) * 100_000.0).expand(128, 1, -1)
        naive_ewma = prefill_win.sum(dim=0).clone()
        bank.update(prefill_win)

        # Normal decode window (1,000 tokens/step = 100x smaller volume!)
        decode_win = (decode_dist.view(1, 1, -1) * 1_000.0).expand(128, 1, -1)
        naive_ewma = 0.75 * naive_ewma + 0.25 * decode_win.sum(dim=0)
        tage_out = bank.update(decode_win)

        tage_p = tage_out[0, 0] / tage_out[0, 0].sum()
        naive_p = naive_ewma[0] / naive_ewma[0].sum()

        # Naive count-EWMA is >99% stuck on prefill; TageBank already tracks decode
        self.assertGreater(0.5 * float((naive_p - decode_dist).abs().sum()), 0.95)
        self.assertLess(0.5 * float((tage_p - decode_dist).abs().sum()), 0.05)

        # Now feed a sparse idle noisy trickle (only 1 pick per 16-step mini-epoch): TageBank stays anchored
        bogus = torch.zeros((128, 1, num_experts))
        bogus[::16, 0, 15] = 1.0
        after_idle = bank.update(bogus)
        after_idle_p = after_idle[0, 0] / after_idle[0, 0].sum()
        self.assertLess(float(after_idle_p[15]), 0.12)

    def test_transient_burst_preserves_long_horizon_memory(self):
        num_experts = 8
        base = torch.tensor([0.45, 0.45, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01])
        burst = torch.tensor([0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.45, 0.45])

        bank = TokenClockedTageBank()
        base_win = (base.view(1, 1, -1) * 500.0).expand(128, 1, -1)
        for _ in range(6):
            bank.update(base_win)

        # Brief 2-mini-epoch burst at end of a window
        transient = base_win.clone()
        transient[96:, 0, :] = burst * 500.0
        bank.update(transient)

        # Long table (k=-1) still remembers the baseline distribution
        long_table_pred = bank._num[-1, 0] / bank._den[-1, 0]
        self.assertLess(
            0.5 * float((long_table_pred - base.double()).abs().sum()), 0.08
        )

        # Upon returning to base_win, TageBank snaps right back to base
        recovered = bank.update(base_win)
        rec_p = recovered[0, 0] / recovered[0, 0].sum()
        self.assertLess(0.5 * float((rec_p - base).abs().sum()), 0.05)

    def test_circular_buffer_chronological_unroll_and_reset(self):
        buf = _CircularBuffer((1, 2), buffer_size=4, dtype=torch.int32, device="cpu")
        for step in range(1, 7):  # 6 steps -> wraps around with _curr_index == 2
            buf.append(torch.tensor([[step, step * 10]], dtype=torch.int32))

        ordered = buf.get_all(chronological=True)
        self.assertEqual(ordered[:, 0, 0].tolist(), [3, 4, 5, 6])

        buf.reset()
        self.assertEqual(buf._curr_index, 0)
        self.assertEqual(buf._count, 0)
        buf.append(torch.tensor([[9, 90]], dtype=torch.int32))
        buf.append(torch.tensor([[10, 100]], dtype=torch.int32))
        partial = buf.get_all(chronological=True)
        self.assertEqual(partial[:, 0, 0].tolist(), [9, 10, 0, 0])

    def test_eplb_manager_updates_tage_even_when_rebalance_skipped(self):
        from sglang.srt.eplb.eplb_manager import EPLBManager

        fake_moe = SimpleNamespace(
            eplb_rebalance_layers_per_chunk=2,
            eplb_rebalance_num_iterations=16,
            expert_distribution_recorder_buffer_size=16,
            eplb_algorithm="auto",
        )
        fake_exec = SimpleNamespace(moe=fake_moe)
        counts = torch.ones((16, 2, 8), dtype=torch.int32)
        fake_recorder = MagicMock()
        fake_recorder.recording = True
        fake_recorder.dump_record.return_value = {
            "logical_count": counts,
            "average_utilization_rate_over_window": 0.99,
        }
        with (
            envs.SGLANG_EPLB_TAGE_BANK.override(True),
            patch("sglang.srt.eplb.eplb_manager.get_exec", return_value=fake_exec),
            patch(
                "sglang.srt.eplb.eplb_manager.get_global_expert_distribution_recorder",
                return_value=fake_recorder,
            ),
        ):
            mgr = EPLBManager(
                model_config=MagicMock(),
                get_model=MagicMock(),
                get_expert_location_updater=MagicMock(),
                get_expert_backup_client=MagicMock(),
                get_weight_updater=MagicMock(),
            )
            with (
                patch.object(mgr, "_check_rebalance_needed", return_value=False),
                patch.object(mgr, "_compute_expert_location_metadata") as compute_meta,
            ):
                list(mgr.rebalance())
                compute_meta.assert_not_called()
                self.assertIsNotNone(mgr._tage_bank.last_weights)
                self.assertEqual(mgr._tage_bank.last_weights.shape, (2, 5))

            mgr.disable_rebalance("pause")
            self.assertIsNone(mgr._tage_bank.last_weights)
            mgr.enable_rebalance()
            self.assertIsNone(mgr._tage_bank.last_weights)

    def test_volume_divisor_replication_invariance(self):
        gen = torch.Generator().manual_seed(59579)
        w1 = torch.randint(0, 6, (128, 3, 24), dtype=torch.int32, generator=gen)
        w2 = torch.randint(0, 3, (128, 3, 24), dtype=torch.int32, generator=gen)

        bank_ref = TokenClockedTageBank()
        bank_rep = TokenClockedTageBank()
        for win in (w1, w2):
            out_ref = bank_ref.update(win, volume_divisor=1.0)
            out_rep = bank_rep.update(win * 8, volume_divisor=8.0)

        self.assertTrue(
            torch.allclose(bank_ref.last_weights, bank_rep.last_weights, atol=1e-12)
        )
        self.assertTrue(
            torch.allclose(bank_ref.last_avg_loss, bank_rep.last_avg_loss, atol=1e-12)
        )
        # Output simplex is invariant while raw total scale is conserved (8x)
        self.assertTrue(torch.allclose(out_rep, out_ref * 8.0, rtol=1e-5, atol=1e-5))
        with self.assertRaises(ValueError):
            bank_ref.update(w1, volume_divisor=0.0)

    def test_eplb_manager_guards_deepseek_vec_and_resets_on_generator_reset(self):
        from sglang.srt.eplb.eplb_manager import EPLBManager

        fake_moe = SimpleNamespace(
            eplb_rebalance_layers_per_chunk=2,
            eplb_rebalance_num_iterations=16,
            expert_distribution_recorder_buffer_size=16,
            eplb_algorithm="deepseek_vec",
            expert_distribution_recorder_mode="stat",
            moe_a2a_backend="none",
        )
        fake_exec = SimpleNamespace(moe=fake_moe)
        fake_parallel = SimpleNamespace(tp_size=8)
        counts = torch.ones((16, 2, 8), dtype=torch.int32)
        fake_recorder = MagicMock()
        fake_recorder.recording = True
        fake_recorder.dump_record.return_value = {
            "logical_count": counts,
            "average_utilization_rate_over_window": 0.5,
        }
        with (
            envs.SGLANG_EPLB_TAGE_BANK.override(True),
            patch("sglang.srt.eplb.eplb_manager.get_exec", return_value=fake_exec),
            patch(
                "sglang.srt.eplb.eplb_manager.get_parallel", return_value=fake_parallel
            ),
            patch(
                "sglang.srt.eplb.eplb_manager.get_global_expert_distribution_recorder",
                return_value=fake_recorder,
            ),
            patch(
                "sglang.srt.layers.moe.utils.is_moe_input_scattered_across_dp_ranks",
                return_value=False,
            ),
        ):
            mgr = EPLBManager(
                model_config=MagicMock(),
                get_model=MagicMock(),
                get_expert_location_updater=MagicMock(),
                get_expert_backup_client=MagicMock(),
                get_weight_updater=MagicMock(),
            )
            # deepseek_vec must bypass TageBank and keep raw (16, 2, 8) per-step counts
            with (
                patch.object(mgr, "_check_rebalance_needed", return_value=False),
            ):
                list(mgr.rebalance())
                self.assertIsNone(mgr._tage_bank.last_weights)

            # Switch to aggregate-count solver: TageBank activates with volume_divisor=8.0
            fake_moe.eplb_algorithm = "deepseek_hierarchical"
            with (
                patch.object(mgr, "_check_rebalance_needed", return_value=False),
                patch.object(
                    mgr._tage_bank, "update", wraps=mgr._tage_bank.update
                ) as spy_update,
            ):
                list(mgr.rebalance())
                spy_update.assert_called_once()
                self.assertEqual(spy_update.call_args.kwargs["volume_divisor"], 8.0)
                self.assertIsNotNone(mgr._tage_bank.last_weights)

            # Direct reset_generator() (Elastic EP rejoin/recovery) must reset bank
            mgr.reset_generator()
            self.assertIsNone(mgr._tage_bank.last_weights)

    def test_empty_window_shape_change_and_invalid_config(self):
        bank = TokenClockedTageBank()
        zeros = torch.zeros((16, 2, 8), dtype=torch.int32)
        # Uninitialized all-zero window returns input untouched
        self.assertIs(bank.update(zeros), zeros)

        non_zero = torch.ones((16, 2, 8), dtype=torch.int32)
        bank.update(non_zero)
        # Subsequent all-zero window preserves learned uniform distribution
        fallback = bank.update(zeros)
        self.assertEqual(fallback.shape, (1, 2, 8))
        self.assertGreater(float(fallback.sum()), 0.0)

        # Shape change resets state cleanly
        reshaped = torch.ones((16, 3, 12), dtype=torch.int32)
        out_reshaped = bank.update(reshaped)
        self.assertEqual(out_reshaped.shape, (1, 3, 12))

        with self.assertRaises(ValueError):
            TageBankConfig(num_tables=0)
        with self.assertRaises(ValueError):
            TageBankConfig(base_halflife=0.0)
        with self.assertRaises(ValueError):
            bank.update(torch.ones((2, 2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
