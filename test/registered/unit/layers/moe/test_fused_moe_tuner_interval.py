"""Unit tests for interval-aware candidate selection in the fused MoE Triton tuner (#50761)."""

import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede imports that touch sgl_kernel

_TUNER_DIR = str(
    Path(__file__).resolve().parents[5] / "benchmark" / "kernels" / "fused_moe_triton"
)
if _TUNER_DIR not in sys.path:
    sys.path.insert(0, _TUNER_DIR)

from common_utils import (
    get_default_batch_sizes,
    get_interval_validation_points,
    get_key_served_interval,
    select_best_config_over_interval,
    validate_interval_candidates,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cfg(block_m: int, block_n: int = 64, num_warps: int = 4):
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 32,
        "num_warps": num_warps,
        "num_stages": 4,
    }


class TestFusedMoeTunerInterval(CustomTestCase):
    def test_served_interval_matches_runtime_nearest_key_lookup(self):
        keys = get_default_batch_sizes()
        intervals = {k: get_key_served_interval(k, keys) for k in keys}

        # Every integer batch size M in [1, max(keys)] must land in the exact key
        # chosen by `try_get_optimal_moe_config`: min(keys, key=lambda x: abs(x - M)).
        for m in range(1, max(keys) + 1):
            runtime_key = min(keys, key=lambda x: abs(x - m))
            matched = [k for k, (lo, hi) in intervals.items() if lo <= m <= hi]
            self.assertEqual(
                matched,
                [runtime_key],
                f"M={m}: runtime selects key {runtime_key}, intervals matched {matched}",
            )

    def test_default_validation_points_cover_known_regression_midpoints(self):
        keys = get_default_batch_sizes()
        # Midpoints reported in #50761 where key-only tuning regressed.
        self.assertIn(6, get_interval_validation_points(4, keys))
        self.assertIn(12, get_interval_validation_points(8, keys))
        self.assertIn(20, get_interval_validation_points(16, keys))
        self.assertIn(56, get_interval_validation_points(48, keys))
        self.assertIn(384, get_interval_validation_points(256, keys))

        # Key itself is always first so callers can reuse Stage-1 timing.
        for k in keys:
            pts = get_interval_validation_points(k, keys)
            self.assertEqual(pts[0], k)
            self.assertEqual(len(pts), len(set(pts)))

    def test_single_key_and_unsorted_keys(self):
        self.assertEqual(get_key_served_interval(16, [16]), (1, 16))
        self.assertEqual(get_interval_validation_points(16, [16]), [16, 1])
        self.assertEqual(
            get_key_served_interval(16, [24, 8, 16, 16]),
            (13, 20),
        )

    def test_minimax_prevents_midpoint_regression_from_key_only_pick(self):
        # Reproduces the #50761 M=16 / M=20 failure mode:
        # cfg_a wins M=16 by 3.5%, but regresses by +21% at M=20 (e.g. BLOCK_SIZE_M=16
        # spilling into a second M tile once M exceeds 16).
        cfg_a = _cfg(block_m=16)
        cfg_b = _cfg(block_m=32)
        candidates = [
            (cfg_a, {13: 98.0, 16: 100.0, 20: 145.2}),
            (cfg_b, {13: 101.0, 16: 103.5, 20: 120.0}),
        ]

        winner, summary = select_best_config_over_interval(
            candidates, key=16, objective="minimax"
        )
        self.assertEqual(winner, cfg_b)
        self.assertTrue(summary["changed"])
        self.assertEqual(summary["key_only_config"], cfg_a)
        self.assertAlmostEqual(summary["key_only_ratios"][20], 145.2 / 120.0, places=5)
        self.assertAlmostEqual(summary["winner_max_ratio"], 103.5 / 100.0, places=5)

    def test_geomean_vs_minimax_objectives(self):
        # cfg_a is best on 2 points and +10% slower on 1 point;
        # cfg_b is +4% slower on all 3 points (lower worst-case, higher geomean).
        cfg_a = _cfg(block_m=16)
        cfg_b = _cfg(block_m=32)
        candidates = [
            (cfg_a, {13: 100.0, 16: 100.0, 20: 110.0}),
            (cfg_b, {13: 104.0, 16: 104.0, 20: 100.0}),
        ]

        win_minimax, _ = select_best_config_over_interval(
            candidates, key=16, objective="minimax"
        )
        win_geomean, _ = select_best_config_over_interval(
            candidates, key=16, objective="geomean"
        )
        # cfg_a geomean = (1.0 * 1.0 * 1.1)^(1/3) = 1.0323 < cfg_b geomean = (1.04 * 1.04 * 1.0)^(1/3) = 1.0265
        # Verify exact comparison: 1.04^2 = 1.0816 < 1.10, so cfg_b wins BOTH here!
        self.assertEqual(win_minimax, cfg_b)
        self.assertEqual(win_geomean, cfg_b)

        # Now make cfg_a only +7% at M=20 -> 1.07 < 1.04^2 = 1.0816, so geomean picks cfg_a while minimax picks cfg_b.
        candidates_split = [
            (cfg_a, {13: 100.0, 16: 100.0, 20: 107.0}),
            (cfg_b, {13: 104.0, 16: 104.0, 20: 100.0}),
        ]
        win_mm, _ = select_best_config_over_interval(
            candidates_split, key=16, objective="minimax"
        )
        win_gm, _ = select_best_config_over_interval(
            candidates_split, key=16, objective="geomean"
        )
        self.assertEqual(win_mm, cfg_b)
        self.assertEqual(win_gm, cfg_a)

    def test_ignores_incomplete_candidates_and_rejects_empty(self):
        cfg_ok = _cfg(block_m=32)
        cfg_bad = _cfg(block_m=16)
        winner, _ = select_best_config_over_interval(
            [
                (cfg_ok, {16: 100.0, 20: 110.0}),
                (cfg_bad, {16: 90.0}),  # missing M=20
            ],
            key=16,
            objective="minimax",
        )
        self.assertEqual(winner, cfg_ok)

        with self.assertRaises(ValueError):
            select_best_config_over_interval([], key=16)

    def test_validate_interval_candidates_retries_beyond_top_k_when_finalists_fail(
        self,
    ):
        # Top-2 finalists pass at key=16, fail at boundary M=20; candidates #3 and #4
        # survive boundary validation and should be recovered via overflow retry.
        cfg1 = {**_cfg(block_m=16), "num_stages": 5}
        cfg2 = {**_cfg(block_m=16), "num_stages": 4}
        cfg3 = {**_cfg(block_m=32), "num_stages": 3}
        cfg4 = {**_cfg(block_m=32), "num_stages": 2}
        cfg5 = {**_cfg(block_m=64), "num_stages": 2}

        ranked = [
            (cfg1, {16: 90.0}),
            (cfg2, {16: 95.0}),
            (cfg3, {16: 105.0}),
            (cfg4, {16: 110.0}),
            (cfg5, {16: 115.0}),
        ]

        def fake_bench(cfg, m):
            if cfg["BLOCK_SIZE_M"] == 16 and m == 20:
                raise RuntimeError("OutOfResources at boundary M=20")
            return 100.0 + cfg["num_stages"] * 5.0

        validated, num_tried, retried = validate_interval_candidates(
            ranked,
            probe_points=[16, 20, 13],
            benchmark_fn=fake_bench,
            top_k=2,
        )
        self.assertTrue(retried)
        # Stopped once top_k=2 valid overflow candidates (cfg3, cfg4) were found.
        self.assertEqual(num_tried, 4)
        self.assertEqual([cfg for cfg, _ in validated], [cfg3, cfg4])

        winner, _ = select_best_config_over_interval(
            validated, key=16, objective="minimax"
        )
        self.assertIn(winner, (cfg3, cfg4))

    def test_validate_interval_candidates_returns_empty_when_all_fail_boundary(self):
        # If every candidate fails at an interval boundary, validation must return []
        # so the caller leaves the interval untuned instead of saving a failed winner.
        cfg1 = _cfg(block_m=16)
        cfg2 = _cfg(block_m=32)
        cfg_existing = _cfg(block_m=64)

        def always_fail_boundary(cfg, m):
            if m == 20:
                raise RuntimeError("boundary OOM")
            return 100.0

        validated, num_tried, retried = validate_interval_candidates(
            [(cfg1, {16: 90.0}), (cfg2, {16: 95.0})],
            probe_points=[16, 20],
            benchmark_fn=always_fail_boundary,
            top_k=1,
            extra_candidates=[(cfg_existing, {})],
        )
        self.assertTrue(retried)
        self.assertEqual(num_tried, 3)
        self.assertEqual(validated, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
