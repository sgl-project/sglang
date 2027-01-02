import tempfile
import unittest
from pathlib import Path

from sglang.benchmark.dspark_sps_profiler import build_table_from_summaries
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsCostTable,
    load_sps_table_from_path,
    profile_sps_table,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


def _make_table() -> SpsCostTable:
    return SpsCostTable(
        sample_batch_tokens=[8, 16, 32, 64],
        sample_steps_per_sec=[1000.0, 950.0, 500.0, 480.0],
        max_batch_tokens=128,
    )


class TestLoadSpsTableFromPath(CustomTestCase):
    def test_load_from_path_round_trips_table_and_lookup(self):
        table = _make_table()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sps.json"
            path.write_text(table.to_json(), encoding="utf-8")
            loaded = load_sps_table_from_path(str(path))
        self.assertEqual(loaded.sample_batch_tokens, table.sample_batch_tokens)
        self.assertEqual(loaded.sample_steps_per_sec, table.sample_steps_per_sec)
        self.assertEqual(loaded.max_batch_tokens, table.max_batch_tokens)
        for batch_tokens in (1, 8, 31, 64, 200):
            self.assertEqual(loaded.lookup(batch_tokens), table.lookup(batch_tokens))


class TestProfileSpsTable(CustomTestCase):
    def test_profile_sorts_out_of_order_probes(self):
        table = profile_sps_table(
            probes=[(32, 500.0), (8, 1000.0), (16, 950.0)],
        )
        self.assertEqual(table.sample_batch_tokens, [8, 16, 32])
        self.assertEqual(table.sample_steps_per_sec, [1000.0, 950.0, 500.0])

    def test_additive_fit_preserves_verify_cost_in_single_bin_sweep(self):
        """A small sweep still prices larger verify budgets higher."""
        # postprocess_round's M: nearly every (bs, frac) cell has its own.
        cells = [
            (bs, bs + int(frac * bs * 7)) for bs in (1, 2, 4) for frac in (0.25, 0.5, 1)
        ]
        summaries = [
            dict(
                batch_size_per_rank=bs,
                batch_tokens=batch_tokens,
                steps_per_sec=1 / (0.01 + 0.001 * bs + 0.0001 * batch_tokens),
            )
            for bs, batch_tokens in cells
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        for bs in (1, 2, 4):
            for budget in (1, 9, 18, 28):
                self.assertAlmostEqual(
                    table.step_time(num_reqs=bs, budget=budget),
                    0.01 + 0.001 * bs + 0.0001 * (bs + budget),
                )

    def test_additive_fit_keeps_one_bin_without_a_budget_sweep(self):
        """One M per batch size leaves the slope and the batch cost tied."""
        summaries = [
            dict(batch_size_per_rank=bs, batch_tokens=8 * bs, steps_per_sec=100 / bs)
            for bs in (1, 2, 3, 4)
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        self.assertEqual(table.m_probes, [0])

    def test_additive_fit_keeps_coarse_bins_for_wide_sweep(self):
        summaries = [
            dict(batch_size_per_rank=bs, batch_tokens=verify_tokens, steps_per_sec=100)
            for bs in (3, 4)
            for verify_tokens in (8, 16, 72, 80)
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        self.assertEqual(table.m_probes, [0, 64])


if __name__ == "__main__":
    unittest.main()
