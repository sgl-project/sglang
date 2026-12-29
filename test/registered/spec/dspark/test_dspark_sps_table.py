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

    def test_additive_fit_recovers_linear_verify_cost(self):
        """The sweep range must not change the price of a verify token."""

        def step_time(bs, batch_tokens):
            return 0.01 + 0.001 * bs + 0.0001 * batch_tokens

        for batch_sizes in ((1, 2, 4), (1, 2, 4, 6), (1, 2, 4, 8, 16, 32, 64, 128)):
            with self.subTest(batch_sizes=batch_sizes):
                # postprocess_round's M: nearly every (bs, frac) cell has its own.
                cells = [
                    (bs, bs + int(frac * bs * 7))
                    for bs in batch_sizes
                    for frac in (0.25, 0.5, 1)
                ]
                table = build_table_from_summaries(
                    summaries=[
                        dict(
                            batch_size_per_rank=bs,
                            batch_tokens=batch_tokens,
                            steps_per_sec=1 / step_time(bs, batch_tokens),
                        )
                        for bs, batch_tokens in cells
                    ],
                    max_batch_tokens=None,
                    offdiag=True,
                )
                for bs in batch_sizes:
                    for budget in (bs, 3 * bs, 7 * bs):
                        self.assertAlmostEqual(
                            table.step_time(num_reqs=bs, budget=budget),
                            step_time(bs, bs + budget),
                        )

    def test_additive_fit_follows_a_change_in_slope(self):
        """Filling probe gaps with a line must not flatten a measured bend."""

        def step_time(bs, batch_tokens):
            return 0.01 + 0.001 * bs + 0.0001 * max(batch_tokens, 256)

        table = build_table_from_summaries(
            summaries=[
                dict(
                    batch_size_per_rank=bs,
                    batch_tokens=batch_tokens,
                    steps_per_sec=1 / step_time(bs, batch_tokens),
                )
                for bs in (32, 64)
                for batch_tokens in range(64, 513, 32)
            ],
            max_batch_tokens=None,
            offdiag=True,
        )
        for batch_tokens in (64, 256, 512):
            self.assertAlmostEqual(
                table.step_time(num_reqs=64, budget=batch_tokens - 64),
                step_time(64, batch_tokens),
                delta=0.001,
            )

    def test_additive_fit_warns_without_a_budget_sweep(self):
        """One M per batch size leaves the verify and the batch cost tied."""
        for fracs, expect_warning in (((1,), True), ((0.5, 1), False)):
            summaries = [
                dict(
                    batch_size_per_rank=bs,
                    batch_tokens=bs + int(frac * bs * 7),
                    steps_per_sec=100 / bs,
                )
                for bs in (1, 2, 3, 4)
                for frac in fracs
            ]
            with (
                self.subTest(fracs=fracs),
                self.assertLogs(
                    "sglang.benchmark.dspark_sps_profiler", level="INFO"
                ) as logs,
            ):
                build_table_from_summaries(
                    summaries=summaries, max_batch_tokens=None, offdiag=True
                )
            warned = any(record.levelname == "WARNING" for record in logs.records)
            self.assertEqual(warned, expect_warning)


if __name__ == "__main__":
    unittest.main()
