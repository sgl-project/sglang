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


class TestSpsProfilerFit(CustomTestCase):
    def test_diagonal_probes_price_partial_verify_blocks(self):
        summaries = [
            dict(batch_size_per_rank=bs, batch_tokens=bs * 8, steps_per_sec=sps)
            for bs, sps in [(4, 60), (1, 100), (2, 90), (2, 80)]
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=False
        )
        self.assertEqual(table.max_batch_tokens, 32)
        # The sweep skipped bs=3. Don't charge its entire interval at bs=4.
        for m, sps in [
            (1, 100),
            (8, 100),
            (9, 85),
            (15, 85),
            (16, 85),
            (24, 85),
            (25, 60),
            (32, 60),
        ]:
            self.assertEqual(table.lookup(m), sps)

    def test_small_off_diagonal_sweep(self):
        summaries = [
            dict(
                batch_size_per_rank=bs,
                batch_tokens=m,
                steps_per_sec=1 / (0.01 + 0.001 * bs + 0.0001 * m),
            )
            for bs in (3, 4)
            for m in (8, 16, 24)
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        self.assertEqual(table.m_probes, [8, 16, 24])
        self.assertAlmostEqual(table.step_time(num_reqs=4, budget=12), 0.0156)

    def test_off_diagonal_preserves_existing_bins(self):
        for lengths, expected in [((8, 8), [0]), ((8, 72), [0, 64])]:
            with self.subTest(lengths=lengths):
                table = build_table_from_summaries(
                    summaries=[
                        dict(batch_size_per_rank=bs, batch_tokens=m, steps_per_sec=100)
                        for bs in (2, 4)
                        for m in lengths
                    ],
                    max_batch_tokens=None,
                    offdiag=True,
                )
                self.assertEqual(table.m_probes, expected)


if __name__ == "__main__":
    unittest.main()
