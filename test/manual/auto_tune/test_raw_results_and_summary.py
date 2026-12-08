"""Tests of the raw-results layout and the summary of the all-reduce timed benchmark. CPU only, needs pandas:

    cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_raw_results_and_summary.py' -v
"""

import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from sglang.auto_tune.raw_results import COLUMNS, RawResults
from sglang.auto_tune.summarize_allreduce import Summary, main

CLASS_A = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
CLASS_B = "sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce"


def raw(size, per_iteration_us, calls=1):
    """The iterations frame of a run. ``per_iteration_us[it][rank]`` is the microseconds per call of that rank."""
    rows = []
    for it, per_rank in enumerate(per_iteration_us):
        for rank, us in enumerate(per_rank):
            t0 = 1000.0 + it
            rows.append({"it": it, "rank": rank, "size": size, "t0": t0, "t1": t0 + us * calls / 1e6, "calls": calls})
    return pd.DataFrame(rows, columns=list(COLUMNS))


class RawResultsTest(unittest.TestCase):
    def test_write_puts_the_csv_in_a_backend_and_mode_directory_named_by_backend_and_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            stamp = time.mktime((2026, 12, 8, 13, 5, 9, 0, 0, -1))
            path = RawResults.write(raw(1024, [[5.0, 6.0]]), tmp, CLASS_A, "graph", now=stamp)
            self.assertEqual(path, Path(tmp, f"{CLASS_A}_graph", f"{CLASS_A}_20261208T130509.csv"))
            frame = pd.read_csv(path)
            self.assertEqual(list(frame.columns), ["it", "rank", "size", "t0", "t1", "calls"])
            self.assertEqual(len(frame), 2)

    def test_a_second_run_adds_a_file_to_the_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_100)
            self.assertEqual(len(list(Path(tmp, f"{CLASS_A}_eager").glob("*.csv"))), 2)

    def test_a_run_in_the_same_second_does_not_overwrite_the_file_of_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            with self.assertRaises(FileExistsError):
                RawResults.write(raw(1024, [[6.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)

    def test_names_that_cannot_be_a_directory_and_unknown_modes_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backend, mode in (("a/b", "eager"), ("", "eager"), ("a b", "eager"), (CLASS_A, "fast")):
                with self.assertRaises(ValueError):
                    RawResults.write(raw(1024, [[5.0]]), tmp, backend, mode)

    def test_a_frame_without_the_columns_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            RawResults.write(pd.DataFrame({"it": [0]}), tmp, CLASS_A, "eager")

    def test_read_takes_the_raw_dir_or_one_backend_directory_and_skips_other_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[7.0]]), tmp, CLASS_B, "graph", now=1_800_000_000)
            Path(tmp, "notes").mkdir()
            Path(tmp, "notes", "x.csv").write_text("a\n1\n")
            Path(tmp, "elsewhere_fast").mkdir()
            Path(tmp, "elsewhere_fast", "x.csv").write_text("a\n1\n")
            found = sorted((backend, mode) for backend, mode, _, _ in RawResults.read([tmp]))
            self.assertEqual(found, [(CLASS_A, "eager"), (CLASS_B, "graph")])
            one = [(b, m) for b, m, _, _ in RawResults.read([Path(tmp, f"{CLASS_A}_eager")])]
            self.assertEqual(one, [(CLASS_A, "eager")])


class SummaryTest(unittest.TestCase):
    def test_per_iteration_is_the_slowest_rank_in_microseconds_per_call(self):
        frame = raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]])
        result = Summary.per_iteration(frame)
        self.assertEqual(list(result["it"]), [0, 1, 2])
        self.assertEqual([round(v, 6) for v in result["duration"]], [12.0, 20.0, 30.0])

    def test_graph_replays_are_divided_by_the_calls_in_the_graph(self):
        frame = raw(1024, [[40.0, 50.0], [60.0, 10.0]], calls=10)  # the frame holds the time of 10 calls per replay
        self.assertEqual([round(v, 6) for v in Summary.per_iteration(frame)["duration"]], [50.0, 60.0])

    def test_timing_is_the_median_over_iterations_of_the_slowest_rank_and_runs_are_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[14.0, 1.0], [15.0, 2.0], [16.0, 3.0]]), tmp, CLASS_A, "eager", now=1_800_000_100)
            summary = Summary.summaries([tmp])["eager"]
            (row,) = summary.to_dict("records")
            # slowest rank per iteration: 12, 20, 30 and 14, 15, 16 -> six values, median (15 + 16) / 2
            self.assertEqual(row["backend"], CLASS_A)
            self.assertEqual(row["size"], 1024)
            self.assertAlmostEqual(row["timing"], 15.5, places=5)
            self.assertAlmostEqual(row["p90"], 25.0, places=5)  # between 20 and 30
            self.assertEqual(row["runs"], 2)
            self.assertEqual(list(summary.columns), ["backend", "size", "timing", "p90", "runs"])

    def test_modes_stay_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[10.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[3.0]]), tmp, CLASS_A, "graph", now=1_800_000_000)
            summaries = Summary.summaries([tmp])
            self.assertEqual(sorted(summaries), ["eager", "graph"])
            self.assertAlmostEqual(summaries["eager"].loc[0, "timing"], 10.0, places=5)
            self.assertAlmostEqual(summaries["graph"].loc[0, "timing"], 3.0, places=5)

    def test_champion_and_runner_up_per_size_with_a_backend_that_skipped_a_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(pd.concat([raw(1024, [[10.0]] * 3), raw(2048, [[30.0]] * 3)], ignore_index=True), tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(pd.concat([raw(1024, [[20.0]] * 3), raw(2048, [[25.0]] * 3)], ignore_index=True), tmp, CLASS_B, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[15.0]] * 3), tmp, "other.Comm", "eager", now=1_800_000_000)  # skipped 2048
            champions = Summary.champions(Summary.summaries([tmp])["eager"]).set_index("size")
            self.assertEqual(list(Summary.champions(Summary.summaries([tmp])["eager"]).columns),
                             ["size", "champion", "timing_champion", "runner_up", "timing_runner_up"])
            self.assertEqual(champions.loc[1024, "champion"], CLASS_A)
            self.assertEqual(champions.loc[1024, "runner_up"], "other.Comm")
            self.assertAlmostEqual(champions.loc[1024, "timing_runner_up"], 15.0, places=5)
            self.assertEqual(champions.loc[2048, "champion"], CLASS_B)  # 25 < 30
            self.assertEqual(champions.loc[2048, "runner_up"], CLASS_A)

    def test_a_size_with_one_backend_has_no_runner_up_and_ties_go_to_the_smaller_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(raw(1024, [[10.0]]), tmp, "b.Comm", "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[10.0]]), tmp, "a.Comm", "eager", now=1_800_000_000)
            RawResults.write(raw(4096, [[7.0]]), tmp, "b.Comm", "eager", now=1_800_000_100)
            champions = Summary.champions(Summary.summaries([tmp])["eager"]).set_index("size")
            self.assertEqual(champions.loc[1024, "champion"], "a.Comm")
            self.assertEqual(champions.loc[1024, "runner_up"], "b.Comm")
            self.assertEqual(champions.loc[4096, "champion"], "b.Comm")
            self.assertTrue(pd.isna(champions.loc[4096, "runner_up"]))
            self.assertTrue(pd.isna(champions.loc[4096, "timing_runner_up"]))

    def test_main_writes_both_csv_files_per_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out = Path(tmp, "raw"), Path(tmp, "out")
            RawResults.write(raw(1024, [[10.0]]), raw_dir, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(raw(1024, [[3.0]]), raw_dir, CLASS_A, "graph", now=1_800_000_000)
            main([str(raw_dir), "--output-dir", str(out)])
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["champions_eager.csv", "champions_graph.csv", "summary_eager.csv", "summary_graph.csv"],
            )
            self.assertEqual(list(pd.read_csv(out / "champions_graph.csv").columns),
                             ["size", "champion", "timing_champion", "runner_up", "timing_runner_up"])

    def test_main_stops_when_there_is_nothing_to_summarize(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            main([tmp])


if __name__ == "__main__":
    unittest.main()
