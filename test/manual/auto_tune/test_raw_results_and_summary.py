"""Tests of the raw-results layout and the summary of the all-reduce timed benchmark. CPU only, needs pandas:

cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_raw_results_and_summary.py' -v
"""

import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from sglang.auto_tune.raw_results import COLUMNS, RawResults
from sglang.auto_tune.run_meta import RunMeta
from sglang.auto_tune.summarize_allreduce import Summary, main

CLASS_A = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
CLASS_B = (
    "sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce"
)
META = {
    "tp_size": "8",
    "gfx": "gfx950",
    "partition": "SPX",
    "aiter_pin": "90596736",
    "qr_quant": "FP",
    "qr_cast_bf16_to_fp16": "1",
    "fly_algorithm": "mesh",
}


def raw(
    size, per_iteration_us, calls=1, rel_l2=0.003, arrival_skew_us=0.0, dev_us=None
):
    """The iterations frame of a run. ``per_iteration_us[it][rank]`` is the microseconds per call from the common
    start to the end of that rank. Rank r arrives ``r * arrival_skew_us`` late and ends with the others.
    ``dev_us`` is the device time of every call; without it the run has no device pass."""
    rows = []
    for it, per_rank in enumerate(per_iteration_us):
        for rank, us in enumerate(per_rank):
            t0 = 1000.0 + it + rank * arrival_skew_us / 1e6
            t1 = 1000.0 + it + us * calls / 1e6
            rows.append(
                {"it": it, "rank": rank, "size": size, "t0": t0, "t1": t1, "calls": calls,
                 "dev_us": None if dev_us is None else dev_us * calls, "rel_l2": rel_l2, "max_abs": 0.1}
            )  # fmt: skip
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "timestamp"])


def flat(size, us, iterations=3, **kwargs):
    return raw(size, [[us]] * iterations, **kwargs)


class RawResultsTest(unittest.TestCase):
    def test_write_puts_the_csv_in_a_backend_and_mode_directory_named_by_backend_and_timestamp(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            stamp = time.mktime((2026, 12, 8, 13, 5, 9, 0, 0, -1))
            path = RawResults.write(
                raw(1024, [[5.0, 6.0]]), tmp, CLASS_A, "graph", now=stamp
            )
            self.assertEqual(
                path, Path(tmp, f"{CLASS_A}_graph", f"{CLASS_A}_20261208T130509.csv")
            )
            frame = pd.read_csv(path)
            self.assertEqual(list(frame.columns), list(COLUMNS))
            self.assertEqual(len(frame), 2)

    def test_a_second_run_adds_a_file_to_the_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(
                raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_100
            )
            self.assertEqual(len(list(Path(tmp, f"{CLASS_A}_eager").glob("*.csv"))), 2)

    def test_a_run_in_the_same_second_does_not_overwrite_the_file_of_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            with self.assertRaises(FileExistsError):
                RawResults.write(
                    raw(1024, [[6.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
                )

    def test_names_that_cannot_be_a_directory_and_unknown_modes_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backend, mode in (
                ("a/b", "eager"),
                ("", "eager"),
                ("a b", "eager"),
                (CLASS_A, "fast"),
            ):
                with self.assertRaises(ValueError):
                    RawResults.write(raw(1024, [[5.0]]), tmp, backend, mode)

    def test_a_frame_without_the_columns_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            RawResults.write(pd.DataFrame({"it": [0]}), tmp, CLASS_A, "eager")

    def test_write_stamps_every_row_when_the_frame_has_no_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = time.mktime((2026, 12, 8, 13, 5, 9, 0, 0, -1)) + 0.25
            frame = pd.read_csv(
                RawResults.write(
                    raw(1024, [[5.0, 6.0]]), tmp, CLASS_A, "eager", now=now
                )
            )
            self.assertEqual(list(frame["timestamp"]), ["2026-12-08T13:05:09.250"] * 2)

    def test_write_keeps_the_timestamps_of_a_frame_that_has_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            stamps = ("2026-12-09T10:00:00.001", "2026-12-09T10:00:05.002")
            rounds = [raw(1024, [[5.0]]).assign(timestamp=stamp) for stamp in stamps]
            both = pd.concat(rounds, ignore_index=True)
            frame = pd.read_csv(
                RawResults.write(both, tmp, CLASS_A, "eager", now=1_800_000_000)
            )
            self.assertEqual(
                list(frame["timestamp"]),
                ["2026-12-09T10:00:00.001", "2026-12-09T10:00:05.002"],
            )
            self.assertEqual(list(frame.columns), list(COLUMNS))

    def test_read_takes_the_raw_dir_or_one_backend_directory_and_skips_other_directories(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(
                raw(1024, [[7.0]]), tmp, CLASS_B, "graph", now=1_800_000_000
            )
            Path(tmp, "notes").mkdir()
            Path(tmp, "notes", "x.csv").write_text("a\n1\n")
            Path(tmp, "elsewhere_fast").mkdir()
            Path(tmp, "elsewhere_fast", "x.csv").write_text("a\n1\n")
            found = sorted(
                (backend, mode) for backend, mode, _, _ in RawResults.read([tmp])
            )
            self.assertEqual(found, [(CLASS_A, "eager"), (CLASS_B, "graph")])
            one = [
                (b, m)
                for b, m, _, _ in RawResults.read([Path(tmp, f"{CLASS_A}_eager")])
            ]
            self.assertEqual(one, [(CLASS_A, "eager")])

    def test_the_setup_is_written_beside_the_csv_and_the_meta_file_is_not_a_result(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            path = RawResults.write(
                raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            meta_path = RawResults.write_meta(path, META)
            self.assertEqual(meta_path.parent, path.parent)
            self.assertEqual(RawResults.read_meta(path), META)
            self.assertEqual(len(list(RawResults.files([tmp]))), 1)
            self.assertEqual(RawResults.read_meta(path.with_name("none.csv")), {})


class SummaryTest(unittest.TestCase):
    def test_per_iteration_is_the_slowest_rank_in_microseconds_per_call(self):
        frame = raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]])
        result = Summary.per_iteration(frame)
        self.assertEqual(list(result["it"]), [0, 1, 2])
        self.assertEqual([round(v, 6) for v in result["host"]], [12.0, 20.0, 30.0])

    def test_the_time_runs_from_the_last_arrival_not_from_each_ranks_own_start(self):
        # Rank 1 leaves the barrier 30 us after rank 0 and everyone ends 100 us after rank 0 started.
        # Rank 0's own span, 100 us, mostly waited for rank 1: the all-reduce took 70 us from the last arrival.
        frame = raw(1024, [[100.0, 100.0]], arrival_skew_us=30.0)
        self.assertAlmostEqual(
            Summary.per_iteration(frame).loc[0, "host"], 70.0, places=3
        )

    def test_graph_replays_are_divided_by_the_calls_in_the_graph(self):
        # The frame holds the time of 10 calls per replay.
        frame = raw(1024, [[40.0, 50.0], [60.0, 10.0]], calls=10)
        result = Summary.per_iteration(frame)
        self.assertEqual([round(v, 6) for v in result["host"]], [50.0, 60.0])

    def test_the_device_time_is_the_slowest_rank_per_call_and_is_empty_without_the_pass(
        self,
    ):
        frame = raw(1024, [[40.0, 50.0], [60.0, 10.0]], calls=10, dev_us=35.0)
        result = Summary.per_iteration(frame)
        # 350 us of 10 calls each.
        self.assertEqual([round(v, 6) for v in result["device"]], [35.0, 35.0])
        self.assertTrue(
            Summary.per_iteration(raw(1024, [[40.0]]))["device"].isna().all()
        )

    def test_timing_is_the_device_time_when_every_row_has_one_and_the_host_time_is_kept_beside_it(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                flat(1024, 10.0, dev_us=4.0), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(
                flat(1024, 12.0, dev_us=6.0), tmp, CLASS_B, "eager", now=1_800_000_000
            )
            table = Summary.summaries([tmp])["eager"].set_index("backend")
            self.assertEqual(list(table["basis"]), ["device", "device"])
            self.assertAlmostEqual(table.loc[CLASS_A, "timing"], 4.0, places=5)
            self.assertAlmostEqual(table.loc[CLASS_A, "host"], 10.0, places=5)
            self.assertAlmostEqual(table.loc[CLASS_B, "timing"], 6.0, places=5)

    def test_one_run_without_device_times_puts_the_whole_mode_back_on_the_host_times(
        self,
    ):
        # A device time of one backend and a host time of another are not comparable, and the champion compares them.
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                flat(1024, 10.0, dev_us=4.0), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(flat(1024, 12.0), tmp, CLASS_B, "eager", now=1_800_000_000)
            table = Summary.summaries([tmp])["eager"].set_index("backend")
            self.assertEqual(list(table["basis"]), ["host", "host"])
            self.assertAlmostEqual(table.loc[CLASS_A, "timing"], 10.0, places=5)

    def test_timing_is_the_median_over_iterations_and_runs_are_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]])
            second = raw(1024, [[14.0, 1.0], [15.0, 2.0], [16.0, 3.0]])
            RawResults.write(first, tmp, CLASS_A, "eager", now=1_800_000_000)
            RawResults.write(second, tmp, CLASS_A, "eager", now=1_800_000_100)
            summary = Summary.summaries([tmp])["eager"]
            (row,) = summary.to_dict("records")
            # slowest rank per iteration: 12, 20, 30 and 14, 15, 16 -> six values, median (15 + 16) / 2
            self.assertEqual(row["backend"], CLASS_A)
            self.assertEqual(row["size"], 1024)
            self.assertAlmostEqual(row["timing"], 15.5, places=5)
            self.assertAlmostEqual(row["p90"], 25.0, places=5)  # between 20 and 30
            self.assertEqual(
                (row["n_runs"], row["n_iter"]), (2, 1)
            )  # two CSVs, an old-format CSV is one iteration
            self.assertEqual(
                list(summary.columns),
                ["backend", "size", "timing", "p90", "basis", "host", "n_runs", "n_iter", "rel_l2",
                 "graph_rel_l2", "lossy"],
            )  # fmt: skip

    def test_the_sessions_of_one_csv_are_kept_apart_although_their_iteration_numbers_repeat(
        self,
    ):
        sessions = [
            raw(1024, [[10.0], [11.0]]).assign(timestamp=stamp)
            for stamp in ("t1", "t2")
        ]
        both = pd.concat(sessions, ignore_index=True)
        self.assertEqual(len(Summary.per_iteration(both)), 4)
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(both, tmp, CLASS_A, "eager", now=1_800_000_000)
            (row,) = Summary.summaries([tmp])["eager"].to_dict("records")
            self.assertEqual(
                (row["n_runs"], row["n_iter"]), (1, 2)
            )  # one CSV, two iterations

    def test_modes_stay_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                raw(1024, [[10.0]]), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(
                raw(1024, [[3.0]]), tmp, CLASS_A, "graph", now=1_800_000_000
            )
            summaries = Summary.summaries([tmp])
            self.assertEqual(sorted(summaries), ["eager", "graph"])
            self.assertAlmostEqual(summaries["eager"].loc[0, "timing"], 10.0, places=5)
            self.assertAlmostEqual(summaries["graph"].loc[0, "timing"], 3.0, places=5)

    def test_the_error_is_the_worst_of_all_ranks_and_runs_and_decides_lossy(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                flat(1024, 5.0, rel_l2=0.003), tmp, CLASS_A, "eager", now=1_800_000_000
            )
            RawResults.write(
                flat(1024, 5.0, rel_l2=0.11), tmp, CLASS_A, "eager", now=1_800_000_100
            )
            RawResults.write(
                flat(1024, 5.0, rel_l2=0.003), tmp, CLASS_B, "eager", now=1_800_000_000
            )
            RawResults.write(
                flat(1024, 5.0, rel_l2=float("inf")),
                tmp,
                "bad.Comm",
                "eager",
                now=1_800_000_000,
            )
            table = Summary.summaries([tmp])["eager"].set_index("backend")
            self.assertAlmostEqual(table.loc[CLASS_A, "rel_l2"], 0.11)
            self.assertEqual(
                table["lossy"].to_dict(),
                {CLASS_A: True, CLASS_B: False, "bad.Comm": True},
            )
            allowed = Summary.summaries([tmp], max_rel_l2=0.2)["eager"].set_index(
                "backend"
            )
            self.assertEqual(allowed.loc[CLASS_A, "lossy"], False)
            self.assertEqual(
                allowed.loc["bad.Comm", "lossy"], True
            )  # a non-finite output is never exact

    def test_a_graph_whose_replay_disagrees_with_its_eager_calls_is_lossy(self):
        with tempfile.TemporaryDirectory() as tmp:
            exact = flat(1024, 5.0).assign(graph_rel_l2=0.001, graph_max_abs=0.01)
            stale = flat(1024, 5.0).assign(graph_rel_l2=0.3, graph_max_abs=1.0)
            RawResults.write(exact, tmp, CLASS_A, "graph", now=1_800_000_000)
            RawResults.write(stale, tmp, CLASS_B, "graph", now=1_800_000_000)
            table = Summary.summaries([tmp])["graph"].set_index("backend")
            self.assertAlmostEqual(table.loc[CLASS_B, "graph_rel_l2"], 0.3)
            self.assertEqual(table["lossy"].to_dict(), {CLASS_A: False, CLASS_B: True})

    def test_raw_results_without_the_accuracy_columns_are_not_lossy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, f"{CLASS_A}_eager")
            folder.mkdir()
            old = raw(1024, [[5.0]]).drop(columns=["rel_l2", "max_abs"])
            old.to_csv(folder / f"{CLASS_A}_20261201T000000.csv", index=False)
            (row,) = Summary.summaries([tmp])["eager"].to_dict("records")
            self.assertTrue(pd.isna(row["rel_l2"]))
            self.assertFalse(row["lossy"])


class ChampionsTest(unittest.TestCase):
    def summary(self, rows):
        """rows: (backend, size, timing[, rel_l2]) -> a summary frame."""
        frame = pd.DataFrame(
            [
                (r[0], r[1], r[2], r[2], 1, 1, r[3] if len(r) > 3 else 0.003)
                for r in rows
            ],
            columns=["backend", "size", "timing", "p90", "n_runs", "n_iter", "rel_l2"],
        )
        frame["lossy"] = frame["rel_l2"] > 0.02
        return frame

    def test_champion_and_runner_up_per_size_with_a_backend_that_skipped_a_size(self):
        summary = self.summary(
            [
                ("A", 1024, 10.0),
                ("A", 2048, 30.0),
                ("B", 1024, 20.0),
                ("B", 2048, 25.0),
                ("C", 1024, 15.0),
            ]
        )
        champions = Summary.champions(summary, min_gain_pct=0).set_index("size")
        self.assertEqual(
            list(Summary.champions(summary).columns),
            [
                "size",
                "champion",
                "timing_champion",
                "runner_up",
                "timing_runner_up",
                "gain_pct",
            ],
        )
        self.assertEqual(
            (champions.loc[1024, "champion"], champions.loc[1024, "runner_up"]),
            ("A", "C"),
        )
        self.assertAlmostEqual(champions.loc[1024, "gain_pct"], (15 - 10) / 15 * 100)
        self.assertEqual(
            (champions.loc[2048, "champion"], champions.loc[2048, "runner_up"]),
            ("B", "A"),
        )

    def test_a_size_with_one_backend_has_no_runner_up_and_ties_go_to_the_smaller_name(
        self,
    ):
        summary = self.summary([("b", 1024, 10.0), ("a", 1024, 10.0), ("b", 4096, 7.0)])
        champions = Summary.champions(summary, min_gain_pct=0).set_index("size")
        self.assertEqual(
            (champions.loc[1024, "champion"], champions.loc[1024, "runner_up"]),
            ("a", "b"),
        )
        self.assertEqual(champions.loc[4096, "champion"], "b")
        for column in ("runner_up", "timing_runner_up", "gain_pct"):
            self.assertTrue(pd.isna(champions.loc[4096, column]))

    def test_a_champion_must_beat_the_one_below_by_the_minimum_gain_to_replace_it(self):
        summary = self.summary(
            [
                ("A", 1024, 10.0), ("B", 1024, 12.0),   # A wins
                ("A", 2048, 10.2), ("B", 2048, 10.0),   # B is 1.96% faster: A stays
                ("A", 4096, 12.0), ("B", 4096, 10.0),   # B is 16.7% faster: B takes over
                ("A", 8192, 10.0), ("C", 8192, 9.0),    # B did not run here: nothing to hold, C wins
            ]
        )  # fmt: skip
        champions = Summary.champions(summary, min_gain_pct=3.0).set_index("size")
        self.assertEqual(list(champions["champion"]), ["A", "A", "B", "C"])
        self.assertLess(
            champions.loc[2048, "gain_pct"], 0
        )  # the kept champion is slower than the runner-up
        self.assertEqual(champions.loc[2048, "runner_up"], "B")
        off = Summary.champions(summary, min_gain_pct=0).set_index("size")
        self.assertEqual(off.loc[2048, "champion"], "B")

    def test_lossy_backends_do_not_compete_unless_allowed(self):
        summary = self.summary(
            [
                ("fast_int4", 1024, 5.0, 0.11),
                ("exact", 1024, 9.0),
                ("fast_int4", 2048, 5.0, 0.11),
            ]
        )
        champions = Summary.champions(summary).set_index("size")
        self.assertEqual(champions.loc[1024, "champion"], "exact")
        self.assertNotIn(2048, champions.index)  # only a lossy backend ran there
        allowed = Summary.champions(summary, allow_lossy=True).set_index("size")
        self.assertEqual(allowed.loc[1024, "champion"], "fast_int4")
        self.assertIn(2048, allowed.index)


class MainTest(unittest.TestCase):
    def write_runs(self, raw_dir, meta=META, mode="eager"):
        path = RawResults.write(
            flat(1024, 10.0), raw_dir, CLASS_A, mode, now=1_800_000_000
        )
        RawResults.write_meta(path, meta)
        return path

    def test_main_writes_both_csv_files_per_mode_with_the_setup_in_the_champions(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out = Path(tmp, "raw"), Path(tmp, "out")
            self.write_runs(raw_dir)
            self.write_runs(raw_dir, mode="graph")
            main([str(raw_dir), "--output-dir", str(out)])
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                [
                    "champions_eager.csv",
                    "champions_graph.csv",
                    "summary_eager.csv",
                    "summary_graph.csv",
                ],
            )
            champions = pd.read_csv(out / "champions_graph.csv", dtype=str)
            self.assertEqual(
                list(champions.columns),
                [
                    "size",
                    "champion",
                    "timing_champion",
                    "runner_up",
                    "timing_runner_up",
                    "gain_pct",
                    *RunMeta.KEYS,
                ],
            )
            self.assertEqual({key: champions.loc[0, key] for key in RunMeta.KEYS}, META)

    def test_runs_of_different_setups_are_not_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_runs(Path(tmp, "a"))
            self.write_runs(
                Path(tmp, "b"), meta={**META, "gfx": "gfx942", "aiter_pin": "581579ab"}
            )
            with self.assertRaises(SystemExit) as stopped:
                main(
                    [
                        str(Path(tmp, "a")),
                        str(Path(tmp, "b")),
                        "--output-dir",
                        str(Path(tmp, "out")),
                    ]
                )
            self.assertIn("gfx", str(stopped.exception))
            self.assertIn("aiter_pin", str(stopped.exception))

    def test_raw_results_without_a_setup_give_empty_setup_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            RawResults.write(
                flat(1024, 10.0), Path(tmp, "raw"), CLASS_A, "eager", now=1_800_000_000
            )
            main([str(Path(tmp, "raw")), "--output-dir", str(Path(tmp, "out"))])
            champions = pd.read_csv(Path(tmp, "out", "champions_eager.csv"), dtype=str)
            self.assertTrue(champions[list(RunMeta.KEYS)].isna().all().all())

    def test_main_stops_when_there_is_nothing_to_summarize(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            main([tmp])


if __name__ == "__main__":
    unittest.main()
