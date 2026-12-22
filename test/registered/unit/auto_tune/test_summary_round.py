"""Tests of the raw-results layout and the summary of the all-reduce timed benchmark. CPU only, nothing is launched:

python3 test/registered/unit/auto_tune/test_summary_round.py
"""

import contextlib
import csv
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

from sglang.auto_tune import summary_round
from sglang.auto_tune.round import (
    COLUMNS,
    add_note,
    csv_files,
    merge_meta,
    read_meta,
    read_notes,
    write_results,
)
from sglang.auto_tune.summary_round import SUMMARY_COLUMNS, main
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

CLASS_A = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
CLASS_B = (
    "sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce"
)
META = {
    "tp_size": "8",
    "gfx": "gfx950",
    "partition": "SPX",
    "aiter_pin": "90596736",
    "sglang_pin": "1234abcd",
    "qr_quant": "FP",
    "qr_cast_bf16_to_fp16": "1",
    "fly_algorithm": "mesh",
    "ingraph_calls": "10",
    "warmup": "20",
    "n_iter": "40",
    "burst": "2",
    "spin_time": "500",
}


def raw(size, per_call_us, calls=1, precision_error=0.003, arrival_skew_us=0.0):
    """The rows of a run. ``per_call_us[i][rank]`` is the microseconds per all-reduce from the start of rank 0 to
    the end of that rank, ``calls`` all-reduces per timed call. Rank r starts ``r * arrival_skew_us`` late."""
    rows = []
    for i, per_rank in enumerate(per_call_us):
        for rank, us in enumerate(per_rank):
            start = 1000.0 + i
            rows.append(
                {
                    "round": 0,
                    "iter": 2 * i + 1,
                    "device": str(rank),
                    "size": size,
                    "backend": CLASS_A,
                    "mode": "eager",
                    "quant": "NONE",
                    "t0": start + rank * arrival_skew_us / 1e6,
                    "t1": start + us * calls / 1e6,
                    "precision_error": precision_error,
                }
            )
    return rows


def flat(size, us, n_calls=3, **kwargs):
    return raw(size, [[us]] * n_calls, **kwargs)


def write(rows, raw_dir, backend, mode, meta=META, now=1_800_000_000):
    return write_results(rows, meta, raw_dir, backend, mode, now=now)


class RawResultsTest(CustomTestCase):
    def test_write_puts_the_csv_in_a_backend_and_mode_directory_named_by_backend_and_timestamp(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            stamp = time.mktime((2026, 12, 8, 13, 5, 9, 0, 0, -1))
            path = write(raw(1024, [[5.0, 6.0]]), tmp, CLASS_A, "graph", now=stamp)
            self.assertEqual(
                path, Path(tmp, f"{CLASS_A}_graph", f"{CLASS_A}_20261208T130509.csv")
            )
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(list(reader.fieldnames or []), list(COLUMNS))
                self.assertEqual(len(list(reader)), 2)

    def test_the_setup_is_written_beside_the_csv_and_the_meta_file_is_not_a_result(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager")
            self.assertEqual(read_meta(path), META)
            self.assertEqual(len(list(csv_files([tmp]))), 1)
            self.assertEqual(read_meta(path.with_name("none.csv")), {})

    def test_a_second_run_adds_a_file_to_the_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_000)
            write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager", now=1_800_000_100)
            self.assertEqual(len(list(Path(tmp, f"{CLASS_A}_eager").glob("*.csv"))), 2)

    def test_a_run_in_the_same_second_does_not_overwrite_the_file_of_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager")
            with self.assertRaises(FileExistsError):
                write(raw(1024, [[6.0]]), tmp, CLASS_A, "eager")

    def test_a_class_competing_at_two_regimes_writes_under_its_own_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            for regime in ("INT4", "FP"):
                write(raw(1024, [[5.0]]), tmp, f"{CLASS_A}@{regime}", "graph")
            self.assertEqual(
                sorted(backend for backend, _, _ in csv_files([tmp])),
                [f"{CLASS_A}@FP", f"{CLASS_A}@INT4"],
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
                    write(raw(1024, [[5.0]]), tmp, backend, mode)

    def test_a_row_without_the_columns_is_refused_and_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write([{"iter": 1}], tmp, CLASS_A, "eager")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_csv_files_takes_the_raw_dir_or_one_backend_directory_and_skips_other_directories(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            write(raw(1024, [[5.0]]), tmp, CLASS_A, "eager")
            write(raw(1024, [[7.0]]), tmp, CLASS_B, "graph")
            Path(tmp, "notes").mkdir()
            Path(tmp, "notes", "x.csv").write_text("a\n1\n")
            Path(tmp, "elsewhere_fast").mkdir()
            Path(tmp, "elsewhere_fast", "x.csv").write_text("a\n1\n")
            found = sorted((b, m) for b, m, _ in csv_files([tmp]))
            self.assertEqual(found, [(CLASS_A, "eager"), (CLASS_B, "graph")])
            one = [(b, m) for b, m, _ in csv_files([Path(tmp, f"{CLASS_A}_eager")])]
            self.assertEqual(one, [(CLASS_A, "eager")])


class MetaTest(CustomTestCase):
    def test_runs_of_one_setup_merge_and_a_run_without_a_setup_agrees_with_all(self):
        self.assertEqual(merge_meta([META, META, {}]), META)

    def test_runs_of_different_setups_are_refused_naming_the_keys(self):
        with self.assertRaises(ValueError) as refused:
            merge_meta([META, {**META, "gfx": "gfx942", "burst": "4"}])
        self.assertIn("gfx", str(refused.exception))
        self.assertIn("burst", str(refused.exception))


class SummaryTest(CustomTestCase):
    def _last_arrival(self, rows, mode="eager"):
        with tempfile.TemporaryDirectory() as tmp:
            return summary_round._last_arrival(write(rows, tmp, CLASS_A, mode), mode)

    def test_last_arrival_is_the_last_end_in_microseconds_per_call(self):
        calls, _ = self._last_arrival(
            raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]])
        )
        self.assertEqual([round(v, 6) for _, v, _ in calls], [12.0, 20.0, 30.0])

    def test_the_time_runs_from_the_last_start_not_from_each_ranks_own_start(self):
        # Rank 1 starts 30 us after rank 0 and everyone ends 100 us after rank 0 started.
        # Rank 0's own span, 100 us, mostly waited for rank 1: the all-reduce took 70 us from the last arrival.
        calls, _ = self._last_arrival(raw(1024, [[100.0, 100.0]], arrival_skew_us=30.0))
        self.assertAlmostEqual(calls[0][1], 70.0, places=3)

    def test_graph_replays_are_divided_by_the_ingraph_calls_of_the_meta_file(self):
        # The rows hold the time of 10 calls per replay.
        calls, _ = self._last_arrival(
            raw(1024, [[40.0, 50.0], [60.0, 10.0]], calls=10), mode="graph"
        )
        self.assertEqual([round(v, 6) for _, v, _ in calls], [50.0, 60.0])

    def test_a_graph_csv_without_its_meta_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(raw(1024, [[5.0]]), tmp, CLASS_A, "graph")
            path.with_name(path.name + ".meta.json").unlink()
            with self.assertRaises(ValueError) as refused:
                summary_round._last_arrival(path, "graph")
            self.assertIn("no .meta.json", str(refused.exception))

    def test_timing_is_the_median_over_calls_and_rounds_are_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = raw(1024, [[10.0, 12.0], [11.0, 20.0], [30.0, 5.0]])
            second = raw(1024, [[14.0, 1.0], [15.0, 2.0], [16.0, 3.0]])
            write(first, tmp, CLASS_A, "eager", now=1_800_000_000)
            write(second, tmp, CLASS_A, "eager", now=1_800_000_100)
            summary = summary_round.summarize([tmp], 0.02)["eager"]
            (row,) = summary
            # last arrival per call: 12, 20, 30 and 14, 15, 16 -> six values, median (15 + 16) / 2
            self.assertEqual(row["backend"], CLASS_A)
            self.assertEqual(row["size"], 1024)
            self.assertAlmostEqual(row["timing"], 15.5, places=5)
            self.assertAlmostEqual(row["p90"], 25.0, places=5)  # between 20 and 30
            self.assertEqual((row["n_rounds"], row["n_calls"]), (2, 6))
            self.assertEqual(tuple(row.keys()), SUMMARY_COLUMNS)

    def test_modes_stay_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(raw(1024, [[10.0]]), tmp, CLASS_A, "eager")
            write(raw(1024, [[3.0]]), tmp, CLASS_A, "graph")
            summaries = summary_round.summarize([tmp], 0.02)
            self.assertEqual(sorted(summaries), ["eager", "graph"])
            self.assertAlmostEqual(summaries["eager"][0]["timing"], 10.0, places=5)
            self.assertAlmostEqual(
                summaries["graph"][0]["timing"], 3.0 / 10, places=5
            )  # a replay of 10 calls

    def test_the_error_is_the_worst_of_all_ranks_and_rounds_and_decides_lossy(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(
                flat(1024, 5.0, precision_error=0.003),
                tmp,
                CLASS_A,
                "eager",
                now=1_800_000_000,
            )
            write(
                flat(1024, 5.0, precision_error=0.11),
                tmp,
                CLASS_A,
                "eager",
                now=1_800_000_100,
            )
            write(flat(1024, 5.0, precision_error=0.003), tmp, CLASS_B, "eager")
            write(
                flat(1024, 5.0, precision_error=float("inf")), tmp, "bad.Comm", "eager"
            )
            table = {
                r["backend"]: r for r in summary_round.summarize([tmp], 0.02)["eager"]
            }
            self.assertAlmostEqual(table[CLASS_A]["precision_error"], 0.11)
            self.assertAlmostEqual(table[CLASS_A]["median_error"], (0.003 + 0.11) / 2)
            self.assertEqual(
                {b: r["lossy"] for b, r in table.items()},
                {CLASS_A: True, CLASS_B: False, "bad.Comm": True},
            )
            allowed = {
                r["backend"]: r for r in summary_round.summarize([tmp], 0.2)["eager"]
            }
            self.assertEqual(allowed[CLASS_A]["lossy"], False)
            self.assertEqual(
                allowed["bad.Comm"]["lossy"], True
            )  # a non-finite output is never exact

    def test_a_csv_of_an_older_version_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, f"{CLASS_A}_eager")
            folder.mkdir()
            (folder / "old.csv").write_text("device,size,t0,t1,rel_l2\n0,1024,1,2,0\n")
            with self.assertRaises(ValueError) as refused:
                summary_round.summarize([tmp], 0.02)
            self.assertIn("old.csv", str(refused.exception))
            self.assertIn("round", str(refused.exception))


class ChampionsTest(CustomTestCase):
    def summary(self, rows):
        """rows: (backend, size, timing[, precision_error]) -> list of summary dicts."""
        result = []
        for r in rows:
            err = r[3] if len(r) > 3 else 0.003
            result.append(
                {
                    "backend": r[0],
                    "size": r[1],
                    "timing": r[2],
                    "p90": r[2],
                    "n_rounds": 1,
                    "n_calls": 1,
                    "precision_error": err,
                    "median_error": err,
                    "lossy": err > 0.02,
                }
            )
        return result

    def champions(self, summary, allow_lossy=False):
        return {
            row["size"]: row for row in summary_round._champions(summary, allow_lossy)
        }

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
        champions = self.champions(summary)
        self.assertEqual(
            tuple(champions[1024].keys()),
            (
                "size",
                "champion",
                "runner_up",
                "timing_champion",
                "timing_runner_up",
                "median_error_champion",
                "median_error_runner_up",
                "gain_pct",
            ),
        )
        self.assertEqual(
            (champions[1024]["champion"], champions[1024]["runner_up"]),
            ("A", "C"),
        )
        self.assertAlmostEqual(champions[1024]["gain_pct"], (15 - 10) / 15 * 100)
        self.assertEqual(
            (champions[2048]["champion"], champions[2048]["runner_up"]),
            ("B", "A"),
        )

    def test_a_size_with_one_backend_has_no_runner_up_and_ties_go_to_the_smaller_name(
        self,
    ):
        summary = self.summary([("b", 1024, 10.0), ("a", 1024, 10.0), ("b", 4096, 7.0)])
        champions = self.champions(summary)
        self.assertEqual(
            (champions[1024]["champion"], champions[1024]["runner_up"]),
            ("a", "b"),
        )
        self.assertEqual(champions[4096]["champion"], "b")
        for column in (
            "runner_up",
            "timing_runner_up",
            "median_error_runner_up",
            "gain_pct",
        ):
            self.assertIsNone(champions[4096][column])

    def test_every_size_takes_its_own_fastest_backend(self):
        summary = self.summary(
            [
                ("A", 1024, 10.0),
                ("B", 1024, 12.0),  # A wins
                ("A", 2048, 10.2),
                ("B", 2048, 10.0),  # B is 1.96% faster and takes the size
                ("A", 4096, 12.0),
                ("B", 4096, 10.0),
                ("A", 8192, 10.0),
                ("C", 8192, 9.0),  # B did not run here: C wins
            ]
        )
        champions = self.champions(summary)
        self.assertEqual(
            [champions[s]["champion"] for s in sorted(champions)],
            ["A", "B", "B", "C"],
        )
        self.assertEqual(champions[2048]["runner_up"], "A")
        self.assertAlmostEqual(champions[2048]["gain_pct"], (10.2 - 10.0) / 10.2 * 100)

    def test_lossy_backends_do_not_compete_unless_allowed(self):
        summary = self.summary(
            [
                ("fast_int4", 1024, 5.0, 0.11),
                ("exact", 1024, 9.0),
                ("fast_int4", 2048, 5.0, 0.11),
            ]
        )
        champions = self.champions(summary)
        self.assertEqual(champions[1024]["champion"], "exact")
        self.assertNotIn(2048, champions)  # only a lossy backend ran there
        allowed = self.champions(summary, allow_lossy=True)
        self.assertEqual(allowed[1024]["champion"], "fast_int4")
        self.assertIn(2048, allowed)

    def test_the_lossy_backends_left_out_are_reported_with_what_the_filter_cost(self):
        summary = self.summary(
            [
                ("fast_int4", 1024, 5.0, 0.11),
                ("fast_int4", 2048, 12.0, 0.11),
                ("exact", 1024, 10.0),
                ("exact", 2048, 10.0),
            ]
        )
        excluded = {
            r["backend"]: r
            for r in summary_round._excluded(
                summary, summary_round._champions(summary, allow_lossy=False)
            )
        }
        self.assertEqual(list(excluded.keys()), ["fast_int4"])
        self.assertEqual(excluded["fast_int4"]["sizes"], 2)
        self.assertEqual(excluded["fast_int4"]["precision_error"], 0.11)
        self.assertEqual(excluded["fast_int4"]["faster_at"], 1)  # 1024, not 2048
        self.assertAlmostEqual(
            excluded["fast_int4"]["best_gain_pct"], (10 - 5) / 10 * 100
        )


class MainTest(CustomTestCase):
    def write_runs(self, raw_dir, meta=META, mode="eager"):
        return write(flat(1024, 10.0), raw_dir, CLASS_A, mode, meta=meta)

    def test_main_writes_csv_and_json_per_mode_with_metadata_and_champions(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out = Path(tmp, "raw"), Path(tmp, "out")
            self.write_runs(raw_dir)
            self.write_runs(raw_dir, mode="graph")
            main([str(raw_dir), "--output-dir", str(out)])
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                [
                    "summary_eager.csv",
                    "summary_eager.json",
                    "summary_graph.csv",
                    "summary_graph.json",
                ],
            )
            payload = json.loads((out / "summary_graph.json").read_text())
            self.assertEqual(payload["metadata"]["architecture"], "gfx950")
            self.assertEqual(payload["metadata"]["aiter_pin"], "90596736")
            self.assertEqual(payload["metadata"]["sglang_pin"], "1234abcd")
            self.assertEqual(payload["metadata"]["qr_env"]["qr_quant"], "FP")
            self.assertEqual(payload["metadata"]["allow_lossy"], False)
            self.assertEqual(len(payload["champions_by_size"]), 1)
            self.assertEqual(payload["champions_by_size"][0]["size"], 1024)
            self.assertEqual(payload["champions_by_size"][0]["champion"], CLASS_A)
            self.assertEqual(payload["notes"], [])

    def test_the_json_says_how_to_open_each_champion(self):
        opener = {"qualname": CLASS_A, "method": "all_reduce"}
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out = Path(tmp, "raw"), Path(tmp, "out")
            self.write_runs(raw_dir, meta={**META, "opener": opener})
            main([str(raw_dir), "--output-dir", str(out)])
            payload = json.loads((out / "summary_eager.json").read_text())
            self.assertEqual(payload["openers"], {CLASS_A: opener})
            self.assertEqual(payload["metadata"]["fly_algorithm"], "mesh")

    def test_runs_of_different_setups_or_timing_parameters_are_not_pooled(self):
        for other in ({"gfx": "gfx942", "aiter_pin": "581579ab"}, {"burst": "4"}):
            with tempfile.TemporaryDirectory() as tmp:
                self.write_runs(Path(tmp, "a"))
                self.write_runs(Path(tmp, "b"), meta={**META, **other})
                with self.assertRaises(SystemExit) as stopped:
                    main(
                        [
                            str(Path(tmp, "a")),
                            str(Path(tmp, "b")),
                            "--output-dir",
                            str(Path(tmp, "out")),
                        ]
                    )
                for key in other:
                    self.assertIn(key, str(stopped.exception))

    def test_a_csv_of_an_older_version_stops_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, f"{CLASS_A}_eager")
            folder.mkdir()
            (folder / "old.csv").write_text("it,t0\n0,1.0\n")
            with self.assertRaises(SystemExit) as stopped:
                main([tmp, "--output-dir", str(Path(tmp, "out"))])
            self.assertIn("this version", str(stopped.exception))

    def test_raw_results_without_a_setup_give_empty_metadata_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(flat(1024, 10.0), Path(tmp, "raw"), CLASS_A, "eager")
            path.with_name(path.name + ".meta.json").unlink()
            main([str(Path(tmp, "raw")), "--output-dir", str(Path(tmp, "out"))])
            payload = json.loads(Path(tmp, "out", "summary_eager.json").read_text())
            self.assertEqual(payload["metadata"]["architecture"], "")
            self.assertEqual(payload["metadata"]["aiter_pin"], "")
            self.assertEqual(payload["metadata"]["sglang_pin"], "")

    def test_a_csv_without_a_setup_is_listed_in_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp, "raw")
            known = self.write_runs(raw_dir)
            alone = write(
                flat(1024, 10.0), raw_dir, CLASS_B, "eager", now=1_800_000_001
            )
            alone.with_name(alone.name + ".meta.json").unlink()
            self.assertEqual(summary_round._csvs_without_meta([raw_dir]), [alone])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                main([str(raw_dir), "--output-dir", str(Path(tmp, "out"))])
            self.assertIn("no .meta.json", err.getvalue())
            self.assertIn(str(alone), err.getvalue())
            self.assertNotIn(str(known), err.getvalue())

    def test_the_notes_are_counted_printed_and_written_in_the_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out = Path(tmp, "raw"), Path(tmp, "out")
            self.write_runs(raw_dir)
            for _ in range(2):
                add_note(raw_dir, CLASS_B, "eager", "not opened", "disabled=True")
            add_note(raw_dir, CLASS_B, "graph", "run failed", "exit code 1")
            notes = summary_round._notes_table([raw_dir])
            self.assertEqual(
                notes,
                [
                    {
                        "backend": CLASS_B,
                        "mode": "eager",
                        "stage": "not opened",
                        "reason": "disabled=True",
                        "count": 2,
                    },
                    {
                        "backend": CLASS_B,
                        "mode": "graph",
                        "stage": "run failed",
                        "reason": "exit code 1",
                        "count": 1,
                    },
                ],
            )
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                main([str(raw_dir), "--output-dir", str(out)])
            self.assertIn("disabled=True", printed.getvalue())
            payload = json.loads((out / "summary_eager.json").read_text())
            self.assertEqual(len(payload["notes"]), 1)
            self.assertEqual(payload["notes"][0]["reason"], "disabled=True")
            self.assertEqual(payload["notes"][0]["count"], 2)

    def test_without_notes_json_notes_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_runs(Path(tmp, "raw"))
            self.assertEqual(summary_round._notes_table([Path(tmp, "raw")]), [])
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(Path(tmp, "raw")), "--output-dir", str(Path(tmp, "out"))])
            payload = json.loads(Path(tmp, "out", "summary_eager.json").read_text())
            self.assertEqual(payload["notes"], [])

    def test_main_stops_when_there_is_nothing_to_summarize(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            main([tmp])


class NotesTest(CustomTestCase):
    def test_a_note_is_one_json_line_and_notes_add_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp, "raw")  # created by the first note
            add_note(raw_dir, "pkg.A", "eager", "not opened", "disabled=True")
            add_note(raw_dir, "pkg.A", "graph", "run failed", "exit code 1")
            self.assertEqual(len((raw_dir / "notes.jsonl").read_text().splitlines()), 2)
            notes = read_notes([raw_dir])
            self.assertEqual(
                [(n["backend"], n["mode"], n["stage"], n["reason"]) for n in notes],
                [
                    ("pkg.A", "eager", "not opened", "disabled=True"),
                    ("pkg.A", "graph", "run failed", "exit code 1"),
                ],
            )
            self.assertTrue(all(n["time"] for n in notes))

    def test_a_backend_directory_finds_the_notes_one_level_up_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            add_note(tmp, "pkg.A", "eager", "not opened", "why")
            folder = Path(tmp, "pkg.A_eager")
            folder.mkdir()
            self.assertEqual(len(read_notes([folder, tmp])), 1)

    def test_a_directory_that_is_not_a_backend_directory_does_not_look_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            add_note(tmp, "pkg.A", "eager", "not opened", "why")
            inner = Path(tmp, "other")
            inner.mkdir()
            self.assertEqual(read_notes([inner]), [])


if __name__ == "__main__":
    unittest.main()
