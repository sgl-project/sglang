"""Tests of the tuner: one round per seed, the summary after the last round and the exit code. CPU only, nothing is
started or opened:

    python3 test/registered/unit/auto_tune/test_all_reduce_tuner.py
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sglang.auto_tune import all_reduce_tuner as tuner_main
from sglang.auto_tune import round as round_
from sglang.auto_tune.round import read_notes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class MainTest(CustomTestCase):
    ARGV = ["--devices", "0,1", "--sizes", "1024", "--n-rounds", "2", "--n-iter", "6", "--modes", "eager", "graph",
            "--seeds", "1", "2", "--sglang-dir", "s", "--output-dir", "out"]  # fmt: skip

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = str(Path(tmp.name) / "sweep")

    @property
    def sweep(self):
        """The one directory the tuner made, ``--output-dir`` with the time it started."""
        (made,) = Path(self.out).parent.iterdir()
        return made

    def run_main(self, argv, outcomes=None, names=("A", "B")):
        argv = [self.out if word == "out" else word for word in argv]
        started = []

        def fake_run(command, timeout_s, devices):
            started.append(command)
            return outcomes(len(started)) if outcomes else None

        with mock.patch.object(tuner_main, "check_supported_architecture", return_value="gfx950"), \
             mock.patch.object(round_, "plan_scanned_backends", return_value={n: object() for n in names}), \
             mock.patch.object(round_, "_run_benchmark", side_effect=fake_run), \
             mock.patch.object(tuner_main.subprocess, "run") as summarize:  # fmt: skip
            summarize.return_value.returncode = 0
            try:
                tuner_main.main(argv)
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        self.summarized = [c.args[0] for c in summarize.call_args_list]
        return started, code

    def test_one_torchrun_per_round_mode_and_backend(self):
        started, code = self.run_main(self.ARGV)
        self.assertEqual(code, 0)
        self.assertEqual(len(started), 2 * 2 * 2)  # rounds x modes x backends
        self.assertTrue(
            all(command[command.index("--n-iter") + 1] == "6" for command in started)
        )
        self.assertEqual(
            [c[c.index("--round") + 1] for c in started], ["0"] * 4 + ["1"] * 4
        )
        pairs = [
            (c[c.index("--reduce-backend") + 1], c[c.index("--mode") + 1])
            for c in started
        ]
        self.assertEqual(
            sorted(pairs[:4]),
            [("A", "eager"), ("A", "graph"), ("B", "eager"), ("B", "graph")],
        )
        self.assertEqual(
            [m for _, m in pairs[:4]], ["eager", "eager", "graph", "graph"]
        )  # a round finishes a mode first

    def test_every_path_of_the_sweep_is_rooted_in_the_stamped_directory(self):
        started, code = self.run_main([*self.ARGV, "--allow-lossy"])
        self.assertEqual(code, 0)
        self.assertEqual(
            self.sweep.name, f"{Path(self.out).name}_{self.sweep.name[-15:]}"
        )
        raw = self.sweep / "raw_results"
        for command in started:
            self.assertEqual(command[command.index("--raw-results-dir") + 1], str(raw))
            self.assertEqual(
                command[command.index("--stack-dir") + 1], str(raw / "stacks")
            )
        # The summary always follows the rounds, over those raw results and into the same directory.
        (summary,) = self.summarized
        self.assertEqual(
            summary[1:4], ["-m", "sglang.auto_tune.summary_round", str(raw)]
        )
        self.assertEqual(summary[summary.index("--output-dir") + 1], str(self.sweep))
        self.assertIn("--allow-lossy", summary)

    def test_a_raw_results_dir_outside_the_sweep_is_refused_before_anything_is_made(
        self,
    ):
        started, code = self.run_main(
            [*self.ARGV, "--raw-results-dir", "/tmp/elsewhere"]
        )
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))
        self.assertEqual(list(Path(self.out).parent.iterdir()), [])

    def test_a_failed_torchrun_does_not_stop_the_sweep_but_fails_the_exit_code(self):
        started, code = self.run_main(
            self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None
        )
        self.assertEqual(len(started), 8)
        self.assertEqual(code, 1)

    def test_a_failed_torchrun_is_a_note_in_the_raw_results(self):
        self.run_main(self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None)
        notes = read_notes([self.sweep / "raw_results"])
        self.assertEqual(
            [(n["stage"], n["reason"]) for n in notes], [("run failed", "exit code 1")]
        )
        self.assertIn(notes[0]["backend"], ("A", "B"))
        self.assertIn(notes[0]["mode"], ("eager", "graph"))

    def test_bad_arguments_and_an_empty_scan_start_nothing(self):
        for extra in (
            ["--sizes", "1023"],
            ["--n-rounds", "0"],
            ["--seeds", "1"],
            ["--burst", "1"],
            ["--n-iter", "1"],
            ["--spin-time", "0"],
        ):
            started, code = self.run_main([*self.ARGV, *extra])
            self.assertEqual(started, [])
            self.assertNotIn(code, (0, None))
        started, code = self.run_main(self.ARGV, names=())
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))


if __name__ == "__main__":
    unittest.main()
