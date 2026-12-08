"""Tests of the all-reduce launcher: the rotation of the backend order and the torchrun command lines. CPU only,
nothing is started:

    cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_run_allreduce.py' -v
"""

import importlib.util
import unittest
from unittest import mock

from sglang.auto_tune import run_allreduce as launcher

BACKENDS = {"A": object(), "B": object(), "C": object()}


class RotationTest(unittest.TestCase):
    def test_every_run_starts_one_place_further(self):
        self.assertEqual(launcher.rotated(["A", "B", "C"], 0), ["A", "B", "C"])
        self.assertEqual(launcher.rotated(["A", "B", "C"], 1), ["B", "C", "A"])
        self.assertEqual(launcher.rotated(["A", "B", "C"], 2), ["C", "A", "B"])
        self.assertEqual(launcher.rotated(["A", "B", "C"], 3), ["A", "B", "C"])

    def test_every_backend_is_first_and_last_equally_often_over_a_full_cycle(self):
        orders = [launcher.rotated(["A", "B", "C"], run) for run in range(3)]
        self.assertEqual(sorted(order[0] for order in orders), ["A", "B", "C"])
        self.assertEqual(sorted(order[-1] for order in orders), ["A", "B", "C"])

    def test_a_run_finishes_its_modes_before_the_next_run_starts(self):
        jobs = list(launcher.schedule(["A", "B"], ["eager", "graph"], 2))
        self.assertEqual(
            jobs,
            [
                (0, "eager", "A"), (0, "eager", "B"), (0, "graph", "A"), (0, "graph", "B"),
                (1, "eager", "B"), (1, "eager", "A"), (1, "graph", "B"), (1, "graph", "A"),
            ],
        )  # fmt: skip


class CommandTest(unittest.TestCase):
    def parse(self, *argv):
        return launcher.create_parser().parse_args(["--tp", "4", "--sizes", "1024", "4096", *argv])

    def test_the_command_runs_one_backend_in_one_mode_under_torchrun(self):
        args = self.parse("--raw-results-dir", "out", "--ingraph-calls", "7", "--qr-quant", "INT4")
        command = launcher.benchmark_command(args, "graph", "pkg.Comm")
        self.assertEqual(command[1:4], ["-m", "torch.distributed.run", "--standalone"])
        self.assertIn("--nproc_per_node=4", command)
        self.assertEqual(command[command.index("-m", 4) + 1], "sglang.auto_tune.timed_benchmark")
        self.assertEqual(command[command.index("--reduce-backend") + 1], "pkg.Comm")
        self.assertEqual(command[command.index("--mode") + 1], "graph")
        sizes = command.index("--sizes")
        self.assertEqual(command[sizes + 1 : sizes + 3], ["1024", "4096"])
        self.assertEqual(command[command.index("--ingraph-calls") + 1], "7")
        self.assertEqual(command[command.index("--raw-results-dir") + 1], "out")
        self.assertEqual(command[command.index("--qr-quant") + 1], "INT4")  # the scan options reach the worker

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "timed_benchmark imports torch")
    def test_the_command_is_accepted_by_the_timed_benchmark_parser(self):
        from sglang.auto_tune import timed_benchmark

        command = launcher.benchmark_command(self.parse("--skip", "x"), "eager", "pkg.Comm")
        tail = command[command.index("sglang.auto_tune.timed_benchmark") + 1 :]
        parsed = timed_benchmark.parse_args(tail)
        self.assertEqual(parsed.reduce_backend, "pkg.Comm")
        self.assertEqual(parsed.mode, "eager")
        self.assertEqual(parsed.sizes, [1024, 4096])


class MainTest(unittest.TestCase):
    ARGV = ["--tp", "2", "--sizes", "1024", "--runs", "3", "--modes", "eager", "graph"]

    def run_main(self, argv, outcomes=None, names=("A", "B", "C")):
        started = []

        def fake_run(command, timeout_s):
            started.append((command[command.index("--reduce-backend") + 1], command[command.index("--mode") + 1]))
            return outcomes(len(started)) if outcomes else None

        with mock.patch.object(launcher, "plan_scanned_backends", return_value={n: object() for n in names}), \
             mock.patch.object(launcher, "run_benchmark", side_effect=fake_run):  # fmt: skip
            try:
                launcher.main(argv)
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        return started, code

    def test_all_jobs_are_started_in_the_rotated_order(self):
        started, code = self.run_main(self.ARGV)
        self.assertEqual(code, 0)
        self.assertEqual(len(started), 3 * 2 * 3)
        self.assertEqual([b for b, m in started[:3]], ["A", "B", "C"])
        self.assertEqual([b for b, m in started[6:9]], ["B", "C", "A"])
        self.assertEqual([b for b, m in started[12:15]], ["C", "A", "B"])

    def test_a_failed_backend_does_not_stop_the_sweep_but_fails_the_exit_code(self):
        started, code = self.run_main(self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None)
        self.assertEqual(len(started), 18)
        self.assertEqual(code, 1)

    def test_bad_arguments_and_an_empty_scan_start_nothing(self):
        for argv in (["--tp", "2", "--sizes", "1023"], ["--tp", "2", "--sizes", "1024", "--runs", "0"]):
            started, code = self.run_main(argv)
            self.assertEqual(started, [])
            self.assertNotIn(code, (0, None))
        started, code = self.run_main(self.ARGV, names=())
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))


if __name__ == "__main__":
    unittest.main()
