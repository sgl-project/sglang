"""Tests of the all-reduce launcher: the random pass order, one torchrun per pass and the torchrun command lines.
CPU only, nothing is started:

    cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_run_allreduce.py' -v
"""

import importlib.util
import random
import unittest
from unittest import mock

from sglang.auto_tune import run_allreduce as launcher


class ScheduleTest(unittest.TestCase):
    def passes(self, seed=1, names=("A", "B", "C"), modes=("eager", "graph"), n_runs=2):
        return list(
            launcher.schedule(list(names), list(modes), n_runs, random.Random(seed))
        )

    def test_every_run_has_one_pass_per_mode_and_backend_and_finishes_before_the_next_starts(
        self,
    ):
        passes = self.passes()
        self.assertEqual(len(passes), 2 * 2 * 3)
        for run in range(2):
            for number, mode in enumerate(("eager", "graph")):
                chunk = passes[run * 6 + number * 3 : run * 6 + number * 3 + 3]
                self.assertEqual({(r, m) for r, m, _ in chunk}, {(run, mode)})
                self.assertEqual(sorted(b for _, _, b in chunk), ["A", "B", "C"])

    def test_the_order_is_random_but_a_seed_repeats_it(self):
        self.assertEqual(self.passes(seed=5), self.passes(seed=5))
        orders = {
            tuple(b for _, _, b in self.passes(seed=seed, modes=("eager",), n_runs=1))
            for seed in range(20)
        }
        self.assertGreater(len(orders), 1)


class CommandTest(unittest.TestCase):
    def parse(self, *argv):
        return launcher.create_parser().parse_args(
            ["--tp", "4", "--sizes", "1024", "4096", *argv]
        )

    def test_the_command_runs_one_backend_in_one_mode_under_torchrun(self):
        args = self.parse(
            "--raw-results-dir",
            "out",
            "--ingraph-calls",
            "7",
            "--qr-quant",
            "INT4",
            "--n-iter",
            "5",
        )
        command = launcher.benchmark_command(args, "graph", "pkg.Comm")
        self.assertEqual(command[1:4], ["-m", "torch.distributed.run", "--standalone"])
        self.assertIn("--nproc_per_node=4", command)
        self.assertEqual(
            command[command.index("-m", 4) + 1], "sglang.auto_tune.timed_benchmark"
        )
        self.assertEqual(command[command.index("--reduce-backend") + 1], "pkg.Comm")
        self.assertEqual(command[command.index("--mode") + 1], "graph")
        sizes = command.index("--sizes")
        self.assertEqual(command[sizes + 1 : sizes + 3], ["1024", "4096"])
        self.assertEqual(command[command.index("--ingraph-calls") + 1], "7")
        self.assertEqual(
            command[command.index("--n-iter") + 1], "5"
        )  # the rounds repeat inside the one torchrun
        self.assertEqual(
            command[command.index("--qr-quant") + 1], "INT4"
        )  # the scan options reach the worker

    def test_the_defaults_the_sweep_turns_off_are_passed_on_and_nothing_is_passed_otherwise(
        self,
    ):
        plain = launcher.benchmark_command(self.parse(), "eager", "pkg.Comm")
        self.assertNotIn("--no-device-time", plain)
        self.assertNotIn("--no-default-skips", plain)
        turned_off = launcher.benchmark_command(
            self.parse("--no-device-time", "--no-default-skips"), "eager", "pkg.Comm"
        )
        self.assertIn("--no-device-time", turned_off)
        self.assertIn("--no-default-skips", turned_off)

    @unittest.skipIf(
        importlib.util.find_spec("torch") is None, "timed_benchmark imports torch"
    )
    def test_the_command_is_accepted_by_the_timed_benchmark_parser(self):
        from sglang.auto_tune import timed_benchmark

        for extra in ([], ["--no-device-time", "--no-default-skips"]):
            args = self.parse("--skip", "x", "--n-iter", "4", *extra)
            command = launcher.benchmark_command(args, "eager", "pkg.Comm")
            parsed = timed_benchmark.parse_args(
                command[command.index("sglang.auto_tune.timed_benchmark") + 1 :]
            )
            self.assertEqual(parsed.reduce_backend, "pkg.Comm")
            self.assertEqual(parsed.mode, "eager")
            self.assertEqual(parsed.sizes, [1024, 4096])
            self.assertEqual(parsed.n_iter, 4)
            self.assertEqual(parsed.device_time, not extra)
            self.assertEqual(parsed.default_skips, not extra)


class DevicesTest(unittest.TestCase):
    def test_an_explicit_list_and_its_first_tp_gpus(self):
        self.assertEqual(
            launcher.resolve_devices("4,5,6,7", None), ["4", "5", "6", "7"]
        )
        self.assertEqual(launcher.resolve_devices("4,5,6,7", 2), ["4", "5"])

    def test_a_repeated_gpu_and_a_tp_beyond_the_list_are_refused(self):
        for devices, tp in (("0,0", None), ("0,1", 3), ("", None)):
            with self.assertRaises(SystemExit):
                launcher.resolve_devices(devices, tp)


class MainTest(unittest.TestCase):
    ARGV = ["--devices", "0,1", "--sizes", "1024", "--n-runs", "2", "--n-iter", "3", "--modes", "eager", "graph",
            "--seed", "1", "--raw-results-dir", "out"]  # fmt: skip

    def run_main(self, argv, outcomes=None, names=("A", "B")):
        started = []

        def fake_run(command, timeout_s, devices):
            started.append(command)
            return outcomes(len(started)) if outcomes else None

        with mock.patch.object(launcher, "plan_scanned_backends", return_value={n: object() for n in names}), \
             mock.patch.object(launcher, "run_benchmark", side_effect=fake_run):  # fmt: skip
            try:
                launcher.main(argv)
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        return started, code

    def test_one_torchrun_per_run_mode_and_backend_each_repeating_the_rounds_inside(
        self,
    ):
        started, code = self.run_main(self.ARGV)
        self.assertEqual(code, 0)
        self.assertEqual(
            len(started), 2 * 2 * 2
        )  # runs x modes x backends, not times n_iter
        self.assertTrue(
            all(command[command.index("--n-iter") + 1] == "3" for command in started)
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
        )  # a run finishes a mode first

    def test_a_failed_torchrun_does_not_stop_the_sweep_but_fails_the_exit_code(self):
        started, code = self.run_main(
            self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None
        )
        self.assertEqual(len(started), 8)
        self.assertEqual(code, 1)

    def test_bad_arguments_and_an_empty_scan_start_nothing(self):
        for extra in (["--sizes", "1023"], ["--n-runs", "0"], ["--n-iter", "0"]):
            started, code = self.run_main([*self.ARGV, *extra])
            self.assertEqual(started, [])
            self.assertNotIn(code, (0, None))
        started, code = self.run_main(self.ARGV, names=())
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))


if __name__ == "__main__":
    unittest.main()
