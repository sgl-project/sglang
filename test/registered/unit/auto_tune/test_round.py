"""Tests of one round: the random pass order, the torchrun command lines, the GPU list, the notes and the raw results
that a round writes. CPU only, nothing is started or opened:

    python3 test/registered/unit/auto_tune/test_round.py
"""

import random
import tempfile
import unittest
from unittest import mock

from sglang.auto_tune import all_reduce_worker
from sglang.auto_tune import round as round_
from sglang.auto_tune.round import read_notes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class ScheduleTest(CustomTestCase):
    def passes(self, seed=1, names=("A", "B", "C"), modes=("eager", "graph")):
        return list(round_.schedule(list(names), list(modes), random.Random(seed)))

    def test_a_round_has_one_pass_per_mode_and_backend_and_finishes_a_mode_before_the_next(
        self,
    ):
        passes = self.passes()
        self.assertEqual(len(passes), 2 * 3)
        for number, mode in enumerate(("eager", "graph")):
            chunk = passes[number * 3 : number * 3 + 3]
            self.assertEqual({m for m, _ in chunk}, {mode})
            self.assertEqual(sorted(b for _, b in chunk), ["A", "B", "C"])

    def test_the_order_is_random_but_a_seed_repeats_it(self):
        self.assertEqual(self.passes(seed=5), self.passes(seed=5))
        orders = {
            tuple(b for _, b in self.passes(seed=seed, modes=("eager",)))
            for seed in range(20)
        }
        self.assertGreater(len(orders), 1)


class CommandTest(CustomTestCase):
    def parse(self, *argv):
        return round_.create_parser().parse_args(
            ["--tp", "4", "--sizes", "1024", "4096", *argv]
        )

    def value(self, command, flag):
        return command[command.index(flag) + 1]

    def test_the_command_runs_one_backend_in_one_mode_under_torchrun(self):
        args = self.parse(
            "--raw-results-dir", "out", "--ingraph-calls", "7", "--qr-quant", "INT4", "--n-iter", "6", "--burst",
            "3", "--spin-time", "750",
        )  # fmt: skip
        command = round_._benchmark_command(args, 2, "graph", "pkg.Comm", 4)
        self.assertEqual(command[1:4], ["-m", "torch.distributed.run", "--standalone"])
        self.assertIn("--nproc_per_node=4", command)
        self.assertEqual(
            command[command.index("-m", 4) + 1], "sglang.auto_tune.all_reduce_worker"
        )
        sizes = command.index("--sizes")
        self.assertEqual(command[sizes + 1 : sizes + 3], ["1024", "4096"])
        self.assertEqual(
            {flag: self.value(command, flag) for flag in ("--reduce-backend", "--mode", "--round", "--ingraph-calls",
                                                          "--n-iter", "--burst", "--spin-time", "--qr-quant")},
            {"--reduce-backend": "pkg.Comm", "--mode": "graph", "--round": "2", "--ingraph-calls": "7",
             "--n-iter": "6", "--burst": "3", "--spin-time": "750", "--qr-quant": "INT4"},
        )  # fmt: skip

    def test_both_caps_are_lifted_by_default_so_the_two_classes_meet_at_every_size(
        self,
    ):
        args = self.parse()
        self.assertEqual(
            (args.ignore_acr_max_size, args.ignore_scr_max_size), (True, True)
        )
        command = round_._benchmark_command(args, 0, "eager", "pkg.Comm", 4)
        self.assertEqual(self.value(command, "--ignore-acr-max-size"), "1")
        self.assertEqual(self.value(command, "--ignore-scr-max-size"), "1")
        off = self.parse("--ignore-scr-max-size", "0")
        self.assertEqual(
            self.value(
                round_._benchmark_command(off, 0, "eager", "pkg.Comm", 4),
                "--ignore-scr-max-size",
            ),
            "0",
        )

    def test_only_the_trees_the_sweep_named_are_passed_on(self):
        command = round_._benchmark_command(
            self.parse("--sglang-dir", "s"), 0, "eager", "pkg.Comm", 4
        )
        self.assertEqual(self.value(command, "--sglang-dir"), "s")
        self.assertNotIn("--aiter-dir", command)

    def test_the_command_is_accepted_by_the_all_reduce_backend_parser(self):
        args = self.parse(
            "--skip", "x", "--n-iter", "4", "--burst", "2", "--sglang-dir", "s"
        )
        command = round_._benchmark_command(args, 1, "eager", "pkg.Comm", 4)
        parsed = all_reduce_worker.parse_args(
            command[command.index("sglang.auto_tune.all_reduce_worker") + 1 :]
        )
        self.assertEqual(parsed.reduce_backend, "pkg.Comm")
        self.assertEqual(parsed.mode, "eager")
        self.assertEqual(parsed.sizes, [1024, 4096])
        self.assertEqual((parsed.round, parsed.n_iter, parsed.burst), (1, 4, 2))
        self.assertEqual(parsed.spin_time, 500.0)
        self.assertEqual(parsed.skip, [["x"]])


class DevicesTest(CustomTestCase):
    def test_an_explicit_list_and_its_first_tp_gpus(self):
        self.assertEqual(round_._resolve_devices("4,5,6,7", None), ["4", "5", "6", "7"])
        self.assertEqual(round_._resolve_devices("4,5,6,7", 2), ["4", "5"])

    def test_a_repeated_gpu_and_a_tp_beyond_the_list_are_refused(self):
        for devices, tp in (("0,0", None), ("0,1", 3), ("", None)):
            with self.assertRaises(SystemExit):
                round_._resolve_devices(devices, tp)


class RoundMainTest(CustomTestCase):
    ARGV = ["--devices", "0,1", "--sizes", "1024", "--n-iter", "6", "--modes", "eager", "graph", "--seed", "1",
            "--round", "3", "--sglang-dir", "s", "--raw-results-dir", "out"]  # fmt: skip

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = tmp.name

    def run_main(self, argv, outcomes=None, names=("A", "B")):
        argv = [self.out if word == "out" else word for word in argv]
        started = []

        def fake_run(command, timeout_s, devices):
            started.append(command)
            return outcomes(len(started)) if outcomes else None

        with mock.patch.object(round_, "check_supported_architecture", return_value="gfx950"), \
             mock.patch.object(round_, "plan_scanned_backends", return_value={n: object() for n in names}), \
             mock.patch.object(round_, "_run_benchmark", side_effect=fake_run):  # fmt: skip
            try:
                round_.main(argv)
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        return started, code

    def test_one_torchrun_per_mode_and_backend_all_with_the_given_round_index(self):
        started, code = self.run_main(self.ARGV)
        self.assertEqual(code, 0)
        self.assertEqual(len(started), 2 * 2)  # modes x backends
        self.assertEqual({c[c.index("--round") + 1] for c in started}, {"3"})
        self.assertEqual(
            [c[c.index("--mode") + 1] for c in started],
            ["eager", "eager", "graph", "graph"],
        )  # a mode is finished first

    def test_a_failed_torchrun_does_not_stop_the_round_but_fails_the_exit_code(self):
        started, code = self.run_main(
            self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None
        )
        self.assertEqual(len(started), 4)
        self.assertEqual(code, 1)

    def test_a_failed_torchrun_is_a_note_in_the_raw_results(self):
        self.run_main(self.ARGV, outcomes=lambda n: "exit code 1" if n == 2 else None)
        notes = read_notes([self.out])
        self.assertEqual(
            [(n["stage"], n["reason"]) for n in notes], [("run failed", "exit code 1")]
        )
        self.assertIn(notes[0]["backend"], ("A", "B"))
        self.assertIn(notes[0]["mode"], ("eager", "graph"))

    def test_bad_arguments_and_an_empty_scan_start_nothing(self):
        for extra in (
            ["--sizes", "1023"],
            ["--burst", "1"],
            ["--n-iter", "1"],
            ["--spin-time", "0"],
        ):
            started, code = self.run_main([*self.ARGV, *extra])
            self.assertEqual(started, [])
            self.assertNotIn(code, (0, None))
        # Neither tree named: there is nothing to scan, so there is nothing to time.
        started, code = self.run_main(
            [w for w in self.ARGV if w not in ("--sglang-dir", "s")]
        )
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))
        started, code = self.run_main(self.ARGV, names=())
        self.assertEqual(started, [])
        self.assertNotIn(code, (0, None))

    def test_without_sizes_every_default_size_is_timed(self):
        started, code = self.run_main(
            [w for w in self.ARGV if w not in ("--sizes", "1024")]
        )
        self.assertEqual(code, 0)
        command = started[0]
        sizes = command[command.index("--sizes") + 1 : command.index("--ingraph-calls")]
        self.assertEqual(
            (sizes[0], sizes[-1], len(sizes)), ("32768", str(256 * 1024 * 1024), 14)
        )


class PlanNotesTest(CustomTestCase):
    """The classes the plan leaves out are written to the notes, with the reason, when a raw dir is given."""

    ARGS = dict(
        aiter_dir="a", sglang_dir="s", qr_quant="FP",
        ignore_acr_max_size=False, ignore_scr_max_size=False, qr_cast_bf16_to_fp16=True, skip=(),
    )  # fmt: skip

    def plan(self, raw_dir):
        planned = (
            {},
            ("pkg.Named (skipped: named in --skip)", "pkg.Bare"),
            (),
            ("pkg.Lossy (INT4 is not one of its regimes: FP8; no lossless default)",),
        )
        with mock.patch.object(round_, "scan_aiter"), \
             mock.patch.object(round_, "scan_sglang"), \
             mock.patch.object(round_, "backend_plan", return_value=planned):  # fmt: skip
            round_.plan_scanned_backends(**self.ARGS, raw_results_dir=raw_dir)

    def test_the_classes_left_out_are_written_with_their_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.plan(tmp)
            notes = read_notes([tmp])
            self.assertEqual(
                [(n["backend"], n["mode"], n["stage"], n["reason"]) for n in notes],
                [
                    ("pkg.Named", "", "not planned", "named in --skip"),
                    ("pkg.Bare", "", "not planned", "no collective method the tuner can call"),
                    ("pkg.Lossy", "", "left out by quant",
                     "INT4 is not one of its regimes: FP8; no lossless default"),
                ],
            )  # fmt: skip

    def test_without_a_raw_results_dir_nothing_is_written(self):
        with mock.patch.object(round_, "add_note") as add:
            self.plan(None)
        add.assert_not_called()


class SupportedArchitectureTest(CustomTestCase):
    """The tuner rejects architectures other than gfx942 and gfx950 up front."""

    def test_supported_architectures_pass(self):
        for arch in ("gfx942", "gfx950"):
            with mock.patch.object(round_, "detect_gpu_arch", return_value=arch):
                self.assertEqual(round_.check_supported_architecture(), arch)

    def test_unsupported_architectures_raise_not_implemented(self):
        for arch in ("gfx1250", "cuda", "unknown"):
            with mock.patch.object(round_, "detect_gpu_arch", return_value=arch):
                with self.assertRaises(NotImplementedError):
                    round_.check_supported_architecture()


if __name__ == "__main__":
    unittest.main()
