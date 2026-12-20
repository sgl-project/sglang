"""Exercise runner telemetry without importing the GPU runtime."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[2] / "python/sglang/test/ci/runner_cpu.py"
spec = importlib.util.spec_from_file_location("runner_cpu", MODULE)
cpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpu)


class RunnerCPU(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sample(self, files):
        for path, value in files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value)
        stop = threading.Event()
        stop.set()
        with contextlib.redirect_stderr(io.StringIO()) as log:
            cpu._collect(stop, self.root / "proc", self.root / "cg")
        line = log.getvalue()
        self.assertTrue(line.startswith("[RUNNER_CPU_V1] "))
        return json.loads(line.split(" ", 1)[1])

    def test_unified(self):
        row = self.sample(
            {
                "proc/self/cgroup": "0::/job",
                "proc/sys/kernel/random/boot_id": "private",
                "proc/pressure/cpu": "some avg10=1.00 total=125\nfull avg10=0 total=12",
                "cg/job/cpu.pressure": "some avg10=1 total=83",
                "cg/job/cpu.stat": "nr_periods 15\nnr_throttled 3\nthrottled_usec 200",
                "cg/job/cpu.max": "max 100000",
                "cg/job/cpuset.cpus.effective": "1,3-5",
            }
        )
        self.assertRegex(row.pop("boot"), "^[a-f0-9]{24}$")
        self.assertEqual(
            row,
            dict(
                cpus="1,3-5",
                quota_us=-1,
                period_us=100000,
                periods=15,
                throttled=3,
                throttled_us=200,
                host_some_us=125,
                some_us=83,
            ),
        )

    def test_separate_controllers(self):
        row = self.sample(
            {
                "proc/self/cgroup": "2:cpu,cpuacct:/abc\n3:cpuset:/xyz",
                "cg/cpu/abc/cpu.stat": "throttled_time 1234000",
                "cg/cpu/abc/cpu.cfs_quota_us": "150000",
                "cg/cpu/abc/cpu.cfs_period_us": "100000",
                "cg/cpuset/xyz/cpuset.cpus": "0-7",
            }
        )
        self.assertEqual(
            (row["throttled_us"], row["quota_us"], row["cpus"]), (1234, 150000, "0-7")
        )
        self.assertIsNone(row["some_us"])

    def test_missing_files(self):
        row = self.sample({"proc/self/status": "Cpus_allowed_list:\t5-8"})
        self.assertEqual(row.pop("cpus"), "5-8")
        self.assertTrue(all(value is None for value in row.values()))

    def test_suite_exception_stops_sampler(self):
        seen = []

        def wait(stop):
            seen.append(stop)
            stop.wait(2)

        with (
            patch.object(cpu.sys, "platform", "linux"),
            patch.dict(os.environ, {"SGLANG_IS_IN_CI": "1"}, clear=True),
            patch.object(cpu, "_collect", wait),
        ):
            with (
                self.assertRaisesRegex(ValueError, "test failure"),
                cpu.sample_runner(),
            ):
                raise ValueError("test failure")
        self.assertTrue(seen[0].is_set())

    def test_local_run_is_quiet(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(cpu, "_collect") as collect,
            cpu.sample_runner(),
        ):
            pass
        collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
