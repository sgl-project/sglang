import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark.steady_prefill import _worker_cpu_sets
from sglang.srt.environ import envs
from sglang.srt.utils.numa_utils import configure_subprocess
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestSteadyPrefillAffinity(unittest.TestCase):
    def test_layout_respects_device_order(self):
        self.assertEqual(
            _worker_cpu_sets("24-35; 0-11", [2, 4], set(range(36))),
            {2: list(range(24, 36)), 4: list(range(12))},
        )

    def test_invalid_layout(self):
        for layout, error in (
            ("0-11", "requires 2 CPU ranges"),
            ("0-11;bad", "Invalid P8_CPU_LAYOUT range"),
            ("0-11;12-22", "must contain 12 CPUs"),
            ("0-11;11-22", "overlaps another NPU"),
            ("0-11;24-35", "outside the launcher's allowed mask"),
        ):
            with self.subTest(layout=layout), self.assertRaisesRegex(ValueError, error):
                _worker_cpu_sets(layout, [0, 1], set(range(24)))

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "requires Linux affinity")
    def test_launch_inherits_rank_mask_and_restores_parent(self):
        original = os.sched_getaffinity(0)
        if len(original) < 2:
            self.skipTest("requires at least two available CPUs")

        args = SimpleNamespace(numa_node=None)
        cpu0, cpu1 = sorted(original)[:2]
        layout = json.dumps({0: [cpu0], 1: [cpu1]})
        read_mask = (
            "import os, json; print(json.dumps(sorted(os.sched_getaffinity(0))))"
        )

        with envs.SGLANG_NUMA_BIND_V2.override(False):
            with patch.dict(os.environ, {"SGLANG_BENCH_WORKER_CPU_SETS": layout}):
                for device, cpu in enumerate((cpu0, cpu1)):
                    with configure_subprocess(args, device):
                        child_mask = json.loads(
                            subprocess.check_output([sys.executable, "-c", read_mask])
                        )
                        self.assertEqual(child_mask, [cpu])
                    self.assertEqual(os.sched_getaffinity(0), original)

                with self.assertRaisesRegex(RuntimeError, "spawn failed"):
                    with configure_subprocess(args, 0):
                        raise RuntimeError("spawn failed")
                self.assertEqual(os.sched_getaffinity(0), original)

            with configure_subprocess(args, 0):
                self.assertEqual(os.sched_getaffinity(0), original)


if __name__ == "__main__":
    unittest.main()
