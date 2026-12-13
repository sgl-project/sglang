"""CPU memory availability and capacity queries under cgroup v2/v1 hierarchies."""

import functools
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.srt.mem_cache import host_memory
from sglang.srt.utils import device as device_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_GIB = 1 << 30
_MIB = 1 << 20


class TestCpuMemoryCgroup(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.proc = self.root / "proc"
        (self.proc / "self").mkdir(parents=True)
        self.mount = self.root / "cgroup"
        self.mount.mkdir()

    def _configure(
        self, membership="/job_42/step_0/task_0", *, mount_root="/", v1=False
    ):
        controllers = "memory" if v1 else ""
        (self.proc / "self/cgroup").write_text(f"0:{controllers}:{membership}\n")
        filesystem = "cgroup" if v1 else "cgroup2"
        options = "rw,memory" if v1 else "rw"
        (self.proc / "self/mountinfo").write_text(
            f"1 0 0:1 {mount_root} {self.mount} rw - {filesystem} cgroup {options}\n"
        )

    def _memory(
        self, path, usage, maximum="max", high="max", *, v1=False, stat=None, minimum=0
    ):
        directory = self.mount / path
        directory.mkdir(parents=True, exist_ok=True)
        files = (
            {"memory.limit_in_bytes": maximum, "memory.usage_in_bytes": usage}
            if v1
            else {
                "memory.max": maximum,
                "memory.high": high,
                "memory.current": usage,
                "memory.min": minimum,
            }
        )
        prefix = "total_" if v1 else ""
        stat_map = {f"{prefix}active_file": 0, f"{prefix}inactive_file": 0} | (
            stat or {}
        )
        files["memory.stat"] = "".join(
            f"{key} {value}\n" for key, value in stat_map.items()
        )
        for name, value in files.items():
            (directory / name).write_text(str(value))

    def test_free_memory_walks_v2_ancestors_and_credits_reclaimable_page_cache(self):
        """A nested Slurm/systemd cgroup caps an unlimited leaf, and clean page
        cache from checkpoint reads stays available under the cap."""
        self._configure("/system.slice/slurmstepd.scope/job_42/step_0/task_0")
        self._memory("system.slice/slurmstepd.scope/job_42/step_0/task_0", 10 * _GIB)
        self._memory("system.slice/slurmstepd.scope/job_42/step_0", 10 * _GIB)
        self._memory(
            "system.slice/slurmstepd.scope/job_42",
            usage=56 * _GIB,
            maximum=64 * _GIB,
            stat={"active_file": 16 * _GIB, "inactive_file": 24 * _GIB},
        )

        with (
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=512 * _GIB),
            ),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(host_memory._cgroup_memory_headroom, self.proc),
            ),
        ):
            # Effective usage = 56 GiB - (16 + 24) GiB = 16 GiB => 48 GiB free.
            self.assertEqual(device_utils.get_free_cpu_memory(), 48 * _GIB)

    def test_free_memory_honors_v1_hierarchy_and_high_limit(self):
        self._configure("/kubepods/pod0/container0", v1=True)
        self._memory(
            "kubepods/pod0/container0",
            usage=12 * _GIB,
            maximum=2**63 - 4096,
            v1=True,
        )
        self._memory(
            "kubepods/pod0",
            usage=40 * _GIB,
            maximum=48 * _GIB,
            v1=True,
            stat={"total_active_file": 4 * _GIB, "total_inactive_file": 8 * _GIB},
        )
        with (
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=256 * _GIB),
            ),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(host_memory._cgroup_memory_headroom, self.proc),
            ),
        ):
            # Effective usage = 40 - 12 = 28 GiB => 20 GiB headroom.
            self.assertEqual(device_utils.get_free_cpu_memory(), 20 * _GIB)

        self._configure("/task/worker")
        self._memory("task/worker", usage=10 * _GIB, maximum=64 * _GIB, high=30 * _GIB)
        with (
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=256 * _GIB),
            ),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(host_memory._cgroup_memory_headroom, self.proc),
            ),
        ):
            self.assertEqual(device_utils.get_free_cpu_memory(), 20 * _GIB)

    def test_free_memory_falls_back_when_cgroup_is_unreadable(self):
        self._configure("/system.slice/engine.scope")
        # No cgroup directory created under mount => _cgroup_memory_headroom raises.
        with (
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(host_memory._cgroup_memory_headroom, self.proc),
            ),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(available=128 * _GIB),
            ),
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=128 * _GIB),
            ),
        ):
            self.assertEqual(device_utils.get_free_cpu_memory(), 128 * _GIB)

    def test_capacity_walks_v2_and_v1_hierarchy_and_splits_by_numa_nodes(self):
        self._configure("/system.slice/slurmstepd.scope/job_42/step_0/task_0")
        self._memory("system.slice/slurmstepd.scope/job_42/step_0/task_0", 1 * _GIB)
        self._memory("system.slice/slurmstepd.scope/job_42/step_0", 1 * _GIB)
        self._memory(
            "system.slice/slurmstepd.scope/job_42", usage=1 * _GIB, maximum=96 * _GIB
        )

        with (
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": ""}),
            patch.object(device_utils, "get_cpu_ids_by_node", return_value=[[0], [1]]),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(total=512 * _GIB),
            ),
            patch.object(
                host_memory,
                "cgroup_memory_limit_bytes",
                functools.partial(host_memory.cgroup_memory_limit_bytes, self.proc),
            ),
        ):
            self.assertEqual(
                device_utils.get_cpu_memory_capacity(),
                float((96 * _GIB // 2) // _MIB),
            )

        # cgroup v1 unlimited sentinel leaves host total intact.
        self._configure("/kubepods/pod0", v1=True)
        self._memory("kubepods/pod0", usage=1 * _GIB, maximum=2**63 - 4096, v1=True)
        with (
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": ""}),
            patch.object(device_utils, "get_cpu_ids_by_node", return_value=[[0]]),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(total=128 * _GIB),
            ),
            patch.object(
                host_memory,
                "cgroup_memory_limit_bytes",
                functools.partial(host_memory.cgroup_memory_limit_bytes, self.proc),
            ),
        ):
            self.assertEqual(
                device_utils.get_cpu_memory_capacity(),
                float((128 * _GIB) // _MIB),
            )

    def test_capacity_falls_back_when_cgroup_is_unreadable_and_honors_omp_bind(self):
        self._configure("/system.slice/engine.scope")
        with (
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": ""}),
            patch.object(device_utils, "get_cpu_ids_by_node", return_value=[[0]]),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(total=64 * _GIB),
            ),
            patch.object(
                host_memory,
                "cgroup_memory_limit_bytes",
                functools.partial(host_memory.cgroup_memory_limit_bytes, self.proc),
            ),
        ):
            self.assertEqual(
                device_utils.get_cpu_memory_capacity(), float((64 * _GIB) // _MIB)
            )

        with patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": "0-15"}):
            self.assertIsNone(device_utils.get_cpu_memory_capacity())

    def test_permission_error_and_missing_procfs_fall_back_to_host_memory(self):
        missing = self.root / "no_proc"
        with (
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": ""}),
            patch.object(device_utils, "get_cpu_ids_by_node", return_value=[[0]]),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(available=40 * _GIB, total=64 * _GIB),
            ),
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=40 * _GIB, total=64 * _GIB),
            ),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(host_memory._cgroup_memory_headroom, missing),
            ),
            patch.object(
                host_memory,
                "cgroup_memory_limit_bytes",
                functools.partial(host_memory.cgroup_memory_limit_bytes, missing),
            ),
        ):
            self.assertEqual(device_utils.get_free_cpu_memory(), 40 * _GIB)
            self.assertEqual(
                device_utils.get_cpu_memory_capacity(), float((64 * _GIB) // _MIB)
            )

        with (
            patch.dict(os.environ, {"SGLANG_CPU_OMP_THREADS_BIND": ""}),
            patch.object(device_utils, "get_cpu_ids_by_node", return_value=[[0]]),
            patch.object(
                device_utils.psutil,
                "virtual_memory",
                return_value=Mock(available=40 * _GIB, total=64 * _GIB),
            ),
            patch.object(
                host_memory,
                "host_memory_headroom_bytes",
                side_effect=PermissionError("denied"),
            ),
            patch.object(
                host_memory,
                "cgroup_memory_limit_bytes",
                side_effect=PermissionError("denied"),
            ),
        ):
            self.assertEqual(device_utils.get_free_cpu_memory(), 40 * _GIB)
            self.assertEqual(
                device_utils.get_cpu_memory_capacity(), float((64 * _GIB) // _MIB)
            )


if __name__ == "__main__":
    unittest.main()
