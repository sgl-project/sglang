"""How many CPUs a process may keep busy: affinity capped by its cgroup CPU quota."""

import os
import tempfile
import unittest
from unittest.mock import patch

from sglang.srt.utils import process
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAvailableCpuCount(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name

    def _write(self, relative: str, content: str) -> None:
        path = os.path.join(self.root, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)

    def _quota(
        self,
        proc_cgroup: str,
        *,
        v2_root: str = "/",
        v1_root: str = "/",
        extra_mounts: str = "",
    ):
        """Mount the v2 hierarchy's `v2_root` at fs and the v1 cpu one's at fs/cpu."""
        fs = os.path.join(self.root, "fs")
        self._write("proc_self_cgroup", proc_cgroup)
        self._write(
            "proc_self_mountinfo",
            f"30 25 0:26 {v2_root} {fs} rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
            f"31 25 0:27 {v1_root} {fs}/cpu rw,nosuid shared:5 - cgroup cgroup rw,cpu,cpuacct\n"
            "32 25 0:28 / /proc rw - proc proc rw\n" + extra_mounts,
        )
        return process._cgroup_cpu_quota(
            proc_cgroup=os.path.join(self.root, "proc_self_cgroup"),
            mountinfo=os.path.join(self.root, "proc_self_mountinfo"),
        )

    def test_cgroup2_takes_the_tightest_quota_on_the_path(self):
        """A limit on a parent cgroup binds a child that sets a looser one."""
        self._write("fs/cpu.max", "max 100000\n")
        self._write("fs/pod/cpu.max", "400000 100000\n")
        self._write("fs/pod/container/cpu.max", "800000 100000\n")
        self.assertEqual(self._quota("0::/pod/container\n"), 4.0)

    def test_container_view_reads_its_own_root(self):
        """Inside a cgroup namespace the process sits at "/" and its limit is at the root."""
        self._write("fs/cpu.max", "250000 100000\n")
        self.assertEqual(self._quota("0::/\n"), 2.5)

    def test_mounted_subtree_reads_the_limit_below_its_root(self):
        """A container that mounts its pod's cgroup subtree still finds its own limit.

        With /host/pod mounted at the cgroup root and the process in
        /host/pod/worker, the limit lives in <mount>/worker, not <mount>/host/pod/worker.
        """
        self._write("fs/cpu.max", "max 100000\n")
        self._write("fs/worker/cpu.max", "100000 100000\n")
        self.assertEqual(self._quota("0::/host/pod/worker\n", v2_root="/host/pod"), 1.0)

    def test_a_subtree_mount_does_not_hide_a_limit_on_a_parent(self):
        """With the whole hierarchy and the process's own subtree both mounted,
        the limit on a parent, visible only through the whole one, still binds."""
        self._write("fs/cpu.max", "max 100000\n")
        self._write("fs/pod/cpu.max", "100000 100000\n")
        self._write("fs/pod/worker/cpu.max", "max 100000\n")
        self._write("worker/cpu.max", "max 100000\n")
        worker = os.path.join(self.root, "worker")
        own_subtree = (
            f"33 25 0:26 /pod/worker {worker} rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
        )
        quota = self._quota("0::/pod/worker\n", extra_mounts=own_subtree)
        self.assertEqual(quota, 1.0)

    def test_unlimited_cgroups_have_no_quota(self):
        self._write("fs/cpu.max", "max 100000\n")
        self._write("fs/cpu/cpu.cfs_quota_us", "-1\n")
        self._write("fs/cpu/cpu.cfs_period_us", "100000\n")
        self.assertIsNone(self._quota("0::/\n4:cpu,cpuacct:/\n"))

    def test_cgroup1_quota(self):
        self._write("fs/cpu/job/cpu.cfs_quota_us", "150000\n")
        self._write("fs/cpu/job/cpu.cfs_period_us", "100000\n")
        self.assertEqual(self._quota("4:cpu,cpuacct:/job\n3:memory:/job\n"), 1.5)

    def test_count_rounds_a_partial_quota_up_and_never_exceeds_affinity(self):
        with patch.object(
            process.os, "sched_getaffinity", return_value=set(range(8)), create=True
        ):
            with patch.object(process, "_cgroup_cpu_quota", return_value=1.5):
                self.assertEqual(process.available_cpu_count(), 2)
            with patch.object(process, "_cgroup_cpu_quota", return_value=64.0):
                self.assertEqual(process.available_cpu_count(), 8)


if __name__ == "__main__":
    unittest.main()
