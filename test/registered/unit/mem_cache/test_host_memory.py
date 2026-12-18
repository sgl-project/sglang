"""Exercise container and ancestor budgets using synthetic procfs/cgroup files."""

import functools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.srt.mem_cache import host_memory
from sglang.test.ci.ci_register import register_cpu_ci

_cgroup_memory_headroom = host_memory._cgroup_memory_headroom

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class TestHostMemory(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # This host's own watermark boost must not leak into the cgroup arithmetic.
        unboosted = patch.object(host_memory, "watermark_boost_hidden_bytes", return_value=0)
        unboosted.start()
        self.addCleanup(unboosted.stop)
        self.root = Path(self.temp.name)
        self.proc = self.root / "proc"
        (self.proc / "self").mkdir(parents=True)
        self.mount = self.root / "cgroup mount"
        self.mount.mkdir()

    def configure(
        self, membership="/task/engine", mount_root="/", v1=False, controller="memory"
    ):
        controllers = controller if v1 else ""
        (self.proc / "self/cgroup").write_text(f"0:{controllers}:{membership}\n")
        filesystem = "cgroup" if v1 else "cgroup2"
        options = f"rw,{controller}" if v1 else "rw"
        escaped = str(self.mount).replace(" ", r"\040")
        (self.proc / "self/mountinfo").write_text(
            f"1 0 0:1 {mount_root} {escaped} rw - {filesystem} cgroup {options}\n"
        )

    def write_files(self, path, files):
        directory = self.mount / path
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in files.items():
            (directory / name).write_text(str(value))

    def memory(
        self, path, usage, maximum="max", high="max", v1=False, stat=None, minimum=0
    ):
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
        stat = {f"{prefix}active_file": 0, f"{prefix}inactive_file": 0} | (stat or {})
        files["memory.stat"] = "".join(
            f"{key} {value}\n" for key, value in stat.items()
        )
        self.write_files(path, files)

    def hugetlb(self, path, usage, maximum="max", label="2MB", v1=False):
        prefix = f"hugetlb.{label}"
        self.write_files(
            path,
            {f"{prefix}.limit_in_bytes": maximum, f"{prefix}.usage_in_bytes": usage}
            if v1
            else {f"{prefix}.max": maximum, f"{prefix}.current": usage},
        )

    def hugetlb_headroom(self, page_size=2 * 1024**2):
        return host_memory.cgroup_hugetlb_headroom_bytes(page_size, self.proc)

    def test_v2_parent_and_high_limits(self):
        self.configure()
        self.memory("task/engine", 100)
        for maximum, high, usage, expected in [
            (1000, "max", 300, 700),
            (1000, 600, 300, 300),
            ("max", 600, 700, 0),
            ("max", "max", 300, None),
        ]:
            with self.subTest(maximum=maximum, high=high):
                self.memory("task", usage, maximum, high)
                self.assertEqual(
                    host_memory._cgroup_memory_headroom(self.proc), expected
                )
        self.memory("task", 100, 1000)
        self.memory("task/engine", 100, 250)
        self.assertEqual(host_memory._cgroup_memory_headroom(self.proc), 150)

    def test_mount_subtree_and_cgroup_namespace(self):
        self.memory("engine", 100, 900)
        self.memory("", 300, 1000)
        for membership in ["/host/task/engine", "/engine"]:
            with self.subTest(membership=membership):
                self.configure(membership, mount_root="/host/task")
                self.assertEqual(host_memory._cgroup_memory_headroom(self.proc), 700)

    def test_v1_parent_limit_and_unlimited_sentinel(self):
        self.configure(v1=True)
        self.memory("task/engine", 100, 2**63 - 4096, v1=True)
        self.memory("task", 400, 1000, v1=True)
        self.assertEqual(host_memory._cgroup_memory_headroom(self.proc), 600)

    def test_reclaimable_page_cache_is_not_used(self):
        """Page cache charged to the cgroup, such as a checkpoint just read, is
        reclaimed under the limit and must not shrink the headroom. Shared
        memory is counted in file/cache but cannot be reclaimed."""
        v2 = {"file": 700, "shmem": 200, "active_file": 200, "inactive_file": 300}
        v1 = {
            "cache": 700,
            "shmem": 200,
            "active_file": 0,
            "inactive_file": 0,
            "total_active_file": 200,
            "total_inactive_file": 300,
        }
        for is_v1, stat, usage, expected in [
            (False, v2, 900, 600),
            (True, v1, 900, 600),
            # v1 usage is approximate and may trail the cache counters.
            (True, v1, 400, 1000),
        ]:
            with self.subTest(v1=is_v1, usage=usage):
                self.configure(v1=is_v1)
                self.memory("task/engine", usage, 1000, v1=is_v1, stat=stat)
                self.assertEqual(
                    host_memory._cgroup_memory_headroom(self.proc), expected
                )

    def test_protected_sibling_cache_stays_charged(self):
        self.configure()
        self.memory("task", 850, 900, stat={"inactive_file": 600})
        self.memory("task/engine", 250, 1000)
        self.memory("task/sibling", 600, stat={"inactive_file": 600})
        self.assertEqual(self.available(), 650)

        # Parent reclaim must preserve the sibling's protected cache, up to its
        # usage. Unreadable protection withholds all of it.
        for minimum, expected in [("600", 50), ("max", 50), ("200", 450), ("?", 50)]:
            with self.subTest(minimum=minimum):
                (self.mount / "task/sibling/memory.min").write_text(minimum)
                self.assertEqual(self.available(), expected)

    def test_systemd_service_keeps_cache_credit(self):
        """A service under system.slice: a large file read fills page cache toward
        memory.high, and systemd-oomd sets the only memory.min."""
        self.configure("/task/system.slice/server.service")
        self.memory("task", 2850, high=3500, stat={"inactive_file": 2750})
        self.memory("task/system.slice", 2850, stat={"inactive_file": 2750})
        self.memory("task/system.slice/server.service", 2846)
        self.memory("task/system.slice/systemd-oomd.service", 4, minimum=64)
        # Children without the memory controller have no memory.min.
        (self.mount / "task/init.scope").mkdir()
        self.assertEqual(self.available(), 3400)

        # A direct child's protection is capped at its usage.
        self.memory("task/oomd", 4, minimum=64)
        self.assertEqual(self.available(), 3396)

    def test_ancestor_caps_descendant_protection(self):
        self.configure("/task/main/engine")
        self.memory("task", 2850, high=3500, stat={"inactive_file": 2750})
        self.memory("task/main", 2750, stat={"inactive_file": 2750})
        self.memory("task/main/engine", 2750, minimum="max")
        self.assertEqual(self.available(), 3400)

    def test_independent_engines_have_separate_allowances(self):
        # Both engines see the same host RAM but have different charged usage.
        for task, usage, expected in [("a", 300, 700), ("b", 600, 400)]:
            with self.subTest(task=task):
                self.configure(f"/{task}/engine")
                self.memory(f"{task}/engine", 0)
                self.memory(task, usage, 1000)
                with (
                    patch.object(
                        host_memory.psutil,
                        "virtual_memory",
                        return_value=Mock(available=2000),
                    ),
                    patch.object(
                        host_memory,
                        "_cgroup_memory_headroom",
                        return_value=host_memory._cgroup_memory_headroom(self.proc),
                    ),
                ):
                    self.assertEqual(
                        host_memory.available_host_memory_bytes(), expected
                    )

    def test_host_availability_is_also_a_bound(self):
        for cgroup, allow_fallback, expected in [
            (None, False, 100),
            (200, False, 100),
            (50, False, 50),
            (50, True, 50),
        ]:
            with (
                self.subTest(cgroup=cgroup, allow_fallback=allow_fallback),
                patch.object(
                    host_memory.psutil,
                    "virtual_memory",
                    return_value=Mock(available=100),
                ),
                patch.object(
                    host_memory, "_cgroup_memory_headroom", return_value=cgroup
                ),
            ):
                self.assertEqual(
                    host_memory.available_host_memory_bytes(
                        allow_cgroup_fallback=allow_fallback
                    ),
                    expected,
                )

    def available(self, host_available=5000, *, allow_cgroup_fallback=False):
        """Public sizing entry point over the synthetic procfs."""
        with (
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=Mock(available=host_available),
            ),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                functools.partial(_cgroup_memory_headroom, self.proc),
            ),
        ):
            return host_memory.available_host_memory_bytes(
                allow_cgroup_fallback=allow_cgroup_fallback
            )

    def without_cgroupfs(self, v1=False):
        # A container sharing the host cgroup namespace, no cgroupfs mounted.
        self.configure("/system.slice/engine.scope", v1=v1)
        (self.proc / "self/mountinfo").write_text("1 0 0:1 / /proc rw - proc proc rw\n")

    def test_unavailable_cgroup_requires_explicit_sizing(self):
        for v1 in [False, True]:
            for mounted in [False, True]:
                with self.subTest(v1=v1, mounted=mounted):
                    if mounted:
                        self.configure("/system.slice/engine.scope", v1=v1)
                    else:
                        self.without_cgroupfs(v1=v1)
                    with self.assertRaisesRegex(RuntimeError, "set --hicache-size"):
                        self.available()
                    with self.assertLogs(host_memory.logger, level="WARNING"):
                        self.assertEqual(
                            self.available(allow_cgroup_fallback=True), 5000
                        )

    def test_membership_above_namespace_root_requires_explicit_sizing(self):
        # A Slurm step that runs in a container a previous step created keeps that
        # step's cgroup namespace root, so its own cgroup is reported above it.
        for v1 in [False, True]:
            with self.subTest(v1=v1):
                self.configure("/../../../step_3/user/task_0", v1=v1)
                with self.assertRaisesRegex(RuntimeError, "set --hicache-size"):
                    self.available()
                with self.assertLogs(host_memory.logger, level="WARNING"):
                    self.assertEqual(self.available(allow_cgroup_fallback=True), 5000)

    def test_missing_counters_for_known_limit_requires_explicit_sizing(self):
        for name in ("memory.current", "memory.stat"):
            with self.subTest(name=name):
                self.configure()
                self.memory("task/engine", 100, 1000)
                (self.mount / "task/engine" / name).unlink()
                with self.assertRaisesRegex(RuntimeError, "set --hicache-size"):
                    self.available()
                with self.assertLogs(host_memory.logger, level="WARNING"):
                    self.assertEqual(self.available(allow_cgroup_fallback=True), 5000)

    def test_hugetlb_v1_limits(self):
        self.configure(v1=True, controller="hugetlb")
        self.hugetlb("task/engine", 100, 1000, v1=True)
        self.assertEqual(self.hugetlb_headroom(), 900)

    def test_hugetlb_v2_limits(self):
        self.configure(controller="hugetlb")
        self.hugetlb("task/engine", 100, 1000)
        self.hugetlb("task", 400, 1000)
        self.assertEqual(self.hugetlb_headroom(), 600)

    def test_hugetlb_controller_not_enabled(self):
        # The v2 hierarchy is mounted but has no hugetlb.* files anywhere.
        self.configure(controller="hugetlb")
        (self.mount / "task/engine").mkdir(parents=True)
        self.assertIsNone(self.hugetlb_headroom())

    def test_hugetlb_page_size_selects_the_pool_label(self):
        self.configure(controller="hugetlb")
        self.hugetlb("task/engine", 48, 2048, label="1GB")
        self.assertEqual(self.hugetlb_headroom(1024**3), 2000)


_ZONEINFO = """Node 0, zone      DMA
  per-node stats
      nr_inactive_anon 1
  pages free     3976
        boost    0
        min      12
        low      15
        high     18
        spanned  4095
        protection: (0, 1, 2, 3)
  pagesets
    cpu: 0
              count: 0
              high:  0
              batch: 1
Node 0, zone   Normal
  pages free     1000000
        boost    {boost}
        min      {min}
        low      {low}
        high     {high}
"""


class TestWatermarkBoost(unittest.TestCase):
    """MemAvailable recomputed without a zone watermark boost, on synthetic procfs
    files with 4 KiB pages: the hidden pages are min(x / 2, low) - min(x / 2, low -
    boost), summed over the file LRU and reclaimable kernel memory."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.proc = Path(self.temp.name)
        page = patch.object(host_memory.resource, "getpagesize", return_value=4096)
        page.start()
        self.addCleanup(page.stop)

    def write(self, *, boost, file_kib, reclaimable_kib, reclaimable_key="KReclaimable"):
        # The Normal zone's printed watermarks include its boost; DMA adds 15 to low.
        low = 2500 + boost
        (self.proc / "zoneinfo").write_text(
            _ZONEINFO.format(boost=boost, min=2000 + boost, low=low, high=3000 + boost)
        )
        (self.proc / "meminfo").write_text(
            "MemTotal:       100000000 kB\n"
            "MemAvailable:    50000000 kB\n"
            f"Active(file):    {file_kib // 2} kB\n"
            f"Inactive(file):  {file_kib - file_kib // 2} kB\n"
            f"{reclaimable_key}:  {reclaimable_kib} kB\n"
        )
        return low + 15  # the sum of low watermarks

    def hidden_pages(self):
        return host_memory.watermark_boost_hidden_bytes(self.proc) // 4096

    def test_no_boost_hides_nothing(self):
        self.write(boost=0, file_kib=40_000_000, reclaimable_kib=4_000_000)
        self.assertEqual(self.hidden_pages(), 0)

    def test_a_boost_hides_up_to_twice_its_size(self):
        # Both halves exceed the boosted low watermark: each term hides the boost.
        self.write(boost=4000, file_kib=40_000_000, reclaimable_kib=4_000_000)
        self.assertEqual(self.hidden_pages(), 2 * 4000)

    def test_small_reclaimable_memory_hides_the_boost_once(self):
        # 2000 reclaimable pages / 2 = 1000, under the unboosted low watermark.
        self.write(boost=4000, file_kib=40_000_000, reclaimable_kib=8000)
        self.assertEqual(self.hidden_pages(), 4000)

    def test_a_term_between_the_two_watermarks_hides_part(self):
        # 8000 reclaimable pages / 2 = 4000: unboosted low 2515, boosted low 6515.
        low = self.write(boost=4000, file_kib=40_000_000, reclaimable_kib=32_000)
        self.assertEqual(low, 6515)
        self.assertEqual(self.hidden_pages(), 4000 + (4000 - 2515))

    def test_sreclaimable_stands_in_for_kreclaimable(self):
        self.write(
            boost=4000,
            file_kib=40_000_000,
            reclaimable_kib=4_000_000,
            reclaimable_key="SReclaimable",
        )
        self.assertEqual(self.hidden_pages(), 2 * 4000)

    def test_unreadable_procfs_hides_nothing(self):
        self.assertEqual(host_memory.watermark_boost_hidden_bytes(self.proc), 0)

    def test_headroom_counts_the_hidden_bytes_unless_switched_off(self):
        vm = Mock(available=10 * 1024**3)
        with (
            patch.object(host_memory.psutil, "virtual_memory", return_value=vm),
            patch.object(host_memory, "watermark_boost_hidden_bytes", return_value=7),
            patch.object(host_memory, "_cgroup_memory_headroom", return_value=None),
        ):
            self.assertEqual(host_memory.available_host_memory_bytes(), vm.available + 7)
            self.assertEqual(host_memory.host_memory_headroom_bytes(), vm.available + 7)
            with patch.dict(
                "os.environ", {"SGLANG_HOST_HEADROOM_COUNT_WATERMARK_BOOST": "0"}
            ):
                self.assertEqual(host_memory.available_host_memory_bytes(), vm.available)
                self.assertEqual(host_memory.host_memory_headroom_bytes(), vm.available)

    def test_without_a_boost_headroom_is_memavailable_exactly(self):
        # The sizing inputs are unchanged whenever no zone is boosted.
        self.write(boost=0, file_kib=40_000_000, reclaimable_kib=4_000_000)
        vm = Mock(available=10 * 1024**3)
        real = host_memory.watermark_boost_hidden_bytes
        with (
            patch.object(host_memory.psutil, "virtual_memory", return_value=vm),
            patch.object(
                host_memory, "watermark_boost_hidden_bytes", lambda: real(self.proc)
            ),
            patch.object(host_memory, "_cgroup_memory_headroom", return_value=None),
        ):
            self.assertEqual(host_memory.available_host_memory_bytes(), vm.available)


if __name__ == "__main__":
    unittest.main()
