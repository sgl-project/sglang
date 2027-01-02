"""CPU unit tests for Engram host-table cgroup OOM guard, livelock skip, and adaptive registration."""

import os
import tempfile
import unittest
from unittest import mock

import sglang.srt.layers.engram as engram
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, rank: int, world_size: int, shared_msgs=None):
        self.rank_in_group = rank
        self.world_size = world_size
        self.barriers = 0
        self._shared_msgs = shared_msgs if shared_msgs is not None else {}

    def broadcast_object(self, obj, src: int = 0):
        if self.rank_in_group == src:
            self._shared_msgs[src] = obj
            return obj
        return self._shared_msgs.get(src)

    def barrier(self):
        self.barriers += 1


class TestEngramHostTableOomGuard(unittest.TestCase):
    def test_available_host_mem_accounts_for_cgroup_v2_and_v1_reclaimable_file_cache(self):
        with tempfile.TemporaryDirectory() as td:
            meminfo = os.path.join(td, "meminfo")
            with open(meminfo, "w", encoding="utf-8") as fh:
                fh.write("MemTotal:       1048576000 kB\nMemAvailable:   800000000 kB\n")

            cg2 = os.path.join(td, "cg2")
            os.makedirs(cg2)
            with open(os.path.join(cg2, "memory.max"), "w", encoding="utf-8") as fh:
                fh.write(str(300 * 1024**3))
            with open(os.path.join(cg2, "memory.current"), "w", encoding="utf-8") as fh:
                fh.write(str(250 * 1024**3))
            with open(os.path.join(cg2, "memory.stat"), "w", encoding="utf-8") as fh:
                fh.write(f"anon 50000\ninactive_file {150 * 1024**3}\n")

            avail = engram._available_host_mem_bytes(
                meminfo_path=meminfo, cg2_dir=cg2, cg1_dir=os.path.join(td, "none")
            )
            # 300 - 250 + 150 = 200 GiB
            self.assertEqual(avail, 200 * 1024**3)

            cg1 = os.path.join(td, "cg1")
            os.makedirs(cg1)
            with open(os.path.join(cg1, "memory.limit_in_bytes"), "w", encoding="utf-8") as fh:
                fh.write(str(250 * 1024**3))
            with open(os.path.join(cg1, "memory.usage_in_bytes"), "w", encoding="utf-8") as fh:
                fh.write(str(220 * 1024**3))
            with open(os.path.join(cg1, "memory.stat"), "w", encoding="utf-8") as fh:
                fh.write(f"total_inactive_file {120 * 1024**3}\n")

            avail_v1 = engram._available_host_mem_bytes(
                meminfo_path=meminfo, cg2_dir=os.path.join(td, "none"), cg1_dir=cg1
            )
            # 250 - 220 + 120 = 150 GiB
            self.assertEqual(avail_v1, 150 * 1024**3)

    def test_register_host_table_auto_serial_and_parallel(self):
        cudart = mock.MagicMock()
        cudart.cudaHostRegister.return_value = 0

        # Large-RAM host (>= 4x nbytes): parallel (0 barriers)
        g_large = _FakeGroup(rank=0, world_size=8)
        with (
            mock.patch.object(engram.envs.SGLANG_ENGRAM_SERIAL_HOST_REGISTER, "get", return_value="auto"),
            mock.patch.object(engram, "_static_host_mem_limit_bytes", return_value=1024 * 1024**3),
            mock.patch.object(engram.torch.cuda, "cudart", return_value=cudart),
        ):
            engram._register_host_table(0x1000, 189 * 1024**3, g_large, is_shared=True)
        self.assertEqual(g_large.barriers, 0)

        # Tight-RAM host (< 4x nbytes): serial (world_size barriers)
        g_tight = _FakeGroup(rank=0, world_size=4)
        with (
            mock.patch.object(engram.envs.SGLANG_ENGRAM_SERIAL_HOST_REGISTER, "get", return_value="auto"),
            mock.patch.object(engram, "_static_host_mem_limit_bytes", return_value=512 * 1024**3),
            mock.patch.object(engram.torch.cuda, "cudart", return_value=cudart),
        ):
            engram._register_host_table(0x1000, 189 * 1024**3, g_tight, is_shared=True)
        self.assertEqual(g_tight.barriers, 4)

    def test_serial_register_broadcasts_exception_without_deadlock(self):
        shared = {}
        g0 = _FakeGroup(rank=0, world_size=2, shared_msgs=shared)
        g1 = _FakeGroup(rank=1, world_size=2, shared_msgs=shared)
        cudart_fail = mock.MagicMock()
        cudart_fail.cudaHostRegister.side_effect = OSError("pin failed")

        with (
            mock.patch.object(engram.envs.SGLANG_ENGRAM_SERIAL_HOST_REGISTER, "get", return_value="1"),
            mock.patch.object(engram.torch.cuda, "cudart", return_value=cudart_fail),
        ):
            with self.assertRaisesRegex(RuntimeError, "pin failed"):
                engram._register_host_table(0x1000, 1024, g0, is_shared=True)
            with self.assertRaisesRegex(RuntimeError, "pin failed"):
                engram._register_host_table(0x1000, 1024, g1, is_shared=True)


if __name__ == "__main__":
    unittest.main()
