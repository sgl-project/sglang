# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in MiniMax HiCache placement audit."""

import ctypes
import importlib.util
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "numa_audit", ROOT / "python/sglang/srt/mem_cache/pool_host/numa_audit.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class TestNumaAudit(unittest.TestCase):
    def test_split_buffer(self):
        result = audit.residency(
            4096,
            16384,
            ["1000-3000 rw-p", "3000-5000 rw-p", "5000-6000 rw-p"],
            [
                "1000 default N0=2 kernelpagesize_kB=4",
                "3000 default N1=1 N0=1 kernelpagesize_kB=4",
                "5000 default N2=1 kernelpagesize_kB=4",
            ],
        )
        self.assertEqual(result["node_min_bytes"], {0: 12288, 1: 4096})
        self.assertEqual(result["unresolved_bytes"], 0)

    def test_partial_range_never_assumes_uniform_placement(self):
        # Three of the four pages are on node 0. Only one of the two middle
        # pages is guaranteed to be there.
        result = audit.residency(
            8192,
            8192,
            ["1000-5000 rw-p"],
            ["1000 default N0=3 N1=1 kernelpagesize_kB=4"],
        )
        self.assertEqual(result["node_min_bytes"][0], 4096)
        self.assertEqual(result["unresolved_bytes"], 4096)

    def test_huge_pages(self):
        result = audit.residency(
            0x200000,
            0x400000,
            ["200000-600000 rw-s"],
            ["200000 default huge N1=2 kernelpagesize_kB=2048"],
        )
        self.assertEqual(result["node_min_bytes"], {1: 0x400000})

    def test_missing_or_inconsistent(self):
        for records in (
            [],
            ["1000 default N0=1"],
            ["1000 default N0=2 kernelpagesize_kB=4"],
        ):
            result = audit.residency(4096, 4096, ["1000-2000 rw-p"], records)
            self.assertEqual(result["unresolved_bytes"], 4096)

    def test_visible_device(self):
        def get_pci(name, size, ordinal):
            self.assertEqual(ordinal, 3)
            name.value = b"00000000:AB:00.0"
            return 0

        lib = Mock()
        lib.hipDeviceGetPCIBusId.side_effect = get_pci
        with patch.object(audit, "_hip_library", return_value=lib), patch.object(
            audit, "_device_node", return_value=1
        ):
            self.assertEqual(audit._gpu_node(3), ("0000:ab:00.0", 1))
        with patch.object(audit, "_hip_library", side_effect=OSError):
            self.assertEqual(audit._gpu_node(3), (None, None))

    def test_unsplit_owner(self):
        size = 64 << 30
        mount = f"Mounting segment: {size} bytes, {size} of {size}"
        probe = "Failed to get NUMA node, addr: 0x400000, len: "
        entry = f"{probe}{size}: Operation not permitted [1]"
        lines = [probe + "33554432", mount, entry, "Starting real client service"]
        self.assertEqual(audit.owner_segment(lines), (0x400000, size))
        split = f"Auto-splitting buffer 0x400000 ({size} bytes)"
        self.assertEqual(audit.owner_segment([mount, split, entry]), (0x400000, size))
        for bad in (
            [entry],
            [mount, probe + "33554432"],
            [mount, "Starting real client service", entry],
            [mount, entry, entry.replace("0x400000", "0x500000")],
            [mount, entry, mount],
        ):
            with self.assertRaises(ValueError):
                audit.owner_segment(bad)

    def test_owner_segment_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "42"
            (proc / "fd").mkdir(parents=True)
            (proc / "comm").write_text("mooncake_client\n")
            (proc / "status").write_text(f"PPid:\t{os.getppid()}\n")
            (proc / "maps").write_text("1000-3000 rw-p\n")
            (proc / "numa_maps").write_text("1000 default N1=2 kernelpagesize_kB=4\n")
            log = Path(tmp) / "owner.log"
            log.write_text("Auto-splitting buffer 0x1000 (8192 bytes) into 2 chunks\n")
            (proc / "fd/1").symlink_to(log)

            def path(name):
                return Path(tmp if name == "/proc" else name)

            with patch.object(audit, "Path", side_effect=path):
                self.assertEqual(
                    audit.owner_snapshot(42, log)["node_min_bytes"], {1: 8192}
                )
                with self.assertRaises(ValueError):
                    audit.owner_snapshot(42, proc / "maps")
                (proc / "status").write_text("PPid:\t0\n")
                with self.assertRaises(ValueError):
                    audit.owner_snapshot(42, log)

    def test_proc_self(self):
        size = 4 << 20
        with mmap.mmap(-1, size) as data:
            for index in range(0, size, mmap.PAGESIZE):
                data[index] = 1
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
            result = audit._snapshot(Path("/proc/self"), ptr, size)
            self.assertEqual(sum(result["node_min_bytes"].values()), size)
            self.assertEqual(result["unresolved_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
