import mmap
import os
import sys
import tempfile
import unittest
from unittest import mock

from sglang.srt.arg_groups.engram_config import EngramReplication
from sglang.srt.layers import engram as engram_module
from sglang.srt.layers.engram import _HostTable
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NBYTES = 2 * mmap.PAGESIZE


def _memfd_create(name, flags):
    fd, path = tempfile.mkstemp(prefix=name)
    os.unlink(path)
    return fd


class _Group:
    rank_in_group = 0

    def __init__(self):
        self.barriers = 0

    def barrier(self):
        self.barriers += 1

    def broadcast_object(self, value, src):
        return value


class _NoPin:
    def __enter__(self):
        self._patches = [
            mock.patch.object(
                engram_module.torch.cuda,
                "cudart",
                lambda: mock.Mock(cudaHostRegister=lambda *args: 0),
            ),
            mock.patch.object(engram_module, "_registered_device_ptr", lambda ptr: ptr),
        ]
        for patch in self._patches:
            patch.start()

    def __exit__(self, *exc):
        for patch in reversed(self._patches):
            patch.stop()
        return False


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux host-table APIs")
class TestHostTableWarmStart(CustomTestCase):
    def setUp(self):
        engram_module._page_cache_dropped = False

    def tearDown(self):
        engram_module._page_cache_dropped = False

    def _table(self, group=None):
        return _HostTable("none", NBYTES, "warm-start-test", group or _Group())

    def test_already_huge_keeps_checkpoint_pages(self):
        with (
            _NoPin(),
            mock.patch.object(
                engram_module,
                "_huge_pages_backing",
                return_value=(NBYTES // 1024, NBYTES // 1024),
            ),
            mock.patch.object(engram_module, "drop_checkpoint_page_cache") as drop,
            mock.patch.object(_HostTable, "_collapse") as collapse,
        ):
            table = self._table()

        self.assertEqual(table.nbytes, NBYTES)
        drop.assert_not_called()
        collapse.assert_not_called()

    def test_successful_collapse_keeps_checkpoint_pages(self):
        coverage = iter([(NBYTES // 2048, 0), (NBYTES // 1024, NBYTES // 1024)])
        with (
            _NoPin(),
            mock.patch.object(
                engram_module,
                "_huge_pages_backing",
                side_effect=lambda _: next(coverage),
            ),
            mock.patch.object(engram_module, "drop_checkpoint_page_cache") as drop,
            mock.patch.object(_HostTable, "_collapse") as collapse,
        ):
            self._table()

        collapse.assert_called_once_with(tries=1)
        drop.assert_not_called()
        self.assertFalse(engram_module._page_cache_dropped)

    def test_fallback_order_and_drop_idempotence(self):
        events = []

        class RecordingMmap(mmap.mmap):
            def madvise(self, advice):
                events.append(("madvise", advice))
                return super().madvise(advice)

        def collapse(self, tries=3):
            events.append(("collapse", tries))

        with (
            _NoPin(),
            mock.patch.object(engram_module.mmap, "mmap", RecordingMmap),
            mock.patch.object(
                engram_module,
                "_huge_pages_backing",
                return_value=(NBYTES // 1024, 0),
            ),
            mock.patch.object(_HostTable, "_collapse", collapse),
            mock.patch.object(
                engram_module,
                "drop_checkpoint_page_cache",
                side_effect=lambda: events.append(("drop",)) or (1, NBYTES),
            ) as drop,
        ):
            self._table()
            self._table()

        self.assertEqual(
            events,
            [
                ("madvise", mmap.MADV_HUGEPAGE),
                ("collapse", 1),
                ("madvise", mmap.MADV_DONTNEED),
                ("drop",),
                ("madvise", mmap.MADV_HUGEPAGE),
                ("collapse", 1),
                ("madvise", mmap.MADV_DONTNEED),
            ],
        )
        drop.assert_called_once_with()

    def test_per_node_path_is_unchanged(self):
        group = _Group()
        with (
            _NoPin(),
            mock.patch.object(
                engram_module.os, "memfd_create", _memfd_create, create=True
            ),
            mock.patch.object(engram_module, "drop_checkpoint_page_cache") as drop,
            mock.patch.object(engram_module, "_huge_pages_backing") as backing,
        ):
            table = _HostTable(
                EngramReplication.PER_NODE, NBYTES, "per-node-test", group
            )

        self.assertEqual(table.replication, EngramReplication.PER_NODE)
        self.assertEqual(group.barriers, 1)
        drop.assert_not_called()
        backing.assert_not_called()

    def test_finish_load_fallback_is_unchanged(self):
        with (
            _NoPin(),
            mock.patch.object(
                engram_module,
                "_huge_pages_backing",
                return_value=(NBYTES // 1024, NBYTES // 1024),
            ),
        ):
            table = self._table()
        table.dirty = True

        with (
            mock.patch.object(
                engram_module,
                "_huge_pages_backing",
                return_value=(NBYTES // 1024, 0),
            ),
            mock.patch.object(engram_module, "drop_checkpoint_page_cache") as drop,
            mock.patch.object(_HostTable, "_collapse") as collapse,
        ):
            table.finish_load("layer-test")

        drop.assert_called_once_with()
        collapse.assert_called_once_with()
        self.assertFalse(table.dirty)


if __name__ == "__main__":
    unittest.main()
