"""The engram checkpoint page-cache drop is serialized per node and skips files
whose pages are already out of the cache. CPU only."""

import fcntl
import mmap
import os
import tempfile
import unittest
from unittest import mock

from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SIZE = 1 << 20


def _patch_fadvise(side_effect):
    # create=True keeps the test importable where os lacks posix_fadvise (macOS).
    return mock.patch.multiple(
        engram.os,
        create=True,
        posix_fadvise=mock.Mock(side_effect=side_effect),
        POSIX_FADV_DONTNEED=4,
    )


class TestEngramPageCacheDrop(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.model_path = self._tmp.name
        for i in range(3):
            with open(
                os.path.join(self.model_path, f"model-{i}.safetensors"), "wb"
            ) as f:
                f.write(b"\x01" * _SIZE)
        with open(os.path.join(self.model_path, "config.json"), "w") as f:
            f.write("{}")

    def tearDown(self):
        self._tmp.cleanup()

    def _drop(self, resident):
        advised = []
        with (
            mock.patch.object(
                engram, "_resident_bytes", side_effect=lambda fd, size: resident(size)
            ),
            _patch_fadvise(lambda fd, *a: advised.append(fd)),
        ):
            result = engram._drop_page_cache_of(self.model_path)
        return result, len(advised)

    def test_advises_cached_files(self):
        (files, nbytes), advised = self._drop(lambda size: size)
        self.assertEqual((files, nbytes, advised), (3, 3 * _SIZE, 3))

    def test_skips_files_already_dropped(self):
        (files, nbytes), advised = self._drop(lambda size: 0)
        self.assertEqual((files, nbytes, advised), (0, 0, 0))

    def test_unknown_residency_still_advises(self):
        (files, nbytes), advised = self._drop(lambda size: None)
        self.assertEqual((files, nbytes, advised), (3, 3 * _SIZE, 3))

    def test_drop_holds_node_lock(self):
        held = []

        def fadvise(fd, *args):
            probe = os.open(self.model_path, os.O_RDONLY)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
            finally:
                os.close(probe)

        with (
            mock.patch.object(
                engram, "_resident_bytes", side_effect=lambda fd, size: size
            ),
            _patch_fadvise(fadvise),
        ):
            engram._drop_page_cache_of(self.model_path)
        self.assertEqual(held, [True, True, True])
        # Released afterwards.
        probe = os.open(self.model_path, os.O_RDONLY)
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe)

    def test_resident_bytes_of_touched_file(self):
        path = os.path.join(self.model_path, "model-0.safetensors")
        fd = os.open(path, os.O_RDONLY)
        try:
            with mmap.mmap(fd, _SIZE, access=mmap.ACCESS_READ) as mm:
                sum(mm[:: mmap.PAGESIZE])  # Fault every page into the cache.
                resident = engram._resident_bytes(fd, _SIZE)
            self.assertIsNotNone(resident)
            self.assertGreater(resident, 0)
            self.assertLessEqual(resident, _SIZE)
            self.assertEqual(engram._resident_bytes(fd, 0), 0)
        finally:
            os.close(fd)


if __name__ == "__main__":
    unittest.main()
