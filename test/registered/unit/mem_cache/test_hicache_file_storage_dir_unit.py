"""
Unit test for the HiCache file backend's storage root: the shared /tmp default
is created private to this user and refused when it is a symlink or is owned by
another user. An explicitly configured path keeps the old behavior.

Pure CPU test; no server, no CUDA.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_file_storage_dir_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import os
import stat
import tempfile
import unittest
from unittest import mock

from sglang.srt.mem_cache import hicache_storage
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    ensure_file_storage_dir,
)
from sglang.test.test_utils import CustomTestCase

_ENV = "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
_POSIX = hasattr(os, "getuid")


def _make_config(tp_rank=0):
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="testmodel",
    )


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class TestFileStorageDir(CustomTestCase):
    def setUp(self):
        self._saved_env = os.environ.pop(_ENV, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self._tmp.name, "hicache")
        patcher = mock.patch.object(
            hicache_storage, "DEFAULT_FILE_STORAGE_DIR", self.root
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()
        if self._saved_env is not None:
            os.environ[_ENV] = self._saved_env
        else:
            os.environ.pop(_ENV, None)

    def test_configured_path_is_created_as_before(self):
        path = os.path.join(self._tmp.name, "custom", "hicache")
        ensure_file_storage_dir(path)
        self.assertTrue(os.path.isdir(path))
        os.chmod(path, 0o755)
        ensure_file_storage_dir(path)
        if _POSIX:
            self.assertEqual(_mode(path), 0o755)

    @unittest.skipUnless(_POSIX, "POSIX permissions")
    def test_default_dir_is_created_private(self):
        ensure_file_storage_dir(self.root)
        self.assertEqual(_mode(self.root), 0o700)

    @unittest.skipUnless(_POSIX, "POSIX permissions")
    def test_existing_default_dir_is_made_private(self):
        os.mkdir(self.root, 0o755)
        os.chmod(self.root, 0o755)
        ensure_file_storage_dir(self.root)
        self.assertEqual(_mode(self.root), 0o700)

    @unittest.skipUnless(_POSIX, "POSIX symlinks")
    def test_default_dir_symlink_is_refused(self):
        target = os.path.join(self._tmp.name, "elsewhere")
        os.mkdir(target)
        os.symlink(target, self.root)
        with self.assertRaisesRegex(RuntimeError, "symlink or is owned"):
            ensure_file_storage_dir(self.root)

    @unittest.skipUnless(_POSIX, "POSIX ownership")
    def test_default_dir_owned_by_another_user_is_refused(self):
        os.mkdir(self.root, 0o777)
        other_uid = os.stat(self.root).st_uid + 1
        with mock.patch.object(os, "getuid", return_value=other_uid):
            with self.assertRaisesRegex(RuntimeError, "symlink or is owned"):
                ensure_file_storage_dir(self.root)

    @unittest.skipUnless(_POSIX, "POSIX symlinks")
    def test_hicache_file_refuses_symlinked_default(self):
        target = os.path.join(self._tmp.name, "elsewhere")
        os.mkdir(target)
        os.symlink(target, self.root)
        with self.assertRaises(RuntimeError):
            HiCacheFile(_make_config(), file_path=self.root)

    def test_hicache_file_creates_default(self):
        storage = HiCacheFile(_make_config(), file_path=self.root)
        self.assertEqual(storage.file_path, self.root)
        self.assertTrue(os.path.isdir(self.root))


if __name__ == "__main__":
    unittest.main()
