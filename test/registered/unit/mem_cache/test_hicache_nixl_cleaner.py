"""Unit tests for the NIXL FILE L3 cleaner."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import os
import shutil
import tempfile
import unittest
from unittest import mock

from sglang.srt.mem_cache.storage.nixl.nixl_cleaner import (
    HiCacheL3Cleaner,
    _parse_group_key,
)
from sglang.srt.mem_cache.storage.nixl.nixl_utils import (
    NixlBackendConfig,
    NixlFileManager,
)
from sglang.test.test_utils import CustomTestCase


class TestHiCacheL3Cleaner(CustomTestCase):
    """Tests for watermark-driven cleanup over bucketed NIXL FILE layout."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_nixl_l3_cleaner_")
        self.base_dirs = [os.path.join(self.test_dir, f"disk{i}") for i in range(2)]
        self.file_manager = NixlFileManager(self.base_dirs, use_direct_io=False)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _write_key(self, key: str, *, mtime: float, size: int = 16) -> str:
        path = self.file_manager.get_file_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x" * size)
        os.utime(path, (mtime, mtime))
        return path

    def _run_single_group_cleanup(self) -> None:
        cleaner = HiCacheL3Cleaner(
            self.base_dirs,
            tp_rank=0,
            high_watermark=80.0,
            low_watermark=70.0,
            recheck_groups=1,
            unlink_workers=1,
        )
        usage_calls: dict[str, int] = {}

        def fake_usage(path: str) -> float:
            usage_calls[path] = usage_calls.get(path, 0) + 1
            return 90.0 if usage_calls[path] == 1 else 60.0

        cleaner._disk_usage_pct = fake_usage
        self.assertTrue(cleaner._tick())

    def test_parse_group_key_strips_rank_and_kv_suffix(self):
        """Keys for TP ranks and zero-copy K/V files share one cleanup group."""
        self.assertEqual(_parse_group_key("page-a_model_0_8"), "page-a_model")
        self.assertEqual(_parse_group_key("page-a_model_7_8_k"), "page-a_model")
        self.assertEqual(_parse_group_key("page-a_model_7_8_v"), "page-a_model")
        self.assertEqual(_parse_group_key("page-a_model_k"), "page-a_model")

    def test_parse_group_key_strips_hybrid_component_suffix(self):
        """All hybrid component shapes share the logical page's cleanup group."""
        names = [
            "page-a_model_7_8_kv_k",
            "page-a_model_7_8_swa_k",
            "page-a_model_7_8_swa_v",
            "page-a_model_7_8_mamba_temporal",
            "page-a_model_7_8_mamba_conv_0",
            "page-a_model_7_8_indexer_2",
            "page-a_model_7_8_draft_swa",
            "page-a_model_deepseek_v4_c4_indexer_state_2",
            "page-a_model_7_8_window",
            "page-a_model_7_8_window_4096",
            "page-a_model_7_8_window_4096_k",
            "page-a_model_7_8_window_128_v",
            "page-a_model_7_8_window_128_3",
        ]

        for name in names:
            with self.subTest(name=name):
                self.assertEqual(_parse_group_key(name), "page-a_model")

    def test_tick_deletes_oldest_group_across_bucketed_dirs(self):
        """A cleaner batch deletes all files in the oldest logical key group."""
        old_keys = ["page-old_model_0_2", "page-old_model_1_2"]
        new_keys = ["page-new_model_0_2", "page-new_model_1_2"]
        old_paths = [self._write_key(key, mtime=100.0) for key in old_keys]
        new_paths = [self._write_key(key, mtime=200.0) for key in new_keys]

        self._run_single_group_cleanup()
        self.assertFalse(any(os.path.exists(path) for path in old_paths))
        self.assertTrue(all(os.path.exists(path) for path in new_paths))

    def test_tick_deletes_hybrid_components_atomically(self):
        """Evict every pool component and TP rank for one logical page."""
        physical_suffixes = [
            "",
            "_k",
            "_v",
            "_kv_k",
            "_kv_v",
            "_swa_k",
            "_swa_v",
            "_mamba_temporal",
            "_mamba_conv_0",
        ]
        old_keys = [
            f"page-old_model_{rank}_2{suffix}"
            for rank in range(2)
            for suffix in physical_suffixes
        ]
        new_keys = [
            f"page-new_model_{rank}_2{suffix}"
            for rank in range(2)
            for suffix in physical_suffixes
        ]
        old_paths = [self._write_key(key, mtime=100.0) for key in old_keys]
        new_paths = [self._write_key(key, mtime=200.0) for key in new_keys]

        self._run_single_group_cleanup()
        self.assertFalse(any(os.path.exists(path) for path in old_paths))
        self.assertTrue(all(os.path.exists(path) for path in new_paths))

    def test_tick_deletes_named_windows_with_their_page(self):
        """BUG REGRESSION. Objects of window sub-pools named by length
        (``window_<n>``) must group with their page's KV across every rank."""
        physical_suffixes = [
            "",
            "_k",
            "_v",
            "_window_4096_k",
            "_window_4096_v",
            "_window_128",
            "_window_128_0",
        ]
        old_keys = [
            f"page-old_model_{rank}_4{suffix}"
            for rank in range(4)
            for suffix in physical_suffixes
        ]
        new_keys = [
            f"page-new_model_{rank}_4{suffix}"
            for rank in range(4)
            for suffix in physical_suffixes
        ]
        self.assertEqual(
            {_parse_group_key(key) for key in old_keys}, {"page-old_model"}
        )
        old_paths = [self._write_key(key, mtime=100.0) for key in old_keys]
        new_paths = [self._write_key(key, mtime=200.0) for key in new_keys]

        self._run_single_group_cleanup()
        self.assertFalse(any(os.path.exists(path) for path in old_paths))
        self.assertTrue(all(os.path.exists(path) for path in new_paths))

    def test_tick_ignores_non_bucket_directories(self):
        """Only hash-bucket directories are treated as NIXL FILE cache entries."""
        non_bucket = os.path.join(self.base_dirs[0], "not-a-bucket")
        os.makedirs(non_bucket, exist_ok=True)
        unrelated = os.path.join(non_bucket, "page-old_model_0_2")
        with open(unrelated, "wb") as f:
            f.write(b"x")

        cleaner = HiCacheL3Cleaner(
            self.base_dirs,
            tp_rank=0,
            high_watermark=80.0,
            low_watermark=70.0,
            unlink_workers=1,
        )
        cleaner._disk_usage_pct = lambda _path: 90.0

        self.assertFalse(cleaner._tick())
        self.assertTrue(os.path.exists(unrelated))

    def test_start_only_runs_on_tp_rank_zero(self):
        """Only TP rank 0 owns file cleanup for a shared storage directory."""
        cleaner = HiCacheL3Cleaner(self.base_dirs, tp_rank=1, interval_sec=0.01)
        cleaner.start()
        self.assertIsNone(cleaner._thread)

    def _find_key_for_disk(self, disk_idx: int, prefix: str) -> str:
        target_dir = self.base_dirs[disk_idx]
        for i in range(1000):
            key = f"{prefix}-{i}_model_0_1"
            if self.file_manager.get_file_path(key).startswith(target_dir + os.sep):
                return key
        self.fail(f"Could not find key routing to disk {disk_idx}")

    def _find_cross_disk_keys(self, prefix: str) -> list[str]:
        for i in range(1000):
            keys = [f"{prefix}-{i}_model_{rank}_2" for rank in range(2)]
            dirs = {
                next(
                    d
                    for d in self.base_dirs
                    if self.file_manager.get_file_path(k).startswith(d + os.sep)
                )
                for k in keys
            }
            if len(dirs) == 2:
                return keys
        self.fail("Could not find a 2-rank group spanning both disks")

    def test_tick_stops_evicting_cooled_disk_while_other_disk_remains_hot(self):
        """BUG REGRESSION. Once one disk drops below low_watermark, subsequent
        batches must not keep evicting groups located solely on that cooled disk
        while another disk is still hot."""
        d0_old = self._write_key(self._find_key_for_disk(0, "d0-old"), mtime=100.0)
        d0_keep_1 = self._write_key(self._find_key_for_disk(0, "d0-keep1"), mtime=200.0)
        d0_keep_2 = self._write_key(self._find_key_for_disk(0, "d0-keep2"), mtime=250.0)
        d1_old = self._write_key(self._find_key_for_disk(1, "d1-old"), mtime=300.0)
        d1_keep = self._write_key(self._find_key_for_disk(1, "d1-keep"), mtime=400.0)

        cleaner = HiCacheL3Cleaner(
            self.base_dirs,
            tp_rank=0,
            high_watermark=80.0,
            low_watermark=70.0,
            recheck_groups=1,
            unlink_workers=1,
        )

        def fake_usage(path: str) -> float:
            if path == self.base_dirs[0]:
                return 85.0 if os.path.exists(d0_old) else 65.0
            return 90.0 if os.path.exists(d1_old) else 65.0

        cleaner._disk_usage_pct = fake_usage
        self.assertTrue(cleaner._tick())

        self.assertFalse(os.path.exists(d0_old))
        self.assertTrue(os.path.exists(d0_keep_1))
        self.assertTrue(os.path.exists(d0_keep_2))
        self.assertFalse(os.path.exists(d1_old))
        self.assertTrue(os.path.exists(d1_keep))

    def test_tick_evicts_cross_disk_group_atomically_when_one_disk_still_hot(self):
        """A group spanning a cooled disk and a still-hot disk is still evicted
        atomically across all shards, while groups solely on the cooled disk stay."""
        d0_old = self._write_key(self._find_key_for_disk(0, "d0-old"), mtime=100.0)
        d0_only_keep = self._write_key(
            self._find_key_for_disk(0, "d0-only-keep"), mtime=150.0
        )
        span_paths = [
            self._write_key(k, mtime=200.0) for k in self._find_cross_disk_keys("span")
        ]
        d1_keep = self._write_key(self._find_key_for_disk(1, "d1-keep"), mtime=300.0)

        cleaner = HiCacheL3Cleaner(
            self.base_dirs,
            tp_rank=0,
            high_watermark=80.0,
            low_watermark=70.0,
            recheck_groups=1,
            unlink_workers=1,
        )

        def fake_usage(path: str) -> float:
            if path == self.base_dirs[0]:
                return 85.0 if os.path.exists(d0_old) else 65.0
            return 90.0 if any(os.path.exists(p) for p in span_paths) else 65.0

        cleaner._disk_usage_pct = fake_usage
        self.assertTrue(cleaner._tick())

        self.assertFalse(os.path.exists(d0_old))
        self.assertTrue(os.path.exists(d0_only_keep))
        self.assertFalse(any(os.path.exists(p) for p in span_paths))
        self.assertTrue(os.path.exists(d1_keep))

    def test_tick_preserves_cooled_disk_when_other_hot_disk_has_no_cache_files(self):
        """A hot disk with no reclaimable cache files must not drain a cooled disk."""
        d0_old = self._write_key(self._find_key_for_disk(0, "d0-old"), mtime=100.0)
        d0_keep_1 = self._write_key(self._find_key_for_disk(0, "d0-keep1"), mtime=200.0)
        d0_keep_2 = self._write_key(self._find_key_for_disk(0, "d0-keep2"), mtime=300.0)

        cleaner = HiCacheL3Cleaner(
            self.base_dirs,
            tp_rank=0,
            high_watermark=80.0,
            low_watermark=70.0,
            recheck_groups=1,
            unlink_workers=1,
        )

        def fake_usage(path: str) -> float:
            if path == self.base_dirs[0]:
                return 85.0 if os.path.exists(d0_old) else 65.0
            # disk1 stays hot (e.g., filled by non-cache files).
            return 90.0

        cleaner._disk_usage_pct = fake_usage
        self.assertTrue(cleaner._tick())

        self.assertFalse(os.path.exists(d0_old))
        self.assertTrue(os.path.exists(d0_keep_1))
        self.assertTrue(os.path.exists(d0_keep_2))


class TestNixlPluginSelection(CustomTestCase):
    _PLUGIN_ENV = "SGLANG_HICACHE_NIXL_BACKEND_PLUGIN"

    def test_no_active_plugin_falls_back_to_env_then_auto(self):
        """A fully qualified config that marks no plugin active selects the
        plugin like an empty config does: the env var, else "auto"."""
        cfg = NixlBackendConfig({"plugin": {"posix": {"active": False}, "gds": {}}})
        with mock.patch.dict(os.environ):
            os.environ.pop(self._PLUGIN_ENV, None)
            self.assertEqual(cfg.get_specified_plugin(), "auto")
            os.environ[self._PLUGIN_ENV] = "GDS"
            self.assertEqual(cfg.get_specified_plugin(), "GDS")


if __name__ == "__main__":
    unittest.main()
