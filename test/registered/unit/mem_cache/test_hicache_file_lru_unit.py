"""
Unit tests for HiCacheFile LRU/eviction logic (max_size cap, free-space
watermark, MLA owner gating, pre-reservation under concurrency) and the
CP-aware file-key suffix.

The eviction logic lives in ``LRUFileEvictor`` (mem_cache/storage/file/); these
tests drive it end-to-end through ``HiCacheFile`` and inspect the wired-up
evictor via ``backend._evictor``.

These are pure CPU tests; they do not launch a server or need CUDA.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_file_lru_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import os
import shutil
import tempfile
import time
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    MetadataCache,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.file.lru_file_evictor import _parse_size_to_bytes
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.test.test_utils import CustomTestCase


def _t(n_bytes: int, fill: int = 0) -> torch.Tensor:
    """Build a uint8 CPU tensor of n_bytes filled with `fill`."""
    return torch.full((n_bytes,), fill, dtype=torch.uint8)


def _make_config(
    *,
    tp_rank=0,
    tp_size=1,
    pp_rank=0,
    pp_size=1,
    attn_cp_rank=0,
    attn_cp_size=1,
    is_mla=False,
    model="testmodel",
    extra_config=None,
) -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        is_mla_model=is_mla,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model,
        extra_config=extra_config,
    )


class _BackendBuilder:
    """Build a HiCacheFile with explicit config in a fresh temp dir."""

    def __init__(self, base_tmp: str):
        self.base_tmp = base_tmp

    def __call__(
        self,
        *,
        max_size=None,
        min_free=None,
        eviction_ratio=None,
        tp_rank=0,
        tp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla=False,
        model="testmodel",
        subdir=None,
        metadata_ttl=None,
        enable_metadata_cache=None,
    ) -> HiCacheFile:
        # Each backend gets its own subdir so MLA / non-MLA tests don't
        # contaminate each other's file_path.
        d = os.path.join(
            self.base_tmp, subdir or f"r{tp_rank}_t{tp_size}_{int(time.time_ns())}"
        )
        os.makedirs(d, exist_ok=True)
        cfg = _make_config(
            tp_rank=tp_rank,
            tp_size=tp_size,
            attn_cp_rank=attn_cp_rank,
            attn_cp_size=attn_cp_size,
            is_mla=is_mla,
            model=model,
            extra_config={
                "max_size": max_size,
                "eviction_ratio": eviction_ratio,
                "min_free_space": min_free,
                "metadata_ttl": metadata_ttl,
                "enable_metadata_cache": enable_metadata_cache,
            },
        )
        return HiCacheFile(cfg, file_path=d)


class TestParseSize(CustomTestCase):
    def test_zero_and_none(self):
        self.assertEqual(_parse_size_to_bytes(None), 0)
        self.assertEqual(_parse_size_to_bytes("0"), 0)
        self.assertEqual(_parse_size_to_bytes(""), 0)
        self.assertEqual(_parse_size_to_bytes("none"), 0)

    def test_units(self):
        self.assertEqual(_parse_size_to_bytes("1024"), 1024)
        self.assertEqual(_parse_size_to_bytes("1k"), 1000)
        self.assertEqual(_parse_size_to_bytes("1Ki"), 1024)
        self.assertEqual(_parse_size_to_bytes("1Mi"), 1 << 20)
        self.assertEqual(_parse_size_to_bytes("2Gi"), 2 * (1 << 30))
        self.assertEqual(_parse_size_to_bytes("1.5G"), int(1.5 * 10**9))

    def test_invalid_returns_zero(self):
        self.assertEqual(_parse_size_to_bytes("abc"), 0)
        self.assertEqual(_parse_size_to_bytes("10XY"), 0)


class HiCacheFileLRUTestBase(CustomTestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="hicache_lru_unit_")
        self.make_backend = _BackendBuilder(self.tmpdir)
        # Neutralise env vars so user shell can't leak settings into tests.
        self._env_overrides = [
            envs.SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE.override("0"),
            envs.SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE.override("0"),
        ]
        for cm in self._env_overrides:
            cm.__enter__()

    def tearDown(self):
        for cm in self._env_overrides:
            cm.__exit__(None, None, None)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TestEvictionDisabledByDefault(HiCacheFileLRUTestBase):
    def test_no_config_no_eviction(self):
        b = self.make_backend(max_size="0", min_free="0")
        self.assertFalse(b._evictor.enabled)
        # Set/get should still work as raw file storage.
        self.assertTrue(b.set("k1", _t(50)))
        self.assertTrue(b.exists("k1"))
        # No tracking happens.
        self.assertEqual(len(b._evictor._lru), 0)
        self.assertEqual(b._evictor._total_bytes, 0)


class TestCapBasedEviction(HiCacheFileLRUTestBase):
    def test_basic_lru_evicts_oldest(self):
        b = self.make_backend(max_size="300", eviction_ratio=1.0)
        self.assertTrue(b.set("a", _t(100)))
        self.assertTrue(b.set("b", _t(100)))
        self.assertTrue(b.set("c", _t(100)))
        self.assertEqual(b._evictor._total_bytes, 300)
        # Adding "d" forces eviction of "a" (oldest).
        self.assertTrue(b.set("d", _t(100)))
        self.assertLessEqual(b._evictor._total_bytes, 300)
        self.assertFalse(b.exists("a"))
        for k in ("b", "c", "d"):
            self.assertTrue(b.exists(k), f"{k} should still be present")

    def test_get_touches_recency(self):
        b = self.make_backend(max_size="300", eviction_ratio=1.0)
        b.set("a", _t(100))
        b.set("b", _t(100))
        b.set("c", _t(100))
        # Access "a" -> now "b" is the LRU.
        b.get("a", target_location=_t(100))
        # Inserting "d" should evict "b", not "a".
        b.set("d", _t(100))
        self.assertTrue(b.exists("a"), "a was just-accessed and must survive")
        self.assertFalse(b.exists("b"), "b should be the new LRU and got evicted")

    def test_value_larger_than_cap_rejected(self):
        b = self.make_backend(max_size="100")
        self.assertFalse(b.set("too_big", _t(200)))
        self.assertFalse(b.exists("too_big"))
        self.assertEqual(b._evictor._total_bytes, 0)
        self.assertEqual(len(b._evictor._lru), 0)

    def test_eviction_ratio_drops_to_watermark(self):
        # ratio=0.5 -> evict down to ~50% of the cap before adding.
        b = self.make_backend(max_size="400", eviction_ratio=0.5)
        for k in ("a", "b", "c", "d"):
            b.set(k, _t(100))
        self.assertEqual(b._evictor._total_bytes, 400)
        # target = 0.5*400 - 100 = 100, then +100 -> 200.
        b.set("e", _t(100))
        self.assertLessEqual(b._evictor._total_bytes, 200)

    def test_repeated_set_same_key_is_noop(self):
        b = self.make_backend(max_size="300")
        self.assertTrue(b.set("a", _t(100)))
        self.assertEqual(b._evictor._total_bytes, 100)
        # Same key, different value -- fast path skips rewrite.
        self.assertTrue(b.set("a", _t(100)))
        self.assertEqual(b._evictor._total_bytes, 100)
        self.assertEqual(len(b._evictor._lru), 1)

    def test_clear_resets_state(self):
        b = self.make_backend(max_size="300")
        b.set("a", _t(100))
        b.set("b", _t(100))
        self.assertEqual(b._evictor._total_bytes, 200)
        self.assertTrue(b.clear())
        self.assertEqual(b._evictor._total_bytes, 0)
        self.assertEqual(len(b._evictor._lru), 0)
        self.assertFalse(b.exists("a"))


class TestScanExistingFiles(HiCacheFileLRUTestBase):
    def test_scan_seeds_lru_in_mtime_order(self):
        # Pre-create files, then check older mtimes land at the LRU front.
        d = tempfile.mkdtemp(prefix="hicache_seed_", dir=self.tmpdir)
        cfg = _make_config(
            model="seedmodel",
            extra_config={"max_size": "1000", "min_free_space": "0"},
        )
        # Files must end with the expected suffix for the rank/model.
        suffix = "_seedmodel_0_1_page1st"
        # Create older "old.bin" first, then newer "new.bin".
        old_path = os.path.join(d, f"old{suffix}.bin")
        new_path = os.path.join(d, f"new{suffix}.bin")
        with open(old_path, "wb") as f:
            f.write(b"x" * 50)
        # Force older mtime on old_path.
        old_t = time.time() - 100
        os.utime(old_path, (old_t, old_t))
        with open(new_path, "wb") as f:
            f.write(b"y" * 70)
        b = HiCacheFile(cfg, file_path=d)
        self.assertEqual(b._evictor._total_bytes, 50 + 70)
        # First key in _lru should be the oldest (front = LRU).
        keys = list(b._evictor._lru.keys())
        self.assertEqual(keys[0], f"old{suffix}")
        self.assertEqual(keys[1], f"new{suffix}")


class TestCPSuffix(HiCacheFileLRUTestBase):
    """Distinct CP ranks must not share a file key."""

    def test_cp_disabled_has_no_cp_suffix(self):
        b = self.make_backend(attn_cp_size=1, attn_cp_rank=0)
        self.assertNotIn("_cp", b.config_suffix)

    def test_distinct_cp_ranks_get_distinct_suffix(self):
        b0 = self.make_backend(attn_cp_rank=0, attn_cp_size=8, subdir="cp")
        b1 = self.make_backend(attn_cp_rank=1, attn_cp_size=8, subdir="cp")
        self.assertNotEqual(b0.config_suffix, b1.config_suffix)
        self.assertTrue(b0.config_suffix.endswith("_cp0_8"))
        self.assertTrue(b1.config_suffix.endswith("_cp1_8"))
        # Same logical key maps to different files per CP rank -> no write race.
        self.assertNotEqual(b0._get_suffixed_key("k"), b1._get_suffixed_key("k"))

    def test_cp_suffix_applies_to_mla(self):
        # MLA drops tp from the suffix; the CP tag keeps ranks isolated.
        b0 = self.make_backend(is_mla=True, attn_cp_rank=0, attn_cp_size=4, subdir="m")
        b1 = self.make_backend(is_mla=True, attn_cp_rank=3, attn_cp_size=4, subdir="m")
        self.assertTrue(b0.config_suffix.endswith("_cp0_4"))
        self.assertTrue(b1.config_suffix.endswith("_cp3_4"))
        self.assertNotEqual(b0.config_suffix, b1.config_suffix)


class TestMLAOwnerGating(HiCacheFileLRUTestBase):
    def test_mla_rank0_owns_eviction(self):
        b = self.make_backend(max_size="200", is_mla=True, tp_rank=0, tp_size=2)
        self.assertTrue(b._evictor.enabled)

    def test_mla_rank1_only_creates_its_mamba_files(self):
        b = self.make_backend(max_size="200", is_mla=True, tp_rank=1, tp_size=2)
        # Replicated MLA files are created by rank 0 only.
        self.assertFalse(b.set("a", _t(50)))
        self.assertFalse(b.exists("a"))
        self.assertTrue(b.set("a.mamba", _t(50)))
        self.assertEqual(b._evictor._total_bytes, 50)

    def test_mla_mamba_round_trip_keeps_each_tp_rank(self):
        """MLA shares KV files, but Mamba pages must not overwrite another rank's."""
        ranks = [
            self.make_backend(is_mla=True, tp_rank=rank, tp_size=2, subdir="shared")
            for rank in range(2)
        ]
        for rank, b in enumerate(ranks):
            self.assertTrue(b.set("a.mamba", _t(16, rank + 1)))
        for rank, b in enumerate(ranks):
            self.assertTrue(torch.equal(b.get("a.mamba", _t(16)), _t(16, rank + 1)))

    def test_mla_rank1_can_touch_existing_file(self):
        # Non-owner ranks may still touch existing files, just not create new ones.
        b = self.make_backend(max_size="200", is_mla=True, tp_rank=1, tp_size=2)
        path = os.path.join(b.file_path, f"{b._get_suffixed_key('a')}.bin")
        with open(path, "wb") as f:
            f.write(b"x" * 50)
        self.assertTrue(b.set("a", _t(50)))
        self.assertTrue(b.exists("a"))
        self.assertEqual(len(b._evictor._lru), 0)

    def test_non_mla_each_rank_owns_its_files(self):
        # Non-MLA: even rank > 0 is its own owner because suffix isolates files.
        b = self.make_backend(max_size="200", is_mla=False, tp_rank=3, tp_size=4)
        self.assertTrue(b._evictor.enabled)


class TestTrackOrTouch(HiCacheFileLRUTestBase):
    def test_set_fast_path_adopts_external_file(self):
        # A file written by another rank should be adopted on the next set().
        b = self.make_backend(max_size="500")
        # Manually drop a suffixed file with the right name on disk.
        suffixed = b._get_suffixed_key("xkey")
        path = os.path.join(b.file_path, f"{suffixed}.bin")
        with open(path, "wb") as f:
            f.write(b"a" * 80)
        self.assertEqual(b._evictor._total_bytes, 0)
        self.assertNotIn(suffixed, b._evictor._lru)
        # set() should hit the fast path and adopt the file.
        self.assertTrue(b.set("xkey", _t(80)))
        self.assertIn(suffixed, b._evictor._lru)
        self.assertEqual(b._evictor._total_bytes, 80)

    def test_get_adopts_external_file(self):
        b = self.make_backend(max_size="500")
        suffixed = b._get_suffixed_key("ykey")
        path = os.path.join(b.file_path, f"{suffixed}.bin")
        with open(path, "wb") as f:
            f.write(b"\x00" * 64)
        # get() should return the data and also adopt the file.
        out = b.get("ykey", target_location=_t(64))
        self.assertIsNotNone(out)
        self.assertIn(suffixed, b._evictor._lru)
        self.assertEqual(b._evictor._total_bytes, 64)


class TestMinFreeSpaceWatermark(HiCacheFileLRUTestBase):
    def test_refuses_when_fs_would_drop_below_min_free(self):
        # Force statvfs to report a tiny free figure so the watermark trips.
        b = self.make_backend(max_size="0", min_free="100")
        # 150B free, writing 100B leaves 50B < 100B watermark -> refuse.
        b._evictor._fs_stats = lambda: (1024, 150)
        self.assertFalse(b.set("nope", _t(100)))
        self.assertFalse(b.exists("nope"))

    def test_evicts_to_satisfy_min_free(self):
        b = self.make_backend(max_size="0", min_free="100")
        # Pre-seed LRU with one 80B entry that is on disk.
        suffixed = b._get_suffixed_key("victim")
        path = os.path.join(b.file_path, f"{suffixed}.bin")
        with open(path, "wb") as f:
            f.write(b"v" * 80)
        b._evictor._lru[suffixed] = 80
        b._evictor._total_bytes = 80
        # 130 free; +60 write needs evicting the 80B victim to clear the watermark.
        free = [130]

        def fake_fs_stats():
            return (1024, free[0])

        original_remove = os.remove

        def tracked_remove(p):
            # Simulate tmpfs immediate free on unlink.
            if os.path.exists(p):
                free[0] += os.path.getsize(p)
            return original_remove(p)

        with (
            mock.patch.object(b._evictor, "_fs_stats", side_effect=fake_fs_stats),
            mock.patch("os.remove", side_effect=tracked_remove),
        ):
            self.assertTrue(b.set("newk", _t(60)))
        self.assertFalse(b.exists("victim"))
        self.assertTrue(b.exists("newk"))


class TestPreReservationConcurrency(HiCacheFileLRUTestBase):
    def test_pre_reservation_visible_during_write(self):
        """An in-flight reservation must not be evicted by a concurrent set()."""
        b = self.make_backend(max_size="100", eviction_ratio=1.0)
        pending = b._get_suffixed_key("A")
        with b._evictor._lock:
            b._evictor._lru[pending] = 60
            b._evictor._pending_writes.add(pending)
            b._evictor._total_bytes = 60

        self.assertFalse(b.set("B", _t(60)))
        self.assertIn(pending, b._evictor._lru)
        self.assertIn(pending, b._evictor._pending_writes)
        self.assertEqual(b._evictor._total_bytes, sum(b._evictor._lru.values()))
        self.assertLessEqual(b._evictor._total_bytes, 100)


class TestMetadataCache(CustomTestCase):
    def test_metadata_cache_basic(self):
        cache = MetadataCache(ttl_seconds=1.0)
        cache.add("k1")
        self.assertTrue(cache.contains("k1"))
        self.assertFalse(cache.contains("k2"))
        cache.remove("k1")
        self.assertFalse(cache.contains("k1"))

    def test_metadata_cache_ttl(self):
        cache = MetadataCache(ttl_seconds=0.1)
        cache.add("k1")
        self.assertTrue(cache.contains("k1"))
        time.sleep(0.2)
        self.assertFalse(cache.contains("k1"))

    def test_metadata_cache_hard_ttl(self):
        cache = MetadataCache(ttl_seconds=0.3)
        cache.add("k1")
        time.sleep(0.15)
        # Try updating k1
        cache.add("k1")
        # Expiry is still 0.3s from original timestamp, i.e. 0.15s from now.
        time.sleep(0.2)
        self.assertFalse(cache.contains("k1"))

    def test_metadata_cache_infinite_ttl(self):
        cache = MetadataCache(ttl_seconds=-1.0)
        cache.add("k1")
        time.sleep(0.3)
        self.assertTrue(cache.contains("k1"))


class TestHiCacheFileMetadataIntegration(HiCacheFileLRUTestBase):
    def test_disabled_by_default(self):
        b = self.make_backend()
        self.assertIsNone(b.metadata_cache)
        self.assertFalse(b.enable_metadata_cache)

    def test_startup_scanning_populates_cache(self):
        d = tempfile.mkdtemp(prefix="hicache_metadata_seed_", dir=self.tmpdir)
        cfg = _make_config(
            model="seedmodel",
            extra_config={"metadata_ttl": 5.0, "enable_metadata_cache": True},
        )
        suffix = "_seedmodel_0_1_page1st"

        # Pre-create a suffixed bin file on disk
        with open(os.path.join(d, f"k1{suffix}.bin"), "wb") as f:
            f.write(b"data")

        b = HiCacheFile(cfg, file_path=d)
        # It should be found in metadata cache on startup
        self.assertTrue(b.metadata_cache.contains(f"k1{suffix}"))

    def test_write_and_read_populates_cache(self):
        b = self.make_backend(metadata_ttl=5.0, enable_metadata_cache=True)
        suffix = b.config_suffix

        self.assertFalse(b.metadata_cache.contains(f"k1{suffix}"))
        b.set("k1", _t(50))
        # After set, it must be in the metadata cache
        self.assertTrue(b.metadata_cache.contains(f"k1{suffix}"))

        # Evict manually from metadata cache and call get
        b.metadata_cache.clear()
        self.assertFalse(b.metadata_cache.contains(f"k1{suffix}"))
        b.get("k1", target_location=_t(50))
        # Get should populate it back
        self.assertTrue(b.metadata_cache.contains(f"k1{suffix}"))

    def test_eviction_removes_from_metadata_cache(self):
        # max_size=200, so setting three 100B tensors will evict the oldest
        b = self.make_backend(
            max_size="200",
            eviction_ratio=1.0,
            metadata_ttl=-1.0,
            enable_metadata_cache=True,
        )
        suffix = b.config_suffix

        b.set("k1", _t(100))
        b.set("k2", _t(100))
        self.assertTrue(b.metadata_cache.contains(f"k1{suffix}"))
        self.assertTrue(b.metadata_cache.contains(f"k2{suffix}"))

        # Forces eviction of k1
        b.set("k3", _t(100))
        self.assertFalse(b.metadata_cache.contains(f"k1{suffix}"))
        self.assertTrue(b.metadata_cache.contains(f"k2{suffix}"))
        self.assertTrue(b.metadata_cache.contains(f"k3{suffix}"))

    def test_batch_exists_bypass_scandir(self):
        b = self.make_backend(metadata_ttl=5.0, enable_metadata_cache=True)
        suffix = b.config_suffix

        b.set("k1", _t(50))
        b.set("k2", _t(50))

        # Now patch os.scandir and os.path.exists
        with (
            mock.patch("os.scandir") as mock_scandir,
            mock.patch("os.path.exists") as mock_exists,
        ):
            mock_exists.return_value = True

            # batch_exists_v2 for k1 and k2 should hit the metadata cache and NOT call os.scandir or os.path.exists
            res = b.batch_exists_v2(["k1", "k2"])
            self.assertEqual(res.kv_hit_pages, 2)
            mock_scandir.assert_not_called()
            mock_exists.assert_not_called()

            # Querying "k3" (miss) should fall back to os.path.exists once but still NOT call os.scandir
            res = b.batch_exists_v2(["k3"])
            self.assertEqual(
                res.kv_hit_pages, 1
            )  # since mock_exists returns True, k3 exists physically
            mock_scandir.assert_not_called()
            mock_exists.assert_called_once()


def _dcp_config(rank=0, tp=4, dcp=2, **overrides):
    cfg = replace(
        _make_config(
            tp_rank=rank,
            tp_size=tp,
            is_mla=True,
            model="test/model",
            extra_config={
                "max_size": "2",
                "min_free_space": "0",
                "eviction_ratio": 1.0,
            },
        ),
        dcp_size=dcp,
        dcp_rank=rank % dcp,
        logical_page_size=64 * dcp,
    )
    return replace(cfg, **overrides)


class TestDcpStorage(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(self.directory)
        )

    def test_shard_keys_and_writer_selection(self):
        for tp, dcp, mla in (
            (2, 2, True),
            (4, 2, True),
            (4, 4, True),
            (4, 1, True),
            (4, 1, False),
        ):
            with self.subTest(tp=tp, dcp=dcp, mla=mla):
                keys = []
                for rank in range(tp):
                    cfg = _dcp_config(rank, tp, dcp, is_mla_model=mla)
                    backend = HiCacheFile(cfg)
                    controller = HiCacheController.__new__(HiCacheController)
                    controller.storage_config = cfg
                    owner = not mla or rank < dcp
                    self.assertEqual(cfg.is_storage_writer, owner)
                    self.assertEqual(controller.backup_skip, not owner)
                    self.assertEqual(
                        backend._evictor._owns(backend._get_suffixed_key("page")), owner
                    )
                    key = backend._get_suffixed_key("page")
                    keys.append(key)
                    if dcp == 1:
                        shard = "" if mla else f"_{rank}_{tp}"
                        self.assertEqual(key, f"page_test-model{shard}_page1st")
                    elif rank >= dcp:
                        self.assertEqual(key, keys[rank % dcp])
                self.assertEqual(len(set(keys)), dcp if mla else tp)

    def test_key_separation_and_invalid_identity(self):
        variants = (
            {},
            {"tp_size": 2},
            {"dcp_size": 4},
            {"logical_page_size": 256},
            {"model_name": "other"},
            {"pp_size": 2, "pp_rank": 1},
            {"attn_cp_size": 2, "attn_cp_rank": 1},
        )
        keys = [
            HiCacheFile(_dcp_config(**v))._get_suffixed_key("page") for v in variants
        ]
        self.assertEqual(len(set(keys)), len(variants))
        for invalid in (
            {"dcp_size": 0},
            {"dcp_rank": 2},
            {"tp_rank": 1},
            {"tp_rank": 4},
            {"tp_size": 3},
            {"is_mla_model": False},
            {"logical_page_size": None},
            {"logical_page_size": 127},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _dcp_config(**invalid)

    def test_file_reload_and_owner_eviction(self):
        for rank in range(4):
            backend = HiCacheFile(_dcp_config(rank))
            self.assertEqual(
                backend.set(
                    "page" if rank < 2 else "unowned",
                    torch.full((2,), rank, dtype=torch.uint8),
                ),
                rank < 2,
            )
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 2)
        # Independent backends model fresh engines, including replica readers.
        readers = [HiCacheFile(_dcp_config(rank)) for rank in range(4)]
        for rank, backend in enumerate(readers):
            torch.testing.assert_close(
                backend.get("page", torch.empty(2, dtype=torch.uint8)),
                torch.full((2,), rank % 2, dtype=torch.uint8),
            )
        self.assertTrue(readers[0].set("next", torch.zeros(2, dtype=torch.uint8)))
        self.assertFalse(readers[0].exists("page"))
        self.assertTrue(readers[1].exists("page"))
        self.assertEqual([b._evictor._total_bytes for b in readers], [2, 2, 0, 0])

    def _hybrid_backend(self, rank, dcp=2, max_size=0):
        cfg = _dcp_config(
            rank,
            dcp=dcp,
            extra_config={
                "max_size": max_size,
                "min_free_space": 0,
                "eviction_ratio": 1,
                "enable_metadata_cache": False,
            },
        )
        backend = HiCacheFile(cfg)
        data = torch.tensor([[rank, 10], [rank, 20]], dtype=torch.uint8)
        backend.register_mem_host_pool_v2(
            SimpleNamespace(
                page_size=1,
                data=data,
                get_data_page=lambda index, flat=False: data[index].clone(),
                get_dummy_flat_data_page=lambda: torch.empty(2, dtype=torch.uint8),
                set_from_flat_data_page=lambda index, value: data[index].copy_(value),
            ),
            PoolName.MAMBA,
        )
        return backend

    def test_kda_keys_and_state_slots(self):
        for dcp in (1, 2):
            with self.subTest(dcp=dcp):
                backends = [self._hybrid_backend(rank, dcp) for rank in range(4)]
                self.assertEqual(
                    len({b._get_component_key("page") for b in backends}), dcp
                )
                self.assertEqual(
                    len(
                        {b._get_component_key("page", PoolName.MAMBA) for b in backends}
                    ),
                    4,
                )
                transfer = PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=torch.tensor([1]),
                    keys=["page"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
                for rank, backend in enumerate(backends):
                    cc = HybridCacheController.__new__(HybridCacheController)
                    cc.storage_config = _dcp_config(rank, dcp=dcp)
                    self.assertTrue(cc.should_backup(transfer))
                    self.assertEqual(cc.backup_skip, rank >= dcp)
                    # Old MLA state keys must miss, even when KV exists.
                    backend.set("page", _t(2))
                    legacy_path = Path(self.directory) / (
                        f"page.mamba{backend.config_suffix}.bin"
                    )
                    legacy_path.write_bytes(bytes([99, 99]))
                    self.assertEqual(
                        backend.batch_exists_v2(["page"], [transfer]).kv_hit_pages, 0
                    )
                    self.assertEqual(
                        backend.batch_set_v2([transfer]), {PoolName.MAMBA: [True]}
                    )
                    reader = self._hybrid_backend(rank, dcp)
                    state = reader.registered_pools[PoolName.MAMBA].data
                    state.zero_()
                    self.assertEqual(
                        reader.batch_get_v2([transfer]), {PoolName.MAMBA: [True]}
                    )
                    torch.testing.assert_close(
                        state, torch.tensor([[0, 0], [rank, 20]], dtype=torch.uint8)
                    )

    def test_sparse_checkpoint_intersection_and_cancelled_rank(self):
        tokens = list(range(1024))
        keys = get_storage_hash_str(tokens, None, page_size=128)
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["__placeholder__"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        controllers, operations = [], []
        for rank, checkpoints in enumerate(([4, 8], [4, 6])):
            backend = self._hybrid_backend(rank)
            for key in keys:
                self.assertTrue(backend.set(key, _t(2)))
            for page in checkpoints:
                key = backend._log_key(PoolName.MAMBA, keys[page - 1])
                self.assertTrue(backend.set(key, _t(2)))
            result = backend.batch_exists_v2(keys, [transfer])
            self.assertEqual(result.restorable_prefix_pages, checkpoints)
            cc = HybridCacheController.__new__(HybridCacheController)
            cc.storage_backend = backend
            cc.page_size = 128
            cc.prefetch_hits_sync_groups = []
            cc.mem_pool_host = SimpleNamespace(entry_map={})
            cc._host_pool_schemas = []
            op = PrefetchOperation(
                CacheRequestHandle("test", 0), tokens, pool_transfers=[transfer]
            )
            _, hit = cc._storage_hit_query(op)
            self.assertEqual(hit, checkpoints[-1] * 128)
            controllers.append(cc)
            operations.append(op)

        for rank, cc in enumerate(controllers):
            other = operations[1 - rank]
            peer = torch.zeros(9, dtype=torch.int)
            peer[0] = 1
            peer[other.pool_storage_result.restorable_prefix_pages] = 1

            schema = cc._host_pool_schema(cc.prefetch_hits_sync_groups)

            def reduce(tensor, op, groups, peer=peer, schema=schema):
                # Restorable flags lead; per-pool verdicts trail them.
                self.assertEqual(tensor.numel(), peer.numel() + len(schema))
                self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                tensor[: peer.numel()] = torch.minimum(tensor[: peer.numel()], peer)

            cc._all_reduce = mock.Mock(side_effect=reduce)
            local = operations[rank]
            self.assertEqual(
                cc._sync_prefetch_hit_query(
                    local, local.pool_storage_result.kv_hit_pages * 128
                ),
                512,
            )
            local.mark_terminate()
            self.assertEqual(cc._sync_prefetch_hit_query(local, 0), 0)
            self.assertEqual(cc._all_reduce.call_count, 2)

    def test_eviction_owns_only_local_state_and_selected_mla(self):
        # Ranks 0 and 2 share MLA keys. Both still own their distinct KDA files.
        writer = self._hybrid_backend(0)
        peer = self._hybrid_backend(2)
        self.assertTrue(writer.set("kv", _t(2)))
        self.assertTrue(
            writer.set(
                writer._log_key(PoolName.MAMBA, "state0"),
                _t(2),
            )
        )
        self.assertTrue(
            peer.set(
                peer._log_key(PoolName.MAMBA, "state2"),
                _t(2),
            )
        )
        backend = self._hybrid_backend(2, max_size=2)
        owned = backend._get_component_key("state2", PoolName.MAMBA)
        self.assertEqual(list(backend._evictor._lru), [owned])
        # A read of shared MLA must not adopt it into rank 2's eviction ledger.
        self.assertIsNotNone(backend.get("kv", torch.empty(2, dtype=torch.uint8)))
        self.assertEqual(list(backend._evictor._lru), [owned])
        self.assertFalse(backend.set("new-kv", _t(2)))
        self.assertTrue(
            backend.set(
                backend._log_key(PoolName.MAMBA, "new-state"),
                _t(2, 1),
            )
        )
        self.assertFalse((Path(self.directory) / f"{owned}.bin").exists())
        self.assertTrue(writer.exists("kv"))
        self.assertTrue(writer.exists(writer._log_key(PoolName.MAMBA, "state0")))
        self.assertEqual(backend._evictor._total_bytes, 2)
        # The selected MLA writer shares one cap between its MLA and KDA files.
        selected = self._hybrid_backend(0, max_size=4)
        self.assertEqual(selected._evictor._total_bytes, 4)
        self.assertTrue(
            selected.set(
                selected._log_key(PoolName.MAMBA, "next"),
                _t(2, 1),
            )
        )
        self.assertLessEqual(selected._evictor._total_bytes, 4)
        self.assertTrue(backend.exists(backend._log_key(PoolName.MAMBA, "new-state")))

    def test_attachment_guards(self):
        for case in (
            "backend",
            "non_mla",
            "dummy",
            "split",
            "extra_pool",
            "file",
            "mooncake",
            "file_kda",
            "mooncake_kda",
            "wrong_pool",
        ):
            host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
            host.kv_buffer = None if case == "dummy" else object()
            host.layout = "page_first"
            if case == "split":
                host.layout = "page_first_kv_split"
            cc = HiCacheController.__new__(HiCacheController)
            cc.enable_storage = False
            cc.host_memory_mode = "cache"
            cc.storage_host_pool = (
                SimpleNamespace(layout=host.layout) if case == "non_mla" else host
            )
            entries = [SimpleNamespace(name=PoolName.KV, host_pool=host)]
            if case in ("extra_pool", "wrong_pool", "file_kda", "mooncake_kda"):
                entries.append(
                    SimpleNamespace(
                        name=PoolName.SWA if case == "extra_pool" else PoolName.MAMBA,
                        host_pool=object()
                        if case == "wrong_pool"
                        else MambaPoolHost.__new__(MambaPoolHost),
                    )
                )
            cc.mem_pool_host = SimpleNamespace(entries=entries)
            accepted = case in ("file", "mooncake", "file_kda", "mooncake_kda")
            cc._stop_storage_threads = mock.Mock(
                side_effect=RuntimeError("past validation") if accepted else None
            )
            with (
                self.subTest(case=case),
                mock.patch(
                    "sglang.srt.managers.cache_controller.get_memory",
                    return_value=SimpleNamespace(
                        hicache_storage_key_scheme="rank-suffix"
                    ),
                ),
                mock.patch(
                    "sglang.srt.managers.cache_controller.get_parallel",
                    return_value=SimpleNamespace(attn_dcp_size=2),
                ),
                self.assertRaisesRegex(RuntimeError, "previous detach")
                if accepted
                else self.assertRaises(NotImplementedError),
            ):
                cc.attach_storage_backend(
                    "nixl"
                    if case == "backend"
                    else "mooncake"
                    if case.startswith("mooncake")
                    else "file"
                )
            self.assertEqual(cc._stop_storage_threads.call_count, int(accepted))
            self.assertFalse(cc.enable_storage)


class TestLayoutTagSuffix(unittest.TestCase):
    """The file backend's per-rank key suffix must distinguish KV layouts."""

    def _suffix_with(self, *, is_page_first_layout, extra_config=None):
        cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=is_page_first_layout,
            model_name="testmodel",
            extra_config=extra_config,
        )
        with tempfile.TemporaryDirectory() as d:
            b = HiCacheFile(cfg, file_path=d)
            return b.config_suffix, b.tp_config_suffix

    def test_file_round_trip_isolated_by_storage_layout(self):
        base = replace(_make_config(), is_page_first_layout=False)
        # Same token hash, model, dtype, ranks and byte count; only the
        # serialization order differs. Do not supply an extra_backend_tag.
        layer_page = torch.arange(24, dtype=torch.float16).reshape(2, 2, 3, 2, 1)
        head_page = layer_page.transpose(1, 3).contiguous()
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory),
        ):

            def open_backend(layout):
                return HiCacheFile(
                    replace(base, storage_page_layout=layout), file_path=directory
                )

            layer = open_backend("layer_first")
            head = open_backend("page_head")
            legacy = HiCacheFile(base, file_path=directory)
            self.assertTrue(
                legacy.set("prefix", torch.zeros_like(layer_page.flatten()))
            )
            for reader in (layer, head):
                self.assertIsNone(
                    reader.get("prefix", torch.empty_like(layer_page.flatten()))
                )
            self.assertTrue(layer.set("prefix", layer_page.flatten()))
            self.assertIsNone(head.get("prefix", torch.empty_like(head_page.flatten())))
            self.assertTrue(head.set("prefix", head_page.flatten()))
            for layout, expected in (
                ("layer_first", layer_page),
                ("page_head", head_page),
            ):
                with self.subTest(layout=layout):
                    actual = open_backend(layout).get(
                        "prefix", torch.empty_like(expected)
                    )
                    self.assertIsNotNone(actual)
                    self.assertTrue(torch.equal(actual, expected))

    def test_page_first_layout_marks_suffix(self):
        plain_suffix, plain_tp_suffix = self._suffix_with(is_page_first_layout=False)
        paged_suffix, paged_tp_suffix = self._suffix_with(is_page_first_layout=True)
        self.assertNotEqual(plain_suffix, paged_suffix)
        self.assertIn("_page1st", paged_suffix)
        self.assertIn("_page1st", paged_tp_suffix)
        self.assertNotIn("_page1st", plain_suffix)
        self.assertNotIn("_page1st", plain_tp_suffix)

    def test_extra_backend_tag_marks_suffix(self):
        plain_suffix, _ = self._suffix_with(is_page_first_layout=False)
        tagged_suffix, tagged_tp_suffix = self._suffix_with(
            is_page_first_layout=False,
            extra_config={"extra_backend_tag": "v2"},
        )
        self.assertNotEqual(plain_suffix, tagged_suffix)
        self.assertIn("_bktv2", tagged_suffix)
        self.assertIn("_bktv2", tagged_tp_suffix)

    def test_layout_and_backend_tag_compose(self):
        base, _ = self._suffix_with(is_page_first_layout=False)
        only_layout, _ = self._suffix_with(is_page_first_layout=True)
        only_tag, _ = self._suffix_with(
            is_page_first_layout=False,
            extra_config={"extra_backend_tag": "v2"},
        )
        both, _ = self._suffix_with(
            is_page_first_layout=True,
            extra_config={"extra_backend_tag": "v2"},
        )
        # All four namespaces are pairwise disjoint.
        suffixes = {base, only_layout, only_tag, both}
        self.assertEqual(len(suffixes), 4)


class TestUncachedBatchExists(HiCacheFileLRUTestBase):
    def test_lookup_only_checks_requested_component_files(self):
        b = self.make_backend(enable_metadata_cache=False)
        for key in ("k1", "k2", "k1.mamba"):
            self.assertTrue(b.set(key, _t(50)))
        # A directory named like a cache page must not count as a hit.
        os.mkdir(os.path.join(b.file_path, f"{b._get_component_key('k3')}.bin"))
        keys = ["k1", "k2", "k3"]
        with mock.patch("os.scandir", side_effect=AssertionError("full-store scan")):
            self.assertEqual(b.batch_exists_v2(keys).kv_hit_pages, 2)
            result = b.batch_exists_v2(keys, [PoolTransfer(name=PoolName.MAMBA)])
            self.assertEqual(result.kv_hit_pages, 1)
            self.assertEqual(result.extra_pool_hit_pages[PoolName.MAMBA], 1)
            os.remove(os.path.join(b.file_path, f"{b._get_component_key('k1')}.bin"))
            self.assertEqual(b.batch_exists_v2(keys).kv_hit_pages, 0)
            self.assertEqual(b.batch_exists_v2([]).kv_hit_pages, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
