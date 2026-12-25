# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Unit & integration tests for the HiCache ``nixl_segment`` storage backend.

Pure CPU unit tests exercise ``HiCacheNixlSegment`` through a POSIX-backed fake
NIXL agent (no GPU or NIXL library required). When NIXL is installed, real NIXL
POSIX ``io_uring`` + ``O_DIRECT`` integration tests also run.
"""

from __future__ import annotations

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ctypes
import errno
import os
import resource
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory
from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.mem_cache.storage.nixl_segment import (
    HiCacheNixlSegment,
    HiCacheNixlSegmentConfig,
)
from sglang.srt.mem_cache.storage.nixl_segment.config import _sanitize_ring_name
from sglang.test.test_utils import CustomTestCase

try:
    from nixl._api import nixl_agent as _real_nixl_agent  # noqa: F401

    _HAS_REAL_NIXL = True
except Exception:
    _HAS_REAL_NIXL = False


# ======================================================================
# Mock HostKVCache pools & faithful file-backed Fake NIXL Agent
# ======================================================================
class _MockZeroCopyPool:
    """Mimics SGLang's page_first_direct HostKVCache."""

    def __init__(
        self,
        num_pages: int,
        page_bytes: int,
        parts_per_page: int = 1,
        page_size: int = 128,
        aligned: bool = True,
    ):
        self.layout = "page_first_direct"
        self.page_size = page_size
        self.num_pages = num_pages
        self.parts_per_page = parts_per_page
        self._aligned = aligned
        assert page_bytes % parts_per_page == 0
        self.part_bytes = page_bytes // parts_per_page
        self.kv_buffer = alloc_mmap(
            (num_pages, parts_per_page, self.part_bytes), torch.uint8
        )

    def is_stride_page_aligned(self, align: int = 4096) -> bool:
        return self._aligned and (self.part_bytes % align) == 0

    def get_hybrid_pool_buffer(self):
        return [self.kv_buffer]

    def get_page_buffer_meta(self, host_indices: torch.Tensor):
        page_num = len(host_indices) // self.page_size
        ptrs = []
        sizes = []
        base = self.kv_buffer.data_ptr()
        page_stride = self.parts_per_page * self.part_bytes
        for i in range(page_num):
            pidx = int(host_indices[i * self.page_size].item()) // self.page_size
            for m in range(self.parts_per_page):
                ptrs.append(base + pidx * page_stride + m * self.part_bytes)
                sizes.append(self.part_bytes)
        return ptrs, sizes


class _MockBouncePool:
    """Mimics a non-zero-copy (layer_first / unaligned) HostKVCache for v1 & v2."""

    def __init__(self, num_pages: int, page_bytes: int, page_size: int = 128):
        self.layout = "layer_first"
        self.page_size = page_size
        self.page_bytes = page_bytes
        self.kv_buffer = torch.zeros((num_pages, page_bytes), dtype=torch.uint8)
        self.data = self.kv_buffer

    def is_stride_page_aligned(self, align: int = 4096) -> bool:
        return False

    def get_dummy_flat_data_page(self):
        return torch.zeros((self.page_bytes,), dtype=torch.uint8)

    def get_data_page(self, idx: torch.Tensor, flat: bool = True):
        pidx = int(idx.item()) // self.page_size
        return self.data[pidx]

    def set_from_flat_data_page(self, idx: torch.Tensor, buf: torch.Tensor):
        pidx = int(idx.item()) // self.page_size
        self.data[pidx].copy_(buf[: self.page_bytes])


class _FakeNixlAgent:
    """Faithful POSIX-backed fake NIXL agent for GPU/NIXL-free CI unit testing."""

    def __init__(
        self,
        name: str,
        *,
        fail_reads: bool = False,
        fail_writes: bool = False,
        raise_writes: bool = False,
        proc_polls: int = 0,
        on_transfer_hook: Optional[Callable[[str, list, list], None]] = None,
    ):
        self.name = name
        self.fail_reads = fail_reads
        self.fail_writes = fail_writes
        self.raise_writes = raise_writes
        self.proc_polls = proc_polls
        self.on_transfer_hook = on_transfer_hook
        self.registered: List[Tuple[Any, str]] = []
        self._handles: Dict[int, dict] = {}
        self._next_handle = 1
        self.poll_calls = 0

    def register_memory(self, descs, mem_type: str):
        tok = (list(descs), mem_type)
        self.registered.append(tok)
        return tok

    def deregister_memory(self, tok):
        if tok in self.registered:
            self.registered.remove(tok)

    def get_xfer_descs(self, descs, mem_type: str):
        return (list(descs), mem_type)

    def initialize_xfer(self, direction: str, mem_descs, file_descs, peer_name: str):
        hid = self._next_handle
        self._next_handle += 1
        self._handles[hid] = {
            "dir": direction,
            "mem": mem_descs[0],
            "file": file_descs[0],
            "remaining_polls": self.proc_polls,
            "done_state": "DONE",
        }
        return hid

    def transfer(self, hid: int) -> str:
        info = self._handles[hid]
        direction = info["dir"]
        if self.on_transfer_hook is not None:
            self.on_transfer_hook(direction, info["mem"], info["file"])
        if direction == "WRITE" and self.raise_writes:
            raise RuntimeError("injected write transfer exception")
        if direction == "WRITE" and self.fail_writes:
            info["done_state"] = "ERR"
            return "ERR"
        if direction == "READ" and self.fail_reads:
            info["done_state"] = "ERR"
            return "ERR"

        for (m_addr, m_sz, _), (f_off, f_sz, fd) in zip(info["mem"], info["file"]):
            assert m_sz == f_sz
            if direction == "WRITE":
                payload = ctypes.string_at(m_addr, m_sz)
                written = os.pwrite(fd, payload, f_off)
                assert written == m_sz
            else:
                payload = os.pread(fd, m_sz, f_off)
                assert len(payload) == m_sz
                ctypes.memmove(m_addr, payload, m_sz)

        if info["remaining_polls"] > 0:
            return "PROC"
        return info["done_state"]

    def check_xfer_state(self, hid: int) -> str:
        self.poll_calls += 1
        info = self._handles[hid]
        if info["remaining_polls"] > 0:
            info["remaining_polls"] -= 1
            if info["remaining_polls"] > 0:
                return "PROC"
        return info["done_state"]

    def release_xfer_handle(self, hid: int) -> None:
        self._handles.pop(hid, None)


def _make_cfg(
    dirs: List[str],
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
    dp_rank: int = 0,
    attn_cp_rank: int = 0,
    is_mla_model: bool = False,
    model_name: str = "test_model",
    extra_overrides: Optional[dict] = None,
) -> HiCacheStorageConfig:
    extra: Dict[str, Any] = {
        "storage_dirs": dirs,
        "segment_size_mb": 1,
        "max_capacity_gb": 0.064,
        "prealloc_segments": 2,
        "persist_index": True,
        "use_uring": True,
        "use_direct_io": False,
    }
    if extra_overrides:
        extra.update(extra_overrides)
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=1,
        dp_rank=dp_rank,
        is_mla_model=is_mla_model,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
        extra_config=extra,
    )


def _make_mock_backend(
    cfg: HiCacheStorageConfig,
    agent_holder: Optional[Dict[str, _FakeNixlAgent]] = None,
    **agent_kwargs,
) -> HiCacheNixlSegment:
    def _factory(name: str) -> _FakeNixlAgent:
        ag = _FakeNixlAgent(name, **agent_kwargs)
        if agent_holder is not None:
            key = "read" if name.startswith("seg_r") else "write"
            agent_holder[key] = ag
        return ag

    return HiCacheNixlSegment(cfg, kwargs={"nixl_agent_factory": _factory})


# ======================================================================
# PART 1: Pure-Python Mocked-NIXL CI Unit Tests
# ======================================================================
class TestHiCacheNixlSegmentUnit(CustomTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="nixl_seg_unit_")
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_01_config_validation_and_knobs(self):
        base = str(self.tmp_path / "cfg")
        sc = _make_cfg(
            [base],
            tp_size=4,
            extra_overrides={
                "align_bytes": 4096,
                "segment_bytes": 512 * 1024,
                "max_capacity_gb": 0.5,
                "min_nvme_segments": 3,
                "wal_buffer_kb": 64,
                "wal_compact_bytes_mb": 1.5,
                "wal_compact_wraps": 5,
                "wal_checksum": True,
                "wal_fsync": True,
                "kv_cache_dtype": "fp8_e4m3",
                "metadata_fingerprint": "fp_v1",
                "nixl_sync_mode": "strict",
                "max_io_size_mb": 2,
                "bounce_batch_size": 7,
                "poll_yield_after_iters": 32,
                "poll_sleep_us": 25,
                "wait_timeout_s": 0.002,
                "max_open_fds_safety_ratio": 0.5,
                "strict_fd_check": False,
            },
        )
        cfg = HiCacheNixlSegmentConfig.from_extra_config(sc.extra_config, sc)
        self.assertEqual(cfg.align_bytes, 4096)
        self.assertEqual(cfg.segment_bytes, 512 * 1024)
        self.assertEqual(cfg.min_nvme_segments, 3)
        self.assertEqual(cfg.wal_buffer_bytes, 64 * 1024)
        self.assertEqual(cfg.wal_compact_bytes, int(1.5 * 1024 * 1024))
        self.assertEqual(cfg.wal_compact_wraps, 5)
        self.assertTrue(cfg.wal_checksum)
        self.assertTrue(cfg.wal_fsync)
        self.assertEqual(cfg.kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(cfg.metadata_fingerprint, "fp_v1")
        self.assertEqual(cfg.nixl_sync_mode, "strict")
        self.assertEqual(cfg.max_io_bytes, 2 * 1024 * 1024)
        self.assertEqual(cfg.bounce_batch_size, 7)
        self.assertEqual(cfg.poll_yield_after_iters, 32)
        self.assertEqual(cfg.poll_sleep_us, 25)
        self.assertAlmostEqual(cfg.wait_timeout_s, 0.002)

        for bad in (
            {"align_bytes": 3000},
            {"align_bytes": 256},
            {"segment_size_mb": 0},
            {"max_capacity_gb": -1},
            {"nixl_sync_mode": "invalid"},
            {"max_open_fds_safety_ratio": 1.5},
        ):
            bad_sc = _make_cfg([base], extra_overrides=bad)
            with self.assertRaises(ValueError):
                HiCacheNixlSegmentConfig.from_extra_config(bad_sc.extra_config, bad_sc)

        self.assertEqual(_sanitize_ring_name("../pool/a b:c"), "pool_a_b_c")

    def test_02_mla_multi_rank_reads_and_writes(self):
        """MLA rank-replicated single-writer (tp0) / multi-reader (tp1..tp3) via WAL tailing."""
        base = [str(self.tmp_path / "mla_store")]
        backends = []
        pools = []
        side_pools = []
        try:
            for r in (0, 1, 2, 3):
                cfg = _make_cfg(
                    base,
                    tp_rank=r,
                    tp_size=4,
                    is_mla_model=True,
                    extra_overrides={
                        "persist_index": False,
                        "segment_size_mb": 1,
                        "wal_compact_bytes_mb": 0.004,
                    },
                )
                b = _make_mock_backend(cfg)
                self.assertEqual(b.backup_skip, r != 0)
                self.assertEqual(b.is_storage_writer, r == 0)
                self.assertTrue(b.rank_dir.endswith("rank_0"))
                kp = _MockZeroCopyPool(
                    num_pages=8, page_bytes=64 * 1024, parts_per_page=1
                )
                sp = _MockZeroCopyPool(
                    num_pages=8, page_bytes=32 * 1024, parts_per_page=1
                )
                b.register_mem_pool_host(kp)
                b.register_mem_host_pool_v2(sp, PoolName.INDEXER)
                backends.append(b)
                pools.append(kp)
                side_pools.append(sp)

            keys = [f"mla_k_{i}" for i in range(4)]
            idx = torch.arange(4 * 128, dtype=torch.int64)
            torch.manual_seed(100)
            gt_k = torch.randint(0, 255, pools[0].kv_buffer[:4].shape, dtype=torch.uint8)
            gt_s = torch.randint(
                0, 255, side_pools[0].kv_buffer[:4].shape, dtype=torch.uint8
            )
            pools[0].kv_buffer[:4].copy_(gt_k)
            side_pools[0].kv_buffer[:4].copy_(gt_s)

            self.assertTrue(all(backends[0].batch_set_v1(keys, idx)))
            r2 = backends[0].batch_set_v2(
                [PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx)]
            )
            self.assertTrue(all(r2[PoolName.INDEXER]))

            for r in (0, 1, 2, 3):
                self.assertEqual(backends[r].batch_exists(keys), 4)
                ex2 = backends[r].batch_exists_v2(
                    keys,
                    [
                        PoolTransfer(
                            name=PoolName.INDEXER, hit_policy=PoolHitPolicy.ALL_PAGES
                        )
                    ],
                )
                self.assertEqual(ex2.kv_hit_pages, 4)
                self.assertEqual(ex2.restorable_prefix_pages, [1, 2, 3, 4])

                pools[r].kv_buffer[:4].zero_()
                side_pools[r].kv_buffer[:4].zero_()
                self.assertTrue(all(backends[r].batch_get_v1(keys, idx)))
                g2 = backends[r].batch_get_v2(
                    [PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx)]
                )
                self.assertTrue(all(g2[PoolName.INDEXER]))
                self.assertTrue(torch.equal(pools[r].kv_buffer[:4], gt_k))
                self.assertTrue(torch.equal(side_pools[r].kv_buffer[:4], gt_s))

            backends[0].checkpoint()
            keys2 = [f"mla_k2_{i}" for i in range(4)]
            self.assertTrue(all(backends[0].batch_set_v1(keys2, idx)))
            for r in (1, 2, 3):
                self.assertEqual(backends[r].batch_exists(keys + keys2), 8)

            cfg_dp = _make_cfg(base, tp_rank=0, dp_rank=1, pp_rank=2, attn_cp_rank=3)
            b_dp = _make_mock_backend(cfg_dp)
            self.assertTrue(b_dp.rank_dir.endswith("rank_dp1_pp2_cp3_tp0"))
            b_dp.close()
        finally:
            for b in reversed(backends):
                b.close()

    def test_03_v1_bounce_buffer_chunking_and_thread_safety(self):
        base = [str(self.tmp_path / "v1_bounce")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "bounce_batch_size": 3,
                "segment_bytes": 512 * 1024,
                "persist_index": False,
            },
        )
        b = _make_mock_backend(cfg)
        try:
            pool = _MockBouncePool(num_pages=24, page_bytes=6000)
            b.register_mem_pool_host(pool)
            self.assertFalse(b.is_zero_copy)

            n = 11
            torch.manual_seed(7)
            gt = torch.randint(0, 255, (n, 6000), dtype=torch.uint8)
            pool.data[:n].copy_(gt)
            keys = [f"vb_{i}" for i in range(n)]
            idx = torch.arange(n * 128, dtype=torch.int64)
            self.assertTrue(all(b.batch_set_v1(keys, idx)))

            pool.data[:n].zero_()
            self.assertTrue(all(b.batch_get_v1(keys, idx)))
            self.assertTrue(torch.equal(pool.data[:n], gt))

            errors: List[Exception] = []

            def _reader(slot_offset: int):
                try:
                    sub_idx = torch.arange(
                        slot_offset * 128, (slot_offset + 5) * 128, dtype=torch.int64
                    )
                    for _ in range(10):
                        ok = b.batch_get_v1(keys[:5], sub_idx)
                        assert all(ok)
                        assert torch.equal(
                            pool.data[slot_offset : slot_offset + 5], gt[:5]
                        )
                except Exception as e:
                    errors.append(e)

            t1 = threading.Thread(target=_reader, args=(12,))
            t2 = threading.Thread(target=_reader, args=(17,))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(errors, [])
        finally:
            b.close()

    def test_04_duplicate_keys_in_batch_and_inflight_dedup(self):
        base = [str(self.tmp_path / "dedup")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 256 * 1024,
                "max_capacity_gb": 0.016,
                "persist_index": False,
            },
        )
        b = _make_mock_backend(cfg)
        try:
            pool = _MockZeroCopyPool(num_pages=8, page_bytes=32 * 1024)
            b.register_mem_pool_host(pool)
            dup_keys = ["dup_a", "dup_b", "dup_a", "dup_b", "dup_c"]
            idx = torch.arange(len(dup_keys) * 128, dtype=torch.int64)
            self.assertTrue(all(b.batch_set_v1(dup_keys, idx)))

            ring = b._rings["kv"]
            self.assertEqual(len(ring._index), 3)
            self.assertEqual(sum(len(s.keys) for s in ring._segments), 3)
            self.assertEqual(len(ring._inflight_keys), 0)
            self.assertTrue(all(s.writers == 0 for s in ring._segments))
        finally:
            b.close()

    def test_05_nvme_writer_pinning_prevents_wrap_overwrite(self):
        base = [str(self.tmp_path / "wpin")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 64 * 1024,
                "max_capacity_gb": 0.00013,  # 2 segments of 64 KiB
                "prealloc_segments": 2,
                "persist_index": False,
            },
        )
        b = _make_mock_backend(cfg)
        try:
            pool = _MockZeroCopyPool(num_pages=8, page_bytes=32 * 1024)
            b.register_mem_pool_host(pool)
            ring = b._rings["kv"]
            self.assertEqual(ring.max_segments, 2)

            _, res0 = ring.reserve_write_slots(["pin_k0"], [(32 * 1024,)])
            self.assertEqual(ring._segments[0].writers, 1)

            _, res1 = ring.reserve_write_slots(
                ["pin_k1", "pin_k2", "pin_k3"], [(32 * 1024,)] * 3
            )
            ring.commit_writes(res1)

            wrap_finished = threading.Event()
            wrap_started = threading.Event()

            def _trigger_wrap():
                wrap_started.set()
                _, res_w = ring.reserve_write_slots(["wrap_k4"], [(32 * 1024,)])
                ring.commit_writes(res_w)
                wrap_finished.set()

            th = threading.Thread(target=_trigger_wrap)
            th.start()
            wrap_started.wait(timeout=2.0)
            time.sleep(0.04)
            self.assertFalse(
                wrap_finished.is_set(),
                "Wraparound overwrote segment with active NVMe writer!",
            )

            ring.commit_writes(res0)
            self.assertTrue(
                wrap_finished.wait(timeout=2.0),
                "Wraparound did not unblock after writer committed!",
            )
            self.assertEqual(ring._segments[0].generation, 2)
            self.assertTrue(ring.has_key("wrap_k4"))
            self.assertFalse(ring.has_key("pin_k0"))
        finally:
            b.close()

    def test_06_wal_crc32_corruption_and_auto_compaction(self):
        base = [str(self.tmp_path / "wal_crc")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 64 * 1024,
                "max_capacity_gb": 0.00013,
                "prealloc_segments": 2,
                "persist_index": True,
                "wal_checksum": True,
                "wal_fsync": True,
                "wal_compact_bytes_mb": 0.0004,
                "wal_compact_wraps": 2,
            },
        )
        b = _make_mock_backend(cfg)
        pool = _MockZeroCopyPool(num_pages=16, page_bytes=32 * 1024)
        b.register_mem_pool_host(pool)
        ring = b._rings["kv"]

        for i in range(12):
            pool.kv_buffer[0].fill_(i + 1)
            self.assertTrue(
                all(
                    b.batch_set_v1(
                        [f"auto_c_{i:04d}"], torch.arange(128, dtype=torch.int64)
                    )
                )
            )

        self.assertGreaterEqual(ring.wal_compactions, 2)
        self.assertTrue(os.path.exists(ring._snap_path))
        self.assertLess(os.path.getsize(ring._wal_path), 512)

        pool.kv_buffer[0].fill_(99)
        self.assertTrue(
            all(
                b.batch_set_v1(
                    ["bitflip_victim_key"], torch.arange(128, dtype=torch.int64)
                )
            )
        )
        ring._wal_fh.flush()
        wal_path = ring._wal_path
        snap_path = ring._snap_path
        ring.persist_index = False
        ring.clear_on_close = False
        b.close()

        raw_wal = bytearray(Path(wal_path).read_bytes())
        self.assertTrue(raw_wal.startswith(b"HNXW0002"))
        raw_wal[-10] ^= 0xFF
        Path(wal_path).write_bytes(bytes(raw_wal))

        b2 = _make_mock_backend(cfg)
        pool2 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b2.register_mem_pool_host(pool2)
        self.assertFalse(b2.exists("bitflip_victim_key"))
        self.assertGreater(len(b2._rings["kv"]._index), 0)
        b2.close()

        raw_snap = bytearray(Path(snap_path).read_bytes())
        self.assertTrue(raw_snap.startswith(b"HNXS0002"))
        raw_snap[20] ^= 0x55
        Path(snap_path).write_bytes(bytes(raw_snap))

        b3 = _make_mock_backend(cfg)
        pool3 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b3.register_mem_pool_host(pool3)
        self.assertEqual(len(b3._rings["kv"]._index), 0)
        b3.close()

    def test_07_metadata_guard_model_dtype_fingerprint(self):
        base = [str(self.tmp_path / "meta_guard")]
        cfg1 = _make_cfg(
            base,
            model_name="model_A",
            extra_overrides={
                "kv_cache_dtype": "fp8_e4m3",
                "metadata_fingerprint": "v1",
            },
        )
        b1 = _make_mock_backend(cfg1)
        p1 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b1.register_mem_pool_host(p1)
        self.assertTrue(
            all(b1.batch_set_v1(["k0"], torch.arange(128, dtype=torch.int64)))
        )
        b1.close()

        cfg2 = _make_cfg(
            base,
            model_name="model_B",
            extra_overrides={
                "kv_cache_dtype": "fp8_e4m3",
                "metadata_fingerprint": "v1",
            },
        )
        b2 = _make_mock_backend(cfg2)
        p2 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b2.register_mem_pool_host(p2)
        self.assertFalse(b2.exists("k0"))
        self.assertTrue(
            all(b2.batch_set_v1(["k1"], torch.arange(128, dtype=torch.int64)))
        )
        b2.close()

        cfg3 = _make_cfg(
            base,
            model_name="model_B",
            extra_overrides={"kv_cache_dtype": "bf16", "metadata_fingerprint": "v1"},
        )
        b3 = _make_mock_backend(cfg3)
        p3 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b3.register_mem_pool_host(p3)
        self.assertFalse(b3.exists("k1"))
        b3.close()

    def test_08_clear_truncates_nvme_and_wal(self):
        base = [str(self.tmp_path / "clear_test")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 128 * 1024,
                "max_capacity_gb": 0.016,
                "persist_index": True,
            },
        )
        b = _make_mock_backend(cfg)
        pool = _MockZeroCopyPool(num_pages=16, page_bytes=64 * 1024)
        b.register_mem_pool_host(pool)
        keys = [f"clr_{i}" for i in range(12)]
        self.assertTrue(
            all(b.batch_set_v1(keys, torch.arange(12 * 128, dtype=torch.int64)))
        )
        self.assertEqual(b.batch_exists(keys), 12)

        b.clear()
        self.assertEqual(b.batch_exists(keys), 0)
        self.assertEqual(len(b._rings["kv"]._index), 0)
        b.close()

        b2 = _make_mock_backend(cfg)
        pool2 = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024)
        b2.register_mem_pool_host(pool2)
        self.assertEqual(b2.batch_exists(keys), 0)
        b2.close()

    def test_09_trailing_pages_hit_policy_v2(self):
        base = [str(self.tmp_path / "trailing")]
        cfg = _make_cfg(base, extra_overrides={"persist_index": False})
        b = _make_mock_backend(cfg)
        try:
            kvp = _MockZeroCopyPool(num_pages=10, page_bytes=32 * 1024)
            dft = _MockZeroCopyPool(num_pages=10, page_bytes=16 * 1024)
            b.register_mem_pool_host(kvp)
            b.register_mem_host_pool_v2(dft, PoolName.DRAFT)

            keys = [f"tp_{i}" for i in range(8)]
            self.assertTrue(
                all(b.batch_set_v1(keys, torch.arange(8 * 128, dtype=torch.int64)))
            )
            present_dft = [keys[2], keys[3], keys[4], keys[6], keys[7]]
            self.assertTrue(
                all(
                    b.batch_set_v2(
                        [
                            PoolTransfer(
                                name=PoolName.DRAFT,
                                keys=present_dft,
                                host_indices=torch.arange(
                                    len(present_dft) * 128, dtype=torch.int64
                                ),
                            )
                        ]
                    )[PoolName.DRAFT]
                )
            )

            res2 = b.batch_exists_v2(
                keys,
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        keys=["w0", "w1"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    )
                ],
            )
            self.assertEqual(res2.kv_hit_pages, 8)

            res3 = b.batch_exists_v2(
                keys,
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        keys=["w0", "w1", "w2"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    )
                ],
            )
            self.assertEqual(res3.kv_hit_pages, 5)

            res_all = b.batch_exists_v2(
                keys,
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        keys=keys,
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    )
                ],
            )
            self.assertEqual(res_all.kv_hit_pages, 0)
        finally:
            b.close()

    def test_10_fault_injection_nixl_err(self):
        base1 = [str(self.tmp_path / "fault1")]
        agents1: Dict[str, _FakeNixlAgent] = {}
        b1 = _make_mock_backend(
            _make_cfg(base1, extra_overrides={"persist_index": False}),
            agent_holder=agents1,
            fail_writes=True,
        )
        try:
            p1 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
            sp1 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
            b1.register_mem_pool_host(p1)
            b1.register_mem_host_pool_v2(sp1, PoolName.INDEXER)
            res = b1.batch_set_v1(
                ["f0", "f1"], torch.arange(2 * 128, dtype=torch.int64)
            )
            self.assertEqual(res, [False, False])
            ring = b1._rings["kv"]
            self.assertEqual(len(ring._inflight_keys), 0)
            self.assertTrue(all(s.writers == 0 for s in ring._segments))

            agents1["write"].fail_writes = False
            agents1["write"].raise_writes = True
            with self.assertRaises(RuntimeError):
                b1.batch_set_v1(["f0"], torch.arange(128, dtype=torch.int64))
            self.assertEqual(len(ring._inflight_keys), 0)
            self.assertTrue(all(s.writers == 0 for s in ring._segments))

            agents1["write"].raise_writes = False
            self.assertEqual(
                b1.batch_set_v1(["f0"], torch.arange(128, dtype=torch.int64)), [True]
            )
            self.assertTrue(b1.exists("f0"))

            skeys = [f"s_err_{i}" for i in range(4)]
            self.assertTrue(
                all(
                    b1.batch_set_v2(
                        [
                            PoolTransfer(
                                name=PoolName.INDEXER,
                                keys=skeys,
                                host_indices=torch.arange(4 * 128, dtype=torch.int64),
                            )
                        ]
                    )[PoolName.INDEXER]
                )
            )
            agents1["read"].fail_reads = True
            g2 = b1.batch_get_v2(
                [
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        keys=skeys,
                        host_indices=torch.arange(4 * 128, dtype=torch.int64),
                    )
                ]
            )[PoolName.INDEXER]
            self.assertEqual(g2, [False] * 4)
        finally:
            b1.close()

    def test_11_o_direct_fallback_fd_guard_and_poll_yield(self):
        base = [str(self.tmp_path / "fallback")]
        real_open = os.open

        def _fake_open(path, flags, mode=0o777):
            if hasattr(os, "O_DIRECT") and (flags & os.O_DIRECT):
                raise OSError(errno.EINVAL, "O_DIRECT unsupported on tmpfs")
            return real_open(path, flags, mode)

        agents: Dict[str, _FakeNixlAgent] = {}
        with mock.patch("os.open", side_effect=_fake_open):
            b = _make_mock_backend(
                _make_cfg(
                    base,
                    extra_overrides={
                        "use_direct_io": True,
                        "allow_direct_io_fallback": True,
                        "poll_yield_after_iters": 2,
                        "poll_sleep_us": 10,
                        "persist_index": False,
                    },
                ),
                agent_holder=agents,
                proc_polls=5,
            )
            try:
                p = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
                b.register_mem_pool_host(p)
                self.assertFalse(b._rings["kv"].use_direct_io)
                self.assertEqual(
                    b.batch_set_v1(["k_fb"], torch.arange(128, dtype=torch.int64)),
                    [True],
                )
                self.assertGreaterEqual(agents["write"].poll_calls, 4)
            finally:
                b.close()

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft > 0 and soft != resource.RLIM_INFINITY:
            huge_gb = ((soft + 100) * 1.0) / 1024.0
            cfg_fd = _make_cfg(
                [str(self.tmp_path / "fd_fail")],
                extra_overrides={
                    "segment_size_mb": 1,
                    "max_capacity_gb": huge_gb,
                    "strict_fd_check": True,
                    "persist_index": False,
                },
            )
            with self.assertRaises(RuntimeError):
                _make_mock_backend(cfg_fd)

    def test_12_concurrent_rw_wraparound_stress(self):
        base = [str(self.tmp_path / "stress")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 128 * 1024,
                "max_capacity_gb": 0.001,
                "prealloc_segments": 4,
                "persist_index": True,
                "wal_compact_wraps": 4,
            },
        )
        b = _make_mock_backend(cfg)
        try:
            n_pages = 32
            pool = _MockZeroCopyPool(num_pages=n_pages, page_bytes=32 * 1024)
            b.register_mem_pool_host(pool)
            for i in range(n_pages):
                pool.kv_buffer[i].fill_((i + 1) % 251)

            errors: List[Exception] = []
            stop = threading.Event()

            def _writer(tid: int):
                try:
                    for step in range(40):
                        slot = tid * 8 + (step % 8)
                        key = f"st_w{tid}_{step}"
                        idx = torch.arange(
                            slot * 128, (slot + 1) * 128, dtype=torch.int64
                        )
                        assert b.batch_set_v1([key], idx) == [True]
                except Exception as e:
                    errors.append(e)

            def _reader(tid: int):
                try:
                    rslot = 16 + tid
                    idx = torch.arange(
                        rslot * 128, (rslot + 1) * 128, dtype=torch.int64
                    )
                    while not stop.is_set():
                        for step in range(40):
                            w = step % 2
                            key = f"st_w{w}_{step}"
                            hit = b.batch_get_v1([key], idx)[0]
                            if hit:
                                expected_val = ((w * 8 + (step % 8)) + 1) % 251
                                actual = int(pool.kv_buffer[rslot, 0, 0].item())
                                assert actual == expected_val, (
                                    f"Corrupt read for {key}: got {actual}, "
                                    f"expected {expected_val}"
                                )
                except Exception as e:
                    errors.append(e)

            wt = [threading.Thread(target=_writer, args=(t,)) for t in range(2)]
            rt = [threading.Thread(target=_reader, args=(t,)) for t in range(2)]
            for t in wt + rt:
                t.start()
            for t in wt:
                t.join()
            stop.set()
            for t in rt:
                t.join()

            self.assertEqual(errors, [])
            ring = b._rings["kv"]
            self.assertEqual(len(ring._inflight_keys), 0)
            self.assertTrue(
                all(s.readers == 0 and s.writers == 0 for s in ring._segments)
            )
        finally:
            b.close()

    def test_13_logical_anchor_and_multipool_v2(self):
        """LogicalHostPool (kv_buffer=None) + mixed zero-copy & unaligned bounce
        sidecars + TRAILING_PAGES + restart recovery."""

        class _MockLogicalAnchor:
            def __init__(self, page_size: int = 128):
                self.page_size = page_size
                self.layout = "page_first_direct"
                self.kv_buffer = None

        class _MockUnalignedStateBouncePool:
            def __init__(self, num_pages: int, raw_bytes: int, page_size: int = 64):
                self.page_size = page_size
                self.layout = "page_first_direct"
                self.dtype = torch.uint8
                self.raw_bytes = raw_bytes
                self.kv_buffer = torch.zeros((num_pages, raw_bytes), dtype=torch.uint8)

            def get_hybrid_pool_buffer(self):
                return [self.kv_buffer]

            def is_stride_page_aligned(self, align: int = 4096) -> bool:
                return (
                    self.kv_buffer.data_ptr() % align == 0
                    and self.raw_bytes % align == 0
                )

            def get_dummy_flat_data_page(self):
                return torch.zeros(self.raw_bytes, dtype=self.dtype)

            def get_data_page(self, index, flat=True):
                row = int(index) // self.page_size
                return self.kv_buffer[row].flatten()

            def set_from_flat_data_page(self, index, data_page):
                assert data_page.dtype == self.dtype
                assert data_page.numel() == self.raw_bytes
                row = int(index) // self.page_size
                self.kv_buffer[row].copy_(data_page.reshape(self.raw_bytes))

        base = str(self.tmp_path / "logical_multipool")
        sc = _make_cfg(
            [base],
            is_mla_model=True,
            model_name="hybrid_mla_model",
            extra_overrides={
                "segment_bytes": 512 * 1024,
                "max_capacity_gb": 0.064,
                "use_direct_io": True,
                "allow_direct_io_fallback": True,
                "persist_index": True,
            },
        )
        b = _make_mock_backend(sc)
        try:
            anchor = _MockLogicalAnchor(page_size=128)
            idx_pool = _MockZeroCopyPool(
                num_pages=16, page_bytes=64 * 1024, page_size=128, parts_per_page=1
            )
            state_pool = _MockUnalignedStateBouncePool(
                num_pages=16, raw_bytes=1536, page_size=64
            )
            swa_pool = _MockZeroCopyPool(
                num_pages=16, page_bytes=16 * 1024, page_size=64, parts_per_page=1
            )

            b.register_mem_pool_host(anchor)
            self.assertTrue(b._logical_anchor)
            b.register_mem_host_pool_v2(idx_pool, PoolName.INDEXER)
            b.register_mem_host_pool_v2(state_pool, PoolName.MAMBA)
            b.register_mem_host_pool_v2(swa_pool, PoolName.SWA)
            self.assertFalse(b._hybrid_pool_ctx[PoolName.MAMBA].is_zero_copy)
            self.assertEqual(b._hybrid_pool_ctx[PoolName.MAMBA].bounce_raw_bytes, 1536)

            keys = [f"hk_{i}" for i in range(6)]
            idx_128 = torch.arange(6 * 128, dtype=torch.int64)
            idx_64 = torch.arange(6 * 64, dtype=torch.int64)

            torch.manual_seed(41)
            gt_idx = torch.randint(
                0, 255, idx_pool.kv_buffer[:6].shape, dtype=torch.uint8
            )
            gt_st = torch.randint(
                0, 255, state_pool.kv_buffer[:6].shape, dtype=torch.uint8
            )
            gt_swa = torch.randint(
                0, 255, swa_pool.kv_buffer[:6].shape, dtype=torch.uint8
            )
            idx_pool.kv_buffer[:6].copy_(gt_idx)
            state_pool.kv_buffer[:6].copy_(gt_st)
            swa_pool.kv_buffer[:6].copy_(gt_swa)

            self.assertEqual(b.batch_set_v1(keys, idx_128), [True] * 6)
            set_res = b.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.INDEXER, keys=keys, host_indices=idx_128
                    ),
                    PoolTransfer(name=PoolName.MAMBA, keys=keys, host_indices=idx_64),
                    PoolTransfer(
                        name=PoolName.SWA, keys=keys[-2:], host_indices=idx_64[: 2 * 64]
                    ),
                ]
            )
            self.assertEqual(set_res[PoolName.INDEXER], [True] * 6)
            self.assertEqual(set_res[PoolName.MAMBA], [True] * 6)
            self.assertEqual(set_res[PoolName.SWA], [True] * 2)

            ex = b.batch_exists_v2(
                keys,
                [
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        keys=keys,
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=keys,
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.SWA,
                        keys=keys[-2:],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ],
            )
            self.assertEqual(ex.kv_hit_pages, 6)
            self.assertEqual(b.batch_get_v1(keys, idx_128), [True] * 6)

            idx_pool.kv_buffer.zero_()
            state_pool.kv_buffer.zero_()
            swa_pool.kv_buffer.zero_()
            get_res = b.batch_get_v2(
                [
                    PoolTransfer(
                        name=PoolName.INDEXER, keys=keys, host_indices=idx_128
                    ),
                    PoolTransfer(name=PoolName.MAMBA, keys=keys, host_indices=idx_64),
                    PoolTransfer(
                        name=PoolName.SWA, keys=keys[-2:], host_indices=idx_64[: 2 * 64]
                    ),
                ]
            )
            self.assertEqual(get_res[PoolName.INDEXER], [True] * 6)
            self.assertEqual(get_res[PoolName.MAMBA], [True] * 6)
            self.assertEqual(get_res[PoolName.SWA], [True] * 2)
            self.assertTrue(torch.equal(idx_pool.kv_buffer[:6], gt_idx))
            self.assertTrue(torch.equal(state_pool.kv_buffer[:6], gt_st))
            self.assertTrue(torch.equal(swa_pool.kv_buffer[:2], gt_swa[:2]))
        finally:
            b.close()

        b2 = _make_mock_backend(sc)
        try:
            anchor2 = _MockLogicalAnchor(page_size=128)
            state_pool2 = _MockUnalignedStateBouncePool(
                num_pages=16, raw_bytes=1536, page_size=64
            )
            b2.register_mem_pool_host(anchor2)
            b2.register_mem_host_pool_v2(state_pool2, PoolName.MAMBA)
            self.assertEqual(b2.batch_exists(keys), 6)
            g2 = b2.batch_get_v2(
                [PoolTransfer(name=PoolName.MAMBA, keys=keys, host_indices=idx_64)]
            )
            self.assertEqual(g2[PoolName.MAMBA], [True] * 6)
            self.assertTrue(torch.equal(state_pool2.kv_buffer[:6], gt_st))
        finally:
            b2.close()

    def test_14_bounce_bf16_and_unaligned_page_sizes(self):
        class _MockBf16BouncePool:
            def __init__(
                self, num_pages: int, shape: Tuple[int, ...], page_size: int = 128
            ):
                self.page_size = page_size
                self.layout = "layer_first"
                self.dtype = torch.bfloat16
                self.shape = shape
                self.kv_buffer = torch.zeros((num_pages, *shape), dtype=self.dtype)

            def get_dummy_flat_data_page(self):
                return torch.zeros(self.shape, dtype=self.dtype).flatten()

            def get_data_page(self, index, flat=True):
                p = int(index) // self.page_size
                t = self.kv_buffer[p]
                return t.flatten() if flat else t

            def set_from_flat_data_page(self, index, data_page):
                assert data_page.dtype == self.dtype
                p = int(index) // self.page_size
                self.kv_buffer[p].copy_(data_page.reshape(self.shape))

        base = str(self.tmp_path / "bf16_bounce")
        sc = _make_cfg(
            [base],
            extra_overrides={
                "segment_bytes": 512 * 1024,
                "max_capacity_gb": 0.032,
                "use_direct_io": True,
                "allow_direct_io_fallback": True,
                "persist_index": False,
            },
        )
        b = _make_mock_backend(sc)
        try:
            kv_pool = _MockBf16BouncePool(num_pages=8, shape=(2, 3, 256), page_size=128)
            side_pool = _MockBf16BouncePool(num_pages=8, shape=(3, 512), page_size=128)
            b.register_mem_pool_host(kv_pool)
            b.register_mem_host_pool_v2(side_pool, PoolName.INDEXER)
            self.assertFalse(b.is_zero_copy)
            self.assertEqual(b._bounce_raw_bytes, 3072)
            self.assertEqual(b._bounce_page_bytes, 4096)
            self.assertEqual(b._bounce_dtype, torch.bfloat16)

            torch.manual_seed(23)
            gt_kv = torch.randn((4, 2, 3, 256), dtype=torch.bfloat16)
            gt_side = torch.randn((4, 3, 512), dtype=torch.bfloat16)
            kv_pool.kv_buffer[:4].copy_(gt_kv)
            side_pool.kv_buffer[:4].copy_(gt_side)

            keys = [f"bf16_{i}" for i in range(4)]
            idx = torch.arange(4 * 128, dtype=torch.int64)
            self.assertEqual(b.batch_set_v1(keys, idx), [True] * 4)
            self.assertEqual(
                b.batch_set_v2(
                    [PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx)]
                )[PoolName.INDEXER],
                [True] * 4,
            )

            kv_pool.kv_buffer.zero_()
            side_pool.kv_buffer.zero_()
            self.assertEqual(b.batch_get_v1(keys, idx), [True] * 4)
            self.assertEqual(
                b.batch_get_v2(
                    [PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx)]
                )[PoolName.INDEXER],
                [True] * 4,
            )
            self.assertTrue(torch.equal(kv_pool.kv_buffer[:4], gt_kv))
            self.assertTrue(torch.equal(side_pool.kv_buffer[:4], gt_side))
        finally:
            b.close()

    def test_15_v2_indices_length_mismatch_guard(self):
        base = str(self.tmp_path / "v2_guard")
        sc = _make_cfg([base], extra_overrides={"persist_index": False})
        b = _make_mock_backend(sc)
        try:
            kv = _MockZeroCopyPool(num_pages=8, page_bytes=8192, page_size=128)
            idx_pool = _MockZeroCopyPool(num_pages=8, page_bytes=8192, page_size=128)
            b.register_mem_pool_host(kv)
            b.register_mem_host_pool_v2(idx_pool, PoolName.INDEXER)
            bad_idx = torch.arange(10, dtype=torch.int64)
            keys = ["k0", "k1"]
            self.assertEqual(
                b.batch_set_v2(
                    [
                        PoolTransfer(
                            name=PoolName.INDEXER, keys=keys, host_indices=bad_idx
                        )
                    ]
                )[PoolName.INDEXER],
                [False, False],
            )
            self.assertEqual(
                b.batch_get_v2(
                    [
                        PoolTransfer(
                            name=PoolName.INDEXER, keys=keys, host_indices=bad_idx
                        )
                    ]
                )[PoolName.INDEXER],
                [False, False],
            )
        finally:
            b.close()

    def test_16_batch_exists_v2_restorable_and_block_groups(self):
        class _MockLogicalAnchor:
            def __init__(self, page_size: int = 128):
                self.page_size = page_size
                self.layout = "page_first_direct"
                self.kv_buffer = None

        base = [str(self.tmp_path / "exists_v2")]
        b_w = _make_mock_backend(
            _make_cfg(
                base,
                tp_rank=0,
                tp_size=4,
                is_mla_model=True,
                extra_overrides={"persist_index": False},
            )
        )
        b_r = _make_mock_backend(
            _make_cfg(
                base,
                tp_rank=1,
                tp_size=4,
                is_mla_model=True,
                extra_overrides={"persist_index": False},
            )
        )
        try:
            for b in (b_w, b_r):
                b.register_mem_pool_host(_MockLogicalAnchor(page_size=128))
                b.register_mem_host_pool_v2(
                    _MockZeroCopyPool(num_pages=16, page_bytes=8192, page_size=128),
                    PoolName.SWA,
                )
                b.register_mem_host_pool_v2(
                    _MockZeroCopyPool(num_pages=16, page_bytes=8192, page_size=128),
                    PoolName.INDEXER,
                )

            keys = [f"k{i}" for i in range(8)]
            swa_idx = torch.arange(4 * 128, dtype=torch.int64)
            b_w.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.SWA,
                        keys=[keys[1], keys[2], keys[6], keys[7]],
                        host_indices=swa_idx,
                    )
                ]
            )
            blk_idx = torch.arange(2 * 128, dtype=torch.int64)
            b_w.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        keys=[keys[3], keys[7]],
                        host_indices=blk_idx,
                    )
                ]
            )

            transfers = [
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["t0", "t1"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
            ]
            if hasattr(PoolHitPolicy, "BLOCK_GROUPS"):
                transfers.append(
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                        block_pages=4,
                    )
                )

            for b in (b_w, b_r):
                res_swa = b.batch_exists_v2(keys, transfers[:1])
                self.assertEqual(res_swa.kv_hit_pages, 8)
                self.assertEqual(res_swa.restorable_prefix_pages, [3, 8])

                if hasattr(PoolHitPolicy, "BLOCK_GROUPS"):
                    res_both = b.batch_exists_v2(keys, transfers)
                    self.assertEqual(res_both.kv_hit_pages, 8)
                    self.assertEqual(res_both.restorable_prefix_pages, [8])
        finally:
            b_r.close()
            b_w.close()

    def test_17_storage_metrics_unified_guard_and_writer_override(self):
        base = [str(self.tmp_path / "upstream_parity")]

        cfg_unified = _make_cfg(base)
        cfg_unified.unified_suffixes = ["_u0"]
        with self.assertRaises(NotImplementedError):
            _make_mock_backend(cfg_unified)

        cfg_unified_plans = _make_cfg(base)
        setattr(cfg_unified_plans, "unified_pool_plans", {"kv": {}})
        with self.assertRaises(NotImplementedError):
            _make_mock_backend(cfg_unified_plans)

        cfg_override = _make_cfg(base, tp_rank=0, tp_size=2, is_mla_model=True)
        setattr(cfg_override, "storage_writer_override", False)
        b_override = _make_mock_backend(cfg_override)
        try:
            self.assertFalse(b_override.is_storage_writer)
            self.assertTrue(b_override.backup_skip)
        finally:
            b_override.close()

        cfg_metrics = _make_cfg(
            base,
            extra_overrides={
                "segment_size_mb": 1,
                "max_capacity_gb": 0.016,
            },
        )
        cfg_metrics.enable_storage_metrics = True
        b = _make_mock_backend(cfg_metrics)
        try:
            pool = _MockZeroCopyPool(num_pages=16, page_bytes=65536, parts_per_page=1)
            b.register_mem_pool_host(pool)
            keys = [f"mkey_{i}" for i in range(6)]
            idx = torch.arange(6 * 128, dtype=torch.int64)
            self.assertTrue(all(b.batch_set_v1(keys, idx)))
            self.assertTrue(all(b.batch_get_v1(keys, idx)))

            m1 = b.get_stats()
            self.assertEqual(m1.backup_pgs, [6])
            self.assertEqual(m1.prefetch_pgs, [6])
            self.assertEqual(len(m1.backup_bandwidth), 1)
            self.assertEqual(len(m1.prefetch_bandwidth), 1)
            self.assertGreaterEqual(m1.backup_bandwidth[0], 0.0)
            self.assertGreaterEqual(m1.prefetch_bandwidth[0], 0.0)

            m2 = b.get_stats()
            self.assertEqual(m2.backup_pgs, [])
            self.assertEqual(m2.prefetch_pgs, [])
            self.assertEqual(m2.backup_bandwidth, [])
            self.assertEqual(m2.prefetch_bandwidth, [])
        finally:
            b.close()

    def test_18_backend_factory_registration_and_cli_choices(self):
        self.assertIn("nixl_segment", StorageBackendFactory._registry)
        entry = StorageBackendFactory._registry["nixl_segment"]
        self.assertEqual(
            entry["module_path"],
            "sglang.srt.mem_cache.storage.nixl_segment.hicache_nixl_segment",
        )
        self.assertEqual(entry["class_name"], "HiCacheNixlSegment")

        # Verify CLI choices include nixl_segment
        from sglang.srt.arg_groups.fields.memory import Memory

        ann = Memory.__annotations__["hicache_storage_backend"]
        self.assertIn("nixl_segment", str(ann))

        base = [str(self.tmp_path / "factory_create")]
        cfg = _make_cfg(base, extra_overrides={"persist_index": False})
        with mock.patch.object(
            HiCacheNixlSegment,
            "_make_agent",
            side_effect=lambda name: _FakeNixlAgent(name),
        ):
            backend = StorageBackendFactory.create_backend("nixl_segment", cfg, None)
            try:
                self.assertIsInstance(backend, HiCacheNixlSegment)
                pool = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
                backend.register_mem_pool_host(pool)
                idx = torch.arange(2 * 128, dtype=torch.int64)
                self.assertEqual(backend.batch_set_v1(["fk0", "fk1"], idx), [True, True])
                self.assertEqual(backend.batch_exists(["fk0", "fk1"]), 2)
            finally:
                backend.close()


# ======================================================================
# PART 2: Real NIXL POSIX io_uring + O_DIRECT Integration Tests
# ======================================================================
@unittest.skipUnless(_HAS_REAL_NIXL, "NIXL library not installed")
class TestHiCacheNixlSegmentRealNixl(CustomTestCase):
    def setUp(self):
        custom_root = os.environ.get("HICACHE_TEST_DIR")
        if custom_root:
            os.makedirs(custom_root, exist_ok=True)
            self.root_path = Path(
                tempfile.mkdtemp(prefix="nixl_seg_real_", dir=custom_root)
            )
            self._tmpdir = None
        else:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="nixl_seg_real_")
            self.root_path = Path(self._tmpdir.name)

    def tearDown(self):
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
        else:
            shutil.rmtree(self.root_path, ignore_errors=True)

    def _real_cfg(
        self,
        dirs: List[str],
        *,
        max_cap_gb: float = 1.0,
        seg_mb: int = 4,
        persist: bool = True,
        prealloc: int = 2,
    ) -> HiCacheStorageConfig:
        return _make_cfg(
            dirs,
            extra_overrides={
                "segment_size_mb": seg_mb,
                "max_capacity_gb": max_cap_gb,
                "prealloc_segments": prealloc,
                "persist_index": persist,
                "use_uring": True,
                "use_direct_io": True,
                "allow_direct_io_fallback": True,
                "allow_io_backend_fallback": True,
            },
        )

    def test_real_nixl_end_to_end_jbod_and_wal(self):
        jbod_dirs = [str(self.root_path / f"nvme{i}") for i in range(4)]

        # 1. KV-only sizing -> 100% capacity
        b0 = HiCacheNixlSegment(
            self._real_cfg(
                [str(self.root_path / "kv_only")],
                max_cap_gb=1.0,
                seg_mb=4,
                persist=False,
            )
        )
        kv_pool_0 = _MockZeroCopyPool(
            num_pages=8, page_bytes=256 * 1024, parts_per_page=2
        )
        b0.register_mem_pool_host(kv_pool_0)
        self.assertEqual(b0._rings["kv"].max_segments, 256)
        b0.close()

        # 2. 3-pool auto-balancing + 4-dir JBOD round-robin
        b1 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=4
            )
        )
        kv_pool = _MockZeroCopyPool(
            num_pages=32, page_bytes=1104 * 1024, parts_per_page=2
        )
        idx_pool = _MockZeroCopyPool(
            num_pages=32, page_bytes=552 * 1024, parts_per_page=1
        )
        dft_pool = _MockZeroCopyPool(
            num_pages=32, page_bytes=168 * 1024, parts_per_page=2
        )
        b1.register_mem_pool_host(kv_pool)
        b1.register_mem_host_pool_v2(idx_pool, PoolName.INDEXER)
        b1.register_mem_host_pool_v2(dft_pool, PoolName.DRAFT)

        self.assertTrue(150 <= b1._rings["kv"].max_segments <= 160)
        self.assertTrue(74 <= b1._rings[f"pool_{PoolName.INDEXER}"].max_segments <= 80)
        self.assertTrue(20 <= b1._rings[f"pool_{PoolName.DRAFT}"].max_segments <= 26)

        seg_dirs = [
            os.path.dirname(os.path.dirname(s.path))
            for s in b1._rings["kv"]._segments[:4]
        ]
        self.assertEqual(seg_dirs, jbod_dirs)

        # 3. Write 16 pages across 3 pools -> close -> restart snapshot recovery
        torch.manual_seed(1234)
        n_pages = 16
        gt_kv = torch.randint(
            0, 255, kv_pool.kv_buffer[:n_pages].shape, dtype=torch.uint8
        )
        gt_idx = torch.randint(
            0, 255, idx_pool.kv_buffer[:n_pages].shape, dtype=torch.uint8
        )
        gt_dft = torch.randint(
            0, 255, dft_pool.kv_buffer[:n_pages].shape, dtype=torch.uint8
        )
        kv_pool.kv_buffer[:n_pages].copy_(gt_kv)
        idx_pool.kv_buffer[:n_pages].copy_(gt_idx)
        dft_pool.kv_buffer[:n_pages].copy_(gt_dft)

        keys = [f"page_hash_{i:04d}" for i in range(n_pages)]
        host_idx = torch.arange(n_pages * 128, dtype=torch.int64)
        self.assertTrue(all(b1.batch_set_v1(keys, host_idx)))
        res_v2 = b1.batch_set_v2(
            [
                PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=host_idx),
                PoolTransfer(name=PoolName.DRAFT, keys=keys, host_indices=host_idx),
            ]
        )
        self.assertTrue(all(res_v2[PoolName.INDEXER]) and all(res_v2[PoolName.DRAFT]))
        b1.close()

        b2 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=4
            )
        )
        kv_pool_2 = _MockZeroCopyPool(
            num_pages=32, page_bytes=1104 * 1024, parts_per_page=2
        )
        idx_pool_2 = _MockZeroCopyPool(
            num_pages=32, page_bytes=552 * 1024, parts_per_page=1
        )
        dft_pool_2 = _MockZeroCopyPool(
            num_pages=32, page_bytes=168 * 1024, parts_per_page=2
        )
        b2.register_mem_pool_host(kv_pool_2)
        b2.register_mem_host_pool_v2(idx_pool_2, PoolName.INDEXER)
        b2.register_mem_host_pool_v2(dft_pool_2, PoolName.DRAFT)

        ex = b2.batch_exists_v2(
            keys,
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=keys,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.DRAFT,
                    keys=keys,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                ),
            ],
        )
        self.assertEqual(ex.kv_hit_pages, n_pages)
        self.assertTrue(all(b2.batch_get_v1(keys, host_idx)))
        g2 = b2.batch_get_v2(
            [
                PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=host_idx),
                PoolTransfer(name=PoolName.DRAFT, keys=keys, host_indices=host_idx),
            ]
        )
        self.assertTrue(all(g2[PoolName.INDEXER]) and all(g2[PoolName.DRAFT]))
        self.assertTrue(torch.equal(kv_pool_2.kv_buffer[:n_pages], gt_kv))
        self.assertTrue(torch.equal(idx_pool_2.kv_buffer[:n_pages], gt_idx))
        self.assertTrue(torch.equal(dft_pool_2.kv_buffer[:n_pages], gt_dft))

        # 4. SIGKILL crash simulation + FIFO wrap WAL replay + corrupt tail tolerance
        kv_ring = b2._rings["kv"]
        kv_ring.max_segments = 2
        kv_ring._segments = kv_ring._segments[:2]
        kv_ring._cur_seg_idx = 0
        extra_keys = [f"crash_key_{i:04d}" for i in range(8)]
        gt_extra = torch.randint(
            0, 255, kv_pool_2.kv_buffer[:8].shape, dtype=torch.uint8
        )
        kv_pool_2.kv_buffer[:8].copy_(gt_extra)
        self.assertTrue(
            all(b2.batch_set_v1(extra_keys, torch.arange(8 * 128, dtype=torch.int64)))
        )
        expected_alive = set(kv_ring._index.keys())
        wal_path = kv_ring._wal_path
        kv_ring._wal_fh.flush()
        with open(wal_path, "ab") as f:
            f.write(b"\x01\x00\x00\x00")
        b2.persist_index = False
        for r in b2._rings.values():
            r.persist_index = False
            r.clear_on_close = False
        b2.close()

        b3 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=2
            )
        )
        kv_pool_3 = _MockZeroCopyPool(
            num_pages=32, page_bytes=1104 * 1024, parts_per_page=2
        )
        b3.register_mem_pool_host(kv_pool_3)
        self.assertEqual(set(b3._rings["kv"]._index.keys()), expected_alive)
        last_4 = extra_keys[-4:]
        self.assertTrue(
            all(b3.batch_get_v1(last_4, torch.arange(4 * 128, dtype=torch.int64)))
        )
        self.assertTrue(torch.equal(kv_pool_3.kv_buffer[:4], gt_extra[-4:]))
        b3.close()


if __name__ == "__main__":
    unittest.main()
