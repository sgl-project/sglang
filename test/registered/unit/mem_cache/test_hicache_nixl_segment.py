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
import typing
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

import torch

from sglang.srt.environ import envs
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
    segment_ring,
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
class _MockLogicalAnchor:
    def __init__(self, page_size: int = 128):
        self.page_size = page_size
        self.layout = "page_first_direct"
        self.kv_buffer = None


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
            # Use a page-aligned mmap scratch buffer with pwritev/preadv so
            # O_DIRECT FDs on ext4/xfs work without EINVAL from unaligned bytes.
            scratch = alloc_mmap((m_sz,), torch.uint8)
            buf_view = memoryview(scratch.numpy())
            if direction == "WRITE":
                ctypes.memmove(scratch.data_ptr(), m_addr, m_sz)
                written = os.pwritev(fd, [buf_view], f_off)
                assert written == m_sz
            else:
                nread = os.preadv(fd, [buf_view], f_off)
                assert nread == m_sz
                ctypes.memmove(m_addr, scratch.data_ptr(), m_sz)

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
            {"segment_bytes": 0},
            {"segment_bytes": -4096},
            {"max_capacity_gb": -1},
            {"nixl_sync_mode": "invalid"},
            {"max_open_fds_safety_ratio": 1.5},
        ):
            bad_sc = _make_cfg([base], extra_overrides=bad)
            with self.assertRaises(ValueError):
                HiCacheNixlSegmentConfig.from_extra_config(bad_sc.extra_config, bad_sc)

        self.assertEqual(_sanitize_ring_name("../pool/a b:c"), "pool_a_b_c")

        # Verify Envs-backed CSV storage dirs for both segment and fallback vars
        d_a = str(self.tmp_path / "env_a")
        d_b = str(self.tmp_path / "env_b")
        empty_sc = _make_cfg([base])
        empty_sc.extra_config = {}
        with (
            envs.SGLANG_HICACHE_NIXL_SEGMENT_STORAGE_DIRS.override(f"{d_a},{d_b}"),
            envs.SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR.override(""),
        ):
            cfg_env = HiCacheNixlSegmentConfig.from_extra_config({}, empty_sc)
            self.assertEqual(
                cfg_env.rank_dirs,
                (os.path.join(d_a, "rank_0"), os.path.join(d_b, "rank_0")),
            )
        with (
            envs.SGLANG_HICACHE_NIXL_SEGMENT_STORAGE_DIRS.override(""),
            envs.SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR.override(f"{d_a},{d_b}"),
        ):
            cfg_fb = HiCacheNixlSegmentConfig.from_extra_config({}, empty_sc)
            self.assertEqual(
                cfg_fb.rank_dirs,
                (os.path.join(d_a, "rank_0"), os.path.join(d_b, "rank_0")),
            )

    def test_02_mla_multi_rank_reads_and_writes(self):
        """MLA rank-replicated single-writer (tp0) / multi-reader (tp1..tp3) via WAL tailing."""
        base = [str(self.tmp_path / "mla_store")]
        backends = []
        pools = []
        side_pools = []
        mamba_pools = []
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
                mp = _MockZeroCopyPool(
                    num_pages=8, page_bytes=16 * 1024, parts_per_page=1
                )
                b.register_mem_pool_host(kp)
                b.register_mem_host_pool_v2(sp, PoolName.INDEXER)
                b.register_mem_host_pool_v2(mp, PoolName.MAMBA)
                backends.append(b)
                pools.append(kp)
                side_pools.append(sp)
                mamba_pools.append(mp)

            keys = [f"mla_k_{i}" for i in range(4)]
            idx = torch.arange(4 * 128, dtype=torch.int64)
            torch.manual_seed(100)
            gt_k = torch.randint(0, 255, pools[0].kv_buffer[:4].shape, dtype=torch.uint8)
            gt_s = torch.randint(
                0, 255, side_pools[0].kv_buffer[:4].shape, dtype=torch.uint8
            )
            pools[0].kv_buffer[:4].copy_(gt_k)
            side_pools[0].kv_buffer[:4].copy_(gt_s)

            # Shared KV + INDEXER written only by writer rank 0; TP-sharded
            # MAMBA state written by EVERY rank with distinct per-rank shards.
            self.assertTrue(all(backends[0].batch_set_v1(keys, idx)))
            r2 = backends[0].batch_set_v2(
                [PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx)]
            )
            self.assertTrue(all(r2[PoolName.INDEXER]))

            gt_m = []
            for r in (0, 1, 2, 3):
                shard = torch.full(
                    mamba_pools[r].kv_buffer[:4].shape, 0x10 + r, dtype=torch.uint8
                )
                gt_m.append(shard)
                mamba_pools[r].kv_buffer[:4].copy_(shard)
                rm = backends[r].batch_set_v2(
                    [PoolTransfer(name=PoolName.MAMBA, keys=keys, host_indices=idx)]
                )
                self.assertTrue(all(rm[PoolName.MAMBA]))

            for r in (0, 1, 2, 3):
                self.assertEqual(backends[r].batch_exists(keys), 4)
                ex2 = backends[r].batch_exists_v2(
                    keys,
                    [
                        PoolTransfer(
                            name=PoolName.INDEXER, hit_policy=PoolHitPolicy.ALL_PAGES
                        ),
                        PoolTransfer(
                            name=PoolName.MAMBA, hit_policy=PoolHitPolicy.ALL_PAGES
                        ),
                    ],
                )
                self.assertEqual(ex2.kv_hit_pages, 4)
                self.assertEqual(ex2.restorable_prefix_pages, [1, 2, 3, 4])

                pools[r].kv_buffer[:4].zero_()
                side_pools[r].kv_buffer[:4].zero_()
                mamba_pools[r].kv_buffer[:4].zero_()
                self.assertTrue(all(backends[r].batch_get_v1(keys, idx)))
                g2 = backends[r].batch_get_v2(
                    [
                        PoolTransfer(name=PoolName.INDEXER, keys=keys, host_indices=idx),
                        PoolTransfer(name=PoolName.MAMBA, keys=keys, host_indices=idx),
                    ]
                )
                self.assertTrue(all(g2[PoolName.INDEXER]))
                self.assertTrue(all(g2[PoolName.MAMBA]))
                self.assertTrue(torch.equal(pools[r].kv_buffer[:4], gt_k))
                self.assertTrue(torch.equal(side_pools[r].kv_buffer[:4], gt_s))
                self.assertTrue(torch.equal(mamba_pools[r].kv_buffer[:4], gt_m[r]))

            backends[0].checkpoint()
            keys2 = [f"mla_k2_{i}" for i in range(4)]
            self.assertTrue(all(backends[0].batch_set_v1(keys2, idx)))
            for r in (1, 2, 3):
                self.assertEqual(backends[r].batch_exists(keys + keys2), 8)

            cfg_dp = _make_cfg(base, tp_rank=0, dp_rank=1, pp_rank=2, attn_cp_rank=3)
            b_dp = _make_mock_backend(cfg_dp)
            self.assertTrue(b_dp.rank_dir.endswith("rank_dp1_pp2_cp3_tp0"))
            b_dp.close()

            # Follower starts BEFORE writer resets unlinked segment files:
            # Run 1 writes 0xAA and leaves files on disk (simulated crash);
            # Run 2 starts follower (tp1) first, then writer (tp0) resets and
            # writes 0x55. Follower must reopen changed inodes and read 0x55.
            reset_base = [str(self.tmp_path / "mla_reset_inode")]
            cfg_r1_w = _make_cfg(
                reset_base,
                tp_rank=0,
                tp_size=2,
                is_mla_model=True,
                extra_overrides={"persist_index": False, "segment_size_mb": 1},
            )
            w1 = _make_mock_backend(cfg_r1_w)
            p_w1 = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024, parts_per_page=1)
            w1.register_mem_pool_host(p_w1)
            p_w1.kv_buffer[:2].fill_(0xAA)
            idx2 = torch.arange(2 * 128, dtype=torch.int64)
            self.assertTrue(all(w1.batch_set_v1(["old_k0", "old_k1"], idx2)))
            # Simulate crash without deleting WAL/segments: close FDs only
            w1_ring = w1._get_ring("kv")
            if w1_ring._wal_fh is not None:
                w1_ring._wal_fh.flush()
                w1_ring._wal_fh.close()
                w1_ring._wal_fh = None
            for seg in w1_ring._segments:
                os.close(seg.fd)
            w1_ring._segments.clear()

            # Run 2: follower (rank 1) starts FIRST and opens old 0xAA segment FDs
            cfg_r2_f = _make_cfg(
                reset_base,
                tp_rank=1,
                tp_size=2,
                is_mla_model=True,
                extra_overrides={"persist_index": False, "segment_size_mb": 1},
            )
            f2 = _make_mock_backend(cfg_r2_f)
            p_f2 = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024, parts_per_page=1)
            f2.register_mem_pool_host(p_f2)
            self.assertEqual(f2.batch_exists(["old_k0", "old_k1"]), 2)

            # Writer (rank 0) starts SECOND -> unlinks & recreates segments, writes 0x55
            cfg_r2_w = _make_cfg(
                reset_base,
                tp_rank=0,
                tp_size=2,
                is_mla_model=True,
                extra_overrides={"persist_index": False, "segment_size_mb": 1},
            )
            w2 = _make_mock_backend(cfg_r2_w)
            p_w2 = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024, parts_per_page=1)
            w2.register_mem_pool_host(p_w2)
            p_w2.kv_buffer[:2].fill_(0x55)
            self.assertTrue(all(w2.batch_set_v1(["new_k0", "new_k1"], idx2)))

            p_f2.kv_buffer[:2].zero_()
            self.assertTrue(all(f2.batch_get_v1(["new_k0", "new_k1"], idx2)))
            self.assertTrue(
                torch.equal(
                    p_f2.kv_buffer[:2],
                    torch.full_like(p_f2.kv_buffer[:2], 0x55),
                )
            )
            f2.close()
            w2.close()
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

            # Verify directional bounce locks allow concurrent READ and WRITE overlap
            rw_barrier = threading.Barrier(2, timeout=5.0)
            b._read_agent.on_transfer_hook = lambda d, m, f: rw_barrier.wait()
            b._write_agent.on_transfer_hook = lambda d, m, f: rw_barrier.wait()
            rw_errors: List[Exception] = []

            def _do_read():
                try:
                    r_idx = torch.arange(12 * 128, 13 * 128, dtype=torch.int64)
                    assert b.batch_get_v1([keys[0]], r_idx) == [True]
                except Exception as e:
                    rw_errors.append(e)

            def _do_write():
                try:
                    w_idx = torch.arange(13 * 128, 14 * 128, dtype=torch.int64)
                    pool.data[13].fill_(0x7E)
                    assert b.batch_set_v1(["vb_concurrent_w"], w_idx) == [True]
                except Exception as e:
                    rw_errors.append(e)

            tr = threading.Thread(target=_do_read)
            tw = threading.Thread(target=_do_write)
            tr.start()
            tw.start()
            tr.join()
            tw.join()
            b._read_agent.on_transfer_hook = None
            b._write_agent.on_transfer_hook = None
            self.assertEqual(rw_errors, [])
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
            wait_entered = threading.Event()
            real_cv_wait = ring._cv.wait

            def _tracked_wait(timeout=None):
                wait_entered.set()
                return real_cv_wait(timeout=timeout)

            def _trigger_wrap():
                _, res_w = ring.reserve_write_slots(["wrap_k4"], [(32 * 1024,)])
                ring.commit_writes(res_w)
                wrap_finished.set()

            with mock.patch.object(ring._cv, "wait", side_effect=_tracked_wait):
                th = threading.Thread(target=_trigger_wrap)
                th.start()
                self.assertTrue(
                    wait_entered.wait(timeout=2.0),
                    "Wraparound thread did not block on condition variable!",
                )
                self.assertFalse(
                    wrap_finished.is_set(),
                    "Wraparound overwrote segment with active NVMe writer!",
                )

                ring.commit_writes(res0)
                self.assertTrue(
                    wrap_finished.wait(timeout=2.0),
                    "Wraparound did not unblock after writer committed!",
                )
                th.join(timeout=2.0)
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

        # Verify WRAP records always fsync even when wal_fsync=False (PUTs do not)
        cfg_nofsync = _make_cfg(
            [str(self.tmp_path / "wal_wrap_fsync")],
            extra_overrides={
                "segment_bytes": 64 * 1024,
                "max_capacity_gb": 0.00013,
                "prealloc_segments": 2,
                "persist_index": True,
                "wal_fsync": False,
                "wal_compact_bytes_mb": 64.0,
                "wal_compact_wraps": 64,
            },
        )
        b3 = _make_mock_backend(cfg_nofsync)
        pool3 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
        b3.register_mem_pool_host(pool3)
        idx1 = torch.arange(128, dtype=torch.int64)
        with mock.patch("os.fsync", wraps=os.fsync) as m_fsync:
            # 4 writes of 32 KiB fill 2 x 64 KiB segments with zero wraps -> 0 fsyncs
            for i in range(4):
                self.assertTrue(all(b3.batch_set_v1([f"nw_{i}"], idx1)))
            self.assertEqual(m_fsync.call_count, 0)
            # 5th write triggers segment 0 WRAP -> must fsync WAL
            self.assertTrue(all(b3.batch_set_v1(["wrap_trigger"], idx1)))
            self.assertEqual(m_fsync.call_count, 1)
        b3.close()

        raw_snap = bytearray(Path(snap_path).read_bytes())
        self.assertTrue(raw_snap.startswith(b"HNXS0002"))
        # Flip a payload byte (not header num_segments) so CRC32 detects corruption
        raw_snap[-6] ^= 0x55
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
            self.assertEqual(
                b1.batch_set_v1(["f0"], torch.arange(128, dtype=torch.int64)), [False]
            )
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
            if flags & segment_ring._O_DIRECT:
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

        with mock.patch("resource.getrlimit", return_value=(1024, 1024)):
            cfg_fd = _make_cfg(
                [str(self.tmp_path / "fd_fail")],
                extra_overrides={
                    "segment_size_mb": 1,
                    "max_capacity_gb": 2.0,
                    "strict_fd_check": True,
                    "persist_index": False,
                },
            )
            with self.assertRaises(RuntimeError):
                _make_mock_backend(cfg_fd)

    def test_12_reader_pin_blocks_wraparound(self):
        """Deterministically verify reader pinning blocks FIFO segment wraparound."""
        base = [str(self.tmp_path / "reader_pin_wrap")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 64 * 1024,
                "max_capacity_gb": 0.00013,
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

            # Fill all 4 slots across 2 x 64 KiB segments (seg 0: rp_0, rp_1; seg 1: rp_2, rp_3)
            for i in range(4):
                pool.kv_buffer[i].fill_(0x20 + i)
                idx_i = torch.arange(i * 128, (i + 1) * 128, dtype=torch.int64)
                self.assertEqual(b.batch_set_v1([f"rp_{i}"], idx_i), [True])

            # Pin a key in segment 0 against wraparound
            locs, pinned, gens = ring.pin_reads_with_gens(["rp_0"])
            self.assertIsNotNone(locs[0])
            self.assertEqual(locs[0][0], 0)
            self.assertEqual(ring._segments[0].readers, 1)
            self.assertEqual(ring._segments[0].generation, 1)

            # Start a write that must wrap segment 0; assert it blocks while pinned
            wait_entered = threading.Event()
            write_done = threading.Event()
            write_result: List[bool] = []
            write_err: List[Exception] = []
            real_cv_wait = ring._cv.wait

            def _tracked_wait(timeout=None):
                wait_entered.set()
                return real_cv_wait(timeout=timeout)

            def _wrapping_writer():
                try:
                    pool.kv_buffer[4].fill_(0xAB)
                    idx_w = torch.arange(4 * 128, 5 * 128, dtype=torch.int64)
                    write_result.extend(b.batch_set_v1(["rp_wrap"], idx_w))
                    write_done.set()
                except Exception as e:
                    write_err.append(e)
                    write_done.set()

            with mock.patch.object(ring._cv, "wait", side_effect=_tracked_wait):
                tw = threading.Thread(target=_wrapping_writer)
                tw.start()
                self.assertTrue(wait_entered.wait(timeout=2.0))
                self.assertFalse(
                    write_done.is_set(),
                    "Wraparound write must block while segment 0 is reader-pinned",
                )
                self.assertEqual(ring._segments[0].generation, 1)

                # Unpin reader -> wrapping write must unblock and finish cleanly
                ring.unpin_reads(pinned)
                self.assertTrue(write_done.wait(timeout=5.0))
                tw.join(timeout=5.0)
            self.assertEqual(write_err, [])
            self.assertEqual(write_result, [True])
            self.assertEqual(ring._segments[0].generation, 2)
            self.assertFalse(b.exists("rp_0"))
            self.assertTrue(b.exists("rp_wrap"))

            pool.kv_buffer[5].zero_()
            idx_r = torch.arange(5 * 128, 6 * 128, dtype=torch.int64)
            self.assertEqual(b.batch_get_v1(["rp_wrap"], idx_r), [True])
            self.assertTrue(
                torch.equal(
                    pool.kv_buffer[5],
                    torch.full_like(pool.kv_buffer[5], 0xAB),
                )
            )
            self.assertEqual(len(ring._inflight_keys), 0)
            self.assertTrue(
                all(s.readers == 0 and s.writers == 0 for s in ring._segments)
            )
        finally:
            b.close()

    def test_13_logical_anchor_and_multipool_v2(self):
        """LogicalHostPool (kv_buffer=None) + mixed zero-copy & unaligned bounce
        sidecars + TRAILING_PAGES + restart recovery."""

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
            self.assertNotIn("kv", b._rings)
            self.assertIsNone(b._bounce_set)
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

            def is_stride_page_aligned(self, align: int = 4096) -> bool:
                return False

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
                PoolTransfer(
                    name=PoolName.INDEXER,
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=4,
                ),
            ]

            for b in (b_w, b_r):
                res_swa = b.batch_exists_v2(keys, transfers[:1])
                self.assertEqual(res_swa.kv_hit_pages, 8)
                self.assertEqual(res_swa.restorable_prefix_pages, [3, 8])

                res_both = b.batch_exists_v2(keys, transfers)
                self.assertEqual(res_both.kv_hit_pages, 8)
                self.assertEqual(res_both.restorable_prefix_pages, [8])
        finally:
            b_r.close()
            b_w.close()

    def test_17_storage_metrics_unified_guard_and_writer_override(self):
        from sglang.srt.arg_groups.hicache_hook import (
            UNIFIED_KEY_SCHEME_STORAGE_BACKENDS,
        )

        self.assertNotIn("nixl_segment", UNIFIED_KEY_SCHEME_STORAGE_BACKENDS)

        base = [str(self.tmp_path / "upstream_parity")]

        cfg_override = _make_cfg(base, tp_rank=0, tp_size=2, is_mla_model=True)
        cfg_override.storage_writer_override = False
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
            self.assertGreater(m1.backup_bandwidth[0], 0.0)
            self.assertGreater(m1.prefetch_bandwidth[0], 0.0)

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

        hints = typing.get_type_hints(Memory, include_extras=True)
        arg_meta = typing.get_args(hints["hicache_storage_backend"])[1]
        self.assertIn("nixl_segment", arg_meta.choices)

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

    def test_19_follower_compaction_epoch_retry(self):
        """Follower reload must not pair snapshot N with WAL N+1 when writer
        compacts between reading snapshot and opening WAL."""
        base = [str(self.tmp_path / "epoch_race")]
        overrides = {
            "segment_bytes": 64 * 1024,
            "max_capacity_gb": 0.00013,  # 2 x 64 KiB segments
            "prealloc_segments": 2,
            "persist_index": False,
        }
        w = _make_mock_backend(
            _make_cfg(base, tp_rank=0, tp_size=2, is_mla_model=True, extra_overrides=overrides)
        )
        f = _make_mock_backend(
            _make_cfg(base, tp_rank=1, tp_size=2, is_mla_model=True, extra_overrides=overrides)
        )
        try:
            pw = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024, parts_per_page=1)
            pf = _MockZeroCopyPool(num_pages=4, page_bytes=64 * 1024, parts_per_page=1)
            w.register_mem_pool_host(pw)
            f.register_mem_pool_host(pf)

            idx1 = torch.arange(128, dtype=torch.int64)
            # Write A0 into segment 0 (0xAA) and P0 into segment 1 (0x11), then checkpoint -> epoch 1
            pw.kv_buffer[0].fill_(0xAA)
            self.assertEqual(w.batch_set_v1(["A0"], idx1), [True])
            pw.kv_buffer[0].fill_(0x11)
            self.assertEqual(w.batch_set_v1(["P0"], idx1), [True])
            w.checkpoint()
            # Sync follower at epoch 1 so it caches A0 at segment 0 (gen 1),
            # then advance writer to epoch 2 so the next follower read reloads.
            self.assertEqual(f.batch_exists(["A0", "P0"]), 2)
            w.checkpoint()

            # Inject concurrent writer wrap + re-backup + compaction inside the
            # follower's first parse_snapshot_file call (snapshot N vs WAL N+1).
            real_parse = segment_ring.parse_snapshot_file
            parse_calls = 0

            def _racy_parse(snap_path: str, *, ring_name: str = ""):
                nonlocal parse_calls
                parse_calls += 1
                res = real_parse(snap_path, ring_name=ring_name)
                if parse_calls == 1:
                    # Wrap segment 0, overwrite it with B0 (0xBB), re-write A0 (0xAA)
                    # into segment 1, and compact to epoch N+1.
                    pw.kv_buffer[0].fill_(0xBB)
                    self.assertEqual(w.batch_set_v1(["B0"], idx1), [True])
                    pw.kv_buffer[0].fill_(0xAA)
                    self.assertEqual(w.batch_set_v1(["A0"], idx1), [True])
                    w.checkpoint()
                return res

            with mock.patch.object(
                segment_ring, "parse_snapshot_file", side_effect=_racy_parse
            ):
                pf.kv_buffer[:2].zero_()
                idx2 = torch.arange(2 * 128, dtype=torch.int64)
                self.assertEqual(f.batch_get_v1(["A0", "B0"], idx2), [True, True])

            self.assertGreaterEqual(parse_calls, 2)
            self.assertTrue(
                torch.equal(
                    pf.kv_buffer[0], torch.full_like(pf.kv_buffer[0], 0xAA)
                )
            )
            self.assertTrue(
                torch.equal(
                    pf.kv_buffer[1], torch.full_like(pf.kv_buffer[1], 0xBB)
                )
            )
        finally:
            f.close()
            w.close()

    def test_20_fallocate_enospc_wrap_and_eopnotsupp_fallback(self):
        """EOPNOTSUPP falls back to ftruncate; ENOSPC unlinks failed segment,
        caps max_segments, and wraps cleanly within allocated segments."""
        # 1. EOPNOTSUPP falls back to ftruncate
        base_eop = [str(self.tmp_path / "falloc_eopnotsupp")]
        real_ftruncate = os.ftruncate
        with (
            mock.patch(
                "os.posix_fallocate",
                side_effect=OSError(errno.EOPNOTSUPP, "Operation not supported"),
            ),
            mock.patch("os.ftruncate", wraps=real_ftruncate) as m_ftrunc,
        ):
            b_eop = _make_mock_backend(
                _make_cfg(
                    base_eop,
                    extra_overrides={
                        "segment_bytes": 64 * 1024,
                        "max_capacity_gb": 0.001,
                        "prealloc_segments": 2,
                        "persist_index": False,
                    },
                )
            )
            try:
                p_eop = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
                b_eop.register_mem_pool_host(p_eop)
                self.assertEqual(m_ftrunc.call_count, 2)
                self.assertEqual(len(b_eop._rings["kv"]._segments), 2)
                idx = torch.arange(2 * 128, dtype=torch.int64)
                p_eop.kv_buffer[:2].fill_(0x42)
                self.assertEqual(b_eop.batch_set_v1(["e0", "e1"], idx), [True, True])
            finally:
                b_eop.close()

        # 2. ENOSPC during growth: unlinks failed segment, caps max_segments, wraps
        base_nospc = [str(self.tmp_path / "falloc_enospc")]
        real_falloc = os.posix_fallocate
        alloc_calls = 0

        def _falloc_two_then_enospc(fd: int, offset: int, length: int):
            nonlocal alloc_calls
            alloc_calls += 1
            if alloc_calls > 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_falloc(fd, offset, length)

        with mock.patch("os.posix_fallocate", side_effect=_falloc_two_then_enospc):
            b_ns = _make_mock_backend(
                _make_cfg(
                    base_nospc,
                    extra_overrides={
                        "segment_bytes": 64 * 1024,
                        "max_capacity_gb": 0.01,  # wants ~160 segments, disk allows 2
                        "prealloc_segments": 1,
                        "persist_index": False,
                    },
                )
            )
            try:
                p_ns = _MockZeroCopyPool(num_pages=10, page_bytes=32 * 1024)
                b_ns.register_mem_pool_host(p_ns)
                ring = b_ns._rings["kv"]
                self.assertGreater(ring.max_segments, 2)

                # Write an oversized batch of 8 pages (needs 4 segments) in a single
                # call; segment 2 hits ENOSPC -> unlinked, max_segments capped at 2,
                # batch re-chunks and wraps cleanly within the 2 allocated segments.
                for i in range(8):
                    p_ns.kv_buffer[i].fill_(0x30 + i)
                keys = [f"ns_{i}" for i in range(8)]
                idx8 = torch.arange(8 * 128, dtype=torch.int64)
                self.assertEqual(b_ns.batch_set_v1(keys, idx8), [True] * 8)

                self.assertEqual(ring.max_segments, 2)
                self.assertEqual(len(ring._segments), 2)
                seg_files = sorted(
                    f for f in os.listdir(ring.meta_dir) if f.endswith(".bin")
                )
                self.assertEqual(
                    seg_files, ["kv_seg_00000.bin", "kv_seg_00001.bin"]
                )

                # Last 4 keys (2 segments x 2 pages) must read back intact
                p_ns.kv_buffer[:4].zero_()
                idx4 = torch.arange(4 * 128, dtype=torch.int64)
                self.assertEqual(b_ns.batch_get_v1(keys[4:], idx4), [True] * 4)
                for i in range(4):
                    self.assertTrue(
                        torch.equal(
                            p_ns.kv_buffer[i],
                            torch.full_like(p_ns.kv_buffer[i], 0x30 + 4 + i),
                        )
                    )
                # Subsequent writes wrap cleanly without attempting new segment allocations
                alloc_calls_before = alloc_calls
                p_ns.kv_buffer[0].fill_(0x77)
                self.assertEqual(
                    b_ns.batch_set_v1(["ns_after"], torch.arange(128, dtype=torch.int64)),
                    [True],
                )
                self.assertEqual(alloc_calls, alloc_calls_before)
                p_ns.kv_buffer[0].zero_()
                self.assertEqual(
                    b_ns.batch_get_v1(["ns_after"], torch.arange(128, dtype=torch.int64)),
                    [True],
                )
                self.assertTrue(
                    torch.equal(
                        p_ns.kv_buffer[0], torch.full_like(p_ns.kv_buffer[0], 0x77)
                    )
                )
            finally:
                b_ns.close()

        # 3. ENOSPC during prealloc() caps max_segments and unlinks failed file
        base_pre = [str(self.tmp_path / "falloc_prealloc_enospc")]
        pre_calls = 0

        def _prealloc_two_then_enospc(fd: int, offset: int, length: int):
            nonlocal pre_calls
            pre_calls += 1
            if pre_calls > 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_falloc(fd, offset, length)

        with mock.patch("os.posix_fallocate", side_effect=_prealloc_two_then_enospc):
            b_pre = _make_mock_backend(
                _make_cfg(
                    base_pre,
                    extra_overrides={
                        "segment_bytes": 64 * 1024,
                        "max_capacity_gb": 0.01,
                        "prealloc_segments": 6,
                        "persist_index": False,
                    },
                )
            )
            try:
                p_pre = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
                b_pre.register_mem_pool_host(p_pre)
                ring_pre = b_pre._rings["kv"]
                self.assertEqual(ring_pre.max_segments, 2)
                self.assertEqual(len(ring_pre._segments), 2)
                seg_files = sorted(
                    f for f in os.listdir(ring_pre.meta_dir) if f.endswith(".bin")
                )
                self.assertEqual(
                    seg_files, ["kv_seg_00000.bin", "kv_seg_00001.bin"]
                )
            finally:
                b_pre.close()

    def test_21_wal_64bit_offsets_and_epoch_recovery(self):
        """64-bit WAL/snapshot offsets (>= 4 GiB) round-trip cleanly; recovery
        discards a stale snapshot when wal_epoch > snap_epoch and compacts a
        corrupt snapshot at wal_epoch > 0."""
        from sglang.srt.mem_cache.storage.nixl_segment import wal

        big_off = (1 << 32) + 8192  # > 4 GiB
        big_woff = big_off + 65536
        # WAL round-trip
        raw = wal.encode_wal_header(7, checksum=True) + wal.encode_wal_puts(
            [("big_k", 0, big_off, 3, (32768, 32768))], checksum=True
        )
        hdr = wal.parse_wal_header(raw)
        self.assertIsNotNone(hdr)
        assert hdr is not None
        hdr_len, csum, epoch = hdr
        self.assertEqual(epoch, 7)
        self.assertTrue(csum)
        recs: List[Tuple[str, str, int, int, int, Tuple[int, ...]]] = []

        def _on_put(k, sid, off, gen, psizes):
            recs.append(("PUT", k, sid, off, gen, psizes))
            return True

        consumed, n_rec, trunc = wal.parse_wal_records(
            raw[hdr_len:], csum, on_put=_on_put, on_wrap=lambda s, g: True
        )
        self.assertFalse(trunc)
        self.assertEqual(n_rec, 1)
        self.assertEqual(consumed, len(raw) - hdr_len)
        self.assertEqual(recs, [("PUT", "big_k", 0, big_off, 3, (32768, 32768))])

        # Snapshot round-trip
        snap_path = str(self.tmp_path / "big64.snap")
        snap_bytes = wal.build_snapshot_bytes(
            cur_seg_idx=0,
            seg_meta=[(0, 3, big_woff)],
            index_items=[("big_k", (0, big_off, 3, (32768, 32768)))],
            num_entries=1,
            epoch=7,
            checksum=True,
        )
        Path(snap_path).write_bytes(bytes(snap_bytes))
        parsed = wal.parse_snapshot_file(snap_path)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        p_epoch, p_cur, p_segs, p_entries = parsed
        self.assertEqual(p_epoch, 7)
        self.assertEqual(p_cur, 0)
        self.assertEqual(p_segs, [(0, 3, big_woff)])
        self.assertEqual(p_entries, {"big_k": (0, big_off, 3, (32768, 32768))})

        # Recovery when wal_epoch > snap_epoch must discard stale snapshot
        base = [str(self.tmp_path / "epoch_skew")]
        cfg = _make_cfg(
            base,
            extra_overrides={
                "segment_bytes": 64 * 1024,
                "max_capacity_gb": 0.0002,
                "prealloc_segments": 2,
                "persist_index": True,
                "wal_checksum": True,
            },
        )
        b1 = _make_mock_backend(cfg)
        try:
            p1 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
            b1.register_mem_pool_host(p1)
            idx1 = torch.arange(128, dtype=torch.int64)
            self.assertEqual(b1.batch_set_v1(["stale_k"], idx1), [True])
            b1.checkpoint()
            ring1 = b1._rings["kv"]
            snap_bytes_epoch1 = Path(ring1._snap_path).read_bytes()
            snap_file = ring1._snap_path
            wal_file = ring1._wal_path
            self.assertEqual(b1.batch_set_v1(["fresh_k"], idx1), [True])
            b1.checkpoint()
            # Replace snapshot with older epoch-1 snapshot while WAL is at epoch 2
            ring1.persist_index = False
            ring1.clear_on_close = False
        finally:
            b1.close()
        Path(snap_file).write_bytes(snap_bytes_epoch1)
        # Append a new PUT to epoch-2 WAL so fresh recovery sees only epoch-2 WAL
        with open(wal_file, "ab") as wf:
            wf.write(
                wal.encode_wal_puts(
                    [("wal_e2_k", 0, 0, 1, (32 * 1024,))], checksum=True
                )
            )

        b2 = _make_mock_backend(cfg)
        try:
            p2 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
            b2.register_mem_pool_host(p2)
            # Stale epoch-1 snapshot must be discarded (fail-closed) and resynced
            self.assertFalse(b2.exists("stale_k"))
            self.assertEqual(len(b2._rings["kv"]._index), 0)
            # Recovery must have compacted to resync snapshot epoch with WAL epoch
            parsed2 = wal.parse_snapshot_file(snap_file)
            self.assertIsNotNone(parsed2)
            assert parsed2 is not None
            self.assertEqual(parsed2[0], b2._rings["kv"]._compaction_epoch)
        finally:
            b2.close()

    def test_22_follower_pin_isolation_and_wal_fd_stability(self):
        """Follower unpin_reads targets exact _Segment instances across reloads
        (no pin stealing or FD leak) and verify_generations detects writer
        replacement/clear."""
        base = [str(self.tmp_path / "follower_pin_iso")]
        overrides = {
            "segment_bytes": 64 * 1024,
            "max_capacity_gb": 0.00013,
            "prealloc_segments": 2,
            "persist_index": False,
        }
        w = _make_mock_backend(
            _make_cfg(
                base,
                tp_rank=0,
                tp_size=2,
                is_mla_model=True,
                extra_overrides={**overrides, "clear_on_close": True},
            )
        )
        f = _make_mock_backend(
            _make_cfg(base, tp_rank=1, tp_size=2, is_mla_model=True, extra_overrides=overrides)
        )
        w2 = None
        try:
            pw = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024, parts_per_page=1)
            pf = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024, parts_per_page=1)
            w.register_mem_pool_host(pw)
            f.register_mem_pool_host(pf)

            idx1 = torch.arange(128, dtype=torch.int64)
            pw.kv_buffer[0].fill_(0x5A)
            self.assertEqual(w.batch_set_v1(["k0"], idx1), [True])

            f_ring = f._rings["kv"]
            locs, pinned, gens = f_ring.pin_reads_with_gens(["k0"])
            self.assertIsNotNone(locs[0])
            old_seg, _ = pinned[0]
            self.assertEqual(old_seg.readers, 1)

            # Writer clears & recreates segment files (new inodes, fresh gen=1)
            w.close()
            w2 = _make_mock_backend(
                _make_cfg(
                    base,
                    tp_rank=0,
                    tp_size=2,
                    is_mla_model=True,
                    extra_overrides=overrides,
                )
            )
            pw2 = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024, parts_per_page=1)
            w2.register_mem_pool_host(pw2)
            pw2.kv_buffer[0].fill_(0x6B)
            self.assertEqual(w2.batch_set_v1(["k1"], idx1), [True])

            # Concurrent follower sync replaces _segments[0]; old_seg stays alive while pinned
            self.assertEqual(f.batch_exists(["k1"]), 1)
            new_seg = f_ring._segments[0]
            self.assertIsNot(new_seg, old_seg)
            self.assertEqual(new_seg.generation, 1)
            self.assertEqual(new_seg.readers, 0)
            self.assertEqual(old_seg.readers, 1)
            self.assertGreaterEqual(old_seg.fd, 0)
            # verify_generations must reject the stale read even though generation==1 on both
            self.assertFalse(f_ring.verify_generations(gens))

            # Unpinning releases and closes old_seg without touching new_seg.readers
            f_ring.unpin_reads(pinned)
            self.assertEqual(old_seg.readers, 0)
            self.assertEqual(old_seg.fd, -1)
            self.assertEqual(new_seg.readers, 0)
        finally:
            f.close()
            if w2 is not None:
                w2.close()
            w.close()

    def test_23_layout_switch_metadata_guard_and_layer_first_no_direct_io(self):
        """Switching pool layout / zero-copy mode resets persisted ring;
        layer_first sidecar with use_direct_io=False falls back to bounce."""

        class _MockLayerFirstPool:
            def __init__(self, num_pages: int, page_bytes: int, page_size: int = 128):
                self.page_size = page_size
                self.layout = "layer_first"
                self.dtype = torch.uint8
                self.page_bytes = page_bytes
                self.kv_buffer = torch.zeros((num_pages, page_bytes), dtype=torch.uint8)

            def is_stride_page_aligned(self, align: int = 1) -> bool:
                return align <= 1

            def get_hybrid_pool_buffer(self):
                return [self.kv_buffer]

            def get_page_buffer_meta(self, host_indices):
                raise ValueError("layer_first does not support get_page_buffer_meta")

            def get_dummy_flat_data_page(self):
                return torch.zeros(self.page_bytes, dtype=self.dtype)

            def get_data_page(self, index, flat=True):
                return self.kv_buffer[int(index) // self.page_size].flatten()

            def set_from_flat_data_page(self, index, data_page):
                self.kv_buffer[int(index) // self.page_size].copy_(data_page)

        base = [str(self.tmp_path / "layout_guard")]
        b1 = _make_mock_backend(
            _make_cfg(
                base,
                extra_overrides={
                    "persist_index": True,
                    "use_direct_io": False,
                },
            )
        )
        try:
            p_zc = _MockZeroCopyPool(num_pages=4, page_bytes=32 * 1024)
            p_lf = _MockLayerFirstPool(num_pages=4, page_bytes=16 * 1024)
            b1.register_mem_pool_host(p_zc)
            b1.register_mem_host_pool_v2(p_lf, PoolName.INDEXER)
            self.assertFalse(b1._hybrid_pool_ctx[PoolName.INDEXER].is_zero_copy)
            idx = torch.arange(128, dtype=torch.int64)
            p_zc.kv_buffer[0].fill_(0x33)
            p_lf.kv_buffer[0].fill_(0x44)
            self.assertEqual(b1.batch_set_v1(["ly_k0"], idx), [True])
            self.assertEqual(
                b1.batch_set_v2(
                    [PoolTransfer(name=PoolName.INDEXER, keys=["ly_k0"], host_indices=idx)]
                )[PoolName.INDEXER],
                [True],
            )
        finally:
            b1.close()

        # Reopen with different layout (layer_first instead of page_first_direct)
        b2 = _make_mock_backend(
            _make_cfg(
                base,
                extra_overrides={
                    "persist_index": True,
                    "use_direct_io": False,
                },
            )
        )
        try:
            p_lf_primary = _MockLayerFirstPool(num_pages=4, page_bytes=32 * 1024)
            b2.register_mem_pool_host(p_lf_primary)
            self.assertFalse(b2.exists("ly_k0"))
        finally:
            b2.close()

    def test_24_mha_draft_rank_private_sharding(self):
        """MHA draft sidecar on MLA TP>1 is rank-private so every TP rank
        persists and reads its own draft shard independently."""
        self.assertTrue(HiCacheNixlSegment.rank_keyed_mha_drafts)
        base = [str(self.tmp_path / "mha_draft_tp")]
        overrides = {"persist_index": False, "segment_bytes": 64 * 1024}

        b0 = _make_mock_backend(
            _make_cfg(base, tp_rank=0, tp_size=2, is_mla_model=True, extra_overrides=overrides)
        )
        b1 = _make_mock_backend(
            _make_cfg(base, tp_rank=1, tp_size=2, is_mla_model=True, extra_overrides=overrides)
        )
        try:
            d0 = _MockZeroCopyPool(num_pages=4, page_bytes=16 * 1024, parts_per_page=1)
            d1 = _MockZeroCopyPool(num_pages=4, page_bytes=16 * 1024, parts_per_page=1)
            with mock.patch.object(
                HiCacheNixlSegment, "_is_tp_sharded_pool", return_value=True
            ):
                b0.register_mem_pool_host(_MockLogicalAnchor(page_size=128))
                b1.register_mem_pool_host(_MockLogicalAnchor(page_size=128))
                b0.register_mem_host_pool_v2(d0, PoolName.DRAFT)
                b1.register_mem_host_pool_v2(d1, PoolName.DRAFT)

            self.assertTrue(b0._hybrid_pool_ctx[PoolName.DRAFT].rank_private)
            self.assertTrue(b1._hybrid_pool_ctx[PoolName.DRAFT].rank_private)
            self.assertIn(f"pool_{PoolName.DRAFT}_tp0", b0._rings)
            self.assertIn(f"pool_{PoolName.DRAFT}_tp1", b1._rings)

            idx = torch.arange(128, dtype=torch.int64)
            d0.kv_buffer[0].fill_(0x11)
            d1.kv_buffer[0].fill_(0x22)
            self.assertEqual(
                b0.batch_set_v2([PoolTransfer(name=PoolName.DRAFT, keys=["dk0"], host_indices=idx)])[
                    PoolName.DRAFT
                ],
                [True],
            )
            self.assertEqual(
                b1.batch_set_v2([PoolTransfer(name=PoolName.DRAFT, keys=["dk0"], host_indices=idx)])[
                    PoolName.DRAFT
                ],
                [True],
            )

            d0.kv_buffer[0].zero_()
            d1.kv_buffer[0].zero_()
            self.assertEqual(
                b0.batch_get_v2([PoolTransfer(name=PoolName.DRAFT, keys=["dk0"], host_indices=idx)])[
                    PoolName.DRAFT
                ],
                [True],
            )
            self.assertEqual(
                b1.batch_get_v2([PoolTransfer(name=PoolName.DRAFT, keys=["dk0"], host_indices=idx)])[
                    PoolName.DRAFT
                ],
                [True],
            )
            self.assertTrue(torch.equal(d0.kv_buffer[0], torch.full_like(d0.kv_buffer[0], 0x11)))
            self.assertTrue(torch.equal(d1.kv_buffer[0], torch.full_like(d1.kv_buffer[0], 0x22)))
        finally:
            b1.close()
            b0.close()

    def test_25_close_wakes_blocked_writer(self):
        """ring.close() wakes a writer blocked on a reader-pinned segment so
        shutdown does not hang."""
        base = [str(self.tmp_path / "close_wake")]
        b = _make_mock_backend(
            _make_cfg(
                base,
                extra_overrides={
                    "segment_bytes": 64 * 1024,
                    "max_capacity_gb": 0.00013,
                    "prealloc_segments": 2,
                    "persist_index": False,
                },
            )
        )
        p = _MockZeroCopyPool(num_pages=6, page_bytes=32 * 1024)
        b.register_mem_pool_host(p)
        ring = b._rings["kv"]
        for i in range(4):
            self.assertEqual(
                b.batch_set_v1([f"cw_{i}"], torch.arange(128, dtype=torch.int64)),
                [True],
            )
        _, pinned, _ = ring.pin_reads_with_gens(["cw_0"])
        wait_entered = threading.Event()
        err_holder: List[BaseException] = []
        real_wait = ring._cv.wait

        def _tracked_wait(timeout=None):
            wait_entered.set()
            return real_wait(timeout=timeout)

        def _blocked_writer():
            try:
                ring.reserve_write_slots(["cw_wrap"], [(32 * 1024,)])
            except BaseException as e:
                err_holder.append(e)

        with mock.patch.object(ring._cv, "wait", side_effect=_tracked_wait):
            tw = threading.Thread(target=_blocked_writer)
            tw.start()
            self.assertTrue(wait_entered.wait(timeout=2.0))
            b.close()
            tw.join(timeout=2.0)
        self.assertFalse(tw.is_alive())
        self.assertEqual(len(err_holder), 1)
        self.assertIsInstance(err_holder[0], RuntimeError)
        ring.unpin_reads(pinned)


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
        try:
            kv_pool_0 = _MockZeroCopyPool(
                num_pages=8, page_bytes=256 * 1024, parts_per_page=2
            )
            b0.register_mem_pool_host(kv_pool_0)
            self.assertEqual(b0._rings["kv"].max_segments, 256)
        finally:
            b0.close()

        # 2. 3-pool auto-balancing + 4-dir JBOD round-robin
        b1 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=4
            )
        )
        try:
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
            self.assertTrue(
                74 <= b1._rings[f"pool_{PoolName.INDEXER}"].max_segments <= 80
            )
            self.assertTrue(
                20 <= b1._rings[f"pool_{PoolName.DRAFT}"].max_segments <= 26
            )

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
                    PoolTransfer(
                        name=PoolName.INDEXER, keys=keys, host_indices=host_idx
                    ),
                    PoolTransfer(
                        name=PoolName.DRAFT, keys=keys, host_indices=host_idx
                    ),
                ]
            )
            self.assertTrue(
                all(res_v2[PoolName.INDEXER]) and all(res_v2[PoolName.DRAFT])
            )
        finally:
            b1.close()

        b2 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=4
            )
        )
        try:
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
                    PoolTransfer(
                        name=PoolName.INDEXER, keys=keys, host_indices=host_idx
                    ),
                    PoolTransfer(
                        name=PoolName.DRAFT, keys=keys, host_indices=host_idx
                    ),
                ]
            )
            self.assertTrue(all(g2[PoolName.INDEXER]) and all(g2[PoolName.DRAFT]))
            self.assertTrue(torch.equal(kv_pool_2.kv_buffer[:n_pages], gt_kv))
            self.assertTrue(torch.equal(idx_pool_2.kv_buffer[:n_pages], gt_idx))
            self.assertTrue(torch.equal(dft_pool_2.kv_buffer[:n_pages], gt_dft))

            # 4. SIGKILL crash simulation + FIFO wrap WAL replay + corrupt tail tolerance
            kv_ring = b2._rings["kv"]
            with kv_ring._lock:
                kv_ring.max_segments = 2
                for dropped in kv_ring._segments[2:]:
                    kv_ring._close_segment_locked(dropped, unlink=False)
                kv_ring._segments = kv_ring._segments[:2]
                kv_ring._cur_seg_idx = 0
            extra_keys = [f"crash_key_{i:04d}" for i in range(8)]
            gt_extra = torch.randint(
                0, 255, kv_pool_2.kv_buffer[:8].shape, dtype=torch.uint8
            )
            kv_pool_2.kv_buffer[:8].copy_(gt_extra)
            self.assertTrue(
                all(
                    b2.batch_set_v1(
                        extra_keys, torch.arange(8 * 128, dtype=torch.int64)
                    )
                )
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
        finally:
            b2.close()

        b3 = HiCacheNixlSegment(
            self._real_cfg(
                jbod_dirs, max_cap_gb=1.0, seg_mb=4, persist=True, prealloc=2
            )
        )
        try:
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
        finally:
            b3.close()


if __name__ == "__main__":
    unittest.main()
