# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""HiCacheNixlSegment: Pre-allocated segment-ring local NVMe storage backend
for SGLang HiCache using NIXL POSIX io_uring/libaio + O_DIRECT."""

from __future__ import annotations

import logging
import resource
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.observability.metrics_collector import StorageMetrics
from sglang.srt.utils.aiter import pin_aiter_hip_runtime

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host import HostKVCache

from .config import (
    HiCacheNixlSegmentConfig,
    _HybridPoolCtx,
    _align_up,
    _coalesce_parts,
    _coalesce_xfer_descs,
    _probe_bounce_spec,
    _probe_pool_page_bytes,
    _storage_tp_rank,
)
from .segment_ring import _RingCapacityShrunkError, _SegmentRing

try:
    from nixl._api import nixl_agent, nixl_agent_config

    try:
        from nixl._api import nixl_thread_sync_t
    except ImportError:
        nixl_thread_sync_t = None
    _NIXL_IMPORT_ERROR: Optional[Exception] = None
except ImportError as e:
    nixl_agent = None  # type: ignore[assignment]
    nixl_agent_config = None  # type: ignore[assignment]
    nixl_thread_sync_t = None  # type: ignore[assignment]
    _NIXL_IMPORT_ERROR = e

logger = logging.getLogger(__name__)


class HiCacheNixlSegment(HiCacheStorage):
    """Pre-allocated segment-ring HiCache storage backend via NIXL POSIX
    io_uring/libaio + O_DIRECT."""

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        kwargs: Optional[dict] = None,
    ):
        self.storage_config = storage_config
        extra = storage_config.extra_config or {}
        kw = kwargs or {}
        self.cfg = HiCacheNixlSegmentConfig.from_extra_config(extra, storage_config)

        self.tp_rank = storage_config.tp_rank
        self.tp_size = storage_config.tp_size
        self.is_mla_model = storage_config.is_mla_model
        self.is_rank_replicated = storage_config.is_rank_replicated
        self.is_storage_writer = storage_config.is_storage_writer
        self._storage_tp_rank = _storage_tp_rank(storage_config)
        # For rank-replicated MLA models (with TP>1), SGLang writes only on the
        # writer rank and reads from all TP ranks. All ranks in the replicated
        # group share the writer's segment ring via lock-free WAL tailing.
        self._shared_replicated = self.is_rank_replicated and (
            self.tp_size > 1 or not self.is_storage_writer
        )
        self.backup_skip = not self.is_storage_writer
        self.is_zero_copy = False
        self.registered_pools: Dict[Any, HostKVCache] = {}

        # Expose flat config attributes for compatibility & introspection
        self.rank_dirs = self.cfg.rank_dirs
        self.rank_dir = self.rank_dirs[0]
        self.align_bytes = self.cfg.align_bytes
        self.segment_bytes = self.cfg.segment_bytes
        self.max_capacity_bytes = self.cfg.max_capacity_bytes
        self.prealloc_segments = self.cfg.prealloc_segments
        self.persist_index = self.cfg.persist_index
        self.clear_on_close = self.cfg.clear_on_close
        self.use_uring = self.cfg.use_uring
        self.use_direct_io = self.cfg.use_direct_io
        self.needs_page_alignment = self.use_direct_io

        self._agent_factory: Optional[Callable[[str], Any]] = kw.get(
            "nixl_agent_factory"
        )

        # StorageMetrics telemetry (aligned with upstream HiCacheNixl.get_stats)
        self._enable_storage_metrics = bool(storage_config.enable_storage_metrics)
        self._stats_lock = threading.Lock()
        self._prefetch_pgs: List[int] = []
        self._backup_pgs: List[int] = []
        self._prefetch_bandwidth: List[float] = []
        self._backup_bandwidth: List[float] = []

        # Check RLIMIT_NOFILE early against expected total segment FDs
        self._check_fd_budget(
            max(
                self.cfg.min_nvme_segments,
                self.max_capacity_bytes // self.segment_bytes,
            )
        )

        # Separate NIXL agents for read vs write -> zero mutex contention between
        # prefetch_io and backup threads.
        self._read_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._kv_bounce_set_lock = threading.Lock()
        self._kv_bounce_get_lock = threading.Lock()
        self._read_agent = self._make_agent(
            f"seg_r{self.tp_rank}_{uuid.uuid4().hex[:8]}"
        )
        self._write_agent = self._make_agent(
            f"seg_w{self.tp_rank}_{uuid.uuid4().hex[:8]}"
        )

        self._host_read_regs: List[Any] = []
        self._host_write_regs: List[Any] = []
        self._bounce_set: Optional[torch.Tensor] = None
        self._bounce_get: Optional[torch.Tensor] = None
        self._bounce_page_bytes: int = 0
        self._bounce_raw_bytes: int = 0
        self._bounce_dtype: torch.dtype = torch.uint8
        self._logical_anchor: bool = False
        self._hybrid_pool_ctx: Dict[Any, _HybridPoolCtx] = {}
        self._rings: Dict[str, _SegmentRing] = {}
        self._ring_page_bytes: Dict[str, int] = {}
        self._rings_lock = threading.Lock()

        logger.info(
            "HiCacheNixlSegment rank=%d (writer=%s shared_mla=%s) dirs=%s seg=%dMiB "
            "nvme_max=%.1fGiB persist=%s wal_crc=%s fsync=%s uring=%s O_DIRECT=%s",
            self.tp_rank,
            self.is_storage_writer,
            self._shared_replicated,
            self.rank_dirs,
            self.segment_bytes // (1024 * 1024),
            self.max_capacity_bytes / (1024**3),
            self.persist_index,
            self.cfg.wal_checksum,
            self.cfg.wal_fsync,
            self.use_uring,
            self.use_direct_io,
        )

    def _record_prefetch_stats(
        self, num_pages: int, total_bytes: int, elapsed_s: float
    ) -> None:
        if not self._enable_storage_metrics or num_pages <= 0:
            return
        bw_gb_s = (total_bytes / (1e9 * elapsed_s)) if elapsed_s > 0.0 else 0.0
        with self._stats_lock:
            self._prefetch_pgs.append(num_pages)
            self._prefetch_bandwidth.append(bw_gb_s)

    def _record_backup_stats(
        self, num_pages: int, total_bytes: int, elapsed_s: float
    ) -> None:
        if not self._enable_storage_metrics or num_pages <= 0:
            return
        bw_gb_s = (total_bytes / (1e9 * elapsed_s)) if elapsed_s > 0.0 else 0.0
        with self._stats_lock:
            self._backup_pgs.append(num_pages)
            self._backup_bandwidth.append(bw_gb_s)

    def get_stats(self) -> StorageMetrics:
        """Drain and return accumulated prefetch/backup page and bandwidth metrics."""
        with self._stats_lock:
            prefetch_pgs, self._prefetch_pgs = self._prefetch_pgs, []
            backup_pgs, self._backup_pgs = self._backup_pgs, []
            prefetch_bandwidth, self._prefetch_bandwidth = self._prefetch_bandwidth, []
            backup_bandwidth, self._backup_bandwidth = self._backup_bandwidth, []
        storage_metrics = StorageMetrics()
        storage_metrics.prefetch_pgs.extend(prefetch_pgs)
        storage_metrics.backup_pgs.extend(backup_pgs)
        storage_metrics.prefetch_bandwidth.extend(prefetch_bandwidth)
        storage_metrics.backup_bandwidth.extend(backup_bandwidth)
        return storage_metrics

    def _ring_extra_meta(self) -> Dict[str, Any]:
        return {
            "model_name": self.storage_config.model_name,
            "tp_rank": self._storage_tp_rank,
            "tp_size": self.storage_config.tp_size,
            "pp_rank": self.storage_config.pp_rank,
            "pp_size": self.storage_config.pp_size,
            "dp_rank": self.storage_config.dp_rank,
            "attn_cp_rank": self.storage_config.attn_cp_rank,
            "is_mla_model": bool(self.storage_config.is_mla_model),
            "kv_cache_dtype": self.cfg.kv_cache_dtype,
            "metadata_fingerprint": self.cfg.metadata_fingerprint,
        }

    def _check_fd_budget(self, expected_segments: int) -> None:
        try:
            soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        except Exception:
            return
        if soft <= 0 or soft == resource.RLIM_INFINITY:
            return
        budget = int(soft * self.cfg.max_open_fds_safety_ratio)
        if expected_segments > budget:
            rec_seg_mb = max(
                1,
                int((self.max_capacity_bytes // max(1, budget)) // (1024 * 1024)) + 1,
            )
            msg = (
                f"HiCacheNixlSegment rank={self.tp_rank}: max_capacity_gb with "
                f"segment_size_mb={self.segment_bytes // (1024 * 1024)} may open up to "
                f"{expected_segments} segment FDs, exceeding safe budget {budget} "
                f"(RLIMIT_NOFILE soft={soft}). Raise `ulimit -n` or set "
                f"segment_size_mb >= {rec_seg_mb}."
            )
            if self.cfg.strict_fd_check:
                raise RuntimeError(msg)
            logger.warning(msg)

    def _resolve_nixl_sync_mode(self) -> Any:
        if nixl_thread_sync_t is None:
            return None
        mapping = {
            "rw": nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
            "strict": nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT,
            "none": nixl_thread_sync_t.NIXL_THREAD_SYNC_NONE,
        }
        return mapping.get(self.cfg.nixl_sync_mode)

    def _make_agent(self, name: str) -> Any:
        if self._agent_factory is not None:
            return self._agent_factory(name)
        if nixl_agent is None or nixl_agent_config is None:
            raise ImportError(
                "Please install NIXL by following the instructions at "
                "https://github.com/ai-dynamo/nixl/blob/main/README.md "
                "to use HiCacheNixlSegment storage backend."
            ) from _NIXL_IMPORT_ERROR

        sync_mode = self._resolve_nixl_sync_mode()
        cfg_kwargs: Dict[str, Any] = {"backends": []}
        if sync_mode is not None:
            cfg_kwargs["sync_mode"] = sync_mode
        try:
            agent_cfg = nixl_agent_config(**cfg_kwargs)
        except TypeError:
            agent_cfg = nixl_agent_config(backends=[])

        pin_aiter_hip_runtime()
        ag = nixl_agent(name, agent_cfg)

        candidates: List[Tuple[str, Dict[str, str]]] = (
            [
                ("io_uring", {"use_uring": "true", "use_aio": "false"}),
                ("libaio", {"use_aio": "true", "use_uring": "false"}),
                ("posix_default", {}),
            ]
            if self.use_uring
            else [
                ("libaio", {"use_aio": "true", "use_uring": "false"}),
                ("posix_default", {}),
            ]
        )
        if not self.cfg.allow_io_backend_fallback:
            candidates = candidates[:1]

        last_err: Optional[Exception] = None
        for idx, (label, params) in enumerate(candidates):
            try:
                ag.create_backend("POSIX", params)
                if idx > 0:
                    logger.warning(
                        "HiCacheNixlSegment: POSIX %s unavailable (%s); fell back to %s.",
                        candidates[0][0],
                        last_err,
                        label,
                    )
                    if label != "io_uring":
                        self.use_uring = False
                return ag
            except Exception as e:
                last_err = e
        raise RuntimeError(
            f"HiCacheNixlSegment: failed to initialize NIXL POSIX backend: {last_err}"
        ) from last_err

    def _register_host_region(self, addr: int, size: int, label: str) -> None:
        with self._read_lock:
            self._host_read_regs.append(
                self._read_agent.register_memory([(addr, size, 0, "")], "DRAM")
            )
        with self._write_lock:
            self._host_write_regs.append(
                self._write_agent.register_memory([(addr, size, 0, "")], "DRAM")
            )
        logger.debug("HiCacheNixlSegment: registered DRAM %s (%d bytes)", label, size)

    def _rebalance_ring_capacities_locked(self) -> None:
        """Proportionally size every registered ring's NVMe capacity by its
        exact page byte weight so multi-pool rings wrap in lockstep."""
        if not self._rings:
            return
        total_weight = sum(
            max(self.align_bytes, self._ring_page_bytes.get(n, self.align_bytes))
            for n in self._rings
        )
        nvme_summary = {}
        total_nvme_segs = 0
        for name, ring in self._rings.items():
            w = max(self.align_bytes, self._ring_page_bytes.get(name, self.align_bytes))
            frac = (
                (w / float(total_weight))
                if total_weight > 0
                else (1.0 / float(len(self._rings)))
            )
            cap = max(
                self.cfg.min_nvme_segments * self.segment_bytes,
                int(self.max_capacity_bytes * frac),
            )
            ring.set_max_bytes(cap)
            total_nvme_segs += ring.max_segments
            nvme_summary[name] = (round(frac * 100.0, 1), ring.max_segments)
        self._check_fd_budget(total_nvme_segs)
        logger.info(
            "HiCacheNixlSegment rank=%d auto-balanced capacities: nvme=%s",
            self.tp_rank,
            nvme_summary,
        )

    def _is_tp_sharded_pool(self, pool_name) -> bool:
        """Return True for sidecar pools that are TP-sharded even on MLA models."""
        return pool_name == PoolName.MAMBA

    def _pool_ring_name(self, pool_name) -> str:
        if self._shared_replicated and self._is_tp_sharded_pool(pool_name):
            return f"pool_{str(pool_name)}_tp{self.tp_rank}"
        return f"pool_{str(pool_name)}"

    def _get_ring(
        self,
        ring_name: str,
        page_bytes: Optional[int] = None,
        prealloc_override: Optional[int] = None,
        *,
        rank_private: bool = False,
    ) -> _SegmentRing:
        ring = self._rings.get(ring_name)
        if ring is not None:
            return ring
        with self._rings_lock:
            ring = self._rings.get(ring_name)
            if ring is None:
                pbytes = _align_up(page_bytes or self.align_bytes, self.align_bytes)
                self._ring_page_bytes[ring_name] = pbytes
                ring = _SegmentRing(
                    ring_name=ring_name,
                    rank_dirs=self.rank_dirs,
                    segment_bytes=self.segment_bytes,
                    max_bytes=self.max_capacity_bytes,
                    page_bytes=pbytes,
                    use_direct_io=self.use_direct_io,
                    persist_index=self.persist_index,
                    clear_on_close=self.clear_on_close,
                    read_agent=self._read_agent,
                    write_agent=self._write_agent,
                    read_reg_lock=self._read_lock,
                    write_reg_lock=self._write_lock,
                    align_bytes=self.align_bytes,
                    min_segments=self.cfg.min_nvme_segments,
                    allow_direct_io_fallback=self.cfg.allow_direct_io_fallback,
                    wal_buffer_bytes=self.cfg.wal_buffer_bytes,
                    wal_compact_bytes=self.cfg.wal_compact_bytes,
                    wal_compact_wraps=self.cfg.wal_compact_wraps,
                    wal_checksum=self.cfg.wal_checksum,
                    wal_fsync=self.cfg.wal_fsync,
                    wait_timeout_s=self.cfg.wait_timeout_s,
                    extra_meta=self._ring_extra_meta(),
                    publish_wal=(
                        False
                        if rank_private
                        else (self._shared_replicated and self.is_storage_writer)
                    ),
                    read_only=(False if rank_private else (not self.is_storage_writer)),
                )
                self._rings[ring_name] = ring
                self._rebalance_ring_capacities_locked()
                n_prealloc = (
                    self.prealloc_segments
                    if prealloc_override is None
                    else prealloc_override
                )
                ring.prealloc(n_prealloc)
        return ring

    def register_mem_pool_host(self, mem_pool_host: HostKVCache) -> None:
        super().register_mem_pool_host(mem_pool_host)
        self._logical_anchor = False
        self.is_zero_copy = mem_pool_host.layout in ["page_first", "page_first_direct"]
        kv = mem_pool_host.kv_buffer
        if kv is None:
            # Hybrid multi-pool models may register a LogicalHostPool as the
            # PoolName.KV anchor: it owns no KV tensor, while component pools
            # carry the physical bytes through v2 APIs. Store small aligned
            # marker records in the "kv" ring so batch_exists_v2 and restart
            # WAL/snapshots work identically to physical KV pools.
            self.is_zero_copy = False
            self._logical_anchor = True
            marker_bytes = self.align_bytes
            bsz = self.cfg.bounce_batch_size
            self._bounce_page_bytes = marker_bytes
            self._bounce_raw_bytes = marker_bytes
            self._bounce_dtype = torch.uint8
            self._bounce_set = alloc_mmap((bsz, marker_bytes), torch.uint8)
            self._bounce_set.fill_(1)
            self._bounce_get = alloc_mmap((bsz, marker_bytes), torch.uint8)
            self._register_host_region(
                self._bounce_set.data_ptr(),
                self._bounce_set.numel(),
                "logical_anchor_set",
            )
            self._register_host_region(
                self._bounce_get.data_ptr(),
                self._bounce_get.numel(),
                "logical_anchor_get",
            )
            self._get_ring(
                "kv",
                page_bytes=marker_bytes,
                prealloc_override=min(2, self.prealloc_segments),
            )
            logger.info(
                "HiCacheNixlSegment: registered logical anchor pool layout=%s marker_bytes=%d",
                mem_pool_host.layout,
                marker_bytes,
            )
            return

        if self.needs_page_alignment and self.is_zero_copy:
            if not mem_pool_host.is_stride_page_aligned(self.align_bytes):
                logger.warning(
                    "HiCacheNixlSegment: kv_buffer not %dB page-aligned; falling back to bounce.",
                    self.align_bytes,
                )
                self.is_zero_copy = False

        if self.is_zero_copy:
            page_bytes = _probe_pool_page_bytes(mem_pool_host, self.align_bytes)
            self._register_host_region(
                kv.data_ptr(), kv.numel() * kv.element_size(), "kv_buffer"
            )
        else:
            page_bytes, raw_bytes, sample_dtype = _probe_bounce_spec(
                mem_pool_host, self.align_bytes
            )
            self._bounce_page_bytes = page_bytes
            self._bounce_raw_bytes = raw_bytes
            self._bounce_dtype = sample_dtype
            bsz = self.cfg.bounce_batch_size
            self._bounce_set = alloc_mmap((bsz, self._bounce_page_bytes), torch.uint8)
            self._bounce_get = alloc_mmap((bsz, self._bounce_page_bytes), torch.uint8)
            self._register_host_region(
                self._bounce_set.data_ptr(), self._bounce_set.numel(), "kv_bounce_set"
            )
            self._register_host_region(
                self._bounce_get.data_ptr(), self._bounce_get.numel(), "kv_bounce_get"
            )

        self._get_ring("kv", page_bytes=page_bytes)
        logger.info(
            "HiCacheNixlSegment: registered KV pool layout=%s zero_copy=%s page_bytes=%d",
            mem_pool_host.layout,
            self.is_zero_copy,
            page_bytes,
        )

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name) -> None:
        if host_pool_name == PoolName.KV:
            return
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

        hybrid_bufs = None
        if not self.needs_page_alignment or host_pool.is_stride_page_aligned(
            self.align_bytes
        ):
            try:
                bufs = host_pool.get_hybrid_pool_buffer()
                if bufs:
                    host_pool.get_page_buffer_meta(
                        torch.arange(int(host_pool.page_size), dtype=torch.int64)
                    )
                    hybrid_bufs = bufs
            except (AttributeError, NotImplementedError):
                hybrid_bufs = None
        is_zero_copy = hybrid_bufs is not None
        if is_zero_copy:
            page_bytes = _probe_pool_page_bytes(host_pool, self.align_bytes)
            for i, buf in enumerate(hybrid_bufs):
                self._register_host_region(
                    buf.data_ptr(),
                    buf.numel() * buf.element_size(),
                    f"{host_pool_name}_buf_{i}",
                )
            self._hybrid_pool_ctx[host_pool_name] = _HybridPoolCtx(
                host_pool=host_pool, is_zero_copy=True, page_bytes=page_bytes
            )
        else:
            page_bytes, raw_bytes, sample_dtype = _probe_bounce_spec(
                host_pool, self.align_bytes
            )
            bsz = self.cfg.bounce_batch_size
            bset = alloc_mmap((bsz, page_bytes), torch.uint8)
            bget = alloc_mmap((bsz, page_bytes), torch.uint8)
            self._register_host_region(
                bset.data_ptr(), bset.numel(), f"{host_pool_name}_bset"
            )
            self._register_host_region(
                bget.data_ptr(), bget.numel(), f"{host_pool_name}_bget"
            )
            self._hybrid_pool_ctx[host_pool_name] = _HybridPoolCtx(
                host_pool=host_pool,
                is_zero_copy=False,
                page_bytes=page_bytes,
                bounce_set=bset,
                bounce_get=bget,
                bounce_page_bytes=page_bytes,
                bounce_raw_bytes=raw_bytes,
                bounce_dtype=sample_dtype,
            )

        self._get_ring(
            self._pool_ring_name(host_pool_name),
            page_bytes=page_bytes,
            rank_private=self._is_tp_sharded_pool(host_pool_name),
        )
        logger.info(
            "HiCacheNixlSegment: registered sidecar pool %s zero_copy=%s page_bytes=%d",
            host_pool_name,
            is_zero_copy,
            page_bytes,
        )

    def _run_nixl_xfer(
        self,
        direction: str,
        mem_descs: List[Tuple[int, int, int]],
        file_descs: List[Tuple[int, int, int]],
    ) -> bool:
        if not mem_descs:
            return True
        mem_descs, file_descs = _coalesce_xfer_descs(
            mem_descs, file_descs, max_io_bytes=self.cfg.max_io_bytes
        )
        if direction == "READ":
            ag = self._read_agent
            lock = self._read_lock
        else:
            ag = self._write_agent
            lock = self._write_lock

        yield_after = self.cfg.poll_yield_after_iters
        sleep_s = self.cfg.poll_sleep_us / 1_000_000.0

        with lock:
            h = ag.initialize_xfer(
                direction,
                ag.get_xfer_descs(mem_descs, "DRAM"),
                ag.get_xfer_descs(file_descs, "FILE"),
                ag.name,
            )
            if not h:
                logger.error(
                    "HiCacheNixlSegment: initialize_xfer(%s) failed", direction
                )
                return False
            try:
                st = ag.transfer(h)
                polls = 0
                while st == "PROC":
                    polls += 1
                    if sleep_s > 0.0 and polls > yield_after:
                        time.sleep(sleep_s)
                    st = ag.check_xfer_state(h)
                if st == "ERR":
                    logger.error(
                        "HiCacheNixlSegment: transfer(%s) returned ERR", direction
                    )
                    return False
                return True
            finally:
                ag.release_xfer_handle(h)

    # ------------------------------------------------------------------
    # Existence queries: O(1) per page in-memory hash lookups (0 syscalls)
    # ------------------------------------------------------------------
    def _exists_prefix_ring(self, ring_name: str, keys: List[str]) -> int:
        return self._get_ring(ring_name).exists_prefix(keys)

    def _exists_flags_ring(self, ring_name: str, keys: List[str]) -> List[bool]:
        return self._get_ring(ring_name).exists_flags(keys)

    def exists(self, key: str) -> bool:
        return self._exists_prefix_ring("kv", [key]) == 1

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        if not keys:
            return 0
        return self._exists_prefix_ring("kv", keys)

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        if not keys:
            return PoolTransferResult(0, {}, [])

        if self._logical_anchor and pool_transfers:
            # Logical anchor owns no physical KV bytes; usable prefix is governed
            # by the required sidecar pools (matching MooncakeStore semantics).
            kv_pages = len(keys)
        else:
            kv_pages = self.batch_exists(keys, extra_info)

        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))
        if not restorable:
            return PoolTransferResult(0, hit_count, [])

        ring_flags_cache: Dict[str, List[bool]] = {}

        for transfer in pool_transfers or []:
            if not restorable:
                break
            if transfer.name not in self._hybrid_pool_ctx:
                restorable = []
                break
            rname = self._pool_ring_name(transfer.name)
            self._get_ring(
                rname, rank_private=self._is_tp_sharded_pool(transfer.name)
            )
            flags = ring_flags_cache.get(rname)
            if flags is None:
                flags = self._exists_flags_ring(rname, keys[:kv_pages])
                ring_flags_cache[rname] = flags

            boundary = 0
            pool_restorable: List[int] = []
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                try:
                    boundary = flags.index(False)
                except ValueError:
                    boundary = kv_pages
                pool_restorable = list(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                block = max(1, int(transfer.block_pages or 1))
                complete = 0
                for idx in range(block - 1, kv_pages, block):
                    if not flags[idx]:
                        break
                    complete += 1
                boundary = complete * block
                pool_restorable = list(range(block, boundary + 1, block))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(1, kv_pages + 1):
                    if all(
                        flags[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        pool_restorable.append(prefix_len)
                boundary = pool_restorable[-1] if pool_restorable else 0
            else:
                raise ValueError(
                    f"Unsupported pool hit policy: {transfer.hit_policy}"
                )

            if boundary:
                hit_count[transfer.name] = boundary
            pool_restorable_set = set(pool_restorable)
            restorable = [p for p in restorable if p in pool_restorable_set]

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(final_pages, hit_count, restorable)

    # ------------------------------------------------------------------
    # Primary KV v1 path (zero-copy + thread-safe chunked bounce fallback)
    # ------------------------------------------------------------------
    def _extract_kv_page_parts(
        self, page_num: int, host_indices: torch.Tensor
    ) -> List[List[Tuple[int, int]]]:
        """Return per-page list of (ptr, size) slices for primary KV."""
        ptr_list, size_list = self.mem_pool_host.get_page_buffer_meta(host_indices)
        if page_num <= 0 or len(ptr_list) == 0 or len(ptr_list) % page_num != 0:
            raise ValueError(
                f"HiCacheNixlSegment: KV metadata mismatch pages={page_num} ptrs={len(ptr_list)}"
            )
        mult = len(ptr_list) // page_num
        pages: List[List[Tuple[int, int]]] = []
        if mult == 1:
            for i in range(page_num):
                pages.append([(ptr_list[i], size_list[i])])
        else:
            for i in range(page_num):
                base = i * mult
                pages.append(
                    _coalesce_parts(
                        [(ptr_list[base + m], size_list[base + m]) for m in range(mult)]
                    )
                )
        return pages

    def _batch_set_v1_chunk(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        ring: _SegmentRing,
    ) -> List[bool]:
        t0 = time.perf_counter()
        page_size = self.mem_pool_host.page_size
        page_num = len(keys)
        if self.is_zero_copy:
            page_parts = self._extract_kv_page_parts(page_num, host_indices)
        elif self._logical_anchor:
            page_parts = [
                [(self._bounce_set[i].data_ptr(), self._bounce_page_bytes)]
                for i in range(page_num)
            ]
        else:
            page_parts = []
            for i in range(page_num):
                src = self.mem_pool_host.get_data_page(
                    host_indices[i * page_size], flat=True
                )
                raw = src.contiguous().view(torch.uint8)
                self._bounce_set[i, : raw.numel()].copy_(raw)
                page_parts.append(
                    [(self._bounce_set[i].data_ptr(), self._bounce_page_bytes)]
                )

        part_sizes = [tuple(sz for _, sz in parts) for parts in page_parts]
        _, reservations = ring.reserve_write_slots(keys, part_sizes)
        if not reservations:
            return [True] * page_num

        mem_descs: List[Tuple[int, int, int]] = []
        file_descs: List[Tuple[int, int, int]] = []
        total_bytes = 0
        for idx, _, _, fd, off, _, _ in reservations:
            cur_off = off
            for ptr, sz in page_parts[idx]:
                mem_descs.append((ptr, sz, 0))
                file_descs.append((cur_off, sz, fd))
                cur_off += sz
                total_bytes += sz

        try:
            ok = self._run_nixl_xfer("WRITE", mem_descs, file_descs)
        except Exception:
            ring.abort_writes(reservations)
            raise
        if ok:
            ring.commit_writes(reservations)
            self._record_backup_stats(
                len(reservations), total_bytes, time.perf_counter() - t0
            )
            return [True] * page_num
        ring.abort_writes(reservations)
        return [False] * page_num

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        if not self.is_storage_writer:
            return [True] * len(keys)
        page_size = self.mem_pool_host.page_size
        page_num = len(host_indices) // page_size
        if page_num != len(keys):
            return [False] * len(keys)

        ring = self._get_ring("kv")

        if self.is_zero_copy:
            out_zc: List[bool] = []
            start = 0
            while start < page_num:
                safe_step = ring.max_batch_pages(ring.page_bytes)
                end = min(start + safe_step, page_num)
                try:
                    out_zc.extend(
                        self._batch_set_v1_chunk(
                            keys[start:end],
                            host_indices[start * page_size : end * page_size],
                            ring,
                        )
                    )
                except _RingCapacityShrunkError:
                    continue
                start = end
            return out_zc

        # Bounce-buffer path: chunk to min(bounce_batch_size, safe_step) under lock
        out: List[bool] = []
        with self._kv_bounce_set_lock:
            start = 0
            while start < page_num:
                step = min(
                    self.cfg.bounce_batch_size,
                    ring.max_batch_pages(ring.page_bytes),
                )
                end = min(start + step, page_num)
                try:
                    out.extend(
                        self._batch_set_v1_chunk(
                            keys[start:end],
                            host_indices[start * page_size : end * page_size],
                            ring,
                        )
                    )
                except _RingCapacityShrunkError:
                    continue
                start = end
        return out

    def _batch_get_v1_chunk(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        ring: _SegmentRing,
    ) -> List[bool]:
        t0 = time.perf_counter()
        page_size = self.mem_pool_host.page_size
        page_num = len(keys)
        if self.is_zero_copy:
            page_parts = self._extract_kv_page_parts(page_num, host_indices)
        else:
            page_parts = [
                [(self._bounce_get[i].data_ptr(), self._bounce_page_bytes)]
                for i in range(page_num)
            ]

        locations, pinned, nvme_gens = ring.pin_reads_with_gens(keys)
        try:
            mem_descs: List[Tuple[int, int, int]] = []
            file_descs: List[Tuple[int, int, int]] = []
            hit_mask = [False] * page_num
            total_bytes = 0
            for i, loc in enumerate(locations):
                if loc is None:
                    continue
                _, fd, off, stored_sizes = loc
                parts = page_parts[i]
                if len(parts) != len(stored_sizes):
                    continue
                cur_off = off
                for (ptr, _), ssz in zip(parts, stored_sizes):
                    mem_descs.append((ptr, ssz, 0))
                    file_descs.append((cur_off, ssz, fd))
                    cur_off += ssz
                    total_bytes += ssz
                hit_mask[i] = True

            if not mem_descs:
                return [False] * page_num
            ok = self._run_nixl_xfer("READ", mem_descs, file_descs)
            if ok and not self.is_storage_writer and nvme_gens:
                ok = ring.verify_generations(nvme_gens)
            if not ok:
                return [False] * page_num

            hits = sum(1 for h in hit_mask if h)
            self._record_prefetch_stats(hits, total_bytes, time.perf_counter() - t0)

            if not self.is_zero_copy and not self._logical_anchor:
                for i, hit in enumerate(hit_mask):
                    if hit:
                        self.mem_pool_host.set_from_flat_data_page(
                            host_indices[i * page_size],
                            self._bounce_get[i, : self._bounce_raw_bytes].view(
                                self._bounce_dtype
                            ),
                        )
            return hit_mask
        finally:
            ring.unpin_reads(pinned)

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        page_size = self.mem_pool_host.page_size
        page_num = len(host_indices) // page_size
        if page_num != len(keys):
            return [False] * len(keys)

        if self._logical_anchor:
            # Pure-logical anchor has no physical KV bytes to copy back;
            # returning O(1) ring membership avoids wasted NVMe reads.
            return self._exists_flags_ring("kv", keys)

        ring = self._get_ring("kv")

        if self.is_zero_copy:
            return self._batch_get_v1_chunk(keys, host_indices, ring)

        step = self.cfg.bounce_batch_size
        out: List[bool] = []
        with self._kv_bounce_get_lock:
            for start in range(0, page_num, step):
                end = min(start + step, page_num)
                out.extend(
                    self._batch_get_v1_chunk(
                        keys[start:end],
                        host_indices[start * page_size : end * page_size],
                        ring,
                    )
                )
        return out

    # ------------------------------------------------------------------
    # Sidecar v2 fused path (zero-copy + thread-safe bounce fallback)
    # ------------------------------------------------------------------
    def _extract_sidecar_parts(
        self, transfer: PoolTransfer, ctx: _HybridPoolCtx
    ) -> List[List[Tuple[int, int]]]:
        keys = transfer.keys or []
        page_num = len(keys)
        ptr_list, size_list = ctx.host_pool.get_page_buffer_meta(transfer.host_indices)
        if page_num <= 0 or len(ptr_list) == 0 or len(ptr_list) % page_num != 0:
            raise ValueError(
                f"HiCacheNixlSegment: sidecar pool {transfer.name} metadata mismatch "
                f"pages={page_num} ptrs={len(ptr_list)}"
            )
        mult = len(ptr_list) // page_num
        pages: List[List[Tuple[int, int]]] = []
        for i in range(page_num):
            base = i * mult
            pages.append(
                _coalesce_parts(
                    [(ptr_list[base + m], size_list[base + m]) for m in range(mult)]
                )
            )
        return pages

    def _acquire_bounce_locks(
        self, ctxs: List[_HybridPoolCtx], *, for_write: bool
    ) -> List[threading.Lock]:
        """Acquire directional bounce locks in deterministic order to avoid deadlock."""
        seen = set()
        locks: List[threading.Lock] = []
        for ctx in sorted(ctxs, key=id):
            if not ctx.is_zero_copy and id(ctx) not in seen:
                seen.add(id(ctx))
                lk = ctx.bounce_set_lock if for_write else ctx.bounce_get_lock
                lk.acquire()
                locks.append(lk)
        return locks

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> Dict[str, List[bool]]:
        results: Dict[str, List[bool]] = {}
        prepared: List[
            Tuple[
                PoolTransfer,
                _HybridPoolCtx,
                _SegmentRing,
                Optional[List[List[Tuple[int, int]]]],
            ]
        ] = []
        for transfer in transfers:
            keys = transfer.keys or []
            rank_private = self._is_tp_sharded_pool(transfer.name)
            if not self.is_storage_writer and not rank_private:
                results[transfer.name] = [True] * len(keys)
                continue
            ctx = self._hybrid_pool_ctx.get(transfer.name)
            if ctx is None or not keys or transfer.host_indices is None:
                results[transfer.name] = [False] * len(keys)
                continue
            ps = int(ctx.host_pool.page_size)
            expected_indices = len(keys) * ps
            if transfer.host_indices.numel() != expected_indices:
                logger.error(
                    "HiCacheNixlSegment: batch_set_v2 pool %s indices mismatch: expected %d, got %d",
                    transfer.name,
                    expected_indices,
                    transfer.host_indices.numel(),
                )
                results[transfer.name] = [False] * len(keys)
                continue
            rname = self._pool_ring_name(transfer.name)
            ring = self._get_ring(rname, rank_private=rank_private)
            page_parts = (
                self._extract_sidecar_parts(transfer, ctx) if ctx.is_zero_copy else None
            )
            prepared.append((transfer, ctx, ring, page_parts))
            results[transfer.name] = [True] * len(keys)

        if not prepared:
            return results

        max_len = max(len(t.keys or []) for t, _, _, _ in prepared)
        held_locks = self._acquire_bounce_locks(
            [ctx for _, ctx, _, _ in prepared], for_write=True
        )
        t_start = time.perf_counter()
        written_pages = 0
        written_bytes = 0
        try:
            start = 0
            while start < max_len:
                step = self.cfg.bounce_batch_size
                for _, ctx, ring, _ in prepared:
                    step = min(step, ring.max_batch_pages(ctx.page_bytes))
                mem_descs: List[Tuple[int, int, int]] = []
                file_descs: List[Tuple[int, int, int]] = []
                pending_nvme_commits: List[
                    Tuple[_SegmentRing, list, PoolTransfer, int, int]
                ] = []

                try:
                    for transfer, ctx, ring, page_parts in prepared:
                        keys = transfer.keys or []
                        if start >= len(keys):
                            continue
                        end = min(start + step, len(keys))
                        sub_keys = keys[start:end]
                        if ctx.is_zero_copy:
                            sub_parts = page_parts[start:end]
                        else:
                            ps = int(ctx.host_pool.page_size)
                            sub_parts = []
                            for rel_i in range(end - start):
                                src = ctx.host_pool.get_data_page(
                                    transfer.host_indices[(start + rel_i) * ps],
                                    flat=True,
                                )
                                raw = src.contiguous().view(torch.uint8)
                                ctx.bounce_set[rel_i, : raw.numel()].copy_(raw)
                                sub_parts.append(
                                    [
                                        (
                                            ctx.bounce_set[rel_i].data_ptr(),
                                            ctx.bounce_page_bytes,
                                        )
                                    ]
                                )
                        part_sizes = [
                            tuple(sz for _, sz in parts) for parts in sub_parts
                        ]
                        _, reservations = ring.reserve_write_slots(sub_keys, part_sizes)
                        if not reservations:
                            continue
                        for rel_idx, _, _, fd, off, _, _ in reservations:
                            cur_off = off
                            for ptr, sz in sub_parts[rel_idx]:
                                mem_descs.append((ptr, sz, 0))
                                file_descs.append((cur_off, sz, fd))
                                cur_off += sz
                        pending_nvme_commits.append(
                            (ring, reservations, transfer, start, end)
                        )
                except _RingCapacityShrunkError:
                    for ring, reservations, _, _, _ in pending_nvme_commits:
                        ring.abort_writes(reservations)
                    continue
                except Exception:
                    for ring, reservations, _, _, _ in pending_nvme_commits:
                        ring.abort_writes(reservations)
                    raise

                if mem_descs:
                    try:
                        ok = self._run_nixl_xfer("WRITE", mem_descs, file_descs)
                    except Exception:
                        for ring, reservations, _, _, _ in pending_nvme_commits:
                            ring.abort_writes(reservations)
                        raise
                    if ok:
                        for ring, reservations, _, _, _ in pending_nvme_commits:
                            ring.commit_writes(reservations)
                            written_pages += len(reservations)
                        written_bytes += sum(sz for _, sz, _ in mem_descs)
                    else:
                        for ring, reservations, transfer, s, e in pending_nvme_commits:
                            ring.abort_writes(reservations)
                            for i in range(s, e):
                                results[transfer.name][i] = False
                start += step
        finally:
            for lk in held_locks:
                lk.release()

        if written_pages > 0:
            self._record_backup_stats(
                written_pages, written_bytes, time.perf_counter() - t_start
            )
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> Dict[str, List[bool]]:
        results: Dict[str, List[bool]] = {}
        prepared: List[Tuple[PoolTransfer, _HybridPoolCtx, _SegmentRing]] = []
        for transfer in transfers:
            ctx = self._hybrid_pool_ctx.get(transfer.name)
            keys = transfer.keys or []
            if ctx is None or not keys or transfer.host_indices is None:
                results[transfer.name] = [False] * len(keys)
                continue
            ps = int(ctx.host_pool.page_size)
            expected_indices = len(keys) * ps
            if transfer.host_indices.numel() != expected_indices:
                logger.error(
                    "HiCacheNixlSegment: batch_get_v2 pool %s indices mismatch: expected %d, got %d",
                    transfer.name,
                    expected_indices,
                    transfer.host_indices.numel(),
                )
                results[transfer.name] = [False] * len(keys)
                continue
            rname = self._pool_ring_name(transfer.name)
            ring = self._get_ring(
                rname, rank_private=self._is_tp_sharded_pool(transfer.name)
            )
            prepared.append((transfer, ctx, ring))
            results[transfer.name] = [False] * len(keys)

        if not prepared:
            return results

        any_bounce = any(not ctx.is_zero_copy for _, ctx, _ in prepared)
        max_len = max(len(t.keys or []) for t, _, _ in prepared)
        step = self.cfg.bounce_batch_size if any_bounce else max(1, max_len)

        held_locks = self._acquire_bounce_locks(
            [ctx for _, ctx, _ in prepared], for_write=False
        )
        t_start = time.perf_counter()
        read_pages = 0
        read_bytes = 0
        try:
            for start in range(0, max_len, step):
                mem_descs: List[Tuple[int, int, int]] = []
                file_descs: List[Tuple[int, int, int]] = []
                pinned_nvme_all: List[Tuple[_SegmentRing, List[Tuple[int, int]]]] = []
                chunk_masks: List[
                    Tuple[
                        PoolTransfer,
                        _HybridPoolCtx,
                        _SegmentRing,
                        int,
                        List[bool],
                        List[int],
                        List[Tuple[int, int]],
                    ]
                ] = []

                try:
                    for transfer, ctx, ring in prepared:
                        keys = transfer.keys or []
                        if start >= len(keys):
                            continue
                        end = min(start + step, len(keys))
                        sub_keys = keys[start:end]
                        if ctx.is_zero_copy:
                            ps = ctx.host_pool.page_size
                            sub_idx = transfer.host_indices[start * ps : end * ps]
                            sub_transfer = PoolTransfer(
                                name=transfer.name,
                                keys=sub_keys,
                                host_indices=sub_idx,
                            )
                            page_parts = self._extract_sidecar_parts(sub_transfer, ctx)
                        else:
                            page_parts = [
                                [(ctx.bounce_get[i].data_ptr(), ctx.bounce_page_bytes)]
                                for i in range(end - start)
                            ]

                        hmask = [False] * (end - start)
                        nvme_hit_rel_indices: List[int] = []
                        locations, pinned, nvme_gens = ring.pin_reads_with_gens(
                            sub_keys
                        )
                        pinned_nvme_all.append((ring, pinned))
                        for i, loc in enumerate(locations):
                            if loc is None:
                                continue
                            _, fd, off, stored_sizes = loc
                            parts = page_parts[i]
                            if len(parts) != len(stored_sizes):
                                continue
                            cur_off = off
                            for (dst_ptr, _), ssz in zip(parts, stored_sizes):
                                mem_descs.append((dst_ptr, ssz, 0))
                                file_descs.append((cur_off, ssz, fd))
                                cur_off += ssz
                            hmask[i] = True
                            nvme_hit_rel_indices.append(i)

                        chunk_masks.append(
                            (
                                transfer,
                                ctx,
                                ring,
                                start,
                                hmask,
                                nvme_hit_rel_indices,
                                nvme_gens,
                            )
                        )

                    nvme_ok = True
                    if mem_descs:
                        nvme_ok = self._run_nixl_xfer("READ", mem_descs, file_descs)

                    for (
                        transfer,
                        ctx,
                        ring,
                        s,
                        hmask,
                        nvme_rel,
                        nvme_gens,
                    ) in chunk_masks:
                        ring_nvme_ok = nvme_ok
                        if (
                            ring_nvme_ok
                            and ring.read_only
                            and nvme_gens
                            and not ring.verify_generations(nvme_gens)
                        ):
                            ring_nvme_ok = False
                        if not ring_nvme_ok:
                            for rel_i in nvme_rel:
                                hmask[rel_i] = False
                        hits_here = 0
                        for rel_i, hit in enumerate(hmask):
                            if hit:
                                hits_here += 1
                                if not ctx.is_zero_copy:
                                    ps = int(ctx.host_pool.page_size)
                                    ctx.host_pool.set_from_flat_data_page(
                                        transfer.host_indices[(s + rel_i) * ps],
                                        ctx.bounce_get[
                                            rel_i, : ctx.bounce_raw_bytes
                                        ].view(ctx.bounce_dtype),
                                    )
                                results[transfer.name][s + rel_i] = True
                        read_pages += hits_here
                        read_bytes += hits_here * ctx.page_bytes
                finally:
                    for ring, pinned in pinned_nvme_all:
                        ring.unpin_reads(pinned)
        finally:
            for lk in held_locks:
                lk.release()

        if read_pages > 0:
            self._record_prefetch_stats(
                read_pages, read_bytes, time.perf_counter() - t_start
            )
        return results

    def checkpoint(self) -> None:
        """Persist atomic snapshots for all rings."""
        with self._rings_lock:
            for ring in self._rings.values():
                ring.checkpoint()

    # Deprecated v0 methods (not used when zero-copy v1/v2 dispatch is active)
    def get(self, key: str, target_location=None, target_sizes=None):
        raise NotImplementedError("Use batch_get_v1")

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        raise NotImplementedError("Use batch_get_v1")

    def set(
        self, key: str, value=None, target_location=None, target_sizes=None
    ) -> bool:
        raise NotImplementedError("Use batch_set_v1")

    def batch_set(
        self, keys, values=None, target_locations=None, target_sizes=None
    ) -> bool:
        raise NotImplementedError("Use batch_set_v1")

    def clear(self) -> None:
        """Clear all ring entries and truncate persisted WAL/snapshots."""
        with self._rings_lock:
            for ring in self._rings.values():
                ring.clear()

    def close(self) -> None:
        with self._rings_lock:
            for ring in self._rings.values():
                ring.close()
            self._rings.clear()
        with self._read_lock:
            for reg in self._host_read_regs:
                try:
                    self._read_agent.deregister_memory(reg)
                except Exception:
                    pass
            self._host_read_regs.clear()
        with self._write_lock:
            for reg in self._host_write_regs:
                try:
                    self._write_agent.deregister_memory(reg)
                except Exception:
                    pass
            self._host_write_regs.clear()
