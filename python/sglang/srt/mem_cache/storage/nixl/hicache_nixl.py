import ctypes
import hashlib
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.pool_host import HostKVCache
from sglang.srt.mem_cache.pool_host.mha import AsymmetricMHATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mmap import alloc_mmap, tensor_uses_hugepage
from sglang.srt.mem_cache.storage.nixl.nixl_cleaner import HiCacheL3Cleaner
from sglang.srt.observability.metrics_collector import StorageMetrics
from sglang.srt.utils.aiter import pin_aiter_hip_runtime

from .nixl_registry import NixlRegistry
from .nixl_utils import (
    O_DIRECT_ALIGN_BYTES,
    NixlBackendConfig,
    NixlBackendSelection,
    NixlFileManager,
)

try:
    from nixl._api import nixl_agent, nixl_agent_config, nixlBind
except ImportError as e:
    raise ImportError(
        "Please install NIXL by following the instructions at "
        "https://github.com/ai-dynamo/nixl/blob/main/README.md "
        "to use HiCacheNixl storage backend."
    ) from e

logger = logging.getLogger(__name__)

# O_DIRECT alignment is FS-dependent (some allow 512 B); 4 KiB is the safe lower
# bound all known FSes accept, and real page sizes are multiples of it.
_OS_PAGE_BYTES = 4096
# Only these layouts make a pool's per-page slots directly addressable, which is
# what zero-copy needs; see HostKVCache.get_page_buffer_meta().
_ZERO_COPY_LAYOUTS = ("page_first", "page_first_direct")


def _parse_storage_dirs(raw: Optional[str]) -> List[str]:
    """Split NIXL FILE storage directory config into ordered unique paths."""
    if not raw:
        return []
    candidates = [path.strip() for path in raw.split(",")]
    candidates = [path for path in candidates if path]
    seen: dict[str, str] = {}
    ordered: List[str] = []
    for path in candidates:
        real_path = os.path.realpath(path)
        if real_path in seen:
            raise ValueError(
                "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR contains duplicate "
                f"path {path!r} (same mount as {seen[real_path]!r})."
            )
        seen[real_path] = path
        ordered.append(path)
    return ordered


@dataclass
class _HybridPoolContext:
    host_pool: HostKVCache
    is_zero_copy: bool
    bounce_set: Optional[torch.Tensor] = None
    bounce_get: Optional[torch.Tensor] = None
    bounce_page_bytes: int = 0
    bounce_page_numel: int = 0


class HiCacheNixl(HiCacheStorage):
    """HiCacheNixl provides high-performance storage using NIXL plugins."""

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        file_path: str = "/tmp/hicache_storage",
    ):
        """Initialize NIXL storage connector."""

        # create nixlconfig from the --hicache-storage-backend-extra-config
        nixlconfig = NixlBackendConfig(storage_config.extra_config)

        # select the NIXL backend plugin from extra_config or environment variable
        plugin = nixlconfig.get_specified_plugin()

        use_direct_io = nixlconfig.get_use_direct_io()

        # Might be better to be unified across HiCache backends and moved to HiCacheController
        storage_dirs = _parse_storage_dirs(
            envs.SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR.get() or file_path
        )
        self.file_manager = (
            NixlFileManager(storage_dirs, use_direct_io=use_direct_io)
            if plugin not in NixlBackendSelection.OBJ_PLUGINS
            else None
        )
        # Runs even with O_DIRECT on: that probe keeps O_DIRECT on EACCES, and
        # buffered I/O is its fallback, so an unwritable directory must fail here.
        if self.file_manager is not None:
            self.file_manager.check_buffered_io()

        tp_rank, tp_size, model_name = (
            storage_config.tp_rank,
            storage_config.tp_size,
            storage_config.model_name,
        )

        self.is_mla_model = storage_config.is_mla_model
        self.is_zero_copy = False
        self.storage_config = storage_config
        self.backup_skip = self.is_mla_model and storage_config.tp_rank != 0
        self.enable_storage_metrics = storage_config.enable_storage_metrics

        # Drained by get_stats() on the scheduler thread and appended by the
        # prefetch/backup workers; the lock keeps each (pgs, bandwidth) pair together.
        self._stats_lock = threading.Lock()
        self._prefetch_pgs: List[int] = []
        self._backup_pgs: List[int] = []
        self._prefetch_bandwidth: List[float] = []
        self._backup_bandwidth: List[float] = []

        model_name = "-".join(model_name.split("/")) if model_name else ""
        self.tp_config_suffix = f"_{model_name}_{tp_rank}_{tp_size}"

        if self.is_mla_model:
            self.config_suffix = f"_{model_name}"
        else:
            self.config_suffix = self.tp_config_suffix

        sync_mode = getattr(
            nixlBind, "NIXL_THREAD_SYNC_RW", nixlBind.NIXL_THREAD_SYNC_STRICT
        )
        # nixl 1.6.0 renamed nixl_agent_config fields: enable_listen ->
        # enable_listen_thread, port -> listen_port. The progress-thread
        # attribute keeps the name enable_pthread.
        agent_config = nixl_agent_config(backends=[])
        self.agent_name = f"hicache_nixl_{str(uuid.uuid4())}"
        pin_aiter_hip_runtime()
        self.agent = nixl_agent(self.agent_name, agent_config)
        bind_cfg = nixlBind.nixlAgentConfig()
        bind_cfg.useProgThread = agent_config.enable_pthread
        bind_cfg.useListenThread = getattr(
            agent_config,
            "enable_listen_thread",
            getattr(agent_config, "enable_listen", False),
        )
        bind_cfg.listenPort = getattr(
            agent_config, "listen_port", getattr(agent_config, "port", 0)
        )
        bind_cfg.syncMode = sync_mode
        bind_cfg.pthrDelay = 0
        bind_cfg.lthrDelay = 100000
        bind_cfg.captureTelemetry = agent_config.capture_telemetry
        self.agent.agent = nixlBind.nixlAgent(self.agent_name, bind_cfg)
        self.agent.plugin_list = self.agent.agent.getAvailPlugins()

        self.backend_selector = NixlBackendSelection(plugin, nixlconfig)
        if not self.backend_selector.create_backend(self.agent):
            raise RuntimeError("Failed to create NIXL backend")

        convert_key = str(
            nixlconfig.get_backend_initparams(self.backend_selector.backend_name).get(
                "convert_key_to_128bit", ""
            )
        ).lower()
        self._backend_converts_key = (
            self.backend_selector.backend_name == "DOCA_MEMOS"
            and convert_key in ("y", "yes", "on", "1", "true", "enable")
        )

        self.registry = NixlRegistry(
            self.agent,
            self.backend_selector.mem_type,
            self.file_manager,
        )
        # O_DIRECT requires OS-page-aligned I/O buffers on all file-based backends
        # (POSIX, GDS, GDS_MT, 3FS). OBJ backends never open files so they are exempt
        # (file_manager is None for OBJ).
        # DOCA_MEMOS is an OBJ backend but has the same address/length requirement.
        self.needs_page_alignment = (
            nixlconfig.needs_page_alignment()
            or self.backend_selector.backend_name == "DOCA_MEMOS"
        )
        if self.needs_page_alignment:
            logger.info(
                "HiCacheNixl: %s requires 4KiB aligned host descriptor addresses "
                "and lengths.",
                self.backend_selector.backend_name,
            )
        # Pre-registered host regions (set by register_mem_pool_host):
        # zero-copy: registrations covering every mem_pool_host data buffer
        # non-zero-copy: two registrations, one bounce buffer per direction
        # (set/get) so the two storage threads never share slots.
        self._host_regs: List[Any] = []
        self._bounce_set: Optional[torch.Tensor] = None
        self._bounce_get: Optional[torch.Tensor] = None
        self._bounce_page_bytes: Optional[int] = None
        self._bounce_page_numel: Optional[int] = None
        self._logical_anchor = False
        self._hybrid_pool_ctx: dict[PoolName, _HybridPoolContext] = {}
        self.registered_pools: dict[PoolName, HostKVCache] = {}
        cleanup_dirs = (
            self.file_manager.iter_all_base_dirs()
            if self.file_manager is not None
            else []
        )
        cleaner_config = nixlconfig.get_l3_cleaner_config()
        self._l3_cleaner: Optional[HiCacheL3Cleaner] = (
            HiCacheL3Cleaner(
                cleanup_dirs,
                tp_rank,
                high_watermark=cleaner_config["high_watermark"],
                low_watermark=cleaner_config["low_watermark"],
            )
            if (
                cleanup_dirs
                and self.file_manager is not None
                and cleaner_config["enabled"]
            )
            else None
        )
        if self._l3_cleaner is not None:
            self._l3_cleaner.start()

    def _format_key(self, key: str) -> str:
        if self.backend_selector.backend_name == "DOCA_MEMOS":
            if self._backend_converts_key:
                return key
            return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        if self.backend_selector.mem_type == "FILE":
            return self.file_manager.get_file_path(key)
        return key

    def _get_suffixed_key(self, key: str, pool_name: Optional[PoolName] = None) -> str:
        # Mamba state is TP-sharded even when the model's MLA KV is replicated.
        if pool_name == PoolName.MAMBA:
            return key + self.tp_config_suffix
        return key + self.config_suffix

    def _get_component_key(
        self, key: str, component_name: Optional[PoolName] = None
    ) -> str:
        if component_name in (None, PoolName.KV):
            return self._get_suffixed_key(key)
        return f"{self._get_suffixed_key(key, component_name)}_{component_name}"

    def _get_component_keys(
        self, keys: List[str], pool_name: Optional[PoolName] = None
    ) -> List[str]:
        return [self._get_component_key(key, pool_name) for key in keys]

    def _get_hybrid_component_keys(
        self, keys: List[str], pool_name: PoolName, key_multiplier: int
    ) -> List[str]:
        if key_multiplier == 1:
            return self._get_component_keys(keys, pool_name)

        if pool_name == PoolName.MAMBA:
            suffixes = [f"_{pool_name}_temporal"] + [
                f"_{pool_name}_conv_{i}" for i in range(key_multiplier - 1)
            ]
        elif key_multiplier == 2:
            suffixes = [f"_{pool_name}_k", f"_{pool_name}_v"]
        else:
            suffixes = [f"_{pool_name}_{i}" for i in range(key_multiplier)]

        return [
            f"{self._get_suffixed_key(key, pool_name)}{suffix}"
            for key in keys
            for suffix in suffixes
        ]

    def _create_query_tuple(self, key: str) -> tuple:
        """Build the NIXL query_memory tuple for a single key."""
        return (0, 0, 0, self._format_key(key))

    def _query_keys_exist(self, keys: List[str]) -> List[bool]:
        if not keys:
            return []
        tuples = [self._create_query_tuple(key) for key in keys]
        query_res = self.agent.query_memory(
            tuples,
            self.backend_selector.backend_name,
            mem_type=self.backend_selector.mem_type,
        )
        return [res is not None for res in query_res]

    def _xfer_and_wait(
        self,
        host_descs: Any,
        storage_descs: Any,
        direction: str,
    ) -> bool:
        """Initialize and poll a NIXL transfer to completion."""
        try:
            xfer_req = self.agent.initialize_xfer(
                direction, host_descs, storage_descs, self.agent_name
            )
        except Exception as e:
            logger.error(f"Failed to create transfer request: {e}")
            return False

        try:
            state = self.agent.transfer(xfer_req)
            while state != "DONE":
                state = self.agent.check_xfer_state(xfer_req)
                if state == "ERR":
                    logger.error("Transfer failed")
                    return False
                # Best would be to have a better notification mechanism from NIXL,
                # but we only have polling for now.
                time.sleep(0.0001)
            return True
        except Exception as e:
            logger.error(f"Failed to execute transfer: {e}")
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
        finally:
            self.agent.release_xfer_handle(xfer_req)

    def _xfer_pre_registered(
        self,
        host_buffers: List[tuple],
        keys: List[str],
        direction: str,
    ) -> bool:
        """Run a transfer where the host side is already pre-registered.

        ``host_buffers`` is a list of ``(addr, size)`` tuples within the
        pre-registered host region (kv_buffer for zero-copy, bounce buffer
        otherwise). Only the storage side is registered per transfer.
        """
        if len(host_buffers) != len(keys):
            logger.error("Mismatch between number of host buffers and keys")
            return False

        host_descs = self.agent.get_xfer_descs(
            [(addr, size, 0) for (addr, size) in host_buffers], "DRAM"
        )
        if host_descs is None:
            logger.error("Failed to build host xfer descs")
            return False

        with self.registry.storage(host_buffers, keys, direction) as storage_descs:
            if storage_descs is None:
                return False
            return self._xfer_and_wait(host_descs, storage_descs, direction)

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        raise NotImplementedError("deprecated; use batch_get_v1")

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        raise NotImplementedError("deprecated; use batch_get_v1")

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        raise NotImplementedError("deprecated; use batch_set_v1")

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        raise NotImplementedError("deprecated; use batch_set_v1")

    # Probes ``buf`` itself, not a scratch buffer: get_user_pages() pinnability depends
    # on the allocator, and XPU pinned host memory fails it with EFAULT.
    def _fall_back_if_direct_io_unusable(
        self, buf: torch.Tensor, for_read: bool = False
    ) -> None:
        # OBJ backends (e.g. DOCA_MEMOS) open no files, so there is no O_DIRECT
        # to fall back from; their alignment needs are checked at registration.
        if not self.needs_page_alignment or self.file_manager is None:
            return
        try:
            addr = buf.data_ptr()
            aligned = addr + (-addr) % _OS_PAGE_BYTES
            nbytes = buf.numel() * buf.element_size()
            role = "destination" if for_read else "source"
            if aligned - addr + _OS_PAGE_BYTES > nbytes:
                # Too small to hold an aligned page, so O_DIRECT cannot use it
                # at all; probing past its end would fault for the wrong reason.
                error = (
                    f"a {nbytes}-byte {role} buffer at {addr:#x} cannot hold a "
                    f"page-aligned {_OS_PAGE_BYTES}-byte block"
                )
            elif for_read:
                error = self._direct_read_error_preserving(aligned)
            else:
                error = self.file_manager.direct_io_error(aligned, _OS_PAGE_BYTES)
        except Exception as e:
            # Buffered I/O is always correct, so a probe that cannot run falls back too.
            error = f"the O_DIRECT probe could not run: {e!r}"
        if error is None:
            return
        self.file_manager.disable_direct_io(error)
        self.needs_page_alignment = False

    # The read probe overwrites the block, and a zero-copy target is the host pool,
    # which holds cached KV when storage attaches to a running (idle) server.
    def _direct_read_error_preserving(self, aligned: int) -> Optional[str]:
        saved = ctypes.string_at(aligned, _OS_PAGE_BYTES)
        try:
            return self.file_manager.direct_read_error(aligned, _OS_PAGE_BYTES)
        finally:
            ctypes.memmove(aligned, saved, _OS_PAGE_BYTES)

    # Zero-copy transfers write tier-3 data from and read it into the pool buffer
    # itself, and pinning can succeed in one direction and fail in the other.
    def _fall_back_if_zero_copy_unusable(self, buf: torch.Tensor) -> None:
        self._fall_back_if_direct_io_unusable(buf)
        self._fall_back_if_direct_io_unusable(buf, for_read=True)

    # Copy mode reads into bounce_get and writes from bounce_set, two allocations
    # that pin separately; a failure in either direction drops O_DIRECT for both.
    def _fall_back_if_bounce_unusable(
        self, bounce_set: torch.Tensor, bounce_get: torch.Tensor
    ) -> None:
        self._fall_back_if_direct_io_unusable(bounce_set)
        self._fall_back_if_direct_io_unusable(bounce_get, for_read=True)

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self._logical_anchor = False

        # enable zero-copy automatically if mem layout is page_first or page_first_direct
        self.is_zero_copy = mem_pool_host.layout in _ZERO_COPY_LAYOUTS

        pin_memory = mem_pool_host.pin_memory
        kv = mem_pool_host.kv_buffer
        if kv is None:
            # DeepSeek V4 uses a LogicalHostPool as the KV anchor. It has no
            # actual KV bytes; component pools carry the data through v2 APIs.
            # Still write a small marker object per page so batch_exists_v2 can
            # use the anchor key to gate sidecar lookups.
            super().register_mem_pool_host(mem_pool_host)
            self.is_zero_copy = False
            self._logical_anchor = True
            marker_numel = _OS_PAGE_BYTES if self.needs_page_alignment else 1
            self._bounce_page_bytes = marker_numel
            self._bounce_page_numel = marker_numel
            self._bounce_set = self._alloc_registered(
                marker_numel, torch.uint8, pin_memory, "logical_anchor_set"
            )
            self._bounce_get = self._alloc_registered(
                marker_numel, torch.uint8, pin_memory, "logical_anchor_get"
            )
            self._bounce_set.fill_(1)
            self._fall_back_if_bounce_unusable(self._bounce_set, self._bounce_get)
            logger.info(
                "HiCacheNixl: registered logical anchor pool with %d-byte markers",
                self._bounce_page_bytes,
            )
            return

        if self.backend_selector.backend_name == "DOCA_MEMOS":
            buffers = (
                mem_pool_host.get_hybrid_pool_buffer()
                if hasattr(mem_pool_host, "get_hybrid_pool_buffer")
                else kv
            )
            buffer_list = buffers if isinstance(buffers, (list, tuple)) else [buffers]
            kv_buffers = [buf for buf in buffer_list if buf.numel() > 0]
        else:
            kv_buffers = [kv]
        super().register_mem_pool_host(mem_pool_host)

        if self.needs_page_alignment and self.is_zero_copy:
            # Check that the kv_buffer base AND per-page strides are multiples of
            # the OS page size so every pointer passed to NIXL (base + p * stride)
            # is page-aligned. The base is whatever torch.empty() happened to give
            # us -- it is not guaranteed to be page-aligned. Fall back to copy mode
            # if either condition fails.
            if not mem_pool_host.is_stride_page_aligned(_OS_PAGE_BYTES):
                logger.warning(
                    "HiCacheNixl: %s requires aligned descriptors but the host "
                    "kv_buffer is not 4KiB aligned. Falling back to copy mode.",
                    self.backend_selector.backend_name,
                )
                self.is_zero_copy = False
            elif self.backend_selector.backend_name == "DOCA_MEMOS" and any(
                not tensor_uses_hugepage(buf) for buf in kv_buffers
            ):
                logger.warning(
                    "HiCacheNixl: DOCA_MEMOS zero-copy requires hugetlb-backed "
                    "host buffers. Falling back to copy mode."
                )
                self.is_zero_copy = False

        if self.is_zero_copy:
            # Probe after the alignment decision: a pool that lost zero-copy sources
            # its transfers from the bounce buffer below, not from its data buffers.
            for i, buf in enumerate(kv_buffers):
                self._fall_back_if_zero_copy_unusable(buf)
                self._pre_register_host(
                    buf.data_ptr(),
                    self._span_bytes(buf),
                    f"kv_buffer_{i}",
                )
        else:
            # One bounce buffer per direction so set/get run lock-free across
            # the prefetch and backup threads. The logical payload matches one
            # flat data page; the physical slot is padded to whole blocks when
            # the backend (O_DIRECT / DOCA_MEMOS) requires aligned transfers.
            page_numel, page_dtype = self._flat_page_shape(mem_pool_host)
            slot_numel = self._bounce_slot_numel(page_numel, page_dtype.itemsize)
            self._bounce_page_numel = page_numel
            self._bounce_page_bytes = slot_numel * page_dtype.itemsize
            self._bounce_set = self._alloc_registered(
                slot_numel, page_dtype, pin_memory, "bounce_set"
            )
            self._bounce_get = self._alloc_registered(
                slot_numel, page_dtype, pin_memory, "bounce_get"
            )
            self._fall_back_if_bounce_unusable(self._bounce_set, self._bounce_get)

        logger.info(
            f"HiCacheNixl: pre-registered host regions for "
            f"layout={mem_pool_host.layout} zero_copy={self.is_zero_copy}"
        )

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if host_pool_name == PoolName.KV:
            return

        buffers = self._checked_hybrid_pool_zero_copy_buffers(host_pool, host_pool_name)
        is_zero_copy = bool(buffers)
        if is_zero_copy:
            for i, buf in enumerate(buffers):
                if buf.numel() == 0:
                    continue
                self._pre_register_host(
                    buf.data_ptr(),
                    self._span_bytes(buf),
                    f"{host_pool_name}_buffer_{i}",
                )
            self._hybrid_pool_ctx[host_pool_name] = _HybridPoolContext(
                host_pool=host_pool, is_zero_copy=True
            )
        else:
            # Serialized index and Mamba pages can differ from the pool dtype.
            page_numel, page_dtype = self._flat_page_shape(host_pool)
            slot_numel = self._bounce_slot_numel(page_numel, page_dtype.itemsize)
            slot_bytes = slot_numel * page_dtype.itemsize

            pin_memory = host_pool.pin_memory
            bounce_set = self._alloc_registered(
                slot_numel, page_dtype, pin_memory, f"{host_pool_name}_bounce_set"
            )
            bounce_get = self._alloc_registered(
                slot_numel, page_dtype, pin_memory, f"{host_pool_name}_bounce_get"
            )
            self._fall_back_if_bounce_unusable(bounce_set, bounce_get)
            self._hybrid_pool_ctx[host_pool_name] = _HybridPoolContext(
                host_pool=host_pool,
                is_zero_copy=False,
                bounce_set=bounce_set,
                bounce_get=bounce_get,
                bounce_page_bytes=slot_bytes,
                bounce_page_numel=page_numel,
            )

        super().register_mem_host_pool_v2(host_pool, host_pool_name)

        logger.info(
            "HiCacheNixl: registered hybrid host pool %s zero_copy=%s",
            host_pool_name,
            is_zero_copy,
        )

    def _checked_hybrid_pool_zero_copy_buffers(
        self, host_pool: HostKVCache, host_pool_name: PoolName
    ) -> List:
        if not (
            hasattr(host_pool, "get_page_buffer_meta")
            and hasattr(host_pool, "get_hybrid_pool_buffer")
        ):
            return []
        is_doca_memos = self.backend_selector.backend_name == "DOCA_MEMOS"
        if is_doca_memos and getattr(host_pool, "layout", None) not in (
            "page_first",
            "page_first_direct",
        ):
            return []
        buffers = host_pool.get_hybrid_pool_buffer() or []
        if is_doca_memos:
            buffers = [buf for buf in buffers if buf.numel() > 0]
        if not buffers:
            return []
        # Ask the pool, not a fixed layout list: each is_stride_page_aligned rejects
        # layouts its get_page_buffer_meta cannot serve (MHA also serves page_head,
        # unified envelopes any layout). A 1-byte stride drops only the alignment
        # part, which matters solely under O_DIRECT and may be turned off later.
        if not host_pool.is_stride_page_aligned(1):
            logger.info(
                "HiCacheNixl: hybrid pool %s cannot move layout %s in place. "
                "Using bounce buffers.",
                host_pool_name,
                host_pool.layout,
            )
            return []
        if self.needs_page_alignment and not host_pool.is_stride_page_aligned(
            _OS_PAGE_BYTES
        ):
            logger.warning(
                "HiCacheNixl: %s requires aligned descriptors but hybrid "
                "pool %s is not 4096-byte aligned; using bounce buffers.",
                self.backend_selector.backend_name,
                host_pool_name,
            )
            return []
        if is_doca_memos and not all(tensor_uses_hugepage(buf) for buf in buffers):
            logger.warning(
                "HiCacheNixl: DOCA_MEMOS zero-copy pool %s is not "
                "hugetlb-backed; using bounce buffers.",
                host_pool_name,
            )
            return []
        # Probe after the alignment decision; each component is its own allocation,
        # and a 0-element one (conv-only mamba) sources no transfer.
        for buf in buffers:
            if buf.numel() > 0:
                self._fall_back_if_zero_copy_unusable(buf)
        return buffers

    @staticmethod
    def _get_asymmetric_pool(
        host_pool: HostKVCache,
    ) -> Optional[AsymmetricMHATokenToKVPoolHost]:
        anchor_entry = getattr(host_pool, "anchor_entry", None)
        data_pool = getattr(anchor_entry, "host_pool", host_pool)
        if not isinstance(data_pool, AsymmetricMHATokenToKVPoolHost):
            return None
        return data_pool

    def _flat_page_shape(self, host_pool: HostKVCache) -> tuple[int, torch.dtype]:
        asymmetric_pool = (
            self._get_asymmetric_pool(host_pool)
            if self.backend_selector.backend_name == "DOCA_MEMOS"
            else None
        )
        if asymmetric_pool is not None:
            return (
                asymmetric_pool.layer_num
                * asymmetric_pool.page_size
                * asymmetric_pool.head_num
                * (asymmetric_pool.head_dim + asymmetric_pool.v_head_dim),
                asymmetric_pool.dtype,
            )
        sample = host_pool.get_dummy_flat_data_page()
        page_numel = sample.numel()
        page_dtype = sample.dtype
        del sample
        return page_numel, page_dtype

    @staticmethod
    def _asymmetric_kv_pages(
        asymmetric_pool: AsymmetricMHATokenToKVPoolHost, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if asymmetric_pool.layout == "page_first":
            return (
                asymmetric_pool.k_buffer[index : index + asymmetric_pool.page_size],
                asymmetric_pool.v_buffer[index : index + asymmetric_pool.page_size],
            )
        page_index = index // asymmetric_pool.page_size
        return asymmetric_pool.k_buffer[page_index], asymmetric_pool.v_buffer[
            page_index
        ]

    def _get_asymmetric_flat_data_page(
        self, asymmetric_pool: AsymmetricMHATokenToKVPoolHost, index: int
    ) -> torch.Tensor:
        k_page, v_page = self._asymmetric_kv_pages(asymmetric_pool, index)
        return torch.cat((k_page.reshape(-1), v_page.reshape(-1)))

    def _set_asymmetric_flat_data_page(
        self,
        asymmetric_pool: AsymmetricMHATokenToKVPoolHost,
        index: int,
        data_page: torch.Tensor,
    ) -> None:
        k_page, v_page = self._asymmetric_kv_pages(asymmetric_pool, index)
        flat_data = data_page.reshape(-1)
        k_numel = k_page.numel()
        k_page.copy_(flat_data[:k_numel].reshape_as(k_page))
        v_page.copy_(flat_data[k_numel:].reshape_as(v_page))

    @staticmethod
    def _copy_to_bounce_slot(
        slot: torch.Tensor, src: torch.Tensor, payload_numel: int
    ) -> None:
        src = src.reshape(-1)
        slot[:payload_numel].copy_(src)
        if payload_numel < slot.numel():
            slot[payload_numel:].zero_()

    def _bounce_slot_numel(self, page_numel: int, element_size: int) -> int:
        """Elements per bounce slot: one page, and under O_DIRECT the elements
        after it up to whole blocks. O_DIRECT refuses (EINVAL) a length or a slot
        start that is not on a block, and NIXL's POSIX plugin can still report
        such a transfer done, leaving empty files that read back as zeros.
        """
        if not self.needs_page_alignment:
            return page_numel
        block_numel = O_DIRECT_ALIGN_BYTES // element_size
        return -(-page_numel // block_numel) * block_numel

    def _zero_copy_buffers(
        self, host_pool: HostKVCache, ptrs: List[int], sizes: List[int]
    ) -> List[tuple]:
        """(addr, size) of host pages moved in place. A pool whose page strides are
        padded (storage_page_align) lends each page the bytes up to the next
        multiple; under O_DIRECT the transfer covers them so that its length is
        whole blocks."""
        align = host_pool.storage_page_align if self.needs_page_alignment else 1
        return [(ptr, -(-size // align) * align) for ptr, size in zip(ptrs, sizes)]

    @staticmethod
    def _span_bytes(buf: torch.Tensor) -> int:
        """Bytes from a host buffer's first page to the end of its last page's
        stride, which a padded pool lays out wider than the page."""
        return buf.shape[0] * buf.stride(0) * buf.element_size()

    def _get_bounce_slot_buffers(
        self, buf: torch.Tensor, page_bytes: int, page_num: int
    ) -> List[tuple]:
        base = buf.data_ptr()
        return [(base + i * page_bytes, page_bytes) for i in range(page_num)]

    def _get_hybrid_key_multiplier(
        self, pool_name: PoolName, host_pool: HostKVCache
    ) -> int:
        if pool_name == PoolName.MAMBA:
            return int(host_pool.temporal_state_elem_size > 0) + len(
                host_pool.conv_buffer
            )
        if hasattr(host_pool, "v_buffer"):
            return 2
        return 1

    def _get_hybrid_zero_copy_buffers(
        self,
        pool_name: PoolName,
        keys: List[str],
        host_indices: torch.Tensor,
        ctx: _HybridPoolContext,
    ) -> tuple[List[str], List[tuple], int]:
        """Build NIXL keys and memory descriptors for zero-copy hybrid transfers.

        The host pool returns one or more physical buffers per logical cache page
        depending on the pool type, for example K/V buffers for SWA or temporal
        plus convolution buffers for Mamba. This helper expands each logical page
        key into component-level storage keys, validates that the expanded keys
        match the host-pool metadata, and returns `(key_strs, host_buffers,
        key_multiplier)`.
        """
        ptr_list, size_list = ctx.host_pool.get_page_buffer_meta(host_indices)
        page_num = len(keys)
        if page_num == 0 or len(ptr_list) % page_num != 0:
            logger.error(
                "HiCacheNixl: hybrid pool %s metadata mismatch: pages=%s ptrs=%s",
                pool_name,
                page_num,
                len(ptr_list),
            )
            return [], [], 0
        key_multiplier = len(ptr_list) // page_num
        key_strs = self._get_hybrid_component_keys(keys, pool_name, key_multiplier)
        if len(key_strs) != len(ptr_list):
            logger.error(
                "HiCacheNixl: hybrid pool %s key/meta mismatch: keys=%s ptrs=%s",
                pool_name,
                len(key_strs),
                len(ptr_list),
            )
            return [], [], 0
        return (
            key_strs,
            self._zero_copy_buffers(ctx.host_pool, ptr_list, size_list),
            key_multiplier,
        )

    def _prepare_pool_transfer(
        self,
        transfer: PoolTransfer,
        keys: List[str],
        host_indices: Optional[torch.Tensor],
        for_write: bool,
    ) -> tuple[Optional[HostKVCache], List[str], List[tuple], List[int], int]:
        ctx = self._hybrid_pool_ctx.get(transfer.name)
        if ctx is None:
            logger.error("Host pool %s is not registered in HiCacheNixl", transfer.name)
            return None, [], [], [], 0

        host_pool = ctx.host_pool
        page_size = getattr(host_pool, "page_size", 1) or 1

        if ctx.is_zero_copy:
            key_strs, host_buffers, key_multiplier = self._get_hybrid_zero_copy_buffers(
                transfer.name, keys, host_indices, ctx
            )
            page_offsets = [
                host_indices[i * page_size].item() for i in range(len(keys))
            ]
            return host_pool, key_strs, host_buffers, page_offsets, key_multiplier

        page_offsets = [host_indices[i * page_size].item() for i in range(len(keys))]
        bounce = ctx.bounce_set if for_write else ctx.bounce_get
        if bounce is None:
            logger.error(
                "Hybrid pool %s bounce buffer is not registered", transfer.name
            )
            return host_pool, [], [], [], 0

        if for_write:
            asymmetric_pool = (
                self._get_asymmetric_pool(host_pool)
                if self.backend_selector.backend_name == "DOCA_MEMOS"
                else None
            )
            for i, page_offset in enumerate(page_offsets):
                src = (
                    self._get_asymmetric_flat_data_page(asymmetric_pool, page_offset)
                    if asymmetric_pool is not None
                    else host_pool.get_data_page(page_offset, flat=True)
                )
                self._copy_to_bounce_slot(bounce[i], src, ctx.bounce_page_numel)

        host_buffers = self._get_bounce_slot_buffers(
            bounce, ctx.bounce_page_bytes, len(page_offsets)
        )
        key_strs = self._get_component_keys(keys, transfer.name)
        return host_pool, key_strs, host_buffers, page_offsets, 1

    def _iter_storage_pool_transfer_chunks(
        self, transfer: PoolTransfer
    ) -> Iterator[tuple[List[str], Optional[torch.Tensor]]]:
        """Yield storage-only ``(keys, host_indices)`` chunks: whole for
        zero-copy transfers, capped at STORAGE_BATCH_SIZE pages (the bounce
        staging capacity) otherwise."""
        keys = transfer.keys or []
        host_indices = transfer.host_indices
        ctx = self._hybrid_pool_ctx.get(transfer.name)
        if ctx is None:
            yield keys, host_indices
            return

        page_size = getattr(ctx.host_pool, "page_size", 1) or 1
        expected = len(keys) * page_size
        if host_indices is None or host_indices.numel() != expected:
            logger.error(
                "HiCacheNixl: pool %s indices length mismatch: expected %s, got %s",
                transfer.name,
                expected,
                host_indices.numel() if host_indices is not None else 0,
            )
            return
        if ctx.is_zero_copy or len(keys) <= STORAGE_BATCH_SIZE:
            yield keys, host_indices
            return
        for start in range(0, len(keys), STORAGE_BATCH_SIZE):
            end = min(start + STORAGE_BATCH_SIZE, len(keys))
            index_start = start * page_size
            index_end = end * page_size
            yield keys[start:end], host_indices[index_start:index_end]

    def _alloc_registered(
        self,
        page_numel: int,
        dtype: torch.dtype,
        pin_memory: bool,
        kind: str,
    ) -> torch.Tensor:
        """Allocate a ``(STORAGE_BATCH_SIZE, page_numel)`` bounce buffer and
        pre-register it as a DRAM region with NIXL. Uses alloc_mmap so the
        buffer is page-aligned -- required by O_DIRECT file backends and
        DOCA_MEMOS. pin_memory is currently unused (alloc_mmap does not support
        it)."""
        buf = alloc_mmap((STORAGE_BATCH_SIZE, page_numel), dtype)
        if (
            self.backend_selector.backend_name == "DOCA_MEMOS"
            and not tensor_uses_hugepage(buf)
        ):
            raise RuntimeError(
                "HiCache NIXL DOCA_MEMOS bounce buffers must be hugetlb-backed. "
                "Set SGLANG_HUGEPAGE_MODE=required, SGLANG_HUGEPAGE_SIZE=2MB, "
                "and reserve enough 2 MiB huge pages."
            )
        self._pre_register_host(buf.data_ptr(), buf.numel() * buf.element_size(), kind)
        return buf

    def _pre_register_host(self, base_addr: int, total_size: int, kind: str) -> None:
        """Register a single DRAM region up-front and remember the handle."""
        reg_descs = self.agent.get_reg_descs([(base_addr, total_size, 0, "")], "DRAM")
        if reg_descs is None:
            raise RuntimeError(f"Failed to build reg descs for host {kind}")
        try:
            self._host_regs.append(self.agent.register_memory(reg_descs))
        except Exception as e:
            raise RuntimeError(f"Failed to pre-register host {kind} with NIXL") from e

    def clear(self) -> None:
        if self.file_manager is None:
            return
        self.file_manager.clear()

    def close(self):
        if self._l3_cleaner is not None:
            self._l3_cleaner.stop()
            self._l3_cleaner = None
        while self._host_regs:
            reg = self._host_regs.pop()
            try:
                self.agent.deregister_memory(reg)
            except Exception as e:
                logger.debug("deregister of pre-registered host region failed: %s", e)
        self._bounce_set = None
        self._bounce_get = None
        self._bounce_page_bytes = None
        self._bounce_page_numel = None
        self._hybrid_pool_ctx.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def exists(self, key: str) -> bool:
        results = self.batch_exists([key])
        return results > 0

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        if self.is_zero_copy:
            key_list = self._get_key_list_from_meta(keys)
            key_denominator = (
                1 if self.is_mla_model else 2
            )  # MLA: 1 key per page (_k only), non-MLA: 2 NIXL keys per page (_k + _v)
        else:
            key_list = [self._get_suffixed_key(key) for key in keys]
            key_denominator = 1

        exists_results = self._query_keys_exist(key_list)

        for i, exists in enumerate(exists_results):
            if not exists:
                return i // key_denominator
        return len(exists_results) // key_denominator

    def _get_key_list_from_meta(self, keys: List[str]) -> List[str]:
        # Each key maps to a `_k` entry, plus a `_v` entry on non-MLA models
        # (MLA stores k/v interleaved in a single buffer).
        key_list = []
        for key in keys:
            suffixed_key = self._get_suffixed_key(key)
            key_list.append(f"{suffixed_key}_k")
            if not self.is_mla_model:
                key_list.append(f"{suffixed_key}_v")
        return key_list

    def _get_location_and_size_list_from_meta(
        self, keys: List[str], host_indices: torch.Tensor
    ):
        # zero copy: mem_pool_host.get_data_page() does not work due to non-contiguous tensors, causing issues for NIXL transfer
        ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(
            host_indices
        )
        key_list = self._get_key_list_from_meta(keys)

        if len(key_list) != len(ptr_list):
            logger.error(
                f"HiCacheNixl: mismatch between number of keys and number of buffer meta entries, keys: {len(keys)}, key_list: {len(key_list)}, buffer meta entries: {len(ptr_list)}"
            )
            return [], [], []

        return key_list, ptr_list, element_size_list

    def _batch_preprocess(self, keys: List[str], host_indices: torch.Tensor, op: str):
        """Build (key_list, host_buffers) for the v1 path.

        For zero-copy: ``host_buffers`` are ``(addr, size)`` tuples inside the
        pre-registered ``kv_buffer``.
        For non-zero-copy: ``host_buffers`` are slots of the direction-specific
        pre-registered bounce buffer (``_bounce_set`` for set, ``_bounce_get``
        for get); for ``op == "set"`` we copy the host pages into those slots
        here so the subsequent transfer reads from the bounce buffer.
        Returns ``([], [])`` on validation failure.
        """
        page_size = self.mem_pool_host.page_size
        page_num = len(host_indices) // page_size

        if len(keys) == 0 or len(keys) != page_num:
            logger.warning(
                f"HiCacheNixl: empty keys or mismatch in keys and host_indices lengths. keys: {len(keys)}, host_indices: {len(host_indices)}, page_size: {page_size}"
            )
            return [], []

        if self.is_zero_copy:
            key_list, ptr_list, size_list = self._get_location_and_size_list_from_meta(
                keys, host_indices
            )
            host_buffers = self._zero_copy_buffers(
                self.mem_pool_host, ptr_list, size_list
            )
            return key_list, host_buffers

        if page_num > STORAGE_BATCH_SIZE:
            logger.error(
                f"HiCacheNixl: batch size {page_num} exceeds bounce buffer capacity {STORAGE_BATCH_SIZE}"
            )
            return [], []

        bounce = self._bounce_set if op == "set" else self._bounce_get
        if op == "set":
            if self._logical_anchor:
                bounce[:page_num].fill_(1)
            else:
                asymmetric_pool = (
                    self._get_asymmetric_pool(self.mem_pool_host)
                    if self.backend_selector.backend_name == "DOCA_MEMOS"
                    else None
                )
                for i in range(page_num):
                    index = host_indices[i * page_size]
                    if asymmetric_pool is not None:
                        src = self._get_asymmetric_flat_data_page(
                            asymmetric_pool, index
                        )
                    else:
                        src = self.mem_pool_host.get_data_page(index, flat=True)
                    self._copy_to_bounce_slot(bounce[i], src, self._bounce_page_numel)

        host_buffers = self._get_bounce_slot_buffers(
            bounce, self._bounce_page_bytes, page_num
        )
        key_list = [self._get_suffixed_key(key) for key in keys]
        return key_list, host_buffers

    def _batch_xfer(
        self,
        keys: List[str],
        key_strs: List[str],
        host_buffers: List[tuple],
        direction: str,
    ) -> List[bool]:
        """Run a batch READ or WRITE for the v1 path against the pre-registered
        host region (no per-transfer host registration).
        """
        if not key_strs or not host_buffers:
            return [False] * len(keys)

        if len(key_strs) != len(host_buffers):
            logger.error("Mismatch between number of key_strs and host_buffers")
            return [False] * len(keys)

        # For FILE backends _format_key returns the on-disk path for each key.
        storage_keys = [self._format_key(k) for k in key_strs]
        success = self._xfer_pre_registered(host_buffers, storage_keys, direction)
        if (
            self.backend_selector.mem_type == "FILE"
            and not success
            and direction == "WRITE"
        ):
            # A WRITE creates its files before moving data, and a FILE lookup only
            # checks existence; left behind, a torn file would count as a hit.
            self.file_manager.remove_files(storage_keys)

        # READ results are consumed by _batch_get_postprocess, which pairs
        # entries 2*i / 2*i+1 for non-MLA zero-copy: it needs one bool per
        # key_str (i.e. per `_k`/`_v` buffer). WRITE results map 1:1 to
        # pages, i.e. to `keys`.
        result_len = len(key_strs) if direction == "READ" else len(keys)
        return [success] * result_len

    def _batch_get_postprocess(
        self,
        host_indices: torch.Tensor,
        results: List[bool],
    ) -> List[bool]:
        page_size = self.mem_pool_host.page_size
        page_num = len(host_indices) // page_size

        if self.is_zero_copy:
            # zero copy: update final results based on the boolean results from NIXL transfer
            if self.is_mla_model:
                return results
            return [(results[2 * i] and results[2 * i + 1]) for i in range(page_num)]

        if self._logical_anchor:
            return results

        # non zero copy: copy data from the get-side bounce buffer to mem_pool_host
        asymmetric_pool = (
            self._get_asymmetric_pool(self.mem_pool_host)
            if self.backend_selector.backend_name == "DOCA_MEMOS"
            else None
        )
        for i in range(page_num):
            if not results[i]:
                break
            index = host_indices[i * page_size]
            data_page = self._bounce_get[i, : self._bounce_page_numel]
            if asymmetric_pool is not None:
                self._set_asymmetric_flat_data_page(asymmetric_pool, index, data_page)
            else:
                self.mem_pool_host.set_from_flat_data_page(index, data_page)
        return results

    def _log_xfer_stats(
        self,
        op_name: str,
        num_keys: int,
        host_indices: torch.Tensor,
        buffer_sizes: List[int],
        elapsed_ms: float,
        results: List[bool],
        *,
        is_read: bool,
    ) -> None:
        requested_bytes = sum(s for s in buffer_sizes if s is not None)
        # _batch_xfer is one NIXL request per batch, so it completes all or nothing:
        # results is [success] * n. num_keys counts logical pages, not the expanded
        # per-component key_strs, so it is the page count to record.
        succeeded = all(results)
        transferred_bytes = requested_bytes if succeeded else 0
        bw = (
            transferred_bytes / (elapsed_ms / 1000) / (1024 * 1024)
            if elapsed_ms
            else 0.0
        )
        logger.debug(
            f"HiCacheNixl {op_name} {'transferred' if succeeded else 'failed'}: "
            f"{num_keys} keys (pages), {host_indices.numel()} host_indices, "
            f"{transferred_bytes} of {requested_bytes} bytes transferred, "
            f"total time: {elapsed_ms:.3f} ms, effective bandwidth: {bw:.2f} MB/s"
        )
        if not self.enable_storage_metrics or not succeeded:
            return
        # sglang:{prefetch,backup}_bandwidth buckets are GB/s; bw above is MB/s.
        bw_gb_s = bw / 1024
        with self._stats_lock:
            if is_read:
                self._prefetch_pgs.append(num_keys)
                self._prefetch_bandwidth.append(bw_gb_s)
            else:
                self._backup_pgs.append(num_keys)
                self._backup_bandwidth.append(bw_gb_s)

    def get_stats(self) -> StorageMetrics:
        # Swap under the lock: a worker appending mid-drain would otherwise lose its
        # sample or split it across two intervals, biasing the bandwidth histogram.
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

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not self._host_regs:
            logger.error(
                "HiCacheNixl batch_get_v1: register_mem_pool_host must be called first"
            )
            return [False] * len(keys)

        key_strs, host_buffers = self._batch_preprocess(keys, host_indices, "get")
        if not key_strs or not host_buffers:
            return [False] * len(keys)

        start_time = time.perf_counter()
        results = self._batch_xfer(keys, key_strs, host_buffers, "READ")
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._log_xfer_stats(
            "batch_get_v1",
            len(keys),
            host_indices,
            [s for _, s in host_buffers],
            elapsed_ms,
            results,
            is_read=True,
        )

        return self._batch_get_postprocess(host_indices, results)

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        # skip on MLA backup rank
        if self.backup_skip:
            return [True] * len(keys)

        if len(keys) == 0:
            return []

        if not self._host_regs:
            logger.error(
                "HiCacheNixl batch_set_v1: register_mem_pool_host must be called first"
            )
            return [False] * len(keys)

        key_strs, host_buffers = self._batch_preprocess(keys, host_indices, "set")
        if not key_strs or not host_buffers:
            return [False] * len(keys)

        start_time = time.perf_counter()
        results = self._batch_xfer(keys, key_strs, host_buffers, "WRITE")
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._log_xfer_stats(
            "batch_set_v1",
            len(keys),
            host_indices,
            [s for _, s in host_buffers],
            elapsed_ms,
            results,
            is_read=False,
        )

        return results

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        kv_pages = self.batch_exists(keys, extra_info)
        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        final_pages = kv_pages

        for transfer in pool_transfers or []:
            if final_pages == 0:
                break
            if transfer.name not in self.registered_pools:
                final_pages = 0
                break

            ctx = self._hybrid_pool_ctx.get(transfer.name)
            if ctx is None:
                final_pages = 0
                break
            key_multiplier = (
                self._get_hybrid_key_multiplier(transfer.name, ctx.host_pool)
                if ctx.is_zero_copy
                else 1
            )
            component_keys = self._get_hybrid_component_keys(
                keys[:kv_pages], transfer.name, key_multiplier
            )
            exists_results = self._query_keys_exist(component_keys)
            page_exists = self._page_results(exists_results, key_multiplier)

            boundary = 0
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                try:
                    boundary = page_exists.index(False)
                except ValueError:
                    boundary = kv_pages
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(kv_pages, 0, -1):
                    if all(
                        page_exists[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        boundary = prefix_len
                        break

            if boundary:
                hit_count[transfer.name] = boundary
            final_pages = min(final_pages, boundary)

        return PoolTransferResult(final_pages, hit_count)

    @staticmethod
    def _page_results(results: List[bool], key_multiplier: int) -> List[bool]:
        if key_multiplier <= 1:
            return results
        return [
            all(results[i : i + key_multiplier])
            for i in range(0, len(results), key_multiplier)
        ]

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            pool_results: List[bool] = []
            for (
                chunk_keys,
                chunk_host_indices,
            ) in self._iter_storage_pool_transfer_chunks(transfer):
                host_pool, key_strs, host_buffers, page_offsets, key_multiplier = (
                    self._prepare_pool_transfer(
                        transfer,
                        chunk_keys,
                        chunk_host_indices,
                        for_write=False,
                    )
                )
                if host_pool is None or not key_strs:
                    pool_results.extend([False] * len(chunk_keys))
                    break

                start_time = time.perf_counter()
                transfer_results = self._batch_xfer(
                    key_strs, key_strs, host_buffers, "READ"
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                self._log_xfer_stats(
                    f"batch_get_v2[{transfer.name}]",
                    len(chunk_keys),
                    chunk_host_indices,
                    [size for _, size in host_buffers],
                    elapsed_ms,
                    transfer_results,
                    is_read=True,
                )
                ctx = self._hybrid_pool_ctx[transfer.name]
                page_results = self._page_results(transfer_results, key_multiplier)
                if not ctx.is_zero_copy:
                    asymmetric_pool = (
                        self._get_asymmetric_pool(host_pool)
                        if self.backend_selector.backend_name == "DOCA_MEMOS"
                        else None
                    )
                    for ok, page_offset, data_page in zip(
                        page_results, page_offsets, ctx.bounce_get
                    ):
                        if not ok:
                            break
                        flat_page = data_page.reshape(-1)[: ctx.bounce_page_numel]
                        if asymmetric_pool is not None:
                            self._set_asymmetric_flat_data_page(
                                asymmetric_pool, page_offset, flat_page
                            )
                        else:
                            host_pool.set_from_flat_data_page(page_offset, flat_page)
                pool_results.extend(page_results)
                if not all(page_results):
                    break
            if len(pool_results) < len(transfer.keys or []):
                pool_results.extend(
                    [False] * (len(transfer.keys or []) - len(pool_results))
                )
            results[transfer.name] = pool_results
        return results

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            pool_results: List[bool] = []
            for (
                chunk_keys,
                chunk_host_indices,
            ) in self._iter_storage_pool_transfer_chunks(transfer):
                _, key_strs, host_buffers, _, key_multiplier = (
                    self._prepare_pool_transfer(
                        transfer,
                        chunk_keys,
                        chunk_host_indices,
                        for_write=True,
                    )
                )
                if not key_strs:
                    pool_results.extend([False] * len(chunk_keys))
                    break

                start_time = time.perf_counter()
                transfer_results = self._batch_xfer(
                    key_strs, key_strs, host_buffers, "WRITE"
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                self._log_xfer_stats(
                    f"batch_set_v2[{transfer.name}]",
                    len(chunk_keys),
                    chunk_host_indices,
                    [size for _, size in host_buffers],
                    elapsed_ms,
                    transfer_results,
                    is_read=False,
                )
                page_results = self._page_results(transfer_results, key_multiplier)
                pool_results.extend(page_results)
                if not all(page_results):
                    break
            if len(pool_results) < len(transfer.keys or []):
                pool_results.extend(
                    [False] * (len(transfer.keys or []) - len(pool_results))
                )
            results[transfer.name] = pool_results
        return results
