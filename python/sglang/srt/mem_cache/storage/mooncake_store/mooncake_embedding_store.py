import contextlib
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.embedding_store import EmbeddingStore
from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
    _resolve_route_ip,
    is_zero_segment_spec,
    parse_mm_global_cache_extra_config,
    parse_segment_ratio,
    parse_storage_size,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    DEFAULT_LOCAL_BUFFER_SIZE,
    DEFAULT_TENANT_ID,
    MooncakeBaseStore,
    MooncakeStoreConfig,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
    DEFAULT_VRAM_MOUNT_CHUNK_BYTES,
    MOONCAKE_SEGMENT_ALIGN_BYTES,
    MountedVramSegment,
    VramSegmentMountError,
    align_segment_bytes,
    is_safe_gpu_memcpy_env,
    mount_cuda_segment_chunks,
    unmount_cuda_segment_chunks,
)

logger = logging.getLogger(__name__)

MAX_SAFE_GPU_SEGMENT_MEM_FRACTION = 0.92
# Anchor backing GPU segment tensors whose unmount failed so GC never frees an active RDMA mapping.
_RETAINED_VRAM_SEGMENT_TENSORS: List[torch.Tensor] = []


def _parse_bool_flag(val: Any, *, key: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean value for {key}: {val!r}")


def _load_mm_mooncake_dict(storage_config: Any = None) -> Optional[Dict[str, Any]]:
    raw = (
        storage_config
        if isinstance(storage_config, dict)
        else (
            storage_config.extra_config
            if hasattr(storage_config, "extra_config")
            else None
        )
    )
    if not isinstance(raw, dict):
        return None
    merged = {key: val for key, val in raw.items() if val is not None}
    if merged.get("master_server_address") or merged.get("client_server_address"):
        return merged
    return None


def _normalize_cuda_device(device: Any) -> Optional[torch.device]:
    if device is None:
        return (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else None
        )
    dev = (
        device
        if isinstance(device, torch.device)
        else (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(str(device))
        )
    )
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _is_truthy_env_flag(raw: Any) -> bool:
    return str(raw or "").strip().lower() in ("1", "true", "yes", "on")


def _assert_safe_mc_store_memcpy() -> None:
    raw_memcpy = os.environ.get("MC_STORE_MEMCPY")
    if raw_memcpy is None or raw_memcpy == "":
        os.environ["MC_STORE_MEMCPY"] = "0"
        return
    if not is_safe_gpu_memcpy_env(raw_memcpy):
        raise ValueError(
            f"Refusing to initialize MooncakeEmbeddingStore while "
            f"MC_STORE_MEMCPY={raw_memcpy!r} is enabled or unsafe "
            "(only '', '0', 'false', 'no', 'off' without whitespace are safe; "
            "CPU memcpy on CUDA HBM pointers would SIGSEGV)."
        )


def _resolve_raw_gpu_segment_spec(size_spec: Any = None) -> Any:
    if size_spec is not None:
        return size_spec
    return envs.MOONCAKE_GPU_SEGMENT_SIZE.get()


def _resolve_min_headroom_bytes(min_headroom_bytes: Optional[int] = None) -> int:
    if min_headroom_bytes is not None:
        return max(0, int(min_headroom_bytes))
    raw = envs.MOONCAKE_GPU_MIN_HEADROOM_GB.get()
    if is_zero_segment_spec(raw):
        return 0
    s = str(raw).strip()
    try:
        val_gb = float(s)
    except ValueError:
        return max(0, int(parse_storage_size(s)))
    if not math.isfinite(val_gb) or val_gb <= 0.0:
        return 0
    return int(val_gb * (1024**3))


def _resolve_gpu_segment_chunk_bytes(chunk_bytes: Optional[int] = None) -> int:
    if chunk_bytes is None:
        return DEFAULT_VRAM_MOUNT_CHUNK_BYTES
    return max(0, int(chunk_bytes))


def resolve_gpu_segment_bytes(
    device: torch.device,
    size_spec: Any = None,
    *,
    min_headroom_bytes: Optional[int] = None,
    mem_info_fn: Optional[Callable[[torch.device], Tuple[int, int]]] = None,
) -> int:
    """Resolve MOONCAKE_GPU_SEGMENT_SIZE (percentage of free HBM or fixed bytes) to 16 MiB-aligned bytes."""
    raw_spec = _resolve_raw_gpu_segment_spec(size_spec)
    if is_zero_segment_spec(raw_spec):
        return 0

    get_info = mem_info_fn or torch.cuda.mem_get_info
    free_bytes, _ = get_info(device)
    if free_bytes <= 0:
        return 0

    resolved_headroom = _resolve_min_headroom_bytes(min_headroom_bytes)
    headroom_cap = max(0, free_bytes - resolved_headroom)
    fraction_cap = int(free_bytes * MAX_SAFE_GPU_SEGMENT_MEM_FRACTION)
    effective_max_safe = min(fraction_cap, headroom_cap)
    if effective_max_safe < MOONCAKE_SEGMENT_ALIGN_BYTES:
        logger.info(
            "Skipping Mooncake GPU HBM segment on %s: free HBM %.2f GiB leaves %.2f GiB "
            "after %.2f GiB min headroom (< %.0f MiB alignment).",
            device,
            free_bytes / (1024**3),
            effective_max_safe / (1024**3),
            resolved_headroom / (1024**3),
            MOONCAKE_SEGMENT_ALIGN_BYTES / (1024**2),
        )
        return 0

    ratio = parse_segment_ratio(raw_spec)
    if ratio is not None:
        if ratio <= 0.0:
            return 0
        raw_target = int(free_bytes * min(ratio, MAX_SAFE_GPU_SEGMENT_MEM_FRACTION))
        target = min(raw_target, effective_max_safe)
    else:
        target = int(parse_storage_size(raw_spec))
        if target > effective_max_safe:
            logger.warning(
                "Requested MOONCAKE_GPU_SEGMENT_SIZE=%r (%.2f GiB) exceeds safe cap "
                "(%.2f GiB: min(%.0f%% free=%.2f GiB, free - %.2f GiB headroom=%.2f GiB)) "
                "on %s; clamping to %.2f GiB.",
                raw_spec,
                target / (1024**3),
                effective_max_safe / (1024**3),
                MAX_SAFE_GPU_SEGMENT_MEM_FRACTION * 100,
                fraction_cap / (1024**3),
                resolved_headroom / (1024**3),
                headroom_cap / (1024**3),
                device,
                effective_max_safe / (1024**3),
            )
            target = effective_max_safe

    return align_segment_bytes(target, align=MOONCAKE_SEGMENT_ALIGN_BYTES)


class MooncakeEmbeddingStore(MooncakeBaseStore, EmbeddingStore):
    _IO_LOCK_INIT_GUARD = threading.Lock()
    _hbm_segment_tensor: Optional[torch.Tensor] = None
    _hbm_mounted_chunks: Optional[List[MountedVramSegment]] = None
    _hbm_mounted_bytes: int = 0
    _segment_name: str = ""
    _replicate_config: Any = None
    _io_cond: Optional[threading.Condition] = None
    _active_io: int = 0
    _closing: bool = False
    _io_quiesce_timeout_s: float = 5.0

    def __init__(
        self,
        storage_config: Any = None,
        *,
        device_name: Optional[str] = None,
        extra_config: Optional[Dict[str, str]] = None,
        require_memcpy_disabled: bool = True,
    ):
        super().__init__()
        self._hbm_segment_tensor = None
        self._hbm_mounted_chunks = []
        self._hbm_mounted_bytes = 0
        self._segment_name = ""
        self._replicate_config = None
        self._io_cond = threading.Condition()
        self._active_io = 0
        self._closing = False

        MooncakeDistributedStore = self._import_mooncake_store()
        self.store = MooncakeDistributedStore()
        self.config = self._load_config(storage_config)
        if extra_config:
            if "protocol" in extra_config:
                self.config.protocol = str(extra_config["protocol"]).strip().lower()
            if "metadata_server" in extra_config:
                self.config.metadata_server = str(
                    extra_config["metadata_server"]
                ).strip()
            if "tenant_id" in extra_config:
                self.config.tenant_id = str(extra_config["tenant_id"]).strip()
            if "device_name" in extra_config:
                self.config.device_name = str(extra_config["device_name"]).strip()
        if str(self.config.protocol or "").strip().lower() != "rdma":
            self.config.device_name = ""
        elif device_name and not self.config.device_name:
            self.config.device_name = str(device_name).strip()
        if self.config.enable_egm_store_pool:
            # The positional setup() below mounts an ordinary host segment, which
            # NVLink peers on other nodes cannot read.
            raise ValueError(
                "enable_egm_store_pool is supported only by the HiCache Mooncake "
                "store. Unset MOONCAKE_ENABLE_EGM_STORE_POOL (or the key in the "
                "Mooncake config file) for the multimodal embedding cache."
            )

        use_dummy = bool(self.config.standalone_storage) or (
            not self.config.master_server_address
            and bool(self.config.client_server_address)
        )
        if self.config.standalone_storage and not self.config.client_server_address:
            raise ValueError(
                "client_server_address is required when standalone_storage=True."
            )
        if not use_dummy and self.config.master_server_address:
            os.environ.setdefault("MC_RPC_PROTOCOL", "tcp")

        setup_kwargs = {}
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_kwargs["tenant_id"] = self.config.tenant_id

        local_buf_size = int(
            self.config.local_buffer_size
            if self.config.local_buffer_size is not None
            else DEFAULT_LOCAL_BUFFER_SIZE
        )

        if (
            require_memcpy_disabled
            and not use_dummy
            and str(self.config.protocol or "").strip().lower() == "rdma"
        ):
            _assert_safe_mc_store_memcpy()
        try:
            if use_dummy:
                ret_code = self.store.setup_dummy(
                    local_buf_size,
                    local_buf_size,
                    self.config.client_server_address,
                    **setup_kwargs,
                )
            elif self.config.master_server_address:
                ret_code = self.store.setup(
                    self.config.local_hostname,
                    self.config.metadata_server,
                    self.config.global_segment_size,
                    local_buf_size,
                    self.config.protocol,
                    self.config.device_name,
                    self.config.master_server_address,
                    **setup_kwargs,
                )
            else:
                raise ValueError(
                    "Either master_server_address or client_server_address must be provided."
                )
        except TypeError as e:
            if "tenant_id" in setup_kwargs and "tenant_id" in str(e):
                raise RuntimeError(
                    "The installed Mooncake version does not support tenant_id "
                    "in MooncakeDistributedStore.setup(). Please upgrade "
                    "Mooncake to use non-default Mooncake tenants with SGLang."
                ) from e
            raise
        if ret_code != 0:
            self.store = None
            raise RuntimeError(f"Failed to setup Mooncake Embedding Store: {ret_code}")

        self._segment_name = self._resolve_segment_name()
        self._refresh_replicate_config()
        logger.info(
            "Mooncake Embedding Store initialized successfully "
            "(segment_name=%s, master=%s, client=%s, protocol=%s, "
            "global_segment_size=%d, prefer_local_segment=%s).",
            self._segment_name,
            self.config.master_server_address,
            self.config.client_server_address,
            self.config.protocol,
            self.config.global_segment_size,
            self._replicate_config is not None,
        )

    def _ensure_io_state(self) -> threading.Condition:
        cond = self._io_cond
        if cond is None:
            with self._IO_LOCK_INIT_GUARD:
                cond = self._io_cond
                if cond is None:
                    cond = threading.Condition()
                    self._io_cond = cond
                    if "_reg_lock" not in self.__dict__:
                        self._reg_lock = threading.RLock()
                    if "_registered_buffer_ptrs" not in self.__dict__:
                        self._registered_buffer_ptrs = set()
                    if "_buffer_sizes" not in self.__dict__:
                        self._buffer_sizes = {}
        return cond

    @contextlib.contextmanager
    def _io_scope(self) -> Iterator[None]:
        cond = self._ensure_io_state()
        with cond:
            if self._closing or self.store is None:
                raise RuntimeError("MooncakeEmbeddingStore is closing or closed")
            self._active_io += 1
        try:
            yield
        finally:
            with cond:
                self._active_io = max(0, self._active_io - 1)
                if self._active_io == 0:
                    cond.notify_all()

    def _wait_for_active_io(self, timeout: Optional[float] = None) -> bool:
        cond = self._ensure_io_state()
        wait_s = (
            float(self._io_quiesce_timeout_s)
            if timeout is None
            else max(0.0, float(timeout))
        )
        deadline = time.monotonic() + wait_s
        with cond:
            while self._active_io > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not cond.wait(timeout=remaining):
                    if self._active_io > 0:
                        return False
            return True

    def _resolve_segment_name(self) -> str:
        store = self.store
        if store is not None and hasattr(store, "get_hostname"):
            try:
                raw = store.get_hostname()
                if raw:
                    name = str(raw).strip()
                    if name:
                        return name
            except Exception:
                pass
        if self._segment_name:
            return self._segment_name
        cfg = self.config
        local_host = cfg.local_hostname if cfg is not None else None
        return str(local_host).strip() if local_host else ""

    @property
    def segment_name(self) -> str:
        return self._resolve_segment_name()

    def _has_local_mounted_segment(self) -> bool:
        return (
            self.mounted_gpu_segment_bytes + self.mounted_dram_segment_bytes
        ) > 0 and bool(self.segment_name)

    def _import_replicate_config_cls(self) -> Any:
        from mooncake.store import ReplicateConfig

        return ReplicateConfig

    def _refresh_replicate_config(self) -> Any:
        """Prefer this process's mounted local segment when > 0 B; else global master allocation."""
        if not self._has_local_mounted_segment():
            self._replicate_config = None
            return None
        try:
            ReplicateConfig = self._import_replicate_config_cls()
        except Exception:
            self._replicate_config = None
            return None

        local_name = self.segment_name
        rcfg = ReplicateConfig()
        rcfg.replica_num = 1
        if hasattr(rcfg, "preferred_segments"):
            rcfg.preferred_segments = [local_name]
            if hasattr(rcfg, "preferred_segment"):
                rcfg.preferred_segment = ""
        elif hasattr(rcfg, "preferred_segment"):
            rcfg.preferred_segment = local_name
        self._replicate_config = rcfg
        return rcfg

    def mount_gpu_segment(
        self,
        device: Any = "cuda",
        size_spec: Any = None,
        *,
        chunk_bytes: Optional[int] = None,
        min_headroom_bytes: Optional[int] = None,
    ) -> int:
        """Allocate and mount free GPU HBM directly into Mooncake Store as a peer RDMA segment.

        Hard safety invariants:
        - Strictly gated on ``protocol == rdma`` and an available CUDA device.
        - Refuses mounting if ``MC_STORE_MEMCPY`` or SSD offload is enabled.
        - If partial mount fails and rollback unmount also fails, retains the
          backing GPU tensor and mounted chunk tracking to prevent RDMA UAF.
        """
        if self._hbm_mounted_bytes > 0:
            return self._hbm_mounted_bytes
        if self.store is None:
            return 0
        if getattr(self.config, "standalone_storage", False):
            return 0

        proto = str(getattr(self.config, "protocol", "") or "").strip().lower()
        if proto != "rdma":
            logger.info(
                "Skipping Mooncake GPU HBM segment mount because protocol=%r != rdma "
                "(falling back to Host DRAM only).",
                proto,
            )
            return 0

        raw_spec = _resolve_raw_gpu_segment_spec(size_spec)
        if is_zero_segment_spec(raw_spec):
            return 0

        raw_memcpy = os.environ.get("MC_STORE_MEMCPY", "")
        if not is_safe_gpu_memcpy_env(raw_memcpy):
            raise ValueError(
                f"Refusing to mount GPU HBM segment while MC_STORE_MEMCPY={raw_memcpy!r} "
                "is not explicitly disabled (only '', '0', 'false', 'no', 'off' without "
                "whitespace are safe; CPU memcpy on CUDA HBM pointers would SIGSEGV)."
            )

        ssd_enabled = bool(
            getattr(self.config, "enable_ssd_offload", False)
        ) or _is_truthy_env_flag(os.environ.get("MOONCAKE_ENABLE_SSD_OFFLOAD", ""))
        if ssd_enabled:
            raise ValueError(
                "Refusing to mount GPU HBM segment while Mooncake SSD offload is enabled "
                "(eviction pwrite() on CUDA device pointers would SIGSEGV). "
                "Disable enable_ssd_offload / MOONCAKE_ENABLE_SSD_OFFLOAD or set "
                "MOONCAKE_GPU_SEGMENT_SIZE=0."
            )

        dev = _normalize_cuda_device(device)
        if dev is None:
            logger.info(
                "Skipping Mooncake GPU HBM segment mount because CUDA device is unavailable (device=%r).",
                device,
            )
            return 0

        seg_bytes = resolve_gpu_segment_bytes(
            dev, size_spec=raw_spec, min_headroom_bytes=min_headroom_bytes
        )
        if seg_bytes <= 0:
            logger.info(
                "Mooncake GPU HBM segment disabled or insufficient free HBM on %s (size_spec=%r).",
                dev,
                size_spec,
            )
            return 0

        resolved_chunk_bytes = _resolve_gpu_segment_chunk_bytes(chunk_bytes)
        tensor = torch.empty((seg_bytes,), dtype=torch.uint8, device=dev)
        torch.cuda.current_stream(dev).synchronize()
        location = f"cuda:{dev.index}"
        try:
            chunks = mount_cuda_segment_chunks(
                self.store,
                int(tensor.data_ptr()),
                seg_bytes,
                protocol="rdma",
                location=location,
                chunk_bytes=resolved_chunk_bytes,
            )
        except VramSegmentMountError as exc:
            if exc.retained_chunks:
                self._hbm_segment_tensor = tensor
                self._hbm_mounted_chunks = list(exc.retained_chunks)
                self._hbm_mounted_bytes = sum(c.size for c in exc.retained_chunks)
                _RETAINED_VRAM_SEGMENT_TENSORS.append(tensor)
            else:
                tensor = None
            raise
        except BaseException:
            tensor = None
            raise

        self._hbm_segment_tensor = tensor
        self._hbm_mounted_chunks = chunks
        self._hbm_mounted_bytes = sum(chunk.size for chunk in chunks)
        self._refresh_replicate_config()
        logger.info(
            "Mounted Mooncake GPU HBM segment on %s: %.2f GiB (%d B across %d chunk(s), "
            "prefer_local_segment=%s).",
            location,
            self._hbm_mounted_bytes / (1024**3),
            self._hbm_mounted_bytes,
            len(chunks),
            self._replicate_config is not None,
        )
        return self._hbm_mounted_bytes

    def unmount_gpu_segment(
        self,
        *,
        release_tensor: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """Quiesce active I/O and unmount all GPU HBM segment chunks from Mooncake Master.

        Returns True iff all mounted chunks were cleanly unmounted (or none were
        mounted). If active I/O fails to quiesce or ``unmount_segment`` fails,
        retains the backing HBM tensor and mounted chunk tracking to prevent UAF.
        """
        chunks = list(self._hbm_mounted_chunks or ())
        if not chunks:
            self._hbm_mounted_chunks = []
            self._hbm_mounted_bytes = 0
            self._refresh_replicate_config()
            if release_tensor:
                self._hbm_segment_tensor = None
            return True

        if not self._wait_for_active_io(timeout=timeout):
            logger.error(
                "Timed out waiting for %d active I/O op(s) before unmounting GPU HBM "
                "segment; retaining %.2f GiB HBM segment to prevent RDMA UAF.",
                self._active_io,
                self._hbm_mounted_bytes / (1024**3),
            )
            if (
                self._hbm_segment_tensor is not None
                and self._hbm_segment_tensor not in _RETAINED_VRAM_SEGMENT_TENSORS
            ):
                _RETAINED_VRAM_SEGMENT_TENSORS.append(self._hbm_segment_tensor)
            self._replicate_config = None
            return False

        if (
            self._hbm_segment_tensor is not None
            and self._hbm_segment_tensor.is_cuda
            and torch.cuda.is_available()
        ):
            try:
                torch.cuda.synchronize(self._hbm_segment_tensor.device)
            except Exception:
                logger.error(
                    "Failed to synchronize CUDA device before unmounting GPU HBM "
                    "segment; retaining HBM segment to prevent UAF.",
                    exc_info=True,
                )
                if self._hbm_segment_tensor not in _RETAINED_VRAM_SEGMENT_TENSORS:
                    _RETAINED_VRAM_SEGMENT_TENSORS.append(self._hbm_segment_tensor)
                self._replicate_config = None
                return False

        rc = unmount_cuda_segment_chunks(self.store, chunks)
        if rc != 0:
            # Peers may still hold the RDMA mapping; leaking beats a use-after-free.
            logger.error(
                "Mooncake unmount_segment of GPU HBM failed (rc=%d); leaking %.2f GiB "
                "HBM segment and retaining chunk tracking to prevent RDMA UAF.",
                rc,
                self._hbm_mounted_bytes / (1024**3),
            )
            if (
                self._hbm_segment_tensor is not None
                and self._hbm_segment_tensor not in _RETAINED_VRAM_SEGMENT_TENSORS
            ):
                _RETAINED_VRAM_SEGMENT_TENSORS.append(self._hbm_segment_tensor)
            self._replicate_config = None
            return False

        self._hbm_mounted_chunks = []
        self._hbm_mounted_bytes = 0
        self._refresh_replicate_config()
        if release_tensor:
            self._hbm_segment_tensor = None
        return True

    @property
    def mounted_gpu_segment_bytes(self) -> int:
        return int(self._hbm_mounted_bytes or 0)

    @property
    def mounted_dram_segment_bytes(self) -> int:
        cfg = self.config
        return (
            int(getattr(cfg, "global_segment_size", 0) or 0) if cfg is not None else 0
        )

    def _load_config(self, storage_config: Any = None) -> MooncakeStoreConfig:
        if isinstance(storage_config, MooncakeStoreConfig):
            return storage_config

        mm_cfg = _load_mm_mooncake_dict(storage_config)
        if mm_cfg is None:
            if storage_config is not None:
                raise ValueError(
                    "MooncakeEmbeddingStore storage_config must provide "
                    "'master_server_address' or 'client_server_address'."
                )
            master = envs.SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER.get().strip()
            if not master:
                if envs.MOONCAKE_ENABLE_EGM_STORE_POOL.get():
                    raise ValueError(
                        "enable_egm_store_pool is supported only by the HiCache "
                        "Mooncake store. Unset MOONCAKE_ENABLE_EGM_STORE_POOL (or "
                        "the key in the Mooncake config file) for the multimodal "
                        "embedding cache."
                    )
                raise ValueError(
                    "MooncakeEmbeddingStore requires explicit storage_config or "
                    "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER (MOONCAKE_MASTER / "
                    "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH are intentionally ignored "
                    "in context-free construction to isolate the multimodal cache "
                    "from KV HiCache)."
                )
            extra = parse_mm_global_cache_extra_config(
                envs.SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG.get().strip() or None
            )
            protocol = extra.get("protocol") or "rdma"
            mm_cfg = {
                "master_server_address": master,
                "protocol": protocol,
                "metadata_server": extra.get("metadata_server") or "P2PHANDSHAKE",
                "device_name": extra.get("ib_device", "") if protocol == "rdma" else "",
                "tenant_id": extra.get("tenant_id") or DEFAULT_TENANT_ID,
                "global_segment_size": 0,
            }

        resolved = dict(mm_cfg)
        local_hostname = resolved.get("local_hostname")
        if not local_hostname or local_hostname == "localhost":
            if (
                envs.MOONCAKE_LOCAL_HOSTNAME.is_set()
                and envs.MOONCAKE_LOCAL_HOSTNAME.get()
                and envs.MOONCAKE_LOCAL_HOSTNAME.get() != "localhost"
            ):
                local_hostname = envs.MOONCAKE_LOCAL_HOSTNAME.get()
            else:
                local_hostname = (
                    _resolve_route_ip(resolved.get("master_server_address"))
                    or envs.MOONCAKE_LOCAL_HOSTNAME.default
                )
        resolved["local_hostname"] = local_hostname
        if resolved.get("device_name") is None:
            resolved.pop("device_name", None)
        else:
            resolved["device_name"] = str(resolved["device_name"])
        if (
            "master_metrics_port" in resolved
            and resolved["master_metrics_port"] is not None
        ):
            resolved["master_metrics_port"] = int(resolved["master_metrics_port"])
        for bkey in (
            "check_server",
            "standalone_storage",
            "enable_ssd_offload",
            "enable_egm_store_pool",
        ):
            if bkey in resolved and resolved[bkey] is not None:
                resolved[bkey] = _parse_bool_flag(resolved[bkey], key=bkey)
        resolved.setdefault("protocol", "rdma")
        resolved.setdefault("enable_egm_store_pool", False)
        resolved.setdefault("hbm_segment_size", 0)
        resolved.setdefault("egm_numa_nodes", None)

        has_explicit_seg = (
            "global_segment_size" in resolved
            and resolved["global_segment_size"] is not None
        )
        resolved_seg_bytes = 0
        if has_explicit_seg:
            raw_seg = resolved.pop("global_segment_size")
            if not is_zero_segment_spec(raw_seg):
                resolved_seg_bytes = int(parse_storage_size(raw_seg))
        else:
            resolved.pop("global_segment_size", None)

        # Construct via load_from_extra_config with explicit defaults so HiCache
        # MOONCAKE_* env vars stay isolated.
        cfg = MooncakeStoreConfig.load_from_extra_config(resolved)
        if not envs.MOONCAKE_LOCAL_HOSTNAME.is_set() and not os.getenv(
            "LOCAL_HOSTNAME"
        ):
            cfg.local_hostname = local_hostname
        if has_explicit_seg:
            cfg.global_segment_size = resolved_seg_bytes
        return cfg

    def export_client_config(self) -> Dict[str, Any]:
        return {
            "master_server_address": self.config.master_server_address,
            "client_server_address": self.config.client_server_address,
            "metadata_server": self.config.metadata_server,
            "protocol": self.config.protocol,
            "tenant_id": self.config.tenant_id,
            "check_server": False,
            "standalone_storage": bool(self.config.standalone_storage),
            "enable_ssd_offload": False,
        }

    def close(self, timeout: Optional[float] = None) -> bool:
        # Strict anti-UAF teardown invariant:
        # 0) Mark closing and quiesce all in-flight PUT/GET/EXIST RPCs ->
        # 1) UnmountSegment(hbm_chunks) (check ret == 0) ->
        # 2) unregister local RDMA buffers (check ret == 0) ->
        # 3) store.close() ->
        # 4) free _hbm_segment_tensor ONLY if unmount and store teardown succeeded.
        cond = self._ensure_io_state()
        with cond:
            self._closing = True
        if not self._wait_for_active_io(timeout=timeout):
            logger.error(
                "Timed out waiting for %d active MooncakeEmbeddingStore I/O op(s) "
                "during close(); retaining store, mounted segments, and registered "
                "buffers to prevent RDMA UAF.",
                self._active_io,
            )
            if (
                self._hbm_segment_tensor is not None
                and self._hbm_segment_tensor not in _RETAINED_VRAM_SEGMENT_TENSORS
            ):
                _RETAINED_VRAM_SEGMENT_TENSORS.append(self._hbm_segment_tensor)
            return False

        unmounted_ok = self.unmount_gpu_segment(release_tensor=False, timeout=0.0)
        unreg_ok = True
        if self.store is not None:
            unreg_ok = self._unregister_buffers()

        if not unmounted_ok or not unreg_ok:
            logger.error(
                "MooncakeEmbeddingStore.close() retaining store resources "
                "(unmounted_ok=%s, unreg_ok=%s) to prevent RDMA UAF.",
                unmounted_ok,
                unreg_ok,
            )
            return False

        if self.store is not None:
            try:
                self.store.close()
            except Exception:
                logger.error(
                    "MooncakeDistributedStore.close() raised exception; retaining "
                    "backing HBM tensor if any to prevent UAF.",
                    exc_info=True,
                )
                if (
                    self._hbm_segment_tensor is not None
                    and self._hbm_segment_tensor not in _RETAINED_VRAM_SEGMENT_TENSORS
                ):
                    _RETAINED_VRAM_SEGMENT_TENSORS.append(self._hbm_segment_tensor)
                return False
            self.store = None

        self._hbm_segment_tensor = None
        return True

    def get_key(self, mm_hash: str) -> str:
        return f"emb_{mm_hash}"

    def _invoke_put_with_replicate_cfg(
        self,
        raw_put_fn: Callable[..., List[int]],
        keys: List[str],
        ptrs: List[Any],
        sizes: List[Any],
    ) -> List[int]:
        rcfg = self._replicate_config
        if rcfg is not None:
            try:
                return raw_put_fn(keys, ptrs, sizes, rcfg)
            except TypeError:
                pass
        return raw_put_fn(keys, ptrs, sizes)

    def batch_get(
        self, hashes: List[str], ptrs: List[int], sizes: List[int]
    ) -> List[bool]:
        with self._io_scope():
            keys = [self.get_key(h) for h in hashes]
            results = self.store.batch_get_into(keys, ptrs, sizes)
            return [res > 0 for res in results]

    def batch_put(
        self,
        hashes: List[str],
        ptrs: List[int],
        sizes: List[int],
        *,
        skip_exist_check: bool = False,
    ) -> List[bool]:
        with self._io_scope():
            return self._batch_put_with_lease(
                hashes,
                ptrs,
                sizes,
                lambda k, p, s: self._invoke_put_with_replicate_cfg(
                    self.store.batch_put_from, k, p, s
                ),
                skip_exist_check=skip_exist_check,
            )

    def _batch_put_with_lease(
        self,
        hashes: List[str],
        ptrs: List[Any],
        sizes: List[Any],
        put_fn,
        *,
        skip_exist_check: bool = False,
    ) -> List[bool]:
        keys = [self.get_key(h) for h in hashes]
        exists = (
            [0] * len(keys) if skip_exist_check else self.store.batch_is_exist(keys)
        )
        put_keys, put_ptrs, put_sizes, put_indices = [], [], [], []
        success_map = [True] * len(hashes)

        for i, status in enumerate(exists):
            if status != 1:
                put_keys.append(keys[i])
                put_ptrs.append(ptrs[i])
                put_sizes.append(sizes[i])
                put_indices.append(i)

        if not put_keys:
            return success_map
        return self._put_and_grant_lease(
            put_keys, put_ptrs, put_sizes, put_indices, success_map, put_fn
        )

    def _put_and_grant_lease(
        self,
        put_keys: List[str],
        put_ptrs: List[Any],
        put_sizes: List[Any],
        put_indices: List[int],
        success_map: List[bool],
        put_fn,
    ) -> List[bool]:
        results = put_fn(put_keys, put_ptrs, put_sizes)
        # Mooncake MasterService::PutEnd initializes read lease to 0ms (immediately
        # evictable before PP0 calls Get), whereas BatchExistKey grants
        # `default_kv_lease_ttl`. One batched `batch_is_exist` RPC both grants a
        # full read lease to newly written keys and reconciles concurrent
        # OBJECT_ALREADY_EXISTS puts across DP workers.
        rechecked = self.store.batch_is_exist(put_keys)
        if len(rechecked) != len(put_keys):
            for i, res in enumerate(results):
                success_map[put_indices[i]] = res == 0
            return success_map

        evicted_race_sub: List[int] = []
        for i, (orig_idx, res, ex) in enumerate(zip(put_indices, results, rechecked)):
            if ex == 1:
                success_map[orig_idx] = True
            else:
                success_map[orig_idx] = False
                if res == 0:
                    evicted_race_sub.append(i)

        if evicted_race_sub:
            r_keys = [put_keys[i] for i in evicted_race_sub]
            r_ptrs = [put_ptrs[i] for i in evicted_race_sub]
            r_sizes = [put_sizes[i] for i in evicted_race_sub]
            put_fn(r_keys, r_ptrs, r_sizes)
            r_ex = self.store.batch_is_exist(r_keys)
            if len(r_ex) == len(r_keys):
                for sub_i, ex in zip(evicted_race_sub, r_ex):
                    success_map[put_indices[sub_i]] = ex == 1
        return success_map

    def batch_is_exist(self, hashes: List[str]) -> List[bool]:
        with self._io_scope():
            keys = [self.get_key(h) for h in hashes]
            results = self.store.batch_is_exist(keys)
            return [res == 1 for res in results]

    def batch_get_into_multi_buffers(
        self,
        hashes: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
    ) -> List[bool]:
        with self._io_scope():
            keys = [self.get_key(h) for h in hashes]
            results = self.store.batch_get_into_multi_buffers(keys, ptrs, sizes)
            return [res > 0 for res in results]

    def batch_put_from_multi_buffers(
        self,
        hashes: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
        *,
        skip_exist_check: bool = False,
    ) -> List[bool]:
        with self._io_scope():
            return self._batch_put_with_lease(
                hashes,
                ptrs,
                sizes,
                lambda k, p, s: self._invoke_put_with_replicate_cfg(
                    self.store.batch_put_from_multi_buffers, k, p, s
                ),
                skip_exist_check=skip_exist_check,
            )
