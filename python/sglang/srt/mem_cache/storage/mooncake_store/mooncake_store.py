import contextlib
import ctypes
import json
import logging
import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, List, Mapping, Optional, Tuple

import requests
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    SidecarPoolSpec,
    disabled_l3_layout,
    l3_page_span,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.pool_host import HostKVCache, HostTensorAllocator
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_hbm_segment import (
    MooncakeHbmSegment,
    parse_hbm_segment_size,
    resolve_hbm_segment_bytes,
)
from sglang.srt.observability.metrics_collector import StorageMetrics
from sglang.srt.runtime_context import get_schedule

DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024  # 16 MB
SETUP_TIMEOUT = 600  # 10min
DEFAULT_TENANT_ID = "default"

logger = logging.getLogger(__name__)


class MooncakeHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        from mooncake.store import MooncakeHostMemAllocator

        self.allocator = MooncakeHostMemAllocator()
        self.ptr = None

    def allocate(
        self, dims: tuple, dtype: torch.dtype, device: str = "cpu"
    ) -> torch.Tensor:
        """
        Allocates memory using MooncakeHostMemAllocator and wraps it in a PyTorch tensor.
        """
        self.dims = dims
        self.dtype = dtype
        size = 1
        for d in dims:
            size *= d
        size *= torch.tensor([], dtype=self.dtype).element_size()
        ptr_int = self.allocator.alloc(size)
        if not ptr_int:
            raise RuntimeError(
                f"MooncakeHostMemAllocator.alloc returned a null pointer for "
                f"{size / 1024**3:.3f} GB ({size} bytes); the mooncake host memory "
                f"allocator could not map the segment (check host memory "
                f"availability and the mooncake allocator logs)."
            )
        self.ptr = ptr_int
        c_type = ctypes.c_byte * size
        c_array = c_type.from_address(ptr_int)

        tensor = torch.frombuffer(c_array, dtype=torch.uint8, count=size)

        if dtype != torch.uint8:
            element_size = torch.tensor([], dtype=dtype).element_size()
            assert size % element_size == 0, "Size must be divisible by element size"
            tensor = tensor.view(dtype)

        return tensor.view(dims)


def _parse_global_segment_size(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s.endswith("gb"):
            num = s[:-2].strip()
            if not num:
                raise ValueError(
                    "Invalid global_segment_size: missing number before 'gb'"
                )
            return int(num) * 1024 * 1024 * 1024
        return int(s)
    return int(value)


def _parse_local_buffer_size(value: Any) -> int:
    message = (
        "Mooncake local_buffer_size must be a non-negative integer in bytes "
        "or a GB string"
    )
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(message)
        size = int(value)
    elif isinstance(value, (int, str)):
        try:
            size = _parse_global_segment_size(value)
        except ValueError as exc:
            raise ValueError(message) from exc
    else:
        raise ValueError(message)
    if size < 0:
        raise ValueError(message)
    return size


def _normalize_tenant_id(value) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    tenant_id = str(value).strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _normalize_egm_numa_nodes(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return ",".join(str(node) for node in value)
    text = str(value).strip()
    return text if text else None


def _mooncake_supports_egm_store_pool(store_cls) -> bool:
    # setup(config) ignores keys it does not know, so an older Mooncake would
    # build an ordinary pool; its pybind docstring lists the supported keys.
    return "enable_egm_store_pool" in (store_cls.setup.__doc__ or "")


def _current_gpu_host_numa_node() -> Optional[int]:
    # Only a hint for the default egm_numa_nodes: the caller falls back to
    # Mooncake's "auto" on None, so a missing cuda-bindings package, a driver
    # too old to know the attribute, or a failed query must not abort setup.
    try:
        from cuda.bindings import driver

        err, node = driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
            torch.cuda.current_device(),
        )
    except Exception as e:
        logger.debug("Host NUMA probe of the current GPU failed: %r", e)
        return None
    if err != driver.CUresult.CUDA_SUCCESS or node < 0:
        return None
    return node


def _resolve_egm_numa_nodes(configured: Optional[str]) -> str:
    if configured is not None:
        return configured
    # Keep each rank's segment on its own GPU's socket; Mooncake's "auto"
    # spreads it over the nodes of every GPU the process can see.
    node = _current_gpu_host_numa_node()
    if node is None:
        logger.warning(
            "Could not read the host NUMA node of the current GPU; "
            "using egm_numa_nodes='auto'."
        )
        return "auto"
    return str(node)


def _parse_replica_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Mooncake {name} must be an integer")
    return value


@dataclass
class MooncakeStoreConfig:
    local_hostname: str
    metadata_server: str
    global_segment_size: int
    protocol: str
    device_name: str
    master_server_address: str
    master_metrics_port: int
    check_server: bool
    standalone_storage: bool
    client_server_address: str
    enable_ssd_offload: bool = False
    ssd_offload_path: Optional[str] = None
    tenant_id: str = DEFAULT_TENANT_ID
    # TCP and other staged GPU transports need space for in-flight transfers.
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    enable_egm_store_pool: bool = False
    egm_numa_nodes: Optional[str] = None
    # Per-rank device memory lent to the pool: bytes, or "auto" for the free
    # memory beyond total * (1 - mem_fraction_static) once the engine is up.
    hbm_segment_size: int | str = 0

    def __post_init__(self):
        self.local_buffer_size = _parse_local_buffer_size(self.local_buffer_size)

    @staticmethod
    def _resolve_local_hostname(overrides: Optional[dict] = None) -> str:
        """Resolve local_hostname for the current process.

        Process environment takes precedence over config overrides so multi-node
        runtime attach can broadcast shared extra_config while each node uses its
        own MOONCAKE_LOCAL_HOSTNAME / LOCAL_HOSTNAME.
        """
        if envs.MOONCAKE_LOCAL_HOSTNAME.is_set():
            return envs.MOONCAKE_LOCAL_HOSTNAME.get()
        local_hostname = os.getenv("LOCAL_HOSTNAME")
        if local_hostname:
            return local_hostname
        if overrides is not None:
            value = overrides.get("local_hostname")
            if value:
                return value
        return envs.MOONCAKE_LOCAL_HOSTNAME.default

    def device_name_for_rank(self, tp_rank: int) -> str:
        device_name = self.device_name
        if device_name and device_name.strip().startswith("{"):
            try:
                device_config = json.loads(device_name)
                return device_config.get(str(tp_rank), "")
            except (json.JSONDecodeError, AttributeError):
                logger.warning("Failed to parse device_name as JSON: %s", device_name)
                return ""
        return device_name

    @staticmethod
    def from_file() -> "MooncakeStoreConfig":
        """Load the config from a JSON file."""
        if not envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.is_set():
            raise RuntimeError(
                f"Config file path not set. Please set {envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.name}"
            )
        file_path = envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.get()
        try:
            with open(file_path) as fin:
                config = json.load(fin)
        except Exception as e:
            raise RuntimeError(f"Failed to load config from {file_path}: {str(e)}")

        if (
            "master_server_address" not in config
            and "client_server_address" not in config
        ):
            raise ValueError(
                "Either master_server_address or client_server_address is required in config file"
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(config),
            metadata_server=config.get(
                "metadata_server", envs.MOONCAKE_TE_META_DATA_SERVER.default
            ),
            global_segment_size=_parse_global_segment_size(
                config.get(
                    "global_segment_size", envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.default
                )
            ),
            # Fall back to MOONCAKE_PROTOCOL (not its default) so an image or
            # deployment that sets it, e.g. MOONCAKE_PROTOCOL=efa, is honored
            # when the config file omits "protocol".
            protocol=config.get("protocol", envs.MOONCAKE_PROTOCOL.get()),
            device_name=config.get("device_name", envs.MOONCAKE_DEVICE.default),
            master_server_address=config.get(
                "master_server_address", envs.MOONCAKE_MASTER.default
            ),
            master_metrics_port=config.get(
                "master_metrics_port", envs.MOONCAKE_MASTER_METRICS_PORT.default
            ),
            check_server=config.get("check_server", envs.MOONCAKE_CHECK_SERVER.default),
            standalone_storage=config.get(
                "standalone_storage", envs.MOONCAKE_STANDALONE_STORAGE.default
            ),
            client_server_address=config.get(
                "client_server_address", envs.MOONCAKE_CLIENT.default
            ),
            enable_ssd_offload=config.get(
                "enable_ssd_offload", envs.MOONCAKE_ENABLE_SSD_OFFLOAD.default
            ),
            ssd_offload_path=config.get(
                "ssd_offload_path", envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.default
            ),
            tenant_id=_normalize_tenant_id(
                config.get("tenant_id", envs.MOONCAKE_TENANT_ID.default)
            ),
            hbm_segment_size=parse_hbm_segment_size(
                config.get("hbm_segment_size", envs.MOONCAKE_HBM_SEGMENT_SIZE.get())
            ),
            local_buffer_size=config.get(
                "local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE
            ),
            # Like "protocol", fall back to the env vars when the keys are omitted.
            enable_egm_store_pool=envs.MOONCAKE_ENABLE_EGM_STORE_POOL.parse(
                str(
                    config.get(
                        "enable_egm_store_pool",
                        envs.MOONCAKE_ENABLE_EGM_STORE_POOL.get(),
                    )
                ).strip()
            ),
            egm_numa_nodes=_normalize_egm_numa_nodes(
                config.get("egm_numa_nodes", envs.MOONCAKE_EGM_NUMA_NODES.get())
            ),
        )

    @staticmethod
    def load_from_env() -> "MooncakeStoreConfig":
        """Load config from a file specified in the environment variable.
        export MOONCAKE_MASTER=10.13.3.232:50051
        export MOONCAKE_PROTOCOL="rdma"
        export MOONCAKE_DEVICE=""
        export MOONCAKE_TE_META_DATA_SERVER="P2PHANDSHAKE"
        """
        # other required environment variables...
        if not envs.MOONCAKE_MASTER.is_set() and not envs.MOONCAKE_CLIENT.is_set():
            raise ValueError(
                "Either the environment variable 'MOONCAKE_MASTER' or 'MOONCAKE_CLIENT' is not set."
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(),
            metadata_server=envs.MOONCAKE_TE_META_DATA_SERVER.get(),
            global_segment_size=_parse_global_segment_size(
                envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.get()
            ),
            protocol=envs.MOONCAKE_PROTOCOL.get(),
            device_name=envs.MOONCAKE_DEVICE.get(),
            master_server_address=envs.MOONCAKE_MASTER.get(),
            master_metrics_port=envs.MOONCAKE_MASTER_METRICS_PORT.get(),
            check_server=envs.MOONCAKE_CHECK_SERVER.get(),
            standalone_storage=envs.MOONCAKE_STANDALONE_STORAGE.get(),
            client_server_address=envs.MOONCAKE_CLIENT.get(),
            enable_ssd_offload=envs.MOONCAKE_ENABLE_SSD_OFFLOAD.get(),
            ssd_offload_path=envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.get(),
            tenant_id=_normalize_tenant_id(envs.MOONCAKE_TENANT_ID.get()),
            hbm_segment_size=parse_hbm_segment_size(
                envs.MOONCAKE_HBM_SEGMENT_SIZE.get()
            ),
            enable_egm_store_pool=envs.MOONCAKE_ENABLE_EGM_STORE_POOL.get(),
            egm_numa_nodes=_normalize_egm_numa_nodes(
                envs.MOONCAKE_EGM_NUMA_NODES.get()
            ),
        )

    @staticmethod
    def load_from_extra_config(extra_config: dict) -> "MooncakeStoreConfig":
        """Load config from extra_config dictionary."""
        if (
            "master_server_address" not in extra_config
            and "client_server_address" not in extra_config
        ):
            raise ValueError(
                "Either master_server_address or client_server_address is required in extra_config"
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(extra_config),
            metadata_server=extra_config.get(
                "metadata_server", envs.MOONCAKE_TE_META_DATA_SERVER.default
            ),
            global_segment_size=_parse_global_segment_size(
                extra_config.get(
                    "global_segment_size", envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.default
                )
            ),
            # See from_file(): honor MOONCAKE_PROTOCOL when "protocol" is omitted.
            protocol=extra_config.get("protocol", envs.MOONCAKE_PROTOCOL.get()),
            device_name=extra_config.get("device_name", envs.MOONCAKE_DEVICE.default),
            master_server_address=extra_config.get(
                "master_server_address", envs.MOONCAKE_MASTER.default
            ),
            master_metrics_port=extra_config.get(
                "master_metrics_port", envs.MOONCAKE_MASTER_METRICS_PORT.default
            ),
            check_server=extra_config.get(
                "check_server", envs.MOONCAKE_CHECK_SERVER.default
            ),
            standalone_storage=extra_config.get(
                "standalone_storage", envs.MOONCAKE_STANDALONE_STORAGE.default
            ),
            client_server_address=extra_config.get(
                "client_server_address", envs.MOONCAKE_CLIENT.default
            ),
            enable_ssd_offload=extra_config.get(
                "enable_ssd_offload", envs.MOONCAKE_ENABLE_SSD_OFFLOAD.default
            ),
            ssd_offload_path=extra_config.get(
                "ssd_offload_path", envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.default
            ),
            tenant_id=_normalize_tenant_id(
                extra_config.get("tenant_id", envs.MOONCAKE_TENANT_ID.default)
            ),
            hbm_segment_size=parse_hbm_segment_size(
                extra_config.get(
                    "hbm_segment_size", envs.MOONCAKE_HBM_SEGMENT_SIZE.get()
                )
            ),
            local_buffer_size=extra_config.get(
                "local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE
            ),
            # Like "protocol", fall back to the env vars when the keys are omitted.
            enable_egm_store_pool=envs.MOONCAKE_ENABLE_EGM_STORE_POOL.parse(
                str(
                    extra_config.get(
                        "enable_egm_store_pool",
                        envs.MOONCAKE_ENABLE_EGM_STORE_POOL.get(),
                    )
                ).strip()
            ),
            egm_numa_nodes=_normalize_egm_numa_nodes(
                extra_config.get("egm_numa_nodes", envs.MOONCAKE_EGM_NUMA_NODES.get())
            ),
        )


def load_mooncake_store_config(extra_config: Optional[dict]) -> MooncakeStoreConfig:
    """Resolve the store config from extra_config, the config file, or the env."""
    if extra_config and (
        extra_config.get("master_server_address") is not None
        or extra_config.get("client_server_address") is not None
    ):
        config = MooncakeStoreConfig.load_from_extra_config(extra_config)
        logger.info("Mooncake Configuration loaded from extra_config successfully.")

    elif envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.is_set():
        config = MooncakeStoreConfig.from_file()
        logger.info("Mooncake Configuration loaded from file successfully.")

    else:
        config = MooncakeStoreConfig.load_from_env()
        logger.info("Mooncake Configuration loaded from env successfully.")

    # The EGM, HBM, and local buffer keys configure this rank's own client/segments,
    # so an explicit value in extra_config applies even when the endpoint comes
    # from a file or env.
    if extra_config:
        if "local_buffer_size" in extra_config:
            config.local_buffer_size = _parse_local_buffer_size(
                extra_config["local_buffer_size"]
            )
        if "enable_egm_store_pool" in extra_config:
            config.enable_egm_store_pool = envs.MOONCAKE_ENABLE_EGM_STORE_POOL.parse(
                str(extra_config["enable_egm_store_pool"]).strip()
            )
        if "egm_numa_nodes" in extra_config:
            config.egm_numa_nodes = _normalize_egm_numa_nodes(
                extra_config["egm_numa_nodes"]
            )
        if "hbm_segment_size" in extra_config:
            config.hbm_segment_size = parse_hbm_segment_size(
                extra_config["hbm_segment_size"]
            )

    return config


class MooncakeBaseStore:
    def __init__(self):
        self.store = None
        self.config = None
        self.hbm_segment = None

    def _import_mooncake_store(self):
        try:
            from mooncake.store import MooncakeDistributedStore

            return MooncakeDistributedStore
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://kvcache-ai.github.io/Mooncake/getting_started/build.html "
                "to run SGLang with MooncakeConnector."
            ) from e

    def _replicate_config_supports(self, field: str) -> bool:
        cls = getattr(self, "_replicate_config_cls", None)
        if cls is None:
            return False
        if hasattr(cls, field):
            return True
        try:
            return hasattr(cls(), field)
        except Exception:
            return False

    def _import_mooncake_group_semantics(self):
        try:
            from mooncake.store import ReplicateConfig
        except ImportError:
            return None, False

        supports_group_ids = hasattr(ReplicateConfig, "group_ids")
        if not supports_group_ids:
            try:
                supports_group_ids = hasattr(ReplicateConfig(), "group_ids")
            except Exception:
                supports_group_ids = False
        return ReplicateConfig, supports_group_ids

    def _load_config(self, storage_config: Any = None):
        return load_mooncake_store_config(
            getattr(storage_config, "extra_config", None) if storage_config else None
        )

    def register_buffer(self, tensor: torch.Tensor):
        if self.store is None:
            raise RuntimeError("Mooncake store is not initialized.")
        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        if size == 0:
            # conv-only models have a 0-element ssm state; nothing to register
            return
        ret_code = self.store.register_buffer(ptr, size)
        if ret_code != 0:
            logger.error(f"Failed to register buffer, error code: {ret_code}")
            raise RuntimeError(
                f"Failed to register buffer to Mooncake Store, error code: {ret_code}"
            )

    @cached_property
    def _has_request_context_support(self) -> bool:
        """Check if the installed MooncakeDistributedStore supports request context propagation.

        Result is cached on first access since the installed Mooncake
        version is fixed for the lifetime of the process. Storage methods are
        sometimes exercised on partially built instances in unit tests, so a
        missing ``store`` is treated as *no support* rather than an error.
        """
        store = getattr(self, "store", None)
        return store is not None and hasattr(type(store), "set_request_context")

    def set_request_context(
        self,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        caller_id: Optional[str] = None,
        caller_role: Optional[str] = None,
    ):
        """Set per-request context on the calling thread.

        The context is propagated as an out-of-band attachment on subsequent
        store RPC calls (put, get, batch operations, etc.) and logged by the
        Mooncake master.  Fields left as None keep their previous value (or
        remain empty on the first call).

        Args:
            request_id: Application-level correlation id.
            trace_id: Distributed trace id.
            span_id: Current span id.
            parent_span_id: Parent span id.
            caller_id: Which dummy-client / TP rank issued the RPC (which
                client). always-on, independent of tracing.
            caller_role: Caller's thread role, e.g. prefetch / backup. Which
                thread within the client. always-on, independent of tracing.
        """
        store = getattr(self, "store", None)
        if store is None:
            return
        if not self._has_request_context_support:
            return
        store.set_request_context(
            request_id=request_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            caller_id=caller_id,
            caller_role=caller_role,
        )

    def clear_request_context(self):
        """Clear the per-request context on the calling thread."""
        store = getattr(self, "store", None)
        if store is None:
            return
        if not self._has_request_context_support:
            return
        store.clear_request_context()

    @contextlib.contextmanager
    def request_context(
        self,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        caller_id: Optional[str] = None,
        caller_role: Optional[str] = None,
    ):
        """Context manager that sets request context for the duration of the block.

        Usage::

            with store.request_context(request_id="req-001", trace_id="trace-abc"):
                store.put(key, value)
            # context is automatically cleared after the block
        """
        self.set_request_context(
            request_id=request_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            caller_id=caller_id,
            caller_role=caller_role,
        )
        try:
            yield
        finally:
            self.clear_request_context()


class MooncakeStore(HiCacheStorage, MooncakeBaseStore):
    direct_tp_suffixes: tuple[str, ...] = ()
    linker_pool_suffixes: Mapping[PoolName, list[str]] | None = None
    replica_num: int = 1
    dfs_replica_num: int = 0
    _use_custom_replica_config: bool = False
    pieceput = None

    @staticmethod
    def _standalone_required_bytes(mem_pool: Any) -> int:
        """Compute total bytes of host buffers that must be visible to the real client.

        In standalone (dummy client) mode, the real mooncake_client process needs
        to map any host buffers we will later pass by pointer via register_buffer().
        For hybrid models, that includes KV + sidecar pools (e.g. Mamba temporal/conv).
        """
        # Prefer a generic "hybrid pool" accessor when present.
        total = 0
        seen_ptrs: set[int] = set()

        def _add_tensor(t: Optional[torch.Tensor]):
            nonlocal total
            if t is None:
                return
            try:
                ptr = int(t.data_ptr())
            except Exception:
                return
            if ptr in seen_ptrs:
                return
            seen_ptrs.add(ptr)
            total += int(t.numel() * t.element_size())

        # Always include the anchor KV buffer if present.
        _add_tensor(getattr(mem_pool, "kv_buffer", None))

        # HostPoolGroup: include each pool's hybrid buffers when available.
        entries = getattr(mem_pool, "entries", None)
        if entries:
            for entry in entries:
                host_pool = getattr(entry, "host_pool", None)
                if host_pool is None:
                    continue
                # KV pool anchor memory is already covered, but harmless if added twice.
                _add_tensor(getattr(host_pool, "kv_buffer", None))
                for buf in getattr(host_pool, "get_hybrid_pool_buffer", lambda: [])():
                    _add_tensor(buf)
            return total

        # Single HostKVCache-like pool: add its sidecar buffers if any.
        for buf in getattr(mem_pool, "get_hybrid_pool_buffer", lambda: [])():
            _add_tensor(buf)
        return total

    def __init__(
        self, storage_config: HiCacheStorageConfig, mem_pool: HostKVCache = None
    ):
        if getattr(storage_config, "unified_pool_plans", None) is not None:
            raise NotImplementedError(
                "Unified storage for DSA and DeepSeek V4/V4.1 native pools "
                "requires the file backend."
            )
        MooncakeBaseStore.__init__(self)
        self.dcp_size = storage_config.dcp_size
        MooncakeDistributedStore = self._import_mooncake_store()
        self._replicate_config_cls, self._supports_group_ids = (
            self._import_mooncake_group_semantics()
        )
        # Mooncake builds with ReplicateConfig.session_ids publish the writing
        # session on their stored KV events.
        self._supports_session_ids = self._replicate_config_supports("session_ids")
        try:
            self.store = MooncakeDistributedStore()

            self.config = self._load_config(storage_config)
            self._validate_egm_store_pool(store_cls=MooncakeDistributedStore)
            extra_config = storage_config.extra_config
            self.replica_num = _parse_replica_count(
                "replica_num",
                extra_config.get("replica_num", 1) if extra_config else 1,
            )
            self.dfs_replica_num = _parse_replica_count(
                "dfs_replica_num",
                extra_config.get("dfs_replica_num", 0) if extra_config else 0,
            )
            if self.replica_num < 0:
                raise ValueError("Mooncake replica_num must be non-negative")
            if self.dfs_replica_num not in (0, 1):
                raise ValueError("Mooncake dfs_replica_num must be 0 or 1")
            if self.replica_num + self.dfs_replica_num == 0:
                raise ValueError("Mooncake requires at least one memory or DFS replica")
            if self.dfs_replica_num > 0 and self.config.tenant_id != DEFAULT_TENANT_ID:
                raise ValueError(
                    "Mooncake DFS replicas currently require tenant_id='default'"
                )
            if self.dfs_replica_num > 0 and not self.config.standalone_storage:
                if self.config.local_buffer_size <= 0:
                    raise ValueError(
                        "Mooncake DFS replicas in embedded mode require a "
                        "positive local_buffer_size"
                    )
                if not self.config.enable_ssd_offload:
                    raise ValueError(
                        "Mooncake DFS replicas in embedded mode require "
                        "enable_ssd_offload=true"
                    )
                if os.getenv("MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR") != (
                    "distributed_storage_backend"
                ):
                    raise ValueError(
                        "Mooncake DFS replicas in embedded mode require "
                        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR="
                        "distributed_storage_backend"
                    )
                if not isinstance(
                    self.config.ssd_offload_path, str
                ) or not os.path.isabs(self.config.ssd_offload_path):
                    raise ValueError(
                        "Mooncake DFS replicas in embedded mode require an "
                        "absolute ssd_offload_path"
                    )

            self._use_custom_replica_config = (
                self.replica_num != 1 or self.dfs_replica_num != 0
            )
            if self._use_custom_replica_config:
                if self._replicate_config_cls is None:
                    raise RuntimeError(
                        "The installed Mooncake package does not expose "
                        "ReplicateConfig. Please upgrade Mooncake to configure "
                        "HiCache replicas."
                    )
                replicate_config = self._replicate_config_cls()
                unsupported_fields = [
                    name
                    for name, value, default in (
                        ("replica_num", self.replica_num, 1),
                        ("dfs_replica_num", self.dfs_replica_num, 0),
                    )
                    if value != default and not hasattr(replicate_config, name)
                ]
                if unsupported_fields:
                    raise RuntimeError(
                        "The installed Mooncake package does not support "
                        f"ReplicateConfig.{', ReplicateConfig.'.join(unsupported_fields)}. "
                        "Please upgrade Mooncake to configure HiCache replicas."
                    )
                logger.info(
                    "Using Mooncake replication config: replica_num=%d, "
                    "dfs_replica_num=%d",
                    self.replica_num,
                    self.dfs_replica_num,
                )
            self.enable_group_semantics = bool(
                extra_config.get("enable_group_semantics", False)
                if extra_config
                else False
            )
            self._use_group_semantics = (
                self.enable_group_semantics
                and self._supports_group_ids
                and self._replicate_config_cls is not None
            )
            if self.enable_group_semantics and not self._supports_group_ids:
                logger.warning(
                    "Mooncake group semantics is enabled, but the installed "
                    "Mooncake package does not support ReplicateConfig.group_ids. "
                    "Falling back to the existing batch_put_from path."
                )
            rank_scale_factor = storage_config.tp_size * storage_config.pp_size

            per_rank_global_segment_size = (
                self.config.global_segment_size // rank_scale_factor
            )

            # Use the backend tag and model name as a prefix to isolate tenants
            # and models sharing one store.
            self.config_prefix = None
            config_prefix_parts = []
            if extra_config and extra_config.get("extra_backend_tag") is not None:
                config_prefix_parts.append(str(extra_config["extra_backend_tag"]))
            if storage_config.model_name:
                model_name = "-".join(storage_config.model_name.split("/"))
                config_prefix_parts.append(model_name)
            if self.dcp_size > 1:
                # DCP reuse is limited to matching topologies and logical pages.
                config_prefix_parts.append(
                    f"tp{storage_config.tp_size}_dcp{self.dcp_size}"
                    f"_page{storage_config.logical_page_size}"
                    f"_pp{storage_config.pp_size}_cp{storage_config.attn_cp_size}"
                )
            if config_prefix_parts:
                self.config_prefix = "_".join(config_prefix_parts)
                logger.info(f"Using Mooncake config prefix: {self.config_prefix}")

            # Check server status
            if self.config.check_server:
                self.check_server()

            device_name = self.config.device_name_for_rank(storage_config.tp_rank)
            if self.config.standalone_storage:
                if not isinstance(mem_pool.allocator, MooncakeHostTensorAllocator):
                    raise RuntimeError(
                        "MooncakeStore with standalone_storage=True requires MooncakeHostTensorAllocator. "
                        "Please set standalone_storage=False "
                        "or upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'."
                    )
                required_bytes = self._standalone_required_bytes(mem_pool)
                ret_code = self.store.setup_dummy(
                    required_bytes,
                    self.config.local_buffer_size,
                    self.config.client_server_address,
                )
            else:
                from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                    MooncakeTransferEngine,
                )

                try:
                    from sglang.srt.distributed.parallel_state import (
                        get_mooncake_transfer_engine,
                    )

                    self._shared_mooncake_transfer_engine = (
                        get_mooncake_transfer_engine()
                    )
                except Exception:
                    self._shared_mooncake_transfer_engine = None
                    logger.debug("Failed to reuse initialized mooncake transfer engine")

                # Only reuse the shared MooncakeTransferEngine when its
                # configuration matches the one used by MooncakeStore.
                # PD may already have created an NVLink engine even when
                # storage opted out of sharing in order to use RDMA.
                # A TENT engine has no classic engine object for the store to drive.
                if (
                    envs.SGLANG_HICACHE_MOONCAKE_REUSE_TE.get()
                    and isinstance(
                        self._shared_mooncake_transfer_engine, MooncakeTransferEngine
                    )
                    and device_name
                    == self._shared_mooncake_transfer_engine.get_ib_device()
                    and self.config.metadata_server == "P2PHANDSHAKE"
                    and self.config.protocol == "rdma"
                ):
                    client_hostname = (
                        self._shared_mooncake_transfer_engine.get_session_id()
                    )
                    transfer_engine = self._shared_mooncake_transfer_engine.get_engine()
                    logger.info(
                        f"Reuse initialized mooncake transfer engine: {self._shared_mooncake_transfer_engine}"
                    )
                else:
                    client_hostname = self.config.local_hostname
                    transfer_engine = None

                setup_kwargs = {}
                if self.config.enable_ssd_offload:
                    setup_kwargs["enable_ssd_offload"] = True
                if self.config.ssd_offload_path is not None:
                    # Each rank embeds its own Mooncake client. Sharing one
                    # offload directory corrupts silently: bucket ids are
                    # generated per process and resumed from the same startup
                    # scan after a restart, and bucket files are opened with
                    # O_CREAT|O_TRUNC, so a filename collision truncates
                    # another rank's bucket. Give every rank a private subdir.
                    ssd_offload_path = os.path.join(
                        self.config.ssd_offload_path,
                        f"rank_{storage_config.dp_rank}"
                        f"_{storage_config.tp_rank}_{storage_config.pp_rank}"
                        f"_{storage_config.attn_cp_rank}",
                    )
                    os.makedirs(ssd_offload_path, exist_ok=True)
                    setup_kwargs["ssd_offload_path"] = ssd_offload_path
                if self.config.tenant_id != DEFAULT_TENANT_ID:
                    setup_kwargs["tenant_id"] = self.config.tenant_id

                if self.config.enable_egm_store_pool:
                    ret_code = self._setup_egm_store_pool(
                        local_hostname=client_hostname,
                        device_name=device_name,
                        global_segment_size=per_rank_global_segment_size,
                        setup_kwargs=setup_kwargs,
                    )
                else:
                    while True:
                        try:
                            ret_code = self.store.setup(
                                client_hostname,
                                self.config.metadata_server,
                                per_rank_global_segment_size,
                                self.config.local_buffer_size,
                                self.config.protocol,
                                device_name,
                                self.config.master_server_address,
                                transfer_engine,
                                **setup_kwargs,
                            )
                            break
                        except TypeError as e:
                            unsupported_kwargs = [
                                key for key in list(setup_kwargs) if key in str(e)
                            ]
                            if not unsupported_kwargs:
                                raise
                            if "tenant_id" in unsupported_kwargs:
                                raise RuntimeError(
                                    "The installed Mooncake version does not support "
                                    "tenant_id in MooncakeDistributedStore.setup(). "
                                    "Please upgrade Mooncake to use non-default "
                                    "Mooncake tenants with SGLang."
                                ) from e
                            logger.warning(
                                "The installed Mooncake version does not support the "
                                f"{', '.join(unsupported_kwargs)} parameter(s) in setup(). "
                                f"Retrying without {', '.join(unsupported_kwargs)}. "
                                "Please upgrade Mooncake to enable SSD offload support."
                            )
                            for key in unsupported_kwargs:
                                setup_kwargs.pop(key, None)
            if ret_code:
                raise RuntimeError(
                    f"Failed to setup Mooncake store, error code: {ret_code}"
                )
            logger.info("Mooncake store setup successfully.")

            self.local_rank = storage_config.tp_rank
            self.hbm_segment = self._mount_hbm_segment()
            # Warmup stages bytes through the local buffer; a zero-copy-only
            # client (e.g. NVLink without fabric, which rejects host memory) has none.
            if self.config.local_buffer_size > 0:
                self.warmup()
                logger.info("Mooncake store warmup successfully.")

            self.is_mla_backend = storage_config.is_mla_model
            self.pp_rank = storage_config.pp_rank
            self.pp_size = storage_config.pp_size
            self.attn_cp_rank = storage_config.attn_cp_rank
            self.attn_cp_size = storage_config.attn_cp_size
            self.enable_storage_metrics = storage_config.enable_storage_metrics

            self.enable_pp = self.pp_size > 1
            if self.enable_pp:
                self.mha_suffix = f"{self.local_rank}_{self.pp_rank}"
                self.mla_suffix = f"{self.pp_rank}"
            else:
                self.mha_suffix = f"{self.local_rank}"
                self.mla_suffix = ""

            if self.dcp_size > 1:
                # Equivalent MLA replicas share one object per DCP/CP shard.
                # Keep PP last for cross-stage queries in _batch_exist().
                self.mla_suffix = (
                    f"dcp{storage_config.dcp_rank}_cp{self.attn_cp_rank}"
                    + (f"_{self.pp_rank}" if self.enable_pp else "")
                )

            self.storage_config = storage_config
            self.should_split_heads = storage_config.should_split_heads
            self.split_factor = 0
            if self.should_split_heads:
                self.split_factor = (
                    self.storage_config.tp_lcm_size // self.storage_config.tp_size
                )
                base_rank = self.local_rank * self.split_factor
                target_ranks = [base_rank + i for i in range(self.split_factor)]
                if self.enable_pp:
                    self.mha_suffix = [
                        f"{rank}_{self.pp_rank}" for rank in target_ranks
                    ]
                else:
                    self.mha_suffix = [f"{rank}" for rank in target_ranks]

            # Unified keys: one object per grid chunk (K and V together), keyed by
            # its coordinate instead of by this rank.
            self.unified_suffixes = storage_config.unified_suffixes
            self.unified_chunk_spans = storage_config.unified_chunk_spans
            if self.unified_suffixes is not None and (
                self.unified_chunk_spans is None
                or len(self.unified_chunk_spans) != len(self.unified_suffixes)
            ):
                raise ValueError(
                    "the unified key scheme needs one chunk span per unified "
                    f"suffix; got spans {self.unified_chunk_spans} for "
                    f"suffixes {self.unified_suffixes}."
                )
            self.unified_sidecar_chunks: dict[
                str, tuple[List[str], List[Tuple[int, int]]]
            ] = {}

            self.registered_pools = {}

            self.prefetch_pgs = []
            self.backup_pgs = []
            self.prefetch_bandwidth = []
            self.backup_bandwidth = []

            self._wholepage_staging_cap_bytes = (
                envs.SGLANG_HICACHE_MOONCAKE_WHOLEPAGE_STAGING_MB.get() * 1024 * 1024
            )
            self._wholepage_staging = None
            self._wholepage_retired = []

        except ValueError as e:
            self.close()
            logger.error("Configuration loading failed: %s", e)
            raise
        except Exception as exc:
            self.close()
            logger.error("An error occurred while loading the configuration: %s", exc)
            raise

    def _validate_egm_store_pool(self, *, store_cls) -> None:
        if not self.config.enable_egm_store_pool:
            return
        if self.config.protocol != "nvlink":
            raise ValueError(
                "enable_egm_store_pool requires protocol 'nvlink', "
                f"got {self.config.protocol!r}."
            )
        if self.config.standalone_storage:
            raise ValueError(
                "enable_egm_store_pool configures this process's own Mooncake "
                "client; it cannot be combined with standalone_storage."
            )
        if not _mooncake_supports_egm_store_pool(store_cls):
            raise RuntimeError(
                "The installed Mooncake does not support enable_egm_store_pool. "
                "Please upgrade Mooncake to 0.3.14 or later."
            )

    def _setup_egm_store_pool(
        self,
        *,
        local_hostname: str,
        device_name: str,
        global_segment_size: int,
        setup_kwargs: dict,
    ) -> int:
        # Only the setup(config) overload accepts the EGM keys; every value is
        # passed as a string, matching Mooncake's ConfigDict.
        setup_config = {
            "local_hostname": local_hostname,
            "metadata_server": self.config.metadata_server,
            "global_segment_size": str(global_segment_size),
            "local_buffer_size": str(self.config.local_buffer_size),
            "protocol": self.config.protocol,
            "rdma_devices": device_name,
            "master_server_addr": self.config.master_server_address,
            "enable_egm_store_pool": "true",
            "egm_numa_nodes": _resolve_egm_numa_nodes(self.config.egm_numa_nodes),
        }
        for key, value in setup_kwargs.items():
            setup_config[key] = (
                str(value).lower() if isinstance(value, bool) else str(value)
            )
        logger.info(
            "Setting up Mooncake store with an EGM-backed pool of %d bytes on "
            "NUMA node(s) %s.",
            global_segment_size,
            setup_config["egm_numa_nodes"],
        )
        return self.store.setup(setup_config)

    @staticmethod
    def _iter_host_pool_buffers(host_pool: HostKVCache):
        get_buffers = getattr(
            host_pool,
            "get_hybrid_pool_buffer",
            lambda: [getattr(host_pool, "kv_buffer", None)],
        )
        for buf in get_buffers():
            if buf is not None:
                yield buf

    def check_server(self):
        master_server_ip = self.config.master_server_address.split(":")[0]
        segments_url = f"http://{master_server_ip}:{self.config.master_metrics_port}/get_all_segments"
        start_time = time.perf_counter()

        check_result = False
        while time.perf_counter() - start_time < SETUP_TIMEOUT:
            try:
                check_segments_resp = requests.get(segments_url, timeout=3)
            except Exception:
                logger.info(
                    "waiting mooncake store server started, cost_time: %.2f seconds.",
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            if check_segments_resp.text == "":
                logger.info(
                    "waiting mooncake store server started, cost_time: %.2f seconds.",
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            logger.info("Mooncake store server started successfully.")
            check_result = True
            break

        if not check_result:
            logger.error("Launch mooncake store server timeout")
            raise ValueError("Launch mooncake store server timeout")

    def warmup(self):
        warmup_key = "sglang_mooncake_store_warmup_key" + uuid.uuid4().hex
        warmup_value = bytes(4 * 1024)  # 4 KB

        # Retry logic to handle Transfer Engine startup race condition
        max_retries = 10
        retry_delay = 1.0  # seconds

        for attempt in range(max_retries):
            if self._use_custom_replica_config:
                ret = self.store.put(
                    warmup_key, warmup_value, self._new_replicate_config()
                )
            else:
                ret = self.store.put(warmup_key, warmup_value)
            if ret == 0:
                break
            logger.warning(
                f"[TP{self.local_rank}] Warmup put failed (attempt {attempt + 1}/{max_retries}), "
                f"ret={ret}, retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)
        else:
            if self._use_custom_replica_config:
                raise RuntimeError(
                    f"[TP{self.local_rank}] Warmup put failed after {max_retries} attempts "
                    f"(replica_num={self.replica_num}, dfs_replica_num={self.dfs_replica_num}); "
                    "Transfer Engine, required memory segments, or DFS storage might not be ready"
                )
            raise RuntimeError(
                f"[TP{self.local_rank}] Warmup put failed after {max_retries} attempts, "
                "Transfer Engine might not be ready"
            )

        assert self.store.is_exist(warmup_key) == 1
        assert self.store.get(warmup_key) == warmup_value

        # A master older than the client fails batch_probe_key with RPC_FAIL,
        # which lookups would read as misses.
        self.use_probe_key = hasattr(self.store, "batch_probe_key")
        if self.use_probe_key and self.store.batch_probe_key([warmup_key]) != [1]:
            logger.warning(
                "The Mooncake master does not serve batch_probe_key; upgrade it "
                "to match the client. Lookups lease every page until then."
            )
            self.use_probe_key = False

    @property
    def begin_shared_backup(self):
        return self.pieceput.begin_backup if self.pieceput is not None else None

    def on_host_pools_registered(self, *, tp_group=None) -> None:
        from .pieceput import select_tp_pages

        self.pieceput = select_tp_pages(self, tp_group)

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        super().register_mem_pool_host(mem_pool_host)
        if getattr(self.mem_pool_host, "kv_buffer", None) is None:
            # Hybrid logical anchors only own allocation indices. Their physical
            # tensors are registered through register_mem_host_pool_v2().
            return
        try:
            for buffer in self._iter_host_pool_buffers(self.mem_pool_host):
                super().register_buffer(buffer)
        except TypeError as err:
            logger.error("Failed to register buffer to Mooncake Store: %s", err)
            raise TypeError("Mooncake Store Register Buffer Error.") from err

    def register_unified_sidecar(
        self,
        pool_name: str,
        suffixes: List[str],
        chunk_spans: List[Tuple[int, int]],
    ) -> None:
        self.unified_sidecar_chunks[str(pool_name)] = (suffixes, chunk_spans)

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        # KV anchor memory is already registered via register_mem_pool_host().
        # v2 here only registers additional hybrid pools.
        if host_pool_name == PoolName.KV:
            return
        if self.pieceput is not None:
            raise RuntimeError(
                "Detach Mooncake before adding pools to a PiecePut layout"
            )
        if host_pool_name == PoolName.DRAFT:
            self.registered_pools[host_pool_name] = host_pool
            super().register_buffer(host_pool.kv_buffer)
            return

        # Keep a name->pool mapping so batch v2 can resolve PoolTransfer.name to
        # the corresponding host pool implementation at runtime.
        self.registered_pools[host_pool_name] = host_pool

        # Non-anchor pools are either sidecar-specific pools with their own
        # accessor, or ordinary KV-like host pools used as SWA side pools.
        for buf in self._iter_host_pool_buffers(host_pool):
            super().register_buffer(buf)

    def _tag_keys(self, keys: List[str]) -> List[str]:
        if self.pieceput is not None:
            return self.pieceput.keys(keys)
        if self.config_prefix is None:
            return keys
        return [f"{self.config_prefix}_{key}" for key in keys]

    def _can_use_group_semantics(self) -> bool:
        return self._use_group_semantics

    def _new_replicate_config(
        self,
        group_ids: Optional[List[str]] = None,
        session_ids: Optional[List[str]] = None,
    ):
        """Build a request-scoped config without mutating ``self.config``."""
        replicate_config = self._replicate_config_cls()
        if self.replica_num != 1:
            replicate_config.replica_num = self.replica_num
        if self.dfs_replica_num != 0:
            replicate_config.dfs_replica_num = self.dfs_replica_num
        if group_ids is not None:
            replicate_config.group_ids = list(group_ids)
        if session_ids is not None:
            replicate_config.session_ids = list(session_ids)
        return replicate_config

    def _make_group_id(self, logical_key: str) -> str:
        return f"sglang-hicache:{logical_key}"

    def _expand_group_ids(
        self, logical_keys: List[str], key_multiplier: int
    ) -> List[str]:
        group_ids = []
        for key in logical_keys:
            group_ids.extend([self._make_group_id(key)] * key_multiplier)
        return group_ids

    def _filter_group_ids(
        self, group_ids: Optional[List[str]], indices: List[int]
    ) -> Optional[List[str]]:
        if group_ids is None:
            return None
        return [group_ids[i] for i in indices]

    def describe_l3_object_layout(
        self,
        *,
        sidecar_pool_specs: Sequence[SidecarPoolSpec],
        window_trailing_pages: Mapping[str, int],
        page_size: int,
    ) -> dict:
        """Describe physical objects using the same key builders as writes.

        Args:
            sidecar_pool_specs: Sidecar hit policies and their index-source pools.
            window_trailing_pages: Each window component's full_window_pages,
                by its host pool's name; empty when no window component
                exists. Mamba uses one trailing page.
            page_size: Resolved engine page size in tokens.

        Returns:
            The availability envelope with backend, page_size and
            hicache_object_layout (pools, key prefix and parallelism metadata).
            Unsupported rank-sharded layouts return enabled=False with a reason.
        """
        from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

        pools = []
        layout = {
            "enabled": True,
            "backend": "mooncake",
            "page_size": page_size,
            "hicache_object_layout": {
                "pools": pools,
                # _tag_keys() prepends this to every object key.
                "key_prefix": self.config_prefix,
                "is_mla_backend": self.is_mla_backend,
                "pp_rank": self.pp_rank,
                "pp_size": self.pp_size,
            },
        }
        # A rank-sharded layout needs every physical key, not just the local rank.
        if not self.is_mla_backend and (
            not self.direct_tp_suffixes
            or any(pool.dcp_sharded for pool in self.registered_pools.values())
        ):
            layout.update(
                enabled=False,
                reason="External L3 lookup requires a complete set of rank suffixes",
            )
            return layout

        # A HiCache host pool describes KV here; the direct linker's device pool
        # group has no kv_buffer, and its KV entry is described with the others.
        kv_described = self.mem_pool_host.kv_buffer is not None
        if kv_described:
            suffixes, _, _ = self._batch_preprocess(
                [""],
                torch.arange(
                    l3_page_span(self.mem_pool_host), dtype=torch.int64, device="cpu"
                ),
            )
            pools.append(
                {
                    "pool": str(PoolName.KV),
                    "suffixes": suffixes,
                    "hit_policy": "all_pages",
                }
            )

        specs = {spec.pool_name: spec for spec in sidecar_pool_specs}
        trailing_pages = {PoolName.MAMBA: 1, **window_trailing_pages}
        for pool_name in self.registered_pools:
            if pool_name == PoolName.KV and kv_described:
                continue
            spec = specs.get(pool_name)
            policy = (
                spec.hit_policy
                if spec is not None
                else (
                    PoolHitPolicy.TRAILING_PAGES
                    if pool_name in trailing_pages
                    else PoolHitPolicy.ALL_PAGES
                )
            )
            pool_suffixes = self.direct_tp_suffixes
            if not pool_suffixes or pool_name in self.pool_suffixes:
                # The normal key builder already resolves TP-shared objects.
                pool_suffixes = (None,)
            suffixes = [
                key
                for suffix in pool_suffixes
                for key in self._get_hybrid_page_component_keys(
                    [""], PoolTransfer(name=pool_name), pool_suffix=suffix
                )[0]
            ]
            entry = {
                "pool": str(pool_name),
                "suffixes": suffixes,
                "hit_policy": policy.value,
            }
            if policy == PoolHitPolicy.TRAILING_PAGES:
                source = spec.indices_from_pool if spec is not None else pool_name
                window = trailing_pages.get(source)
                if window is None or window <= 0:
                    return disabled_l3_layout(
                        f"Unknown or non-positive trailing-page window for pool {pool_name}",
                        backend="mooncake",
                        page_size=page_size,
                    )
                entry["trailing_pages"] = window
            pools.append(entry)
        draft_pool = self.registered_pools.get(PoolName.DRAFT)
        draft_swa_pool = self.registered_pools.get(PoolName.DRAFT_SWA)
        # These auxiliary pools use TP-rank suffixes even with an MLA primary.
        if not self.direct_tp_suffixes and (
            PoolName.MAMBA in self.registered_pools
            or (
                draft_pool is not None
                and not isinstance(draft_pool, MLATokenToKVPoolHost)
            )
            or (
                draft_swa_pool is not None
                and not isinstance(
                    draft_swa_pool, (DeepSeekV4PagedHostPool, MLATokenToKVPoolHost)
                )
            )
        ):
            layout.update(
                enabled=False,
                reason="Auxiliary L3 pools are not rank-replicated/MLA",
            )
        elif not pools:
            layout.update(enabled=False, reason="No physical L3 pools are registered")
        return layout

    def _get_hybrid_page_component_keys(
        self,
        page_keys: List[str],
        transfer: PoolTransfer,
        pool_suffix: Optional[str] = None,
    ) -> Tuple[List[str], int]:
        # pool_suffix addresses a rank-keyed direct-linker entry on another PP stage.
        if pool_suffix is None and self.linker_pool_suffixes is not None:
            suffixes = self.linker_pool_suffixes[transfer.name]
            return [f"{key}_{suffix}" for key in page_keys for suffix in suffixes], len(
                suffixes
            )
        if self.unified_suffixes is not None:
            chunks = self.unified_sidecar_chunks.get(str(transfer.name))
            if chunks is None:
                # Rank-suffixed sidecar keys would break the topology-free contract.
                raise NotImplementedError(
                    "The unified key scheme does not support hybrid pools: "
                    f"{transfer.name} has no unified keys."
                )
            suffixes = chunks[0]
            return [
                f"{page_key}_{suffix}" for page_key in page_keys for suffix in suffixes
            ], len(suffixes)
        host_pool = getattr(self, "registered_pools", {}).get(transfer.name)
        if host_pool is None:
            raise ValueError(f"Unregistered Mooncake hybrid pool: {transfer.name}")

        if isinstance(host_pool, DevicePoolEntry):
            # A direct-linker entry packs every buffer of a page into one object.
            object_name = "k" if transfer.name == PoolName.KV else transfer.name
            if pool_suffix is None:
                pool_suffix = getattr(self, "pool_suffixes", {}).get(
                    transfer.name, self.mla_suffix
                )
            suffix = f"_{pool_suffix}_{object_name}"
            return [f"{page_key}{suffix}" for page_key in page_keys], 1

        # Suffix order must match get_page_buffer_meta() for one page, because
        # Mooncake zips object keys with registered buffer pointers.
        pool_name = transfer.name
        suffixes = []
        if pool_name == PoolName.KV:
            suffixes = [f"_{self.mla_suffix}_k"]
        elif pool_name == PoolName.MAMBA:
            if getattr(host_pool, "slot_state_device_tensors", None):
                # Registered PLE slot side states cannot be addressed by the
                # zero-copy meta (get_page_buffer_meta raises), so the page is
                # materialized whole (temporal + conv + side states) into one
                # object per page. batch_exists_v2 probes the same key.
                suffixes = [f"_{self.mha_suffix}_wholepage"]
            else:
                # Mamba stores one temporal object plus one object per conv state.
                # conv-only models have no ssm state; drop the 0-element temporal
                # object (mooncake rejects 0-size puts). get_page_buffer_meta drops
                # its temporal pointer under the same condition to stay aligned.
                conv_num = len(getattr(host_pool, "conv_buffer", None) or [])
                suffixes = [f"_{self.mha_suffix}_conv_{i}" for i in range(conv_num)]
                if getattr(host_pool, "temporal_state_elem_size", 1) > 0:
                    suffixes = [f"_{self.mha_suffix}_temporal"] + suffixes
        elif pool_name == PoolName.DRAFT:
            # Draft pool's MLA/MHA layout is independent from the target
            # (e.g. EAGLE-MHA draft on top of an MLA target), so pick the
            # suffix scheme from the draft pool's own class. The `_draft`
            # tag is what keeps these keys from colliding with target's
            # `{rank}_k` / `{rank}_k` + `{rank}_v` keys.
            draft_pool = self.registered_pools.get(PoolName.DRAFT)
            if isinstance(draft_pool, MLATokenToKVPoolHost):
                suffixes = [f"_{self.mla_suffix}_{PoolName.DRAFT}_k"]
            else:
                suffixes = [
                    f"_{self.mha_suffix}_{PoolName.DRAFT}_k",
                    f"_{self.mha_suffix}_{PoolName.DRAFT}_v",
                ]
        elif pool_name == PoolName.DRAFT_SWA:
            from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
            from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

            if isinstance(
                host_pool,
                (DeepSeekV4PagedHostPool, MLATokenToKVPoolHost),
            ):
                suffixes = [f"_{self.mla_suffix}_{pool_name}"]
            elif isinstance(host_pool, MHATokenToKVPoolHost):
                suffixes = [
                    f"_{self.mha_suffix}_{pool_name}_k",
                    f"_{self.mha_suffix}_{pool_name}_v",
                ]
        elif pool_name in (
            PoolName.INDEXER,
            PoolName.DRAFT_INDEXER,
            PoolName.DEEPSEEK_V4_C1,
            PoolName.DEEPSEEK_V4_C1_INDEXER,
            PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C2,
            PoolName.DEEPSEEK_V4_C2_INDEXER,
            PoolName.DEEPSEEK_V4_C2_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C4,
            PoolName.DEEPSEEK_V4_C4_ROPE,
            PoolName.DEEPSEEK_V4_C4_INDEXER,
            PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C128,
            PoolName.DEEPSEEK_V4_C128_ROPE,
            PoolName.DEEPSEEK_V4_C4_STATE,
            PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
            PoolName.DEEPSEEK_V4_C128_STATE,
        ):
            # DSA indexer and DeepSeek V4 side pools are page-packed
            # single-object pools.
            suffixes = [f"_{self.mla_suffix}_{pool_name}"]
        elif pool_name == PoolName.SWA or str(pool_name).startswith("window"):
            # A window host pool: `swa`, or a unified pool's window sub-pool,
            # named by the sub-pool and keyed by that name.
            if not self.is_mla_backend and hasattr(host_pool, "v_buffer"):
                # Ordinary MHA SWA mirrors a K/V pool.
                suffixes = [
                    f"_{self.mha_suffix}_{pool_name}_k",
                    f"_{self.mha_suffix}_{pool_name}_v",
                ]
            elif self.is_mla_backend:
                suffixes = [f"_{self.mla_suffix}_{pool_name}"]
        else:
            from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

            if isinstance(host_pool, DeepSeekV4PagedHostPool):
                # A compressed-KV pool's extra_host_regions are page-packed
                # single-object pools too.
                suffixes = [f"_{self.mla_suffix}_{pool_name}"]

        if not suffixes:
            raise ValueError(
                f"Unsupported Mooncake hybrid pool name: {pool_name}, "
                f"host_pool={type(host_pool)}"
            )
        key_multiplier = len(suffixes)
        component_keys = [
            f"{page_key}{suffix}" for page_key in page_keys for suffix in suffixes
        ]
        return component_keys, key_multiplier

    @staticmethod
    def _request_context_from_extra_info(
        extra_info: Optional[HiCacheStorageExtraInfo],
    ) -> dict:
        """Pull request-context fields out of HiCacheStorageExtraInfo.extra_info.

        The controller carries per-request metadata (request_id, trace_id, ...)
        in the ``extra_info`` dict of :class:`HiCacheStorageExtraInfo`; this
        returns them as a kwargs dict for :meth:`request_context`.
        """
        if extra_info is None:
            return {}
        ed = getattr(extra_info, "extra_info", None)
        if not isinstance(ed, dict):
            return {}
        # caller_id / caller_role are always-on (independent of tracing); the
        # trace_* fields are filled only when the controller exported a hicache
        # root span (tracing on + 'hicache' in --trace-modules). None values are
        # filtered so absent fields keep their previous per-thread state.
        keys = (
            "request_id",
            "trace_id",
            "span_id",
            "parent_span_id",
            "caller_id",
            "caller_role",
        )
        return {k: ed[k] for k in keys if ed.get(k) is not None}

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
        probe: bool = True,
    ) -> PoolTransferResult:
        probe = probe and self.use_probe_key
        if self.mem_pool_host.kv_buffer is None:
            # Logical anchor: no physical KV object exists in Mooncake, so the
            # usable prefix is determined entirely by required sidecar objects.
            kv_pages = len(keys)
        else:
            kv_pages = self.batch_exists(keys, extra_info)

        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        # Start from every KV prefix and let each pool remove the stop points it
        # cannot serve. Collect the whole set, not just its maximum: a
        # TRAILING_PAGES pool leaves holes (see PoolTransferResult), and the
        # caller has to intersect these sets across ranks.
        restorable = list(range(1, kv_pages + 1))

        if not restorable:
            return PoolTransferResult(0, hit_count, [])

        prepared = []
        all_component_keys = []
        for transfer in pool_transfers or []:
            component_keys, key_multiplier = self._get_hybrid_page_component_keys(
                keys, transfer
            )
            component_keys = self._tag_keys(component_keys)
            start = len(all_component_keys)
            all_component_keys.extend(component_keys)
            prepared.append((transfer, key_multiplier, start, len(all_component_keys)))

        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            all_exists = self._batch_exist_pool_pages(
                all_component_keys, prepared, kv_pages, probe
            )
        for transfer, key_multiplier, start, end in prepared:
            if not restorable:
                break
            ex = all_exists[start:end]
            if key_multiplier > 0:
                page_exists = [
                    all(
                        r == 1
                        for r in ex[i * key_multiplier : (i + 1) * key_multiplier]
                    )
                    for i in range(kv_pages)
                ]
            else:
                page_exists = [False] * kv_pages
            boundary = 0
            pool_restorable = []
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                try:
                    boundary = page_exists.index(False)
                except ValueError:
                    boundary = kv_pages
                pool_restorable = list(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                # Compressed-block pools (DeepSeek-V4 C128) keep one key per
                # block. Only endpoints of leading complete blocks are valid
                # restore boundaries; the query span starts on a block boundary.
                block = max(1, int(transfer.block_pages))
                complete = 0
                for idx in range(block - 1, kv_pages, block):
                    if not page_exists[idx]:
                        break
                    complete += 1
                boundary = complete * block
                pool_restorable = list(range(block, boundary + 1, block))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                # A stop point works when the window ending there is complete,
                # so scan every one instead of stopping at the longest.
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(kv_pages, 0, -1):
                    if all(
                        page_exists[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        pool_restorable.append(prefix_len)
                        if boundary == 0:
                            boundary = prefix_len
            else:
                raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")
            if boundary:
                hit_count[transfer.name] = boundary
            pool_restorable_set = set(pool_restorable)
            restorable = [p for p in restorable if p in pool_restorable_set]

        final_pages = restorable[-1] if restorable else 0
        if final_pages and probe:
            window = []
            for transfer, key_multiplier, start, _ in prepared:
                if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                    first = max(0, final_pages - len(transfer.keys or ()))
                    stop = start + final_pages * key_multiplier
                    window += all_component_keys[start + first * key_multiplier : stop]
            if window:
                with self.request_context(
                    **self._request_context_from_extra_info(extra_info)
                ):
                    leased = self._batch_exist(window)
                # Evicted since the probe: look up again, leasing every page.
                if any(r != 1 for r in leased):
                    return self.batch_exists_v2(
                        keys, pool_transfers, extra_info, probe=False
                    )
        return PoolTransferResult(final_pages, hit_count, restorable)

    @staticmethod
    def _needs_wholepage_io(host_pool) -> bool:
        # Mamba pools with registered PLE slot side states cannot use the
        # zero-copy page meta (get_page_buffer_meta raises); their pages are
        # materialized whole instead. Absent on every other pool type.
        return bool(getattr(host_pool, "slot_state_device_tensors", None))

    def _batch_io_v2(
        self,
        transfers: List[PoolTransfer],
        is_set: bool,
        session_id: Optional[str] = None,
    ):
        # Pools with registered slot side states take the whole-page path:
        # they would raise inside get_page_buffer_meta below.
        wholepage_transfers = []
        zero_copy_transfers = []
        for transfer in transfers:
            host_pool = self.registered_pools.get(transfer.name)
            if host_pool is None:
                raise ValueError(f"Unregistered Mooncake hybrid pool: {transfer.name}")
            if self._needs_wholepage_io(host_pool):
                wholepage_transfers.append(transfer)
            else:
                zero_copy_transfers.append(transfer)

        results: dict = {}
        if wholepage_transfers:
            results.update(
                self._wholepage_io_v2(wholepage_transfers, is_set, session_id)
            )
        if not zero_copy_transfers:
            return results
        transfers = zero_copy_transfers

        # Expand every pool first so one logical operation becomes one Mooncake
        # RPC rather than one RPC per hybrid-cache component.
        prepared = []
        all_key_strs = []
        all_ptrs = []
        all_sizes = []
        all_group_ids = []
        buffer_requests = []
        for transfer in transfers:
            host_pool = self.registered_pools.get(transfer.name)
            keys = transfer.keys
            if host_pool is None:
                raise ValueError(f"Unregistered Mooncake hybrid pool: {transfer.name}")
            page_size = l3_page_span(host_pool)
            host_indices = transfer.host_indices
            assert len(keys) > 0
            assert len(keys) == len(host_indices) // page_size

            tagged_keys = self._tag_keys(keys)
            key_strs, key_multiplier = self._get_hybrid_page_component_keys(
                keys, transfer
            )
            key_strs = self._tag_keys(key_strs)
            start = len(all_key_strs)
            all_key_strs.extend(key_strs)
            chunk_spans = (
                self.unified_sidecar_chunks[str(transfer.name)][1]
                if self.unified_suffixes is not None
                else None
            )
            buffer_requests.append(
                (host_pool, host_indices, key_strs, key_multiplier, start, chunk_spans)
            )
            if is_set and self._can_use_group_semantics():
                all_group_ids.extend(
                    self._expand_group_ids(tagged_keys, key_multiplier)
                )
            prepared.append(
                (transfer.name, key_multiplier, start, len(all_key_strs), keys)
            )

        if not prepared:
            return {}

        exist_result = self._batch_exist(all_key_strs) if is_set else None
        for (
            host_pool,
            host_indices,
            key_strs,
            key_multiplier,
            start,
            chunk_spans,
        ) in buffer_requests:
            pool_ptrs, pool_sizes = self._build_pool_buffer_meta(
                host_pool=host_pool,
                host_indices=host_indices,
                key_strs=key_strs,
                key_multiplier=key_multiplier,
                chunk_spans=chunk_spans,
                exist_states=(
                    exist_result[start : start + len(key_strs)]
                    if exist_result is not None
                    else None
                ),
            )
            all_ptrs.extend(pool_ptrs)
            all_sizes.extend(pool_sizes)

        if any(isinstance(ptr, Sequence) for ptr in all_ptrs):
            all_ptrs = [
                list(ptr) if isinstance(ptr, Sequence) else [ptr] for ptr in all_ptrs
            ]
            all_sizes = [
                list(size) if isinstance(size, Sequence) else [size]
                for size in all_sizes
            ]

        if is_set:
            assert exist_result is not None
            io_results = [0 if state == 1 else -1 for state in exist_result]
            missing_idx = [i for i, state in enumerate(exist_result) if state != 1]
            if missing_idx:
                start_time = time.perf_counter()
                put_results = self._put_batch_zero_copy_impl(
                    [all_key_strs[i] for i in missing_idx],
                    [all_ptrs[i] for i in missing_idx],
                    [all_sizes[i] for i in missing_idx],
                    self._filter_group_ids(
                        all_group_ids if all_group_ids else None, missing_idx
                    ),
                    session_ids=(
                        [session_id] * len(missing_idx)
                        if session_id and self._supports_session_ids
                        else None
                    ),
                )
                end_time = time.perf_counter()
                for i, res in zip(missing_idx, put_results):
                    io_results[i] = res
                if self.enable_storage_metrics:
                    # Only objects the store confirmed count; a failed put
                    # moved no bytes.
                    stored_idx = [i for i in missing_idx if io_results[i] == 0]
                    self._record_v2_io_metrics(
                        num_pages=self._count_v2_io_pages(
                            prepared,
                            delivered_idx=[
                                i for i, res in enumerate(io_results) if res == 0
                            ],
                            moved_idx=stored_idx,
                        ),
                        num_bytes=self._sum_v2_io_bytes(
                            [all_sizes[i] for i in stored_idx]
                        ),
                        elapsed=end_time - start_time,
                        is_set=True,
                    )
        else:
            start_time = time.perf_counter()
            io_results = self._get_batch_zero_copy_impl(
                all_key_strs, all_ptrs, all_sizes
            )
            end_time = time.perf_counter()
            if self.unified_suffixes is not None:
                # Mooncake succeeds when reading a shorter object into a larger buffer;
                # reject short reads so the rest of the chunk span never keeps stale bytes.
                io_results = [
                    result if result == size else -1
                    for result, size in zip(io_results, all_sizes)
                ]
            if self.enable_storage_metrics:
                # batch_get_into* reports bytes read per object and negative
                # on failure; a failed read moved no data.
                read_idx = [i for i, res in enumerate(io_results) if res > 0]
                self._record_v2_io_metrics(
                    num_pages=self._count_v2_io_pages(
                        prepared, delivered_idx=read_idx, moved_idx=read_idx
                    ),
                    num_bytes=sum(io_results[i] for i in read_idx),
                    elapsed=end_time - start_time,
                    is_set=False,
                )

        results: dict = {}
        for name, key_multiplier, start, end, _ in prepared:
            results[name] = self._batch_postprocess(
                io_results[start:end],
                is_set_operate=is_set,
                key_multiplier=key_multiplier,
            )
        return results

    @staticmethod
    def _sum_v2_io_bytes(sizes: List[Any]) -> int:
        # Entries are either per-object byte counts or, after multi-buffer
        # packing, per-object lists of element sizes; set-path placeholders
        # for already-existing objects are scalar zeros.
        total = 0
        for size in sizes:
            if isinstance(size, Sequence):
                total += sum(size)
            else:
                total += size
        return total

    @staticmethod
    def _count_v2_io_pages(prepared, delivered_idx, moved_idx) -> int:
        # A page counts as moved only when every component object landed (the
        # caller sees a hit) and at least one of them was moved by this batch.
        # The same logical page in several pools counts once, matching v1.
        delivered = set(delivered_idx)
        moved = set(moved_idx)
        pages = set()
        for _, key_multiplier, start, end, page_keys in prepared:
            for page_idx, page_start in enumerate(range(start, end, key_multiplier)):
                components = range(page_start, min(page_start + key_multiplier, end))
                if any(i in moved for i in components) and all(
                    i in delivered for i in components
                ):
                    pages.add(page_keys[page_idx])
        return len(pages)

    def _record_v2_io_metrics(
        self, num_pages: int, num_bytes: int, elapsed: float, is_set: bool
    ):
        # Same units as the v1 path: logical pages per batch (deduped across
        # pools) and GB/s of bytes moved. A batch that completed no page is
        # not a bandwidth sample.
        if elapsed <= 0 or num_pages <= 0 or num_bytes <= 0:
            return
        bandwidth_gbps = num_bytes / elapsed / (1 << 30)
        if is_set:
            self.backup_pgs.append(num_pages)
            self.backup_bandwidth.append(bandwidth_gbps)
        else:
            self.prefetch_pgs.append(num_pages)
            self.prefetch_bandwidth.append(bandwidth_gbps)

    def _build_pool_buffer_meta(
        self,
        host_pool: HostKVCache,
        host_indices: torch.Tensor,
        key_strs: List[str],
        key_multiplier: int,
        exist_states: Optional[List[int]],
        chunk_spans: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[List[Any], List[Any]]:
        # Only pages the store is missing need per-layer addresses. Zero
        # placeholders keep result and group offsets aligned for the rest.
        object_indices = list(range(len(key_strs)))
        if exist_states is not None:
            missing_pages = [
                page
                for page in range(len(key_strs) // key_multiplier)
                if any(
                    state != 1
                    for state in exist_states[
                        page * key_multiplier : (page + 1) * key_multiplier
                    ]
                )
            ]
            if not missing_pages:
                return [0] * len(key_strs), [0] * len(key_strs)
            if len(missing_pages) * key_multiplier < len(key_strs):
                # Metadata generation consumes CPU indices anyway, so select
                # the logical pages there rather than uploading a new index.
                page_size = l3_page_span(host_pool)
                host_indices = host_indices.detach().to(device="cpu")
                host_indices = host_indices.reshape(-1, page_size)[
                    missing_pages
                ].reshape(-1)
                object_indices = [
                    page * key_multiplier + component
                    for page in missing_pages
                    for component in range(key_multiplier)
                ]

        selected_keys = [key_strs[i] for i in object_indices]
        ptr_list, element_size_list = host_pool.get_page_buffer_meta(host_indices)
        if chunk_spans is not None:
            # One run per page block; each unified chunk is a span of it.
            element_size_list = [length for _ in ptr_list for _, length in chunk_spans]
            ptr_list = [
                page_ptr + offset for page_ptr in ptr_list for offset, _ in chunk_spans
            ]
        if len(ptr_list) != len(selected_keys):
            ptr_list, element_size_list = self._pack_multi_buffer_meta(
                selected_keys, ptr_list, element_size_list
            )
        pool_ptrs = [0] * len(key_strs)
        pool_sizes = [0] * len(key_strs)
        for index, ptr, size in zip(object_indices, ptr_list, element_size_list):
            pool_ptrs[index] = ptr
            pool_sizes[index] = size
        return pool_ptrs, pool_sizes

    def _ensure_wholepage_staging(self, min_bytes: int) -> torch.Tensor:
        if (
            self._wholepage_staging is not None
            and self._wholepage_staging.numel() >= min_bytes
        ):
            return self._wholepage_staging
        tensor = torch.empty(min_bytes, dtype=torch.uint8)
        try:
            tensor = tensor.pin_memory()
        except Exception:
            logger.warning(
                "Whole-page staging buffer could not be pinned; "
                "RDMA transfer may fall back to a slower path."
            )
        self.register_buffer(tensor)
        if self._wholepage_staging is not None:
            # The store exposes no unregister: retired buffers must outlive
            # the registered memory segment they describe.
            self._wholepage_retired.append(self._wholepage_staging)
        self._wholepage_staging = tensor
        return tensor

    def _wholepage_io_v2(
        self,
        transfers: List[PoolTransfer],
        is_set: bool,
        session_id: Optional[str] = None,
    ) -> dict:
        results: dict = {}
        for transfer in transfers:
            host_pool = self.registered_pools.get(transfer.name)
            keys = transfer.keys
            page_size = host_pool.page_size or 1
            host_indices = transfer.host_indices
            assert len(keys) > 0
            assert len(keys) == len(host_indices) // page_size
            # size_per_token counts uint8 elements of the flat data page.
            page_bytes = page_size * host_pool.size_per_token
            tagged_keys = self._tag_keys(keys)
            key_strs, key_multiplier = self._get_hybrid_page_component_keys(
                keys, transfer
            )
            assert key_multiplier == 1
            key_strs = self._tag_keys(key_strs)

            pages_per_chunk = max(1, self._wholepage_staging_cap_bytes // page_bytes)
            host_indices_cpu = host_indices.detach().to(device="cpu")

            if is_set:
                exist_states = self._batch_exist(key_strs)
                page_results = [0 if state == 1 else -1 for state in exist_states]
                missing_pages = [
                    p for p, state in enumerate(exist_states) if state != 1
                ]
                group_ids = (
                    self._expand_group_ids(tagged_keys, 1)
                    if self._can_use_group_semantics()
                    else None
                )
                for chunk_start in range(0, len(missing_pages), pages_per_chunk):
                    chunk = missing_pages[chunk_start : chunk_start + pages_per_chunk]
                    staging = self._ensure_wholepage_staging(len(chunk) * page_bytes)
                    chunk_keys, ptrs, sizes = [], [], []
                    for j, page in enumerate(chunk):
                        host_idx = host_indices_cpu[page * page_size].item()
                        data_page = host_pool.get_data_page(host_idx, flat=True)
                        offset = j * page_bytes
                        staging[offset : offset + page_bytes].copy_(data_page)
                        chunk_keys.append(key_strs[page])
                        ptrs.append(staging.data_ptr() + offset)
                        sizes.append(page_bytes)
                    put_results = self._put_batch_zero_copy_impl(
                        chunk_keys,
                        ptrs,
                        sizes,
                        self._filter_group_ids(group_ids, chunk),
                        session_ids=(
                            [session_id] * len(chunk)
                            if session_id and self._supports_session_ids
                            else None
                        ),
                    )
                    for page, res in zip(chunk, put_results):
                        page_results[page] = res
            else:
                page_results = [-1] * len(keys)
                all_pages = list(range(len(keys)))
                for chunk_start in range(0, len(all_pages), pages_per_chunk):
                    chunk = all_pages[chunk_start : chunk_start + pages_per_chunk]
                    staging = self._ensure_wholepage_staging(len(chunk) * page_bytes)
                    chunk_keys, ptrs, sizes = [], [], []
                    for j, page in enumerate(chunk):
                        offset = j * page_bytes
                        chunk_keys.append(key_strs[page])
                        ptrs.append(staging.data_ptr() + offset)
                        sizes.append(page_bytes)
                    get_results = self._get_batch_zero_copy_impl(
                        chunk_keys, ptrs, sizes
                    )
                    for j, (page, res) in enumerate(zip(chunk, get_results)):
                        page_results[page] = res
                        if res > 0:
                            host_idx = host_indices_cpu[page * page_size].item()
                            offset = j * page_bytes
                            host_pool.set_from_flat_data_page(
                                host_idx,
                                staging[offset : offset + page_bytes],
                            )

            results[transfer.name] = self._batch_postprocess(
                page_results,
                is_set_operate=is_set,
                key_multiplier=1,
            )
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            return self._batch_io_v2(transfers, is_set=False)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        # Write path carries both the request context and the writing session.
        # Mooncake publishes ``session_id`` on stored KV events, while the backup
        # op's caller/trace ids correlate spans to their root.
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            session_id = (
                (extra_info.extra_info or {}).get("session_id") if extra_info else None
            )
            return self._batch_io_v2(transfers, is_set=True, session_id=session_id)

    def _get_mha_split_heads_buffer_meta(self, keys, indices):
        ptr_list, element_size_list = (
            self.mem_pool_host.get_split_heads_page_buffer_meta(
                indices, self.split_factor
            )
        )
        key_list = []
        for key_ in keys:
            for suffix in self.mha_suffix:
                key_list.append(f"{key_}_{suffix}_k")
                key_list.append(f"{key_}_{suffix}_v")
        assert len(key_list) == len(ptr_list)
        return key_list, ptr_list, element_size_list

    @staticmethod
    def _transfer_gb(sizes: List[Any]) -> float:
        return sum(
            sum(size) if isinstance(size, Sequence) else size for size in sizes
        ) / (1 << 30)

    @staticmethod
    def _uses_multi_buffer(buffer_ptrs: List[Any]) -> bool:
        return bool(buffer_ptrs) and isinstance(buffer_ptrs[0], Sequence)

    @staticmethod
    def _pack_multi_buffer_meta(
        key_strs: List[str],
        ptr_list: List[int],
        element_size_list: List[int],
    ) -> Tuple[List[Any], List[Any]]:
        if len(ptr_list) == len(key_strs):
            return ptr_list, element_size_list

        assert len(key_strs) > 0
        assert len(ptr_list) == len(element_size_list)
        assert len(ptr_list) % len(key_strs) == 0

        nbuf = len(ptr_list) // len(key_strs)
        return [ptr_list[i : i + nbuf] for i in range(0, len(ptr_list), nbuf)], [
            element_size_list[i : i + nbuf]
            for i in range(0, len(element_size_list), nbuf)
        ]

    def _get_mha_buffer_meta(self, keys, indices):
        ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(indices)
        key_list = []
        for key_ in keys:
            key_list.append(f"{key_}_{self.mha_suffix}_k")
            key_list.append(f"{key_}_{self.mha_suffix}_v")
        if len(key_list) != len(ptr_list):
            raise RuntimeError(
                "Mooncake layer_first multi-buffer is only supported for MLA "
                "host KV pool. Use page_first/page_first_direct for MHA."
            )
        return key_list, ptr_list, element_size_list

    def _get_mla_buffer_meta(self, keys, indices):
        ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(indices)
        key_list = []
        for key_ in keys:
            key_list.append(f"{key_}_{self.mla_suffix}_k")
        ptr_list, element_size_list = self._pack_multi_buffer_meta(
            key_list, ptr_list, element_size_list
        )
        assert len(key_list) == len(ptr_list)
        return key_list, ptr_list, element_size_list

    def _unified_object_keys(self, keys: List[str]) -> List[str]:
        # Page-major / chunk-minor, the order _get_unified_buffer_meta emits.
        return [f"{key}_{suffix}" for key in keys for suffix in self.unified_suffixes]

    def _get_unified_buffer_meta(self, keys, indices):
        # Each chunk is one run of its page block, so it is a plain
        # (pointer, size) pair at the block's address plus the chunk offset.
        page_ptrs, _ = self.mem_pool_host.get_page_buffer_meta(indices)
        assert len(page_ptrs) == len(keys)
        ptr_list = [
            page_ptr + offset
            for page_ptr in page_ptrs
            for offset, _ in self.unified_chunk_spans
        ]
        element_size_list = [
            length for _ in page_ptrs for _, length in self.unified_chunk_spans
        ]
        return self._unified_object_keys(keys), ptr_list, element_size_list

    def _batch_preprocess(self, keys, host_indices):
        assert len(keys) > 0
        page_size = (
            self.storage_config.logical_page_size
            if self.dcp_size > 1
            else self.mem_pool_host.page_size
        )
        assert len(keys) == len(host_indices) // page_size
        if self.unified_suffixes is not None:
            return self._get_unified_buffer_meta(keys, host_indices)
        if self.is_mla_backend:
            return self._get_mla_buffer_meta(keys, host_indices)
        else:
            if self.should_split_heads:
                return self._get_mha_split_heads_buffer_meta(keys, host_indices)
            else:
                return self._get_mha_buffer_meta(keys, host_indices)

    def _batch_postprocess(
        self, results: List[int], is_set_operate=False, key_multiplier=None
    ):
        """
        refer to https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-store/include/pybind_client.h
        for batch_get_into, results is Vector of integers,
            where each element is the number of bytes read on success, or a negative value on error
        for batch_put_from, results is Vector of integers,
            where each element is 0 on success, or a negative value on error
        """
        if key_multiplier is None:
            if self.unified_suffixes is not None:
                key_multiplier = len(self.unified_suffixes)
            elif self.is_mla_backend:
                key_multiplier = 1
            else:
                key_multiplier = 2
                if self.should_split_heads:
                    key_multiplier *= self.split_factor

        result_groups = [
            results[i : i + key_multiplier]
            for i in range(0, len(results), key_multiplier)
        ]
        return [
            (
                all(res == 0 for res in group)
                if is_set_operate
                else all(res > 0 for res in group)
            )
            for group in result_groups
        ]

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if self.mem_pool_host.kv_buffer is None:
            # DeepSeek V4's KV anchor is logical only; v2 side pools carry data.
            return [True] * len(keys)

        if self.pieceput is not None:
            return self._pieceput_io(keys, host_indices, extra_info, write=False)
        # Apply config prefix if available.
        keys = self._tag_keys(keys)

        key_strs, buffer_ptrs, buffer_sizes = self._batch_preprocess(keys, host_indices)

        start_time = time.perf_counter()
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            get_results = self._get_batch_zero_copy_impl(
                key_strs, buffer_ptrs, buffer_sizes
            )
        end_time = time.perf_counter()

        if self.enable_storage_metrics:
            self.prefetch_pgs.append(len(keys))
            self.prefetch_bandwidth.append(
                self._transfer_gb(buffer_sizes) / (end_time - start_time)
            )

        if self.unified_suffixes is not None:
            # Mooncake reads a shorter object into a larger buffer and reports
            # success; the rest of that chunk's span would keep stale bytes.
            get_results = [
                result if result == size else -1
                for result, size in zip(get_results, buffer_sizes)
            ]
        return self._batch_postprocess(get_results, is_set_operate=False)

    def _pieceput_io(self, keys, host_indices, extra_info, *, write):
        if not keys:
            return []
        pages = self.pieceput
        if len(host_indices) != len(keys) * pages.pool.page_size:
            raise ValueError("Expected one full host page per key")
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            keys = pages.keys(keys)
            if write:
                ok, count, elapsed = pages.put(
                    keys, host_indices, getattr(extra_info, "target", None)
                )
            else:
                ok, count, elapsed = pages.get(keys, host_indices)
        if self.enable_storage_metrics and count and elapsed > 0:
            page_counts = self.backup_pgs if write else self.prefetch_pgs
            bandwidth = self.backup_bandwidth if write else self.prefetch_bandwidth
            page_counts.append(count)
            bandwidth.append(count * pages.rank_bytes / (1 << 30) / elapsed)
        return ok

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if self.mem_pool_host.kv_buffer is None:
            # DeepSeek V4's KV anchor is logical only; v2 side pools carry data.
            return [True] * len(keys)

        if self.pieceput is not None:
            return self._pieceput_io(keys, host_indices, extra_info, write=True)
        # Write path carries the request context: the backup op's
        # caller_id/caller_role and -- when the hicache span was exported --
        # its trace_id/span_id reach the bridge so backup spans correlate to
        # the (real or virtual) root.
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            # Apply config prefix if available.
            keys = self._tag_keys(keys)

            key_strs, buffer_ptrs, buffer_sizes = self._batch_preprocess(
                keys, host_indices
            )
            key_multiplier = len(key_strs) // len(keys)
            group_ids = (
                self._expand_group_ids(keys, key_multiplier)
                if self._can_use_group_semantics()
                else None
            )
            exist_result = self._batch_exist(key_strs)

            set_keys = []
            set_buffer_ptrs = []
            set_buffer_sizes = []
            set_indices = []
            set_results = [-1] * len(key_strs)
            for i in range(len(key_strs)):
                if exist_result[i] != 1:
                    set_keys.append(key_strs[i])
                    set_buffer_ptrs.append(buffer_ptrs[i])
                    set_buffer_sizes.append(buffer_sizes[i])
                    set_indices.append(i)
                else:
                    set_results[i] = 0

            # Only set non-existing keys to storage
            if len(set_keys) > 0:
                start_time = time.perf_counter()
                put_results = self._put_batch_zero_copy_impl(
                    set_keys,
                    set_buffer_ptrs,
                    set_buffer_sizes,
                    self._filter_group_ids(group_ids, set_indices),
                )
                end_time = time.perf_counter()

                if self.enable_storage_metrics:
                    if self.unified_suffixes is not None:
                        # Chunks differ in size (a short final layer range), so count
                        # the pages touched and the bytes actually put.
                        backup_pages = len({i // key_multiplier for i in set_indices})
                    else:
                        backup_pages = len(set_keys)
                    self.backup_pgs.append(backup_pages)
                    self.backup_bandwidth.append(
                        self._transfer_gb(set_buffer_sizes) / (end_time - start_time)
                    )

                for i in range(len(set_indices)):
                    set_results[set_indices[i]] = put_results[i]

            return self._batch_postprocess(set_results, is_set_operate=True)

    def set(
        self,
        key,
        value: Optional[Any] = None,
        target_location: Optional[List[int]] = None,
        target_sizes: Optional[List[int]] = None,
    ) -> bool:
        # Only support zero copy set for now
        assert target_location is not None and target_sizes is not None
        exist_result = self._batch_exist([key])
        if exist_result[0] == 1:
            return True
        put_result = self._put_batch_zero_copy_impl(
            [key], [target_location], [target_sizes]
        )
        return put_result[0] == 0

    def batch_set(
        self,
        keys: List[str],
        values: Optional[List[torch.Tensor]] = None,
        target_locations: Optional[List[int]] = None,
        target_sizes: Optional[List[int]] = None,
    ) -> bool:
        # Only support zero copy set for now
        assert target_locations is not None and target_sizes is not None
        assert len(keys) == len(target_locations) == len(target_sizes)

        if len(keys) == 0:
            return False

        for i in range(len(keys)):
            if (
                keys[i] is None
                or target_locations[i] is None
                or target_sizes[i] is None
            ):
                return False

        exist_result = self._batch_exist(keys)
        set_keys = []
        set_target_locations = []
        set_target_sizes = []
        set_indices = []
        for i in range(len(keys)):
            if exist_result[i] != 1:
                set_keys.append(keys[i])
                set_target_locations.append(target_locations[i])
                set_target_sizes.append(target_sizes[i])
                set_indices.append(i)
        # Only set non-existing keys to storage
        start_time = time.perf_counter()
        put_result = self._put_batch_zero_copy_impl(
            set_keys, set_target_locations, set_target_sizes
        )
        end_time = time.perf_counter()

        if self.enable_storage_metrics:
            self.backup_pgs.append(len(set_keys))
            self.backup_bandwidth.append(
                self._transfer_gb(set_target_sizes) / (end_time - start_time)
            )

        for i in range(len(set_indices)):
            if put_result[i] == 0:
                exist_result[set_indices[i]] = 1

        success_count = 0
        for i in range(len(keys)):
            if exist_result[i] == 0:
                break
            success_count += 1
        # TODO: return the number of consecutive successful operations from the start.
        return success_count == len(keys)

    def get(
        self,
        key,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        assert target_location is not None and target_sizes is not None
        get_result = self._get_batch_zero_copy_impl(
            [key], [target_location], [target_sizes]
        )
        return get_result[0] >= 0

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> int:
        assert len(keys) == len(target_locations) == len(target_sizes)
        if len(keys) == 0:
            return 0

        start_time = time.perf_counter()
        get_result = self._get_batch_zero_copy_impl(
            keys, target_locations, target_sizes
        )
        end_time = time.perf_counter()

        if self.is_mla_backend:
            key_multiplier = 1
        else:
            key_multiplier = 2

        if self.enable_storage_metrics:
            self.prefetch_pgs.append(len(keys))
            self.prefetch_bandwidth.append(
                self._transfer_gb(target_sizes) / (end_time - start_time)
            )

        for i in range(len(keys)):
            if get_result[i] < 0:
                return i // key_multiplier
        return len(keys) // key_multiplier

    def exists(self, key) -> bool:
        exist_result = self._batch_exist([key])
        return exist_result[0] == 1

    def batch_exists(
        self, keys, extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        keys = self._tag_keys(keys)
        if self.pieceput is not None:
            query_keys = keys
            key_multiplier = 1
        elif self.unified_suffixes is not None:
            # A page is a hit only when every chunk this rank owns exists.
            query_keys = self._unified_object_keys(keys)
            key_multiplier = len(self.unified_suffixes)
        elif self.is_mla_backend:
            query_keys = [f"{key}_{self.mla_suffix}_k" for key in keys]
            key_multiplier = 1
        else:
            query_keys = []
            if self.should_split_heads:
                for key in keys:
                    for suffix in self.mha_suffix:
                        query_keys.append(f"{key}_{suffix}_k")
                        query_keys.append(f"{key}_{suffix}_v")
                key_multiplier = 2 * self.split_factor
            else:
                for key in keys:
                    query_keys.append(f"{key}_{self.mha_suffix}_k")
                    query_keys.append(f"{key}_{self.mha_suffix}_v")
                key_multiplier = 2

        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            exist_result = self._batch_exist(query_keys)
        for i in range(len(query_keys)):
            if exist_result[i] != 1:
                return i // key_multiplier
        return len(query_keys) // key_multiplier

    def _mount_hbm_segment(self) -> Optional[MooncakeHbmSegment]:
        if not self.config.hbm_segment_size:
            return None
        if self.config.standalone_storage:
            raise ValueError(
                "hbm_segment_size mounts this process's device memory; it "
                "cannot be combined with standalone_storage."
            )
        device = torch.cuda.current_device()
        size = resolve_hbm_segment_bytes(
            self.config.hbm_segment_size,
            device=device,
            mem_fraction_static=get_schedule().mem_fraction_static,
        )
        if size == 0:
            logger.warning("hbm_segment_size resolved to 0 bytes; lending no HBM.")
            return None
        return MooncakeHbmSegment(
            store=self.store, size=size, protocol=self.config.protocol, device=device
        )

    def close(self):
        # MooncakeDistributedStore will automatically call the destructor, so
        # it is unnecessary to close it manually.
        if self.hbm_segment is not None:
            self.hbm_segment.close()
            self.hbm_segment = None

    def clear(self) -> None:
        self.store.remove_all()

    def _put_batch_zero_copy_impl(
        self,
        key_strs: List[str],
        buffer_ptrs: List[Any],
        buffer_sizes: List[Any],
        group_ids: Optional[List[str]] = None,
        session_ids: Optional[List[str]] = None,
    ) -> List[int]:
        request_group_ids = None
        if self._can_use_group_semantics() and group_ids is not None:
            if len(group_ids) != len(key_strs):
                raise ValueError(
                    "Mooncake group_ids length must match key_strs length: "
                    f"{len(group_ids)} != {len(key_strs)}"
                )
            request_group_ids = group_ids

        replicate_config = None
        if (
            self._use_custom_replica_config
            or request_group_ids is not None
            or session_ids is not None
        ):
            replicate_config = self._new_replicate_config(
                group_ids=request_group_ids,
                session_ids=session_ids,
            )

        if self._uses_multi_buffer(buffer_ptrs):
            if replicate_config is None:
                replicate_config = self._new_replicate_config()
            return self.store.batch_put_from_multi_buffers(
                key_strs, buffer_ptrs, buffer_sizes, replicate_config
            )
        elif replicate_config is not None:
            return self.store.batch_put_from(
                key_strs, buffer_ptrs, buffer_sizes, replicate_config
            )
        else:
            return self.store.batch_put_from(key_strs, buffer_ptrs, buffer_sizes)

    def _get_batch_zero_copy_impl(
        self, key_strs: List[str], buffer_ptrs: List[Any], buffer_sizes: List[Any]
    ) -> List[int]:
        if self._uses_multi_buffer(buffer_ptrs):
            return self.store.batch_get_into_multi_buffers(
                key_strs, buffer_ptrs, buffer_sizes
            )
        return self.store.batch_get_into(key_strs, buffer_ptrs, buffer_sizes)

    def _batch_exist(self, key_strs: List[str]) -> List[int]:
        return self.store.batch_is_exist(key_strs)

    def _batch_exist_pool_pages(
        self, keys: List[str], prepared: list, kv_pages: int, probe: bool
    ) -> List[int]:
        if not keys or not probe:
            return self._batch_exist(keys) if keys else []
        exists = [0] * len(keys)
        leased = []
        for transfer, key_multiplier, start, end in prepared:
            if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                # Only the window at the restore point is read; it is leased later.
                stop = start + kv_pages * key_multiplier
                exists[start:stop] = self.store.batch_probe_key(keys[start:stop])
            else:
                leased.extend(range(start, end))
        if leased:
            results = self._batch_exist([keys[i] for i in leased])
            for i, result in zip(leased, results):
                exists[i] = result
        return exists

    def get_stats(self):
        storage_metrics = StorageMetrics()
        storage_metrics.prefetch_pgs.extend(self.prefetch_pgs)
        storage_metrics.backup_pgs.extend(self.backup_pgs)
        storage_metrics.prefetch_bandwidth.extend(self.prefetch_bandwidth)
        storage_metrics.backup_bandwidth.extend(self.backup_bandwidth)
        self.prefetch_pgs.clear()
        self.backup_pgs.clear()
        self.prefetch_bandwidth.clear()
        self.backup_bandwidth.clear()
        return storage_metrics
