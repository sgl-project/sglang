import atexit
import concurrent.futures
import hashlib
import json
import logging
import os
import signal
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps
from typing import Any, List, Optional, Tuple

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    l3_page_span,
)
from sglang.srt.mem_cache.pool_host import HostKVCache
from sglang.srt.mem_cache.storage.hf3fs.hf3fs_client import Hf3fsClient
from sglang.srt.observability.metrics_collector import StorageMetrics

logger = logging.getLogger(__name__)


class Hf3fsMetadataInterface(ABC):
    """Interface for HF3FS metadata operations."""

    @abstractmethod
    def initialize(
        self, rank: int, num_pages: int, namespace: str = PoolName.KV
    ) -> None:
        """Initialize the metadata service with specified number of pages."""
        pass

    @abstractmethod
    def reserve_and_allocate_page_indices(
        self,
        rank: int,
        keys: List[Tuple[str, str]],
        namespace: str = PoolName.KV,
    ) -> List[Tuple[bool, int]]:
        """
        Reserve and allocate page indices for the specified keys.
        Args:
            rank: The rank of the process.
            keys: The keys to reserve and allocate page indices for. Each tuple contains a key and the key of its prefix block.
            namespace: The namespace (pool type) for the metadata.
        Returns:
            List[Tuple[bool, int]]: A list of tuples, where each tuple contains a boolean indicating whether the key has existed and an integer indicating the allocated page index.
        """
        pass

    @abstractmethod
    def confirm_write(
        self,
        rank: int,
        written_keys_to_confirm: List[Tuple[str, int]],
        pages_to_release: List[int],
        namespace: str = PoolName.KV,
    ) -> None:
        """
        Confirm that key-value pairs have been successfully written to storage.
        Args:
            rank: The rank of the process.
            written_keys_to_confirm: A list of tuples, where each tuple contains a key and its corresponding page index.
            pages_to_release: A list of page indices to be released.
            namespace: The namespace (pool type) for the metadata.
        """
        pass

    @abstractmethod
    def get_page_indices(
        self, rank: int, keys: List[str], namespace: str = PoolName.KV
    ) -> List[Optional[int]]:
        """
        Get page indices for the specified keys.
        Args:
            rank: The rank of the process.
            keys: A list of keys.
            namespace: The namespace (pool type) for the metadata.
        Returns:
            List[Optional[int]]: A list of integers representing the page indices for the specified keys.
                                 If a key is not found, the corresponding index will be None.
        """
        pass

    @abstractmethod
    def delete_keys(
        self, rank: int, keys: List[str], namespace: str = PoolName.KV
    ) -> None:
        """Delete specified keys and their associated pages."""
        pass

    @abstractmethod
    def exists(
        self, rank: int, keys: List[str], namespace: str = PoolName.KV
    ) -> List[bool]:
        """Check if the specified keys exist."""
        pass

    @abstractmethod
    def clear(self, rank: int, namespace: str = PoolName.KV) -> None:
        """Clear all key-value pairs and page allocations for the specified rank."""
        pass


class AtomicCounter:
    def __init__(self, n: int):
        assert n > 0
        self.n = n
        self._value = 0
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            current = self._value
            self._value = (current + 1) % self.n
            return current


def synchronized():
    def _decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with self.lock:
                return func(self, *args, **kwargs)

        return wrapper

    return _decorator


def create_hf3fs_client(
    path: str,
    size: int,
    bytes_per_page: int,
    entries: int,
    client_timeout: int,
    use_mock: bool = False,
) -> Hf3fsClient:
    """Factory function to create appropriate HF3FS client.

    Args:
        path: File path for storage
        size: Total size of storage file
        bytes_per_page: Bytes per page
        entries: Number of entries for batch operations
        use_mock: Whether to use mock client instead of real usrbio client

    Returns:
    """
    if use_mock:
        from sglang.srt.mem_cache.storage.hf3fs.hf3fs_client import Hf3fsMockClient

        logger.info(f"[Rank Using Hf3fsMockClient for testing")
        return Hf3fsMockClient(path, size, bytes_per_page, entries)
    else:
        from sglang.srt.mem_cache.storage.hf3fs.hf3fs_usrbio_client import (
            Hf3fsUsrBioClient,
        )

        return Hf3fsUsrBioClient(path, size, bytes_per_page, entries, client_timeout)


@dataclass
class _PoolStorageCtx:
    """Per-pool storage context for hybrid KV cache pools."""

    pool_name: str
    bytes_per_page: int
    num_pages: int
    namespace: str
    clients: List[Hf3fsClient]
    gb_per_page: float


class HiCacheHF3FS(HiCacheStorage):
    """HiCache backend that stores KV cache pages in HF3FS files."""

    default_env_var: str = "SGLANG_HICACHE_HF3FS_CONFIG_PATH"

    def __init__(
        self,
        rank: int,
        file_path: str,
        file_size: int,
        numjobs: int,
        bytes_per_page: int,
        entries: int,
        client_timeout: int,
        dtype: torch.dtype,
        metadata_client: Hf3fsMetadataInterface,
        is_mla_model: bool = False,
        is_page_first_layout: bool = False,
        use_mock_client: bool = False,
        enable_storage_metrics: bool = False,
        tp_size: int = 1,
        storage_config: Optional[HiCacheStorageConfig] = None,
    ):
        self.rank = rank
        self.tp_rank = rank
        self.tp_size = tp_size
        self.file_path = file_path
        self.file_size = file_size
        self.numjobs = numjobs
        self.bytes_per_page = bytes_per_page
        self.gb_per_page = bytes_per_page / (1 << 30)
        self.entries = entries
        self.client_timeout = client_timeout
        self.dtype = dtype
        self.metadata_client = metadata_client
        self.is_mla_model = is_mla_model
        self.is_page_first_layout = is_page_first_layout
        self.enable_storage_metrics = enable_storage_metrics
        self.use_mock_client = use_mock_client
        self.numel = self.bytes_per_page // self.dtype.itemsize
        self.num_pages = self.file_size // self.bytes_per_page
        self.skip_backup = False
        self.namespace: str = PoolName.KV
        self._dcp_topology = None
        self._dcp_shard = None
        if storage_config is not None and storage_config.dcp_size > 1:
            if not self.is_mla_model:
                raise ValueError("hf3fs DCP storage requires an MLA host pool.")
            # The process rank remains attention-local; only equivalent DCP
            # shards in different TP groups share file and metadata identity.
            self.rank = storage_config.dcp_rank
            self.skip_backup = not storage_config.is_storage_writer
            raw_model_name = storage_config.model_name or ""
            model_name = "-".join(raw_model_name.split("/"))
            # Sanitization is only for readability. The digest prevents distinct
            # model IDs such as "org/model" and "org-model" from sharing state.
            model_identity = hashlib.sha256(raw_model_name.encode("utf-8")).hexdigest()
            model_name = f"{model_name}-{model_identity}"
            self._dcp_topology = (
                f"{model_name}_tp{storage_config.tp_size}_dcp{storage_config.dcp_size}"
                f"_page{storage_config.logical_page_size}_pp{storage_config.pp_size}"
                f"_cp{storage_config.attn_cp_size}"
            )
            self._dcp_shard = (
                f"dcp{storage_config.dcp_rank}_pp{storage_config.pp_rank}"
                f"_cp{storage_config.attn_cp_rank}"
            )
            self.file_path = f"{file_path}.{self._dcp_topology}.{self._dcp_shard}.bin"
            self.namespace = f"{PoolName.KV}:{self._dcp_topology}:{self._dcp_shard}"
        elif self.is_mla_model and self.rank != 0:
            # Preserve the legacy DCP-1 MLA layout byte-for-byte.
            self.skip_backup = True
            self.rank = 0

        self.is_zero_copy = False

        logger.info(
            f"[Rank {self.rank}] HiCacheHF3FS Client Initializing: "
            f"file_path={self.file_path}, "
            f"file_size={self.file_size / (2**30):.2f} GB, "
            f"num_pages={self.num_pages}, "
            f"is_mla_model={self.is_mla_model}"
        )

        self.ac = AtomicCounter(self.numjobs)
        self.clients = [
            create_hf3fs_client(
                self.file_path,
                self.file_size,
                self.bytes_per_page,
                self.entries,
                self.client_timeout,
                use_mock_client,
            )
            for _ in range(numjobs)
        ]
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.numjobs, thread_name_prefix=f"HiCacheHF3FS-Rank{self.rank}"
        )

        self.metadata_client.initialize(
            self.rank, self.num_pages, namespace=self.namespace
        )
        self.lock = threading.RLock()
        self._pool_storage_ctx: dict = {}

        atexit.register(self.close)

        signal.signal(signal.SIGINT, lambda sig, frame: self.close())
        signal.signal(signal.SIGTERM, lambda sig, frame: self.close())
        signal.signal(signal.SIGQUIT, lambda sig, frame: self.close())

        self.prefetch_pgs = []
        self.backup_pgs = []
        self.prefetch_bandwidth = []
        self.backup_bandwidth = []

    @staticmethod
    def from_env_config(
        bytes_per_page: int,
        dtype: torch.dtype,
        storage_config: HiCacheStorageConfig = None,
    ) -> "HiCacheHF3FS":
        """Create a HiCacheHF3FS instance from environment configuration.

        Environment:
            - Uses env var stored in `HiCacheHF3FS.default_env_var` to locate a JSON config.
            - Falls back to a local single-machine config when the env var is not set.

        Raises:
            ValueError: If MLA Model is requested without global metadata server or required keys are missing.
        """
        from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
            Hf3fsGlobalMetadataClient,
            Hf3fsLocalMetadataClient,
        )

        use_mock_client = False
        if storage_config is not None:
            rank, is_mla_model, is_page_first_layout = (
                storage_config.tp_rank,
                storage_config.is_mla_model,
                storage_config.is_page_first_layout,
            )

            if storage_config.extra_config is not None:
                use_mock_client = storage_config.extra_config.get(
                    "use_mock_hf3fs_client", False
                )
        else:
            rank, is_mla_model, is_page_first_layout = (
                0,
                False,
                False,
            )

        mla_unsupported_msg = f"MLA model is not supported without global metadata server, please refer to https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/hf3fs/docs/deploy_sglang_3fs_multinode.md"

        config_path = os.getenv(HiCacheHF3FS.default_env_var)
        if not config_path:
            if is_mla_model:
                raise ValueError(mla_unsupported_msg)

            return HiCacheHF3FS(
                rank=rank,
                file_path=f"/data/hicache.{rank}.bin",
                file_size=1 << 40,
                numjobs=16,
                bytes_per_page=bytes_per_page,
                entries=8,
                client_timeout=5,
                dtype=dtype,
                metadata_client=Hf3fsLocalMetadataClient(),
                is_page_first_layout=is_page_first_layout,
                use_mock_client=use_mock_client,
            )

        try:
            with open(config_path, "r") as f:
                config = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to load config from {config_path}: {str(e)}")

        # Check required keys (metadata_server_url is now optional)
        required_keys = {
            "file_path_prefix",
            "file_size",
            "numjobs",
            "entries",
        }
        missing_keys = required_keys - set(config.keys())
        if missing_keys:
            raise ValueError(f"Missing required keys in config: {missing_keys}")

        # Choose metadata client based on configuration
        if config.get("metadata_server_url"):
            # Use global metadata client to connect to metadata server
            metadata_server_url = config["metadata_server_url"]
            metadata_client = Hf3fsGlobalMetadataClient(metadata_server_url)

            logger.info(
                f"Using global metadata client with server url: {metadata_server_url}"
            )
        else:
            # Enable MLA optimization only when using the global metadata client
            if is_mla_model:
                raise ValueError(mla_unsupported_msg)

            # Use local metadata client for single-machine deployment
            metadata_client = Hf3fsLocalMetadataClient()

        rank_for_path = 0 if is_mla_model else rank
        use_dcp_identity = storage_config is not None and storage_config.dcp_size > 1
        file_path = (
            config["file_path_prefix"]
            if use_dcp_identity
            else f"{config['file_path_prefix']}.{rank_for_path}.bin"
        )
        return HiCacheHF3FS(
            rank=rank,
            # DCP derives the canonical shard path from HiCacheStorageConfig.
            file_path=file_path,
            file_size=int(config["file_size"]),
            numjobs=int(config["numjobs"]),
            bytes_per_page=bytes_per_page,
            entries=int(config["entries"]),
            client_timeout=config.get("client_timeout", 5),
            dtype=dtype,
            metadata_client=metadata_client,
            is_mla_model=is_mla_model,
            is_page_first_layout=is_page_first_layout,
            use_mock_client=use_mock_client,
            enable_storage_metrics=storage_config.enable_storage_metrics,
            tp_size=storage_config.tp_size,
            storage_config=storage_config,
        )

    @staticmethod
    def _validate_page_bytes(page: torch.Tensor, expected: int) -> None:
        actual = page.numel() * page.element_size()
        if actual != expected:
            raise ValueError(
                f"hf3fs page byte count mismatch: expected {expected}, got {actual}."
            )

    @staticmethod
    def _page_starts(host_pool, keys, host_indices) -> List[Any]:
        span = l3_page_span(host_pool)
        if span <= 0:
            raise ValueError(f"hf3fs logical page span must be positive, got {span}.")
        expected = len(keys) * span
        if host_indices is None:
            if expected:
                raise ValueError(
                    f"hf3fs host_indices length mismatch: expected {expected}, got 0."
                )
            return []
        actual = len(host_indices)
        if actual != expected:
            raise ValueError(
                f"hf3fs host_indices length mismatch: expected {expected} "
                f"for {len(keys)} keys with span {span}, got {actual}."
            )
        return [host_indices[i * span] for i in range(len(keys))]

    def _pool_namespace(self, pool_name) -> str:
        if self._dcp_topology is None:
            return pool_name
        return f"{pool_name}:{self._dcp_topology}:{self._dcp_shard}"

    def _batch_get(
        self,
        keys: List[str],
        values: List[torch.Tensor],
    ) -> List[bool]:
        page_indices = self.metadata_client.get_page_indices(
            self.rank, keys, namespace=self.namespace
        )
        if len(page_indices) != len(keys):
            logger.error(
                f"[Rank {self.rank}] HiCacheHF3FS get: page_indices length {len(page_indices)} mismatch keys length {len(keys)}."
            )
            return [False] * len(keys)
        batch_indices, file_offsets = [], []
        for i, page_index in enumerate(page_indices):
            if page_index is not None:
                batch_indices.append(i)
                file_offsets.append(page_index * self.bytes_per_page)

        for target_location in values:
            assert target_location.is_contiguous()
            self._validate_page_bytes(target_location, self.bytes_per_page)
        # Only hit positions have file offsets; keep their targets aligned.
        file_results = [values[j] for j in batch_indices]

        start_time = time.perf_counter()

        futures = [
            self.executor.submit(
                self.clients[self.ac.next()].batch_read,
                file_offsets[i : i + self.entries],
                file_results[i : i + self.entries],
            )
            for i in range(0, len(batch_indices), self.entries)
        ]
        read_results = [result for future in futures for result in future.result()]

        end_time = time.perf_counter()
        ionum = len(batch_indices)

        if self.enable_storage_metrics:
            self.prefetch_pgs.append(ionum)
            self.prefetch_bandwidth.append(
                ionum / (end_time - start_time) * self.gb_per_page
            )

        results = [False] * len(keys)
        for batch_index, read_result in zip(batch_indices, read_results):
            if read_result == self.bytes_per_page:
                results[batch_index] = True
            else:
                logger.error(
                    f"[Rank {self.rank}] HiCacheHF3FS get {keys[batch_index]} failed"
                )

        return results

    def _batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
    ) -> List[bool]:
        # In MLA backend, only one rank needs to backup the KV cache
        if self.skip_backup:
            return True

        # Todo: Add prefix block's hash key
        key_with_prefix = [(key, "") for key in keys]
        indices = self.metadata_client.reserve_and_allocate_page_indices(
            self.rank, key_with_prefix, namespace=self.namespace
        )
        if len(indices) != len(keys):
            logger.error(
                f"[Rank {self.rank}] HiCacheHF3FS batch_get: mismatched lengths {len(indices)} != {len(keys)}"
            )
            # free allocated pages
            if indices:
                self.metadata_client.confirm_write(
                    self.rank,
                    [],
                    [
                        page_index
                        for is_written, page_index in indices
                        if not is_written and page_index != -1
                    ],
                    namespace=self.namespace,
                )
            return [False] * len(keys)
        batch_indices, file_offsets, file_values = [], [], []
        pages_to_release = []

        try:
            for i, (value, (is_written, page_index)) in enumerate(zip(values, indices)):
                if is_written or page_index == -1:
                    continue

                batch_indices.append(i)
                file_offsets.append(page_index * self.bytes_per_page)
                assert value.is_contiguous()
                self._validate_page_bytes(value, self.bytes_per_page)
                file_values.append(value)
        except Exception:
            # A malformed source page must not strand newly reserved metadata pages.
            self.metadata_client.confirm_write(
                self.rank,
                [],
                [
                    page_index
                    for is_written, page_index in indices
                    if not is_written and page_index != -1
                ],
                namespace=self.namespace,
            )
            raise

        start_time = time.perf_counter()

        futures = [
            self.executor.submit(
                self.clients[self.ac.next()].batch_write,
                file_offsets[i : i + self.entries],
                file_values[i : i + self.entries],
            )
            for i in range(0, len(batch_indices), self.entries)
        ]
        write_results = [
            result == self.bytes_per_page
            for future in futures
            for result in future.result()
        ]

        end_time = time.perf_counter()
        ionum = len(batch_indices)

        if self.enable_storage_metrics:
            self.backup_pgs.append(ionum)
            self.backup_bandwidth.append(
                ionum / (end_time - start_time) * self.gb_per_page
            )

        written_keys_to_confirm = []
        results = [index[0] for index in indices]
        for batch_index, write_result in zip(batch_indices, write_results):
            key = keys[batch_index]
            page_index = indices[batch_index][1]
            if write_result:
                written_keys_to_confirm.append((key, page_index))
            else:
                logger.error(f"[Rank {self.rank}] HiCacheHF3FS set {key} failed")
                pages_to_release.append(page_index)
            results[batch_index] = write_result

        if len(written_keys_to_confirm) > 0 or len(pages_to_release) > 0:
            self.metadata_client.confirm_write(
                self.rank,
                written_keys_to_confirm,
                pages_to_release,
                namespace=self.namespace,
            )

        return results

    def delete(self, key: str) -> None:
        self.metadata_client.delete_keys(self.rank, [key], namespace=self.namespace)

    def exists(self, key: str) -> bool:
        result = self.metadata_client.exists(self.rank, [key], namespace=self.namespace)
        return result[0] if result else False

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        factor = 1
        if self.mha_zero_copy:
            keys = self._get_mha_zero_copy_keys(keys)
            factor = 2

        results = self.metadata_client.exists(self.rank, keys, namespace=self.namespace)

        i = 0
        while i < len(keys) and results[i]:
            i += 1

        return i // factor

    def clear(self) -> None:
        try:
            self.metadata_client.clear(self.rank, namespace=self.namespace)
            for ctx in getattr(self, "_pool_storage_ctx", {}).values():
                self.metadata_client.clear(self.rank, namespace=ctx.namespace)
            logger.info(f"Cleared HiCacheHF3FS for rank {self.rank}")
        except Exception as e:
            logger.error(f"Failed to clear HiCacheHF3FS: {e}")

    def close(self) -> None:
        try:
            for c in self.clients:
                c.close()
            for ctx in getattr(self, "_pool_storage_ctx", {}).values():
                for c in ctx.clients:
                    c.close()
            self.executor.shutdown(wait=True)
        except Exception as e:
            logger.error(f"close HiCacheHF3FS: {e}")
        logger.info("close HiCacheHF3FS")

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

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        is_zero_copy = mem_pool_host.layout in [
            "page_first",
            "page_first_direct",
        ]
        mha_zero_copy = is_zero_copy and not self.is_mla_model
        if mha_zero_copy:
            # Page-first MHA registers K and V separately with K-sized pages;
            # its dummy flat page contains both components and is twice as large.
            page = mem_pool_host.get_data_page(0, flat=False)
            for component in self._get_mha_zero_copy_values([page]):
                self._validate_page_bytes(component, self.bytes_per_page)
        else:
            page = mem_pool_host.get_dummy_flat_data_page()
            self._validate_page_bytes(page, self.bytes_per_page)
        super().register_mem_pool_host(mem_pool_host)
        self.is_zero_copy = is_zero_copy
        self.mha_zero_copy = mha_zero_copy

        logger.info(f"{self.is_zero_copy=}, layout={self.mem_pool_host.layout}")

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if host_pool_name == PoolName.KV:
            return
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

        # A replicated index-K key packs several physical pages. Size from the
        # actual flat payload rather than one physical page's token geometry.
        page = host_pool.get_dummy_flat_data_page()
        pool_bytes_per_page = page.numel() * page.element_size()
        pool_num_pages = self.file_size // pool_bytes_per_page
        pool_file_path = f"{self.file_path}.{host_pool_name}"
        namespace = self._pool_namespace(host_pool_name)

        pool_clients = [
            create_hf3fs_client(
                pool_file_path,
                self.file_size,
                pool_bytes_per_page,
                self.entries,
                self.client_timeout,
                self.use_mock_client,
            )
            for _ in range(self.numjobs)
        ]

        self.metadata_client.initialize(self.rank, pool_num_pages, namespace=namespace)

        self._pool_storage_ctx[host_pool_name] = _PoolStorageCtx(
            pool_name=host_pool_name,
            bytes_per_page=pool_bytes_per_page,
            num_pages=pool_num_pages,
            namespace=namespace,
            clients=pool_clients,
            gb_per_page=pool_bytes_per_page / (1 << 30),
        )
        logger.info(
            f"[Rank {self.rank}] Registered hybrid pool '{host_pool_name}': "
            f"bytes_per_page={pool_bytes_per_page}, num_pages={pool_num_pages}, "
            f"namespace={namespace}, file={pool_file_path}"
        )

    def _get_mha_zero_copy_keys(self, keys: List[str]) -> List[str]:
        _keys = []
        for k in keys:
            _keys.append(f"{k}-k")
            _keys.append(f"{k}-v")
        return _keys

    def _get_mha_zero_copy_values(
        self, values: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        _values = []
        for value in values:
            _values.append(value[0])
            _values.append(value[1])
        return _values

    def _batch_get_preprocess(self, keys, host_indices):
        starts = self._page_starts(self.mem_pool_host, keys, host_indices)
        page_num = len(keys)
        # host_indices to kv_buffer
        flat = not self.is_zero_copy
        values = (
            [
                self.mem_pool_host.get_data_page(starts[i], flat=flat)
                for i in range(page_num)
            ]
            if self.is_zero_copy
            else [
                self.mem_pool_host.get_dummy_flat_data_page() for _ in range(page_num)
            ]
        )

        if self.mha_zero_copy:
            keys = self._get_mha_zero_copy_keys(keys)
            values = self._get_mha_zero_copy_values(values)

        return keys, values

    def _batch_get_postprocess(self, host_indices, values, results):
        span = l3_page_span(self.mem_pool_host)
        if span <= 0:
            raise ValueError(f"hf3fs logical page span must be positive, got {span}.")
        page_num = len(host_indices) // span

        if self.is_zero_copy:
            if not self.is_mla_model:
                results = [
                    (results[2 * i] and results[2 * i + 1]) for i in range(page_num)
                ]
                results = results[:page_num]
            return results

        for i in range(page_num):
            if not results[i]:
                break
            self.mem_pool_host.set_from_flat_data_page(
                host_indices[i * span], values[i]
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

            pool_name = transfer.name
            ctx = self._pool_storage_ctx.get(pool_name)
            if ctx is None:
                final_pages = 0
                break

            component_keys = [
                self._pool_component_key(key, pool_name) for key in keys[:kv_pages]
            ]
            exists_results = self.metadata_client.exists(
                self.rank, component_keys, namespace=ctx.namespace
            )

            boundary = 0
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                try:
                    boundary = exists_results.index(False)
                except ValueError:
                    boundary = kv_pages
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(kv_pages, 0, -1):
                    if all(
                        exists_results[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        boundary = prefix_len
                        break

            if boundary:
                hit_count[pool_name] = boundary
            final_pages = min(final_pages, boundary)

        return PoolTransferResult(final_pages, hit_count)

    def _pool_batch_get(self, transfer: PoolTransfer) -> List[bool]:
        pool_name = transfer.name
        ctx = self._pool_storage_ctx[pool_name]
        host_pool = self.registered_pools[pool_name]
        keys = transfer.keys
        host_indices = transfer.host_indices
        starts = self._page_starts(host_pool, keys, host_indices)
        page_num = len(keys)

        component_keys = [self._pool_component_key(key, pool_name) for key in keys]
        page_indices = self.metadata_client.get_page_indices(
            self.rank, component_keys, namespace=ctx.namespace
        )

        batch_indices, file_offsets, values = [], [], []
        for i, page_index in enumerate(page_indices):
            if page_index is not None:
                batch_indices.append(i)
                file_offsets.append(page_index * ctx.bytes_per_page)
                value = host_pool.get_dummy_flat_data_page()
                self._validate_page_bytes(value, ctx.bytes_per_page)
                values.append(value)

        if not batch_indices:
            return [False] * page_num

        start_time = time.perf_counter()
        futures = [
            self.executor.submit(
                ctx.clients[self.ac.next()].batch_read,
                file_offsets[j : j + self.entries],
                values[j : j + self.entries],
            )
            for j in range(0, len(batch_indices), self.entries)
        ]
        read_results = [r for f in futures for r in f.result()]
        end_time = time.perf_counter()
        ionum = len(batch_indices)

        if self.enable_storage_metrics:
            self.prefetch_pgs.append(ionum)
            self.prefetch_bandwidth.append(
                ionum / (end_time - start_time) * ctx.gb_per_page
            )

        results = [False] * page_num
        for idx, (batch_idx, read_result) in enumerate(
            zip(batch_indices, read_results)
        ):
            if read_result == ctx.bytes_per_page:
                host_idx = starts[batch_idx].item()
                host_pool.set_from_flat_data_page(host_idx, values[idx])
                results[batch_idx] = True
            else:
                logger.error(
                    f"[Rank {self.rank}][Pool {pool_name.upper()}] HiCacheHF3FS get {keys[batch_idx]} failed"
                )

        return results

    def _pool_component_key(self, key: str, pool_name: PoolName) -> str:
        # Mamba state is TP-sharded even when the model's MLA KV is replicated.
        if self.is_mla_model and pool_name == PoolName.MAMBA:
            return f"{key}_{pool_name}_{self.tp_rank}_{self.tp_size}"
        return f"{key}_{pool_name}"

    def _pool_batch_set(self, transfer: PoolTransfer) -> List[bool]:
        pool_name = transfer.name
        ctx = self._pool_storage_ctx[pool_name]
        host_pool = self.registered_pools[pool_name]
        keys = transfer.keys
        host_indices = transfer.host_indices
        starts = self._page_starts(host_pool, keys, host_indices)
        page_num = len(keys)

        component_keys = [self._pool_component_key(key, pool_name) for key in keys]
        key_with_prefix = [(k, "") for k in component_keys]
        indices = self.metadata_client.reserve_and_allocate_page_indices(
            self.rank, key_with_prefix, namespace=ctx.namespace
        )

        if len(indices) != page_num:
            logger.error(
                f"[Rank {self.rank}] Pool {pool_name}: mismatched indices length"
            )
            if indices:
                self.metadata_client.confirm_write(
                    self.rank,
                    [],
                    [
                        page_index
                        for is_written, page_index in indices
                        if not is_written and page_index != -1
                    ],
                    namespace=ctx.namespace,
                )
            return [False] * page_num

        batch_indices, file_offsets, file_values = [], [], []
        try:
            for i, (is_written, page_index) in enumerate(indices):
                if is_written or page_index == -1:
                    continue
                batch_indices.append(i)
                file_offsets.append(page_index * ctx.bytes_per_page)
                host_idx = starts[i].item()
                data = host_pool.get_data_page(host_idx, flat=True)
                assert data.is_contiguous()
                self._validate_page_bytes(data, ctx.bytes_per_page)
                file_values.append(data)
        except Exception:
            # Sidecar validation must not leak newly reserved pages either.
            self.metadata_client.confirm_write(
                self.rank,
                [],
                [
                    page_index
                    for is_written, page_index in indices
                    if not is_written and page_index != -1
                ],
                namespace=ctx.namespace,
            )
            raise

        start_time = time.perf_counter()
        futures = [
            self.executor.submit(
                ctx.clients[self.ac.next()].batch_write,
                file_offsets[j : j + self.entries],
                file_values[j : j + self.entries],
            )
            for j in range(0, len(batch_indices), self.entries)
        ]
        write_results = [r == ctx.bytes_per_page for f in futures for r in f.result()]
        end_time = time.perf_counter()
        ionum = len(batch_indices)

        if self.enable_storage_metrics:
            self.backup_pgs.append(ionum)
            self.backup_bandwidth.append(
                ionum / (end_time - start_time) * ctx.gb_per_page
            )

        written_keys_to_confirm = []
        pages_to_release = []
        results = [idx[0] for idx in indices]
        for batch_idx, write_ok in zip(batch_indices, write_results):
            key = component_keys[batch_idx]
            page_index = indices[batch_idx][1]
            if write_ok:
                written_keys_to_confirm.append((key, page_index))
            else:
                logger.error(
                    f"[Rank {self.rank}][Pool {pool_name.upper()}] HiCacheHF3FS set {keys[batch_idx]} failed"
                )
                pages_to_release.append(page_index)
            results[batch_idx] = write_ok

        if written_keys_to_confirm or pages_to_release:
            self.metadata_client.confirm_write(
                self.rank,
                written_keys_to_confirm,
                pages_to_release,
                namespace=ctx.namespace,
            )

        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        results = {}
        for transfer in transfers:
            results[transfer.name] = self._pool_batch_get(transfer)
        return results

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        results = {}
        for transfer in transfers:
            results[transfer.name] = self._pool_batch_set(transfer)
        return results

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        keys, values = self._batch_get_preprocess(keys, host_indices)
        results = self._batch_get(keys, values)
        return self._batch_get_postprocess(host_indices, values, results)

    def _batch_set_preprocess(self, keys, host_indices):
        starts = self._page_starts(self.mem_pool_host, keys, host_indices)
        page_num = len(keys)
        # host_indices to kv_buffer
        flat = not self.is_zero_copy
        values = [
            self.mem_pool_host.get_data_page(starts[i], flat=flat)
            for i in range(page_num)
        ]

        if self.mha_zero_copy:
            keys = self._get_mha_zero_copy_keys(keys)
            values = self._get_mha_zero_copy_values(values)

        return keys, values

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        keys, values = self._batch_set_preprocess(keys, host_indices)
        results = self._batch_set(keys, values)
        return results

    # Deprecated
    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        pass

    # Deprecated
    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None] | int:
        pass

    # Deprecated
    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        pass

    # Deprecated
    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        pass
