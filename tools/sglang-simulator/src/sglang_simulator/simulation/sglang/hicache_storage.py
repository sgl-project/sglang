from __future__ import annotations

import fcntl
import os
import sqlite3
import threading
from typing import Any, Iterable, List, Optional

import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.utils.logger import get_logger

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    _maybe_wrap_hicache_storage_failure_injector,
)

logger = get_logger("sglang-simulator")

_SQLITE_HEADER = b"SQLite format 3\x00"
_SQLITE_PARAM_CHUNK = 500
_DUMMY_META_TENSOR = torch.empty(0, dtype=torch.uint8, device="meta")
_DEFAULT_KV_POOLS = (None, "__default__", PoolName.KV)

HiCacheStorageConfig._sim_folded_configs = None


class _LocalState(threading.local):
    conn_state: Optional[tuple[sqlite3.Connection, tuple[int, int]]] = None


class _StorageKeyResolver:
    """Resolve L3 component keys from ``HiCacheStorageConfig`` matching SGLang."""

    def __init__(self, storage_config: HiCacheStorageConfig):
        self.unified_pool_plans = storage_config.unified_pool_plans
        self.unified_suffixes: Optional[tuple[str, ...]] = None
        self.config_suffix = ""
        self.tp_config_suffix = ""

        if self.unified_pool_plans is not None:
            if storage_config.dcp_size != 1:
                raise ValueError("Unified storage requires full pages without DCP.")
            if PoolName.KV not in self.unified_pool_plans:
                raise ValueError("Unified pool plans require the KV anchor plan.")
            suffixes = [
                f"_{suffix}"
                for plan in self.unified_pool_plans.values()
                for suffix in plan.suffixes
            ]
            if len(set(suffixes)) != len(suffixes):
                raise ValueError(
                    "Unified storage suffixes must be unique across pools."
                )
            return

        if storage_config.unified_suffixes is not None:
            raw_suffixes = storage_config.unified_suffixes
            if not raw_suffixes or len(set(raw_suffixes)) != len(raw_suffixes):
                raise ValueError(
                    "Unified storage suffixes must be nonempty and unique."
                )
            if storage_config.dcp_size != 1:
                raise ValueError("Unified storage requires full pages without DCP.")
            spans = storage_config.unified_chunk_spans
            if spans is None and len(raw_suffixes) != 1:
                raise ValueError("Unified multichunk storage requires chunk spans.")
            if spans is not None and len(spans) != len(raw_suffixes):
                raise ValueError("Each unified suffix requires one chunk span.")
            self.unified_suffixes = tuple(f"_{suffix}" for suffix in raw_suffixes)
            return

        if storage_config.unified_chunk_spans is not None:
            raise ValueError("Unified chunk spans require unified storage suffixes.")

        model_name = storage_config.model_name
        model_name = "-".join(model_name.split("/")) if model_name else ""
        shard_suffix = ""
        if storage_config.pp_size > 1:
            shard_suffix += f"_{storage_config.pp_size}_{storage_config.pp_rank}"
        if storage_config.attn_cp_size > 1:
            shard_suffix += (
                f"_cp{storage_config.attn_cp_rank}_{storage_config.attn_cp_size}"
            )

        self.tp_config_suffix = (
            f"_{model_name}_{storage_config.tp_rank}_{storage_config.tp_size}"
            f"{shard_suffix}"
        )
        self.config_suffix = (
            f"_{model_name}{shard_suffix}"
            if storage_config.is_rank_replicated
            else self.tp_config_suffix
        )
        if storage_config.dcp_size > 1:
            dcp_suffix = (
                f"_tp{storage_config.tp_size}_dcp{storage_config.dcp_rank}_{storage_config.dcp_size}"
                f"_page{storage_config.logical_page_size}"
            )
            self.config_suffix += dcp_suffix
            self.tp_config_suffix += dcp_suffix

    def component_keys(
        self,
        key: str,
        pool_name: Optional[str] = None,
        *,
        force_tp_sharded: bool = False,
    ) -> tuple[str, ...]:
        if self.unified_pool_plans is not None:
            target = PoolName.KV if pool_name in _DEFAULT_KV_POOLS else pool_name
            plan = self.unified_pool_plans[target]
            return tuple(f"{key}_{suffix}" for suffix in plan.suffixes)

        if self.unified_suffixes is not None:
            if pool_name not in _DEFAULT_KV_POOLS:
                raise NotImplementedError(
                    "Unified storage key scheme does not support sidecar pools."
                )
            return tuple(f"{key}{suffix}" for suffix in self.unified_suffixes)

        base = key if pool_name in _DEFAULT_KV_POOLS else f"{key}.{pool_name}"
        use_tp = (
            force_tp_sharded
            or pool_name == PoolName.MAMBA
            or base.endswith(f".{PoolName.MAMBA.value}")
        )
        suffix = self.tp_config_suffix if use_tp else self.config_suffix
        return (f"{base}{suffix}",)


class C_StorageBackendFactory(BaseHook):
    HOOK_CLASS_NAME = "StorageBackendFactory"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.storage.backend_factory"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        @classmethod
        def override_create_backend(
            factory_cls,
            backend_name: str,
            storage_config: Optional[HiCacheStorageConfig] = None,
            mem_pool_host: Any = None,
            **kwargs,
        ):
            if backend_name not in factory_cls._registry and not (
                backend_name == "dynamic"
                and storage_config is not None
                and storage_config.extra_config is not None
            ):
                raise ValueError(
                    f"Unknown storage backend '{backend_name}'. "
                    f"Registered backends: {list(factory_cls._registry.keys())}."
                )
            logger.info(
                "Creating simulated shared L3 cache storage backend for '%s'.",
                backend_name,
            )
            backend = MockHiCacheStorage(
                storage_config=storage_config,
                mem_pool_host=mem_pool_host,
                backend_name=backend_name,
            )
            return _maybe_wrap_hicache_storage_failure_injector(backend)

        target.create_backend = override_create_backend


class MockHiCacheStorage(HiCacheStorage):
    """Cross-process shared L3 key store backed by SQLite WAL."""

    requires_rank_local_backup = False
    rank_keyed_mha_drafts = False
    publishes_kv_events = False

    def __init__(
        self,
        storage_config: Optional[HiCacheStorageConfig] = None,
        mem_pool_host: Any = None,
        *,
        storage_path: Optional[str] = None,
        backend_name: Optional[str] = None,
    ):
        self.storage_config = storage_config
        self.backend_name = backend_name
        self.mem_pool_host = mem_pool_host
        self.registered_pools: dict[str, Any] = {}
        if mem_pool_host is not None:
            self.register_mem_pool_host(mem_pool_host)

        if storage_config is None:
            self._lane_resolvers: tuple[_StorageKeyResolver, ...] = ()
        else:
            configs = storage_config._sim_folded_configs or (storage_config,)
            self._lane_resolvers = tuple(_StorageKeyResolver(cfg) for cfg in configs)

        self.storage_file_path: str = os.path.abspath(
            storage_path or Envs.hicache_storage_keys_path()
        )
        parent_dir = os.path.dirname(self.storage_file_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self._local = _LocalState()
        self._connections_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._ensure_db_initialized()

    def consumes_kv_hints(self) -> bool:
        """Simulated storage tracks keys only and does not consume request hints."""
        return False

    def get_kv_hint_source(self) -> Optional[dict]:
        return None

    def register_mem_pool_host(self, mem_pool_host):
        self.mem_pool_host = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        """Register one pool from UnifiedRadixCache's multi-pool HiCache stack."""
        self.registered_pools[str(host_pool_name)] = host_pool

    def on_host_pools_registered(self) -> None:
        pass

    @staticmethod
    def _pool_storage_key(key: str, pool_name: Optional[str] = None) -> str:
        if pool_name in _DEFAULT_KV_POOLS:
            return key
        return f"{key}.{pool_name}"

    def _is_mha_draft_sidecar(self, pool_name: Optional[str]) -> bool:
        if self.backend_name != "mooncake" or pool_name not in (
            PoolName.DRAFT,
            PoolName.DRAFT_SWA,
        ):
            return False
        pool = self.registered_pools.get(str(pool_name))
        if pool is None:
            return False
        from sglang.srt.mem_cache.memory_pool_host import MHATokenToKVPoolHost

        return isinstance(pool, MHATokenToKVPoolHost)

    def _resolve_keys(
        self, key: str, pool_name: Optional[str] = None
    ) -> tuple[str, ...]:
        if not self._lane_resolvers:
            return (self._pool_storage_key(key, pool_name),)
        force_tp = self._is_mha_draft_sidecar(pool_name)
        if len(self._lane_resolvers) == 1:
            return self._lane_resolvers[0].component_keys(
                key, pool_name, force_tp_sharded=force_tp
            )
        return tuple(
            dict.fromkeys(
                stem
                for resolver in self._lane_resolvers
                for stem in resolver.component_keys(
                    key, pool_name, force_tp_sharded=force_tp
                )
            )
        )

    def _open_configured_connection(self, path: str) -> sqlite3.Connection:
        conn = sqlite3.connect(path, timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_entries (storage_key TEXT PRIMARY KEY)"
        )
        return conn

    def _ensure_db_initialized(self) -> None:
        lock_path = f"{self.storage_file_path}.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                legacy_keys: list[str] = []
                if (
                    os.path.exists(self.storage_file_path)
                    and os.path.getsize(self.storage_file_path) > 0
                ):
                    with open(self.storage_file_path, "rb") as f:
                        is_sqlite = f.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER
                    if not is_sqlite:
                        with open(
                            self.storage_file_path, encoding="utf-8", errors="ignore"
                        ) as f:
                            legacy_keys = list(
                                dict.fromkeys(s for line in f if (s := line.strip()))
                            )
                        os.unlink(self.storage_file_path)

                conn = self._open_configured_connection(self.storage_file_path)
                try:
                    if legacy_keys:
                        conn.execute("BEGIN IMMEDIATE")
                        conn.executemany(
                            "INSERT OR IGNORE INTO hicache_entries (storage_key) VALUES (?)",
                            [(k,) for k in legacy_keys],
                        )
                        conn.execute("COMMIT")
                finally:
                    conn.close()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _conn(self) -> sqlite3.Connection:
        cached = self._local.conn_state
        try:
            st = os.stat(self.storage_file_path)
            inode = (st.st_dev, st.st_ino)
            is_nonempty = st.st_size >= len(_SQLITE_HEADER)
        except FileNotFoundError:
            inode = None
            is_nonempty = False

        if cached is not None:
            conn, cached_inode = cached
            if inode is not None and is_nonempty and inode == cached_inode:
                return conn
            self._close_single_conn(conn)
            self._local.conn_state = None

        if inode is None or not is_nonempty:
            self._ensure_db_initialized()
            st = os.stat(self.storage_file_path)
            inode = (st.st_dev, st.st_ino)

        conn = self._open_configured_connection(self.storage_file_path)
        with self._connections_lock:
            self._connections.append(conn)
        self._local.conn_state = (conn, inode)
        return conn

    def _close_single_conn(self, conn: sqlite3.Connection) -> None:
        with self._connections_lock:
            if conn in self._connections:
                self._connections.remove(conn)
        conn.close()

    def _existing_raw_keys(self, raw_keys: Iterable[str]) -> set[str]:
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return set()
        conn = self._conn()
        found: set[str] = set()
        for start in range(0, len(unique), _SQLITE_PARAM_CHUNK):
            chunk = unique[start : start + _SQLITE_PARAM_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT storage_key FROM hicache_entries WHERE storage_key IN ({placeholders})",
                chunk,
            ).fetchall()
            found.update(row[0] for row in rows)
        return found

    def _insert_raw_keys(self, raw_keys: Iterable[str]) -> None:
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO hicache_entries (storage_key) VALUES (?)",
                [(k,) for k in unique],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        if not self.exists(key):
            return None
        return _DUMMY_META_TENSOR if target_location is None else target_location

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        locations = (
            list(target_locations)
            if target_locations is not None
            else [None] * len(keys)
        )
        resolved = [self._resolve_keys(key) for key in keys]
        existing = self._existing_raw_keys(stem for stems in resolved for stem in stems)
        return [
            (_DUMMY_META_TENSOR if loc is None else loc)
            if all(stem in existing for stem in stems)
            else None
            for loc, stems in zip(locations, resolved)
        ]

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        self._insert_raw_keys(self._resolve_keys(key))
        return True

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        extra_info: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        self._insert_raw_keys(stem for key in keys for stem in self._resolve_keys(key))
        return True

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        resolved = [self._resolve_keys(key) for key in keys]
        existing = self._existing_raw_keys(stem for stems in resolved for stem in stems)
        return [all(stem in existing for stem in stems) for stems in resolved]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        self._insert_raw_keys(stem for key in keys for stem in self._resolve_keys(key))
        return [True] * len(keys)

    def exists(self, key: str) -> bool:
        stems = self._resolve_keys(key)
        existing = self._existing_raw_keys(stems)
        return all(stem in existing for stem in stems)

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        if not keys:
            return 0
        resolved = [self._resolve_keys(key) for key in keys]
        existing = self._existing_raw_keys(stem for stems in resolved for stem in stems)
        for idx, stems in enumerate(resolved):
            if not all(stem in existing for stem in stems):
                return idx
        return len(keys)

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        """Return Unified HiCache's per-pool longest-prefix result."""
        if not keys:
            return PoolTransferResult(0, {}, [])

        transfers = list(pool_transfers or ())
        kv_resolved = [self._resolve_keys(key, PoolName.KV) for key in keys]
        pool_resolved: dict[str, list[tuple[str, ...]]] = {
            transfer.name: [self._resolve_keys(key, transfer.name) for key in keys]
            for transfer in transfers
        }
        all_candidates = [stem for stems in kv_resolved for stem in stems]
        for per_page in pool_resolved.values():
            all_candidates.extend(stem for stems in per_page for stem in stems)
        existing = self._existing_raw_keys(all_candidates)

        kv_pages = next(
            (
                i
                for i, stems in enumerate(kv_resolved)
                if not all(stem in existing for stem in stems)
            ),
            len(keys),
        )
        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))

        for transfer in transfers:
            if not restorable:
                break
            name = transfer.name
            per_page = pool_resolved[name]
            page_exists = [
                all(stem in existing for stem in per_page[i]) for i in range(kv_pages)
            ]
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (i for i in range(kv_pages) if not page_exists[i]),
                    kv_pages,
                )
                pool_restorable = set(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                pool_restorable = {
                    prefix_len
                    for prefix_len in range(1, kv_pages + 1)
                    if all(
                        page_exists[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    )
                }
                boundary = max(pool_restorable, default=0)
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                block = max(1, int(transfer.block_pages))
                complete = 0
                for idx in range(block - 1, kv_pages, block):
                    if not page_exists[idx]:
                        break
                    complete += 1
                boundary = complete * block
                pool_restorable = set(range(block, boundary + 1, block))
            else:
                raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")

            if boundary:
                hit_count[name] = boundary
            restorable = [p for p in restorable if p in pool_restorable]

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(
            kv_hit_pages=final_pages,
            extra_pool_hit_pages=hit_count,
            restorable_prefix_pages=restorable,
        )

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Simulate loading every available pool page into registered host pools."""
        per_transfer = [
            (
                transfer.name,
                [
                    self._resolve_keys(key, transfer.name)
                    for key in (transfer.keys or ())
                ],
            )
            for transfer in transfers
        ]
        existing = self._existing_raw_keys(
            stem
            for _, resolved_list in per_transfer
            for stems in resolved_list
            for stem in stems
        )
        return {
            name: [all(stem in existing for stem in stems) for stems in resolved_list]
            for name, resolved_list in per_transfer
        }

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Persist Unified HiCache component keys without materializing payloads."""
        to_insert: list[str] = []
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            keys = transfer.keys or []
            for key in keys:
                to_insert.extend(self._resolve_keys(key, transfer.name))
            results[transfer.name] = [True] * len(keys)
        self._insert_raw_keys(to_insert)
        return results

    def clear(self) -> bool:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM hicache_entries")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return True

    def close(self) -> None:
        with self._connections_lock:
            conns = list(self._connections)
            self._connections.clear()
        self._local.conn_state = None
        for conn in conns:
            conn.close()
