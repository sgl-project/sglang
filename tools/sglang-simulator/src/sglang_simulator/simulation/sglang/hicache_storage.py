from __future__ import annotations

import fcntl
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterable, List, Optional

import msgspec
import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.sglang.parallel import is_pp_rank_zero
from sglang_simulator.utils.logger import get_logger

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    HiCacheStorageFailureInjector,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    _maybe_wrap_hicache_storage_failure_injector,
    l3_page_span,
)

logger = get_logger("sglang-simulator")

_SQLITE_HEADER = b"SQLite format 3\x00"
_SQLITE_PARAM_CHUNK = 500
_DUMMY_META_TENSOR = torch.empty(0, dtype=torch.uint8, device="meta")
_DEFAULT_KV_POOLS = (None, "__default__", PoolName.KV)

HiCacheStorageConfig._sim_folded_configs = None


class _WriteSchedule(msgspec.Struct):
    free_at: float
    bandwidth: Optional[float] = None

    def advance(self, local_bytes: int) -> float:
        if self.bandwidth and self.bandwidth > 0 and local_bytes > 0:
            self.free_at += local_bytes / self.bandwidth
        return self.free_at


class _LocalState(threading.local):
    write_schedule: Optional[_WriteSchedule] = None
    conn_state: Optional[tuple[sqlite3.Connection, tuple[int, int]]] = None


def get_controller_storage(controller: Any) -> Optional[MockHiCacheStorage]:
    if controller is None:
        return None
    backend = getattr(controller, "storage_backend", None)
    if isinstance(backend, HiCacheStorageFailureInjector):
        backend = backend._backend
    return backend if isinstance(backend, MockHiCacheStorage) else None


class _StorageKeyResolver:
    """Resolve L3 component keys and byte spans from ``HiCacheStorageConfig``."""

    def __init__(self, storage_config: HiCacheStorageConfig):
        self.unified_pool_plans = storage_config.unified_pool_plans
        self.unified_suffixes: Optional[tuple[str, ...]] = None
        self.unified_chunk_sizes: Optional[tuple[int, ...]] = None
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
            if spans is not None:
                if len(spans) != len(raw_suffixes):
                    raise ValueError("Each unified suffix requires one chunk span.")
                self.unified_chunk_sizes = tuple(length for _, length in spans)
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
        return tuple(
            stem
            for stem, _ in self.component_entries(
                key, pool_name, default_page_bytes=0, force_tp_sharded=force_tp_sharded
            )
        )

    def component_entries(
        self,
        key: str,
        pool_name: Optional[str] = None,
        *,
        default_page_bytes: int = 0,
        force_tp_sharded: bool = False,
    ) -> tuple[tuple[str, int], ...]:
        if self.unified_pool_plans is not None:
            target = PoolName.KV if pool_name in _DEFAULT_KV_POOLS else pool_name
            plan = self.unified_pool_plans[target]
            return tuple(
                (f"{key}_{suffix}", int(length))
                for suffix, (_, length) in zip(plan.suffixes, plan.chunk_spans)
            )

        if self.unified_suffixes is not None:
            if pool_name not in _DEFAULT_KV_POOLS:
                raise NotImplementedError(
                    "Unified storage key scheme does not support sidecar pools."
                )
            if self.unified_chunk_sizes is not None:
                return tuple(
                    (f"{key}{suffix}", int(size))
                    for suffix, size in zip(
                        self.unified_suffixes, self.unified_chunk_sizes
                    )
                )
            return ((f"{key}{self.unified_suffixes[0]}", int(default_page_bytes)),)

        base = key if pool_name in _DEFAULT_KV_POOLS else f"{key}.{pool_name}"
        use_tp = (
            force_tp_sharded
            or pool_name == PoolName.MAMBA
            or base.endswith(f".{PoolName.MAMBA.value}")
        )
        suffix = self.tp_config_suffix if use_tp else self.config_suffix
        return ((f"{base}{suffix}", int(default_page_bytes)),)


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
    """Cross-process SQLite WAL L3 key store with global LRU and write timing."""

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
        max_capacity_bytes: Optional[int] = None,
        default_page_bytes: int = 0,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        if max_capacity_bytes is not None and max_capacity_bytes <= 0:
            raise ValueError(
                f"max_capacity_bytes must be positive when set, got {max_capacity_bytes}"
            )
        self.storage_config = storage_config
        self.backend_name = backend_name
        self.mem_pool_host = mem_pool_host
        self.registered_pools: dict[str, Any] = {}
        self._explicit_capacity_bytes = max_capacity_bytes
        self._default_page_bytes = int(default_page_bytes)
        self._clock_fn = clock_fn
        self._offline_coord_active = False
        self._offline_instance_id: Optional[str] = None
        self._last_published_clock = -1.0
        if mem_pool_host is not None:
            self.register_mem_pool_host(mem_pool_host)

        if storage_config is None:
            self._lane_resolvers: tuple[_StorageKeyResolver, ...] = ()
        else:
            configs = storage_config._sim_folded_configs or (storage_config,)
            self._lane_resolvers = tuple(_StorageKeyResolver(cfg) for cfg in configs)

        self.storage_file_path = os.path.abspath(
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
        return False

    def get_kv_hint_source(self) -> Optional[dict]:
        return None

    def register_mem_pool_host(self, mem_pool_host):
        self.mem_pool_host = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        self.registered_pools[str(host_pool_name)] = host_pool

    def on_host_pools_registered(self) -> None:
        pass

    def current_clock(self) -> float:
        if self._clock_fn is not None:
            return float(self._clock_fn())
        if Envs.simulation_mode() == "OFFLINE":
            return float(StateManager.get_global_clock())
        return float(time.monotonic())

    def _effective_capacity_bytes(self) -> Optional[int]:
        if self._explicit_capacity_bytes is not None:
            return self._explicit_capacity_bytes
        if (
            ConfigManager._platform_config is not None
            or ConfigManager._raw_config is not None
            or os.getenv("SGLANG_SIMULATOR_CONFIG_PATH")
        ):
            cap = ConfigManager.get_platform_config().disk_capacity
            return int(cap) if cap is not None else None
        return None

    @contextmanager
    def scheduled_write(
        self,
        *,
        free_at: float = 0.0,
        bandwidth: Optional[float] = None,
    ):
        if (
            self._clock_fn is None
            and Envs.simulation_mode() == "OFFLINE"
            and not is_pp_rank_zero()
        ):
            bandwidth = None
        prev = self._local.write_schedule
        schedule = _WriteSchedule(
            free_at=max(self.current_clock(), float(free_at)),
            bandwidth=bandwidth,
        )
        self._local.write_schedule = schedule
        try:
            yield schedule
        finally:
            self._local.write_schedule = prev

    @classmethod
    @contextmanager
    def offline_pass_coordination(
        cls,
        storage_path: Optional[str],
        instance_initial_clocks: dict[str, float],
    ):
        if len(instance_initial_clocks) < 2:
            yield
            return

        store = cls(storage_path=storage_path)
        try:
            conn = store._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM hicache_clock_frontier")
                conn.executemany(
                    "INSERT INTO hicache_clock_frontier "
                    "(instance_id, clock, finished, owner_pid) VALUES (?, ?, 0, 0)",
                    [
                        (os.path.realpath(inst_id), float(init_clock))
                        for inst_id, init_clock in instance_initial_clocks.items()
                    ],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            yield
        finally:
            conn = store._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM hicache_clock_frontier")
                conn.execute(
                    "UPDATE hicache_entries SET ready_at = 0.0 WHERE ready_at > 0.0"
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                store.close()

    @classmethod
    def snapshot_state(
        cls, storage_path: Optional[str] = None
    ) -> tuple[list[tuple[str, int, float, int]], list[tuple[str, int]]]:
        store = cls(storage_path=storage_path)
        try:
            conn = store._conn()
            entries = conn.execute(
                "SELECT storage_key, byte_size, ready_at, access_seq FROM hicache_entries"
            ).fetchall()
            meta = conn.execute("SELECT meta_key, int_val FROM hicache_meta").fetchall()
            return entries, meta
        finally:
            store.close()

    @classmethod
    def restore_state(
        cls,
        storage_path: Optional[str],
        snapshot: tuple[list[tuple[str, int, float, int]], list[tuple[str, int]]],
    ) -> None:
        entries, meta = snapshot
        store = cls(storage_path=storage_path)
        try:
            conn = store._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM hicache_entries")
                conn.execute("DELETE FROM hicache_meta")
                if entries:
                    conn.executemany(
                        "INSERT INTO hicache_entries "
                        "(storage_key, byte_size, ready_at, access_seq) VALUES (?, ?, ?, ?)",
                        entries,
                    )
                if meta:
                    conn.executemany(
                        "INSERT INTO hicache_meta (meta_key, int_val) VALUES (?, ?)",
                        meta,
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            store.close()

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if pid <= 0:
            return True
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def on_offline_profile_start(self, instance_id: str) -> None:
        if Envs.simulation_mode() != "OFFLINE" or not is_pp_rank_zero():
            return
        norm_id = os.path.realpath(instance_id)
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            registered = {
                row[0]
                for row in conn.execute(
                    "SELECT instance_id FROM hicache_clock_frontier"
                ).fetchall()
            }
            if len(registered) >= 2 and norm_id in registered:
                now = self.current_clock()
                conn.execute(
                    "UPDATE hicache_clock_frontier "
                    "SET clock = MAX(clock, ?), owner_pid = ?, finished = 0 "
                    "WHERE instance_id = ?",
                    (now, os.getpid(), norm_id),
                )
                row = conn.execute(
                    "SELECT clock FROM hicache_clock_frontier WHERE instance_id = ?",
                    (norm_id,),
                ).fetchone()
                self._offline_coord_active = True
                self._offline_instance_id = norm_id
                self._last_published_clock = float(row[0]) if row is not None else now
            else:
                self._offline_coord_active = False
                self._offline_instance_id = None
                self._last_published_clock = -1.0
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def publish_offline_frontier(self, clock: Optional[float] = None) -> None:
        if not self._offline_coord_active or not is_pp_rank_zero():
            return
        now = self.current_clock() if clock is None else float(clock)
        if now <= self._last_published_clock:
            return
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "UPDATE hicache_clock_frontier "
                "SET clock = MAX(clock, ?), owner_pid = ? WHERE instance_id = ?",
                (now, os.getpid(), self._offline_instance_id),
            )
            conn.execute("COMMIT")
            self._last_published_clock = now
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def wait_for_offline_frontier(self, timeout_s: float = 60.0) -> None:
        if not self._offline_coord_active or not is_pp_rank_zero():
            return
        query_clock = self.current_clock()
        # Publish before waiting so wait edges satisfy P_sibling < query_clock <= P_self (acyclic).
        self.publish_offline_frontier(query_clock)
        conn = self._conn()
        wait_start = time.time()
        slept = False
        sleep_s = 0.0005
        try:
            while True:
                rows = conn.execute(
                    "SELECT instance_id, clock, finished, owner_pid "
                    "FROM hicache_clock_frontier "
                    "WHERE instance_id != ? AND finished = 0",
                    (self._offline_instance_id,),
                ).fetchall()
                if not rows:
                    return
                dead_ids = [
                    inst_id
                    for inst_id, _, _, pid in rows
                    if int(pid) > 0 and not self._pid_is_alive(int(pid))
                ]
                if dead_ids:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        conn.executemany(
                            "UPDATE hicache_clock_frontier SET finished = 1 WHERE instance_id = ?",
                            [(inst_id,) for inst_id in dead_ids],
                        )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
                    dead_set = set(dead_ids)
                    rows = [r for r in rows if r[0] not in dead_set]
                if all(float(r[1]) >= query_clock - 1e-9 for r in rows):
                    return
                if time.time() - wait_start > timeout_s:
                    logger.warning(
                        "Timed out waiting for sibling OFFLINE L3 clock frontier at %.6fs; proceeding.",
                        query_clock,
                    )
                    return
                slept = True
                time.sleep(sleep_s)
                sleep_s = min(sleep_s * 1.5, 0.005)
        finally:
            if slept:
                StateManager.record_prediction_time(time.time() - wait_start)

    def on_offline_profile_stop(self) -> None:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if self._offline_coord_active and self._offline_instance_id is not None:
                conn.execute(
                    "UPDATE hicache_clock_frontier SET finished = 1 WHERE instance_id = ?",
                    (self._offline_instance_id,),
                )
                self._offline_coord_active = False
                self._offline_instance_id = None
                self._last_published_clock = -1.0
            remaining = conn.execute(
                "SELECT COUNT(*) FROM hicache_clock_frontier WHERE finished = 0"
            ).fetchone()[0]
            if int(remaining) == 0:
                conn.execute(
                    "UPDATE hicache_entries SET ready_at = 0.0 WHERE ready_at > 0.0"
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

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

    def local_page_bytes(
        self, pool_name: Optional[str] = None, value: Optional[Any] = None
    ) -> int:
        if isinstance(value, torch.Tensor) and value.numel() > 0:
            return int(value.numel() * value.element_size())

        if self._lane_resolvers:
            primary = self._lane_resolvers[0]
            if primary.unified_pool_plans is not None:
                target = PoolName.KV if pool_name in _DEFAULT_KV_POOLS else pool_name
                plan = primary.unified_pool_plans.get(target)
                if plan is not None:
                    return int(plan.page_bytes)
            elif (
                primary.unified_chunk_sizes is not None
                and pool_name in _DEFAULT_KV_POOLS
            ):
                return int(sum(primary.unified_chunk_sizes))

        if pool_name in _DEFAULT_KV_POOLS:
            pool = self.registered_pools.get(PoolName.KV.value) or self.mem_pool_host
            anchor = getattr(pool, "anchor_entry", None)
            if anchor is not None:
                pool = anchor.host_pool
        else:
            pool = self.registered_pools.get(str(pool_name))

        if pool is None:
            return self._default_page_bytes

        layout = getattr(pool, "page_unified_layout", None)
        if layout is not None:
            return int(layout.bytes_per_page)

        from sglang_simulator.simulation.sglang.mem_pool_host import (
            _is_page_row_pool,
            _is_unified_envelope_pool,
            get_transfer_size_per_unit,
        )

        unit_bytes = get_transfer_size_per_unit(
            pool, None, (), layer_id=None, page_indexed=True
        )
        if (
            _is_unified_envelope_pool(pool)
            or _is_page_row_pool(pool)
            or hasattr(pool, "slot_page_size")
            or hasattr(pool, "state_page_bytes")
        ):
            return int(round(unit_bytes))
        return int(round(unit_bytes * l3_page_span(pool)))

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

    def _resolve_page_entries(
        self,
        key: str,
        pool_name: Optional[str] = None,
        value: Optional[Any] = None,
    ) -> tuple[dict[str, int], int]:
        lane_bytes = self.local_page_bytes(pool_name, value)
        if not self._lane_resolvers:
            return {self._pool_storage_key(key, pool_name): lane_bytes}, lane_bytes

        force_tp = self._is_mha_draft_sidecar(pool_name)
        entries: dict[str, int] = {}
        for resolver in self._lane_resolvers:
            for stem, size in resolver.component_entries(
                key,
                pool_name,
                default_page_bytes=lane_bytes,
                force_tp_sharded=force_tp,
            ):
                entries.setdefault(stem, size)
        return entries, lane_bytes

    def _open_configured_connection(self, path: str) -> sqlite3.Connection:
        conn = sqlite3.connect(path, timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_entries ("
            "storage_key TEXT PRIMARY KEY, "
            "byte_size INTEGER NOT NULL DEFAULT 0, "
            "ready_at REAL NOT NULL DEFAULT 0.0, "
            "access_seq INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_meta ("
            "meta_key TEXT PRIMARY KEY, "
            "int_val INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_clock_frontier ("
            "instance_id TEXT PRIMARY KEY, "
            "clock REAL NOT NULL, "
            "finished INTEGER NOT NULL DEFAULT 0, "
            "owner_pid INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_hicache_lru ON hicache_entries (access_seq)"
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
                            "INSERT OR IGNORE INTO hicache_entries "
                            "(storage_key, byte_size, ready_at, access_seq) VALUES (?, 0, 0.0, ?)",
                            [(k, idx) for idx, k in enumerate(legacy_keys, 1)],
                        )
                        self._save_meta(conn, len(legacy_keys) + 1, 0)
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

    @staticmethod
    def _load_meta(conn: sqlite3.Connection) -> tuple[int, int]:
        rows = dict(
            conn.execute("SELECT meta_key, int_val FROM hicache_meta").fetchall()
        )
        next_seq = rows.get("next_seq")
        total_bytes = rows.get("total_bytes")
        if next_seq is None:
            max_seq = conn.execute(
                "SELECT COALESCE(MAX(access_seq), 0) FROM hicache_entries"
            ).fetchone()[0]
            next_seq = int(max_seq) + 1
        if total_bytes is None:
            total_bytes = int(
                conn.execute(
                    "SELECT COALESCE(SUM(byte_size), 0) FROM hicache_entries"
                ).fetchone()[0]
            )
        return int(next_seq), int(total_bytes)

    @staticmethod
    def _save_meta(conn: sqlite3.Connection, next_seq: int, total_bytes: int) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO hicache_meta (meta_key, int_val) "
            "VALUES ('next_seq', ?), ('total_bytes', ?)",
            (next_seq, total_bytes),
        )

    def get_used_bytes(self) -> int:
        row = (
            self._conn()
            .execute("SELECT COALESCE(SUM(byte_size), 0) FROM hicache_entries")
            .fetchone()
        )
        return int(row[0])

    def _touch_raw_keys(self, raw_keys: Iterable[str]) -> None:
        if self._effective_capacity_bytes() is None:
            return
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            next_seq, total_bytes = self._load_meta(conn)
            updates = [(next_seq + idx, key) for idx, key in enumerate(unique)]
            conn.executemany(
                "UPDATE hicache_entries SET access_seq = ? WHERE storage_key = ?",
                updates,
            )
            self._save_meta(conn, next_seq + len(unique), total_bytes)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def touch_operation(self, operation: Any, completed_pages: int) -> None:
        if completed_pages <= 0 or self._effective_capacity_bytes() is None:
            return
        stems: list[str] = []
        for key in (operation.hash_value or ())[:completed_pages]:
            stems.extend(self._resolve_keys(key, PoolName.KV))
        for transfer in getattr(operation, "pool_transfers", None) or ():
            for key in transfer.keys or ():
                stems.extend(self._resolve_keys(key, transfer.name))
        self._touch_raw_keys(stems)

    def _existing_raw_keys(
        self, raw_keys: Iterable[str], *, touch: bool = False
    ) -> set[str]:
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return set()
        now = self.current_clock() + 1e-12
        conn = self._conn()
        found: set[str] = set()
        for start in range(0, len(unique), _SQLITE_PARAM_CHUNK):
            chunk = unique[start : start + _SQLITE_PARAM_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = conn.execute(
                "SELECT storage_key FROM hicache_entries "
                f"WHERE storage_key IN ({placeholders}) AND ready_at <= ?",
                [*chunk, now],
            ).fetchall()
            found.update(row[0] for row in rows)
        if touch and found:
            self._touch_raw_keys(k for k in unique if k in found)
        return found

    def _write_logical_pages(
        self,
        pages: List[tuple[dict[str, int], int]],
    ) -> List[bool]:
        if not pages:
            return []
        cap = self._effective_capacity_bytes()
        schedule = self._local.write_schedule
        base_now = self.current_clock()

        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            next_seq, total_bytes = self._load_meta(conn)
            admitted: list[bool] = []

            for component_map, lane_bytes in pages:
                page_bytes = sum(component_map.values())
                if cap is not None and page_bytes > cap:
                    admitted.append(False)
                    continue

                stems = list(component_map.keys())
                existing_sizes: dict[str, int] = {}
                for start in range(0, len(stems), _SQLITE_PARAM_CHUNK):
                    chunk = stems[start : start + _SQLITE_PARAM_CHUNK]
                    placeholders = ",".join("?" * len(chunk))
                    rows = conn.execute(
                        "SELECT storage_key, byte_size FROM hicache_entries "
                        f"WHERE storage_key IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    existing_sizes.update((r[0], int(r[1])) for r in rows)

                delta = page_bytes - sum(existing_sizes.values())
                if cap is not None and total_bytes + delta > cap:
                    need_to_free = total_bytes + delta - cap
                    freed = 0
                    victims: list[str] = []
                    protected = set(stems)
                    for v_key, v_bytes in conn.execute(
                        "SELECT storage_key, byte_size FROM hicache_entries ORDER BY access_seq ASC"
                    ):
                        if v_key in protected:
                            continue
                        victims.append(v_key)
                        freed += int(v_bytes)
                        if freed >= need_to_free:
                            break
                    if total_bytes - freed + delta > cap:
                        admitted.append(False)
                        continue
                    for start in range(0, len(victims), _SQLITE_PARAM_CHUNK):
                        chunk = victims[start : start + _SQLITE_PARAM_CHUNK]
                        placeholders = ",".join("?" * len(chunk))
                        conn.execute(
                            f"DELETE FROM hicache_entries WHERE storage_key IN ({placeholders})",
                            chunk,
                        )
                    total_bytes -= freed

                ready_at = (
                    schedule.advance(lane_bytes) if schedule is not None else base_now
                )
                rows_to_upsert = [
                    (stem, size, ready_at, next_seq + idx)
                    for idx, (stem, size) in enumerate(component_map.items())
                ]
                next_seq += len(rows_to_upsert)
                conn.executemany(
                    "INSERT INTO hicache_entries "
                    "(storage_key, byte_size, ready_at, access_seq) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(storage_key) DO UPDATE SET "
                    "byte_size = excluded.byte_size, "
                    "ready_at = MIN(hicache_entries.ready_at, excluded.ready_at), "
                    "access_seq = excluded.access_seq",
                    rows_to_upsert,
                )
                total_bytes += delta
                admitted.append(True)

            self._save_meta(conn, next_seq, total_bytes)
            conn.execute("COMMIT")
            return admitted
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        stems = self._resolve_keys(key)
        existing = self._existing_raw_keys(stems, touch=True)
        if not all(stem in existing for stem in stems):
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
        existing = self._existing_raw_keys(
            (stem for stems in resolved for stem in stems),
            touch=True,
        )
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
        return self._write_logical_pages(
            [self._resolve_page_entries(key, None, value)]
        )[0]

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        extra_info: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        vals = list(values) if values is not None else [None] * len(keys)
        pages = [
            self._resolve_page_entries(key, None, val) for key, val in zip(keys, vals)
        ]
        return all(self._write_logical_pages(pages))

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        resolved = [self._resolve_keys(key) for key in keys]
        existing = self._existing_raw_keys(
            (stem for stems in resolved for stem in stems),
            touch=True,
        )
        return [all(stem in existing for stem in stems) for stems in resolved]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self._write_logical_pages([self._resolve_page_entries(k) for k in keys])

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
            (
                stem
                for _, resolved_list in per_transfer
                for stems in resolved_list
                for stem in stems
            ),
            touch=True,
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
        pages: list[tuple[dict[str, int], int]] = []
        slices: list[tuple[str, int, int]] = []
        for transfer in transfers:
            keys = transfer.keys or []
            start = len(pages)
            for key in keys:
                pages.append(self._resolve_page_entries(key, transfer.name))
            slices.append((transfer.name, start, len(pages)))
        admitted = self._write_logical_pages(pages)
        return {name: admitted[start:end] for name, start, end in slices}

    def clear(self) -> bool:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM hicache_entries")
            self._save_meta(conn, 1, 0)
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
