from __future__ import annotations

import fcntl
import os
import sqlite3
import stat
import tempfile
import threading
import time
from contextlib import contextmanager
from enum import Enum
from typing import Any, Iterable, Iterator, List, Optional, Sequence

import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.sglang.parallel import (
    get_pp_rank_and_size,
    is_pp_rank_zero,
)
from sglang_simulator.utils.logger import get_logger

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

logger = get_logger("sglang-simulator")

_SQLITE_HEADER = b"SQLite format 3\x00"
_SQLITE_PARAM_CHUNK = 500
_DUMMY_META_TENSOR = torch.empty(0, dtype=torch.uint8, device="meta")
_DEFAULT_KV_POOLS = (None, "__default__", PoolName.KV)
_SIDECAR_POOL_TAGS = frozenset(p.value for p in PoolName if p != PoolName.KV)


def _pool_storage_key(key: str, pool_name: Optional[str] = None) -> str:
    if pool_name in _DEFAULT_KV_POOLS:
        return key
    tag = pool_name.value if isinstance(pool_name, Enum) else pool_name
    return f"{key}.{tag}"


def _iter_chunks(items: Sequence[str]) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), _SQLITE_PARAM_CHUNK):
        yield items[start : start + _SQLITE_PARAM_CHUNK]


@contextmanager
def _write_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _resolve_lane_keys(
    cfg: HiCacheStorageConfig,
    key: str,
    pool_name: Optional[str],
    force_tp: bool,
    *,
    backend_name: Optional[str] = None,
) -> tuple[str, ...]:
    extra_tag = (cfg.extra_config or {}).get("extra_backend_tag")
    prefix = f"{extra_tag}_" if extra_tag is not None else ""
    if cfg.unified_pool_plans is not None:
        target = PoolName.KV if pool_name in _DEFAULT_KV_POOLS else pool_name
        plan = cfg.unified_pool_plans.get(target)
        if plan is None:
            raise ValueError(f"Missing unified storage plan for pool {target}.")
        return tuple(f"{prefix}{key}_{s}" for s in plan.suffixes)
    if cfg.unified_suffixes is not None:
        if pool_name not in _DEFAULT_KV_POOLS:
            raise NotImplementedError(
                "Unified storage key scheme does not support sidecar pools."
            )
        return tuple(f"{prefix}{key}_{s}" for s in cfg.unified_suffixes)

    model = "-".join(cfg.model_name.split("/")) if cfg.model_name else ""
    shard = (f"_{cfg.pp_size}_{cfg.pp_rank}" if cfg.pp_size > 1 else "") + (
        f"_cp{cfg.attn_cp_rank}_{cfg.attn_cp_size}" if cfg.attn_cp_size > 1 else ""
    )
    dcp = (
        f"_tp{cfg.tp_size}_dcp{cfg.dcp_rank}_{cfg.dcp_size}_page{cfg.logical_page_size}"
        if cfg.dcp_size > 1
        else ""
    )
    base = _pool_storage_key(key, pool_name)
    is_mamba = base.endswith(f".{PoolName.MAMBA.value}")
    use_tp = force_tp or not cfg.is_rank_replicated or is_mamba
    if (
        use_tp
        and backend_name == "mooncake"
        and cfg.should_split_heads
        and cfg.tp_lcm_size
        and pool_name in _DEFAULT_KV_POOLS
        and not is_mamba
    ):
        split_factor = cfg.tp_lcm_size // cfg.tp_size
        base_rank = cfg.tp_rank * split_factor
        return tuple(
            f"{prefix}{base}_{model}_{base_rank + i}_{cfg.tp_lcm_size}{shard}{dcp}"
            for i in range(split_factor)
        )
    tp_part = f"_{cfg.tp_rank}_{cfg.tp_size}" if use_tp else ""
    return (f"{prefix}{base}_{model}{tp_part}{shard}{dcp}",)


class C_StorageBackendFactory(BaseHook):
    HOOK_CLASS_NAME = "StorageBackendFactory"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.storage.backend_factory"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        @classmethod
        def override_do_create_backend(
            factory_cls,
            backend_name: str,
            storage_config: Optional[HiCacheStorageConfig] = None,
            mem_pool_host: Any = None,
            **kwargs,
        ):
            resolved_backend = backend_name
            if (
                backend_name == "dynamic"
                and storage_config is not None
                and storage_config.extra_config is not None
            ):
                for field in ("backend_name", "module_path", "class_name"):
                    if field not in storage_config.extra_config:
                        raise ValueError(
                            f"Missing required field '{field}' in backend config for 'dynamic' backend"
                        )
                resolved_backend = storage_config.extra_config["backend_name"]
            elif backend_name not in factory_cls._registry:
                raise ValueError(
                    f"Unknown storage backend '{backend_name}'. "
                    f"Registered backends: {list(factory_cls._registry.keys())}."
                )
            logger.info(
                "Creating simulated shared L3 cache storage backend for '%s'.",
                resolved_backend,
            )
            return MockHiCacheStorage(
                storage_config=storage_config,
                mem_pool_host=mem_pool_host,
                backend_name=resolved_backend,
            )

        target._do_create_backend = override_do_create_backend


class MockHiCacheStorage(HiCacheStorage):
    """Cross-process SQLite WAL L3 key store without materializing KV payloads."""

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
        folded = getattr(storage_config, "_sim_folded_configs", None)
        self._configs: tuple[HiCacheStorageConfig, ...] = (
            () if storage_config is None else (folded or (storage_config,))
        )
        if any(
            cfg.dcp_size != 1
            and (cfg.unified_suffixes is not None or cfg.unified_pool_plans is not None)
            for cfg in self._configs
        ):
            raise ValueError("Unified storage requires full pages without DCP.")
        if backend_name == "mooncake" and any(
            cfg.unified_pool_plans is not None for cfg in self._configs
        ):
            raise NotImplementedError(
                "Unified storage for DSA and DeepSeek V4/V4.1 native pools "
                "requires the file backend."
            )

        self.storage_file_path = os.path.abspath(
            storage_path or Envs.hicache_storage_keys_path()
        )
        parent_dir = os.path.dirname(self.storage_file_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self._instance_id = os.path.realpath(Envs.output_dir())
        self._offline_coord_active = False
        self._init_stage_clock = 0.0
        self._last_published_clock = -1.0
        self._last_all_stages_clock = -1.0
        self._connections_lock = threading.Lock()
        self._conns_by_key: dict[tuple[int, int], sqlite3.Connection] = {}
        self._ensure_db_initialized()

    @property
    def rank_keyed_mha_drafts(self) -> bool:
        return self.backend_name == "mooncake"

    def _has_logical_only_kv_anchor(self) -> bool:
        return (
            self.mem_pool_host is not None
            and hasattr(self.mem_pool_host, "kv_buffer")
            and self.mem_pool_host.kv_buffer is None
            and (
                self.storage_config is None
                or self.storage_config.unified_pool_plans is None
            )
        )

    def _is_mha_draft_sidecar(self, pool_name: Optional[str]) -> bool:
        if self.backend_name != "mooncake" or pool_name not in (
            PoolName.DRAFT,
            PoolName.DRAFT_SWA,
        ):
            return False
        pool = self.registered_pools.get(pool_name)
        if pool is None:
            return False
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

        return isinstance(pool, MHATokenToKVPoolHost)

    def _resolve_keys(
        self, key: str, pool_name: Optional[str] = None
    ) -> tuple[str, ...]:
        if not self._configs:
            return (_pool_storage_key(key, pool_name),)
        force_tp = self._is_mha_draft_sidecar(pool_name)
        return tuple(
            dict.fromkeys(
                stem
                for cfg in self._configs
                for stem in _resolve_lane_keys(
                    cfg, key, pool_name, force_tp, backend_name=self.backend_name
                )
            )
        )

    def _open_configured_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.storage_file_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_entries ("
            "storage_key TEXT PRIMARY KEY, "
            "ready_at REAL NOT NULL DEFAULT 0.0"
            ")"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_clock_frontier ("
            "instance_id TEXT PRIMARY KEY, "
            "clock REAL NOT NULL, "
            "finished INTEGER NOT NULL DEFAULT 0, "
            "owner_pid INTEGER NOT NULL DEFAULT 0"
            ")"
        )
        return conn

    def _stage_legacy_sqlite_db(self, legacy_keys: Sequence[str]) -> None:
        parent_dir = os.path.dirname(self.storage_file_path) or "."
        mode = stat.S_IMODE(os.stat(self.storage_file_path).st_mode)
        fd, tmp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(self.storage_file_path)}.",
            suffix=".tmp",
            dir=parent_dir,
        )
        os.close(fd)
        try:
            conn = sqlite3.connect(tmp_path, timeout=30.0, isolation_level=None)
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS hicache_entries ("
                    "storage_key TEXT PRIMARY KEY, "
                    "ready_at REAL NOT NULL DEFAULT 0.0"
                    ")"
                )
                if legacy_keys:
                    with _write_tx(conn):
                        conn.executemany(
                            "INSERT OR IGNORE INTO hicache_entries (storage_key) VALUES (?)",
                            ((k,) for k in legacy_keys),
                        )
            finally:
                conn.close()
            os.chmod(tmp_path, mode)
            for ext in ("-wal", "-shm"):
                sidecar = f"{self.storage_file_path}{ext}"
                if os.path.exists(sidecar):
                    os.unlink(sidecar)
            os.replace(tmp_path, self.storage_file_path)
        except BaseException:
            for ext in ("", "-journal", "-wal", "-shm"):
                candidate = f"{tmp_path}{ext}"
                if os.path.exists(candidate):
                    os.unlink(candidate)
            raise

    def _expand_legacy_seed_keys(self, raw_keys: Sequence[str]) -> list[str]:
        if not self._configs:
            return list(raw_keys)
        expanded = list(raw_keys)
        for item in raw_keys:
            head, dot, tail = item.rpartition(".")
            if dot and tail in _SIDECAR_POOL_TAGS:
                pool = PoolName(tail)
                if all(
                    cfg.unified_suffixes is None
                    and (
                        cfg.unified_pool_plans is None or pool in cfg.unified_pool_plans
                    )
                    for cfg in self._configs
                ):
                    expanded.extend(self._resolve_keys(head, pool))
            else:
                expanded.extend(self._resolve_keys(item))
        return list(dict.fromkeys(expanded))

    def _ensure_db_initialized(self) -> None:
        lock_path = f"{self.storage_file_path}.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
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
                            legacy_keys = self._expand_legacy_seed_keys(
                                list(
                                    dict.fromkeys(
                                        s for line in f if (s := line.strip())
                                    )
                                )
                            )
                        self._stage_legacy_sqlite_db(legacy_keys)

                conn = self._open_configured_connection()
                try:
                    cols = {
                        r[1]
                        for r in conn.execute(
                            "PRAGMA table_info(hicache_entries)"
                        ).fetchall()
                    }
                    if "ready_at" not in cols:
                        conn.execute(
                            "ALTER TABLE hicache_entries "
                            "ADD COLUMN ready_at REAL NOT NULL DEFAULT 0.0"
                        )
                finally:
                    conn.close()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _conn(self) -> sqlite3.Connection:
        key = (os.getpid(), threading.get_ident())
        conn = self._conns_by_key.get(key)
        if conn is not None:
            return conn
        conn = self._open_configured_connection()
        with self._connections_lock:
            existing = self._conns_by_key.get(key)
            if existing is not None:
                conn.close()
                return existing
            self._conns_by_key[key] = conn
            return conn

    def _stage_ids(self) -> tuple[str, str]:
        pp_rank, _ = get_pp_rank_and_size()
        base_id = self._instance_id
        return base_id, (base_id if pp_rank == 0 else f"{base_id}#pp{pp_rank}")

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

    def on_offline_clock(
        self,
        clock: float,
        *,
        starting: bool = False,
        finished: bool = False,
        all_stages: bool = False,
    ) -> None:
        if Envs.simulation_mode() != "OFFLINE":
            return
        base_id, stage_id = self._stage_ids()
        pp_zero = stage_id == base_id
        if starting:
            self._last_published_clock = -1.0
            self._last_all_stages_clock = -1.0
            conn = self._conn()
            with _write_tx(conn):
                total = conn.execute(
                    "SELECT COUNT(*) FROM hicache_clock_frontier"
                ).fetchone()[0]
                row = conn.execute(
                    "SELECT clock FROM hicache_clock_frontier WHERE instance_id = ?",
                    (stage_id,),
                ).fetchone()
                if total >= 2 and row is not None:
                    target_clock = (
                        max(float(row[0]), clock) if pp_zero else float(row[0])
                    )
                    conn.execute(
                        "UPDATE hicache_clock_frontier "
                        "SET clock = ?, owner_pid = ?, finished = 0 "
                        "WHERE instance_id = ?",
                        (target_clock, os.getpid(), stage_id),
                    )
                    self._offline_coord_active = True
                    self._init_stage_clock = target_clock
                    self._last_published_clock = target_clock
                else:
                    self._offline_coord_active = False
                    self._init_stage_clock = 0.0
            return
        if not self._offline_coord_active:
            return
        if finished:
            self._offline_coord_active = False
            self._init_stage_clock = 0.0
            self._last_published_clock = -1.0
            self._last_all_stages_clock = -1.0
            with _write_tx(self._conn()) as conn:
                if pp_zero:
                    conn.execute(
                        "UPDATE hicache_clock_frontier SET clock = MAX(clock, ?), finished = 1 "
                        "WHERE instance_id = ?",
                        (clock, stage_id),
                    )
                else:
                    conn.execute(
                        "UPDATE hicache_clock_frontier SET finished = 1 "
                        "WHERE instance_id = ?",
                        (stage_id,),
                    )
                active = conn.execute(
                    "SELECT COUNT(*) FROM hicache_clock_frontier WHERE finished = 0"
                ).fetchone()[0]
                if active == 0:
                    conn.execute(
                        "UPDATE hicache_entries SET ready_at = 0.0 WHERE ready_at > 0.0"
                    )
            return
        if all_stages and pp_zero:
            if clock <= self._last_all_stages_clock:
                return
            pp_prefix = f"{base_id}#pp"
            with _write_tx(self._conn()) as conn:
                conn.execute(
                    "UPDATE hicache_clock_frontier SET clock = MAX(clock, ?) "
                    "WHERE instance_id = ? OR SUBSTR(instance_id, 1, ?) = ?",
                    (clock, base_id, len(pp_prefix), pp_prefix),
                )
                conn.execute(
                    "UPDATE hicache_clock_frontier SET owner_pid = ? "
                    "WHERE instance_id = ?",
                    (os.getpid(), stage_id),
                )
            self._last_all_stages_clock = clock
            self._last_published_clock = max(self._last_published_clock, clock)
            return
        if clock <= self._last_published_clock:
            return
        with _write_tx(self._conn()) as conn:
            conn.execute(
                "UPDATE hicache_clock_frontier SET clock = MAX(clock, ?), owner_pid = ? "
                "WHERE instance_id = ?",
                (clock, os.getpid(), stage_id),
            )
        self._last_published_clock = clock

    def _active_offline_clock(
        self, conn: sqlite3.Connection, *, for_read: bool = False
    ) -> Optional[float]:
        if not self._offline_coord_active:
            return None
        base_id, stage_id = self._stage_ids()
        if not for_read or stage_id == base_id:
            return max(self._init_stage_clock, StateManager.get_global_clock())
        row = conn.execute(
            "SELECT clock FROM hicache_clock_frontier WHERE instance_id = ?",
            (base_id,),
        ).fetchone()
        return float(row[0]) if row is not None else None

    def _wait_offline_frontier(
        self, conn: sqlite3.Connection, query_clock: float, timeout_s: float = 60.0
    ) -> None:
        if not self._offline_coord_active:
            return
        base_id, _ = self._stage_ids()
        pp_prefix = f"{base_id}#pp"
        self.on_offline_clock(query_clock)
        wait_start = time.time()
        slept = False
        sleep_s = 0.0005
        try:
            while True:
                rows = conn.execute(
                    "SELECT instance_id, clock, owner_pid FROM hicache_clock_frontier "
                    "WHERE instance_id != ? AND SUBSTR(instance_id, 1, ?) != ? "
                    "AND finished = 0",
                    (base_id, len(pp_prefix), pp_prefix),
                ).fetchall()
                if not rows:
                    return
                dead_ids = [
                    inst_id
                    for inst_id, _, pid in rows
                    if int(pid) > 0 and not self._pid_is_alive(int(pid))
                ]
                if dead_ids:
                    with _write_tx(conn):
                        conn.executemany(
                            "UPDATE hicache_clock_frontier SET finished = 1 "
                            "WHERE instance_id = ?",
                            [(inst_id,) for inst_id in dead_ids],
                        )
                    dead_set = set(dead_ids)
                    rows = [r for r in rows if r[0] not in dead_set]
                if all(float(r[1]) >= query_clock - 1e-9 for r in rows):
                    return
                if time.time() - wait_start > timeout_s:
                    logger.warning(
                        "Timed out waiting for sibling OFFLINE L3 clock frontier at %.6fs.",
                        query_clock,
                    )
                    return
                slept = True
                time.sleep(sleep_s)
                sleep_s = min(sleep_s * 1.5, 0.005)
        finally:
            if slept and is_pp_rank_zero():
                StateManager.record_prediction_time(time.time() - wait_start)

    def _existing_raw_keys(self, raw_keys: Iterable[str]) -> set[str]:
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return set()
        conn = self._conn()
        now = self._active_offline_clock(conn, for_read=True)
        if now is not None:
            self._wait_offline_frontier(conn, now)
        found: set[str] = set()
        for chunk in _iter_chunks(unique):
            placeholders = ",".join("?" * len(chunk))
            if now is None:
                rows = conn.execute(
                    f"SELECT storage_key FROM hicache_entries WHERE storage_key IN ({placeholders})",
                    chunk,
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT storage_key FROM hicache_entries "
                    f"WHERE storage_key IN ({placeholders}) AND ready_at <= ?",
                    [*chunk, now + 1e-12],
                ).fetchall()
            found.update(row[0] for row in rows)
        return found

    def _insert_raw_keys(self, raw_keys: Iterable[str]) -> None:
        unique = list(dict.fromkeys(raw_keys))
        if not unique:
            return
        conn = self._conn()
        ready_at = self._active_offline_clock(conn) or 0.0
        with _write_tx(conn):
            conn.executemany(
                "INSERT INTO hicache_entries (storage_key, ready_at) VALUES (?, ?) "
                "ON CONFLICT(storage_key) DO UPDATE SET "
                "ready_at = MIN(hicache_entries.ready_at, excluded.ready_at)",
                [(k, ready_at) for k in unique],
            )

    def _lookup_hits(self, keys: Sequence[str]) -> list[bool]:
        if not keys:
            return []
        resolved = [self._resolve_keys(key) for key in keys]
        existing = self._existing_raw_keys(stem for stems in resolved for stem in stems)
        return [all(stem in existing for stem in stems) for stems in resolved]

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        return self.batch_get(
            [key],
            None if target_location is None else [target_location],
            target_sizes,
        )[0]

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        hits = self._lookup_hits(keys)
        if not target_locations:
            return [_DUMMY_META_TENSOR if hit else None for hit in hits]
        return [loc if hit else None for loc, hit in zip(target_locations, hits)]

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        return self.batch_set([key])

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
        if self._has_logical_only_kv_anchor():
            return [True] * len(keys)
        return self._lookup_hits(keys)

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not self._has_logical_only_kv_anchor():
            self.batch_set(keys)
        return [True] * len(keys)

    def exists(self, key: str) -> bool:
        return self.batch_exists([key]) == 1

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        hits = self._lookup_hits(keys)
        return next((idx for idx, hit in enumerate(hits) if not hit), len(hits))

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        if not keys:
            return PoolTransferResult(0, {}, [])

        transfers = list(pool_transfers or ())
        logical_kv_anchor = self._has_logical_only_kv_anchor()
        kv_resolved = (
            []
            if logical_kv_anchor
            else [self._resolve_keys(key, PoolName.KV) for key in keys]
        )
        pool_resolved = {
            transfer.name: [self._resolve_keys(key, transfer.name) for key in keys]
            for transfer in transfers
        }
        existing = self._existing_raw_keys(
            stem
            for groups in (kv_resolved, *pool_resolved.values())
            for stems in groups
            for stem in stems
        )

        kv_pages = (
            len(keys)
            if logical_kv_anchor
            else next(
                (
                    i
                    for i, stems in enumerate(kv_resolved)
                    if not all(stem in existing for stem in stems)
                ),
                len(keys),
            )
        )
        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))

        for transfer in transfers:
            if not restorable:
                break
            per_page = pool_resolved[transfer.name]
            page_exists = [
                all(stem in existing for stem in per_page[i]) for i in range(kv_pages)
            ]
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (i for i in range(kv_pages) if not page_exists[i]), kv_pages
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
                hit_count[transfer.name] = boundary
            restorable = [p for p in restorable if p in pool_restorable]

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(final_pages, hit_count, restorable)

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        per_transfer = [
            (
                t.name,
                [self._resolve_keys(key, t.name) for key in (t.keys or ())],
            )
            for t in transfers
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
        self._insert_raw_keys(
            stem
            for transfer in transfers
            for key in (transfer.keys or ())
            for stem in self._resolve_keys(key, transfer.name)
        )
        return {t.name: [True] * len(t.keys or ()) for t in transfers}

    def clear(self) -> bool:
        with _write_tx(self._conn()) as conn:
            conn.execute("DELETE FROM hicache_entries")
        return True

    def close(self) -> None:
        pid = os.getpid()
        with self._connections_lock:
            items = list(self._conns_by_key.items())
            self._conns_by_key.clear()
        for (owner_pid, _), conn in items:
            if owner_pid == pid:
                conn.close()
