"""Cross-engine host memory budget ledger with seqlock snapshots and consensus.

When multiple inference engines share one physical host (e.g., two TP4 engines
on an 8-GPU node) and concurrently pin large HiCache DRAM pools during startup,
each engine reading ``MemAvailable`` independently can oversubscribe host RAM
and trigger the OOM killer before peers finish pinning their allocations.

This module coordinates host memory admission across co-located processes on
each host via an atomic ``/dev/shm`` ``flock`` ledger:

- Each allocating rank reserves its expected pinned byte demand in the ledger
  along with its baseline non-file resident memory (``RssAnon + RssShmem``,
  excluding reclaimable ``RssFile`` page cache).
- Remaining demand of other active engines is derived strictly from each peer
  rank's own explicit pool progress and non-file RSS growth rather than global
  ``MemAvailable`` drops—preventing both double-counting as peers allocate and
  false admissions when unrelated workloads consume host memory.
- Snapshot reads follow a strict RSS-before-free monotonic seqlock loop so
  ``effective_free`` can never be optimistic while avoiding false rejections at
  tight boundaries when a peer completes an allocation between the two reads.
- Multi-node process groups run unanimous consensus across per-host leaders and
  roll back reservations atomically if any host cannot fit its local ranks.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import socket
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch

from sglang.srt.mem_cache.host_memory import available_host_memory_bytes
from sglang.srt.mem_cache.pool_host.base import (
    HICACHE_HOST_MEMORY_RESERVE_BYTES,
    ranks_per_host,
)

logger = logging.getLogger(__name__)

# Optional per-pool allocation progress callback invoked by host pool builders
# after each pinned host buffer finishes allocating.
hicache_pool_alloc_reporter: ContextVar[Optional[Callable[[int], None]]] = ContextVar(
    "hicache_pool_alloc_reporter", default=None
)


def _host_tag() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as fh:
            boot_id = fh.read().strip()
            if boot_id:
                return hashlib.sha1(boot_id.encode("utf-8")).hexdigest()[:8]
    except OSError:
        pass
    return hashlib.sha1(socket.gethostname().encode("utf-8")).hexdigest()[:8]


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.path.isdir("/proc"):
        return os.path.exists(f"/proc/{pid}")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def process_non_file_rss_bytes(pid: int) -> Optional[int]:
    """Return non-reclaimable resident bytes (``RssAnon + RssShmem``) for ``pid``.

    On Linux, CUDA pinned host memory (``cudaHostAlloc`` / ``pin_memory=True``)
    is accounted under ``RssShmem`` while anonymous allocations appear under
    ``RssAnon``; both reduce ``MemAvailable`` and cgroup headroom, whereas
    ``RssFile`` is reclaimable page cache.
    """
    if pid <= 0:
        return None
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as sf:
            rss_anon: Optional[int] = None
            rss_shmem: Optional[int] = None
            vm_rss: Optional[int] = None
            for line in sf:
                if line.startswith("RssAnon:"):
                    rss_anon = int(line.split()[1]) * 1024
                elif line.startswith("RssShmem:"):
                    rss_shmem = int(line.split()[1]) * 1024
                elif line.startswith("VmRSS:"):
                    vm_rss = int(line.split()[1]) * 1024
            if rss_anon is not None or rss_shmem is not None:
                return (rss_anon or 0) + (rss_shmem or 0)
            return vm_rss
    except (OSError, ValueError):
        pass
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return None


def load_budget_ledger(
    state_path: str,
    now: float,
    *,
    ttl_s: float = 1800.0,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
) -> dict[str, dict[str, Any]]:
    if not os.path.exists(state_path):
        return {}
    try:
        with open(state_path, "r", encoding="utf-8") as sf:
            raw = json.load(sf)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}

    raw_entries = raw["entries"] if isinstance(raw.get("entries"), dict) else raw
    live_entries: dict[str, dict[str, Any]] = {}
    for key, val in raw_entries.items():
        if not isinstance(val, dict):
            continue
        pid_val = val.get("pid")
        if pid_val is None and isinstance(key, str) and key.isdigit():
            pid_val = int(key)
        try:
            pid_int = int(pid_val)
            ts_val = float(val.get("ts", 0.0))
            need_val = int(val.get("need_bytes", val.get("bytes", 0)))
            alloc_val = int(val.get("allocated_bytes", 0))
        except (TypeError, ValueError):
            continue
        start_rss_raw = val.get("start_rss")
        start_rss: Optional[int] = None
        if isinstance(start_rss_raw, (int, float)) and not isinstance(
            start_rss_raw, bool
        ):
            start_rss = max(0, int(start_rss_raw))
        if pid_alive_fn(pid_int) and now - ts_val < ttl_s:
            live_entries[str(key)] = {
                "group_id": str(val.get("group_id", key)),
                "pid": pid_int,
                "need_bytes": max(0, need_val),
                "allocated_bytes": max(0, alloc_val),
                "start_rss": start_rss,
                "ts": ts_val,
            }
    return live_entries


def save_budget_ledger(
    state_path: str,
    entries: dict[str, dict[str, Any]],
    *,
    suffix: str,
) -> None:
    payload = {"entries": entries}
    tmp_path = f"{state_path}.{suffix}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as sf:
        json.dump(payload, sf)
    os.replace(tmp_path, state_path)


def compute_other_remaining_bytes(
    entries: dict[str, dict[str, Any]],
    *,
    exclude_ids: set[str],
    exclude_group_id: Optional[str],
    rss_reader: Callable[[int], Optional[int]] = process_non_file_rss_bytes,
) -> int:
    """Compute unallocated remaining bytes across all other active rank entries.

    Per-PID grouping avoids double-crediting one process's RSS growth if
    multiple entries share a PID, while strictly isolating unrelated workloads
    (whose PIDs do not appear in ``entries``).
    """
    by_pid: dict[int, list[dict[str, Any]]] = {}
    for key, val in entries.items():
        if key in exclude_ids:
            continue
        if exclude_group_id is not None and val.get("group_id") == exclude_group_id:
            continue
        pid = int(val.get("pid", 0))
        by_pid.setdefault(pid, []).append(val)

    total_remaining = 0
    for pid, pid_entries in by_pid.items():
        group_need = sum(max(0, int(e.get("need_bytes", 0))) for e in pid_entries)
        group_reported = sum(
            min(
                max(0, int(e.get("need_bytes", 0))),
                max(0, int(e.get("allocated_bytes", 0))),
            )
            for e in pid_entries
        )
        start_rss_vals = [
            int(e["start_rss"])
            for e in pid_entries
            if e.get("start_rss") is not None
        ]
        rss_delta = 0
        if start_rss_vals and pid > 0:
            cur_rss = rss_reader(pid)
            if cur_rss is not None:
                rss_delta = max(0, int(cur_rss) - min(start_rss_vals))
        allocated = min(group_need, max(group_reported, rss_delta))
        total_remaining += max(0, group_need - allocated)
    return total_remaining


def reserve_host_budget(
    *,
    lock_path: str,
    state_path: str,
    fresh_free_bytes: int | Callable[[], int],
    need_bytes: Optional[int] = None,
    reservation_id: Optional[str] = None,
    pid: Optional[int] = None,
    start_rss: Optional[int] = None,
    rank_reservations: Optional[Sequence[dict[str, Any]]] = None,
    group_id: Optional[str] = None,
    now: Optional[float] = None,
    ttl_s: float = 1800.0,
    rss_reader: Callable[[int], Optional[int]] = process_non_file_rss_bytes,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
    max_snapshot_retries: int = 8,
) -> tuple[int, bool]:
    """Atomically reserve per-rank in-flight host memory.

    Returns ``(effective_free_bytes, reserved)``. Enforces a strict monotonic
    seqlock snapshot (peers' non-file RSS is always sampled before host
    available memory) so ``effective_free_bytes`` can never overestimate
    available headroom, while retrying tight rejections if a peer completed an
    allocation between the two reads.
    """
    if rank_reservations is not None:
        items = list(rank_reservations)
    else:
        if reservation_id is None or pid is None or need_bytes is None:
            raise ValueError(
                "Either rank_reservations or "
                "(reservation_id, pid, need_bytes) is required"
            )
        items = [
            {
                "reservation_id": str(reservation_id),
                "pid": int(pid),
                "need_bytes": int(need_bytes),
                "start_rss": start_rss,
            }
        ]
    if not items:
        fresh_val = max(
            0,
            int(fresh_free_bytes())
            if callable(fresh_free_bytes)
            else int(fresh_free_bytes),
        )
        return fresh_val, False

    eff_group_id = (
        str(group_id) if group_id is not None else str(items[0]["reservation_id"])
    )
    my_ids = {str(item["reservation_id"]) for item in items}
    suffix = str(items[0]["reservation_id"])

    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur_now = time.time() if now is None else now
            entries = load_budget_ledger(
                state_path, cur_now, ttl_s=ttl_s, pid_alive_fn=pid_alive_fn
            )
            total_need = sum(max(0, int(item["need_bytes"])) for item in items)
            other_remaining = compute_other_remaining_bytes(
                entries,
                exclude_ids=my_ids,
                exclude_group_id=eff_group_id,
                rss_reader=rss_reader,
            )
            max_attempts = max(1, int(max_snapshot_retries))
            effective_free = 0
            for attempt in range(max_attempts):
                fresh_val = max(
                    0,
                    int(fresh_free_bytes())
                    if callable(fresh_free_bytes)
                    else int(fresh_free_bytes),
                )
                effective_free = max(0, fresh_val - other_remaining)
                if total_need <= effective_free or other_remaining == 0:
                    break
                if attempt + 1 >= max_attempts:
                    break
                next_other_remaining = compute_other_remaining_bytes(
                    entries,
                    exclude_ids=my_ids,
                    exclude_group_id=eff_group_id,
                    rss_reader=rss_reader,
                )
                if next_other_remaining >= other_remaining:
                    break
                other_remaining = next_other_remaining

            reserved_here = False
            if total_need <= effective_free:
                for item in items:
                    rid = str(item["reservation_id"])
                    item_pid = int(item["pid"])
                    item_start_rss = item.get("start_rss")
                    if item_start_rss is None:
                        item_start_rss = rss_reader(item_pid)
                    entries[rid] = {
                        "group_id": eff_group_id,
                        "pid": item_pid,
                        "need_bytes": max(0, int(item["need_bytes"])),
                        "allocated_bytes": 0,
                        "start_rss": (
                            max(0, int(item_start_rss))
                            if item_start_rss is not None
                            else None
                        ),
                        "ts": float(cur_now),
                    }
                reserved_here = True
            save_budget_ledger(state_path, entries, suffix=suffix)
            return effective_free, reserved_here
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def update_host_allocated(
    *,
    lock_path: str,
    state_path: str,
    reservation_id: str,
    allocated_bytes: int,
    delta: bool = False,
    now: Optional[float] = None,
    ttl_s: float = 1800.0,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
) -> None:
    """Record committed bytes for an active rank reservation after pool allocation."""
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur_now = time.time() if now is None else now
            entries = load_budget_ledger(
                state_path, cur_now, ttl_s=ttl_s, pid_alive_fn=pid_alive_fn
            )
            entry = entries.get(str(reservation_id))
            if entry is not None:
                need = max(0, int(entry.get("need_bytes", 0)))
                prev = max(0, int(entry.get("allocated_bytes", 0)))
                new_val = (
                    prev + max(0, int(allocated_bytes))
                    if delta
                    else max(prev, int(allocated_bytes))
                )
                entry["allocated_bytes"] = min(need, max(0, new_val))
                save_budget_ledger(state_path, entries, suffix=str(reservation_id))
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def release_host_budget(
    *,
    lock_path: str,
    state_path: str,
    reservation_id: Optional[str] = None,
    reservation_ids: Optional[Sequence[str]] = None,
    group_id: Optional[str] = None,
    now: Optional[float] = None,
    ttl_s: float = 1800.0,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
) -> None:
    """Remove completed or rolled-back reservations from the host ledger."""
    remove_ids: set[str] = set()
    if reservation_id is not None:
        remove_ids.add(str(reservation_id))
    if reservation_ids is not None:
        remove_ids.update(str(rid) for rid in reservation_ids)
    suffix = (
        str(reservation_id)
        if reservation_id is not None
        else (str(group_id) if group_id is not None else "rel")
    )

    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur_now = time.time() if now is None else now
            entries = load_budget_ledger(
                state_path, cur_now, ttl_s=ttl_s, pid_alive_fn=pid_alive_fn
            )
            for rid in remove_ids:
                entries.pop(rid, None)
            if group_id is not None:
                gid = str(group_id)
                for key in [k for k, v in entries.items() if v.get("group_id") == gid]:
                    entries.pop(key, None)
            save_budget_ledger(state_path, entries, suffix=suffix)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class GroupHostBudgetDecision:
    """Result of coordinated host memory budget admission for a process group."""

    all_hosts_fit: bool
    effective_free_bytes: int
    host_budget_bytes: int
    local_need_bytes: int
    per_rank_budget_bytes: int
    ledger_active: bool
    reject_detail: Optional[str] = None


def _default_read_free_bytes() -> int:
    return max(
        0,
        available_host_memory_bytes(allow_cgroup_fallback=True)
        - HICACHE_HOST_MEMORY_RESERVE_BYTES,
    )


@contextmanager
def coordinate_group_host_budget(
    *,
    rank: int,
    world_size: int,
    rank_need_bytes: int,
    sync_group: Optional[Any] = None,
    shm_dir: str = "/dev/shm",
    host_tag: Optional[str] = None,
    free_bytes_reader: Callable[[], int] = _default_read_free_bytes,
    rss_reader: Callable[[int], Optional[int]] = process_non_file_rss_bytes,
    pid_alive_fn: Callable[[int], bool] = is_pid_alive,
    ranks_per_host_fn: Callable[[], int] = ranks_per_host,
):
    """Coordinate host memory budget across co-located engines and multi-node groups.

    On entry, gathers per-rank byte demands across ``sync_group`` (when
    distributed is initialized and ``world_size > 1``), reserves all local ranks
    atomically on each physical host leader via the ``/dev/shm`` ledger, runs
    unanimous consensus across hosts, and rolls back immediately if any host
    lacks headroom. Installs ``hicache_pool_alloc_reporter`` for the duration of
    the block so host pool allocations report progress incrementally, and
    releases this rank's reservation on exit.
    """
    tag = _host_tag() if host_tag is None else host_tag
    lock_path = os.path.join(shm_dir, f"sglang_hicache_alloc_{tag}.lock")
    state_path = os.path.join(shm_dir, f"sglang_hicache_reserved_{tag}.json")
    my_pid = os.getpid()
    my_reservation_id = f"{my_pid}_{rank}_{uuid.uuid4().hex[:8]}"

    leader_reserved_ids: list[str] = []
    handoff_done = False
    reserved_self = False

    def _report_self_allocated(nbytes: int) -> None:
        if not reserved_self or nbytes <= 0:
            return
        try:
            update_host_allocated(
                lock_path=lock_path,
                state_path=state_path,
                reservation_id=my_reservation_id,
                allocated_bytes=nbytes,
                delta=True,
                pid_alive_fn=pid_alive_fn,
            )
        except OSError:
            pass

    use_dist = (
        world_size > 1
        and sync_group is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )

    try:
        if use_dist:
            my_info = {
                "rank": rank,
                "pid": my_pid,
                "need_bytes": int(rank_need_bytes),
                "reservation_id": my_reservation_id,
                "host_tag": tag,
            }
            rank_infos: list[Any] = [None] * world_size
            torch.distributed.all_gather_object(rank_infos, my_info, group=sync_group)
            group_id = str(rank_infos[0]["reservation_id"])
            local_ranks = [r for r in rank_infos if r["host_tag"] == tag]
            local_need = sum(int(r["need_bytes"]) for r in local_ranks)
            local_leader_rank = min(int(r["rank"]) for r in local_ranks)
            single_host = len(local_ranks) == world_size

            local_eff = 0
            local_ok = False
            local_res = False
            local_budget = 0
            local_fits = False
            if rank == local_leader_rank:
                try:
                    local_eff, local_res = reserve_host_budget(
                        lock_path=lock_path,
                        state_path=state_path,
                        fresh_free_bytes=free_bytes_reader,
                        rank_reservations=local_ranks,
                        group_id=group_id,
                        rss_reader=rss_reader,
                        pid_alive_fn=pid_alive_fn,
                    )
                    local_ok = True
                    if local_res:
                        leader_reserved_ids = [
                            str(r["reservation_id"]) for r in local_ranks
                        ]
                except OSError:
                    local_eff = max(0, int(free_bytes_reader()))
                    local_ok = False
                    local_res = False
                local_groups = (
                    1
                    if local_ok
                    else max(ranks_per_host_fn() // max(len(local_ranks), 1), 1)
                )
                local_budget = max(0, int(local_eff)) // local_groups
                local_fits = local_need <= local_budget

            reject_detail: Optional[str] = None
            if single_host:
                src_global = torch.distributed.get_process_group_ranks(sync_group)[0]
                box = [
                    int(local_eff),
                    int(local_budget),
                    bool(local_ok),
                    bool(local_res),
                    bool(local_fits),
                ]
                torch.distributed.broadcast_object_list(
                    box, src=src_global, group=sync_group
                )
                eff_free = int(box[0])
                host_budget = int(box[1])
                ledger_active = bool(box[2])
                reserved_self = bool(box[3])
                all_fit = bool(box[4])
                if not all_fit:
                    reject_detail = (
                        f"group requires {local_need / 1e9:.2f} GB "
                        f"but host budget is {host_budget / 1e9:.2f} GB."
                    )
            else:
                leader_payload = (
                    (
                        tag,
                        int(local_eff),
                        int(local_budget),
                        bool(local_ok),
                        bool(local_res),
                        bool(local_fits),
                        int(local_need),
                    )
                    if rank == local_leader_rank
                    else None
                )
                all_leaders: list[Any] = [None] * world_size
                torch.distributed.all_gather_object(
                    all_leaders, leader_payload, group=sync_group
                )
                by_host = {
                    item[0]: item for item in all_leaders if item is not None
                }
                my_host = by_host[tag]
                eff_free = int(my_host[1])
                host_budget = int(my_host[2])
                ledger_active = bool(my_host[3])
                my_host_reserved = bool(my_host[4])
                failing_hosts = [item for item in by_host.values() if not item[5]]
                all_fit = len(failing_hosts) == 0
                if not all_fit:
                    if leader_reserved_ids:
                        try:
                            release_host_budget(
                                lock_path=lock_path,
                                state_path=state_path,
                                reservation_ids=leader_reserved_ids,
                                pid_alive_fn=pid_alive_fn,
                            )
                        except OSError:
                            pass
                        leader_reserved_ids = []
                    reserved_self = False
                    fail_host = failing_hosts[0]
                    reject_detail = (
                        f"host {fail_host[0]} requires {fail_host[6] / 1e9:.2f} GB "
                        f"but host budget is {fail_host[2] / 1e9:.2f} GB."
                    )
                else:
                    reserved_self = my_host_reserved
            handoff_done = True
            per_rank_budget = (
                (host_budget * int(rank_need_bytes)) // max(local_need, 1)
                if local_need > 0
                else host_budget
            )
            decision = GroupHostBudgetDecision(
                all_hosts_fit=all_fit,
                effective_free_bytes=eff_free,
                host_budget_bytes=host_budget,
                local_need_bytes=local_need,
                per_rank_budget_bytes=per_rank_budget,
                ledger_active=ledger_active,
                reject_detail=reject_detail,
            )
        else:
            local_need = max(0, int(rank_need_bytes))
            try:
                eff_free, reserved_self = reserve_host_budget(
                    lock_path=lock_path,
                    state_path=state_path,
                    fresh_free_bytes=free_bytes_reader,
                    need_bytes=local_need,
                    reservation_id=my_reservation_id,
                    pid=my_pid,
                    group_id=my_reservation_id,
                    rss_reader=rss_reader,
                    pid_alive_fn=pid_alive_fn,
                )
                ledger_active = True
            except OSError:
                eff_free = max(0, int(free_bytes_reader()))
                ledger_active = False
                reserved_self = False
            local_groups = (
                1
                if ledger_active
                else max(ranks_per_host_fn() // max(world_size, 1), 1)
            )
            host_budget = eff_free // local_groups
            all_fit = local_need <= host_budget
            reject_detail = (
                None
                if all_fit
                else (
                    f"engine requires {local_need / 1e9:.2f} GB "
                    f"but host budget is {host_budget / 1e9:.2f} GB."
                )
            )
            handoff_done = True
            decision = GroupHostBudgetDecision(
                all_hosts_fit=all_fit,
                effective_free_bytes=eff_free,
                host_budget_bytes=host_budget,
                local_need_bytes=local_need,
                per_rank_budget_bytes=host_budget,
                ledger_active=ledger_active,
                reject_detail=reject_detail,
            )

        reporter_token = hicache_pool_alloc_reporter.set(_report_self_allocated)
        try:
            yield decision
        finally:
            hicache_pool_alloc_reporter.reset(reporter_token)
    finally:
        if not handoff_done and leader_reserved_ids:
            try:
                release_host_budget(
                    lock_path=lock_path,
                    state_path=state_path,
                    reservation_ids=leader_reserved_ids,
                    pid_alive_fn=pid_alive_fn,
                )
            except OSError:
                pass
        elif handoff_done and reserved_self:
            try:
                release_host_budget(
                    lock_path=lock_path,
                    state_path=state_path,
                    reservation_id=my_reservation_id,
                    pid_alive_fn=pid_alive_fn,
                )
            except OSError:
                pass
