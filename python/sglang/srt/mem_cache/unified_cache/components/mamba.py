from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    MambaEvictExcessPathStates,
)
from sglang.srt.mem_cache.unified_cache.components.base import (
    BASE_COMPONENT_TYPE,
    BufferLoadBackContext,
    CacheTransferPhase,
    ComponentType,
    EvictLayer,
    ExternalLinkerLoadPhase,
    InternalStateBackup,
    LinkerTransferPhase,
    LRURefreshPhase,
    PrepareLoadBackResult,
    PreparePrefetchResult,
    TreeComponent,
    get_and_increase_time_counter,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BaseEvictionResult,
)
from sglang.srt.runtime_context import get_exec, get_memory

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.plan import TreeSlot
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_radix_cache import (
        NodeId,
        UnifiedRadixCache,
        UnifiedTreeNode,
    )


logger = logging.getLogger(__name__)

# Timing samples each stats list keeps (arbitrary; enough for a p99).
_STATS_SAMPLES = 4096


class _HostOnlyCheckpointStats:
    """SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT counters, logged at event counts 1, 2, 4, 8, ..."""

    __slots__ = (
        "copies_async",
        "copies_waited",
        "copies_fenced",
        "reuses",
        "host_wait_ms_total",
        "host_wait_ms_max",
        "copy_ms",
        "fetch_ms",
        "submit_ms",
        "load_submit_ms",
        "pending_copy_timings",
        "inflight_retries",
        "inflight_fetches",
        "declined_retries",
        "events",
    )

    def __init__(self):
        self.copies_async = self.copies_waited = self.copies_fenced = 0
        self.reuses = self.events = 0
        self.inflight_retries = self.inflight_fetches = self.declined_retries = 0
        self.host_wait_ms_total = self.host_wait_ms_max = 0.0
        # Device times (ms) of D2H checkpoint copies and of Mamba-only H2D fetches.
        self.copy_ms: list[float] = []
        self.fetch_ms: list[float] = []
        # Host time (ms) to queue each copy; a host wait at finish is counted apart.
        self.submit_ms: list[float] = []
        # Host time (ms) of each load-back submission that carries a Mamba state.
        self.load_submit_ms: list[float] = []
        self.pending_copy_timings: list = []

    def copied(self, *, waited: bool, fenced: bool, host_wait_ms: float) -> None:
        if waited:
            self.copies_waited += 1
        else:
            self.copies_async += 1
        self.copies_fenced += int(fenced)
        self.host_wait_ms_total += host_wait_ms
        self.host_wait_ms_max = max(self.host_wait_ms_max, host_wait_ms)
        self._event()

    def reused(self) -> None:
        self.reuses += 1
        self._event()

    def inflight_anchor(self, *, allowed: bool) -> None:
        if allowed:
            self.inflight_fetches += 1
        else:
            self.inflight_retries += 1
        self._event()

    def declined(self) -> None:
        self.declined_retries += 1
        self._event()

    def fetched(self, ms: float) -> None:
        self.fetch_ms.append(ms)
        self._event()

    def _event(self) -> None:
        self.events += 1
        self.drain_copy_timings()
        for xs in (self.copy_ms, self.fetch_ms, self.submit_ms, self.load_submit_ms):
            if len(xs) > 2 * _STATS_SAMPLES:
                del xs[:-_STATS_SAMPLES]
        if self.events & (self.events - 1) == 0:
            self.log()

    def drain_copy_timings(self) -> None:
        keep = []
        for start, done in self.pending_copy_timings:
            if done.query():
                self.copy_ms.append(start.elapsed_time(done))
            else:
                keep.append((start, done))
        # Copies still running are few; a backlog this long is only sampled.
        self.pending_copy_timings = keep[-_STATS_SAMPLES:]

    def log(self) -> None:
        self.drain_copy_timings()
        copies = self.copies_waited + self.copies_async

        def dist(xs: list[float]) -> str:
            if not xs:
                return "n=0"
            ys = sorted(xs)
            return (
                f"n={len(ys)} mean={sum(ys) / len(ys):.3f} "
                f"p50={ys[len(ys) // 2]:.3f} p99={ys[min(len(ys) - 1, int(0.99 * len(ys)))]:.3f} "
                f"max={ys[-1]:.3f}"
            )

        logger.info(
            "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT stats: D2H checkpoint copies %d "
            "(%d host-waited before the slot is freed, total %.3f ms max %.3f ms; "
            "%d with no host wait; %d fenced on an in-flight chunk); %d inserts "
            "reused a checkpoint already in the tree; copy submit host ms %s; "
            "copy device ms %s; "
            "Mamba-only H2D fetch device ms %s; load submit host ms %s; anchor still "
            "loading: %d admissions "
            "retried, %d fetched beside the load; %d admissions retried after a "
            "declined load-back",
            copies,
            self.copies_waited,
            self.host_wait_ms_total,
            self.host_wait_ms_max,
            self.copies_async,
            self.copies_fenced,
            self.reuses,
            dist(self.submit_ms),
            dist(self.copy_ms),
            dist(self.fetch_ms),
            dist(self.load_submit_ms),
            self.inflight_retries,
            self.inflight_fetches,
            self.declined_retries,
        )
        # Keep the samples bounded: a long run logs ever more rarely.
        for xs in (self.copy_ms, self.fetch_ms, self.submit_ms, self.load_submit_ms):
            del xs[:-_STATS_SAMPLES]


_HOST_ONLY_STATS = _HostOnlyCheckpointStats()


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


# SGLANG_S8_MAMBA_SNAPSHOT_D2H (default off): a host-only checkpoint of a request
# that keeps running is first copied device-to-device into a spare state slot on
# the forward stream (tens of us), and the D2H reads that slot. The next forward
# then no longer waits for the D2H (stock: forward_stream.wait_event(done), which
# puts the ~0.5 ms/state copy between two forwards). Same bytes reach the host.
_S8_SNAPSHOT = _env_on("SGLANG_S8_MAMBA_SNAPSHOT_D2H")
# SGLANG_S8_MAMBA_SNAPSHOT_VERIFY=N (debug, syncs): the first N snapshot copies
# also run the stock copy into a second host slot; both land, then compare bytes.
_S8_VERIFY = int(os.environ.get("SGLANG_S8_MAMBA_SNAPSHOT_VERIFY", "0") or 0)
# SGLANG_S8_MAMBA_SNAPSHOT_FUSED (default off): copy each tensor's slot rows with one
# launch of the row-copy kernel slot_state_copy already JIT-builds (over a
# [layers * slots, row words] view) instead of an index_select + index_copy_ pair.
_S8_FUSED = _env_on("SGLANG_S8_MAMBA_SNAPSHOT_FUSED")
# SGLANG_S8_MAMBA_SNAPSHOT_TIMING (debug): device time of each snapshot, logged with the stats.
_S8_TIMING = _env_on("SGLANG_S8_MAMBA_SNAPSHOT_TIMING")
_S8_STATS = {"snap": 0, "no_slot": 0, "verified": 0, "mismatch": 0}
_S8_SNAP_MS: list = []
_S8_PENDING: list = []
_S8_LAYOUT_LOGGED = [False]


def _s8_note(key: str) -> None:
    _S8_STATS[key] += 1
    n = sum(_S8_STATS.values())
    if n & (n - 1) == 0:
        keep = []
        for a, b in _S8_PENDING:
            if b.query():
                _S8_SNAP_MS.append(a.elapsed_time(b))
            else:
                keep.append((a, b))
        _S8_PENDING[:] = keep[-_STATS_SAMPLES:]
        ys = sorted(_S8_SNAP_MS[-_STATS_SAMPLES:])
        timing = (
            f" snapshot device ms n={len(ys)} p50={ys[len(ys) // 2]:.3f} "
            f"p90={ys[int(0.9 * (len(ys) - 1))]:.3f} max={ys[-1]:.3f}"
            if ys
            else ""
        )
        logger.info("S8 mamba snapshot D2H: %s%s", _S8_STATS, timing)


def _s8_copy_rows(t: torch.Tensor, slot_dim: int, src: torch.Tensor, dst: torch.Tensor) -> None:
    """t[..., dst, ...] = t[..., src, ...] along ``slot_dim`` (0 or 1), bitwise."""
    if _S8_FUSED and t.is_contiguous() and t.numel() > 0:
        from sglang.srt.mem_cache.pool_host import slot_state_copy

        lead = 1 if slot_dim == 0 else t.shape[0]
        slots = t.shape[slot_dim]
        words = slot_state_copy._words(t.reshape(lead * slots, -1))
        if words is not None:
            if lead > 1:
                base = torch.arange(lead, device=t.device, dtype=torch.long) * slots
                src_i, dst_i = base + src, base + dst
            else:
                src_i, dst_i = src, dst
            row = words.shape[1]
            block = slot_state_copy._BLOCK
            grid = (src_i.numel(), slot_state_copy.triton_cdiv(row, block))
            slot_state_copy._kernel()[grid](
                words, words, src_i, dst_i, ROW=row, BLOCK=block, num_warps=4
            )
            return
    t.index_copy_(slot_dim, dst, t.index_select(slot_dim, src))


class MambaComponent(TreeComponent):
    component_type = ComponentType.MAMBA
    # Class-level defaults (host-only off, nothing parked) for instances built
    # without __init__, so the stock path never reads an unset attribute.
    host_only_checkpoint = False
    concurrent_fetch = False
    _parked: Sequence = ()
    _step = 0

    def __init__(
        self, cache: UnifiedRadixCache, params: CacheInitParams, slot: TreeSlot
    ):

        assert params.req_to_token_pool.holds_state_slots, (
            "MambaComponent requires a request table with state slots, got "
            f"{type(params.req_to_token_pool)}"
        )
        # Without the extra buffer only the sequence-end state exists, so a cached
        # state needs page 1; a disabled tree caches none.
        if not params.enable_mamba_extra_buffer and not params.disable:
            assert params.page_size == 1, (
                f"MambaComponent requires page_size=1 when mamba_extra_buffer is disabled, got {params.page_size}"
            )
        super().__init__(cache, params, slot)
        self.mamba_cache_chunk_size = slot.checkpoint_interval
        # params.page_size is the tree page the allocator actually uses, already
        # widened by dcp_size, so it is the one grid a checkpoint depth can land on.
        self.mamba_checkpoint_grid = math.lcm(
            slot.checkpoint_interval, params.page_size
        )
        self.mamba_max_states_per_path = get_exec().mamba.mamba_max_states_per_path
        from sglang.srt.mem_cache.kv_cache_configurator import (
            host_only_mamba_checkpoint,
        )

        self.host_only_checkpoint = host_only_mamba_checkpoint()
        self.concurrent_fetch = (
            self.host_only_checkpoint
            and envs.SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH.get()
        )
        # (scheduler step, tracking slot, copy done event) of finished requests'
        # checkpoints still being copied to host; see reap_parked_slots.
        self._parked: list = []
        self._step = 0
        # HiCache state
        self._mamba_pool_host = None  # set to host mamba pool when HiCache enabled

    def needs_incremental_backup(self, node: UnifiedTreeNode) -> bool:
        data = node.component_data[self.component_type]
        return data.value is not None and data.host_value is None

    def _inc_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        cd.session_ref += 1
        if cd.session_ref == 1:
            self._refresh_session_partition(leaf)

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        assert cd.session_ref > 0
        cd.session_ref -= 1
        if cd.session_ref == 0:
            self._refresh_session_partition(leaf)

    def _advance_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        old_ancestor: Optional[UnifiedTreeNode],
    ) -> None:
        self._inc_session_coverage(session_id, leaf)
        if old_ancestor is not None:
            self._dec_session_coverage(session_id, old_ancestor)

    def _recede_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        fallback: Optional[UnifiedTreeNode],
    ) -> None:
        self._dec_session_coverage(session_id, leaf)
        if fallback is not None:
            self._inc_session_coverage(session_id, fallback)

    def refresh_lru(
        self,
        phase: LRURefreshPhase,
        node: UnifiedTreeNode,
        root_node: UnifiedTreeNode,
    ) -> None:
        # A match consumes only best_match_node's mamba state (cf. inc_lock_ref,
        # which locks just this node's mamba value), unlike Full whose whole matched
        # path is reused as prefix. Refreshing ancestors would keep a whole session's
        # states adjacent in the mamba LRU and evict cold sessions wholesale, so touch
        # only the used state. New leaf states enter the LRU via
        # commit_insert_component_data, so the insert walk (WALKDOWN) is a no-op here.
        ct = self.component_type
        match phase:
            case LRURefreshPhase.WALKDOWN:
                return
            case LRURefreshPhase.MATCH_END:
                if node.component_data[ct].value is not None:
                    self.tree_core.lru_lists[ct].reset_node_mru(node)
            case LRURefreshPhase.INSERT_END:
                return
            case _:
                raise ValueError(f"Unknown LRURefreshPhase: {phase}")

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        ct = self.component_type
        # Host-only checkpoints never occupy a GPU slot. Counting the host
        # value as a device-prefix match keeps Full KV indices reachable.
        host_counts_as_device = self._mamba_host_only_checkpoint()
        if match_device_only and not host_counts_as_device:
            return lambda node: node.component_data[ct].value is not None

        # HiCache: evicted + backuped (host_value present) is also a valid match
        return lambda node: (
            node.component_data[ct].value is not None
            or node.component_data[ct].host_value is not None
        )

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        last_node = result.best_match_node

        mamba_boundary_len = result.device_prefix_len + result.host_hit_length

        # Full KV may extend beyond the latest reusable Mamba state. The branching
        # point is the last Mamba-cache-chunk-aligned position within the Full-KV hit
        # that lies beyond the current Mamba boundary. With HiCache, incremental
        # persistence of a new branching state is currently write-through only;
        # write-back eviction may discard the device-only state.
        aligned_seqlen = (
            result.full_kv_hit_length // self.mamba_checkpoint_grid
        ) * self.mamba_checkpoint_grid
        branching_seqlen = (
            aligned_seqlen if aligned_seqlen > mamba_boundary_len else None
        )

        # HiCache: if mamba was evicted from device but has host backup,
        # ensure mamba_host_hit_length >= 1 so load_back is triggered.
        if self.has_host_value_only(last_node):
            result = result._replace(
                mamba_host_hit_length=max(result.mamba_host_hit_length, 1)
            )

        return result._replace(mamba_branching_seqlen=branching_seqlen)

    def finalize_match_result_in_cache(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        # Copy-on-write the matched device mamba state into a per-request slot.
        if not params.cow_mamba:
            return result
        src_index = self.tree_core.get_component_device_value(
            result.best_match_node, self.component_type
        )
        if src_index is None:
            return result
        req = params.req
        assert req is not None
        if not req.kv.holds_mamba:
            storage, sub_pool = self._state()
            dst_index = storage.take_state_slots(sub_pool, 1)
            if dst_index is None:
                # Pin the window via inc/dec_lock_ref so evict's SWA release
                # stops at this request's window boundary instead of walking to
                # root and over-decrementing locks held by other requests.
                lock_result = self.cache.inc_lock_ref(result.best_match_node)
                self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
                dst_index = storage.take_state_slots(sub_pool, 1)
                self.cache.dec_lock_ref(
                    result.best_match_node, lock_result.to_dec_params()
                )
                assert dst_index is not None, "Can not alloc mamba cache"
            req.kv.mamba_pool_idx = dst_index[0]
        req.kv.mamba_cow_src_index = src_index
        req.kv.mamba_needs_clear = False
        return result

    def _mamba_host_only_checkpoint(self) -> bool:
        return self.host_only_checkpoint

    def _copy_mamba_slot_to_host(
        self, insert_params: InsertParams, slot: torch.Tensor
    ) -> None:
        host_pool = self._mamba_pool_host
        if host_pool is None:
            raise RuntimeError(
                "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT requires "
                "--enable-hierarchical-cache"
            )
        host_indices = host_pool.alloc(1)
        if host_indices is None:
            self.cache.evict_host(1, ComponentType.MAMBA)
            host_indices = host_pool.alloc(1)
        if host_indices is None:
            raise RuntimeError(
                "Not enough host memory for a mamba host-only checkpoint"
            )
        device_indices = slot.reshape(-1).to(dtype=torch.int64)
        # A finished request's tracking slot is parked, not freed, until its copy lands.
        park = (
            insert_params.mamba_host_src_freed
            and insert_params.mamba_host_src_keep_idx is not None
        )
        snap = None
        if _S8_SNAPSHOT and not insert_params.mamba_host_src_freed:
            snap = self._s8_snapshot(device_indices)
        try:
            if snap is not None:
                # The spare slot holds the bytes now; park it until its D2H lands.
                done = self._backup_mamba_slot(
                    host_indices,
                    snap[0],
                    producer_in_flight=insert_params.mamba_host_src_in_flight,
                    source_freed=False,
                    parked=True,
                    after_event=snap[1],
                )
            else:
                done = self._backup_mamba_slot(
                    host_indices,
                    device_indices,
                    producer_in_flight=insert_params.mamba_host_src_in_flight,
                    source_freed=insert_params.mamba_host_src_freed and not park,
                    parked=park,
                )
        except Exception:
            self.free_host_values([host_indices])
            if snap is not None:
                snap[1].synchronize()
                storage, sub_pool = self._state()
                storage.free_state_slots(sub_pool, snap[0])
            raise
        if snap is not None:
            self._parked.append((self._step, snap[0].clone(), done))
            if _S8_STATS["verified"] < _S8_VERIFY:
                self._s8_verify(host_indices, device_indices, insert_params, done)
        elif park:
            self._parked.append((self._step, slot.reshape(-1).clone(), done))
            insert_params.mamba_keep_idx = insert_params.mamba_host_src_keep_idx
            insert_params.mamba_host_parked = True
        insert_params.mamba_host_value = host_indices
        insert_params.mamba_host_src = None

    def _s8_snapshot(self, src: torch.Tensor):
        """(spare slot ids, event): ``src``'s checkpoint rows, exactly the ones
        MambaPoolHost.backup_from_device_all_layer reads, copied into a spare
        state slot on the forward stream after every forward queued so far; or
        None (no spare slot, no fence stream): the stock copy runs."""
        from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
        from sglang.srt.speculative import post_verify_late_join

        controller = self.cache.cache_controller
        forward_stream = None if controller is None else controller.write_fence_stream
        if forward_stream is None or controller.l2_transfer_engine is None:
            return None
        entry = controller.mem_pool_host.entry_map.get(PoolName.MAMBA)
        if entry is None:
            return None
        storage, sub_pool = self._state()
        spare = storage.take_state_slots(sub_pool, 1)
        if spare is None:
            _s8_note("no_slot")
            return None
        spare = spare.reshape(-1).to(dtype=torch.int64)
        host_pool = entry.host_pool
        # The slot ids come from the scheduling stream; a pending post-verify
        # commit may still write the source (as start_writing orders the D2H).
        forward_stream.wait_stream(torch.cuda.current_stream())
        post_verify_late_join.wait("hicache_write", stream=forward_stream)
        with torch.cuda.stream(forward_stream):
            rows = [
                L2TransferEngine._resolve_device_indices(
                    L2Transfer(
                        host_pool=host_pool,
                        device_pool=entry.device_pool,
                        host_indices=None,
                        device_indices=ids,
                        device_translate=entry.device_translate,
                    )
                ).to(device=host_pool._buffer_device, dtype=torch.int64)
                for ids in (src, spare)
            ]
            src_rows, dst_rows = rows
            if _S8_TIMING:
                t0 = torch.cuda.Event(enable_timing=True)
                t0.record()
            infos = (host_pool.buffer_info, *host_pool.mtp_draft_buffer_infos)
            tensors = []
            if host_pool.temporal_state_elem_size > 0:
                tensors += [(info.temporal, 1) for info in infos]
            for i in range(len(host_pool.conv_state_shapes)):
                tensors += [(info.conv[i], 1) for info in infos]
            tensors += [(buf, 0) for buf in host_pool.slot_state_device_tensors]
            if not _S8_LAYOUT_LOGGED[0]:
                _S8_LAYOUT_LOGGED[0] = True
                logger.info(
                    "S8 mamba snapshot tensors (fused=%s): %s",
                    _S8_FUSED,
                    [(tuple(t.shape), str(t.dtype), t.is_contiguous(), d) for t, d in tensors],
                )
            for t, slot_dim in tensors:
                _s8_copy_rows(t, slot_dim, src_rows, dst_rows)
            copied = torch.cuda.Event(enable_timing=_S8_TIMING)
            copied.record()
            if _S8_TIMING:
                _S8_PENDING.append((t0, copied))
        _s8_note("snap")
        return spare, copied

    def _s8_verify(self, host_indices, device_indices, insert_params, done) -> None:
        """Debug: the stock copy of the same source into a second host slot (with
        the stock forward fence); wait for both and compare the host bytes."""
        host_pool = self._mamba_pool_host
        second = host_pool.alloc(1)
        if second is None:
            return
        try:
            stock_done = self._backup_mamba_slot(
                second,
                device_indices,
                producer_in_flight=insert_params.mamba_host_src_in_flight,
                source_freed=False,
            )
            done.synchronize()
            stock_done.synchronize()
            a, b = int(host_indices.reshape(-1)[0]), int(second.reshape(-1)[0])
            # page_first host buffers put the slot on axis 0, layer_first on 1.
            axis = 0 if host_pool.layout in ("page_first", "page_first_direct") else 1
            same = all(
                torch.equal(buf.select(axis, a), buf.select(axis, b))
                for buf in (host_pool.temporal_buffer, *host_pool.conv_buffer)
            ) and all(
                torch.equal(buf[a], buf[b]) for buf in host_pool.slot_state_buffers
            )
        finally:
            host_pool.free(second)
        _s8_note("verified")
        if not same:
            _s8_note("mismatch")
            logger.warning("S8 mamba snapshot D2H: host bytes differ from the stock copy")

    def parked_slot_count(self) -> int:
        return sum(int(slot.numel()) for _, slot, _ in self._parked)

    def reap_parked_slots(self, *, force: bool = False) -> None:
        """Free parked tracking slots two scheduler steps after their copy was queued.

        By then the scheduler has processed the forward that was in flight at the
        copy, so the wait is already over; counting steps, not polling events, frees
        the same slots at the same step on every rank.
        """
        if not force:
            self._step += 1
        if not self._parked:
            return
        keep = []
        storage, sub_pool = self._state()
        for step, slot, done in self._parked:
            if force or step <= self._step - 2:
                done.synchronize()
                storage.free_state_slots(sub_pool, slot)
            else:
                keep.append((step, slot, done))
        self._parked = keep

    def _backup_mamba_slot(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        *,
        producer_in_flight: bool,
        source_freed: bool,
        parked: bool = False,
        after_event=None,
    ):
        from sglang.srt.managers.cache_controller import CacheOperation
        from sglang.srt.speculative import post_verify_late_join

        controller = self.cache.cache_controller
        if controller is None or controller.l2_transfer_engine is None:
            raise RuntimeError(
                "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT requires the hicache "
                "transfer engine"
            )
        t_submit = time.perf_counter()
        engine = controller.l2_transfer_engine
        d2h = engine.device_to_host_stream
        forward_stream = controller.write_fence_stream
        # A late-joined post-verify commit may still write the slot (as start_writing).
        post_verify_late_join.wait("hicache_write", stream=d2h)
        if producer_in_flight and forward_stream is not None:
            d2h.wait_stream(forward_stream)
        if after_event is not None:
            d2h.wait_event(after_event)
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=host_indices,
            device_indices=device_indices,
        )
        empty = host_indices.new_empty(0)
        operation = CacheOperation(empty, empty, node_id=-1, pool_transfers=[transfer])
        write_host, write_device, write_pools = controller._move_write_operation(
            operation
        )
        completion = engine.submit_device_to_host(
            controller._l2_transfers(write_host, write_device, write_pools)
        )
        done = completion.finish_event
        _HOST_ONLY_STATS.submit_ms.append((time.perf_counter() - t_submit) * 1e3)
        if completion.timing_enabled:
            _HOST_ONLY_STATS.pending_copy_timings.append(
                (completion.start_event, done)
            )
        if source_freed or forward_stream is None:
            # The slot is freed right after the insert, or no fence stream orders
            # its next writer: finish the copy first.
            t0 = time.perf_counter()
            done.synchronize()
            _HOST_ONLY_STATS.copied(
                waited=True,
                fenced=producer_in_flight,
                host_wait_ms=(time.perf_counter() - t0) * 1e3,
            )
            return done
        # No host wait: any load of the host slot is ordered after the copy, and so
        # is the next forward when the request keeps writing the slot (a parked
        # slot is not handed out until the copy has landed).
        if not parked:
            forward_stream.wait_event(done)
        engine.host_to_device_stream.wait_event(done)
        _HOST_ONLY_STATS.copied(waited=False, fenced=producer_in_flight, host_wait_ms=0.0)
        return done

    def log_host_only_engagement(
        self, *, device_kv_tokens: int, is_write_back: bool
    ) -> None:
        """Once per process: the pool sizes host-only checkpoints change."""
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        pool = self.cache.req_to_token_pool
        slots, state_gb = "?", float("nan")
        if isinstance(pool, HybridReqToTokenPool):
            state = pool.mamba_pool.mamba_cache
            tensors = (state.temporal, *state.conv)
            slots = pool.mamba_pool.size
            state_gb = sum(t.numel() * t.element_size() for t in tensors) / 1e9
        host = self._mamba_pool_host
        logger.info(
            "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT engaged: radix Mamba checkpoints "
            "live only in the HiCache host pool (write_back=%s); device Mamba pool "
            "%s slots, conv+ssm %.2f GB (live and tracking slots only); device KV "
            "tokens %d; host Mamba pool %s states",
            is_write_back,
            slots,
            state_gb,
            device_kv_tokens,
            "none" if host is None else host.size,
        )

    def fetch_beside_inflight_load(self, *, state_only: bool) -> bool:
        """Whether a request may load its state while its anchor is still loading.

        Only a state-only fetch (its KV is on device) may, and only under
        SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH; each H->D targets its own
        request slot, and its forward waits on a later load on the same stream.
        """
        allowed = state_only and self.concurrent_fetch
        _HOST_ONLY_STATS.inflight_anchor(allowed=allowed)
        return allowed

    def timed_start_loading(self, controller) -> int:
        """start_loading, with the host time of a submission that carries a Mamba state."""
        t0 = time.perf_counter()
        producer_id = controller.start_loading()
        if producer_id >= 0 and controller.ack_load_queue:
            pools = controller.ack_load_queue[-1].num_tokens_by_pool or {}
            if pools.get(PoolName.MAMBA.value, 0) > 0:
                _HOST_ONLY_STATS.load_submit_ms.append((time.perf_counter() - t0) * 1e3)
        return producer_id

    def declined_load_back(self) -> None:
        _HOST_ONLY_STATS.declined()

    def observe_load_ack(self, ack) -> None:
        """Time a Mamba-only load-back: a host-only checkpoint fetched in front of device KV."""
        pools = ack.num_tokens_by_pool or {}
        if not ack.timing_enabled or pools.get(PoolName.MAMBA.value, 0) <= 0:
            return
        if any(n > 0 for name, n in pools.items() if name != PoolName.MAMBA.value):
            return
        _HOST_ONLY_STATS.fetched(ack.start_event.elapsed_time(ack.finish_event))

    def _stash_host_checkpoint_source(
        self,
        insert_params: InsertParams,
        slot: torch.Tensor,
        *,
        req: Req,
        is_finished: bool,
        keep_idx: Optional[int] = None,
    ) -> None:
        insert_params.mamba_host_src = slot.reshape(-1).to(dtype=torch.int64)
        insert_params.mamba_host_src_in_flight = req.inflight_middle_chunks > 0
        insert_params.mamba_host_src_freed = is_finished
        insert_params.mamba_host_src_keep_idx = keep_idx

    def materialize_host_only_checkpoint(
        self, insert_params: InsertParams, key
    ) -> bool:
        src = insert_params.mamba_host_src
        if src is None:
            return False
        if self._destination_has_mamba(key):
            insert_params.mamba_host_src = None
            _HOST_ONLY_STATS.reused()
            return True
        self._copy_mamba_slot_to_host(insert_params, src)
        return False

    def _destination_has_mamba(self, key) -> bool:
        # Match only. This walk does not COW a GPU slot.
        if len(key) == 0:
            return False
        result = self.cache.tree_core.match_prefix(MatchPrefixParams(key=key))
        self.cache._apply_cache_actions(list(result.cache_actions))
        node = result.best_match_node
        if node is None:
            return False
        node_id = node if isinstance(node, int) else node.id
        paths = self.cache.tree_core.collect_path_info([node_id])
        if not paths or not paths[0] or paths[0][-1].path_end != len(key):
            return False
        ct = self.component_type
        if self.cache.tree_core.get_component_device_value(node_id, ct) is not None:
            return True
        return self.cache.tree_core.component_has_host_value_only(node_id, ct)

    def _release_unused_host_checkpoint(
        self,
        insert_result: Optional[InsertResult],
        insert_params: Optional[InsertParams],
    ) -> None:
        if insert_params is None or insert_params.mamba_host_value is None:
            return
        inserted = insert_result is not None and not insert_result.mamba_exist
        if not inserted:
            self.free_host_values([insert_params.mamba_host_value])

    def _commit_host_only_checkpoint(
        self,
        node: UnifiedTreeNode,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        ct = self.component_type
        cd = node.component_data[ct]
        if cd.host_value is not None or cd.value is not None:
            result.mamba_exist = True
            return
        cd.host_value = params.mamba_host_value.clone()
        cd.value = None
        host_lru = self.tree_core.host_lru_lists[ct]
        if not host_lru.in_list(node):
            host_lru.insert_mru(node)
        node.last_access_time = get_and_increase_time_counter()
        result.mamba_exist = False
        self._emit_excess_path_states_eviction(node, cache_actions)

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        if params.mamba_host_value is not None:
            assert params.mamba_value is None
            self._commit_host_only_checkpoint(node, params, result, cache_actions)
            return
        if params.mamba_value is None and params.allow_missing_mamba:
            result.mamba_exist = True
            return
        assert params.mamba_value is not None
        if is_new_leaf:
            node.component_data[self.component_type].value = params.mamba_value
            self.tree_core.lru_lists[self.component_type].insert_mru(node)
            self.tree_core.component_evictable_size_[self.component_type] += (
                self.reclaimable_value_len(node)
            )
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        if node.component_data[self.component_type].value is None:
            self.tree_core.set_component_device_value(
                node.id, self.component_type, params.mamba_value
            )
            node.last_access_time = get_and_increase_time_counter()
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        self.tree_core.lru_lists[self.component_type].reset_node_mru(node)
        node.last_access_time = get_and_increase_time_counter()
        result.mamba_exist = True

    def _emit_excess_path_states_eviction(
        self,
        tail: UnifiedTreeNode,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Defer the path-cap eviction so it runs after the insert's BackupKV."""
        if self.mamba_max_states_per_path < 0:
            return
        cache_actions.append(MambaEvictExcessPathStates(tail.id))

    def _evict_excess_path_states(
        self,
        tail: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict shallow eligible device checkpoints beyond the path cap.

        Full KV and any existing host backup are retained. The tail, forks,
        locked nodes (including a pending backup chain's write-through locks),
        and device leaves are preserved, so the cap is a best-effort soft
        limit. Freed slots are collected into the caller's dicts.
        """
        cap = self.mamba_max_states_per_path
        if cap < 0:
            return

        ct = self.component_type
        host_only = self._mamba_host_only_checkpoint()
        holders = []
        node = tail
        while node is not None and node is not self.tree_core.root_node:
            cd = node.component_data[ct]
            if cd.value is not None or (
                host_only and cd.value is None and cd.host_value is not None
            ):
                holders.append(node)
            node = node.parent

        excess = len(holders) - cap
        if excess <= 0:
            return

        tracker = {component: 0 for component in self.cache.tree_components}
        for node in reversed(holders):
            if excess <= 0 or node is tail:
                break
            cd = node.component_data[ct]
            host_only_holder = cd.value is None and cd.host_value is not None
            if cd.lock_ref > 0 or len(node.children) != 1:
                continue
            if host_only_holder and cd.host_lock_ref > 0:
                continue
            if node in self.tree_core.evictable_device_leaves:
                continue
            target = EvictLayer.HOST if host_only_holder else EvictLayer.DEVICE
            self.tree_core._evict_component_and_detach_lru(
                node,
                self,
                device_frees,
                host_frees,
                target=target,
                tracker=tracker,
                cache_actions=cache_actions,
            )
            self.tree_core._cascade_evict(
                node,
                self,
                tracker,
                device_frees,
                host_frees,
                cache_actions=cache_actions,
                target=target,
            )
            excess -= 1

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        ct = self.component_type
        new_parent.component_data[ct].value = None
        new_parent.component_data[ct].lock_ref = 0
        new_parent.component_data[ct].session_ref = 0
        new_parent.component_data[ct].session_ids = None
        # HiCache: mamba host_value stays on child (mamba = leaf-only data)
        new_parent.component_data[ct].host_value = None
        new_parent.component_data[ct].host_lock_ref = 0

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        cd = node.component_data[self.component_type]
        freed = 0
        host_freed = 0

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            device_frees[self.component_type].append(cd.value)
            freed = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[self.component_type] -= freed
            cd.value = None

        # Host layer
        host_lru = self.tree_core.host_lru_lists[self.component_type]
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[self.component_type].append(cd.host_value)
            cd.host_value = None
            if host_lru.in_list(node):
                host_lru.remove_node(node)

        # After device tombstone: if only host_value remains, insert into host LRU
        if (
            target is EvictLayer.DEVICE
            and cd.value is None
            and cd.host_value is not None
        ):
            if not host_lru.in_list(node):
                host_lru.insert_mru(node)

        return freed, host_freed

    def _evict_device_start(self, request_cnt: int) -> None:
        """Begin the device-eviction walk from this component's LRU cursor."""
        self._evict_device_request_cnt = request_cnt
        if self.tree_core.enable_session_radix_cache:
            lru = self.tree_core.lru_lists[self.component_type]
            lru.cursor_begin()
            self._evict_device_cursor = lru.cursor_next()
        else:
            self._evict_device_cursor = self.tree_core.lru_lists[
                self.component_type
            ].get_lru_no_lock()

    def _evict_device_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> NodeId | InternalStateBackup | None:
        """Advance one device-eviction step and return a leaf, if selected.

        An internal tombstone is one complete step so the caller can apply its
        pending frees and recheck allocator capacity before the next mutation.
        If the previous node's eviction removed the cursor, the walk resumes
        from the partition sentinel with session refs on, else it restarts at
        the LRU tail.
        """
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if self._evict_device_cursor is not None and not lru.in_list(
            self._evict_device_cursor
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_lru_no_lock()
            )
        if (
            tracker[ct] >= self._evict_device_request_cnt
            or self._evict_device_cursor is None
            or not lru.in_list(self._evict_device_cursor)
        ):
            return None

        x = self._evict_device_cursor
        assert x.component_data[ct].value is not None
        if x in self.tree_core.evictable_device_leaves and (
            not enabled or self._can_evict_leaf_atomically(x)
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
            )
            return x.id
        if not enabled:
            self._evict_device_cursor = lru.get_prev_no_lock(x)
        cd = x.component_data[ct]
        if (
            self.tree_core.enable_hicache
            and self.tree_core.is_write_back
            and cd.host_value is None
            and not x.backuped
            and x.component_data[BASE_COMPONENT_TYPE].value is not None
        ):
            # Keep the state live until the controller has attempted its host
            # backup. Session cursors advance after the resumed tombstone.
            return InternalStateBackup(node_id=x.id, num_tokens=1)
        self.tree_core._evict_component_and_detach_lru(
            x,
            self,
            target=EvictLayer.DEVICE,
            tracker=tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        self.tree_core._cascade_evict(
            x,
            self,
            tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        if enabled:
            self._evict_device_cursor = lru.cursor_next()
        return None

    def _evict_device_end(self) -> None:
        """Clear the device-eviction walk cursor state."""
        if self.tree_core.enable_session_radix_cache:
            self.tree_core.lru_lists[self.component_type].cursor_end()
        self._evict_device_cursor = None

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return result
        cd = node.component_data[ct]
        value = cd.host_value if lock_host else cd.value
        # Tombstones are counted too; ledger/LRU track only data-bearing
        # nodes (a value materialized under lock is credited to protected
        # at the materialization site).
        if lock_host:
            if cd.host_lock_ref == 0 and value is not None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if host_lru.in_list(node):
                    host_lru.remove_node(node)
            cd.host_lock_ref += 1
        else:
            if cd.lock_ref == 0 and value is not None:
                vlen = self.reclaimable_value_len(node)
                self.tree_core.component_evictable_size_[ct] -= vlen
                self.tree_core.component_protected_size_[ct] += vlen
            cd.lock_ref += 1
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: DecLockRefParams,
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return
        cd = node.component_data[ct]

        value = cd.host_value if lock_host else cd.value
        if lock_host:
            assert cd.host_lock_ref > 0, (
                f"Mamba release hit host_lock_ref=0 on node {node.id}"
            )
            cd.host_lock_ref -= 1
            if cd.host_lock_ref == 0:
                if cd.value is None and cd.host_value is not None:
                    host_lru = self.tree_core.host_lru_lists[ct]
                    if not host_lru.in_list(node):
                        host_lru.insert_mru(node)
                self.tree_core._update_evictable_leaf_sets(node)
            return

        assert cd.lock_ref > 0, f"Mamba release hit lock_ref=0 on node {node.id}"
        if cd.lock_ref == 1 and value is not None:
            vlen = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[ct] += vlen
            self.tree_core.component_protected_size_[ct] -= vlen
        cd.lock_ref -= 1
        if cd.lock_ref == 0:
            self.tree_core._update_evictable_leaf_sets(node)

    def _alloc_mamba_slot(self, req: Optional[Req] = None) -> torch.Tensor:
        """Allocate one mamba pool slot, evicting if necessary."""
        storage, sub_pool = self._state()
        slot = storage.take_state_slots(sub_pool, 1)
        if slot is None:
            if req is not None and get_exec().mamba.enable_mamba_extra_buffer_lazy:
                lock = req.lock
                ct = self.component_type
                if (
                    lock is not None
                    and not lock.swa_released
                    and ct not in lock.receipt.skipped_lock_components
                ):
                    # Prefill has consumed the COW source; retain only its KV locks.
                    self.cache.dec_lock_ref(
                        lock.node,
                        replace(
                            lock.receipt,
                            skipped_lock_components=tuple(
                                c for c in self.cache.tree_components if c != ct
                            ),
                        ),
                    )
                    lock.receipt.skipped_lock_components += (ct,)
            if self._parked:
                self.reap_parked_slots(force=True)
                slot = storage.take_state_slots(sub_pool, 1)
        if slot is None:
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            slot = storage.take_state_slots(sub_pool, 1)
            assert slot is not None, "Can not alloc mamba cache"
        return slot

    def _state(self):
        """The storage whose state this component's values are, and the
        sub-pool they are slots of."""
        storage = self.cache.kv_storage()
        return storage, storage.tree_sub_pool(self.component_type.name)

    @property
    def quantizes_checkpoints(self) -> bool:
        storage, sub_pool = self._state()
        return storage.quantizes_checkpoints(sub_pool)

    def _alloc_int8_ckpt_slot(self) -> torch.Tensor:
        storage, sub_pool = self._state()
        slot = storage.take_checkpoint_slot(sub_pool)
        if slot is None:
            self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            slot = storage.take_checkpoint_slot(sub_pool)
            assert slot is not None, "Can not alloc int8 mamba checkpoint slot"
        return slot

    def _commit_int8_checkpoint(self, active_slots: torch.Tensor) -> torch.Tensor:
        ckpt_slot = self._alloc_int8_ckpt_slot()
        storage, sub_pool = self._state()
        storage.store_checkpoint(sub_pool, active_slots, ckpt_slot)
        return ckpt_slot

    def _free_mamba_value(self, mamba_value: torch.Tensor) -> None:
        storage, sub_pool = self._state()
        if storage.quantizes_checkpoints(sub_pool):
            storage.free_checkpoints(sub_pool, mamba_value)
        else:
            storage.free_state_slots(sub_pool, mamba_value)

    def _select_finished_checkpoint(
        self, req: Req, token_ids_len: int
    ) -> Optional[tuple[int, int]]:
        # None means donate nothing, not "no slot found".
        pool = self.cache.req_to_token_pool
        keep_idx = pool.get_mamba_ping_pong_keep_idx(req)
        cache_len = req.kv.mamba_last_track_seqlen or 0

        if cache_len <= token_ids_len:
            return cache_len, keep_idx

        # Overshoot: the latest state ran past the key. The other slot always
        # holds a tensor; only this seqlen says whether a key can name it.
        previous_cache_len = req.kv.mamba_prev_track_seqlen
        if (
            pool.mamba_ping_pong_track_buffer_size != 2
            or previous_cache_len is None
            or previous_cache_len > token_ids_len
        ):
            return None
        return previous_cache_len, pool.get_mamba_ping_pong_other_idx(keep_idx)

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if self.cache.enable_mamba_extra_buffer:
            cache_len = req.kv.mamba_last_track_seqlen
        else:
            cache_len = token_ids_len
            # ReplaySSM (no_buffer): `temporal[slot]` lags the live state by the
            # slot's unflushed ring depth (`write_pos`), so on request finish cap
            # the donate to the last flush boundary (where temporal is current)
            # and reset the cursor, keeping the donated checkpoint consistent with
            # its key length. page_size is asserted == 1, so no realign.
            if is_finished:
                storage, sub_pool = self._state()
                cache_len -= storage.settle_replay(sub_pool, req.kv.mamba_pool_idx)

        if (
            get_memory().radix_cache_skip_decode_insert
            and cache_len is not None
            and cache_len > len(req.origin_input_ids)
        ):
            # A retracted request may prefill generated tokens; don't publish them.
            return 0
        if is_finished:
            if cache_len is None:
                cache_len = 0
            if self.cache.enable_mamba_extra_buffer:
                checkpoint = self._select_finished_checkpoint(req, token_ids_len)
                if checkpoint is None:
                    return 0
                cache_len, keep_idx = checkpoint
                if not self._mamba_host_only_checkpoint():
                    insert_params.mamba_keep_idx = keep_idx
                active_value = (
                    req.kv.mamba_ping_pong_track_buffer[keep_idx].unsqueeze(-1).clone()
                )
            else:
                keep_idx = None
                active_value = req.kv.mamba_pool_idx.unsqueeze(-1).clone()
            if self._mamba_host_only_checkpoint():
                self._stash_host_checkpoint_source(
                    insert_params,
                    active_value,
                    req=req,
                    is_finished=True,
                    keep_idx=keep_idx,
                )
                return cache_len
            if self.quantizes_checkpoints:
                insert_params.mamba_value = self._commit_int8_checkpoint(active_value)
            else:
                insert_params.mamba_value = active_value
            return cache_len
        else:
            if cache_len is None:
                return 0
            if self._mamba_host_only_checkpoint():
                if self.cache.enable_mamba_extra_buffer:
                    keep_idx = (
                        self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(req)
                    )
                    # The host-side flag, not .item(): a device read here would wait
                    # behind the schedule stream's fence on the in-flight forward.
                    if req.kv.mamba_ping_pong_empty[keep_idx]:
                        return 0
                    src_slot = req.kv.mamba_ping_pong_track_buffer[keep_idx]
                else:
                    src_slot = req.kv.mamba_pool_idx
                self._stash_host_checkpoint_source(
                    insert_params, src_slot, req=req, is_finished=False
                )
                return cache_len
            # Donate the mamba index to the radix cache instead of copying.
            if self.quantizes_checkpoints:
                if self.cache.enable_mamba_extra_buffer:
                    new_slot = self._alloc_mamba_slot(req)
                    storage, sub_pool = self._state()
                    src_active = storage.donate_tracking_slot(sub_pool, req, new_slot)
                    mamba_value_donated = self._commit_int8_checkpoint(src_active)
                    storage.free_state_slots(sub_pool, src_active)
                else:
                    mamba_value_donated = self._commit_int8_checkpoint(
                        req.kv.mamba_pool_idx.view(-1)
                    )
            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._alloc_mamba_slot(req)
                storage, sub_pool = self._state()
                mamba_value_donated = storage.donate_tracking_slot(
                    sub_pool, req, new_slot
                )
            else:
                mamba_value_donated = self._alloc_mamba_slot(req)
                storage, sub_pool = self._state()
                storage.copy_state(
                    sub_pool, req.kv.mamba_pool_idx.unsqueeze(0), mamba_value_donated
                )
            insert_params.mamba_value = mamba_value_donated
            return cache_len

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        if self._mamba_host_only_checkpoint():
            self._release_unused_host_checkpoint(insert_result, insert_params)
        if is_finished:
            mamba_value_inserted = (
                insert_result is not None and not insert_result.mamba_exist
            )

            if self.quantizes_checkpoints:
                insert_value_unused = (
                    not mamba_value_inserted
                    and insert_params is not None
                    and insert_params.mamba_value is not None
                )
                if insert_value_unused:
                    self._free_mamba_value(insert_params.mamba_value)
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req)
                return

            if self.cache.enable_mamba_extra_buffer:
                # Keep the slot prepare picked, so cleanup cannot pick another.
                prepared_keep_idx = (
                    insert_params.mamba_keep_idx if insert_params is not None else None
                )
                keep_idx = prepared_keep_idx if mamba_value_inserted else None
                if insert_params is not None and insert_params.mamba_host_parked:
                    # Host-only: parked until its D2H copy lands (reap_parked_slots).
                    keep_idx = prepared_keep_idx
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req, keep=keep_idx)
                return

            # Host-only copies the request slot; it does not donate it.
            request_slot_still_owned = not mamba_value_inserted or (
                self._mamba_host_only_checkpoint()
                and (insert_params is None or insert_params.mamba_value is None)
            )
            if request_slot_still_owned:
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req)
        else:
            if insert_params.mamba_value is not None and (
                insert_result is None or insert_result.mamba_exist
            ):
                self._free_mamba_value(insert_params.mamba_value)
            req.kv.mamba_last_track_seqlen = None
            req.kv.mamba_prev_track_seqlen = None

    def build_external_linker_transfer(
        self,
        phase: LinkerTransferPhase,
        node: Optional[UnifiedTreeNode],
        keys: Optional[Sequence[str]],
    ) -> Optional[PoolTransfer]:
        if phase == LinkerTransferPhase.OFFLOAD:
            if node is None or not node.hash_value:
                return None
            value = node.component_data[self.component_type].value
            if value is None:
                return None
            # One state per node, valid only at the node's end boundary.
            return PoolTransfer(
                name=PoolName.MAMBA,
                device_indices=value,
                keys=[node.hash_value[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )

        if not keys:
            return None

        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=[keys[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        if phase == LinkerTransferPhase.LOAD:
            transfer.device_indices = self._alloc_mamba_slot()
        return transfer

    def update_external_linker_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        full_transfer: PoolTransfer,
        transfer: PoolTransfer,
        prefix_len: int,
    ) -> Optional[PoolTransfer]:
        storage, sub_pool = self._state()
        if phase == ExternalLinkerLoadPhase.ABORT:
            storage.free_state_slots(sub_pool, transfer.device_indices)
            return None

        assert phase == ExternalLinkerLoadPhase.PREPARE
        if req.kv.holds_mamba:
            storage.free_state_slots(sub_pool, req.kv.mamba_pool_idx.unsqueeze(0))
        # The layer-gated load writes the request's private state directly.
        req.kv.mamba_pool_idx = transfer.device_indices[0]
        self._adopt_loaded_state(req)
        return transfer

    def _adopt_loaded_state(self, req: Req) -> None:
        # A loaded state supersedes the replay cursor and the deferred CoW/clear.
        storage, sub_pool = self._state()
        storage.restart_replay(sub_pool, req.kv.mamba_pool_idx.unsqueeze(0))
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False

    # ---- HiCache Hooks ----

    def prepare_load_back(
        self,
        node_id: NodeId,
        *,
        req: Optional[Req] = None,
    ) -> PrepareLoadBackResult:
        if (
            req is None
            or req.kv.holds_mamba
            or not self.tree_core.component_has_host_value_only(
                node_id, self.component_type
            )
        ):
            return PrepareLoadBackResult()
        dst = self._alloc_request_state_slot(req)
        assert dst is not None, "Cannot alloc mamba for load_back"
        return PrepareLoadBackResult(allocated_mamba_slot=dst)

    def _alloc_request_state_slot(self, req: Req) -> Optional[torch.Tensor]:
        storage, sub_pool = self._state()
        dst = storage.take_state_slots(sub_pool, 1)
        if dst is None:
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            dst = storage.take_state_slots(sub_pool, 1)
        if dst is not None:
            req.kv.mamba_pool_idx = dst[0]
        return dst

    def finalize_load_back(
        self, req: Optional[Req], prep: PrepareLoadBackResult, success: bool
    ) -> None:
        # A called-off load-back returns the slot prepare allocated and clears req (the H->D copy never ran).
        if not success and prep.allocated_mamba_slot is not None:
            storage, sub_pool = self._state()
            storage.free_state_slots(sub_pool, prep.allocated_mamba_slot)
            req.kv.mamba_pool_idx = None

    def prepare_buffer_load_back(
        self, req: Req, staged: list[PoolTransfer]
    ) -> Optional[BufferLoadBackContext]:
        node_copy = next((t for t in staged if t.name == PoolName.MAMBA), None)
        assert (
            node_copy is not None
            and node_copy.host_indices is not None
            and node_copy.host_indices.numel() == 1
        ), "Mamba buffer load-back requires one staged checkpoint"
        prep = PrepareLoadBackResult()
        if not req.kv.holds_mamba:
            dst = self._alloc_request_state_slot(req)
            if dst is None:
                return None
            prep = PrepareLoadBackResult(allocated_mamba_slot=dst)
        return _MambaBufferLoadBackContext(self, req, node_copy, prep)

    def prepare_prefetch(
        self,
        node_id: NodeId,
        *,
        prefetch_tokens: int = 0,
    ) -> PreparePrefetchResult:
        # One state slot per fetch, allocated once the hit is known.
        return PreparePrefetchResult(staging_tokens=1)

    def alloc_prefetch_staging(self, num_tokens: int) -> Optional[torch.Tensor]:
        host_indices = self._mamba_pool_host.alloc(num_tokens)
        if host_indices is None:
            self.cache.evict_host(num_tokens, ComponentType.MAMBA)
            host_indices = self._mamba_pool_host.alloc(num_tokens)
        return host_indices

    def build_hicache_transfers(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        *,
        mamba_pool_idx: Optional[torch.Tensor] = None,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        staging_tokens: int = 0,
        last_hash: Optional[str] = None,
    ) -> Optional[list[PoolTransfer]]:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            cd = node.component_data[ct]
            if cd.value is None:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    device_indices=cd.value,
                )
            ]

        if phase == CacheTransferPhase.LOAD_BACK:
            transfers: list[PoolTransfer] = []

            cd = node.component_data[ct]
            if cd.value is not None:
                return None

            # restore single node if host_value exists. A host-only checkpoint
            # keeps no GPU slot on the node, so the request copy below is the
            # only H->D.
            if (
                cd.host_value is not None
                and cd.value is None
                and not self._mamba_host_only_checkpoint()
            ):
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        nodes_to_load=[node.id],
                    )
                )

            # Per-request mamba CoW: H→D copy into the request's device slot pre-allocated on the caller side.
            cd = node.component_data[ct]
            if mamba_pool_idx is not None and cd.host_value is not None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
                    )
                )

            return transfers if transfers else None

        if phase == CacheTransferPhase.BACKUP_STORAGE:
            cd = node.component_data[ct]
            if cd.host_value is None or not node.hash_value:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=cd.host_value,
                    keys=[node.hash_value[-1]],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        if phase == CacheTransferPhase.PREFETCH:
            if staging_tokens == 0:
                return None
            # Staging is allocated once the hit is known; the placeholder key
            # carries the single trailing page this pool loads.
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        return None

    def commit_hicache_transfer(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        transfers: list[PoolTransfer] = (),
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            if transfers and transfers[0].host_indices is not None:
                cd = node.component_data[ct]
                if cd.host_value is None:
                    cd.host_value = transfers[0].host_indices.clone()

        elif phase == CacheTransferPhase.LOAD_BACK:
            # Host-only: the only transfer targets the request's slot, which
            # must not become the node's value.
            if not transfers or self._mamba_host_only_checkpoint():
                return
            transfer = transfers[0]
            if transfer.device_indices is not None:
                # The materialization primitive owns the ledger/LRU moves,
                # including crediting protected when restored under lock.
                self.tree_core.set_component_device_value(
                    node.id, ct, transfer.device_indices.clone()
                )

        elif phase == CacheTransferPhase.PREFETCH:
            if not transfers:
                return
            transfer = transfers[0]
            host_indices = transfer.host_indices
            loaded = (
                pool_storage_result is not None
                and pool_storage_result.extra_pool_hit_pages.get(PoolName.MAMBA, 0) >= 1
            )
            target_node = (
                self.tree_core.node_by_id(insert_result.inserted_host_node)
                if insert_result is not None
                and insert_result.inserted_host_node is not None
                else None
            )
            if (
                host_indices is None
                or target_node is None
                or not loaded
                or target_node.component_data[ct].host_value is not None
            ):
                cache_actions.append(
                    FreeComponentHostSlot(
                        [host_indices], component_type=ComponentType.MAMBA
                    )
                )
                if insert_result is not None:
                    insert_result.mamba_exist = True
                return

            target_node.component_data[ct].host_value = host_indices.clone()
            if target_node.component_data[ct].value is None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if not host_lru.in_list(target_node):
                    host_lru.insert_mru(target_node)
            if insert_result is not None:
                insert_result.mamba_exist = False

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict mamba host resources.
        Internal nodes: private tombstone (free host mamba only).
        Host leaves: atomic eviction via _evict_host_leaf."""
        ct = self.component_type
        host_lru = self.tree_core.host_lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if enabled:
            host_lru.cursor_begin()
            x = host_lru.cursor_next(host_lock=True)
        else:
            x = host_lru.get_lru_no_host_lock()
        while tracker[ct] < num_tokens and x is not None and host_lru.in_list(x):
            if not enabled:
                x_next = host_lru.get_prev_no_host_lock(x)
            cd = x.component_data[ct]
            if x in self.tree_core.evictable_host_leaves and (
                not enabled or self._can_evict_leaf_atomically(x)
            ):
                # Host leaf: atomic eviction (all components host + delete)
                self.tree_core._evict_host_leaf(
                    x, tracker, device_frees, host_frees, cache_actions=cache_actions
                )
            else:
                # Internal (or a leaf a session still pins): tombstone Mamba + cascade
                assert cd.host_value is not None
                self.tree_core._evict_component_and_detach_lru(
                    x,
                    self,
                    target=EvictLayer.HOST,
                    tracker=tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    cache_actions=cache_actions,
                )
                self.tree_core._cascade_evict(
                    x,
                    self,
                    tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    target=EvictLayer.HOST,
                    cache_actions=cache_actions,
                )
                self.tree_core._update_evictable_leaf_sets(x)
            if enabled:
                x = host_lru.cursor_next(host_lock=True)
            else:
                x = x_next
        if enabled:
            host_lru.cursor_end()

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._mamba_pool_host is None:
            return
        for host_value in host_values:
            self.cache.host_pool_group.free(host_value, pool=PoolName.MAMBA)

    def apply_component_action(self, action: ComponentAction) -> None:
        if isinstance(action, MambaEvictExcessPathStates):
            result = BaseEvictionResult()
            # Drain even if the walk raises so tombstoned slots are not leaked;
            # the walk runs behind the tree-core interface (Rust runs it natively).
            try:
                self.tree_core.evict_excess_path_states(
                    action.tail_node_id,
                    result.device_frees,
                    result.host_frees,
                    result.cache_actions,
                )
            finally:
                self.cache._apply_eviction_result(result)
            return
        if isinstance(action, FreeComponentDeviceSlot):
            for indices in action.indices:
                self._free_mamba_value(indices)
            return
        if isinstance(action, FreeComponentHostSlot):
            for host_indices in action.host_indices:
                if host_indices is not None and host_indices.numel() > 0:
                    self.cache.cache_controller.append_host_mem_release(
                        extra_pools=[
                            PoolTransfer(name=PoolName.MAMBA, host_indices=host_indices)
                        ]
                    )
            return
        raise AssertionError(
            f"MambaComponent: unhandled ComponentAction {type(action).__name__}"
        )


class _MambaBufferLoadBackContext(BufferLoadBackContext):
    """Loads the staged state into the published node's slot and, layer-gated,
    into the request's own: a device CoW would run before the layer gate."""

    def __init__(
        self,
        component: MambaComponent,
        req: Req,
        node_copy: PoolTransfer,
        prep: PrepareLoadBackResult,
    ):
        self.component = component
        self.req = req
        self.node_copy = node_copy
        self.prep = prep
        self.load_xfers = (
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=node_copy.host_indices,
                device_indices=req.kv.mamba_pool_idx.unsqueeze(0),
            ),
        )

    def finalize_allocation(self, success: bool) -> None:
        req = self.req
        if not success:
            self.component.finalize_load_back(req, self.prep, success=False)
            return
        self.component._adopt_loaded_state(req)

    def get_insert_fields(self) -> dict[str, torch.Tensor]:
        return {"mamba_value": self.node_copy.device_indices}

    def get_redundant_device_slots(
        self, insert_result: InsertResult
    ) -> list[tuple[PoolName, torch.Tensor]]:
        # A SWA-only repair can keep the tail's existing checkpoint.
        if not insert_result.mamba_exist:
            return []
        return [(PoolName.MAMBA, self.node_copy.device_indices)]
