from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
import zlib
from array import array
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
from http import HTTPStatus
from queue import Empty, Queue
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterator,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar,
)

import msgspec
import torch

from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.managers.cache_controller import CacheOperation, WriteBackFenceStats
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    fold_u64,
    get_shm_exchange,
)
from sglang.srt.mem_cache.events import PMICRO, PMICRO_HOST_REMOVED
from sglang.srt.mem_cache.prefetch_timing import PrefetchTiming, prefetch_timing
from sglang.srt.mem_cache.allocator.page_interleave import (
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
    TreeLock,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    validate_buffer_only_stack,
)
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    PoolBeliefPolicy,
    StorageExistenceCache,
    default_belief_policy,
)
from sglang.srt.mem_cache.common import RetractionBackup
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
    merge_source_transfers,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PPPrefetchDecision,
    PrefetchOperation,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.plan import TREE_BLOCK, TREE_STATE, TREE_TOKEN, TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.cache_action import (
    BackupKV,
    CacheAction,
    ComponentAction,
    FreeComponentDeviceSlot,
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
    UpdatePendingBackupOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    CacheTransferPhase,
    ComponentType,
    FullComponent,
    MambaComponent,
    PrepareLoadBackResult,
    SWAComponent,
    TreeComponent,
)
from sglang.srt.mem_cache.unified_cache.session_ref_tracker import (
    UnifiedSessionRefTracker,
)
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_cache.storage_write_back import (
    StorageWriteBack,
    WriteOnHostEvictFinalStats,
)
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    create_tree_core,
    select_tree_core_backend,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    NodeId,
    uses_joint_lru,
)
from sglang.srt.observability.metrics_collector import (
    StorageMetrics,
    StorageMetricsCollector,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_model,
    get_observability,
)
from sglang.srt.session.streaming_session import StreamingSession, is_virtual_node
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import get_device_module
from sglang.srt.utils.poll_timer import PollTimer

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import HiCacheAck
    from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.pool_host import PoolEntry
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        BaseEvictionResult,
    )
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import DocReuse

from sglang.srt.utils.rank_consensus_checker import rank_consensus

T = TypeVar("T")


def _c128_transfer_num_pages(transfers: Sequence[PoolTransfer], page_size: int) -> int:
    num_pages = 0
    for transfer in transfers:
        if transfer.host_indices is None:
            continue
        num_slots = len(transfer.host_indices)
        assert num_slots % page_size == 0, (
            f"C128 load-back transfers must contain complete physical pages: "
            f"{num_slots=}, {page_size=}"
        )
        num_pages += num_slots // page_size
    return num_pages


# The component class that keeps each slot family; a slot's family comes from
# the KV storage that owns its sub-pool.
COMPONENT_REGISTRY: dict[str, type[TreeComponent]] = {
    TREE_TOKEN: FullComponent,
    TREE_WINDOW: SWAComponent,
    TREE_STATE: MambaComponent,
}


logger = logging.getLogger(__name__)


# SGLANG_HICACHE_PP_LAGGED_DRAIN (default off): see PPLaggedDrain.
PP_LAG_RELEASE_KEY = "__pp_lagged_drain_mark__"
_PP_LAG_INF = 1 << 62
_PP_LAG_MOD = (1 << 61) - 1


class PPLaggedDrain:
    """Lagged-MIN drain of the storage queues filled by per-rank IO under PP.

    Each PP rank drains exactly PP0's count of every storage-control queue at the same
    loop point. ack_backup_queue (and the host release queues) are filled by this rank's
    own IO, so a rank whose L3 write acks later than PP0's blocks in q.get() and stalls
    the ring. Here PP0 drains, of these queues, target = min(its produced, the ring min
    of the other ranks' produced), produced = consumed + qsize (monotone). The min rides
    the ready-count vector downstream (each stage folds its own produced in) and returns
    to PP0 inside the last stage's release consensus. Every rank still drains the same n
    at the same loop point, and never an item it has not produced. Commits on these
    queues come about one ring trip later.
    Checks: I1 each stage's consumed count and digest equal PP0's (one drain behind);
    I2 PP0 drains no item beyond the ring min; I3 a lagged get finds its item (else
    counted, and the blocking get keeps the old behaviour)."""

    def __init__(self, pp_rank: int, pp_size: int, mode: str):
        self.pp_rank, self.pp_size, self.mode = pp_rank, pp_size, mode
        self.names: list[str] = []
        self.ids: list[int] = []
        self.positions: list[int] = []  # index in the storage-count tuple
        self.index: dict[int, int] = {}  # id(queue) -> lagged slot
        self.qs: list = []
        self.write_back = None
        self.epoch = 0
        self.consumed_n: list[int] = []
        self.digest: list[int] = []
        self.prev = None  # (consumed, digest) after this rank's previous drain
        self.last_produced: list[int] = []
        self.m_latest: Optional[list[int]] = None  # PP0: newest ring min
        self.mark: Optional[list[int]] = None  # last stage: [epoch, *ring min]
        self.agreed: list[int] = []
        self.drain_base: list[int] = []
        self.stats = dict(drains=0, consumed=0, empty_gets=0, i1_checks=0, i1_skipped=0, marks=0, held=0)
        self.engaged = False
        self.last_log = 0.0
        self.last_mark_t = time.monotonic()

    def _reset(self, cc, extra_pool_names, write_back) -> None:
        named = [("ack_backup_queue", cc.ack_backup_queue, 2)]
        if self.mode == "all":
            named.append(("host_mem_release_queue", cc.host_mem_release_queue, 3))
            extra = getattr(cc, "extra_host_mem_release_queues", {})
            for j, name in enumerate(extra_pool_names):
                named.append((f"extra_release.{name}", extra[name], 4 + j))
        self.names = [n for n, _, _ in named]
        self.qs = [q for _, q, _ in named]
        self.positions = [p for _, _, p in named]
        self.ids = [id(q) for q in self.qs]
        self.index = {id(q): i for i, q in enumerate(self.qs)}
        self.write_back = write_back
        k = len(self.qs)
        self.consumed_n, self.digest = [0] * k, [0] * k
        self.prev = ([0] * k, [0] * k)
        self.m_latest, self.mark = None, None
        self.last_produced = [q.qsize() for q in self.qs]

    def _total(self, i: int) -> int:
        # Every scheduler-thread take goes through _drain_queue, write-back _wait's too
        # (it calls _drain_storage_control_queues_impl), so consumed_n is the whole count.
        return self.consumed_n[i]

    def produced(self, i: int) -> int:
        return self._total(i) + self.qs[i].qsize()

    def begin(self, cc, extra_pool_names, write_back) -> None:
        """Bind the queues; a swapped or cleared queue starts a new epoch on every rank."""
        want = [id(cc.ack_backup_queue)]
        if self.mode == "all":
            extra = getattr(cc, "extra_host_mem_release_queues", {})
            want += [id(cc.host_mem_release_queue)] + [id(extra[n]) for n in extra_pool_names]
        if want != self.ids or write_back is not self.write_back:
            # Swaps come from replicated actions (reset, attach), so every rank re-binds at the same point.
            if self.ids:
                self.epoch += 1
                logger.warning("HICACHE_PP_LAGGED_DRAIN new epoch %d (queues re-bound)", self.epoch)
            self._reset(cc, extra_pool_names, write_back)
            return
        now = [self.produced(i) for i in range(len(self.qs))]
        if any(a < b for a, b in zip(now, self.last_produced)) and not self.stats.get("non_monotone"):
            self.stats["non_monotone"] = 1
            logger.warning("HICACHE_PP_LAGGED_DRAIN produced count went down: %s -> %s", self.last_produced, now)
        self.last_produced = now

    def request_reset(self) -> None:
        """Cache reset (replicated on every rank): the queues are cleared, start a new epoch."""
        self.ids = []
        if self.qs:
            self.epoch += 1
        self.qs, self.index = [], {}

    def slot_len(self) -> int:
        return 3 * len(self.qs) + 1

    def pp0_counts(self, sizes: tuple) -> tuple[tuple, list[int]]:
        """PP0: lagged counts = min(own produced, ring min) - consumed; plus the slots."""
        sizes = list(sizes)
        held = 0
        self.drain_base = [self.consumed_n[i] for i in range(len(self.qs))]
        for i, pos in enumerate(self.positions):
            total = self._total(i)
            ring = self.m_latest[i] if self.m_latest is not None else total
            target = min(self.produced(i), ring)
            n = max(0, target - total)
            # I2: PP0 never drains past what every other stage had produced.
            assert total + n <= max(ring, total), "HICACHE_PP_LAGGED_DRAIN I2: PP0 ahead of the ring"
            held += self.produced(i) - total - n
            sizes[pos] = n
        self.stats["held"] = held
        consumed, digest = self.prev
        slots = [_PP_LAG_INF] * len(self.qs) + list(consumed) + list(digest) + [self.epoch]
        return tuple(sizes), slots

    def placeholder(self) -> list[int]:
        self.drain_base = [self.consumed_n[i] for i in range(len(self.qs))]
        return [0] * self.slot_len()

    def fold_values(self, values: list, offset: int) -> list:
        """Stages after PP0: fold this rank's produced into the ring min before forwarding."""
        for i in range(len(self.qs)):
            values[offset + i] = min(int(values[offset + i]), self.produced(i))
        return values

    def after_sync(self, slots: list, sizes: tuple) -> None:
        k = len(self.qs)
        self.agreed = [int(sizes[p]) for p in self.positions]
        if self.pp_rank == 0:
            return
        ring, consumed, digest, epoch = slots[:k], slots[k : 2 * k], slots[2 * k : 3 * k], slots[3 * k]
        if epoch == self.epoch:
            self.stats["i1_checks"] += 1
            mine = self.prev
            if list(consumed) != mine[0] or list(digest) != mine[1]:
                raise RuntimeError(
                    "HICACHE_PP_LAGGED_DRAIN I1: stage %d drained %s digest %s, PP0 %s digest %s (queues %s)"
                    % (self.pp_rank, mine[0], mine[1], list(consumed), list(digest), self.names)
                )
        else:
            self.stats["i1_skipped"] += 1
        if self.pp_rank == self.pp_size - 1:
            self.mark = [self.epoch] + [int(x) for x in ring]

    def take(self, i: int, item) -> None:
        self.consumed_n[i] += 1
        if i == 0:
            hv = getattr(item, "hash_value", None) or ()
            key = (len(hv) << 32) | (zlib.crc32(str(hv[-1]).encode()) if hv else 0)
        else:
            key = int(item.numel())
        self.digest[i] = (self.digest[i] + key + 1) % _PP_LAG_MOD

    def empty_get(self, i: int) -> None:
        self.stats["empty_gets"] += 1
        if self.stats["empty_gets"] == 1:
            logger.warning("HICACHE_PP_LAGGED_DRAIN I3: %s was empty at its lagged count", self.names[i])

    def after_drain(self) -> None:
        for i in range(len(self.qs)):
            # The drain takes at most the agreed n; a write-back wait inside it may take fewer.
            assert self.consumed_n[i] - self.drain_base[i] <= self.agreed[i], "HICACHE_PP_LAGGED_DRAIN over-drain"
        self.stats["consumed"] += sum(c - b for c, b in zip(self.consumed_n, self.drain_base))
        self.prev = (list(self.consumed_n), list(self.digest))
        self.stats["drains"] += 1
        now = time.monotonic()
        if not self.engaged:
            self.engaged = True
            self.last_log = now
            logger.info(
                "HICACHE_PP_LAGGED_DRAIN_ENGAGED %s",
                json.dumps(dict(pp_rank=self.pp_rank, pp_size=self.pp_size, mode=self.mode, queues=self.names, epoch=self.epoch)),
            )
        elif now - self.last_log >= 60.0:
            self.last_log = now
            stats = dict(self.stats, pp_rank=self.pp_rank, epoch=self.epoch, consumed_total=self.consumed_n,
                         pending=[q.qsize() for q in self.qs], since_mark_s=round(now - self.last_mark_t, 1))
            logger.info("HICACHE_PP_LAGGED_DRAIN_STATS %s", json.dumps(stats))
            if self.pp_rank == 0 and stats["since_mark_s"] > 30.0 and self.stats["held"] > 0:
                logger.warning("HICACHE_PP_LAGGED_DRAIN no ring mark for %.0f s, %d items held", now - self.last_mark_t, self.stats["held"])

    def note_mark(self, mark: list) -> None:
        """PP0: the ring min the last stage returned with its release consensus."""
        if not mark or mark[0] != self.epoch or len(mark) != len(self.qs) + 1:
            return
        ring = [int(x) for x in mark[1:]]
        self.m_latest = ring if self.m_latest is None else [max(a, b) for a, b in zip(self.m_latest, ring)]
        self.stats["marks"] += 1
        self.last_mark_t = time.monotonic()
        if self.stats["marks"] == 1:
            logger.info("HICACHE_PP_LAGGED_DRAIN_FIRST_MARK %s", json.dumps(dict(pp_rank=self.pp_rank, epoch=self.epoch, ring_min=ring)))

# PP0's prefetch stop verdict under the timeout policy (MAX-reduced: a miss is final).
_STOP_WAIT, _STOP_DEADLINE, _STOP_LOCAL_MISS = 0, 1, 2
device_module = get_device_module()


class _OngoingWriteThrough(NamedTuple):
    """Tracks an in-flight D→H write-through operation."""

    node_id: NodeId
    lock_params: Optional[DecLockRefParams]
    publish_node_ids: list[NodeId]


class _OngoingLoadBack(NamedTuple):
    """Tracks an in-flight H→D load-back operation."""

    node_id: NodeId
    lock_params: DecLockRefParams
    host_lock_params: DecLockRefParams


class _StoragePrefetchWait(msgspec.Struct):
    timer: PollTimer = msgspec.field(default_factory=PollTimer)
    timeout_s: float = 0.0
    expired: bool = False


class _OngoingPrefetch(NamedTuple):
    """Tracks an in-flight storage→host prefetch operation."""

    anchor_node_id: NodeId
    prefetch_key: RadixKey
    host_indices: torch.Tensor
    operation: PrefetchOperation
    anchor_lock_params: DecLockRefParams
    comp_xfers: dict[ComponentType, list[PoolTransfer]]


class UnifiedRadixCache(BasePrefixCache):
    # Unlimited-OCR v2 split-document KV reuse; None for every other model.
    uocr_doc_reuse: Optional[DocReuse] = None
    # L2->L3 write-back (SGLANG_OPT_HICACHE_STORAGE_WRITE_BACK); set in init_hicache.
    _storage_write_back: Optional[StorageWriteBack] = None
    # SGLANG_HICACHE_PP_LAGGED_DRAIN state, set by the PP prefill scheduler.
    _pp_lag: Optional[PPLaggedDrain] = None
    # check_hicache_events reads this on stubs built with object.__new__ in unit tests;
    # init_hicache sets the real value.
    _l3_write_on_host_evict: bool = False
    # Final stats at SIGTERM / exit under SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT.
    _l3_tier_final: Optional[WriteOnHostEvictFinalStats] = None
    # PP relay and prefetch flags read on the same object.__new__ stubs; __init__
    # and the PP prefill scheduler set the real values.
    pp_counts_piggyback: bool = False
    prefetch_verdict_relay: bool = False
    prefetch_pp0_miss_shortcut: bool = False
    _prefetch_timing: Optional[PrefetchTiming] = None
    # Relaxed write_back eviction fence; enable_wb_relaxed_fence sets both.
    _wb_relaxed: bool = False
    _wb_fence_stats: Optional[WriteBackFenceStats] = None
    # SGLANG_HICACHE_ASYNC_WB_ACK (needs the relaxed fence): see _defer_eviction_write_acks.
    _async_wb_ack: bool = False

    def __init__(
        self,
        params: CacheInitParams,
    ):
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.logical_page_size = params.page_size
        if self.token_to_kv_pool_allocator is not None:
            self.logical_page_size = self.token_to_kv_pool_allocator.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
        self.disable = params.disable

        if params.enable_metrics:
            self.init_metrics_collector()
        self._enable_metrics_flag = params.enable_metrics
        self.enable_storage_metrics = False
        self.storage_metrics_collector: Optional[StorageMetricsCollector] = None
        self.extra_metric_labels = None

        assert params.tree_slots is not None
        self.tree_components = params.tree_components
        self.enable_session_radix_cache = params.enable_session_radix_cache
        component_registry = COMPONENT_REGISTRY
        if params.component_registry_override:
            component_registry = {
                **COMPONENT_REGISTRY,
                **params.component_registry_override,
            }
        self.components: dict[ComponentType, TreeComponent] = {}
        for slot in params.tree_slots:
            component = component_registry[slot.family](self, params, slot)
            # The family gives the behavior; the slot gives the id it goes by.
            component.component_type = ComponentType[slot.component]
            self.components[component.component_type] = component
        self._components_tuple: tuple[TreeComponent, ...] = tuple(
            self.components.values()
        )
        families = {slot.family for slot in params.tree_slots}
        self._index_slots(params.tree_slots)
        # Whether a slot keeps the trailing window of a prefix.
        self.is_swa_enabled = TREE_WINDOW in families
        # Whether eviction may walk Full and SWA jointly by access time.
        self.evicts_by_joint_lru = uses_joint_lru(params, self.tree_components)
        if self.evicts_by_joint_lru and params.enable_session_radix_cache:
            raise ValueError(
                "--radix-eviction-policy joint_lru does not support "
                "--enable-session-radix-cache"
            )
        # Whether a slot keeps a prefix's recurrent state checkpoints.
        self.is_mamba_enabled = TREE_STATE in families
        # Whether the mamba extra (ping-pong) buffer is enabled.
        self.enable_mamba_extra_buffer = (
            params.enable_mamba_extra_buffer if self.is_mamba_enabled else False
        )
        # Required cache history, shared by retention, budgeting and transfers:
        # the window slot's.
        self._sliding_window_size = next(
            (
                slot.window
                for slot in params.tree_slots
                if ComponentType[slot.component] == self.slot_id(TREE_WINDOW)
            ),
            None,
        )
        self.decoder_swa_bounded_replay = params.decoder_swa_bounded_replay
        self.draft_window_reaches = params.draft_window_reaches
        # The TreeCore owns the tree member-var state (structure, LRUs, sizes,
        # evictable leaves) and drives the components' tree-level hooks.
        self._tree_core_backend = select_tree_core_backend(params)
        # A disabled tree holds nothing, so it reports no KV events and never
        # evicts; its eviction policy config is not built or validated.
        tree_params = (
            replace(
                params,
                enable_kv_cache_events=False,
                eviction_policy="lru",
                eviction_policy_config=None,
            )
            if self.disable
            else params
        )
        self.tree_core = create_tree_core(
            name=self._tree_core_backend,
            params=tree_params,
            components=self.components,
        )
        logger.info("Radix cache tree core: %s", self._tree_core_backend)
        # Components execute boundary actions through the tree core.
        for component in self.components.values():
            component.tree_core = self.tree_core

        if (
            page_interleave_shard_size(params.token_to_kv_pool_allocator) > 1
            and not self.tree_core.supports_rotation_base
        ):
            # A core that does not model rotation_base would never decline a
            # cross-base graft, and the resulting cached path's page owners are
            # not one cyclic run: later readers take a negative allgather pad or
            # silently read another rank's scratch rows. Fail at construction
            # rather than corrupt reads at serve time.
            raise ValueError(
                "logical-page KV sharding requires a tree core that tracks "
                "rotation bases; "
                f"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND={self._tree_core_backend!r} "
                "does not."
            )
        if self.evicts_by_joint_lru and not self.tree_core.supports_joint_eviction:
            # Fail at construction rather than at the first joint eviction,
            # under memory pressure.
            raise ValueError(
                "--radix-eviction-policy joint_lru requires a tree core with the "
                "joint Full/SWA eviction walk; "
                f"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND={self._tree_core_backend!r} "
                "has none."
            )

        # Session ref tracking (--enable-session-radix-cache).
        self.session_refs = UnifiedSessionRefTracker(
            components=self._components_tuple,
            tree_core=self.tree_core,
            enable_session_radix_cache=self.enable_session_radix_cache,
        )

        self.sidecar_pool_specs: list[SidecarPoolSpec] = []

        # Always on; the try_* entries short-circuit on non-streaming reqs.
        self.session = StreamingSession(self)

        self.tp_group = params.tp_cache_group
        self.attn_cp_group = params.attn_cp_cache_group
        self.attn_tp_group = params.attn_tp_cache_group
        self.pp_group = params.pp_cache_group
        self.tp_world_size = (
            1
            if self.tp_group is None
            else torch.distributed.get_world_size(group=self.tp_group)
        )
        self.pp_rank = params.pp_rank
        self.pp_size = params.pp_size
        self.work_list: list[torch.distributed.Work] = []
        # Set by the PP prefill scheduler: ready counts ride its request relay.
        # PP0 queues its reduced counts in pp_counts_out; later stages take them
        # from pp_counts_in and forward them through pp_counts_out.
        self.pp_counts_piggyback = False
        self.pp_counts_in: deque[list[int]] = deque()
        self.pp_counts_out: list[list[int]] = []
        # Set by the PP prefill scheduler: PP0's prefetch stop verdicts ride its
        # request relay; later stages take them in order from pp_verdicts_in.
        self.prefetch_verdict_relay = False
        self.pp_verdicts_in: deque[int] = deque()
        self.pp_verdicts_out: list[int] = []
        self.prefetch_pp0_miss_shortcut = envs.SGLANG_PREFETCH_PP0_MISS_SHORTCUT.get()
        self._prefetch_timing = prefetch_timing(self.pp_rank)

        # HiCache D↔H defaults (overridden by init_hicache)
        self.cache_controller: Optional[HybridCacheController] = None
        self.host_pool_group = None  # set by attach_hybrid_pool_to_unified_cache
        # Host backups of restores whose host-to-device copies may still be in
        # flight, each with its copy's finish event; their host slots are
        # returned once the copy has finished.
        self._pending_restore_backups: list[tuple[object, RetractionBackup]] = []
        # Owns the storage backend lifecycle; built by init_hicache.
        self._storage_attachment: Optional[StorageAttachment] = None
        self.linker: Optional[UnifiedCacheLinkerWrapper] = None
        self.prefetch_stop_policy = "best_effort"
        self.prefetch_threshold = 256
        self.prefetch_timeout_base = 1.0
        self.prefetch_timeout_per_page = 0.25
        self.hicache_storage_pass_prefix_keys = False
        # Buffer-only host memory mode (host RAM as transient GPU↔storage
        # staging, not an L2 tier); resolved in init_hicache, which also
        # constructs the pipeline collaborator (None = cache mode).
        self.host_memory_mode = "cache"
        self.buffer_pipeline: Optional[BufferModePipeline] = None
        # Session of the insert whose actions are being applied (see ``insert``).
        self.insert_session_id: Optional[str] = None
        # Write-side dedupe: beliefs about what storage already holds, so
        # re-inserts of hot prefixes skip the redundant backup.
        self.storage_existence_cache = StorageExistenceCache()
        # Cumulative prefetch-outcome counters, exported through the
        # log_storage_metrics flow.
        self._prefetch_outcome_stats: dict[str, float] = {
            "attempts": 0,
            "issued": 0,
            "issued_assumed_stored": 0,
            "declined_too_short": 0,
            "declined_rate_limited": 0,
            "declined_anchor_lost": 0,
            "declined_device_covered": 0,
            "declined_host_oversize": 0,
            "declined_unservable_prefix": 0,
            "revoked_insufficient": 0,
            "revoked_full_miss": 0,
            "l3_demand_requests": 0,
            "l3_miss_tokens": 0,
            "l1l2_miss_tokens": 0,
        }
        # Log-only L3 lever counters (belief TTL, prefetch threshold), per query-length
        # band: [issued, fetched, loaded tokens, latency ms sum, max, <10/<50/<200/<1000/>=1000 ms].
        self._lever_bands = {b: [0] * 10 for b in ("lt2k", "2k-4k", "4k-8k", "ge8k")}
        self._lever_query_rate_limited = 0
        # Exclusive L2->L3 tiering: storage is written from the coldest host pages ahead
        # of eviction, not at L2 admission. Resolved in init_hicache.
        self._l3_write_on_host_evict = False
        self._l3_evict_write_reserve_fraction = 0.0
        # op id -> tokens of write-behind backups not yet acked; they count as
        # covered reserve so a slow ack does not re-issue deeper into the tail.
        self._write_behind_inflight: dict[int, int] = {}
        # Step counter (not wall clock: the walk must run on every rank in the
        # same steps to keep backup issue order identical).
        self._write_behind_step = 0
        # Prefill batches seen (ready_to_load_host_cache): the existence-belief clock.
        self._belief_batch = 0
        # Tail tokens the last walk found already in storage; they count as
        # covered until host eviction consumes them, so a steady state with a
        # fully tiered tail does not re-walk the heap every step.
        self._write_behind_clean_tokens = 0
        self._l3_tier_stats: dict[str, int] = {
            "wb_walks": 0,
            "wb_issued_tokens": 0,
            "wb_clean_tokens": 0,
            "wb_unbacked_tokens": 0,
        }

        self.reset()
        logger.info(
            f"Init Unified Radix Cache. Components: {self.tree_components}. "
            f"Tree Core: {type(self.tree_core).__name__}"
        )

    def _all_reduce_attn_groups(self, tensor: torch.Tensor, op):
        reduced = False
        for group in (self.attn_cp_group, self.attn_tp_group):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                torch.distributed.all_reduce(tensor, op=op, group=group)
                reduced = True
        if not reduced and self.tp_world_size > 1:
            torch.distributed.all_reduce(tensor, op=op, group=self.tp_group)

    def _drain_async_work(self):
        """
        Block until all outstanding async sends are consumed, then clear.

        Called at the start of each event round, so work_list holds the sends
        accumulated since the last round. This bounds it and applies
        backpressure when a downstream PP rank lags. Scheduler thread only.
        """
        for work in self.work_list:
            work.wait()
        self.work_list.clear()

    def _all_reduce(self, data: torch.Tensor, tp_reduce_op: torch.distributed.ReduceOp, fold=None):
        """
        Synchronize data across all TP and PP ranks.

        In particular, "tp_reduce_op" is performed on all TP ranks of the first PP rank,
        and then the result is propagated to all following PP ranks.

        Must be called in the scheduler thread.
        """
        if self.pp_rank == 0:
            self._all_reduce_attn_groups(data, tp_reduce_op)
        self._pp_sync(data, fold)

    def agree_on_all_ranks(self, flags: list[bool]) -> list[bool]:
        """AND of per-rank flags with the same reduction as the drained counts
        (TP on PP0, then propagated along PP), so every rank decides alike."""
        data = torch.tensor(flags, dtype=torch.int)
        self._all_reduce(data, torch.distributed.ReduceOp.MIN)
        return [bool(flag) for flag in data.tolist()]

    def _pp_sync(self, data: torch.Tensor, fold=None) -> None:
        """
        Synchronize data across the PP pipeline, where PPn (n>0) will receive PP0's data.
        fold (lagged drain) edits the received data in place before it is forwarded.
        """
        if self.pp_size <= 1 or self.pp_group is None:
            return
        if self.pp_rank > 0:
            torch.distributed.recv(
                data,
                group_src=self.pp_rank - 1,
                group=self.pp_group,
                tag=P2PTag.HICACHE_PP_SYNC,
            )
            if fold is not None:
                fold(data)
        if self.pp_rank + 1 < self.pp_size:
            copy_of_data = data.clone()
            send_work = torch.distributed.isend(
                copy_of_data,
                group_dst=self.pp_rank + 1,
                group=self.pp_group,
                tag=P2PTag.HICACHE_PP_SYNC,
            )
            self.work_list.append(send_work)

    def init_cache_linker(self, cache_linker: UnifiedCacheLinker) -> None:
        """Attach an external KV store directly to the device pools."""
        if cache_linker.load_mode == "prefetch":
            memory = get_memory()
            self.prefetch_stop_policy = cache_linker.prefetch_policy
            config = memory.unified_cache_external_linker_config
            (
                _,
                _,
                self.prefetch_timeout_base,
                timeout_per_ki_token,
                _,
            ) = HybridCacheController.parse_storage_backend_extra_config(
                json.dumps(config)
                if config is not None
                else memory.hicache_storage_backend_extra_config
            )
            self.prefetch_timeout_per_page = (
                self.page_size / 1024 * timeout_per_ki_token
            )
        self.linker = UnifiedCacheLinkerWrapper(self, cache_linker)
        self.external_linker_recomputes_failed_loads = cache_linker.recomputes_failed_loads
        if self._configure_void_recompute is not None:
            self._configure_void_recompute(self.external_linker_recomputes_failed_loads)

    def reset(self) -> None:
        if self.linker is not None:
            self.linker.reset()
        self._reset_full()

    def _reset_full(self) -> None:
        """Full reset: destroy entire tree and all state."""
        # In-flight restores still read their host slots; finish them first.
        self._discard_restore_backups()
        if self._pp_lag is not None:
            self._pp_lag.request_reset()
        if self._async_wb_ack:
            self._drain_deferred_wb_acks()
        self.tree_core.reset()
        self.session_refs.reset()

        # Reset Controller.
        self.session.slots.clear()
        self.ongoing_write_through: dict[int, _OngoingWriteThrough] = {}
        self.ongoing_load_back: dict[
            int, _OngoingLoadBack | list[_OngoingLoadBack]
        ] = {}
        self.enable_storage = False
        self.prefetch_loaded_tokens_by_reqid: dict[CacheRequestHandle, int] = {}
        self.prefetch_loaded_storage_start_by_reqid: dict[CacheRequestHandle, int] = {}
        self.ongoing_prefetch: dict[CacheRequestHandle, _OngoingPrefetch] = {}
        self._storage_prefetch_wait: dict[CacheRequestHandle, _StoragePrefetchWait] = {}
        # Rank-agreed L3-hit tokens not yet resolved as usable or unfulfilled.
        # Cache-mode entries survive L3->L2 until H2D succeeds or admission
        # fails; buffer-mode entries survive staging until the H2D ack.
        self._storage_prefetch_hit_remaining_by_reqid: dict[
            CacheRequestHandle, int
        ] = {}
        self.storage_prefetch_retries = StoragePrefetchRetries()
        self.ongoing_backup: dict[int, tuple[NodeId, DecLockRefParams]] = {}
        if self._storage_write_back is not None:
            self._storage_write_back.reset()
        self._write_behind_inflight.clear()
        self._write_behind_clean_tokens = 0
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.reset()
            # The dropped writes' content no longer reaches a storage ack.
            self.storage_existence_cache.clear_inflight()

        if self.cache_controller is not None:
            self.cache_controller.reset()
            self.cache_controller.mem_pool_host.clear()
            self.enable_storage = self.cache_controller.enable_storage

        self.tree_core.kv_events.record_all_cleared()

    def init_hicache(self, server_args: ServerArgs, params: CacheInitParams) -> None:
        """Initialize HiCache infrastructure."""
        self.host_memory_mode = get_memory().hicache_host_memory_mode
        if self.host_memory_mode == "buffer_only":
            supported = {
                ComponentType.FULL,
                ComponentType.SWA,
                ComponentType.AUXILIARY_SWA,
                ComponentType.MAMBA,
            }
            if not set(self.tree_components) <= supported:
                raise ValueError(
                    "--hicache-host-memory-mode buffer_only supports only "
                    "FULL/SWA/AUXILIARY_SWA/MAMBA unified trees; got components "
                    f"{sorted(ct.name for ct in self.tree_components)}."
                )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            attach_hybrid_pool_to_unified_cache,
        )

        self.load_cache_event = threading.Event()
        self.sidecar_pool_specs.clear()
        self.extra_metric_labels = get_observability().extra_metric_labels
        self._storage_attachment = StorageAttachment(self)

        # Parse storage config once, share with assembler and tree
        storage_backend = get_memory().hicache_storage_backend
        storage_extra_config = None
        storage_prefetch_threshold = 256
        prefetch_timeout_base = 1.0
        prefetch_timeout_per_ki_token = 0.25
        hicache_storage_pass_prefix_keys = False
        if storage_backend is not None:
            (
                storage_extra_config,
                storage_prefetch_threshold,
                prefetch_timeout_base,
                prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys,
            ) = HybridCacheController.parse_storage_backend_extra_config(
                get_memory().hicache_storage_backend_extra_config
            )
            if server_args.file_storage_path:
                storage_extra_config = dict(storage_extra_config or {})
                storage_extra_config.setdefault(
                    "file_storage_path", server_args.file_storage_path
                )
        storage_prefetch_threshold = (
            self._storage_attachment.resolve_prefetch_threshold(
                storage_prefetch_threshold
            )
        )

        attach_hybrid_pool_to_unified_cache(
            self,
            params,
            server_args,
            load_cache_event=self.load_cache_event,
            storage_backend=storage_backend,
            storage_extra_config=storage_extra_config,
            storage_prefetch_threshold=storage_prefetch_threshold,
        )
        # Tag HiCache enablement on the TreeCore.
        if self.cache_controller is not None:
            self.tree_core.set_hicache_enabled()
            if self.supports_swa():
                swa = self.component_of(TREE_WINDOW)
                self.tree_core.has_swa_host_pool = swa._swa_kv_pool_host is not None

        self._l3_write_on_host_evict = bool(
            envs.SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT.get()
            and self.cache_controller is not None
            and self.cache_controller.enable_storage
        )
        if self._l3_write_on_host_evict:
            if self.host_memory_mode == "buffer_only":
                raise ValueError(
                    "SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT needs a host cache tier; "
                    "it does not apply to --hicache-host-memory-mode buffer_only"
                )
            if self._tree_core_backend != "python":
                raise ValueError(
                    "SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT requires "
                    "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python"
                )
            self._l3_evict_write_reserve_fraction = (
                envs.SGLANG_HICACHE_L3_EVICT_WRITE_RESERVE_FRACTION.get()
            )
            logger.info(
                "HiCache L3 write-on-host-evict enabled: reserve fraction %.3f "
                "of host pool (%d tokens)",
                self._l3_evict_write_reserve_fraction,
                int(
                    self._l3_evict_write_reserve_fraction
                    * self.cache_controller.mem_pool_host.size
                ),
            )
            self._l3_tier_final = WriteOnHostEvictFinalStats.register(self)

        if self.host_memory_mode == "buffer_only":
            self.tree_core.set_host_memory_buffer_only()
            swa = self.component_of(TREE_WINDOW)
            auxiliary_swa = self.components.get(ComponentType.AUXILIARY_SWA)
            validate_buffer_only_stack(
                sidecar_pool_specs=self.sidecar_pool_specs,
                host_pool_group=self.host_pool_group,
                swa_component=swa,
                auxiliary_swa_component=auxiliary_swa,
                storage_prefetch_threshold=storage_prefetch_threshold,
            )
            self.buffer_pipeline = self.component_of(TREE_TOKEN).create_buffer_pipeline(
                max_context_len=get_model().context_length or 0,
                swa_component=swa,
                auxiliary_swa_component=auxiliary_swa,
                # Leak backstop only: the queue is charged once per unique node
                # span across pools; a cap binding on live content would
                # drop-newest and punch storage holes.
                write_backlog_cap=2 * self.token_to_kv_pool_allocator.size_full,
            )
        # State initialization
        if self.buffer_pipeline is not None:
            self.cache_controller.host_write_staged_tokens_fn = lambda: (
                self.buffer_pipeline.write_staged_tokens_
            )
            # Pools a component's backups stage through besides the stock
            # ones (an entry may alias the anchor's host pool).
            for component in self.components.values():
                for entry in component.buffer_mode_host_pool_entries(
                    self.host_pool_group
                ):
                    self.cache_controller.register_host_pool_entry(entry)
        self.write_through_threshold = (
            1 if get_memory().hicache_write_policy == "write_through" else 2
        )
        self.is_write_back = (
            self.cache_controller is not None
            and self.cache_controller.write_policy == "write_back"
        )
        self._storage_write_back = StorageWriteBack.create(self)
        # Pre-seed the logical dropped-tokens series.
        if self.metrics_collector is not None and self.cache_controller is not None:
            reasons = ["host_pressure"]
            if self._tracks_write_through_unbacked_evictions():
                reasons.append("write_through_unbacked_eviction")
            for reason in reasons:
                self.metrics_collector.increment_dropped_tokens(
                    num_tokens=0,
                    reason=reason,
                    pool=PoolName.KV.value,
                )
        self.load_back_threshold = 10
        self.prefetch_stop_policy = get_memory().hicache_storage_prefetch_policy

        # Runtime attach/detach of the L3 backend (startup, admin API, atexit).
        atexit.register(self.shutdown)

        if storage_backend is not None:
            self._storage_attachment.apply_runtime_config(
                storage_backend=storage_backend,
                prefetch_threshold=storage_prefetch_threshold,
                prefetch_timeout_base=prefetch_timeout_base,
                prefetch_timeout_per_ki_token=prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys=hicache_storage_pass_prefix_keys,
                enable_storage=self.cache_controller.enable_storage,
                enable_storage_metrics=self._enable_metrics_flag,
                extra_metric_labels=self.extra_metric_labels,
            )

    def register_sidecar_pool(
        self, spec: SidecarPoolSpec, entry: Optional[PoolEntry] = None
    ) -> None:
        if entry is not None:
            if self.cache_controller is None:
                raise RuntimeError("HiCache controller is not attached.")
            self.cache_controller.register_host_pool_entry(entry)
        self.sidecar_pool_specs.append(spec)

    def release_host_resources(self) -> None:
        if self.linker is not None:
            self.linker.close()
        if self.host_pool_group is not None:
            self.host_pool_group.destroy()

    @rank_consensus(
        same_params=["params"],
        same_results=["result.full_kv_hit_length", "result.swa_host_hit_length"],
    )
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        result = self.session.try_match_prefix(params)
        if result is not None:
            return result
        return self._match_tree(params)

    def _match_tree(self, params: MatchPrefixParams) -> MatchResult:
        if self.disable:
            return self.tree_core.empty_match_result
        result = self.tree_core.match_prefix(params)
        # Apply the walk's actions (e.g. a pending write-through relocation on
        # a split) before the finalizers, which can evict or raise.
        self._apply_cache_actions(result.cache_actions)
        return self._finalize_match_result(params, result)

    def _finalize_match_result(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        for component in self._components_tuple:
            result = component.finalize_match_result_in_cache(params, result)
        # Finalizers must not emit actions; the walk's were applied above.
        assert not result.cache_actions
        # PD decode has no linker load-back path, so it only offloads.
        if (
            self.linker is not None
            and params.req is not None
            and get_disagg().disaggregation_mode != "decode"
        ):
            result = self.linker.match(params.key, params.req, result)
        return result

    def _linker_offload_skip_prefix(self, req: Req, token_ids):
        # Skip uploads delegated to another writer (e.g. PD prefill), keeping local tree inserts.
        # Convert the request's raw-token skip boundary to page-aligned radix-key units.
        if self.linker is None:
            return nullcontext()
        skip_key = RadixKey(
            token_ids[: req.linker_offload_skip_prefix_len],
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        ).page_aligned(self.page_size)
        return self.linker.skip_offload_prefix(len(skip_key))

    def supports_fast_match_prefix(self) -> bool:
        return self.tree_core.supports_fast_match_prefix()

    def touch_prefix(self, key: RadixKey) -> None:
        # Tree walk only; skips match_prefix's session shortcut, finalizers and linker.
        if self.disable:
            return
        result = self.tree_core.match_prefix(MatchPrefixParams(key=key))
        self._apply_cache_actions(result.cache_actions)

    def supports_prefix_sharing(self) -> bool:
        return not self.disable

    @rank_consensus(
        same_params=["len(params.key)"],
        same_results=["result.prefix_len"],
    )
    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)
        # Fail fast on re-entrancy without touching the in-flight walk.
        assert not self.tree_core.has_ongoing_insert(), "re-entrant insert"
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.begin_insert_walk()
        # External linker offloads (BackupKV) issued by this insert carry its session.
        self.insert_session_id = params.session_id
        # Pump the resumable insert, applying each step's actions at its barrier.
        try:
            step = self.tree_core.begin_insert(params)
            while True:
                self._apply_cache_actions(step.actions)
                if step.result is not None:
                    # Walk actions flow through the steps; the result is action-free.
                    assert not step.result.cache_actions
                    return step.result
                step = self.tree_core.resume_insert()
        finally:
            # Drain still-pending actions so frees reach the allocator on abort.
            try:
                self._apply_cache_actions(self.tree_core.end_insert())
            finally:
                self.insert_session_id = None
            if self.buffer_pipeline is not None:
                self.buffer_pipeline.end_insert_walk()

    @rank_consensus(same_params=True, same_results=True)
    def evict(self, params: EvictParams) -> EvictResult:
        return self._evict(params)

    @rank_consensus(
        same_params=["params", "allocation_reclaim_satisfied is not None"],
        same_results=True,
    )
    def evict_for_alloc(
        self,
        params: EvictParams,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> EvictResult:
        """Evict using component shortfalls or cumulative joint-reclaim quotas.

        Without ``allocation_reclaim_satisfied``, ``params`` contains component
        shortfalls. These become availability targets, allowing collateral frees
        to satisfy an allocation before its requested eviction count is reached.

        With ``allocation_reclaim_satisfied``, ``params`` instead contains
        cumulative reclaim quotas and component-local targets are bypassed.
        The pure predicate may stop the walk before those quotas are reached;
        the allocator must prepare and recheck actual capacity after the walk.
        """
        if self.disable:
            return EvictResult()
        if allocation_reclaim_satisfied is not None:
            return self._evict(
                params, allocation_reclaim_satisfied=allocation_reclaim_satisfied
            )

        request_by_type = self._evict_request_by_type(params)
        available_size_targets = {
            ct: (ct, self._component_available_size(ct) + request_cnt)
            for ct, request_cnt in request_by_type.items()
            if request_cnt > 0
        }
        allocator = self.token_to_kv_pool_allocator
        mamba_full_donor = allocator.mamba_full_cache_donor()
        mamba_target = available_size_targets.get(self.slot_id(TREE_STATE))
        initial_params = params
        if mamba_target is not None and mamba_full_donor is not None:
            # Full KV can supply bytes but cannot recycle Mamba virtual IDs.
            mamba_id_shortfall = max(
                0,
                mamba_target[1]
                - self.token_to_kv_pool_allocator.state_slots.available_size(),
            )
            initial_params = EvictParams(
                num_tokens=params.num_tokens,
                swa_num_tokens=params.swa_num_tokens,
                mamba_num=mamba_id_shortfall,
            )
        result = self._evict(initial_params, available_size_targets)

        if mamba_target is not None and mamba_full_donor is not None:
            mamba_full_donor.prepare_mamba_allocation(mamba_target[1])
            mamba_free_ids = (
                self.token_to_kv_pool_allocator.state_slots.available_size()
            )
            mamba_capacity = self._component_available_size(self.slot_id(TREE_STATE))

            if mamba_free_ids >= mamba_target[1] and mamba_capacity < mamba_target[1]:
                full_evictable = self.full_evictable_size()
                if full_evictable > 0:
                    donor_result = self._evict(
                        EvictParams(num_tokens=full_evictable),
                        {self.slot_id(TREE_TOKEN): mamba_target},
                    )
                    result.num_tokens_evicted += donor_result.num_tokens_evicted
                    result.swa_num_tokens_evicted += donor_result.swa_num_tokens_evicted
                    result.mamba_num_evicted += donor_result.mamba_num_evicted

                # Preserve Mamba-victim recovery if Full cannot fund the target.
                if (
                    self._component_available_size(self.slot_id(TREE_STATE))
                    < mamba_target[1]
                ):
                    mamba_evictable = self.mamba_evictable_size()
                    if mamba_evictable > 0:
                        fallback_result = self._evict(
                            EvictParams(mamba_num=mamba_evictable),
                            {self.slot_id(TREE_STATE): mamba_target},
                        )
                        result.num_tokens_evicted += fallback_result.num_tokens_evicted
                        result.swa_num_tokens_evicted += (
                            fallback_result.swa_num_tokens_evicted
                        )
                        result.mamba_num_evicted += fallback_result.mamba_num_evicted

        return result

    @staticmethod
    def _evict_request_by_type(params: EvictParams) -> dict[ComponentType, int]:
        return {
            ComponentType.FULL: params.num_tokens,
            ComponentType.SWA: params.swa_num_tokens,
            ComponentType.AUXILIARY_SWA: params.auxiliary_swa_num_tokens,
            ComponentType.MAMBA: params.mamba_num,
            ComponentType.C128: 0,
        }

    def _component_available_size(self, component_type: ComponentType) -> int:
        """Return capacity usable by the component's next allocation.

        Shared allocators expose schedulable capacity, which includes peer holes
        that an urgent allocator flush can reclaim without further eviction.
        """
        if component_type == self.slot_id(TREE_TOKEN):
            if self.supports_swa():
                return self.token_to_kv_pool_allocator.full_available_size()
            return self.token_to_kv_pool_allocator.available_size()
        if component_type == self.slot_id(TREE_WINDOW):
            return self.token_to_kv_pool_allocator.swa_available_size()
        if component_type == self.slot_id(TREE_STATE):
            return (
                self.token_to_kv_pool_allocator.state_slots.schedulable_available_size()
            )
        if component_type == ComponentType.AUXILIARY_SWA:
            storage, sub_pool = self.components[component_type].storage_and_sub_pool()
            return storage.device_room(sub_pool)
        raise ValueError(f"Unsupported cache component: {component_type}")

    def _evict(
        self,
        params: EvictParams,
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ] = None,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> EvictResult:
        if self.disable:
            return EvictResult()
        start_time = time.perf_counter()
        tracker = {ct: 0 for ct in self.tree_components}

        if self._wb_relaxed and self._wb_evict_relaxed_fence():
            self._flush_queued_writes_fenced()
        if (
            available_size_targets is None
            and self.evicts_by_joint_lru
            and self.token_to_kv_pool_allocator.compaction_can_run()
        ):
            self._evict_by_joint_lru(
                params,
                tracker,
                allocation_reclaim_satisfied=allocation_reclaim_satisfied,
            )
        else:
            request_by_type = self._evict_request_by_type(params)
            self._evict_components(
                request_by_type,
                tracker,
                available_size_targets=available_size_targets,
                allocation_reclaim_satisfied=allocation_reclaim_satisfied,
            )

        if (
            self.cache_controller is not None
            and self.cache_controller.write_policy == "write_back"
        ):
            self.writing_check(write_back=True)

        # Report full-layer tokens only
        self.update_eviction_metrics(tracker[BASE_COMPONENT_TYPE], start_time)
        return EvictResult(
            num_tokens_evicted=tracker[BASE_COMPONENT_TYPE],
            swa_num_tokens_evicted=tracker.get(self.slot_id(TREE_WINDOW), 0),
            mamba_num_evicted=tracker.get(self.slot_id(TREE_STATE), 0),
            auxiliary_swa_num_tokens_evicted=tracker.get(
                ComponentType.AUXILIARY_SWA, 0
            ),
        )

    def _free_values(
        self,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
    ) -> None:
        """Free a tree-side step's returned device and host values right away."""
        # Both drains must run even if one raises.
        try:
            self._drain_device_frees(device_frees)
        finally:
            self._drain_host_frees(host_frees)

    def _apply_eviction_result(self, result: BaseEvictionResult) -> None:
        """Drain a tree step before the next allocator-dependent decision."""
        try:
            self._free_values(result.device_frees, result.host_frees)
        finally:
            self._apply_cache_actions(result.cache_actions)

    def _accumulate_tracker(
        self,
        tracker: dict[ComponentType, int],
        delta: dict[ComponentType, int],
    ) -> None:
        """Fold a step result's evicted delta into the running totals."""
        for ct, n in delta.items():
            tracker[ct] += n

    def _evict_device_next_node(
        self, component_type: ComponentType, tracker: dict[ComponentType, int]
    ) -> tuple[Optional[NodeId], bool]:
        """Advance the eviction walk one node, consuming its step result."""
        result = self.tree_core.evict_device_next_node(component_type, tracker)
        if result.mamba_backup_node_id is not None:
            assert component_type == self.slot_id(TREE_STATE) and result.node_id is None
            assert (
                not result.device_frees
                and not result.host_frees
                and not result.tracker
                and not result.cache_actions
            )
            # Reserve a host state slot and wait for the backup acknowledgment
            # before freeing device state. If allocation fails, eviction still
            # proceeds to make room on the device.
            node_id = result.mamba_backup_node_id
            mamba_host_pool = self.host_pool_group.get_pool(PoolName.MAMBA)
            if mamba_host_pool is not None and mamba_host_pool.available_size() < 1:
                self.evict_host(1, self.slot_id(TREE_STATE))
            self.backup_node_for_write_back(node_id)
            result = self.tree_core.finish_mamba_state_eviction(node_id)
        elif result.swa_backup_node_id is not None:
            assert (
                component_type == self.slot_id(TREE_WINDOW) and result.node_id is None
            )
            assert (
                not result.device_frees
                and not result.host_frees
                and not result.tracker
                and not result.cache_actions
            )
            # The backup can cover several unbacked SWA segments. Reserve host
            # space for the whole window before copying it, then resume eviction
            # even if host allocation fails.
            node_id = result.swa_backup_node_id
            needed = result.swa_backup_num_tokens
            swa_host_pool = self.host_pool_group.get_pool(PoolName.SWA)
            if swa_host_pool is not None and swa_host_pool.available_size() < needed:
                self.evict_host(needed, self.slot_id(TREE_WINDOW))
            self.backup_node_for_write_back(node_id)
            result = self.tree_core.finish_swa_state_eviction(node_id)
        self._apply_eviction_result(result)
        if self._tracks_write_through_unbacked_evictions():
            self._record_dropped_tokens(
                result.unbacked_tokens,
                reason="write_through_unbacked_eviction",
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.node_id, result.made_progress

    def _evict_device_leaf(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> Optional[BackupKV]:
        """Evict one device leaf, consuming its step result; returns the
        deferred write-back BackupKV when one must run before the demote."""
        result = self.tree_core.evict_device_leaf(node_id, self.is_write_back)
        self._apply_eviction_result(result)
        if self._tracks_write_through_unbacked_evictions():
            self._record_dropped_tokens(
                result.unbacked_tokens,
                reason="write_through_unbacked_eviction",
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.backup_kv

    def _demote(self, node_id: NodeId, tracker: dict[ComponentType, int]) -> None:
        """Demote a backed-up node, consuming its step result."""
        result = self.tree_core.demote(node_id)
        self._apply_eviction_result(result)
        self._accumulate_tracker(tracker, result.tracker)

    def _drop_subtree_no_host(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> bool:
        """Run the write-back drop fallback, consuming its step result."""
        result = self.tree_core.drop_subtree_no_host(node_id)
        self._apply_eviction_result(result)
        if result.is_dropped:
            self._record_dropped_tokens(
                result.tracker.get(BASE_COMPONENT_TYPE, 0), reason="host_pressure"
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.is_dropped

    def _evict_components(
        self,
        request_by_type: dict[ComponentType, int],
        tracker: dict[ComponentType, int],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ] = None,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> None:
        # Buffer mode: eviction always wins over queued backup intents — a
        # destroyed victim's intent is stale-swept and the content rewrites
        # after its recompute.
        last_mamba_donor_check = 0
        mamba_donor_prepared = False

        def target_reached(component_type: ComponentType) -> bool:
            nonlocal last_mamba_donor_check, mamba_donor_prepared
            if allocation_reclaim_satisfied is not None:
                return allocation_reclaim_satisfied()
            if available_size_targets is None:
                return False
            target = available_size_targets.get(component_type)
            if target is None:
                return False
            target_component, target_size = target
            # A Full-leaf cascade can release Mamba or SWA state directly.
            if self._component_available_size(target_component) >= target_size:
                return True
            if component_type == self.slot_id(
                TREE_TOKEN
            ) and target_component == self.slot_id(TREE_STATE):
                donor = self.token_to_kv_pool_allocator.mamba_full_cache_donor()
                assert donor is not None, "Mamba target requires a Full donor"
                recheck_after = (
                    1
                    if mamba_donor_prepared
                    else donor.full_tokens_before_mamba_recheck(target_size)
                )
                if tracker[component_type] - last_mamba_donor_check < recheck_after:
                    return False
                donor.prepare_mamba_allocation(target_size)
                last_mamba_donor_check = tracker[component_type]
                mamba_donor_prepared = True
            # Schedulable capacity includes donor holes that allocation can compact.
            return self._component_available_size(target_component) >= target_size

        for ct in self.tree_components:
            request_cnt = request_by_type[ct]
            # An allocation-driven FULL request names the allocator's
            # shortfall, not what the walk must free: an allocator can hide
            # headroom behind a clamp (a reserve it refills before raw
            # allocation sees a page again) or page rounding, so freeing
            # exactly the shortfall can leave its target unmet. Such a walk
            # runs to the target; the check after every victim still stops it
            # at the first sufficient one.
            to_target = (
                ct == self.slot_id(TREE_TOKEN)
                and request_cnt > 0
                and available_size_targets is not None
                and ct in available_size_targets
            )
            # A preceding component may have cascade-evicted this component or,
            # on a shared pool, released enough bytes to satisfy its allocation.
            if target_reached(ct) or (not to_target and tracker[ct] >= request_cnt):
                continue
            walk_quota = request_cnt
            if to_target:
                walk_quota = max(
                    request_cnt, tracker[ct] + self.tree_core.full_evictable_size()
                )
            self._evict_device_walk(
                ct,
                walk_quota,
                request_cnt,
                tracker,
                target_reached,
                available_size_targets,
                allocation_reclaim_satisfied,
            )

    def _write_back_batch_tokens(
        self,
        ct: ComponentType,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ],
        allocation_reclaim_satisfied: Optional[Callable[[], bool]],
    ) -> int:
        """Full tokens the walk may leave queued before demoting; 0 (demote
        per victim) when its target is only observable after each demote."""
        if ct != BASE_COMPONENT_TYPE or allocation_reclaim_satisfied is not None:
            return 0
        need = request_cnt - tracker[ct]
        target = (available_size_targets or {}).get(ct)
        if target is not None:
            target_component, target_size = target
            if target_component != ct:
                return 0
            need = min(need, target_size - self._component_available_size(ct))
        return max(need, 0)

    def _evict_device_walk(
        self,
        ct: ComponentType,
        walk_quota: int,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        target_reached: Callable[[ComponentType], bool],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ],
        allocation_reclaim_satisfied: Optional[Callable[[], bool]],
    ) -> None:
        """One device-eviction walk: write-back victims queue their copies and
        demotes, then one wait lands the batch. Queued victims count as
        evicted, so the walk takes the per-victim walk's victims in its order.
        One decision can differ: a queued victim's fresh host copy is not
        host-evictable until its demote, so a later victim's host eviction
        takes another entry."""
        pending: list[NodeId] = []
        pending_tokens = 0

        def batch_need() -> int:
            return self._write_back_batch_tokens(
                ct,
                request_cnt,
                tracker,
                available_size_targets,
                allocation_reclaim_satisfied,
            )

        def demote_queued() -> None:
            nonlocal pending_tokens
            self._demote_backed_up(pending, tracker)
            pending_tokens = 0

        self.tree_core.evict_device_start(ct, walk_quota)
        try:
            while True:
                # Queued victims count as evicted toward the walk's quota.
                tracker[ct] += pending_tokens
                node_id, made_progress = self._evict_device_next_node(ct, tracker)
                tracker[ct] -= pending_tokens
                if node_id is None:
                    if not made_progress:
                        break
                elif pending and self.tree_core.is_backuped(node_id):
                    pending.append(node_id)
                    pending_tokens += self.tree_core.mark_write_back_queued(node_id)
                else:
                    backup_kv = self._evict_device_leaf(node_id, tracker)
                    if backup_kv is not None:
                        written = self._execute_and_commit_kv_backup(
                            backup_kv, write_back=True
                        )
                        if written == 0 and pending:
                            # Make the queued victims host-evictable, as the
                            # per-victim walk would have by now, and retry once.
                            demote_queued()
                            written = self._execute_and_commit_kv_backup(
                                backup_kv, write_back=True
                            )
                        if written > 0:
                            pending.append(node_id)
                            pending_tokens += self.tree_core.mark_write_back_queued(
                                node_id,
                                self.ongoing_write_through[node_id].publish_node_ids,
                            )
                        elif self._drop_subtree_no_host(node_id, tracker):
                            logger.warning(
                                "write_back: KV subtree dropped without backup "
                                "due to host memory pressure, root node %d",
                                node_id,
                            )
                        else:
                            logger.warning(
                                "write_back: backup failed under host memory "
                                "pressure but subtree drop declined (node "
                                "locked); root node %d stays device-resident "
                                "until host space frees",
                                node_id,
                            )
                if pending and pending_tokens >= batch_need():
                    demote_queued()
                if not pending and target_reached(ct):
                    break
        finally:
            try:
                self._demote_backed_up(pending, tracker)
            finally:
                self.tree_core.evict_device_end(ct)

    def _demote_backed_up(
        self, node_ids: list[NodeId], tracker: dict[ComponentType, int]
    ) -> None:
        """Wait once for the queued copies, then demote the nodes in order."""
        if not node_ids:
            return
        if self._async_wb_ack:
            self._defer_eviction_write_acks()
        elif self._wb_relaxed:
            self.writing_check(write_back=True, relaxed_fence=True)
        else:
            self.writing_check(write_back=True)
        for node_id in node_ids:
            self._demote(node_id, tracker)
        node_ids.clear()
        if self._storage_write_back is not None:
            self._storage_write_back.on_demoted()

    def _evict_by_joint_lru(
        self,
        params: EvictParams,
        tracker: dict[ComponentType, int],
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Evict the oldest Full leaves and SWA entries until the freed bytes,
        cascades included, reach the requested quotas' bytes, or until
        ``allocation_reclaim_satisfied`` holds. Compaction can run, so bytes
        freed on either side serve the other side's allocation."""
        allocator = self.token_to_kv_pool_allocator

        def satisfied() -> bool:
            return (
                allocation_reclaim_satisfied is not None
                and allocation_reclaim_satisfied()
            )

        target = allocator.shared_bytes(params.num_tokens, params.swa_num_tokens)
        if target <= 0 or satisfied():
            return
        self.tree_core.start_joint_eviction()
        try:
            while (
                allocator.shared_bytes(
                    tracker[BASE_COMPONENT_TYPE], tracker[ComponentType.SWA]
                )
                < target
                and not satisfied()
            ):
                victim = self.tree_core.next_joint_eviction_victim()
                if victim is None:
                    break
                component_type, node_id = victim
                if component_type == BASE_COMPONENT_TYPE:
                    self._evict_leaf_with_backup(node_id, tracker)
                else:
                    # Joint walks strip SWA without collapsing leaves.
                    leaf_id, _ = self._evict_device_next_node(component_type, tracker)
                    assert leaf_id is None
        finally:
            self.tree_core.end_joint_eviction()

    def _evict_leaf_with_backup(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> None:
        backup_kv = self._evict_device_leaf(node_id, tracker)
        if backup_kv is None:
            return
        written = self._execute_and_commit_kv_backup(backup_kv, write_back=True)
        if written > 0:
            self.writing_check(write_back=True)
            self._demote(node_id, tracker)
        elif self._drop_subtree_no_host(node_id, tracker):
            logger.warning(
                "write_back: KV subtree dropped without backup "
                "due to host memory pressure, root node %d",
                node_id,
            )
        else:
            logger.warning(
                "write_back: backup failed under host memory pressure but "
                "subtree drop declined (node locked); root node %d stays "
                "device-resident until host space frees",
                node_id,
            )

    def _tracks_write_through_unbacked_evictions(self) -> bool:
        return (
            self.host_memory_mode == "cache"
            and self.cache_controller is not None
            and self.cache_controller.write_policy == "write_through"
        )

    def _record_dropped_tokens(self, dropped_tokens: int, reason: str) -> None:
        """Record logical KV tokens irreversibly dropped without a host backup."""
        if self.metrics_collector is None or dropped_tokens <= 0:
            return
        self.metrics_collector.increment_dropped_tokens(
            num_tokens=dropped_tokens,
            reason=reason,
            pool=PoolName.KV.value,
        )

    def inc_lock_ref(
        self, node_id: NodeId, skip_lock_components: Sequence[ComponentType] = ()
    ) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult()
        return self.tree_core.inc_lock_ref(node_id, skip_lock_components)

    def dec_lock_ref(
        self,
        node_id: NodeId,
        params: DecLockRefParams,
        skip_swa: bool = False,
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult()
        return self.tree_core.dec_lock_ref(node_id, params, skip_swa)

    def lock(
        self, node_id: NodeId, skip_lock_components: Sequence[ComponentType] = ()
    ) -> Optional[TreeLock]:
        # A session's virtual node stands for a lock its slot already holds.
        if is_virtual_node(node_id):
            return None
        result = self.inc_lock_ref(node_id, skip_lock_components)
        return TreeLock(node_id, result.to_dec_params())

    def unlock(self, lock: Optional[TreeLock]) -> None:
        if lock is None:
            return
        self.dec_lock_ref(lock.node, lock.receipt, skip_swa=lock.swa_released)

    def release_swa(self, lock: Optional[TreeLock]) -> None:
        """Release the SWA part of ``lock`` early, once."""
        if self.disable or lock is None or lock.swa_released:
            return
        result = self.tree_core.dec_swa_lock_only(lock.node, lock.receipt)
        self._apply_eviction_result(result)
        lock.swa_released = True

    def release_swa_prefix_lock(self, req: Req) -> None:
        """The request's window has moved past its prefix: leave the prefix's
        SWA evictable. A session turn releases its slot's lock, once per session."""
        lock = (self.session.borrowed_slot(req) or req).lock
        if self.supports_auxiliary_swa():
            if self.disable or lock is None:
                return
            for ct, component in self.components.items():
                if not isinstance(component, SWAComponent):
                    continue
                floor = self.swa_retain_floor(req, window=component.sliding_window_size)
                if (
                    req.decode_batch_idx < component.sliding_window_size
                    or (floor is not None and floor < req.kv.cache_protected_len)
                    or ct in lock.receipt.skipped_lock_components
                    or ct not in lock.receipt.component_lock_uuids
                ):
                    continue
                if ct == self.slot_id(TREE_WINDOW):
                    self.release_swa(lock)
                else:
                    result = self.tree_core.dec_window_lock_only(
                        lock.node, ct, lock.receipt
                    )
                    self._apply_eviction_result(result)
                    # The receipt already tracks individually relinquished locks
                    # (including state COW sources). Final unlock skips exactly these.
                    lock.receipt.skipped_lock_components += (ct,)
            return
        if (
            lock is not None
            and lock.receipt.component_lock_uuids.get(self.slot_id(TREE_WINDOW))
            is not None
        ):
            self.release_swa(lock)

    def inc_host_lock_ref(self, node_id: NodeId) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult()
        return self.tree_core.inc_host_lock_ref(node_id)

    def dec_host_lock_ref(
        self, node_id: NodeId, params: DecLockRefParams
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult()
        return self.tree_core.dec_host_lock_ref(node_id, params)

    def maybe_hand_to_session(self, req: Req) -> None:
        self.session.take(req)

    def free_kv_row(self, kv: ReqKvInfo, ranges: list[tuple[int, int]]) -> None:
        # A restore's host-to-device copy may still be writing this row's
        # pages; they must not return to the allocator before it finishes.
        self._finish_restore(kv)
        if self.supports_auxiliary_swa():
            self.kv_storage().free_row(kv, ranges)
        else:
            super().free_kv_row(kv, ranges)

    def claim_kv_row(self, req: Req) -> bool:
        if (
            self.linker is not None
            and self.linker.load_mode == "prefetch"
            and req.finished()
        ):
            self.linker.release_request(req.cache_request_handle)
        # Retraction also enters here: retain its ticket until actual finish.
        if (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_command_group is not None
            and req.finished()
        ):
            self.cache_controller.release_pp_prefetch(req.rid)
        return self.session.try_cache_finished_req(req)

    @rank_consensus(same_params=["req.rid", "checkpointed"])
    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        if checkpointed:
            return
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(req, is_finished=True)

    @rank_consensus(same_params=["req.rid", "up_to"])
    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        if self.session.try_checkpoint(req, up_to=up_to, **kwargs):
            return
        self.checkpoint_into_tree(req, up_to=up_to, **kwargs)

    def checkpoint_into_tree(self, req: Req, *, up_to: int, **kwargs) -> None:
        """Insert ``[cache_protected_len, up_to)`` of the request's record and
        move its tree lock onto the node the insert ended on."""
        # A finished request hands its component state (mamba) to the tree
        # instead of forking it, and the tree frees what the request still held.
        is_finished = req.finished()
        token_ids = req.full_untruncated_fill_ids[:up_to]

        if self.disable:
            if is_finished:
                for comp in self._components_tuple:
                    comp.cleanup_after_caching_req(req, is_finished=True)
            return

        kv_indices_orig = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : len(token_ids)
        ]

        # components prepare insert data + return effective cache_len
        insert_params = InsertParams(
            prev_prefix_len=req.kv.cache_protected_len,
            inserted_len=req.kv.cache_inserted_len,
            priority=req.priority or 0,
            session_id=req.session_id,
            rotation_base=req.kv_rotation_base,
        )
        effective_cache_len = len(token_ids)
        for comp in self._components_tuple:
            cl = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=len(token_ids),
                is_finished=is_finished,
            )
            if cl is not None:
                effective_cache_len = min(effective_cache_len, cl)

        for comp in self._components_tuple:
            effective_cache_len = comp.floor_cache_len(effective_cache_len)

        radix_key = RadixKey(
            token_ids[:effective_cache_len],
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        )

        if (
            not is_finished
            and envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
        ):
            # The frontier lands a page below page_floor(pre_len + 1), which has to
            # be where the insert stops, or the leaf it creates keeps less than a
            # sliding window of live SWA and the match after the insert rejects it.
            # The insert stops at page_floor(len(radix_key)), and a bigram key is
            # one shorter than the tokens it spans, so measure the key.
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)

        if effective_cache_len <= 0:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req, is_finished=is_finished, insert_params=insert_params
                )
            return

        kv_indices = kv_indices_orig[:effective_cache_len]

        radix_key = radix_key.page_aligned(self.page_size)
        page_aligned_len = len(radix_key)
        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)

        insert_params.key = radix_key
        insert_params.value = values
        reuse_existing_mamba = False
        if self._mamba_host_only_checkpoint():
            mamba = self.components.get(ComponentType.MAMBA)
            if mamba is not None:
                reuse_existing_mamba = mamba.materialize_host_only_checkpoint(
                    insert_params, radix_key
                )
        if reuse_existing_mamba:
            insert_params.allow_missing_mamba = True
        try:
            with self._linker_offload_skip_prefix(req, token_ids):
                result = self.insert(insert_params)
        finally:
            if reuse_existing_mamba:
                insert_params.allow_missing_mamba = False

        if result.rotation_tail_declined:
            # Rotation-base discontinuity with the matched chain (pipelined
            # batches raced this request's insert against another chain over
            # the same prefix). Adopting the canonical locs would leave this
            # request's row mixing two rotation runs, which the cyclic-owner
            # gather contract forbids -- keep the request entirely on its own
            # pages: no dedup free, no rebind, no protection change. The insert
            # declined before its walk, so nothing was freed underneath us. The
            # release_kv_cache releases everything past the protected
            # prefix.
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req, is_finished=is_finished, insert_params=insert_params
                )
            return
        req.kv.record_insert(page_aligned_len)

        # Split the leaf at the prompt boundary so eviction can drop the output
        # KV without the prompt. prev_prefix_len keeps the overlapping indices
        # from being freed as duplicates.
        prompt_key = RadixKey(
            req.origin_input_ids,
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        ).page_aligned(self.page_size)
        if (
            len(self._components_tuple) == 1
            and self._components_tuple[0].component_type == BASE_COMPONENT_TYPE
            and 0 < len(prompt_key) < len(radix_key)
        ):
            self.insert(
                replace(
                    insert_params,
                    key=prompt_key,
                    value=values[: len(prompt_key)],
                    prev_prefix_len=len(prompt_key),
                    inserted_len=len(prompt_key),
                    priority=min(
                        insert_params.priority + 1, torch.iinfo(torch.int64).max
                    ),
                )
            )

        # With PD decode radix caching, SWA matching can stop short of the inserted path.
        # Repoint from that path to protect all tree-owned KV.
        new_last_node = result.last_device_node
        new_indices = self.path_device_indices(new_last_node)
        new_prefix_len = result.prefix_len
        assert req.kv.cache_protected_len <= len(new_indices) + self.page_size - 1, (
            f"{req.kv.cache_protected_len=}, {len(new_indices)=}, {page_aligned_len=}"
        )
        assert (
            new_prefix_len <= len(new_indices) and len(new_indices) == page_aligned_len
        ), f"{new_prefix_len=}, {len(new_indices)=}, {page_aligned_len=}"
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )

        self.unlock(req.lock)
        # Opt-in: leave the matched-prefix mamba evictable during decode (it is
        # already COW'd to the request's own slot, never read from this node again).
        # Safe only because any future COW source is the COWing request's own
        # admission-locked last_node (recorded only if still present, locked before
        # the next alloc) -- not this evictable node. A scheduler that matched a
        # whole batch before locking would break that. Off = original full lock.
        req.lock = self.lock(
            new_last_node,
            skip_lock_components=(
                (self.slot_id(TREE_STATE),)
                if envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
                and self.slot_id(TREE_STATE) is not None
                else ()
            ),
        )

        # Update req fields
        req.kv.protect_prefix(len(new_indices))
        req.last_node = new_last_node

        # cleanup
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req,
                is_finished=is_finished,
                insert_result=result,
                insert_params=insert_params,
            )

        if self.enable_session_radix_cache and is_finished:
            from sglang.srt.managers.req_types import FINISH_ABORT

            if not isinstance(req.finished_reason, FINISH_ABORT):
                self.session_refs.register_session_ref(
                    req, leaf=result.last_device_node
                )

    @rank_consensus(same_params=["req.rid"])
    def advance_unpublished_req(self, req: Req) -> None:
        assert not self.supports_mamba()
        token_ids = req.get_fill_ids()
        insert_params = InsertParams(
            prev_prefix_len=req.kv.cache_protected_len,
            priority=req.priority or 0,
            rotation_base=req.kv_rotation_base,
        )
        effective_cache_len = len(token_ids)
        for comp in self._components_tuple:
            cache_len = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=len(token_ids),
                is_finished=False,
            )
            if cache_len is not None:
                effective_cache_len = min(effective_cache_len, cache_len)

        radix_key = RadixKey(
            token_ids[:effective_cache_len],
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        )
        if envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get():
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)

        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=False, insert_params=insert_params
            )

    # ---- Internal Helpers ----

    def _apply_cache_actions(
        self, actions: list[CacheAction | ComponentAction]
    ) -> None:
        # Apply and consume one at a time: a spent list cannot be double-applied.
        actions.reverse()
        try:
            while actions:
                self._apply_cache_action(actions.pop())
        finally:
            actions.reverse()

    def _apply_cache_action(self, action: CacheAction | ComponentAction) -> None:
        # Component actions route to their component class; the rest are
        # cache-owned and handled here by type.
        if isinstance(action, ComponentAction):
            if (
                isinstance(action, UpdatePendingBackupOnNodeSplit)
                and action.ack_id is not None
            ):
                node_ids = [action.new_node_id, action.new_child_node_id]
                self._replace_pending_write_through_node(
                    action.ack_id, action.old_node_id, node_ids
                )
                if self.linker is not None:
                    self.linker.replace_pending_offload_node(
                        action.ack_id, action.old_node_id, node_ids
                    )
            self.components[action.component_type].apply_component_action(action)
        elif isinstance(action, FreeDeviceKV):
            # tree values are page-aligned copies of a kv row: page-exact segments
            storage = self.kv_storage()
            for indices in action.indices:
                storage.free_token_rows(indices)
        elif isinstance(action, FreeDeviceKVFullOnly):
            storage = self.kv_storage()
            for indices in action.indices:
                storage.free_owner_rows(indices)
        elif isinstance(action, BackupKV):
            if self.linker is not None:
                self.linker.offload_nodes(action.node_ids)
            else:
                self._execute_and_commit_kv_backup(action)
        else:
            raise AssertionError(f"unhandled CacheAction: {type(action).__name__}")

    def _drain_device_frees(
        self, device_frees: dict[ComponentType, list[torch.Tensor]]
    ) -> None:
        # Free per component device slots, consuming each entry as it frees.
        for ct in list(device_frees):
            self._apply_cache_action(
                FreeComponentDeviceSlot(device_frees.pop(ct), component_type=ct)
            )

    def _drain_host_frees(
        self, host_frees: dict[ComponentType, list[torch.Tensor]]
    ) -> None:
        # Free per component host-pool slots, consuming each entry as it frees.
        for ct in list(host_frees):
            self.components[ct].free_host_values(host_frees.pop(ct))

    def evict_host(
        self, num_tokens: int, component_type: ComponentType = BASE_COMPONENT_TYPE
    ) -> int:
        """Evict host resources for a specific component to free host pool space."""
        if self._async_wb_ack:
            self._drain_deferred_wb_acks(before=self.cache_controller.launch_seq)
        if self.host_memory_mode == "buffer_only":
            # The tree never holds host values in buffer mode, and staging
            # is operation-owned (freed at each ack): nothing is evictable.
            return 0
        evicted = self._drive_host_eviction(num_tokens, component_type)
        if (
            self._storage_write_back is not None
            and component_type == BASE_COMPONENT_TYPE
        ):
            evicted = self._storage_write_back.evict_host(num_tokens, evicted)
        if self._l3_tier_final is not None and component_type == BASE_COMPONENT_TYPE:
            self._l3_tier_final.host_evicted_tokens += evicted
        return evicted

    def _drive_host_eviction(
        self, num_tokens: int, component_type: ComponentType
    ) -> int:
        result = self.tree_core.drive_host_eviction(component_type, num_tokens)
        self._apply_eviction_result(result)
        evicted = result.tracker.get(component_type, 0)
        if component_type == BASE_COMPONENT_TYPE and self._write_behind_clean_tokens:
            self._write_behind_clean_tokens = max(
                0, self._write_behind_clean_tokens - evicted
            )
        return evicted

    # ---- Decode retraction ----

    def supports_retraction_backup(self) -> bool:
        if self.cache_controller is None or self.host_pool_group is None:
            return False
        if self.supports_mamba():
            return False

        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        if kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
            return (
                self.supports_swa()
                and {
                    PoolName.KV,
                    PoolName.SWA,
                }
                <= self.host_pool_group.entry_map.keys()
            )
        return isinstance(kv_cache, MHATokenToKVPool) and (
            PoolName.KV in self.host_pool_group.entry_map
        )

    def validate_retraction_host_capacity(self) -> None:
        if not self.supports_retraction_backup():
            raise ValueError(
                "--disaggregation-decode-retraction-backup=host_pool requires "
                "an MHA or hybrid-SWA HiCache host stack."
            )

        for spec in self.sidecar_pool_specs:
            source_size = self.host_pool_group.entry_map[
                spec.indices_from_pool
            ].host_pool.logical_size
            sidecar_size = self.host_pool_group.entry_map[
                spec.pool_name
            ].host_pool.logical_size
            if sidecar_size < source_size:
                raise ValueError(
                    "Retraction sidecar host pool is smaller than its index source: "
                    f"pool={spec.pool_name}, host_slots={sidecar_size}, "
                    f"source={spec.indices_from_pool}, source_slots={source_size}."
                )

    @staticmethod
    def _pad_retraction_indices(indices: torch.Tensor, page_size: int) -> torch.Tensor:
        aligned_len = ceil_align(len(indices), page_size)
        if aligned_len == len(indices):
            return indices
        tail = indices[-1] + torch.arange(
            1,
            aligned_len - len(indices) + 1,
            dtype=torch.int64,
            device=indices.device,
        )
        return torch.cat([indices, tail])

    def _retraction_device_transfers(
        self, req: Req
    ) -> tuple[torch.Tensor, list[PoolTransfer]]:
        num_tokens = req.seqlen - 1
        full_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :num_tokens
        ].to(torch.int64)
        full_indices = self._pad_retraction_indices(full_indices, self.page_size)

        component_transfers: dict[ComponentType, list[PoolTransfer]] = {}
        for component in self._components_tuple:
            if component.slot.family != TREE_WINDOW:
                continue
            window_start = max(0, num_tokens - component.slot.window)
            window_start = window_start // self.page_size * self.page_size
            window_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, window_start:num_tokens
            ].to(torch.int64)
            storage, sub_pool = component.storage_and_sub_pool()
            swa_indices = storage.window_ids(sub_pool, window_indices)
            # Checked on the device: a host-side check would wait for the GPU.
            torch._assert_async(
                (swa_indices > 0).all(),
                f"unmapped {component.pool_name} window positions for request {req.rid}",
            )
            component_transfers[component.component_type] = [
                PoolTransfer(
                    name=component.pool_name,
                    device_indices=self._pad_retraction_indices(
                        swa_indices, self.page_size
                    ),
                )
            ]

        kv_transfer = PoolTransfer(name=PoolName.KV, device_indices=full_indices)
        extra_transfers = [
            transfer
            for transfers in component_transfers.values()
            for transfer in transfers
        ]
        sidecar_transfers = self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_HOST,
            kv_transfer,
            component_transfers,
        )
        extra_transfers.extend(sidecar_transfers)
        return full_indices, extra_transfers

    def _reclaim_retraction_host(self, num_tokens: int) -> int:
        if self.disable:
            return 0
        return self.evict_host(num_tokens)

    def _discard_restore_backups(self) -> None:
        """Wait for every pending restore copy and return its host slots."""
        for finish_event, backup in self._pending_restore_backups:
            finish_event.synchronize()
            self.discard_kv_cache_backup(backup)
        self._pending_restore_backups = []

    def _finish_restore(self, kv: ReqKvInfo) -> None:
        """Wait for the copy restoring ``kv``'s row, if any, and return its host
        slots. Host capacity changes only here and when the cache is reset, at
        points every rank reaches alike, never when one rank's copy happens to
        finish."""
        event = kv.restore_done_event
        if event is None:
            return
        event.synchronize()
        kv.restore_done_event = None
        for i, (finish_event, backup) in enumerate(self._pending_restore_backups):
            if finish_event is event:
                del self._pending_restore_backups[i]
                self.discard_kv_cache_backup(backup)
                return

    def backup_kv_cache(self, req: Req) -> Optional[RetractionBackup]:
        """Back up device KV to the host pool; None when it cannot fit after reclaim."""
        assert req.seqlen > 1

        device_indices, extra_transfers = self._retraction_device_transfers(req)
        allocation = self.cache_controller.allocate_host_transfers(
            device_indices,
            extra_transfers or None,
            reclaim=self._reclaim_retraction_host,
        )
        if allocation is None:
            return None
        host_indices, resolved = allocation

        backup = RetractionBackup(
            host_indices=host_indices,
            pool_transfers=[replace(x, device_indices=None) for x in resolved or []]
            or None,
        )
        operation = CacheOperation(
            host_indices,
            device_indices,
            node_id=-1,
            pool_transfers=resolved,
        )
        try:
            write_host, write_device, write_pools = (
                self.cache_controller._move_write_operation(operation)
            )
            completion = self.cache_controller.l2_transfer_engine.submit_device_to_host(
                self.cache_controller._l2_transfers(
                    write_host, write_device, write_pools
                )
            )
            completion.finish_event.synchronize()
        except Exception:
            self.discard_kv_cache_backup(backup)
            raise
        return backup

    def restore_kv_cache(self, req: Req, backup: RetractionBackup) -> None:
        self.start_restore_kv_cache(req, backup)
        # Order later work on this stream after the copy instead of blocking
        # the scheduler on it: the forward is ordered behind this stream.
        device_module.current_stream().wait_event(req.kv.restore_done_event)

    def start_restore_kv_cache(self, req: Req, backup: RetractionBackup) -> None:
        """Start copying ``backup`` into ``req``'s row without ordering later
        work after the copy; the row may be read once ``req.kv.restore_done_event``
        has completed. Page moves and frees wait for the copy as for a HiCache
        load; the host slots stay reserved until finish_restore_kv_cache, or
        freeing the row (free_kv_row), returns them after the copy."""
        device_indices, current_transfers = self._retraction_device_transfers(req)
        assert len(backup.host_indices) == len(device_indices), (
            f"Host backup has {len(backup.host_indices)} slots, but restore has "
            f"{len(device_indices)}"
        )

        current_by_name = {transfer.name: transfer for transfer in current_transfers}
        saved_by_name = {
            transfer.name: transfer for transfer in backup.pool_transfers or []
        }
        assert current_by_name.keys() == saved_by_name.keys(), (
            f"Host backup pools {set(saved_by_name)} do not match restore pools "
            f"{set(current_by_name)}"
        )
        restored_transfers = [
            replace(
                saved,
                device_indices=current_by_name[name].device_indices,
            )
            for name, saved in saved_by_name.items()
        ]
        resolved = self.cache_controller._resolve_device_transfers(
            restored_transfers or None,
            kv_device_indices=device_indices,
            kv_host_indices=backup.host_indices,
        )
        assert resolved is not None or not restored_transfers

        operation = CacheOperation(
            backup.host_indices,
            device_indices,
            node_id=-1,
            pool_transfers=resolved,
        )
        load_host, load_device, load_pools = self.cache_controller._move_op_indices(
            operation
        )
        self.cache_controller._wait_wb_done_h2d()
        completion = self.cache_controller.l2_transfer_engine.submit_host_to_device(
            self.cache_controller._l2_load_transfers(
                load_host, load_device, load_pools
            ),
            transfer_layer_id_max=self.cache_controller.transfer_layer_id_max,
        )
        self.token_to_kv_pool_allocator.set_hicache_transfer_done_event(
            (id(self), "restore"), completion.finish_event
        )
        req.kv.restore_done_event = completion.finish_event
        self._pending_restore_backups.append((completion.finish_event, backup))

    def finish_restore_kv_cache(self, req: Req) -> None:
        """Return the host slots of ``req``'s restore once its copy has finished."""
        self._finish_restore(req.kv)

    def discard_kv_cache_backup(self, backup: RetractionBackup) -> None:
        self.host_pool_group.free(backup.host_indices)
        self.host_pool_group.release_transfers(backup.pool_transfers)

    # ---- HiCache: Backup / LoadBack ----

    def backup_node_for_write_back(self, node_id: NodeId) -> bool:
        """Synchronously back up one node (Full KV plus any unbacked component
        state) and drain the ack -- the deferred-demote shape the eviction
        loop runs for leaves, reusable by component evictors ahead of an
        internal-state tombstone. Returns True once the backup is committed.
        """
        # An auxiliary backup may already cover this node under another ack.
        # Finish it before building a new transfer and claiming ack ownership.
        if self.ongoing_write_through:
            self.writing_check(write_back=True)
        written = self._execute_and_commit_kv_backup(
            BackupKV(node_ids=[node_id]), write_back=True
        )
        if written == 0:
            return False
        self.writing_check(write_back=True)
        return True

    def buffer_backup_pending(self, node_id: NodeId) -> bool:
        """Whether a buffer-mode write of ``node_id`` is queued, staged or
        awaiting its storage ack (see ``BufferModePipeline.backup_pending``)."""
        return self.buffer_pipeline is not None and self.buffer_pipeline.backup_pending(
            node_id
        )

    def request_buffer_backup(self, node_id: NodeId) -> None:
        """Queue a buffer-mode backup of ``node_id`` (and its unstored
        ancestors) outside the insert trigger; no-op without buffer storage."""
        if self.buffer_pipeline is None or not self.enable_storage:
            return
        self._execute_and_commit_kv_backup(
            self.tree_core.build_backup_kv_action(node_id)
        )

    def _execute_and_commit_kv_backup(
        self, action: BackupKV, write_back: bool = False
    ) -> int:
        """Run a backup action top-down, stopping at the first failed backup."""
        if self.buffer_pipeline is not None:
            # Buffer mode bypasses the host-backup contiguity below: nothing
            # is ever host-backuped here. Contiguity comes from end-to-end
            # FIFO ordering instead (BackupKV chains are parent-before-child
            # and every pipeline stage drains in order).
            for node_id in action.node_ids:
                self.buffer_pipeline.enqueue_backup_intent(node_id)
            return 0
        written = 0
        for node_id in action.node_ids:
            device_value, comp_xfers = self.tree_core.build_backup_spec(node_id)
            # Overlapping chain actions may revisit nodes with Full KV already
            # backed up. Skip only when no transfer remains.
            if device_value.numel() == 0 and not comp_xfers:
                continue
            sidecar_xfers = self._build_backup_sidecar(device_value, comp_xfers)
            host_indices = self._execute_kv_backup(
                node_id, device_value, comp_xfers, sidecar_xfers
            )
            if host_indices is None:
                return 0
            if PMICRO["on"] and node_id in PMICRO_HOST_REMOVED:
                PMICRO_HOST_REMOVED.discard(node_id)
                PMICRO["rebacked"] += len(host_indices)
            self.tree_core.commit_backup(node_id, host_indices, comp_xfers)
            lock_params = None
            if not write_back:
                lock_params = self.inc_lock_ref(node_id).to_dec_params()
            publish_node_ids = self._backup_publish_node_ids(node_id, comp_xfers)
            self._track_write_through_node(
                node_id, lock_params, publish_node_ids=publish_node_ids
            )
            written = len(host_indices)
        return written

    @staticmethod
    def _backup_publish_node_ids(
        node_id: NodeId, comp_xfers: dict[ComponentType, list[PoolTransfer]]
    ) -> list[NodeId]:
        """The acked node plus every node a component backup transfer covers."""
        publish_node_ids: list[NodeId] = []
        for transfers in comp_xfers.values():
            for transfer in transfers:
                publish_node_ids.extend(transfer.nodes_to_load or ())
        if node_id not in publish_node_ids:
            publish_node_ids.append(node_id)
        return list(dict.fromkeys(publish_node_ids))

    def _build_backup_sidecar(self, device_value, comp_xfers):
        """Gather sidecar transfer spec."""
        kv_xfer = PoolTransfer(name=PoolName.KV, device_indices=device_value)
        return self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_HOST, kv_xfer, comp_xfers
        )

    def _execute_kv_backup(self, node_id, device_value, comp_xfers, sidecar_xfers):
        """Execute Backup action."""
        kv_tokens = len(device_value)
        anchor_entry = self.cache_controller.mem_pool_host.anchor_entry
        if (
            anchor_entry.host_pool.shared_allocation_domain is None
            or anchor_entry.host_evict_fn is None
        ):
            host_avail = self.cache_controller.mem_pool_host.available_size()
            if host_avail < kv_tokens:
                needed = kv_tokens - host_avail
                if self.evict_host(needed) < needed:
                    return None
        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        # Preserve the ordinary controller API when no shard owner is present.
        start_owner = self.tree_core.rotation_phase_of(node_id)
        shard_kwargs = {} if start_owner is None else {"start_owner": start_owner}
        # Defer submission so the next flush can merge pending node backups.
        return self.cache_controller.write(
            device_value,
            node_id=node_id,
            extra_pools=aux_xfers or None,
            flush=False,
            **shard_kwargs,
        )

    def _track_write_through_node(
        self,
        node_id: NodeId,
        lock_params: Optional[DecLockRefParams],
        publish_node_ids: list[NodeId],
    ) -> None:
        publish_node_ids = self.tree_core.mark_write_through_pending(
            publish_node_ids, ack_id=node_id
        )
        self.ongoing_write_through[node_id] = _OngoingWriteThrough(
            node_id, lock_params, publish_node_ids
        )

    def _replace_pending_write_through_node(
        self, ack_id: int, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        pending = self.ongoing_write_through.get(ack_id)
        if pending is None:
            return

        lock_node_id, lock_params, publish_node_ids = pending
        updated_node_ids = []
        replaced = False
        for node_id in publish_node_ids:
            if node_id == old_node_id:
                updated_node_ids.extend(new_node_ids)
                replaced = True
            else:
                updated_node_ids.append(node_id)

        if not replaced:
            return

        self.ongoing_write_through[ack_id] = _OngoingWriteThrough(
            lock_node_id,
            lock_params,
            updated_node_ids,
        )

    def _finish_write_through_ack(self, ack_id: int) -> None:
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.finish_backup_ack(ack_id)
            return

        lock_node_id, lock_params, publish_node_ids = self.ongoing_write_through.pop(
            ack_id
        )
        self.tree_core.finish_write_through(publish_node_ids, ack_id)
        if lock_params is not None:
            self.dec_lock_ref(lock_node_id, lock_params)
        if self.enable_storage and self._storage_write_back is not None:
            # Storage is written when these host copies are evicted.
            self._storage_write_back.pin(publish_node_ids)
        elif self.enable_storage and not self._l3_write_on_host_evict:
            # Back up each fragment: after a split, lock_node only holds the
            # suffix; the prefix fragment must be persisted as well.
            for node_id in publish_node_ids:
                self.write_backup_storage(node_id)

    def load_back(
        self,
        node_id: NodeId,
        mem_quota: Optional[int] = None,
        req=None,
    ) -> bool:
        """Load evicted KV data from host back to device (H→D)."""
        if self.cache_controller is None:
            return False

        host_anchor_params = self.inc_host_lock_ref(node_id).to_dec_params()

        # Lock the path before building transfers (the aux build can evict).
        result = self.inc_lock_ref(node_id)
        ancestor_lock_params = result.to_dec_params()

        # Let each component pre-allocate per-request state for the load-back;
        # the finally below lets components recover it unless the load succeeds.
        preps: dict[ComponentType, PrepareLoadBackResult] = {
            comp.component_type: comp.prepare_load_back(node_id, req=req)
            for comp in self._components_tuple
        }
        success = False
        try:
            success = self._load_back_transfers(
                node_id=node_id,
                mem_quota=mem_quota,
                req=req,
                result=result,
                ancestor_lock_params=ancestor_lock_params,
                host_anchor_params=host_anchor_params,
            )
            return success
        finally:
            for comp in self._components_tuple:
                comp.finalize_load_back(req, preps[comp.component_type], success)

    def _load_back_transfers(
        self,
        *,
        node_id: NodeId,
        mem_quota: Optional[int],
        req,
        result: IncLockRefResult,
        ancestor_lock_params: DecLockRefParams,
        host_anchor_params: DecLockRefParams,
    ) -> bool:
        # Build the KV + per-component aux transfers.
        kv_xfer, comp_xfers = self.tree_core.build_load_back_spec(node_id, req=req)
        kv_tokens = len(kv_xfer.host_indices)
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.LOAD_BACK, kv_xfer, comp_xfers
        )

        # Skip if there is nothing to load, or if the Full-KV transfer is too
        # small / exceeds memory quota. Aux transfers should still run even
        # when the Full-KV load is skipped by thresholding. max(1, ...): an
        # entirely empty spec (e.g. foreign-pin rejection) must never report
        # success, even at load_back_threshold <= 0.
        if (kv_tokens < max(1, self.load_back_threshold) and not comp_xfers) or (
            mem_quota is not None and kv_tokens + result.delta > mem_quota
        ):
            self.dec_lock_ref(node_id, ancestor_lock_params)
            self.dec_host_lock_ref(node_id, host_anchor_params)
            return False

        c128_allocator = getattr(
            self.token_to_kv_pool_allocator, "c128_attn_allocator", None
        )
        if c128_allocator is not None:
            c128_num_pages = _c128_transfer_num_pages(
                comp_xfers.get(self.slot_id(TREE_BLOCK), ()),
                c128_allocator.page_size,
            )
            if not self.token_to_kv_pool_allocator.ensure_c128_capacity(
                self, c128_num_pages
            ):
                self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
                return False

        avail = self._component_available_size(self.slot_id(TREE_TOKEN))
        if avail < kv_tokens:
            needed = kv_tokens - avail
            self.evict_for_alloc(EvictParams(num_tokens=needed))
            if self._component_available_size(self.slot_id(TREE_TOKEN)) < kv_tokens:
                self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
                return False

        # Load H→D
        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        device_indices = self.cache_controller.load(
            host_indices=kv_xfer.host_indices,
            node_id=node_id,
            extra_pools=aux_xfers or None,
        )

        self.dec_lock_ref(node_id, ancestor_lock_params)
        if device_indices is None:
            self.dec_host_lock_ref(node_id, host_anchor_params)
            return False

        # Commit the loaded KV back onto the node + apply its emitted actions.
        self._apply_cache_actions(
            self.tree_core.commit_load_back(
                node_id, device_indices, kv_xfer, comp_xfers
            )
        )

        receipt = _OngoingLoadBack(
            node_id,
            self.inc_lock_ref(node_id).to_dec_params(),
            host_anchor_params,
        )
        # A host-only checkpoint stays off the device, so a second request can
        # load the same anchor before the first ack. Keep every receipt.
        if self._mamba_host_only_checkpoint():
            pending = self.ongoing_load_back.get(node_id)
            if pending is None:
                self.ongoing_load_back[node_id] = [receipt]
            else:
                pending.append(receipt)
        else:
            self.ongoing_load_back[node_id] = receipt

        return True

    def _build_sidecar_transfers(
        self,
        phase: CacheTransferPhase,
        kv_xfer: PoolTransfer,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> list[PoolTransfer]:
        transfers: list[PoolTransfer] = []
        for spec in self.sidecar_pool_specs:
            if spec.indices_from_pool == PoolName.KV:
                indices_source = kv_xfer
            else:
                indices_source = merge_source_transfers(
                    (x for xfers in comp_xfers.values() for x in xfers),
                    spec.indices_from_pool,
                )
                if indices_source is None:
                    continue

            indices = (
                indices_source.device_indices
                if phase == CacheTransferPhase.BACKUP_HOST
                else indices_source.host_indices
            )
            # Prefetch staging is allocated at hit time, so a prefetch sidecar
            # resolves its indices from its source then, whatever the source.
            deferred = phase == CacheTransferPhase.PREFETCH
            if (indices is None or len(indices) == 0) and not deferred:
                continue
            transfers.append(
                PoolTransfer(
                    name=spec.pool_name,
                    keys=indices_source.keys,
                    hit_policy=spec.hit_policy,
                    indices_from_pool=spec.indices_from_pool,
                )
            )
        return transfers

    def _storage_backup_is_covered(self, spec) -> bool:
        beliefs = self.storage_existence_cache
        if not beliefs.pool(PoolName.KV).covered(spec.hash_value):
            return False
        kv_xfer = PoolTransfer(
            name=PoolName.KV, host_indices=spec.host_value, keys=spec.hash_value
        )
        aux_xfers = [x for xfers in spec.comp_xfers.values() for x in xfers]
        aux_xfers.extend(
            self._build_sidecar_transfers(
                CacheTransferPhase.BACKUP_STORAGE, kv_xfer, spec.comp_xfers
            )
        )
        # KV coverage alone does not prove that a checkpoint or sidecar was written.
        return all(
            transfer.keys is not None
            and beliefs.pool(transfer.name).covered(transfer.keys)
            for transfer in aux_xfers
        )

    @rank_consensus
    def write_backup_storage(self, node_id: NodeId) -> Optional[int]:
        """Issue the node's host->storage backup; returns the operation id, or
        None when nothing was issued (no host copy or all pools covered)."""
        if not self.enable_storage or self.cache_controller is None:
            return None
        spec = self.tree_core.build_storage_backup_spec(
            node_id, self.hicache_storage_pass_prefix_keys
        )
        if spec is None:
            return None
        # A recompute after L2 eviction re-creates the node with backuped=False, so the
        # flag alone would re-write content L3 holds; stale positives heal on prefetch miss.
        if self._storage_backup_is_covered(spec):
            return None

        kv_xfer = PoolTransfer(
            name=PoolName.KV,
            host_indices=spec.host_value,
            keys=spec.hash_value,
        )
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_STORAGE, kv_xfer, spec.comp_xfers
        )
        aux_xfers = [x for xfers in spec.comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)

        operation_id = self.cache_controller.write_storage(
            spec.host_value,
            spec.token_ids,
            spec.hash_value,
            spec.prefix_keys,
            extra_pools=aux_xfers or None,
        )
        self.ongoing_backup[operation_id] = (
            node_id,
            self.inc_host_lock_ref(node_id).to_dec_params(),
        )
        return operation_id

    def _write_behind_host_tail(self) -> None:
        """Keep the reserve at the LRU host tail either free or already in
        storage, so drive_host_eviction only drops pages storage holds. Every
        input (pool state, tree, beliefs, in-flight set) is rank-replicated."""
        self._write_behind_step += 1
        if self._write_behind_step % 2400 == 0:
            self._log_lever_stats()
        if self._write_behind_step % 4:
            return
        pool = self.cache_controller.mem_pool_host
        target = int(self._l3_evict_write_reserve_fraction * pool.size)
        covered = (
            pool.available_size()
            + sum(self._write_behind_inflight.values())
            + self._write_behind_clean_tokens
        )
        deficit = target - covered
        # Refill in quarter-reserve quanta: the candidate walk heapifies every
        # host leaf, so running it per freed page would eat the scheduler thread.
        if deficit < max(1, target // 4):
            return
        stats = self._l3_tier_stats
        stats["wb_walks"] += 1
        # write_backup_storage repeats this check for its write-through callers;
        # doing it here first lets clean tail tokens count toward the reserve.
        beliefs = self.storage_existence_cache
        clean = 0
        for (
            node_id,
            num_tokens,
            hash_value,
        ) in self.tree_core.peek_host_eviction_candidates(
            BASE_COMPONENT_TYPE, target - pool.available_size()
        ):
            if hash_value and beliefs.pool(PoolName.KV).covered(hash_value):
                spec = self.tree_core.build_storage_backup_spec(
                    node_id, self.hicache_storage_pass_prefix_keys
                )
                if spec is not None and self._storage_backup_is_covered(spec):
                    clean += num_tokens
                    continue
            operation_id = self.write_backup_storage(node_id)
            if operation_id is None:
                # No host copy to write from; the page leaves L2 without an L3 copy.
                stats["wb_unbacked_tokens"] += num_tokens
                continue
            self._write_behind_inflight[operation_id] = num_tokens
            stats["wb_issued_tokens"] += num_tokens
        self._write_behind_clean_tokens = clean
        stats["wb_clean_tokens"] += clean

    @staticmethod
    def _lever_band(tokens: int) -> str:
        return "lt2k" if tokens < 2048 else "2k-4k" if tokens < 4096 else "4k-8k" if tokens < 8192 else "ge8k"

    def _log_lever_stats(self) -> None:
        o = self._prefetch_outcome_stats
        logger.info(
            "HiCache L3 levers: step=%d batch_step=%d ttl_steps=%d threshold=%d expired_pages,fetched=%s "
            "bands[issued,fetched,loaded,lat_ms_sum,lat_ms_max,<10,<50,<200,<1000,>=1000]=%s "
            "attempts=%d issued=%d declined_too_short=%d declined_rate_limited=%d query_rate_limited=%d",
            self._write_behind_step,
            self._belief_batch,
            self.storage_existence_cache.ttl_steps,
            self.prefetch_threshold,
            self.storage_existence_cache.expiry_stats(),
            self._lever_bands,
            o["attempts"], o["issued"], o["declined_too_short"], o["declined_rate_limited"],
            self._lever_query_rate_limited,
        )

    def is_backuped(self, node_id: NodeId) -> bool:
        return self.tree_core.is_backuped(node_id)

    def is_root(self, node_id: NodeId) -> bool:
        return self.tree_core.is_root(node_id)

    def get_last_hash_value(self, node_id: NodeId) -> Optional[str]:
        return self.tree_core.get_last_hash_value(node_id)

    def get_prefix_hash_values(self, node_id: NodeId) -> list[str]:
        return self.tree_core.get_prefix_hash_values(node_id)

    def rotation_base_of(self, node_id: Optional[NodeId]) -> Optional[int]:
        if node_id is None:
            return None
        return self.tree_core.rotation_base_of(node_id)

    def query_storage_hit_length(
        self,
        last_host_node_id: NodeId,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
    ) -> int:
        """Probe L3 with the request namespace."""
        if not self.enable_storage or self.cache_controller is None:
            return 0
        if self.cache_controller.prefetch_rate_limited():
            self._lever_query_rate_limited += 1
            return 0

        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
        ).page_aligned(self.page_size)
        if len(prefetch_key) < self.prefetch_threshold:
            return 0

        operation = PrefetchOperation(
            CacheRequestHandle("__storage_hit_query__", 0),
            prefetch_key,
            last_hash,
            prefix_keys,
        )
        _, storage_hit_count = self.cache_controller._storage_hit_query(operation)
        storage_hit_count_tensor = torch.tensor(storage_hit_count, dtype=torch.int)
        self._all_reduce_attn_groups(
            storage_hit_count_tensor, torch.distributed.ReduceOp.MIN
        )
        storage_hit_count = storage_hit_count_tensor.item()
        storage_hit_count -= storage_hit_count % self.page_size
        return storage_hit_count

    @rank_consensus(same_params=["request.rid", "len(new_input_tokens)"])
    def prefetch_from_storage(
        self,
        request: CacheRequestHandle,
        last_host_node_id: NodeId,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        matched_prefix_tokens: Optional[list[int]] = None,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
        storage_hit_end: Optional[int] = None,
    ) -> Optional[bool]:
        if not self.enable_storage or self.cache_controller is None:
            return

        req_id = request.rid
        self.storage_prefetch_retries.cancel(req_id)
        wait = self._storage_prefetch_wait.get(request)
        if wait is not None and wait.expired:
            return
        submission = self.cache_controller.get_prefetch_submission(req_id)
        if submission is not None:
            return submission.decision

        buffer_mode = self.host_memory_mode == "buffer_only"
        if request in self.ongoing_prefetch or (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.has_staged(request)
        ):
            return
        # Prefix-covered writes justify extending a known hit to the left,
        # never beyond its confirmed right endpoint (including the SWA window).
        storage_start = len(matched_prefix_tokens or [])
        boundary_tokens = int(self.tree_core.is_eagle)
        assume_stored = (
            storage_hit_end is not None
            and storage_start
            < storage_hit_end
            <= storage_start + len(new_input_tokens) - boundary_tokens
        )
        if assume_stored:
            new_input_tokens = new_input_tokens[
                : storage_hit_end - storage_start + boundary_tokens
            ]
        # Key the span by the request's namespace, not the anchor's (a root
        # anchor has none): a span published under the wrong namespace gets
        # re-owned by the request's own insert (double free).
        anchor_extra_key, anchor_cache_salt = self.tree_core.prefetch_anchor_info(
            last_host_node_id
        )
        assert (anchor_extra_key is None or anchor_extra_key == extra_key) and (
            anchor_cache_salt is None or anchor_cache_salt == cache_salt
        ), (
            f"prefetch anchor namespace {(anchor_extra_key, anchor_cache_salt)} "
            f"!= request namespace {(extra_key, cache_salt)}"
        )
        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
        ).page_aligned(self.page_size)
        assume_stored = (
            assume_stored and storage_start + len(prefetch_key) == storage_hit_end
        )
        prefetch_length = len(prefetch_key)
        stats = self._prefetch_outcome_stats
        if prefetch_length > 0:
            stats["attempts"] += 1
        if prefetch_length < self.prefetch_threshold:
            if prefetch_length > 0:
                stats["declined_too_short"] += 1
            # No lookup was issued, so no retry is armed: polling here would
            # spend the re-issue budget the admission-time device-hit-loss
            # re-query needs once the device match evicts while queued.
            return
        if not buffer_mode and self.cache_controller.prefetch_rate_limited():
            stats["declined_rate_limited"] += 1
            # Paced: the limiter clears as transfers finish, not on the next pass.
            self.storage_prefetch_retries.poll_miss(req_id, storage_hit_end)
            return
        self._lever_bands[self._lever_band(prefetch_length)][0] += 1
        if self._prefetch_timing is not None:
            self._prefetch_timing.record("issue_len", req_id, query_tokens=prefetch_length)

        # Buffer mode holds no tree state during the fetch: buffers are
        # operation-owned, so the anchor needs no pin.
        anchor_lock_params = (
            None
            if buffer_mode
            else self.inc_host_lock_ref(last_host_node_id).to_dec_params()
        )
        comp_xfers: dict[ComponentType, list[PoolTransfer]] = {}
        for ct in self.tree_components:
            if ct == BASE_COMPONENT_TYPE:
                continue
            # Size the component's staging now; it is allocated at hit time,
            # next to the KV staging, so the query holds no host memory.
            prep = self.components[ct].prepare_prefetch(
                last_host_node_id, prefetch_tokens=len(prefetch_key)
            )
            if prep.staging_tokens == 0:
                continue
            transfers = self.tree_core.build_hicache_transfers(
                ct,
                last_host_node_id,
                CacheTransferPhase.PREFETCH,
                token_ids=prefetch_key.token_ids,
                prefetch_tokens=len(prefetch_key),
                staging_tokens=prep.staging_tokens,
                last_hash=last_hash,
            )
            if transfers:
                comp_xfers[ct] = transfers
        if buffer_mode and self.slot_id(TREE_TOKEN) is not None:
            transfers = self.component_of(TREE_TOKEN).build_hicache_transfers(
                None,
                CacheTransferPhase.PREFETCH,
                prefix_key=RadixKey(
                    array("q", matched_prefix_tokens or ()),
                    extra_key=extra_key,
                    is_bigram=self.tree_core.is_eagle,
                    cache_salt=cache_salt,
                ),
            )
            if transfers:
                comp_xfers[self.slot_id(TREE_TOKEN)] = transfers
        kv_xfer = PoolTransfer(name=PoolName.KV, host_indices=None)
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.PREFETCH, kv_xfer, comp_xfers
        )

        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        submission = self.cache_controller.submit_prefetch(
            request,
            prefetch_key,
            last_hash,
            prefix_keys,
            matched_prefix_tokens,
            aux_xfers or None,
            assume_stored=assume_stored,
        )
        operation = submission.operation
        if operation is None:
            assert submission.decision is not None
            self.cache_controller.append_host_mem_release(extra_pools=aux_xfers or None)
            return submission.decision

        stats["issued"] += 1
        if operation.assume_stored:
            stats["issued_assumed_stored"] += 1
        # Keep the requested span stable for the wait budget and miss accounting;
        # the hit hash chain can shrink as device coverage changes.
        operation.stats_requested_tokens = prefetch_length
        operation.storage_start = storage_start
        if submission.decision is not None:
            return submission.decision

        self.ongoing_prefetch[request] = _OngoingPrefetch(
            last_host_node_id,
            prefetch_key,
            None,
            operation,
            anchor_lock_params,
            comp_xfers,
        )
        if buffer_mode:
            # The query reads no tree state; pinning across it would hold the
            # anchor cap for a storage round trip, so the pin waits for IO commit.
            self.buffer_pipeline.set_prefix_ctx(
                request,
                matched_prefix_tokens,
                extra_key=extra_key,
                cache_salt=cache_salt,
            )
        else:
            # Cache mode reserves the requested span up front; buffer mode
            # grants occupancy later at hit-alloc time, sized to the hit.
            self.cache_controller.prefetch_tokens_occupied += len(prefetch_key)

    def _start_storage_prefetch_wait(self, operation: PrefetchOperation) -> None:
        if (
            self.prefetch_stop_policy == "timeout"
            and operation.handle not in self._storage_prefetch_wait
        ):
            # Start at the first blocked admission poll; refetches keep this budget.
            pages = operation.stats_requested_tokens // self.page_size
            wait = _StoragePrefetchWait(
                timeout_s=self.prefetch_timeout_base
                + pages * self.prefetch_timeout_per_page,
            )
            wait.timer.observe(ready=False)
            self._storage_prefetch_wait[operation.handle] = wait

    def _prefetch_deadline_expired(self, operation: PrefetchOperation) -> bool:
        if operation.host_indices is not None and (
            operation.completed_tokens >= len(operation.hash_value) * self.page_size
        ):
            # KV landed: cutting the pending sidecar read would salvage nothing.
            return False
        wait = self._storage_prefetch_wait.get(operation.handle)
        return wait is not None and (
            wait.expired
            or (wait.timer.running and wait.timer.elapsed() > wait.timeout_s)
        )

    def _mark_prefetch_deadline_expired(self, operation: PrefetchOperation) -> None:
        operation.deadline_expired = True
        self.storage_prefetch_retries.cancel(operation.handle.rid)
        # Only a rank-agreed verdict can suppress retries, including on peers
        # that have not reached their conditional admission poll yet.
        self._storage_prefetch_wait.setdefault(
            operation.handle, _StoragePrefetchWait()
        ).expired = True

    @rank_consensus(same_results=True)
    def _can_terminate_prefetch(self, operation: PrefetchOperation) -> bool:
        if self.prefetch_stop_policy == "best_effort":
            return True
        if self.prefetch_stop_policy == "wait_complete":
            # Completion is committed by the ACK drain (sync-thread MIN-reduced
            # progress, rank-min queue drain); a vote here only adds collectives.
            return False
        if self.prefetch_stop_policy == "timeout":
            # Wall clocks differ across ranks: PP0 decides, TP takes MAX (any
            # rank timed out) and _all_reduce broadcasts the verdict along PP.
            should_terminate = False
            if self.pp_rank == 0:
                should_terminate = self._prefetch_deadline_expired(operation)
            should_terminate_tensor = torch.tensor(
                int(should_terminate), dtype=torch.int, device="cpu"
            )
            self._exchange_pp0_verdict(should_terminate_tensor)
            return should_terminate_tensor.item() == 1
        return True

    def _exchange_pp0_verdict(self, verdict: torch.Tensor) -> None:
        """PP0's verdict, MAX over its attention ranks, reaches every stage:
        over the PP chain, or on the same loop iteration's request relay."""
        started = time.monotonic()
        if not self.prefetch_verdict_relay:
            self._all_reduce(verdict, torch.distributed.ReduceOp.MAX)
        elif self.pp_rank == 0:
            self._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MAX)
            self.pp_verdicts_out.append(int(verdict.item()))
        else:
            assert self.pp_verdicts_in, "prefetch verdict missing from the PP relay"
            verdict.fill_(self.pp_verdicts_in.popleft())
            if self.pp_rank + 1 < self.pp_size:
                self.pp_verdicts_out.append(int(verdict.item()))
        if self._prefetch_timing is not None:
            self._prefetch_timing.record("verdict_exchange", None,
                                         dur_s=time.monotonic() - started,
                                         relay=self.prefetch_verdict_relay,
                                         verdict=int(verdict.item()))

    @rank_consensus(same_results=True)
    def _prefetch_stop_verdict(self, operation: PrefetchOperation) -> int:
        """Timeout policy with the PP0 miss shortcut: _STOP_WAIT, _STOP_DEADLINE,
        or _STOP_LOCAL_MISS when PP0's own storage query found nothing. Every
        stage's hit is MIN-agreed, so one rank's miss makes the agreed hit zero."""
        verdict = _STOP_WAIT
        if self.pp_rank == 0:
            if operation.local_query_tokens == 0:
                verdict = _STOP_LOCAL_MISS
            elif self._prefetch_deadline_expired(operation):
                verdict = _STOP_DEADLINE
        verdict_tensor = torch.tensor(verdict, dtype=torch.int, device="cpu")
        self._exchange_pp0_verdict(verdict_tensor)
        return int(verdict_tensor.item())

    def has_ongoing_prefetch(self, handle: CacheRequestHandle) -> bool:
        return handle in self.ongoing_prefetch

    def bind_prefetch_ticket(self, req_id: str, decision: bool = True) -> None:
        # PP0 also records misses/skips; only hits travel with the request relay.
        with self.cache_controller.pp_prefetch_state_lock:
            self.cache_controller.pp_prefetch_decisions[req_id] = (
                PPPrefetchDecision.TICKETED if decision else PPPrefetchDecision.SKIPPED
            )

    def _check_pp_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        req_id = request.rid
        ready = self.pp_rank == 0 and self.cache_controller.is_pp_prefetch_ready(req_id)
        ready_tensor = torch.tensor(int(ready), dtype=torch.int, device="cpu")
        self._all_reduce(ready_tensor, torch.distributed.ReduceOp.MAX)
        if ready_tensor.item() == 0:
            return False

        state = self.cache_controller.take_ready_pp_prefetch(req_id)
        if state is None:
            raise RuntimeError(
                f"PP prefetch became ready before local state existed: {req_id}"
            )

        operation = state.operation
        if operation.host_indices is None or operation.completed_tokens == 0:
            self.prefetch_loaded_tokens_by_reqid[request] = 0
            return True

        ticket = state.ticket
        prefetch_key = ticket.prefetch_key
        self.ongoing_prefetch[request] = _OngoingPrefetch(
            self.root_node_handle(prefetch_key.extra_key),
            prefetch_key,
            operation.host_indices,
            operation,
            None,
            {
                BASE_COMPONENT_TYPE: [
                    transfer
                    for transfer in operation.pool_transfers or []
                    if transfer.indices_from_pool is None
                ]
            },
        )
        self.buffer_pipeline.set_prefix_ctx(
            request,
            ticket.matched_prefix_tokens,
            extra_key=prefetch_key.extra_key,
            cache_salt=prefetch_key.cache_salt,
        )
        self.buffer_pipeline.try_lock_anchor(request, operation.completed_tokens)
        self.cache_controller.append_host_mem_release(
            operation.host_indices[operation.completed_tokens :]
        )
        self._handle_prefetch_result(operation)
        return True

    def waiting_storage_span(
        self, request: CacheRequestHandle
    ) -> Optional[tuple[int, int]]:
        if self.buffer_pipeline is None:
            return None
        info = self.ongoing_prefetch.get(request)
        if info is not None:
            if info.host_indices is None:
                return None
            # Scheduler-accepted logical span; worker progress can count pool rows.
            op = info.operation
            return op.storage_start, op.storage_start + op.storage_hit_count
        staged = self.buffer_pipeline.staged_prefetches.get(request)
        if staged is not None:
            return staged.matched_len, staged.matched_len + staged.num_tokens
        return None

    @rank_consensus(same_params=True, same_results=True)
    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        if self.linker is not None and self.linker.load_mode == "prefetch":
            return self.linker.check_prefetch_progress(request)
        if (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_decisions.get(request.rid)
            is PPPrefetchDecision.TICKETED
        ):
            return self._check_pp_prefetch_progress(request)

        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation

        if not operation.is_terminated():
            started = time.monotonic()
            local_miss = False
            if self.prefetch_pp0_miss_shortcut and self.prefetch_stop_policy == "timeout":
                verdict = self._prefetch_stop_verdict(operation)
                terminate = verdict != _STOP_WAIT
                local_miss = verdict == _STOP_LOCAL_MISS
            else:
                terminate = self._can_terminate_prefetch(operation)
            if self._prefetch_timing is not None:
                self._prefetch_timing.record("check", request.rid,
                                             dur_s=time.monotonic() - started,
                                             terminate=terminate, local_miss=local_miss)
            if not terminate:
                self._start_storage_prefetch_wait(operation)
                return False
            if local_miss:
                # Same retirement as a drained zero hit (no deadline: a miss may retry).
                operation.local_miss_terminated = True
            elif self.prefetch_stop_policy == "timeout":
                self._mark_prefetch_deadline_expired(operation)

        self.cache_controller.terminate_prefetch(operation)
        if operation.host_indices is None:
            if operation.deadline_expired:
                self._finish_storage_prefetch(request, 0, reason="deadline")
            else:
                self.storage_prefetch_retries.poll_miss(request.rid)
            self.revoke_pending_prefetch(request)
        else:
            self._handle_prefetch_result(operation)
        return True

    def _handle_prefetch_result(self, operation: PrefetchOperation) -> None:
        # This function **owns**:
        # - host_indices[0 : completed_tokens]
        # - sidecar pool hits if operation.pool_transfers_done is true
        #
        # That is, when this function returns the host memory referenced must be inserted
        # into the radix tree or released to pool.

        request = operation.handle
        completed_tokens = operation.completed_tokens
        hash_value = operation.hash_value

        (
            last_host_node_id,
            prefetch_key,
            host_indices,
            _,
            anchor_lock_params,
            comp_xfers,
        ) = self.ongoing_prefetch[request]

        # All PP/TP ranks will get the same `min_completed_tokens`, because `completed_tokens`
        # and `pool_hits` in their operations are same.  No need to sync cross-rank here.
        if not self._check_hybrid_prefetch_result(
            request, operation, hash_value, host_indices
        ):
            # Hybrid all-or-nothing check failed; result already discarded.
            return

        allocated_tokens = len(host_indices)
        if completed_tokens < allocated_tokens:
            self._resolve_storage_prefetch_tokens(
                request,
                allocated_tokens - completed_tokens,
                reason="deadline" if operation.deadline_expired else "storage_transfer",
            )
        if (
            completed_tokens > 0
            and self.enable_storage_metrics
            and self.storage_metrics_collector is not None
        ):
            self.storage_metrics_collector.log_prefetched_tokens(completed_tokens)
        if self._storage_write_back is not None:
            self._storage_write_back.on_storage_read(completed_tokens)
        if self._l3_tier_final is not None:
            self._l3_tier_final.read_tokens += completed_tokens

        if self.buffer_pipeline is not None:
            # No graft: release the rank-local tail beyond the synced usable
            # length, then park the bounce for admission-time consumption.
            return self.buffer_pipeline.stage_completed_prefetch(
                request, completed_tokens, hash_value
            )

        fetched_key = prefetch_key[:completed_tokens]
        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            fetched_key,
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self.page_size],
        )

        # Apply the host-insert walk's actions before the transfer commit.
        self._apply_cache_actions(insert_result.cache_actions)

        # The rank-synced fetch proves L3 presence even if the host insert is dropped.
        kv_beliefs = self.storage_existence_cache.pool(PoolName.KV)
        kv_beliefs.note_fetched(hash_value[: completed_tokens // self.page_size])
        kv_beliefs.add(hash_value[: completed_tokens // self.page_size])

        if insert_result.host_insert_dropped:
            if self._storage_write_back is not None:
                self._storage_write_back.on_storage_read_dropped(completed_tokens)
            self._resolve_storage_prefetch_tokens(request, insert_result.prefix_len)
            self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="dropped")
            self.cache_controller.append_host_mem_release(
                host_indices=host_indices[:completed_tokens],
                extra_pools=[x for xfers in comp_xfers.values() for x in xfers],
            )
            loaded_from_storage = 0
        else:
            commit_actions: list[CacheAction | ComponentAction] = []
            self.tree_core.commit_hicache_transfers(
                last_host_node_id,
                CacheTransferPhase.PREFETCH,
                comp_xfers,
                cache_actions=commit_actions,
                insert_result=insert_result,
                pool_storage_result=operation.pool_storage_result,
            )
            self._apply_cache_actions(commit_actions)
            # The commit emits via commit_actions only; the walk's were applied above.
            assert not insert_result.cache_actions

            self.cache_controller.mem_pool_host.free(
                host_indices[: insert_result.prefix_len]
            )
            loaded_from_storage = completed_tokens - insert_result.prefix_len
            if self._storage_write_back is not None and insert_result.prefix_len:
                self._storage_write_back.on_storage_read_dropped(
                    insert_result.prefix_len
                )
            # Cache mode has only completed L3 -> L2 here. Keep the usable
            # storage span unresolved until admission proves that L2 -> L1
            # load-back actually materialized it for this request.
            self._resolve_storage_prefetch_tokens(request, insert_result.prefix_len)

        self.dec_host_lock_ref(last_host_node_id, anchor_lock_params)
        del self.ongoing_prefetch[request]
        self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)

        self.prefetch_loaded_tokens_by_reqid[request] = loaded_from_storage
        band = self._lever_bands[self._lever_band(len(prefetch_key))]
        lat_ms = (time.monotonic() - operation.start_time) * 1e3
        band[1] += 1
        band[2] += loaded_from_storage
        band[3] += int(lat_ms)
        band[4] = max(band[4], int(lat_ms))
        band[5 + sum(lat_ms >= e for e in (10, 50, 200, 1000))] += 1
        if loaded_from_storage > 0:
            self.prefetch_loaded_storage_start_by_reqid[request] = (
                operation.storage_start + insert_result.prefix_len
            )
        else:
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        logger.info(
            "HiCache prefetch %s req=%s completed=%d matched=%d loaded=%d occupied=%d",
            "dropped" if insert_result.host_insert_dropped else "success",
            request.rid,
            completed_tokens,
            insert_result.prefix_len,
            loaded_from_storage,
            self.cache_controller.prefetch_tokens_occupied,
        )
        return

    def _check_hybrid_prefetch_result(
        self,
        request: CacheRequestHandle,
        operation: PrefetchOperation,
        hash_value: list[str],
        host_indices: torch.Tensor,
    ) -> bool:
        """Decide the length of usable prefix.

        Two strategies depending on the hybrid layout:

        * DSA-style (Full attention + KV-derived ALL_PAGES sidecar such as the
          DSA / MiniMax indexer): *clamp* to the minimum fetched prefix shared by
          the Full KV pool and every sidecar. A partial prefix is still usable
          because the sidecar is page-aligned with KV and required for every page.
        * Everything else (SWA / Mamba components, mixed DeepSeekV4 stacks):
          *all-or-nothing*. Their pools only cover a window / tail and cannot be
          truncated page by page, so any shortfall discards the whole prefetch.

        Returns true if prefetch success, or false when an all-or-nothing prefetch
        was discarded (the caller should then treat the prefetch as finished).
        """
        # Sync completed tokens and per-pool hit pages across ATTN groups, taking
        # the minimum so every rank agrees on the same usable prefix length.
        #
        # Skip KV-derived pools, which do not report hits in operation.pool_storage_result.
        # Their hit lengths are stored in completed_tokens.
        pool_transfers = [
            transfer
            for transfer in operation.pool_transfers or []
            if transfer.indices_from_pool != PoolName.KV
        ]
        hit_pages = (
            operation.pool_storage_result.extra_pool_hit_pages if pool_transfers else {}
        )
        pool_hit_pages = [hit_pages.get(t.name, 0) for t in pool_transfers]
        completed_tokens = operation.completed_tokens
        # Hybrid cache state is all-or-nothing: every extra pool (SWA / Mamba / ...)
        # must cover the same fetched prefix. If any pool falls short the whole
        # prefetch result is unusable, so discard it and release everything.
        expected_tokens = len(hash_value) * self.page_size
        all_succeeded = completed_tokens == expected_tokens and all(
            transfer.keys is not None and count == len(transfer.keys)
            for transfer, count in zip(pool_transfers, pool_hit_pages)
        )
        if pool_transfers and not all_succeeded:
            # Drop each pool's beliefs beyond what it served (KV and its
            # sidecars beyond the completed span); the next insert re-writes
            # only the missing pools. A deadline is not evidence of absent data.
            invalidation_hashes = (
                operation.sidecar_hash_values
                if operation.sidecar_hash_values is not None
                else hash_value
            )
            trimmed_pages = len(invalidation_hashes) - len(hash_value)
            keep_pages = trimmed_pages + completed_tokens // self.page_size
            beliefs = self.storage_existence_cache
            if not operation.deadline_expired and keep_pages < len(invalidation_hashes):
                self._belief_policy(
                    PoolName.KV, PoolHitPolicy.ALL_PAGES
                ).heal_from_transfer(
                    beliefs.pool(PoolName.KV), invalidation_hashes, keep_pages
                )
                for transfer in operation.pool_transfers or ():
                    if transfer.indices_from_pool == PoolName.KV:
                        self._belief_policy(
                            transfer.name, transfer.hit_policy
                        ).heal_from_transfer(
                            beliefs.pool(transfer.name),
                            invalidation_hashes,
                            keep_pages,
                        )
            for transfer, count in zip(pool_transfers, pool_hit_pages):
                if (
                    not operation.deadline_expired
                    and transfer.keys is not None
                    and count < len(transfer.keys)
                ):
                    self._belief_policy(
                        transfer.name, transfer.hit_policy
                    ).heal_from_transfer(
                        beliefs.pool(transfer.name), transfer.keys, count
                    )
            reason = "deadline" if operation.deadline_expired else "storage_transfer"
            self._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
            # The controller's prefetch IO thread already releases the untransferred
            # tail (host_indices[completed_tokens:])
            self._retire_ongoing_prefetch(
                request,
                host_indices[:completed_tokens],
                pool_transfers if operation.pool_transfers_done else None,
            )
            self.prefetch_loaded_tokens_by_reqid[request] = 0
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
            logger.warning(
                "HiCache hybrid prefetch discarded req=%s reason=%s completed=%d "
                "requested=%d kv_beliefs_kept_pages=%s aux_pool_hit_pages=%s",
                request.rid,
                reason,
                completed_tokens,
                expected_tokens,
                None if operation.deadline_expired else keep_pages,
                {
                    getattr(transfer.name, "value", transfer.name): count
                    for transfer, count in zip(pool_transfers, pool_hit_pages)
                },
            )
            return False
        return True

    def _record_storage_prefetch_hit(
        self, request: CacheRequestHandle, num_tokens: int
    ) -> None:
        """Start accounting one rank-agreed positive L3 query result."""
        if (
            num_tokens <= 0
            or not self.enable_storage_metrics
            or self.storage_metrics_collector is None
        ):
            return
        if request in self._storage_prefetch_hit_remaining_by_reqid:
            logger.warning(
                "Replacing unresolved storage-hit accounting req=%s old=%d new=%d",
                request.rid,
                self._storage_prefetch_hit_remaining_by_reqid[request],
                num_tokens,
            )
            self.discard_storage_prefetch_accounting(request)
        self._storage_prefetch_hit_remaining_by_reqid[request] = num_tokens
        self.storage_metrics_collector.log_storage_prefetch_hit_tokens(num_tokens)

    def _resolve_storage_prefetch_tokens(
        self, request: CacheRequestHandle, num_tokens: int, reason: Optional[str] = None
    ) -> None:
        if num_tokens <= 0:
            return
        remaining = self._storage_prefetch_hit_remaining_by_reqid.get(request)
        if remaining is None:
            return
        dropped = min(num_tokens, remaining)
        if num_tokens > remaining:
            logger.warning(
                "Storage-prefetch accounting exceeded remaining "
                "tokens req=%s requested=%d remaining=%d reason=%s",
                request.rid,
                num_tokens,
                remaining,
                reason,
            )
        if reason is not None:
            self.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens(
                dropped, reason
            )
        remaining -= dropped
        if remaining:
            self._storage_prefetch_hit_remaining_by_reqid[request] = remaining
        else:
            self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)

    def _finish_storage_prefetch(
        self, request: CacheRequestHandle, fulfilled_tokens: int, reason: Optional[str]
    ) -> None:
        remaining = self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)
        if remaining is None:
            return
        if fulfilled_tokens > remaining:
            logger.warning(
                "Storage-prefetch fulfilled accounting exceeded remaining "
                "tokens req=%s fulfilled=%d remaining=%d",
                request.rid,
                fulfilled_tokens,
                remaining,
            )
        unfulfilled = max(0, remaining - fulfilled_tokens)
        if reason is not None:
            self.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens(
                unfulfilled, reason
            )

    def _settle_storage_prefetch_hit(
        self, request: CacheRequestHandle, credited_tokens: int
    ) -> None:
        """At buffer-mode admission, hit tokens not credited to storage were
        covered by the device's joint match; the rest resolve at the fill ack."""
        remaining = self._storage_prefetch_hit_remaining_by_reqid.get(request)
        if remaining is not None:
            self._resolve_storage_prefetch_tokens(
                request, remaining - credited_tokens, reason="device_covered"
            )

    def finish_storage_prefetch_admission(
        self, request: CacheRequestHandle, fulfilled_tokens: int, reason: Optional[str]
    ) -> None:
        """Close the admission wait budget and resolve a cache-mode L3 hit.

        Buffer mode resolves at the H2D completion ack instead, because its
        host allocation is transport staging rather than a resident L2 hit.
        """
        self._storage_prefetch_wait.pop(request, None)
        if self.host_memory_mode == "cache":
            self._finish_storage_prefetch(request, fulfilled_tokens, reason)

    def discard_storage_prefetch_accounting(self, request: CacheRequestHandle) -> None:
        """Drop lifecycle state for cases intentionally excluded from metrics."""
        self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)

    def _handle_storage_prefetch_anchor_loss(self, request: CacheRequestHandle) -> None:
        operation = self.ongoing_prefetch[request].operation
        storage_hit_end = operation.storage_start + operation.storage_hit_count
        self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="anchor_lost")
        self.revoke_pending_prefetch(request)
        self.storage_prefetch_retries.refetch(request.rid, storage_hit_end)

    def _log_storage_prefetch_deferred(self, num_tokens: int, reason: str) -> None:
        if self.enable_storage_metrics and self.storage_metrics_collector is not None:
            self.storage_metrics_collector.log_storage_prefetch_deferred_tokens(
                num_tokens, reason
            )

    def pop_prefetch_loaded_tokens(self, request: CacheRequestHandle) -> int:
        self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        return self.prefetch_loaded_tokens_by_reqid.pop(request, 0)

    def pop_prefetch_loaded_span(
        self, request: CacheRequestHandle
    ) -> tuple[int, Optional[int]]:
        """Pop the loaded L3 token count and its absolute prefix start."""
        loaded = self.prefetch_loaded_tokens_by_reqid.pop(request, 0)
        if loaded and self._storage_write_back is not None:
            self._storage_write_back.on_storage_hit(loaded)
        return (
            loaded,
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None),
        )

    @rank_consensus(same_params=True)
    def _abandon_attempt(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        self._storage_prefetch_wait.pop(request, None)
        if self.linker is not None:
            self.linker.release_request(request)
        self.prefetch_loaded_tokens_by_reqid.pop(request, None)
        self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        self.storage_prefetch_retries.cancel(rid)
        if (
            self.buffer_pipeline is not None
            and self.cache_controller.pp_prefetch_command_group is not None
            and self.cache_controller.release_pp_prefetch(rid)
        ):
            return
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.release_staged_hold(request)
        ):
            return
        self.discard_storage_prefetch_accounting(request)
        if request not in self.ongoing_prefetch:
            return

        info = self.ongoing_prefetch[request]
        if info.operation.host_indices is None:
            self.cache_controller.terminate_prefetch(info.operation)
            self.revoke_pending_prefetch(request)
            return

        completed_tokens, _ = self.cache_controller.terminate_prefetch(info.operation)
        self._retire_ongoing_prefetch(
            request,
            info.host_indices[:completed_tokens],
            (
                [x for xfers in info.comp_xfers.values() for x in xfers]
                if info.operation.pool_transfers_done
                else None
            ),
        )

    def _retire_ongoing_prefetch(
        self,
        request: CacheRequestHandle,
        host_indices: Optional[torch.Tensor],
        extra_pools: Optional[list[PoolTransfer]],
    ) -> None:
        """Drop an in-flight prefetch, releasing ``host_indices`` and ``extra_pools``."""
        info = self.ongoing_prefetch.pop(request)
        if info.anchor_lock_params is not None:
            self.dec_host_lock_ref(info.anchor_node_id, info.anchor_lock_params)
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.pop_prefix_ctx(request)
            self.buffer_pipeline.release_anchor_lock(request)
        cc = self.cache_controller
        cc.append_host_mem_release(host_indices=host_indices, extra_pools=extra_pools)
        cc.prefetch_tokens_occupied = max(
            0,
            cc.prefetch_tokens_occupied
            - self._prefetch_occupied_span(
                info.prefetch_key, info.host_indices, operation=info.operation
            ),
        )

    def _belief_policy(
        self, pool: PoolName, hit_policy: PoolHitPolicy
    ) -> PoolBeliefPolicy:
        """The policy healing ``pool``'s existence beliefs: the owning
        component's, else the built-in one for the transfer's hit policy."""
        for component in self.components.values():
            policy = component.buffer_belief_policy(pool)
            if policy is not None:
                return policy
        return default_belief_policy(hit_policy)

    def _invalidate_absent_from_hit_query(self, operation) -> None:
        """Heal each pool's beliefs beyond its rank-agreed boundary (a
        chain-page pool also learns presence up to it); a pool without a
        verdict heals from the folded cut."""
        if operation.deadline_expired:
            # A cut query's agreed hit may be a MIN over skipped lookups, not a verdict.
            return
        chain = operation.all_hash_values
        if chain is None:
            return
        beliefs = self.storage_existence_cache
        verdicts = operation.query_pool_hit_pages
        # No rank-agreed KV query evidence; leave beliefs unchanged.
        if PoolName.KV not in verdicts:
            return
        folded_pages = operation.storage_hit_count // self.page_size

        def verdict(pool: PoolName) -> tuple[int, bool]:
            pages = verdicts.get(pool)
            return (folded_pages, False) if pages is None else (pages, True)

        kv_pages, kv_evidence = verdict(PoolName.KV)
        self._belief_policy(PoolName.KV, PoolHitPolicy.ALL_PAGES).heal_from_query(
            beliefs.pool(PoolName.KV), chain, chain, kv_pages, evidence=kv_evidence
        )
        for transfer in operation.pool_transfers or ():
            hit_pages, evidence = verdict(transfer.name)
            self._belief_policy(transfer.name, transfer.hit_policy).heal_from_query(
                beliefs.pool(transfer.name),
                chain,
                list(transfer.keys or ()),
                hit_pages,
                evidence=evidence,
            )

    def _account_prefetch_outcome(self, operation, revoked: bool) -> None:
        """Feed the cumulative prefetch-outcome counters at the (rank-synced)
        query outcome: T = prompt tokens, L = requested, m = L3-miss."""
        requested = operation.stats_requested_tokens
        if requested <= 0 or operation.deadline_expired:
            return
        stats = self._prefetch_outcome_stats
        hit = max(0, min(operation.storage_hit_count, requested))
        if revoked:
            if hit > 0:
                stats["revoked_insufficient"] += 1
            else:
                stats["revoked_full_miss"] += 1
        miss = requested - hit
        stats["l3_demand_requests"] += 1
        stats["l1l2_miss_tokens"] += requested
        stats["l3_miss_tokens"] += miss

    def prefetch_outcome_stats_snapshot(self) -> dict:
        stats = self._prefetch_outcome_stats.copy()
        if self._l3_write_on_host_evict:
            stats.update(self._l3_tier_stats)
            stats["wb_inflight_tokens"] = sum(self._write_behind_inflight.values())
        return stats

    def _prefetch_occupied_span(
        self, prefetch_key, host_indices, *, operation=None
    ) -> int:
        """Occupancy units held by a prefetch: cache mode reserves the
        requested span at enqueue; buffer mode grants at hit-alloc, sized
        to the allocation (0 while still querying / parked)."""
        if self.host_memory_mode == "buffer_only":
            if (
                operation is not None
                and operation.buffer_host_occupied_units is not None
            ):
                return operation.buffer_host_occupied_units
            return len(host_indices) if host_indices is not None else 0
        return len(prefetch_key)

    def _alloc_prefetch_aux_staging(
        self, info: _OngoingPrefetch, hit_tokens: int
    ) -> bool:
        """Bind the aux staging (SWA window, mamba state) next to the KV staging;
        all pools or none, so a fetch never launches half-staged."""
        cc = self.cache_controller
        hit_pages = hit_tokens // self.page_size
        taken: list[PoolTransfer] = []
        for ct, transfers in info.comp_xfers.items():
            for transfer in transfers:
                if transfer.host_indices is not None or transfer.indices_from_pool:
                    continue
                entry = cc.mem_pool_host.entry_map.get(transfer.name)
                pool_page_size = (
                    entry.host_pool.page_size if entry is not None else self.page_size
                )
                num_tokens = min(len(transfer.keys or ()), hit_pages) * pool_page_size
                if num_tokens == 0:
                    continue
                host_indices = self.components[ct].alloc_prefetch_staging(num_tokens)
                if host_indices is None:
                    if (
                        self.enable_storage_metrics
                        and self.storage_metrics_collector is not None
                    ):
                        self.storage_metrics_collector.log_prefetch_aux_alloc_failed_tokens(
                            num_tokens
                        )
                    cc.append_host_mem_release(extra_pools=taken)
                    for t in taken:
                        t.host_indices = None
                    return False
                transfer.host_indices = host_indices
                taken.append(transfer)
        return True

    def _trim_buffer_prefetch_full_head(
        self,
        request: CacheRequestHandle,
        info: _OngoingPrefetch,
        operation,
        full_match_len: int,
        hit_tokens: int,
    ) -> tuple[_OngoingPrefetch, int, int]:
        """Drop FULL pages the hit-time rematch found on device; trailing aux
        transfers keep the query's endpoint so SWA still fetches its window."""
        # A capacity-deferred hit comes back already trimmed; size its sidecars
        # from the pre-trim boundary or the SWA staging comes up short.
        original_hit_tokens = (
            operation.sidecar_hit_pages * self.page_size
            if operation.sidecar_hash_values is not None
            else hit_tokens
        )
        trim_tokens = min(hit_tokens, max(0, full_match_len - operation.storage_start))
        if trim_tokens == 0:
            return info, hit_tokens, original_hit_tokens
        assert trim_tokens % self.page_size == 0

        old_key = info.prefetch_key
        prefix_ctx = self.buffer_pipeline._prefetch_prefix_ctx[request]
        prefix_tokens, extra_key, cache_salt = prefix_ctx
        # Prefix context excludes the boundary token; the suffix owns it even
        # when all FULL pages are trimmed and only sidecars remain to fetch.
        new_prefix_tokens = prefix_tokens + list(old_key.token_ids[:trim_tokens])
        self.buffer_pipeline._prefetch_prefix_ctx[request] = (
            new_prefix_tokens,
            extra_key,
            cache_salt,
        )
        info = info._replace(
            prefetch_key=RadixKey(
                old_key.raw_token_ids()[trim_tokens:],
                extra_key=old_key.extra_key,
                is_bigram=old_key.is_bigram,
                cache_salt=old_key.cache_salt,
            )
        )
        self.ongoing_prefetch[request] = info
        self.cache_controller.trim_prefetch_full_head(operation, trim_tokens)
        # Labeled at admission: FULL reusable only with the fetched aux tail is a
        # storage hit there, not device_covered.
        return info, hit_tokens - trim_tokens, original_hit_tokens

    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="dropped")
        info = self.ongoing_prefetch.get(request)
        if info is None:
            return
        # The op is retired without an IO transfer, so retire its hicache root
        # span now (idempotent with the zero-hit finish in prefetch_thread_func).
        self.cache_controller._finish_op_trace(info.operation)
        # Every revoke path runs before the bounce alloc, so buffer mode
        # holds no occupancy here; post-alloc aborts go through
        # _abandon_attempt instead.
        assert info.host_indices is None or self.host_memory_mode != "buffer_only"
        self._retire_ongoing_prefetch(
            request, None, [x for xfers in info.comp_xfers.values() for x in xfers]
        )

    def _drain_storage_control_queues_impl(
        self,
        n_storage_hit: Optional[int],
        n_ack_prefetch: Optional[int],
        n_backup: Optional[int],
        n_release: Optional[int],
        extra_release_counts: Optional[dict[PoolName, int]],
        log_metrics: bool,
    ) -> None:
        cc = self.cache_controller
        write_back = self._storage_write_back
        acks_taken_at_entry = 0 if write_back is None else write_back.acks_taken
        lag = self._pp_lag if self._pp_lag is not None and self._pp_lag.index else None

        def _drain_queue(q: Queue[T], n: Optional[int]) -> Iterator[T]:
            """If n is None, consume all items from the queue.
            Otherwise, consume n items from the queue.  Blocking if there are no enough n items.

            In TP, each rank consumes the a minimal number of items of all ranks.
            In PP, each rank consumes the exact number of items of PP0.  Refer to _pp_sync for more details.

            This prevents TP/PP divergence.
            """
            if n is None:
                while not q.empty():
                    item = q.get()
                    yield item
            else:
                slot = None if lag is None else lag.index.get(id(q))
                for _ in range(n):
                    # Block when there are not enough elements.
                    # All TP/PP ranks must consume the same number of elements.
                    if slot is None:
                        item = q.get()
                    else:
                        # Lagged count: this rank reported the item as produced (I3).
                        try:
                            item = q.get_nowait()
                        except Empty:
                            lag.empty_get(slot)
                            item = q.get()
                        lag.take(slot, item)
                    yield item

        buffer_mode = self.host_memory_mode == "buffer_only"

        def _try_alloc_storage_hit(operation) -> bool:
            """Allocate the hit-sized bounce and launch the transfer.
            Returns False when staging pressure defers the allocation
            (buffer mode parks and retries; cache mode revokes)."""
            request = operation.handle
            info = self.ongoing_prefetch.get(request)
            hit_tokens = operation.storage_hit_count
            if info is None:
                return True  # aborted/cleaned; nothing to retry
            if operation.is_terminated():
                self.revoke_pending_prefetch(request)
                return True

            if buffer_mode and cc.prefetch_rate_limited():
                # Pool is load-saturated: hold the KNOWN hit until staged
                # prefetches ahead of us are consumed. The op stays in
                # ongoing_prefetch, so wait_complete keeps gating admission.
                return False
            if buffer_mode:
                # IO commit pins the splice base; a parked op held no pin, so a
                # moved or vanished anchor is detected (and recovered) here.
                anchor, full_match_len = self.buffer_pipeline.try_lock_anchor(
                    request, operation.storage_hit_count
                )
                if anchor == "anchor_lost":
                    self._prefetch_outcome_stats["declined_anchor_lost"] += 1
                    self._handle_storage_prefetch_anchor_loss(request)
                    return True
                if anchor == "cap_busy":
                    # Other prefetches hold the budget; ours fits once they
                    # drain, so park rather than launch this one unprotected.
                    return False
                if anchor == "unservable":
                    # The device prefix is resident but unreadable; the
                    # request recomputes and heals it instead of splicing.
                    self._prefetch_outcome_stats["declined_unservable_prefix"] += 1
                    logger.info(
                        "HiCache prefetch declined req=%s reason=unservable_prefix "
                        "device_prefix=%d hit=%d",
                        request.rid,
                        full_match_len,
                        hit_tokens,
                    )
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="unservable_prefix"
                    )
                    self.revoke_pending_prefetch(request)
                    return True
                if self.buffer_pipeline.staged_span_covered(
                    request, operation.storage_hit_count
                ):
                    # Live tree already covers the span: nothing left to
                    # splice, so skip the storage read.
                    self._prefetch_outcome_stats["declined_device_covered"] += 1
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="device_covered"
                    )
                    self.revoke_pending_prefetch(request)
                    return True
                info, hit_tokens, aux_hit_tokens = self._trim_buffer_prefetch_full_head(
                    request, info, operation, full_match_len, hit_tokens
                )
                return self.buffer_pipeline.allocate_and_queue_prefetch(
                    operation, info, hit_tokens, aux_hit_tokens
                )
            aux_hit_tokens = hit_tokens

            # Hybrid pools (SWA / Mamba) are trailing-window aligned, so a
            # shortened recovery boundary may be invalid in storage; only
            # full-only models may truncate the prefix to fit host capacity.
            allow_partial = not info.comp_xfers
            host_indices, alloc_len = cc.allocate_storage_hit(
                operation,
                hit_tokens,
                allow_partial=allow_partial,
                min_tokens=self.prefetch_threshold if allow_partial else hit_tokens,
                evict_host=self.evict_host,
            )
            if host_indices is None:
                self._finish_storage_prefetch(
                    request, fulfilled_tokens=0, reason="host_capacity"
                )
                self.revoke_pending_prefetch(request)
                self.storage_prefetch_retries.poll_miss(
                    request.rid, operation.storage_start + operation.storage_hit_count
                )
                self._log_storage_prefetch_deferred(
                    max(alloc_len, aux_hit_tokens), "host_capacity"
                )
                return True
            if not self._alloc_prefetch_aux_staging(info, aux_hit_tokens):
                # Same outcome as a KV shortfall: nothing stays staged.
                cc.append_host_mem_release(host_indices=host_indices)
                self._finish_storage_prefetch(
                    request, fulfilled_tokens=0, reason="host_capacity"
                )
                self.revoke_pending_prefetch(request)
                self.storage_prefetch_retries.poll_miss(
                    request.rid, operation.storage_start + operation.storage_hit_count
                )
                self._log_storage_prefetch_deferred(
                    max(alloc_len, aux_hit_tokens), "host_capacity"
                )
                return True

            self._resolve_storage_prefetch_tokens(
                request, hit_tokens - alloc_len, reason="host_capacity"
            )
            operation.storage_hit_count = alloc_len
            operation.hash_value = operation.hash_value[: alloc_len // self.page_size]
            operation.host_indices = host_indices
            self.ongoing_prefetch[request] = info._replace(host_indices=host_indices)
            cc.prefetch_buffer.put(operation)
            return True

        def _drain_and_alloc_storage_hit():
            # Parked hits first (FIFO fairness with retries; buffer only).
            if buffer_mode:
                parked = self.buffer_pipeline.pending_hit_allocs
                while parked:
                    if not _try_alloc_storage_hit(parked[0]):
                        break
                    parked.popleft()
            for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):
                self._invalidate_absent_from_hit_query(operation)
                request = operation.handle
                hit_tokens = operation.storage_hit_count
                info = self.ongoing_prefetch.get(request)
                if self._prefetch_timing is not None:
                    self._prefetch_timing.record("hit_drain", request.rid,
                                                 agreed_tokens=hit_tokens,
                                                 retired=info is None,
                                                 local_miss=operation.local_miss_terminated)
                if info is None:
                    if hit_tokens > 0:
                        self.discard_storage_prefetch_accounting(request)
                    if operation.local_miss_terminated:
                        # The agreed (zero) hit is the L3 verdict a drained miss records.
                        self._account_prefetch_outcome(operation, revoked=True)
                    continue
                if hit_tokens > 0:
                    self._record_storage_prefetch_hit(request, hit_tokens)
                if operation.is_terminated():
                    # A storage miss can retry; a policy deadline cannot.
                    if hit_tokens > 0:
                        reason = None
                        if operation.deadline_expired:
                            reason = "deadline"
                        elif hit_tokens < self.prefetch_threshold:
                            reason = "below_threshold"
                        self._finish_storage_prefetch(
                            request, fulfilled_tokens=0, reason=reason
                        )
                    # The published (rank-agreed) hit count is the L3 verdict;
                    # without this, store misses never reach l3_miss_tokens.
                    self._account_prefetch_outcome(operation, revoked=True)
                    if not operation.deadline_expired:
                        self.storage_prefetch_retries.poll_miss(request.rid)
                    self.revoke_pending_prefetch(request)
                    continue
                if hit_tokens < self.prefetch_threshold:
                    # Below-threshold hits are not worth the transfer.
                    self._account_prefetch_outcome(operation, revoked=True)
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="below_threshold"
                    )
                    self.storage_prefetch_retries.poll_miss(request.rid)
                    self.revoke_pending_prefetch(request)
                    continue
                self._account_prefetch_outcome(operation, revoked=False)
                # A parked hit keeps its turn: a newer hit must not take the
                # staging or anchor budget the parked head is waiting for.
                parked_ahead = buffer_mode and bool(
                    self.buffer_pipeline.pending_hit_allocs
                )
                if parked_ahead or not _try_alloc_storage_hit(operation):
                    # Counted once at first parking, not per retry tick.
                    self._prefetch_outcome_stats["declined_rate_limited"] += 1
                    self.buffer_pipeline.pending_hit_allocs.append(operation)

        def _drain_ack_prefetch():
            for ack in _drain_queue(cc.ack_prefetch_queue, n_ack_prefetch):
                operation = ack.operation
                info = self.ongoing_prefetch.get(operation.handle)
                is_current = info is not None and info.operation is operation
                if ack.completed_tokens is not None:
                    if is_current:
                        assert operation.completed_tokens <= ack.completed_tokens
                        operation.completed_tokens = ack.completed_tokens
                if ack.pool_hits is not None:
                    if is_current:
                        operation.pool_storage_result.update_extra_pool_hit_pages(
                            ack.pool_hits
                        )
                        operation.pool_transfers_done = True
                if ack.completed_req:
                    if is_current:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if operation.ack_releases_incomplete_host_indices:
                        cc.append_host_mem_release(
                            operation.host_indices[operation.completed_tokens :],
                            (
                                operation.pool_transfers
                                if not operation.pool_transfers_done
                                else None
                            ),
                        )

        def _drain_backup():
            drained = 0
            n = n_backup
            if write_back is not None and n:
                # A write-back wait inside this drain took acks off the queue
                # front; they count against the n agreed before it.
                n = max(0, n - (write_back.acks_taken - acks_taken_at_entry))
            write_back_acks = []
            for operation in _drain_queue(cc.ack_backup_queue, n):
                drained += 1
                if buffer_mode:
                    # Storage write acked: free the staging.
                    self.buffer_pipeline.finish_storage_write_ack(operation.id)
                else:
                    entry = self.ongoing_backup.pop(operation.id, None)
                    if entry is not None:
                        node_id, lock_params = entry
                        self.dec_host_lock_ref(node_id, lock_params)
                    if write_back is not None:
                        write_back_acks.append(operation)
                    if (
                        self._l3_tier_final is not None
                        and operation.id in self._write_behind_inflight
                    ):
                        self._l3_tier_final.written_tokens += operation.completed_tokens
                    self._write_behind_inflight.pop(operation.id, None)
                    # Added unconditionally: completed_tokens can diverge across ranks on
                    # backend failure and a divergent belief desyncs the rank collectives.
                    if operation.hash_value:
                        self.storage_existence_cache.pool(PoolName.KV).add(
                            operation.hash_value
                        )
                    for transfer in operation.pool_transfers or ():
                        if transfer.keys:
                            self.storage_existence_cache.pool(transfer.name).add(
                                transfer.keys
                            )
                if (
                    log_metrics
                    and self.enable_storage_metrics
                    and self.storage_metrics_collector is not None
                ):
                    self.storage_metrics_collector.log_backuped_tokens(
                        operation.completed_tokens
                    )
            if write_back_acks:
                # n is None only on the unsynchronized detach/shutdown drain.
                write_back.on_backup_acks(write_back_acks, synced=n is not None)
            return drained

        def _drain_release():
            host_indices_list = []
            released_tokens = 0
            for host_indices in _drain_queue(cc.host_mem_release_queue, n_release):
                host_indices_list.append(host_indices)
                released_tokens += len(host_indices)
            if host_indices_list:
                cc.mem_pool_host.free(torch.cat(host_indices_list, dim=0))
            return len(host_indices_list), released_tokens

        def _drain_extra_release():
            drained: dict[PoolName, tuple[int, int]] = {}
            if not extra_release_counts:
                return drained
            for pool_name, limit in extra_release_counts.items():
                release_queue = cc.extra_host_mem_release_queues.get(pool_name)
                if release_queue is None:
                    continue
                host_indices_list = []
                released_tokens = 0
                for host_indices in _drain_queue(release_queue, limit):
                    host_indices_list.append(host_indices)
                    released_tokens += len(host_indices)
                if host_indices_list:
                    cc.mem_pool_host.free(
                        torch.cat(host_indices_list, dim=0), pool=pool_name
                    )
                drained[pool_name] = (len(host_indices_list), released_tokens)
            return drained

        _drain_and_alloc_storage_hit()
        _drain_ack_prefetch()
        _drain_backup()
        _drain_release()
        _drain_extra_release()

    def drain_storage_control_queues(self) -> None:
        cc = self.cache_controller
        extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
        extra_pool_names = list(extra_release_queues)
        local_qsize_list = [
            cc.prefetch_hit_queue.qsize(),
            cc.ack_prefetch_queue.qsize(),
            cc.ack_backup_queue.qsize(),
            cc.host_mem_release_queue.qsize(),
            *[
                extra_release_queues[pool_name].qsize()
                for pool_name in extra_pool_names
            ],
        ]
        qsizes = torch.tensor(
            local_qsize_list,
            dtype=torch.int,
        )
        self._all_reduce(qsizes, torch.distributed.ReduceOp.MIN)
        qsize_list = list(map(int, qsizes.tolist()))
        n_storage_hit, n_ack_prefetch, n_backup, n_release = qsize_list[:4]
        extra_release_counts = {
            pool_name: count
            for pool_name, count in zip(extra_pool_names, qsize_list[4:])
        }
        self._drain_storage_control_queues_impl(
            n_storage_hit=n_storage_hit,
            n_ack_prefetch=n_ack_prefetch,
            n_backup=n_backup,
            n_release=n_release,
            extra_release_counts=extra_release_counts,
            log_metrics=True,
        )

    def enable_pp_lagged_drain(self, mode: str) -> None:
        self._pp_lag = PPLaggedDrain(self.pp_rank, self.pp_size, mode)

    def pp_lag_mark(self) -> Optional[list[int]]:
        """Last stage: [epoch, *ring min] for the release consensus to PP0."""
        return None if self._pp_lag is None else self._pp_lag.mark

    def pp_lag_note_mark(self, mark: list) -> None:
        if self._pp_lag is not None and self._pp_lag.index:
            self._pp_lag.note_mark(mark)

    def drain_storage_control_queues_local(self) -> None:
        """Drain the storage control queues without cross-rank synchronization.

        For the detach / shutdown path, where best-effort cleanup matters more than
        keeping the drained counts identical across ranks. The prefetch-hit queue is
        deliberately skipped: servicing it would allocate host pages for a prefetch
        that can no longer complete.
        """
        cc = self.cache_controller
        # The storage queues are created by the controller when the storage threads
        # start, so they are still None when a backend was never attached.
        if cc is None or cc.prefetch_hit_queue is None:
            return
        self._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=None,
            n_release=None,
            extra_release_counts={
                name: None for name in cc.extra_host_mem_release_queues
            },
            log_metrics=False,
        )

    # ---- HiCache: Storage backend lifecycle (delegated) ----

    def attach_storage_backend(
        self,
        storage_backend: str,
        storage_backend_extra_config_json: Optional[str] = None,
        served_model_name: Optional[str] = None,
        hicache_storage_prefetch_policy: Optional[str] = None,
        hicache_write_policy: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Attach (enable) the HiCache storage backend at runtime."""
        if self._storage_attachment is None:
            return (
                False,
                "HiCache is not initialized; launch with "
                "--enable-hierarchical-cache to attach a storage backend.",
            )
        return self._storage_attachment.attach(
            storage_backend=storage_backend,
            storage_backend_extra_config_json=storage_backend_extra_config_json,
            served_model_name=served_model_name,
            hicache_storage_prefetch_policy=hicache_storage_prefetch_policy,
            hicache_write_policy=hicache_write_policy,
        )

    def detach_storage_backend(self) -> tuple[bool, str]:
        """Detach (disable) the HiCache storage backend at runtime."""
        if self._storage_attachment is None:
            return False, "HiCache storage backend is not initialized."
        return self._storage_attachment.detach()

    def shutdown(self) -> None:
        """Best-effort auto-detach of the storage backend on process shutdown."""
        if self._storage_write_back is not None:
            try:
                self._storage_write_back.finish(reason="exit")
            except Exception:
                logger.exception("HiCache L3 write-back: final stats failed.")
        if self._l3_tier_final is not None:
            try:
                self._l3_tier_final.finish(reason="exit")
            except Exception:
                logger.exception("HiCache L3 write-on-host-evict: final stats failed.")
        if self._storage_attachment is not None:
            self._storage_attachment.shutdown()

    def clear_storage_backend(self) -> bool:
        if self._storage_attachment is None:
            return False
        ok = self._storage_attachment.clear()
        if ok:
            # L3 is empty now: every storage-presence belief is stale, and a
            # retained positive would skip that page's backup forever.
            self.storage_existence_cache.clear()
        return ok

    # ---- HiCache: Async Event Management ----

    def _count_ready_acks(self, ack_queue) -> int:
        ready_count = 0
        for ack in ack_queue:
            if not ack.finish_event.query():
                break
            ready_count += 1
        return ready_count

    def _sync_hicache_ready_counts(
        self,
    ) -> tuple[int, int, tuple[int, ...], tuple[PoolName, ...]]:
        cc = self.cache_controller
        extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
        extra_pool_names = tuple(extra_release_queues) if self.enable_storage else ()
        if cc is None or (self.pp_rank > 0 and self.host_memory_mode != "buffer_only"):
            write_acks = 0
            load_acks = 0
            # Zero placeholders shaped like PP0's slots: _pp_sync hands the
            # received tensor back in place, so all ranks must build the same
            # length or PP1+ would recv into a mismatched buffer.
            storage_queue_sizes = (
                (0,) * (4 + len(extra_pool_names)) if self.enable_storage else ()
            )
        else:
            write_acks = self._count_ready_acks(cc.ack_write_queue)
            load_acks = self._count_ready_acks(cc.ack_load_queue)
            storage_queue_sizes = (
                (
                    cc.prefetch_hit_queue.qsize(),
                    cc.ack_prefetch_queue.qsize(),
                    cc.ack_backup_queue.qsize(),
                    cc.host_mem_release_queue.qsize(),
                    *(extra_release_queues[name].qsize() for name in extra_pool_names),
                )
                if self.enable_storage
                else ()
            )

        lag = self._pp_lag
        lag_slots: list[int] = []
        if lag is not None and self.enable_storage and cc is not None and cc.ack_backup_queue is not None:
            lag.begin(cc, extra_pool_names, self._storage_write_back)
            if self.pp_rank == 0:
                storage_queue_sizes, lag_slots = lag.pp0_counts(storage_queue_sizes)
            else:
                lag_slots = lag.placeholder()
        else:
            lag = None

        # Piggybacked TP check: [digest, -digest] MIN-reduces to [min, -max],
        # equal iff reclaim victim order matched on every rank.
        digest = self.tree_core.write_back_duplicate_reclaim_digest
        exchange = self._shm_count_exchange() if lag is None else None
        if exchange is not None:
            values = [write_acks, load_acks, *storage_queue_sizes, *fold_u64(digest)]
            # Storage adds a count per extra host pool; a row wider than the table
            # takes the gloo reduce below.
            if len(values) <= exchange.width:
                rows = exchange.allgather(values)
                assert all(row[-2:] == rows[0][-2:] for row in rows), (
                    "write_back duplicate-reclaim victims diverged across TP ranks"
                )
                mins = [min(col) for col in zip(*rows)]
                return mins[0], mins[1], tuple(mins[2:-2]), extra_pool_names
        ready_counts = torch.tensor(
            [
                write_acks,
                load_acks,
                *storage_queue_sizes,
                *lag_slots,
                digest,
                -digest,
            ],
            dtype=torch.int64,
            device="cpu",
        )
        fold = None
        if lag is not None and self.pp_rank > 0:
            offset = 2 + len(storage_queue_sizes)
            fold = lambda data: data.copy_(
                torch.tensor(lag.fold_values(data.tolist(), offset), dtype=torch.int64)
            )
        if self.host_memory_mode == "buffer_only" and self.pp_size > 1:
            self._all_reduce_attn_groups(ready_counts, torch.distributed.ReduceOp.MIN)
        elif self.pp_counts_piggyback:
            ready_counts = self._piggyback_ready_counts(ready_counts, fold)
        else:
            self._all_reduce(ready_counts, torch.distributed.ReduceOp.MIN, fold)

        count_values = list(map(int, ready_counts.tolist()))
        assert digest == count_values[-2] and digest == -count_values[-1], (
            "write_back duplicate-reclaim victims diverged across PP/TP ranks"
        )
        n_sizes = len(storage_queue_sizes)
        sizes = tuple(count_values[2 : 2 + n_sizes])
        if lag is not None:
            lag.after_sync(count_values[2 + n_sizes : -2], sizes)
        return (
            count_values[0],
            count_values[1],
            sizes,
            extra_pool_names,
        )

    def _piggyback_ready_counts(self, ready_counts: torch.Tensor, fold=None) -> torch.Tensor:
        """Same values as _all_reduce: PP0 reduces over its attention TP/CP ranks
        and every later stage adopts PP0's result, here taken from the request
        relay received earlier in the same loop iteration."""
        if self.pp_rank == 0:
            self._all_reduce_attn_groups(ready_counts, torch.distributed.ReduceOp.MIN)
            counts = ready_counts.tolist()
        else:
            assert self.pp_counts_in, "HiCache ready counts missing from the PP relay"
            counts = self.pp_counts_in.popleft()
            ready_counts = torch.tensor(counts, dtype=torch.int64, device="cpu")
            if fold is not None:
                fold(ready_counts)
                counts = ready_counts.tolist()
        if self.pp_rank + 1 < self.pp_size:
            self.pp_counts_out.append(counts)
        return ready_counts

    def _shm_count_exchange(self) -> Optional[ShmTagExchange]:
        # Only the single-group, single-stage layout; anything else keeps the gloo reduce.
        if self.pp_size > 1 or self.cache_controller is None:
            return None
        groups = [
            g
            for g in (self.attn_cp_group, self.attn_tp_group)
            if g is not None and torch.distributed.get_world_size(group=g) > 1
        ]
        if len(groups) > 1:
            return None
        group = (
            groups[0] if groups else (self.tp_group if self.tp_world_size > 1 else None)
        )
        # Across hosts the leaders' all_gather beats an all-rank gloo reduce (measured at TP8);
        # the request broadcast stays on gloo there, a one-source broadcast does not gain.
        return get_shm_exchange(group, "hicache", multihost=True)

    def wb_relaxed_fence_unmet(self) -> list[str]:
        """Cache-side conditions of the relaxed fence's safety argument that
        this cache does not meet (see Scheduler._enable_wb_relaxed_fence)."""
        cc = self.cache_controller
        checks = (
            ("hicache-write-policy write_back", cc.write_policy == "write_back"),
            ("PD prefill", get_disagg().disaggregation_mode == "prefill"),
            ("python tree core", self._tree_core_backend == "python"),
            (
                "a Full-only tree (no SWA / Mamba)",
                not self.is_swa_enabled and not self.is_mamba_enabled,
            ),
            ("no cache linker", self.linker is None),
            ("host cache mode", self.buffer_pipeline is None),
        )
        return [name for name, ok in checks if not ok]

    def enable_wb_relaxed_fence(self) -> None:
        self._wb_relaxed = True
        self._wb_fence_stats = WriteBackFenceStats()
        self.cache_controller.wb_fence_stats = self._wb_fence_stats
        if os.environ.get("SGLANG_HICACHE_ASYNC_WB_ACK", "0") == "1":
            if self.buffer_pipeline is not None:
                raise ValueError("SGLANG_HICACHE_ASYNC_WB_ACK needs host cache mode")
            self._async_wb_ack = True
            self.cache_controller.async_wb_ack = True
            self.cache_controller.deferred_wb_acks = []
            logger.info("HiCache write_back eviction: async ack on (SGLANG_HICACHE_ASYNC_WB_ACK)")
        logger.info(
            "HiCache write_back eviction: relaxed D2H fence on "
            "(SGLANG_ENABLE_HICACHE_WB_EVICT_RELAXED_FENCE)"
        )

    def _defer_eviction_write_acks(self) -> None:
        """writing_check(write_back=True) for eviction victims without the CPU wait:
        submit, commit each write to the tree now (so the victims can be demoted and
        their rows freed), keep the host copies host-locked, and defer the host-side
        work (L3 pin, unlock, metrics) to _drain_deferred_wb_acks. Streams that reuse
        the freed rows wait on the latest ack's event on the GPU (wait_wb_done)."""
        cc = self.cache_controller
        self._drain_deferred_wb_acks(before=cc.launch_seq)
        stats = self._wb_fence_stats
        if self._wb_evict_relaxed_fence():
            self._wb_check_relaxed_victims(cc.write_queue)
            stats.note_submit(cc.write_queue, relaxed=True)
            cc.start_writing(fence_event=cc.forward_start_event)
        else:
            stats.note_submit(cc.write_queue, relaxed=False)
            cc.start_writing()
        for ack in cc.ack_write_queue:
            cc.last_wb_done_event = ack.finish_event
            host_parts = [
                self._finish_write_through_tree_part(ack_id)
                for ack_id in ack.node_ids
                if ack_id in self.ongoing_write_through
            ]
            cc.deferred_wb_acks.append((cc.launch_seq, ack, host_parts))
        cc.ack_write_queue.clear()
        assert not self.ongoing_write_through, list(self.ongoing_write_through)

    def _finish_write_through_tree_part(self, ack_id: int):
        lock_node_id, lock_params, publish_node_ids = self.ongoing_write_through.pop(
            ack_id
        )
        self.tree_core.finish_write_through(publish_node_ids, ack_id)
        if lock_params is not None:
            self.dec_lock_ref(lock_node_id, lock_params)
        # Until the copy lands, its host rows must not be evicted, reused or read by L3.
        host_locks = [
            (node_id, self.inc_host_lock_ref(node_id).to_dec_params())
            for node_id in publish_node_ids
        ]
        return publish_node_ids, host_locks

    def _drain_deferred_wb_acks(self, before: Optional[int] = None) -> None:
        """Finish deferred eviction acks submitted before launch ``before`` (all if
        None). Decided by launch count only, never by event state, so every rank
        drains the same acks; the wait is normally already satisfied."""
        cc = self.cache_controller
        if cc is None or not cc.deferred_wb_acks:
            return
        keep = []
        for tag, ack, host_parts in cc.deferred_wb_acks:
            if before is not None and tag >= before:
                keep.append((tag, ack, host_parts))
                continue
            if self._wb_fence_stats is None:
                ack.finish_event.synchronize()
            else:
                self._wb_fence_stats.timed_sync(ack.finish_event)
            for publish_node_ids, host_locks in host_parts:
                for node_id, params in host_locks:
                    self.dec_host_lock_ref(node_id, params)
                if self.enable_storage and self._storage_write_back is not None:
                    self._storage_write_back.pin(publish_node_ids)
                elif self.enable_storage and not self._l3_write_on_host_evict:
                    for node_id in publish_node_ids:
                        self.write_backup_storage(node_id)
            self._log_write_ack_metrics(ack)
        cc.deferred_wb_acks = keep

    def _wb_evict_relaxed_fence(self) -> bool:
        """With the fence on: whether device-eviction victims may fence their
        D2H on the latest PP launch's forward-start event instead of the whole
        forward stream.

        A victim holds no lock, and in this profile a lock drops only after the
        host saw the forward that wrote the pages finish; the in-flight forward
        writes only its own requests' new pages or a chunked checkpoint, which
        its request keeps locked.
        """
        return (
            self.cache_controller.forward_start_event is not None
            # Re-read: a PD role switch keeps this cache and flips the mode.
            and get_disagg().disaggregation_mode == "prefill"
        )

    def _wb_check_relaxed_victims(self, ops: list[CacheOperation]) -> None:
        """Fail loud before a relaxed-fence copy: a source node that is locked
        (a request or load-back may still write it) or pending under a copy
        outside this submission must not be read without the forward fence."""
        queued = {node_id for op in ops for node_id in op.node_ids}
        for node_id in queued:
            node = self.tree_core.node_by_id(node_id)
            locks = [cd.lock_ref for cd in node.component_data]
            pending = node.write_through_pending_id
            if any(locks) or (pending is not None and pending not in queued):
                raise RuntimeError(
                    f"relaxed write_back fence: node {node_id} has lock_ref "
                    f"{locks} / pending write {pending}; refusing the copy"
                )

    def _flush_queued_writes_fenced(self) -> None:
        # Writes queued before eviction keep the full fence; the relaxed submit
        # must not carry them.
        cc = self.cache_controller
        if cc.write_queue:
            self._wb_fence_stats.note_submit(cc.write_queue, relaxed=False)
            cc.start_writing()

    def writing_check(
        self,
        write_back: bool = False,
        finish_count: Optional[int] = None,
        relaxed_fence: bool = False,
    ) -> None:
        """Poll write-through completions. Only device-eviction victims pass
        ``relaxed_fence`` (see _wb_evict_relaxed_fence)."""
        cc = self.cache_controller
        if cc is None:
            return
        if self._async_wb_ack:
            self._drain_deferred_wb_acks(before=cc.launch_seq)

        if write_back:
            # Blocking: submit what is still queued, then wait for every ack.
            stats = self._wb_fence_stats
            if relaxed_fence and self._wb_evict_relaxed_fence():
                self._wb_check_relaxed_victims(cc.write_queue)
                stats.note_submit(cc.write_queue, relaxed=True)
                cc.start_writing(fence_event=cc.forward_start_event)
            else:
                if stats is not None:
                    stats.note_submit(cc.write_queue, relaxed=False)
                cc.start_writing()
            while self.ongoing_write_through:
                for ack in cc.ack_write_queue:
                    if stats is None:
                        ack.finish_event.synchronize()
                    else:
                        stats.timed_sync(ack.finish_event)
                    for ack_id in ack.node_ids:
                        if ack_id in self.ongoing_write_through:
                            self._finish_write_through_ack(ack_id)
                    self._log_write_ack_metrics(ack)
                cc.ack_write_queue.clear()
                assert len(self.ongoing_write_through) == 0
            return

        if finish_count is None:
            # Every rank must enter the all_reduce below; ongoing_write_through can
            # diverge across ranks (e.g. write_backup returning 0 on a subset).
            finish_count = 0
            if self.pp_rank == 0:
                finish_count = self._count_ready_acks(cc.ack_write_queue)
            finish_count_tensor = torch.tensor(
                finish_count, dtype=torch.int, device="cpu"
            )
            self._all_reduce(finish_count_tensor, torch.distributed.ReduceOp.MIN)
            finish_count = finish_count_tensor.item()

        # Process completed acks
        while finish_count > 0:
            ack = cc.ack_write_queue.pop(0)
            if self._wb_fence_stats is None:
                ack.finish_event.synchronize()
            else:
                self._wb_fence_stats.timed_sync(ack.finish_event)
            for ack_id in ack.node_ids:
                self._finish_write_through_ack(ack_id)
            self._log_write_ack_metrics(ack)
            finish_count -= 1

    def _log_write_ack_metrics(self, ack: HiCacheAck) -> None:
        """Record D->H backup volume and duration for a completed write ack."""
        if self.metrics_collector is None:
            return
        for pool, num_tokens in (ack.num_tokens_by_pool or {}).items():
            if num_tokens > 0:
                self.metrics_collector.increment_backup_num_tokens(
                    num_tokens=num_tokens, pool=pool
                )
        if ack.num_bytes > 0:
            self.metrics_collector.increment_backup_num_bytes(ack.num_bytes)
        if ack.timing_enabled:
            duration_ms = ack.start_event.elapsed_time(ack.finish_event)
            self.metrics_collector.observe_backup_duration(duration_ms / 1000.0)

    def loading_check(self, finish_count: Optional[int] = None) -> None:
        """Poll load-back completions."""
        cc = self.cache_controller
        if cc is None:
            return
        if finish_count is None:
            # Every rank must enter the all_reduce below; ongoing_load_back can
            # diverge across ranks.
            finish_count = 0
            if self.pp_rank == 0:
                finish_count = self._count_ready_acks(cc.ack_load_queue)
            # Piggybacked TP check: [digest, -digest] MIN-reduces to [min, -max],
            # equal iff reclaim victim order matched on every rank.
            digest = self.tree_core.write_back_duplicate_reclaim_digest
            sync_tensor = torch.tensor(
                [finish_count, digest, -digest], dtype=torch.int64, device="cpu"
            )
            self._all_reduce(sync_tensor, torch.distributed.ReduceOp.MIN)
            finish_count = int(sync_tensor[0].item())
            assert sync_tensor[1].item() == -sync_tensor[2].item(), (
                "write_back duplicate-reclaim victims diverged across TP ranks"
            )

        while finish_count > 0:
            ack = cc.ack_load_queue.pop(0)
            ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                if (
                    self.buffer_pipeline is not None
                    and self.buffer_pipeline.try_finish_load_back(ack_id)
                ):
                    continue
                if self._mamba_host_only_checkpoint():
                    entry = self.ongoing_load_back[ack_id]
                    node, lock_params, host_lock_params = entry.pop(0)
                    if not entry:
                        del self.ongoing_load_back[ack_id]
                else:
                    node, lock_params, host_lock_params = self.ongoing_load_back.pop(
                        ack_id
                    )
                self.dec_lock_ref(node, lock_params)
                self.dec_host_lock_ref(node, host_lock_params)
                # Unpin the loaded nodes; host copies stay as reclaimable duplicates.
                self.tree_core.finish_load_back(node)

            if self.metrics_collector is not None:
                for pool, num_tokens in (ack.num_tokens_by_pool or {}).items():
                    if num_tokens > 0:
                        self.metrics_collector.increment_load_back_num_tokens(
                            num_tokens=num_tokens, pool=pool
                        )
                if ack.num_bytes > 0:
                    self.metrics_collector.increment_load_back_num_bytes(ack.num_bytes)
                if ack.timing_enabled:
                    duration_ms = ack.start_event.elapsed_time(ack.finish_event)
                    self.metrics_collector.observe_load_back_duration(
                        duration_ms / 1000.0
                    )
            finish_count -= 1

    def _mamba_host_only_checkpoint(self) -> bool:
        comp = self.components.get(ComponentType.MAMBA)
        if comp is None:
            return False
        return comp._mamba_host_only_checkpoint()

    # ---- HiCache: Scheduler Entry Points ----

    @rank_consensus(same_params=["params.host_hit_length"])
    def init_load_back(
        self,
        params: InitLoadBackParams,
    ) -> Optional[tuple[int, NodeId]]:
        """None means admission retries without committing a load: buffer
        mode, or a host-only anchor whose previous load-back is still in flight."""
        if self.buffer_pipeline is not None:
            return self.buffer_pipeline.init_load_back(params)
        best_match_node_id = params.best_match_node
        mem_quota = params.mem_quota
        req = params.req
        assert req is not None
        if self.linker is not None and self.linker.has_hit(req.rid):
            return self.linker.load_back(req)
        last_best_match_device_node_id = req.last_node

        if (
            self.tree_core.is_full_device_evicted(best_match_node_id)
            or params.host_hit_length > 0
            or (
                req is not None
                and (
                    req.swa_host_hit_length > 0
                    or req.mamba_host_hit_length > 0
                    or req.auxiliary_swa_host_hit_length > 0
                )
            )
        ):
            # ongoing_load_back is keyed by anchor. A host-only mamba
            # checkpoint stays off the device after its load, so another
            # request can reach this anchor before the first H->D is acked.
            if (
                self._mamba_host_only_checkpoint()
                and best_match_node_id in self.ongoing_load_back
            ):
                return None
            if self.load_back(best_match_node_id, mem_quota, req=req):
                new_indices = self.tree_core.collect_full_device_indices(
                    best_match_node_id, last_best_match_device_node_id
                )
                if new_indices.numel() == 0:
                    return 0, last_best_match_device_node_id

                logger.debug(
                    "init_load_back success: loaded %d tokens for node %d",
                    len(new_indices),
                    best_match_node_id,
                )
                return len(new_indices), best_match_node_id

        return 0, last_best_match_device_node_id

    def load_back_is_cache_owned(self) -> bool:
        # Linker-loaded slots stay request-owned until the load succeeds.
        # Keep cache_protected_len unchanged so failed loads can be freed.
        return self.linker is None

    def finish_external_linker_loads(self, reqs: list[Req]) -> list[Req]:
        """Wait for the external-linker loads of the batch that just ran and
        return the requests whose KV did not land, marked so their output is
        dropped and their KV never reaches the tree. Their slots are private
        (see :meth:`UnifiedCacheLinkerWrapper.load_back`), so nothing else read
        them."""
        if self.linker is None:
            return []
        failed_rids = set(self.linker.finish_loads())
        return self._discard_failed_loads(reqs, failed_rids)

    @property
    def external_linker_finishes_itself(self) -> bool:
        return self.linker is not None and self.linker.finishes_itself

    def forget_started_external_loads(self) -> None:
        """A linker that finishes itself: the batch's forward is launched;
        nothing waits for its loads here."""
        self.linker.forget_started_loads()

    def drop_failed_external_loads(self, reqs: list[Req]) -> list[Req]:
        """A linker that finishes itself: at the batch's result, after its
        forward completed and before any of its KV is sent, the requests whose
        load failed, marked as :meth:`finish_external_linker_loads` marks them.
        No wait: the linker answers from its loads' recorded outcome."""
        failed_rids = set(self.linker.failed_loads([req.rid for req in reqs]))
        return self._discard_failed_loads(reqs, failed_rids)

    def failed_external_loads(self, reqs: list[Req]) -> list[Req]:
        """The requests of ``reqs`` whose load failed, unmarked (see
        :meth:`drop_failed_external_loads`)."""
        failed_rids = set(self.linker.failed_loads([req.rid for req in reqs]))
        return [req for req in reqs if req.rid in failed_rids] if failed_rids else []

    # Cached at linker attachment; reading the feature flag never calls a property.
    external_linker_recomputes_failed_loads = False
    _configure_void_recompute = None

    def void_failed_external_load(self, req: Req) -> None:
        """A request whose load failed computes again instead of aborting: its
        KV never reaches the tree and the failure is read once."""
        if not req.skip_radix_cache_insert:
            self.linker.void_insert_rids.add(req.rid)
        req.skip_radix_cache_insert = True
        self.linker.unverified_load_rids.discard(req.rid)

    def forget_failed_external_load(self, req: Req) -> bool:
        """The request computes again: the linker forgets the failed load
        (``UnifiedCacheLinker.load_requeued``). True: the void turned its
        radix insert off; it goes back on once the void KV is released."""
        if self.linker is None:
            return False
        self.linker.cache_linker.load_requeued(req.rid)
        if req.rid not in self.linker.void_insert_rids:
            return False
        self.linker.void_insert_rids.discard(req.rid)
        return True

    def _discard_failed_loads(self, reqs: list[Req], failed_rids) -> list[Req]:
        failed = [req for req in reqs if req.rid in failed_rids]
        if failed:
            from sglang.srt.managers.req_types import FINISH_ABORT

            for req in failed:
                req.skip_radix_cache_insert = True
                req.request_discard(
                    FINISH_ABORT(
                        "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE
                    )
                )
        return failed

    def discard_failed_loads(self, failed: list[Req]) -> list[Req]:
        if failed:
            from sglang.srt.managers.req_types import FINISH_ABORT

            for req in failed:
                req.skip_radix_cache_insert = True
                req.request_discard(
                    FINISH_ABORT(
                        "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE
                    )
                )
        return failed

    def check_hicache_events(self) -> None:
        """Called per scheduler step to poll async HiCache events."""
        if self.linker is not None:
            finish_counts = torch.tensor(
                [self.linker.num_completed_offloads()],
                dtype=torch.int,
                device="cpu",
            )
            self._all_reduce_attn_groups(finish_counts, torch.distributed.ReduceOp.MIN)
            offload_count = int(finish_counts.item())
            local_successes = self.linker.take_completed_offloads(offload_count)
            if local_successes:
                successes = torch.tensor(local_successes, dtype=torch.int, device="cpu")
                self._all_reduce_attn_groups(successes, torch.distributed.ReduceOp.MIN)
                self.linker.commit_completed_offloads(
                    [bool(success) for success in successes.tolist()]
                )
            self.linker.check_prefetch_events()
            return

        # Reap the previous round's PP-sync sends before issuing new ones.
        self._drain_async_work()
        # Backups queued outside process_batch_result: the chunked-prefill stash
        # in get_next_batch_to_run, abort_request, and the PD prefill release.
        self.flush_pending_backups()

        (
            write_finish_count,
            load_finish_count,
            storage_queue_sizes,
            extra_pool_names,
        ) = self._sync_hicache_ready_counts()
        self.writing_check(finish_count=write_finish_count)
        self.loading_check(finish_count=load_finish_count)

        if self.enable_storage and storage_queue_sizes:
            n_storage_hit, n_ack_prefetch, n_backup, n_release = storage_queue_sizes[:4]
            extra_release_counts = {
                pool_name: count
                for pool_name, count in zip(extra_pool_names, storage_queue_sizes[4:])
            }
            self._drain_storage_control_queues_impl(
                n_storage_hit=n_storage_hit,
                n_ack_prefetch=n_ack_prefetch,
                n_backup=n_backup,
                n_release=n_release,
                extra_release_counts=extra_release_counts,
                log_metrics=True,
            )
            if self._pp_lag is not None and self._pp_lag.index:
                self._pp_lag.after_drain()
        if self._l3_write_on_host_evict:
            self._write_behind_host_tail()
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.flush_pending_writes()
        if self.enable_storage_metrics and self.storage_metrics_collector is not None:
            storage_metrics = self.cache_controller.storage_backend.get_stats()
            if storage_metrics is None:
                storage_metrics = StorageMetrics()
            if not hasattr(storage_metrics, "prefetch_stats"):
                storage_metrics.prefetch_stats = self.prefetch_outcome_stats_snapshot()
            self.storage_metrics_collector.log_storage_metrics(storage_metrics)

    def flush_pending_backups(self) -> None:
        """Submit pending D2H backups as a merged operation."""
        if self.linker is not None or self.cache_controller is None:
            return
        if self._wb_fence_stats is not None:
            self._wb_fence_stats.note_submit(
                self.cache_controller.write_queue, relaxed=False
            )
        self.cache_controller.start_writing()

    def ready_to_load_host_cache(self) -> int:
        """Notify the cache controller to start the KV cache loading."""
        if self.linker is not None:
            return self.linker.start_layer_wise_loading()
        # Once per prefill batch on every rank: ages the existence beliefs.
        self._belief_batch += 1
        self.storage_existence_cache.set_step(self._belief_batch)
        if self.cache_controller is not None:
            return self.cache_controller.start_loading()
        return 0

    def is_load_back_event_done(self, consumer_index: int) -> bool:
        """Return True after this rank's load-back event is complete."""
        if consumer_index < 0 or self.cache_controller is None:
            return True

        finish_event = self.cache_controller.layer_done_counter.events[
            consumer_index
        ].finish_event
        return finish_event.query()

    def has_free_load_back_slot(self) -> bool:
        """Acks are reaped in lockstep, so every rank agrees on this."""
        cc = self.cache_controller
        return len(cc.ack_load_queue) < cc.layer_done_counter.num_counters

    # ---- Query / Inspection APIs ----
    # These APIs exist for compatibility with other RadixTree implementations.
    # TODO: simplify and consolidate in a future refactor.

    @property
    def sliding_window_size(self):
        return self._sliding_window_size

    def swa_reprefill_tail_tokens(self, req=None) -> int:
        """Tokens at the end of a matched prefix to re-prefill because their SWA
        cannot be reused as is.

        unified_kv keeps SWA in a per-request ring (state_slot/pos) the tree never
        stores, so a reused window would read another request's stale slots; a
        host pool restores exact contents instead. Decoder SWA bounded replay
        writes late-layer window KV only for an extend's tail rows, so a matched
        prefix may lack it; a streaming turn borrowing its own record has it.
        """
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        swa = self.component_of(TREE_WINDOW)
        if swa is None or not swa.sliding_window_size:
            return 0
        if self.decoder_swa_bounded_replay and not self.session.will_lend_record(req):
            return swa.sliding_window_size
        if not is_unified_kv_triton():
            return 0
        if self.tree_core.has_swa_host_pool:
            return 0
        return swa.sliding_window_size

    def window_retain_size(self, component: str) -> int:
        """Resolved retained history used by this window's readers and cache."""
        return self.components[ComponentType[component]].sliding_window_size

    def swa_retain_floor(self, req, *, window=None) -> int | None:
        if not self.is_mamba_enabled or self._sliding_window_size is None:
            return None
        checkpoint = req.kv.mamba_last_track_seqlen
        if checkpoint is None:
            return None
        return checkpoint - (self._sliding_window_size if window is None else window)

    def kv_storage(self):
        """The storage the tree's values are rows of, and its effects go to."""
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)

    def _index_slots(self, tree_slots) -> None:
        """Each family's slot id: the tree names a slot by its family, never by
        a kind (one slot per family; several windows would list more)."""
        self._family_slot_ids: dict[str, ComponentType] = {}
        for slot in tree_slots:
            self._family_slot_ids.setdefault(slot.family, ComponentType[slot.component])
            if slot.component == "SWA":
                self._family_slot_ids[slot.family] = ComponentType.SWA

    def slot_id(self, family: str) -> Optional[ComponentType]:
        """The id of the tree's slot of ``family``; None when it has none."""
        return self._family_slot_ids.get(family)

    def component_of(self, family: str) -> Optional[TreeComponent]:
        """The component keeping the tree's slot of ``family``, if any."""
        slot_id = self._family_slot_ids.get(family)
        return None if slot_id is None else self.components[slot_id]

    def supports_swa(self) -> bool:
        return self.is_swa_enabled

    def supports_auxiliary_swa(self) -> bool:
        return ComponentType.AUXILIARY_SWA in self.components

    def window_retention(self, req):
        return tuple(
            (
                slot,
                component.sliding_window_size,
                self.swa_retain_floor(req, window=component.sliding_window_size),
            )
            for slot, component in self.components.items()
            if isinstance(component, SWAComponent)
        )

    def supports_mamba(self) -> bool:
        return self.is_mamba_enabled

    # ---- Session radix cache API (delegates to composed UnifiedSessionRefTracker) ----

    def open_radix_session(self, session_id: str) -> Optional[int]:
        return self.session_refs.open_radix_session(session_id)

    def ensure_session_generation(self, session_id: str) -> int:
        return self.session_refs.ensure_session_generation(session_id)

    def release_radix_session(self, session_id: str) -> int:
        return self.session_refs.release_radix_session(session_id)

    # ---- Streaming session API (delegates to self.session) ----

    def release_session(self, session_id: str) -> None:
        self.session.release_session(session_id)

    def session_records(self) -> dict[str, ReqKvInfo]:
        return {sid: slot.kv for sid, slot in self.session.slots.items()}

    def retained_window_tokens(self) -> int:
        return 0 if self.uocr_doc_reuse is None else self.uocr_doc_reuse.held_tokens()

    def retained_window_req_count(self) -> int:
        return (
            0 if self.uocr_doc_reuse is None else len(self.uocr_doc_reuse.held_slots())
        )

    def enable_uocr_doc_reuse(self, doc_reuse: DocReuse) -> None:
        """Let Unlimited-OCR v2 document windows reuse their predecessor's KV."""
        self.uocr_doc_reuse = doc_reuse
        self.session.uocr_doc_reuse = doc_reuse

    def evictable_size(self) -> int:
        return self.tree_core.evictable_size()

    def protected_size(self) -> int:
        return self.full_protected_size()

    def full_evictable_size(self) -> int:
        return self.tree_core.full_evictable_size()

    def full_protected_size(self) -> int:
        return self.tree_core.full_protected_size() + (
            self.linker.prefetch_size(PoolName.KV) if self.linker is not None else 0
        )

    def swa_evictable_size(self) -> int:
        return self.tree_core.swa_evictable_size()

    def auxiliary_swa_evictable_size(self) -> int:
        if ComponentType.AUXILIARY_SWA not in self.components:
            return 0
        return self.tree_core.component_evictable_size(ComponentType.AUXILIARY_SWA)

    def mamba_evictable_size(self) -> int:
        return self.tree_core.mamba_evictable_size()

    def swa_protected_size(self) -> int:
        return self.tree_core.swa_protected_size() + (
            self.linker.prefetch_size(PoolName.SWA) if self.linker is not None else 0
        )

    def mamba_protected_size(self) -> int:
        return self.tree_core.mamba_protected_size() + (
            self.linker.prefetch_size(PoolName.MAMBA) if self.linker is not None else 0
        )

    def total_size(self) -> tuple[int, int]:
        return self.tree_core.total_size()

    def all_values_flatten(self) -> torch.Tensor:
        return self.tree_core.all_values_flatten()

    def all_mamba_values_flatten(self) -> torch.Tensor:
        return self.tree_core.all_mamba_values_flatten()

    def available_and_evictable_str(self) -> str:
        # TODO(zhangmj): need more detailed log info for session reference.
        if self.supports_swa():
            full_available_size = self.token_to_kv_pool_allocator.full_available_size()
        else:
            full_available_size = self.token_to_kv_pool_allocator.available_size()
        full_evictable = self.tree_core.component_evictable_size(BASE_COMPONENT_TYPE)
        lines = [
            f"Available full tokens: {full_available_size + full_evictable} "
            f"(full_available_size={full_available_size} + full_evictable_size_={full_evictable})"
        ]
        for ct in self.tree_components:
            if ct == BASE_COMPONENT_TYPE:
                continue
            if ct.is_swa:
                available_size = self.token_to_kv_pool_allocator.swa_available_size()
            elif ct.is_mamba:
                available_size = (
                    self.token_to_kv_pool_allocator.state_slots.available_size()
                )
            else:
                continue

            lines.append(
                f"Available {ct}: {available_size + self.tree_core.component_evictable_size(ct)} "
                f"(available_size={available_size} + component_evictable_size_={self.tree_core.component_evictable_size(ct)})"
            )
        return "\n".join(lines) + "\n"

    def sanity_check(self):
        """Verify tree invariants.

        TODO(hzh): This method has relatively high latency; simplify the
        check logic once the tree implementation stabilizes.
        """
        # Skip when streaming sessions hold tree locks: the check asserts
        # all nodes are unlocked during idle, which streaming sessions break
        # by design (each slot holds a lock on its prefix across turns).
        if self.session.any_holding_kv():
            return

        # Pass ongoing ops as lightweight (id, node_id) pairs so the tree core
        # can resolve + validate them without reaching into Controller state.
        if self.buffer_pipeline is not None:
            ongoing_write_through = [
                (nid, entry.intent.snapshot.node_id)
                for nid, entry in self.buffer_pipeline.ongoing_write_through.items()
            ]
        else:
            ongoing_write_through = [
                (nid, wt.node_id) for nid, wt in self.ongoing_write_through.items()
            ]
        ongoing_load_back = []
        for nid, lb in self.ongoing_load_back.items():
            receipts = lb if isinstance(lb, list) else (lb,)
            ongoing_load_back.extend((nid, receipt.node_id) for receipt in receipts)
        self.tree_core.sanity_check(ongoing_write_through, ongoing_load_back)

    def pretty_print(self) -> None:
        self.tree_core.pretty_print()

    # ---- TreeCore state delegation ----
    # The facade re-exposes tree-owned config (page_size, enable_storage, ...) so its
    # own coordination methods and external callers read them off the cache.

    # ``page_size`` keeps a setter: StreamingSession forwards assignment onto its
    # inner cache (the PrefixCacheTrait surface).
    @property
    def page_size(self):
        return self.tree_core.page_size

    @page_size.setter
    def page_size(self, value) -> None:
        self.tree_core.page_size = value

    @property
    def enable_storage(self):
        return self.tree_core.enable_storage

    @enable_storage.setter
    def enable_storage(self, value) -> None:
        self.tree_core.enable_storage = value

    @property
    def write_through_threshold(self):
        return self.tree_core.write_through_threshold

    @write_through_threshold.setter
    def write_through_threshold(self, value) -> None:
        self.tree_core.write_through_threshold = value

    @property
    def is_write_back(self):
        return self.tree_core.is_write_back

    @is_write_back.setter
    def is_write_back(self, value) -> None:
        self.tree_core.is_write_back = value

    @property
    def device(self):
        return self.tree_core.device

    @property
    def root_node(self):
        return self.tree_core.root_node

    def take_events(self):
        # Drain the KV event queue from the TreeCore.
        return self.tree_core.take_events()

    def resolve_node_handle(self, node_handle):
        """Look up the node object from its NodeId.

        TODO(Jialin): Remove after the Unified Radix Cache split.
        """
        if isinstance(node_handle, int):
            return self.tree_core.node_by_id(node_handle)
        # Internal callers (and the session sentinel / None) pass a non-int through.
        return node_handle

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        if self.uocr_doc_reuse is not None:
            # A reused window's prefix was copied into fresh slots on no tree
            # path; the match only reported its length.
            indices = self.uocr_doc_reuse.prefix_device_indices(req)
            if indices is not None:
                return indices
        root = self.root_node_handle(req.extra_key)
        path = self.tree_core.collect_full_device_indices(req.last_node, root)
        if self.linker is not None:
            tail = self.linker.private_load_indices.get(req.rid)
            if tail is not None:
                path = torch.cat([path, tail])
        assert len(path) >= req.prefix_len, (req.rid, len(path), req.prefix_len)
        return path[: req.prefix_len]

    def path_device_indices(self, node: NodeId) -> torch.Tensor:
        return self.tree_core.collect_full_device_indices(node, self.root_node_handle())

    def root_node_handle(self, extra_key: Optional[str] = None) -> NodeId:
        """The root's NodeId -- URC match results carry NodeIds."""
        return self.tree_core.root_node_handle(extra_key)

    def dfs_weight_order(self, node_handles: Sequence[NodeId]) -> list[int]:
        return self.tree_core.dfs_weight_order(node_handles)
