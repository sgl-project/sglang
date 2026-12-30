from __future__ import annotations

import atexit
import json
import logging
import threading
import time
import zlib
from array import array
from collections import OrderedDict, deque
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import replace
from http import HTTPStatus
from queue import Queue
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterator,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar,
)

import msgspec
import torch

from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import isend_outside_profiler
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.managers.cache_controller import CacheOperation, UnfinishedLoadError
from sglang.srt.managers.load_snapshot import PrefetchLoadStats
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    fold_u64,
    get_shm_exchange,
)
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
    LoadBackGeneration,
    LoadBackToken,
    MatchPrefixParams,
    MatchResult,
    TreeLock,
    evictable_by_sub_pool,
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
from sglang.srt.mem_cache.capacity import owner_rows_ready
from sglang.srt.mem_cache.common import RetractionBackup
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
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
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.plan import (
    TREE_BLOCK,
    TREE_STATE,
    TREE_TOKEN,
    TREE_WINDOW,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_events import StorageEventReducer, page_rows
from sglang.srt.mem_cache.storage_key_binding import storage_key_to_event_hashes
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.cache_action import (
    BackupKV,
    CacheAction,
    ComponentAction,
    FreeComponentDeviceSlot,
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
    UpdatePendingBackupOnNodeSplit,
    unpack_device_kv_slots,
)
from sglang.srt.mem_cache.unified_cache.component_type import tree_slot_ids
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
from sglang.srt.mem_cache.unified_cache.linker_attachment import LinkerAttachment
from sglang.srt.mem_cache.unified_cache.session_ref_tracker import (
    UnifiedSessionRefTracker,
)
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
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
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity
from sglang.srt.observability.metrics_collector import (
    StorageMetrics,
    StorageMetricsCollector,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_model,
    get_observability,
    get_parallel,
)
from sglang.srt.session.streaming_session import StreamingSession, is_virtual_node
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import get_device_module
from sglang.srt.utils.poll_timer import PollTimer

if TYPE_CHECKING:
    from sglang.srt.managers.kv_hints import KvHintsEnvelope
    from sglang.srt.managers.cache_controller import HiCacheAck
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        BaseEvictionResult,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.l2_transfer import TransferCompletion
    from sglang.srt.mem_cache.pool_host import PoolEntry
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
device_module = get_device_module()

# A drain is an object gather over the attention groups whatever its size,
# so residency events coalesce this long instead of gathering every step.
_STORAGE_KV_EVENT_DRAIN_INTERVAL_S = 0.1
# Arbitrary; far above the few rounds a stage takes to report in a new epoch.
_STORAGE_UNREPORTED_WARN_ROUNDS = 1000
# Port, host length, host bytes (an IPv6 literal fits).
_PP_STORE_ADDRESS_SLOTS = 2 + 64
# Arbitrary; failed ticks in a row before PP0 escalates to one error.
_PP_STORE_OPEN_ERROR_TICKS = 100


class _PPSyncAddressRelay:
    """PPConsensusStore's PP-group handle: sends PP0's address down the HiCache
    PP-sync channel in tick order. A collective would make PP0 wait for stages
    that receive the attach only after PP0's tick (PD prefill forwards it later)."""

    def __init__(self, cache: UnifiedRadixCache):
        self._cache = cache
        self.exchanged = False
        self.address: Optional[tuple[str, int]] = None

    def broadcast_object(self, obj, src=0):
        data = torch.zeros(_PP_STORE_ADDRESS_SLOTS, dtype=torch.int64)
        if obj is not None:
            host = list(obj[0].encode())
            data[0], data[1] = obj[1], len(host)
            data[2 : 2 + len(host)] = torch.tensor(host)
        self._cache._pp_sync(data)
        self.exchanged = True
        port, size = data[:2].tolist()
        if port == 0:
            raise RuntimeError("PP0 has no HiCache PP store this tick")
        self.address = (bytes(data[2 : 2 + size].tolist()).decode(), port)
        return self.address


class _OngoingWriteThrough(NamedTuple):
    """Tracks an in-flight D→H write-through operation."""

    node_id: NodeId
    lock_params: Optional[DecLockRefParams]
    publish_node_ids: list[NodeId]


class _NodeBackupSpec(NamedTuple):
    """One node's pending D->H backup: its transfers and the lock it holds."""

    node_id: NodeId
    lock_params: Optional[DecLockRefParams]
    device_value: torch.Tensor
    comp_xfers: dict[ComponentType, list[PoolTransfer]]
    publish_node_ids: list[NodeId]
    # Owner of the first Full KV page under logical-page KV sharding; None
    # without sharding or without Full KV to back up.
    rotation_phase: Optional[int]


class _OngoingLoadBack(NamedTuple):
    """Tracks an in-flight H→D load-back operation."""

    node_id: NodeId
    lock_params: DecLockRefParams
    host_lock_params: DecLockRefParams


class _StoragePrefetchWait(msgspec.Struct):
    timer: PollTimer = msgspec.field(default_factory=PollTimer)
    timeout_s: float = 0.0
    # Rank-agreed verdict of the per-tick vote; admission polls only read it.
    expired: bool = False


class _OngoingPrefetch(NamedTuple):
    """Tracks an in-flight storage→host prefetch operation."""

    anchor_node_id: NodeId
    prefetch_key: RadixKey
    host_indices: torch.Tensor
    operation: PrefetchOperation
    anchor_lock_params: DecLockRefParams
    comp_xfers: dict[ComponentType, list[PoolTransfer]]
    rotation_base: Optional[int] = None


class UnifiedRadixCache(BasePrefixCache):
    @property
    def supports_media_prefix(self):
        # A configured external linker can reattach to a populated tree after
        # a detach. Keep the legacy namespace for its full lifetime.
        return (
            self._enable_media_prefix
            and self.linker is None
            and self.linker_attachment is None
        )

    # Unlimited-OCR v2 split-document KV reuse; None for every other model.
    uocr_doc_reuse: Optional[DocReuse] = None
    # Whether eviction walks every component in one joint LRU order; set from the
    # eviction policy at construction (a cache built piecemeal walks per component).
    evicts_by_joint_lru: bool = False
    # Cache-mode PP only: replicates each stage's storage-queue totals to PP0.
    # Kept across detach: a stage's close can block in zmq term once PP0's is gone.
    _pp_ready_store: Optional[PPConsensusStore] = None
    # Whether this cache opens that store, in the first tick with storage on.
    _pp_store_expected: bool = False
    # PP0's failed store opens in a row, for one warning and one later error.
    _pp_store_open_failures: int = 0
    # Per-queue counts every stage drained in lockstep this epoch.
    _storage_drained: tuple[int, ...] = ()
    # Bumped by each reset and rank-local drain on every stage; part of each store key.
    _storage_epoch: int = 0
    # PP0's rounds in a row with a silent stage while it has items queued.
    _storage_unreported_rounds: int = 0
    # Whether storage can hold Full KV past its last SWA window, a gap the cache
    # then heals: a buffer-mode Full + SWA cache, resolved in init_hicache.
    _heals_storage_swa_gap: bool = False
    # Set by defer_device_frees: device frees collect here instead.
    _deferred_free_sink: Optional[list] = None
    # Joins the per-shard residency of a backend that publishes KV events;
    # set by _init_storage_kv_events for a backend configured at launch.
    _storage_event_reducer: Optional[StorageEventReducer] = None
    # Whether the reducer joins this rank's shard; a replica's pages go unread.
    _storage_kv_event_shard_in_range: bool = False
    # When this rank last drained; the first pending events are due at once.
    _storage_events_drained_at: float = float("-inf")
    # The attention groups the drain gathers over, resolved on first use.
    _storage_event_groups: Optional[list] = None
    # Set by the scheduler: whether a retraction backup returns before its copies end.
    nonblocking_retraction_backup: bool = False
    linker: Optional[UnifiedCacheLinkerWrapper] = None

    def __init__(
        self,
        params: CacheInitParams,
    ):
        self.req_to_token_pool = params.req_to_token_pool
        self._enable_media_prefix = params.enable_media_prefix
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
        # While a checkpoint inserts a pending SWA branch below interior resume
        # points, the lowest such point: the branch cleanup keeps its window.
        self._swa_branch_frontier: Optional[int] = None
        self._checkpoint_keeps_window = False
        self._keep_window_end: Optional[int] = None
        # Inside `_l1_only_insert`: the radix-key length the insert ends at; the
        # BackupKV node ending there is recorded in `_l1_only_nodes`, whose
        # backups write no SWA window.
        self._l1_only_end: Optional[int] = None
        self._l1_only_nodes: OrderedDict = OrderedDict()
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
        slot_ids = tree_slot_ids(params.tree_slots)
        for slot in params.tree_slots:
            component = component_registry[slot.family](self, params, slot)
            # The family gives the behavior; the slot gives the id it goes by.
            component.component_type = slot_ids[slot.component]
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
        if (
            params.eviction_policy.lower() == "state_cost"
            and TREE_STATE in families
            and params.enable_session_radix_cache
        ):
            raise ValueError(
                "--radix-eviction-policy state_cost does not support "
                "--enable-session-radix-cache on a model with recurrent states"
            )
        # Whether a slot keeps a prefix's recurrent state checkpoints.
        self.is_mamba_enabled = TREE_STATE in families
        # The tree holds no Mamba state; the cache only frees each request's own slot.
        self.request_mamba_only = params.request_mamba_only
        assert not (self.request_mamba_only and self.is_mamba_enabled)
        # Whether the mamba extra (ping-pong) buffer is enabled.
        self.enable_mamba_extra_buffer = (
            params.enable_mamba_extra_buffer if self.is_mamba_enabled else False
        )
        self.decoder_swa_bounded_replay = params.decoder_swa_bounded_replay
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
        self._swa_l3_interval = envs.SGLANG_SWA_L3_CHECKPOINT_INTERVAL.get()
        if self.is_swa_enabled:
            self._validate_swa_checkpoint_intervals()
        # Components execute boundary actions through the tree core.
        for component in self.components.values():
            component.tree_core = self.tree_core

        self.kv_shard_size = page_interleave_shard_size(
            params.token_to_kv_pool_allocator
        )
        if self.kv_shard_size > 1 and not self.tree_core.supports_rotation_base:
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
        # Rounds of PP-sync sends to keep un-waited: the PP loop's own run-ahead,
        # since a gloo send only completes once the next rank posts its recv.
        self.pp_sync_send_window = PPSyncSendWindow(
            params.pp_size + params.pp_async_batch_depth
        )

        # HiCache D↔H defaults (overridden by init_hicache)
        self.cache_controller: Optional[HybridCacheController] = None
        self.host_pool_group = None  # set by attach_hybrid_pool_to_unified_cache
        # Host backups of restores whose host-to-device copies may still be in
        # flight, each with its copy's finish event; their host slots are
        # returned once the copy has finished.
        self._pending_restore_backups: list[tuple[object, RetractionBackup]] = []
        # Finish events of retraction backup copies that may still run.
        self._backup_copy_events: list = []
        # Owns the storage backend lifecycle; built by init_hicache.
        self._storage_attachment: Optional[StorageAttachment] = None
        self.linker: Optional[UnifiedCacheLinkerWrapper] = None
        # Owns the external linker lifecycle; built by the registry.
        self.linker_attachment: Optional[LinkerAttachment] = None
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

        self.reset()
        logger.info(
            f"Init Unified Radix Cache. Components: {self.tree_components}. "
            f"Tree Core: {type(self.tree_core).__name__}"
        )

    def _has_attn_collective_groups(self) -> bool:
        if not torch.distributed.is_initialized():
            return False
        for group in (
            getattr(self, "attn_cp_group", None),
            getattr(self, "attn_tp_group", None),
        ):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                return True
        tp_group = getattr(self, "tp_group", None)
        return (
            getattr(self, "tp_world_size", 1) > 1
            and tp_group is not None
            and torch.distributed.get_world_size(group=tp_group) > 1
        )

    def _all_reduce_attn_groups(self, tensor: torch.Tensor, op):
        if not torch.distributed.is_initialized():
            return
        reduced = False
        for group in (
            getattr(self, "attn_cp_group", None),
            getattr(self, "attn_tp_group", None),
        ):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                torch.distributed.all_reduce(tensor, op=op, group=group)
                reduced = True
        if not reduced and getattr(self, "tp_world_size", 1) > 1:
            tp_group = getattr(self, "tp_group", None)
            if tp_group is not None:
                torch.distributed.all_reduce(tensor, op=op, group=tp_group)

    def _all_reduce(self, data: torch.Tensor, tp_reduce_op: torch.distributed.ReduceOp):
        """
        Synchronize data across all TP and PP ranks.

        In particular, "tp_reduce_op" is performed on all TP ranks of the first PP rank,
        and then the result is propagated to all following PP ranks.

        Must be called in the scheduler thread.
        """
        if self.pp_rank == 0:
            self._all_reduce_attn_groups(data, tp_reduce_op)
        self._pp_sync(data)

    def _pp_sync(
        self, data: torch.Tensor, tag: P2PTag = P2PTag.HICACHE_PP_SYNC
    ) -> None:
        """
        Synchronize data across the PP pipeline, where PPn (n>0) will receive PP0's data.
        """
        if self.pp_size <= 1 or self.pp_group is None:
            return
        if self.pp_rank > 0:
            torch.distributed.recv(
                data,
                group_src=self.pp_rank - 1,
                group=self.pp_group,
                tag=tag,
            )
        if self.pp_rank + 1 < self.pp_size:
            copy_of_data = data.clone()
            send_work = isend_outside_profiler(
                copy_of_data,
                group_dst=self.pp_rank + 1,
                group=self.pp_group,
                tag=tag,
            )
            self.pp_sync_send_window.add((send_work,))

    def init_cache_linker(self, cache_linker: UnifiedCacheLinker) -> None:
        """Attach an external KV store directly to the device pools."""
        if cache_linker.load_mode == "prefetch":
            self.prefetch_stop_policy = cache_linker.prefetch_policy
            (
                _,
                _,
                self.prefetch_timeout_base,
                timeout_per_ki_token,
                _,
            ) = HybridCacheController.parse_storage_backend_extra_config(
                json.dumps(get_memory().unified_cache_external_linker_config)
            )
            self.prefetch_timeout_per_page = (
                self.page_size / 1024 * timeout_per_ki_token
            )
        pp_offload_store = None
        if self.pp_size > 1:
            from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore

            pp_offload_store = PPConsensusStore(
                self.pp_size, self.pp_rank, get_parallel().pp_group
            )
        self.linker = UnifiedCacheLinkerWrapper(
            self, cache_linker, pp_offload_store=pp_offload_store
        )

    def reset(self) -> None:
        if self.linker is not None:
            self.linker.reset()
        self._reset_full()

    def _reset_full(self) -> None:
        """Full reset: destroy entire tree and all state."""
        # In-flight restores still read their host slots; finish them first.
        self._discard_restore_backups()
        # Backup copies still write theirs.
        for event in self._backup_copy_events:
            event.synchronize()
        self._backup_copy_events = []
        # Parked slots go back now: a reap after the pool clear would free them twice.
        self._reap_parked_mamba_slots()
        self.tree_core.reset()
        self.session_refs.reset()

        # Reset Controller.
        self.session.slots.clear()
        self.ongoing_write_through: dict[int, _OngoingWriteThrough] = {}
        # Locked write-through nodes awaiting flush_pending_backups, in queue order.
        self.queued_backups: dict[NodeId, Optional[DecLockRefParams]] = {}
        self._fenced_write_acks: deque[HiCacheAck] = deque()
        self.ongoing_load_back: dict[
            int, _OngoingLoadBack | list[_OngoingLoadBack]
        ] = {}
        self._load_back_meta: dict[
            NodeId, list[tuple[tuple[NodeId, ...], Optional[NodeId]]]
        ] = {}
        self._pending_load_back_nodes: list[NodeId] = []
        self._latest_load_back_token: LoadBackToken = (-1, None)
        self._ack_load_meta: dict[
            int, tuple[int, LoadBackGeneration, tuple[NodeId, ...]]
        ] = {}
        self._failed_load_back_events: set[int] = set()
        self._tainted_spans: list[tuple[NodeId, Optional[NodeId], bool]] = []
        self._tainted_device_nodes: set[NodeId] = set()
        self._quarantined_nodes: set[NodeId] = set()
        self._quarantined_device_slots: list[torch.Tensor] = []
        self.enable_storage = False
        self.prefetch_loaded_tokens_by_reqid: dict[CacheRequestHandle, int] = {}
        self.prefetch_loaded_storage_start_by_reqid: dict[CacheRequestHandle, int] = {}
        # Where storage's Full KV ends for the request, when that is past the
        # last restorable SWA window (see _record_storage_swa_gap).
        self._storage_swa_gap_end_by_reqid: dict[CacheRequestHandle, int] = {}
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
        # Requested KV tokens of each cache-mode storage write in
        # ongoing_backup: the ack drain settles every write at a rank-agreed
        # written prefix of this span (buffer mode reads it from its entry).
        self._backup_requested_tokens: dict[int, int] = {}
        self._restart_storage_totals()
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
        # Several windows rebind on a miss instead of branching.
        self._heals_storage_swa_gap = (
            self.host_memory_mode == "buffer_only"
            and self.is_swa_enabled
            and not self.is_mamba_enabled
            and len(self.window_slots()) == 1
        )
        if self.host_memory_mode == "buffer_only":
            supported = {ComponentType.FULL, ComponentType.MAMBA, *self.window_slots()}
            if not set(self.tree_components) <= supported:
                raise ValueError(
                    "--hicache-host-memory-mode buffer_only supports only "
                    "FULL, window and MAMBA components; got components "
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

        attach_hybrid_pool_to_unified_cache(
            self,
            params,
            server_args,
            load_cache_event=self.load_cache_event,
            storage_backend=storage_backend,
            storage_extra_config=storage_extra_config,
            storage_prefetch_threshold=storage_prefetch_threshold,
        )
        self._init_storage_kv_events()
        # Tag HiCache enablement on the TreeCore.
        if self.cache_controller is not None:
            self.tree_core.set_hicache_enabled()
            if self.supports_swa():
                swa = self.component_of(TREE_WINDOW)
                self.tree_core.has_swa_host_pool = swa._swa_kv_pool_host is not None

        if self.host_memory_mode == "buffer_only":
            self.tree_core.set_host_memory_buffer_only()
            swa = self.component_of(TREE_WINDOW)
            further_windows = tuple(
                self.components[ct] for ct in self.window_slots()[1:]
            )
            validate_buffer_only_stack(
                sidecar_pool_specs=self.sidecar_pool_specs,
                host_pool_group=self.host_pool_group,
                swa_component=swa,
                further_window_components=further_windows,
                storage_prefetch_threshold=storage_prefetch_threshold,
            )
            staging_tokens = self.host_pool_group.anchor_entry.host_pool.logical_size
            context_len = get_model().context_length or 0
            if staging_tokens < context_len:
                logger.warning(
                    "HiCache buffer_only staging buffer holds %d tokens, fewer "
                    "than the %d-token context: storage hits longer than the "
                    "buffer are recomputed. Raise --hicache-size to load them.",
                    staging_tokens,
                    context_len,
                )
            self.buffer_pipeline = self.component_of(TREE_TOKEN).create_buffer_pipeline(
                context_length=get_model().context_length or 0,
                swa_component=swa,
                further_window_components=further_windows,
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
        self._init_mamba_path_cap_counts_host()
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
        self._pp_store_expected = (
            self.pp_size > 1
            and self.pp_group is not None
            and self.host_memory_mode == "cache"
        )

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
        # Storage workers can still read host buffers after requests finish.
        # If a worker cannot stop, retain the buffers instead of freeing them.
        if self.cache_controller is not None:
            self.cache_controller._stop_storage_threads()
        if self.linker is not None:
            self.linker.close()
        if self.host_pool_group is not None:
            # Restore and backup copies still in flight use the host buffers.
            for finish_event, _ in self._pending_restore_backups:
                finish_event.synchronize()
            for event in self._backup_copy_events:
                event.synchronize()
            self.host_pool_group.destroy()

    @rank_consensus(
        same_params=["params"],
        same_results=[
            "result.full_kv_hit_length",
            "sorted(result.window_host_hit_lengths.items())",
        ],
    )
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        # A failed private match can release the row, so capture eligibility
        # before matching. The shared tree always needs its own replay tail.
        private_key = self.decoder_swa_bounded_replay and self.session.will_lend_record(
            params.req
        )
        result = self.session.try_match_prefix(params)
        if result is not None:
            return result
        if private_key:
            end = max(
                0, len(params.key.token_ids) - self.window_reprefill_tail_tokens()
            )
            if end < len(params.key):
                params = replace(params, key=params.key[:end])
        return self._match_tree(params)

    def _match_tree(self, params: MatchPrefixParams) -> MatchResult:
        if getattr(params.req, "eviction_request", None) is not None:
            return self.tree_core.empty_match_result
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
        if not getattr(self, "_in_taint_rematch", False) and (
            getattr(self, "_tainted_spans", None)
            or getattr(self, "_tainted_device_nodes", None)
        ):
            clean_len = self._earliest_tainted_offset(result)
            if clean_len is not None:
                self._in_taint_rematch = True
                try:
                    return self._match_tree(replace(params, key=params.key[:clean_len]))
                finally:
                    self._in_taint_rematch = False
        for component in self._components_tuple:
            result = component.finalize_match_result_in_cache(params, result)
        # Finalizers must not emit actions; the walk's were applied above.
        assert not result.cache_actions
        # Outside the tree a window's host hit goes by its sub-pool's name.
        result = result.with_window_hits_by_sub_pool(self.window_sub_pool_of_slot)
        if (
            params.req is not None
            and params.probe_external
            and self.probes_external_store()
        ):
            result = self.linker.match(params.key, params.req, result)
        if self._heals_storage_swa_gap:
            result = self._branch_at_storage_swa_gap(params, result)
        return result

    def _linker_offload_skip_prefix(self, req: Req, token_ids):
        # Skip uploads delegated to another writer (e.g. PD prefill), keeping local tree inserts.
        # Convert the request's raw-token skip boundary to page-aligned radix-key units.
        if self.linker is None:
            return nullcontext()
        skip_key = RadixKey.from_req(
            req,
            token_ids[: req.linker_offload_skip_prefix_len],
            is_bigram=self.tree_core.is_eagle,
        ).page_aligned(self.page_size)
        return self.linker.skip_offload_prefix(len(skip_key))

    def supports_fast_match_prefix(self) -> bool:
        return self.tree_core.supports_fast_match_prefix()

    def probes_external_store(self) -> bool:
        # PD decode has no linker load-back path; prefetch mode looks up on enqueue.
        return (
            self.linker is not None
            and self.linker.load_mode != "prefetch"
            and get_disagg().disaggregation_mode != "decode"
        )

    def touch_prefix(self, key: RadixKey) -> None:
        # Tree walk only; skips match_prefix's session shortcut, finalizers and linker.
        if self.disable:
            return
        result = self.tree_core.match_prefix(MatchPrefixParams(key=key))
        self._apply_cache_actions(result.cache_actions)

    def supports_prefix_sharing(self) -> bool:
        return not self.disable

    def forwards_kv_hints(self) -> bool:
        controller = self.cache_controller
        return (
            self.enable_storage
            and controller is not None
            and controller.storage_backend is not None
            and controller.storage_backend.consumes_kv_hints()
        )

    def _init_storage_kv_events(self) -> None:
        cc = self.cache_controller
        backend = cc.storage_backend if cc is not None else None
        if backend is None or not backend.publishes_kv_events:
            return
        if self.pp_size > 1 or self.cache_controller.storage_config.dcp_size > 1:
            # PP tickets/placeholders carry no event metadata or column,
            # and the shard math assumes one tree page per published block.
            raise ValueError(
                "A HiCache storage backend that publishes KV events requires "
                "--pp-size 1 and no decode context parallelism."
            )
        in_range = backend.kv_event_shard < backend.kv_event_shard_count
        if self.tree_core.kv_events.enabled and not in_range:
            # The publisher's own pages are the identities it publishes.
            raise ValueError(
                "The rank that publishes KV events must report an in-range "
                "kv_event_shard."
            )
        # Fixed for the worker's lifetime: runtime attach of a publisher is rejected.
        self._storage_event_reducer = StorageEventReducer(backend.kv_event_shard_count)
        self._storage_kv_event_shard_in_range = in_range
        self.tree_core.keep_request_cache_salt()

    @property
    def storage_kv_events_enabled(self) -> bool:
        """Whether the launch-time storage backend publishes its own residency."""
        return (
            self._storage_event_reducer is not None
            and self.cache_controller.storage_backend is not None
        )

    @property
    def builds_storage_kv_event_metadata(self) -> bool:
        """Whether this rank's backup and prefetch IO carries page identities."""
        return self.storage_kv_events_enabled and self._storage_kv_event_shard_in_range

    def storage_kv_event_metadata(self, node_id: NodeId) -> dict:
        """The node's storage page identities, for a backend that publishes them."""
        return self.tree_core.storage_event_metadata(node_id)

    @rank_consensus(
        same_params=["len(params.key)"],
        same_results=["result.prefix_len"],
    )
    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)
        if getattr(self, "_tainted_spans", None) or getattr(
            self, "_tainted_device_nodes", None
        ):
            self._reclaim_tainted_device_nodes()
            if self._tainted_device_nodes and self._key_overlaps_tainted_nodes(
                params.key
            ):
                # A still-locked tainted/quarantined node overlaps this prefix:
                # decline before begin_insert so dedup never frees the caller's
                # valid KV pages or overwrites req_to_token with faulted slots.
                return InsertResult(prefix_len=0, rotation_tail_declined=True)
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
                result = step.result
                if result is not None:
                    # Walk actions flow through the steps; the result is action-free.
                    assert not result.cache_actions
                    if self.linker is not None and not result.rotation_tail_declined:
                        self.linker.publish_inserted_kv(result.last_device_node)
                    return result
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
        if params.mamba_num > 0:
            self._reap_parked_mamba_slots()
        return self._evict(params)

    def _reap_parked_mamba_slots(self) -> None:
        # Host-only checkpoints need the HiCache controller; without it nothing parks.
        if self.cache_controller is not None and self._mamba_host_only_checkpoint():
            # Host-only keeps no device Mamba state in the tree, so the slots a finished
            # request parked (its checkpoint still copying to host) are the only reclaim.
            self.components[ComponentType.MAMBA].reap_parked_slots(force=True)

    @rank_consensus(same_params=True, same_results=True)
    def evict_for_alloc(self, demand: KVDemand) -> EvictResult:
        """Evict so that an allocation of ``demand`` (what it will take, not
        what to evict) can be served.

        By the pool's reclaim discipline: pools sharing their memory reclaim
        the whole demand at once (`reclaim_jointly`). Pools of their own evict
        each component's shortfall (`evict_pool_shortfalls`), and a walk stops
        once its pool can serve its demand: a FULL leaf cascade can free a
        window's or a state's entries too.
        """
        if self.disable:
            return EvictResult()
        if demand.state_slots > 0:
            self._reap_parked_mamba_slots()
        return super().evict_for_alloc(demand)

    def reclaim_jointly(
        self, demand: KVDemand, *, windows_first: bool = False
    ) -> EvictResult:
        allocator = self.token_to_kv_pool_allocator
        demand = demand.completed(allocator.window_pool_names())
        return self._reclaim(
            allocator.page_demands(demand), windows_first=windows_first
        )

    def evict_pool_shortfalls(self, demand: KVDemand) -> EvictResult:
        demand_by_type = {
            ct: n for ct, n in self._demand_by_type(demand).items() if n > 0
        }
        shortfall = {
            ct: n - self._pool_available(ct) for ct, n in demand_by_type.items()
        }
        short = {ct: n for ct, n in shortfall.items() if n > 0}
        if not short:
            return EvictResult()
        return self._evict(
            EvictParams(
                num_tokens=short.get(self.slot_id(TREE_TOKEN), 0),
                window_num_tokens={
                    name: short[ct]
                    for ct, name in self._window_sub_pools_by_slot().items()
                    if ct in short
                },
                mamba_num=short.get(self.slot_id(TREE_STATE), 0),
            ),
            demand={ct: demand_by_type[ct] for ct in short},
        )

    def _demand_by_type(self, demand: KVDemand) -> dict[ComponentType, int]:
        """Per tree component, what an allocation's ``demand`` takes of it."""
        request = {ct: 0 for ct in self.tree_components}
        request[BASE_COMPONENT_TYPE] = demand.full_tokens
        state = self.slot_id(TREE_STATE)
        if state is not None:
            request[state] = demand.state_slots
        for name, tokens in demand.window_tokens.items():
            request[self.window_slot_of(name)] = tokens
        return request

    def reclaim(self, units: dict[str, int]) -> bool:
        self._reclaim(units)
        return self.token_to_kv_pool_allocator.units_fit(
            {n: d for n, d in units.items() if d > 0}
        )

    def _reclaim(
        self, units: dict[str, int], *, windows_first: bool = False
    ) -> EvictResult:
        """Evict cached entries until the allocator can take ``units`` (pages
        per sub-pool, slots for state), and report what was evicted.

        Evicts nothing for a demand that fits now, or that would not fit with
        every evictable entry gone; admission credits the same evictable entries.
        Every walk stops at the first victim after which the demand fits, so the
        victim order is a heuristic. Frees queued in the caller's free group go
        back first: neither the allocator nor the cache sees them as room."""
        allocator = self.token_to_kv_pool_allocator
        result = EvictResult()
        demands = {n: d for n, d in units.items() if d > 0}
        if allocator.fits_after_frees(demands):
            return result
        if not allocator.admits(
            self._units_demand(demands), evictable=evictable_by_sub_pool(self)
        ):
            return result
        owner, windows, state = self._sub_pool_roles()
        if self.evicts_by_joint_lru and allocator.compaction_can_run():
            # joint_lru: one walk over token and window entries by access
            # time, every victim's bytes serving either side, stopping at the
            # first victim after which the demand fits.
            reclaimable = self._reclaimable_units()
            self._evict_units(
                {n: reclaimable.get(n, 0) for n in (owner, *windows)}, demands, result
            )
            return result
        short = {n for n, d in demands.items() if not allocator.units_fit({n: d})}
        spent_first, kept = ({owner}, set(windows))
        if windows_first:
            # FULL prefixes go last, even for a token demand short now.
            spent_first, kept = kept, spent_first
            short -= kept
        order = [short, spent_first, set() if state is None else {state}, kept]
        for names in order:
            if allocator.fits_after_frees(demands):
                break
            reclaimable = self._reclaimable_units()
            self._evict_units(
                {n: reclaimable.get(n, 0) for n in names}, demands, result
            )
        return result

    def _units_demand(self, units: dict[str, int]) -> KVDemand:
        """A demand in the allocator's units (pages, slots for state, units for
        request sub-pools) as the tokens, slots and request rows admission
        prices."""
        allocator = self.token_to_kv_pool_allocator
        page = allocator.page_size
        owner, windows, state = self._sub_pool_roles()
        # Every request sub-pool takes a unit per request row the demand binds.
        request_rows = max(
            (units.get(name, 0) for name in allocator.request_allocators), default=0
        )
        return KVDemand(
            units.get(owner, 0) * page,
            {name: units.get(name, 0) * page for name in windows},
            0 if state is None else units.get(state, 0),
            request_rows,
        )

    def _reclaimable_units(self) -> dict[str, int]:
        """What this cache could free per sub-pool, in the allocator's units:
        pages, slots for the state sub-pool."""
        page = self.token_to_kv_pool_allocator.page_size
        _, _, state = self._sub_pool_roles()
        return {
            name: n if name == state else n // page
            for name, n in evictable_by_sub_pool(self).items()
        }

    def _evict_units(
        self, units: dict[str, int], demands: dict[str, int], result: EvictResult
    ) -> None:
        """Evict ``units`` (pages, slots for state) per sub-pool, the walks
        stopping once the allocator can take ``demands``; add what was
        evicted to ``result``."""
        allocator = self.token_to_kv_pool_allocator
        page = allocator.page_size
        owner, windows, state = self._sub_pool_roles()
        params = EvictParams(
            num_tokens=units.get(owner, 0) * page,
            window_num_tokens={
                name: units[name] * page for name in windows if units.get(name, 0)
            },
            mamba_num=0 if state is None else units.get(state, 0),
        )
        if not (params.num_tokens or params.window_num_tokens or params.mamba_num):
            return
        if params.num_tokens and not windows and self.is_write_back:
            # Evicted as one token target so write-back victims share one copy
            # and wait; a per-victim stop would split it. With state, a victim's
            # checkpoint frees bytes too, so only what no state free serves.
            if state is None:
                target = self._owner_tokens_short(demands, params.num_tokens)
            else:
                target = min(
                    params.num_tokens,
                    allocator.owner_tokens_only_owner_frees_serve(
                        demands.get(owner, 0)
                    ),
                )
            if target:
                result.add(self.evict_until(EvictParams(num_tokens=target)))
                if allocator.fits_after_frees(demands):
                    return
        result.add(
            self.evict_until(
                params, satisfied=lambda: allocator.fits_after_frees(demands)
            )
        )

    def _owner_tokens_short(self, demands: dict[str, int], reclaimable: int) -> int:
        """The fewest token sub-pool tokens, at most ``reclaimable``, whose
        eviction lets the allocator take ``demands`` (pages per sub-pool,
        slots for state); 0 when even all of them would not."""
        allocator = self.token_to_kv_pool_allocator
        page = allocator.page_size
        owner, _, _ = self._sub_pool_roles()
        demand = self._units_demand(demands)

        def fits(pages: int) -> bool:
            return allocator.admits(demand, evictable={owner: pages * page})

        low, high = 1, reclaimable // page
        if high < low or not fits(high):
            return 0
        while low < high:
            mid = (low + high) // 2
            if fits(mid):
                high = mid
            else:
                low = mid + 1
        return low * page

    @rank_consensus(same_params=["params"], same_results=True)
    def evict_until(
        self, params: EvictParams, satisfied: Optional[Callable[[], bool]] = None
    ) -> EvictResult:
        """Evict up to ``params`` per component, stopping at the first victim
        after which ``satisfied`` holds; without ``satisfied``, write-back
        victims are batched behind one copy wait."""
        if self.disable:
            return EvictResult()
        return self._evict(params, satisfied=satisfied)

    def _evict_request_by_type(self, params: EvictParams) -> dict[ComponentType, int]:
        """Per tree component, what ``params`` asks of it."""
        request = {ct: 0 for ct in self.tree_components}
        request[BASE_COMPONENT_TYPE] = params.num_tokens
        state = self.slot_id(TREE_STATE)
        if state is not None:
            request[state] = params.mamba_num
        for name, tokens in params.window_num_tokens.items():
            request[self.window_slot_of(name)] = tokens
        return request

    def _pool_available(self, component_type: ComponentType) -> int:
        """What the component's own pool can serve now: the read a cache over
        pools of their own sizes a component's shortfall against."""
        if component_type == self.slot_id(TREE_TOKEN):
            return self.token_to_kv_pool_allocator.owner_available_size()
        if component_type in self.window_slots():
            return self.window_available_size(
                self.window_sub_pool_of_slot(component_type)
            )
        if component_type == self.slot_id(TREE_STATE):
            return (
                self.token_to_kv_pool_allocator.state_slots.schedulable_available_size()
            )
        raise ValueError(f"Unsupported cache component: {component_type}")

    def _evict(
        self,
        params: EvictParams,
        *,
        demand: Optional[dict[ComponentType, int]] = None,
        satisfied: Optional[Callable[[], bool]] = None,
    ) -> EvictResult:
        if self._deferred_free_sink is not None:
            # Eviction frees only unlocked nodes, never a transfer's pages: apply
            # its frees now, or an allocation that evicts to make room fails.
            sink, self._deferred_free_sink = self._deferred_free_sink, None
            try:
                return self._evict(params, demand=demand, satisfied=satisfied)
            finally:
                self._deferred_free_sink = sink
        if self.disable:
            return EvictResult()
        start_time = time.perf_counter()
        tracker = {ct: 0 for ct in self.tree_components}

        if (
            demand is None
            and self.evicts_by_joint_lru
            and self.token_to_kv_pool_allocator.compaction_can_run()
        ):
            self._evict_by_joint_lru(
                params, tracker, allocation_reclaim_satisfied=satisfied
            )
        else:
            request_by_type = self._evict_request_by_type(params)
            self._evict_components(
                request_by_type, tracker, demand=demand, satisfied=satisfied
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
            mamba_num_evicted=tracker.get(self.slot_id(TREE_STATE), 0),
            window_num_tokens_evicted={
                name: tracker.get(ct, 0)
                for ct, name in self._window_sub_pools_by_slot().items()
            },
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
            if not self.backup_node_for_write_back(node_id):
                logger.warning(
                    "write_back: Mamba checkpoint dropped without backup "
                    "due to host memory pressure, node %d",
                    node_id,
                )
            result = self.tree_core.finish_mamba_state_eviction(node_id)
        elif result.swa_backup_node_id is not None:
            assert component_type in self.window_slots() and result.node_id is None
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
            window_host_pool = self.components[component_type]._swa_kv_pool_host
            if (
                window_host_pool is not None
                and window_host_pool.available_size() < needed
            ):
                self.evict_host(needed, component_type)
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

    def _apply_eviction_result_maybe_quarantined(
        self, result: BaseEvictionResult, *, quarantine: bool
    ) -> None:
        if not quarantine:
            self._apply_eviction_result(result)
            return
        for tensors in result.device_frees.values():
            self._quarantined_device_slots.extend(tensors)
        result.device_frees.clear()
        self._apply_eviction_result(result)

    def _apply_device_eviction(
        self, node_id: NodeId, result: BaseEvictionResult
    ) -> None:
        quarantine = node_id in self._quarantined_nodes
        self._apply_eviction_result_maybe_quarantined(result, quarantine=quarantine)
        if quarantine:
            self._quarantined_nodes.discard(node_id)
            self._tainted_device_nodes.discard(node_id)

    def _linker_eviction_scope(self, node_id: NodeId):
        # Capture the original device rows before the tree removes the node.
        return (
            self.linker.eviction_scope(node_id)
            if self.linker is not None
            else nullcontext()
        )

    def _evict_device_leaf(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> Optional[BackupKV]:
        """Evict one device leaf, consuming its step result; returns the
        deferred write-back BackupKV when one must run before the demote."""
        scope = self._linker_eviction_scope(node_id)
        result = self.tree_core.evict_device_leaf(node_id, self.is_write_back)
        # A write-back request keeps the node resident until demotion.
        if result.backup_kv is None:
            with scope:
                self._apply_device_eviction(node_id, result)
        else:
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
        scope = self._linker_eviction_scope(node_id)
        result = self.tree_core.demote(node_id)
        with scope:
            self._apply_device_eviction(node_id, result)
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
        *,
        demand: Optional[dict[ComponentType, int]] = None,
        satisfied: Optional[Callable[[], bool]] = None,
    ) -> None:
        # Buffer mode: eviction always wins over queued backup intents — a
        # destroyed victim's intent is stale-swept and the content rewrites
        # after its recompute.
        def target_reached(component_type: ComponentType) -> bool:
            if satisfied is not None:
                return satisfied()
            if demand is None or component_type not in demand:
                return False
            # A Full-leaf cascade can release Mamba or SWA state directly.
            return self._pool_available(component_type) >= demand[component_type]

        for ct in self.tree_components:
            request_cnt = request_by_type[ct]
            # FULL reserves and peer-pinned state can delay reuse after an
            # eviction. For allocation requests, stop once the pool has room.
            to_target = (
                (
                    ct == self.slot_id(TREE_TOKEN)
                    or (ct == self.slot_id(TREE_STATE) and self.has_pinned_device_slots)
                )
                and request_cnt > 0
                and demand is not None
                and ct in demand
            )
            # A preceding component may have cascade-evicted this component or,
            # on a shared pool, released enough bytes to satisfy its allocation.
            if target_reached(ct) or (not to_target and tracker[ct] >= request_cnt):
                continue
            walk_quota = request_cnt
            if to_target:
                walk_quota = max(
                    request_cnt,
                    tracker[ct] + self.tree_core.component_evictable_size(ct),
                )
            self._evict_device_walk(
                ct,
                walk_quota,
                request_cnt,
                tracker,
                target_reached,
                demand,
                satisfied,
            )

    def _write_back_batch_tokens(
        self,
        ct: ComponentType,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        demand: Optional[dict[ComponentType, int]],
        satisfied: Optional[Callable[[], bool]],
    ) -> int:
        """Full tokens the walk may leave queued before demoting; 0 (demote
        per victim) when its target is only observable after each demote."""
        if ct != BASE_COMPONENT_TYPE or satisfied is not None:
            return 0
        need = request_cnt - tracker[ct]
        if demand is not None and ct in demand:
            need = min(need, demand[ct] - self._pool_available(ct))
        return max(need, 0)

    def _evict_device_walk(
        self,
        ct: ComponentType,
        walk_quota: int,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        target_reached: Callable[[ComponentType], bool],
        demand: Optional[dict[ComponentType, int]],
        satisfied: Optional[Callable[[], bool]],
    ) -> None:
        """One device-eviction walk: write-back victims queue their copies and
        demotes, then one wait lands the batch. Queued victims count as
        evicted, so the walk takes the per-victim walk's victims in its order.
        One decision can differ: a queued victim's fresh host copy is not
        host-evictable until its demote, so a later victim's host eviction
        takes another entry."""
        pending: list[NodeId] = []
        pending_tokens = 0
        # Nodes whose device slots the queued copies read.
        copied: set[NodeId] = set()

        def batch_need() -> int:
            return self._write_back_batch_tokens(
                ct,
                request_cnt,
                tracker,
                demand,
                satisfied,
            )

        def demote_queued() -> None:
            nonlocal pending_tokens
            self._demote_backed_up(pending, tracker)
            pending_tokens = 0
            copied.clear()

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
                elif (
                    pending
                    and self.tree_core.is_backuped(node_id)
                    and not self.tree_core.needs_incremental_component_backup(node_id)
                ):
                    pending.append(node_id)
                    pending_tokens += self.tree_core.mark_write_back_queued(node_id)
                else:
                    if node_id in copied and self.tree_core.is_backuped(node_id):
                        # Land the batch first: a demote frees slots its copies read.
                        demote_queued()
                    backup_kv = self._evict_device_leaf(node_id, tracker)
                    if backup_kv is not None:
                        written = self._execute_and_commit_kv_backup(
                            backup_kv, write_back=True
                        )
                        if written is None and pending:
                            # Make the queued victims host-evictable, as the
                            # per-victim walk would have by now, and retry once.
                            demote_queued()
                            written = self._execute_and_commit_kv_backup(
                                backup_kv, write_back=True
                            )
                        if written is not None:
                            pending.append(node_id)
                            receipt = self.ongoing_write_through.get(node_id)
                            publish = (
                                receipt.publish_node_ids if receipt is not None else ()
                            )
                            copied.update(publish)
                            pending_tokens += self.tree_core.mark_write_back_queued(
                                node_id, publish
                            )
                        elif self.tree_core.is_backuped(node_id):
                            # Keep host KV even if the component state can't be saved.
                            self._demote(node_id, tracker)
                            logger.warning(
                                "write_back: device-only component state dropped "
                                "without backup due to host memory pressure, node %d",
                                node_id,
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
        if self._can_fence_write_back_on_streams():
            self._fence_write_back_on_streams()
        else:
            self.writing_check(write_back=True)
        for node_id in node_ids:
            self._demote(node_id, tracker)
        node_ids.clear()

    def _evict_by_joint_lru(
        self,
        params: EvictParams,
        tracker: dict[ComponentType, int],
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Evict the oldest token leaves and window entries until the freed
        bytes, cascades included, reach the requested quotas' bytes, or until
        ``allocation_reclaim_satisfied`` holds. Compaction can run, so bytes
        freed on either side serve the other side's allocation."""
        allocator = self.token_to_kv_pool_allocator
        window = self.tree_core.joint_window_type

        def satisfied() -> bool:
            return (
                allocation_reclaim_satisfied is not None
                and allocation_reclaim_satisfied()
            )

        # The tree's one window: whatever window the request names is it.
        target = allocator.shared_bytes(
            params.num_tokens, sum(params.window_num_tokens.values())
        )
        if target <= 0 or satisfied():
            return
        self.tree_core.start_joint_eviction()
        try:
            while (
                allocator.shared_bytes(tracker[BASE_COMPONENT_TYPE], tracker[window])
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
        if written is not None:
            self.writing_check(write_back=True)
            self._demote(node_id, tracker)
        elif self.tree_core.is_backuped(node_id):
            self._demote(node_id, tracker)
            logger.warning(
                "write_back: component state dropped without host backup, node %d",
                node_id,
            )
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
        result = self.tree_core.dec_lock_ref(node_id, params, skip_swa)
        if getattr(self, "_tainted_spans", None) or getattr(
            self, "_tainted_device_nodes", None
        ):
            self._reclaim_tainted_device_nodes()
        return result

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

    def session_windows_cover(
        self, kv: ReqKvInfo, lock: Optional[TreeLock], depth: int
    ) -> bool:
        """Check each window against its original hole and tree lock receipt."""
        for component in self.window_slots():
            size = self.components[component].sliding_window_size
            start = max(0, depth - size)
            if start < kv.cache_protected_len and (
                lock is None
                or lock.swa_released
                or component in lock.receipt.skipped_lock_components
                or component not in lock.receipt.component_lock_uuids
            ):
                return False
            pool = self.window_sub_pool_of_slot(component)
            lo = kv.window_dead_lo(self.logical_page_size)
            if max(start, lo) < min(depth, kv.get_evicted_seqlen(pool)):
                return False
        return True

    def release_swa_prefix_lock(self, req: Req) -> None:
        """The request's window has moved past its prefix: leave the prefix's
        SWA evictable. A session turn releases its slot's lock, once per session."""
        lock = (self.session.borrowed_slot(req) or req).lock
        if len(self.window_slots()) > 1:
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
                result = self.tree_core.dec_window_lock_only(
                    lock.node, ct, lock.receipt
                )
                self._apply_eviction_result(result)
                # The receipt already tracks individually relinquished locks
                # (including state COW sources). Final unlock skips exactly these.
                lock.receipt.skipped_lock_components += (ct,)
            # The lower locks on the node (e.g. Mamba's) go once every window
            # has gone, as a single window's early release takes them with it.
            receipt = lock.receipt
            windows = self.window_slots()
            if any(ct in receipt.component_lock_uuids for ct in windows) and all(
                ct in receipt.skipped_lock_components
                or ct not in receipt.component_lock_uuids
                for ct in windows
            ):
                result, released = self.tree_core.dec_locks_below_windows(
                    lock.node, receipt
                )
                self._apply_eviction_result(result)
                receipt.skipped_lock_components += released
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

    def free_kv_row(
        self,
        kv: ReqKvInfo,
        ranges: list[tuple[int, int]],
        *,
        rotation_base: Optional[int] = None,
    ) -> None:
        # A restore's host-to-device copy may still be writing this row's
        # pages; they must not return to the allocator before it finishes.
        self._finish_restore(kv)
        # Retained windows lie below the window cursor, which the row free
        # treats as already given back.
        self._free_retained_windows(kv)
        if len(self.window_slots()) > 1:
            # Window pools never run under logical-page KV sharding.
            self.kv_storage().free_row(kv, ranges)
        else:
            super().free_kv_row(kv, ranges, rotation_base=rotation_base)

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
        if self._heals_storage_swa_gap:
            # The request already carries its branch point; a retracted one re-queries.
            self._storage_swa_gap_end_by_reqid.pop(req.cache_request_handle, None)
        return self.session.try_cache_finished_req(req)

    @rank_consensus(same_params=["req.rid", "checkpointed"])
    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        if checkpointed:
            return
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(req, is_finished=True)
        self._release_request_mamba(req)

    def _release_request_mamba(self, req: Req) -> None:
        if self.request_mamba_only and req.kv.holds_mamba:
            self.token_to_kv_pool_allocator.state.release(self.req_to_token_pool, req)

    @rank_consensus(same_params=["req.rid", "up_to"])
    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        if self.session.try_checkpoint(req, up_to=up_to, **kwargs):
            return
        boundary_tokens = int(self.tree_core.is_eagle)
        effective_up_to = (
            min(up_to, req.bidir_prefix_len) if req.bidir_prefix_len >= 0 else up_to
        )
        key_len = max(0, effective_up_to - boundary_tokens)
        positions = self._interior_resume_points(req, up_to=key_len)
        above_branch: list[int] = []
        if positions:
            branch = req.swa_branching_seqlen
            if branch is not None:
                # A pending SWA branch truncates any insert that reaches it: insert
                # it on its own, so the first point above it keeps its own window,
                # and keep the branch cleanup off the windows of the points above.
                if req.kv.cache_protected_len < branch < key_len:
                    above_branch = [p for p in positions if p > branch]
                    if above_branch:
                        positions = sorted(set(positions) | {branch})
        interval = self._swa_l3_interval
        window = (
            max(
                self.components[slot].sliding_window_size
                for slot in self.window_slots()
            )
            if interval is not None and self.window_slots()
            else 0
        )
        aligned_end = key_len // self.page_size * self.page_size
        end = aligned_end
        if interval and not self._checkpoint_keeps_window:
            prompt_end = len(req.origin_input_ids) - boundary_tokens
            end = max(aligned_end, prompt_end // self.page_size * self.page_size)

        def l1_only(position: int) -> bool:
            if not window or end - position < window:
                return False
            if not interval:
                return True
            distance_to_next_checkpoint = (-position) % interval
            return distance_to_next_checkpoint >= window

        with self._keeping_window_end(
            aligned_end if self._checkpoint_keeps_window else None
        ):
            with self._branch_frontier(min(above_branch) if above_branch else None):
                for position in positions:
                    # Release retained rows below this point's window before
                    # `_checkpoint_into_tree` runs: duplicate-prefix inserts free
                    # owner Full KV rows (requiring window rows already released)
                    # and rebind `req_to_token` to canonical tree rows.
                    for slot in self.window_slots():
                        comp = self.components[slot]
                        ws = max(
                            self._window_start(position, comp.sliding_window_size),
                            req.kv.cache_protected_len,
                        )
                        self._free_retained_windows(
                            req.kv, below=ws, sub_pool=comp.window_sub_pool
                        )
                    covers = self._retained_covers(req, position)
                    prev_protected = req.kv.cache_protected_len
                    self._checkpoint_into_tree(
                        req,
                        up_to=position + boundary_tokens,
                        interior=True,
                        window_starts={ct: ws for ct, (_, _, ws) in covers.items()},
                        l1_only=l1_only(position),
                    )
                    if req.kv.cache_protected_len > prev_protected:
                        self._consume_retained_covers(
                            req, covers, req.kv.cache_protected_len
                        )
            if positions and self.metrics_collector is not None:
                self.metrics_collector.increment_swa_interior_resume_points(
                    len(positions)
                )
            if l1_only(aligned_end):
                kwargs["l1_only"] = True
            self._free_retained_windows(req.kv, below=aligned_end)
            self.checkpoint_into_tree(req, up_to=up_to, **kwargs)
        self._free_retained_windows(req.kv, below=req.kv.cache_protected_len)

    @contextmanager
    def _l1_only_insert(self, end: Optional[int]):
        """Within this block, the BackupKV node ending at radix-key length
        ``end`` is recorded as device-only for SWA (`backup_skips_swa`)."""
        saved = self._l1_only_end
        self._l1_only_end = end
        try:
            yield
        finally:
            self._l1_only_end = saved

    _L1_ONLY_NODES_CAP = 1 << 17

    def _mark_l1_only(self, node_ids) -> None:
        end = self._l1_only_end
        # A backup chain runs parent before child: the insert's own node is last.
        node = node_ids[-1]
        (path,) = self.tree_core.collect_path_info([node])
        if not path or path[-1].node_id != node or path[-1].path_end != end:
            return
        self._l1_only_nodes[node] = None
        if len(self._l1_only_nodes) > self._L1_ONLY_NODES_CAP:
            self._l1_only_nodes.popitem(last=False)

    def backup_skips_swa(self, node_id: NodeId) -> bool:
        """The node ends at a device-only interior resume point: its L3 backup
        writes Full KV only."""
        return node_id in self._l1_only_nodes

    @contextmanager
    def _keeping_window_end(self, end: Optional[int]):
        saved = self._keep_window_end
        self._keep_window_end = end
        try:
            yield
        finally:
            self._keep_window_end = saved

    def _unmark_l1_only_window(self, action: BackupKV) -> BackupKV:
        """Under ``keeping_checkpoint_window()``, clear the L1-only mark on any
        node along the checkpoint path whose pages overlap the sliding window
        behind the checkpoint end. Any unmarked ancestor already absent from
        ``action.node_ids`` (e.g. previously backed up Full-only) is prepended
        so its SWA pages reach L3 alongside the new suffix."""
        if (
            not self._l1_only_nodes
            or not self.window_slots()
            or self._keep_window_end is None
        ):
            return action
        window = max(
            self.components[slot].sliding_window_size for slot in self.window_slots()
        )
        (path,) = self.tree_core.collect_path_info([action.node_ids[-1]])
        if not path:
            return action
        window_floor = self._window_start(self._keep_window_end, window)
        existing = set(action.node_ids)
        extra: list[NodeId] = []
        for info in path:
            if info.path_end <= window_floor:
                continue
            if info.node_id in self._l1_only_nodes:
                self._l1_only_nodes.pop(info.node_id)
                if info.node_id not in existing:
                    extra.append(info.node_id)
        if not extra:
            return action
        return BackupKV(node_ids=extra + list(action.node_ids))

    @contextmanager
    def keeping_checkpoint_window(self):
        saved = self._checkpoint_keeps_window
        self._checkpoint_keeps_window = True
        try:
            yield
        finally:
            self._checkpoint_keeps_window = saved

    @contextmanager
    def _branch_frontier(self, point: Optional[int]):
        """Within this block the SWA branch cleanup does not retire the window
        behind ``point`` (`swa_branch_free_frontier`); nests by minimum."""
        saved = self._swa_branch_frontier
        if point is not None:
            self._swa_branch_frontier = point if saved is None else min(saved, point)
        try:
            yield
        finally:
            self._swa_branch_frontier = saved

    def swa_branch_free_frontier(self, forward_key_len: int) -> int:
        """How far the SWA branch cleanup may retire a request's window rows:
        its forward, or up to the lowest interior point still to be inserted
        or kept above the branch."""
        if self._swa_branch_frontier is None:
            return forward_key_len
        return min(forward_key_len, self._swa_branch_frontier)

    # ---- Retained windows ----

    def _window_start(self, position: int, window: int) -> int:
        return max(0, position - window) // self.page_size * self.page_size

    def _retained_covers(
        self, req: Req, position: int
    ) -> dict[ComponentType, tuple[str, tuple[int, int], int]]:
        """Per window component, the retained range holding the window behind
        ``position`` and that window's start, when the window is below the
        request's cursor (held as a retained range, not as live tail rows)."""
        covers = {}
        for slot in self.window_slots():
            comp = self.components[slot]
            # Rows below the tree-owned prefix are the tree's already (a lower
            # point's window); the rest of the window is retained up to the
            # cursor and live past it.
            ws = max(
                self._window_start(position, comp.sliding_window_size),
                req.kv.cache_protected_len,
            )
            need_end = min(position, req.kv.get_evicted_seqlen(comp.window_sub_pool))
            if ws >= need_end:
                continue
            for start, end in req.kv.retained_window_ranges(comp.window_sub_pool):
                if start <= ws and need_end <= end:
                    covers[comp.component_type] = (
                        comp.window_sub_pool,
                        (start, end),
                        ws,
                    )
                    break
        return covers

    def _window_retained(self, req: Req, position: int) -> bool:
        """Every window behind ``position`` is still the request's: retained
        below its cursor (and live above it)."""
        return len(self._retained_covers(req, position)) == len(self.window_slots())

    def _consume_retained_covers(
        self,
        req: Req,
        covers: dict[ComponentType, tuple[str, tuple[int, int], int]],
        position: int,
    ) -> None:
        """The tree took ``[window start, position)`` of each cover (adopted, or
        freed as a duplicate of a node it had): the request gives the rest of
        the range below ``position`` back and keeps what lies above it."""
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        for sub_pool, (start, end), ws in covers.values():
            if position <= start:
                continue
            req.kv.drop_retained_window(sub_pool, start, end)
            if start < ws:
                cut = min(ws, position)
                self.kv_storage().free_window_rows(
                    sub_pool, row[start:cut], start_pos=start
                )
            if position < end:
                req.kv.add_retained_window(sub_pool, position, end)

    def _free_retained_windows(
        self,
        kv: ReqKvInfo,
        *,
        below: Optional[int] = None,
        sub_pool: Optional[str] = None,
    ) -> None:
        """Give back retained window rows: those below ``below`` (the tree owns
        that prefix now, so nothing else frees them), or all of them."""
        if not any(kv.retained_windows.values()):
            return
        row = self.req_to_token_pool.req_to_token[kv.req_pool_idx]
        pools = [sub_pool] if sub_pool is not None else list(kv.retained_windows)
        for pool in pools:
            for start, end in kv.retained_window_ranges(pool):
                cut = end if below is None else min(end, below)
                if cut <= start:
                    continue
                kv.drop_retained_window(pool, start, end)
                self.kv_storage().free_window_rows(
                    pool, row[start:cut], start_pos=start
                )
                if cut < end:
                    kv.add_retained_window(pool, cut, end)

    def _validate_swa_checkpoint_intervals(self) -> None:
        l1 = envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.get()
        l3 = self._swa_l3_interval
        if l1 < 0 or l1 % self.page_size:
            raise ValueError(
                f"SGLANG_SWA_L1_CHECKPOINT_INTERVAL={l1} must be 0 or a positive "
                f"multiple of page_size={self.page_size}"
            )
        stride = l1 or self.page_size
        if l3 is not None and (l3 < 0 or l3 % stride):
            raise ValueError(
                f"SGLANG_SWA_L3_CHECKPOINT_INTERVAL={l3} must be 0 or a positive "
                f"multiple of {stride} (L1 interval or page size)"
            )

    def _interior_resume_points(self, req: Req, *, up_to: int) -> list[int]:
        """Positions in ``(cache_protected_len, up_to)`` where a checkpoint keeps
        one sliding window of SWA KV, so a later prompt that diverges inside
        this span resumes from the nearest one instead of the previous chunk
        boundary.

        An unfinished checkpoint frees the SWA rows behind its end's window, so
        without these points a whole chunk leaves only the window at its end.
        A finished request's final insert keeps all its live SWA rows; there
        the points only split the span into grid-sized nodes, so SWA eviction
        tombstones one segment at a time and the other points stay usable.

        A position qualifies when it is on the ``SGLANG_SWA_L1_CHECKPOINT_INTERVAL``
        grid, inside the prompt, and the request still holds live SWA rows for
        the whole window behind it in every window sub-pool. The rows are
        checked against the request's eviction cursor, so a finished request
        whose decode already retired its prompt windows yields none, while a PD
        prefill worker's final chunk (no decode ran) yields them all.
        """
        interval = envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.get()
        if (
            interval <= 0
            or self.disable
            or not self.supports_swa()
            or self.is_mamba_enabled
            or not self.supports_prefix_sharing()
            or req.skip_radix_cache_insert
        ):
            return []
        # Interior checkpoints are unfinished inserts; past the prompt a finished
        # request's re-checkpoint of a cut-off SWA branch would run as a final one.
        end = min(up_to, len(req.origin_input_ids) - int(self.tree_core.is_eagle))
        start = req.kv.cache_protected_len
        floor = start
        for slot in self.window_slots():
            comp = self.components[slot]
            assert isinstance(comp, SWAComponent)
            evicted = req.kv.get_evicted_seqlen(comp.window_sub_pool)
            floor = max(floor, evicted + comp.sliding_window_size)
        first = (floor + interval - 1) // interval * interval
        live = [p for p in range(max(first, interval), end, interval) if p > start]
        if not req.kv.retained_windows:
            return live
        held = [
            p
            for p in range(
                (start // interval + 1) * interval, min(first, end), interval
            )
            if self._window_retained(req, p)
        ]
        return held + live

    def lease_checkpoint_state_slots(self, reqs: Sequence[Req]):
        mamba = self.components.get(ComponentType.MAMBA)
        if self.disable or mamba is None:
            return nullcontext()
        # Only checkpoints that insert into the tree take a state slot; a
        # streaming turn past its first prompt checkpoints into its session.
        return mamba.lease_checkpoint_state_slots(
            [
                req
                for req in reqs
                if not req.skip_radix_cache_insert
                and self.session.checkpoints_into_tree(req)
            ]
        )

    def checkpoint_into_tree(self, req: Req, *, up_to: int, **kwargs) -> None:
        """Insert ``[cache_protected_len, up_to)`` of the request's record and
        move its tree lock onto the node the insert ended on."""
        is_finished = req.finished()
        self._checkpoint_into_tree(req, up_to=up_to, **kwargs)
        if is_finished:
            if self.enable_session_radix_cache and req.kv.cache_inserted_len > 0:
                from sglang.srt.managers.req_types import FINISH_ABORT

                if not isinstance(req.finished_reason, FINISH_ABORT):
                    self.session_refs.register_session_ref(req=req, leaf=req.last_node)
            self._release_request_mamba(req)

    def _checkpoint_into_tree(
        self,
        req: Req,
        *,
        up_to: int,
        interior: bool = False,
        window_starts: Optional[dict[ComponentType, int]] = None,
        l1_only: bool = False,
        **kwargs,
    ) -> None:
        # A finished request hands its component state (mamba) to the tree
        # instead of forking it, and the tree frees what the request still held.
        # An interior resume point is an unfinished insert even for a finished
        # request: its final insert follows it.
        is_finished = req.finished() and not interior
        if req.bidir_prefix_len >= 0:
            up_to = min(up_to, req.bidir_prefix_len)
        token_ids = req.full_untruncated_fill_ids[:up_to]

        if self.disable:
            if is_finished:
                for comp in self._components_tuple:
                    comp.cleanup_after_caching_req(req, is_finished=True)
            return

        if getattr(self, "_tainted_spans", None) or getattr(
            self, "_tainted_device_nodes", None
        ):
            self._reclaim_tainted_device_nodes()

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

        cleanup_params = insert_params
        if req.bidir_prefix_len > 0:
            effective_cache_len, insert_params = self._bidir_state_block_fallback(
                req=req,
                token_ids_len=len(token_ids),
                is_finished=is_finished,
                effective_cache_len=effective_cache_len,
                insert_params=insert_params,
            )

        radix_key = RadixKey.from_req(
            req,
            token_ids[:effective_cache_len],
            is_bigram=self.tree_core.is_eagle,
        )

        if (
            not is_finished
            # A finished request's final insert keeps every live SWA row; its
            # interior points only split the span so eviction can drop it piecewise.
            and not (interior and req.finished())
            and envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
        ):
            # The frontier lands a page below page_floor(pre_len + 1), which has to
            # be where the insert stops, or the leaf it creates keeps less than a
            # sliding window of live SWA and the match after the insert rejects it.
            # The insert stops at page_floor(len(radix_key)), and a bigram key is
            # one shorter than the tokens it spans, so measure the key.
            frontier = len(radix_key) - 1
            if insert_params.mamba_checkpoint_dropped:
                # Nothing is inserted, so no leaf needs a window behind the key:
                # retire behind the request's own frontier, as decode does.
                frontier = len(token_ids) - 1
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, frontier, insert_params)

        if effective_cache_len <= 0:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req, is_finished=is_finished, insert_params=insert_params
                )
            return

        kv_indices = kv_indices_orig[:effective_cache_len]
        if window_starts:
            # An interior point whose window is a retained range below the
            # cursor: the insert takes only that window's rows as live SWA.
            for ct, ws in window_starts.items():
                insert_params.set_evicted_seqlen(ct, ws)

        radix_key = radix_key.page_aligned(self.page_size)
        page_aligned_len = len(radix_key)
        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)

        insert_params.key = radix_key
        insert_params.value = values
        if insert_params.mamba_reuse_value is not None:
            # Cleanup must not free the tree's borrowed slot.
            insert_params = replace(
                insert_params, mamba_value=insert_params.mamba_reuse_value
            )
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
            with (
                self._linker_offload_skip_prefix(req, token_ids),
                self._l1_only_insert(page_aligned_len if l1_only else None),
            ):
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
                    req=req, is_finished=is_finished, insert_params=cleanup_params
                )
            return
        req.kv.record_insert(page_aligned_len, result.prefix_len)
        last_node = result.last_device_node
        if (
            result.swa_branch_inserted
            and insert_params.swa_branching_seqlen is not None
            and self.metrics_collector is not None
        ):
            # Full KV reached the branch point, but prefill resumed from the
            # matched SWA window below it and recomputed the gap.
            self.metrics_collector.increment_swa_dependency_miss_tokens(
                max(
                    0,
                    insert_params.swa_branching_seqlen - req.num_matched_prefix_tokens,
                )
            )

        if is_finished and page_aligned_len < req.bidir_prefix_len <= len(token_ids):
            # A bidir request reuses a state block only when all of it matched,
            # so keep the state KV past the component checkpoint.
            page_aligned_len, last_node = self._keep_bidir_state_block(
                req=req,
                token_ids=token_ids,
                kv_indices=kv_indices_orig,
                insert_params=insert_params,
                page_aligned_len=page_aligned_len,
                last_node=last_node,
            )

        # Split the leaf at the prompt boundary so eviction can drop the output
        # KV without the prompt. prev_prefix_len keeps the overlapping indices
        # from being freed as duplicates.
        prompt_key = RadixKey.from_req(
            req,
            req.origin_input_ids,
            is_bigram=self.tree_core.is_eagle,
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
        new_last_node = last_node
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
                req=req,
                is_finished=is_finished,
                insert_result=result,
                insert_params=cleanup_params,
            )

        if (
            is_finished
            and result.swa_branch_inserted
            and effective_cache_len < len(token_ids)
        ):
            # No later checkpoint picks up what the branch cut off a finished request.
            self._checkpoint_into_tree(req, up_to=up_to, **kwargs)
            return

        # After the last prefill chunk, decode retires the request's own window, so
        # the rest of the forward must enter the tree now to keep a window at its end.
        if (
            not is_finished
            and result.swa_branch_inserted
            and effective_cache_len < len(token_ids)
            and up_to >= len(req.origin_input_ids)
        ):
            self.checkpoint_into_tree(req, up_to=up_to, **kwargs)

    def _bidir_state_block_fallback(
        self,
        *,
        req: Req,
        token_ids_len: int,
        is_finished: bool,
        effective_cache_len: int,
        insert_params: InsertParams,
    ) -> tuple[int, InsertParams]:
        if not (
            is_finished
            and effective_cache_len <= 0 < req.bidir_prefix_len <= token_ids_len
            and req.kv.cache_protected_len < req.bidir_prefix_len
        ):
            return effective_cache_len, insert_params
        # No component checkpoint, as the state ran past the key while decoding;
        # keep the state block via a copy, so cleanup still frees the staged state.
        state_params = replace(
            insert_params,
            mamba_value=None,
            mamba_host_value=None,
            mamba_host_src=None,
            allow_missing_mamba=True,
        )
        return req.bidir_prefix_len, state_params

    def _keep_bidir_state_block(
        self,
        *,
        req: Req,
        token_ids,
        kv_indices: torch.Tensor,
        insert_params: InsertParams,
        page_aligned_len: int,
        last_node: Any,
    ) -> tuple[int, Any]:
        state_key = RadixKey.from_req(
            req,
            token_ids[: req.bidir_prefix_len],
            is_bigram=self.tree_core.is_eagle,
        ).page_aligned(self.page_size)
        with self._linker_offload_skip_prefix(req=req, token_ids=token_ids):
            state_result = self.insert(
                replace(
                    insert_params,
                    key=state_key,
                    value=kv_indices[: len(state_key)].to(dtype=torch.int64, copy=True),
                    mamba_value=None,
                    mamba_host_value=None,
                    mamba_host_src=None,
                    allow_missing_mamba=True,
                    prev_prefix_len=page_aligned_len,
                    inserted_len=page_aligned_len,
                )
            )
        if state_result.rotation_tail_declined:
            return page_aligned_len, last_node
        req.kv.record_insert(len(state_key))
        return len(state_key), state_result.last_device_node

    @rank_consensus(same_params=["req.rid"])
    def advance_unpublished_req(self, req: Req) -> None:
        assert not self.supports_mamba()
        token_ids = req.get_fill_ids()
        branching_seqlen = req.swa_branching_seqlen
        if (
            branching_seqlen is not None
            and branching_seqlen > req.kv.cache_protected_len
        ):
            branch_end = branching_seqlen + int(self.tree_core.is_eagle)
            if req.skip_radix_cache_insert:
                req.swa_branching_seqlen = None
            elif branch_end <= len(token_ids):
                # The points of this chunk above the branch stay for the
                # retirement below; the branch cleanup must not free them.
                above = [
                    p
                    for p in self._interior_resume_points(
                        req, up_to=len(token_ids) - int(self.tree_core.is_eagle)
                    )
                    if p > branching_seqlen
                ]
                with self._branch_frontier(min(above) if above else None):
                    self.checkpoint(req, up_to=branch_end)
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

        radix_key = RadixKey.from_req(
            req,
            token_ids[:effective_cache_len],
            is_bigram=self.tree_core.is_eagle,
        )
        if envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get():
            ranges = self._unpublished_retain_ranges(req, len(radix_key))
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(
                    req, len(radix_key) - 1, insert_params, retain_ranges=ranges
                )

        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=False, insert_params=insert_params
            )

    def _unpublished_retain_ranges(self, req: Req, up_to: int) -> list[tuple[int, int]]:
        """The windows behind the interior points of ``(cache_protected_len,
        up_to)``, merged where they overlap, for an unpublished request to keep."""
        points = self._interior_resume_points(req, up_to=up_to)
        if not points:
            return []
        window = max(
            self.components[slot].sliding_window_size for slot in self.window_slots()
        )
        merged: list[tuple[int, int]] = []
        for p in points:
            ws = self._window_start(p, window)
            if merged and ws <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], p))
            else:
                merged.append((ws, p))
        return merged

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

    @contextmanager
    def defer_device_frees(self, sink: list):
        """Collect device KV and state-slot frees into ``sink`` instead of
        applying them; ``apply_deferred_frees`` applies them once nothing reads
        those pages (e.g. a PD transfer of the same request has ended)."""
        prev, self._deferred_free_sink = self._deferred_free_sink, sink
        try:
            yield sink
        finally:
            self._deferred_free_sink = prev

    def apply_deferred_frees(self, sink: list) -> None:
        self._apply_cache_actions(sink)

    def _apply_cache_action(self, action: CacheAction | ComponentAction) -> None:
        if self._deferred_free_sink is not None and isinstance(
            action, (FreeDeviceKV, FreeDeviceKVFullOnly, FreeComponentDeviceSlot)
        ):
            self._deferred_free_sink.append(action)
            return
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
            for indices, phase in map(unpack_device_kv_slots, action.indices):
                storage.free_token_rows(indices, rotation_base=phase)
        elif isinstance(action, FreeDeviceKVFullOnly):
            storage = self.kv_storage()
            for indices in action.indices:
                storage.free_owner_rows(indices)
        elif isinstance(action, BackupKV):
            if self._l1_only_end is not None and action.node_ids:
                self._mark_l1_only(action.node_ids)
            if (
                self._keep_window_end is not None
                and self._l1_only_end is None
                and action.node_ids
            ):
                action = self._unmark_l1_only_window(action)
            if self.linker is not None:
                self.linker.offload_nodes(action.node_ids)
            elif self.buffer_pipeline is None and not self.is_write_back:
                # Write-through backups are queued and merged at flush; write-back
                # backs up only its target, so it stays at insert time.
                self._queue_write_through_backup(action)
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
        if self.host_memory_mode == "buffer_only":
            # The tree never holds host values in buffer mode, and staging
            # is operation-owned (freed at each ack): nothing is evictable.
            return 0
        result = self.tree_core.drive_host_eviction(component_type, num_tokens)
        self._apply_eviction_result(result)
        return result.tracker.get(component_type, 0)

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
                    *(self.components[ct].pool_name for ct in self.window_slots()),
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
        # The transfers own a copy of the row's indices.
        full_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :num_tokens
        ].to(torch.int64, copy=True)
        full_indices = self._pad_retraction_indices(full_indices, self.page_size)

        component_transfers: dict[ComponentType, list[PoolTransfer]] = {}
        for component in self._components_tuple:
            if component.slot.family != TREE_WINDOW:
                continue
            window_start = max(0, num_tokens - component.slot.window)
            window_start = window_start // self.page_size * self.page_size
            window_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, window_start:num_tokens
            ].to(torch.int64, copy=True)
            storage, sub_pool = component.storage_and_sub_pool()
            swa_indices = storage.window_ids(sub_pool, window_indices)
            # Checked on the device: a host-side check would wait for the GPU.
            torch._assert_async(
                (swa_indices > 0).all(),
                f"unmapped {component.pool_name} window positions for request {req.rid}",
            )
            if self.token_to_kv_pool_allocator.hands_out_virtual_ids:
                # The unified pool's window rows go by the owner's ids; the
                # copy translates them when it is submitted.
                swa_indices = window_indices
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
            copy_events = self._copy_retraction_backup(
                operation, num_tokens=req.seqlen - 1
            )
        except Exception:
            self.discard_kv_cache_backup(backup)
            raise
        return backup._replace(copy_events=copy_events)

    def _copy_retraction_backup(
        self, operation: CacheOperation, num_tokens: int
    ) -> tuple:
        """Copy a backup to the host, only the page the step in flight writes
        after that step; returns the copies' finish events unless the host waited."""
        fence = self.cache_controller.write_fence_stream
        assert fence is not None, "retraction backup has no write fence"
        earlier, last_page = self._split_last_page(
            operation, num_tokens=num_tokens, page_size=self.page_size
        )
        completions = []
        try:
            if earlier is not None:
                completions.append(self._submit_backup_copy(earlier))
            if last_page is not None:
                # The decode step a retraction overtakes may still write this page.
                # Only this copy waits for the forward stream, and on the GPU, so a
                # non-blocking backup does not hold up preparing the next step.
                completions.append(self._submit_backup_copy(last_page, fence))
            events = tuple(completion.finish_event for completion in completions)
            if not self.nonblocking_retraction_backup:
                # Each completion covers only its own copy: wait for each.
                for event in events:
                    event.synchronize()
                return ()
            # The next step and the reuses behind the forward stream follow the copies.
            streams = [fence]
            if self.token_to_kv_pool_allocator.frees_act_at_once:
                # So do the release's frees, which act on this stream at once.
                streams.append(device_module.current_stream())
            for stream in streams:
                for event in events:
                    stream.wait_event(event)
            self._backup_copy_events = [
                event for event in self._backup_copy_events if not event.query()
            ]
            self._backup_copy_events.extend(events)
            return events
        except Exception:
            # The caller frees the host slots: wait for the copies already queued.
            for completion in completions:
                completion.finish_event.synchronize()
            raise

    @staticmethod
    def _split_last_page(
        operation: CacheOperation, num_tokens: int, page_size: int
    ) -> tuple[Optional[CacheOperation], Optional[CacheOperation]]:
        """Split off the backup's page that the step in flight writes."""
        # Step N, the step in flight, writes KV from position num_tokens.
        if num_tokens % page_size == 0:
            return operation, None

        def take(indices: torch.Tensor, span: slice) -> torch.Tensor:
            # Each transfer lists whole pages in token order.
            assert len(indices) % page_size == 0, (
                "retraction backup is not page aligned"
            )
            return indices[span]

        def split(span: slice) -> CacheOperation:
            return CacheOperation(
                take(operation.host_indices, span),
                take(operation.device_indices, span),
                node_id=-1,
                pool_transfers=[
                    replace(
                        transfer,
                        host_indices=take(transfer.host_indices, span),
                        device_indices=take(transfer.device_indices, span),
                    )
                    for transfer in operation.pool_transfers or ()
                ]
                or None,
            )

        earlier = (
            split(slice(None, -page_size))
            if len(operation.device_indices) > page_size
            else None
        )
        return earlier, split(slice(-page_size, None))

    def _submit_backup_copy(
        self, operation: CacheOperation, after_stream=None
    ) -> TransferCompletion:
        controller = self.cache_controller
        write_host, write_device, write_pools = controller._move_write_operation(
            operation
        )
        return controller.l2_transfer_engine.submit_device_to_host(
            controller._l2_transfers(write_host, write_device, write_pools),
            after_stream=after_stream,
        )

    def restore_kv_cache(self, req: Req, backup: RetractionBackup) -> None:
        self.start_restore_kv_cache(req, backup)
        # Order later work on this stream after the copy instead of blocking
        # the scheduler on it: the forward is ordered behind this stream.
        device_module.current_stream().wait_event(req.kv.restore_done_event)

    def start_restore_kv_cache(
        self,
        req: Req,
        backup: RetractionBackup,
        *,
        copy_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Start copying ``backup`` into ``req``'s row without ordering later
        work after the copy; the row may be read once ``req.kv.restore_done_event``
        has completed. Page moves and frees wait for the copy as for a HiCache
        load; the host slots stay reserved until finish_restore_kv_cache, or
        freeing the row (free_kv_row), returns them after the copy.

        The copy's ids are built, and the copy is recorded, on the current
        stream, the one page moves read the record on. With ``copy_stream``,
        only the copy, its index preparation included, runs there, ordered
        after the current stream's work so far."""
        device_indices, current_transfers = self._retraction_device_transfers(req)
        assert len(backup.host_indices) == len(device_indices), (
            f"Host backup has {len(backup.host_indices)} slots, but restore has "
            f"{len(device_indices)}"
        )
        # The host slots fill with the backup's own copies.
        for event in backup.copy_events:
            device_module.current_stream().wait_event(event)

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
        transfers = self.cache_controller._l2_load_transfers(
            load_host, load_device, load_pools
        )
        engine = self.cache_controller.l2_transfer_engine
        with ExitStack() as placement:
            if copy_stream is not None:
                copy_stream.wait_stream(device_module.current_stream())
                placement.enter_context(device_module.stream(copy_stream))
                placement.enter_context(engine.on_current_stream())
            completion = engine.submit_host_to_device(
                transfers,
                transfer_layer_id_max=self.cache_controller.transfer_layer_id_max,
            )
        self.kv_storage().record_host_transfer(
            completion.finish_event, transfers, writes=True
        )
        req.kv.restore_done_event = completion.finish_event
        self._pending_restore_backups.append((completion.finish_event, backup))

    def finish_restore_kv_cache(self, req: Req) -> None:
        """Return the host slots of ``req``'s restore once its copy has finished."""
        self._finish_restore(req.kv)

    def discard_kv_cache_backup(self, backup: RetractionBackup) -> None:
        # The next backup takes freed host slots: the copies into them end first.
        for event in backup.copy_events:
            event.synchronize()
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
        if written is None:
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
    ) -> Optional[int]:
        """Full-KV tokens queued (0 is success); None if no host copy was queued."""
        if self.buffer_pipeline is not None:
            # Buffer mode bypasses the host-backup contiguity below: nothing
            # is ever host-backuped here. Contiguity comes from end-to-end
            # FIFO ordering instead (BackupKV chains are parent-before-child
            # and every pipeline stage drains in order).
            for node_id in action.node_ids:
                self.buffer_pipeline.enqueue_backup_intent(node_id)
            return None
        written = 0
        for node_id in action.node_ids:
            device_value, comp_xfers = self.tree_core.build_backup_spec(node_id)
            # Overlapping chain actions may revisit nodes with Full KV already
            # backed up. Skip only when no transfer remains.
            if device_value.numel() == 0 and not comp_xfers:
                continue
            sidecar_xfers = self._build_backup_sidecar(device_value, comp_xfers)
            host_indices = self._execute_kv_backup(
                node_id,
                device_value,
                comp_xfers,
                sidecar_xfers,
            )
            if host_indices is None:
                return None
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

    def _build_node_backup_spec(
        self, node_id: NodeId, lock_params: Optional[DecLockRefParams]
    ) -> Optional[_NodeBackupSpec]:
        """Read what a node still needs backed up; None (lock released) when nothing."""
        device_value, comp_xfers = self.tree_core.build_backup_spec(node_id)
        # Overlapping chain actions may revisit nodes with Full KV already
        # backed up. Skip only when no transfer remains.
        if device_value.numel() == 0 and not comp_xfers:
            self._release_queued_backup(node_id, lock_params)
            return None
        return _NodeBackupSpec(
            node_id,
            lock_params,
            device_value,
            comp_xfers,
            self._backup_publish_node_ids(node_id, comp_xfers),
            (
                self.tree_core.rotation_phase_of(node_id)
                if device_value.numel() > 0
                else None
            ),
        )

    def _backup_specs(
        self, specs: list[_NodeBackupSpec], *, write_back: bool = False
    ) -> Optional[int]:
        """Full KV tokens written, or None if host alloc fails (locks stay held)."""
        device_value, comp_xfers, groups = self._merge_backup_transfers(specs)
        # The drain keeps a batch's Full KV pages on one owner cycle, so the
        # first page's owner places them all.
        start_owner = next(
            (s.rotation_phase for s in specs if s.rotation_phase is not None), None
        )
        host_indices = self._execute_kv_backup(
            -1,
            device_value,
            comp_xfers,
            self._build_backup_sidecar(device_value, comp_xfers),
            node_ids=[spec.node_id for spec in specs],
            start_owner=start_owner,
        )
        if host_indices is None:
            return None
        for merged, transfers in groups:
            sizes = [len(t.device_indices) for t in transfers]
            for transfer, host_slice in zip(
                transfers, merged.host_indices.split(sizes)
            ):
                transfer.host_indices = host_slice
        sizes = [len(spec.device_value) for spec in specs]
        for spec, host_slice in zip(specs, host_indices.split(sizes)):
            self.tree_core.commit_backup(spec.node_id, host_slice, spec.comp_xfers)
            lock_params = spec.lock_params
            if not write_back and lock_params is None:
                lock_params = self.inc_lock_ref(spec.node_id).to_dec_params()
            self._track_write_through_node(
                spec.node_id, lock_params, publish_node_ids=spec.publish_node_ids
            )
        return len(host_indices)

    @staticmethod
    def _merge_backup_transfers(
        specs: list[_NodeBackupSpec],
    ) -> tuple[
        torch.Tensor,
        dict[ComponentType, list[PoolTransfer]],
        list[tuple[PoolTransfer, list[PoolTransfer]]],
    ]:
        """Concatenate the nodes' transfers per (component, pool); each merged
        transfer comes back paired with the per-node transfers it covers."""
        if len(specs) == 1:
            return specs[0].device_value, specs[0].comp_xfers, []
        parts: dict[tuple[ComponentType, PoolName], list[PoolTransfer]] = {}
        for spec in specs:
            for component_type, transfers in spec.comp_xfers.items():
                for transfer in transfers:
                    parts.setdefault((component_type, transfer.name), []).append(
                        transfer
                    )
        comp_xfers: dict[ComponentType, list[PoolTransfer]] = {}
        groups = []
        for (component_type, name), transfers in parts.items():
            merged = PoolTransfer(
                name=name,
                device_indices=torch.cat([t.device_indices for t in transfers]),
            )
            comp_xfers.setdefault(component_type, []).append(merged)
            groups.append((merged, transfers))
        device_value = torch.cat([spec.device_value for spec in specs])
        return device_value, comp_xfers, groups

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

    def _execute_kv_backup(
        self,
        node_id,
        device_value,
        comp_xfers,
        sidecar_xfers,
        *,
        node_ids=None,
        start_owner=None,
    ):
        """Allocate host slots and queue a single-node or batched D->H backup."""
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
        if node_ids is None:
            start_owner = self.tree_core.rotation_phase_of(node_id)
        # Preserve the ordinary controller API for unsharded single-node backups.
        optional_kwargs = {}
        if node_ids is not None:
            optional_kwargs["node_ids"] = node_ids
        if start_owner is not None:
            optional_kwargs["start_owner"] = start_owner
        # Defer submission so the next flush can merge pending node backups.
        return self.cache_controller.write(
            device_value,
            node_id=node_id,
            extra_pools=aux_xfers or None,
            flush=False,
            **optional_kwargs,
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
        if self.enable_storage:
            # Back up each fragment: after a split, lock_node only holds the
            # suffix; the prefix fragment must be persisted as well.
            for node_id in publish_node_ids:
                self.write_backup_storage(node_id)

    def load_back(
        self,
        node_id: NodeId,
        mem_quota: Optional[int] = None,
        req=None,
        *,
        ignore_threshold: bool = False,
        skip_req_mamba_restore: bool = False,
    ) -> bool:
        """Load evicted KV data from host back to device (H→D)."""
        if self.cache_controller is None:
            return False

        host_anchor_params = self.inc_host_lock_ref(node_id).to_dec_params()
        ancestor_lock_params: Optional[DecLockRefParams] = None
        load_req = None if skip_req_mamba_restore else req
        preps: dict[ComponentType, PrepareLoadBackResult] = {}
        success = False
        locks_handed_to_transfers = False
        try:
            # Lock the path before building transfers (the aux build can evict).
            result = self.inc_lock_ref(node_id)
            ancestor_lock_params = result.to_dec_params()

            # Let each component pre-allocate per-request state for the load-back;
            # the finally below lets components recover it unless the load succeeds.
            for comp in self._components_tuple:
                preps[comp.component_type] = comp.prepare_load_back(
                    node_id, req=load_req
                )

            locks_handed_to_transfers = True
            success = self._load_back_transfers(
                node_id=node_id,
                mem_quota=mem_quota,
                req=load_req,
                result=result,
                ancestor_lock_params=ancestor_lock_params,
                host_anchor_params=host_anchor_params,
                ignore_threshold=ignore_threshold,
            )
            return success
        finally:
            if not locks_handed_to_transfers:
                if ancestor_lock_params is not None:
                    self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
            for comp in self._components_tuple:
                prep = preps.get(comp.component_type)
                if prep is not None:
                    comp.finalize_load_back(load_req, prep, success)

    def _load_back_transfers(
        self,
        *,
        node_id: NodeId,
        mem_quota: Optional[int],
        req,
        result: IncLockRefResult,
        ancestor_lock_params: DecLockRefParams,
        host_anchor_params: DecLockRefParams,
        ignore_threshold: bool = False,
    ) -> bool:
        ancestor_released = False
        host_handed_off = False
        controller_loaded = False
        device_indices: Optional[torch.Tensor] = None
        committed_to_tree = False
        loaded_node_ids: tuple[NodeId, ...] = ()
        stop_ancestor_id: Optional[NodeId] = None
        try:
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
            min_kv_tokens = 1 if ignore_threshold else max(1, self.load_back_threshold)
            if (kv_tokens < min_kv_tokens and not comp_xfers) or (
                mem_quota is not None and kv_tokens + result.delta > mem_quota
            ):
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
                    return False

            token_slot = self.slot_id(TREE_TOKEN)
            if not owner_rows_ready(
                self,
                self.token_to_kv_pool_allocator,
                kv_tokens,
                lambda: self._pool_available(token_slot),
            ):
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
            ancestor_released = True
            if device_indices is None:
                return False
            controller_loaded = True

            loaded_node_ids = tuple(kv_xfer.nodes_to_load or ())
            if loaded_node_ids:
                top_path = self.tree_core.collect_path_info([loaded_node_ids[0]])[0]
                if top_path:
                    stop_ancestor_id = top_path[-1].parent_id

            # Commit the loaded KV back onto the node + apply its emitted actions.
            self._commit_load_back(node_id, device_indices, kv_xfer, comp_xfers)
            committed_to_tree = True
            self.name_loaded_window_rows_by_owner(aux_xfers)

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
            self._load_back_meta.setdefault(node_id, []).append(
                (loaded_node_ids, stop_ancestor_id)
            )
            self._pending_load_back_nodes.append(node_id)
            host_handed_off = True

            return True
        finally:
            if not ancestor_released:
                self.dec_lock_ref(node_id, ancestor_lock_params)
            if not host_handed_off:
                if controller_loaded:
                    self._remove_nodes_from_load_queue({node_id})
                if device_indices is not None and not committed_to_tree:
                    if device_indices.numel() > 0:
                        kv_storage = getattr(self.cache_controller, "kv_storage", None)
                        if kv_storage is not None and hasattr(
                            kv_storage, "owner_load_alloc"
                        ):
                            _, give_back = kv_storage.owner_load_alloc()
                            give_back(device_indices)
                            if hasattr(kv_storage, "end_load_reservations"):
                                kv_storage.end_load_reservations()
                        else:
                            full_allocator = getattr(
                                self.token_to_kv_pool_allocator,
                                "full_attn_allocator",
                                self.token_to_kv_pool_allocator,
                            )
                            full_allocator.free(device_indices)
                elif committed_to_tree:
                    self.tree_core.finish_load_back(node_id)
                    if loaded_node_ids:
                        self.taint_device_node_span(
                            node_id, stop_ancestor_id, quarantine=False
                        )
                        self._reclaim_tainted_device_nodes()
                self.dec_host_lock_ref(node_id, host_anchor_params)

    def _commit_load_back(
        self,
        node_id: NodeId,
        device_indices: torch.Tensor,
        kv_xfer: PoolTransfer,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> None:
        self._apply_cache_actions(
            self.tree_core.commit_load_back(
                node_id, device_indices, kv_xfer, comp_xfers
            )
        )

    def name_loaded_window_rows_by_owner(self, transfers) -> None:
        """A queued host load reserved window rows and the tree has bound them
        to owner ids: from now on its transfer names them by those ids, which
        the copy translates at submission, after any page move."""
        if not self.token_to_kv_pool_allocator.hands_out_virtual_ids:
            return
        windows = {
            component.pool_name: component
            for component in self._components_tuple
            if component.slot.family == TREE_WINDOW
        }
        for transfer in transfers or ():
            component = windows.get(transfer.name)
            if (
                component is None
                or transfer.indices_from_pool is not None
                or transfer.device_indices is None
                or transfer.device_indices.numel() == 0
            ):
                continue
            storage, sub_pool = component.storage_and_sub_pool()
            transfer.device_indices = storage.owner_ids_of_window_rows(
                sub_pool, transfer.device_indices
            )
            storage.end_load_reservation(sub_pool)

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

    @rank_consensus
    def write_backup_storage(self, node_id: NodeId) -> None:
        if not self.enable_storage or self.cache_controller is None:
            return
        spec = self.tree_core.build_storage_backup_spec(
            node_id, self.hicache_storage_pass_prefix_keys
        )
        if spec is None:
            return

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

        # Passed only when this shard publishes, keeping every other call shape.
        event_kwargs = {}
        if self.builds_storage_kv_event_metadata:
            event_kwargs["kv_event_metadata"] = self.storage_kv_event_metadata(node_id)
        operation_id = self.cache_controller.write_storage(
            spec.host_value,
            spec.token_ids,
            spec.hash_value,
            spec.prefix_keys,
            extra_pools=aux_xfers or None,
            **event_kwargs,
        )
        self.ongoing_backup[operation_id] = (
            node_id,
            self.inc_host_lock_ref(node_id).to_dec_params(),
        )
        self._backup_requested_tokens[operation_id] = (
            len(spec.hash_value) * self.page_size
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

    def _storage_read_metadata(
        self,
        kv_hints: Optional[KvHintsEnvelope],
        key: RadixKey,
        matched_prefix_tokens: Optional[list[int]],
        last_hash: Optional[str],
        media_identity: Optional[MediaPrefixIdentity] = None,
    ) -> Optional[dict[str, Any]]:
        # Binding rehashes the whole prefix, so skip it unless a backend reads it.
        if not self.forwards_kv_hint_actions(kv_hints):
            return None
        metadata: dict[str, Any] = {"kv_hints": kv_hints}
        if key.extra_key is not None or key.cache_salt is not None:
            metadata["storage_key_to_event_hash"] = storage_key_to_event_hashes(
                key,
                self.page_size,
                matched_prefix_tokens,
                last_hash,
                media_identity=media_identity,
                namespace_seed=self.tree_core.kv_events.namespace_seed(
                    key.extra_key, key.cache_salt
                ),
            )
        return metadata

    def _uses_sharded_storage(self) -> bool:
        config = getattr(self.cache_controller, "storage_config", None)
        return isinstance(config, HiCacheStorageConfig) and config.kv_sharded_store

    def _prefetch_rotation_base(
        self, anchor_node_id: NodeId, prefetch_key: RadixKey
    ) -> Optional[int]:
        """Logical-page KV sharding: the rotation an L3 prefetch's host bounce is
        drawn in. A chain keeps its anchor's base; a root anchor adopts a chain
        that took the prefix since issue, else starts one seeded like a new
        extend. None when sharding is off."""
        if not self._uses_sharded_storage():
            return None
        tree_core = self.tree_core
        if tree_core.is_root(anchor_node_id):
            base = tree_core.rotation_base_below(anchor_node_id, prefetch_key)
            return (
                self.token_to_kv_pool_allocator.least_full_class()
                if base is None
                else base
            )
        base = tree_core.rotation_base_of(anchor_node_id)
        assert base is not None, "a sharded chain node carries a rotation base"
        return base

    def query_storage_hit_length(
        self,
        last_host_node_id: NodeId,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
        *,
        kv_hints: Optional[KvHintsEnvelope] = None,
        matched_prefix_tokens: Optional[list[int]] = None,
        media_identity: MediaPrefixIdentity = MediaPrefixIdentity(),
    ) -> int:
        """Probe L3 with the request namespace."""
        if not self.enable_storage or self.cache_controller is None:
            return 0

        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
            media_identity=media_identity.slice(
                len(matched_prefix_tokens or ()),
                len(matched_prefix_tokens or ()) + len(new_input_tokens),
            ),
        ).page_aligned(self.page_size)
        if len(prefetch_key) < self.prefetch_threshold:
            return 0

        storage_hit_count = 0
        try:
            if not self.cache_controller.prefetch_rate_limited():
                operation = PrefetchOperation(
                    CacheRequestHandle("__storage_hit_query__", 0),
                    prefetch_key,
                    last_hash,
                    prefix_keys,
                    storage_read_metadata=self._storage_read_metadata(
                        kv_hints,
                        prefetch_key,
                        matched_prefix_tokens,
                        last_hash,
                        media_identity,
                    ),
                )
                _, storage_hit_count = self.cache_controller._storage_hit_query(
                    operation
                )
        except Exception as e:
            logger.warning("HiCache storage hit query failed: %s", e)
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
        *,
        kv_hints: Optional[KvHintsEnvelope] = None,
        media_identity: MediaPrefixIdentity = MediaPrefixIdentity(),
        request_cache_salt: str | None | msgspec.UnsetType = msgspec.UNSET,
    ) -> Optional[bool]:
        if not self.enable_storage or self.cache_controller is None:
            return

        req_id = request.rid
        self.storage_prefetch_retries.cancel(req_id)
        wait = self._storage_prefetch_wait.get(request)
        wait_expired = wait is not None and wait.expired
        has_collectives = self._has_attn_collective_groups()
        if not has_collectives:
            if wait_expired:
                return
        submission = (
            None
            if wait_expired
            else self.cache_controller.get_prefetch_submission(req_id)
        )
        if not has_collectives and submission is not None:
            return submission.decision

        buffer_mode = getattr(self, "host_memory_mode", "cache") == "buffer_only"
        already_active = request in self.ongoing_prefetch or (
            self.buffer_pipeline is not None
            and (
                self.buffer_pipeline.has_staged(request)
                or self.buffer_pipeline.has_active_stream(request)
            )
        )
        if not has_collectives and already_active:
            return

        local_ready = 1
        storage_read_metadata = None
        rate_limited = False
        anchor_lock_params = None
        handed_off = False
        comp_xfers: dict[ComponentType, list[PoolTransfer]] = {}
        aux_xfers: list[PoolTransfer] = []
        prefetch_key = None
        prefetch_length = 0
        storage_start = len(matched_prefix_tokens or [])
        assume_stored = False
        stats = getattr(self, "_prefetch_outcome_stats", None)

        if wait_expired or submission is not None or already_active:
            local_ready = 0
        else:
            # Prefix-covered writes justify extending a known hit to the left,
            # never beyond its confirmed right endpoint (including the SWA window).
            boundary_tokens = int(self.tree_core.is_eagle)
            assume_stored = (
                storage_hit_end is not None
                and storage_start
                < storage_hit_end
                <= storage_start + len(new_input_tokens) - boundary_tokens
            )
            effective_tokens = (
                new_input_tokens[: storage_hit_end - storage_start + boundary_tokens]
                if assume_stored
                else new_input_tokens
            )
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
                effective_tokens,
                extra_key=extra_key,
                is_bigram=self.tree_core.is_eagle,
                cache_salt=cache_salt,
                media_identity=media_identity.slice(
                    storage_start, storage_start + len(effective_tokens)
                ),
                request_cache_salt=request_cache_salt,
            ).page_aligned(self.page_size)
            assume_stored = (
                assume_stored and storage_start + len(prefetch_key) == storage_hit_end
            )
            prefetch_length = len(prefetch_key)
            if stats is not None and prefetch_length > 0:
                stats["attempts"] += 1
            if prefetch_length < self.prefetch_threshold:
                if stats is not None and prefetch_length > 0:
                    stats["declined_too_short"] += 1
                # No lookup was issued, so no retry is armed: polling here would
                # spend the re-issue budget the admission-time device-hit-loss
                # re-query needs once the device match evicts while queued.
                local_ready = 0
            elif not buffer_mode and self.cache_controller.prefetch_rate_limited():
                if stats is not None:
                    stats["declined_rate_limited"] += 1
                rate_limited = True
                local_ready = 0

        try:
            if local_ready == 1:
                try:
                    # Buffer mode holds no tree state during the fetch: buffers are
                    # operation-owned, so the anchor needs no pin.
                    if not buffer_mode:
                        anchor_lock_params = self.inc_host_lock_ref(
                            last_host_node_id
                        ).to_dec_params()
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
                        transfers = self.component_of(
                            TREE_TOKEN
                        ).build_hicache_transfers(
                            None,
                            CacheTransferPhase.PREFETCH,
                            prefix_key=RadixKey(
                                array("q", matched_prefix_tokens or ()),
                                extra_key=extra_key,
                                is_bigram=self.tree_core.is_eagle,
                                cache_salt=cache_salt,
                                media_identity=media_identity.slice(0, storage_start),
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
                    # Bind the namespace before any rank queues the read.
                    storage_read_metadata = self._storage_read_metadata(
                        kv_hints,
                        prefetch_key,
                        matched_prefix_tokens,
                        last_hash,
                        media_identity,
                    )
                except Exception as e:
                    logger.warning(
                        "HiCache prefetch preparation failed for rid=%s: %s",
                        req_id,
                        e,
                    )
                    local_ready = 0

            if has_collectives:
                # A retry re-enters collectives. Only retry if every rank was
                # ready or rate limited. Preserve None vs False on a prior ticket.
                sub_has_bool = (
                    submission is not None and submission.decision is not None
                )
                sync_vec = torch.tensor(
                    [
                        local_ready,
                        int(local_ready or rate_limited),
                        -int(wait_expired),
                        -int(submission is not None),
                        -int(sub_has_bool),
                        int(bool(submission.decision)) if sub_has_bool else 1,
                    ],
                    dtype=torch.int,
                )
                self._all_reduce_attn_groups(sync_vec, torch.distributed.ReduceOp.MIN)
                agreed_ready = int(sync_vec[0].item())
                can_retry = bool(sync_vec[1].item())
                any_wait_expired = int(-sync_vec[2].item()) == 1
                any_submission = int(-sync_vec[3].item()) == 1
                any_sub_bool = int(-sync_vec[4].item()) == 1
                agreed_sub_bool = bool(sync_vec[5].item())
                if any_wait_expired:
                    return None
                if any_submission:
                    return agreed_sub_bool if any_sub_bool else None
            else:
                agreed_ready = local_ready
                can_retry = rate_limited

            if agreed_ready == 0:
                if can_retry:
                    # Paced: the limiter clears as transfers finish, not on the next pass.
                    self.storage_prefetch_retries.poll_miss(req_id, storage_hit_end)
                return

            # Built after the hit query, from its hit page keys; passed only when
            # this shard publishes, keeping every other call shape.
            event_kwargs = {}
            if getattr(self, "builds_storage_kv_event_metadata", False):
                recorder, page_size = self.tree_core.kv_events, self.page_size
                event_kwargs["kv_event_metadata_builder"] = lambda keys: (
                    recorder.prefetch_storage_metadata(
                        prefetch_key[: len(keys) * page_size],
                        matched_prefix_tokens,
                        last_hash,
                        storage_keys=keys,
                        media_identity=media_identity,
                    )
                )
            submission = self.cache_controller.submit_prefetch(
                request,
                prefetch_key,
                last_hash,
                prefix_keys,
                matched_prefix_tokens,
                aux_xfers or None,
                assume_stored=assume_stored,
                media_identity=media_identity,
                storage_read_metadata=storage_read_metadata,
                **event_kwargs,
            )
            operation = submission.operation
            if operation is None:
                assert submission.decision is not None
                self.cache_controller.append_host_mem_release(
                    extra_pools=aux_xfers or None
                )
                return submission.decision

            if stats is not None:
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
            handed_off = True
            if buffer_mode:
                # The query reads no tree state; pinning across it would hold the
                # anchor cap for a storage round trip, so the pin waits for IO commit.
                self.buffer_pipeline.set_prefix_ctx(
                    request,
                    matched_prefix_tokens,
                    extra_key=extra_key,
                    cache_salt=cache_salt,
                    media_identity=media_identity,
                )
            else:
                # Cache mode reserves the requested span up front; buffer mode
                # grants occupancy later at hit-alloc time, sized to the hit.
                self.cache_controller.prefetch_tokens_occupied += len(prefetch_key)
        finally:
            if not handed_off and anchor_lock_params is not None:
                self.dec_host_lock_ref(last_host_node_id, anchor_lock_params)

    def _start_storage_prefetch_wait(
        self, request: CacheRequestHandle, requested_tokens: int
    ) -> None:
        if (
            self.prefetch_stop_policy == "timeout"
            and request not in self._storage_prefetch_wait
        ):
            # Start at the first blocked admission poll; refetches keep this budget.
            pages = requested_tokens // self.page_size
            wait = _StoragePrefetchWait(
                timeout_s=self.prefetch_timeout_base
                + pages * self.prefetch_timeout_per_page,
            )
            wait.timer.observe(ready=False)
            self._storage_prefetch_wait[request] = wait

    def _storage_prefetch_wait_expired(self, request: CacheRequestHandle) -> bool:
        wait = self._storage_prefetch_wait.get(request)
        return wait is not None and (
            wait.expired
            or (wait.timer.running and wait.timer.elapsed() > wait.timeout_s)
        )

    def _prefetch_deadline_expired(self, operation: PrefetchOperation) -> bool:
        if operation.host_indices is not None and (
            operation.completed_tokens >= len(operation.hash_value) * self.page_size
        ):
            # KV landed: cutting the pending sidecar read would salvage nothing.
            return False
        return self._storage_prefetch_wait_expired(operation.handle)

    def _record_storage_prefetch_deadline(self, request: CacheRequestHandle) -> None:
        self.storage_prefetch_retries.cancel(request.rid)
        # Only a rank-agreed verdict can suppress retries, including on peers
        # that have not reached their conditional admission poll yet.
        self._storage_prefetch_wait.setdefault(
            request, _StoragePrefetchWait()
        ).expired = True

    def _mark_prefetch_deadline_expired(self, operation: PrefetchOperation) -> None:
        operation.deadline_expired = True
        self._record_storage_prefetch_deadline(operation.handle)

    @rank_consensus(same_results=True)
    def _can_terminate_prefetch(self, operation: PrefetchOperation) -> bool:
        if self.prefetch_stop_policy == "best_effort":
            return True
        if self.prefetch_stop_policy == "wait_complete":
            # Completion is committed by the ACK drain (sync-thread MIN-reduced
            # progress, rank-min queue drain); a vote here only adds collectives.
            return False
        if self.prefetch_stop_policy == "timeout":
            # The verdict is agreed once per tick by _vote_prefetch_deadlines,
            # which also terminates the operation (the poll then takes the
            # is_terminated path); a poll only reads it, so ranks may poll
            # different requests (batch_is_full, allocatable-request exits)
            # without a collective.
            wait = self._storage_prefetch_wait.get(operation.handle)
            return wait is not None and wait.expired
        return True

    def _storage_deadline_candidates(
        self,
    ) -> dict[CacheRequestHandle, Optional[PrefetchOperation]]:
        candidates: dict[CacheRequestHandle, Optional[PrefetchOperation]] = {
            request: info.operation for request, info in self.ongoing_prefetch.items()
        }
        if self.buffer_pipeline is not None:
            for request in self.buffer_pipeline.active_stream_requests():
                candidates.setdefault(request, None)
        return candidates

    def _vote_prefetch_deadlines(self) -> None:
        """Vote once per tick for active reads and streams parked between reads.

        Only PP0 supplies local votes. Its TP ranks take MAX and _all_reduce
        relays the verdict along PP. A stream with a storage operation uses the
        normal termination path. A stream between operations is retired here on
        every rank, even if only one rank has polled it.
        """
        if self.prefetch_stop_policy != "timeout":
            return
        candidates = self._storage_deadline_candidates()
        if not candidates:
            return
        expired = [0] * len(candidates)
        if self.pp_rank == 0:
            expired = [
                int(
                    self._prefetch_deadline_expired(operation)
                    if operation is not None
                    else self._storage_prefetch_wait_expired(request)
                )
                for request, operation in candidates.items()
            ]
        verdicts = torch.tensor(expired, dtype=torch.int, device="cpu")
        self._all_reduce(verdicts, torch.distributed.ReduceOp.MAX)
        for (request, operation), verdict in zip(candidates.items(), verdicts.tolist()):
            if not verdict:
                continue
            if operation is None:
                self._record_storage_prefetch_deadline(request)
                assert self.buffer_pipeline is not None
                self.buffer_pipeline.cancel_stream(request, reason="deadline")
            else:
                self._mark_prefetch_deadline_expired(operation)
                self.cache_controller.terminate_prefetch(operation)

    def _hicache_sync_digest(self) -> int:
        """Fold the deadline vote's candidate order and phases into the ready digest."""
        digest = self.tree_core.write_back_duplicate_reclaim_digest
        if self.enable_storage and self.prefetch_stop_policy == "timeout":
            candidates = self._storage_deadline_candidates()
            if candidates:
                live = "\0".join(
                    f"{handle.rid}\0{handle.attempt_id}\0{int(operation is not None)}"
                    for handle, operation in candidates.items()
                )
                digest = digest * 1000003 + zlib.crc32(live.encode()) + 1
        return digest

    def has_ongoing_prefetch(self, handle: CacheRequestHandle) -> bool:
        return handle in self.ongoing_prefetch or (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.has_active_stream(handle)
        )

    def bind_prefetch_ticket(self, req_id: str, decision: bool = True) -> None:
        # PP0 also records misses/skips; only hits travel with the request relay.
        with self.cache_controller.pp_prefetch_state_lock:
            self.cache_controller.pp_prefetch_decisions[req_id] = (
                PPPrefetchDecision.TICKETED if decision else PPPrefetchDecision.SKIPPED
            )

    def _is_pp_ticketed(self, request: CacheRequestHandle) -> bool:
        return (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_decisions.get(request.rid)
            is PPPrefetchDecision.TICKETED
        )

    def _pp_prefetch_ready(self, requests: list[CacheRequestHandle]) -> list[bool]:
        # PP0 decides; one exchange carries every verdict along the pipeline.
        ready = torch.tensor(
            [
                int(
                    self.pp_rank == 0
                    and self.cache_controller.is_pp_prefetch_ready(request.rid)
                )
                for request in requests
            ],
            dtype=torch.int,
            device="cpu",
        )
        self._all_reduce(ready, torch.distributed.ReduceOp.MAX)
        return [bool(flag) for flag in ready.tolist()]

    def _check_pp_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        if not self._pp_prefetch_ready([request])[0]:
            return False
        self._finish_pp_prefetch(request)
        return True

    def _finish_pp_prefetch(self, request: CacheRequestHandle) -> None:
        req_id = request.rid
        state = self.cache_controller.take_ready_pp_prefetch(req_id)
        if state is None:
            raise RuntimeError(
                f"PP prefetch became ready before local state existed: {req_id}"
            )

        operation = state.operation
        if operation.host_indices is None or operation.completed_tokens == 0:
            self.prefetch_loaded_tokens_by_reqid[request] = 0
            return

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
            media_identity=ticket.media_identity,
        )
        self.buffer_pipeline.try_lock_anchor(request, operation.completed_tokens)
        self.cache_controller.append_host_mem_release(
            operation.host_indices[operation.completed_tokens :]
        )
        self._handle_prefetch_result(operation)

    @rank_consensus(same_params=True)
    def poll_prefetch_progress(self, requests: list[CacheRequestHandle]) -> None:
        # Finishing a ticket clears its decision, so classify before the exchange.
        tickets, others = [], []
        for request in requests:
            (tickets if self._is_pp_ticketed(request) else others).append(request)
        if tickets:
            for request, ready in zip(tickets, self._pp_prefetch_ready(tickets)):
                if ready:
                    self._finish_pp_prefetch(request)
        for request in others:
            self.check_prefetch_progress(request)

    def waiting_storage_span(
        self, request: CacheRequestHandle
    ) -> Optional[tuple[int, int]]:
        if self.linker is not None:
            span = self.linker.waiting_storage_span(request)
            if span is not None:
                return span
        if self.buffer_pipeline is None:
            return None
        stream_span = self.buffer_pipeline.waiting_stream_span(request)
        if stream_span is not None:
            return stream_span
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

    def get_prefetch_load_stats(self) -> PrefetchLoadStats:
        if self.linker is not None:
            return self.linker.get_prefetch_load_stats()
        return PrefetchLoadStats()

    @rank_consensus(same_params=True, same_results=True)
    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        if self.linker is not None and self.linker.load_mode == "prefetch":
            return self.linker.check_prefetch_progress(request)
        if self._is_pp_ticketed(request):
            return self._check_pp_prefetch_progress(request)

        if request not in self.ongoing_prefetch:
            if (
                self.buffer_pipeline is not None
                and self.buffer_pipeline.has_active_stream(request)
            ):
                if self.prefetch_stop_policy == "wait_complete":
                    return False
                if self.prefetch_stop_policy == "timeout":
                    self._start_storage_prefetch_wait(
                        request, self.buffer_pipeline.stream_requested_tokens(request)
                    )
                    return False
                self.buffer_pipeline.cancel_stream(request, reason="best_effort")
                return True
            return True

        operation = self.ongoing_prefetch[request].operation

        if not operation.is_terminated():
            if not self._can_terminate_prefetch(operation):
                self._start_storage_prefetch_wait(
                    request, operation.stats_requested_tokens
                )
                return False
            if self.prefetch_stop_policy == "timeout":
                self._mark_prefetch_deadline_expired(operation)

        self.cache_controller.terminate_prefetch(operation)
        if operation.host_indices is None:
            if (
                self.buffer_pipeline is not None
                and self.buffer_pipeline.has_active_stream(request)
            ):
                reason = "deadline" if operation.deadline_expired else "best_effort"
                self.buffer_pipeline.cancel_stream(request, reason=reason)
            elif operation.deadline_expired:
                self._finish_storage_prefetch(request, 0, reason="deadline")
            else:
                self.storage_prefetch_retries.poll_miss(request.rid)
            self.revoke_pending_prefetch(request)
        else:
            self._handle_prefetch_result(operation)
        if self.buffer_pipeline is not None and self.buffer_pipeline.has_active_stream(
            request
        ):
            if self.prefetch_stop_policy == "best_effort":
                self.buffer_pipeline.cancel_stream(request, reason="best_effort")
                return True
            if self.prefetch_stop_policy == "timeout" and operation.deadline_expired:
                self.buffer_pipeline.cancel_stream(request, reason="deadline")
                return True
            return False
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
            rotation_base,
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

        if self.buffer_pipeline is not None:
            # No graft: release the rank-local tail beyond the synced usable
            # length, then park the bounce for admission-time consumption.
            return self.buffer_pipeline.stage_completed_prefetch(
                request, completed_tokens, hash_value
            )

        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            prefetch_key[:completed_tokens],
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self.page_size],
            rotation_base=rotation_base,
        )

        # Apply the host-insert walk's actions before the transfer commit.
        self._apply_cache_actions(insert_result.cache_actions)

        if insert_result.host_insert_dropped:
            self._resolve_storage_prefetch_tokens(
                request, insert_result.prefix_len, reason="already_cached"
            )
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
            # Cache mode has only completed L3 -> L2 here. Keep the usable
            # storage span unresolved until admission proves that L2 -> L1
            # load-back actually materialized it for this request.
            self._resolve_storage_prefetch_tokens(
                request, insert_result.prefix_len, reason="already_cached"
            )

        self.dec_host_lock_ref(last_host_node_id, anchor_lock_params)
        del self.ongoing_prefetch[request]
        self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)

        self.prefetch_loaded_tokens_by_reqid[request] = loaded_from_storage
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
        return (
            self.prefetch_loaded_tokens_by_reqid.pop(request, 0),
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None),
        )

    def pop_prefetch_rejected_tokens(self, request: CacheRequestHandle) -> int:
        """Pop the HBM-rejected token count recorded for a failed prefetch."""
        return self.linker.rejected_tokens.pop(request, 0) if self.linker else 0

    def staged_storage_prefix_end(self, request: CacheRequestHandle) -> int:
        if self.buffer_pipeline is None:
            return 0
        return self.buffer_pipeline.staged_prefix_end(request)

    def can_poll_prefetch_progress(self) -> bool:
        # The other stop policies end the prefetch when progress is checked.
        return self.enable_storage and self.prefetch_stop_policy == "wait_complete"

    @rank_consensus(same_params=True)
    def _abandon_attempt(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        self._storage_prefetch_wait.pop(request, None)
        if self.linker is not None:
            self.linker.release_request(request)
        self.prefetch_loaded_tokens_by_reqid.pop(request, None)
        self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        if self._heals_storage_swa_gap:
            self._storage_swa_gap_end_by_reqid.pop(request, None)
        self.storage_prefetch_retries.cancel(rid)
        if (
            self.buffer_pipeline is not None
            and self.cache_controller.pp_prefetch_command_group is not None
            and self.cache_controller.release_pp_prefetch(rid)
        ):
            return
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.cancel_stream(request)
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
            self.buffer_pipeline.cancel_stream(request)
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
        if self.host_memory_mode != "buffer_only" or operation.deadline_expired:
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

    def _record_storage_swa_gap(self, operation) -> None:
        """Remember where storage's Full KV ends when the rank-agreed hit stops
        short of it for want of an SWA window: the request recomputes that KV,
        and a branch there ends a node, whose window the backup then stores."""
        # A cut query's agreed hit may be a MIN over skipped lookups, not a verdict.
        if not self._heals_storage_swa_gap or operation.deadline_expired:
            return
        kv_pages = operation.query_pool_hit_pages.get(PoolName.KV)
        if kv_pages is None:
            return
        # The KV boundary counts pages from the untrimmed query start.
        kv_end = (
            operation.storage_start
            + (kv_pages - operation.prefetch_kv_page_offset) * self.page_size
        )
        # An insert stops only at a page boundary, so an unaligned point would
        # cap every later insert of the request.
        assert kv_end % self.page_size == 0, (operation.storage_start, kv_pages)
        restorable_end = operation.storage_start + operation.storage_hit_count
        # A shorter gap than one worth fetching is not worth a window either.
        if kv_end - restorable_end >= self.prefetch_threshold:
            self._storage_swa_gap_end_by_reqid[operation.handle] = kv_end
        else:
            self._storage_swa_gap_end_by_reqid.pop(operation.handle, None)

    def _branch_at_storage_swa_gap(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        """Report the recorded gap end as the SWA branch point, unless the tree
        reports its own branch or already matches past it."""
        if params.req is None or result.swa_branching_seqlen is not None:
            return result
        branch = self._storage_swa_gap_end_by_reqid.get(params.req.cache_request_handle)
        if (
            branch is None
            or branch <= result.device_prefix_len + result.host_hit_length
        ):
            return result
        return result._replace(swa_branching_seqlen=branch)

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
        return self._prefetch_outcome_stats.copy()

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
        prefix_tokens, extra_key, cache_salt, media_identity = prefix_ctx
        # Prefix context excludes the boundary token; the suffix owns it even
        # when all FULL pages are trimmed and only sidecars remain to fetch.
        new_prefix_tokens = prefix_tokens + list(old_key.token_ids[:trim_tokens])
        self.buffer_pipeline._prefetch_prefix_ctx[request] = (
            new_prefix_tokens,
            extra_key,
            cache_salt,
            media_identity,
        )
        info = info._replace(
            prefetch_key=RadixKey(
                old_key.raw_token_ids()[trim_tokens:],
                extra_key=old_key.extra_key,
                is_bigram=old_key.is_bigram,
                cache_salt=old_key.cache_salt,
                # a fully trimmed EAGLE span retains its one raw boundary token
                media_identity=old_key.media_identity.slice(
                    trim_tokens, old_key._raw_len()
                ),
                request_cache_salt=old_key.request_cache_salt,
            )
        )
        self.ongoing_prefetch[request] = info
        self.cache_controller.trim_prefetch_full_head(operation, trim_tokens)
        # Labeled at admission: FULL reusable only with the fetched aux tail is a
        # storage hit there, not device_covered.
        return info, hit_tokens - trim_tokens, original_hit_tokens

    def revoke_pending_prefetch(
        self, request: CacheRequestHandle, *, reason: Optional[str] = None
    ) -> None:
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.cancel_stream(request, reason=reason)
        self._finish_storage_prefetch(
            request, fulfilled_tokens=0, reason=reason or "dropped"
        )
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
                for _ in range(n):
                    # Block when there are not enough elements.
                    # All TP/PP ranks must consume the same number of elements.
                    item = q.get()
                    yield item

        buffer_mode = self.host_memory_mode == "buffer_only"

        def _try_alloc_storage_hit(
            operation, info: Optional[_OngoingPrefetch] = None
        ) -> bool:
            """Allocate the hit-sized bounce and launch the transfer.
            Returns False when staging pressure defers the allocation
            (buffer mode parks and retries; cache mode revokes)."""
            request = operation.handle
            hit_tokens = operation.storage_hit_count
            if info is None:
                info = self.ongoing_prefetch.get(request)
                if info is None or info.operation is not operation:
                    return (
                        True  # aborted/cleaned or superseded by retry; nothing to retry
                    )
                if operation.is_terminated():
                    if operation.deadline_expired:
                        # Cut by the tick vote while parked: same reason as the poll.
                        self._finish_storage_prefetch(request, 0, reason="deadline")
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
                    # A stream may already have published earlier chunks.
                    self.revoke_pending_prefetch(request, reason="device_covered")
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
            rotation_base = self._prefetch_rotation_base(
                info.anchor_node_id, info.prefetch_key
            )
            host_indices, alloc_len = cc.allocate_storage_hit(
                operation,
                hit_tokens,
                allow_partial=allow_partial,
                min_tokens=self.prefetch_threshold if allow_partial else hit_tokens,
                evict_host=self.evict_host,
                start_owner=(
                    rotation_base + operation.storage_start // self.page_size
                    if rotation_base is not None
                    else None
                ),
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
            self.ongoing_prefetch[request] = info._replace(
                host_indices=host_indices, rotation_base=rotation_base
            )
            cc.prefetch_buffer.put(operation)
            return True

        def _drain_and_alloc_storage_hit():
            # Parked hits first, in line order (buffer only).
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
                if info is None or info.operation is not operation:
                    if info is None and hit_tokens > 0:
                        self.discard_storage_prefetch_accounting(request)
                    continue
                self._record_storage_swa_gap(operation)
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
                if parked_ahead or not _try_alloc_storage_hit(operation, info):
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
            acked = list(_drain_queue(cc.ack_backup_queue, n_backup))
            if not acked:
                return 0
            page_size = self.page_size
            # The requested KV span comes from the scheduler-side record, not
            # the operation: a native controller's operation exposes only its
            # id and completed_tokens. None is a write no longer tracked
            # (dropped by reset or detach) or a buffer-mode write of another
            # pool, which carries no KV pages and settles whole.
            requested = [self._backup_requested_tokens_of(op.id) for op in acked]
            if cc.backup_skip:
                # Not the KV writer (replicated MLA KV): this rank's
                # completed_tokens carries no KV evidence, so it vouches for
                # the whole span; its own rank-sharded sidecars are written
                # whole or logged by the controller.
                written = [req or 0 for req in requested]
            else:
                written = [
                    self._backup_written_tokens(op, req)
                    for op, req in zip(acked, requested)
                ]
            if n_backup is not None:
                # n_backup is the rank-agreed count, so this tensor has the
                # same shape on every rank. One MIN gives every rank the same
                # written prefix per operation: backup submission and acks
                # have no other collective and the acks pair by position, so
                # beliefs settled from a rank-local count would diverge. The
                # local detach drain passes None and enters no collective.
                votes = torch.tensor(written, dtype=torch.int64)
                self._all_reduce_storage_drain(votes)
                written = votes.tolist()
            for operation, req, done in zip(acked, requested, written):
                if req is not None and not (0 <= done <= req and done % page_size == 0):
                    raise RuntimeError(
                        f"HiCache storage backup operation {operation.id} reported "
                        f"{done} written tokens of {req} (page size {page_size})"
                    )
                self._finish_backup_ack(
                    operation,
                    requested_tokens=req,
                    agreed_tokens=done,
                    log_metrics=log_metrics,
                )
            return len(acked)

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

    def _all_reduce_storage_drain(self, data: torch.Tensor) -> None:
        """MIN-reduce a per-drain tensor over the ranks whose storage drain
        runs in lockstep, as _sync_hicache_ready_counts reduces the counts:
        every TP rank of each PP stage in buffer_only mode (each stage drains
        its own completions), else PP0's TP verdict propagated along PP."""
        if self.host_memory_mode == "buffer_only" and self.pp_size > 1:
            self._all_reduce_attn_groups(data, torch.distributed.ReduceOp.MIN)
        else:
            self._all_reduce(data, torch.distributed.ReduceOp.MIN)

    def _backup_written_tokens(self, operation, requested: Optional[int]) -> int:
        return min(operation.completed_tokens, requested or 0)

    def _backup_requested_tokens_of(self, operation_id: int) -> Optional[int]:
        """Requested KV tokens of an acked storage write; None for a write no
        longer tracked (dropped by reset or detach) and for a buffer-mode
        write of another pool, which carries no KV pages and settles whole."""
        if self.buffer_pipeline is None:
            return self._backup_requested_tokens.get(operation_id)
        entry = self.buffer_pipeline.ongoing_backup.get(operation_id)
        if entry is None or entry.intent.pool != PoolName.KV:
            return None
        return len(entry.keys_by_pool[PoolName.KV]) * self.page_size

    def _finish_backup_ack(
        self,
        operation,
        *,
        requested_tokens: Optional[int],
        agreed_tokens: int,
        log_metrics: bool,
    ) -> None:
        """Settle one acked storage write at its agreed written prefix.

        Buffer mode believes only the written keys; the unwritten tail is
        neither believed nor in flight, so the next write-through piece that
        covers it writes it. Cache mode releases the host lock as before:
        the span is sent again when the node's host copy is evicted and the
        node is hit again, the existing write-through cycle. Nothing is
        retried here; a shortfall is logged and counted.
        """
        page_size = self.page_size
        short = requested_tokens is not None and agreed_tokens < requested_tokens
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.finish_storage_write_ack(
                operation.id,
                written_pages=(
                    None if requested_tokens is None else agreed_tokens // page_size
                ),
            )
        else:
            self._backup_requested_tokens.pop(operation.id, None)
            entry = self.ongoing_backup.pop(operation.id, None)
            if entry is not None:
                node_id, lock_params = entry
                self.dec_host_lock_ref(node_id, lock_params)
        if short:
            logger.warning(
                "HiCache storage backup operation %d wrote %d of %d tokens; the "
                "tail stays un-backed until a later write-through covers it.",
                operation.id,
                agreed_tokens,
                requested_tokens,
            )
        if (
            log_metrics
            and self.enable_storage_metrics
            and self.storage_metrics_collector is not None
        ):
            collector = self.storage_metrics_collector
            # What this rank wrote of the agreed prefix.
            collector.log_backuped_tokens(
                min(operation.completed_tokens, agreed_tokens)
            )
            collector.observe_backup_storage_duration(
                time.perf_counter() - operation.enqueue_time
            )
            if short:
                collector.log_storage_backup_failed_tokens(
                    requested_tokens - agreed_tokens
                )

    def drain_storage_control_queues(self) -> None:
        """PP=1 only (test kits): under PP, check_hicache_events drains only what
        every stage has received."""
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
        self._restart_storage_totals()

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
        ack_meta_map = getattr(self, "_ack_load_meta", None)
        cc = getattr(self, "cache_controller", None)
        counter = getattr(cc, "layer_done_counter", None) if cc is not None else None
        counter_events = getattr(counter, "events", None)
        ready_count = 0
        for ack in ack_queue:
            meta = ack_meta_map.get(id(ack)) if ack_meta_map else None
            consumer_idx = meta[0] if meta is not None else -1
            load_gen = meta[1] if meta is not None else None
            if load_gen is not None and load_gen.outcome == "failed":
                ready_count += 1
                continue
            counter_ev = (
                getattr(counter_events[consumer_idx], "finish_event", None)
                if counter_events is not None
                and 0 <= consumer_idx < len(counter_events)
                else None
            )
            if getattr(ack.finish_event, "failed", False) or (
                counter_ev is not None and getattr(counter_ev, "failed", False)
            ):
                ready_count += 1
                continue
            try:
                done = bool(ack.finish_event.query())
                if (
                    done
                    and counter_ev is not None
                    and counter_ev is not ack.finish_event
                ):
                    done = bool(counter_ev.query())
            except Exception:
                # Treat an errored event as terminal so loading_check drains
                # and rolls back its nodes instead of wedging the ack queue.
                ready_count += 1
                continue
            if not done:
                break
            ready_count += 1
        return ready_count

    def _storage_queue_sizes(
        self, extra_pool_names: tuple[PoolName, ...]
    ) -> tuple[int, ...]:
        cc = self.cache_controller
        return (
            cc.prefetch_hit_queue.qsize(),
            cc.ack_prefetch_queue.qsize(),
            cc.ack_backup_queue.qsize(),
            cc.host_mem_release_queue.qsize(),
            *(cc.extra_host_mem_release_queues[n].qsize() for n in extra_pool_names),
        )

    def _open_pp_ready_store(self) -> None:
        # Runs in the tick, where storage is on at the same point on every stage.
        if not self._pp_store_expected or self._pp_ready_store is not None:
            return
        relay = _PPSyncAddressRelay(self)
        try:
            self._pp_ready_store = PPConsensusStore(self.pp_size, self.pp_rank, relay)
        except Exception:
            if not relay.exchanged:
                # Keep the PP-sync stream aligned: PP0 says "no store", the rest hear it.
                with suppress(RuntimeError):
                    relay.broadcast_object(None)
            if relay.address is not None:
                raise  # PP0 opened a store this rank cannot join
            if self.pp_rank == 0:
                self._pp_store_open_failures += 1
                if self._pp_store_open_failures in (1, _PP_STORE_OPEN_ERROR_TICKS):
                    log = (
                        logger.warning
                        if self._pp_store_open_failures == 1
                        else logger.error
                    )
                    log(
                        "HiCache PP storage drain: PP0 could not open its PP store "
                        "(%d ticks in a row); retrying every tick, and nothing is "
                        "drained until it opens.",
                        self._pp_store_open_failures,
                        exc_info=True,
                    )

    def _storage_ready_key(self, index: int) -> str:
        return f"hicache_storage:{self._storage_epoch}:{index}"

    def _storage_drained_counts(self, num_queues: int) -> tuple[int, ...]:
        # Sized on the first report of an epoch; the extra host pools are fixed by then.
        if not self._storage_drained:
            self._storage_drained = (0,) * num_queues
        return self._storage_drained

    def _report_storage_totals(self, sizes: tuple[int, ...]) -> None:
        # Items received so far (drained + queued) only grow, so PP0 may read
        # a stale total and still never ask a stage for more than it holds.
        drained = self._storage_drained_counts(len(sizes))
        for index, (done, size) in enumerate(zip(drained, sizes)):
            key = self._storage_ready_key(index)
            if self._pp_ready_store.get(key) != done + size:
                self._pp_ready_store[key] = done + size

    def _min_storage_totals(self, sizes: tuple[int, ...]) -> tuple[int, ...]:
        drained = self._storage_drained_counts(len(sizes))
        store = self._pp_ready_store
        peer_totals = [
            (
                store.collect(self._storage_ready_key(index))[1:]
                if store is not None
                else [None] * (self.pp_size - 1)
            )
            for index in range(len(sizes))
        ]
        self._warn_on_unreported_stages(sizes=sizes, peer_totals=peer_totals)
        # A stage that has not reported in this epoch holds nothing undrained.
        return tuple(
            min(done + size, *(done if t is None else t for t in totals)) - done
            for done, size, totals in zip(drained, sizes, peer_totals)
        )

    def _warn_on_unreported_stages(
        self, *, sizes: tuple[int, ...], peer_totals: list[list[Optional[int]]]
    ) -> None:
        # Epochs out of step (unequal resets or detaches across stages) look like
        # a stage that never reports: PP0 relays 0 and the queues only grow.
        unreported = any(sizes) and any(None in totals for totals in peer_totals)
        self._storage_unreported_rounds = (
            self._storage_unreported_rounds + 1 if unreported else 0
        )
        if self._storage_unreported_rounds == _STORAGE_UNREPORTED_WARN_ROUNDS:
            missing = sorted(
                {
                    rank
                    for totals in peer_totals
                    for rank, total in enumerate(totals, start=1)
                    if total is None
                }
            )
            logger.warning(
                "HiCache PP storage drain: PP ranks %s sent no queue totals for "
                "storage epoch %d in %d rounds while PP0 has items queued; nothing "
                "is drained until they do (epochs out of step across stages?).",
                missing,
                self._storage_epoch,
                self._storage_unreported_rounds,
            )

    def _restart_storage_totals(self) -> None:
        # A rank-local drain or clear desyncs the drained counts; a new epoch
        # keeps PP0 from reading totals counted against the old ones.
        if self._pp_ready_store is not None:
            for index in range(len(self._storage_drained)):
                self._pp_ready_store.pop(self._storage_ready_key(index))
        self._storage_epoch += 1
        self._storage_drained = ()
        self._storage_unreported_rounds = 0

    def _sync_hicache_ready_counts(
        self, *, extra_counts: tuple[int, ...] = ()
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
            if self._pp_ready_store is not None and self.enable_storage:
                self._report_storage_totals(self._storage_queue_sizes(extra_pool_names))
        else:
            write_acks = self._count_ready_acks(cc.ack_write_queue)
            load_acks = self._count_ready_acks(cc.ack_load_queue)
            storage_queue_sizes = (
                self._storage_queue_sizes(extra_pool_names)
                if self.enable_storage
                else ()
            )
            if self._pp_store_expected and storage_queue_sizes:
                storage_queue_sizes = self._min_storage_totals(storage_queue_sizes)

        # Piggybacked TP check: [digest, -digest] MIN-reduces to [min, -max],
        # equal iff reclaim victim order and live prefetch set matched on every rank.
        digest = self._hicache_sync_digest()
        # Publishing backends add a 0/1 column, 0 when this rank's events are due;
        # its MIN is 0 iff any rank is due, so all ranks enter the same drain.
        event_column = ()
        if self.storage_kv_events_enabled:
            # Coalesce for an interval, unless the drain needs no collective.
            due = self.cache_controller.storage_backend.pending_kv_events() and (
                not self._storage_event_gather_groups()
                or time.monotonic() - self._storage_events_drained_at
                >= _STORAGE_KV_EVENT_DRAIN_INTERVAL_S
            )
            event_column = (0 if due else 1,)
        storage_queue_sizes += extra_counts
        counts_end = 2 + len(storage_queue_sizes)
        exchange = (
            self._shm_count_exchange(width=counts_end + len(event_column) + 2)
            if extra_counts
            else self._shm_count_exchange()
        )
        if exchange is not None:
            values = [
                write_acks,
                load_acks,
                *storage_queue_sizes,
                *event_column,
                *fold_u64(digest),
            ]
            # Storage adds a count per extra host pool; a row wider than the table
            # takes the gloo reduce below.
            if len(values) <= exchange.width:
                rows = exchange.allgather(values)
                assert all(row[-2:] == rows[0][-2:] for row in rows), (
                    "write_back duplicate-reclaim victims or live storage "
                    "prefetches diverged across TP ranks"
                )
                mins = [min(col) for col in zip(*rows)]
                if event_column and mins[counts_end] == 0:
                    self._drain_storage_kv_events()
                return mins[0], mins[1], tuple(mins[2:counts_end]), extra_pool_names
        ready_counts = torch.tensor(
            [
                write_acks,
                load_acks,
                *storage_queue_sizes,
                *event_column,
                digest,
                -digest,
            ],
            dtype=torch.int64,
            device="cpu",
        )
        if self.host_memory_mode == "buffer_only" and self.pp_size > 1:
            self._all_reduce_attn_groups(ready_counts, torch.distributed.ReduceOp.MIN)
        else:
            self._all_reduce(ready_counts, torch.distributed.ReduceOp.MIN)

        count_values = list(map(int, ready_counts.tolist()))
        assert digest == count_values[-2] and digest == -count_values[-1], (
            "write_back duplicate-reclaim victims or live storage prefetches "
            "diverged across PP/TP ranks"
        )
        if event_column and count_values[counts_end] == 0:
            self._drain_storage_kv_events()
        return (
            count_values[0],
            count_values[1],
            tuple(count_values[2:counts_end]),
            extra_pool_names,
        )

    def _shm_count_exchange(self, *, width: int = 0) -> Optional[ShmTagExchange]:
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
        # A publishing backend's event column makes a dense storage row 9 wide.
        # An exchange is cached by group and name, not by row width.
        kind = f"hicache_{width}" if width else "hicache"
        width = max(width, 8 + int(self.storage_kv_events_enabled))
        return get_shm_exchange(group, kind, multihost=True, width=width)

    def _storage_event_gather_groups(self) -> list:
        """The attention groups the storage KV event drain gathers over.

        Empty when one shard holds every published page: the publisher keeps
        its own batch, with no collective.
        """
        if self._storage_event_groups is None:
            groups = [
                group
                for group in (self.attn_cp_group, self.attn_tp_group)
                if group is not None
                and torch.distributed.get_world_size(group=group) > 1
            ]
            if not groups and self.tp_world_size > 1:
                groups = [self.tp_group]
            if self._storage_event_reducer.shard_count == 1:
                groups = []
            self._storage_event_groups = groups
        return self._storage_event_groups

    def _drain_storage_kv_events(self) -> None:
        """Join every attention shard's backend residency into published events.

        Every rank calls it in the same sync step. It gathers this DP
        replica's attention groups to the rank that publishes KV events (CP
        first, then TP among CP rank 0); a rank that is not a group's root
        drops out after sending. Other shards send compact page rows; the
        publisher keeps its own events, whose identities it publishes.
        """
        self._storage_events_drained_at = time.monotonic()
        backend = self.cache_controller.storage_backend
        reducer = self._storage_event_reducer
        events = backend.take_kv_events()
        publishes = self.tree_core.kv_events.enabled
        # The publisher, group rank 0 of every gather, reduces its own shard
        # from its events, and replicas of a shard are out of range: both send
        # nothing.
        # One shard has no other to compare identity digests with.
        digests = reducer.shard_count > 1
        batches = (
            {backend.kv_event_shard: page_rows(events, digests=digests)}
            if not publishes and backend.kv_event_shard < reducer.shard_count
            else {}
        )
        for group in self._storage_event_gather_groups():
            root = torch.distributed.get_global_rank(group, 0)
            gathered = (
                [None] * torch.distributed.get_world_size(group=group)
                if torch.distributed.get_rank() == root
                else None
            )
            torch.distributed.gather_object(batches, gathered, dst=root, group=group)
            if gathered is None:
                return
            batches = {
                shard: rows for batch in gathered for shard, rows in batch.items()
            }
        if not publishes:
            return
        for event in reducer.update(
            batches, local_shard=backend.kv_event_shard, local_events=events
        ):
            self.tree_core.kv_events.enqueue(event)

    def _can_fence_write_back_on_streams(self) -> bool:
        # Freed slots must only be rewritten in current/forward/load stream
        # order, and host pages must not be read by the CPU before their copy lands.
        cc = self.cache_controller
        return (
            cc is not None
            and cc.write_fence_stream is not None
            and cc.load_fence_stream is cc.write_fence_stream
            and not self.enable_storage
            and self.buffer_pipeline is None
            and self.linker is None
            and not get_memory().enable_unified_memory
            and get_disagg().disaggregation_mode != "decode"
        )

    def _write_back_wait_streams(self) -> tuple:
        """The streams that wait on a stream-fenced copy: the forward stream (and
        through it the load stream), and the current stream when needed."""
        cc = self.cache_controller
        # Without overlap the forward and state copies run on the current stream.
        # Frees that act at once take effect on the current stream too.
        if (
            cc.forward_on_fence_stream
            and not self.token_to_kv_pool_allocator.frees_act_at_once
        ):
            return (cc.write_fence_stream,)
        return (device_module.current_stream(), cc.write_fence_stream)

    def _fence_write_back_on_streams(self) -> None:
        """Submit queued write-backs and order the forward stream (and through it
        the load stream) behind them instead of blocking the host on the copies."""
        cc = self.cache_controller
        cc.start_writing()
        streams = self._write_back_wait_streams()
        for ack in cc.ack_write_queue:
            for stream in streams:
                stream.wait_event(ack.finish_event)
            for ack_id in ack.node_ids:
                if ack_id in self.ongoing_write_through:
                    self._finish_write_through_ack(ack_id)
            self._fenced_write_acks.append(ack)
        cc.ack_write_queue.clear()
        assert len(self.ongoing_write_through) == 0
        self._log_fenced_write_acks()

    def _log_fenced_write_acks(self) -> None:
        acks = self._fenced_write_acks
        while acks and acks[0].finish_event.query():
            self._log_write_ack_metrics(acks.popleft())

    def wait_fenced_writes(self) -> None:
        """Wait for the stream-fenced write-back copies, which
        ongoing_write_through no longer tracks."""
        acks = self._fenced_write_acks
        while acks:
            ack = acks.popleft()
            ack.finish_event.synchronize()
            self._log_write_ack_metrics(ack)

    def writing_check(
        self, write_back: bool = False, finish_count: Optional[int] = None
    ) -> None:
        """Poll write-through completions."""
        cc = self.cache_controller
        if cc is None:
            return
        if self._fenced_write_acks:
            self._log_fenced_write_acks()

        if write_back:
            # Blocking: submit what is still queued, then wait for every ack.
            if self.queued_backups:
                self._drain_queued_backups()
            cc.start_writing()
            while self.ongoing_write_through:
                for ack in cc.ack_write_queue:
                    ack.finish_event.synchronize()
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
            ack.finish_event.synchronize()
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

    def _remove_nodes_from_load_queue(self, node_id_set: set[NodeId]) -> None:
        cc = getattr(self, "cache_controller", None)
        if cc is None or not hasattr(cc, "load_queue") or not node_id_set:
            return
        kept = []
        for op in cc.load_queue:
            op_nids = getattr(op, "node_ids", None)
            if op_nids is None:
                if op not in node_id_set:
                    kept.append(op)
            elif not (set(op_nids) & node_id_set):
                kept.append(op)
        cc.load_queue[:] = kept

    def _refresh_tainted_nodes(self) -> None:
        """Expand active tainted spans so split fragments stay tainted."""
        spans = getattr(self, "_tainted_spans", None)
        if not spans:
            return
        tainted = self._tainted_device_nodes
        quarantined = self._quarantined_nodes
        live_spans: list[tuple[NodeId, Optional[NodeId], bool]] = []
        for anchor_id, stop_ancestor_id, is_quarantine in spans:
            try:
                path = self.tree_core.collect_path_info([anchor_id])[0]
            except Exception:
                continue
            if not path:
                continue
            has_live = False
            for info in reversed(path):
                if stop_ancestor_id is not None and info.node_id == stop_ancestor_id:
                    break
                if not self.tree_core.is_full_device_evicted(info.node_id):
                    tainted.add(info.node_id)
                    if is_quarantine:
                        quarantined.add(info.node_id)
                    has_live = True
            if has_live:
                live_spans.append((anchor_id, stop_ancestor_id, is_quarantine))
        self._tainted_spans = live_spans

    def taint_device_node_span(
        self,
        anchor_node_id: NodeId,
        stop_ancestor_id: Optional[NodeId] = None,
        *,
        quarantine: bool = False,
    ) -> None:
        """Mark all device-resident nodes on ``(stop_ancestor_id, anchor_node_id]``
        as tainted so no request can match or reuse them in L1."""
        self._tainted_spans.append((anchor_node_id, stop_ancestor_id, quarantine))
        self._refresh_tainted_nodes()

    def has_tainted_ancestor(self, node_id: Optional[NodeId]) -> bool:
        """Return True if ``node_id`` or any ancestor on its root path is tainted."""
        if node_id is None:
            return False
        if not getattr(self, "_tainted_spans", None) and not getattr(
            self, "_tainted_device_nodes", None
        ):
            return False
        self._refresh_tainted_nodes()
        tainted = self._tainted_device_nodes
        if not tainted:
            return False
        if node_id in tainted:
            return True
        try:
            path = self.tree_core.collect_path_info([node_id])[0]
        except Exception:
            return False
        return any(info.node_id in tainted for info in path)

    def _earliest_tainted_offset(self, result: MatchResult) -> Optional[int]:
        """Return the earliest token offset of any tainted node along
        ``best_match_node`` or ``last_device_node`` (None if clean)."""
        self._refresh_tainted_nodes()
        tainted = self._tainted_device_nodes
        if not tainted:
            return None
        earliest: Optional[int] = None
        seen_nodes: set[NodeId] = set()
        for endpoint in (
            result.best_match_node,
            result.last_device_node,
            getattr(result, "last_visited_node_id", None),
        ):
            if endpoint is None or endpoint in seen_nodes:
                continue
            seen_nodes.add(endpoint)
            try:
                path = self.tree_core.collect_path_info([endpoint])[0]
            except Exception:
                continue
            for info in path:
                if info.node_id in tainted:
                    if earliest is None or info.path_start < earliest:
                        earliest = info.path_start
                    break
        return earliest

    def _key_overlaps_tainted_nodes(self, key: RadixKey) -> bool:
        """Return True if ``key`` traverses any still-resident tainted node."""
        if not self._tainted_device_nodes and not self._tainted_spans:
            return False
        probe = self.tree_core.match_prefix(MatchPrefixParams(key=key))
        self._apply_cache_actions(probe.cache_actions)
        return self._earliest_tainted_offset(probe) is not None

    def _reclaim_tainted_device_nodes(self) -> None:
        """Demote unlocked tainted device nodes strictly leaf-to-root via
        TreeCore's backend-neutral evictable D-leaf walk (100% compatible with
        both PythonUnifiedTreeCore and RustTreeCore)."""
        if getattr(self, "_in_tainted_reclaim", False):
            return
        if not getattr(self, "_tainted_spans", None) and not getattr(
            self, "_tainted_device_nodes", None
        ):
            return
        self._in_tainted_reclaim = True
        try:
            self._refresh_tainted_nodes()
            tainted = self._tainted_device_nodes
            if not tainted:
                self._tainted_spans.clear()
                return

            while tainted:
                made_progress = False
                for nid in list(tainted):
                    try:
                        if self.tree_core.is_full_device_evicted(nid):
                            tainted.discard(nid)
                            self._quarantined_nodes.discard(nid)
                    except Exception:
                        tainted.discard(nid)
                        self._quarantined_nodes.discard(nid)
                if not tainted:
                    break

                budget = self.tree_core.full_evictable_size()
                if budget <= 0:
                    break

                # Enumerate all currently unlocked, device-resident D-leaves
                # (zero device-resident children, regardless of host-only
                # children or unrelated locked branches).
                d_leaves: list[NodeId] = []
                self.tree_core.evict_device_start(BASE_COMPONENT_TYPE, budget)
                try:
                    zero_tracker = {BASE_COMPONENT_TYPE: 0}
                    while True:
                        step = self.tree_core.evict_device_next_node(
                            BASE_COMPONENT_TYPE, zero_tracker
                        )
                        if step.device_frees or step.host_frees or step.cache_actions:
                            self._apply_eviction_result_maybe_quarantined(
                                step, quarantine=False
                            )
                        if step.node_id is None and not step.made_progress:
                            break
                        if step.node_id is not None:
                            d_leaves.append(step.node_id)
                finally:
                    self.tree_core.evict_device_end(BASE_COMPONENT_TYPE)

                if not d_leaves:
                    break

                for leaf_id in d_leaves:
                    if leaf_id in self.ongoing_load_back:
                        continue
                    try:
                        if self.tree_core.is_full_device_evicted(leaf_id):
                            tainted.discard(leaf_id)
                            self._quarantined_nodes.discard(leaf_id)
                            continue
                        path = self.tree_core.collect_path_info([leaf_id])[0]
                    except Exception:
                        tainted.discard(leaf_id)
                        self._quarantined_nodes.discard(leaf_id)
                        continue

                    if not any(info.node_id in tainted for info in path):
                        continue

                    quarantine = leaf_id in self._quarantined_nodes
                    parent_id = path[-1].parent_id if path else None
                    if self.tree_core.is_backuped(leaf_id):
                        result = self.tree_core.demote(leaf_id)
                        self._apply_eviction_result_maybe_quarantined(
                            result, quarantine=quarantine
                        )
                        try:
                            reclaimed = self.tree_core.is_full_device_evicted(leaf_id)
                        except KeyError:
                            reclaimed = True
                    else:
                        drop_res = self.tree_core.drop_subtree_no_host(leaf_id)
                        self._apply_eviction_result_maybe_quarantined(
                            drop_res, quarantine=quarantine
                        )
                        reclaimed = bool(drop_res.is_dropped)
                    if not reclaimed:
                        continue

                    tainted.discard(leaf_id)
                    self._quarantined_nodes.discard(leaf_id)
                    # Advance any span whose anchor was just demoted so
                    # remaining split ancestors stay tracked until demoted too.
                    if parent_id is not None and self._tainted_spans:
                        updated_spans: list[tuple[NodeId, Optional[NodeId], bool]] = []
                        for anchor_id, stop_id, is_q in self._tainted_spans:
                            if anchor_id == leaf_id:
                                if parent_id != stop_id and not self.tree_core.is_root(
                                    parent_id
                                ):
                                    updated_spans.append((parent_id, stop_id, is_q))
                            else:
                                updated_spans.append((anchor_id, stop_id, is_q))
                        self._tainted_spans = updated_spans
                    made_progress = True

                if not made_progress:
                    break

            self._refresh_tainted_nodes()
        finally:
            self._in_tainted_reclaim = False

    def _taint_batch_nodes(
        self, node_ids: Sequence[NodeId], *, quarantine: bool = False
    ) -> None:
        meta_map = getattr(self, "_load_back_meta", None) or {}
        for ack_id in node_ids:
            entries = meta_map.get(ack_id)
            if entries:
                loaded_node_ids, stop_ancestor_id = entries[0]
                if loaded_node_ids:
                    self.taint_device_node_span(
                        ack_id, stop_ancestor_id, quarantine=quarantine
                    )
            else:
                try:
                    if not self.tree_core.is_full_device_evicted(ack_id):
                        path = self.tree_core.collect_path_info([ack_id])[0]
                        parent_id = path[-1].parent_id if path else None
                        self.taint_device_node_span(
                            ack_id, parent_id, quarantine=quarantine
                        )
                except Exception:
                    pass

    def rollback_load_back(
        self,
        node_ids: Sequence[NodeId],
        *,
        quarantine_device_slots: bool = False,
        remove_from_load_queue: bool = False,
    ) -> None:
        """Roll back committed-but-failed load-back nodes back to host-only state.

        Releases ongoing_load_back locks/pins, taints every device node loaded
        by the failed operation so subsequent requests never match unwritten or
        corrupted KV in L1, and demotes unlocked leaves leaf-to-root. When
        ``quarantine_device_slots`` is True (unquiesced async DMA fault),
        detached device slots are retired instead of being freed back to the
        allocator.
        """
        if remove_from_load_queue:
            self._remove_nodes_from_load_queue(set(node_ids))

        meta_map = getattr(self, "_load_back_meta", None)
        pending_nodes = getattr(self, "_pending_load_back_nodes", None)
        for ack_id in node_ids:
            if pending_nodes is not None and ack_id in pending_nodes:
                pending_nodes.remove(ack_id)
            if (
                self.buffer_pipeline is not None
                and self.buffer_pipeline.try_finish_load_back(ack_id)
            ):
                continue
            if self._mamba_host_only_checkpoint():
                entry = self.ongoing_load_back.get(ack_id)
                if not entry:
                    continue
                receipt = entry.pop(0)
                if not entry:
                    del self.ongoing_load_back[ack_id]
            else:
                receipt = self.ongoing_load_back.pop(ack_id, None)
                if receipt is None:
                    continue

            loaded_node_ids: tuple[NodeId, ...] = ()
            stop_ancestor_id: Optional[NodeId] = None
            if meta_map is not None:
                meta_list = meta_map.get(ack_id)
                if meta_list:
                    loaded_node_ids, stop_ancestor_id = meta_list.pop(0)
                    if not meta_list:
                        del meta_map[ack_id]

            node, lock_params, host_lock_params = receipt
            if loaded_node_ids:
                self.taint_device_node_span(
                    node, stop_ancestor_id, quarantine=quarantine_device_slots
                )
            self.tree_core.finish_load_back(node)
            self.dec_lock_ref(node, lock_params)
            self.dec_host_lock_ref(node, host_lock_params)

        self._reclaim_tainted_device_nodes()

    def abort_started_load_back(
        self,
        consumer_index: int,
        load_gen: Optional[LoadBackGeneration],
        pending_nodes: Sequence[NodeId],
    ) -> None:
        """Undo a locally-started load-back batch when a peer TP rank failed
        in ``start_loading()``, keeping ``ack_load_queue`` and L1 symmetric."""
        if load_gen is not None:
            load_gen.outcome = "failed"
        if consumer_index >= 0:
            self._failed_load_back_events.add(consumer_index)

        cc = getattr(self, "cache_controller", None)
        ack_nodes: Sequence[NodeId] = pending_nodes
        quiesced = False
        if cc is not None and hasattr(cc, "ack_load_queue"):
            matched_idx = None
            for idx in range(len(cc.ack_load_queue) - 1, -1, -1):
                ack = cc.ack_load_queue[idx]
                meta = self._ack_load_meta.get(id(ack))
                if meta is not None and meta[1] == load_gen:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                ack = cc.ack_load_queue.pop(matched_idx)
                self._ack_load_meta.pop(id(ack), None)
                ack_nodes = tuple(getattr(ack, "node_ids", ())) or pending_nodes
                try:
                    quiesced = bool(ack.finish_event.query()) and not getattr(
                        ack.finish_event, "failed", False
                    )
                except Exception:
                    quiesced = False
        if ack_nodes:
            self.rollback_load_back(
                ack_nodes,
                quarantine_device_slots=not quiesced,
                remove_from_load_queue=False,
            )

    def drain_decode_stage_acks(self) -> None:
        """PP stages admit on different ticks, so each owns its completion counts."""
        cc = self.cache_controller
        if cc is None:
            return

        writes = self._count_ready_acks(cc.ack_write_queue)
        loads = self._count_ready_acks(cc.ack_load_queue)
        if self._has_attn_collective_groups():
            # A peer can still have pending work when both local queues are empty.
            ready = torch.tensor([writes, loads], dtype=torch.int64, device="cpu")
            self._all_reduce_attn_groups(ready, torch.distributed.ReduceOp.MIN)
            writes, loads = ready.tolist()

        if writes:
            self.writing_check(finish_count=writes)
        if loads:
            self.loading_check(finish_count=loads)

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

        if self._mamba_host_only_checkpoint():
            self.components[ComponentType.MAMBA].reap_parked_slots()
        if finish_count <= 0:
            return

        acks = [cc.ack_load_queue.pop(0) for _ in range(finish_count)]
        ack_meta_map = getattr(self, "_ack_load_meta", None)
        failed_events = getattr(self, "_failed_load_back_events", None)
        load_back_meta = getattr(self, "_load_back_meta", None)
        counter = getattr(cc, "layer_done_counter", None)
        counter_events = getattr(counter, "events", None)

        local_failed: list[int] = []
        local_unquiesced: list[bool] = []
        ack_metas: list[LoadBackToken] = []
        for ack in acks:
            meta = ack_meta_map.pop(id(ack), None) if ack_meta_map is not None else None
            consumer_idx = meta[0] if meta is not None else -1
            load_gen = meta[1] if meta is not None else None
            ack_metas.append((consumer_idx, load_gen))

            failed = bool(getattr(ack.finish_event, "failed", False)) or (
                load_gen is not None and load_gen.outcome == "failed"
            )
            unquiesced = getattr(ack.finish_event, "quiesced", None) is False
            try:
                ack.finish_event.synchronize()
            except Exception as e:
                logger.warning(
                    "HiCache load-back finish_event.synchronize() failed for nodes=%s: %s",
                    ack.node_ids,
                    e,
                )
                failed = True
                unquiesced = True
            else:
                if failed and getattr(ack.finish_event, "quiesced", None) is None:
                    try:
                        if not ack.finish_event.query():
                            unquiesced = True
                    except Exception:
                        unquiesced = True

            # Also validate the separate layer_done_counter finish_event when
            # distinct from ack.finish_event.
            if counter_events is not None and 0 <= consumer_idx < len(counter_events):
                counter_ev = getattr(counter_events[consumer_idx], "finish_event", None)
                if counter_ev is not None and counter_ev is not ack.finish_event:
                    if getattr(counter_ev, "failed", False):
                        failed = True
                        if getattr(counter_ev, "quiesced", None) is False:
                            unquiesced = True
                    try:
                        counter_ev.synchronize()
                    except Exception as e:
                        logger.warning(
                            "HiCache layer_done_counter event synchronize() failed "
                            "for consumer_index=%d nodes=%s: %s",
                            consumer_idx,
                            ack.node_ids,
                            e,
                        )
                        failed = True
                        unquiesced = True
                    else:
                        if failed and getattr(counter_ev, "quiesced", None) is None:
                            try:
                                if not counter_ev.query():
                                    unquiesced = True
                            except Exception:
                                unquiesced = True

            local_failed.append(int(failed))
            local_unquiesced.append(unquiesced)

        failed_tensor = torch.tensor(local_failed, dtype=torch.int64, device="cpu")
        if getattr(self, "pp_size", 1) > 1 and hasattr(self, "_all_reduce_attn_groups"):
            self._all_reduce_attn_groups(failed_tensor, torch.distributed.ReduceOp.MAX)
        else:
            self._all_reduce(failed_tensor, torch.distributed.ReduceOp.MAX)
        agreed_failed = [bool(v) for v in failed_tensor.tolist()]

        for ack, (consumer_idx, load_gen), is_failed, is_unquiesced in zip(
            acks, ack_metas, agreed_failed, local_unquiesced
        ):
            if load_gen is not None:
                load_gen.outcome = "failed" if is_failed else "ready"
            if is_failed:
                if failed_events is not None and consumer_idx >= 0:
                    failed_events.add(consumer_idx)
                self.rollback_load_back(
                    ack.node_ids,
                    quarantine_device_slots=is_unquiesced,
                    remove_from_load_queue=False,
                )
                continue

            for ack_id in ack.node_ids:
                if (
                    self.buffer_pipeline is not None
                    and self.buffer_pipeline.try_finish_load_back(ack_id)
                ):
                    continue
                if load_back_meta is not None:
                    meta_list = load_back_meta.get(ack_id)
                    if meta_list:
                        meta_list.pop(0)
                        if not meta_list:
                            del load_back_meta[ack_id]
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

    def _mamba_host_only_checkpoint(self) -> bool:
        comp = self.components.get(ComponentType.MAMBA)
        if comp is None:
            return False
        return comp._mamba_host_only_checkpoint()

    def _anchor_lacks_mamba_state(self, node_id: NodeId) -> bool:
        return (
            self._mamba_host_only_checkpoint()
            and not self.tree_core.is_root(node_id)
            and self.tree_core.get_component_device_value(node_id, ComponentType.MAMBA)
            is None
        )

    def _init_mamba_path_cap_counts_host(self) -> None:
        """Let the per-path Mamba state cap count and free host copies; a no-op
        without a cap (checkpoints level 3) or a Mamba host pool in cache mode."""
        comp = self.components.get(ComponentType.MAMBA)
        cap = comp.mamba_max_states_per_path if comp is not None else -1
        if (
            cap < 0
            or comp._mamba_pool_host is None
            or self.host_memory_mode == "buffer_only"
        ):
            return
        self.tree_core.set_mamba_path_cap_counts_host(True)
        logger.info("Mamba path cap counts host copies (cap %d)", cap)

    # ---- HiCache: Scheduler Entry Points ----

    @rank_consensus(same_params=["params.host_hit_length"])
    def init_load_back(
        self,
        params: InitLoadBackParams,
    ) -> Optional[tuple[int, NodeId]]:
        """None means admission retries without committing a load: buffer
        mode, a host-only anchor whose previous load-back is still in flight,
        or a refused load-back whose device anchor has no state to extend from."""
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
                    req.mamba_host_hit_length > 0
                    or any(req.window_host_hit_lengths.values())
                )
            )
        ):
            # ongoing_load_back is keyed by anchor. A host-only mamba
            # checkpoint stays off the device after its load, so another
            # request can reach this anchor before the first H->D is acked.
            # A state-only fetch may go beside it: its H->D fills only the request's
            # own slot, and the load stream orders it after the anchor's.
            beside_inflight = (
                not params.skip_req_mamba_restore
                and self._mamba_host_only_checkpoint()
                and best_match_node_id in self.ongoing_load_back
            )
            if beside_inflight and not (
                params.host_hit_length == 0
                and not any(req.window_host_hit_lengths.values())
                and not self.tree_core.is_full_device_evicted(best_match_node_id)
            ):
                return None
            if self.load_back(
                best_match_node_id,
                mem_quota,
                req=req,
                ignore_threshold=params.ignore_threshold,
                skip_req_mamba_restore=params.skip_req_mamba_restore,
            ):
                req.load_back_refusals = 0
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
            if beside_inflight:
                # Refused beside the in-flight load: retry, as before, rather than
                # run on from a cleared state slot.
                return None
            # A refused load-back falls back to the device anchor and extends from
            # its device Mamba state. A non-root anchor without one (host-only
            # checkpoints) would extend from zeros, so admission retries instead;
            # past LOAD_BACK_REFUSAL_LIMIT the request matches from root.
            if self._anchor_lacks_mamba_state(last_best_match_device_node_id):
                req.load_back_refusals += 1
                return None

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
        return self.mark_failed_linker_loads(reqs, self.linker.finish_loads())

    @staticmethod
    def mark_failed_linker_loads(reqs: list[Req], failed_rids) -> list[Req]:
        failed_rids = set(failed_rids)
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

    def _raise_if_storage_workers_died(self) -> None:
        """A storage worker that raised out of its loop no longer drains or
        acks, and the counts the tick reduces below would wait on it forever.
        The rank that lost one exits loudly in its own tick; the peers follow
        through the engine teardown (the parent's SIGQUIT on this host, the
        NCCL watchdog elsewhere), so the check stays rank-local: no agreed
        word, no row change, no PP caveat."""
        dead = self.cache_controller.dead_storage_workers()
        if dead:
            raise RuntimeError(
                "HiCache storage worker thread(s) exited on this rank: "
                + ", ".join(dead)
            )

    def check_hicache_events(self) -> None:
        """Called per scheduler step to poll async HiCache events."""
        if self.linker is not None:
            if self.pp_size > 1:
                self._commit_pp_linker_offloads()
            # Every rank queues the same offloads in the same step, so all ranks
            # skip this per-step CPU all-reduce together when none is in flight.
            elif self.linker.pending_offloads:
                self._commit_linker_offloads()
            self.linker.check_prefetch_events()
            return

        if self.enable_storage:
            self._raise_if_storage_workers_died()
        self.pp_sync_send_window.begin_round()
        if self.enable_storage:
            self._open_pp_ready_store()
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
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.flush_pending_stream_loads()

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
            if self._pp_ready_store is not None:
                self._storage_drained = tuple(
                    done + n
                    for done, n in zip(self._storage_drained, storage_queue_sizes)
                )
        if self.enable_storage:
            # After the drain: a prefetch it retired is not voted on.
            self._vote_prefetch_deadlines()
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.flush_pending_writes()
        if self.enable_storage_metrics and self.storage_metrics_collector is not None:
            storage_metrics = self.cache_controller.storage_backend.get_stats()
            if storage_metrics is None:
                storage_metrics = StorageMetrics()
            if not hasattr(storage_metrics, "prefetch_stats"):
                storage_metrics.prefetch_stats = self.prefetch_outcome_stats_snapshot()
            self.storage_metrics_collector.log_storage_metrics(storage_metrics)

    def _commit_linker_offloads(self) -> None:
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

    def _commit_pp_linker_offloads(self) -> None:
        # PP0 commits the offloads every rank of every stage acked and sends the
        # decision down the pipeline, so all stages unlock the same nodes.
        self.pp_sync_send_window.begin_round()
        linker = self.linker
        linker.publish_completed_offloads()
        decision = torch.zeros(2, dtype=torch.int64, device="cpu")
        if self.pp_rank == 0:
            count, mask = linker.pp_offload_consensus()
            counts = torch.tensor([count], dtype=torch.int64, device="cpu")
            self._all_reduce_attn_groups(counts, torch.distributed.ReduceOp.MIN)
            count = int(counts.item())
            if count:
                bits = torch.tensor(
                    [(mask >> index) & 1 for index in range(count)],
                    dtype=torch.int64,
                    device="cpu",
                )
                self._all_reduce_attn_groups(bits, torch.distributed.ReduceOp.MIN)
                mask = sum(bit << index for index, bit in enumerate(bits.tolist()))
            decision[0] = count
            decision[1] = mask if count else 0
        self._pp_sync(decision, tag=P2PTag.LINKER_OFFLOAD_PP_SYNC)
        count, mask = (int(value) for value in decision.tolist())
        linker.commit_pp_offloads(count, mask)

    def transfers_in_flight(self) -> bool:
        # The buffer-mode pipeline (storage without a host pool) tracks its
        # own device-to-host copies and load-backs.
        return bool(
            self.queued_backups
            or self.ongoing_write_through
            or self.ongoing_load_back
            or self.ongoing_backup
            or self.ongoing_prefetch
            or (self.buffer_pipeline is not None and not self.buffer_pipeline.is_idle())
        )

    def flush_pending_backups(self) -> None:
        """Back queued write-through nodes up and submit every pending D2H backup."""
        if self.linker is not None or self.cache_controller is None:
            return
        if self.queued_backups:
            self._drain_queued_backups()
        self.cache_controller.start_writing()

    def _queue_write_through_backup(self, action: BackupKV) -> None:
        for node_id in action.node_ids:
            if node_id in self.queued_backups or node_id in self.ongoing_write_through:
                continue
            self.queued_backups[node_id] = self.inc_lock_ref(node_id).to_dec_params()

    def _drain_queued_backups(self) -> None:
        """Back queued nodes up ancestors first, merged as far as SWA windows and
        KV-shard owner cycles allow; like a failed BackupKV chain, a node whose
        parent stays unbacked is dropped."""
        queued, self.queued_backups = self.queued_backups, {}
        batch: list[_NodeBackupSpec] = []
        batch_ids: set[NodeId] = set()
        covered: set[NodeId] = set()
        # Owner the batch's next Full KV page must start at; None before any.
        next_phase: Optional[int] = None
        for node_id, lock_params in self._ancestors_first(queued).items():
            spec = self._build_node_backup_spec(node_id, lock_params)
            if spec is not None and (
                not covered.isdisjoint(spec.publish_node_ids)
                or not self._continues_rotation(spec, next_phase)
            ):
                # A node already in the batch sits in this one's SWA window, or
                # this node's pages start a different owner cycle: commit the
                # batch, then rebuild the spec as node by node would see it.
                self._backup_queued_batch(batch)
                batch, batch_ids, covered = [], set(), set()
                next_phase = None
                spec = self._build_node_backup_spec(node_id, lock_params)
            if spec is None:
                continue
            if not self._parent_backed_up(node_id, batch_ids):
                self._release_queued_backup(node_id, lock_params)
                continue
            batch.append(spec)
            batch_ids.add(node_id)
            covered.update(spec.publish_node_ids)
            if spec.rotation_phase is not None:
                next_phase = (
                    spec.rotation_phase + len(spec.device_value) // self.page_size
                )
        self._backup_queued_batch(batch)

    def _continues_rotation(
        self, spec: _NodeBackupSpec, next_phase: Optional[int]
    ) -> bool:
        """Whether a merged host allocation can carry the spec's Full KV: a KV-sharded
        batch draws owners in one cycle from its first page."""
        return (
            spec.rotation_phase is None
            or next_phase is None
            or (spec.rotation_phase - next_phase) % self.kv_shard_size == 0
        )

    def _ancestors_first(
        self, queued: dict[NodeId, Optional[DecLockRefParams]]
    ) -> dict[NodeId, Optional[DecLockRefParams]]:
        """Queued nodes in an order that puts every unbacked or queued ancestor first.

        A split can queue a parent behind its child or leave it unqueued (no lock
        held). A queued ancestor with Full already backed up must still go first:
        a descendant's SWA window would otherwise mark it pending under the
        descendant's ack before its own incremental backup claims it."""
        ordered: dict[NodeId, Optional[DecLockRefParams]] = {}
        # Every node above a walked node was already placed or ruled out.
        walked: set[NodeId] = set()
        for node_id, lock_params in queued.items():
            chain = []
            parent = self.tree_core.get_parent_node_id(node_id)
            while parent is not None and parent not in walked:
                walked.add(parent)
                if parent in queued or self._is_unbacked_node(parent):
                    chain.append(parent)
                parent = self.tree_core.get_parent_node_id(parent)
            for ancestor in reversed(chain):
                ordered[ancestor] = queued.get(ancestor)
            ordered.setdefault(node_id, lock_params)
        return ordered

    def _is_unbacked_node(self, node_id: Optional[NodeId]) -> bool:
        """A non-root node with no host backup yet."""
        return (
            node_id is not None
            and not self.tree_core.is_root(node_id)
            and not self.tree_core.is_backuped(node_id)
        )

    def _parent_backed_up(self, node_id: NodeId, batch_ids: set[NodeId]) -> bool:
        parent = self.tree_core.get_parent_node_id(node_id)
        return parent in batch_ids or not self._is_unbacked_node(parent)

    def _release_queued_backup(
        self, node_id: NodeId, lock_params: Optional[DecLockRefParams]
    ) -> None:
        if lock_params is not None:
            self.dec_lock_ref(node_id, lock_params)

    def _backup_queued_batch(self, batch: list[_NodeBackupSpec]) -> None:
        if not batch or self._backup_specs(batch) is not None:
            return
        # The merged host allocation failed: retry node by node, ancestors first.
        for spec in batch:
            if not self._parent_backed_up(spec.node_id, set()):
                self._release_queued_backup(spec.node_id, spec.lock_params)
                continue
            retry = self._build_node_backup_spec(spec.node_id, spec.lock_params)
            if retry is not None and self._backup_specs([retry]) is None:
                self._release_queued_backup(spec.node_id, spec.lock_params)

    def ready_to_load_host_cache(self) -> int:
        """Notify the cache controller to start the KV cache loading."""
        if self.linker is not None:
            return self.linker.start_layer_wise_loading()
        if self.cache_controller is not None:
            pending_nodes = list(self._pending_load_back_nodes)
            ack_queue = getattr(self.cache_controller, "ack_load_queue", None)
            ack_len_before = len(ack_queue) if ack_queue is not None else 0
            try:
                consumer_index = self.cache_controller.start_loading()
            except Exception as exc:
                self._pending_load_back_nodes.clear()
                if hasattr(self.cache_controller, "load_queue"):
                    self.cache_controller.load_queue.clear()
                if ack_queue is not None and len(ack_queue) > ack_len_before:
                    del ack_queue[ack_len_before:]
                kv_storage = getattr(self.cache_controller, "kv_storage", None)
                if kv_storage is not None and hasattr(
                    kv_storage, "end_load_reservations"
                ):
                    kv_storage.end_load_reservations()
                if pending_nodes:
                    self.rollback_load_back(
                        pending_nodes,
                        quarantine_device_slots=isinstance(exc, UnfinishedLoadError),
                        remove_from_load_queue=False,
                    )
                raise
            self._pending_load_back_nodes.clear()
            if consumer_index >= 0:
                load_gen = LoadBackGeneration()
                self._failed_load_back_events.discard(consumer_index)
                self._latest_load_back_token = (consumer_index, load_gen)
                if ack_queue is not None and len(ack_queue) > ack_len_before:
                    for ack in ack_queue[ack_len_before:]:
                        ack_nodes = tuple(getattr(ack, "node_ids", ())) or tuple(
                            pending_nodes
                        )
                        self._ack_load_meta[id(ack)] = (
                            consumer_index,
                            load_gen,
                            ack_nodes,
                        )
            return consumer_index
        return 0

    def latest_load_back_token(self) -> LoadBackToken:
        """Return ``(consumer_index, load_gen)`` of the most recently started load."""
        return self._latest_load_back_token

    def active_load_back_tokens(self) -> tuple[LoadBackToken, ...]:
        """Return all ``(consumer_index, load_gen)`` batches currently pending
        in ``ack_load_queue`` (preserving submission order)."""
        cc = getattr(self, "cache_controller", None)
        if cc is None:
            return ()
        ack_queue = getattr(cc, "ack_load_queue", None)
        ack_meta_map = getattr(self, "_ack_load_meta", None)
        tokens: list[LoadBackToken] = []
        seen: set[LoadBackToken] = set()
        if ack_queue and ack_meta_map:
            for ack in ack_queue:
                meta = ack_meta_map.get(id(ack))
                if meta is not None:
                    tok = (meta[0], meta[1])
                    if tok not in seen:
                        seen.add(tok)
                        tokens.append(tok)
        if tokens:
            return tuple(tokens)
        counter = getattr(cc, "layer_done_counter", None)
        prod_idx = getattr(counter, "producer_index", -1)
        if prod_idx >= 0:
            latest_idx, latest_gen = self.latest_load_back_token()
            if latest_idx == prod_idx and latest_gen is not None:
                return ((latest_idx, latest_gen),)
            return ((prod_idx, None),)
        return ()

    def _find_pending_ack_for_gen(
        self, load_gen: Optional[LoadBackGeneration]
    ) -> tuple[Optional[Any], tuple[NodeId, ...]]:
        if load_gen is None or self.cache_controller is None:
            return None, ()
        ack_queue = getattr(self.cache_controller, "ack_load_queue", None)
        ack_meta_map = getattr(self, "_ack_load_meta", None)
        if not ack_queue or not ack_meta_map:
            return None, ()
        for ack in ack_queue:
            meta = ack_meta_map.get(id(ack))
            if meta is not None and meta[1] == load_gen:
                return ack, meta[2]
        return None, ()

    def poll_load_back_token(
        self, consumer_index: int, load_gen: Optional[LoadBackGeneration] = None
    ) -> str:
        """Poll a ``(consumer_index, load_gen)`` load-back batch.

        Returns ``"ready"``, ``"pending"``, or ``"failed"``. Checks BOTH the
        ``layer_done_counter`` event and the separate ``HiCacheAck.finish_event``
        so a fault on either event is never missed and ring-buffer slot reuse
        cannot clobber an earlier generation's verdict.
        """
        if load_gen is not None and load_gen.outcome is not None:
            return load_gen.outcome
        if consumer_index < 0 or self.cache_controller is None:
            return "ready"
        if load_gen is None and consumer_index in self._failed_load_back_events:
            return "failed"

        ack, batch_nodes = self._find_pending_ack_for_gen(load_gen)

        def _mark_failed() -> str:
            if load_gen is not None:
                load_gen.outcome = "failed"
            if consumer_index >= 0:
                self._failed_load_back_events.add(consumer_index)
            if batch_nodes:
                self._taint_batch_nodes(batch_nodes, quarantine=True)
            return "failed"

        counter = getattr(self.cache_controller, "layer_done_counter", None)
        events = getattr(counter, "events", None)
        counter_done = True
        counter_ev = None
        if events is not None and 0 <= consumer_index < len(events):
            counter_ev = getattr(events[consumer_index], "finish_event", None)
            if counter_ev is not None:
                if getattr(counter_ev, "failed", False):
                    return _mark_failed()
                try:
                    counter_done = bool(counter_ev.query())
                except Exception as e:
                    logger.warning(
                        "HiCache load-back counter event query() failed for "
                        "consumer_index=%d load_gen=%s: %s",
                        consumer_index,
                        load_gen,
                        e,
                    )
                    return _mark_failed()

        ack_done = True
        if ack is not None:
            ack_ev = getattr(ack, "finish_event", None)
            if ack_ev is not None and ack_ev is not counter_ev:
                if getattr(ack_ev, "failed", False):
                    return _mark_failed()
                try:
                    ack_done = bool(ack_ev.query())
                except Exception as e:
                    logger.warning(
                        "HiCache load-back ack finish_event query() failed for "
                        "consumer_index=%d load_gen=%s: %s",
                        consumer_index,
                        load_gen,
                        e,
                    )
                    return _mark_failed()

        return "ready" if (counter_done and ack_done) else "pending"

    def is_load_back_event_failed(
        self, consumer_index: int, load_gen: Optional[LoadBackGeneration] = None
    ) -> bool:
        """Return True if this rank's load-back event failed or errored."""
        if load_gen is not None and load_gen.outcome is not None:
            return load_gen.outcome == "failed"
        if consumer_index < 0:
            return False
        if load_gen is None and consumer_index in self._failed_load_back_events:
            return True
        cc = self.cache_controller
        if cc is None:
            return False
        counter = getattr(cc, "layer_done_counter", None)
        events = getattr(counter, "events", None)
        if events is not None and 0 <= consumer_index < len(events):
            finish_event = getattr(events[consumer_index], "finish_event", None)
            if getattr(finish_event, "failed", False):
                return True
        ack, _ = self._find_pending_ack_for_gen(load_gen)
        if ack is not None and getattr(
            getattr(ack, "finish_event", None), "failed", False
        ):
            return True
        return False

    def is_load_back_event_done(
        self, consumer_index: int, load_gen: Optional[LoadBackGeneration] = None
    ) -> bool:
        """Return True after this rank's load-back event is complete."""
        return self.poll_load_back_token(consumer_index, load_gen) == "ready"

    def has_free_load_back_slot(self) -> bool:
        """Acks are reaped in lockstep, so every rank agrees on this."""
        cc = self.cache_controller
        return len(cc.ack_load_queue) < cc.layer_done_counter.num_counters

    # ---- Query / Inspection APIs ----
    # These APIs exist for compatibility with other RadixTree implementations.
    # TODO: simplify and consolidate in a future refactor.

    @property
    def sliding_window_size(self):
        """The history a tree keeping one window retains for it; None with no
        window, or with several, each of which has its own
        (`window_retain_size`)."""
        windows = self.window_slots()
        if len(windows) != 1:
            return None
        return self.components[windows[0]].sliding_window_size

    def window_reprefill_tail_tokens(self, req=None) -> int:
        """Tokens at the end of a matched prefix to re-prefill because a window's
        rows cannot be reused as is: the longest such window's, since one key
        limit serves every window.

        unified_kv keeps SWA in a per-request ring (state_slot/pos) the tree never
        stores, so a reused window would read another request's stale slots; a
        host pool restores exact contents instead. Decoder SWA bounded replay
        writes late-layer window KV only for an extend's tail rows, so a matched
        prefix may lack it; a streaming turn borrowing its own record has it.
        """
        if not self.supports_prefix_sharing():
            return 0
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        window = max(
            (
                self.components[slot].sliding_window_size or 0
                for slot in self.window_slots()
            ),
            default=0,
        )
        if not window:
            return 0
        if self.decoder_swa_bounded_replay and not self.session.will_lend_record(req):
            return window
        if not is_unified_kv_triton():
            return 0
        if self.tree_core.has_swa_host_pool:
            return 0
        return window

    def window_checkpoint_interval(self) -> int:
        """The grid the latest state checkpoint lands on (`swa_retain_floor`
        keeps the window behind it), when the cache keeps checkpoints and
        shares prefixes (`retire_window_rows` applies the floor only then)."""
        if not self.is_mamba_enabled or not self.supports_prefix_sharing():
            return 0
        from sglang.srt.runtime_context import mamba_track_grid

        return mamba_track_grid(self.page_size)

    def swa_retain_floor(self, req, *, window: int) -> int | None:
        """The lowest position ``window``'s retirement must keep for the
        request's latest state checkpoint."""
        if not self.is_mamba_enabled:
            return None
        checkpoint = req.kv.mamba_last_track_seqlen
        if checkpoint is None:
            return None
        return checkpoint - window

    def kv_storage(self):
        """The storage the tree's values are rows of, and its effects go to."""
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)

    def _index_slots(self, tree_slots) -> None:
        """Each family's slot id: the tree names a slot by its family, never by
        a kind (one slot per family; several windows would list more)."""
        self._family_slot_ids: dict[str, ComponentType] = {}
        slot_ids = tree_slot_ids(tree_slots)
        for slot in tree_slots:
            self._family_slot_ids.setdefault(slot.family, slot_ids[slot.component])
        # The window slots, the first (the window role's) first.
        self._window_slots: tuple[ComponentType, ...] = tuple(
            slot_ids[slot.component]
            for slot in tree_slots
            if slot.family == TREE_WINDOW
        )
        # Each window slot's name, which the storage knows it by.
        self._window_slot_names: dict[ComponentType, str] = {
            slot_ids[slot.component]: slot.component
            for slot in tree_slots
            if slot.family == TREE_WINDOW
        }

    def slot_id(self, family: str) -> Optional[ComponentType]:
        """The id of the tree's slot of ``family``; None when it has none."""
        return self._family_slot_ids.get(family)

    def full_load_back_tokens(self, node_id: NodeId) -> int:
        """Token rows a load-back of ``node_id``'s path copies to the device. A
        host hit can include token KV still resident behind host-only window or
        state values; those rows take no new device slots."""
        transfer = self.tree_core.build_hicache_transfers(
            self.slot_id(TREE_TOKEN), node_id, CacheTransferPhase.LOAD_BACK
        )[0]
        return len(transfer.host_indices)

    def component_of(self, family: str) -> Optional[TreeComponent]:
        """The component keeping the tree's slot of ``family``, if any."""
        slot_id = self._family_slot_ids.get(family)
        return None if slot_id is None else self.components[slot_id]

    def supports_swa(self) -> bool:
        return self.is_swa_enabled

    def window_slots(self) -> tuple[ComponentType, ...]:
        return self._window_slots

    def _window_sub_pools_by_slot(self) -> dict[ComponentType, str]:
        """Each window slot's sub-pool, as the storage names it."""
        names = self.__dict__.get("_window_slot_sub_pools")
        if names is None:
            storage = self.kv_storage()
            names = {
                slot: storage.tree_sub_pool(
                    self._window_slot_names[slot], family=TREE_WINDOW
                )
                for slot in self._window_slots
            }
            self.__dict__["_window_slot_sub_pools"] = names
        return names

    def window_slot_of(self, sub_pool: str) -> ComponentType:
        for slot, name in self._window_sub_pools_by_slot().items():
            if name == sub_pool:
                return slot
        raise KeyError(f"no window slot keeps sub-pool {sub_pool!r}")

    def window_sub_pool_of_slot(self, slot: ComponentType) -> str:
        return self._window_sub_pools_by_slot()[slot]

    def window_sub_pools(self) -> tuple[tuple[str, int], ...]:
        """This tree keeps a slot for every window it retains."""
        return self.window_lengths()

    def window_retain_size(self, sub_pool: str) -> int:
        """The tail a running request keeps of ``sub_pool`` (`window_lengths`)."""
        return dict(self.window_lengths())[sub_pool]

    def _sub_pool_roles(self):
        return self.token_to_kv_pool_allocator.sub_pool_roles()

    def window_lengths(self) -> tuple[tuple[str, int], ...]:
        return tuple(
            (name, self.components[slot].sliding_window_size)
            for slot, name in self._window_sub_pools_by_slot().items()
        )

    def window_retention(self, req):
        return tuple(
            (sub_pool, window, self.swa_retain_floor(req, window=window))
            for sub_pool, window in self.window_lengths()
        )

    def supports_mamba(self) -> bool:
        # A request-only cache still owns the requests' Mamba slot lifecycle.
        return self.is_mamba_enabled or self.request_mamba_only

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

    def streaming_session_reusable_prefix_len(self, session_id: str) -> Optional[int]:
        return self.session.reusable_prefix_len(session_id)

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

    def gpu_cache_eviction_age_s(self) -> Optional[float]:
        fn = getattr(self.tree_core, "gpu_cache_eviction_age_s", None)
        return fn() if fn is not None else None

    def protected_size(self) -> int:
        return self.full_protected_size()

    def full_evictable_size(self) -> int:
        return self.tree_core.full_evictable_size()

    def full_protected_size(self) -> int:
        return self.tree_core.full_protected_size() + (
            self.linker.prefetch_size(PoolName.KV) if self.linker is not None else 0
        )

    def window_evictable_size(self, sub_pool: str) -> int:
        try:
            component = self.window_slot_of(sub_pool)
        except KeyError:
            return 0
        return self.tree_core.component_evictable_size(component)

    @property
    def has_pinned_device_slots(self) -> bool:
        """Whether an attached external linker may pin resident device slots."""
        return (
            self.linker is not None
            and self.linker.cache_linker.publishes_inserted_kv is True
        )

    def mamba_evictable_size(self, include_pinned: bool = True) -> int:
        evictable = self.tree_core.mamba_evictable_size()
        if not include_pinned and self.linker is not None:
            evictable -= self.linker.cache_linker.pinned_slots(PoolName.MAMBA)
        return max(0, evictable)

    def window_protected_size(self, sub_pool: str) -> int:
        try:
            component = self.window_slot_of(sub_pool)
        except KeyError:
            return 0
        return self.tree_core.component_protected_size(component) + (
            self.linker.prefetch_size(self.components[component].pool_name)
            if self.linker is not None
            else 0
        )

    def mamba_protected_size(self) -> int:
        size = self.tree_core.mamba_protected_size() + (
            self.linker.prefetch_size(PoolName.MAMBA) if self.linker is not None else 0
        )
        if self._mamba_host_only_checkpoint():
            # Parked slots (a finished request's checkpoint still copying to host)
            # are neither free, evictable nor held by a request.
            size += self.components[ComponentType.MAMBA].parked_slot_count()
        return size

    def total_size(self) -> tuple[int, int]:
        return self.tree_core.total_size()

    def all_values_flatten(self) -> torch.Tensor:
        return self.tree_core.all_values_flatten()

    def all_mamba_values_flatten(self) -> torch.Tensor:
        if not self.is_mamba_enabled:
            return torch.empty((0,), dtype=torch.int64)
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
            if ct in self.window_slots():
                available_size = self.window_available_size(
                    self.window_sub_pool_of_slot(ct)
                )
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

    def path_token_lens(
        self, nodes: Sequence[Any]
    ) -> list[tuple[tuple[Any, int], ...]]:
        paths: list[tuple[tuple[Any, int], ...]] = [() for _ in nodes]
        # A session's virtual node shows no path: its slot holds the prefix.
        shown = [
            i
            for i, node in enumerate(nodes)
            if node is not None and not is_virtual_node(node)
        ]
        infos = self.tree_core.collect_path_info([nodes[i] for i in shown])
        for i, path in zip(shown, infos):
            paths[i] = tuple((info.node_id, info.full_value_len or 0) for info in path)
        return paths

    def root_node_handle(self, extra_key: Optional[str] = None) -> NodeId:
        """The root's NodeId -- URC match results carry NodeIds."""
        return self.tree_core.root_node_handle(extra_key)

    def dfs_weight_order(self, node_handles: Sequence[NodeId]) -> list[int]:
        return self.tree_core.dfs_weight_order(node_handles)
