from __future__ import annotations

import dataclasses
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from enum import Enum, auto
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import torch

from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.events import KVCacheEventRecorder
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.prefill_match import (
    MatchScope,
    PrefillScan,
    PrefixMatchMode,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_RADIX_CACHE,
    RadixCacheMetricsCollector,
    StorageMetricsCollector,
    radix_cache_metric_labels,
    resolve_collector_class,
)
from sglang.srt.runtime_context import get_observability, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import HiCacheController
    from sglang.srt.managers.kv_hints import KvHintsEnvelope
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.session.streaming_session import StreamingSession


@dataclasses.dataclass(frozen=True)
class CacheRequestHandle:
    rid: str
    attempt_id: int


class CacheRequestOutcome(Enum):
    SUCCESS = auto()
    ABORT = auto()


@runtime_checkable
class PrefixCacheTrait(Protocol):
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    page_size: int
    logical_page_size: int
    disable: bool


@dataclasses.dataclass
class MatchPrefixParams:
    """Unified parameters for match_prefix across different cache types"""

    key: RadixKey

    # Mamba specific
    cow_mamba: bool = False
    # With cow_mamba, take no working state slot: the copy is staged from the
    # matched state, and the slot is bound with the request's row.
    defer_cow_slot: bool = False
    req: Optional[Req] = None
    # Whether a match with a req also probes the external KV store (linker).
    probe_external: bool = True
    # Ranking and prefetch probes must leave a parked row available for admission.
    is_probe: bool = False
    # The scan owns a provisional loan. Direct decode preallocation has no scan.
    match_scope: MatchScope | None = dataclasses.field(
        default=None, repr=False, compare=False
    )


@dataclasses.dataclass
class InsertParams:
    """Unified parameters for insert across different cache types"""

    key: Optional[RadixKey] = None
    value: Optional[torch.Tensor] = None

    # Mamba specific
    mamba_value: Optional[torch.Tensor] = None
    # Host-only checkpoint: hicache host-pool index. The radix node keeps this
    # and no GPU slot. Mutually exclusive with mamba_value.
    mamba_host_value: Optional[torch.Tensor] = None
    # GPU slot to copy into the host pool. Set by prepare; the copy itself
    # waits until the insert key is known, so a leaf that already has mamba
    # never pays the D2H.
    mamba_host_src: Optional[torch.Tensor] = None
    # The request frees mamba_host_src right after the insert (finished), so
    # the host waits for the copy; otherwise later forwards and loads wait on it.
    mamba_host_src_freed: bool = False
    # Finished request's tracking-slot index for mamba_host_src: the slot is parked
    # (kept out of the free list) until its copy lands, instead of a host wait.
    mamba_host_src_keep_idx: Optional[int] = None
    mamba_host_parked: bool = False
    # The D2H copy into mamba_host_value; freeing an unused host value waits on it.
    mamba_host_copy_done: Optional[torch.cuda.Event] = None
    # Both mamba values stay empty and the leaf already holds the checkpoint.
    allow_missing_mamba: bool = False
    # The ping-pong slot prepare picked; cleanup keeps that same slot.
    mamba_keep_idx: Optional[int] = None
    # Prepare held the running request's state back from the tree; the request
    # keeps its tracked checkpoint for a later insert.
    mamba_checkpoint_deferred: bool = False
    # Prepare found no free state slot to publish the running request's
    # checkpoint: the tree takes nothing, and retirement measures from the
    # request's own frontier. Cleanup then clears the request's checkpoint
    # (`mamba_last_track_seqlen`), as it does after a publication.
    mamba_checkpoint_dropped: bool = False

    # DSV4 NPU C128 sidecar pages, one page id per physical C128 page group.
    c128_value: Optional[torch.Tensor] = None

    # SWA specific
    prev_prefix_len: int = 0
    swa_branching_seqlen: Optional[int] = None

    # General
    component_evicted_seqlens: dict[ComponentType, int] = dataclasses.field(
        default_factory=dict, kw_only=True
    )
    # The inserting request already inserted [0, here) (req.kv.cache_inserted_len);
    # only the nodes past it count a hit, so a request counts each node once.
    inserted_len: int = 0
    priority: int = 0
    # Within-tier eviction rank: the prompt-split re-insert passes 1 so the
    # prompt outranks the same request's output tail under equal priority,
    # without inflating the sort key across tiers (a +1 key boost would
    # saturate at INT64_MAX and collide the two most urgent tiers under
    # --schedule-low-priority-values-first). Max-propagated with priority as
    # a (priority, boost) pair: a lower-priority insert never raises a
    # node's within-tier rank.
    priority_boost: int = 0
    session_id: Optional[str] = None
    track_adopted_ranges: bool = False

    # Logical-page KV sharding: rotation base of the chain the inserted
    # values belong to (stamped onto new tree nodes; None when sharding is
    # off). See UnifiedTreeNode.rotation_base.
    rotation_base: Optional[int] = None

    def get_evicted_seqlen(self, component_type: ComponentType) -> int:
        return self.component_evicted_seqlens.get(component_type, 0)

    def set_evicted_seqlen(self, component_type: ComponentType, length: int) -> None:
        self.component_evicted_seqlens[component_type] = length


@dataclasses.dataclass
class InsertResult:
    """Result of an insert operation"""

    prefix_len: int
    total_len: int = 0
    last_device_node: Any = None
    mamba_exist: bool = False
    swa_branch_inserted: bool = False

    # Logical-page KV sharding: the un-matched tail was NOT inserted because
    # its rotation base disagrees with the matched chain's (a cross-chain
    # graft would break the cyclic-owner gather contract). The tail's pages
    # stay owned by the inserting request; callers must not dedup/rebind
    # past prefix_len.
    rotation_tail_declined: bool = False
    inserted_host_node: Any = None
    host_insert_dropped: bool = False
    adopted_ranges: Optional[dict[ComponentType, list[tuple[int, int]]]] = None
    # Controller-applied actions from the non-stepped channels (e.g. insert_host); the stepped insert emits via InsertStepResult.actions.
    cache_actions: list[CacheAction | ComponentAction] = dataclasses.field(
        default_factory=list
    )

    def record_adopted_range(
        self, component_type: ComponentType, start: int, end: int
    ) -> None:
        if self.adopted_ranges is None or start >= end:
            return
        ranges = self.adopted_ranges.setdefault(component_type, [])
        if ranges and start <= ranges[-1][1]:
            prev_start, prev_end = ranges[-1]
            ranges[-1] = (min(prev_start, start), max(prev_end, end))
        else:
            ranges.append((start, end))


def retained_target_window(
    req_to_token_pool, allocator, sliding_window_size: Optional[int]
) -> Optional[int]:
    """The tail a running request keeps of the target's window (the storage's
    retained length), or None for a model without a sliding window."""
    if sliding_window_size is None:
        return None

    return (
        kv_storage_of(req_to_token_pool, allocator)
        .retained_window_lengths()
        .get(window_sub_pool_of(allocator), sliding_window_size)
    )


def window_sub_pool_of(allocator) -> str:
    """The window pool a reader that sizes one window by reads
    (`target_window_pool`), or the static window pools' name for a pool that
    keeps none."""
    from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

    return allocator.target_window_pool() or BaseSWAKVPool.WINDOW_SUB_POOL


@dataclasses.dataclass
class EvictParams:
    """How much to evict: tokens of the token sub-pool, tokens of each window
    sub-pool by its name, and state entries."""

    num_tokens: int = 0
    mamba_num: int = 0
    window_num_tokens: dict[str, int] = dataclasses.field(default_factory=dict)


def evictable_by_sub_pool(tree_cache, allocator=None) -> dict[str, int]:
    """What ``tree_cache`` could evict per sub-pool of ``allocator`` (by
    default its own): tokens, or slots for the state sub-pool."""
    if allocator is None:
        allocator = tree_cache.token_to_kv_pool_allocator
    owner, windows, state = allocator.sub_pool_roles()
    evictable = {owner: tree_cache.full_evictable_size()}
    for name in windows:
        evictable[name] = tree_cache.window_evictable_size(name)
    if state is not None:
        evictable[state] = (
            tree_cache.mamba_evictable_size() if tree_cache.supports_mamba() else 0
        )
    return evictable


@dataclasses.dataclass
class EvictResult:
    """What an eviction freed: tokens of the token sub-pool, tokens of each
    window sub-pool by its name, and state entries."""

    num_tokens_evicted: int = 0
    mamba_num_evicted: int = 0
    window_num_tokens_evicted: dict[str, int] = dataclasses.field(default_factory=dict)

    def add(self, other: EvictResult) -> None:
        self.num_tokens_evicted += other.num_tokens_evicted
        self.mamba_num_evicted += other.mamba_num_evicted
        for name, tokens in other.window_num_tokens_evicted.items():
            self.window_num_tokens_evicted[name] = (
                self.window_num_tokens_evicted.get(name, 0) + tokens
            )


@dataclasses.dataclass
class IncLockRefResult:
    """Receipt returned by ``inc_lock_ref``.

    ``node_id`` is the anchor the lock was taken on; a release replays the
    receipt on that node only. A recorded UUID marks a segment boundary;
    ``None`` means root, while an absent entry means no receipt.
    ``skipped_lock_components`` records the components the acquire left
    untaken, so the release leaves them untouched.
    """

    delta: Optional[int] = None
    node_id: Optional[int] = None
    skipped_lock_components: tuple[ComponentType, ...] = ()
    component_lock_uuids: dict[ComponentType, Optional[int]] = dataclasses.field(
        default_factory=dict
    )
    component_host_lock_uuids: dict[ComponentType, Optional[int]] = dataclasses.field(
        default_factory=dict
    )

    def set_lock_uuid(
        self,
        component_type: ComponentType,
        uuid: Optional[int],
        *,
        lock_host: bool = False,
    ) -> None:
        uuids = (
            self.component_host_lock_uuids if lock_host else self.component_lock_uuids
        )
        uuids[component_type] = uuid

    def to_dec_params(self) -> DecLockRefParams:
        """Convert to the corresponding DecLockRefParams for dec_lock_ref."""
        return DecLockRefParams(
            node_id=self.node_id,
            skipped_lock_components=tuple(self.skipped_lock_components),
            component_lock_uuids=dict(self.component_lock_uuids),
            component_host_lock_uuids=dict(self.component_host_lock_uuids),
        )


@dataclasses.dataclass
class DecLockRefParams:
    """Receipt required by unified-tree ``dec_lock_ref``.

    A segment release requires its component's boundary entry; a missing
    entry must not be treated as a lock reaching the root. ``node_id`` is
    ``None`` only for legacy caches; the unified tree rejects such a receipt.
    ``skipped_lock_components`` also records components released individually
    before the remaining receipt is unlocked.
    """

    node_id: Optional[int] = None
    skipped_lock_components: tuple[ComponentType, ...] = ()
    component_lock_uuids: dict[ComponentType, Optional[int]] = dataclasses.field(
        default_factory=dict
    )
    component_host_lock_uuids: dict[ComponentType, Optional[int]] = dataclasses.field(
        default_factory=dict
    )

    def get_lock_uuid(
        self, component_type: ComponentType, *, lock_host: bool = False
    ) -> Optional[int]:
        uuids = (
            self.component_host_lock_uuids if lock_host else self.component_lock_uuids
        )
        return uuids[component_type]


@dataclasses.dataclass
class TreeLock:
    """``receipt`` replays the acquire on release; ``swa_released`` marks the
    SWA part released early, so neither release takes it twice."""

    node: Any
    receipt: DecLockRefParams
    swa_released: bool = False


@dataclasses.dataclass
class DecLockRefResult:
    """Result of an dec_lock_ref operation."""

    delta: Optional[int] = None


@dataclasses.dataclass
class InitLoadBackParams:
    """Unified parameters for init_load_back across different cache types."""

    best_match_node: Any
    host_hit_length: int
    mem_quota: Optional[int] = None
    req: Optional[Req] = None


class MatchResult(NamedTuple):
    """Result of a prefix match operation.

    Attributes:
        device_prefix_len:  Length of the device-resident matched prefix. Its KV
                            indices lie on the path to ``last_device_node``, except
                            slots LMCache loaded but has not published (which
                            ``prefix_device_indices`` appends) and a streaming
                            session's match, which lives in the lent row.
        last_device_node:   The last TreeNode on the device that was matched.
        last_host_node  :   The last TreeNode on the host that was matched.
                            Note that if HiCache is not enabled,
                            this **must** be the same as `last_device_node`.
                            Reserved for L3 storage prefetch anchoring; L2 load_back
                            uses `best_match_node` instead.
        best_match_node :   Deepest node accepted by all component validators
                            during match_prefix. Anchor for every L2 host->device
                            load_back walk (FULL / SWA / ...). For legacy caches
                            that don't run multi-component validation, set this
                            equal to `last_host_node`.
        host_hit_length :   Number of Full-KV tokens that hit on host (CPU) and need to be
                            loaded back to device. Pure-KV cache semantics;
        swa_branching_seqlen: The SWA radix cache branching point, which is the longest
                              page-aligned position that could've been cache hit if there
                              exists an SWA window.
        mamba_host_hit_length:   Number of Mamba slots that hit on host and will be load-back
                            into the Mamba device pool. Typically 0 or 1.
        mamba_branching_seqlen: The mamba radix cache branching point, which is the longest
                                page-aligned position that could've been cache hit if there
                                exists a mamba state.
        full_kv_hit_length: Longest Full-KV prefix available on either device or
                            host, independent of other components.
    """

    device_prefix_len: int
    last_device_node: Any
    last_host_node: Any
    best_match_node: Any
    host_hit_length: int = 0
    swa_branching_seqlen: Optional[int] = None
    mamba_host_hit_length: int = 0
    mamba_branching_seqlen: Optional[int] = None
    cache_protected_len: Optional[int] = None
    full_kv_hit_length: int = 0
    # Actions the Controller applies: CacheActions itself, ComponentActions routed to the owning component.
    cache_actions: Sequence[CacheAction | ComponentAction] = ()
    # Deepest non-root node visited, including nodes rejected by validators.
    last_visited_node_id: Optional[int] = None
    # Reusable prefix length in FULL's device-value scan, before node-boundary
    # or auxiliary constraints. None means no shorter prefix was reported.
    full_device_match_len: Optional[int] = None
    # Host hit tokens per window (within its window), to be loaded back into
    # its device pool: by tree slot id inside the tree, by sub-pool name once
    # the cache hands the match out (`with_window_hits_by_sub_pool`).
    window_host_hit_lengths: Mapping[ComponentType | str, int] = MappingProxyType({})

    def with_window_hits_by_sub_pool(
        self, sub_pool_of_slot: Callable[[ComponentType], str]
    ) -> MatchResult:
        """This match with each window's host hit keyed by its sub-pool's name
        instead of its tree slot id, as the cache hands a match out."""
        if not self.window_host_hit_lengths:
            return self
        return self._replace(
            window_host_hit_lengths={
                sub_pool_of_slot(slot): n
                for slot, n in self.window_host_hit_lengths.items()
            }
        )


def zero_match_result(
    tree_cache, match_result: MatchResult, extra_key: Optional[str] = None
) -> MatchResult:
    if not tree_cache.supports_prefix_sharing():
        # A non-sharing cache's match is already a miss; pass it through.
        return match_result
    root = tree_cache.root_node_handle(extra_key=extra_key)
    return match_result._replace(
        device_prefix_len=0,
        last_device_node=root,
        last_host_node=root,
        best_match_node=root,
        host_hit_length=0,
        window_host_hit_lengths=MappingProxyType({}),
        swa_branching_seqlen=None,
        mamba_host_hit_length=0,
        full_kv_hit_length=0,
        last_visited_node_id=None,
        full_device_match_len=None,
    )


def _dfs_weight_order(
    root_node: Any,
    node_handles: Sequence[Any],
    resolve_node_handle: Callable[[Any], Any],
) -> list[int]:
    last_node_to_indices: dict[Any, list[int]] = {}
    for index, node_handle in enumerate(node_handles):
        node = resolve_node_handle(node_handle)
        last_node_to_indices.setdefault(node, []).append(index)

    node_to_weight: dict[Any, int] = {
        node: len(indices) for node, indices in last_node_to_indices.items()
    }

    stack: list[tuple[Any, bool]] = [(root_node, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            weight = node_to_weight.get(node, 0)
            for child in node.children.values():
                weight += node_to_weight.get(child, 0)
            node_to_weight[node] = weight
            continue
        stack.append((node, True))
        for child in reversed(list(node.children.values())):
            stack.append((child, False))

    order: list[int] = []

    stack = [(root_node, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            order.extend(last_node_to_indices.get(node, ()))
            continue
        children = list(node.children.values())
        children.sort(key=lambda child: -node_to_weight.get(child, 0))
        stack.append((node, True))
        for child in reversed(children):
            stack.append((child, False))
    return order


class BasePrefixCache(ABC, PrefixCacheTrait):
    """Cache can be indexed by either rid or key."""

    supports_media_prefix = False
    # Whether every write into a newly allocated KV slot is ordered behind the
    # forward stream; release then frees a slot the in-flight forward still writes.
    fences_loads_behind_forward = True

    metrics_collector: Optional[RadixCacheMetricsCollector] = (
        None  # metrics collector for the cache
    )
    cache_controller: Optional[HiCacheController] = None
    # Whether an attached storage backend publishes its own residency as KV
    # events (HiCacheStorage.publishes_kv_events) through this cache.
    storage_kv_events_enabled: bool = False
    buffer_pipeline: Optional[BufferModePipeline] = None
    session: Optional[StreamingSession] = None
    storage_prefetch_retries: Optional[StoragePrefetchRetries] = None
    # Set by caches with an L3 storage backend and storage metrics enabled.
    storage_metrics_collector: Optional[StorageMetricsCollector] = None
    # Set by caches that publish KV placement events; None means they don't.
    kv_events: Optional[KVCacheEventRecorder] = None
    # Only priority eviction consumes normalized request-priority keys.
    eviction_policy: str = "lru"
    # Priority scheduling direction: -1 when lower values mean higher
    # priority (--schedule-low-priority-values-first), 1 otherwise. Used by
    # _priority_sort_key to convert business priority into a sort key.
    priority_sign: int = 1

    def _priority_sort_key(self, priority: Optional[int]) -> int:
        """Convert a request's business priority into an eviction sort key
        (larger = evicted later), order-reversing it when lower values mean
        higher priority. The reversal is ``~p`` (= ``-p - 1``): a bijection
        on the signed int64 range, so distinct priorities stay distinct and
        nothing leaves the range. A plain ``-p`` would push INT64_MIN one
        past the upper bound, and clamping it would map both INT64_MIN and
        INT64_MIN + 1 onto the same key, letting the LRU tiebreak evict the
        more urgent of the two first.

        Callers gate the call on ``eviction_policy == "priority" and
        priority_sign < 0``: under the normal direction the conversion is
        the identity (``p or 0``), so the raw priority enters the tree
        directly and the per-chunk-checkpoint hot path (priority eviction
        is the default on profiled hardware, e.g. Qwen3-VL on an 80 GB
        H100) skips the call entirely.

        The ``or 0`` fallback only covers priority scheduling being disabled
        (every key is equal and the policy reduces to LRU): with scheduling
        enabled the scheduler replaces None with a direction-aware sentinel
        at intake, so None never reaches the tree.
        """
        p = priority or 0
        return ~p if self.priority_sign < 0 else p

    def init_metrics_collector(self):
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled

        labels = radix_cache_metric_labels(
            self.__class__.__name__, get_parallel(), is_dp_attention_enabled()
        )
        if get_observability().extra_metric_labels:
            labels.update(get_observability().extra_metric_labels)
        radix_cache_cls = resolve_collector_class(
            STAT_LOGGER_ROLE_RADIX_CACHE,
            RadixCacheMetricsCollector,
        )
        self.metrics_collector = radix_cache_cls(labels=labels)

    def update_eviction_metrics(self, num_evicted: int, start_time: float):
        if self.metrics_collector is not None and num_evicted > 0:
            self.metrics_collector.observe_eviction_duration(
                time.perf_counter() - start_time
            )
            self.metrics_collector.increment_eviction_num_tokens(num_evicted)

    def release_host_resources(self) -> None:
        """Release pinned host buffers in userspace on graceful shutdown.

        Kernel-side unpinning during process reclaim can stall teardown for
        tens of seconds (see HostKVCache.destroy). Idempotent.
        """

    def _abandon_attempt(self, handle: CacheRequestHandle) -> None:
        """Release attempt state; caches without prefetch state have nothing to drop."""

    def finish(self, handle: CacheRequestHandle, outcome: CacheRequestOutcome) -> None:
        """Finish an attempt without cancelling successful asynchronous cache work."""
        if outcome != CacheRequestOutcome.SUCCESS:
            self._abandon_attempt(handle)

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        pass

    @contextmanager
    def prefill_scan(
        self, budget: PrefillBudget, *, num_candidates: int
    ) -> Iterator[PrefillScan]:
        """Group eager slot allocations until all candidates and aborts are handled."""
        allocator = self.token_to_kv_pool_allocator
        slots = allocator.state_slots
        # Admission prices a deferred destination before taking it.
        defer_slot = budget.has_state_slots or shares_memory(allocator)
        mode = (
            PrefixMatchMode.PREFILL_DEFERRED_SLOT
            if defer_slot
            else PrefixMatchMode.PREFILL
        )
        group = None if defer_slot else slots
        if group is not None:
            group.alloc_group_begin(num_candidates)
        try:
            yield PrefillScan(
                cache=self, mode=mode, track_state=slots is not None, budget=budget
            )
        finally:
            if group is not None:
                group.alloc_group_end()

    def discard_prefill_match(self, req: Req, scope: MatchScope) -> None:
        """Drop the staged copy and release only a destination taken by this match."""
        kv = req.kv
        if kv is not scope.previous_kv:
            return
        # A borrowed record and its state belong to the session.
        if self.is_session_owned(req):
            return
        kv.mamba_cow_src_index = None
        kv.mamba_needs_clear = False
        if kv.holds_mamba and not scope.had_state_slot:
            kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            ).release_state_slot(req)

    def supports_fast_match_prefix(self) -> bool:
        return False

    def probes_external_store(self) -> bool:
        """Whether a match with a req looks up an external KV store."""
        return False

    def touch_prefix(self, key: RadixKey) -> None:
        """Bump LRU recency along ``key``'s cached path. Unlike ``match_prefix``,
        never allocates, loads, or queries external tiers."""

    def dfs_weight_order(self, node_handles: Sequence[Any]) -> list[int]:
        """Return request indices in depth-first, subtree-weight order."""
        return _dfs_weight_order(self.root_node, node_handles, self.resolve_node_handle)

    def resolve_node_handle(self, node_handle: Any) -> Any:
        """Map a node handle to its node -- e.g. UnifiedRadixCache looks up the
        node object from its NodeId. Temporary API for the Unified Radix Cache
        split migration.

        TODO(Jialin): Remove after the Unified Radix Cache split.
        """
        return node_handle

    def root_node_handle(self, extra_key: Optional[str] = None) -> Any:
        """The root handle as match results carry it -- the raw node by default,
        the root's NodeId for UnifiedRadixCache. extra_key scopes the root for
        implementations that shard trees per cache namespace."""
        return self.root_node

    def rotation_base_of(self, node: Any) -> Optional[int]:
        """Logical-page KV sharding: the rotation base stamped on ``node``.

        ``node`` is whatever this cache stores in ``req.last_node`` (a NodeId
        for the unified tree). None means
        "no base available here", which sends the alloc path to the base the
        request recorded at its previous alloc. Tree caches that keep the
        per-chain base override this. See UnifiedTreeNode.rotation_base.
        """
        return None

    @abstractmethod
    def checkpoint(self, req: Req, *, up_to: int, **kwargs):
        """Insert the request's KV up to row position ``up_to`` into the tree,
        repoint the row onto the tree's copy, re-anchor ``req.last_node`` on
        the node the insert ended on and advance ``cache_protected_len``.
        Called at every checkpoint of a running request and once more when
        it finishes (``req.finished()``), when the tree also takes over the
        component state the request no longer needs. Nothing here frees a
        slot: ``release_kv_cache`` frees ``[cache_protected_len, up_to)`` and
        everything after, and unpins."""

    def lease_checkpoint_state_slots(self, reqs: Sequence[Req]):
        """A context in which checkpointing the unfinished ``reqs`` takes the
        state slots it needs from one take made ahead; nothing here."""
        return nullcontext()

    def free_kv_row(
        self,
        kv: Any,
        ranges: list[tuple[int, int]],
        *,
        rotation_base: Optional[int] = None,
    ) -> None:
        """Give back ascending, disjoint, half-open row-position ranges
        of the ``kv`` record's row; one call keeps a shared page freed once.
        ``rotation_base`` is the row's rotation base under logical-page KV
        sharding; with it the allocator frees the pages without a host sync.
        """
        from sglang.srt.mem_cache.common import free_kv_row_segments
        from sglang.srt.mem_cache.kv.advance import coalesce_ranges

        allocator = self.token_to_kv_pool_allocator
        row = self.req_to_token_pool.req_to_token[kv.req_pool_idx]
        # Adjacent pieces whose seam falls inside one (DCP-widened) page would
        # free that page twice; the allocator rejects that, so merge them first.
        global_page_size = self.logical_page_size
        free_kv_row_segments(
            allocator,
            [(row[start:end], start) for start, end in coalesce_ranges(ranges)],
            window_evicted_seqlen=kv.get_evicted_seqlen(window_sub_pool_of(allocator)),
            window_dead_lo=kv.window_dead_lo(global_page_size),
            rotation_base=rotation_base,
        )

    @abstractmethod
    def evict(self, params: EvictParams) -> EvictResult:
        pass

    def evict_for_alloc(self, demand: KVDemand) -> EvictResult:
        """Evict so that an allocation of ``demand`` (what it will take, not
        what to evict) can be served, by the pool's reclaim discipline
        (`mem_cache/capacity.py`)."""
        from sglang.srt.mem_cache.capacity import evict_for_alloc

        return evict_for_alloc(self, demand)

    def reclaim_jointly(
        self, demand: KVDemand, *, windows_first: bool = False
    ) -> EvictResult:
        """Evict until the allocator can take all of ``demand`` at once from
        its shared memory, window entries before token entries when
        ``windows_first``. A cache keeping no window slots evicts token entries,
        which hold rows in every sub-pool, until the demand fits."""
        allocator = self.token_to_kv_pool_allocator
        demands = {
            name: pages
            for name, pages in allocator.page_demands(
                demand.completed(allocator.window_pool_names())
            ).items()
            if pages > 0
        }
        result = EvictResult()
        # Doubling bounds the walks at the cost of evicting up to twice the need.
        tokens = allocator.page_size
        while not allocator.fits_after_frees(demands):
            evicted = self.evict(EvictParams(num_tokens=tokens))
            if not evicted.num_tokens_evicted:
                break
            result.add(evicted)
            tokens *= 2
        return result

    def evict_pool_shortfalls(self, demand: KVDemand) -> EvictResult:
        """Evict each pool's shortfall for ``demand``, as counts. A cache that
        keeps no window sub-pools of its own keeps a single pool, which serves
        the demand's tokens and windows alike."""
        allocator = self.token_to_kv_pool_allocator
        shortfall = EvictParams(mamba_num=demand.state_slots)
        if demand.full_tokens > 0:
            shortfall.num_tokens = max(
                0, demand.full_tokens - allocator.owner_available_size()
            )
        if self.window_sub_pools():
            for name, tokens in demand.window_tokens.items():
                if tokens > 0:
                    short = max(0, tokens - self.window_available_size(name))
                    if short:
                        shortfall.window_num_tokens[name] = short
        elif any(t > 0 for t in demand.window_tokens.values()):
            name, tokens = max(demand.window_tokens.items(), key=lambda kv: kv[1])
            available = allocator.window_available_size(name)
            shortfall.num_tokens = max(shortfall.num_tokens, tokens - available)
        if not (
            shortfall.num_tokens or shortfall.window_num_tokens or shortfall.mamba_num
        ):
            return EvictResult()
        return self.evict(shortfall)

    def window_available_size(self, sub_pool: str) -> int:
        """What window sub-pool ``sub_pool`` can serve now."""
        return self.token_to_kv_pool_allocator.window_available_size(sub_pool)

    def window_slot_of(self, sub_pool: str) -> ComponentType:
        """The tree slot keeping window sub-pool ``sub_pool``."""
        raise KeyError(f"this cache keeps no window slot for {sub_pool!r}")

    def window_sub_pool_of_slot(self, slot: ComponentType) -> str:
        """The window sub-pool whose rows tree slot ``slot`` keeps."""
        raise KeyError(f"this cache keeps no window slot {slot}")

    def window_sub_pools(self) -> tuple[tuple[str, int], ...]:
        """Each window sub-pool this cache keeps a slot for, with the history
        it retains (what a request is charged at most in it)."""
        return ()

    def reclaim(self, units: dict[str, int]) -> bool:
        """Evict cached entries until the allocator can take ``units`` (pages
        per sub-pool, slots for state); return whether it can."""
        raise NotImplementedError("This cache does not reclaim a joint demand")

    def evict_until(
        self, params: EvictParams, satisfied: Callable[[], bool]
    ) -> EvictResult:
        """Evict up to ``params`` per component, stopping once ``satisfied``
        holds; only caches whose allocator reclaims one joint demand over
        shared memory support it."""
        raise NotImplementedError("This cache does not support joint reclaim")

    @abstractmethod
    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        pass

    @abstractmethod
    def dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        pass

    def lock(self, node: Any) -> Optional[TreeLock]:
        """Take a tree lock on ``node`` for one holder; ``unlock`` releases it."""
        return TreeLock(node, self.inc_lock_ref(node).to_dec_params())

    def unlock(self, lock: Optional[TreeLock]) -> None:
        if lock is not None:
            self.dec_lock_ref(lock.node, lock.receipt)

    def path_token_lens(
        self, nodes: Sequence[Any]
    ) -> list[tuple[tuple[Any, int], ...]]:
        """For each of ``nodes``, the tree nodes a lock on it holds, root
        first, each as (node, tokens). Empty here: a tree that shows no path
        leaves every locked prefix held."""
        return [() for _ in nodes]

    def path_device_indices(self, node: Any) -> torch.Tensor:
        """Device KV indices on the path from the root to ``node``; valid until
        the next allocation or eviction unless the path is locked."""
        raise NotImplementedError

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        """KV indices of req's matched prefix, read off the path to its locked
        match node; valid from match until allocation writes them into the row."""
        path = self.path_device_indices(req.last_node)
        assert len(path) >= req.prefix_len, (req.rid, len(path), req.prefix_len)
        return path[: req.prefix_len]

    def maybe_hand_to_session(self, req: Req) -> None:
        """A cache that keeps records across requests (a streaming session) takes
        the just-allocated row and the request's tree lock; the request borrows it."""

    def is_session_owned(self, req: Req) -> bool:
        """Whether the request borrows a session's KV record."""
        return self.session is not None and self.session.borrowed_slot(req) is not None

    def claim_kv_row(self, req: Req) -> bool:
        """A streaming session keeps the request's kv row for the next turn.
        Return True after taking the row; the caller then releases nothing."""
        return False

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        """The row is freed and the lock dropped; ``checkpointed`` says whether
        the KV went into the tree first. Drop per-request state kept outside the tree."""

    def evictable_size(self):
        return 0

    def full_evictable_size(self):
        return 0

    def window_evictable_size(self, sub_pool: str) -> int:
        """Evictable tokens of one window sub-pool."""
        return 0

    def protected_size(self):
        return 0

    def full_protected_size(self):
        return 0

    def window_protected_size(self, sub_pool: str) -> int:
        """Locked tokens of one window sub-pool."""
        return 0

    def total_size(self):
        raise NotImplementedError()

    def pretty_print(self):
        raise NotImplementedError()

    def init_load_back(
        self,
        params: InitLoadBackParams,
    ) -> Optional[Tuple[int, Any]]:
        """Prepare host-to-device loading; returns (loaded FULL tokens, new last
        node). None means retry admission; zero can be a successful
        auxiliary-only load or a recompute fallback."""
        raise NotImplementedError()

    def load_back_is_cache_owned(self) -> bool:
        """Whether the slots loaded by ``init_load_back`` belong to this cache.

        False means they belong to the request, which inserts them like any
        computed KV once its forward confirms the load.
        """
        return True

    def finish_storage_prefetch_admission(
        self,
        handle: CacheRequestHandle,
        fulfilled_tokens: int,
        reason: Optional[str],
    ) -> None:
        """Resolve storage-hit accounting once a request is admitted.

        Non-storage caches have no lifecycle state to resolve.
        """

    def discard_storage_prefetch_accounting(self, handle: CacheRequestHandle) -> None:
        """Forget storage-hit lifecycle state without emitting a result."""

    def waiting_storage_span(
        self, request: CacheRequestHandle
    ) -> Optional[tuple[int, int]]:
        """Expected storage-hit span in logical tokens for a waiting request."""
        return None

    def pop_prefetch_loaded_span(
        self, handle: CacheRequestHandle
    ) -> tuple[int, Optional[int]]:
        """Pop L3-loaded tokens and their absolute prefix start, if known."""
        return self.pop_prefetch_loaded_tokens(handle), None

    def staged_storage_prefix_end(self, handle: CacheRequestHandle) -> int:
        """Absolute end of a completed storage prefetch held outside the tree
        until admission, or 0 when nothing is staged."""
        return 0

    def can_poll_prefetch_progress(self) -> bool:
        """Whether poll_prefetch_progress may run before admission without
        cutting a storage prefetch short."""
        return False

    def ready_to_load_host_cache(self) -> Any:
        """
        Notify the cache controller to start the KV cache loading
        """
        raise NotImplementedError()

    def check_hicache_events(self) -> Any:
        """
        Check HiCache related activities to update radix tree and synchronize across TP workers if needed
        """
        raise NotImplementedError()

    def transfers_in_flight(self) -> bool:
        """Whether host copies this cache started still hold device entries
        they release when they end (a backup, a load-back, a prefetch)."""
        return False

    def flush_pending_backups(self) -> None:
        """
        Submit queued host backups.
        Caches without deferred backups have nothing to flush.
        """
        pass

    def take_events(self):
        return [] if self.kv_events is None else self.kv_events.take()

    def supports_swa(self) -> bool:
        return False

    def window_slots(self) -> tuple[ComponentType, ...]:
        """The tree's window slot ids, the first window first; a tree keeping
        several windows tracks each one's cursors and prefix locks."""
        return ()

    @property
    def swa_retain_window(self) -> Optional[int]:
        # What the frees and unlocks of a running request's SWA keep behind it;
        # every other SWA rule uses sliding_window_size.
        return retained_target_window(
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.sliding_window_size,
        )

    def swa_retain_floor(self, req) -> int | None:
        # A match lands on a state checkpoint rather than on the tail, so a cache
        # that pairs SWA with mamba/conv checkpoints has to keep the window behind
        # the last checkpoint. Those caches override this. Everyone else has
        # nothing deeper than the tail to protect.
        return None

    def window_checkpoint_interval(self) -> int:
        """Interval of the state checkpoints `swa_retain_floor` keeps a window
        behind (decode holds up to this less a row past it); 0 without them."""
        return 0

    def window_lengths(self) -> tuple[tuple[str, int], ...]:
        """Each window sub-pool and the history a running request keeps
        behind its frontier in it."""
        return (
            (
                window_sub_pool_of(self.token_to_kv_pool_allocator),
                self.swa_retain_window,
            ),
        )

    def window_retention(self, req):
        """Running-request window sub-pools, retention lengths and prefix floors."""
        return tuple(
            (sub_pool, window, self.swa_retain_floor(req))
            for sub_pool, window in self.window_lengths()
        )

    def insert_window_cursors(self, kv: Any) -> dict[ComponentType, int]:
        """A request's window cursors as the tree's insert takes them, by
        tree slot."""
        return {
            self.window_slot_of(sub_pool): seqlen
            for sub_pool, seqlen in kv.evicted_seqlens().items()
        }

    def window_reprefill_tail_tokens(self, req=None) -> int:
        # Caches whose matched window rows are not reusable as is override this.
        return 0

    def supports_mamba(self) -> bool:
        return False

    def release_session(self, session_id: str) -> None:
        pass

    def release_radix_session(self, session_id: str) -> None:
        pass

    def retained_window_tokens(self) -> int:
        """KV tokens held outside the prefix tree and streaming-session records"""
        return 0

    def retained_window_req_count(self) -> int:
        """request rows retained outside streaming-session records"""
        return 0

    def session_records(self) -> dict[str, ReqKvInfo]:
        """The KV records sessions own, by session id. Pool accounting counts them
        as session-held, including while a request runs on one."""
        return {}

    def supports_prefix_sharing(self) -> bool:
        """Whether a request's prefix stays in the cache for other requests to
        share, including after the request finishes."""
        return True

    def forwards_kv_hints(self) -> bool:
        """Whether request ``kv_hints`` reach an attached storage backend."""
        return False

    def storage_kv_hint_sources(self) -> list[dict]:
        """The attached storage backend's router source on this rank, if any.

        See HiCacheStorage.get_kv_hint_source.
        """
        cc = self.cache_controller
        backend = cc.storage_backend if cc is not None else None
        source = backend.get_kv_hint_source() if backend is not None else None
        return [source] if source is not None else []

    def forwards_kv_hint_actions(self, kv_hints: Optional[KvHintsEnvelope]) -> bool:
        """Whether this request's ``kv_hints`` would reach the storage backend."""
        return (
            kv_hints is not None and bool(kv_hints.actions) and self.forwards_kv_hints()
        )

    def available_and_evictable_str(self) -> str:
        available_size = self.token_to_kv_pool_allocator.available_size()
        if is_cp_sharded_padded():
            available_size = from_cp_sharded(available_size)
        evictable_size = self.evictable_size()
        return f"Available tokens: {available_size + evictable_size} ({available_size=} + {evictable_size=})\n"

    def gpu_cache_eviction_age_s(self) -> Optional[float]:
        """Seconds since the most recently evicted GPU KV page was last accessed."""
        return None
