"""Buffer-only mode transfer pipelines for the unified radix cache.

``BufferModePipeline`` owns all buffer-mode state and the two pipelines that
move KV through the transient host staging buffer:

- backup (write path): admission-gated FIFO intents, head-of-line D2H
  staging launches, storage writes at the D2H ack, staging freed at the
  storage ack;
- load back (read path): completed storage fetches parked as op-owned host
  bounces, consumed at prefill admission via a device alloc + layer-gated
  H2D + plain tree insert, bounce freed at the H2D ack.

The pipeline is an intimate collaborator of ``UnifiedRadixCache``: it is
constructed by ``init_hicache`` only when ``--hicache-host-memory-mode
buffer_only`` is active, and it drives tree/controller operations (insert,
match, evict, lock refs, cache actions) through the owning cache. All
buffer-mode-only state lives here; the cache dispatches to this object at
its mode branches.

TP-lockstep contract: every mutation runs on the scheduler thread at
rank-synchronized points (insert walks, rank-MIN-reduced drains, ack
drains), so per-rank state never diverges. There is no runtime
verification; a violation surfaces as an unexplained collective hang.
"""

from __future__ import annotations

import logging
from array import array
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HICACHE_WRITE_STAGING_POOL_FRACTION
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    InitLoadBackParams,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.capacity import owner_rows_ready
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.page_interleave import PageInterleaveHostPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import (
    StagedPrefetchPlan,
    WindowLoadBackPlan,
)
from sglang.srt.mem_cache.unified_cache.components import (
    CacheTransferPhase,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BufferBackupSnapshot,
    BufferBackupState,
    NodeId,
)
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity
from sglang.srt.utils.device import async_d2h
# msfp kvpool-atrium (ATRIUM-1): window GC + drop-free victim reserve + dup-first (msfp_atrium.py)
from sglang.srt.mem_cache import msfp_atrium as _msfp_atr

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.pool_host import HostPoolGroup
    from sglang.srt.mem_cache.unified_cache.components import SWAComponent
    from sglang.srt.mem_cache.unified_cache.components.base import (
        BufferLoadBackContext,
    )
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )

logger = logging.getLogger(__name__)

import os as _msfp_os
import time as _msfp_time
from collections import OrderedDict as _MsfpOrderedDict

# msfp kvpool-cap (KVPOOL-2), lever (b) P6/P7: SGLANG_MSFP_SWA_PRUNE=1 deletes L3
# SWA window pages that are two chain generations old (a window superseded by a
# child window that has itself been superseded), so only the current and the
# previous window of each chain stay in the pool. A divergence inside the last
# node then still falls back to the previous window. Pure cache policy (Q1).
_MSFP_SWA_PRUNE = _msfp_os.environ.get("SGLANG_MSFP_SWA_PRUNE", "0") == "1"
_MSFP_SWA_PRUNE_MAX = int(_msfp_os.environ.get("SGLANG_MSFP_SWA_PRUNE_MAX", "60000"))
_MSFP_SWA_PRUNE_LOG_S = 60.0
# msfp kvpool-excl (KVPOOL-4): SGLANG_MSFP_L3_EXCL=1 makes the L3 pool exclusive of
# the device tier for Full KV. Insert-time write-through stages only the SWA /
# window pools (tips, with SGLANG_MSFP_SWA_PRUNE); a node's Full KV (and its KV
# sidecars, e.g. the draft pool) is written when the device evicts it
# (UnifiedRadixCache._msfp_excl_pre_evict), so L3 holds what the device dropped
# instead of a second copy of what it holds. A parent still resident on the
# device covers its child: leaf-first eviction writes the parent later. Pure
# cache placement (Q1); a hit is the same bytes as with write-through.
_MSFP_L3_EXCL = _msfp_os.environ.get("SGLANG_MSFP_L3_EXCL", "0") == "1"
# v1.1: SGLANG_MSFP_L3_EXCL_ASYNC=1 replaces the blocking host drain of each
# victim's D2H with GPU-side ordering: the victim is unlocked as soon as it is
# staged, and the forward stream waits on the D2H finish event, so the next
# forward (and any load-back H2D, fenced on the forward stream) cannot touch the
# freed slots before the copy has read them. The ack and the L3 put are then
# handled by the normal writing_check poll. Default off (v1 blocking drain).
_MSFP_L3_EXCL_ASYNC = _msfp_os.environ.get("SGLANG_MSFP_L3_EXCL_ASYNC", "0") == "1"
# kvpool-excl tips v2: SGLANG_MSFP_SWA_PRUNE_NOREWRITE=1 (with SGLANG_MSFP_SWA_PRUNE=1)
# remembers the window pages the prune deleted and treats them as covered for
# backup admission, so a later hit through that (still device-resident) node does
# not re-write the window the prune just removed (measured 12-03: pruned 115-131
# GB = the extra SWA written vs control, i.e. v1 prune was undone by re-backup).
# Lookups still see the pages as absent (a match ending at a pruned node misses
# its window and recomputes). Pure cache placement (Q1).
_MSFP_SWA_PRUNE_NOREWRITE = _msfp_os.environ.get("SGLANG_MSFP_SWA_PRUNE_NOREWRITE", "0") == "1"
_MSFP_SWA_PRUNED_MAX = int(_msfp_os.environ.get("SGLANG_MSFP_SWA_PRUNED_MAX", "1000000"))
# kvpool-excl v1.2 (KVPOOL-6): SGLANG_MSFP_L3_EXCL_NOFENCE=1 stages only the
# victim's own intents (every pool), copies them on a dedicated high-priority D2H
# stream without the forward-stream fence, and drains only those acks (v1 waited on
# the fence, i.e. on the in-flight forward, plus every other queued buffer ack).
# The fence exists because an in-flight forward can still write a just-cached
# node (overlap: the finished request's last token; an unfinished SWA checkpoint).
# An excl victim is an unlocked finished prefix; as a guard, a victim admitted at
# insert less than SGLANG_MSFP_L3_EXCL_FENCE_AGE_S ago (default 2 s) keeps the
# fence. Locking is v1's (unlock at ack). Pure scheduling of the same copy (Q1).
# The copy still waits behind queued prefill graphs that capture stream memops
# (layernorm-SP cuBLAS AG, KVPOOL-5): pair with overlay kvpool5-agev.
_MSFP_L3_EXCL_NOFENCE = _msfp_os.environ.get("SGLANG_MSFP_L3_EXCL_NOFENCE", "0") == "1"
_MSFP_L3_EXCL_FENCE_AGE_S = float(_msfp_os.environ.get("SGLANG_MSFP_L3_EXCL_FENCE_AGE_S", "2.0"))
# msfp kvpool-l3res (KVPOOL-7): SGLANG_MSFP_L3_REWRITE=1 (with SGLANG_MSFP_L3_EXCL=1).
# Mooncake evicts by lease deadline (last put / exist / get). Under exclusive, a
# device victim whose Full KV the existence beliefs show as stored (it was loaded
# from L3; 12-03: 74.5% of evicted Full tokens) writes nothing, so its L3 copy ages
# from its last L3 load, not from its last use, and dies mid-chain while the lane
# is still live (per-turn miss step at ~165 s idle vs ~440 s pool residence). Here
# such a victim is staged like a fresh one: the Mooncake set path exist-checks
# every page first, so pages still stored get a pure lease refresh (no bytes) and
# pages that already aged out are re-put from the victim's device copy. Only
# in-flight copies count as covered for the KV pool and its KV sidecars; window
# pools keep the stock beliefs (and the prune's removed set). When staging is
# short (written + reserve > the write window) the victim falls back to a covered
# touch (return -2). Same content-addressed bytes as a stock write (Q1).
_MSFP_L3_REWRITE = _msfp_os.environ.get("SGLANG_MSFP_L3_REWRITE", "0") == "1"
_MSFP_L3_REWRITE_RESERVE = float(_msfp_os.environ.get("SGLANG_MSFP_L3_REWRITE_RESERVE", "0.3"))
# kvpool-l3res v1.2 diagnostic (off by default; no behaviour change): TP0 appends each
# backed-up node's KV chain (parent last hash + page hashes, 16-hex prefixes) once to
# <prefix>.<pid>.jsonl, so an offline census (kvpool7/l3orphan.py) can join the
# master's key listing with chain links and count resident Full that no live window reaches.
_MSFP_L3RES_CHAINLOG = _msfp_os.environ.get("SGLANG_MSFP_L3RES_CHAINLOG", "")
# kvpool-l3res v1.3 window GC (with SGLANG_MSFP_SWA_PRUNE=1): SGLANG_MSFP_L3_WINGC=K keeps
# the newest K SWA windows per root-to-node path in L3. On each new window ack the
# prune walks the node's ancestor page hashes (tree_core.get_prefix_hash_values,
# backend-neutral), finds every recorded window ending on that path, keeps the
# nearest K-1 plus the new one and deletes the rest (minus pages inside the kept
# windows). The stock prune only deletes the grandparent through parent-last-hash
# links, which rarely link (12-03: 1.5k of 8.8k windows). Windows on sibling
# branches are untouched. A match ending at a deleted window's end misses its window
# and falls back to a shallower or deeper one. Pure cache placement (Q1). Falls back to
# the stock grandparent prune when the node is gone. 0 = stock prune.
_MSFP_L3_WINGC = int(_msfp_os.environ.get("SGLANG_MSFP_L3_WINGC", "0"))
_MSFP_L3_WINGC_SCAN = int(_msfp_os.environ.get("SGLANG_MSFP_L3_WINGC_SCAN", "65536"))
# Prefetch declines log under the cache's category, with its other outcomes.
prefetch_logger = logging.getLogger("sglang.srt.mem_cache.unified_radix_cache")


def _minimum_full_transfer_tokens(
    host_pool: HostKVCache, prefetch_threshold: int
) -> int:
    page_size = host_pool.page_size
    return max(page_size, -(-prefetch_threshold // page_size) * page_size)


class _UnifiedBackupIntent(msgspec.Struct):
    """One pool of one node queued for a buffer-mode write (unpinned while
    queued); a derived sidecar rides its source pool's intent.

    Snapshots node identity at enqueue time: a split rewrites the node's
    key/hash in place while these copies stay intact, so a key-length change
    detects a split (repaired during queue refresh) and a missing FULL device
    value detects eviction (``_validate_backup_intent``). ``keys`` is the
    admission view (it sizes drop metrics); the D2H launch re-reads rows and
    keys off the node.
    """

    snapshot: BufferBackupSnapshot
    pool: PoolName
    keys: list[str]


class _UnifiedBufferBackupEntry(msgspec.Struct):
    """A buffer-mode backup after its D2H launch: intent + staging slots.

    ``host_indices`` are the KV staging slots (empty for another pool's
    intent); ``aux_xfers`` the staged transfers and riding sidecars; all are
    freed at the storage-write ack (host memory is never a cache tier).
    ``keys_by_pool`` are the keys the write stores, learned at the ack.
    ``kv_event_metadata`` is captured at staging, while the node still
    exists, for intents that make a page ready on a publishing shard.
    """

    intent: _UnifiedBackupIntent
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    lock_params: DecLockRefParams
    occupied_units: int
    keys_by_pool: dict[PoolName, list[str]]
    kv_event_metadata: Optional[dict] = None


class _StagedPrefetch(msgspec.Struct):
    """A completed buffer-mode fetch parked until prefill admission: only
    the op-owned host bounce exists (no device state, nothing in the tree).
    """

    request: CacheRequestHandle
    key_tokens: array
    extra_key: Optional[str]
    cache_salt: Optional[str]
    matched_len: int
    num_tokens: int
    occupied_tokens: int
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int
    media_identity: MediaPrefixIdentity = MediaPrefixIdentity()
    request_cache_salt: str | None | msgspec.UnsetType = msgspec.UNSET


class _OngoingBufferLoadBack(msgspec.Struct):
    """A queued H2D load, registered after its prefix is inserted.

    The full host bounce, and any redundant device slots a component's load
    context reports, remain owned here until the copy completes.
    ``load_transfers`` is the transfer list submitted to H2D; ``aux_xfers``
    retains the original staging owners and ``load_contexts`` each
    component's part in the load.
    """

    request: CacheRequestHandle
    num_tokens: int
    occupied_tokens: int
    aux_xfers: list[PoolTransfer]
    host_indices: torch.Tensor
    hash_values: list[str]
    aux_device_releases: list[tuple[PoolName, torch.Tensor]]
    device_indices: torch.Tensor
    load_transfers: list[PoolTransfer]
    load_contexts: list[BufferLoadBackContext]


class _OwnershipCheck(msgspec.Struct):
    """A load-back's slot-ownership comparison, run on the device and read
    at the load-back's ack."""

    mismatch: torch.Tensor
    copied: torch.cuda.Event
    violation: str


class _AnchorLock(msgspec.Struct):
    """Pins a staged prefetch's FULL device anchor until consumption."""

    node_id: NodeId
    tokens: int


def validate_buffer_only_stack(
    sidecar_pool_specs: list[SidecarPoolSpec],
    host_pool_group: HostPoolGroup,
    swa_component: Optional[SWAComponent],
    storage_prefetch_threshold: int = 256,
    *,
    further_window_components: Sequence[SWAComponent] = (),
) -> None:
    """Post-assembly buffer-mode fences.

    Sidecars reuse their source pool's transient slot ids, so every sidecar
    host pool must expose the full source slot namespace.  unified_kv SWA
    (device-only ring, never offloaded) still has no staging path.
    """
    entry_map = host_pool_group.entry_map
    for spec in sidecar_pool_specs:
        source = entry_map.get(spec.indices_from_pool)
        sidecar = entry_map.get(spec.pool_name)
        if source is None or sidecar is None:
            raise ValueError(
                "--hicache-host-memory-mode buffer_only sidecar pool mapping "
                f"is incomplete: pool={spec.pool_name}, "
                f"indices_from_pool={spec.indices_from_pool}."
            )
        source_size = source.host_pool.logical_size
        sidecar_size = sidecar.host_pool.logical_size
        if sidecar_size < source_size:
            raise ValueError(
                "--hicache-host-memory-mode buffer_only sidecar host pool is "
                "smaller than its index source: "
                f"pool={spec.pool_name}, host_slots={sidecar_size}, "
                f"source={spec.indices_from_pool}, source_slots={source_size}."
            )
    window_pools = []
    for component in (swa_component, *further_window_components):
        if component is None:
            continue
        pool = component._swa_kv_pool_host
        if pool is None:
            raise ValueError(
                "--hicache-host-memory-mode buffer_only on SWA models "
                "requires an SWA host staging pool; the unified_kv layout "
                "keeps SWA as a device-only ring."
            )
        window_pools.append((pool, component.full_window_pages * pool.page_size))

    for pool, window_tokens in window_pools:
        # Every window needs a write bounce plus a loads-priority reserve.
        # For a shared arena the reserve must hold all windows together.
        shared_domain = (
            pool.shared_allocation_domain if isinstance(pool, HostKVCache) else None
        )
        if shared_domain is not None:
            full_host_pool = host_pool_group.anchor_entry.host_pool
            min_full_tokens = _minimum_full_transfer_tokens(
                full_host_pool, storage_prefetch_threshold
            )
            shared_pools = [
                (host, tokens)
                for host, tokens in [(full_host_pool, min_full_tokens), *window_pools]
                if isinstance(host, HostKVCache)
                and host.shared_allocation_domain is shared_domain
            ]
            one_transfer_bytes = sum(
                tokens * host.size_per_token for host, tokens in shared_pools
            )
            one_transfer = [(host.pool_label, tokens) for host, tokens in shared_pools]
            enough_capacity = shared_domain.can_fit_many_then(
                one_transfer, one_transfer, empty=True
            )
            capacity = f"{shared_domain.capacity_bytes} shared bytes"
            requirement = f"{2 * one_transfer_bytes} shared bytes"
        else:
            enough_capacity = pool.size >= 2 * window_tokens
            capacity = f"{pool.size} SWA tokens"
            requirement = f"{2 * window_tokens} SWA tokens"
        if not enough_capacity:
            raise ValueError(
                "--hicache-host-memory-mode buffer_only requires a host arena "
                "large enough for two minimum Full/SWA transfers "
                f"({requirement}; got {capacity}): one staging a write "
                "while one stays reserved for prefetch window allocs."
            )


# kvpool-excl v1.4 (POOLIMA-1): the v1.2 victim flush ran its staging (index
# gathers / merges / transfer build) on the victim stream with the start event
# recorded there, so nothing ordered it after the scheduler stream: it read id
# tensors whose producer kernels were still queued on the scheduler stream (or
# whose blocks the scheduler stream had already freed and reused). The copy then
# used stale ids: out-of-range ones fault in the SWA host write-back
# (hicache_relayout_kernel IMA on the TP4 prefill), in-range ones silently copy
# the wrong rows to host / L3. SGLANG_MSFP_L3_EXCL_SCHED_STAGE=1 (default)
# stages on the current (scheduler) stream and records the start event there,
# exactly as stock start_writing does; only the copies run on the victim stream
# (it waits on that event, and _submission record_streams the ids onto it), and
# the forward-stream fence stays reserved for young victims. 0 = v1.2 (unsafe;
# A/B only). Pure ordering of the same copy (Q1).
_MSFP_L3_EXCL_SCHED_STAGE = _msfp_os.environ.get("SGLANG_MSFP_L3_EXCL_SCHED_STAGE", "1") == "1"


def _msfp_excl_start_writing(cc, stream, fence: bool) -> None:
    """kvpool-excl v1.2: ``cache_controller.start_writing`` for one victim's
    queued copy, submitted on ``stream``: same merge, transfers, storage record
    and ack; the forward-stream fence only when ``fence`` (young victim).
    v1.4 (SGLANG_MSFP_L3_EXCL_SCHED_STAGE=1): the caller runs it on the
    scheduler stream, and ``start`` is recorded there, so ``stream`` waits for
    the producers of every id the copy reads (v1.2: the caller made ``stream``
    current and recorded ``start`` on it -> unordered, stale ids)."""
    if len(cc.write_queue) == 0:
        return
    from sglang.srt.managers.cache_controller import CacheOperation, HiCacheAck

    op = CacheOperation.merge_ops(cc.write_queue)
    host_indices, device_indices, pool_transfers = cc._move_write_operation(op)
    cc.write_queue.clear()
    if fence and cc.write_fence_stream is not None:
        stream.wait_stream(cc.write_fence_stream)
    transfers = cc._l2_transfers(host_indices, device_indices, pool_transfers)
    eng = cc.l2_transfer_engine
    start = torch.cuda.Event()
    if _MSFP_L3_EXCL_SCHED_STAGE:
        start.record()  # the scheduler stream, after the staging above
    else:
        start.record(stream)
    with eng._submission(transfers, stream, "device_to_host", start) as (
        prepared,
        completion,
    ):
        for transfer in prepared:
            transfer.host_pool.backup_from_device_all_layer_physical(
                transfer.device_pool,
                transfer.host_indices,
                transfer.device_indices,
                eng.io_backend,
            )
    if cc.kv_storage is not None:
        cc.kv_storage.record_host_transfer(
            completion.finish_event, transfers, writes=False
        )
    cc.ack_write_queue.append(
        HiCacheAck(
            start_event=completion.start_event,
            finish_event=completion.finish_event,
            node_ids=op.node_ids,
            num_tokens=len(op.device_indices),
            timing_enabled=completion.timing_enabled,
            num_tokens_by_pool=cc._num_tokens_by_pool(op),
            num_bytes=cc._transfer_num_bytes(op),
        )
    )


class BufferModePipeline:
    """All buffer-mode state plus the backup and load-back pipelines.

    Constructed by ``UnifiedRadixCache.init_hicache`` when host memory mode
    is ``buffer_only``; ``cache.buffer_pipeline is None`` elsewhere, which
    the cache's mode branches use as the dispatch test.

    Subclasses may replace the complete admission or anchor operations when
    their resident layout differs. The allocation/queue, staged-record,
    insertion and acknowledgment methods below preserve the shared ownership
    lifecycle. A load receipt is passed from allocation through insertion to
    acknowledgment; published device rows belong to the tree. An allocation
    failure must roll back new device reservations before returning None.
    Never free in-flight destinations after a publication failure.
    """

    def __init__(
        self,
        cache: UnifiedRadixCache,
        swa_component: Optional[SWAComponent],
        write_backlog_cap: int,
        context_length: int = 0,
        *,
        further_window_components: Sequence[SWAComponent] = (),
    ):
        self._cache = cache
        self._swa_component = swa_component
        # Window slots beyond the tree's first, each with its own host pool.
        self._further_window_components = tuple(further_window_components)
        self._swa_tail_only = envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.get()
        # Metadata-only pending-write backlog cap, measured in unique FULL
        # snapshot spans; beyond it new spans are dropped at admission.
        self.write_backlog_cap = write_backlog_cap
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

        kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
        router = kvcache.layer_router
        full_pool = (
            router.view(IdSpaceKind.FULL)
            if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
            else kvcache
        )
        # Clamp by admission headroom: pins must leave room for the largest
        # allowed request, else a queued hold can wedge admission permanently
        # (pool full, nothing retractable). No-headroom pools take no pins.
        self.anchor_lock_cap_tokens = max(
            0,
            min(
                int(envs.SGLANG_HICACHE_BUFFER_ANCHOR_LOCK_CAP.get() * full_pool.size),
                full_pool.size - context_length,
            ),
        )
        if self.anchor_lock_cap_tokens == 0:
            logger.warning(
                "BufferModePipeline anchor_lock_cap_tokens=0 (pool=%d, "
                "context_length=%d): every prefetch launches with its splice "
                "base unpinned. Shrink --context-length or grow the KV pool.",
                full_pool.size,
                context_length,
            )
        else:
            logger.info(
                "BufferModePipeline anchor_lock_cap_tokens=%d",
                self.anchor_lock_cap_tokens,
            )
        self.reset()

    # Arbitrary: a deferral means the admission budget and the allocator disagree
    # about free slots, which waiting on decode rarely fixes.
    max_staged_admission_defers: int = 32
    # Opt-in: a backup stores only the SWA window ending at its node, the one
    # a prefetch ending there restores, instead of the node's every SWA page.
    _swa_tail_only: bool = False

    def reset(self) -> None:
        # Load pipeline: hits awaiting a staging grant (park-and-retry),
        # enqueue-time prefix context, completed prefetches staged until
        # prefill admission, and load-backs in flight (keyed by synthetic
        # negative ack id).
        self.pending_hit_allocs: deque = deque()
        self._staged_admission_defers: dict[CacheRequestHandle, int] = {}
        self._prefetch_prefix_ctx: dict[
            CacheRequestHandle,
            tuple[list[int], Optional[str], Optional[str], MediaPrefixIdentity],
        ] = {}
        self.staged_prefetches: dict[CacheRequestHandle, _StagedPrefetch] = {}
        self.ongoing_buffer_load_back: dict[int, _OngoingBufferLoadBack] = {}
        # Device-side ownership checks of in-flight load-backs, by ack id.
        self._ownership_checks: dict[int, _OwnershipCheck] = {}
        # FIFO intents (one per pool of a node) awaiting a D2H slot, and the
        # pools in flight per node (admission to storage ack).
        self.pending_write_queue: deque[_UnifiedBackupIntent] = deque()
        self._queued_span_refs: dict[tuple[NodeId, int], int] = {}
        # msfp kvpool-excl: set while a device victim's Full KV intent is admitted;
        # stats = staged victims, covered victims, unstaged victims, calls,
        # drain s, last log, staged tokens.
        self._msfp_excl_evicting = False
        self._msfp_excl_stats = None
        # v1.2: node -> monotonic time of its last insert-time admission (fence guard),
        # the victim D2H stream, and counters (nofence, young_fenced, async_aux,
        # async_fallback, wintouch_pages, covered_touch_pages).
        self._msfp_excl_young: "_MsfpOrderedDict" = _MsfpOrderedDict()
        self._msfp_excl_stream = None
        self._msfp_excl_v12 = [0, 0, 0, 0, 0, 0]
        # kvpool-l3res: force flag (set inside msfp_excl_stage), believed flag of the
        # current victim, KV-sidecar pools, counters (rw_victims, rw_tokens,
        # rw_unstaged, reserve_skips, inflight_covered, fresh_victims).
        self._msfp_rw_force = False
        self._msfp_rw_believed = False
        self._msfp_rw_kvside = None
        self._msfp_rw = [0, 0, 0, 0, 0, 0]
        if _MSFP_L3_REWRITE:
            logger.info(
                "msfp kvpool-l3res: engaged (rewrite covered Full victims at evict, reserve %.2f)",
                _MSFP_L3_REWRITE_RESERVE,
            )
        if _MSFP_L3_EXCL:
            logger.info(
                "msfp kvpool-excl: engaged (L3 exclusive for Full KV, v1.1 async=%d, v1.2 nofence=%d)",
                int(_MSFP_L3_EXCL_ASYNC), int(_MSFP_L3_EXCL_NOFENCE),
            )
        self.inflight_backup_pools: dict[NodeId, set[PoolName]] = {}
        # Nodes admitted during the current insert walk (None outside one).
        self._walk_admitted: Optional[set[NodeId]] = None
        # Launched writes: D2H in flight (by ack id), then the storage write
        # in flight (by operation id).
        self.ongoing_write_through: dict[int, _UnifiedBufferBackupEntry] = {}
        self.ongoing_backup: dict[int, _UnifiedBufferBackupEntry] = {}
        self._backup_ack_seq = 0
        self.write_staged_tokens_ = 0
        self.write_backlog_tokens_ = 0
        self._backlog_cap_hits = 0
        # Attempt-keyed locks stop stale completions from unlocking retries.
        self.anchor_locks: dict[CacheRequestHandle, _AnchorLock] = {}
        self.anchor_locked_tokens_ = 0
        self._anchor_lock_cap_skips = 0

    def _swa_components(self):
        return (
            component
            for component in (self._swa_component, *self._further_window_components)
            if component is not None
        )

    def _shared_host_domain(self):
        cc = self._cache.cache_controller
        anchor = cc.mem_pool_host.anchor_entry.host_pool
        if not isinstance(anchor, HostKVCache):
            return None
        return anchor.shared_allocation_domain

    def _transfer_tokens(self, transfer: PoolTransfer) -> int:
        if transfer.host_indices is not None:
            return len(transfer.host_indices)
        if transfer.keys is None:
            return 0
        entry = self._cache.cache_controller.mem_pool_host.entry_map.get(transfer.name)
        return 0 if entry is None else len(transfer.keys) * entry.host_pool.page_size

    def host_allocation_units(
        self,
        host_indices: Optional[torch.Tensor],
        aux_xfers: Optional[list[PoolTransfer]],
    ) -> int:
        """Host usage expressed in anchor-token units for scheduler accounting."""
        if host_indices is None:
            return 0
        return self._host_request_units(len(host_indices), aux_xfers)

    def _shared_host_requests(
        self, kv_tokens: int, aux_xfers: Optional[list[PoolTransfer]]
    ) -> Optional[list[tuple[str, int]]]:
        if self._shared_host_domain() is None:
            return None
        return [
            (pool.pool_label, tokens)
            for pool, tokens in self._host_staging_sizes(kv_tokens, aux_xfers)
        ]

    def _host_staging_sizes(self, kv_tokens, aux_xfers):
        cc = self._cache.cache_controller
        yield cc.mem_pool_host.anchor_entry.host_pool, kv_tokens
        for transfer in aux_xfers or ():
            if transfer.indices_from_pool is not None:
                continue
            entry = cc.mem_pool_host.entry_map.get(transfer.name)
            if entry is not None:
                yield entry.host_pool, self._transfer_tokens(transfer)

    def _host_request_units(
        self, kv_tokens: int, aux_xfers: Optional[list[PoolTransfer]]
    ) -> int:
        """Host staging in anchor-token accounting units."""
        cc = self._cache.cache_controller
        anchor = cc.mem_pool_host.anchor_entry.host_pool
        if self._shared_host_domain() is None:
            # Aux transfers staged through the anchor's own host pool (an
            # entry aliasing it) occupy anchor tokens as well.
            return kv_tokens + self._anchor_pool_aux_tokens(aux_xfers or [])
        num_bytes = sum(
            tokens * pool.size_per_token
            for pool, tokens in self._host_staging_sizes(kv_tokens, aux_xfers)
        )
        return (num_bytes + anchor.size_per_token - 1) // anchor.size_per_token

    def _shared_backup_fits(self, requests, *, empty: bool = False) -> bool:
        return self._shared_host_domain().can_fit_many_then(
            requests, self._shared_load_reserve_requests(), empty=empty
        )

    def _shared_load_reserve_requests(self) -> list[tuple[str, int]]:
        cc = self._cache.cache_controller
        anchor = cc.mem_pool_host.anchor_entry.host_pool
        min_full_tokens = _minimum_full_transfer_tokens(
            anchor, self._cache.prefetch_threshold
        )
        requests = [(anchor.pool_label, min_full_tokens)]
        for component in self._swa_components():
            entry = cc.mem_pool_host.entry_map[component.pool_name]
            requests.append(
                (
                    entry.host_pool.pool_label,
                    component.full_window_pages * entry.host_pool.page_size,
                )
            )
        return requests

    @property
    def inflight_backup_node_ids(self):
        """Nodes with a write of any pool queued, staged or awaiting its
        storage ack."""
        return self.inflight_backup_pools.keys()

    def backup_pending(self, node_id: NodeId) -> bool:
        """A write of ``node_id`` is queued, staged or awaiting its storage
        ack. A component that drops rows a pending write still reads asks
        here first; the pipeline pins the node only from D2H launch to ack."""
        return node_id in self.inflight_backup_pools

    def order_parked_hits(
        self, requests: Sequence[CacheRequestHandle]
    ) -> CacheRequestHandle:
        """Line the parked hits up in the order of ``requests``; a hit of none
        of them goes first. Returns the request whose hit led the line: the
        last drain could not commit it."""
        head = self.pending_hit_allocs[0].handle
        rank = {request: i for i, request in enumerate(requests)}
        self.pending_hit_allocs = deque(
            sorted(self.pending_hit_allocs, key=lambda op: rank.get(op.handle, -1))
        )
        return head

    def holds_staging(self, request: CacheRequestHandle) -> bool:
        """The request's prefetch holds host staging: its storage read is in
        flight or staged."""
        info = self._cache.ongoing_prefetch.get(request)
        return request in self.staged_prefetches or (
            info is not None and info.host_indices is not None
        )

    def is_idle(self) -> bool:
        """No queued, staged, or in-flight buffer-mode work or anchor pins."""
        return not (
            self.pending_hit_allocs
            or self.staged_prefetches
            or self.ongoing_buffer_load_back
            or self.pending_write_queue
            or self.inflight_backup_node_ids
            or self.ongoing_write_through
            or self.ongoing_backup
            or self.anchor_locks
        )

    # ---- backup pipeline (device -> staging -> storage) ----

    def _anchor_pool_aux_tokens(self, aux_xfers: list[PoolTransfer]) -> int:
        """Staging tokens aux transfers hold in the anchor's host pool."""
        group = self._cache.cache_controller.mem_pool_host
        anchor_pool = group.anchor_entry.host_pool
        tokens = 0
        for t in aux_xfers:
            if t.indices_from_pool is not None:
                continue
            entry = group.entry_map.get(t.name)
            if entry is not None and entry.host_pool is anchor_pool:
                tokens += self._transfer_tokens(t)
        return tokens

    def _backup_parent_covered(self, state: BufferBackupState, node_id: NodeId) -> bool:
        """Only admit a node whose parent is stored/in-flight: writing above
        a dropped parent creates a permanent longest-prefix hole. A component
        may vouch for the parent through a pool of its own."""
        if state.parent_is_root or PoolName.KV in self.inflight_backup_pools.get(
            state.parent_node_id, ()
        ):
            return True
        if _MSFP_L3_EXCL:
            # Exclusive: the parent's Full KV is on the device (eviction is
            # leaf-first) and is written to L3 when it is evicted in turn.
            return True
        # A head split off a node in flight has no in-flight entry of its own:
        # its pages ride the original node's write.
        if state.parent_last_hash is not None and self._pool_covered(
            PoolName.KV, [state.parent_last_hash]
        ):
            return True
        return any(
            component.buffer_backup_parent_covered(state.parent_node_id, node_id)
            for component in self._cache.components.values()
        )

    def _log_backup_dropped(self, num_tokens: int) -> None:
        cache = self._cache
        if cache.enable_storage_metrics and cache.storage_metrics_collector is not None:
            cache.storage_metrics_collector.log_backup_dropped_tokens(num_tokens)

    def _pool_covered(self, pool: PoolName, keys: list[str]) -> bool:
        """Beliefs plus content past a D2H launch (republished content must
        not re-write while the original write drains)."""
        beliefs = self._cache.storage_existence_cache.pool(pool)
        if self._msfp_rw_force and self._msfp_rw_is_kv_pool(pool):
            # kvpool-l3res: only an in-flight copy covers a victim's Full KV.
            inflight = beliefs._inflight
            if inflight and all(k in inflight for k in keys):
                return True
            if pool == PoolName.KV and beliefs.contains_all(keys):
                self._msfp_rw_believed = True
            return False
        if beliefs.covered(keys):
            return True
        pruned = getattr(self, "_msfp_swa_pruned", None)
        if pruned and pool != PoolName.KV:
            missing = [k for k in keys if (pool, k) not in pruned]
            if len(missing) < len(keys):
                st = self._msfp_swa_stats
                if st is not None and len(st) > 4:
                    st[4] += 1
                return not missing or beliefs.covered(missing)
        return False

    def _msfp_rw_is_kv_pool(self, pool: PoolName) -> bool:
        """kvpool-l3res: the KV pool or a sidecar indexed by it (e.g. the draft pool)."""
        if pool == PoolName.KV:
            return True
        side = self._msfp_rw_kvside
        if side is None:
            side = self._msfp_rw_kvside = frozenset(
                spec.pool_name
                for spec in self._cache.sidecar_pool_specs
                if spec.indices_from_pool == PoolName.KV
            )
        return pool in side

    def _msfp_rw_room(self) -> bool:
        """kvpool-l3res: staging keeps the reserve free for fresh victims."""
        cc = self._cache.cache_controller
        pool_tokens = cc.mem_pool_host.size
        live_cap = max(
            int(HICACHE_WRITE_STAGING_POOL_FRACTION * pool_tokens),
            pool_tokens - cc.prefetch_tokens_occupied - pool_tokens // 10,
        )
        return self.write_staged_tokens_ <= (1.0 - _MSFP_L3_REWRITE_RESERVE) * live_cap

    def _transfer_keys(
        self, transfer: PoolTransfer, hash_values: list[str]
    ) -> Optional[list[str]]:
        """The builder's keys, else the chain's trailing pages, one per staged
        page (the SWA convention); None when the transfer stages nothing."""
        if transfer.keys is not None:
            return list(transfer.keys)
        if transfer.indices_from_pool is not None or transfer.device_indices is None:
            return None
        entry = self._cache.cache_controller.mem_pool_host.entry_map.get(transfer.name)
        if entry is None:
            return None
        num_pages = len(transfer.device_indices) // entry.host_pool.page_size
        if num_pages == 0 or num_pages > len(hash_values):
            return None
        return list(hash_values[-num_pages:])

    def _swa_tail_pages(self, pool: PoolName) -> int:
        """The pool's backup window; zero keeps every page."""
        if self._swa_tail_only:
            for component in self._swa_components():
                if component.pool_name == pool:
                    return component.full_window_pages
        return 0

    def _trim_swa_backup_transfer(
        self, transfer: PoolTransfer, keys: list[str]
    ) -> list[str]:
        """Stage and store only the node's tail window; rows follow the keys."""
        tail = self._swa_tail_pages(transfer.name)
        if not tail or len(keys) <= tail:
            return keys
        entry = self._cache.cache_controller.mem_pool_host.entry_map[transfer.name]
        page_size = entry.host_pool.page_size
        rows = transfer.device_indices
        assert rows is not None and len(rows) == len(keys) * page_size
        transfer.device_indices = rows[-tail * page_size :]
        transfer.keys = keys[-tail:]
        transfer.hit_policy = PoolHitPolicy.TRAILING_PAGES
        return transfer.keys

    def _backup_pool_keys(
        self, snapshot: BufferBackupSnapshot
    ) -> dict[PoolName, list[str]]:
        """Admission view of the keys a backup writes per pool: the KV chain,
        each aux component's BACKUP_HOST transfers, pool overrides on
        top, the SWA tail under tail-only backups, every sidecar under its
        source's keys."""
        hash_values = snapshot.hash_values
        tree_core = self._cache.tree_core
        pool_keys: dict[PoolName, list[str]] = {PoolName.KV: list(hash_values)}
        overrides = self._backup_pool_key_overrides(snapshot)
        for ct in self._cache.components:
            # A component that names its pools' keys spares the transfer build.
            if ct == ComponentType.FULL or ct in overrides:
                continue
            transfers = tree_core.build_hicache_transfers(
                ct, snapshot.node_id, CacheTransferPhase.BACKUP_HOST
            )
            for transfer in transfers or ():
                keys = self._transfer_keys(transfer, hash_values)
                if keys:
                    pool_keys.setdefault(transfer.name, []).extend(keys)
        for named in overrides.values():
            for pool, keys in named.items():
                if keys:
                    pool_keys[pool] = list(keys)
                else:
                    pool_keys.pop(pool, None)
        for pool, keys in pool_keys.items():
            tail = self._swa_tail_pages(pool)
            if tail and len(keys) > tail:
                pool_keys[pool] = keys[-tail:]
        for spec in self._cache.sidecar_pool_specs:
            source = pool_keys.get(spec.indices_from_pool)
            if source:
                pool_keys[spec.pool_name] = list(source)
        return pool_keys

    def _backup_pool_key_overrides(
        self, snapshot: BufferBackupSnapshot
    ) -> dict[ComponentType, dict[PoolName, list[str]]]:
        """Return per-component pool keys used when admitting a backup."""
        return self._cache.tree_core.buffer_backup_pool_keys(
            snapshot.node_id, snapshot.hash_values
        )

    @staticmethod
    def _pool_order(pool: PoolName) -> tuple[bool, str]:
        # KV first, then a fixed order: every rank must admit identically.
        return (pool != PoolName.KV, str(pool))

    def _msfp_chainlog(self, snapshot) -> None:
        """kvpool-l3res v1.2: log a node's chain link once (TP0 only; diagnostic)."""
        f = self.__dict__.get("_msfp_chain_f", 0)
        if f == 0:
            f = None
            try:
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            except Exception:  # noqa: BLE001
                rank = 0
            if rank == 0:
                path = f"{_MSFP_L3RES_CHAINLOG}.{_msfp_os.getpid()}.jsonl"
                try:
                    _msfp_os.makedirs(_msfp_os.path.dirname(path) or ".", exist_ok=True)
                    f = open(path, "ab", buffering=1 << 20)
                    logger.info("msfp kvpool-l3res: chain log -> %s", path)
                except OSError as e:  # a diagnostic must never break backup admission
                    f = None
                    logger.warning("msfp kvpool-l3res: chain log disabled (%r)", e)
            self._msfp_chain_f = f
            self._msfp_chain_seen = set()
            self._msfp_chain_flush = _msfp_time.monotonic()
        if f is None:
            return
        hv = snapshot.hash_values
        if not hv:
            return
        k = (hv[0], hv[-1], len(hv))
        seen = self._msfp_chain_seen
        if k in seen:
            return
        if len(seen) > 4000000:
            seen.clear()
        seen.add(k)
        par = snapshot.parent_last_hash
        try:
            f.write(msgspec.json.encode([round(_msfp_time.time(), 1), par[:16] if par else None,
                                         [h[:16] for h in hv]]) + b"\n")
            now = _msfp_time.monotonic()
            if now - self._msfp_chain_flush > 10.0:
                self._msfp_chain_flush = now
                f.flush()
        except OSError as e:
            self._msfp_chain_f = None
            logger.warning("msfp kvpool-l3res: chain log write failed, disabled (%r)", e)

    def _write_intents(
        self, snapshot: BufferBackupSnapshot
    ) -> list[tuple[PoolName, list[str]]]:
        """(pool, keys) of the pools not believed stored or in flight; a
        sidecar riding a covered pool drives that pool too."""
        pool_keys = self._backup_pool_keys(snapshot)
        sidecars = {
            spec.pool_name: spec.indices_from_pool
            for spec in self._cache.sidecar_pool_specs
        }
        intents: list[tuple[PoolName, list[str]]] = []
        for pool in sorted(pool_keys, key=self._pool_order):
            keys = pool_keys[pool]
            if pool in sidecars or not keys:
                continue
            riders = [
                name
                for name, source in sidecars.items()
                if source == pool and pool_keys.get(name)
            ]
            if all(
                self._pool_covered(name, pool_keys[name]) for name in (pool, *riders)
            ):
                continue
            intents.append((pool, keys))
        return intents

    def _sizing(
        self, pool: PoolName, keys: list[str]
    ) -> tuple[int, list[PoolTransfer]]:
        """(KV tokens, keys-only aux transfers) an intent stages, for the
        oversize and budget gates."""
        if pool == PoolName.KV:
            return len(keys) * self._cache.page_size, []
        return 0, [PoolTransfer(name=pool, keys=list(keys))]

    def _finish_inflight(self, node_id: NodeId, pool: PoolName) -> None:
        pools = self.inflight_backup_pools.get(node_id)
        if pools is None:
            return
        pools.discard(pool)
        if not pools:
            del self.inflight_backup_pools[node_id]

    @staticmethod
    def _queued_span_key(intent: _UnifiedBackupIntent) -> tuple[NodeId, int]:
        snapshot = intent.snapshot
        return snapshot.node_id, len(snapshot.key)

    def _retain_queued_span(self, intent: _UnifiedBackupIntent) -> None:
        span = self._queued_span_key(intent)
        refs = self._queued_span_refs.get(span, 0)
        if refs == 0:
            self.write_backlog_tokens_ += span[1]
        self._queued_span_refs[span] = refs + 1

    def _release_queued_span(self, intent: _UnifiedBackupIntent) -> None:
        span = self._queued_span_key(intent)
        refs = self._queued_span_refs[span]
        if refs == 1:
            del self._queued_span_refs[span]
            self.write_backlog_tokens_ -= span[1]
        else:
            self._queued_span_refs[span] = refs - 1

    def begin_insert_walk(self) -> None:
        """Admit each node once per insert walk, even if the walk's backups repeat it."""
        self._walk_admitted = set()

    def end_insert_walk(self) -> None:
        self._walk_admitted = None

    def enqueue_backup_intent(self, node_id: NodeId) -> None:
        """Queue one intent per pool with something to write; rejected intents
        are counted and the node re-triggers on a later hit."""
        if not self._cache.enable_storage:
            return
        if _MSFP_L3_EXCL_NOFENCE and not self._msfp_excl_evicting:
            # v1.2 fence guard: an insert-time admission marks the node young.
            young = self._msfp_excl_young
            now = _msfp_time.monotonic()
            young[node_id] = now
            young.move_to_end(node_id)
            while young:
                first = next(iter(young.values()))
                if now - first < _MSFP_L3_EXCL_FENCE_AGE_S and len(young) < 200000:
                    break
                young.popitem(last=False)
        admitted = self._walk_admitted
        if admitted is not None:
            if node_id in admitted:
                return
            admitted.add(node_id)
        snapshot = self._cache.tree_core.snapshot_buffer_backup(
            node_id, self._cache.hicache_storage_pass_prefix_keys
        )
        if snapshot is None:
            return
        if _MSFP_L3RES_CHAINLOG:
            self._msfp_chainlog(snapshot)
        intents = self._write_intents(snapshot)
        if not intents:
            return
        pending = self.inflight_backup_pools.get(node_id, set())
        parent_covered = self._backup_parent_covered(
            BufferBackupState(
                parent_node_id=snapshot.parent_node_id,
                parent_is_root=snapshot.parent_is_root,
                parent_last_hash=snapshot.parent_last_hash,
            ),
            node_id,
        )
        page_size = self._cache.page_size
        span = (snapshot.node_id, len(snapshot.key))
        for pool, keys in intents:
            if pool in pending:
                continue
            if _MSFP_L3_EXCL and pool == PoolName.KV and not self._msfp_excl_evicting:
                # Exclusive: Full KV is written at device eviction only.
                continue
            intent_tokens = len(keys) * page_size
            if (
                span not in self._queued_span_refs
                and self.write_backlog_tokens_ >= self.write_backlog_cap
            ):
                # The cap sits at 2x the intrinsic live-backlog ceiling (see
                # init_hicache), so reaching it means leaked accounting or a
                # broken stale sweep — a bug, not load.
                self._backlog_cap_hits += 1
                if self._backlog_cap_hits <= 3 or self._backlog_cap_hits % 1000 == 0:
                    logger.error(
                        "HiCache write backlog cap hit (occurrence %d): "
                        "backlog=%d cap=%d queue=%d. Live backlog is bounded "
                        "by the device pool span, so this indicates a "
                        "stale-sweep or accounting leak.",
                        self._backlog_cap_hits,
                        self.write_backlog_tokens_,
                        self.write_backlog_cap,
                        len(self.pending_write_queue),
                    )
                self._log_backup_dropped(intent_tokens)
                continue
            # A span larger than the pool's whole staging capacity can never
            # stage; admitting it would wedge the head-of-line queue forever.
            if not parent_covered or self._backup_oversize(*self._sizing(pool, keys)):
                self._log_backup_dropped(intent_tokens)
                continue
            intent = _UnifiedBackupIntent(snapshot=snapshot, pool=pool, keys=list(keys))
            self.pending_write_queue.append(intent)
            self.inflight_backup_pools.setdefault(node_id, set()).add(pool)
            self._retain_queued_span(intent)

    def _backup_oversize(self, kv_tokens: int, aux_xfers: list[PoolTransfer]) -> bool:
        """True if any pool's staging need exceeds that pool's write-usable
        capacity (total for KV, total minus the loads-priority margin for aux
        pools — matching ``_aux_budget_blocked``'s admission ceiling): such an
        intent could never stage and would wedge the FIFO head. Aux pools
        staged through the anchor's host pool count against the KV total."""
        cc = self._cache.cache_controller
        shared_requests = self._shared_host_requests(kv_tokens, aux_xfers)
        if shared_requests is not None:
            pool_tokens = cc.mem_pool_host.size
            max_write_units = pool_tokens - pool_tokens // 10
            if self._host_request_units(kv_tokens, aux_xfers) > max_write_units:
                return True
            return not self._shared_backup_fits(shared_requests, empty=True)
        anchor_pool = cc.mem_pool_host.anchor_entry.host_pool
        anchor_need = kv_tokens
        for t in aux_xfers:
            entry = cc.mem_pool_host.entry_map.get(t.name)
            if entry is None:
                continue
            need = len(t.keys) * entry.host_pool.page_size
            if entry.host_pool is anchor_pool:
                anchor_need += need
            elif need > entry.host_pool.size - self._aux_loads_margin(
                t.name, entry.host_pool
            ):
                return True
        return anchor_need > cc.mem_pool_host.size

    def _aux_loads_margin(self, pool_name, host_pool) -> int:
        """Aux-pool tokens reserved for loads: at least one trailing window
        (prepare_prefetch allocates its window here and a failed alloc
        forfeits the whole prefetch), plus a 10% burst absorber mirroring
        live_cap."""
        window_pages = next(
            (
                component.full_window_pages
                for component in self._swa_components()
                if component.pool_name == pool_name
            ),
            0,
        )
        return max(window_pages * host_pool.page_size, host_pool.size // 10)

    def _validate_backup_intent(
        self, intent: _UnifiedBackupIntent
    ) -> Optional[BufferBackupState]:
        # Arena-lookup failure = deleted, key-length mismatch vs the snapshot
        # = split, a None FULL device value = evicted.
        snapshot = intent.snapshot
        return self._cache.tree_core.validate_buffer_backup(
            snapshot.node_id, len(snapshot.key)
        )

    def _split_pieces(
        self, snapshot: BufferBackupSnapshot
    ) -> Optional[list[BufferBackupSnapshot]]:
        """Resolve a split span, parents first, or return None if it is gone.

        The original node retains the tail; its ancestors must cover exactly
        the admitted span and end at the original parent.
        """
        tree_core = self._cache.tree_core
        pass_prefix_keys = self._cache.hicache_storage_pass_prefix_keys
        pieces: list[BufferBackupSnapshot] = []
        node_id, remaining = snapshot.node_id, len(snapshot.key)
        while remaining > 0:
            piece = tree_core.snapshot_buffer_backup(node_id, pass_prefix_keys)
            if piece is None or len(piece.key) > remaining:
                return None
            pieces.append(piece)
            remaining -= len(piece.key)
            node_id = piece.parent_node_id
        if node_id != snapshot.parent_node_id:
            return None
        pieces.reverse()
        return pieces

    def _refresh_pending_backup_intents(self) -> dict[NodeId, BufferBackupState]:
        """Drop dead spans and replace split intents in FIFO order.

        The earliest intent for each (node, pool) wins, including split pieces.
        """
        if not self.pending_write_queue:
            return {}
        page_size = self._cache.page_size
        queued = {(i.snapshot.node_id, i.pool) for i in self.pending_write_queue}
        survivors: dict[tuple[NodeId, PoolName], _UnifiedBackupIntent] = {}
        states: dict[NodeId, BufferBackupState] = {}
        swept_tokens = 0
        for intent in self.pending_write_queue:
            snapshot = intent.snapshot
            key = (snapshot.node_id, intent.pool)
            if key in survivors:
                # The replacement retains this intent's inflight ownership.
                self._release_queued_span(intent)
                continue
            state = self._validate_backup_intent(intent)
            if state is not None:
                survivors[key] = intent
                states[snapshot.node_id] = state
                continue
            self._finish_inflight(snapshot.node_id, intent.pool)
            self._release_queued_span(intent)
            pieces = self._split_pieces(snapshot)
            if pieces is None:
                swept_tokens += len(intent.keys) * page_size
                continue
            for piece in pieces:
                key = (piece.node_id, intent.pool)
                if key in survivors:
                    continue
                if (
                    intent.pool in self.inflight_backup_pools.get(piece.node_id, ())
                    and key not in queued
                ):
                    continue  # staged or awaiting its storage ack
                keys = dict(self._write_intents(piece)).get(intent.pool)
                if not keys:
                    continue  # covered since admission
                repaired = _UnifiedBackupIntent(
                    snapshot=piece, pool=intent.pool, keys=list(keys)
                )
                survivors[key] = repaired
                states[piece.node_id] = BufferBackupState(
                    parent_node_id=piece.parent_node_id,
                    parent_is_root=piece.parent_is_root,
                    parent_last_hash=piece.parent_last_hash,
                )
                self.inflight_backup_pools.setdefault(piece.node_id, set()).add(
                    intent.pool
                )
                self._retain_queued_span(repaired)
        self.pending_write_queue = deque(survivors.values())
        self._log_backup_dropped(swept_tokens)
        return states

    def msfp_excl_stage(self, node_id: NodeId) -> int:
        """kvpool-excl: admit and stage ``node_id``'s Full KV (plus its KV
        sidecars, e.g. the draft pools) ahead of its device eviction.

        Returns >0 (KV intents staged), 0 (storage off, or the victim's KV could
        not be staged and was dropped), or -1 (already covered in L3: nothing to
        write). The caller drains the D2H (blocking) on every rank before the
        device pages are freed. An intent that could not stage is removed here,
        before the eviction frees its source pages, so no later flush can copy
        reused slots under this node's keys."""
        if not self._cache.enable_storage:
            return 0
        if _msfp_atr.DEDUP:
            try:
                _msfp_atr.on_victim(self, node_id)
            except Exception as e:  # never break the eviction path
                logger.warning("msfp kvpool-atrium victim hook failed: %r", e)
        st = self._msfp_excl_stats
        if st is None:
            st = self._msfp_excl_stats = [0, 0, 0, 0, 0.0, _msfp_time.monotonic(), 0]
        st[3] += 1
        n0 = len(self.pending_write_queue)
        rw = self._msfp_rw
        force = False
        if _MSFP_L3_REWRITE:
            force = self._msfp_rw_room()
            if not force:
                rw[3] += 1
        # kvpool-l3res: the force spans admission and the victim's flush (the
        # launch re-checks coverage and would retire a believed-stored KV intent).
        self._msfp_rw_force = force
        self._msfp_rw_believed = False
        try:
            self._msfp_excl_evicting = True
            try:
                self.enqueue_backup_intent(node_id)
            finally:
                self._msfp_excl_evicting = False
            believed = force and self._msfp_rw_believed
            mine = [
                it for it in list(self.pending_write_queue)[n0:]
                if it.pool == PoolName.KV and it.snapshot.node_id == node_id
            ]
            if not mine:
                st[1] += 1
                if force:
                    rw[4] += 1
                return -1
            page_size = self._cache.page_size
            if _MSFP_L3_EXCL_NOFENCE:
                self._msfp_excl_flush_victim(node_id)
            else:
                self.flush_pending_writes()
        finally:
            self._msfp_rw_force = False
        # flush may rebuild the deque (stale sweep): read it again.
        mine_ids = {id(it) for it in mine}
        leftover = [it for it in self.pending_write_queue if id(it) in mine_ids]
        if leftover:
            left_ids = {id(it) for it in leftover}
            self.pending_write_queue = deque(
                it for it in self.pending_write_queue if id(it) not in left_ids
            )
            for it in leftover:
                self._finish_inflight(it.snapshot.node_id, it.pool)
                self._release_queued_span(it)
            if believed:
                # kvpool-l3res: a rewrite that could not stage is still a covered
                # victim (its L3 copy is believed stored): the caller touches it.
                rw[2] += 1
                st[1] += 1
                self._msfp_rw_release(node_id)
                return -2
            st[2] += 1
            self._log_backup_dropped(sum(len(it.keys) for it in leftover) * page_size)
            return 0
        tokens = sum(len(it.keys) for it in mine) * page_size
        if believed:
            if not any(
                entry.intent.pool == PoolName.KV
                and entry.intent.snapshot.node_id == node_id
                for entry in self.ongoing_write_through.values()
            ):
                # Retired at launch (became in flight elsewhere): a covered victim.
                rw[4] += 1
                st[1] += 1
                self._msfp_rw_release(node_id)
                return -2
            rw[0] += 1
            rw[1] += tokens
            self._msfp_rw_tag(mine)
        else:
            st[0] += 1
            st[6] += tokens
            if force:
                rw[5] += 1
        if _MSFP_L3_EXCL_ASYNC:
            self._msfp_excl_release_async(node_id)
        return len(mine)

    def _msfp_rw_release(self, node_id: NodeId) -> None:
        """kvpool-l3res: a victim's window intents the flush staged (its KV did
        not) are unlocked and fenced like a staged victim's under ASYNC."""
        if _MSFP_L3_EXCL_ASYNC and self.msfp_excl_victim_ack_ids(node_id):
            self._msfp_excl_release_async(node_id)

    def _msfp_rw_tag(self, intents) -> None:
        """kvpool-l3res: name the rewritten KV pages to the backend's set-path
        counters (alive vs re-put split). Measurement only."""
        cc = self._cache.cache_controller
        b = getattr(cc, "storage_backend", None)
        for _ in range(3):
            if b is None or hasattr(b, "msfp_rw_tag"):
                break
            b = getattr(b, "_backend", None)
        if b is not None and hasattr(b, "msfp_rw_tag"):
            for it in intents:
                b.msfp_rw_tag(it.keys)

    def msfp_excl_victim_ack_ids(self, node_id: NodeId) -> set:
        """Ack ids of every staged entry whose source is ``node_id`` (any pool)."""
        return {
            ack_id
            for ack_id, entry in self.ongoing_write_through.items()
            if entry.intent.snapshot.node_id == node_id
        }

    def _msfp_excl_flush_victim(self, node_id: NodeId) -> None:
        """v1.2: stage only ``node_id``'s queued intents (every pool) and submit
        their D2H on the dedicated victim stream (v1.4: staged on the scheduler
        stream, the copy ordered after it), without the forward-stream
        fence unless the victim is young (admitted at insert within the guard).
        Other nodes' intents keep their FIFO place for the normal fenced flush."""
        c = self._msfp_excl_v12
        q = self.pending_write_queue
        mine = deque(it for it in q if it.snapshot.node_id == node_id)
        others = [it for it in q if it.snapshot.node_id != node_id]
        t_young = self._msfp_excl_young.get(node_id)
        fence = (
            t_young is not None
            and _msfp_time.monotonic() - t_young < _MSFP_L3_EXCL_FENCE_AGE_S
        )
        c[1 if fence else 0] += 1
        stream = self._msfp_excl_stream
        if stream is None:
            # Lower is higher priority; out-of-range maps to the highest.
            stream = self._msfp_excl_stream = torch.cuda.Stream(priority=-16)
        cc = self._cache.cache_controller
        self.pending_write_queue = mine
        try:
            if _MSFP_L3_EXCL_SCHED_STAGE:
                # v1.4: stage on the scheduler stream; only the copies go to the victim stream.
                self.flush_pending_writes(
                    _msfp_submit=lambda: _msfp_excl_start_writing(cc, stream, fence)
                )
            else:
                with torch.cuda.stream(stream):
                    self.flush_pending_writes(
                        _msfp_submit=lambda: _msfp_excl_start_writing(cc, stream, fence)
                    )
        finally:
            # Unstaged victim intents (and any split pieces) go back behind the rest.
            self.pending_write_queue = deque(others + list(self.pending_write_queue))

    def _msfp_excl_release_async(self, node_id: NodeId) -> None:
        """v1.1: unlock the staged victim now (its eviction follows at once) and
        order the forward stream after the D2H, instead of a host-side drain.
        ``finish_backup_ack`` skips the dec for an entry whose lock_params is
        None.

        v1.3 fix (KVPOOL-6): unlock every entry whose source is the victim, not
        only its KV intents. The flush in msfp_excl_stage also stages the
        victim's own SWA / window intents (queued at insert behind staging
        back-pressure, or admitted at eviction); v1.1 left those locked, so the
        tree core found a locked node in the walk ("node N is not a D-leaf").
        The victim's copies are the newest on their stream (all of v1.1's on
        the one D2H stream; v1.2's on the victim stream), so the newest ack's
        finish event covers them."""
        cache = self._cache
        cc = cache.cache_controller
        c = self._msfp_excl_v12
        if not _MSFP_L3_EXCL_NOFENCE:
            cc.start_writing()
        vids = self.msfp_excl_victim_ack_ids(node_id)
        for ack_id in vids:
            entry = self.ongoing_write_through[ack_id]
            if entry.lock_params is not None:
                cache.dec_lock_ref(node_id, entry.lock_params)
                entry.lock_params = None
                if entry.intent.pool != PoolName.KV:
                    c[2] += 1
        ev = None
        for ack in reversed(cc.ack_write_queue):
            if vids.intersection(ack.node_ids):
                ev = ack.finish_event
                break
        if ev is None and cc.ack_write_queue:
            ev = cc.ack_write_queue[-1].finish_event
        fence = cc.write_fence_stream
        if ev is not None:
            if fence is not None:
                fence.wait_event(ev)
            else:
                torch.cuda.current_stream().wait_event(ev)

    def msfp_excl_log(self, drain_s: float) -> None:
        st = self._msfp_excl_stats
        if st is None:
            return
        st[4] += drain_s
        mx = getattr(self, "_msfp_excl_max_s", 0.0)
        if drain_s > mx:
            self._msfp_excl_max_s = mx = drain_s
        now = _msfp_time.monotonic()
        if now - st[5] >= _MSFP_SWA_PRUNE_LOG_S:
            st[5] = now
            c = self._msfp_excl_v12
            logger.info(
                "msfp kvpool-excl evict-write: staged_victims=%d staged_tokens=%d "
                "covered_victims=%d unstaged_victims=%d calls=%d drain_s=%.3f "
                "nofence=%d young_fenced=%d async_aux_unlocked=%d async_fallback=%d "
                "wintouch_pages=%d covered_touch_pages=%d max_call_ms=%.1f",
                st[0], st[6], st[1], st[2], st[3], st[4],
                c[0], c[1], c[2], c[3], c[4], c[5], mx * 1e3,
            )
            self._msfp_excl_max_s = 0.0
            if _MSFP_L3_REWRITE:
                r = self._msfp_rw
                logger.info(
                    "msfp kvpool-l3res evict: rw_victims=%d rw_tokens=%d rw_unstaged=%d "
                    "reserve_skips=%d inflight_covered=%d fresh_victims=%d",
                    r[0], r[1], r[2], r[3], r[4], r[5],
                )

    def flush_pending_writes(self, _msfp_submit=None) -> None:
        """Stage admitted intents, then submit their D2H as one operation.

        Preparation must not allocate or free L1 KV slots: it only allocates
        host staging, and buffer-mode evict_host is a no-op. Flush before
        returning to scheduler admission, where L1 slots can be reused.
        Each staged source stays locked until its D2H ack.
        """
        if not self.pending_write_queue:
            return
        cc = self._cache.cache_controller
        states = self._refresh_pending_backup_intents()
        # Loads have priority (writes are deferrable): the write window is
        # the pool minus prefetch occupancy minus a 10% margin, floored at
        # the configured fraction.
        pool_tokens = cc.mem_pool_host.size
        live_cap = max(
            int(HICACHE_WRITE_STAGING_POOL_FRACTION * pool_tokens),
            pool_tokens - cc.prefetch_tokens_occupied - pool_tokens // 10,
        )
        while self.pending_write_queue:
            intent = self.pending_write_queue[0]
            snapshot = intent.snapshot
            node_id = snapshot.node_id
            state = states[node_id]
            intent_tokens = len(intent.keys) * self._cache.page_size
            if not self._backup_parent_covered(state, node_id):
                # Cascade a dropped parent down the chain rather than creating
                # a permanent storage hole.
                self._drop_queue_head(intent_tokens, dropped=True)
                continue
            if (
                self.write_staged_tokens_ >= live_cap
                and self._host_request_units(*self._sizing(intent.pool, intent.keys))
                > 0
            ):
                # Wait for current copies to free staging before rebuilding the head.
                break
            launch = self._launch_transfers(intent)
            # The pool may have become covered since admission (an earlier
            # launch this round, a sibling's ack): nothing left to write
            # retires the intent, not a drop.
            if launch is None or all(
                self._pool_covered(pool, keys) for pool, keys in launch[1].items()
            ):
                self._drop_queue_head(intent_tokens, dropped=False)
                continue
            device_value, keys_by_pool, transfers = launch
            sizing_xfers = [t for t in transfers if t.indices_from_pool is None]
            kv_tokens = len(device_value)
            if self._backup_oversize(kv_tokens, sizing_xfers):
                # A permanently unstageable head must not block the queue.
                self._drop_queue_head(intent_tokens, dropped=True)
                continue
            shared_domain = self._shared_host_domain()
            staging_at_limit = (
                self.write_staged_tokens_
                + self._host_request_units(kv_tokens, sizing_xfers)
                > live_cap
                if shared_domain is not None
                else self.write_staged_tokens_ >= live_cap
                and self._host_request_units(kv_tokens, sizing_xfers) > 0
            )
            if staging_at_limit:
                # Yield to live fetch demand; retry next round.
                break
            if self._aux_budget_blocked(kv_tokens, sizing_xfers):
                # An aux pool lacks staging headroom: yield at the gate
                # instead of failing the alloc inside cc.write; acks free
                # aux staging, retry next round.
                break
            if not self._stage_backup_intent(
                intent, device_value, transfers, keys_by_pool
            ):
                # Pool full of in-flight staging and nothing reclaimable
                # (the tree never holds host values in buffer mode):
                # defer, head-of-line; pending acks will free slots.
                break
            self.pending_write_queue.popleft()

        # Submit earlier successes even if a later intent ran out of staging.
        # Do not leave prepared copies deferred across scheduler admission.
        if _msfp_submit is None:
            cc.start_writing()
        else:  # kvpool-excl v1.2: one victim's copy on its own stream
            _msfp_submit()

    def _drop_queue_head(self, intent_tokens: int, *, dropped: bool) -> None:
        """Retire the FIFO head without a D2H launch; ``dropped`` feeds the
        dropped-tokens metric (a pool with nothing left to write is not a
        drop)."""
        intent = self.pending_write_queue.popleft()
        self._finish_inflight(intent.snapshot.node_id, intent.pool)
        self._release_queued_span(intent)
        if dropped:
            self._log_backup_dropped(intent_tokens)

    def _build_backup_transfers(
        self, node_id: NodeId, *, kv_only: bool = False
    ) -> tuple[
        torch.Tensor, dict[ComponentType, list[PoolTransfer]], Optional[list[str]]
    ]:
        """The node's D2H spec. A FULL backup KV transfer
        replaces the KV rows (its keys name their pages); its other transfers
        ride as aux pools. A KV intent skips the other components' transfers."""
        tree_core = self._cache.tree_core
        if kv_only:
            device_value = tree_core.get_component_device_value(
                node_id, ComponentType.FULL
            )
            comp_xfers = {}
        else:
            device_value, comp_xfers = tree_core.build_backup_spec(node_id)
        full_xfers = self._full_backup_transfers(node_id)
        kv_keys = None
        aux: list[PoolTransfer] = []
        for transfer in full_xfers or ():
            if transfer.name == PoolName.KV:
                device_value = (
                    transfer.device_indices
                    if transfer.device_indices is not None
                    else device_value[:0]
                )
                kv_keys = list(transfer.keys or ())
            else:
                aux.append(transfer)
        if aux:
            comp_xfers[ComponentType.FULL] = aux
        return device_value, comp_xfers, kv_keys

    def _full_backup_transfers(self, node_id: NodeId) -> Optional[list[PoolTransfer]]:
        """Return FULL transfers that replace KV rows or add auxiliary pools."""
        return self._cache.tree_core.build_hicache_transfers(
            ComponentType.FULL, node_id, CacheTransferPhase.BACKUP_HOST
        )

    def _launch_transfers(
        self, intent: _UnifiedBackupIntent
    ) -> Optional[tuple[torch.Tensor, dict[PoolName, list[str]], list[PoolTransfer]]]:
        """(KV rows, keys per written pool, transfers to stage) of one intent,
        off the node's fresh spec; None when nothing is left to write."""
        snapshot = intent.snapshot
        hash_values = snapshot.hash_values
        device_value, comp_xfers, kv_keys = self._build_backup_transfers(
            snapshot.node_id, kv_only=intent.pool == PoolName.KV
        )
        transfers: list[PoolTransfer] = []
        if intent.pool == PoolName.KV:
            keys = hash_values if kv_keys is None else kv_keys
            if not keys or len(device_value) == 0:
                return None
            comp_xfers = {}
        else:
            device_value = device_value[:0]
            keys = []
            for ct, xfers in comp_xfers.items():
                kept = []
                for transfer in xfers:
                    if transfer.name != intent.pool or transfer.indices_from_pool:
                        continue
                    t_keys = self._transfer_keys(transfer, hash_values)
                    if not t_keys:
                        continue
                    t_keys = self._trim_swa_backup_transfer(transfer, t_keys)
                    if transfer.keys is None:
                        transfer.keys = t_keys
                        transfer.hit_policy = PoolHitPolicy.TRAILING_PAGES
                    kept.append(transfer)
                    keys.extend(t_keys)
                if kept:
                    transfers.extend(kept)
                    comp_xfers[ct] = kept
            if not transfers:
                return None
            comp_xfers = {ct: xfers for ct, xfers in comp_xfers.items() if xfers}
        keys_by_pool = {intent.pool: list(keys)}
        # Sidecars ride their source pool's slots and D2H operation; they
        # allocate no staging of their own.
        for sidecar in self._cache._build_backup_sidecar(device_value, comp_xfers):
            if sidecar.indices_from_pool != intent.pool:
                continue
            sidecar.keys = list(keys)
            keys_by_pool[sidecar.name] = list(keys)
            transfers.append(sidecar)
        return device_value, keys_by_pool, transfers

    def _stage_backup_intent(
        self,
        intent: _UnifiedBackupIntent,
        device_value: torch.Tensor,
        transfers: list[PoolTransfer],
        keys_by_pool: dict[PoolName, list[str]],
    ) -> bool:
        """Allocate host staging and pin one admitted intent's source.

        The caller removes successful intents from pending_write_queue and
        submits them together before returning. Return False when staging
        cannot be allocated.
        """
        cache = self._cache
        cc = cache.cache_controller
        snapshot = intent.snapshot
        # One ack id per write: a node may have several pools in flight.
        self._backup_ack_seq += 1
        ack_id = -(1 << 40) - self._backup_ack_seq
        shard_kwargs = {}
        if self._kv_shard_host_pool() is not None:
            # Logical-page KV sharding: staging slots take the node's page owners.
            shard_kwargs["start_owner"] = cache.tree_core.rotation_phase_of(
                snapshot.node_id
            )
        host_indices = cc.write(
            device_value,
            node_id=ack_id,
            extra_pools=transfers or None,
            flush=False,
            **shard_kwargs,
        )
        if host_indices is None:
            self._backup_ack_seq -= 1
            return False
        beliefs = cache.storage_existence_cache
        for pool, keys in keys_by_pool.items():
            beliefs.pool(pool).track_inflight(keys)
        # NOTE: no commit_backup — the node must never appear
        # host-resident in buffer mode; staging slots live in the entry.
        lock_params = cache.inc_lock_ref(snapshot.node_id).to_dec_params()
        occupied_units = self.host_allocation_units(host_indices, transfers)
        self.ongoing_write_through[ack_id] = _UnifiedBufferBackupEntry(
            intent=intent,
            host_indices=host_indices,
            aux_xfers=transfers,
            lock_params=lock_params,
            occupied_units=occupied_units,
            keys_by_pool=keys_by_pool,
            # Trailing-window writes (SWA, Mamba) skip identities: the writes that make
            # a page ready, KV or an all-pages pool beside a logical KV, carry them.
            kv_event_metadata=(
                cache.storage_kv_event_metadata(snapshot.node_id)
                if cache.builds_storage_kv_event_metadata
                and (
                    intent.pool == PoolName.KV
                    or any(
                        t.hit_policy != PoolHitPolicy.TRAILING_PAGES for t in transfers
                    )
                )
                else None
            ),
        )
        self.write_staged_tokens_ += occupied_units
        self._release_queued_span(intent)
        return True

    def _aux_budget_blocked(self, kv_tokens: int, aux: list[PoolTransfer]) -> bool:
        """True when an aux pool cannot stage this intent right now (free
        minus the loads-priority margin falls short of the need): defer at
        the gate instead of failing the alloc inside cc.write and blocking
        pure-KV intents behind an unallocatable head. The margin enforces
        loads-have-priority on aux pools the way live_cap does on the KV
        pool; avail already reflects prefetch-held slots, so no occupancy
        subtraction here. Aux pools staged through the anchor's host pool
        are gated by live_cap and the allocation itself."""
        cc = self._cache.cache_controller
        shared_requests = self._shared_host_requests(kv_tokens, aux)
        if shared_requests is not None:
            return not self._shared_backup_fits(shared_requests)
        anchor_pool = cc.mem_pool_host.anchor_entry.host_pool
        for t in aux:
            entry = cc.mem_pool_host.entry_map.get(t.name)
            if entry is None or entry.host_pool is anchor_pool:
                continue
            need = len(t.keys) * entry.host_pool.page_size
            headroom = entry.host_pool.available_size() - self._aux_loads_margin(
                t.name, entry.host_pool
            )
            if need > headroom:
                return True
        return False

    def finish_backup_ack(self, ack_id: int) -> None:
        """D2H confirmed: drop the device lock and enqueue the storage write
        (which reads from the staging copy, so device eviction may proceed)."""
        entry = self.ongoing_write_through.pop(ack_id)
        intent = entry.intent
        snapshot = intent.snapshot
        if entry.lock_params is not None:  # None: kvpool-excl v1.1 unlocked it at stage
            self._cache.dec_lock_ref(snapshot.node_id, entry.lock_params)

        storage_xfers = self._storage_transfers(entry.aux_xfers)
        # Another pool's write carries no KV pages; its keys ride the transfer.
        hash_value = (
            list(entry.keys_by_pool[PoolName.KV]) if intent.pool == PoolName.KV else []
        )
        prefix_keys = snapshot.prefix_keys
        if intent.pool in {c.pool_name for c in self._swa_components()}:
            keys = entry.keys_by_pool[intent.pool]
            skipped_pages = len(snapshot.hash_values) - len(keys)
            if skipped_pages > 0:
                # A pool-only suffix starts after the omitted node pages.
                prefix_keys = self._cache.cache_controller.extend_storage_prefix(
                    prefix_keys, snapshot.hash_values[:skipped_pages]
                )
        # Passed only when present, keeping every other call shape.
        event_kwargs = {}
        if entry.kv_event_metadata is not None:
            event_kwargs["kv_event_metadata"] = entry.kv_event_metadata
        operation_id = self._cache.cache_controller.write_storage(
            entry.host_indices,
            snapshot.key.token_ids,
            hash_value,
            prefix_keys,
            extra_pools=storage_xfers or None,
            **event_kwargs,
        )
        self.ongoing_backup[operation_id] = entry

    @staticmethod
    def _storage_transfers(staged: list[PoolTransfer]) -> list[PoolTransfer]:
        """One storage transfer per pool: a pool staged in several transfers
        becomes one contiguous key span over their slots; a derived sidecar
        writes its source's key span over the source's slots."""
        merged: dict[PoolName, PoolTransfer] = {}
        for transfer in staged:
            if transfer.indices_from_pool is not None:
                merged[transfer.name] = PoolTransfer(
                    name=transfer.name,
                    keys=list(transfer.keys),
                    hit_policy=transfer.hit_policy,
                    indices_from_pool=transfer.indices_from_pool,
                )
                continue
            earlier = merged.get(transfer.name)
            if earlier is None:
                merged[transfer.name] = PoolTransfer(
                    name=transfer.name,
                    host_indices=transfer.host_indices,
                    keys=list(transfer.keys),
                    hit_policy=transfer.hit_policy,
                )
                continue
            earlier.keys.extend(transfer.keys)
            earlier.host_indices = torch.cat(
                [earlier.host_indices, transfer.host_indices]
            )
        return list(merged.values())

    def _msfp_swa_prune(self, entry, written_pages, beliefs) -> None:
        """Lever (b): record the SWA window each chain end holds in L3; on a new
        window, delete the window two generations up (minus pages still inside
        the two newest windows). Rank-deterministic: every rank sees the same
        acks and deletes its own rank-suffixed keys."""
        intent = entry.intent
        pool = intent.pool
        comps = {c.pool_name: c for c in self._swa_components()}
        comp = comps.get(pool)
        if comp is None:
            return
        snap = intent.snapshot
        written = entry.keys_by_pool.get(pool) or []
        if written_pages is not None:
            written = written[:written_pages]
        if not written or not snap.hash_values:
            return
        page = self._cache.page_size
        win = -(-int(comp.sliding_window_size) // page) + 1
        rec = getattr(self, "_msfp_swa_rec", None)
        if rec is None:
            rec = self._msfp_swa_rec = _MsfpOrderedDict()
            self._msfp_swa_stats = [0, 0, 0, _msfp_time.monotonic(), 0]
        st = self._msfp_swa_stats
        parent_key = (pool, snap.parent_last_hash) if snap.parent_last_hash else None
        parent = rec.get(parent_key) if parent_key is not None else None
        parent_pages = parent[0] if parent is not None else []
        # Window ending at this node's end, over pages known to be in L3.
        known = set(written)
        known.update(parent_pages)
        path_tail = list(parent_pages) + list(snap.hash_values)
        window = [h for h in path_tail[-win:] if h in known]
        mine = list(dict.fromkeys(list(written) + window))
        end_key = (pool, snap.hash_values[-1])
        rec[end_key] = (mine, parent_key)
        rec.move_to_end(end_key)
        st[0] += 1
        dead = []
        gc_done = False
        if _MSFP_L3_WINGC > 0:
            gc_done = self._msfp_wingc(pool, snap, end_key, mine, rec, dead)
        if not gc_done and parent is not None and parent[1] is not None:
            grand = rec.pop(parent[1], None)
            if grand is not None:
                keep = set(window)
                keep.update(parent_pages)
                dead = [h for h in grand[0] if h not in keep]
                # the grandparent's own parent link is dropped with it
        while len(rec) > _MSFP_SWA_PRUNE_MAX:
            rec.popitem(last=False)
            st[2] += 1
        if dead:
            backend = getattr(self._cache.cache_controller, "storage_backend", None)
            for _ in range(3):
                if backend is None or hasattr(backend, "msfp_remove_pool_pages"):
                    break
                backend = getattr(backend, "_backend", None)
            remover = getattr(backend, "msfp_remove_pool_pages", None)
            if remover is not None:
                beliefs.pool(pool).invalidate_beyond(dead, 0)
                remover(pool, dead)
                st[1] += len(dead)
                if _MSFP_SWA_PRUNE_NOREWRITE:
                    pr = getattr(self, "_msfp_swa_pruned", None)
                    if pr is None:
                        pr = self._msfp_swa_pruned = _MsfpOrderedDict()
                    for h in dead:
                        pr[(pool, h)] = None
                    while len(pr) > _MSFP_SWA_PRUNED_MAX:
                        pr.popitem(last=False)
        now = _msfp_time.monotonic()
        if now - st[3] >= _MSFP_SWA_PRUNE_LOG_S:
            st[3] = now
            logger.info(
                "msfp kvpool-cap swa prune: windows=%d pages_removed=%d rec=%d rec_dropped=%d win_pages=%d norewrite_hits=%d pruned_set=%d",
                st[0], st[1], len(rec), st[2], win, st[4] if len(st) > 4 else 0,
                len(getattr(self, "_msfp_swa_pruned", None) or ()),
            )
            g = getattr(self, "_msfp_wingc_stats", None)
            if g is not None:
                logger.info(
                    "msfp kvpool-l3res wingc: k=%d calls=%d fallback=%d windows_found=%d windows_dropped=%d "
                    "pages_dead=%d scan_pages=%d max_ms=%.2f total_ms=%.1f fork_kept=%d",
                    _MSFP_L3_WINGC, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8],
                )

    def _msfp_wingc(self, pool, snap, end_key, mine, rec, dead) -> bool:
        """kvpool-l3res v1.3 window GC: keep the newest SGLANG_MSFP_L3_WINGC windows on
        this node's root-to-node path; append the other windows' pages (minus pages in
        kept windows) to ``dead`` and drop their records. False = node gone (caller
        falls back to the stock prune)."""
        g = getattr(self, "_msfp_wingc_stats", None)
        if g is None:
            # calls, fallback, windows_found, windows_dropped, pages_dead, scan_pages, max_ms, total_ms, fork_kept
            g = self._msfp_wingc_stats = [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0]
        t0 = _msfp_time.perf_counter()
        g[0] += 1
        try:
            anc = self._cache.tree_core.get_prefix_hash_values(snap.node_id)
        except Exception:  # node evicted / split away before the ack
            g[1] += 1
            return False
        found = []
        n = 0
        for h in reversed(anc):  # nearest ancestor first
            n += 1
            if n > _MSFP_L3_WINGC_SCAN:
                break
            k = (pool, h)
            if k != end_key and k in rec:
                found.append(k)
        g[2] += len(found)
        g[5] += n
        keepn = _MSFP_L3_WINGC - 1
        # Fork guard: a window kept by a live window on another branch (it is within
        # that branch's newest K) stays; keepers[k] = end keys that kept window k.
        keepers = getattr(self, "_msfp_wingc_keepers", None)
        if keepers is None:
            keepers = self._msfp_wingc_keepers = {}
        for k in found[:keepn]:
            keepers.setdefault(k, set()).add(end_key)
        drop = found[keepn:]
        if drop:
            on_path = set(found)
            on_path.add(end_key)
            keep = set(mine)
            for k in found[:keepn]:
                keep.update(rec[k][0])
            gone = []
            for k in drop:
                others = keepers.get(k)
                if others and any(x in rec and x not in on_path for x in others):
                    keep.update(rec[k][0])
                    g[8] += 1
                    continue
                gone.append(k)
            seen = set()
            for k in gone:
                keepers.pop(k, None)
                for h in rec.pop(k)[0]:
                    if h not in keep and h not in seen:
                        seen.add(h)
                        dead.append(h)
            g[3] += len(gone)
            g[4] += len(seen)
        if len(keepers) > 2 * len(rec) + 4096:
            self._msfp_wingc_keepers = {k: v for k, v in keepers.items() if k in rec}
        dt = (_msfp_time.perf_counter() - t0) * 1e3
        g[6] = max(g[6], dt)
        g[7] += dt
        return True

    def finish_storage_write_ack(
        self, operation_id: int, written_pages: Optional[int] = None
    ) -> None:
        """Storage ack (rank-synced drain): free the staging and feed each
        carried pool's beliefs with the written prefix. ``written_pages`` is
        the rank-agreed written prefix of the operation's KV chain (None: a
        write with no KV evidence, every key counts); feeding the same prefix
        on every rank keeps admission TP-deterministic under per-rank backend
        failures. The in-flight marks are dropped for the whole span, so an
        un-backed tail reads as absent until a later write-through covers it."""
        entry = self.ongoing_backup.pop(operation_id, None)
        if entry is None:
            return
        beliefs = self._cache.storage_existence_cache
        for pool, keys in entry.keys_by_pool.items():
            pool_beliefs = beliefs.pool(pool)
            pool_beliefs.add(keys if written_pages is None else keys[:written_pages])
            pool_beliefs.untrack_inflight(keys)
        if _MSFP_SWA_PRUNE:
            try:
                self._msfp_swa_prune(entry, written_pages, beliefs)
            except Exception as e:  # never break the ack path
                logger.warning("msfp kvpool-cap swa prune failed: %r", e)
        if _msfp_atr.ON:
            try:
                _msfp_atr.on_storage_ack(
                    self, entry, written_pages, beliefs, _MSFP_SWA_PRUNE_NOREWRITE
                )
            except Exception as e:  # never break the ack path
                logger.warning("msfp kvpool-atrium ack failed: %r", e)
        self._free_staging_now(entry.host_indices, entry.aux_xfers)
        self.write_staged_tokens_ -= entry.occupied_units
        self._finish_inflight(entry.intent.snapshot.node_id, entry.intent.pool)

    def _free_staging_now(
        self, host_indices: torch.Tensor, aux_xfers: list[PoolTransfer]
    ) -> None:
        """Synchronously free a staging span (KV + aux pools) on the
        scheduler thread; buffer-mode acks/drops all run here, so frees
        land before the tick's next gate reads pool availability."""
        cc = self._cache.cache_controller
        if host_indices is not None and host_indices.numel() > 0:
            cc.mem_pool_host.free(host_indices)
        for t in aux_xfers or ():
            if (
                t.host_indices is None
                or t.host_indices.numel() == 0
                or t.indices_from_pool is not None
            ):
                continue
            entry = cc.mem_pool_host.entry_map.get(t.name)
            if entry is not None:
                entry.host_pool.free(t.host_indices)

    # ---- load back pipeline (storage -> staging -> device) ----

    def allocate_and_queue_prefetch(
        self,
        operation: PrefetchOperation,
        info: _OngoingPrefetch,
        hit_tokens: int,
        aux_hit_tokens: int,
    ) -> bool:
        """Allocate the hit-sized bounce and queue its storage read.

        False parks the operation for another allocation attempt; True means
        the operation was queued or declined.
        """
        cache = self._cache
        cc = cache.cache_controller
        if self._reject_oversized_prefetch(operation, hit_tokens):
            return True
        if _msfp_atr.DROPFREE and _msfp_atr.prefetch_blocked(self, hit_tokens):
            return self._defer_prefetch_for_host_capacity(operation.handle, hit_tokens)
        host_indices, alloc_len = self._allocate_prefetch_host_indices(
            operation, hit_tokens
        )
        if host_indices is None:
            return self._defer_prefetch_for_host_capacity(
                operation.handle, max(alloc_len, aux_hit_tokens)
            )
        if not cache._alloc_prefetch_aux_staging(info, aux_hit_tokens):
            # Same outcome as a KV shortfall: nothing stays staged.
            cc.append_host_mem_release(host_indices=host_indices)
            return self._defer_prefetch_for_host_capacity(
                operation.handle, max(alloc_len, aux_hit_tokens)
            )
        self._queue_prefetch(operation, info, hit_tokens, host_indices, alloc_len)
        return True

    def _reject_oversized_prefetch(
        self, operation: PrefetchOperation, tokens: int
    ) -> bool:
        cache = self._cache
        if cache.cache_controller.can_fit_prefetch_host_buffers(operation, tokens):
            return False
        cache._prefetch_outcome_stats["declined_host_oversize"] += 1
        prefetch_logger.warning(
            "HiCache buffer prefetch declined req=%s: the Full/sidecar "
            "bounce cannot fit in an empty host arena",
            operation.handle,
        )
        cache.revoke_pending_prefetch(operation.handle)
        return True

    def _allocate_prefetch_host_indices(
        self, operation: PrefetchOperation, tokens: int
    ) -> tuple[Optional[torch.Tensor], int]:
        cache = self._cache
        return cache.cache_controller.allocate_storage_hit(
            operation,
            tokens,
            allow_partial=False,
            min_tokens=cache.prefetch_threshold,
            evict_host=cache.evict_host,
            start_owner=self._prefetch_start_owner(operation.handle),
        )

    def _kv_shard_host_pool(self) -> Optional[PageInterleaveHostPool]:
        host_pool = self._cache.cache_controller.mem_pool_host.anchor_entry.host_pool
        return host_pool if isinstance(host_pool, PageInterleaveHostPool) else None

    def _prefetch_start_owner(self, request: CacheRequestHandle) -> Optional[int]:
        """Logical-page KV sharding: the owner class of the bounce's first page.
        It continues the owner rotation of the device prefix the fetch extends
        (UnifiedTreeNode.rotation_base); a new chain starts on the least-full
        host class."""
        host_pool = self._kv_shard_host_pool()
        if host_pool is None:
            return None
        tree_core = self._cache.tree_core
        prefix_tokens = self._prefetch_prefix_ctx[request][0]
        matched_len, node_id, _ = tree_core.match_full_device_prefix(
            self.prefetch_prefix_key(request)
        )
        base = tree_core.rotation_base_of(node_id) if matched_len else None
        if base is None:
            base = host_pool.least_full_class()
        return base + len(prefix_tokens) // self._cache.page_size

    def _staged_rotation_base(self, f: _StagedPrefetch) -> Optional[int]:
        """Logical-page KV sharding: the chain rotation base the staged slots'
        owners imply for the fetched span."""
        host_pool = self._kv_shard_host_pool()
        if host_pool is None or f.host_indices is None or not len(f.host_indices):
            return None
        first_owner = int(host_pool.placement.owner_of(f.host_indices[:1]))
        first_page = f.matched_len // self._cache.page_size
        return (first_owner - first_page) % host_pool.shard_size

    def _defer_prefetch_for_host_capacity(
        self, request: CacheRequestHandle, tokens: int
    ) -> bool:
        # Parked ops hold no pin: release and re-take at the next attempt,
        # which is also how a moved anchor gets noticed.
        self.release_anchor_lock(request)
        self._cache._log_storage_prefetch_deferred(tokens, "host_capacity")
        return False

    def _queue_prefetch(
        self,
        operation: PrefetchOperation,
        info: _OngoingPrefetch,
        hit_tokens: int,
        host_indices: torch.Tensor,
        alloc_len: int,
        *,
        span_tokens: Optional[int] = None,
    ) -> None:
        # alloc_len counts FULL host slots; span_tokens counts accepted key tokens.
        cache = self._cache
        cc = cache.cache_controller
        request = operation.handle
        if span_tokens is None:
            span_tokens = alloc_len
        cache._resolve_storage_prefetch_tokens(
            request, hit_tokens - span_tokens, reason="host_capacity"
        )
        operation.storage_hit_count = span_tokens
        operation.hash_value = operation.hash_value[: alloc_len // cache.page_size]
        operation.host_indices = host_indices
        cache.ongoing_prefetch[request] = info._replace(host_indices=host_indices)
        operation.buffer_host_occupied_units = self.host_allocation_units(
            host_indices, operation.pool_transfers
        )
        cc.prefetch_tokens_occupied += operation.buffer_host_occupied_units
        cc.prefetch_buffer.put(operation)

    def try_lock_anchor(
        self, request: CacheRequestHandle, remaining_full_tokens: int
    ) -> tuple[str, int]:
        """Pin the staged prefetch's device anchor so eviction cannot
        invalidate the splice, finding it by re-matching the live tree
        (carried node ids go stale via splits and eviction; the walk is
        O(request hit span)). Returns "locked", "no_anchor" (nothing to pin),
        "cap_skip" (bigger than the whole cap; launches unlocked), "cap_busy"
        (fits, but the budget is taken; the caller parks), "anchor_lost"
        (splice base gone -- the caller re-plans), or "unservable" (resident
        prefix is unreadable -- the caller recomputes)."""
        assert request not in self.anchor_locks, (
            f"prefetch anchor already locked: {request.rid}"
        )
        prefix_tokens, extra_key, cache_salt, media_identity = (
            self._prefetch_prefix_ctx[request]
        )
        matched_len = len(prefix_tokens)
        assert matched_len + remaining_full_tokens > 0, (
            f"empty prefetch span: {request.rid}"
        )
        full_key_tokens = array("q", prefix_tokens)
        if remaining_full_tokens or self._cache.tree_core.is_eagle:
            info = self._cache.ongoing_prefetch[request]
            raw_len = remaining_full_tokens + int(info.prefetch_key.is_bigram)
            full_key_tokens.extend(info.prefetch_key.token_ids[:raw_len])
        cache = self._cache
        full_key = RadixKey(
            full_key_tokens,
            extra_key=extra_key,
            is_bigram=cache.tree_core.is_eagle,
            cache_salt=cache_salt,
            media_identity=media_identity.slice(0, len(full_key_tokens)),
        )
        matched_full, anchor_node, anchor_tokens = (
            cache.tree_core.match_full_device_prefix(full_key)
        )
        if matched_full < matched_len:
            return "anchor_lost", matched_full
        if anchor_tokens == 0:
            return "no_anchor", matched_full
        if self.anchor_locked_tokens_ + anchor_tokens > self.anchor_lock_cap_tokens:
            # Parking for a pin no drain can ever satisfy deadlocks the
            # request, so only a pin that still fits the cap is worth a wait.
            over_cap = anchor_tokens > self.anchor_lock_cap_tokens
            self._anchor_lock_cap_skips += 1
            if (
                self._anchor_lock_cap_skips <= 3
                or self._anchor_lock_cap_skips % 1000 == 0
            ):
                logger.warning(
                    "HiCache anchor-lock cap reached (skip %d): locked=%d "
                    "want=%d cap=%d; %s.",
                    self._anchor_lock_cap_skips,
                    self.anchor_locked_tokens_,
                    anchor_tokens,
                    self.anchor_lock_cap_tokens,
                    "launching unlocked" if over_cap else "parking",
                )
            return ("cap_skip" if over_cap else "cap_busy"), matched_full
        cache.tree_core.inc_full_pin(anchor_node)
        self.anchor_locks[request] = _AnchorLock(
            node_id=anchor_node,
            tokens=anchor_tokens,
        )
        self.anchor_locked_tokens_ += anchor_tokens
        return "locked", matched_full

    def release_anchor_lock(self, request: CacheRequestHandle) -> None:
        """Drop a staged prefetch's anchor lock (idempotent; called at every
        consume/drop/abort exit)."""
        lock = self.anchor_locks.pop(request, None)
        if lock is None:
            return
        self._cache.tree_core.dec_full_pin(lock.node_id)
        self.anchor_locked_tokens_ -= lock.tokens
        assert self.anchor_locked_tokens_ >= 0, (
            f"anchor-lock accounting corrupted: locked={self.anchor_locked_tokens_} "
            f"after releasing {request.rid}"
        )

    def staged_span_covered(
        self, request: CacheRequestHandle, span_tokens: int
    ) -> bool:
        """True when the live device tree already covers the fetch's whole
        would-be span (prefix + the storage-hit tokens): nothing would be
        left to splice at consumption, so the IO-commit caller cancels
        before the bounce alloc and the storage read."""
        info = self._cache.ongoing_prefetch.get(request)
        if info is None or span_tokens <= 0:
            return False
        prefix_tokens, _, _, media_identity = self._prefetch_prefix_ctx[request]
        span_key = info.prefetch_key
        full_tokens = array("q", prefix_tokens)
        full_tokens.extend(span_key[:span_tokens].token_ids)
        key = RadixKey(
            full_tokens,
            extra_key=span_key.extra_key,
            is_bigram=self._cache.tree_core.is_eagle,
            cache_salt=span_key.cache_salt,
            media_identity=media_identity.slice(0, len(full_tokens)),
        )
        match = self._cache.match_prefix(MatchPrefixParams(key=key))
        return match.device_prefix_len >= len(key)

    def set_prefix_ctx(
        self,
        request: CacheRequestHandle,
        matched_prefix_tokens,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
        media_identity: MediaPrefixIdentity = MediaPrefixIdentity(),
    ) -> None:
        """Record the device-matched prefix (and its tree-key namespace) at
        prefetch enqueue; consumed at staging commit to build the full-span
        tree key, and by try_lock_anchor to re-match a stale anchor."""
        self._prefetch_prefix_ctx[request] = (
            list(matched_prefix_tokens or []),
            extra_key,
            cache_salt,
            media_identity,
        )

    def pop_prefix_ctx(self, request: CacheRequestHandle) -> None:
        self._prefetch_prefix_ctx.pop(request, None)

    def prefetch_prefix_key(self, request: CacheRequestHandle) -> RadixKey:
        prefix_tokens, extra_key, cache_salt, media_identity = (
            self._prefetch_prefix_ctx[request]
        )
        return RadixKey(
            array("q", prefix_tokens),
            extra_key=extra_key,
            is_bigram=self._cache.tree_core.is_eagle,
            cache_salt=cache_salt,
            media_identity=media_identity.slice(0, len(prefix_tokens)),
        )

    def has_staged(self, request: CacheRequestHandle) -> bool:
        return request in self.staged_prefetches

    def staged_prefix_end(self, request: CacheRequestHandle) -> int:
        f = self.staged_prefetches.get(request)
        return 0 if f is None else f.matched_len + f.num_tokens

    def prepare_staged_prefetch(self, req: Req) -> bool:
        """Rebuild the admission plan from this pass's joint component match."""
        req.staged_prefetch_plan = None
        f = self.staged_prefetches.get(req.cache_request_handle)
        if f is None:
            if not (req.host_hit_is_storage and req.host_loaded_length > 0):
                self._clear_storage_hit(req)
            return True
        joint_len = req.prefix_len
        if joint_len >= f.matched_len + f.num_tokens:
            # The joint match already covers the staged span; a shorter FULL-only
            # prefix would strand the slots recomputed below cache_protected_len.
            self._resolve_device_covered(req)
            return True
        key = RadixKey(
            f.key_tokens,
            extra_key=f.extra_key,
            is_bigram=self._cache.tree_core.is_eagle,
            cache_salt=f.cache_salt,
            media_identity=f.media_identity,
            request_cache_salt=f.request_cache_salt,
        )
        matched_len, node_id = self._match_full_device_anchor(key)
        if matched_len < f.matched_len:
            logger.warning(
                "HiCache staged prefetch deferred req=%s reason=shrunk "
                "matched=%d now=%d tokens=%d",
                req.rid,
                f.matched_len,
                matched_len,
                f.num_tokens,
            )
            self._refetch_staged(f)
            return False
        head_end = self._window_head_end(f)
        if joint_len < head_end:
            # Only the joint match vouches that the head is still resident: the
            # hold pins FULL, not SWA.
            logger.warning(
                "HiCache staged prefetch deferred req=%s reason=window_head "
                "joint=%d head_end=%d",
                req.rid,
                joint_len,
                head_end,
            )
            self._refetch_staged(f)
            return False
        rotation_base = self._staged_rotation_base(f)
        if (
            rotation_base is not None
            and matched_len > 0
            and self._cache.tree_core.rotation_base_of(node_id) != rotation_base
        ):
            # Logical-page KV sharding: the device prefix is now a chain whose
            # page owners the staged slots do not continue.
            logger.warning(
                "HiCache staged prefetch deferred req=%s reason=rotation "
                "matched=%d tokens=%d",
                req.rid,
                matched_len,
                f.num_tokens,
            )
            self._refetch_staged(f)
            return False
        self._set_request_device_prefix(req, key, matched_len, node_id)
        plan = self._build_staged_prefetch_plan(f, key, matched_len)
        if plan is None:
            self._resolve_device_covered(req)
            return True
        # Each window's host hit is read off the plan (`window_host_hit_lengths`).
        req.host_hit_length = plan.full_tokens
        req.mamba_host_hit_length = plan.mamba_slots
        # The device alone serves only this pass's joint match; the rest of the
        # span, fetched FULL or resident FULL the aux tail unlocks, is storage's.
        req.storage_hit_length = f.matched_len + f.num_tokens - joint_len
        req.storage_hit_start = joint_len
        req.host_hit_is_storage = True
        req.staged_prefetch_plan = plan
        return True

    def _match_full_device_anchor(self, key: RadixKey) -> tuple[int, NodeId]:
        """The FULL-only device match of a staged key, with a node ending exactly
        at it. Admission locks the SWA window ending at that node, and the plan
        keeps the window's resident rows before the match end; when the match
        ends inside a longer node, split it there as a joint match would, so the
        reclaim and allocation that run before publication cannot strip them."""
        tree_core = self._cache.tree_core
        matched_len, node_id, node_end = tree_core.match_full_device_prefix(key)
        if node_end > matched_len:
            prefix = key[:matched_len]
            self._cache.match_prefix(MatchPrefixParams(key=prefix))
            matched_len, node_id, node_end = tree_core.match_full_device_prefix(prefix)
            assert node_end == matched_len == len(prefix), (
                f"FULL device anchor not split at {len(prefix)}: "
                f"matched={matched_len} node_end={node_end}"
            )
        return matched_len, node_id

    def _window_head_end(self, f: _StagedPrefetch) -> int:
        span_end = f.matched_len + f.num_tokens
        head_end = 0
        for component in self._swa_components():
            staged_tokens = sum(
                len(t.host_indices)
                for t in f.aux_xfers
                if t.name == component.pool_name and t.host_indices is not None
            )
            if 0 < staged_tokens < component.full_window_pages * self._cache.page_size:
                head_end = max(head_end, span_end - staged_tokens)
        return head_end

    def _set_request_device_prefix(
        self, req: Req, key: RadixKey, matched_len: int, node_id: NodeId
    ) -> None:
        req.prefix_len = matched_len
        req.last_node = node_id
        req.kv.protect_prefix(matched_len)

    def _build_staged_prefetch_plan(
        self, f: _StagedPrefetch, key: RadixKey, matched_len: int
    ) -> Optional[StagedPrefetchPlan]:
        full_tokens = max(0, f.matched_len + f.num_tokens - matched_len)
        span_end = f.matched_len + f.num_tokens
        windows = {}
        for component in self._swa_components():
            staged_tokens = sum(
                len(t.host_indices)
                for t in f.aux_xfers
                if t.name == component.pool_name and t.host_indices is not None
            )
            window_start = span_end - staged_tokens
            repair_end = min(matched_len, span_end)
            missing_ranges = (
                self._cache.tree_core.swa_tombstone_ranges(
                    key,
                    window_start,
                    repair_end,
                    component_type=component.component_type,
                )
                if window_start < repair_end
                else []
            )
            tail_start = max(matched_len, window_start)
            if tail_start < span_end:
                missing_ranges.append((tail_start, span_end))
            windows[component.component_type] = WindowLoadBackPlan(
                window_start, span_end, tuple(missing_ranges)
            )
        mamba_slots = sum(
            len(t.host_indices)
            for t in f.aux_xfers
            if t.name == PoolName.MAMBA and t.host_indices is not None
        )
        if (
            full_tokens == 0
            and mamba_slots == 0
            and not any(w.num_tokens for w in windows.values())
        ):
            # The device already covers every pool's remaining demand.
            return None
        return StagedPrefetchPlan(
            f.operation_id,
            key,
            matched_len,
            full_tokens,
            windows,
            mamba_slots,
            window_sub_pools={
                ct: self._cache.window_sub_pool_of_slot(ct) for ct in windows
            },
        )

    def _resolve_device_covered(self, req: Req) -> None:
        req.host_hit_length = 0
        req.matched_window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        self._clear_storage_hit(req)
        self.release_staged_hold(req.cache_request_handle, reason="device_covered")

    @staticmethod
    def _clear_storage_hit(req: Req) -> None:
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False

    def _refetch_staged(self, f: _StagedPrefetch) -> None:
        self.release_staged_hold(f.request, reason="shrunk")
        self._cache.storage_prefetch_retries.refetch(
            f.request.rid, f.matched_len + f.num_tokens
        )

    def stage_completed_prefetch(
        self,
        request: CacheRequestHandle,
        num_tokens: int,
        hash_value: list[str],
    ) -> bool:
        """Park the completed fetch as a held bounce; the scheduler surfaces
        it as host_hit_length and the adder consumes it via init_load_back.
        Always returns True (ready is a stable, revisited state)."""
        cache = self._cache
        info = cache.ongoing_prefetch.pop(request)
        host_indices = info.host_indices
        operation = info.operation
        comp_xfers = info.comp_xfers
        cc = cache.cache_controller
        prefix_ctx = self._prefetch_prefix_ctx.pop(request, None)
        prefix_tokens = prefix_ctx[0] if prefix_ctx is not None else None
        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        # Component transfers are already present in comp_xfers.  Preserve the
        # derived sidecars from the storage operation as well; cc.load resolves
        # them against the freshly allocated source host/device indices.
        aux_xfers.extend(
            transfer
            for transfer in operation.pool_transfers or ()
            if transfer.indices_from_pool is not None
        )
        occupied_tokens = operation.buffer_host_occupied_units
        if occupied_tokens is None:
            occupied_tokens = self.host_allocation_units(host_indices, aux_xfers)

        staged = self._build_staged_prefetch(
            request,
            info,
            prefix_tokens,
            num_tokens,
            hash_value,
            aux_xfers,
            occupied_tokens,
            media_identity=(
                prefix_ctx[3] if prefix_ctx is not None else MediaPrefixIdentity()
            ),
        )
        if staged is None:
            # Nothing usable fetched: recompute.
            cache.discard_storage_prefetch_accounting(request)
            self.release_anchor_lock(request)
            cc.append_host_mem_release(
                host_indices[:num_tokens], extra_pools=aux_xfers or None
            )
            cc.prefetch_tokens_occupied -= occupied_tokens
            cache.prefetch_loaded_tokens_by_reqid[request] = 0
            cache.prefetch_loaded_storage_start_by_reqid.pop(request, None)
            return True

        # The fetch is evidence for every pool it delivered (sound even if the
        # staged prefetch is later dropped): KV-derived sidecars came with the
        # staged pages, other pools with the keys their transfer carries.
        beliefs = cache.storage_existence_cache
        beliefs.pool(PoolName.KV).add(staged.hash_values)
        for transfer in aux_xfers:
            if transfer.indices_from_pool == PoolName.KV:
                beliefs.pool(transfer.name).add(staged.hash_values)
            elif transfer.keys:
                beliefs.pool(transfer.name).add(transfer.keys)
        self.staged_prefetches[request] = staged
        cache.prefetch_loaded_tokens_by_reqid[request] = staged.num_tokens
        cache.prefetch_loaded_storage_start_by_reqid[request] = operation.storage_start
        return True

    def _build_staged_prefetch(
        self,
        request: CacheRequestHandle,
        info: _OngoingPrefetch,
        prefix_tokens: Optional[list[int]],
        num_tokens: int,
        hash_values: list[str],
        aux_xfers: list[PoolTransfer],
        occupied_tokens: int,
        media_identity: MediaPrefixIdentity = MediaPrefixIdentity(),
    ) -> Optional[_StagedPrefetch]:
        has_aux = any(
            t.host_indices is not None and t.host_indices.numel() > 0 for t in aux_xfers
        )
        if (num_tokens == 0 and not has_aux) or prefix_tokens is None:
            return None
        key = info.prefetch_key
        return _StagedPrefetch(
            request=request,
            key_tokens=array(
                "q",
                prefix_tokens + list(key.token_ids[: num_tokens + int(key.is_bigram)]),
            ),
            extra_key=key.extra_key,
            cache_salt=key.cache_salt,
            request_cache_salt=key.request_cache_salt,
            matched_len=len(prefix_tokens),
            num_tokens=num_tokens,
            occupied_tokens=occupied_tokens,
            host_indices=info.host_indices[:num_tokens],
            aux_xfers=aux_xfers,
            hash_values=hash_values[: num_tokens // self._cache.page_size],
            operation_id=info.operation.id,
            media_identity=media_identity.slice(
                0, len(prefix_tokens) + num_tokens + int(key.is_bigram)
            ),
        )

    def defer_staged_admission(self, req: Req, pool: str) -> None:
        """Retain staging for a bounded number of capacity retries."""
        request = req.cache_request_handle
        f = self.staged_prefetches.get(request)
        if f is None:
            return
        cache = self._cache
        defers = self._staged_admission_defers.get(request, 0) + 1
        self._staged_admission_defers[request] = defers
        cache._log_storage_prefetch_deferred(f.num_tokens, "device_capacity")
        if defers < self.max_staged_admission_defers:
            logger.warning(
                "HiCache staged prefetch deferred at admission req=%s "
                "reason=device_capacity pool=%s tokens=%d defers=%d",
                req.rid,
                pool,
                f.num_tokens,
                defers,
            )
            return
        # Still unmaterializable: drop the hold so the admission loop stops
        # breaking on this request, which recomputes on its next pass.
        logger.warning(
            "HiCache staged prefetch dropped after %d device_capacity "
            "deferrals req=%s pool=%s tokens=%d",
            defers,
            req.rid,
            pool,
            f.num_tokens,
        )
        self.release_staged_hold(request, reason="device_capacity")
        req.staged_prefetch_plan = None

    def init_load_back(
        self, params: InitLoadBackParams
    ) -> Optional[tuple[int, NodeId]]:
        """Materialize a selected prefill under the caller's prefix lock.

        The caller has finished selecting its prefill shape and must acquire
        the request lock after success, without further admission gates. The
        prefix lock protects allocation-time eviction. None retains staging
        and its anchor for the next admission attempt.

        cc.load queues H2D before insert. Insert must preserve all FULL
        destinations queued for H2D; freeing them during dedup would let the
        pending copy overwrite reused slots. Free redundant auxiliary
        destinations only after the transfer ack."""
        cache = self._cache
        req = params.req
        assert req is not None
        request = req.cache_request_handle
        unchanged = (0, req.last_node)
        f = self.staged_prefetches.get(request)
        if f is None:
            self.release_anchor_lock(request)
            return unchanged
        plan = req.staged_prefetch_plan
        assert plan is not None, f"staged prefetch was not planned for {req.rid}"
        assert f.operation_id == plan.operation_id
        assert (f.extra_key, f.cache_salt) == (req.extra_key, req.cache_salt)
        assert (req.host_hit_length, req.mamba_host_hit_length) == (
            plan.full_tokens,
            plan.mamba_slots,
        ), f"staged load-back budget changed for {req.rid}"

        splice_base = plan.device_prefix_len
        assert req.prefix_len == splice_base
        prefix_indices = self._cache.prefix_device_indices(req)
        trim_tokens = splice_base - f.matched_len
        assert trim_tokens % cache.page_size == 0, (
            f"staged splice trim not page-aligned req={req.rid}: "
            f"matched={f.matched_len} splice_base={splice_base}"
        )

        key = plan.key
        span_end = f.matched_len + f.num_tokens
        load_back_id = -(f.operation_id) - 1
        # Preserve the complete bounce in f until ack; H2D uses only the rows
        # admitted by the plan, including repairs inside the resident FULL prefix.
        load_xfers = list(f.aux_xfers)
        for component in self._swa_components():
            pool_name = component.pool_name
            window = plan.windows[component.component_type]
            if not window.missing_ranges:
                load_xfers = [
                    t
                    for t in load_xfers
                    if t.name != pool_name and t.indices_from_pool != pool_name
                ]
                continue
            host_parts = [
                slice(start - window.start, end - window.start)
                for start, end in window.missing_ranges
            ]
            for i, transfer in enumerate(load_xfers):
                if transfer.name != pool_name:
                    continue
                load_xfers[i] = replace(
                    transfer,
                    host_indices=torch.cat(
                        [transfer.host_indices[part] for part in host_parts]
                    ),
                )

        state, failure_pool = self._allocate_and_queue_load_back(
            req, f, plan, load_back_id, load_xfers
        )
        if state is None:
            # load() allocates all pools atomically before queueing H2D, so the
            # staged host buffers remain reusable after either pool is short.
            return self.defer_staged_admission(req, failure_pool)
        device_indices = state.device_indices
        del self.staged_prefetches[request]
        if _msfp_atr.DEDUP:
            _msfp_atr.on_load_commit(self, f)
        self._staged_admission_defers.pop(request, None)
        req.staged_prefetch_plan = None
        cache._settle_storage_prefetch_hit(
            request, credited_tokens=req.storage_hit_length
        )

        full_indices = torch.cat([prefix_indices, device_indices])
        for component in self._swa_components():
            pool_name = component.pool_name
            window_dev = next(
                (
                    t.device_indices
                    for t in state.load_transfers
                    if t.name == pool_name
                    and t.device_indices is not None
                    and t.device_indices.numel() > 0
                ),
                None,
            )
            if window_dev is None:
                continue
            ct = component.component_type
            window = plan.windows[ct]
            assert len(window_dev) == window.num_tokens
            full_parts = []
            offset = 0
            for start, end in window.missing_ranges:
                full_part = full_indices[start:end]
                full_parts.append(full_part)
                if end <= splice_base:
                    for action in cache.tree_core.attach_swa_window(
                        key,
                        start,
                        end,
                        window_dev[offset : offset + end - start],
                        component_type=ct,
                    ):
                        cache._apply_cache_action(action)
                offset += end - start
            component.restore_buffer_mapping(torch.cat(full_parts), window_dev)
        cache.name_loaded_window_rows_by_owner(state.load_transfers)

        shard_kwargs = {}
        rotation_base = self._staged_rotation_base(f)
        if rotation_base is not None:
            # Logical-page KV sharding: the loaded prefix keeps its slots' owners.
            shard_kwargs["rotation_base"] = rotation_base
        insert_result = self._insert_loaded_prefix(
            state, req, plan, prefix_indices=prefix_indices, **shard_kwargs
        )
        self.ongoing_buffer_load_back[load_back_id] = state
        match = cache.match_prefix(MatchPrefixParams(key=key))
        canonical = cache.path_device_indices(match.last_device_node)[
            splice_base:span_end
        ]
        self.release_anchor_lock(request)
        violation = (
            "HiCache buffer load-back ownership violation "
            f"req={f.request.rid}: "
            f"insert prefix_len={insert_result.prefix_len} "
            f"expected={splice_base}, matched={match.device_prefix_len} "
            f"span_end={span_end} splice_base={splice_base}; "
            f"the load-back's H2D may target freed slots"
        )
        # Fail-stop before any H2D runs unless the insert appended the whole span.
        if (
            insert_result.prefix_len != splice_base
            or match.device_prefix_len < span_end
            or len(canonical) != len(device_indices)
        ):
            raise RuntimeError(violation)
        self._check_ownership(load_back_id, canonical, device_indices, violation)
        return len(canonical), match.last_device_node

    def _check_ownership(
        self,
        load_back_id: int,
        canonical: torch.Tensor,
        device_indices: torch.Tensor,
        violation: str,
    ) -> None:
        """Compare the published rows with the H2D destinations, on CUDA with
        pinned memory without waiting: the load-back's ack reads the result."""
        if not device_indices.is_cuda:
            if not torch.equal(canonical, device_indices):
                raise RuntimeError(violation)
            return
        mismatch = async_d2h((canonical != device_indices).any())
        copied = torch.cuda.Event()
        # The H2D waits on start_loading's start_event, recorded later on this stream.
        copied.record()
        self._ownership_checks[load_back_id] = _OwnershipCheck(
            mismatch, copied, violation
        )

    def _verify_ownership(self, load_back_id: int) -> None:
        check = self._ownership_checks.pop(load_back_id, None)
        if check is None:
            return
        check.copied.synchronize()
        if check.mismatch.item():
            raise RuntimeError(check.violation)

    def _ensure_full_capacity(self, load_tokens: int) -> bool:
        # Evict-before-alloc (mirrors _load_back_transfers): the budget gate
        # counts evictable pages, but cc.load draws from free slots only.
        cache = self._cache
        allocator = cache.token_to_kv_pool_allocator

        def available() -> int:
            if cache.supports_swa():
                return allocator.full_available_size()
            return allocator.available_size()

        return owner_rows_ready(cache, allocator, load_tokens, available)

    def _allocate_and_queue_load_back(
        self,
        req: Req,
        f: _StagedPrefetch,
        plan: StagedPrefetchPlan,
        load_back_id: int,
        load_xfers: list[PoolTransfer],
    ) -> tuple[Optional[_OngoingBufferLoadBack], str]:
        if not self._ensure_full_capacity(plan.full_tokens):
            return None, "full"
        cache = self._cache
        load_contexts: list[BufferLoadBackContext] = []
        for component in cache.components.values():
            load_context = component.prepare_buffer_load_back(req, f.aux_xfers)
            if load_context is None:
                for prepared in load_contexts:
                    prepared.finalize_allocation(success=False)
                return None, component.component_type.name.lower()
            load_contexts.append(load_context)
            # Not staging, so these stay out of the aux_xfers the ack frees.
            load_xfers.extend(load_context.load_xfers)
        trim_tokens = plan.device_prefix_len - f.matched_len
        device_indices = cache.cache_controller.load(
            host_indices=f.host_indices[trim_tokens:],
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        for load_context in load_contexts:
            load_context.finalize_allocation(success=device_indices is not None)
        if device_indices is None:
            return None, "full_or_aux"
        return (
            _OngoingBufferLoadBack(
                request=f.request,
                num_tokens=plan.full_tokens,
                occupied_tokens=f.occupied_tokens,
                aux_xfers=f.aux_xfers,
                # Keep the full staged bounce until ack, trimmed head included.
                host_indices=f.host_indices,
                hash_values=f.hash_values,
                aux_device_releases=[],
                device_indices=device_indices,
                load_transfers=load_xfers,
                load_contexts=load_contexts,
            ),
            "",
        )

    def _insert_loaded_prefix(
        self,
        state: _OngoingBufferLoadBack,
        req: Req,
        plan: StagedPrefetchPlan,
        *,
        prefix_indices: torch.Tensor,
        rotation_base: Optional[int] = None,
    ) -> InsertResult:
        # Publish via a plain insert under the admission lock choreography;
        # the caller's request lock then pins the span (load_back pattern).
        # prev_prefix_len covers the already-device-resident head.
        cache = self._cache
        insert_fields = {}
        for load_context in state.load_contexts:
            insert_fields.update(load_context.get_insert_fields())
        insert_result = cache.insert(
            InsertParams(
                key=plan.key,
                value=torch.cat([prefix_indices, state.device_indices]),
                prev_prefix_len=plan.device_prefix_len,
                component_evicted_seqlens={
                    ct: window.start for ct, window in plan.windows.items()
                },
                rotation_base=rotation_base,
                **insert_fields,
            )
        )
        for load_context in state.load_contexts:
            state.aux_device_releases.extend(
                load_context.get_redundant_device_slots(insert_result)
            )
        return insert_result

    def try_finish_load_back(self, ack_id: int) -> bool:
        """Fill ack: free the host bounce and return True when the ack id is
        a buffer-mode load-back. The span was published at admission; the
        ack never touches the tree (existence beliefs were fed from the
        storage-fetched pages at staging commit)."""
        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
        self._verify_ownership(ack_id)
        cache = self._cache
        cc = cache.cache_controller

        self._free_completed_load_back_buffers(f)

        cc.prefetch_tokens_occupied -= f.occupied_tokens
        logger.info(
            "HiCache prefetch fill committed req=%s filled=%d occupied=%d locked=%d",
            f.request.rid,
            f.num_tokens,
            cc.prefetch_tokens_occupied,
            self.anchor_locked_tokens_,
        )
        cache._finish_storage_prefetch(
            f.request, fulfilled_tokens=f.num_tokens, reason=None
        )
        return True

    def _free_completed_load_back_buffers(self, f: _OngoingBufferLoadBack) -> None:
        cc = self._cache.cache_controller
        # The H2D consumed the bounce buffers; free them outright.
        self._free_staging_now(f.host_indices, f.aux_xfers)
        for pool_name, device_indices in f.aux_device_releases:
            entry = cc.mem_pool_host.entry_map[pool_name]
            free_fn = entry.device_free_fn or entry.device_pool.free
            free_fn(device_indices)

    def release_staged_hold(
        self, request: CacheRequestHandle, reason: Optional[str] = None
    ) -> bool:
        """Free a staged hold outright — anchor pin, host bounce (KV + aux),
        occupancy grant; nothing device-side exists yet. Called for aborts
        and for holds that can no longer splice. Returns True when a hold
        existed."""
        self.release_anchor_lock(request)
        self._staged_admission_defers.pop(request, None)
        staged = self.staged_prefetches.pop(request, None)
        if staged is None:
            return False
        self._cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        self._free_staging_now(staged.host_indices, staged.aux_xfers)
        self._cache.cache_controller.prefetch_tokens_occupied -= staged.occupied_tokens
        return True
