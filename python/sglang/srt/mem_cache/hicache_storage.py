from __future__ import annotations

import logging
import os
import random
import threading
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Sequence, Set

import torch

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_key_scheme import UnifiedPoolPlan
    from sglang.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)

# Max pages per batched storage IO call.
STORAGE_BATCH_SIZE = 128


@dataclass
class HiCacheStorageConfig:
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    attn_cp_rank: int
    attn_cp_size: int
    is_mla_model: bool
    enable_storage_metrics: bool
    is_page_first_layout: bool
    model_name: Optional[str]
    tp_lcm_size: Optional[int] = None
    should_split_heads: bool = False
    # with dp-attention, tp_rank is attention-group-local; dp_rank disambiguates
    dp_rank: int = 0
    extra_config: Optional[dict] = None
    # Unified key scheme: the topology-free chunk coordinates this rank owns,
    # layer-major / head-minor. When set, backends MUST key objects by these
    # instead of by the writer's rank.
    unified_suffixes: Optional[List[str]] = None
    dcp_size: int = 1
    dcp_rank: int = 0
    logical_page_size: Optional[int] = None
    # Byte ranges in a local page, paired with unified_suffixes in the same
    # order. The key grid is layer-major, whereas page bytes are head-major.
    unified_chunk_spans: Optional[List[tuple[int, int]]] = None
    # Native multi-pool pages use their own layer chunks; KV may be an empty
    # logical marker rather than a materialized attention page.
    unified_pool_plans: Optional[dict[str, UnifiedPoolPlan]] = None

    # Whole-page replication can differ from the target's attention layout.
    rank_replicated: Optional[bool] = None
    # The controller filters storage I/O to pages owned by this rank.
    kv_sharded_store: bool = False
    # Page-interleaved storage elects writers according to page placement.
    storage_writer_override: Optional[bool] = None
    # Logical dtype, even when several FP8 formats share a uint8 host buffer.
    kv_cache_dtype: Optional[torch.dtype] = None

    def __post_init__(self):
        if self.dcp_size < 1 or not 0 <= self.dcp_rank < self.dcp_size:
            raise ValueError("Invalid DCP size or rank for HiCache storage.")
        if self.dcp_size == 1:
            return
        if not self.is_mla_model:
            raise ValueError("DCP storage shard identity currently requires MLA.")
        if (
            self.tp_size % self.dcp_size != 0
            or not 0 <= self.tp_rank < self.tp_size
            or self.tp_rank % self.dcp_size != self.dcp_rank
        ):
            raise ValueError("DCP storage requires contiguous DCP groups within TP.")
        if (
            self.logical_page_size is None
            or self.logical_page_size <= 0
            or self.logical_page_size % self.dcp_size != 0
        ):
            raise ValueError("DCP storage requires a DCP-aligned logical page size.")

    @property
    def is_rank_replicated(self) -> bool:
        return (
            self.is_mla_model if self.rank_replicated is None else self.rank_replicated
        )

    @property
    def is_storage_writer(self) -> bool:
        """Select one writer for each shared storage object.

        Unified full-page CP replicas share keys and use CP rank 0. Legacy
        keys include the CP rank, so every CP copy retains its own writer.
        MLA uses one writer per DCP shard in the first DCP group; with DCP
        disabled, MLA uses TP rank 0 and non-MLA uses every TP rank.
        """
        if self.storage_writer_override is not None:
            return self.storage_writer_override
        if (
            self.unified_suffixes is not None or self.unified_pool_plans is not None
        ) and self.attn_cp_rank != 0:
            return False
        return not self.is_rank_replicated or self.tp_rank == self.dcp_rank


@dataclass
class HiCacheStorageExtraInfo:
    # Page hashes preceding the call's keys, from the sequence start;
    # prefix_keys + keys is one contiguous chain for KV batches and sidecars.
    prefix_keys: Optional[List[str]] = None
    # Free-form per-call metadata. If the backend's consumes_kv_hints() is True,
    # lookups (batch_exists, batch_exists_v2) and reads (batch_get_v1,
    # batch_get_v2) for a request whose kv_hints has actions also carry:
    #   "kv_hints": the request's KvHintsEnvelope (a msgspec Struct). It is
    #       caller-supplied and unauthenticated; validate it before acting on it.
    #   "storage_key_to_event_hash": only for a request with cache_salt or
    #       extra_key. Maps each storage key to its KV event block ID, as
    #       unsigned 64-bit (events carry the same value as signed int64), in
    #       this rank's event format whether or not it publishes events. An
    #       empty map means the prefix could not be verified, so treat those
    #       pages as unbound. Without the map, the ID is int(storage_key[:16], 16).
    # Legacy batch_get() takes no extra_info, so a "dynamic" backend needs
    # extra_config interface_v1=1 for its primary KV reads to carry hints.
    # With --hicache-host-memory-mode buffer_only and PP > 1, prefetch reads use
    # PP0's entries, kept only where the local backend also opts in. Lookups
    # and other prefetches decide on each rank.
    # Decode-side lookups carry request_id "__storage_hit_query__".
    # If the backend's publishes_kv_events is True and this rank's
    # kv_event_shard is in range, the writes of a tree backup and the reads
    # (not the lookups) of a prefetch also carry, independent of kv_hints:
    #   "kv_event_metadata": maps each storage page key to the single-page
    #       BlockStored the framework would publish for that page (hash,
    #       parent, token ids, cache salt, LoRA name and, in the Dynamo format,
    #       the caller's request_cache_salt when it differs from the cache
    #       salt), without session or multimodal routing labels. A missing
    #       page, or an empty map, means "do not advertise that page". A
    #       prefetch read's map covers the hit pages all ranks agreed on.
    #       Decode-offload backups and PP > 1 carry none. In buffer mode, the
    #       KV pool's write (with its sidecars) or an all-pages pool's write
    #       beside a logical KV carries it; trailing-window writes carry none.
    extra_info: Optional[dict] = None


class PoolName(str, Enum):
    """Well-known pool names used as PoolTransfer/PoolEntry identifiers."""

    KV = "kv"
    MAMBA = "mamba"
    SWA = "swa"
    INDEXER = "indexer"
    # the ue8m0 exponents of FP4 index keys, beside INDEXER's e2m1 bytes
    INDEXER_SCALE = "indexer_scale"
    # TODO(hzh0425): Current DeepSeek V4 pool naming is verbose; will be normalized to
    # 'COMPRESSED_KV / COMPRESSED_INDEXER / COMPRESSED_STATE' in the next PR.
    DEEPSEEK_V4_C1 = "deepseek_v4_c1"
    DEEPSEEK_V4_C1_INDEXER = "deepseek_v4_c1_indexer"
    DEEPSEEK_V4_C1_INDEXER_SCALE = "deepseek_v4_c1_indexer_scale"
    DEEPSEEK_V4_C2 = "deepseek_v4_c2"
    DEEPSEEK_V4_C2_INDEXER = "deepseek_v4_c2_indexer"
    DEEPSEEK_V4_C2_INDEXER_SCALE = "deepseek_v4_c2_indexer_scale"
    DEEPSEEK_V4_C4 = "deepseek_v4_c4"
    DEEPSEEK_V4_C4_INDEXER = "deepseek_v4_c4_indexer"
    # FP4 indexer splits the indexer cache into separate payload/scale buffers,
    # so it needs a second pool alongside DEEPSEEK_V4_C4_INDEXER.
    DEEPSEEK_V4_C4_INDEXER_SCALE = "deepseek_v4_c4_indexer_scale"
    DEEPSEEK_V4_C128 = "deepseek_v4_c128"
    # fp8 unified_kv splits a row across a packed fp8 nope pool and a parallel
    # bf16 rope pool, so each compressed region mirrors to two host pools.
    DEEPSEEK_V4_C4_ROPE = "deepseek_v4_c4_rope"
    DEEPSEEK_V4_C128_ROPE = "deepseek_v4_c128_rope"
    DEEPSEEK_V4_C4_STATE = "deepseek_v4_c4_state"
    DEEPSEEK_V4_C4_INDEXER_STATE = "deepseek_v4_c4_indexer_state"
    DEEPSEEK_V4_C128_STATE = "deepseek_v4_c128_state"
    # Full-context MLA layers: latent KV and DSA index keys.
    ERNIE5_5_MLA = "ernie55_mla"
    ERNIE5_5_MLA_INDEXER = "ernie55_mla_indexer"

    # Draft KV pool
    DRAFT = "draft"
    DRAFT_INDEXER = "draft_indexer"
    DRAFT_SWA = "draft_swa"

    def __str__(self) -> str:
        return self.value


# A host pool's name as a plain string: a `PoolName` value, or a unified window
# sub-pool's own name; a `PoolName` member compares and hashes equal to it.
HostPoolName = str


def host_pool_name(name: str) -> HostPoolName:
    """``name`` as a host pool name: the plain string of a `PoolName` member,
    or the name itself."""
    return str(name)


class PoolHitPolicy(str, Enum):
    """Hit policy for batch_exists_v2 per-pool prefix matching.

    ALL_PAGES      : every page in [0, kv_hit) must exist (e.g. DSA).
    TRAILING_PAGES : only the last N pages must exist (e.g. Mamba/SWA states).
    BLOCK_GROUPS   : whole key groups at block boundaries from the span start
                     (a second form of the FULL pages, e.g. compressed blocks).
                     The pool reports the pages its leading complete groups
                     cover as its own verdict; it never gates the KV hit.
    """

    ALL_PAGES = "all_pages"
    TRAILING_PAGES = "trailing_pages"
    BLOCK_GROUPS = "block_groups"


@dataclass
class PoolTransfer:
    """Unified per-pool transfer descriptor for batch v2 interface.

    device<->host path : host_indices + device_indices
    host<->storage path: host_indices + keys
    nodes_to_load      : evicted nodes this transfer covers
    """

    name: HostPoolName
    host_indices: Optional[torch.Tensor] = None
    device_indices: Optional[torch.Tensor] = None
    keys: Optional[List[str]] = None
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES
    nodes_to_load: Optional[List[Any]] = None
    indices_from_pool: Optional[HostPoolName] = None
    # BLOCK_GROUPS geometry: FULL pages per block and keys (pages) per group.
    block_pages: int = 0
    group_pages: int = 0
    # Logical-page KV sharding: owner class of the first page; owners cycle.
    start_owner: Optional[int] = None

    def __post_init__(self):
        self.name = host_pool_name(self.name)
        if self.indices_from_pool is not None:
            self.indices_from_pool = host_pool_name(self.indices_from_pool)


def merge_source_transfers(
    transfers: Iterable[PoolTransfer], pool: PoolName
) -> Optional[PoolTransfer]:
    """Every independent transfer of ``pool`` as one span, in transfer order.

    A pool may be staged in several transfers; a sidecar deriving its indices
    from that pool must cover all of them. A lone transfer is returned as is,
    so a sidecar keeps aliasing its tensors. Returns None when ``pool`` has no
    independent transfer.
    """
    sources = [t for t in transfers if t.indices_from_pool is None and t.name == pool]
    if len(sources) <= 1:
        return sources[0] if sources else None

    def cat(parts):
        parts = list(parts)
        return None if any(part is None for part in parts) else torch.cat(parts)

    keys = [t.keys for t in sources]
    return PoolTransfer(
        name=pool,
        host_indices=cat(t.host_indices for t in sources),
        device_indices=cat(t.device_indices for t in sources),
        keys=None if any(k is None for k in keys) else [k for ks in keys for k in ks],
        hit_policy=sources[0].hit_policy,
    )


@dataclass(frozen=True)
class SidecarPoolSpec:
    """Pool whose transfer indices are reused from one real source pool."""

    pool_name: HostPoolName
    indices_from_pool: HostPoolName
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES

    def __post_init__(self):
        object.__setattr__(self, "pool_name", host_pool_name(self.pool_name))
        object.__setattr__(
            self, "indices_from_pool", host_pool_name(self.indices_from_pool)
        )


@dataclass
class PoolTransferResult:
    """Tracks how many pages were successfully processed per pool."""

    kv_hit_pages: int
    extra_pool_hit_pages: dict[str, int]

    # Pools with TRAILING_PAGES (SWA, Mamba state) only hold a window that ends on an
    # offloaded node boundary, so 5 can be restorable while 4 and 3 are not.
    # Each rank owns its own shard and may hold a different set, so reducing a
    # per-rank maximum would pick a length that is illegal on another rank; the
    # caller intersects these sets instead.
    restorable_prefix_pages: Optional[List[int]] = None

    @classmethod
    def empty(cls) -> PoolTransferResult:
        return cls(0, {})

    def update_kv_hit_pages(self, kv_hit_pages: int) -> None:
        """Accumulate kv_hit_pages across batches (max = last successful batch)."""
        self.kv_hit_pages = max(self.kv_hit_pages, kv_hit_pages)

    def update_extra_pool_hit_pages(self, results: dict[str, int]) -> None:
        """Record actual load/write success counts per extra pool.

        Every extra pool contributes a prefix that must be contiguous from the
        start, so count the leading run of successes
        """
        self.extra_pool_hit_pages.update(results)


def l3_page_span(host_pool: Any) -> int:
    """Logical slots one L3 key covers for this host pool. Under DCP a key is a
    widened (logical) page backed by one physical page on each rank; pools
    without DCP (or with a page of 1, like KDA state) are unchanged. A pool
    whose physical layout is not row-sharded reports its own span."""
    span = getattr(host_pool, "storage_page_span", None)
    if span:
        return int(span)
    page_size = getattr(host_pool, "page_size", 1) or 1
    return page_size * (getattr(host_pool, "dcp_size", 1) or 1)


def count_pool_hits(results: dict[str, List[bool]]) -> dict[str, int]:
    return {
        name: (rs.index(False) if False in rs else len(rs))
        for name, rs in results.items()
    }


def disabled_l3_layout(
    reason: str, *, backend: Optional[str] = None, page_size: Optional[int] = None
) -> dict:
    return {
        "enabled": False,
        "backend": backend,
        "page_size": page_size,
        "hicache_object_layout": {"pools": []},
        "reason": reason,
    }


def _l3_layout_pp_rank(layout: dict) -> Optional[int]:
    inner = layout.get("hicache_object_layout")
    return inner.get("pp_rank") if isinstance(inner, dict) else None


def _l3_layout_stage_independent(layout: dict) -> dict:
    """The part of a reply that must agree across pipeline stages."""
    inner = layout.get("hicache_object_layout")
    if not isinstance(inner, dict):
        return layout
    rest = {k: v for k, v in inner.items() if k not in ("pp_rank", "pools")}
    return {**layout, "hicache_object_layout": rest}


def _l3_layout_unavailable(layout: dict, reason: str) -> dict:
    inner = {**layout["hicache_object_layout"], "pools": []}
    return {
        **layout,
        "enabled": False,
        "hicache_object_layout": inner,
        "reason": reason,
    }


def merge_l3_layouts(layouts: Sequence[Optional[dict]]) -> Optional[dict]:
    """Merge scheduler replies: replicas must match, PP stages are concatenated."""
    if not layouts or all(layout is None for layout in layouts):
        # Absence is reserved for older engines, not an explicitly disabled L3.
        return None
    inconsistent = "Inconsistent HiCache L3 layouts across schedulers"
    if any(layout is None for layout in layouts):
        return disabled_l3_layout(inconsistent)
    stages = {}
    for layout in layouts:
        if stages.setdefault(_l3_layout_pp_rank(layout), layout) != layout:
            return disabled_l3_layout(inconsistent)
    if None in stages:
        return layouts[0] if len(stages) == 1 else disabled_l3_layout(inconsistent)
    ordered = [stages[rank] for rank in sorted(stages)]
    first = ordered[0]
    if any(
        _l3_layout_stage_independent(s) != _l3_layout_stage_independent(first)
        for s in ordered[1:]
    ):
        return disabled_l3_layout(inconsistent)
    if not first.get("enabled"):
        return first
    inner = first["hicache_object_layout"]
    pp_size = inner.get("pp_size", 1)
    if type(pp_size) is not int:
        return disabled_l3_layout(inconsistent)
    if sorted(stages) != list(range(pp_size)):
        return _l3_layout_unavailable(
            first, "Incomplete pipeline-parallel stage layouts"
        )
    if pp_size == 1:
        return first
    # A layout spanning several stages belongs to none of them: pp_rank is null.
    pools = [p for s in ordered for p in s["hicache_object_layout"]["pools"]]
    return {
        **first,
        "hicache_object_layout": {**inner, "pools": pools, "pp_rank": None},
    }


def merge_scheduler_info_layouts(infos: Sequence[dict]) -> None:
    """Give every startup info the merged layout, so any entry is representative."""
    if any("hicache_object_layout" in info for info in infos):
        layout = merge_l3_layouts([info.get("hicache_object_layout") for info in infos])
        for info in infos:
            info["hicache_object_layout"] = layout


class HiCacheStorage(ABC):
    """
    HiCacheStorage is a class that provides a generic key-value interface for storing and retrieving KV cache.
    It abstracts the underlying storage mechanism, allowing different implementations to be used.
    """

    def consumes_kv_hints(self) -> bool:
        """Whether lookups and reads should carry request kv_hints in extra_info.

        Off by default: binding storage keys to event IDs rehashes the
        request's prefix on the scheduler. Legacy batch_get() never carries
        them; see HiCacheStorageExtraInfo.extra_info. Keep the answer the
        same on every PP rank: buffer_only PP prefetch tickets carry PP0's
        hint metadata, so a later stage that opts in alone gets none there.
        """
        return False

    # A backend that keys objects by its own rank (not by the shared object)
    # must back up on every rank, even where is_storage_writer elects one
    # writer for rank-replicated KV such as MLA.
    requires_rank_local_backup = False
    # Optional per-backup handler for TP writers. Its submit() returns how many
    # tokens this batch adds to the contiguous prefix, even after a local miss.
    begin_shared_backup = None
    # Where HiCache does elect one writer, the backend keys MHA draft and
    # draft-SWA pools by rank, so every rank backs them up (see
    # HybridCacheController.should_backup).
    rank_keyed_mha_drafts = False

    # Opt-in: the backend reports its own residency as KV events, published
    # by the scheduler's KV event publisher. The value must be identical on
    # every rank and fixed for the backend's lifetime: it adds a column to the
    # HiCache cross-rank sync and, when any rank has events, an object gather
    # over the attention groups. Such a backend must be configured at launch
    # (no runtime attach or detach) and requires PP=1 and no DCP.
    publishes_kv_events = False
    # Which attention shard this rank's events describe, in
    # [0, kv_event_shard_count), and how many shards must all hold a page
    # before it is published. Ranks whose shard is out of range (e.g.
    # replicas of a shard) are ignored, but the publishing rank (attention
    # TP and CP rank 0) must be in range: its events carry the identities.
    kv_event_shard = 0
    kv_event_shard_count = 1

    def pending_kv_events(self) -> int:
        """Count events queued for take_kv_events(); called each sync step."""
        return 0

    def take_kv_events(self) -> list:
        """Hand over queued residency events, from the scheduler thread.

        Only single-page BlockStored/BlockRemoved built from the
        "kv_event_metadata" this backend received, with ownership set to the
        backend's name (see BlockStored.ownership) and medium to its tier. A
        page is published once every attention shard has stored it, and
        removed once any shard has removed it.
        """
        return []

    def get_kv_hint_source(self) -> Optional[dict]:
        """Describe this rank's backend-owned router source, without starting IO.

        Describes configured addresses, not socket readiness or residency.
        Return None without one; only the owner rank of a shared source
        reports it. Keys: "dp_rank" (int), "capabilities" (list of str, e.g.
        "router_hint"), "source_control_endpoint" ("tcp://host:port"), and,
        for a backend that publishes KV events, "cache_owner_id" (str, the
        identity its events belong to; the event topic is derived from it).
        """
        return None

    # todo, the page size of storage backend does not have to be the same as the same as host memory pool
    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self.mem_pool_host = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if not hasattr(self, "registered_pools"):
            self.registered_pools = {}
        self.registered_pools[host_pool_name] = host_pool

    def register_unified_sidecar(
        self,
        pool_name: str,
        suffixes: List[str],
        chunk_spans: List[tuple[int, int]],
    ) -> None:
        """Name a hybrid sidecar pool's objects under the unified key scheme.

        ``suffixes`` and ``chunk_spans`` pair like ``unified_suffixes`` and
        ``unified_chunk_spans``; called before the pool's v2 registration.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support hybrid sidecar pools under "
            "the unified key scheme."
        )

    def on_host_pools_registered(self) -> None:
        """The initial host-pool registration burst is over: the anchor pool
        (``register_mem_pool_host``) and every host pool group entry
        (``register_mem_host_pool_v2``). Fires once per attach; pools
        registered later (dynamic sidecars) arrive through v2 alone and do
        not re-fire it. Backends that must finalize once the pool set is
        known -- e.g. register with a remote cache manager whose spec cannot
        be amended -- should do so here; raising fails the attach.
        """

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        """Check which cache pages exist in storage, respecting per-pool hit policies.

        Longest-prefix semantics
        Extra-pool hit policies (``PoolTransfer.hit_policy``)
        ------------------------------------------------------
        Each ``PoolTransfer`` in ``pool_transfers`` describes a secondary
        cache pool (e.g. Mamba SSM states) that must be co-present with the
        KV pages.  The final ``final_pages`` is the minimum across all pools,
        so a missing auxiliary page shrinks the usable prefix.

        - ``"all_pages"`` (default):  every page in [0, kv_hit) must exist
          for this pool.  Used for pools that are required for every token
          in the prefix (e.g. DeepSeek DSA pool).

        - ``"trailing_pages"``:  only the *last* ``len(transfer.keys)`` pages
          of the KV prefix need to exist.  Used for pools whose data covers
          only the tail of a prefix (e.g. Mamba/SWA Pool).

        Returns
        -------
        PoolTransferResult
            ``kv_hit_pages`` = length of the usable KV prefix.
            ``extra_pool_hit_pages`` maps each pool name to the number of pages
            that were found.
        """
        raise NotImplementedError()

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Read data from storage into host memory for each PoolTransfer.

        Returns a dict mapping pool name to a per-entry success list.
        """
        raise NotImplementedError()

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Write data from host memory to storage for each PoolTransfer.

        Returns a dict mapping pool name to a per-entry success list.
        """
        raise NotImplementedError()

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """
        Retrieve values for multiple keys.
        Returns a list of booleans indicating success for each key.
        """
        pass

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """
        Store multiple key-value pairs.
        Returns a list of booleans indicating success for each key.
        """
        pass

    @abstractmethod
    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        """
        Retrieve the value associated with the given key.
        Returns None if the key does not exist.
        """
        pass

    # TODO: Deprecate
    @abstractmethod
    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None] | int:
        """
        Retrieve values for multiple keys.
        Returns a list of tensors or None for each key.
        """
        pass

    @abstractmethod
    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        """
        Store the value associated with the given key.
        Returns True if the operation was successful, False otherwise.
        """
        pass

    # TODO: Deprecate
    @abstractmethod
    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        """
        Store multiple key-value pairs.
        Returns True if all operations were successful, False otherwise.
        """
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """
        Check if the key exists in the storage.
        Returns True if the key exists, False otherwise.
        """
        pass

    # TODO: Use a finer-grained return type (e.g., List[bool])
    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        """
        Check if the keys exist in the storage.
        return the number of consecutive existing keys from the start.
        Can be overridden by subclasses for more efficient implementation.
        """
        for i in range(len(keys)):
            if not self.exists(keys[i]):
                return i
        return len(keys)

    def clear(self) -> None:
        pass

    def close(self) -> None:
        pass

    def get_stats(self):
        return None


class MetadataCache:
    def __init__(self, ttl_seconds: float):
        self.ttl_seconds = ttl_seconds
        # key -> monotonic timestamp
        self.cache: dict[str, float] = {}
        self.lock = threading.Lock()

    def add(self, key: str):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = time.monotonic()

    def remove(self, key: str):
        with self.lock:
            self.cache.pop(key, None)

    def contains(self, key: str) -> bool:
        with self.lock:
            if key not in self.cache:
                return False
            if self.ttl_seconds == -1.0:
                return True
            if time.monotonic() - self.cache[key] > self.ttl_seconds:
                del self.cache[key]
                return False
            return True

    def clear(self):
        with self.lock:
            self.cache.clear()


def _maybe_wrap_hicache_storage_failure_injector(
    backend: HiCacheStorage,
) -> HiCacheStorage:
    """Wrap storage with random delay/failure injection when test env vars are set."""
    random_delay_limit = envs.SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY.get()
    failure_prob = envs.SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE.get()
    if random_delay_limit is None and failure_prob is None:
        return backend
    assert random_delay_limit is None or random_delay_limit >= 0
    assert failure_prob is None or 0 <= failure_prob <= 1
    logger.info(
        "HiCache storage test injector enabled "
        f"(random_delay_limit={random_delay_limit or 0.0}s, "
        f"failure_prob={failure_prob or 0.0})"
    )
    return HiCacheStorageFailureInjector(
        backend,
        random_delay_limit or 0.0,
        failure_prob or 0.0,
    )


class HiCacheStorageFailureInjector(HiCacheStorage):
    """Proxy that injects random delay and failures before each storage API call."""

    _backend: HiCacheStorage
    _random_delay_limit: float
    _failure_prob: float
    _thread_local = threading.local()

    def __init__(
        self,
        backend: HiCacheStorage,
        random_delay_limit: float,
        failure_prob: float,
    ):
        self._backend = backend
        self._random_delay_limit = random_delay_limit
        self._failure_prob = failure_prob

    def _thread_local_random(self) -> random.Random:
        # We cannot use random.uniform() or random.random() directly, because
        # TP/PP ranks have the same random seed at startup, so they would produce
        # the same sequence of random numbers here.  We expect TP/PP ranks behave
        # differently by injecting random failures and delays, in order to expose
        # potential bugs.
        if not hasattr(self._thread_local, "random"):
            self._thread_local.random = random.Random()
        return self._thread_local.random

    def _inject_delay(self, func_name: str) -> None:
        if self._random_delay_limit > 0:
            r = self._thread_local_random()
            delay_secs = r.uniform(0.0, self._random_delay_limit)
            logger.debug(f"Inject delay {delay_secs}s in {func_name}")
            time.sleep(delay_secs)

    def _inject_failure(self, func_name: str) -> bool:
        if self._failure_prob > 0:
            r = self._thread_local_random()
            if r.random() < self._failure_prob:
                logger.debug(f"Inject failure in {func_name}")
                return True
        return False

    def consumes_kv_hints(self) -> bool:
        return self._backend.consumes_kv_hints()

    @property
    def begin_shared_backup(self):
        return self._backend.begin_shared_backup

    @property
    def requires_rank_local_backup(self) -> bool:
        return self._backend.requires_rank_local_backup

    @property
    def rank_keyed_mha_drafts(self) -> bool:
        return self._backend.rank_keyed_mha_drafts

    @property
    def publishes_kv_events(self) -> bool:
        return self._backend.publishes_kv_events

    @property
    def kv_event_shard(self) -> int:
        return self._backend.kv_event_shard

    @property
    def kv_event_shard_count(self) -> int:
        return self._backend.kv_event_shard_count

    def pending_kv_events(self) -> int:
        return self._backend.pending_kv_events()

    def take_kv_events(self) -> list:
        return self._backend.take_kv_events()

    def get_kv_hint_source(self) -> Optional[dict]:
        return self._backend.get_kv_hint_source()

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self._backend.register_mem_pool_host(mem_pool_host)

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        self._backend.register_mem_host_pool_v2(host_pool, host_pool_name)

    def register_unified_sidecar(
        self,
        pool_name: str,
        suffixes: List[str],
        chunk_spans: List[tuple[int, int]],
    ) -> None:
        self._backend.register_unified_sidecar(pool_name, suffixes, chunk_spans)

    def on_host_pools_registered(self, **kwargs) -> None:
        self._backend.on_host_pools_registered(**kwargs)

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        func_name = "batch_exists_v2"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return PoolTransferResult.empty()
        return self._backend.batch_exists_v2(keys, pool_transfers, extra_info)

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        func_name = "batch_get_v2"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return {
                transfer.name: [False] * len(transfer.keys or [])
                for transfer in transfers
            }
        return self._backend.batch_get_v2(transfers, extra_info)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        func_name = "batch_set_v2"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return {
                transfer.name: [False] * len(transfer.keys or [])
                for transfer in transfers
            }
        return self._backend.batch_set_v2(transfers, extra_info)

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        func_name = "batch_get_v1"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return [False] * len(keys)
        return self._backend.batch_get_v1(keys, host_indices, extra_info)

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        func_name = "batch_set_v1"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return [False] * len(keys)
        return self._backend.batch_set_v1(keys, host_indices, extra_info)

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        func_name = "get"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return None
        return self._backend.get(key, target_location, target_sizes)

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None] | int:
        func_name = "batch_get"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return [None] * len(keys)
        return self._backend.batch_get(keys, target_locations, target_sizes)

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        func_name = "set"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return False
        return self._backend.set(key, value, target_location, target_sizes)

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        func_name = "batch_set"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return False
        return self._backend.batch_set(keys, values, target_locations, target_sizes)

    def exists(self, key: str) -> bool:
        func_name = "exists"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return False
        return self._backend.exists(key)

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        func_name = "batch_exists"
        self._inject_delay(func_name)
        if self._inject_failure(func_name):
            return 0
        return self._backend.batch_exists(keys, extra_info)

    def clear(self) -> None:
        return self._backend.clear()

    def get_stats(self):
        return self._backend.get_stats()

    def close(self):
        self._backend.close()


class HiCacheFile(HiCacheStorage):
    def _init_config_suffix(self, storage_config: HiCacheStorageConfig) -> None:
        """Derive the per-deployment key suffix from the storage config."""
        self._unified_suffixes = None
        self._unified_chunk_sizes = {}
        self._unified_chunk_spans = storage_config.unified_chunk_spans
        self._unified_pool_plans = storage_config.unified_pool_plans
        if self._unified_pool_plans is not None:
            self._init_pool_plans(storage_config)
            return
        if storage_config.unified_suffixes is not None:
            # The chunk coordinate replaces the whole rank/pp/cp suffix family;
            # model identity lives inside the namespace digest.
            suffixes = storage_config.unified_suffixes
            if not suffixes or len(set(suffixes)) != len(suffixes):
                raise ValueError(
                    "Unified storage suffixes must be nonempty and unique."
                )
            if storage_config.dcp_size != 1:
                raise ValueError("Unified storage requires full pages without DCP.")
            if self._unified_chunk_spans is None:
                if len(suffixes) != 1:
                    raise ValueError("Unified multichunk storage requires chunk spans.")
            else:
                if len(self._unified_chunk_spans) != len(suffixes):
                    raise ValueError("Each unified suffix requires one chunk span.")
                end = 0
                for offset, length in sorted(self._unified_chunk_spans):
                    if (
                        type(offset) is not int
                        or type(length) is not int
                        or offset != end
                        or length <= 0
                    ):
                        raise ValueError(
                            "Unified chunk spans must cover the page without gaps or overlap."
                        )
                    end = offset + length
                self._unified_chunk_spans = tuple(self._unified_chunk_spans)
            self._unified_suffixes = tuple(f"_{suffix}" for suffix in suffixes)
            if self._unified_chunk_spans is not None:
                self._unified_chunk_sizes = dict(
                    zip(
                        self._unified_suffixes,
                        (length for _, length in self._unified_chunk_spans),
                    )
                )
            self.config_suffix = self._unified_suffixes[0]
            # Unified keys currently support only a single KV pool, without
            # TP-sharded sidecars. Keep all key lookups in its chunk namespace.
            self.tp_config_suffix = self.config_suffix
            return
        if self._unified_chunk_spans is not None:
            raise ValueError("Unified chunk spans require unified storage suffixes.")
        model_name = storage_config.model_name
        model_name = "-".join(model_name.split("/")) if model_name else ""
        shard_suffix = ""
        if storage_config.pp_size > 1:
            shard_suffix += f"_{storage_config.pp_size}_{storage_config.pp_rank}"
        # Under NSA context parallel each CP rank holds a disjoint slice of
        # every page, so give each rank its own file key to avoid a cross-rank
        # write race.
        if storage_config.attn_cp_size > 1:
            shard_suffix += (
                f"_cp{storage_config.attn_cp_rank}_{storage_config.attn_cp_size}"
            )
        # MLA KV is replicated across TP ranks and shares one file per page;
        # TP-sharded state is keyed by tp_config_suffix instead.
        self.tp_config_suffix = (
            f"_{model_name}_{storage_config.tp_rank}_{storage_config.tp_size}"
            f"{shard_suffix}"
        )
        self.config_suffix = (
            f"_{model_name}{shard_suffix}"
            if storage_config.is_rank_replicated
            else self.tp_config_suffix
        )
        # The controller includes the logical KV dtype and any storage_format_tag
        # in model_name. Other layout differences still need extra_backend_tag.
        if storage_config.dcp_size > 1:
            # Equivalent MLA shards in different DCP groups share a file.
            dcp_suffix = (
                f"_tp{storage_config.tp_size}_dcp{storage_config.dcp_rank}_{storage_config.dcp_size}"
                f"_page{storage_config.logical_page_size}"
            )
            self.config_suffix += dcp_suffix
            self.tp_config_suffix += dcp_suffix

    def _init_pool_plans(self, storage_config: HiCacheStorageConfig) -> None:
        if storage_config.dcp_size != 1:
            raise ValueError("Unified storage requires full pages without DCP.")
        if PoolName.KV not in self._unified_pool_plans:
            raise ValueError("Unified pool plans require the KV anchor plan.")
        suffixes = []
        for name, plan in self._unified_pool_plans.items():
            if plan.chunk_spans == ((0, 0),) and name != PoolName.KV:
                raise ValueError("Only the logical KV anchor can use an empty marker.")
            for suffix, (_, length) in zip(plan.suffixes, plan.chunk_spans):
                suffixed = f"_{suffix}"
                suffixes.append(suffixed)
                self._unified_chunk_sizes[suffixed] = length
        if len(set(suffixes)) != len(suffixes):
            raise ValueError("Unified storage suffixes must be unique across pools.")
        self._unified_suffixes = tuple(suffixes)
        self.config_suffix = f"_{self._unified_pool_plans[PoolName.KV].suffixes[0]}"
        self.tp_config_suffix = self.config_suffix

    def __init__(
        self, storage_config: HiCacheStorageConfig, file_path: str = "/tmp/hicache"
    ):
        self.file_path = (
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.get()
            or (storage_config.extra_config or {}).get("file_storage_path")
            or file_path
        )

        self._init_config_suffix(storage_config)
        tp_rank = storage_config.tp_rank
        attn_cp_rank = storage_config.attn_cp_rank

        if not os.path.exists(self.file_path) and tp_rank == 0 and attn_cp_rank == 0:
            os.makedirs(self.file_path, exist_ok=True)
            logger.info(f"Created HiCacheFile storage directory at {self.file_path}")

        # Metadata cache positive lookup toggle & TTL
        enable_cache_raw = None
        if storage_config.extra_config:
            enable_cache_raw = storage_config.extra_config.get("enable_metadata_cache")
        if enable_cache_raw is None:
            enable_cache_raw = (
                envs.SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE.get()
            )

        self.enable_metadata_cache = bool(enable_cache_raw)

        if self.enable_metadata_cache:
            ttl_raw = None
            if storage_config.extra_config:
                ttl_raw = storage_config.extra_config.get("metadata_ttl")
            if ttl_raw is None:
                ttl_raw = envs.SGLANG_HICACHE_FILE_BACKEND_METADATA_TTL.get()

            self.metadata_ttl = float(ttl_raw) if ttl_raw is not None else 5.0
            self.metadata_cache = MetadataCache(self.metadata_ttl)
            self._scan_existing_files_to_metadata_cache()
        else:
            self.metadata_cache = None

        # All LRU / size accounting and disk eviction lives in the evictor so
        # this backend stays a thin raw-bytes store. Imported lazily: the storage
        # package __init__ pulls in the backend factory, which imports this
        # module, so a top-level import here would be circular.
        from sglang.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

        if self._unified_suffixes is not None:
            owned_suffixes = (
                self._unified_suffixes if storage_config.is_storage_writer else ()
            )
        else:
            # Each rank owns its TP-sharded state; selected DCP writers
            # also own their shared MLA shard files.
            owned_suffixes = (self.tp_config_suffix,)
            if storage_config.is_rank_replicated and storage_config.is_storage_writer:
                owned_suffixes += (self.config_suffix,)
        self._evictor = LRUFileEvictor(
            self.file_path,
            owned_suffixes=owned_suffixes,
            tp_rank=tp_rank,
            allow_eviction=not storage_config.kv_sharded_store,
            extra_config=storage_config.extra_config,
            on_evict=(
                self.metadata_cache.remove if self.metadata_cache is not None else None
            ),
        )
        # Per-pool (shape, dtype) captured once at registration so runtime reads
        # reuse unpinned thread-local scratch buffers instead of calling
        # get_dummy_flat_data_page() (torch.zeros(..., pin_memory=True) -> cudaHostAlloc).
        self._pool_page_specs: dict[str, tuple[torch.Size, torch.dtype]] = {}
        self._read_tls = threading.local()
        workers_raw = (storage_config.extra_config or {}).get("io_workers")
        if workers_raw is None:
            workers_raw = envs.SGLANG_HICACHE_FILE_IO_WORKERS.get()
        self._io_workers = max(1, int(workers_raw))
        self._io_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self._io_workers,
                thread_name_prefix=f"hicache_file_io_tp{tp_rank}",
            )
            if self._io_workers > 1
            else None
        )

    def _validate_unified_page_bytes(self, page_bytes: int) -> None:
        if self._unified_chunk_spans is not None:
            expected = sum(length for _, length in self._unified_chunk_spans)
            if page_bytes != expected:
                raise ValueError(
                    f"Unified chunk spans cover {expected} bytes, but the page has {page_bytes}."
                )

    def _cache_pool_page_spec(self, pool_name, host_pool: HostKVCache) -> torch.Tensor:
        dummy = host_pool.get_dummy_flat_data_page()
        self._pool_page_specs[pool_name] = (dummy.shape, dummy.dtype)
        return dummy

    def _get_read_scratch(self, pool_name, host_pool: HostKVCache) -> torch.Tensor:
        spec = self._pool_page_specs.get(pool_name)
        if spec is None:
            dummy = self._cache_pool_page_spec(pool_name, host_pool)
            spec = (dummy.shape, dummy.dtype)
        bufs = getattr(self._read_tls, "bufs", None)
        if bufs is None:
            bufs = {}
            self._read_tls.bufs = bufs
        key = (pool_name, spec)
        buf = bufs.get(key)
        if buf is None:
            shape, dtype = spec
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=False)
            bufs[key] = buf
        return buf

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        if not hasattr(self, "registered_pools"):
            self.registered_pools = {}
        self.registered_pools[PoolName.KV] = mem_pool_host
        if self._unified_pool_plans is not None:
            dummy = self._cache_pool_page_spec(PoolName.KV, mem_pool_host)
            self._validate_pool_page_bytes(PoolName.KV, dummy)
        else:
            if hasattr(mem_pool_host, "get_dummy_flat_data_page"):
                self._cache_pool_page_spec(PoolName.KV, mem_pool_host)
            if self._unified_chunk_spans is not None:
                self._validate_unified_page_bytes(
                    mem_pool_host.page_unified_layout.bytes_per_page
                )
        super().register_mem_pool_host(mem_pool_host)

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if self._unified_pool_plans is not None:
            dummy = self._cache_pool_page_spec(host_pool_name, host_pool)
            self._validate_pool_page_bytes(host_pool_name, dummy)
        else:
            if hasattr(host_pool, "get_dummy_flat_data_page"):
                self._cache_pool_page_spec(host_pool_name, host_pool)
            if self._unified_suffixes is not None:
                if host_pool_name != PoolName.KV:
                    raise NotImplementedError(
                        "Unified file storage does not support sidecar pools."
                    )
                if self._unified_chunk_spans is not None:
                    self._validate_unified_page_bytes(
                        host_pool.page_unified_layout.bytes_per_page
                    )
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

    def _validate_pool_page_bytes(self, name: str, page: torch.Tensor) -> None:
        plan = self._unified_pool_plans.get(name)
        if plan is None:
            raise ValueError(f"Missing unified storage plan for pool {name}.")
        if page.nbytes != plan.page_bytes:
            raise ValueError(
                f"Unified pool {name} chunks cover {plan.page_bytes} bytes, "
                f"but the page has {page.nbytes} bytes."
            )

    def _page_chunks(self, key: str, page: torch.Tensor, pool_name=PoolName.KV):
        if self._unified_pool_plans is not None:
            self._validate_pool_page_bytes(pool_name, page)
            plan = self._unified_pool_plans[pool_name]
            data = page.contiguous().view(torch.uint8).reshape(-1)
            return [
                (key + f"_{suffix}", data[offset : offset + length])
                for suffix, (offset, length) in zip(plan.suffixes, plan.chunk_spans)
            ]
        self._validate_unified_page_bytes(page.numel() * page.element_size())
        data = page.contiguous().view(torch.uint8).reshape(-1)
        spans = self._unified_chunk_spans or ((0, data.numel()),)
        return [
            (key + suffix, data[offset : offset + length])
            for suffix, (offset, length) in zip(self._unified_suffixes, spans)
        ]

    def _get_suffixed_key(self, key: str) -> str:
        # Mamba state is TP-sharded even when the model's MLA KV is replicated.
        if key.endswith(f".{PoolName.MAMBA.value}"):
            return key + self.tp_config_suffix
        return key + self.config_suffix

    def _get_component_key(self, key: str, component_name: Optional[str] = None) -> str:
        if component_name is None or component_name in ("__default__", PoolName.KV):
            return self._get_suffixed_key(key)
        return self._get_suffixed_key(self._log_key(component_name, key))

    def _get_component_keys(self, key: str, component_name: Optional[str] = None):
        if self._unified_pool_plans is not None:
            if component_name in (None, "__default__"):
                component_name = PoolName.KV
            plan = self._unified_pool_plans[component_name]
            return tuple(f"{key}_{suffix}" for suffix in plan.suffixes)
        if self._unified_suffixes is None:
            return (self._get_component_key(key, component_name),)
        if component_name not in (None, "__default__", PoolName.KV):
            raise NotImplementedError(
                "Unified file storage does not support sidecar pools."
            )
        return tuple(key + suffix for suffix in self._unified_suffixes)

    def _scan_existing_files_to_metadata_cache(self) -> None:
        try:
            names = os.listdir(self.file_path)
        except FileNotFoundError:
            return
        for fn in names:
            if not fn.endswith(".bin"):
                continue
            stem = fn[:-4]
            # Only files belonging to this rank/model.
            if stem.endswith(
                self._unified_suffixes or (self.config_suffix, self.tp_config_suffix)
            ):
                self.metadata_cache.add(stem)

    def get(
        self,
        key: str,
        target_location: torch.Tensor,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        return self._get_page(key, target_location)

    def _get_page(self, key: str, target_location: torch.Tensor, pool_name=PoolName.KV):
        if self._unified_suffixes is None:
            return self._get_file(self._get_suffixed_key(key), target_location)
        # Do not expose a partially restored page if any chunk is missing,
        # truncated, or evicted between the existence check and the read.
        scratch = torch.empty_like(
            target_location, memory_format=torch.contiguous_format
        )
        for suffixed, chunk in self._page_chunks(key, scratch, pool_name):
            if self._get_file(suffixed, chunk) is None:
                return None
        target_location.copy_(scratch)
        return target_location

    def _get_file(self, suffixed: str, target_location: torch.Tensor):
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
        try:
            expected = target_location.numel() * target_location.element_size()
            read_tensor = (
                target_location
                if target_location.is_contiguous()
                else torch.empty_like(
                    target_location, memory_format=torch.contiguous_format
                )
            )
            with open(tensor_path, "rb", buffering=0) as f:
                if os.fstat(f.fileno()).st_size != expected:
                    raise IOError(f"Incorrect object size for {suffixed}")
                buf = memoryview(
                    read_tensor.reshape(-1).view(torch.uint8).numpy()
                ).cast("B")
                total_read = 0
                while total_read < expected:
                    n = f.readinto(buf[total_read:])
                    if not n:
                        raise IOError(f"Short read for {suffixed}")
                    total_read += n
            if read_tensor is not target_location:
                target_location.copy_(read_tensor)
            self._evictor.touch(suffixed, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return target_location
        except OSError:
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            logger.warning(f"Failed to fetch {suffixed} from HiCacheFile storage.")
            return None

    def batch_get(
        self,
        keys: List[str],
        target_locations: List[torch.Tensor],
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        return [
            self.get(key, target_location)
            for key, target_location in zip(
                keys, target_locations or [None] * len(keys)
            )
        ]

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        return self._set_page(key, value)

    def _set_page(self, key: str, value: torch.Tensor, pool_name=PoolName.KV) -> bool:
        if self._unified_suffixes is None:
            return self._set_file(self._get_suffixed_key(key), value)
        for suffixed, chunk in self._page_chunks(key, value, pool_name):
            if not self._set_file(suffixed, chunk):
                return False
        # A small LRU cap may have evicted an earlier chunk while publishing
        # a later one. Partial pages must not be acknowledged as complete.
        return all(
            self._file_exists(stem) for stem in self._get_component_keys(key, pool_name)
        )

    def _set_file(self, suffixed: str, value: torch.Tensor) -> bool:
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")

        # Fast path: same key already on disk. Refresh recency and skip rewrite.
        if self._file_exists(suffixed):
            logger.debug(f"Key {suffixed} already exists. Skipped.")
            self._evictor.touch(suffixed, tensor_path)
            return True

        tmp_path = None
        reserved = False
        try:
            value_bytes = value.numel() * value.element_size()
            # Ask the evictor to admit + reserve disk space (evicting if needed).
            if not self._evictor.reserve(suffixed, value_bytes, key=suffixed):
                return False
            reserved = True

            tmp_path = os.path.join(self.file_path, f".{uuid.uuid4().hex}.tmp")
            raw = memoryview(value.contiguous().view(dtype=torch.uint8).numpy())
            with open(tmp_path, "wb", buffering=0) as f:
                written = 0
                total = raw.nbytes
                while written < total:
                    n = f.write(raw[written:])
                    if not n:
                        raise IOError(f"Short write for {suffixed}")
                    written += n
            os.replace(tmp_path, tensor_path)
            self._evictor.commit(suffixed)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
        except Exception as e:
            logger.error(f"Failed to save tensor {suffixed}: {e}")
            # Roll back the reservation and clean up any half-written file.
            if reserved:
                self._evictor.abort(suffixed)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            return False

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        for key, value in zip(keys, values):
            if not self.set(key, value):
                return False
        return True

    def exists(self, key: str) -> bool:
        return all(self._file_exists(stem) for stem in self._get_component_keys(key))

    def _file_exists(self, key: str) -> bool:
        # Unified chunks may be shared with a differently sharded deployment,
        # whose evictor cannot invalidate this instance's metadata cache.
        if (
            self._unified_suffixes is None
            and self.metadata_cache is not None
            and self.metadata_cache.contains(key)
        ):
            return True
        tensor_path = os.path.join(self.file_path, f"{key}.bin")
        if self._unified_suffixes is not None:
            try:
                size = os.stat(tensor_path).st_size
                found = all(
                    size == expected
                    for suffix, expected in self._unified_chunk_sizes.items()
                    if key.endswith(suffix)
                )
            except OSError:
                found = False
        else:
            found = os.path.exists(tensor_path)
        if found:
            if self.metadata_cache is not None:
                self.metadata_cache.add(key)
            return True
        if self.metadata_cache is not None:
            self.metadata_cache.remove(key)
        return False

    def _collect_existing_component_keys(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ) -> Set[str]:
        target_files = {
            f"{stem}.bin" for key in keys for stem in self._get_component_keys(key)
        }
        for transfer in pool_transfers or []:
            for key in keys:
                target_files.update(
                    f"{stem}.bin"
                    for stem in self._get_component_keys(key, transfer.name)
                )

        if self._unified_suffixes is not None:
            return {
                filename
                for filename in target_files
                if self._file_exists(filename[:-4])
            }

        if self.metadata_cache is None:
            return {
                filename
                for filename in target_files
                if os.path.isfile(os.path.join(self.file_path, filename))
            }

        existing_files = set()
        for filename in target_files:
            stem = filename[:-4]
            if self.metadata_cache.contains(stem):
                existing_files.add(filename)
            else:
                path = os.path.join(self.file_path, filename)
                if os.path.exists(path):
                    self.metadata_cache.add(stem)
                    existing_files.add(filename)
        return existing_files

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        existing_files = self._collect_existing_component_keys(keys, pool_transfers)

        def has_component(page_idx: int, name: str) -> bool:
            return all(
                f"{stem}.bin" in existing_files
                for stem in self._get_component_keys(keys[page_idx], name)
            )

        # Longest contiguous KV prefix present in storage.
        kv_pages = next(
            (i for i in range(len(keys)) if not has_component(i, PoolName.KV)),
            len(keys),
        )

        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))

        for transfer in pool_transfers or []:
            if not restorable:
                break
            name = transfer.name
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (i for i in range(kv_pages) if not has_component(i, name)), kv_pages
                )
                pool_restorable = set(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                pool_restorable = set()
                for prefix_len in range(1, kv_pages + 1):
                    if all(
                        has_component(i, name)
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        pool_restorable.add(prefix_len)
                boundary = max(pool_restorable, default=0)
            else:
                raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")
            if boundary:
                hit_count[name] = boundary
            restorable = [p for p in restorable if p in pool_restorable]

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(final_pages, hit_count, restorable)

    def _log_key(self, pool_name: str, key: str) -> str:
        return key if pool_name == PoolName.KV else f"{key}.{pool_name}"

    def _read_page(self, pool_name: str, key: str, host_pool, page_offset: int) -> bool:
        """Read one page from storage into host_pool at page_offset."""
        scratch = self._get_read_scratch(pool_name, host_pool)
        if self._unified_pool_plans is not None:
            data_page = self._get_page(key, scratch, pool_name)
        else:
            storage_key = self._log_key(pool_name, key)
            data_page = self.get(storage_key, scratch)
        if data_page is None:
            return False
        host_pool.set_from_flat_data_page(page_offset, data_page)
        return True

    def _write_page(
        self, pool_name: str, key: str, host_pool, page_offset: int
    ) -> bool:
        """Write one page from host_pool at page_offset to storage as raw bytes."""
        data_page = host_pool.get_data_page(page_offset, flat=True)
        if self._unified_pool_plans is not None:
            return self._set_page(key, data_page, pool_name)
        storage_key = self._log_key(pool_name, key)
        return self.set(storage_key, data_page)

    def _batch_io_v2(self, transfers: List[PoolTransfer], op_fn):
        results: dict[str, List[bool]] = {}
        tasks: list[tuple[str, int, str, Any, int]] = []
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            page_size = l3_page_span(host_pool)
            expected = len(keys) * page_size
            host_indices = transfer.host_indices

            if host_indices is None or host_indices.numel() != expected:
                logger.error(
                    "%s indices length mismatch for %s: expected %s, got %s",
                    op_fn.__name__,
                    transfer.name,
                    expected,
                    host_indices.numel() if host_indices is not None else 0,
                )
                results[transfer.name] = [False] * len(keys)
                continue

            results[transfer.name] = [False] * len(keys)
            if not keys:
                continue
            offsets = host_indices[::page_size].tolist()
            for i, (key, offset) in enumerate(zip(keys, offsets)):
                tasks.append((transfer.name, i, key, host_pool, int(offset)))

        if not tasks:
            return results

        executor = self._io_executor
        if executor is not None and len(tasks) > 1:
            num_workers = min(self._io_workers, len(tasks))
            chunk_size = (len(tasks) + num_workers - 1) // num_workers

            def _run_chunk(chunk):
                return [
                    (t_name, idx, op_fn(t_name, key, hp, off))
                    for t_name, idx, key, hp, off in chunk
                ]

            futures = []
            try:
                for s in range(0, len(tasks), chunk_size):
                    futures.append(
                        executor.submit(_run_chunk, tasks[s : s + chunk_size])
                    )
            finally:
                if futures:
                    wait(futures)
            for fut in futures:
                for t_name, idx, ok in fut.result():
                    results[t_name][idx] = ok
        else:
            for t_name, idx, key, hp, off in tasks:
                results[t_name][idx] = op_fn(t_name, key, hp, off)
        return results

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self.batch_get_v2(
            [PoolTransfer(name=PoolName.KV, keys=keys, host_indices=host_indices)],
            extra_info=extra_info,
        )[PoolName.KV]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self.batch_set_v2(
            [PoolTransfer(name=PoolName.KV, keys=keys, host_indices=host_indices)],
            extra_info=extra_info,
        )[PoolName.KV]

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, self._read_page)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, self._write_page)

    def close(self) -> None:
        if self._io_executor is not None:
            self._io_executor.shutdown(wait=True)
            self._io_executor = None

    def clear(self) -> bool:
        try:
            for filename in os.listdir(self.file_path):
                file_path = os.path.join(self.file_path, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
            self._evictor.clear()
            if self.metadata_cache is not None:
                self.metadata_cache.clear()
            logger.info("Cleared all entries in HiCacheFile storage.")
            return True
        except Exception as e:
            logger.error(f"Failed to clear HiCacheFile storage: {e}")
            return False


class HiCacheEngramStorage(ABC):
    """Storage for one immutable Engram byte-row table.

    This is independent of the KV page/key interface. Models own row IDs,
    dtypes, scales and collectives; the backend owns the table and its transfers.
    Initialize after weight loading and warm up lookup before graph capture.
    """

    @abstractmethod
    def initialize(self, rows: torch.Tensor) -> None:
        """Copy a CPU uint8 [num_rows, row_bytes] matrix into owned storage."""

    @abstractmethod
    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Return uint8 [*ids.shape, row_bytes] on the IDs' device.

        IDs are int32/int64 table-local rows; -1 produces a zero row. CPU lookup
        is synchronous; CUDA lookup is ordered on the caller's current stream
        and supports graph replay after warmup. The caller orders cross-stream
        consumers and keeps the table alive until GPU work and graphs finish.
        """

    @abstractmethod
    def close(self) -> None:
        """Release storage after all lookups and captured graphs have finished."""
