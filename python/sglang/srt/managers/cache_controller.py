from __future__ import annotations

"""
Copyright 2023-2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


import logging
import os
from collections import deque
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, Callable, List, NamedTuple, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
    count_pool_hits,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
    from sglang.srt.mem_cache.pool_host import HostKVCache

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.mem_cache.hicache_key_scheme import (
    UnifiedKVPlan,
    namespace_digest,
    normalize_dtype,
    plan_unified_kv,
)
from sglang.srt.mem_cache.kv.memory.views import MLAKVView
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.speculative import post_verify_late_join
from sglang.srt.utils import get_device_module
from sglang.srt.utils.common import is_pin_memory_available

logger = logging.getLogger(__name__)


def _env_flag(name: str) -> bool:
    """EnvBool's spelling, read from os.environ: the switch stays out of environ.py."""
    value = os.environ.get(name, "").strip().lower()
    if value in ("", "false", "0", "no", "n"):
        return False
    if value in ("true", "1", "yes", "y"):
        return True
    raise ValueError(f'{name}="{value}" is not a valid boolean value')


# Default off: start_loading's index move (HiCache load-back only) stages pageable
# host indices through pinned memory. Backups, write_back evictions and retraction
# moves keep the pageable copy: .pin_memory() there cost more than it saved.
_HICACHE_PINNED_INDEX_H2D = _env_flag("SGLANG_OPT_HICACHE_PINNED_INDEX_H2D")
_hicache_pinned_index_logged = False
# Load-back stagings so far, their .pin_memory() seconds and the longest one.
_hicache_pinned_index_stats = [0, 0.0, 0.0]
_HICACHE_PINNED_INDEX_REPORT_EVERY = 1024

# Default off: SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED. start_loading only enqueues. Its index move
# takes the pinned staging below (as SGLANG_OPT_HICACHE_PINNED_INDEX_H2D does), and the Mamba
# side-state rows are read on the load stream (pool_host/slot_state_copy.py), so it never waits for
# the schedule or load stream, both fenced on the in-flight forward.
_HICACHE_LOAD_BACK_DEVICE_ORDERED = _env_flag("SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED")
# Host time of start_loading per load-back under that switch: [count, seconds, max seconds] over
# the current window of _HICACHE_PINNED_INDEX_REPORT_EVERY load-backs, and the process total.
_load_back_host_stats = [0, 0.0, 0.0, 0]


def _note_load_back_host_time(seconds: float, num_tokens: int) -> None:
    stats = _load_back_host_stats
    stats[3] += 1
    if stats[3] == 1:
        logger.info(
            "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED: load-back host indices staged through "
            "pinned memory; start_loading enqueues only (first load-back: %d tokens, %.3f ms host)",
            num_tokens,
            seconds * 1e3,
        )
    stats[0] += 1
    stats[1] += seconds
    stats[2] = max(stats[2], seconds)
    if stats[0] == _HICACHE_PINNED_INDEX_REPORT_EVERY:
        logger.info(
            "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED: %d load-backs, start_loading host "
            "%.3f ms mean, %.3f ms max over the last %d",
            stats[3],
            stats[1] * 1e3 / stats[0],
            stats[2] * 1e3,
            stats[0],
        )
        stats[0], stats[1], stats[2] = 0, 0.0, 0.0


# Default off: SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE. A write-back copy reads rows the radix tree
# got at an insert; only forwards already enqueued on the forward stream at that insert can still
# write them. The copy waits on an event recorded there at the latest insert (note_release) instead
# of on the whole stream, so it overlaps forwards launched after it. Before the first insert, or
# for a controller no radix cache marks, the stock fence.
_HICACHE_WRITE_BACK_RELEASE_FENCE = _env_flag("SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE")
# A post-verify commit (late join) writes only running requests' Mamba state; a copy of these
# token-indexed pools reads none of it.
_RELEASE_FENCE_TOKEN_POOLS = (PoolName.KV, PoolName.INDEXER)
# [copies whose release event had completed at submit, still pending, whole-stream fence, releases,
#  copies that skipped the post-verify late-join wait]
_release_fence_stats = [0, 0, 0, 0, 0]
_RELEASE_FENCE_REPORT_EVERY = 64
# Default off: SGLANG_S11_WRITE_BACK_INDEX_STREAM (with the release fence). The copy's start event
# and index preparation (merge, host-index move) go to the engine's index stream, which waits only
# on the producers of the victims' device values (tagged in components/full.py), so the copy is
# no longer queued behind the schedule stream, itself behind the in-flight forward.
_S11_INDEX_STREAM = _env_flag("SGLANG_S11_WRITE_BACK_INDEX_STREAM")
# [copies on the index stream, of them waiting on a value producer, fell back: untagged value,
#  fell back: no release event / other pools]
_s11_stats = [0, 0, 0, 0]
# Bench only, unsafe in general: treat untagged values (the Rust tree core's, which carry no
# producer tag) as ready. Prices the upper bound; SGLANG_S11_VERIFY=N checks the first N copies.
_S11_ORACLE = _env_flag("SGLANG_S11_ORACLE_VALUES_READY")
_S11_VERIFY = [int(os.environ.get("SGLANG_S11_VERIFY", "0") or 0), 0, 0, 0]  # left, done, idx bad, kv bad
# Default off: SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE (with the release fence and the Rust tree core).
# Each release (note_release) is a mark (tree value epoch then, forward-stream event). A copy waits on
# the first mark taken after every device value of its victims existed, not on the latest one: the
# victims' forward writers were enqueued before the insert that made the value, so before that mark.
# LRU victims' marks have long completed, so the copy stops waiting on the forward in flight. A value
# made by a load-back is covered by that load's own finish event (load marks, start_loading). A value
# newer than the latest mark keeps the latest release event. On a server where the post-verify late
# join never runs (PD), S11 also takes ops with other pools (Mamba) onto the index stream.
_VICTIM_FENCE = _env_flag("SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE")
# [copies with no wait, waited on a pending mark older than the latest, fell back to the latest
#  release event, waited on a pending load-back, S11 ops with other pools]
_victim_fence_stats = [0, 0, 0, 0, 0]
# Debug, host-synchronizing: the first N copies the victim fence let run ahead of the latest release
# event are compared page by page with a second copy of the same rows in the stock order.
# [left, compared copies, pages compared, pages that differ, pages not comparable]
_VICTIM_VERIFY = [int(os.environ.get("SGLANG_HICACHE_VICTIM_FENCE_VERIFY", "0") or 0), 0, 0, 0, 0]


def _note_s11(kind: int) -> None:
    stats = _s11_stats
    stats[kind] += 1
    total = stats[0] + stats[2] + stats[3]
    if total == 1 or total % _RELEASE_FENCE_REPORT_EVERY == 0:
        logger.info(
            "SGLANG_S11_WRITE_BACK_INDEX_STREAM: %d write-back copies: %d prepared on the index "
            "stream (%d waited on a value producer), %d stock (untagged value), %d stock (no "
            "release event or other pools)",
            total,
            stats[0],
            stats[1],
            stats[2],
            stats[3],
        )


def _note_release_fence(kind: int, pool_transfers=None) -> None:
    stats = _release_fence_stats
    stats[kind] += 1
    copies = stats[0] + stats[1] + stats[2]
    if kind < 3 and (copies == 1 or copies % _RELEASE_FENCE_REPORT_EVERY == 0):
        logger.info(
            "SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE: %d write-back copies: %d behind a completed "
            "release event, %d behind a pending one, %d behind the forward stream, %d without the "
            "post-verify wait; %d releases%s%s",
            copies,
            stats[0],
            stats[1],
            stats[2],
            stats[4],
            stats[3],
            "" if not pool_transfers else f" (pools {[t.name for t in pool_transfers]})",
            ""
            if not _VICTIM_FENCE
            else "; victim fence: %d no wait, %d waited on an older mark, %d fell back to the "
            "latest, %d waited on a load-back, %d S11 ops with other pools" % tuple(_victim_fence_stats),
        )


def _stage_pinned(host_indices: torch.Tensor, device) -> bool:
    """Whether ``host_indices`` is pageable host memory that pinned memory can
    stage for ``device``; the first staging logs once per process."""
    global _hicache_pinned_index_logged
    if host_indices.device.type != "cpu" or host_indices.is_pinned():
        return False
    if not is_pin_memory_available(device):
        return False
    if not _hicache_pinned_index_logged:
        _hicache_pinned_index_logged = True
        logger.info(
            "SGLANG_OPT_HICACHE_PINNED_INDEX_H2D: HiCache load-back host indices staged "
            "through pinned memory before the H2D copy; backups and evictions keep the "
            "pageable copy (first: %d indices, %d bytes)",
            host_indices.numel(),
            host_indices.numel() * host_indices.element_size(),
        )
    return True


def _pin_load_indices(host_indices: torch.Tensor) -> torch.Tensor:
    """``host_indices.pin_memory()``, timed; reports the host cost every
    _HICACHE_PINNED_INDEX_REPORT_EVERY stagings."""
    start = time.perf_counter()
    pinned = host_indices.pin_memory()
    elapsed = time.perf_counter() - start
    stats = _hicache_pinned_index_stats
    stats[0] += 1
    stats[1] += elapsed
    stats[2] = max(stats[2], elapsed)
    if stats[0] % _HICACHE_PINNED_INDEX_REPORT_EVERY == 0:
        logger.info(
            "SGLANG_OPT_HICACHE_PINNED_INDEX_H2D: %d load-back stagings, "
            "pin_memory %.1f ms total, %.3f ms mean, %.3f ms max",
            stats[0],
            stats[1] * 1e3,
            stats[1] * 1e3 / stats[0],
            stats[2] * 1e3,
        )
    return pinned


device_module = get_device_module()


def storage_model_name(
    model_name: Optional[str], host_pool: HostKVCache | LogicalHostPool
) -> Optional[str]:
    """The model name storage backends key pages on, tagged with the host
    pool's page format when it has one of its own."""
    tag = host_pool.storage_format_tag
    if tag is None:
        return model_name
    return f"{model_name}-{tag}" if model_name else tag


_state_first_wait_logged = False


class LayerLoadingEvent:
    def __init__(self, num_layers: int):
        self._num_layers = num_layers
        self.load_events = [device_module.Event() for _ in range(num_layers)]
        self.start_event = device_module.Event()  # start event on controller stream
        # Recorded by a state-first load once every state layer is issued.
        self.state_event = device_module.Event()
        self.state_recorded = False

    def complete(self, layer_index: int):
        assert 0 <= layer_index < self._num_layers
        self.load_events[layer_index].record()

    def wait(self, layer_index: int):
        device_module.current_stream().wait_event(self.load_events[layer_index])

    def complete_state(self):
        self.state_event.record()
        self.state_recorded = True

    def wait_state(self) -> bool:
        """Wait for the state part alone; False when this load did not record it."""
        if not self.state_recorded:
            return False
        device_module.current_stream().wait_event(self.state_event)
        return True

    @property
    def finish_event(self):
        return self.load_events[-1]


class LayerDoneCounter:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # extra producer and consumer counters for overlap mode
        self.num_counters = 3
        self.events = [LayerLoadingEvent(num_layers) for _ in range(self.num_counters)]
        self.producer_index = -1
        self.consumer_index = -1

    def update_producer(self):
        self.producer_index = (self.producer_index + 1) % self.num_counters
        assert self.events[self.producer_index].finish_event.query(), (
            "Producer finish event should be ready before being reused."
        )
        return self.producer_index

    def set_consumer(self, index: int):
        self.consumer_index = index

    def wait_until(self, threshold: int):
        if self.consumer_index < 0:
            return
        self.events[self.consumer_index].wait(threshold)

    def wait_for_state(self) -> bool:
        """Wait for the consumed load's state part; False when it was not loaded state-first."""
        global _state_first_wait_logged
        if self.consumer_index < 0:
            return False
        waited = self.events[self.consumer_index].wait_state()
        if waited and not _state_first_wait_logged:
            _state_first_wait_logged = True
            logger.info(
                "HiCache load-back: a state copy-on-write waited on the state part alone"
            )
        return waited

    def reset(self):
        self.producer_index = -1
        self.consumer_index = -1


class CacheOperation:
    counter = 0

    def __init__(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        node_id: int,
        priority: Optional[int] = None,
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ):
        self.host_indices = host_indices
        self.device_indices = device_indices
        self.node_ids = [node_id]
        self.data = None
        self.pool_transfers = pool_transfers

        self.id = CacheOperation.counter
        CacheOperation.counter += 1
        # default priority is the order of creation
        self.priority = priority if priority is not None else self.id

    @staticmethod
    def _merge_pool_transfers(
        ops: List[CacheOperation],
    ) -> Optional[List[PoolTransfer]]:
        grouped: dict[tuple[PoolName, Optional[PoolName]], List[PoolTransfer]] = {}
        for op in ops:
            for transfer in op.pool_transfers or []:
                grouped.setdefault(
                    (transfer.name, transfer.indices_from_pool), []
                ).append(transfer)
        if not grouped:
            return None

        def cat_or_none(tensors):
            parts = [tensor for tensor in tensors if tensor is not None]
            return torch.cat(parts) if parts else None

        return [
            PoolTransfer(
                name=transfers[0].name,
                host_indices=cat_or_none(t.host_indices for t in transfers),
                device_indices=cat_or_none(t.device_indices for t in transfers),
                keys=[key for t in transfers if t.keys for key in t.keys] or None,
                hit_policy=transfers[0].hit_policy,
                indices_from_pool=transfers[0].indices_from_pool,
            )
            for transfers in grouped.values()
        ]

    @staticmethod
    def merge_ops(ops: List[CacheOperation]) -> CacheOperation:
        assert ops
        if len(ops) == 1:
            return ops[0]
        host_indices = torch.cat([op.host_indices for op in ops])
        device_indices = torch.cat([op.device_indices for op in ops])
        node_ids = []
        priority = min(op.priority for op in ops)
        for op in ops:
            node_ids.extend(op.node_ids)
        merged_op = CacheOperation(
            host_indices,
            device_indices,
            -1,
            priority,
            pool_transfers=CacheOperation._merge_pool_transfers(ops),
        )
        merged_op.node_ids = node_ids
        return merged_op

    def __lt__(self, other: CacheOperation):
        return self.priority < other.priority


class HiCacheAck(NamedTuple):
    start_event: device_module.Event
    finish_event: device_module.Event
    node_ids: List[int]
    num_tokens: int = 0
    timing_enabled: bool = False
    # Tokens transferred per host pool (PoolName value -> count).
    num_tokens_by_pool: Optional[dict[str, int]] = None
    # Total bytes moved by the op across all pools, including draft piggyback
    # and sidecar transfers that the per-pool token counts exclude.
    num_bytes: int = 0


@dataclass
class PrefetchAck:
    """ACK for prefetch operation.

    A sequence of PrefetchAck is sent to the scheduler thread via ack_prefetch_queue,
    indicating progress or completion of the prefetch operation.

    For example, a prefetch operation may results into the following sequence of PrefetchAck:

    1. PrefetchAck(completed_tokens = 128)
    2. PrefetchAck(completed_tokens = 256)
    3. PrefetchAck(pool_hits={INDEXER: 256})
    4. PrefetchAck(completed_req = True)

    The last PrefetchAck always specifies completed_req = True.
    """

    rid: str
    operation: PrefetchOperation
    # Number of hits in KV pool.
    completed_tokens: Optional[int] = None
    # Number of hits in extra pools.
    pool_hits: Optional[dict[str, int]] = None
    completed_req: Optional[bool] = None


class StorageOperation:
    counter = 0

    def __init__(
        self,
        host_indices: Optional[torch.Tensor],
        token_ids: List[int],
        last_hash: Optional[str] = None,
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
    ):
        self.host_indices = host_indices
        self.token_ids = token_ids
        self.last_hash = last_hash
        self.completed_tokens = 0
        self.hash_value = hash_value if hash_value is not None else []
        self.prefix_keys = prefix_keys
        # Full queried page-hash chain, set by _storage_hit_query before
        # hash_value is truncated to the hit boundary; the tail is the
        # absence signal that invalidates buffer-mode existence beliefs.
        self.all_hash_values: Optional[List[str]] = None
        # Prefetch-outcome accounting, set at enqueue by the tree cache.
        self.stats_requested_tokens = 0
        # Absolute token offset at which this storage-prefetched span starts.
        self.storage_start = 0

        self.id = StorageOperation.counter
        StorageOperation.counter += 1

    def __lt__(self, other: StorageOperation):
        return self.id < other.id


# Buffer-mode staging budgets. Prefetch staging is latency-critical
# (wait_complete gates TTFT), so loads may fill the pool up to this fraction
# before new prefetches are declined.
HICACHE_LOAD_POOL_USAGE_FRACTION = 0.9
# Write-staging floor: writes are deferrable, so the flush gate grows the
# write window dynamically into whatever load staging is not using.
HICACHE_WRITE_STAGING_POOL_FRACTION = 0.2


class PrefetchOperation(StorageOperation):
    def __init__(
        self,
        request_id: str,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
    ):
        self.request_id = request_id

        self._lock = threading.Lock()
        self._terminated_flag = False
        self.storage_hit_count = 0
        self.start_time = time.monotonic()

        super().__init__(None, token_ids, last_hash, prefix_keys=prefix_keys)

    def mark_terminate(self):
        with self._lock:
            self._terminated_flag = True

    def is_terminated(self) -> bool:
        with self._lock:
            return self._terminated_flag


class HiCacheController:
    # True only inside start_loading's index move under SGLANG_OPT_HICACHE_PINNED_INDEX_H2D or
    # SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED.
    _pinned_index_load: bool = False
    # Set from SGLANG_ENABLE_HICACHE_STATE_FIRST_LOAD in __init__.
    state_first_load: bool = False

    def __init__(
        self,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        mem_pool_host: HostKVCache,
        page_size: int,
        tp_group: torch.distributed.ProcessGroup,
        load_cache_event: threading.Event,
        attn_cp_group: Optional[torch.distributed.ProcessGroup] = None,
        attn_tp_group: Optional[torch.distributed.ProcessGroup] = None,
        pp_group: Optional[torch.distributed.ProcessGroup] = None,
        write_policy: str = "write_through_selective",
        io_backend: str = "",
        storage_backend: Optional[str] = None,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        enable_storage_metrics: bool = False,
        host_memory_mode: str = "cache",
    ):
        self.tp_group = tp_group
        self.host_memory_mode = host_memory_mode
        self.attn_cp_group = attn_cp_group
        self.attn_tp_group = attn_tp_group
        self.pp_group = pp_group
        self.prefetch_hits_sync_groups: List[torch.distributed.ProcessGroup] = []
        self.prefetch_completion_sync_groups: List[torch.distributed.ProcessGroup] = []
        self.mem_pool_device_allocator = token_to_kv_pool_allocator
        mem_pool_device = token_to_kv_pool_allocator.get_kvcache()
        # A pool wrapping one token KV view transfers that view's KV.
        inner = mem_pool_device.layer_router.wrapped_view()
        if inner is not None:
            mem_pool_device = inner
        self.mem_pool_device = mem_pool_device
        self.mem_pool_host = mem_pool_host
        self.storage_host_pool = mem_pool_host
        self.write_policy = write_policy
        self.page_size = page_size
        self.io_backend = io_backend
        self.enable_storage = False
        self.storage_backend = None
        self.storage_backend_type = None
        self.enable_storage_metrics = enable_storage_metrics
        # Buffer mode: wired by the tree cache after attach; the load rate
        # limiter subtracts write staging from actual pool usage.
        self.host_write_staged_tokens_fn: Optional[Callable[[], int]] = None

        # Default storage page IO functions (may be overridden by attach).
        self.page_get_func = self._generic_page_get
        self.page_set_func = self._generic_page_set

        # Dedicated stop event for storage background threads (prefetch/backup).
        self.storage_stop_event = threading.Event()

        # Storage control queues, (re)created whenever the storage threads start.
        self.prefetch_buffer: Optional[Queue[PrefetchOperation]] = None
        self.prefetch_sync_queue: Optional[Queue[PrefetchAck]] = None
        self.prefetch_hit_queue: Optional[Queue[StorageOperation]] = None
        self.ack_prefetch_queue = Queue[PrefetchAck]()
        self.ack_backup_queue: Optional[Queue[StorageOperation]] = None
        self.host_mem_release_queue: Optional[Queue[torch.Tensor]] = None

        self.device = self.mem_pool_device.device
        self.transfer_layer_id_max = self.mem_pool_device.layer_num
        self.layer_done_counter = LayerDoneCounter(self.transfer_layer_id_max)
        self.mem_pool_device.register_layer_transfer_counter(self.layer_done_counter)
        # Load the request-state pool's layers first so a state copy-on-write waits on them alone.
        self.state_first_load = envs.SGLANG_ENABLE_HICACHE_STATE_FIRST_LOAD.get()
        if self.state_first_load:
            logger.info("HiCache load-back: state layers load first")

        if write_policy not in [
            "write_through",
            "write_through_selective",
            "write_back",
        ]:
            raise ValueError(f"Invalid write policy: {write_policy}")

        # self.write_queue = PriorityQueue[CacheOperation]()
        self.load_queue: List[CacheOperation] = []
        self.write_queue: List[CacheOperation] = []
        self.ack_load_queue: List[HiCacheAck] = []
        # Set by the scheduler to the forward stream; gate load-back H2D and
        # write D2H behind in-flight forwards (see start_loading, start_writing).
        self.load_fence_stream = None
        self.write_fence_stream = None
        # SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE: the forward stream at the latest release.
        self.release_fence = (
            _HICACHE_WRITE_BACK_RELEASE_FENCE
            and write_policy == "write_back"
            and io_backend == "kernel"
        )
        self._release_event: Optional[torch.cuda.Event] = None
        self._s11_index_stream: Optional[bool] = None if _S11_INDEX_STREAM else False
        # Rust tree core: (node id -> its Full value's epoch, current epoch); marks are
        # (epoch, event recorded on the caller's stream once the epoch read that), in order.
        self.s11_wants_epochs = _S11_INDEX_STREAM
        self._s11_epochs = None
        self._s11_marks: deque = deque()
        self._s11_done_epoch = 0
        # SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: node id -> newest epoch over its device values
        # (bound with the S11 epochs); release and load marks are (epoch, event), in order.
        self.victim_fence = _VICTIM_FENCE and self.release_fence
        if self.victim_fence:
            self.s11_wants_epochs = True
        self._epoch_max = None
        self._release_marks: deque = deque()
        self._release_done_epoch = 0
        self._load_marks: deque = deque()
        self._load_done_epoch = 0
        self._s11_all_pools: Optional[bool] = None
        self._victim_relaxed = False
        self.ack_write_queue: List[HiCacheAck] = []

        self.l2_transfer_engine = L2TransferEngine(io_backend)

        # If a storage backend is provided at startup, treat it as an implicit attach,
        # so init/runtime share the same lifecycle semantics and code paths.
        if storage_backend is not None:
            try:
                self.attach_storage_backend(
                    storage_backend=storage_backend,
                    prefetch_threshold=prefetch_threshold,
                    model_name=model_name,
                    storage_backend_extra_config=storage_backend_extra_config,
                )
            except ValueError as e:
                # Preserve the historical error shape on init for unknown backends.
                raise ValueError(f"Failed to create storage backend: {e}") from e

    def get_attn_cp_rank_and_size(self) -> tuple[int, int]:
        """Derive CP rank/size from the attn_cp process group."""
        if self.attn_cp_group is not None:
            return (
                torch.distributed.get_rank(group=self.attn_cp_group),
                torch.distributed.get_world_size(group=self.attn_cp_group),
            )
        return 0, 1

    def _create_sync_groups(self) -> List[torch.distributed.ProcessGroup]:
        from sglang.srt.distributed.parallel_state import create_custom_parallel_group

        groups: List[torch.distributed.ProcessGroup] = []
        seen_rank_sets = set()

        if self.attn_cp_group is not None or self.attn_tp_group is not None:
            base_groups = [self.attn_cp_group, self.attn_tp_group]
        else:
            base_groups = [self.tp_group]
        if self.pp_group is not None:
            base_groups.append(self.pp_group)

        for group in base_groups:
            if group is None or torch.distributed.get_world_size(group=group) == 1:
                continue
            group_ranks = tuple(torch.distributed.get_process_group_ranks(group))
            if group_ranks in seen_rank_sets:
                continue
            seen_rank_sets.add(group_ranks)
            groups.append(
                create_custom_parallel_group(
                    group_ranks=list(group_ranks), backend="gloo"
                )
            )
        return groups

    def _destroy_sync_groups(
        self, groups: List[torch.distributed.ProcessGroup]
    ) -> None:
        for group in groups:
            try:
                torch.distributed.destroy_process_group(group)
            except Exception:
                pass

    def _all_reduce(
        self,
        tensor: torch.Tensor,
        op,
        groups: List[torch.distributed.ProcessGroup],
    ) -> None:
        for group in groups:
            torch.distributed.all_reduce(tensor, op=op, group=group)

    def _start_storage_threads(self):
        """Start storage prefetch/backup threads and their queues.

        This is used by runtime attach, and also by reset when storage is enabled.
        """
        assert self.enable_storage
        assert not self.storage_stop_event.is_set()

        self.prefetch_thread = threading.Thread(
            target=self.prefetch_thread_func, daemon=True
        )
        self.prefetch_io_aux_thread = threading.Thread(
            target=self.prefetch_io_aux_func, daemon=True
        )
        self.prefetch_sync_thread = threading.Thread(
            target=self.prefetch_sync_thread_func, daemon=True
        )
        self.backup_thread = threading.Thread(
            target=self.backup_thread_func, daemon=True
        )
        self.prefetch_queue = Queue()
        self.backup_queue = Queue()
        self.prefetch_buffer = Queue()
        self.prefetch_sync_queue = Queue()
        self.prefetch_hit_queue = Queue()
        self.ack_prefetch_queue = Queue()
        self.ack_backup_queue = Queue()
        self.host_mem_release_queue = Queue()

        self.prefetch_thread.start()
        self.prefetch_io_aux_thread.start()
        self.prefetch_sync_thread.start()
        self.backup_thread.start()

    def _stop_storage_threads(self):
        """Stop storage prefetch/backup threads and drain internal queues.

        Caller should ensure no in-flight requests.
        """
        # Always request stop. This is safe even when storage is already disabled,
        # and makes detach truly idempotent (previous partial detach may have left
        # threads alive).
        # NOTE: do NOT clear storage_stop_event unless threads have fully stopped; otherwise
        # a still-alive thread may resume and touch released state.
        self.storage_stop_event.set()

        # Best-effort wakeups so threads exit promptly even if blocked on queues.
        try:
            if hasattr(self, "prefetch_queue"):
                self.prefetch_queue.put_nowait(None)
            if hasattr(self, "backup_queue"):
                self.backup_queue.put_nowait(None)
            if hasattr(self, "prefetch_buffer"):
                self.prefetch_buffer.put_nowait(None)
            if hasattr(self, "prefetch_sync_queue"):
                self.prefetch_sync_queue.put_nowait(None)
        except Exception:
            pass

        # Best-effort joins (threads are daemon, but join keeps state clean).
        threads = []
        if hasattr(self, "prefetch_thread"):
            threads.append(self.prefetch_thread)
        if hasattr(self, "backup_thread"):
            threads.append(self.backup_thread)
        if hasattr(self, "prefetch_io_aux_thread"):
            threads.append(self.prefetch_io_aux_thread)
        if hasattr(self, "prefetch_sync_thread"):
            threads.append(self.prefetch_sync_thread)

        for t in threads:
            try:
                t.join(timeout=10)
            except Exception:
                pass

        alive = [t for t in threads if getattr(t, "is_alive", lambda: False)()]
        if alive:
            logger.error(
                "Failed to stop HiCache storage threads cleanly: %s",
                [getattr(t, "name", repr(t)) for t in alive],
            )
            raise RuntimeError("Failed to stop HiCache storage threads cleanly.")

    # A subclass whose attach continues registering host pools after super()
    # returns fires on_host_pools_registered() itself, once.
    _registers_host_pools_after_super_attach = False

    def attach_storage_backend(
        self,
        storage_backend: str,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
    ):
        """Attach (enable) storage backend at runtime.

        Requirement: no in-flight requests. This call is expected to run on the scheduler
        thread (control path), not concurrently with prefetch/backup.
        """
        if self.enable_storage:
            raise RuntimeError("Storage backend already attached.")
        key_scheme = get_memory().hicache_storage_key_scheme
        if key_scheme != "unified" and self.storage_host_pool.layout == "page_unified":
            raise ValueError(
                "The page_unified host layout requires unified storage keys "
                "to distinguish its byte order."
            )
        if key_scheme == "unified" and storage_backend != "file":
            raise NotImplementedError(
                "The unified key scheme supports only the file storage backend."
            )
        if get_parallel().attn_dcp_size > 1:
            if self.host_memory_mode == "buffer_only":
                # Buffer-mode write staging still budgets physical host rows.
                raise NotImplementedError(
                    "HiCache L3 with DCP does not support buffer_only host memory."
                )
            from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
            from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

            if storage_backend not in ("file", "mooncake"):
                raise NotImplementedError(
                    "HiCache L3 with DCP requires file or Mooncake storage."
                )
            if (
                not isinstance(self.storage_host_pool, MLATokenToKVPoolHost)
                or self.storage_host_pool.kv_buffer is None
            ):
                raise NotImplementedError(
                    "HiCache L3 with DCP requires a materialized MLA host pool."
                )
            if self.mem_pool_host is not self.storage_host_pool and any(
                entry.host_pool is not self.storage_host_pool
                and (
                    entry.name != PoolName.MAMBA
                    or not isinstance(entry.host_pool, MambaPoolHost)
                )
                for entry in self.mem_pool_host.entries
            ):
                raise NotImplementedError(
                    "HiCache L3 with DCP supports only MLA KV and optional KDA state."
                )
            if self.storage_host_pool.layout not in (
                "layer_first",
                "page_first",
                "page_first_direct",
            ):
                raise NotImplementedError(
                    "HiCache L3 with DCP requires a generic MLA page layout."
                )

        # Defensive: a previous partial detach may have flipped `enable_storage` but
        # left background threads alive. Attaching on top of them is unsafe.
        try:
            self._stop_storage_threads()
        except Exception as e:
            raise RuntimeError(
                "Cannot attach storage backend: previous detach did not stop storage threads cleanly."
            ) from e

        # Rollback-safe init: if creation fails, keep controller state consistent
        # for future attach attempts.
        self.storage_backend_type = storage_backend
        from sglang.srt.mem_cache.utils import get_hash_str

        self.get_hash_str = get_hash_str
        self.storage_config = self._generate_storage_config(
            model_name, storage_backend_extra_config
        )

        # Use storage backend factory for dynamic backend creation
        from sglang.srt.mem_cache.storage import StorageBackendFactory

        try:
            self.storage_backend = StorageBackendFactory.create_backend(
                storage_backend, self.storage_config, self.storage_host_pool
            )
            self.storage_backend.register_mem_pool_host(self.storage_host_pool)
            if not self._registers_host_pools_after_super_attach:
                self.storage_backend.on_host_pools_registered()

            self.enable_storage = True
            # todo: threshold policy for prefetching
            self.prefetch_threshold = max(prefetch_threshold, self.page_size)
            if self.host_memory_mode == "buffer_only":
                # The whole pool is transient staging; loads may fill it up
                # to this fraction, and the tree's write flush gate yields
                # to live fetch demand (the write fraction is a floor).
                self.prefetch_capacity_limit = int(
                    HICACHE_LOAD_POOL_USAGE_FRACTION * self.mem_pool_host.size
                )
            else:
                # Leave half the pool for write-back. Prefetch occupancy counts
                # logical tokens, not physical rows on each DCP rank.
                self.prefetch_capacity_limit = int(
                    0.5 * self.mem_pool_host.logical_size
                )
            # tracking the number of tokens locked in prefetching, updated by the main scheduler thread
            self.prefetch_tokens_occupied = 0

            # Use dedicated gloo groups so storage prefetch sync is isolated
            # from other collectives and consistent across CPxTP participants.
            self.prefetch_hits_sync_groups = self._create_sync_groups()
            self.prefetch_completion_sync_groups = self._create_sync_groups()

            # Select the get and set functions
            self.page_get_func = self._generic_page_get
            self.page_set_func = self._generic_page_set

            if (
                self.storage_backend_type
                in [
                    "hf3fs",
                    "mooncake",
                    "npu_memcache",
                    "eic",
                    "nixl",
                    "simm",
                    "mori",
                    "tensorcast",
                    "seaweedfs",
                ]
            ) or (
                self.storage_backend_type == "dynamic"
                and bool(self.storage_config.extra_config.get("interface_v1", 0))
            ):
                self.page_get_func = self._page_get_zero_copy
                self.page_set_func = self._page_set_zero_copy

            # Ensure stop_event is clear before starting threads.
            self.storage_stop_event.clear()
            self._start_storage_threads()
        except Exception:
            # Best-effort cleanup for partial init.
            try:
                self._stop_storage_threads()
            except Exception:
                pass
            self._destroy_sync_groups(self.prefetch_hits_sync_groups)
            self._destroy_sync_groups(self.prefetch_completion_sync_groups)
            self.prefetch_hits_sync_groups = []
            self.prefetch_completion_sync_groups = []
            try:
                if (
                    hasattr(self, "storage_backend")
                    and self.storage_backend is not None
                ):
                    if hasattr(self.storage_backend, "close"):
                        self.storage_backend.close()
            except Exception:
                pass
            self.storage_backend = None
            self.storage_backend_type = None
            self.enable_storage = False
            self.page_get_func = self._generic_page_get
            self.page_set_func = self._generic_page_set
            raise

    def detach_storage_backend(self):
        """Detach (disable) storage backend at runtime.

        Requirement: no in-flight requests. This will stop storage threads and release
        the backend instance (best-effort close).
        """
        # Idempotent cleanup: even if `enable_storage` is already False,
        # we may still have leftover resources (threads/backend/process group) from a
        # previous partial detach. We attempt cleanup whenever possible.
        try:
            self._stop_storage_threads()
        except Exception as e:
            # Do not proceed tearing down backend/process group if threads are not
            # fully stopped; otherwise still-alive threads may touch released state.
            # Caller can retry detach.
            logger.exception("Stop storage threads failed: %s", e)
            # IMPORTANT: Do not silently succeed. Upper layers rely on exceptions here
            # to avoid flipping `enable_storage` flags while threads are still alive.
            raise RuntimeError("Stop storage threads failed; detach aborted.") from e

        # Best-effort destroy process groups created for storage ops.
        self._destroy_sync_groups(
            self.prefetch_hits_sync_groups + self.prefetch_completion_sync_groups
        )
        self.prefetch_hits_sync_groups = []
        self.prefetch_completion_sync_groups = []

        # Best-effort close (some backends rely on GC/destructor).
        try:
            if (
                hasattr(self, "storage_backend")
                and self.storage_backend is not None
                and hasattr(self.storage_backend, "close")
            ):
                self.storage_backend.close()
        except Exception:
            logger.exception("Failed to close storage backend cleanly.")

        self.storage_backend = None
        self.storage_backend_type = None
        self.enable_storage = False
        self.page_get_func = self._generic_page_get
        self.page_set_func = self._generic_page_set
        # Now it's safe to clear the stop event for future re-attach.
        self.storage_stop_event.clear()

    @property
    def backup_skip(self) -> bool:
        return not self.storage_config.is_storage_writer

    def _generate_storage_config(
        self,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
    ):
        if storage_backend_extra_config is None:
            storage_backend_extra_config = {}

        parallel = get_parallel()
        if is_dp_attention_enabled():
            tp_rank = parallel.attn_tp_rank
            tp_size = parallel.attn_tp_size
            dp_rank = parallel.attn_dp_rank
        else:
            tp_rank = parallel.tp_rank
            tp_size = parallel.tp_size
            dp_rank = 0

        # DeepSeekV4TokenToKVPool has compressed MLA-style rank-replicated cache
        # data. storage only needs rank 0 to write it back.
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

        is_mla_model = isinstance(self.mem_pool_device, MLAKVView)
        is_compressed_mla_model = isinstance(
            self.mem_pool_device, DeepSeekV4TokenToKVPool
        )
        is_rank_replicated = is_mla_model or is_compressed_mla_model
        # Least Common Multiple among heterogeneous tp size
        tp_lcm_size = storage_backend_extra_config.pop("tp_lcm_size", None)
        should_split_heads = False

        if tp_lcm_size:
            assert tp_lcm_size % tp_size == 0, (
                "tp_lcm_size must be divisible by tp_size."
            )
            should_split_heads = (
                not is_rank_replicated
                and self.mem_pool_host.layout == "page_head"
                and tp_lcm_size > tp_size
            )

        attn_cp_rank, attn_cp_size = self.get_attn_cp_rank_and_size()
        dcp_size = get_parallel().attn_dcp_size
        model_name = storage_model_name(model_name, self.storage_host_pool)
        unified_plan = self._build_unified_plan(model_name, attn_cp_size)
        unified_chunk_spans = None
        if unified_plan is not None:
            # Keys are layer-major/head-minor; the physical page is head-major.
            # Keep each key paired with its byte span instead of slicing pages
            # consecutively in key order.
            layout = self.storage_host_pool.page_unified_layout
            unified_chunk_spans = [
                layout.chunk_span(layer_range, head_group)
                for layer_range in unified_plan.layer_ranges
                for head_group in range(unified_plan.head_group_num)
            ]

        return HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=parallel.pp_rank,
            pp_size=parallel.pp_size,
            attn_cp_rank=attn_cp_rank,
            attn_cp_size=attn_cp_size,
            # TODO(hzh): Rename is_mla_model to is_rank_replicated.
            is_mla_model=is_rank_replicated,
            enable_storage_metrics=self.enable_storage_metrics,
            is_page_first_layout=self.mem_pool_host.layout == "page_first",
            model_name=model_name,
            tp_lcm_size=tp_lcm_size,
            should_split_heads=should_split_heads,
            dp_rank=dp_rank,
            extra_config=storage_backend_extra_config,
            unified_suffixes=(unified_plan.suffixes if unified_plan else None),
            unified_chunk_spans=unified_chunk_spans,
            dcp_size=dcp_size,
            dcp_rank=get_parallel().attn_dcp_rank,
            logical_page_size=self.page_size if dcp_size > 1 else None,
        )

    def _build_unified_plan(
        self, model_name: Optional[str], attn_cp_size: int
    ) -> Optional[UnifiedKVPlan]:
        """Pair topology-free chunk coordinates with local page ranges."""
        memory = get_memory()
        if memory.hicache_storage_key_scheme != "unified":
            return None
        parallel = get_parallel()
        host_pool = self.storage_host_pool
        if (
            len(getattr(self.mem_pool_host, "entries", [])) > 1
            or getattr(host_pool, "page_unified_layout", None) is None
        ):
            raise NotImplementedError(
                "The unified key scheme requires a single page_unified KV pool; "
                "composite and sidecar pools are not supported."
            )
        if host_pool.layer_num != host_pool.end_layer - host_pool.start_layer:
            raise NotImplementedError(
                "The unified key scheme requires contiguous model layers "
                "without packed draft layers."
            )
        # Host pools retain physical buffer descriptors, not the device pool.
        # A hybrid controller can wrap a different pool than its storage anchor.
        anchor_entry = getattr(self.mem_pool_host, "anchor_entry", None)
        device_pool = (
            anchor_entry.device_pool
            if anchor_entry is not None
            else self.mem_pool_device
        )
        if getattr(host_pool, "dcp_size", 1) > 1:
            raise NotImplementedError(
                "The unified key scheme does not support decode context "
                "parallelism: storage objects must contain full pages."
            )
        plan = plan_unified_kv(
            model_id=model_name or "",
            # Logical KV dtype, not the storage view: fp8 variants all store as
            # uint8 but must land in distinct keyspaces.
            dtype=normalize_dtype(device_pool.dtype),
            page_size=self.page_size,
            rank_replicated=isinstance(device_pool, MLAKVView),
            local_kv_heads=getattr(host_pool, "head_num", 0),
            attn_tp_rank=parallel.attn_tp_rank,
            attn_tp_size=parallel.attn_tp_size,
            attn_cp_size=attn_cp_size,
            start_layer=host_pool.start_layer,
            end_layer=host_pool.end_layer,
            is_final_stage=parallel.pp_rank == parallel.pp_size - 1,
            head_group=memory.hicache_storage_head_partition,
            layer_partition=memory.hicache_storage_layer_partition,
        )
        # The pool was sized from the same server arg before any backend
        # attached; if the two disagree the objects would not match their keys.
        pool_groups = getattr(host_pool, "head_group_num", 1)
        if plan.head_group_num != pool_groups:
            raise ValueError(
                f"the unified plan cuts {plan.head_group_num} head groups but "
                f"the host pool was allocated with {pool_groups}."
            )
        logger.info(
            "HiCache unified L3 keys: namespace=%s chunks=%s",
            namespace_digest(plan.namespace),
            plan.suffixes,
        )
        return plan

    def reset(self):
        # Reuse detach's queue wakeups and bounded joins, and fail if any
        # storage thread remains alive before clearing shared state.
        self._stop_storage_threads()

        self.write_queue.clear()
        self.load_queue.clear()
        self.ack_write_queue.clear()
        self.ack_load_queue.clear()
        if self.enable_storage:
            self.prefetch_queue.queue.clear()
            self.backup_queue.queue.clear()
            self.prefetch_buffer.queue.clear()
            self.prefetch_sync_queue.queue.clear()
            self.prefetch_hit_queue.queue.clear()
            self.ack_prefetch_queue.queue.clear()
            self.ack_backup_queue.queue.clear()
            self.host_mem_release_queue.queue.clear()
            self.prefetch_tokens_occupied = 0

        self.storage_stop_event.clear()

        if self.enable_storage:
            self.prefetch_thread = threading.Thread(
                target=self.prefetch_thread_func, daemon=True
            )
            self.prefetch_io_aux_thread = threading.Thread(
                target=self.prefetch_io_aux_func, daemon=True
            )
            self.prefetch_sync_thread = threading.Thread(
                target=self.prefetch_sync_thread_func, daemon=True
            )
            self.backup_thread = threading.Thread(
                target=self.backup_thread_func, daemon=True
            )
            self.prefetch_thread.start()
            self.prefetch_io_aux_thread.start()
            self.prefetch_sync_thread.start()
            self.backup_thread.start()

    def has_inflight_device_transfers(self) -> bool:
        """Whether queued or unacknowledged L2 transfers still use device rows."""
        return bool(
            self.write_queue
            or self.load_queue
            or self.ack_write_queue
            or self.ack_load_queue
        )

    def write(
        self,
        device_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[List[PoolTransfer]] = None,
    ) -> Optional[torch.Tensor]:
        """
        Back up KV caches from device memory to host memory.
        """
        if extra_pools:
            raise ValueError("Side-pool transfers require HybridCacheController.")
        host_indices = self.mem_pool_host.alloc(len(device_indices))
        if host_indices is None:
            return None
        self.write_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        self.start_writing()
        return host_indices

    def note_release(self) -> None:
        """SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE: rows the radix tree gets now are written
        only by forwards already enqueued on the forward stream; mark that point."""
        if self.write_fence_stream is None:
            return
        event = torch.cuda.Event()
        event.record(self.write_fence_stream)
        self._release_event = event
        _note_release_fence(3)
        if self._epoch_max:
            marks = self._release_marks
            while marks and marks[0][1].query():
                self._release_done_epoch = marks.popleft()[0]
            marks.append((self._s11_epochs[1](), event))

    def _victim_cover(self, ops) -> tuple:
        """SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: (release event to wait on or None, load event
        to wait on or None) for a copy of ``ops``' victims. Fallback: (latest release event, None)."""
        latest = self._release_event
        self._victim_relaxed = False
        if not self._epoch_max or latest is None:
            _victim_fence_stats[2] += 1
            return latest, None
        epoch, any_node = 0, False
        for op in ops:
            for node_id in op.node_ids:
                any_node = True
                try:
                    e = self._epoch_max(node_id) if node_id >= 0 else -1
                except KeyError:  # no longer a live node: its values are unknown
                    e = -1
                if e < 0:
                    _victim_fence_stats[2] += 1
                    return latest, None
                epoch = max(epoch, e)
        if not any_node:
            _victim_fence_stats[2] += 1
            return latest, None
        # A queued load-back's values exist before its copy is enqueued; their nodes stay locked
        # until the load is acknowledged, so eviction never picks them. No event covers such a
        # load yet: report it and keep today's fence (which does not cover it either).
        if self.load_queue:
            queued = {n for load in self.load_queue for n in load.node_ids if n >= 0}
            hit = queued.intersection(n for op in ops for n in op.node_ids)
            if hit:
                logger.error(
                    "SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: write-back of nodes %s whose "
                    "load-back is queued but not submitted",
                    sorted(hit)[:8],
                )
                _victim_fence_stats[2] += 1
                return latest, None
        load_wait = None
        marks = self._load_marks
        while marks and marks[0][1].query():
            self._load_done_epoch = marks.popleft()[0]
        if epoch > self._load_done_epoch:
            for mark_epoch, event in marks:
                if mark_epoch >= epoch:
                    load_wait = event
                    break
        if load_wait is not None:
            _victim_fence_stats[3] += 1
        marks = self._release_marks
        while marks and marks[0][1].query():
            self._release_done_epoch = marks.popleft()[0]
        if epoch <= self._release_done_epoch:
            _victim_fence_stats[0] += 1
            self._victim_relaxed = True
            return None, load_wait
        for mark_epoch, event in marks:
            if mark_epoch >= epoch:
                if event is latest:
                    _victim_fence_stats[2] += 1
                else:
                    _victim_fence_stats[1] += 1
                    self._victim_relaxed = True
                return event, load_wait
        _victim_fence_stats[2] += 1
        return latest, load_wait

    def start_writing(self) -> None:
        if len(self.write_queue) == 0:
            return
        if self._s11_index_stream is not False and self._start_writing_on_index_stream():
            return

        op = CacheOperation.merge_ops(self.write_queue)
        host_indices, device_indices, pool_transfers = self._move_write_operation(op)
        self.write_queue.clear()

        if self.write_fence_stream is not None:
            # The copy may read KV a forward is still writing: under overlap
            # scheduling a finished request is cached while the next forward
            # writes its last token, and an evicted SWA page can belong to an
            # unfinished checkpoint. Later forwards still overlap with the copy.
            release_event = self._release_event
            if release_event is not None and self.victim_fence:
                stream = self.l2_transfer_engine.device_to_host_stream
                cover, load_wait = self._victim_cover([op])
                if cover is not None:
                    stream.wait_event(cover)
                if load_wait is not None:
                    stream.wait_event(load_wait)
                _note_release_fence(
                    0 if cover is None or cover.query() else 1, pool_transfers
                )
            elif release_event is not None:
                self.l2_transfer_engine.device_to_host_stream.wait_event(release_event)
                _note_release_fence(0 if release_event.query() else 1, pool_transfers)
            else:
                self.l2_transfer_engine.device_to_host_stream.wait_stream(
                    self.write_fence_stream
                )
                if self.release_fence:
                    _note_release_fence(2)
        else:
            release_event = None
        # A backup may read state a late-joined post-verify commit still writes.
        if release_event is not None and all(
            t.name in _RELEASE_FENCE_TOKEN_POOLS for t in pool_transfers or ()
        ):
            _note_release_fence(4)
        else:
            post_verify_late_join.wait(
                "hicache_write", stream=self.l2_transfer_engine.device_to_host_stream
            )

        transfers = self._l2_transfers(host_indices, device_indices, pool_transfers)
        completion = self.l2_transfer_engine.submit_device_to_host(transfers)
        if self._victim_relaxed and _VICTIM_VERIFY[0] > 0:
            self._victim_verify(transfers, completion)
        self._enqueue_write_ack(op, completion)

    def _victim_verify(self, transfers, completion) -> None:
        """SGLANG_HICACHE_VICTIM_FENCE_VERIFY (debug, host-synchronizing): snapshot the host rows
        the copy wrote, copy the same rows again behind the whole forward stream and the current
        stream (the stock order), and count the pages whose bytes differ. Runs before the demote,
        so the device rows are still the victims'."""
        _VICTIM_VERIFY[0] -= 1
        self._victim_relaxed = False
        completion.finish_event.synchronize()
        pages = []
        for t in transfers:
            step = max(int(getattr(t.host_pool, "page_size", 1) or 1), 1)
            for index in t.host_indices.to("cpu", torch.int64)[::step].tolist():
                try:
                    pages.append((t.host_pool, index, t.host_pool.get_data_page(index).clone()))
                except NotImplementedError:
                    _VICTIM_VERIFY[4] += 1
        engine = self.l2_transfer_engine
        engine.device_to_host_stream.wait_stream(self.write_fence_stream)
        engine.device_to_host_stream.wait_stream(torch.cuda.current_stream())
        engine.submit_device_to_host(transfers).finish_event.synchronize()
        bad = sum(not torch.equal(before, pool.get_data_page(index)) for pool, index, before in pages)
        v = _VICTIM_VERIFY
        v[1] += 1
        v[2] += len(pages)
        v[3] += bad
        logger.info(
            "SGLANG_HICACHE_VICTIM_FENCE_VERIFY copy %d: %d transfers (%s), %d host pages compared "
            "with a stock-order copy, %d differ; totals: %d pages, %d differ, %d not comparable",
            v[1], len(transfers), ",".join(type(t.host_pool).__name__ for t in transfers),
            len(pages), bad, v[2], v[3], v[4],
        )

    def _s11_static_ok(self) -> bool:
        """Index preparation reads only the victims' values: no id translation through a table
        the schedule stream may update, no shared host layout, no shard ownership split."""
        from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout

        if not (self.release_fence and self.io_backend == "kernel"):
            return False
        if getattr(self, "is_kv_sharded", False):
            return False
        entries = getattr(self.mem_pool_host, "entries", None)
        if entries is None:
            return not uses_shared_host_layout(self.mem_pool_host)
        return all(
            e.device_translate is None and not uses_shared_host_layout(e.host_pool)
            for e in entries
        )

    def s11_step(self, tree_core) -> None:
        """Once per scheduler step (check_hicache_events): bind the tree core's value epochs,
        then mark the current (schedule) stream if tree values were made since the last mark."""
        if self._s11_epochs is None:
            binding = getattr(tree_core, "_binding", None)
            per_node = getattr(binding, "device_value_epoch", None)
            now = getattr(binding, "device_value_epoch_now", None)
            self._s11_epochs = (per_node, now) if per_node and now else False
            logger.info(
                "SGLANG_S11_WRITE_BACK_INDEX_STREAM: tree value epochs %s",
                "bound (Rust tree core)" if self._s11_epochs else "unavailable",
            )
            if self.victim_fence:
                epoch_max = getattr(binding, "device_value_epoch_max", None)
                self._epoch_max = epoch_max if epoch_max and self._s11_epochs else False
                logger.info(
                    "SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: %s",
                    "on (release marks by tree value epoch)"
                    if self._epoch_max
                    else "off: the tree core has no device_value_epoch_max (latest release event)",
                )
        if self._s11_epochs and _S11_INDEX_STREAM:
            self._s11_mark()

    def _s11_mark(self) -> torch.cuda.Event:
        now = self._s11_epochs[1]()
        marks = self._s11_marks
        if marks and marks[-1][0] >= now:
            return marks[-1][1]
        event = torch.cuda.Event()
        event.record()
        marks.append((now, event))
        return event

    def _s11_epoch_wait(self, epoch: int):
        """None when every value up to ``epoch`` exists on the device, else the mark's event
        that covers it (tree values are made on the caller's stream, which the marks follow)."""
        marks = self._s11_marks
        while marks and marks[0][1].query():
            self._s11_done_epoch = marks.popleft()[0]
        if epoch <= self._s11_done_epoch:
            return None
        for mark_epoch, event in marks:
            if mark_epoch >= epoch:
                return event
        return self._s11_mark()

    def _s11_takes_all_pools(self) -> bool:
        """SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: S11 refuses ops with other pools only because a
        post-verify late join may still write their state. Where it can never run (it refuses
        this process, e.g. any PD server), those ops take the index stream too."""
        if self._s11_all_pools is None:
            refusal = None
            if self.victim_fence:
                refusal = post_verify_late_join.late_join_refusal()
            self._s11_all_pools = refusal is not None
            if self.victim_fence:
                logger.info(
                    "SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE: S11 index stream %s",
                    f"takes every pool (post-verify late join off: {refusal})"
                    if self._s11_all_pools
                    else "keeps refusing other pools (the post-verify late join can run here)",
                )
        return self._s11_all_pools

    def _start_writing_on_index_stream(self) -> bool:
        """SGLANG_S11_WRITE_BACK_INDEX_STREAM: submit the queued write-back with its index
        preparation and start event on the engine's index stream. The index stream waits on the
        producer event of every device value the ops read; the copy waits on the release event
        (the forward-stream writers) as under the release fence. False, with nothing done, when
        a value's producer is unknown or the copy needs the stock fences."""
        if self._s11_index_stream is None:
            self._s11_index_stream = self._s11_static_ok()
            logger.info(
                "SGLANG_S11_WRITE_BACK_INDEX_STREAM: %s",
                "on" if self._s11_index_stream else "off (needs the release fence, kernel "
                "I/O, untranslated device ids and unshared host layouts)",
            )
            if not self._s11_index_stream:
                return False
        from sglang.srt.mem_cache.unified_cache.components import full as _full

        value_wait = getattr(_full, "s11_value_wait", None)

        release_event = self._release_event
        ops = list(self.write_queue)
        other_pools = any(
            t.name not in _RELEASE_FENCE_TOKEN_POOLS
            for op in ops
            for t in op.pool_transfers or ()
        )
        if self.write_fence_stream is None or release_event is None or (
            other_pools and not (self._epoch_max and self._s11_takes_all_pools())
        ):
            _note_s11(3)
            return False
        waits, inputs = {}, {}
        epochs = self._s11_epochs
        # With other pools on the index stream, a node's Mamba value (possibly newer than its
        # Full value) must be covered too: the newest epoch over its device values.
        node_epoch = self._epoch_max or (epochs[0] if epochs else None)
        for op in ops:
            if epochs:
                for node_id in op.node_ids:
                    try:
                        epoch = node_epoch(node_id) if node_id >= 0 else 0
                    except KeyError:  # no longer a live node: producer unknown
                        epoch = 0
                    wait = self._s11_epoch_wait(epoch) if epoch > 0 else False
                    if wait is False and not _S11_ORACLE:
                        _note_s11(2)
                        return False
                    if wait:
                        waits[id(wait)] = wait
            for t in (
                op.device_indices,
                op.host_indices,
                *(x.device_indices for x in op.pool_transfers or ()),
                *(x.host_indices for x in op.pool_transfers or ()),
            ):
                if t is None or not t.is_cuda or id(t) in inputs:
                    continue
                inputs[id(t)] = t
                if t.numel() == 0 or epochs:
                    continue
                wait = False if value_wait is None else value_wait(t)
                if wait is False and _S11_ORACLE:
                    wait = None
                if wait is False:
                    _note_s11(2)
                    return False
                if wait is not None:
                    waits[id(wait)] = wait
        engine = self.l2_transfer_engine
        index_stream = engine.index_stream
        for event in waits.values():
            index_stream.wait_event(event)
        verify = _S11_VERIFY[0] > 0
        if verify:
            _S11_VERIFY[0] -= 1
            stock_seen = [t.clone() for t in inputs.values()]
        with device_module.stream(index_stream):
            # The values are the tree's; they are read here and freed on demote.
            for t in inputs.values():
                t.record_stream(index_stream)
            if verify:
                index_seen = [t.clone() for t in inputs.values()]
            op = CacheOperation.merge_ops(ops)
            host_indices, device_indices, pool_transfers = self._move_write_operation(op)
            self.write_queue.clear()
            if self.victim_fence:
                cover, load_wait = self._victim_cover(ops)
                if cover is not None:
                    engine.device_to_host_stream.wait_event(cover)
                if load_wait is not None:
                    engine.device_to_host_stream.wait_event(load_wait)
                if other_pools:
                    _victim_fence_stats[4] += 1
                _note_release_fence(0 if cover is None or cover.query() else 1, pool_transfers)
            else:
                engine.device_to_host_stream.wait_event(release_event)
                _note_release_fence(0 if release_event.query() else 1, pool_transfers)
            _note_release_fence(4)
            transfers = self._l2_transfers(host_indices, device_indices, pool_transfers)
            completion = engine.submit_device_to_host(transfers)
        if waits:
            _s11_stats[1] += 1
        _note_s11(0)
        if verify:
            self._s11_verify(stock_seen, index_seen, host_indices, device_indices, completion)
        if self._victim_relaxed and _VICTIM_VERIFY[0] > 0:
            self._victim_verify(transfers, completion)
        self._enqueue_write_ack(op, completion)
        return True

    def _s11_verify(self, stock_seen, index_seen, host_indices, device_indices, completion):
        """SGLANG_S11_VERIFY (debug, host-synchronizing): the index stream read the same index
        values the stock (caller-stream) order reads, and the anchor KV rows that landed on the
        host equal the device rows read in the stock order."""
        anchor = getattr(self.mem_pool_host, "anchor_entry", None)
        host_pool = anchor.host_pool if anchor is not None else self.mem_pool_host
        dev_bufs = (*getattr(host_pool, "device_k_buffers", ()), *getattr(host_pool, "device_v_buffers", ()))
        host_refs = getattr(host_pool, "host_kv_data_refs", ())
        # The merged indices were produced on the index stream.
        torch.cuda.current_stream().wait_stream(self.l2_transfer_engine.index_stream)
        dev_rows = device_indices.to(torch.int64)
        ref = [b[dev_rows].clone() for b in dev_bufs] if len(dev_bufs) == len(host_refs) else []
        torch.cuda.current_stream().synchronize()
        completion.finish_event.synchronize()
        idx_bad = sum(not torch.equal(a, b) for a, b in zip(stock_seen, index_seen))
        h = host_indices.to("cpu", torch.int64)
        kv_bad, kv_bytes = 0, 0
        for r, href in zip(ref, host_refs):
            got = href[h].contiguous().view(torch.uint8).reshape(len(h), -1)
            want = r.cpu().contiguous().view(torch.uint8).reshape(len(h), -1)
            kv_bytes += want.numel()
            kv_bad += int((got != want).any(dim=1).sum()) if got.shape == want.shape else len(h)
        v = _S11_VERIFY
        if v[1] == 0 and ref:
            logger.info(
                "SGLANG_S11_VERIFY layout: device %s %s, host %s %s",
                tuple(dev_bufs[0].shape), dev_bufs[0].dtype, tuple(host_refs[0].shape), host_refs[0].dtype,
            )
        v[1] += 1
        v[2] += int(idx_bad > 0)
        v[3] += int(kv_bad > 0)
        logger.info(
            "SGLANG_S11_VERIFY copy %d: %d index tensors, %d differ from the stock-order read; "
            "anchor KV %d rows x %d layer views (%d bytes): %d rows differ%s; totals: %d copies, "
            "%d with index diffs, %d with KV diffs",
            v[1], len(stock_seen), idx_bad, len(h), len(ref), kv_bytes, kv_bad,
            "" if ref else " (no per-layer views to compare)", v[1], v[2], v[3],
        )

    def _enqueue_write_ack(self, op: CacheOperation, completion) -> None:
        self.mem_pool_device_allocator.set_hicache_transfer_done_event(
            (id(self), "write"), completion.finish_event
        )

        self.ack_write_queue.append(
            HiCacheAck(
                start_event=completion.start_event,
                finish_event=completion.finish_event,
                node_ids=op.node_ids,
                num_tokens=len(op.device_indices),
                timing_enabled=completion.timing_enabled,
                num_tokens_by_pool=self._num_tokens_by_pool(op),
                num_bytes=self._transfer_num_bytes(op),
            )
        )

    def _transfer_num_bytes(self, op: CacheOperation) -> int:
        return len(op.device_indices) * self.mem_pool_host.size_per_token

    def _num_tokens_by_pool(self, op: CacheOperation) -> dict[str, int]:
        return {PoolName.KV.value: len(op.device_indices)}

    def load(
        self,
        host_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
    ) -> Optional[torch.Tensor]:
        """
        Load KV caches from host memory to device memory.
        """
        device_indices = self.mem_pool_device_allocator.alloc(len(host_indices))
        if device_indices is None:
            return None
        self.load_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        return device_indices

    def move_indices(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # move indices to GPU if using kernels, to host if using direct indexing
        if self.io_backend == "kernel":
            if not host_indices.is_cuda:
                if self._pinned_index_load and _stage_pinned(host_indices, self.device):
                    # Load-back only: a pageable copy blocks the host until this
                    # stream, fenced on the in-flight forward, drains; a pinned one
                    # is only enqueued.
                    host_indices = _pin_load_indices(host_indices)
                host_indices = host_indices.to(self.device, non_blocking=True)
            return host_indices, device_indices
        elif self.io_backend == "direct":
            if self.mem_pool_host.layout == "layer_first":
                device_indices = device_indices.cpu()
                host_indices, idx = host_indices.sort()
                return host_indices, device_indices.index_select(0, idx)
            elif self.mem_pool_host.layout == "page_first_direct":
                return host_indices, device_indices.cpu()
            else:
                raise ValueError(
                    f"Unsupported layout {self.mem_pool_host.layout!r} for io backend 'direct'"
                )
        elif self.io_backend == "kernel_ascend":
            from sglang.srt.mem_cache.pool_host.npu_memfabric import (
                ascendc_io_enabled,
                to_device_no_sync,
            )

            if ascendc_io_enabled():
                # The fused acc_offload kv_exchange kernel reads the token
                # indices directly on the device; keeping them there avoids
                # the D2H sync that would serialize the layer-group pipeline.
                # (The legacy memcpy2d exchange op still wants CPU indices and
                # converts them itself.)
                # Upload through pinned memory: host_indices comes from the
                # radix-tree match as a pageable CPU tensor, and a pageable
                # .to(device) completes with a stream synchronize that drains
                # all compute queued on the current (default) stream.
                if host_indices.device != self.device:
                    host_indices = to_device_no_sync(host_indices, self.device)
                return host_indices, device_indices
            return host_indices, device_indices.cpu()
        else:
            raise ValueError(f"Unsupported io backend")

    def _move_write_operation(
        self, op: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[List[PoolTransfer]]]:
        """Keep CPU host indices only for the staged write-back paths."""
        if (
            self.io_backend == "kernel"
            and self.mem_pool_host.layout in ("page_first", "page_unified")
            and getattr(self.mem_pool_host, "can_use_write_back_jit", False)
        ):
            return op.host_indices, op.device_indices, op.pool_transfers
        return self._move_op_indices(op)

    def _move_op_indices(
        self, op: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[List[PoolTransfer]]]:
        return (*self.move_indices(op.host_indices, op.device_indices), None)

    def _move_load_op_indices(
        self, op: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[List[PoolTransfer]]]:
        """start_loading's index move under SGLANG_OPT_HICACHE_PINNED_INDEX_H2D: the only
        move that stages host indices through pinned memory."""
        self._pinned_index_load = True
        try:
            return self._move_op_indices(op)
        finally:
            self._pinned_index_load = False

    def _l2_transfers(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ) -> list[L2Transfer]:
        transfers = [
            L2Transfer(
                host_pool=self.mem_pool_host,
                device_pool=self.mem_pool_device,
                host_indices=host_indices,
                device_indices=device_indices,
            )
        ]
        return transfers

    def _l2_load_transfers(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ) -> list[L2Transfer]:
        return self._l2_transfers(host_indices, device_indices, pool_transfers)

    def start_loading(self) -> int:
        if len(self.load_queue) == 0:
            return -1

        timed_start = (
            time.perf_counter() if _HICACHE_LOAD_BACK_DEVICE_ORDERED else None
        )
        producer_id = self.layer_done_counter.update_producer()
        op = CacheOperation.merge_ops(self.load_queue)
        # The switch off keeps the stock call (and test doubles that only stub it).
        host_indices, device_indices, pool_transfers = (
            self._move_load_op_indices
            if _HICACHE_PINNED_INDEX_H2D or _HICACHE_LOAD_BACK_DEVICE_ORDERED
            else self._move_op_indices
        )(op)
        self.load_queue.clear()
        producer_event = self.layer_done_counter.events[producer_id]
        producer_event.start_event.record()
        producer_event.state_recorded = False

        if self.load_fence_stream is not None:
            # in overlap scheduling, reclaimed pages might still be written by the forward thread
            # therefore a fence is needed for loading thread to prevent memory corruption
            # todo: it's possible to use a finer-grained fence
            self.l2_transfer_engine.host_to_device_stream.wait_stream(
                self.load_fence_stream
            )
        # A load may write a slot a late-joined post-verify commit still writes; the
        # engine runs it on its own stream, or on the current one (None).
        engine = self.l2_transfer_engine
        post_verify_late_join.wait(
            "hicache_load",
            stream=(
                None if engine._h2d_on_current_stream else engine.host_to_device_stream
            ),
        )

        completion = self.l2_transfer_engine.submit_host_to_device(
            self._l2_load_transfers(host_indices, device_indices, pool_transfers),
            start_event=producer_event.start_event,
            on_layer_done=producer_event.complete,
            on_state_done=(
                producer_event.complete_state if self.state_first_load else None
            ),
            transfer_layer_id_max=self.transfer_layer_id_max,
        )

        self.mem_pool_device_allocator.set_hicache_transfer_done_event(
            (id(self), "load"), completion.finish_event
        )
        if self._epoch_max:
            # Every value this load makes took its epoch at commit_load_back, before this call.
            marks = self._load_marks
            while marks and marks[0][1].query():
                self._load_done_epoch = marks.popleft()[0]
            marks.append((self._s11_epochs[1](), completion.finish_event))

        self.ack_load_queue.append(
            HiCacheAck(
                start_event=completion.start_event,
                finish_event=completion.finish_event,
                node_ids=op.node_ids,
                num_tokens=len(op.device_indices),
                timing_enabled=completion.timing_enabled,
                num_tokens_by_pool=self._num_tokens_by_pool(op),
                num_bytes=self._transfer_num_bytes(op),
            )
        )
        if timed_start is not None:
            _note_load_back_host_time(
                time.perf_counter() - timed_start, len(op.device_indices)
            )
        return producer_id

    def evict_host(self, host_indices: torch.Tensor, backup_only: bool = True) -> int:
        if not backup_only:
            raise ValueError("Other eviction policies are not supported yet.")

        self.mem_pool_host.free(host_indices)
        return len(host_indices)

    def prefetch(
        self,
        request_id: str,
        new_input_tokens: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
    ) -> PrefetchOperation:
        """
        Prefetch KV caches from storage backend to host memory.
        """
        operation = PrefetchOperation(
            request_id, new_input_tokens, last_hash, prefix_keys
        )
        self.prefetch_queue.put(operation)
        return operation

    def terminate_prefetch(self, operation):
        """
        Request to terminate a prefetch operation.

        Must be called in the scheduler thread.

        Asynchronous prefetch tasks may be running in background threads.  When all prefetch
        tasks are terminated, a PrefetchAck with completed_req=True will be sent to ack_prefetch_queue.
        """
        operation.mark_terminate()
        return operation.completed_tokens, operation.hash_value

    def append_host_mem_release(self, host_indices: torch.Tensor):
        if host_indices.numel() == 0:
            return
        pages = host_indices.split(self.mem_pool_host.page_size)
        for page in pages:
            self.host_mem_release_queue.put(page)

    def _page_get_zero_copy(
        self, operation, hash_values, host_indices, extra_info=None
    ) -> int:
        results = self.storage_backend.batch_get_v1(
            hash_values, host_indices, extra_info
        )
        inc = 0
        for i in range(len(hash_values)):
            if not results[i]:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            inc += 1
        return inc

    # todo: deprecate
    def _generic_page_get(
        self, operation, hash_values, host_indices, extra_info=None
    ) -> int:
        dummy_page_dst = [
            self.storage_host_pool.get_dummy_flat_data_page() for _ in hash_values
        ]
        page_data = self.storage_backend.batch_get(hash_values, dummy_page_dst)
        if page_data is None:
            return 0
        count = 0
        for i in range(len(hash_values)):
            if page_data[i] is None:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            if operation.is_terminated():
                break
            self.storage_host_pool.set_from_flat_data_page(
                host_indices[i * self.page_size],
                page_data[i],
            )
            count += 1
        return count

    def _page_transfer(self, operation: PrefetchOperation) -> int:
        # Transfer batch by batch
        prefix_keys = operation.prefix_keys
        kv_derived_transfers = [
            transfer
            for transfer in getattr(operation, "pool_transfers", None) or []
            if transfer.indices_from_pool == PoolName.KV
        ]
        all_success = True
        completed_pages = 0
        for i in range(0, len(operation.hash_value), STORAGE_BATCH_SIZE):
            # When an error is occurred, we should keep looping and produce the same number of
            # PrefetchAck as other ranks do, because prefetch_sync_thread (i.e. consumer of
            # prefetch_sync_queue) perform reduce on the results.  This is so tricky.
            if all_success and operation.is_terminated():
                all_success = False
            if all_success:
                batch_hashes = operation.hash_value[i : i + STORAGE_BATCH_SIZE]
                batch_host_indices = operation.host_indices[
                    i * self.page_size : (i + len(batch_hashes)) * self.page_size
                ]

                # Get one batch token, and update the completed_tokens if succeed
                extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)

                try:
                    hit_pages = self._page_transfer_kv_batch(
                        operation,
                        batch_hashes,
                        batch_host_indices,
                        extra_info,
                        kv_derived_transfers,
                    )
                except Exception:
                    logger.exception(
                        "HiCache prefetch transfer failed for request %s",
                        operation.request_id,
                    )
                    hit_pages = 0
                # Check termination
                if hit_pages != len(batch_hashes):
                    all_success = False
                if prefix_keys is not None:
                    prefix_keys = prefix_keys + batch_hashes
                completed_pages += hit_pages
            ack = PrefetchAck(
                rid=operation.request_id,
                completed_tokens=completed_pages * self.page_size,
                operation=operation,
            )
            self.prefetch_sync_queue.put(ack)
        return completed_pages

    def _page_transfer_kv_batch(
        self,
        operation: PrefetchOperation,
        batch_hashes: List[str],
        batch_host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo,
        kv_derived_transfers: List[PoolTransfer],
    ) -> int:
        """Read a single batch from KV and KV-derived pools (e.g. indexer pool).

        Return the number of hit pages.  If the hits from KV and KV-derived pools differ,
        clamp to the minimal number of hits.

        Here, "batch" means a single unit of L3 read, not a "batch" in model forward.
        """
        # Read from KV pool.
        kv_hits = self.page_get_func(
            operation, batch_hashes, batch_host_indices, extra_info
        )

        # Read from KV-derived sidecar pools, if any.
        sidecar_hits: dict[str, int] = {}
        if len(kv_derived_transfers) > 0:
            current_kv_derived_transfers = [
                PoolTransfer(
                    name=transfer.name,
                    host_indices=batch_host_indices,
                    keys=batch_hashes,
                )
                for transfer in kv_derived_transfers
            ]
            sidecar_results = self.storage_backend.batch_get_v2(
                current_kv_derived_transfers, extra_info=extra_info
            )
            sidecar_hits = count_pool_hits(sidecar_results)

        # Clamp to minimal number of hits.
        return min([kv_hits, *sidecar_hits.values()])

    def prefetch_io_aux_func(self):
        """
        Auxiliary function conducting IO operations for prefetching.
        """
        while not self.storage_stop_event.is_set():
            try:
                operation = self.prefetch_buffer.get(block=True, timeout=1)
            except Empty:
                continue
            if operation is None:
                continue
            try:
                self._page_transfer(operation)
            finally:
                self.prefetch_sync_queue.put(
                    PrefetchAck(
                        rid=operation.request_id,
                        completed_req=True,
                        operation=operation,
                    )
                )

    def prefetch_rate_limited(self) -> bool:
        """
        Rate limit the prefetching operations to avoid overwhelming the storage backend.
        """
        if self.host_memory_mode == "buffer_only":
            # Gate on real pool usage: buffer mode allocates hit-sized, so
            # prefetch_tokens_occupied's requested spans overstate it. Pool
            # state mutates only at scheduler-thread lockstep points, so this
            # stays TP-deterministic. Write staging is the write budget's
            # usage; charging it here would park hits behind its storage drain.
            used = self.mem_pool_host.size - self.mem_pool_host.available_size()
            if self.host_write_staged_tokens_fn is not None:
                used -= self.host_write_staged_tokens_fn()
            return max(0, used) >= self.prefetch_capacity_limit
        # cancel prefetch if too much memory is occupied
        if self.prefetch_tokens_occupied >= self.prefetch_capacity_limit:
            return True
        # todo: more sophisticated rate limiting based on storage backend performance
        return False

    def alloc_prefetch_host_buffers(
        self, operation: StorageOperation, need_size: int
    ) -> Optional[torch.Tensor]:
        """Allocate the host bounce for a storage hit."""
        return self.mem_pool_host.alloc(need_size)

    def can_fit_prefetch_host_buffers(
        self, operation: StorageOperation, need_size: int
    ) -> bool:
        """Whether a prefetch bounce can fit when its host pools are empty."""
        # need_size is in logical tokens; under DCP each row holds dcp_size.
        return need_size <= self.mem_pool_host.logical_size

    def free_prefetch_host_buffers(
        self, operation: StorageOperation, host_indices: torch.Tensor
    ) -> None:
        """Roll back a hit-sized host bounce before transfer ownership moves."""
        self.mem_pool_host.free(host_indices)

    def _storage_hit_query(self, operation) -> tuple[list[str], int]:
        last_hash = operation.last_hash
        tokens_to_fetch = operation.token_ids
        prefix_keys = operation.prefix_keys

        storage_query_count = 0
        hash_value = []
        page_hashes = get_storage_hash_str(
            tokens_to_fetch, last_hash, page_size=self.page_size
        )
        operation.all_hash_values = page_hashes

        for start in range(0, len(page_hashes), STORAGE_BATCH_SIZE):
            batch_hashes = page_hashes[start : start + STORAGE_BATCH_SIZE]
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            hit_page_num = self.storage_backend.batch_exists(batch_hashes, extra_info)
            hash_value.extend(batch_hashes[:hit_page_num])
            storage_query_count += hit_page_num * self.page_size
            if hit_page_num < len(batch_hashes):
                break
            if prefix_keys is not None:
                prefix_keys = prefix_keys + batch_hashes

        return hash_value, storage_query_count

    def prefetch_thread_func(self):
        """
        Manage prefetching operations from storage backend to host memory.
        """
        while (not self.storage_stop_event.is_set()) or not self.prefetch_queue.empty():
            try:
                operation = self.prefetch_queue.get(block=True, timeout=1)
                if operation is None:
                    continue
                try:
                    if operation.is_terminated():
                        hash_value, storage_hit_count = [], 0
                    else:
                        hash_value, storage_hit_count = self._storage_hit_query(
                            operation
                        )
                except Exception:
                    logger.exception(
                        "HiCache storage query failed for request %s",
                        operation.request_id,
                    )
                    hash_value, storage_hit_count = [], 0

                storage_hit_count = self._sync_prefetch_hit_query(
                    operation, storage_hit_count
                )

                # Record the TP-synced hit count; the scheduler thread decides
                # at drain time whether to revoke (below threshold) or allocate.
                operation.hash_value = hash_value[
                    : (storage_hit_count // self.page_size)
                ]
                operation.storage_hit_count = storage_hit_count
                self.prefetch_hit_queue.put(operation)

            except Empty:
                continue

    def _sync_prefetch_hit_query(self, operation, storage_hit_count: int) -> int:
        """Rank-reduce a hit query (MIN) so every rank agrees on the usable
        prefix. Runs for every operation, hit or miss."""
        hit_count = torch.tensor(storage_hit_count, dtype=torch.int)
        self._all_reduce(
            hit_count,
            torch.distributed.ReduceOp.MIN,
            self.prefetch_hits_sync_groups,
        )
        return int(hit_count.item())

    def extend_storage_prefix(self, prefix_keys: Any, hash_values: List[str]) -> Any:
        """Advance the backend's prefix context past omitted pages."""
        return prefix_keys + hash_values if prefix_keys is not None else None

    def write_storage(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
    ) -> int:
        """
        Write KV caches from host memory to storage backend.
        """
        operation = StorageOperation(
            host_indices, token_ids, hash_value=hash_value, prefix_keys=prefix_keys
        )
        self.backup_queue.put(operation)
        return operation.id

    # todo: deprecate
    def _generic_page_set(self, hash_values, host_indices, extra_info=None) -> bool:
        data = [
            self.storage_host_pool.get_data_page(host_indices[i * self.page_size])
            for i in range(len(hash_values))
        ]
        return self.storage_backend.batch_set(hash_values, data)

    def _page_set_zero_copy(self, hash_values, host_indices, extra_info=None) -> bool:
        return all(
            self.storage_backend.batch_set_v1(hash_values, host_indices, extra_info)
        )

    # Backup batch by batch
    def _page_backup(self, operation):
        # Backup batch by batch
        prefix_keys = operation.prefix_keys
        for i in range(0, len(operation.hash_value), STORAGE_BATCH_SIZE):
            batch_hashes = operation.hash_value[i : i + STORAGE_BATCH_SIZE]
            batch_host_indices = operation.host_indices[
                i * self.page_size : (i + len(batch_hashes)) * self.page_size
            ]
            # Set one batch token, and record if success.
            # todo: allow partial success
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            success = self.page_set_func(batch_hashes, batch_host_indices, extra_info)
            if not success:
                logger.warning(
                    f"Write page to storage: {len(batch_hashes)} pages failed."
                )
                break

            if prefix_keys is not None:
                prefix_keys = prefix_keys + batch_hashes
            operation.completed_tokens += self.page_size * len(batch_hashes)

    def _page_backup_or_log(self, operation):
        try:
            self._page_backup(operation)
        except Exception:
            logger.exception(
                "HiCache backup failed after %d tokens", operation.completed_tokens
            )

    def backup_thread_func(self):
        """
        Manage backup operations from host memory to storage backend.
        """
        while not self.storage_stop_event.is_set():
            try:
                operation = self.backup_queue.get(block=True, timeout=1)
                if operation is None:
                    continue

                if not self.backup_skip:
                    self._page_backup_or_log(operation)
                self.ack_backup_queue.put(operation)

            except Empty:
                continue

    def prefetch_sync_thread_func(self):
        """Synchronize prefetch results across all PP and TP ranks."""
        while not self.storage_stop_event.is_set():
            try:
                ack = self.prefetch_sync_queue.get(block=True, timeout=1)
                if ack is None:
                    continue
                self._reduce_prefetch_ack(ack)
                self.ack_prefetch_queue.put(ack)
            except Empty:
                continue

    def _reduce_prefetch_ack(self, ack: PrefetchAck) -> None:
        """Synchronize all ranks to agree on a PrefetchAck."""
        if ack.completed_tokens is not None:
            # Determine the minimal successful prefix of tokens.
            completed_tokens_tensor = torch.tensor(
                ack.completed_tokens, dtype=torch.int
            )
            self._all_reduce(
                completed_tokens_tensor,
                torch.distributed.ReduceOp.MIN,
                self.prefetch_completion_sync_groups,
            )
            ack.completed_tokens = completed_tokens_tensor.item()
