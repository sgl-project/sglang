from __future__ import annotations

import json
import logging
import os
import threading
import time
from array import array
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import torch

from sglang.srt.managers.cache_controller import (
    CacheOperation,
)
from sglang.srt.managers.cache_controller import (
    HiCacheController as BaseHiCacheController,
)
from sglang.srt.managers.cache_controller import (
    LayerDoneCounter,
    PrefetchAck,
)
from sglang.srt.managers.cache_controller import (
    StorageOperation as BaseStorageOperation,
)
from sglang.srt.managers.cache_controller import (
    check_dcp_l3_extra_pool,
)
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    count_pool_hits,
    merge_source_transfers,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.page_interleave import PageInterleaveHostPool
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity
from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
    _get_host_id,
    get_thread_caller_info,
    trace_set_thread_info,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.utils import broadcast_pyobj

logger = logging.getLogger(__name__)

# Pool boundaries are nonnegative; an omitted rank must dominate MIN so
# a peer cannot establish presence of that rank's storage shard.
_NO_POOL_VERDICT = -1

_HYBRID_HOST_SALT: Optional[int] = None


def _host_salt() -> int:
    """Mix a stable host identifier into synthetic backup trace ids."""
    global _HYBRID_HOST_SALT
    if _HYBRID_HOST_SALT is None:
        host_id = _get_host_id()
        _HYBRID_HOST_SALT = abs(hash(host_id)) & 0xFFFF if host_id else 0
    return _HYBRID_HOST_SALT


def _synth_backup_trace_id(op_id: int) -> str:
    """Create a per-backup-op OpenTelemetry-compatible trace id.

    A backup does not belong to a request. Without a synthetic id, every op
    from the same backup thread would collapse to the caller-derived trace id.
    """
    timestamp = time.time_ns()
    low = (_host_salt() << 48) ^ (os.getpid() << 16) ^ (int(op_id) & 0xFFFF)
    raw = timestamp.to_bytes(8, "big") + (low & (2**64 - 1)).to_bytes(8, "big")
    return raw.hex()


def _synth_backup_span_id(op_id: int) -> str:
    """Create a distinct non-zero span id for a backup op."""
    value = ((int(op_id) * 0x9E3779B97F4A7C15) ^ (os.getpid() << 8) ^ _host_salt()) & (
        2**64 - 1
    )
    if value == 0:
        value = 1
    return value.to_bytes(8, "big").hex()


@dataclass(frozen=True)
class PPPrefetchPoolSpec:
    name: PoolName
    num_slots: int
    keys: Optional[List[str]] = None
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES
    indices_from_pool: Optional[PoolName] = None
    block_pages: int = 0
    group_pages: int = 0

    @classmethod
    def from_transfer(cls, transfer: PoolTransfer) -> PPPrefetchPoolSpec:
        return cls(
            name=transfer.name,
            num_slots=(
                int(transfer.host_indices.numel())
                if transfer.host_indices is not None
                and transfer.indices_from_pool is None
                else 0
            ),
            keys=list(transfer.keys) if transfer.keys is not None else None,
            hit_policy=transfer.hit_policy,
            indices_from_pool=transfer.indices_from_pool,
            block_pages=transfer.block_pages,
            group_pages=transfer.group_pages,
        )

    def to_transfer(self, host_indices=None) -> PoolTransfer:
        return PoolTransfer(
            name=self.name,
            keys=list(self.keys) if self.keys is not None else None,
            host_indices=host_indices,
            hit_policy=self.hit_policy,
            indices_from_pool=self.indices_from_pool,
            block_pages=self.block_pages,
            group_pages=self.group_pages,
        )


@dataclass
class PPPrefetchTicket:
    handle: CacheRequestHandle
    prefetch_key: RadixKey
    last_hash: Optional[str]
    prefix_keys: Optional[List[str]]
    matched_prefix_tokens: List[int]
    pool_specs: tuple[PPPrefetchPoolSpec, ...]
    storage_read_metadata: Optional[dict[str, Any]] = None
    media_identity: MediaPrefixIdentity = MediaPrefixIdentity()
    global_hit: Optional[PoolTransferResult] = None


class PPPrefetchDecision(Enum):
    SKIPPED = auto()  # Initial storage miss or skipped prefetch.
    TICKETED = auto()  # Ticket issued, awaiting consumption.
    CANCELLED = auto()  # Cancelled before local ticket registration.


@dataclass
class PPPrefetchState:
    ticket: PPPrefetchTicket
    operation: PrefetchOperation
    release_requested: bool = False
    ready_event: threading.Event = field(default_factory=threading.Event, repr=False)
    consumed: bool = False


def _trailing_chain_groups(
    prefix_keys: Optional[List[str]],
    span_hashes: List[str],
    transfers: list[PoolTransfer],
    extra_info: Optional[dict] = None,
) -> list[tuple[HiCacheStorageExtraInfo, list[PoolTransfer]]]:
    """One extra_info per tail length so prefix_keys + keys stays contiguous."""
    if prefix_keys is None:
        return [
            (
                HiCacheStorageExtraInfo(prefix_keys=None, extra_info=extra_info),
                transfers,
            )
        ]
    groups: dict[int, list[PoolTransfer]] = {}
    for transfer in transfers:
        covered = len(span_hashes) - len(transfer.keys or ())
        groups.setdefault(covered, []).append(transfer)
    return [
        (
            HiCacheStorageExtraInfo(
                prefix_keys=prefix_keys + span_hashes[:covered],
                extra_info=extra_info,
            ),
            group,
        )
        for covered, group in groups.items()
    ]


class StorageOperation(BaseStorageOperation):
    def __init__(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        pool_transfers: Optional[list[PoolTransfer]] = None,
        *,
        kv_event_metadata: Optional[dict] = None,
    ):
        super().__init__(host_indices, token_ids, last_hash, hash_value, prefix_keys)
        self.pool_transfers = pool_transfers
        self.pool_storage_result = PoolTransferResult.empty()
        # Only for a backend that publishes KV events; see
        # HiCacheStorageExtraInfo.extra_info["kv_event_metadata"].
        self.kv_event_metadata = kv_event_metadata


class PrefetchOperation(StorageOperation):
    def __init__(
        self,
        handle: CacheRequestHandle,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
        pool_transfers: Optional[list[PoolTransfer]] = None,
        assume_stored: bool = False,
        *,
        storage_read_metadata: Optional[dict[str, Any]] = None,
        kv_event_metadata_builder: Optional[Callable[[list[str]], dict]] = None,
    ):
        self.storage_read_metadata = storage_read_metadata
        # Builds kv_event_metadata from the rank-agreed hit page keys, a prefix
        # of the span's; only for a shard that publishes KV events.
        self.kv_event_metadata_builder = kv_event_metadata_builder
        self.handle = handle
        self.request_id = handle.rid
        self._lock = threading.Lock()
        self._terminated_flag = False
        self.storage_hit_count = 0
        self.pp_global_hit: Optional[PoolTransferResult] = None
        # KV pages the hit-time plan skips in front of the KV transfer: the
        # device trim, then the span head a component's block groups serve.
        self.prefetch_kv_page_offset = 0
        self.group_skip_pages = 0
        self.start_time = time.monotonic()
        # Take the whole span as present instead of querying for it; the read
        # itself is fail-soft, so a wrong guess shortens the fetch.
        self.assume_stored = assume_stored
        super().__init__(
            None,
            token_ids,
            last_hash,
            prefix_keys=prefix_keys,
            pool_transfers=pool_transfers,
        )
        self.pool_transfers_done = not bool(pool_transfers)
        # The hit query's verdict per pool, as the chain prefix length (in
        # pages) up to which the pool is present; rank-reduced with the
        # folded hit count. Empty until the query ran on this rank.
        self.query_pool_hit_pages: dict[PoolName, int] = {}
        self.buffer_host_occupied_units: Optional[int] = None
        # The Python transfer worker leaves the unfinished tail to the ACK drain;
        # a controller that releases it itself must set this False.
        self.ack_releases_incomplete_host_indices = True
        # Buffer mode may trim already-device-resident FULL pages after the
        # query. Trailing sidecars still use the untrimmed hit endpoint.
        self.sidecar_hash_values: Optional[list[str]] = None
        self.sidecar_hit_pages = 0
        # Cut by the stop policy, not a storage shortfall: the span is still stored.
        self.deadline_expired = False

    def mark_terminate(self):
        with self._lock:
            self._terminated_flag = True

    def is_terminated(self) -> bool:
        with self._lock:
            return self._terminated_flag


@dataclass(frozen=True)
class PrefetchSubmission:
    operation: Optional[PrefetchOperation] = None
    decision: Optional[bool] = None


def _init_op_trace(operation: Any, rid: Any, role: str) -> None:
    """Create the hybrid-controller root span for one storage operation."""
    if getattr(operation, "trace_ctx", None) is not None:
        return

    trace_ctx = TraceReqContext(rid=str(rid), role=role, module_name="hicache")
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    if trace_ctx.tracing_enable:
        trace_ctx.trace_req_start()
        span_context = trace_ctx.thread_context.thread_span.get_span_context()
        trace_id = format(span_context.trace_id, "032x")
        span_id = format(span_context.span_id, "016x")
    else:
        trace_ctx = TraceNullContext()
        if role == "Backup":
            # Backups have no request id; give each op a distinct trace so
            # Mooncake does not derive one constant id per backup thread.
            trace_id = _synth_backup_trace_id(rid)
            span_id = _synth_backup_span_id(rid)

    operation.trace_ctx = trace_ctx
    operation.trace_id = trace_id
    operation.span_id = span_id


def _finish_op_trace(operation: Any) -> None:
    """Finish a storage op's root span; safe to call from retirement paths."""
    trace_ctx = getattr(operation, "trace_ctx", None)
    if trace_ctx is not None:
        trace_ctx.trace_req_finish()


def _storage_trace_extra(operation: Any, include_request_id: bool = True) -> dict:
    """Build the per-RPC metadata forwarded to Mooncake."""
    extra_info: dict = {}
    caller = get_thread_caller_info()
    if caller is not None:
        extra_info["caller_id"], extra_info["caller_role"] = caller
    if include_request_id:
        request_id = getattr(operation, "request_id", None)
        if request_id:
            extra_info["request_id"] = request_id
    trace_id = getattr(operation, "trace_id", None)
    if trace_id:
        extra_info["trace_id"] = trace_id
    span_id = getattr(operation, "span_id", None)
    if span_id:
        extra_info["span_id"] = span_id
    return extra_info


def _storage_read_extra(operation: PrefetchOperation) -> Optional[dict]:
    fields = _storage_trace_extra(operation)
    metadata = getattr(operation, "storage_read_metadata", None)
    if metadata is not None:
        fields.update(metadata)
    # Separate from storage_read_metadata, which is gated on kv_hints actions.
    event_metadata = operation.kv_event_metadata
    if event_metadata is not None:
        fields["kv_event_metadata"] = event_metadata
    return fields or None


def _build_kv_event_metadata(operation: PrefetchOperation, hit_pages: int) -> None:
    # Only the reads carry identities, so a miss builds none.
    if operation.kv_event_metadata_builder is None or not hit_pages:
        return
    try:
        operation.kv_event_metadata = operation.kv_event_metadata_builder(
            operation.all_hash_values[:hit_pages]
        )
    except Exception:
        # Advertising is optional: the hit still restores, unadvertised.
        logger.exception(
            "HiCache KV event identity build failed for request %s",
            operation.request_id,
        )


def _storage_write_extra(operation: StorageOperation) -> Optional[dict]:
    """Backup-write metadata: trace ids and, if any, the pages' event identities."""
    fields = _storage_trace_extra(operation, include_request_id=False)
    event_metadata = operation.kv_event_metadata
    if event_metadata is not None:
        fields["kv_event_metadata"] = event_metadata
    return fields or None


class HybridCacheController(BaseHiCacheController):
    is_kv_sharded: bool = False
    # Logical-page KV sharding: pools on their own slots that are not page-interleaved
    # (the SWA window); every shard rank moves all their rows.
    kv_shard_replicated_pools: frozenset = frozenset()

    def _register_thread_trace_info(self, thread_label: str) -> None:
        """Register the storage thread's caller and rank attribution."""
        storage_config = getattr(self, "storage_config", None)
        trace_set_thread_info(
            thread_label,
            getattr(storage_config, "tp_rank", None),
            getattr(storage_config, "dp_rank", None),
            getattr(storage_config, "pp_rank", None),
        )

    def _on_prefetch_dequeue(self, operation: PrefetchOperation) -> None:
        """Prepare a prefetch op on the storage thread before its hit query."""
        _init_op_trace(operation, rid=operation.request_id, role="Prefetch")

    @staticmethod
    def _finish_op_trace(operation: Any) -> None:
        """Finish a storage op for retirement paths using controller methods."""
        # Name lookup in a method body does not include the class namespace, so
        # this calls the module-level helper with the same name.
        _finish_op_trace(operation)

    def __init__(
        self,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        mem_pool_host: Any,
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
        transfer_layer_id_max: Optional[int] = None,
        enable_storage_metrics: bool = False,
        host_memory_mode: str = "cache",
        kv_storage: Optional[KVStorage] = None,
    ):
        startup_storage_backend = storage_backend
        self.is_kv_sharded = isinstance(
            mem_pool_host.anchor_entry.host_pool, PageInterleaveHostPool
        )
        if self.is_kv_sharded:
            self.kv_shard_replicated_pools = frozenset(
                name
                for name, entry in mem_pool_host.entry_map.items()
                if entry is not mem_pool_host.anchor_entry
                and not isinstance(entry.device_pool, PageInterleaveKVPoolMixin)
            )
        self.extra_host_mem_release_queues: dict[PoolName, Queue[torch.Tensor]] = {}
        self.pp_prefetch_command_group = None
        self.pp_prefetch_command_thread = None
        self.pp_prefetch_command_queue: Queue[Optional[PPPrefetchTicket]] = Queue()
        self.pp_prefetch_state_lock = threading.Lock()
        self.pp_prefetch_states: dict[str, PPPrefetchState] = {}
        self.pp_prefetch_decisions: dict[str, PPPrefetchDecision] = {}
        # The pool names a collective over a set of sync groups reduces, with
        # the groups they were agreed on (`_host_pool_schema`).
        self._host_pool_schemas: List[tuple] = []
        super().__init__(
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            mem_pool_host=mem_pool_host,
            page_size=page_size,
            tp_group=tp_group,
            load_cache_event=load_cache_event,
            attn_cp_group=attn_cp_group,
            attn_tp_group=attn_tp_group,
            pp_group=pp_group,
            write_policy=write_policy,
            io_backend=io_backend,
            storage_backend=None,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
            host_memory_mode=host_memory_mode,
            kv_storage=kv_storage,
        )
        # Hybrid transfer IDs span every component pool, including holes for
        # uncached layers that the anchor pool alone cannot describe.
        if (
            transfer_layer_id_max is not None
            and transfer_layer_id_max != self.transfer_layer_id_max
        ):
            self.transfer_layer_id_max = transfer_layer_id_max
            self.layer_done_counter = LayerDoneCounter(self.transfer_layer_id_max)

        self.storage_host_pool = mem_pool_host.anchor_entry.host_pool
        if startup_storage_backend is not None:
            self.attach_storage_backend(
                storage_backend=startup_storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=model_name,
                storage_backend_extra_config=storage_backend_extra_config,
                host_pools=getattr(mem_pool_host, "entries", None),
            )

    def _start_storage_threads(self):
        super()._start_storage_threads()
        self._init_extra_host_mem_release_queues()
        if self.pp_prefetch_command_group is not None:
            self.pp_prefetch_command_queue = Queue()
            self.pp_prefetch_command_thread = threading.Thread(
                target=self.pp_prefetch_command_thread_func,
                name="hicache-pp-ticket",
                daemon=True,
            )
            self.pp_prefetch_command_thread.start()

    def prefetch_thread_func(self) -> None:
        """Run the inherited storage query loop with hybrid caller attribution."""
        self._register_thread_trace_info("Prefetch")
        super().prefetch_thread_func()

    def prefetch_io_aux_func(self) -> None:
        """Run the inherited transfer loop with hybrid caller attribution."""
        self._register_thread_trace_info("Prefetch")
        super().prefetch_io_aux_func()

    def _prefetch_producers_alive(self) -> bool:
        thread = self.pp_prefetch_command_thread
        return thread is not None and thread.is_alive()

    def _stop_pp_prefetch_thread(self) -> None:
        # reset() stops the ticket thread before the workers: set the event
        # here too, so the ticket thread answers the tickets in flight as
        # misses and the workers issue no backend call meanwhile.
        self.storage_stop_event.set()
        thread = self.pp_prefetch_command_thread
        if thread is None:
            return
        if thread.is_alive() and getattr(self, "pp_rank", 0) == 0:
            self.pp_prefetch_command_queue.put(None)
        self._join_storage_threads([thread])
        if thread.is_alive():
            raise RuntimeError("Failed to stop PP HiCache ticket thread cleanly.")
        self.pp_prefetch_command_thread = None

    def _stop_storage_threads(self):
        # Set first so the four workers stop issuing backend calls even when
        # the ticket thread's join below hits its bound (the base sets it too).
        self.storage_stop_event.set()
        self._stop_pp_prefetch_thread()
        super()._stop_storage_threads()

    # The PP ticket thread is deliberately not a liveness-set worker: on a
    # flush PP0 stops it one relay step before PP1+ processes the same request,
    # and PP1+'s copy exits on PP0's None ticket while PP1+ still ticks its
    # current iteration, where the tick's dead-worker check would raise
    # falsely. is_pp_prefetch_ready() keeps checking it on the request path.

    @staticmethod
    def supports_page_envelope_host(storage_backend: str | None) -> bool:
        """Only opt in backends whose FULL object is the complete shared page."""
        return storage_backend in (None, "mori", "file")

    # The per-pool v2 burst runs after super() returns; on_host_pools_registered()
    # fires at its end, so the base class leaves the firing to us.
    _registers_host_pools_after_super_attach = True

    def attach_storage_backend(
        self,
        storage_backend: str,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        host_pools: Optional[list[PoolEntry]] = None,
    ):
        if any(
            isinstance(entry.host_pool, UnifiedPageEnvelopeHostPool)
            for entry in self.mem_pool_host.entry_map.values()
        ) and not self.supports_page_envelope_host(storage_backend):
            # A runtime backend switch cannot replace the existing host arena.
            raise ValueError(
                f"Storage backend {storage_backend!r} requires separate host pools. "
                "Restart with this backend selected to create compatible host pools."
            )
        enable_pp_ticket = (
            self.host_memory_mode == "buffer_only"
            and self.pp_group is not None
            and torch.distributed.get_world_size(group=self.pp_group) > 1
        )
        if enable_pp_ticket and self.pp_prefetch_command_group is None:
            from sglang.srt.distributed.parallel_state import (
                create_custom_parallel_group,
            )

            self.pp_prefetch_command_group = create_custom_parallel_group(
                group_ranks=torch.distributed.get_process_group_ranks(self.pp_group),
                backend="gloo",
            )

        try:
            super().attach_storage_backend(
                storage_backend=storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=model_name,
                storage_backend_extra_config=storage_backend_extra_config,
            )
        except Exception:
            if self.pp_prefetch_command_group is not None:
                torch.distributed.destroy_process_group(self.pp_prefetch_command_group)
                self.pp_prefetch_command_group = None
            raise

        if (
            self.storage_backend.consumes_kv_hints()
            and self.page_get_func == self._generic_page_get
        ):
            logger.warning(
                "Storage backend %r consumes kv_hints, but its KV reads use the "
                "legacy batch_get(), which receives no extra_info. Lookups still "
                "carry hints; set extra_config interface_v1=1 so reads do too.",
                storage_backend,
            )

        for entry in host_pools or []:
            self.storage_backend.register_mem_host_pool_v2(entry.host_pool, entry.name)
        self.storage_backend.on_host_pools_registered()

    def detach_storage_backend(self):
        super().detach_storage_backend()
        if self.pp_prefetch_command_group is not None:
            torch.distributed.destroy_process_group(self.pp_prefetch_command_group)
            self.pp_prefetch_command_group = None
        with self.pp_prefetch_state_lock:
            self.pp_prefetch_states.clear()
            self.pp_prefetch_decisions.clear()

    def register_host_pool_entry(self, entry: PoolEntry) -> None:
        if not isinstance(self.mem_pool_host, HostPoolGroup):
            raise TypeError("Dynamic HiCache sidecars require HostPoolGroup.")
        storage_attached = self.enable_storage and self.storage_backend is not None
        if storage_attached and getattr(self.storage_host_pool, "dcp_size", 1) > 1:
            # Sidecars added after attach (e.g. the DFLASH draft) miss the
            # attach-time DCP check.
            check_dcp_l3_extra_pool(entry, self.storage_host_pool)
        self.mem_pool_host.add_entry(entry)
        if not entry.is_primary_index_anchor:
            self.extra_host_mem_release_queues.setdefault(entry.name, Queue())
        if storage_attached:
            self.storage_backend.register_mem_host_pool_v2(entry.host_pool, entry.name)

    @staticmethod
    def parse_storage_backend_extra_config(
        storage_backend_extra_config: Optional[str],
    ) -> tuple[dict, int, float, float, bool]:
        extra_config = {}
        if storage_backend_extra_config:
            if storage_backend_extra_config.startswith("@"):
                path = storage_backend_extra_config[1:]
                ext = os.path.splitext(path)[1].lower()
                with open(path, "rb" if ext == ".toml" else "r") as f:
                    if ext == ".json":
                        extra_config = json.load(f)
                    elif ext == ".toml":
                        import tomllib

                        extra_config = tomllib.load(f)
                    elif ext in (".yaml", ".yml"):
                        import yaml

                        extra_config = yaml.safe_load(f)
                    else:
                        raise ValueError(
                            f"Unsupported config file {path} (config format: {ext})"
                        )
            else:
                extra_config = json.loads(storage_backend_extra_config)

        prefetch_threshold = extra_config.pop("prefetch_threshold", 256)
        prefetch_timeout_base = extra_config.pop("prefetch_timeout_base", 1)
        prefetch_timeout_per_ki_token = extra_config.pop(
            "prefetch_timeout_per_ki_token", 0.25
        )
        hicache_storage_pass_prefix_keys = extra_config.pop(
            "hicache_storage_pass_prefix_keys", False
        )

        if not isinstance(prefetch_threshold, int):
            raise ValueError(
                f"prefetch_threshold must be int, got {type(prefetch_threshold).__name__}"
            )
        if not isinstance(prefetch_timeout_base, (int, float)):
            raise ValueError(
                f"prefetch_timeout_base must be number, got {type(prefetch_timeout_base).__name__}"
            )
        if not isinstance(prefetch_timeout_per_ki_token, (int, float)):
            raise ValueError(
                "prefetch_timeout_per_ki_token must be number, got "
                f"{type(prefetch_timeout_per_ki_token).__name__}"
            )
        if not isinstance(hicache_storage_pass_prefix_keys, bool):
            raise ValueError(
                "hicache_storage_pass_prefix_keys must be bool, got "
                f"{type(hicache_storage_pass_prefix_keys).__name__}"
            )

        return (
            extra_config,
            prefetch_threshold,
            float(prefetch_timeout_base),
            float(prefetch_timeout_per_ki_token),
            hicache_storage_pass_prefix_keys,
        )

    def clear_storage_backend(self) -> bool:
        if not self.enable_storage:
            logger.warning("Hierarchical cache storage backend is not enabled.")
            return False
        if not hasattr(self.storage_backend, "clear"):
            logger.warning(
                "Storage backend %s does not support clear operation.",
                type(self.storage_backend).__name__,
            )
            return False
        self.storage_backend.clear()
        return True

    def _init_extra_host_mem_release_queues(self) -> None:
        self.extra_host_mem_release_queues = {}
        entries = getattr(self.mem_pool_host, "entries", None) or []
        anchor_entry = getattr(self.mem_pool_host, "anchor_entry", None)
        for entry in entries:
            if entry is anchor_entry or entry.is_primary_index_anchor:
                continue
            self.extra_host_mem_release_queues[entry.name] = Queue()

    def _append_host_mem_release_pages(
        self, release_queue: Queue, host_indices: torch.Tensor, page_size: int
    ) -> None:
        if host_indices.numel() == 0:
            return
        for page in host_indices.split(page_size):
            release_queue.put(page)

    def append_host_mem_release(
        self,
        host_indices: Optional[torch.Tensor] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
    ):
        if host_indices is not None:
            self._append_host_mem_release_pages(
                self.host_mem_release_queue,
                host_indices,
                self.mem_pool_host.page_size,
            )
        for transfer in extra_pools or []:
            if transfer.host_indices is None or transfer.host_indices.numel() == 0:
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if (
                entry is None
                or entry.is_primary_index_anchor
                or transfer.indices_from_pool is not None
            ):
                continue
            release_queue = self.extra_host_mem_release_queues.get(transfer.name)
            if release_queue is None:
                continue
            self._append_host_mem_release_pages(
                release_queue, transfer.host_indices, entry.host_pool.page_size
            )

    def reset(self):
        self._stop_pp_prefetch_thread()
        super().reset()
        with self.pp_prefetch_state_lock:
            self.pp_prefetch_states.clear()
            self.pp_prefetch_decisions.clear()
        if self.enable_storage and self.pp_prefetch_command_group is not None:
            self.pp_prefetch_command_queue = Queue()
            self.pp_prefetch_command_thread = threading.Thread(
                target=self.pp_prefetch_command_thread_func,
                name="hicache-pp-ticket",
                daemon=True,
            )
            self.pp_prefetch_command_thread.start()
        if self.enable_storage:
            self.host_mem_release_queue.queue.clear()
            for release_queue in self.extra_host_mem_release_queues.values():
                release_queue.queue.clear()
            self.prefetch_tokens_occupied = 0

    def allocate_host_transfers(
        self,
        device_indices: torch.Tensor,
        extra_pools: Optional[list[PoolTransfer]] = None,
        *,
        reclaim: Optional[Callable[[int], Any]] = None,
        start_owner: Optional[int] = None,
    ) -> Optional[tuple[torch.Tensor, Optional[list[PoolTransfer]]]]:
        if self._uses_shared_host_domain(extra_pools):
            allocation = self.allocate_shared_host_transfers(
                device_indices, extra_pools
            )
            anchor = self.mem_pool_host.anchor_entry
            if (
                allocation is None
                and reclaim is not None
                and anchor.host_evict_fn is None
            ):
                reclaim(len(device_indices))
                allocation = self.allocate_shared_host_transfers(
                    device_indices, extra_pools
                )
            return allocation

        host_indices = self.mem_pool_host.alloc(
            len(device_indices), reclaim=reclaim, start_owner=start_owner
        )
        if host_indices is None:
            return None
        try:
            pool_transfers = self.mem_pool_host.resolve_host_transfers(
                extra_pools,
                primary_device_indices=device_indices,
                primary_host_indices=host_indices,
            )
        except BaseException as error:
            # No operation or DMA owns these slots until all pools resolve.
            # The side-pool resolver rolls back its own allocations.
            try:
                self.mem_pool_host.free(host_indices)
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        if pool_transfers is None and extra_pools:
            self.mem_pool_host.free(host_indices)
            return None
        return host_indices, pool_transfers

    def write(
        self,
        device_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[list[PoolTransfer]] = None,
        flush: bool = True,
        start_owner: Optional[int] = None,
        node_ids: Optional[list[int]] = None,
    ) -> Optional[torch.Tensor]:
        """Queue a D2H backup; flush=False defers the start_writing() submit.
        node_ids, when given, replaces node_id as the op's ack list."""
        allocation = self.allocate_host_transfers(
            device_indices, extra_pools, start_owner=start_owner
        )
        if allocation is None:
            return None
        host_indices, pool_transfers = allocation

        operation = CacheOperation(
            host_indices,
            device_indices,
            node_id,
            priority,
            pool_transfers=pool_transfers or None,
        )
        if node_ids is not None:
            operation.node_ids = list(node_ids)
        self.write_queue.append(operation)
        if flush:
            self.start_writing()
        return host_indices

    def _uses_shared_host_domain(
        self, extra_pools: Optional[list[PoolTransfer]]
    ) -> bool:
        anchor_pool = self.mem_pool_host.anchor_entry.host_pool
        if not uses_shared_host_layout(anchor_pool):
            return False
        domain = anchor_pool.shared_allocation_domain
        for transfer in extra_pools or []:
            if (
                transfer.indices_from_pool is not None
                or transfer.host_indices is not None
                or transfer.device_indices is None
            ):
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is not None and (
                not uses_shared_host_layout(entry.host_pool)
                or entry.host_pool.shared_allocation_domain is not domain
            ):
                return False
        return True

    def _alloc_shared_host_requests_with_reclaim(
        self, requests: list[tuple[PoolName, int]]
    ) -> Optional[list[torch.Tensor]]:
        entries = [self.mem_pool_host.entry_map[name] for name, _ in requests]
        domain = entries[0].host_pool.shared_allocation_domain
        if domain is None or any(
            entry.host_pool.shared_allocation_domain is not domain for entry in entries
        ):
            raise ValueError("Host pools do not share one allocation domain.")
        domain_requests = [
            (entry.host_pool.pool_label, need_size)
            for entry, (_, need_size) in zip(entries, requests, strict=True)
        ]

        # Scheduler drains commit the same logical host allocations and frees
        # across attention ranks. Layout compaction waits for local I/O before
        # allocating; transfer readiness does not change the capacity decision.
        allocated = domain.alloc_many(domain_requests)
        if allocated is not None:
            return allocated

        pools = [entry.host_pool for entry in entries]
        requested_bytes = sum(
            need_size * pool.size_per_token
            for pool, (_, need_size) in zip(pools, requests, strict=True)
        )
        requested_names = list(dict.fromkeys(name for name, _ in reversed(requests)))
        candidates = [self.mem_pool_host.entry_map[name] for name in requested_names]
        candidates.extend(
            entry
            for entry in self.mem_pool_host.entries
            if entry.name not in requested_names
            and uses_shared_host_layout(entry.host_pool)
            and entry.host_pool.shared_allocation_domain is domain
        )

        # alloc_many compacts the shared layout before reporting failure. Reclaim
        # only the remaining byte or per-side logical-slot shortfall, retrying
        # after every successful eviction. The callbacks release only evictable
        # tree entries; protected retraction backups remain safe.
        while True:
            made_progress = False
            for entry in candidates:
                if entry.host_evict_fn is None:
                    continue
                pool = entry.host_pool
                shortfall_bytes = max(
                    pool.page_size * pool.size_per_token,
                    requested_bytes - domain.free_bytes(),
                )
                tokens = (
                    (
                        (shortfall_bytes + pool.size_per_token - 1)
                        // pool.size_per_token
                        + pool.page_size
                        - 1
                    )
                    // pool.page_size
                    * pool.page_size
                )
                evicted = entry.host_evict_fn(tokens)
                if evicted <= 0:
                    continue
                made_progress = True
                allocated = domain.alloc_many(domain_requests)
                if allocated is not None:
                    return allocated
            if not made_progress:
                return None

    def allocate_shared_host_transfers(
        self,
        kv_device_indices: torch.Tensor,
        extra_pools: Optional[list[PoolTransfer]] = None,
    ) -> Optional[tuple[torch.Tensor, Optional[list[PoolTransfer]]]]:
        """Atomically reserve the anchor and all independent host side pools."""
        requests = [(self.mem_pool_host.anchor_entry.name, len(kv_device_indices))]
        request_transfers: list[PoolTransfer] = []
        for transfer in extra_pools or []:
            if transfer.indices_from_pool is not None:
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if (
                entry is None
                or transfer.host_indices is not None
                or transfer.device_indices is None
            ):
                continue
            requests.append((transfer.name, len(transfer.device_indices)))
            request_transfers.append(transfer)

        allocated = self._alloc_shared_host_requests_with_reclaim(requests)
        if allocated is None:
            return None
        host_indices = allocated[0]
        for transfer, indices in zip(request_transfers, allocated[1:], strict=True):
            transfer.host_indices = indices

        resolved = self.mem_pool_host.resolve_host_transfers(
            extra_pools,
            primary_device_indices=kv_device_indices,
            primary_host_indices=host_indices,
        )
        if resolved is None and extra_pools:
            for (name, _), indices in zip(requests, allocated, strict=True):
                self.mem_pool_host.free(indices, pool=name)
            for transfer in request_transfers:
                transfer.host_indices = None
            return None
        return host_indices, resolved

    def _shared_prefetch_requests(
        self, operation: PrefetchOperation, need_size: int
    ) -> tuple[list[tuple[PoolName, int]], list[PoolTransfer]]:
        anchor = self.mem_pool_host.anchor_entry
        pool_transfers = operation.pool_transfers or []
        requests = [(anchor.name, need_size)]
        sidecar_hit_pages = (
            operation.sidecar_hit_pages
            if operation.sidecar_hash_values is not None
            else need_size // self.page_size
        )
        independent_transfers = []
        for transfer in pool_transfers:
            if transfer.indices_from_pool is not None:
                continue
            if transfer.host_indices is not None:
                raise AssertionError(
                    "Shared prefetch pools must be allocated atomically."
                )
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is None:
                continue
            num_pages = len(transfer.keys or [])
            if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                num_pages = min(num_pages or 1, sidecar_hit_pages)
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                # One buffer page per complete block of the hit.
                block = max(1, int(transfer.block_pages))
                num_pages = min(num_pages, sidecar_hit_pages // block)
            requests.append((transfer.name, num_pages * entry.host_pool.page_size))
            independent_transfers.append(transfer)
        return requests, independent_transfers

    def can_fit_prefetch_host_buffers(
        self, operation: StorageOperation, need_size: int, *, empty: bool = True
    ) -> bool:
        anchor = self.mem_pool_host.anchor_entry
        if not uses_shared_host_layout(anchor.host_pool):
            return super().can_fit_prefetch_host_buffers(operation, need_size)
        domain = anchor.host_pool.shared_allocation_domain
        requests, _ = self._shared_prefetch_requests(operation, need_size)
        domain_requests = [
            (self.mem_pool_host.entry_map[name].host_pool.pool_label, size)
            for name, size in requests
        ]
        return domain.can_fit_many_then(domain_requests, (), empty=empty)

    def prefetch_rate_limited(self) -> bool:
        if self.host_memory_mode == "buffer_only" and uses_shared_host_layout(
            self.mem_pool_host.anchor_entry.host_pool
        ):
            # Shared-arena occupancy includes the Full and SWA byte footprint.
            return self.prefetch_tokens_occupied >= self.prefetch_capacity_limit
        return super().prefetch_rate_limited()

    def alloc_prefetch_host_buffers(
        self,
        operation: StorageOperation,
        need_size: int,
        *,
        start_owner: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Atomically allocate every prefetch slice from a shared arena."""
        anchor = self.mem_pool_host.anchor_entry
        if not uses_shared_host_layout(anchor.host_pool):
            host_indices = super().alloc_prefetch_host_buffers(
                operation, need_size, start_owner=start_owner
            )
            if host_indices is not None:
                self._sync_prefetch_trailing_keys(operation, need_size)
            return host_indices

        requests, independent_transfers = self._shared_prefetch_requests(
            operation, need_size
        )

        allocated = self._alloc_shared_host_requests_with_reclaim(requests)
        if allocated is None:
            return None
        self._sync_prefetch_trailing_keys(operation, need_size)
        for transfer, indices in zip(independent_transfers, allocated[1:], strict=True):
            transfer.host_indices = indices
        return allocated[0]

    def _sync_prefetch_trailing_keys(
        self, operation: StorageOperation, need_size: int
    ) -> None:
        # Scheduler thread, rank-agreed hit: a rank whose KV read falls short
        # skips the sidecar read, yet its discard must heal the same keys.
        self._sync_trailing_keys(
            operation.pool_transfers or [],
            operation.sidecar_hash_values or operation.hash_value,
            (
                operation.sidecar_hit_pages
                if operation.sidecar_hash_values is not None
                else need_size // self.page_size
            ),
        )

    def allocate_storage_hit(
        self,
        operation: StorageOperation,
        hit_tokens: int,
        *,
        allow_partial: bool,
        min_tokens: int,
        evict_host: Callable[[int], int],
        start_owner: Optional[int] = None,
    ) -> tuple[Optional[torch.Tensor], int]:
        # Logical-page KV sharding: the owner class of the first page's slot.
        shard_kwargs = {} if start_owner is None else {"start_owner": start_owner}
        host_indices = self.alloc_prefetch_host_buffers(
            operation, hit_tokens, **shard_kwargs
        )
        shared = uses_shared_host_layout(self.mem_pool_host.anchor_entry.host_pool)
        if host_indices is None and not shared:
            evict_host(hit_tokens)
            host_indices = self.alloc_prefetch_host_buffers(
                operation, hit_tokens, **shard_kwargs
            )
        if host_indices is not None or not allow_partial:
            return host_indices, hit_tokens

        if shared:
            low, high = 0, hit_tokens // self.page_size
            while low < high:
                mid = (low + high + 1) // 2
                if self.can_fit_prefetch_host_buffers(
                    operation, mid * self.page_size, empty=False
                ):
                    low = mid
                else:
                    high = mid - 1
            alloc_len = low * self.page_size
        else:
            available = self.mem_pool_host.available_size()
            alloc_len = min(hit_tokens, available - available % self.page_size)
        if alloc_len >= min_tokens:
            host_indices = self.alloc_prefetch_host_buffers(
                operation, alloc_len, **shard_kwargs
            )
        return host_indices, alloc_len

    def free_prefetch_host_buffers(
        self, operation: StorageOperation, host_indices: torch.Tensor
    ) -> None:
        """Roll back an unsubmitted prefetch's anchor and independent pools."""
        pool_transfers = operation.pool_transfers or []
        self.mem_pool_host.free(host_indices)
        for transfer in pool_transfers:
            if transfer.indices_from_pool is not None or transfer.host_indices is None:
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is not None:
                entry.host_pool.free(transfer.host_indices)
            transfer.host_indices = None

    def _move_op_indices(
        self, op: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[PoolTransfer]]]:
        return self.move_hybrid_indices(op)

    def _move_write_operation(
        self, op: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[PoolTransfer]]]:
        host_group = self.mem_pool_host
        if self.is_kv_sharded:
            return self.move_hybrid_indices(op, write_back_jit=True)
        if self.io_backend != "kernel" or host_group.layout not in (
            "page_first",
            "page_unified",
        ):
            return self.move_hybrid_indices(op)
        if not host_group.supports_per_pool_backup_indices:
            if not host_group.can_use_write_back_jit:
                return self.move_hybrid_indices(op)
            return op.host_indices, op.device_indices, op.pool_transfers

        return self.move_hybrid_indices(op, write_back_jit=True)

    def _l2_transfers(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ) -> list[L2Transfer]:
        anchor = self.mem_pool_host.anchor_entry
        transfers = []
        if host_indices.numel() > 0:
            transfers.append(
                L2Transfer(
                    host_pool=anchor.host_pool,
                    device_pool=anchor.device_pool,
                    host_indices=host_indices,
                    device_indices=device_indices,
                    layer_mapper=anchor.layer_mapper,
                    device_translate=anchor.device_translate,
                )
            )
        for pool_transfer in pool_transfers or []:
            if (
                pool_transfer.host_indices is None
                or pool_transfer.device_indices is None
            ):
                raise ValueError(f"Unresolved L2 transfer for {pool_transfer.name}.")
            if (
                pool_transfer.host_indices.numel() == 0
                and pool_transfer.device_indices.numel() == 0
            ):
                continue
            entry = self.mem_pool_host.entry_map[pool_transfer.name]
            transfers.append(
                L2Transfer(
                    host_pool=entry.host_pool,
                    device_pool=entry.device_pool,
                    host_indices=pool_transfer.host_indices,
                    device_indices=pool_transfer.device_indices,
                    layer_mapper=entry.layer_mapper,
                    device_translate=entry.device_translate,
                )
            )
        return transfers

    def _l2_load_transfers(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ) -> list[L2Transfer]:
        transfers = self._l2_transfers(host_indices, device_indices, pool_transfers)
        transfers_by_entry = {
            (id(t.host_pool), id(t.device_pool)): t for t in transfers
        }
        for entry in self.mem_pool_host.entry_map.values():
            target_transfer = transfers_by_entry.get(
                (id(entry.host_pool), id(entry.device_pool))
            )
            if target_transfer is None or target_transfer.layer_mapper is None:
                continue
            for depth, draft_device_pool in enumerate(entry.packed_draft_device_pools):
                draft_host_layer = target_transfer.layer_mapper(
                    self.transfer_layer_id_max + depth
                )
                if draft_host_layer is None:
                    continue

                # Finish every draft before the final target-layer event,
                # including chains deeper than the target model.
                def draft_layer_mapper(
                    layer_id: int,
                    *,
                    expected_layer_id: int = min(depth, self.transfer_layer_id_max - 1),
                    host_layer_id: int = draft_host_layer,
                ) -> Optional[int]:
                    if layer_id == expected_layer_id:
                        return host_layer_id
                    return None

                transfers.append(
                    L2Transfer(
                        host_pool=target_transfer.host_pool,
                        device_pool=draft_device_pool,
                        host_indices=target_transfer.host_indices,
                        device_indices=target_transfer.device_indices,
                        layer_mapper=draft_layer_mapper,
                        is_draft=True,
                    )
                )
        return transfers

    def _num_tokens_by_pool(self, op: CacheOperation) -> dict[str, int]:
        """Per-pool token counts for a merged transfer op (anchor + extra
        pools), shared by D->H write and H->D load acks; sidecar transfers
        reusing another pool's indices are excluded."""
        counts = {str(self.mem_pool_host.anchor_entry.name): len(op.device_indices)}
        for transfer in op.pool_transfers or []:
            if transfer.indices_from_pool is not None or transfer.host_indices is None:
                continue
            name = str(transfer.name)
            counts[name] = counts.get(name, 0) + len(transfer.host_indices)
        return counts

    def _transfer_num_bytes(self, op: CacheOperation) -> int:
        """Total bytes moved by a merged transfer op across all pools.

        Sidecar transfers riding another pool's indices are included here but
        excluded from the per-pool token counts.
        """
        anchor = self.mem_pool_host.anchor_entry

        def transferred_tokens(indices, pool=None):
            if self.is_kv_sharded and pool not in self.kv_shard_replicated_pools:
                return int(
                    anchor.host_pool.placement.local_mask(
                        indices, anchor.host_pool.shard_rank
                    ).sum()
                )
            return len(indices)

        kv_tokens = (
            transferred_tokens(op.host_indices)
            if self.is_kv_sharded
            else len(op.device_indices)
        )
        num_bytes = kv_tokens * anchor.host_pool.size_per_token
        # Slot counts of the pools sidecars can ride on.
        source_len = {self.mem_pool_host.anchor_entry.name: kv_tokens}
        for t in op.pool_transfers or []:
            if t.indices_from_pool is None and t.host_indices is not None:
                source_len[t.name] = source_len.get(t.name, 0) + transferred_tokens(
                    t.host_indices, t.name
                )
        for t in op.pool_transfers or []:
            entry = self.mem_pool_host.entry_map.get(t.name)
            if entry is None:
                continue
            if t.indices_from_pool is not None:
                num_slots = source_len.get(t.indices_from_pool, 0)
            else:
                num_slots = (
                    transferred_tokens(t.host_indices, t.name)
                    if t.host_indices is not None
                    else 0
                )
            num_bytes += num_slots * entry.host_pool.size_per_token
        return num_bytes

    def load(
        self,
        host_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[list[PoolTransfer]] = None,
        *,
        device_indices: Optional[torch.Tensor] = None,
        anchor_indices: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Queue an H2D of ``host_indices`` into freshly allocated FULL rows,
        or into caller-owned ``device_indices`` (kept on failure); side pools
        bind their device slots against ``anchor_indices`` (default: the KV
        destination rows)."""
        need_load_kv = host_indices.numel() > 0
        caller_owned = device_indices is not None

        full_allocator = getattr(
            self.mem_pool_device_allocator,
            "full_attn_allocator",
            self.mem_pool_device_allocator,
        )
        start_class = None
        if caller_owned:
            assert len(device_indices) == len(host_indices)
        elif not need_load_kv:
            device_indices = torch.empty((0,), dtype=torch.int64, device=self.device)
        elif self.kv_storage is not None:
            take_owner_rows, _ = self.kv_storage.owner_load_alloc()
            device_indices = take_owner_rows(len(host_indices))
            if device_indices is None:
                return None
        else:
            if isinstance(full_allocator, PageInterleavePoolAllocator):
                # Loaded pages keep their host copies' owners; host slots share
                # the device placement, so the first page id gives the class.
                start_class = int(host_indices[0]) // full_allocator.page_size
                device_indices = full_allocator.alloc_cyclic(
                    start_class=start_class, need_size=len(host_indices)
                )
            else:
                device_indices = full_allocator.alloc(len(host_indices))
            if device_indices is None:
                return None

        pool_transfers = self._resolve_device_transfers(
            extra_pools,
            kv_device_indices=(
                anchor_indices if anchor_indices is not None else device_indices
            ),
            kv_host_indices=host_indices,
        )
        if pool_transfers is None and extra_pools:
            if need_load_kv and not caller_owned:
                if self.kv_storage is not None:
                    _, give_back = self.kv_storage.owner_load_alloc()
                    give_back(device_indices)
                elif start_class is not None:
                    # A cyclic run goes back by the class it was drawn from.
                    full_allocator.free_segment(
                        device_indices, start_pos=0, rotation_base=start_class
                    )
                else:
                    full_allocator.free(device_indices)
            return None

        self.load_queue.append(
            CacheOperation(
                host_indices,
                device_indices,
                node_id,
                priority,
                pool_transfers=pool_transfers or None,
            )
        )
        return device_indices

    def prefetch(
        self,
        handle: CacheRequestHandle,
        new_input_tokens: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
        assume_stored: bool = False,
        *,
        storage_read_metadata: Optional[dict[str, Any]] = None,
        kv_event_metadata_builder: Optional[Callable[[list[str]], dict]] = None,
    ) -> PrefetchOperation:
        operation = PrefetchOperation(
            handle,
            new_input_tokens,
            last_hash,
            prefix_keys=prefix_keys,
            pool_transfers=extra_pools,
            assume_stored=assume_stored,
            storage_read_metadata=storage_read_metadata,
            kv_event_metadata_builder=kv_event_metadata_builder,
        )
        self.prefetch_queue.put(operation)
        return operation

    def get_prefetch_submission(self, rid: str) -> Optional[PrefetchSubmission]:
        if self.pp_prefetch_command_group is None:
            return None
        if self.storage_config.pp_rank != 0:
            return PrefetchSubmission()
        with self.pp_prefetch_state_lock:
            state = self.pp_prefetch_states.get(rid)
            if state is not None:
                return PrefetchSubmission(decision=not state.consumed)
            if rid not in self.pp_prefetch_decisions:
                return None
            decision = self.pp_prefetch_decisions[rid]
        return PrefetchSubmission(decision=decision is PPPrefetchDecision.TICKETED)

    def submit_prefetch(
        self,
        handle: CacheRequestHandle,
        prefetch_key: RadixKey,
        last_hash: Optional[str],
        prefix_keys: Optional[List[str]],
        matched_prefix_tokens: Optional[List[int]],
        pool_transfers: Optional[list[PoolTransfer]],
        assume_stored: bool = False,
        *,
        media_identity: MediaPrefixIdentity = MediaPrefixIdentity(),
        storage_read_metadata: Optional[dict[str, Any]] = None,
        kv_event_metadata_builder: Optional[Callable[[list[str]], dict]] = None,
    ) -> PrefetchSubmission:
        if self.pp_prefetch_command_group is None:
            return PrefetchSubmission(
                operation=self.prefetch(
                    handle,
                    prefetch_key,
                    last_hash,
                    prefix_keys,
                    extra_pools=pool_transfers,
                    assume_stored=assume_stored,
                    storage_read_metadata=storage_read_metadata,
                    kv_event_metadata_builder=kv_event_metadata_builder,
                )
            )
        # PP tickets carry no kv_event_metadata: a backend that publishes KV
        # events is rejected at PP > 1 (UnifiedRadixCache.init_hicache).

        if self.storage_config.pp_rank != 0:
            raise RuntimeError("Only PP0 can submit a PP prefetch ticket.")

        rid = handle.rid
        ticket = PPPrefetchTicket(
            handle=handle,
            prefetch_key=RadixKey(
                array("q", prefetch_key.token_ids),
                extra_key=prefetch_key.extra_key,
                cache_salt=prefetch_key.cache_salt,
                request_cache_salt=prefetch_key.request_cache_salt,
                is_bigram=prefetch_key.is_bigram,
                media_identity=prefetch_key.media_identity,
            ),
            last_hash=last_hash,
            prefix_keys=list(prefix_keys) if prefix_keys else None,
            matched_prefix_tokens=list(matched_prefix_tokens or []),
            media_identity=media_identity,
            pool_specs=tuple(
                PPPrefetchPoolSpec.from_transfer(transfer)
                for transfer in pool_transfers or []
            ),
            storage_read_metadata=storage_read_metadata,
        )
        operation = PrefetchOperation(
            handle,
            ticket.prefetch_key,
            last_hash,
            prefix_keys=ticket.prefix_keys,
            pool_transfers=pool_transfers,
            storage_read_metadata=ticket.storage_read_metadata,
        )

        # Query and allocate in ticket order on the worker.
        # Admission waits for the normal completion ACK, including misses.
        operation.is_pp_broadcast = True
        state = PPPrefetchState(ticket=ticket, operation=operation)
        with self.pp_prefetch_state_lock:
            if rid in self.pp_prefetch_states:
                raise RuntimeError(f"Duplicate PP prefetch request id: {rid}")
            self.pp_prefetch_states[rid] = state
            self.pp_prefetch_decisions[rid] = PPPrefetchDecision.TICKETED

        self.pp_prefetch_command_queue.put(ticket)
        return PrefetchSubmission(operation=operation, decision=True)

    def _allocate_pp_prefetch_buffers(
        self, ticket: PPPrefetchTicket, operation: PrefetchOperation
    ) -> bool:
        allocated: list[tuple[PoolName, torch.Tensor]] = []

        def alloc(
            name: PoolName, size: int, num_pages: int = 0
        ) -> Optional[torch.Tensor]:
            try:
                if size == 0 and num_pages:
                    size = num_pages * self.mem_pool_host.get_pool(name).page_size
                indices = self.mem_pool_host.alloc(size, pool=name)
            except Exception:
                for pool, owned in reversed(allocated):
                    self.mem_pool_host.free(owned, pool=pool)
                raise
            if indices is not None:
                allocated.append((name, indices))
            return indices

        host_indices = alloc(PoolName.KV, operation.storage_hit_count)
        if host_indices is None:
            return False

        existing = {
            transfer.name: transfer for transfer in operation.pool_transfers or []
        }
        sources: dict[PoolName, torch.Tensor] = {PoolName.KV: host_indices}
        transfers: list[PoolTransfer] = []
        for spec in ticket.pool_specs:
            transfer = existing.get(spec.name)
            if spec.indices_from_pool is None:
                indices = transfer.host_indices if transfer is not None else None
                if indices is None:
                    indices = alloc(
                        spec.name,
                        spec.num_slots,
                        min(
                            len(spec.keys or []),
                            operation.storage_hit_count // self.page_size,
                        ),
                    )
                if indices is None:
                    for name, owned in reversed(allocated):
                        self.mem_pool_host.free(owned, pool=name)
                    return False
                sources[spec.name] = indices
            else:
                indices = sources.get(spec.indices_from_pool)
                if indices is None:
                    for name, owned in reversed(allocated):
                        self.mem_pool_host.free(owned, pool=name)
                    return False
            transfers.append(spec.to_transfer(indices))

        operation.host_indices = host_indices
        operation.pool_transfers = transfers or None
        operation.pool_transfers_done = not bool(transfers)
        self.prefetch_tokens_occupied += len(host_indices)
        return True

    def _free_pp_prefetch_state(self, state: PPPrefetchState) -> None:
        operation = state.operation
        if operation.host_indices is not None:
            self.mem_pool_host.free(operation.host_indices, pool=PoolName.KV)
            self.prefetch_tokens_occupied -= len(operation.host_indices)
            operation.host_indices = None
        for transfer in operation.pool_transfers or []:
            if transfer.indices_from_pool is None and transfer.host_indices is not None:
                self.mem_pool_host.free(transfer.host_indices, pool=transfer.name)
                transfer.host_indices = None

    def is_pp_prefetch_ready(self, rid: str) -> bool:
        with self.pp_prefetch_state_lock:
            state = self.pp_prefetch_states.get(rid)
            if state is None or state.consumed:
                return False
            thread = self.pp_prefetch_command_thread
            if thread is not None and not thread.is_alive():
                raise RuntimeError(f"PP HiCache ticket thread exited: req={rid}")
            return state.ready_event.is_set()

    def take_ready_pp_prefetch(self, rid: str) -> Optional[PPPrefetchState]:
        with self.pp_prefetch_state_lock:
            state = self.pp_prefetch_states.get(rid)
        if state is None or state.consumed:
            return None
        state.ready_event.wait()
        with self.pp_prefetch_state_lock:
            if self.pp_prefetch_states.get(rid) is not state or state.consumed:
                return None
            # Keep the ticket for deduplication until the request finishes.
            state.consumed = True
            self.pp_prefetch_decisions.pop(rid, None)
            if (
                state.operation.host_indices is None
                or state.operation.completed_tokens == 0
            ):
                self._free_pp_prefetch_state(state)
            return state

    def release_pp_prefetch(self, rid: str) -> bool:
        """Retire a ticket; free only buffers not handed to buffer mode."""
        with self.pp_prefetch_state_lock:
            decision = self.pp_prefetch_decisions.pop(rid, None)
            state = self.pp_prefetch_states.get(rid)
            if state is None:
                if decision not in (None, PPPrefetchDecision.SKIPPED):
                    # Request rejection may precede local ticket registration.
                    self.pp_prefetch_decisions[rid] = PPPrefetchDecision.CANCELLED
                    return True
                return False
            if state.consumed:
                self.pp_prefetch_states.pop(rid)
                return False  # Buffer mode owns any remaining staging buffers.
            state.release_requested = True
            if state.ready_event.is_set():
                self._free_pp_prefetch_state(state)
                self.pp_prefetch_states.pop(rid, None)
            return True

    def _gather_pp_query_layout(self) -> dict:
        # A ticket can use a pool only if all its readers registered their
        # object names. A pool registered later takes the local query path.
        backend = self.storage_backend
        try:
            namespace = backend.pp_query_namespace()
            layout = backend.pp_query_layout()
        except Exception:
            logger.warning("Mooncake layout cannot be queried from PP0.", exc_info=True)
            namespace, layout = None, {}
        for group in self.prefetch_hits_sync_groups:
            peers = self._all_gather_object((namespace, layout), group)
            if all(
                tag == namespace and peer.keys() == layout.keys() for tag, peer in peers
            ):
                layout = {
                    name: tuple(sorted({s for _, peer in peers for s in peer[name]}))
                    for name in layout
                }
            else:
                layout = {}
        return layout

    def _query_pp_ticket(self, ticket, layout, local_groups):
        result = None
        rank = torch.distributed.get_rank()
        if self.storage_config.tp_rank == self.storage_config.attn_cp_rank == 0:
            transfers = [spec.to_transfer() for spec in ticket.pool_specs]
            if layout.get(PoolName.KV):
                transfers.insert(0, PoolTransfer(name=PoolName.KV))
            if transfers and all(t.name in layout for t in transfers):
                operation = self.pp_prefetch_states[ticket.handle.rid].operation
                result = PoolTransferResult.empty()
                if not self.storage_stop_event.is_set():
                    try:
                        hashes = get_storage_hash_str(
                            ticket.prefetch_key,
                            ticket.last_hash,
                            page_size=self.page_size,
                        )
                        operation.all_hash_values = hashes
                        extra_info = self._storage_read_extra_info(operation)
                        result = self.storage_backend.batch_exists_v2(
                            hashes, transfers, extra_info, pool_suffixes=layout
                        )
                        if (
                            result.restorable_prefix_pages is not None
                            and len(result.restorable_prefix_pages)
                            == result.kv_hit_pages
                        ):
                            result.restorable_prefix_pages = None
                    except Exception:
                        logger.exception(
                            "PP HiCache global query failed for req=%s.",
                            ticket.handle.rid,
                        )
        # Share the leader's decision within PP0, even on lookup failure. Each
        # lane's existing command broadcast then carries it along the pipeline.
        for group in local_groups:
            src = torch.distributed.get_process_group_ranks(group)[0]
            result = broadcast_pyobj([result], rank, group, src=src)[0]
        return result

    def pp_prefetch_command_thread_func(self) -> None:
        group = self.pp_prefetch_command_group
        assert group is not None
        rank = torch.distributed.get_rank()
        source = torch.distributed.get_process_group_ranks(group)[0]
        is_source = self.storage_config.pp_rank == 0
        discover_layout = self.storage_backend_type == "mooncake" and callable(
            getattr(type(self.storage_backend), "pp_query_layout", None)
        )
        layout = None
        local_groups = []

        while True:
            objects = []
            if is_source:
                try:
                    objects = [self.pp_prefetch_command_queue.get(timeout=60)]
                except Empty:
                    pass  # Complete idle broadcasts before the group times out.
            try:
                if is_source and objects and objects[0] is not None and layout:
                    objects[0].global_hit = self._query_pp_ticket(
                        objects[0], layout, local_groups
                    )
                objects = broadcast_pyobj(objects, rank, group, src=source)
                if not objects:
                    continue
                ticket = objects[0]
                if ticket is None:
                    return

                if discover_layout:
                    # Startup can register draft/sidecar pools after backend attach.
                    # The first ticket discovers their layout on the worker.
                    discover_layout = False
                    layout = self._gather_pp_query_layout()
                    get_ranks = torch.distributed.get_process_group_ranks
                    pp_ranks = get_ranks(self.pp_group)
                    local_groups = [
                        g
                        for g in self.prefetch_hits_sync_groups
                        if get_ranks(g) != pp_ranks
                    ]
                rid = ticket.handle.rid
                with self.pp_prefetch_state_lock:
                    state = self.pp_prefetch_states.get(rid)
                    if state is None:
                        operation = PrefetchOperation(
                            ticket.handle,
                            ticket.prefetch_key,
                            ticket.last_hash,
                            prefix_keys=ticket.prefix_keys,
                            # PP0 decided from its own backend; honor ours too.
                            storage_read_metadata=(
                                ticket.storage_read_metadata
                                if self.storage_backend.consumes_kv_hints()
                                else None
                            ),
                            # Keep sidecar ACKs aligned even if allocation fails.
                            pool_transfers=[
                                spec.to_transfer() for spec in ticket.pool_specs
                            ]
                            or None,
                        )
                        operation.is_pp_broadcast = True
                        state = PPPrefetchState(ticket=ticket, operation=operation)
                        self.pp_prefetch_states[rid] = state
                    decision = self.pp_prefetch_decisions.get(rid)
                    if decision is PPPrefetchDecision.CANCELLED:
                        state.release_requested = True
                        self.pp_prefetch_decisions.pop(rid)
                    operation = state.operation

                operation.pp_global_hit = ticket.global_hit
                try:
                    if self.storage_stop_event.is_set():
                        operation.query_pool_hit_pages = {}
                        hash_value, storage_hit_count = [], 0
                    elif ticket.global_hit is None:
                        hash_value, storage_hit_count = self._storage_hit_query(
                            operation
                        )
                    else:
                        hash_value, storage_hit_count = self._storage_hit_query(
                            operation, ticket.global_hit
                        )
                    if storage_hit_count:
                        storage_hit_count = min(
                            storage_hit_count,
                            self.mem_pool_host.available_size(pool=PoolName.KV),
                        )
                        storage_hit_count -= storage_hit_count % self.page_size
                        operation.storage_hit_count = storage_hit_count
                        if (
                            storage_hit_count == 0
                            or storage_hit_count < self.prefetch_threshold
                            or not self._allocate_pp_prefetch_buffers(ticket, operation)
                        ):
                            storage_hit_count = 0
                except Exception:
                    logger.exception(
                        "PP HiCache query or allocation failed for req=%s.", rid
                    )
                    operation.query_pool_hit_pages = {}
                    hash_value, storage_hit_count = [], 0

                if ticket.global_hit is None:
                    storage_hit_count = self._sync_prefetch_hit_query(
                        operation, storage_hit_count
                    )
                else:
                    if not storage_hit_count:
                        _finish_op_trace(operation)
                    _build_kv_event_metadata(
                        operation, storage_hit_count // self.page_size
                    )
                if operation.host_indices is not None:
                    tail = operation.host_indices[storage_hit_count:]
                    if tail.numel():
                        self.mem_pool_host.free(tail, pool=PoolName.KV)
                        self.prefetch_tokens_occupied -= len(tail)
                        operation.host_indices = operation.host_indices[
                            :storage_hit_count
                        ]
                operation.hash_value = hash_value[: storage_hit_count // self.page_size]
                operation.storage_hit_count = storage_hit_count
                operation.storage_start = len(ticket.matched_prefix_tokens)
                operation.pool_storage_result = PoolTransferResult.empty()
                if storage_hit_count == 0:
                    if operation.host_indices is None:
                        operation.host_indices = torch.empty(0, dtype=torch.int64)
                    operation.mark_terminate()
                if operation.pool_transfers:
                    self._resolve_sidecar_kv_derived_pool_transfers(operation)
                self.prefetch_buffer.put(operation)
            except Exception:
                logger.exception("PP HiCache ticket processing failed.")
                # Query/allocation failures already follow the agreed ACK path.
                # An unexpected failure cannot safely continue the collectives.
                return
            finally:
                if is_source and objects:
                    self.pp_prefetch_command_queue.task_done()

    def write_storage(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
        *,
        kv_event_metadata: Optional[dict] = None,
    ) -> int:
        operation = StorageOperation(
            host_indices,
            token_ids,
            hash_value=hash_value,
            prefix_keys=prefix_keys,
            pool_transfers=extra_pools,
            kv_event_metadata=kv_event_metadata,
        )
        self.backup_queue.put(operation)
        return operation.id

    def _storage_hit_query(self, operation, hit_result=None) -> tuple[list[str], int]:
        hash_value = operation.all_hash_values if hit_result is not None else None
        if hash_value is None:
            hash_value = get_storage_hash_str(
                operation.token_ids, operation.last_hash, page_size=self.page_size
            )
            operation.all_hash_values = hash_value

        if operation.assume_stored:
            # A prior hit on a suffix of this span proved it stored, and writes
            # are prefix-covered, so re-querying only adds a round trip. Nothing
            # is verified now, so no pool gets a verdict to learn from.
            kv_hit_pages = len(hash_value)
            operation.pool_storage_result.update_kv_hit_pages(kv_hit_pages)
            operation.query_pool_hit_pages = {}
            return hash_value, kv_hit_pages * self.page_size

        if hit_result is None:
            extra_info = self._storage_read_extra_info(operation)
            if operation.pool_transfers:
                hit_result = self.storage_backend.batch_exists_v2(
                    hash_value, operation.pool_transfers, extra_info
                )
            else:
                kv_hit_count = self.storage_backend.batch_exists(hash_value, extra_info)
                hit_result = PoolTransferResult(
                    kv_hit_pages=kv_hit_count, extra_pool_hit_pages={}
                )

        kv_hit_pages = hit_result.kv_hit_pages
        operation.pool_storage_result.update_kv_hit_pages(kv_hit_pages)
        operation.pool_storage_result.restorable_prefix_pages = (
            hit_result.restorable_prefix_pages
        )
        # Each pool's own boundary (the KV pool's where the backend reports
        # it, else the folded cut); the beliefs heal pool by pool. A pool the
        # backend did not report carries no verdict.
        pool_hits = hit_result.extra_pool_hit_pages
        operation.query_pool_hit_pages = {
            PoolName.KV: pool_hits.get(PoolName.KV, kv_hit_pages)
        }
        for transfer in operation.pool_transfers or ():
            if transfer.name in pool_hits:
                operation.query_pool_hit_pages[transfer.name] = pool_hits[transfer.name]

        return (
            hash_value[:kv_hit_pages],
            kv_hit_pages * self.page_size,
        )

    @staticmethod
    def _storage_read_extra_info(operation) -> HiCacheStorageExtraInfo:
        # Carry caller_id/caller_role + the exported span ids (when present)
        # plus request_id to the storage backend.
        return HiCacheStorageExtraInfo(
            prefix_keys=operation.prefix_keys.copy() if operation.prefix_keys else None,
            extra_info=_storage_read_extra(operation),
        )

    def _sync_prefetch_hit_query(self, operation, storage_hit_count: int) -> int:
        """One MIN collective for the folded hit count and every host pool's
        own boundary, named windows included (`_host_pool_schema`), so
        per-pool beliefs stay rank-identical. A pool omitted by any rank
        heals from the folded cut without learning presence."""
        if any(
            transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES
            for transfer in operation.pool_transfers or []
        ):
            # A trailing state can exist at 512 and 1024 but not at 768. Taking
            # MIN of each rank's longest hit would choose a missing checkpoint,
            # so reduce one restorable flag per prefix length instead. Use the
            # request span (identical on every rank) for the collective shape,
            # including when one rank skipped its query due to cancellation.
            hits = [0] * (len(operation.token_ids) // self.page_size + 1)
            hits[0] = 1
            if storage_hit_count > 0:
                pages = operation.pool_storage_result.restorable_prefix_pages
                if pages is None:
                    # Backends without sparse-boundary results keep their
                    # contiguous-prefix contract. File and Mooncake return a set.
                    pages = range(1, storage_hit_count // self.page_size + 1)
                # Callers may cap the hit to allocated host space after the
                # query; a checkpoint past that cap has nowhere to load.
                for page in pages:
                    if 0 < page <= storage_hit_count // self.page_size:
                        hits[page] = 1
        else:
            hits = [storage_hit_count]
        pools = self._host_pool_schema(self.prefetch_hits_sync_groups)
        local = operation.query_pool_hit_pages
        packed = torch.tensor(
            hits + [local.get(pool, _NO_POOL_VERDICT) for pool in pools],
            dtype=torch.int,
        )
        self._all_reduce(
            packed,
            torch.distributed.ReduceOp.MIN,
            self.prefetch_hits_sync_groups,
        )
        reduced = packed.tolist()
        storage_hit_count = int(reduced[0])
        if storage_hit_count == 0:
            # A miss is never sent to the transfer worker, so finish its span here.
            _finish_op_trace(operation)
        operation.query_pool_hit_pages = {
            pool: pages
            for pool, pages in zip(pools, reduced[len(hits) :], strict=True)
            if pages != _NO_POOL_VERDICT
        }
        if len(hits) > 1:
            restorable = reduced[: len(hits)]
            agreed_pages = max(i for i, ok in enumerate(restorable) if ok)
            self._lease_agreed_prefix(operation=operation, pages=agreed_pages)
            storage_hit_count = agreed_pages * self.page_size
        # After the reduce and outside the query's guard, so a failed build
        # never turns this hit into a miss on any rank.
        _build_kv_event_metadata(operation, storage_hit_count // self.page_size)
        return storage_hit_count

    def _lease_agreed_prefix(self, *, operation, pages: int) -> None:
        """Re-query an agreed prefix shorter than this rank's longest hit, which its query did not lease."""
        local = operation.pool_storage_result.restorable_prefix_pages
        if pages == 0 or not local or pages >= max(local):
            return
        try:
            self.storage_backend.batch_exists_v2(
                keys=operation.all_hash_values[:pages],
                pool_transfers=operation.pool_transfers,
                extra_info=self._storage_read_extra_info(operation),
            )
        except Exception:
            logger.warning("HiCache storage lease query failed", exc_info=True)

    def _move_pool_indices(
        self, host_pool, host_indices, device_indices, *, write_back_jit: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if uses_shared_host_layout(host_pool):
            return host_indices, device_indices
        if write_back_jit and host_pool.can_use_write_back_jit:
            if host_indices.is_cuda:
                host_indices = host_indices.cpu()
            return host_indices, device_indices
        return self.move_indices(host_indices, device_indices)

    def move_hybrid_indices(
        self, operation: CacheOperation, *, write_back_jit: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[PoolTransfer]]]:
        if self.is_kv_sharded:
            return self._move_kv_shard_indices(operation, write_back_jit=write_back_jit)
        host_indices, device_indices = self._move_pool_indices(
            self.mem_pool_host.anchor_entry.host_pool,
            operation.host_indices,
            operation.device_indices,
            write_back_jit=write_back_jit,
        )
        resolved_pool_transfers = None
        if operation.pool_transfers:
            resolved_pool_transfers = []
            for transfer in operation.pool_transfers:
                transfer_host_indices, transfer_device_indices = (
                    self._move_pool_indices(
                        self.mem_pool_host.entry_map[transfer.name].host_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        write_back_jit=write_back_jit,
                    )
                )
                # Tree-owned transfers keep their original radix-tree indices.
                resolved_pool_transfers.append(
                    replace(
                        transfer,
                        host_indices=transfer_host_indices,
                        device_indices=transfer_device_indices,
                    )
                )
        return host_indices, device_indices, resolved_pool_transfers

    def _move_kv_shard_indices(
        self, operation: CacheOperation, *, write_back_jit: bool
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[PoolTransfer]]]:
        """Prepare owner-local indices without changing tree/queue-owned state."""
        anchor = self.mem_pool_host.anchor_entry.host_pool
        local_indices = {}

        def prepare(host_pool, host, device):
            # KV-derived indexers use the anchor's ownership, even though their
            # native host pools do not carry a placement of their own.
            key = (id(host), id(device))
            if key not in local_indices:
                local_indices[key] = anchor.owned_rows(host, device)
            host, device = local_indices[key]
            if host.numel() == 0:
                return host, device
            return self._move_pool_indices(
                host_pool, host, device, write_back_jit=write_back_jit
            )

        host_indices, device_indices = prepare(
            anchor, operation.host_indices, operation.device_indices
        )
        resolved_pool_transfers = None
        if operation.pool_transfers:
            resolved_pool_transfers = []
            for transfer in operation.pool_transfers:
                if transfer.host_indices is None or transfer.device_indices is None:
                    raise ValueError(f"Unresolved L2 transfer for {transfer.name}.")
                host_pool = self.mem_pool_host.entry_map[transfer.name].host_pool
                if (
                    transfer.indices_from_pool is None
                    and transfer.name in self.kv_shard_replicated_pools
                ):
                    host, device = self._move_pool_indices(
                        host_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        write_back_jit=write_back_jit,
                    )
                else:
                    host, device = prepare(
                        host_pool, transfer.host_indices, transfer.device_indices
                    )
                if host.numel() == 0:
                    continue
                resolved_pool_transfers.append(
                    replace(transfer, host_indices=host, device_indices=device)
                )
        # An empty owner still submits an empty operation and publishes its ACK.
        return host_indices, device_indices, resolved_pool_transfers

    def _page_transfer(self, operation: PrefetchOperation) -> bool:
        # PP ticket workers can enter transfer without a local hit query, so
        # initialize here too; _init_op_trace is idempotent.
        _init_op_trace(operation, rid=operation.request_id, role="Prefetch")
        try:
            with self.mem_pool_host.layout_lease():
                return self._page_transfer_with_stable_layout(operation)
        finally:
            _finish_op_trace(operation)

    def _page_transfer_kv_batch(
        self,
        operation: PrefetchOperation,
        batch_hashes: List[str],
        batch_host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo,
        kv_derived_transfers: List[PoolTransfer],
    ) -> int:
        """Add hybrid request/caller metadata before the inherited KV read."""
        extra_info = HiCacheStorageExtraInfo(
            prefix_keys=extra_info.prefix_keys,
            extra_info=_storage_read_extra(operation),
        )
        return super()._page_transfer_kv_batch(
            operation,
            batch_hashes,
            batch_host_indices,
            extra_info,
            kv_derived_transfers,
        )

    def _page_transfer_with_stable_layout(self, operation: PrefetchOperation) -> None:
        # KV pools and KV-derived pools first — determines actual completed page count
        hit = operation.pp_global_hit
        ack_pages = hit.kv_hit_pages if hit is not None else 0
        kv_ready = threading.Event() if ack_pages and operation.pool_transfers else None
        kv_completed_pages = super()._page_transfer(
            operation, ack_pages=ack_pages, kv_ready=kv_ready
        )
        if kv_ready is not None:
            # A window/checkpoint read needs the same endpoint on every stage.
            # The last progressive KV ACK already agrees on actual IO/capacity.
            while not kv_ready.wait(timeout=1):
                if not self.prefetch_sync_thread.is_alive():
                    raise RuntimeError("PP HiCache prefetch ACK worker exited.")
            kv_completed_pages = operation.completed_tokens // self.page_size
            if hit.restorable_prefix_pages is not None:
                kv_completed_pages = max(
                    (p for p in hit.restorable_prefix_pages if p <= kv_completed_pages),
                    default=0,
                )
            operation.completed_tokens = kv_completed_pages * self.page_size
            operation.hash_value = operation.hash_value[:kv_completed_pages]
            if not kv_completed_pages:
                operation.mark_terminate()

        # Read non-KV derived sidecar pools at the final agreed endpoint.
        self._page_transfer_sidecar(
            operation,
            kv_completed_pages,
            trim_all_pages=kv_ready is not None and kv_completed_pages < ack_pages,
        )

    def _page_transfer_sidecar(
        self,
        operation: PrefetchOperation,
        kv_completed_pages: int,
        *,
        trim_all_pages=False,
    ) -> None:
        if operation.pool_transfers is None:
            return

        # Extra pools only after KV fully completes. If KV terminated early
        # (IO failure, timeout, TP mismatch), skip extra IO entirely to avoid
        # data misalignment.
        pool_hits: dict[str, int] = {}
        # No sidecar read after the stop event either; its ack still goes out.
        if (
            not operation.is_terminated()
            and not self.storage_stop_event.is_set()
            and kv_completed_pages == len(operation.hash_value)
        ):
            # KV-derived sidecar pools are handled in CacheController._page_transfer_kv_batch.
            # Only handle non-KV-derived sidecar pools here.
            transfers_nonkv = [
                transfer
                for transfer in operation.pool_transfers
                if transfer.indices_from_pool != PoolName.KV
            ]
            sidecar_hashes = operation.sidecar_hash_values or operation.hash_value
            sidecar_hit_pages = (
                operation.sidecar_hit_pages
                if operation.sidecar_hash_values is not None
                else kv_completed_pages
            )
            self._sync_trailing_keys(
                transfers_nonkv,
                sidecar_hashes,
                sidecar_hit_pages,
                trim_all_pages=trim_all_pages,
            )
            self._resolve_sidecar_nonkv_derived_pool_transfers(operation)
            try:
                results = {}
                for extra_info, transfers in _trailing_chain_groups(
                    operation.prefix_keys,
                    sidecar_hashes,
                    transfers_nonkv,
                    extra_info=_storage_read_extra(operation),
                ):
                    results.update(
                        self.storage_backend.batch_get_v2(
                            transfers, extra_info=extra_info
                        )
                    )
                pool_hits = count_pool_hits(results)
            except Exception:
                logger.exception(
                    "HiCache sidecar prefetch failed for request %s",
                    operation.request_id,
                )
        # Emit PrefetchAck to prefetch_sync_queue, even the operation has been canceled by the
        # scheduler thread.  The prefetch sync thread expects the same number of PrefetchAck objects
        # to perform all_reduce.
        self.prefetch_sync_queue.put(
            PrefetchAck(
                rid=operation.request_id,
                operation=operation,
                pool_hits=pool_hits,
            )
        )
        return

    def trim_prefetch_full_head(self, operation, trim_tokens: int) -> None:
        """Drop a device-resident FULL head after the availability query;
        trailing sidecars keep the untrimmed hit endpoint."""
        if trim_tokens <= 0:
            return
        assert trim_tokens % self.page_size == 0
        trim_pages = trim_tokens // self.page_size
        original_hashes = list(operation.hash_value)
        assert trim_pages <= len(original_hashes)
        if operation.sidecar_hash_values is None:
            operation.sidecar_hash_values = original_hashes
            operation.sidecar_hit_pages = len(original_hashes)
        operation.hash_value = original_hashes[trim_pages:]
        operation.prefetch_kv_page_offset += trim_pages
        operation.storage_hit_count -= trim_tokens
        operation.storage_start += trim_tokens

    def _page_backup(self, operation):
        with self.mem_pool_host.layout_lease():
            return self._page_backup_with_stable_layout(operation)

    def _page_backup_kv_with_trace(self, operation):
        """Write the main KV pool with hybrid RPC context."""
        prefix_keys = operation.prefix_keys
        for start in range(0, len(operation.hash_value), STORAGE_BATCH_SIZE):
            if self.storage_stop_event.is_set():
                # Stopping: no new backend writes; the ack carries what completed.
                break
            batch_hashes = operation.hash_value[start : start + STORAGE_BATCH_SIZE]
            batch_host_indices = operation.host_indices[
                start * self.page_size : (start + len(batch_hashes)) * self.page_size
            ]
            extra_info = HiCacheStorageExtraInfo(
                prefix_keys=prefix_keys,
                extra_info=_storage_write_extra(operation),
            )
            success = self.page_set_func(batch_hashes, batch_host_indices, extra_info)
            if not success:
                logger.warning(
                    f"Write page to storage: {len(batch_hashes)} pages failed."
                )
                break
            if prefix_keys is not None:
                prefix_keys = prefix_keys + batch_hashes
            operation.completed_tokens += self.page_size * len(batch_hashes)

    def _page_backup_with_stable_layout(self, operation):
        if self.storage_stop_event.is_set():
            # Stopping: no new backend writes. The sidecar write below is one
            # backend call the base loop's own stop check does not see; the
            # ack carries what completed (nothing).
            return
        # Write primary KV only on its selected shard writer. Rank-sharded
        # sidecars can still need every TP rank.
        backup_transfers = [
            transfer
            for transfer in operation.pool_transfers or []
            if self.should_backup(transfer)
        ]
        # Own the Backup Req span lifecycle here so the thread span is built
        # before any mooncake RPC (sidecar batch_set_v2, or the inherited MLA-KV
        # write via super()) and ended after both. Init only when this rank has
        # real backup work (sidecar RPCs OR not backup_skip, i.e. tp0): a non-tp0
        # MLA rank with no sidecar issues zero RPCs and must not create an empty
        # Backup span. super() runs only the KV core loop, so no double-init with
        # base _page_backup.
        needs_backup = bool(backup_transfers) or not self.backup_skip
        if needs_backup:
            _init_op_trace(operation, rid=operation.id, role="Backup")

        if backup_transfers:
            self._resolve_sidecar_kv_derived_pool_transfers(operation)
            self._resolve_sidecar_nonkv_derived_pool_transfers(operation)
            # Sidecar backup also carries caller + trace ids so its mooncake
            # spans correlate to the backup root; no request_id (per-node).
            results = {}
            for extra_info, transfers in _trailing_chain_groups(
                operation.prefix_keys,
                operation.hash_value,
                backup_transfers,
                extra_info=_storage_write_extra(operation),
            ):
                if self.storage_stop_event.is_set():
                    # Stopping: no new backend writes.
                    break
                results.update(
                    self.storage_backend.batch_set_v2(transfers, extra_info=extra_info)
                )
            pool_hits = count_pool_hits(results)
            operation.pool_storage_result.update_extra_pool_hit_pages(pool_hits)

        if not self.backup_skip:
            self._page_backup_kv_with_trace(operation)
        else:
            sidecar_ok = bool(backup_transfers)
            if sidecar_ok:
                for transfer in backup_transfers:
                    result = results.get(transfer.name)
                    expected = len(transfer.keys or [])
                    if expected == 0 and transfer.host_indices is not None:
                        expected = int(transfer.host_indices.numel())
                    if (
                        not isinstance(result, (list, tuple))
                        or len(result) != expected
                        or not all(bool(ok) for ok in result)
                    ):
                        sidecar_ok = False
                        break
                if not sidecar_ok:
                    # The ack drain settles the KV span on the writer rank's
                    # evidence; a rank-sharded sidecar is not retried.
                    logger.warning(
                        "Write sidecar pages to storage failed (operation %d, "
                        "%s); the sidecar span stays un-backed.",
                        operation.id,
                        [transfer.name for transfer in backup_transfers],
                    )
            operation.completed_tokens = (
                len(operation.hash_value) * self.page_size if sidecar_ok else 0
            )

        if needs_backup:
            _finish_op_trace(operation)

    def should_backup(self, transfer: PoolTransfer) -> bool:
        if not self.backup_skip:
            return True

        # Kimi-K3 Mamba/KDA state is TP-sharded even when the primary MLA KV
        # pool is replicated.
        if transfer.name == PoolName.MAMBA:
            return True

        # Mooncake (and a backend that says so) gives MHA draft and draft-SWA
        # objects rank-specific keys. MLA/DeepSeek-V4 draft pools remain
        # TP0-only.
        rank_keyed = (
            self.storage_backend_type == "mooncake"
            or self.storage_backend.rank_keyed_mha_drafts is True
        )
        if rank_keyed and transfer.name in (
            PoolName.DRAFT,
            PoolName.DRAFT_SWA,
        ):
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            return entry is not None and isinstance(
                entry.host_pool, MHATokenToKVPoolHost
            )

        return False

    def backup_thread_func(self):
        """Back up rank-sharded sidecars on every TP rank.

        The base implementation skips the entire operation on non-zero MLA TP
        ranks. That optimization is valid for replicated MLA KV, but not for
        hybrid rank-sharded pools such as Kimi-K3 Mamba state.
        """
        self._register_thread_trace_info("Backup")
        while not self.storage_stop_event.is_set():
            try:
                operation = self.backup_queue.get(block=True, timeout=1)
                if operation is None:
                    continue
                self._page_backup_or_log(operation)
                self.ack_backup_queue.put(operation)
            except Empty:
                continue

    def _resolve_sidecar_kv_derived_pool_transfers(self, operation):
        for transfer in operation.pool_transfers:
            if transfer.indices_from_pool == PoolName.KV:
                transfer.host_indices = operation.host_indices
                transfer.keys = operation.hash_value

    def _resolve_sidecar_nonkv_derived_pool_transfers(self, operation):
        for transfer in operation.pool_transfers:
            if transfer.indices_from_pool is None:
                continue
            if transfer.indices_from_pool != PoolName.KV:
                source = merge_source_transfers(
                    operation.pool_transfers, transfer.indices_from_pool
                )
                if source is None:
                    raise AssertionError(
                        "Storage sidecar derived pool source missing: "
                        f"{transfer.name} from {transfer.indices_from_pool}."
                    )
                transfer.host_indices = source.host_indices
                if transfer.keys is None:
                    transfer.keys = source.keys
            else:
                pass

    def _sync_trailing_keys(
        self,
        pool_transfers: list[PoolTransfer],
        all_hashes: list[str],
        kv_hit_pages: int,
        *,
        trim_all_pages: bool = False,
    ) -> None:
        """Re-align trailing-page sidecar keys after KV hit truncation.

        When the storage hit is shorter than the original target prefix, each
        pool transfer's keys must be updated to the last N hashes of the actual
        hit range instead of the last N hashes of the original target range.
        For mamba (N=1) this is just the last hit page hash; for SWA (N>1) it
        is a sliding window of the last N hit pages.
        """
        for transfer in pool_transfers:
            if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing_n = len(transfer.keys) if transfer.keys else 1
                transfer.keys = all_hashes[
                    max(0, kv_hit_pages - trailing_n) : kv_hit_pages
                ]
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                # One key per complete block: the page that ends each block.
                block = max(1, int(transfer.block_pages))
                blocks = min(len(transfer.keys or ()), kv_hit_pages // block)
                transfer.keys = [all_hashes[(i + 1) * block - 1] for i in range(blocks)]
            elif trim_all_pages and transfer.keys is not None:
                transfer.keys = transfer.keys[:kv_hit_pages]
            else:
                continue
            if transfer.host_indices is None or transfer.indices_from_pool is not None:
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            pool_page_size = (
                entry.host_pool.page_size if entry is not None else self.page_size
            )
            needed = len(transfer.keys) * pool_page_size
            if transfer.host_indices.numel() > needed:
                # The hit undershot the pre-allocated window buffer. Backends
                # fetch keys zipped against the buffer head, so shrink the
                # transfer to match and release the tail now — otherwise the
                # length mismatch makes batch_get_v2 fetch nothing and the
                # whole window is silently lost downstream.
                self.append_host_mem_release(
                    extra_pools=[
                        PoolTransfer(
                            name=transfer.name,
                            host_indices=transfer.host_indices[needed:],
                        )
                    ]
                )
                transfer.host_indices = transfer.host_indices[:needed]

    def _resolve_device_transfers(
        self,
        extra_pools: Optional[list[PoolTransfer]],
        kv_device_indices: Optional[torch.Tensor] = None,
        kv_host_indices: Optional[torch.Tensor] = None,
    ) -> Optional[list[PoolTransfer]]:
        """Allocate unresolved side-pool device indices atomically."""
        if not extra_pools:
            return None
        newly_allocated: list[tuple[PoolTransfer, Callable, torch.Tensor]] = []
        derived_transfers: list[PoolTransfer] = []

        def rollback_allocated() -> None:
            for prev_pool, prev_free_fn, prev_indices in reversed(newly_allocated):
                prev_free_fn(prev_indices)
                prev_pool.device_indices = None

        for pool in extra_pools:
            if pool.indices_from_pool is not None:
                derived_transfers.append(pool)
                continue
            entry = self.mem_pool_host.entry_map.get(pool.name)
            if entry is None:
                continue
            if pool.device_indices is not None or pool.host_indices is None:
                continue
            # device_alloc_fn / device_free_fn override entry.device_pool's
            # methods for pools whose device_pool is a raw KV pool (layout)
            # rather than an allocator (e.g. SWA).
            alloc_fn = entry.device_alloc_fn or entry.device_pool.alloc
            free_fn = entry.device_free_fn or entry.device_pool.free
            evict_fn = entry.device_evict_fn
            size = len(pool.host_indices)
            indices = alloc_fn(size)
            if indices is None and evict_fn:
                evict_fn(size)
                indices = alloc_fn(size)
            if indices is None:
                # Atomic rollback: free everything we successfully allocated.
                rollback_allocated()
                return None
            pool.device_indices = indices
            newly_allocated.append((pool, free_fn, indices))

        # Assign indices to deferred pools from their source.
        for pool in derived_transfers:
            if pool.indices_from_pool == PoolName.KV:
                pool.host_indices = kv_host_indices
                if pool.device_indices is None:
                    pool.device_indices = kv_device_indices
                continue

            source = merge_source_transfers(extra_pools, pool.indices_from_pool)
            if source is None:
                rollback_allocated()
                return None
            pool.host_indices = source.host_indices
            if pool.device_indices is None:
                pool.device_indices = source.device_indices
        return extra_pools

    def _reduce_prefetch_ack(self, ack: PrefetchAck) -> None:
        # Handle KV-derived pool.
        super()._reduce_prefetch_ack(ack)

        # Handle other sidecar pools, e.g. SWA, Mamba.
        if ack.pool_hits is not None:
            # On prefetch failure, pool_hits may be an empty dict; a pool this
            # rank does not hold contributes 0.
            names = self._host_pool_schema(self.prefetch_completion_sync_groups)
            packed = torch.tensor(
                [ack.pool_hits.get(name, 0) for name in names],
                dtype=torch.int,
            )
            self._all_reduce(
                packed,
                torch.distributed.ReduceOp.MIN,
                self.prefetch_completion_sync_groups,
            )
            for i, name in enumerate(names):
                ack.pool_hits[name] = packed[i].item()

    def _host_pool_schema(self, groups) -> List[str]:
        """The ordered host-pool names a collective over ``groups`` reduces, the
        same on every rank: exactly the pools some rank registers (a PP stage
        holds only its own layers' windows). Agreed once per set of groups;
        every rank of a set reaches its first call at the same point."""
        for agreed_groups, schema in self._host_pool_schemas:
            if agreed_groups is groups:
                return schema
        names = {str(name) for name in self.mem_pool_host.entry_map}
        for group in groups:
            names = set().union(*self._all_gather_object(sorted(names), group))
        schema = sorted(names)
        self._host_pool_schemas.append((groups, schema))
        return schema

    def _all_gather_object(self, obj, group) -> list:
        gathered = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(gathered, obj, group=group)
        return gathered

    def prefetch_sync_thread_func(self) -> None:
        """Synchronize progressive ACKs and publish PP ticket completion."""
        while self._sync_thread_should_run():
            try:
                ack = self.prefetch_sync_queue.get(block=True, timeout=1)
                if ack is None:
                    continue
                self._reduce_prefetch_ack(ack)
                if not getattr(ack.operation, "is_pp_broadcast", False):
                    self.ack_prefetch_queue.put(ack)
                    continue

                operation = ack.operation
                if ack.completed_tokens is not None:
                    operation.completed_tokens = ack.completed_tokens
                    if ack.kv_ready is not None:
                        ack.kv_ready.set()
                if ack.pool_hits is not None:
                    operation.pool_storage_result.update_extra_pool_hit_pages(
                        ack.pool_hits
                    )
                    operation.pool_transfers_done = True
                if not ack.completed_req:
                    continue

                with self.pp_prefetch_state_lock:
                    state = self.pp_prefetch_states.get(operation.request_id)
                    if state is None:
                        continue
                    operation.hash_value = operation.hash_value[
                        : operation.completed_tokens // self.page_size
                    ]
                    operation.storage_hit_count = operation.completed_tokens
                    state.ready_event.set()
                    if state.release_requested:
                        self._free_pp_prefetch_state(state)
                        self.pp_prefetch_states.pop(operation.request_id, None)
            except Empty:
                continue
