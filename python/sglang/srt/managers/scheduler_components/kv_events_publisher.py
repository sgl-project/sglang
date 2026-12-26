from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Optional,
)
from urllib.parse import urlsplit

import msgspec
import zmq

from sglang.srt.disaggregation.kv_events import (
    EventPublisherFactory,
    KVEventBatch,
    KVEventsConfig,
    is_kv_publisher_rank,
    select_kv_publisher_dp_rank,
)
from sglang.srt.managers.io_struct import hook_custom_types, sock_send
from sglang.srt.mem_cache.cpp_utils.native_hash import ensure_native_hash
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import is_unreachable_host

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector


class KvMetrics(msgspec.Struct, tag=True, kw_only=True, array_like=True):
    request_active_slots: int = 0
    request_total_slots: int = 0
    kv_active_blocks: int = 0
    kv_total_blocks: int = 0
    num_requests_waiting: int = 0
    gpu_cache_usage_perc: float = 0.0
    gpu_prefix_cache_hit_rate: float = 0.0
    data_parallel_rank: int = 0


hook_custom_types(KvMetrics)


@dataclass(kw_only=True, slots=True)
class SchedulerKvEventsPublisher:
    kv_events_config: Optional[str]
    tree_cache: BasePrefixCache
    send_metrics_from_scheduler: Optional[zmq.Socket]
    get_max_running_requests: Callable[[], int]
    max_total_num_tokens: int
    get_stats: Callable
    # Records the snapshot endpoint's numbers; None without --enable-metrics.
    metrics_collector: Optional[SchedulerMetricsCollector] = None
    # This rank's Rust server relays the events over its gRPC port.
    local_relay: bool = False
    enable_kv_cache_events: bool = False
    kv_event_publisher: Any = None
    metrics_drop_warned: bool = False
    # Host of the router source of a storage backend that publishes its own
    # residency under a cache owner; None for every other configuration.
    storage_advertise_host: Optional[str] = None
    # Whether the launch-time storage backend publishes its own residency;
    # fixed for the scheduler's lifetime.
    storage_publishes_kv_events: bool = False

    def __post_init__(self) -> None:
        self.init_kv_events(self.kv_events_config)

    def init_kv_events(self, kv_events_config: Optional[str]):
        self.enable_kv_cache_events = is_kv_publisher_rank(kv_events_config)
        storage_publishes = self.tree_cache.storage_kv_events_enabled
        self.storage_publishes_kv_events = storage_publishes
        if storage_publishes and not kv_events_config:
            raise ValueError(
                "The HiCache storage backend publishes KV events; configure "
                "a publisher with --kv-events-config."
            )

        if self.enable_kv_cache_events:
            parallel = get_parallel()
            owner_source = self._storage_owner_source() if storage_publishes else None
            if owner_source is not None:
                config = KVEventsConfig.from_cli(kv_events_config)
                # A cache owner ID is Dynamo's CacheOwnerId (see
                # HiCacheStorage.get_kv_hint_source); its state agent hashes
                # only the dynamo event format.
                if config.format != "dynamo":
                    raise ValueError(
                        "The HiCache storage backend publishes KV events under a "
                        'cache owner; set "format": "dynamo" in --kv-events-config.'
                    )
                owner = hashlib.sha256(
                    owner_source["cache_owner_id"].encode()
                ).hexdigest()
                # The owner changes with each engine incarnation, so a reused
                # TCP port never mixes a replacement engine's stream into a
                # subscriber still attached to the previous owner.
                config.topic = f"{config.topic}/owner/{owner}"
                kv_events_config = config.model_dump_json()
                self.storage_advertise_host = urlsplit(
                    owner_source["source_control_endpoint"]
                ).hostname
            if self._needs_native_hash():
                # Python KV event recorders hash pages with the C++ native hash
                # extension; load it at launch so missing OpenSSL headers fail
                # before /health returns 200 instead of on the first request.
                ensure_native_hash()
            self.kv_event_publisher = EventPublisherFactory.create(
                kv_events_config,
                select_kv_publisher_dp_rank(
                    parallel.attn_dp_size, parallel.attn_dp_rank, parallel.dp_rank
                ),
                local_relay=self.local_relay,
            )
            if owner_source is not None:
                self._require_external_source()

    def _needs_native_hash(self) -> bool:
        recorder = getattr(self.tree_cache, "kv_events", None)
        if recorder is None:
            tree_core = getattr(self.tree_cache, "tree_core", None)
            recorder = getattr(tree_core, "kv_events", None)
        return bool(
            recorder is not None and recorder.enabled and recorder.uses_native_hash
        )

    def _require_external_source(self) -> None:
        """Fail at launch unless a subscriber on another host can reach the events."""
        source = self.kv_event_publisher.describe_local_source(
            1, advertise_host=self.storage_advertise_host
        )
        host = None
        if source is not None and source["endpoint"].startswith("tcp://"):
            host = urlsplit(source["endpoint"]).hostname
        if host is None or is_unreachable_host(host):
            self.kv_event_publisher.shutdown()
            raise ValueError(
                "The HiCache storage backend publishes KV events for a subscriber "
                "on another host; --kv-events-config needs a zmq publisher bound "
                'to a wildcard or routable TCP endpoint, e.g. "tcp://*:5557".'
            )

    def _log_snapshot_stats(self) -> None:
        # The publisher thread only counts; Prometheus is written here, on the
        # scheduler thread, as for every other scheduler metric.
        if self.metrics_collector is None:
            return
        stats = self.kv_event_publisher.snapshot_stats()
        if stats is not None:
            self.metrics_collector.observe_kv_snapshot_stats(stats)

    def emit_kv_metrics(self):
        if not self.enable_kv_cache_events:
            return
        self._log_snapshot_stats()

        kv_metrics = KvMetrics()
        kv_metrics.request_active_slots = self.get_stats().num_running_reqs.total
        kv_metrics.request_total_slots = self.get_max_running_requests()
        kv_metrics.kv_active_blocks = int(
            self.get_stats().token_usage * self.max_total_num_tokens
        )
        kv_metrics.kv_total_blocks = self.max_total_num_tokens
        kv_metrics.num_requests_waiting = self.get_stats().num_queue_reqs.total
        kv_metrics.gpu_cache_usage_perc = self.get_stats().token_usage
        kv_metrics.gpu_prefix_cache_hit_rate = self.get_stats().cache_hit_rate
        kv_metrics.data_parallel_rank = (
            get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
        )

        if not self.send_metrics_from_scheduler.closed:
            # Auxiliary telemetry must not stall the scheduler when the receiver
            # is unavailable or cannot keep up. KV events use a separate publisher.
            try:
                sock_send(
                    self.send_metrics_from_scheduler, kv_metrics, flags=zmq.NOBLOCK
                )
            except zmq.Again:
                if not self.metrics_drop_warned:
                    logger.warning(
                        "KV metrics receiver unavailable or queue full; dropping auxiliary metrics"
                    )
                    self.metrics_drop_warned = True

    def _storage_owner_source(self) -> Optional[dict]:
        """The router source naming the cache owner of the backend's events."""
        return next(
            (
                source
                for source in self.tree_cache.storage_kv_hint_sources()
                if "cache_owner_id" in source
            ),
            None,
        )

    def local_kv_event_sources(self, block_size: int) -> list[dict[str, Any]]:
        if self.kv_event_publisher is None:
            return []
        advertise_host = self.storage_advertise_host
        if advertise_host is None:
            source = self.kv_event_publisher.describe_local_source(block_size)
            return [source] if source is not None else []
        # An external state agent subscribes from another host and must know
        # how the events hash: report a reachable host and the event format.
        source = self.kv_event_publisher.describe_local_source(
            block_size, advertise_host=advertise_host
        )
        if source is None:
            return []
        source["format"] = KVEventsConfig.from_cli(self.kv_events_config).format
        return [source]

    def local_kv_event_relay(self, block_size: int) -> Optional[dict[str, Any]]:
        if self.kv_event_publisher is None:
            return None
        endpoint = self.kv_event_publisher.local_relay_endpoint()
        if endpoint is None:
            return None
        return {"endpoint": endpoint, "block_size": block_size}

    def publish_kv_events(self):
        if not self.enable_kv_cache_events:
            return

        events = self.tree_cache.take_events()
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)
