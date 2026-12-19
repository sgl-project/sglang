# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Utilities for Prometheus Metrics Collection."""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Set, Union

import msgspec

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.scheduler_stage_metrics import (
    FORWARD_OVERLAP_CATEGORIES,
    FORWARD_OVERLAP_NONE,
    SCHEDULER_STAGE_CATEGORIES,
)
from sglang.srt.observability.utils import exponential_buckets, generate_buckets
from sglang.srt.runtime_context import (
    exports_expert_balancedness_to_prometheus,
    get_context,
    get_disagg,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.gauge_histogram import GaugeHistogram

if TYPE_CHECKING:
    from prometheus_client import Gauge

    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)


@dataclass
class QueueCount:
    """Holds both the total count and optional per-priority breakdown for a queue."""

    total: int = 0
    by_priority: Optional[Dict[int, int]] = None

    @classmethod
    def from_reqs(cls, reqs: List[Req], enable_priority_scheduling: bool = False):
        # NOTE: If requests have priority=None (no --default-priority-value set),
        # Counter will produce {None: N}, resulting in priority="None" Prometheus labels.
        # Set --default-priority-value when enabling priority scheduling to avoid this.
        by_priority = (
            dict(Counter(req.priority for req in reqs))
            if enable_priority_scheduling
            else None
        )
        return cls(total=len(reqs), by_priority=by_priority)


@dataclass
class SchedulerStats:
    # Basics
    num_running_reqs: QueueCount = field(default_factory=QueueCount)
    num_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_grammar_queue_reqs: int = 0
    gen_throughput: float = 0.0
    cache_hit_rate: float = 0.0
    decode_sum_seq_lens: int = 0

    # Memory pool usage ratios (0.0–1.0).
    # Each pool tracks: used = total - available - evictable, usage = used / total.
    #
    # token_usage:        max(full, every window, mamba) — the bottleneck across all pools.
    #                     FIXME: misleadingly named "token_usage"; rename requires API deprecation.
    # full_token_usage:   full-attention KV cache pool usage (always active).
    # window_token_usage: each sliding-window KV pool's usage, by the window's
    #                     name (`window_<length>`); empty without window layers.
    # swa_token_usage:    the target's own window's usage (the longest window
    #                     its layers declare); 0 without one. Kept for readers
    #                     of the single-window name.
    # mamba_usage:        Mamba SSM state pool usage (hybrid SSM models only, e.g. Jamba).
    # total_kv_bytes_usage: share of the unified memory pool's bytes in used (non-evictable) full and swa
    #                   pages; None (no sample) unless the pool is unified with a full band, exactly
    #                   one swa band and no state band.
    token_usage: float = 0.0
    full_token_usage: float = 0.0
    window_token_usage: Dict[str, float] = field(default_factory=dict)
    swa_token_usage: float = 0.0
    mamba_usage: float = 0.0
    total_kv_bytes_usage: Optional[float] = None

    # Absolute token counts for the full-attention KV cache pool.
    # Invariant: kv_available_tokens + kv_evictable_tokens + kv_used_tokens <= max_total_num_tokens
    # (the gap accounts for protected/session-held tokens not exposed here).
    # max_total_num_tokens is emitted once at startup via emit_constants.
    #
    # kv_available_tokens:  free (unallocated) slots in the pool.
    # kv_evictable_tokens:  slots holding radix-cached KV data that can be evicted for new requests.
    # kv_used_tokens:       actively used slots (locked by running requests). Equals full_num_used.
    # num_used_tokens:      max(full_num_used, every window's num_used); full_num_used
    #                       without windows. Does NOT include the mamba pool.
    num_used_tokens: int = 0
    kv_available_tokens: int = 0
    kv_evictable_tokens: int = 0
    kv_used_tokens: int = 0

    # The same three counts for each window pool, by the window's name.
    window_available_tokens: Dict[str, int] = field(default_factory=dict)
    window_evictable_tokens: Dict[str, int] = field(default_factory=dict)
    window_used_tokens: Dict[str, int] = field(default_factory=dict)
    # The three counts of the target's own window, as `swa_token_usage`.
    swa_available_tokens: int = 0
    swa_evictable_tokens: int = 0
    swa_used_tokens: int = 0
    mamba_available_tokens: int = 0
    mamba_evictable_tokens: int = 0
    mamba_used_tokens: int = 0

    # Speculative decoding
    spec_accept_length: float = 0.0
    spec_accept_rate: float = 0.0
    spec_cap_length: float = 0.0
    spec_block_accept_length: float = 0.0
    # Adaptive speculative decoding (currently active tier).
    spec_num_steps: int = 0
    spec_num_draft_tokens: int = 0

    # Retract
    num_retracted_reqs: int = 0
    num_paused_reqs: int = 0

    # PD disaggregation
    num_prefill_bootstrap_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_prefill_inflight_queue_reqs: QueueCount = field(default_factory=QueueCount)
    # Bootstrap requests decode reserved KV for, waiting on a prefill metadata buffer.
    num_prefill_bootstrap_reserved_reqs: int = 0
    num_decode_prealloc_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_decode_transfer_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_decode_host_receive_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_decode_deferred_kv_release_reqs: int = 0
    kv_transfer_speed_gb_s: float = 0.0
    kv_transfer_latency_ms: float = 0.0
    pending_prealloc_token_usage: float = 0.0
    # Share of the full / each window KV pool held by decode requests whose KV
    # transfer is still pending (preallocated, not yet running), on the capacity
    # basis of full_token_usage / window_token_usage; the difference is the
    # running batch's share.
    prealloc_full_token_usage: float = 0.0
    prealloc_window_token_usage: Dict[str, float] = field(default_factory=dict)
    # The target's own window's share, as `swa_token_usage`.
    prealloc_swa_token_usage: float = 0.0

    # Utilization
    utilization: float = 0.0
    max_running_requests: int = 0
    fwd_occupancy: float = float("nan")

    # Scheduler policy
    new_token_ratio: float = 0.0

    # CUDA graph
    is_cuda_graph: int = 0

    # LoRA pool metrics
    lora_pool_slots_used: int = 0
    lora_pool_slots_total: int = 0
    lora_pool_utilization: float = 0.0

    # HiCache metrics
    hicache_host_used_tokens: int = 0
    hicache_host_total_tokens: int = 0
    # Host Mamba state pool of hybrid-SSM models; stays 0/0 when there is none.
    hicache_host_mamba_used_states: int = 0
    hicache_host_mamba_total_states: int = 0

    # Streaming session metrics
    num_streaming_sessions: int = 0
    streaming_session_held_tokens: int = 0

    # Routing key metrics
    num_unique_running_routing_keys: int = 0
    routing_key_running_req_counts: List[int] = field(default_factory=list)
    routing_key_all_req_counts: List[int] = field(default_factory=list)


ROUTING_KEY_REQ_COUNT_BUCKET_BOUNDS = [1, 2, 3, 5, 7, 10, 20, 50, 100, 200]


def compute_routing_key_stats(routing_keys: List[Optional[str]]) -> tuple:
    """Returns (num_unique_keys, per_key_counts)."""
    from collections import Counter

    key_counts = Counter(k for k in routing_keys if k is not None)
    return len(key_counts), list(key_counts.values())


@dataclass
class DPCooperationInfo:
    # Users can derive that, except for cases with idle, num_decode_ranks=world_size-num_prefill_ranks
    # We do not provide `num_decode_ranks` to avoid cardinality explosion.
    num_prefill_ranks: int

    @staticmethod
    def create(forward_modes: List[int]):
        return DPCooperationInfo(
            # Count ranks that are doing any extend-like work.
            # With overlap scheduling, prefill can appear as MIXED rather than EXTEND.
            num_prefill_ranks=sum(
                1 for mode in forward_modes if ForwardMode(mode).is_extend()
            ),
        )

    def to_labels(self):
        return dataclasses.asdict(self)


class DPBalanceStats(msgspec.Struct, frozen=True):
    """Token balance across the attention-DP ranks of one MLP-sync step.

    DP attention runs the ranks in lockstep, so the step costs what the
    busiest rank costs. ``max_tokens - local_tokens`` is the capacity this
    rank gives up on the step: computed as padding rows under MAX_LEN
    padding, or spent waiting for the busiest rank under SUM_LEN. Counts are
    the gathered MLP-sync values, so on speculative-decode steps they are
    batch rows (requests); the verify width is uniform across ranks, which
    leaves the ratios unchanged.

    ``*_attention_pairs`` are the causal (query, key) pairs the step attends
    (``dp_attn._local_attention_pairs``). Tokens price the MoE and the
    projections, which run on the gathered padded rows; pairs price attention,
    which runs on local rows, so pair skew is what shows up as sync wait.
    """

    local_tokens: int
    max_tokens: int
    sum_tokens: int
    local_attention_pairs: int
    max_attention_pairs: int
    num_ranks: int
    # Wall time of this rank's scheduler MLP-sync all-gather. On the gloo path
    # (the default with overlap scheduling) this is waiting for the slowest
    # rank; on the device-group paths it also includes the gather's stream sync.
    sync_wait_seconds: float

    @classmethod
    def create(
        cls,
        *,
        local_tokens: int,
        global_num_tokens: List[int],
        local_attention_pairs: int,
        global_attention_pairs: List[int],
        sync_wait_seconds: float,
    ) -> DPBalanceStats:
        max_tokens = max(global_num_tokens)
        if max_tokens == 0:
            raise ValueError("DP balance stats need a rank with tokens")
        max_attention_pairs = max(global_attention_pairs)
        if max_attention_pairs == 0:
            # Every row attends at least one key, so this is a gather or
            # pair-count bug, not a quiet step.
            raise ValueError("A rank with tokens attends at least one pair")
        return cls(
            local_tokens=local_tokens,
            max_tokens=max_tokens,
            sum_tokens=sum(global_num_tokens),
            local_attention_pairs=local_attention_pairs,
            max_attention_pairs=max_attention_pairs,
            num_ranks=len(global_num_tokens),
            sync_wait_seconds=sync_wait_seconds,
        )

    @property
    def imbalance_tokens(self) -> int:
        return self.max_tokens - self.local_tokens

    @property
    def imbalance_attention_pairs(self) -> int:
        return self.max_attention_pairs - self.local_attention_pairs

    @property
    def max_over_mean(self) -> float:
        """Busiest rank's tokens over the per-rank mean; 1.0 is perfectly balanced."""
        return self.max_tokens * self.num_ranks / self.sum_tokens


# Role keys used by ServerArgs.stat_loggers to look up collector overrides.
# Embedded-use callers (e.g. Ray Serve LLM) pass {"scheduler": MyClass, ...} on
# ServerArgs and the five collector instantiation sites pick the right class.
STAT_LOGGER_ROLE_SCHEDULER = "scheduler"
STAT_LOGGER_ROLE_TOKENIZER = "tokenizer"
STAT_LOGGER_ROLE_STORAGE = "storage"
STAT_LOGGER_ROLE_RADIX_CACHE = "radix_cache"
STAT_LOGGER_ROLE_EXPERT_DISPATCH = "expert_dispatch"


def resolve_collector_class(role: str, default_cls: type) -> type:
    """Return the subclass registered for `role` in the published
    ``observability`` bag, or `default_cls` if none is registered.

    An unpublished ``observability`` namespace answers with the default.
    """

    if not get_context().is_config_namespace_published("observability"):
        return default_cls
    stat_loggers = get_observability().stat_loggers
    if not stat_loggers:
        return default_cls
    return stat_loggers.get(role, default_cls)


class _StatLoggerDIMixin:
    """Shared DI override hooks for all *MetricsCollector classes.

    Subclasses (e.g. a Ray-backed wrapper) replace these class attributes with
    classes that mirror the prometheus_client API but emit through a different
    backend. ``None`` keeps the prometheus_client default.
    """

    _counter_cls = None
    _gauge_cls = None
    _histogram_cls = None
    _summary_cls = None


@dataclass(kw_only=True, frozen=True, slots=True)
class SchedulerMetricsCollectorContext:
    enable_metrics: bool
    is_stats_logging_rank: bool
    current_scheduler_metrics_enabled: bool
    collector: Optional[SchedulerMetricsCollector]


class SchedulerMetricsCollector(_StatLoggerDIMixin):
    def __init__(
        self,
        labels: Dict[str, str],
        server_args: ServerArgs,
        enable_lora: bool = False,
        enable_hierarchical_cache: bool = False,
        enable_streaming_session: bool = False,
    ) -> None:
        # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Gauge as _PromGauge
        from prometheus_client import Histogram as _PromHistogram
        from prometheus_client import Summary as _PromSummary

        Counter = self._counter_cls or _PromCounter
        Gauge = self._gauge_cls or _PromGauge
        Histogram = self._histogram_cls or _PromHistogram
        Summary = self._summary_cls or _PromSummary

        self.labels = labels
        self.enable_lora = enable_lora
        self.enable_hierarchical_cache = enable_hierarchical_cache
        self.enable_streaming_session = enable_streaming_session
        self.last_log_time = time.perf_counter()
        self._known_priorities: Set[int] = set()
        # Window pool series carry the window's name (`window_<length>`); a
        # custom label of that name is overridden on them (`_log_window_gauge`).
        window_labelnames = [name for name in labels if name != "window"] + ["window"]

        # =================================================================
        # Basics
        # =================================================================
        self.num_running_reqs = Gauge(
            name="sglang:num_running_reqs",
            documentation="The number of running requests.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_queue_reqs = Gauge(
            name="sglang:num_queue_reqs",
            documentation="The number of requests in the waiting queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_grammar_queue_reqs = Gauge(
            name="sglang:num_grammar_queue_reqs",
            documentation="The number of requests in the grammar waiting queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.gen_throughput = Gauge(
            name="sglang:gen_throughput",
            documentation="The generation throughput (token/s).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.cache_hit_rate = Gauge(
            name="sglang:cache_hit_rate",
            documentation="The prefix cache hit rate.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.decode_sum_seq_lens = Gauge(
            name="sglang:decode_sum_seq_lens",
            documentation="The sum of all sequence lengths in decode.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Memory pool usage ratios
        # =================================================================
        self.token_usage = Gauge(
            name="sglang:token_usage",
            documentation="The token usage.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.full_token_usage = Gauge(
            name="sglang:full_token_usage",
            documentation="The token usage for full attention layers.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.window_token_usage = Gauge(
            name="sglang:window_token_usage",
            documentation="The token usage of each sliding-window KV pool, by window.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.swa_token_usage = Gauge(
            name="sglang:swa_token_usage",
            documentation="The token usage for SWA layers.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.mamba_usage = Gauge(
            name="sglang:mamba_usage",
            documentation="The token usage for Mamba layers.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.total_kv_bytes_usage = Gauge(
            name="sglang:total_kv_bytes_usage",
            documentation="The share of the unified memory pool's bytes in used (non-evictable) full and SWA pages; only for unified pools of a full band and exactly one SWA band, with no state band.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Absolute token counts
        # =================================================================
        self.num_used_tokens = Gauge(
            name="sglang:num_used_tokens",
            documentation="The number of used tokens.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.kv_available_tokens = Gauge(
            name="sglang:kv_available_tokens",
            documentation="Number of free token slots in the KV cache pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.kv_evictable_tokens = Gauge(
            name="sglang:kv_evictable_tokens",
            documentation="Number of evictable (radix-cached) token slots in the KV cache pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.kv_used_tokens = Gauge(
            name="sglang:kv_used_tokens",
            documentation="Number of actively used token slots in the KV cache pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.window_available_tokens = Gauge(
            name="sglang:window_available_tokens",
            documentation="Number of free token slots in each sliding-window KV pool, by window.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.window_evictable_tokens = Gauge(
            name="sglang:window_evictable_tokens",
            documentation="Number of evictable (radix-cached) token slots in each sliding-window KV pool, by window.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.window_used_tokens = Gauge(
            name="sglang:window_used_tokens",
            documentation="Number of actively used token slots in each sliding-window KV pool, by window.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.swa_available_tokens = Gauge(
            name="sglang:swa_available_tokens",
            documentation="Number of free token slots in the SWA pool (hybrid-SWA only).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.swa_evictable_tokens = Gauge(
            name="sglang:swa_evictable_tokens",
            documentation="Number of evictable (radix-cached) token slots in the SWA pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.swa_used_tokens = Gauge(
            name="sglang:swa_used_tokens",
            documentation="Number of actively used token slots in the SWA pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.mamba_available_tokens = Gauge(
            name="sglang:mamba_available_tokens",
            documentation="Number of free state slots in the mamba SSM pool (hybrid-SSM only).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.mamba_evictable_tokens = Gauge(
            name="sglang:mamba_evictable_tokens",
            documentation="Number of evictable (radix-cached) state slots in the mamba SSM pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.mamba_used_tokens = Gauge(
            name="sglang:mamba_used_tokens",
            documentation="Number of actively used state slots in the mamba SSM pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Weight update
        # =================================================================
        self.weight_load_duration_seconds = Gauge(
            name="sglang:weight_load_duration_seconds",
            documentation=(
                "Wall time of the most recent update_weights_from_<source> call on "
                "this scheduler rank (seconds). `source` label is one of: disk, "
                "distributed, tensor, ipc. Event-detection via "
                "changes(...[<range>]) > 0 — no separate counter needed."
            ),
            labelnames=[*labels.keys(), "source"],
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Speculative decoding
        # =================================================================
        self.spec_accept_length = Gauge(
            name="sglang:spec_accept_length",
            documentation="Mean acceptance length of speculative decoding (accepted drafts + bonus token per forward).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.spec_accept_rate = Gauge(
            name="sglang:spec_accept_rate",
            documentation="Speculative acceptance rate (`accepted drafts / proposed drafts` in batch).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.spec_cap_length = Gauge(
            name="sglang:spec_cap_length",
            documentation="Mean DSpark confidence-scheduled verify window per verify step, incl the bonus slot (0 when no cap is scheduled).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.spec_block_accept_length = Gauge(
            name="sglang:spec_block_accept_length",
            documentation="Mean uncapped full-block accept length per verify step (accept + cap-trimmed drafts; exact only in DSpark cap-accept mode).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.spec_num_steps = Gauge(
            name="sglang:spec_num_steps",
            documentation="Currently active speculative_num_steps.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.spec_num_draft_tokens = Gauge(
            name="sglang:spec_num_draft_tokens",
            documentation="Currently active speculative_num_draft_tokens (decouples from steps under topk>1).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Retract
        # =================================================================
        # TODO maybe remove this old gauge in favor of the new counter
        self.num_retracted_reqs = Gauge(
            name="sglang:num_retracted_reqs",
            documentation="The number of retracted requests.",
            labelnames=labels.keys(),
        )
        self.num_retracted_reqs_total = Counter(
            # The name is `requests` instead of `reqs` to avoid dup name error
            name="sglang:num_retracted_requests_total",
            documentation="Total number of retracted requests.",
            labelnames=labels.keys(),
        )
        self.num_retracted_input_tokens_total = Counter(
            name="sglang:num_retracted_input_tokens_total",
            documentation="Total number of retracted input tokens.",
            labelnames=labels.keys(),
        )
        self.num_retracted_output_tokens_total = Counter(
            name="sglang:num_retracted_output_tokens_total",
            documentation="Total number of retracted output tokens.",
            labelnames=labels.keys(),
        )
        self.num_retraction_aborted_reqs_total = Counter(
            name="sglang:num_retraction_aborted_requests_total",
            documentation=(
                "Total number of requests that a retraction aborted with HTTP "
                "503: no KV backup or recompute can resume them."
            ),
            labelnames=labels.keys(),
        )
        self.num_paused_reqs = Gauge(
            name="sglang:num_paused_reqs",
            documentation="The number of paused requests by async weight sync.",
            labelnames=labels.keys(),
        )

        # =================================================================
        # PD disaggregation
        # =================================================================
        self.num_prefill_bootstrap_queue_reqs = Gauge(
            name="sglang:num_prefill_bootstrap_queue_reqs",
            documentation="The number of requests in the prefill bootstrap queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_prefill_inflight_queue_reqs = Gauge(
            name="sglang:num_prefill_inflight_queue_reqs",
            documentation="The number of requests in the prefill inflight queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_prefill_bootstrap_reserved_reqs = Gauge(
            name="sglang:num_prefill_bootstrap_reserved_reqs",
            documentation="The number of prefill bootstrap requests decode has "
            "reserved KV for, waiting on a prefill metadata buffer.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.scheduler_iterations = Counter(
            name="sglang:scheduler_iterations_total",
            documentation="Cumulative number of scheduler loop iterations.",
            labelnames=labels.keys(),
        )
        self.num_decode_prealloc_queue_reqs = Gauge(
            name="sglang:num_decode_prealloc_queue_reqs",
            documentation="The number of requests in the decode prealloc queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_decode_transfer_queue_reqs = Gauge(
            name="sglang:num_decode_transfer_queue_reqs",
            documentation="The number of requests in the decode transfer queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_decode_host_receive_queue_reqs = Gauge(
            name="sglang:num_decode_host_receive_queue_reqs",
            documentation="Requests in the decode transfer queue receiving into host memory or waiting for device admission.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_decode_host_receive_reqs = Counter(
            name="sglang:num_decode_host_receive_reqs_total",
            documentation="Total requests admitted to receive prefill KV in host memory.",
            labelnames=labels.keys(),
        )
        self.num_decode_deferred_kv_release_reqs = Gauge(
            name="sglang:num_decode_deferred_kv_release_reqs",
            documentation=(
                "The number of failed decode requests whose KV allocations are "
                "held pending transfer drain acknowledgement or timeout."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.decode_deferred_kv_release_seconds = Histogram(
            name="sglang:decode_deferred_kv_release_seconds",
            documentation="Histogram of time spent holding deferred decode KV releases.",
            labelnames=labels.keys(),
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60),
        )
        self.decode_deferred_kv_release_total = Counter(
            name="sglang:decode_deferred_kv_release_total",
            documentation="Total deferred decode KV release resolution attempts.",
            labelnames=list(labels.keys()) + ["outcome"],
        )
        self.prefill_release_drain_seconds = Histogram(
            name="sglang:prefill_release_drain_seconds",
            documentation=(
                "Histogram of time the prefill scheduler waited for a failed or "
                "aborted request's KV transfer to drain before freeing its rows."
            ),
            labelnames=labels.keys(),
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10),
        )
        self.prefill_release_drain_total = Counter(
            name="sglang:prefill_release_drain_total",
            documentation="Total prefill KV release waits for a transfer drain.",
            labelnames=list(labels.keys()) + ["outcome"],
        )
        self.kv_transfer_speed_gb_s = Histogram(
            name="sglang:kv_transfer_speed_gb_s",
            documentation="Histogram of KV cache transfer speed in GB/s.",
            labelnames=labels.keys(),
            buckets=(0.1, 0.5, 1, 5, 10, 25, 50, 100, 200, 400),
        )
        self.kv_transfer_latency_ms = Histogram(
            name="sglang:kv_transfer_latency_ms",
            documentation="Histogram of KV cache transfer latency in ms.",
            labelnames=labels.keys(),
            buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
        )
        self.pending_prealloc_token_usage = Gauge(
            name="sglang:pending_prealloc_token_usage",
            documentation="The token usage for pending preallocated tokens (not preallocated yet).",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.prealloc_full_token_usage = Gauge(
            name="sglang:prealloc_full_token_usage",
            documentation="Share of the full-attention KV pool held by decode requests whose KV transfer is pending (preallocated, not yet running); same capacity basis as sglang:full_token_usage.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.prealloc_window_token_usage = Gauge(
            name="sglang:prealloc_window_token_usage",
            documentation="Share of each sliding-window KV pool held by decode requests whose KV transfer is pending, by window; same capacity basis as sglang:window_token_usage.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.prealloc_swa_token_usage = Gauge(
            name="sglang:prealloc_swa_token_usage",
            documentation="Share of the SWA KV pool held by decode requests whose KV transfer is pending; same capacity basis as sglang:swa_token_usage.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_bootstrap_failed_reqs = Counter(
            name="sglang:num_bootstrap_failed_reqs_total",
            documentation="The number of bootstrap failed requests.",
            labelnames=labels.keys(),
        )
        self.num_transfer_failed_reqs = Counter(
            name="sglang:num_transfer_failed_reqs_total",
            documentation="The number of transfer failed requests.",
            labelnames=labels.keys(),
        )
        self.num_prefill_retries_total = Counter(
            name="sglang:num_prefill_retries_total",
            documentation="Total number of prefill retries.",
            labelnames=labels.keys(),
        )
        self.kv_transfer_bootstrap_ms = Histogram(
            name="sglang:kv_transfer_bootstrap_ms",
            documentation="Histogram of KV transfer bootstrap time in ms.",
            labelnames=labels.keys(),
            buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500),
        )
        self.kv_transfer_alloc_ms = Histogram(
            name="sglang:kv_transfer_alloc_ms",
            documentation="Histogram of KV transfer allocation waiting time in ms.",
            labelnames=labels.keys(),
            buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500),
        )
        self.kv_transfer_total_mb = Histogram(
            name="sglang:kv_transfer_total_mb",
            documentation="Histogram of KV cache transfer size in MB.",
            labelnames=labels.keys(),
            buckets=(1, 5, 10, 50, 100, 500, 1000, 5000, 10000),
        )

        # =================================================================
        # Utilization
        # =================================================================
        self.utilization = Gauge(
            name="sglang:utilization",
            documentation="The utilization.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.fwd_occupancy = Gauge(
            name="sglang:fwd_occupancy",
            documentation="Forward pass GPU occupancy percentage.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # Scheduler policy
        # =================================================================
        self.new_token_ratio = Gauge(
            name="sglang:new_token_ratio",
            documentation="The new token ratio.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # =================================================================
        # CUDA graph
        # =================================================================
        # TODO maybe remove this old gauge in favor of the new counter
        self.is_cuda_graph = Gauge(
            name="sglang:is_cuda_graph",
            documentation="Whether the batch is using CUDA graph.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.cuda_graph_passes_total = Counter(
            name="sglang:cuda_graph_passes_total",
            documentation="Total number of forward passes categorized by CUDA graph.",
            labelnames=list(labels.keys()) + ["mode"],
        )

        # =================================================================
        # LoRA pool metrics (only created when LoRA is enabled)
        # =================================================================
        if self.enable_lora:
            self.lora_pool_slots_used = Gauge(
                name="sglang:lora_pool_slots_used",
                documentation="Number of LoRA adapter slots currently occupied in GPU memory.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.lora_pool_slots_total = Gauge(
                name="sglang:lora_pool_slots_total",
                documentation="Total number of LoRA adapter slots available (max_device_loras).",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.lora_pool_utilization = Gauge(
                name="sglang:lora_pool_utilization",
                documentation="LoRA pool utilization ratio (used/total). 1.0 means pool is full.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )

        # =================================================================
        # HiCache metrics (only created when hierarchical cache is enabled)
        # =================================================================
        if self.enable_hierarchical_cache:
            self.hicache_host_used_tokens = Gauge(
                name="sglang:hicache_host_used_tokens",
                documentation="Number of tokens currently used in the host KV cache.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_host_total_tokens = Gauge(
                name="sglang:hicache_host_total_tokens",
                documentation="Total capacity of the host KV cache in tokens.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_host_mamba_used_states = Gauge(
                name="sglang:hicache_host_mamba_used_states",
                documentation="Number of state slots currently used in the host Mamba cache (hybrid-SSM models only).",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_host_mamba_total_states = Gauge(
                name="sglang:hicache_host_mamba_total_states",
                documentation="Total capacity of the host Mamba cache in state slots (hybrid-SSM models only).",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )

        # =================================================================
        # Streaming session metrics (only created when streaming sessions are enabled)
        # =================================================================
        if self.enable_streaming_session:
            self.num_streaming_sessions = Gauge(
                name="sglang:num_streaming_sessions",
                documentation="The number of streaming sessions.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.streaming_session_held_tokens = Gauge(
                name="sglang:streaming_session_held_tokens",
                documentation="The number of KV tokens currently held by streaming session slots.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )

        # =================================================================
        # Routing key metrics
        # =================================================================
        self.num_unique_running_routing_keys = Gauge(
            name="sglang:num_unique_running_routing_keys",
            documentation="Number of unique routing keys in running batch.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.routing_key_running_req_count = GaugeHistogram(
            name="sglang:routing_key_running_req_count",
            documentation="Distribution of routing keys by running request count (gt < count <= le).",
            labelnames=list(labels.keys()),
            bucket_bounds=ROUTING_KEY_REQ_COUNT_BUCKET_BOUNDS,
        )
        self.routing_key_all_req_count = GaugeHistogram(
            name="sglang:routing_key_all_req_count",
            documentation="Distribution of routing keys by running+waiting request count (gt < count <= le).",
            labelnames=list(labels.keys()),
            bucket_bounds=ROUTING_KEY_REQ_COUNT_BUCKET_BOUNDS,
        )

        # =================================================================
        # Request latency
        # =================================================================
        self.queue_time = Histogram(
            name="sglang:queue_time_seconds",
            documentation="Histogram of queueing time in seconds.",
            labelnames=labels.keys(),
            buckets=[
                0.000,
                0.001,
                0.005,
                0.010,
                0.050,
                0.100,
                0.200,
                0.500,
                1,
                2,
                3,
                4,
                5,
                10,
                15,
                20,
                30,
                40,
                50,
                60,
                70,
                80,
                90,
                100,
                200,
                300,
                400,
                500,
                600,
                700,
                800,
                900,
                1000,
                1200,
                1400,
                1600,
                1800,
                2000,
                2500,
                3000,
            ],
        )
        self.per_stage_req_latency_seconds = Histogram(
            name="sglang:per_stage_req_latency_seconds",
            documentation="The latency of each stage of requests.",
            # captures latency in range [1ms - ~1191s]
            buckets=exponential_buckets(start=0.001, width=1.62, length=30),
            labelnames=list(labels.keys()) + ["stage"],
        )
        # Observed for every request at every stage; `labels()` rebuilds and
        # stringifies the label tuple on each call.
        self._per_stage_req_latency_children: Dict[str, Any] = {}

        # =================================================================
        # Grammar
        # =================================================================
        self.grammar_compilation_time = Histogram(
            name="sglang:grammar_compilation_time_seconds",
            documentation="Histogram of grammar compilation time in seconds.",
            labelnames=labels.keys(),
            buckets=[
                0.0,
                0.01,
                0.02,
                0.05,
                0.1,
                0.2,
                0.5,
                1,
                2,
                5,
                10,
                20,
                30,
                60,
                90,
                120,
                240,
            ],
        )
        self.num_grammar_cache_hit = Counter(
            name="sglang:num_grammar_cache_hit_total",
            documentation="Number of grammar cache hits.",
            labelnames=labels.keys(),
        )
        self.num_grammar_aborted = Counter(
            name="sglang:num_grammar_aborted_total",
            documentation="Number of grammar aborted requests.",
            labelnames=labels.keys(),
        )
        self.num_grammar_timeout = Counter(
            name="sglang:num_grammar_timeout_total",
            documentation="Number of grammar timeouts.",
            labelnames=labels.keys(),
        )
        self.num_grammar_total = Counter(
            name="sglang:num_grammar_total",
            documentation="Number of the total grammar requests.",
            labelnames=labels.keys(),
        )
        self.grammar_schema_count = Histogram(
            name="sglang:grammar_schema_count",
            documentation="Histogram of grammar schema count.",
            labelnames=labels.keys(),
            buckets=[
                0,
                1,
                2,
                5,
                10,
                20,
                30,
                40,
                60,
                80,
                100,
                120,
                140,
                160,
                180,
                200,
                300,
                400,
                500,
                700,
                1000,
            ],
        )
        self.grammar_ebnf_size = Histogram(
            name="sglang:grammar_ebnf_size",
            documentation="Histogram of grammar EBNF size.",
            labelnames=labels.keys(),
            buckets=[
                0,
                50,
                100,
                200,
                300,
                500,
                1000,
                2000,
                3000,
                5000,
                10000,
                20000,
                30000,
                50000,
                100000,
            ],
        )

        tree_traversal_time_buckets = [
            0.0,
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.5,
            1,
            2,
            5,
            10,
            15,
            30,
            60,
            90,
            120,
            240,
        ]
        self.grammar_tree_traversal_time_avg = Histogram(
            name="sglang:grammar_tree_traversal_time_avg",
            documentation="Histogram of average grammar tree traversal time in seconds.",
            labelnames=labels.keys(),
            buckets=tree_traversal_time_buckets,
        )
        self.grammar_tree_traversal_time_max = Histogram(
            name="sglang:grammar_tree_traversal_time_max",
            documentation="Histogram of max grammar tree traversal time in seconds.",
            labelnames=labels.keys(),
            buckets=tree_traversal_time_buckets,
        )

        # =================================================================
        # Execution
        # =================================================================
        if labels["moe_ep_rank"] == 0 and exports_expert_balancedness_to_prometheus():
            self.eplb_balancedness = Summary(
                name="sglang:eplb_balancedness",
                documentation="Balancedness of MoE in expert parallelism.",
                labelnames=list(labels.keys()) + ["forward_mode"],
            )

        self.realtime_tokens_total = Counter(
            name="sglang:realtime_tokens_total",
            documentation=(
                "Total number of tokens processed (updated on each log interval). "
                "mode: prefill_compute, prefill_cache, decode."
            ),
            labelnames=list(labels.keys()) + ["mode"],
        )
        self.realtime_spec_verify_calls_total = Counter(
            name="sglang:realtime_spec_verify_calls_total",
            documentation=(
                "Request rows verified by speculative decoding, counted on every "
                "decode pass (sglang:spec_verify_calls_total counts them when a "
                "request finishes)."
            ),
            labelnames=labels.keys(),
        )
        self.prefill_effective_tokens_total = Counter(
            name="sglang:prefill_effective_tokens_total",
            documentation=(
                "Effective prefill tokens with retracted-request re-counts "
                "excluded, updated on each log interval. mode: device_hit, "
                "host_hit, storage_hit, input. Windowed prefix cache hit "
                "rate = rate(sum of *_hit) / rate(sum of all modes); "
                "per-tier rate uses a single *_hit mode in the numerator."
            ),
            labelnames=list(labels.keys()) + ["mode"],
        )
        # Pre-seed every mode at 0 so per-tier ratio charts get a complete operand set
        for mode in ("input", "device_hit", "host_hit", "storage_hit"):
            self.prefill_effective_tokens_total.labels(**labels, mode=mode)
        self.forward_execution_seconds_total = Counter(
            name="sglang:forward_execution_seconds_total",
            documentation=(
                "Total time that GPU is busy executing model forward passes. "
                "Refer to ForwardMode for category labels."
            ),
            labelnames=list(labels.keys()) + ["category"],
        )
        self.scheduler_idle_seconds_total = Counter(
            name="sglang:scheduler_idle_seconds_total",
            documentation=(
                "Total wall time while the scheduler has no runnable or queued work."
            ),
            labelnames=labels.keys(),
        )
        self.scheduler_process_cpu_seconds_total = Counter(
            name="sglang:scheduler_process_cpu_seconds_total",
            documentation=(
                "Total CPU time consumed by the scheduler process across all threads."
            ),
            labelnames=labels.keys(),
        )
        self.scheduler_stage_seconds_total = Counter(
            name="sglang:scheduler_stage_seconds_total",
            documentation=(
                "Total scheduler-loop wall time exclusively attributed to each stage."
                f" forward_overlap ({', '.join(FORWARD_OVERLAP_CATEGORIES)}):"
                " full=both endpoints active, partial=one, none=no observed overlap"
                " (including unavailable timing). Not exact overlapped/exposed seconds."
            ),
            labelnames=list(labels.keys()) + ["category", "forward_overlap"],
        )
        self.scheduler_idle_seconds_total.labels(**labels)
        self.scheduler_process_cpu_seconds_total.labels(**labels)
        for category in SCHEDULER_STAGE_CATEGORIES:
            self.scheduler_stage_seconds_total.labels(
                **labels, category=category, forward_overlap=FORWARD_OVERLAP_NONE
            )
        self.estimated_flops_per_gpu_total = Counter(
            name="sglang:estimated_flops_per_gpu_total",
            documentation=(
                "Estimated number of floating point operations per GPU "
                "(for Model FLOPs Utilization calculations)."
            ),
            labelnames=labels.keys(),
        )
        self.estimated_read_bytes_per_gpu_total = Counter(
            name="sglang:estimated_read_bytes_per_gpu_total",
            documentation=(
                "Estimated number of bytes read from memory per GPU "
                "(for Model FLOPs Utilization calculations)."
            ),
            labelnames=labels.keys(),
        )
        self.estimated_write_bytes_per_gpu_total = Counter(
            name="sglang:estimated_write_bytes_per_gpu_total",
            documentation=(
                "Estimated number of bytes written to memory per GPU "
                "(for Model FLOPs Utilization calculations)."
            ),
            labelnames=labels.keys(),
        )

        self.dp_cooperation_realtime_tokens_total = Counter(
            name="sglang:dp_cooperation_realtime_tokens_total",
            documentation=(
                "Total number of tokens processed with labels about DP cooperation. "
                "mode: prefill_compute, prefill_cache, decode."
            ),
            labelnames=list(labels.keys()) + ["mode", "num_prefill_ranks"],
        )
        self.dp_cooperation_forward_execution_seconds_total = Counter(
            name="sglang:dp_cooperation_forward_execution_seconds_total",
            documentation=(
                "Total time that GPU is busy executing model forward passes, "
                "with labels about DP cooperation. "
                "Refer to ForwardMode for category labels."
            ),
            labelnames=list(labels.keys()) + ["category", "num_prefill_ranks"],
        )
        self.dp_attention_tokens_total = Counter(
            name="sglang:dp_attention_tokens_total",
            documentation=(
                "Tokens of MLP-sync steps on this DP rank. kind=scheduled: tokens "
                "this rank ran; kind=imbalance: tokens the busiest rank ran beyond "
                "this rank, i.e. capacity lost to DP imbalance on this rank. "
                "On speculative-decode steps the unit is batch rows (requests)."
            ),
            labelnames=list(labels.keys()) + ["kind"],
        )
        self.dp_attention_steps_total = Counter(
            name="sglang:dp_attention_steps_total",
            documentation=(
                "MLP-sync steps on this DP rank. rank_state=idle: this rank had no "
                "tokens and only ran to keep the DP collectives in lockstep."
            ),
            labelnames=list(labels.keys()) + ["rank_state"],
        )
        self.dp_attention_pairs_total = Counter(
            name="sglang:dp_attention_pairs_total",
            documentation=(
                "Causal (query, key) pairs attended by MLP-sync steps on this DP "
                "rank, pricing every layer as full attention: a decode row reads "
                "its sequence, a prefill chunk its prefix plus the pairs within "
                "the chunk. kind=scheduled: this rank; kind=imbalance: the busiest "
                "rank's excess over this rank. The context-length counterpart of "
                "sglang:dp_attention_tokens_total; like it, speculative-decode "
                "steps count one query per row. Sliding-window layers execute "
                "fewer pairs than counted, so on hybrid-SWA models long rows are "
                "overstated."
            ),
            labelnames=list(labels.keys()) + ["kind"],
        )
        self.dp_attention_token_imbalance_ratio = Histogram(
            name="sglang:dp_attention_token_imbalance_ratio",
            documentation=(
                "Per MLP-sync step, max tokens over mean tokens across the DP "
                "ranks (1.0 = balanced, num_dp_ranks = one busy rank). Reported "
                "once per engine, by the scheduler of DP rank 0."
            ),
            labelnames=labels.keys(),
            # Coarse, widely supported boundaries: downstream metrics gateways
            # with a fixed bucket preset drop the series when a boundary is not in it.
            buckets=(
                1.0,
                1.5,
                2.0,
                2.5,
                3.0,
                4.0,
                5.0,
                7.5,
                10.0,
                15.0,
                20.0,
                30.0,
                45.0,
                60.0,
            ),
        )
        self.dp_attention_sync_wait_seconds = Histogram(
            name="sglang:dp_attention_sync_wait_seconds",
            documentation=(
                "Wall time of this DP rank's scheduler MLP-sync all-gather per step. "
                "On the gloo path (the default with overlap scheduling) this is "
                "waiting for the slowest rank; on the device-group paths it also "
                "includes the gather's stream sync."
            ),
            labelnames=labels.keys(),
            buckets=(
                0.0001,
                0.00025,
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1.0,
            ),
        )
        # Pre-seed and cache the children: every step observes them, and a
        # ratio chart needs both kinds / states present from the start.
        self._dp_attention_tokens = {
            kind: self.dp_attention_tokens_total.labels(**labels, kind=kind)
            for kind in ("scheduled", "imbalance")
        }
        self._dp_attention_steps = {
            state: self.dp_attention_steps_total.labels(**labels, rank_state=state)
            for state in ("active", "idle")
        }
        self._dp_attention_pairs = {
            kind: self.dp_attention_pairs_total.labels(**labels, kind=kind)
            for kind in ("scheduled", "imbalance")
        }
        self._dp_attention_token_imbalance_ratio = (
            self.dp_attention_token_imbalance_ratio.labels(**labels)
        )
        self._dp_attention_sync_wait_seconds = (
            self.dp_attention_sync_wait_seconds.labels(**labels)
        )

        # =================================================================
        # Prefill delayer
        # =================================================================
        max_delay = get_schedule().prefill_delayer_max_delay_passes
        self.prefill_delayer_wait_forward_passes = Histogram(
            name="sglang:prefill_delayer_wait_forward_passes",
            documentation="Histogram of forward passes waited by prefill delayer.",
            labelnames=labels.keys(),
            buckets=sorted(
                set(
                    x
                    for x in (
                        get_schedule().prefill_delayer_forward_passes_buckets
                        or [5, 20, 50, 100, 200]
                    )
                    if x < max_delay
                )
                # Need bucket "<=0" for zero-delay cases, and "max_delay-1" to distinguish "max_delay" timeout passes
                | {0, max_delay - 1}
            ),
        )
        self.prefill_delayer_wait_seconds = Histogram(
            name="sglang:prefill_delayer_wait_seconds",
            documentation="Histogram of wait time in seconds by prefill delayer.",
            labelnames=labels.keys(),
            buckets=sorted(
                set(
                    get_schedule().prefill_delayer_wait_seconds_buckets
                    or [1, 2, 5, 10, 20, 50, 100, 200, 500]
                )
                # Need bucket "<=0" for zero-delay cases
                | {0}
            ),
        )
        self.prefill_delayer_outcomes_total = Counter(
            name="sglang:prefill_delayer_outcomes_total",
            documentation="Prefill delayer outcome counts.",
            labelnames=[
                *labels.keys(),
                "input_estimation",
                "output_allow",
                "output_reason",
                "actual_execution",
            ],
        )

        # =================================================================
        # Constants (set once at startup via emit_constants)
        # =================================================================
        self.max_total_num_tokens = Gauge(
            name="sglang:max_total_num_tokens",
            documentation="Maximum total number of tokens in the KV cache pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.max_total_num_tokens_window = Gauge(
            name="sglang:max_total_num_tokens_window",
            documentation="Maximum total number of tokens in each sliding-window KV cache pool, by window.",
            labelnames=window_labelnames,
            multiprocess_mode="mostrecent",
        )
        self.max_total_num_tokens_swa = Gauge(
            name="sglang:max_total_num_tokens_swa",
            documentation="Maximum total number of tokens in the SWA KV cache pool.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.weight_memory_usage_gb = Gauge(
            name="sglang:weight_memory_usage_gb",
            documentation="Memory used by model weights in GB.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.kv_cache_memory_usage_gb = Gauge(
            name="sglang:kv_cache_memory_usage_gb",
            documentation="Memory used by the KV cache pools in GB.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.graph_memory_usage_gb = Gauge(
            name="sglang:graph_memory_usage_gb",
            documentation="Memory used by captured device graphs in GB.",
            labelnames=list(labels.keys()) + ["phase"],
            multiprocess_mode="mostrecent",
        )
        self.max_running_requests_under_SLO = Gauge(
            name="sglang:max_running_requests_under_SLO",
            documentation="The maximum number of running requests under SLO.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.page_size = Gauge(
            name="sglang:page_size",
            documentation="KV cache page size in tokens.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_pages = Gauge(
            name="sglang:num_pages",
            documentation="Number of KV cache pages.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.context_len = Gauge(
            name="sglang:context_len",
            documentation="Maximum context length.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.startup_available_gpu_memory_gb = Gauge(
            name="sglang:startup_available_gpu_memory_gb",
            documentation="Available GPU memory in GB at startup.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

    @classmethod
    def init_new(
        cls,
        *,
        server_args: ServerArgs,
        enable_priority_scheduling: bool,
        enable_lora: bool,
        enable_hierarchical_cache: bool,
    ) -> SchedulerMetricsCollectorContext:
        enable_metrics = get_observability().enable_metrics
        parallel = get_parallel()
        is_stats_logging_rank = (
            parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
        )
        current_scheduler_metrics_enabled = enable_metrics and (
            is_stats_logging_rank
            or get_observability().enable_metrics_for_all_schedulers
        )
        collector: Optional[SchedulerMetricsCollector] = None
        if enable_metrics:
            # Keep one metric series across role flips.
            engine_type = (
                "dynamic"
                if get_disagg().enable_pd_role_switch
                else DisaggregationMode.to_engine_type(get_disagg().disaggregation_mode)
            )
            labels = {
                "model_name": get_serving().served_model_name,
                "engine_type": engine_type,
                "tp_rank": parallel.tp_rank,
                "pp_rank": parallel.pp_rank,
                "moe_ep_rank": parallel.moe_ep_rank,
            }
            if enable_priority_scheduling:
                labels["priority"] = ""
            if parallel.dp_rank is not None:
                labels["dp_rank"] = parallel.dp_rank
            if get_observability().extra_metric_labels:
                labels.update(get_observability().extra_metric_labels)
            scheduler_collector_cls = resolve_collector_class(
                STAT_LOGGER_ROLE_SCHEDULER, cls
            )
            collector = scheduler_collector_cls(
                labels=labels,
                enable_lora=enable_lora,
                enable_hierarchical_cache=enable_hierarchical_cache,
                enable_streaming_session=get_serving().enable_streaming_session,
                server_args=server_args,
            )
        return SchedulerMetricsCollectorContext(
            enable_metrics=enable_metrics,
            is_stats_logging_rank=is_stats_logging_rank,
            current_scheduler_metrics_enabled=current_scheduler_metrics_enabled,
            collector=collector,
        )

    def _log_gauge(self, gauge: Gauge, data: Union[int, float]) -> None:
        # Convenience function for logging a scalar to gauge.
        gauge.labels(**self.labels).set(data)

    def _log_window_gauge(self, gauge: Gauge, data: Mapping[str, float]) -> None:
        # One sample per window pool, under the window's name.
        labels = dict(self.labels)
        for window, value in data.items():
            labels["window"] = window
            gauge.labels(**labels).set(value)

    def _log_gauge_queue_count(self, gauge: Gauge, data: QueueCount) -> None:
        # Log a QueueCount to gauge: total under default labels, per-priority breakdown under priority="<int>".
        # NOTE: When priority scheduling is enabled, the total is recorded under
        # priority="" (the default label value). Per-priority breakdowns are recorded
        # with priority="<int>". Grafana queries should use priority="" for totals.
        gauge.labels(**self.labels).set(data.total)
        if data.by_priority is not None:
            self._known_priorities.update(data.by_priority.keys())
            for priority in self._known_priorities:
                value = data.by_priority.get(priority, 0)
                labels = dict(self.labels)
                labels["priority"] = str(priority)
                gauge.labels(**labels).set(value)

    def _log_histogram(self, histogram, data: Union[int, float]) -> None:
        histogram.labels(**self.labels).observe(data)

    def increment_bootstrap_failed_reqs(self) -> None:
        self.num_bootstrap_failed_reqs.labels(**self.labels).inc(1)

    def increment_transfer_failed_reqs(self) -> None:
        self.num_transfer_failed_reqs.labels(**self.labels).inc(1)

    def increment_decode_host_receive_reqs(self) -> None:
        self.num_decode_host_receive_reqs.labels(**self.labels).inc(1)

    def observe_decode_deferred_kv_release(
        self, duration_seconds: float, outcome: str
    ) -> None:
        if outcome not in ("drained", "timeout", "error"):
            raise ValueError(f"Invalid deferred KV release outcome: {outcome}")
        self._log_histogram(self.decode_deferred_kv_release_seconds, duration_seconds)
        self.decode_deferred_kv_release_total.labels(
            **self.labels, outcome=outcome
        ).inc(1)

    def observe_prefill_release_drain(
        self, duration_seconds: float, outcome: str
    ) -> None:
        self._log_histogram(self.prefill_release_drain_seconds, duration_seconds)
        self.prefill_release_drain_total.labels(**self.labels, outcome=outcome).inc(1)

    def increment_prefill_retries(self, count: int) -> None:
        if count > 0:
            self.num_prefill_retries_total.labels(**self.labels).inc(count)

    def observe_kv_transfer_metrics(
        self,
        latency_ms: float,
        total_mb: float,
        speed_gb_s: float,
    ) -> None:
        self._log_histogram(self.kv_transfer_latency_ms, latency_ms)
        self._log_histogram(self.kv_transfer_total_mb, total_mb)
        self._log_histogram(self.kv_transfer_speed_gb_s, speed_gb_s)

    def observe_kv_transfer_bootstrap(
        self,
        bootstrap_ms: float,
        alloc_ms: float,
    ) -> None:
        self._log_histogram(self.kv_transfer_bootstrap_ms, bootstrap_ms)
        self._log_histogram(self.kv_transfer_alloc_ms, alloc_ms)

    def observe_per_stage_req_latency(self, stage: str, latency: float) -> None:
        child = self._per_stage_req_latency_children.get(stage)
        if child is None:
            child = self.per_stage_req_latency_seconds.labels(
                **{**self.labels, "stage": stage}
            )
            self._per_stage_req_latency_children[stage] = child
        child.observe(latency)

    def observe_queue_time(self, latency: float) -> None:
        self._log_histogram(self.queue_time, latency)

    def observe_weight_load(self, duration_seconds: float, source: str) -> None:
        # Edge-triggered: engine is paused during the update, so log_stats
        # won't fire — write the gauge inline at end of update_weights_from_*.
        # `source` is "disk" | "distributed" | "tensor" | "ipc".
        self.weight_load_duration_seconds.labels(**self.labels, source=source).set(
            duration_seconds
        )

    def observe_prefill_delayer_outcome(
        self,
        forward_passes: int,
        wait_seconds: float,
        input_estimation: str,
        output_allow: bool,
        output_reason: str,
        actual_execution: bool,
    ) -> None:
        if output_allow and actual_execution:
            self._log_histogram(
                self.prefill_delayer_wait_forward_passes, forward_passes
            )
            self._log_histogram(self.prefill_delayer_wait_seconds, wait_seconds)

        self.prefill_delayer_outcomes_total.labels(
            **self.labels,
            input_estimation=input_estimation,
            output_allow=str(output_allow).lower(),
            output_reason=output_reason,
            actual_execution=str(actual_execution).lower(),
        ).inc(1)

    def increment_retracted_reqs(
        self,
        num_retracted_reqs: int,
        num_retracted_input_tokens: int,
        num_retracted_output_tokens: int,
    ) -> None:
        self.num_retracted_reqs_total.labels(**self.labels).inc(num_retracted_reqs)
        self.num_retracted_input_tokens_total.labels(**self.labels).inc(
            num_retracted_input_tokens
        )
        self.num_retracted_output_tokens_total.labels(**self.labels).inc(
            num_retracted_output_tokens
        )

    def increment_retraction_aborts(self, num_reqs: int) -> None:
        self.num_retraction_aborted_reqs_total.labels(**self.labels).inc(num_reqs)

    def increment_decode_cuda_graph_pass(self, value: bool) -> None:
        mode = "decode_cuda_graph" if value else "decode_none"
        self.cuda_graph_passes_total.labels(**self.labels, mode=mode).inc(1)

    def increment_prefill_cuda_graph_pass(self, value: bool) -> None:
        mode = "prefill_cuda_graph" if value else "prefill_none"
        self.cuda_graph_passes_total.labels(**self.labels, mode=mode).inc(1)

    def increment_eplb_balancedness(
        self, forward_mode: str, balancedness: float
    ) -> None:
        self.eplb_balancedness.labels(**self.labels, forward_mode=forward_mode).observe(
            balancedness
        )

    def observe_dp_balance(self, stats: DPBalanceStats) -> None:
        if stats.local_tokens:
            self._dp_attention_tokens["scheduled"].inc(stats.local_tokens)
        if stats.imbalance_tokens:
            self._dp_attention_tokens["imbalance"].inc(stats.imbalance_tokens)
        if stats.local_attention_pairs:
            self._dp_attention_pairs["scheduled"].inc(stats.local_attention_pairs)
        if stats.imbalance_attention_pairs:
            self._dp_attention_pairs["imbalance"].inc(stats.imbalance_attention_pairs)
        rank_state = "idle" if stats.local_tokens == 0 else "active"
        self._dp_attention_steps[rank_state].inc(1)
        self._dp_attention_sync_wait_seconds.observe(stats.sync_wait_seconds)

    def observe_dp_token_imbalance_ratio(self, stats: DPBalanceStats) -> None:
        self._dp_attention_token_imbalance_ratio.observe(stats.max_over_mean)

    def increment_realtime_tokens(
        self,
        dp_cooperation_info: Optional[DPCooperationInfo],
        prefill_compute_tokens=0,
        prefill_cache_tokens=0,
        decode_tokens=0,
    ):
        for mode, delta in [
            ("prefill_compute", prefill_compute_tokens),
            ("prefill_cache", prefill_cache_tokens),
            ("decode", decode_tokens),
        ]:
            if delta == 0:
                continue
            self.realtime_tokens_total.labels(**self.labels, mode=mode).inc(delta)
            if dp_cooperation_info is not None:
                self.dp_cooperation_realtime_tokens_total.labels(
                    **self.labels,
                    mode=mode,
                    **dp_cooperation_info.to_labels(),
                ).inc(delta)

    def increment_realtime_spec_verify_calls(self, num_calls: int) -> None:
        if num_calls:
            self.realtime_spec_verify_calls_total.labels(**self.labels).inc(num_calls)

    def increment_effective_prefill_tokens(
        self,
        input_tokens: int,
        device_hit_tokens: int,
        host_hit_tokens: int,
        storage_hit_tokens: int,
    ) -> None:
        for mode, delta in [
            ("input", input_tokens),
            ("device_hit", device_hit_tokens),
            ("host_hit", host_hit_tokens),
            ("storage_hit", storage_hit_tokens),
        ]:
            if delta > 0:
                self.prefill_effective_tokens_total.labels(
                    **self.labels, mode=mode
                ).inc(delta)

    def increment_forward_execution_seconds(
        self,
        category: str,
        t: float,
        dp_cooperation_info: Optional[DPCooperationInfo] = None,
    ):
        self.forward_execution_seconds_total.labels(
            **self.labels, category=category
        ).inc(t)
        if dp_cooperation_info is not None:
            self.dp_cooperation_forward_execution_seconds_total.labels(
                **self.labels,
                category=category,
                **dp_cooperation_info.to_labels(),
            ).inc(t)

    def increment_scheduler_iterations(self) -> None:
        self.scheduler_iterations.labels(**self.labels).inc()

    def increment_scheduler_idle_seconds(self, t: float) -> None:
        self.scheduler_idle_seconds_total.labels(**self.labels).inc(t)

    def increment_scheduler_process_cpu_seconds(self, t: float) -> None:
        self.scheduler_process_cpu_seconds_total.labels(**self.labels).inc(t)

    def increment_scheduler_stage_seconds(
        self, stage: str, seconds: float, forward_overlap: str = FORWARD_OVERLAP_NONE
    ) -> None:
        self.scheduler_stage_seconds_total.labels(
            **self.labels, category=stage, forward_overlap=forward_overlap
        ).inc(seconds)

    def increment_estimated_perf(
        self,
        num_flops_per_gpu: float = 0.0,
        num_read_bytes_per_gpu: float = 0.0,
        num_write_bytes_per_gpu: float = 0.0,
    ) -> None:
        if num_flops_per_gpu > 0:
            self.estimated_flops_per_gpu_total.labels(**self.labels).inc(
                num_flops_per_gpu
            )
        if num_read_bytes_per_gpu > 0:
            self.estimated_read_bytes_per_gpu_total.labels(**self.labels).inc(
                num_read_bytes_per_gpu
            )
        if num_write_bytes_per_gpu > 0:
            self.estimated_write_bytes_per_gpu_total.labels(**self.labels).inc(
                num_write_bytes_per_gpu
            )

    def log_stats(self, stats: SchedulerStats) -> None:
        # Basics
        self._log_gauge_queue_count(self.num_running_reqs, stats.num_running_reqs)
        self._log_gauge_queue_count(self.num_queue_reqs, stats.num_queue_reqs)
        self._log_gauge(self.num_grammar_queue_reqs, stats.num_grammar_queue_reqs)
        self._log_gauge(self.gen_throughput, stats.gen_throughput)
        self._log_gauge(self.cache_hit_rate, stats.cache_hit_rate)
        self._log_gauge(self.decode_sum_seq_lens, stats.decode_sum_seq_lens)

        # Memory pool usage ratios
        self._log_gauge(self.token_usage, stats.token_usage)
        self._log_gauge(self.full_token_usage, stats.full_token_usage)
        self._log_window_gauge(self.window_token_usage, stats.window_token_usage)
        self._log_gauge(self.swa_token_usage, stats.swa_token_usage)
        self._log_gauge(self.mamba_usage, stats.mamba_usage)
        if stats.total_kv_bytes_usage is not None:
            self._log_gauge(self.total_kv_bytes_usage, stats.total_kv_bytes_usage)

        # Absolute token counts
        self._log_gauge(self.num_used_tokens, stats.num_used_tokens)
        self._log_gauge(self.kv_available_tokens, stats.kv_available_tokens)
        self._log_gauge(self.kv_evictable_tokens, stats.kv_evictable_tokens)
        self._log_gauge(self.kv_used_tokens, stats.kv_used_tokens)
        self._log_window_gauge(
            self.window_available_tokens, stats.window_available_tokens
        )
        self._log_window_gauge(
            self.window_evictable_tokens, stats.window_evictable_tokens
        )
        self._log_window_gauge(self.window_used_tokens, stats.window_used_tokens)
        self._log_gauge(self.swa_available_tokens, stats.swa_available_tokens)
        self._log_gauge(self.swa_evictable_tokens, stats.swa_evictable_tokens)
        self._log_gauge(self.swa_used_tokens, stats.swa_used_tokens)
        self._log_gauge(self.mamba_available_tokens, stats.mamba_available_tokens)
        self._log_gauge(self.mamba_evictable_tokens, stats.mamba_evictable_tokens)
        self._log_gauge(self.mamba_used_tokens, stats.mamba_used_tokens)

        # Speculative decoding
        self._log_gauge(self.spec_accept_length, stats.spec_accept_length)
        self._log_gauge(self.spec_accept_rate, stats.spec_accept_rate)
        self._log_gauge(self.spec_cap_length, stats.spec_cap_length)
        self._log_gauge(self.spec_block_accept_length, stats.spec_block_accept_length)
        self._log_gauge(self.spec_num_steps, stats.spec_num_steps)
        self._log_gauge(self.spec_num_draft_tokens, stats.spec_num_draft_tokens)

        # Retract
        self._log_gauge(self.num_retracted_reqs, stats.num_retracted_reqs)
        self._log_gauge(self.num_paused_reqs, stats.num_paused_reqs)

        # PD disaggregation
        self._log_gauge_queue_count(
            self.num_prefill_bootstrap_queue_reqs,
            stats.num_prefill_bootstrap_queue_reqs,
        )
        self._log_gauge_queue_count(
            self.num_prefill_inflight_queue_reqs, stats.num_prefill_inflight_queue_reqs
        )
        self._log_gauge(
            self.num_prefill_bootstrap_reserved_reqs,
            stats.num_prefill_bootstrap_reserved_reqs,
        )
        self._log_gauge_queue_count(
            self.num_decode_prealloc_queue_reqs, stats.num_decode_prealloc_queue_reqs
        )
        self._log_gauge_queue_count(
            self.num_decode_transfer_queue_reqs, stats.num_decode_transfer_queue_reqs
        )
        self._log_gauge_queue_count(
            self.num_decode_host_receive_queue_reqs,
            stats.num_decode_host_receive_queue_reqs,
        )
        self._log_gauge(
            self.num_decode_deferred_kv_release_reqs,
            stats.num_decode_deferred_kv_release_reqs,
        )
        self._log_gauge(
            self.pending_prealloc_token_usage, stats.pending_prealloc_token_usage
        )
        self._log_gauge(self.prealloc_full_token_usage, stats.prealloc_full_token_usage)
        self._log_window_gauge(
            self.prealloc_window_token_usage, stats.prealloc_window_token_usage
        )
        self._log_gauge(self.prealloc_swa_token_usage, stats.prealloc_swa_token_usage)

        # Utilization
        self._log_gauge(self.utilization, stats.utilization)
        self._log_gauge(self.max_running_requests_under_SLO, stats.max_running_requests)
        self._log_gauge(self.fwd_occupancy, stats.fwd_occupancy)

        # Scheduler policy
        self._log_gauge(self.new_token_ratio, stats.new_token_ratio)

        # CUDA graph
        self._log_gauge(self.is_cuda_graph, stats.is_cuda_graph)

        # LoRA pool metrics
        if self.enable_lora:
            self._log_gauge(self.lora_pool_slots_used, stats.lora_pool_slots_used)
            self._log_gauge(self.lora_pool_slots_total, stats.lora_pool_slots_total)
            self._log_gauge(self.lora_pool_utilization, stats.lora_pool_utilization)

        # HiCache metrics
        if self.enable_hierarchical_cache:
            self._log_gauge(
                self.hicache_host_used_tokens, stats.hicache_host_used_tokens
            )
            self._log_gauge(
                self.hicache_host_total_tokens, stats.hicache_host_total_tokens
            )
            # Non-hybrid models have no host Mamba pool; skip the series rather
            # than exporting a permanent 0/0.
            if stats.hicache_host_mamba_total_states > 0:
                self._log_gauge(
                    self.hicache_host_mamba_used_states,
                    stats.hicache_host_mamba_used_states,
                )
                self._log_gauge(
                    self.hicache_host_mamba_total_states,
                    stats.hicache_host_mamba_total_states,
                )

        # Streaming session metrics
        if self.enable_streaming_session:
            self._log_gauge(self.num_streaming_sessions, stats.num_streaming_sessions)
            self._log_gauge(
                self.streaming_session_held_tokens, stats.streaming_session_held_tokens
            )

        # Routing key metrics
        self._log_gauge(
            self.num_unique_running_routing_keys, stats.num_unique_running_routing_keys
        )
        self.routing_key_running_req_count.set_by_current_observations(
            self.labels, stats.routing_key_running_req_counts
        )
        self.routing_key_all_req_count.set_by_current_observations(
            self.labels, stats.routing_key_all_req_counts
        )

        self.last_log_time = time.perf_counter()

    def emit_constants(
        self,
        max_total_num_tokens: int,
        max_total_num_tokens_window: Mapping[str, int],
        max_total_num_tokens_swa: Optional[int],
        weight_memory_usage_gb: float,
        kv_cache_memory_usage_gb: float,
        graph_memory_usage_gb: Mapping[str, float],
        page_size: int,
        num_pages: int,
        context_len: int,
        startup_available_gpu_memory_gb: float,
    ) -> None:
        self._log_gauge(self.max_total_num_tokens, max_total_num_tokens)
        self._log_window_gauge(
            self.max_total_num_tokens_window, max_total_num_tokens_window
        )
        if max_total_num_tokens_swa is not None:
            self._log_gauge(self.max_total_num_tokens_swa, max_total_num_tokens_swa)
        self._log_gauge(self.weight_memory_usage_gb, weight_memory_usage_gb)
        self._log_gauge(self.kv_cache_memory_usage_gb, kv_cache_memory_usage_gb)
        for phase, memory_usage_gb in graph_memory_usage_gb.items():
            self.graph_memory_usage_gb.labels(
                **self.labels,
                phase=phase,
            ).set(memory_usage_gb)
        self._log_gauge(self.page_size, page_size)
        self._log_gauge(self.num_pages, num_pages)
        self._log_gauge(self.context_len, context_len)
        self._log_gauge(
            self.startup_available_gpu_memory_gb, startup_available_gpu_memory_gb
        )


def tokenizer_metric_labels() -> Dict[str, str]:
    """The labels on every ``TokenizerMetricsCollector`` metric. The priority
    and custom labels start empty; each request fills them in."""
    labels = {
        "model_name": get_serving().served_model_name,
        "engine_type": DisaggregationMode.to_engine_type(
            get_disagg().disaggregation_mode
        ),
    }
    if get_schedule().enable_priority_scheduling:
        labels["priority"] = ""
    for label in get_observability().tokenizer_metrics_allowed_custom_labels or ():
        labels[label] = ""
    if get_observability().extra_metric_labels:
        labels.update(get_observability().extra_metric_labels)
    return labels


class TokenizerMetricsCollector(_StatLoggerDIMixin):
    def __init__(
        self,
        server_args: Optional[ServerArgs] = None,
        labels: Dict[str, str] = None,
        bucket_time_to_first_token: Optional[List[float]] = None,
        bucket_inter_token_latency: Optional[List[float]] = None,
        bucket_e2e_request_latency: Optional[List[float]] = None,
    ) -> None:
        # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Gauge as _PromGauge
        from prometheus_client import Histogram as _PromHistogram

        Counter = self._counter_cls or _PromCounter
        Gauge = self._gauge_cls or _PromGauge
        Histogram = self._histogram_cls or _PromHistogram

        self.labels = labels or {}

        self.startup_time_seconds = Gauge(
            name="sglang:startup_time_seconds",
            documentation="Engine startup duration by phase in seconds.",
            labelnames=[*labels.keys(), "phase"],
            multiprocess_mode="mostrecent",
        )
        self.startup_cuda_graph_time_seconds = Gauge(
            name="sglang:startup_cuda_graph_time_seconds",
            documentation="CUDA graph capture duration by phase in seconds.",
            labelnames=[*labels.keys(), "phase"],
            multiprocess_mode="mostrecent",
        )

        self.prompt_tokens_total = Counter(
            name="sglang:prompt_tokens_total",
            documentation="Number of prefill tokens processed.",
            labelnames=list(labels.keys()) + ["is_streaming"],
        )
        self.generation_tokens_total = Counter(
            name="sglang:generation_tokens_total",
            documentation="Number of generation tokens processed.",
            labelnames=list(labels.keys()) + ["is_streaming"],
        )
        self.spec_verify_calls_total = Counter(
            name="sglang:spec_verify_calls_total",
            documentation="Number of speculative decoding verification calls.",
            labelnames=labels.keys(),
        )

        default_bucket_prompt_tokens = [
            100,
            300,
            500,
            700,
            1000,
            1500,
            2000,
            3000,
            4000,
            5000,
            6000,
            7000,
            8000,
            9000,
            10000,
            12500,
            15000,
            17500,
            20000,
            22500,
            25000,
            27500,
            30000,
            35000,
            40000,
            60000,
            80000,
            100000,
            200000,
            300000,
            400000,
            600000,
            800000,
            1000000,
            1100000,
        ]
        self.prompt_tokens_histogram = Histogram(
            name="sglang:prompt_tokens_histogram",
            documentation="Histogram of prompt token length.",
            labelnames=labels.keys(),
            buckets=generate_buckets(
                get_observability().prompt_tokens_buckets, default_bucket_prompt_tokens
            ),
        )
        self.uncached_prompt_tokens_histogram = Histogram(
            name="sglang:uncached_prompt_tokens_histogram",
            documentation="Histogram of uncached (compute) prompt token length.",
            labelnames=labels.keys(),
            buckets=generate_buckets(
                get_observability().prompt_tokens_buckets, default_bucket_prompt_tokens
            ),
        )
        self.generation_tokens_histogram = Histogram(
            name="sglang:generation_tokens_histogram",
            documentation="Histogram of generation token length.",
            labelnames=labels.keys(),
            buckets=generate_buckets(
                get_observability().generation_tokens_buckets,
                default_bucket_prompt_tokens,
            ),
        )

        self.cached_tokens_total = Counter(
            name="sglang:cached_tokens_total",
            documentation="Number of cached prompt tokens by source (device/host/storage).",
            labelnames=list(labels.keys()) + ["cache_source"],
        )

        self.num_requests_total = Counter(
            name="sglang:num_requests_total",
            documentation="Number of requests processed.",
            labelnames=list(labels.keys()) + ["is_streaming"],
        )

        self.get_loads_duration_seconds = Histogram(
            name="sglang:get_loads_duration_seconds",
            documentation="Time spent serving /v1/loads requests (seconds).",
            labelnames=labels.keys(),
            buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
        )

        self.num_so_requests_total = Counter(
            name="sglang:num_so_requests_total",
            documentation="Number of structured output requests processed.",
            labelnames=labels.keys(),
        )

        self.num_aborted_requests_total = Counter(
            name="sglang:num_aborted_requests_total",
            documentation="Number of requests aborted.",
            labelnames=labels.keys(),
        )

        if bucket_time_to_first_token is None:
            bucket_time_to_first_token = [
                0.1,
                0.2,
                0.4,
                0.6,
                0.8,
                1,
                2,
                4,
                6,
                8,
                10,
                20,
                40,
                60,
                80,
                100,
                200,
                400,
            ]

        if bucket_e2e_request_latency is None:
            bucket_e2e_request_latency = [
                0.1,
                0.2,
                0.4,
                0.6,
                0.8,
                1,
                2,
                4,
                6,
                8,
                10,
                20,
                40,
                60,
                80,
                100,
                200,
                400,
                600,
                1200,
                1800,
                2400,
            ]

        if bucket_inter_token_latency is None:
            bucket_inter_token_latency = [
                0.002,
                0.004,
                0.006,
                0.008,
                0.010,
                0.015,
                0.020,
                0.025,
                0.030,
                0.035,
                0.040,
                0.060,
                0.080,
                0.100,
                0.200,
                0.400,
                0.600,
                0.800,
                1.000,
                2.000,
                4.000,
                6.000,
                8.000,
            ]

        self.histogram_time_to_first_token = Histogram(
            name="sglang:time_to_first_token_seconds",
            documentation="Histogram of time to first token in seconds.",
            # "is_streaming" splits streaming vs non-streaming requests (named to
            # match downstream storage dimensions exactly - "stream" is a
            # reserved thrift keyword, so schema columns cannot carry it).
            labelnames=[*labels.keys(), "is_streaming"],
            buckets=bucket_time_to_first_token,
        )

        self.histogram_inter_token_latency = Histogram(
            name="sglang:inter_token_latency_seconds",
            documentation="Histogram of inter-token latency in seconds.",
            labelnames=labels.keys(),
            buckets=bucket_inter_token_latency,
        )

        self.histogram_request_time_per_output_token = Histogram(
            name="sglang:request_time_per_output_token_seconds",
            documentation=(
                "Per-request TPOT in seconds: (finished_time - "
                "first_token_time) / (completion_tokens - 1)."
            ),
            labelnames=[*labels.keys(), "is_streaming"],
            buckets=bucket_inter_token_latency,
        )

        self.histogram_e2e_request_latency = Histogram(
            name="sglang:e2e_request_latency_seconds",
            documentation="Histogram of End-to-end request latency in seconds",
            labelnames=list(labels.keys()) + ["is_streaming"],
            buckets=bucket_e2e_request_latency,
        )

    def emit_startup_time(self, startup_time: Mapping[str, Any]) -> None:
        for phase in (
            "load_weight",
            "kv_cache_allocation",
            "scheduler_e2e",
            "tokenizer_e2e",
        ):
            self.startup_time_seconds.labels(
                **self.labels,
                phase=phase,
            ).set(float(startup_time[phase]))

        for phase, duration in startup_time["cuda_graph"].items():
            self.startup_cuda_graph_time_seconds.labels(
                **self.labels,
                phase=phase,
            ).set(float(duration))

    def observe_one_finished_request(
        self,
        labels: Dict[str, str],
        prompt_tokens: int,
        generation_tokens: int,
        cached_tokens: int,
        e2e_latency: float,
        has_grammar: bool,
        cached_tokens_details: Optional[Dict[str, Any]] = None,
        spec_verify_ct: int = 0,
        is_streaming: bool = False,
        time_per_output_token: Optional[float] = None,
    ):
        stream_labels = {
            **labels,
            "is_streaming": "true" if is_streaming else "false",
        }
        self.prompt_tokens_total.labels(**stream_labels).inc(prompt_tokens)
        self.generation_tokens_total.labels(**stream_labels).inc(generation_tokens)
        if spec_verify_ct > 0:
            self.spec_verify_calls_total.labels(**labels).inc(spec_verify_ct)

        # Report cached tokens with detailed source breakdown
        if cached_tokens > 0:
            if cached_tokens_details:
                # Report by cache source (device/host, and storage if L3 enabled)
                def report_cache_source(source: str, value: int):
                    if value > 0:
                        source_labels = {**labels, "cache_source": source}
                        self.cached_tokens_total.labels(**source_labels).inc(value)

                report_cache_source("device", cached_tokens_details.get("device", 0))
                report_cache_source("host", cached_tokens_details.get("host", 0))

                # Storage fields are only present when L3 storage backend is enabled
                if "storage" in cached_tokens_details:
                    storage_tokens = cached_tokens_details.get("storage", 0)
                    if storage_tokens > 0:
                        report_cache_source("storage", storage_tokens)
            else:
                # Fallback for backward compatibility
                labels_total = {**labels, "cache_source": "total"}
                self.cached_tokens_total.labels(**labels_total).inc(cached_tokens)

        self.num_requests_total.labels(**stream_labels).inc(1)
        if has_grammar:
            self.num_so_requests_total.labels(**labels).inc(1)
        self.histogram_e2e_request_latency.labels(**stream_labels).observe(
            float(e2e_latency)
        )
        if time_per_output_token is not None:
            self.histogram_request_time_per_output_token.labels(
                **stream_labels
            ).observe(float(time_per_output_token))
        self.prompt_tokens_histogram.labels(**labels).observe(float(prompt_tokens))
        self.uncached_prompt_tokens_histogram.labels(**labels).observe(
            float(prompt_tokens - cached_tokens)
        )
        self.generation_tokens_histogram.labels(**labels).observe(
            float(generation_tokens)
        )

    def observe_time_to_first_token(
        self, labels: Dict[str, str], value: float, *, stream: bool
    ):
        self.histogram_time_to_first_token.labels(
            **labels, is_streaming="true" if stream else "false"
        ).observe(value)

    def observe_inter_token_latency(
        self, labels: Dict[str, str], internval: float, num_new_tokens: int
    ):
        if num_new_tokens <= 0:
            return
        adjusted_interval = internval / num_new_tokens
        his = self.histogram_inter_token_latency.labels(**labels)

        if self._histogram_cls is not None:
            # Injected backend (e.g. Ray): the bucket internals below don't
            # exist, so use the public observe() API.
            for _ in range(num_new_tokens):
                his.observe(adjusted_interval)
            return

        # A faster version of the Histogram::observe which observes multiple values at the same time.
        # reference: https://github.com/prometheus/client_python/blob/v0.21.1/prometheus_client/metrics.py#L639
        his._sum.inc(internval)

        for i, bound in enumerate(his._upper_bounds):
            if adjusted_interval <= bound:
                his._buckets[i].inc(num_new_tokens)
                break

    def observe_one_aborted_request(self, labels: Dict[str, str]):
        self.num_aborted_requests_total.labels(**labels).inc(1)


@dataclass
class StorageMetrics:
    prefetch_pgs: List[int] = field(default_factory=list)
    backup_pgs: List[int] = field(default_factory=list)
    prefetch_bandwidth: List[float] = field(default_factory=list)
    backup_bandwidth: List[float] = field(default_factory=list)


class StorageMetricsCollector(_StatLoggerDIMixin):
    def __init__(
        self,
        labels: Dict[str, str],
    ):
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Gauge as _PromGauge
        from prometheus_client import Histogram as _PromHistogram

        Counter = self._counter_cls or _PromCounter
        Gauge = self._gauge_cls or _PromGauge
        Histogram = self._histogram_cls or _PromHistogram

        self.labels = labels

        self.prefetched_tokens_total = Counter(
            name="sglang:prefetched_tokens_total",
            documentation="Prompt tokens successfully transferred from L3 "
            "storage into host memory, before admission-time reuse or discard.",
            labelnames=labels.keys(),
        )

        self.backuped_tokens_total = Counter(
            name="sglang:backuped_tokens_total",
            documentation="Number of backuped tokens.",
            labelnames=labels.keys(),
        )

        self.storage_prefetch_hit_tokens_total = Counter(
            name="sglang:storage_prefetch_hit_tokens_total",
            documentation="Storage-hit tokens returned by an L3 query before "
            "host allocation, transfer, or cache insertion.",
            labelnames=labels.keys(),
        )
        # Plain copies of the storage-prefetch and backup token counters for the
        # load report (/v1/loads), which routers difference.
        self.total_storage_prefetch_hit_tokens = 0
        self.total_storage_prefetch_unfulfilled_tokens: Dict[str, int] = {}
        self.total_backuped_tokens = 0
        self.total_backup_dropped_tokens = 0

        self.storage_prefetch_unfulfilled_tokens_total = Counter(
            name="sglang:storage_prefetch_unfulfilled_tokens_total",
            documentation="Attempt-level storage-hit tokens that did not become "
            "a usable prefetch result, by diagnostic reason. This is not a "
            "final prefill cache-miss counter. anchor_lost means the original "
            "device prefix was no longer present when the prefetch needed it; "
            "aux_window_trim means a staged aux trailing window could not be "
            "trimmed to the shorter splice, so the loaded span was released; "
            "device_overlap means the live device prefix diverged from the "
            "request's view at splice time, so the span beyond it was released; "
            "cache_admission_shortfall means an L3-loaded L2 span was no longer "
            "reusable when cache-mode admission ran; deadline means the "
            "storage prefetch stop policy ended the read before it completed; "
            "already_cached means another request cached the span while the "
            "read was in flight, so the loaded copy was freed as a duplicate.",
            labelnames=list(labels.keys()) + ["reason"],
        )
        for reason in (
            "below_threshold",
            "host_capacity",
            "device_capacity",
            "device_covered",
            "storage_transfer",
            "deadline",
            "anchor_lost",
            "aux_window_trim",
            "device_overlap",
            "cache_admission_shortfall",
            "dropped",
            "already_cached",
        ):
            self.storage_prefetch_unfulfilled_tokens_total.labels(
                **self.labels, reason=reason
            )

        self.storage_prefetch_deferred_tokens_total = Counter(
            name="sglang:storage_prefetch_deferred_tokens_total",
            documentation="Storage-prefetch token-attempts deferred for later "
            "reuse, by transient capacity reason.",
            labelnames=list(labels.keys()) + ["reason"],
        )
        for reason in ("host_capacity", "device_capacity"):
            self.storage_prefetch_deferred_tokens_total.labels(
                **self.labels, reason=reason
            )

        self.backup_dropped_tokens_total = Counter(
            name="sglang:hicache_backup_dropped_tokens_total",
            documentation="Buffer-mode backup tokens that never reached L3 "
            "because admission rejected them or the source became stale "
            "before the D2H staging launched; the write path lagging device "
            "churn is the common cause, and the span rewrites only on a "
            "later recompute.",
            labelnames=labels.keys(),
        )

        self.prefetch_aux_alloc_failed_tokens_total = Counter(
            name="sglang:hicache_prefetch_aux_alloc_failed_tokens_total",
            documentation="Prefetch tokens abandoned because an aux pool "
            "(e.g. the SWA trailing window) could not allocate host staging "
            "— the whole storage fetch is forfeited, not just the aux part.",
            labelnames=labels.keys(),
        )

        self.storage_backup_failed_tokens_total = Counter(
            name="sglang:hicache_storage_backup_failed_tokens_total",
            documentation="Tokens of a storage backup span that were not "
            "written when the span was settled at its rank-agreed written "
            "prefix. The tail stays un-backed until a later write-through "
            "covers it.",
            labelnames=labels.keys(),
        )

        bucket_io = [
            1,
            5,
            10,
            50,
            100,
        ]

        bucket_bandwidth = [
            0.1,
            0.5,
            1,
            5,
            10,
            50,
            100,
        ]

        self.histogram_prefetch_pgs = Histogram(
            name="sglang:prefetch_pgs",
            documentation="Histogram of prefetch pages of batches.",
            labelnames=labels.keys(),
            buckets=bucket_io,
        )

        self.histogram_backup_pgs = Histogram(
            name="sglang:backup_pgs",
            documentation="Histogram of backup pages of batches.",
            labelnames=labels.keys(),
            buckets=bucket_io,
        )

        self.histogram_prefetch_bandwidth = Histogram(
            name="sglang:prefetch_bandwidth",
            documentation="Histogram of per-op L3 prefetch wire bandwidth in "
            "GB/s: transferred bytes (compressed size when KV compression is "
            "on) over the op's IO wall time.",
            labelnames=labels.keys(),
            buckets=bucket_bandwidth,
        )

        self.histogram_backup_bandwidth = Histogram(
            name="sglang:backup_bandwidth",
            documentation="Histogram of per-op L3 backup wire bandwidth in "
            "GB/s: transferred bytes over the op's IO wall time, excluding "
            "pages the backend already held (the log line's "
            "processing_throughput includes them).",
            labelnames=labels.keys(),
            buckets=bucket_bandwidth,
        )

        # Enqueue-to-ack spans include IO-thread queue wait, so like the D->H
        # backup histogram the range runs to tens of seconds. Keep the
        # boundaries to a coarse, widely supported set: downstream metrics
        # gateways with a fixed bucket preset drop the series when a boundary
        # is not in it.
        bucket_backup_storage_duration = [
            0.001,
            0.005,
            0.01,
            0.05,
            0.1,
            0.2,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            30.0,
            60.0,
        ]

        self.backup_storage_duration_seconds = Histogram(
            name="sglang:hicache_backup_storage_duration_seconds",
            documentation="End-to-end time of a host (L2) to storage backend "
            "(L3) backup, from write enqueue to completion ack, including "
            "IO-thread queue wait. Distinct from the GPU-to-host "
            "sglang:hicache_backup_duration_seconds.",
            labelnames=labels.keys(),
            buckets=bucket_backup_storage_duration,
        )

        # HiCache drain gauges — expose pending/queue depths for drain detection.
        self.hicache_d2h_pending_ops = Gauge(
            name="sglang:hicache_d2h_pending_ops",
            documentation="Number of ongoing D2H write-through operations.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.hicache_d2h_ack_queue_depth = Gauge(
            name="sglang:hicache_d2h_ack_queue_depth",
            documentation="Number of D2H acks waiting for CUDA event confirmation.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.hicache_l3_pending_ops = Gauge(
            name="sglang:hicache_l3_pending_ops",
            documentation="Number of ongoing Host-to-L3 backup operations.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.hicache_l3_backup_queue_depth = Gauge(
            name="sglang:hicache_l3_backup_queue_depth",
            documentation="Number of operations waiting for the backup worker thread.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.hicache_l3_ack_queue_depth = Gauge(
            name="sglang:hicache_l3_ack_queue_depth",
            documentation="Number of completed backup operations waiting for scheduler ack.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.hicache_l3_backup_worker_alive = Gauge(
            name="sglang:hicache_l3_backup_worker_alive",
            documentation="1 if the backup worker thread is alive, 0 otherwise.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )

        # HiCache L3 backup counters
        self.hicache_l3_backup_submitted_tokens_total = Counter(
            name="sglang:hicache_l3_backup_submitted_tokens_total",
            documentation="Number of tokens submitted for L3 backup.",
            labelnames=labels.keys(),
        )
        self.hicache_l3_backup_failed_ops_total = Counter(
            name="sglang:hicache_l3_backup_failed_ops_total",
            documentation="Number of L3 backup operations that failed.",
            labelnames=labels.keys(),
        )
        self.hicache_l3_backup_unwritten_pages_total = Counter(
            name="sglang:hicache_l3_backup_unwritten_pages_total",
            documentation="Number of pages not confirmed written to L3 storage.",
            labelnames=labels.keys(),
        )
        self.hicache_l3_backup_unwritten_tokens_total = Counter(
            name="sglang:hicache_l3_backup_unwritten_tokens_total",
            documentation="Number of tokens not confirmed written to L3 storage.",
            labelnames=labels.keys(),
        )
        sidecar_labelnames = list(labels.keys()) + ["pool_name"]
        self.hicache_l3_backup_sidecar_unwritten_pages_total = Counter(
            name="sglang:hicache_l3_backup_sidecar_unwritten_pages_total",
            documentation="Number of sidecar pages not confirmed written to L3 storage, by pool.",
            labelnames=sidecar_labelnames,
        )

    def log_prefetched_tokens(self, prefetched_tokens: int):
        if prefetched_tokens > 0:
            self.prefetched_tokens_total.labels(**self.labels).inc(prefetched_tokens)

    def log_backuped_tokens(self, backuped_tokens: int):
        if backuped_tokens > 0:
            self.backuped_tokens_total.labels(**self.labels).inc(backuped_tokens)
            self.total_backuped_tokens += backuped_tokens

    def observe_backup_storage_duration(self, duration_seconds: float) -> None:
        self.backup_storage_duration_seconds.labels(**self.labels).observe(
            duration_seconds
        )

    def log_storage_prefetch_hit_tokens(self, num_tokens: int) -> None:
        if num_tokens > 0:
            self.storage_prefetch_hit_tokens_total.labels(**self.labels).inc(num_tokens)
            self.total_storage_prefetch_hit_tokens += num_tokens

    def log_storage_prefetch_unfulfilled_tokens(
        self, num_tokens: int, reason: str
    ) -> None:
        if num_tokens > 0:
            self.storage_prefetch_unfulfilled_tokens_total.labels(
                **self.labels, reason=reason
            ).inc(num_tokens)
            unfulfilled = self.total_storage_prefetch_unfulfilled_tokens
            unfulfilled[reason] = unfulfilled.get(reason, 0) + num_tokens

    def log_storage_prefetch_deferred_tokens(
        self, num_tokens: int, reason: str
    ) -> None:
        if num_tokens > 0:
            self.storage_prefetch_deferred_tokens_total.labels(
                **self.labels, reason=reason
            ).inc(num_tokens)

    def log_backup_dropped_tokens(self, dropped_tokens: int):
        if dropped_tokens > 0:
            self.backup_dropped_tokens_total.labels(**self.labels).inc(dropped_tokens)
            self.total_backup_dropped_tokens += dropped_tokens

    def log_prefetch_aux_alloc_failed_tokens(self, num_tokens: int):
        if num_tokens > 0:
            self.prefetch_aux_alloc_failed_tokens_total.labels(**self.labels).inc(
                num_tokens
            )

    def log_storage_backup_failed_tokens(self, num_tokens: int) -> None:
        if num_tokens > 0:
            self.storage_backup_failed_tokens_total.labels(**self.labels).inc(
                num_tokens
            )

    def _log_histogram(self, histogram, data: Union[int, float]):
        histogram.labels(**self.labels).observe(data)

    def log_storage_metrics(self, storage_metrics: Optional[StorageMetrics] = None):
        if storage_metrics is None:
            return

        assert isinstance(storage_metrics, StorageMetrics)

        for v in storage_metrics.prefetch_pgs:
            self._log_histogram(self.histogram_prefetch_pgs, v)
        for v in storage_metrics.backup_pgs:
            self._log_histogram(self.histogram_backup_pgs, v)
        for v in storage_metrics.prefetch_bandwidth:
            self._log_histogram(self.histogram_prefetch_bandwidth, v)
        for v in storage_metrics.backup_bandwidth:
            self._log_histogram(self.histogram_backup_bandwidth, v)

    def set_hicache_gauges(
        self,
        d2h_pending: int,
        d2h_ack_queue: int,
        l3_pending: int,
        l3_backup_queue: int,
        l3_ack_queue: int,
        worker_alive: int,
    ):
        """Set all HiCache drain gauges in one call."""
        labels = self.labels
        self.hicache_d2h_pending_ops.labels(**labels).set(d2h_pending)
        self.hicache_d2h_ack_queue_depth.labels(**labels).set(d2h_ack_queue)
        self.hicache_l3_pending_ops.labels(**labels).set(l3_pending)
        self.hicache_l3_backup_queue_depth.labels(**labels).set(l3_backup_queue)
        self.hicache_l3_ack_queue_depth.labels(**labels).set(l3_ack_queue)
        self.hicache_l3_backup_worker_alive.labels(**labels).set(worker_alive)

    def clear_hicache_gauges(self):
        """Zero all HiCache drain gauges (for detach/reset)."""
        self.set_hicache_gauges(0, 0, 0, 0, 0, 0)

    def log_backup_submitted_tokens(self, tokens: int):
        if tokens > 0:
            self.hicache_l3_backup_submitted_tokens_total.labels(**self.labels).inc(
                tokens
            )

    def log_backup_failed_op(
        self,
        page_size: int,
        unwritten_pages: int,
        sidecar_unwritten_by_pool: Optional[dict] = None,
    ):
        """Record a failed backup operation.

        KV unwritten pages/tokens are tracked separately from sidecar
        unwritten pages (which are tracked per-pool). ``failed_ops_total``
        increments once per failed operation regardless of which component
        failed.
        """
        labels = self.labels
        self.hicache_l3_backup_failed_ops_total.labels(**labels).inc(1)
        # KV-only unwritten pages/tokens
        if unwritten_pages > 0:
            self.hicache_l3_backup_unwritten_pages_total.labels(**labels).inc(
                unwritten_pages
            )
            self.hicache_l3_backup_unwritten_tokens_total.labels(**labels).inc(
                unwritten_pages * page_size
            )
        # Sidecar unwritten pages, tracked per-pool
        if sidecar_unwritten_by_pool:
            for pool_name, count in sidecar_unwritten_by_pool.items():
                if count > 0:
                    labels_with_pool = dict(labels)
                    labels_with_pool["pool_name"] = pool_name
                    self.hicache_l3_backup_sidecar_unwritten_pages_total.labels(
                        **labels_with_pool
                    ).inc(count)


class ExpertDispatchCollector(_StatLoggerDIMixin):
    def __init__(self, ep_size: int) -> None:
        from prometheus_client import Histogram as _PromHistogram

        Histogram = self._histogram_cls or _PromHistogram

        ep_size_buckets = [i for i in range(ep_size)]
        self.eplb_gpu_physical_count = Histogram(
            name="sglang:eplb_gpu_physical_count",
            documentation="The selected count of physical experts on each layer and GPU rank.",
            labelnames={"layer"},
            buckets=ep_size_buckets,
        )


def radix_cache_metric_labels(
    cache_type: str, parallel: Any, dp_attention_enabled: bool
) -> Dict[str, Any]:
    # Every scheduler rank runs its own cache over its own KV shard; without
    # rank labels the multiprocess registry sums ranks into TP x the count.
    # Same rank keys as the storage collector (cache_controller's storage
    # config), so one rank's L2 and L3 series line up.
    if dp_attention_enabled:
        tp_rank, dp_rank = parallel.attn_tp_rank, parallel.attn_dp_rank
    else:
        tp_rank, dp_rank = parallel.tp_rank, 0
    return {
        "cache_type": cache_type,
        "tp_rank": tp_rank,
        "pp_rank": parallel.pp_rank,
        "dp_rank": dp_rank,
    }


class RadixCacheMetricsCollector(_StatLoggerDIMixin):
    def __init__(
        self,
        labels: Dict[str, str],
    ) -> None:
        # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Histogram as _PromHistogram

        Counter = self._counter_cls or _PromCounter
        Histogram = self._histogram_cls or _PromHistogram

        self.labels = labels

        bucket_eviction_duration = get_histogram_conf_from_env(
            "SGLANG_BUCKET_EVICTION_DURATION"
        )
        if bucket_eviction_duration is None:
            # Keep within a 1.0s ceiling: downstream metrics gateways with a
            # fixed bucket preset silently drop the series when a boundary
            # falls outside it. The >1s regime is covered by the
            # backup-duration histogram, and the env override widens this
            # where no such preset applies.
            bucket_eviction_duration = [
                0.001,
                0.002,
                0.003,
                0.004,
                0.005,
                0.006,
                0.007,
                0.008,
                0.009,
                0.01,
                0.02,
                0.03,
                0.04,
                0.05,
                0.1,
                0.2,
                0.5,
                1.0,
            ]
        bucket_load_back_duration = get_histogram_conf_from_env(
            "SGLANG_BUCKET_LOAD_BACK_DURATION"
        )
        if bucket_load_back_duration is None:
            bucket_load_back_duration = [
                0.001,
                0.002,
                0.003,
                0.004,
                0.005,
                0.006,
                0.007,
                0.008,
                0.009,
                0.01,
                0.02,
                0.03,
                0.04,
                0.05,
                0.1,
                0.2,
                0.5,
                1.0,
            ]
        # D->H backups include blocking merged ops issued during eviction under
        # --hicache-write-policy write_back, which can run for seconds -- hence
        # the wider default range than load-back.
        # Keep the boundaries to a coarse, widely supported set: downstream
        # metrics gateways with a fixed bucket preset drop the series when a
        # boundary is not in it.
        bucket_backup_duration = [
            0.001,
            0.005,
            0.01,
            0.05,
            0.1,
            0.2,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            30.0,
            60.0,
        ]

        self.eviction_duration_seconds = Histogram(
            name="sglang:eviction_duration_seconds",
            documentation="End-to-end time of a device eviction pass in "
            "seconds; under --hicache-write-policy write_back this includes "
            "the blocking D->H backup (see "
            "sglang:hicache_backup_duration_seconds for the copy alone).",
            labelnames=labels.keys(),
            buckets=bucket_eviction_duration,
        )

        self.eviction_num_tokens = Counter(
            name="sglang:evicted_tokens_total",
            documentation="The number of device KV token slots freed by "
            "eviction, regardless of whether the data was backed up to host "
            "(see sglang:hicache_backup_tokens_total) or destroyed (see "
            "sglang:hicache_dropped_tokens_total).",
            labelnames=labels.keys(),
        )

        self.load_back_duration_seconds = Histogram(
            name="sglang:load_back_duration_seconds",
            documentation="GPU-stream span of a merged host-to-device load-back "
            "copy loop, including gaps between per-layer I/O submissions but "
            "excluding pre-transfer queue and fence waits.",
            labelnames=labels.keys(),
            buckets=bucket_load_back_duration,
        )

        self.load_back_num_tokens = Counter(
            name="sglang:load_back_tokens_total",
            documentation="The number of tokens loaded back from local host "
            "DRAM (L2) to GPU, by host pool (kv, mamba, each window's, ...). Every TP "
            "rank reports the same logical count under its own rank labels; "
            "read one rank rather than summing ranks.",
            labelnames=list(labels.keys()) + ["pool"],
        )

        self.backup_duration_seconds = Histogram(
            name="sglang:hicache_backup_duration_seconds",
            documentation="Time taken to back up KV cache from GPU to local "
            "host DRAM (L2) in seconds, per merged write op. Covers all D->H "
            "backups regardless of --hicache-write-policy. Distinct from the "
            "host-to-storage (L3) sglang:backuped_tokens_total.",
            labelnames=labels.keys(),
            buckets=bucket_backup_duration,
        )

        self.backup_num_bytes = Counter(
            name="sglang:hicache_backup_bytes_total",
            documentation="Bytes backed up from GPU to local host DRAM (L2), "
            "all pools combined, including draft/sidecar transfers that the "
            "token counter excludes. Each rank reports its own KV shard; sum "
            "ranks for the physical total. A window's byte delta divided by "
            "the same window's hicache_backup_duration_seconds sum is the "
            "bytes-weighted active bandwidth; the plain rate is wall-clock "
            "payload traffic that includes idle time.",
            labelnames=labels.keys(),
        )

        self.load_back_num_bytes = Counter(
            name="sglang:load_back_bytes_total",
            documentation="Bytes loaded back from local host DRAM (L2) to "
            "GPU, all pools combined, including draft/sidecar transfers that "
            "the token counter excludes. Each rank reports its own KV shard; "
            "sum ranks for the physical total. A window's byte delta divided "
            "by the same window's load_back_duration_seconds sum is the "
            "bytes-weighted active bandwidth; the plain rate is wall-clock "
            "payload traffic that includes idle time.",
            labelnames=labels.keys(),
        )

        self.backup_num_tokens = Counter(
            name="sglang:hicache_backup_tokens_total",
            documentation="The number of tokens backed up from GPU to local "
            "host DRAM (L2), by host pool (kv, mamba, each window's, ...). Covers all "
            "D->H backups regardless of --hicache-write-policy. Distinct from "
            "the host-to-storage (L3) sglang:backuped_tokens_total. Every TP "
            "rank reports the same logical count under its own rank labels; "
            "read one rank rather than summing ranks.",
            labelnames=list(labels.keys()) + ["pool"],
        )

        self.hicache_dropped_tokens = Counter(
            name="sglang:hicache_dropped_tokens_total",
            documentation="The number of logical device KV tokens destroyed "
            "without a host backup. The pool label is always kv; reason is "
            "host_pressure for write-back failure, or "
            "write_through_unbacked_eviction when "
            "eager write-through did not complete before eviction.",
            labelnames=list(labels.keys()) + ["reason", "pool"],
        )

    def increment_eviction_num_tokens(self, num_tokens: int) -> None:
        self.eviction_num_tokens.labels(**self.labels).inc(num_tokens)

    def increment_load_back_num_tokens(self, num_tokens: int, pool: str) -> None:
        self.load_back_num_tokens.labels(**self.labels, pool=pool).inc(num_tokens)

    def observe_eviction_duration(self, duration_seconds: float) -> None:
        self.eviction_duration_seconds.labels(**self.labels).observe(duration_seconds)

    def observe_load_back_duration(self, duration_seconds: float) -> None:
        self.load_back_duration_seconds.labels(**self.labels).observe(duration_seconds)

    def increment_backup_num_tokens(self, num_tokens: int, pool: str) -> None:
        self.backup_num_tokens.labels(**self.labels, pool=pool).inc(num_tokens)

    def increment_backup_num_bytes(self, num_bytes: int) -> None:
        self.backup_num_bytes.labels(**self.labels).inc(num_bytes)

    def increment_load_back_num_bytes(self, num_bytes: int) -> None:
        self.load_back_num_bytes.labels(**self.labels).inc(num_bytes)

    def observe_backup_duration(self, duration_seconds: float) -> None:
        self.backup_duration_seconds.labels(**self.labels).observe(duration_seconds)

    def increment_dropped_tokens(self, num_tokens: int, reason: str, pool: str) -> None:
        self.hicache_dropped_tokens.labels(**self.labels, reason=reason, pool=pool).inc(
            num_tokens
        )

    def init_linker_metrics(self) -> None:
        """Create the external cache linker series; only caches with a linker call this."""
        # The cache and its collectors outlive individual linker attachments.
        if getattr(self, "_linker_metrics_initialized", False):
            return
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Gauge as _PromGauge
        from prometheus_client import Histogram as _PromHistogram

        Counter = self._counter_cls or _PromCounter
        Gauge = self._gauge_cls or _PromGauge
        Histogram = self._histogram_cls or _PromHistogram
        labels = self.labels

        self.linker_lookup_tokens = Counter(
            name="sglang:linker_lookup_tokens_total",
            documentation="Device-uncached prefix tokens probed in the external "
            "store, per lookup. A waiting request is probed again on each "
            "scheduling pass that matches it.",
            labelnames=labels.keys(),
        )
        self.linker_hit_tokens = Counter(
            name="sglang:linker_hit_tokens_total",
            documentation="Probed tokens every rank can restore from the external "
            "store, per lookup.",
            labelnames=labels.keys(),
        )
        self.linker_load_tokens = Counter(
            name="sglang:linker_load_tokens_total",
            documentation="External-store KV tokens successfully restored by load "
            "mode: layer_wise counts tokens after all ranks confirm loading "
            "succeeded; prefetch counts tokens successfully published into "
            "the cache. Cancelled and failed loads are excluded.",
            labelnames=list(labels.keys()) + ["mode"],
        )
        for mode in ("layer_wise", "prefetch"):
            self.linker_load_tokens.labels(**labels, mode=mode)
        self.linker_offload_tokens = Counter(
            name="sglang:linker_offload_tokens_total",
            documentation="KV tokens queued for writing to the external store.",
            labelnames=labels.keys(),
        )
        self.linker_failures = Counter(
            name="sglang:linker_failures_total",
            documentation="External store operations that failed, by stage: lookup "
            "(a prefetch lookup raised), load (requests aborted because their "
            "layer-wise load did not land), offload (accepted writes whose "
            "asynchronous completion failed).",
            labelnames=list(labels.keys()) + ["stage"],
        )
        for stage in ("lookup", "load", "offload"):
            self.linker_failures.labels(**labels, stage=stage)
        self.linker_prefetch_requests = Counter(
            name="sglang:linker_prefetch_requests_total",
            documentation="Prefetch-mode reads that ended, by outcome: published "
            "(joined the cache), stopped (the prefetch stop policy ended the wait), "
            "rejected (a rank could not submit the read), released (the request "
            "left the queue or the cache reset), failed (the read did not land).",
            labelnames=list(labels.keys()) + ["outcome"],
        )
        for outcome in ("published", "stopped", "rejected", "released", "failed"):
            self.linker_prefetch_requests.labels(**labels, outcome=outcome)

        # Same coarse boundaries as the backup histogram: downstream metrics
        # gateways with a fixed bucket preset drop series with other boundaries.
        bucket_wait = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        self.linker_forward_wait_seconds = Histogram(
            name="sglang:linker_forward_wait_seconds",
            documentation="Per batch, the time the forward pass blocked on "
            "layer-wise loads that had not landed yet: the load-back cost the "
            "forward actually pays.",
            labelnames=labels.keys(),
            buckets=bucket_wait,
        )
        self.linker_finish_wait_seconds = Histogram(
            name="sglang:linker_finish_wait_seconds",
            documentation="Per batch, the time spent after the forward waiting for "
            "its layer-wise loads to stop writing device memory.",
            labelnames=labels.keys(),
            buckets=bucket_wait,
        )
        self.linker_offload_duration_seconds = Histogram(
            name="sglang:linker_offload_duration_seconds",
            documentation="Time from queuing a write to the external store until "
            "the cache consumes its completion.",
            labelnames=labels.keys(),
            buckets=bucket_wait + [30.0, 60.0],
        )
        self.linker_offloads_in_flight = Gauge(
            name="sglang:linker_offloads_in_flight",
            documentation="Writes to the external store queued and not yet "
            "completed; each pins its tree node until it lands.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self._linker_metrics_initialized = True

    def increment_linker_lookup_tokens(
        self, lookup_tokens: int, hit_tokens: int
    ) -> None:
        self.linker_lookup_tokens.labels(**self.labels).inc(lookup_tokens)
        if hit_tokens > 0:
            self.linker_hit_tokens.labels(**self.labels).inc(hit_tokens)

    def increment_linker_load_tokens(self, num_tokens: int, mode: str) -> None:
        self.linker_load_tokens.labels(**self.labels, mode=mode).inc(num_tokens)

    def increment_linker_offload_tokens(self, num_tokens: int) -> None:
        self.linker_offload_tokens.labels(**self.labels).inc(num_tokens)

    def increment_linker_failures(self, stage: str, count: int = 1) -> None:
        self.linker_failures.labels(**self.labels, stage=stage).inc(count)

    def increment_linker_prefetch_requests(self, outcome: str) -> None:
        self.linker_prefetch_requests.labels(**self.labels, outcome=outcome).inc()

    def observe_linker_load_waits(
        self, forward_wait_seconds: Optional[float], finish_wait_seconds: float
    ) -> None:
        if forward_wait_seconds is not None:
            self.linker_forward_wait_seconds.labels(**self.labels).observe(
                forward_wait_seconds
            )
        self.linker_finish_wait_seconds.labels(**self.labels).observe(
            finish_wait_seconds
        )

    def observe_linker_offload_duration(self, duration_seconds: float) -> None:
        self.linker_offload_duration_seconds.labels(**self.labels).observe(
            duration_seconds
        )

    def set_linker_offloads_in_flight(self, count: int) -> None:
        self.linker_offloads_in_flight.labels(**self.labels).set(count)


class EncoderMetricsCollector(_StatLoggerDIMixin):
    """Metrics collector for the EPD encoder server (--encoder-only)."""

    def __init__(self, labels: Dict[str, str]) -> None:
        # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
        from prometheus_client import Counter as _PromCounter
        from prometheus_client import Gauge as _PromGauge
        from prometheus_client import Histogram as _PromHistogram

        Counter = self._counter_cls or _PromCounter
        Gauge = self._gauge_cls or _PromGauge
        Histogram = self._histogram_cls or _PromHistogram

        self.labels = labels

        self.cache_evictions_total = Counter(
            name="sglang:encoder_cache_evictions_total",
            documentation="Total cache evictions.",
            labelnames=list(labels.keys()) + ["modality"],
        )
        self.cache_size_mb = Gauge(
            name="sglang:encoder_cache_size_mb",
            documentation="Current cache size in MB.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.cache_entries = Gauge(
            name="sglang:encoder_cache_entries",
            documentation="Current number of cache entries.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.cache_hit_tokens_total = Counter(
            name="sglang:encoder_cache_hit_tokens_total",
            documentation="Total tokens served from cache (cache hits).",
            labelnames=list(labels.keys()) + ["modality"],
        )
        self.cache_total_tokens_total = Counter(
            name="sglang:encoder_cache_total_tokens_total",
            documentation="Total tokens processed (hit + miss).",
            labelnames=list(labels.keys()) + ["modality"],
        )
        self.cache_hit_files_total = Counter(
            name="sglang:encoder_cache_hit_files_total",
            documentation="Total files served from cache.",
            labelnames=list(labels.keys()) + ["modality"],
        )
        self.cache_total_files_total = Counter(
            name="sglang:encoder_cache_total_files_total",
            documentation="Total files processed (hit + miss).",
            labelnames=list(labels.keys()) + ["modality"],
        )

        # Total encoder requests by modality and status
        self.requests_total = Counter(
            name="sglang:encoder_requests_total",
            documentation="Total encoder requests by modality and status.",
            labelnames=list(labels.keys()) + ["modality", "status"],
        )

        # Total requests received per DP rank (incremented at receive time, before processing).
        # Use rate(sglang:encoder_requests_received_total[1m]) for per-encoder QPS.
        self.requests_received_total = Counter(
            name="sglang:encoder_requests_received_total",
            documentation="Total requests received by encoder (at receive time), per DP rank.",
            labelnames=list(labels.keys()) + ["modality"],
        )

        # Multimodal items per batch histogram
        self.mm_items_per_batch = Histogram(
            name="sglang:encoder_mm_items_per_batch",
            documentation="Histogram of multimodal items processed per encoder batch.",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                32,
                64,
                128,
            ],
        )

        # Multimodal items per request histogram
        self.mm_items_per_request = Histogram(
            name="sglang:encoder_mm_items_per_request",
            documentation="Histogram of multimodal items per individual encoder request.",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 64],
        )

        # Per-request E2E encoder latency
        self.encoder_request_e2e_latency_seconds = Histogram(
            name="sglang:encoder_request_e2e_latency_seconds",
            documentation="Histogram of per-request end-to-end encoder latency in seconds (queue wait + encode).",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60],
        )

        # --- Latency breakdown histograms ---

        # Queue wait: time spent in scheduler queue before batch processing starts
        self.queue_wait_seconds = Histogram(
            name="sglang:encoder_queue_wait_seconds",
            documentation="Time request spent waiting in scheduler queue.",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10],
        )

        # Preprocess: CPU data loading + processor (image decode, video frame sampling, etc.)
        self.preprocess_seconds = Histogram(
            name="sglang:encoder_preprocess_seconds",
            documentation="Data loading and preprocessing latency.",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30],
        )

        #  Model forward: model forward pass latency
        self.model_forward_seconds = Histogram(
            name="sglang:encoder_model_forward_seconds",
            documentation="GPU model forward pass latency.",
            labelnames=list(labels.keys()) + ["modality"],
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5],
        )

        # Embedding transfer: embedding transfer to prefill node (zmq or mooncake)
        self.transfer_seconds = Histogram(
            name="sglang:encoder_transfer_seconds",
            documentation="Embedding transfer latency to prefill node.",
            labelnames=list(labels.keys()) + ["backend"],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2],
        )

    def _inc_cache_counter(self, counter, modality: str, count: int = 1) -> None:
        counter.labels(**self.labels, modality=modality).inc(count)

    def inc_cache_evictions(self, modality: str = "image", count: int = 1) -> None:
        self._inc_cache_counter(self.cache_evictions_total, modality, count)

    def record_cache_tokens(
        self, hit_tokens: int, total_tokens: int, modality: str = "image"
    ) -> None:
        self._inc_cache_counter(self.cache_total_tokens_total, modality, total_tokens)
        if hit_tokens > 0:
            self._inc_cache_counter(self.cache_hit_tokens_total, modality, hit_tokens)

    def record_cache_files(
        self, hit_files: int, total_files: int, modality: str = "image"
    ) -> None:
        self._inc_cache_counter(self.cache_total_files_total, modality, total_files)
        if hit_files > 0:
            self._inc_cache_counter(self.cache_hit_files_total, modality, hit_files)

    def set_cache_state(self, current_size: int, num_entries: int) -> None:
        self.cache_size_mb.labels(**self.labels).set(current_size / (1024 * 1024))
        self.cache_entries.labels(**self.labels).set(num_entries)

    def observe_queue_wait(
        self, latency_seconds: float, modality: str = "image"
    ) -> None:
        """Record time spent waiting in the scheduler queue."""
        self.queue_wait_seconds.labels(**self.labels, modality=modality).observe(
            latency_seconds
        )

    def observe_preprocess(
        self, latency_seconds: float, modality: str = "image"
    ) -> None:
        """Record data loading and preprocessing latency."""
        self.preprocess_seconds.labels(**self.labels, modality=modality).observe(
            latency_seconds
        )

    def observe_model_forward(
        self, latency_seconds: float, modality: str = "image"
    ) -> None:
        """Record model forward pass latency."""
        self.model_forward_seconds.labels(**self.labels, modality=modality).observe(
            latency_seconds
        )

    def observe_transfer(self, latency_seconds: float, backend: str = "zmq") -> None:
        """Record embedding transfer latency."""
        self.transfer_seconds.labels(**self.labels, backend=backend).observe(
            latency_seconds
        )

    def observe_mm_items_per_batch(self, count: int, modality: str = "image") -> None:
        """Record the number of multimodal items processed in a batch."""
        self.mm_items_per_batch.labels(**self.labels, modality=modality).observe(count)

    def observe_mm_items_per_request(self, count: int, modality: str = "image") -> None:
        """Record the number of multimodal items in a single request."""
        self.mm_items_per_request.labels(**self.labels, modality=modality).observe(
            count
        )

    def inc_requests_total(self, modality: str, status: str) -> None:
        """Increment encoder request counter. status: 'success' | 'error'."""
        self.requests_total.labels(
            **self.labels, modality=modality, status=status
        ).inc()

    def inc_requests_received(self, modality: str = "image") -> None:
        """Increment the received-requests counter at request-arrival time.

        dp_rank is supplied via self.labels (set per process at construction).
        """
        self.requests_received_total.labels(**self.labels, modality=modality).inc()

    def observe_request_e2e_latency(
        self, latency_seconds: float, modality: str = "image"
    ) -> None:
        """Record per-request end-to-end encoder latency in seconds."""
        self.encoder_request_e2e_latency_seconds.labels(
            **self.labels, modality=modality
        ).observe(latency_seconds)


def get_histogram_conf_from_env(env_var_name: str) -> Optional[List[float]]:
    """
    Get the histogram configuration from the environment variable.
    env value should be like "0.1,0.2,0.5,1,2"
    """
    if env_var_name not in os.environ:
        return None
    # if the env var is not set or empty, return None
    env_var_value = os.environ[env_var_name]
    if not env_var_value:
        return None
    return [float(x) for x in env_var_value.split(",")]
