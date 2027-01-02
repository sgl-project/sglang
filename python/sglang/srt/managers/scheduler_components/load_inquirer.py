from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    IntakeCounter,
    LoadSnapshot,
    LoRAMetrics,
    MemoryMetrics,
    PrefetchLoadStats,
    QueueMetrics,
    SpeculativeMetrics,
)
from sglang.srt.managers.scheduler_components.memory_usage import (
    combine_graph_memory_usage,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.common import prefill_load_tokens
from sglang.srt.runtime_context import get_lora, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler_components.pool_stats_observer import (
        SchedulerPoolStatsObserver,
    )
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
    from sglang.srt.observability.metrics_collector import StorageMetricsCollector
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


logger = logging.getLogger(__name__)


# What an inquirer wired to no receiver reports: nothing.
_NOTHING_RECEIVED = IntakeCounter()


def _estimated_output_tokens(req) -> int:
    # Whole generation, decoded tokens included, not just what's left -- matches
    # what the DP controller already charged the rank at dispatch.
    return min(
        max(0, req.sampling_params.max_new_tokens),
        envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get(),
    )


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerLoadInquirer:
    max_total_num_tokens: int
    get_max_running_requests: Callable[[], int]
    pool_stats_observer: SchedulerPoolStatsObserver
    tp_worker: BaseTpWorker
    spec_worker: BaseSpecWorker | None = None
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    spec_algorithm: SpeculativeAlgorithm
    get_running_batch: Callable
    get_waiting_queue: Callable
    waiting_queue_prefix_matched: Callable
    get_recent_cache_hit_rate: Callable
    get_stats: Callable
    get_chunked_req: Callable
    get_request_lists: Callable
    get_disagg_decode_prealloc_queue: Callable
    get_disagg_prefill_bootstrap_queue: Callable
    get_spec_total_num_accept_tokens: Callable
    get_spec_total_num_forward_ct: Callable
    get_total_prefill_uncached_tokens: Callable
    get_total_prefill_busy_us: Callable
    get_decode_moment_totals: Callable
    get_total_prefill_steps: Callable[[], int] | None = None
    get_total_prefill_attention_pairs: Callable[[], int] | None = None
    # The gang's decode moments; None except on attention-DP rank 0.
    get_decode_moment_gang_totals: Callable[[], list[float] | None] | None = None
    get_waiting_storage_span: (
        Callable[[CacheRequestHandle], tuple[int, int] | None] | None
    ) = None
    # The requests taken in from the frontend (``SchedulerRequestReceiver``).
    get_received: Callable[[], IntakeCounter] | None = None
    get_storage_metrics_collector: (
        Callable[[], StorageMetricsCollector | None] | None
    ) = None
    get_gpu_cache_eviction_age_s: Callable[[], float | None] | None = None
    get_prefetch_load_stats: Callable[[], PrefetchLoadStats] | None = None

    def _get_num_pending_tokens(self, chunk_deduct: int = 0) -> int:
        """Get the total number of tokens pending prefill.

        This includes tokens from waiting queue requests plus remaining tokens
        from the currently chunked request.

        Args:
            chunk_deduct: extra tokens to subtract from the chunked request's
                remaining count. At batch-scheduling time the current chunk
                has been planned but ``prefix_len`` does not yet include it,
                so callers pass ``extend_input_len`` here. At load-reporting
                time ``prefix_len`` is already up-to-date, so the default
                0 is correct.
        """
        num_pending_tokens = sum(req.seqlen for req in self.get_waiting_queue())
        if self.get_chunked_req() is not None:
            req = self.get_chunked_req()
            num_pending_tokens += req.seqlen - req.prefix_len - chunk_deduct
        return num_pending_tokens

    def get_input_token_load(self) -> int:
        """Estimate input tokens waiting for prefill compute."""
        mode = current_disaggregation_mode()
        if mode == DisaggregationMode.DECODE:
            return 0
        waiting_queue_prefix_matched = self.waiting_queue_prefix_matched()
        cache_miss_rate = 1.0 - self.get_recent_cache_hit_rate()
        num_tokens = 0
        for req in self.get_waiting_queue():
            if waiting_queue_prefix_matched:
                span = None
                if self.get_waiting_storage_span is not None:
                    span = self.get_waiting_storage_span(req.cache_request_handle)
                uncached = prefill_load_tokens(
                    req.seqlen, req.num_matched_prefix_tokens, span
                )
            else:
                # The historical hit rate already includes admitted storage hits.
                uncached = int(req.seqlen * cache_miss_rate)
            num_tokens += uncached
        if mode == DisaggregationMode.PREFILL:
            for req in self.get_request_lists()[ListKind.PD_BOOTSTRAP]:
                span = (
                    self.get_waiting_storage_span(req.cache_request_handle)
                    if self.get_waiting_storage_span is not None
                    else None
                )
                if span is not None or req.num_matched_prefix_tokens > 0:
                    uncached = prefill_load_tokens(
                        req.seqlen, req.num_matched_prefix_tokens, span
                    )
                else:
                    # Bootstrap requests are not prefix-matched until moved to
                    # waiting_queue unless storage/linker prefetch ran; estimate
                    # uncached tokens via recent miss rate instead of full seqlen.
                    uncached = int(req.seqlen * cache_miss_rate)
                num_tokens += uncached
        cr = self.get_chunked_req()
        if cr is not None:
            num_tokens += max(0, cr.seqlen - cr.prefix_len)
        return num_tokens

    def get_output_token_load(self) -> int:
        """Estimate total decode tokens for admitted and queued requests.

        Every request here has already been through
        ``Scheduler.init_req_max_new_tokens``, so ``max_new_tokens`` is a
        concrete int rather than the ``None`` the API layer may hand over.
        """
        num_tokens = 0
        for req in self.get_running_batch().reqs:
            num_tokens += _estimated_output_tokens(req)
        for req in self.get_waiting_queue():
            num_tokens += _estimated_output_tokens(req)
        cr = self.get_chunked_req()
        if cr is not None:
            # The chunked req is held out of the running batch while it prefills
            # (see ``chunked_req_to_exclude``), so it is not double counted.
            num_tokens += _estimated_output_tokens(cr)
        return num_tokens

    def get_loads(self) -> LoadSnapshot:
        """Build the per-DP-rank load snapshot for DP balancing and /v1/loads."""
        stats = self.get_stats()
        num_running_reqs = len(self.get_running_batch().reqs)
        input_token_load = self.get_input_token_load()

        lists = self.get_request_lists()
        waiting_queues = [self.get_waiting_queue()]
        pending_token_queues = [self.get_waiting_queue()]
        awaiting_kv_tokens = 0
        mode = current_disaggregation_mode()
        if mode == DisaggregationMode.PREFILL:
            prefill_bootstrap_queue = lists[ListKind.PD_BOOTSTRAP]
            waiting_queues.append(prefill_bootstrap_queue)
            pending_token_queues.append(prefill_bootstrap_queue)
        elif mode == DisaggregationMode.DECODE:
            decode_prealloc_queue = lists[ListKind.PD_PREALLOC]
            decode_transfer_queue = lists[ListKind.PD_RECEIVING]
            decode_retracted_queue = lists[ListKind.PD_RETRACTED]
            waiting_queues.append(decode_prealloc_queue)
            waiting_queues.append(decode_transfer_queue)
            waiting_queues.append(decode_retracted_queue)
            # In disaggregated decode, transfer-queue requests and transferred
            # waiting-queue requests have already pre-allocated decode-side KV
            # slots, so they are already included in num_used_tokens.
            pending_token_queues = [decode_prealloc_queue, decode_retracted_queue]
            # KV not yet arrived from the prefill side.
            awaiting_kv_tokens = sum(
                req.seqlen
                for queue in (decode_prealloc_queue, decode_transfer_queue)
                for req in queue
            )

        num_waiting_reqs = sum(len(queue) for queue in waiting_queues)
        num_used_tokens, kv_token_usage = (
            self.pool_stats_observer.get_pool_stats().get_kv_token_stats()
        )
        num_total_tokens = num_used_tokens + sum(
            req.seqlen for queue in pending_token_queues for req in queue
        )
        # A chunked request is in no queue, so count the part of its prompt not yet
        # in num_used_tokens; prefix_len lags the chunk just run until the next pass.
        chunked_req = self.get_chunked_req()
        if chunked_req is not None:
            held = max(chunked_req.prefix_len, chunked_req.kv.kv_allocated_len)
            num_total_tokens += max(0, chunked_req.seqlen - held)
        num_active_tokens = max(0, num_total_tokens - awaiting_kv_tokens)

        memory = None
        try:
            graph_memory_usage = combine_graph_memory_usage(
                self.tp_worker.graph_memory_usage,
                (
                    None
                    if self.spec_worker is None
                    else self.spec_worker.graph_memory_usage
                ),
            )
            memory = MemoryMetrics(
                weight_gb=round(self.tp_worker.model_runner.weight_load_mem_usage, 3),
                kv_cache_gb=round(
                    self.token_to_kv_pool_allocator.get_kvcache().mem_usage, 3
                ),
                graph_gb=round(sum(graph_memory_usage.values()), 3),
                token_capacity=int(self.max_total_num_tokens),
            )
        except (AttributeError, TypeError) as e:
            logger.debug(f"Memory metrics not available: {e}")

        speculative = None
        if (
            not self.spec_algorithm.is_none()
            and self.get_spec_total_num_forward_ct() > 0
        ):
            speculative = SpeculativeMetrics(
                accept_length=(
                    self.get_spec_total_num_accept_tokens()
                    / self.get_spec_total_num_forward_ct()
                ),
                accept_rate=stats.spec_accept_rate,
            )

        lora = None
        if get_lora().enable_lora:
            lora = LoRAMetrics(
                slots_used=stats.lora_pool_slots_used,
                slots_total=stats.lora_pool_slots_total,
                utilization=stats.lora_pool_utilization,
            )

        mode_str = "null"
        prefill_bootstrap = prefill_inflight = prefill_bootstrap_reserved = 0
        decode_prealloc = decode_transfer = decode_retracted = 0
        decode_prealloc_ready = 0
        num_prealloc_ready_tokens = 0
        decode_host_pool_blocked = decode_host_staged_landed = 0
        mode = current_disaggregation_mode()
        if mode == DisaggregationMode.PREFILL:
            mode_str = "prefill"
            prefill_bootstrap = len(lists[ListKind.PD_BOOTSTRAP]) + len(
                lists[ListKind.PD_ROOM_WAITERS]
            )
            prefill_inflight = len(lists[ListKind.PD_SENDING])
            prefill_bootstrap_reserved = (
                self.get_disagg_prefill_bootstrap_queue().num_reserved_reqs
            )
        elif mode == DisaggregationMode.DECODE:
            mode_str = "decode"
            decode_prealloc = len(lists[ListKind.PD_PREALLOC])
            decode_transfer = len(lists[ListKind.PD_RECEIVING])
            decode_retracted = len(lists[ListKind.PD_RETRACTED])
            prealloc_queue = self.get_disagg_decode_prealloc_queue()
            ready_reqs = [
                decode_req.req
                for decode_req in prealloc_queue.queue.items()
                if decode_req.waiting_for_input
            ]
            decode_prealloc_ready = len(ready_reqs)
            num_prealloc_ready_tokens = sum(req.seqlen for req in ready_reqs)
            decode_host_pool_blocked = int(
                prealloc_queue.host_pool_blocked and decode_prealloc_ready > 0
            )
            decode_host_staged_landed = (
                prealloc_queue.transfer_queue.num_host_staged_landed
            )
        disaggregation = DisaggregationMetrics(
            mode=mode_str,
            prefill_bootstrap_queue_reqs=prefill_bootstrap,
            prefill_inflight_queue_reqs=prefill_inflight,
            decode_prealloc_queue_reqs=decode_prealloc,
            decode_transfer_queue_reqs=decode_transfer,
            decode_retracted_queue_reqs=decode_retracted,
            kv_transfer_speed_gb_s=stats.kv_transfer_speed_gb_s,
            kv_transfer_latency_ms=stats.kv_transfer_latency_ms,
            decode_host_pool_blocked=decode_host_pool_blocked,
            decode_host_staged_landed_reqs=decode_host_staged_landed,
            prefill_bootstrap_reserved_reqs=prefill_bootstrap_reserved,
        )

        queues = QueueMetrics(
            waiting=len(self.get_waiting_queue()),
            grammar=stats.num_grammar_queue_reqs,
            paused=stats.num_paused_reqs,
            retracted=stats.num_retracted_reqs,
            prealloc_ready=decode_prealloc_ready,
        )

        totals = self.get_decode_moment_totals()
        decode_moments = list(totals) if totals[0] > 0 else None
        gang = (
            self.get_decode_moment_gang_totals()
            if self.get_decode_moment_gang_totals is not None
            else None
        )
        decode_moments_gang = list(gang) if gang is not None and gang[0] > 0 else None
        received = (
            self.get_received() if self.get_received is not None else _NOTHING_RECEIVED
        )

        storage_hit_tokens = storage_unfulfilled_tokens = None
        backuped_tokens = backup_dropped_tokens = None
        storage = (
            self.get_storage_metrics_collector()
            if self.get_storage_metrics_collector is not None
            else None
        )
        if storage is not None:
            storage_hit_tokens = storage.total_storage_prefetch_hit_tokens
            storage_unfulfilled_tokens = dict(
                storage.total_storage_prefetch_unfulfilled_tokens
            )
            backuped_tokens = storage.total_backuped_tokens
            backup_dropped_tokens = storage.total_backup_dropped_tokens

        pf = (
            self.get_prefetch_load_stats()
            if self.get_prefetch_load_stats is not None
            else PrefetchLoadStats()
        )

        return LoadSnapshot(
            dp_rank=int(get_parallel().dp_rank)
            if get_parallel().dp_rank is not None
            else 0,
            timestamp=time.time(),
            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
            num_waiting_uncached_tokens=input_token_load,
            input_token_load=input_token_load,
            output_token_load=self.get_output_token_load(),
            num_used_tokens=num_used_tokens,
            num_total_tokens=num_total_tokens,
            num_active_tokens=num_active_tokens,
            num_prealloc_ready_tokens=num_prealloc_ready_tokens,
            max_total_num_tokens=self.max_total_num_tokens,
            max_running_requests=self.get_max_running_requests(),
            token_usage=round(kv_token_usage, 4),
            gen_throughput=round(stats.gen_throughput, 2),
            cache_hit_rate=round(stats.cache_hit_rate, 4),
            # Unrounded: the frontend scales unreceived tokens by it, as
            # get_input_token_load scales waiting ones.
            recent_cache_hit_rate=self.get_recent_cache_hit_rate(),
            utilization=round(stats.utilization, 4),
            memory=memory,
            speculative=speculative,
            lora=lora,
            disaggregation=disaggregation,
            queues=queues,
            total_prefill_uncached_tokens=self.get_total_prefill_uncached_tokens(),
            total_prefill_attention_pairs=self.get_total_prefill_attention_pairs()
            if self.get_total_prefill_attention_pairs
            else 0,
            total_prefill_busy_us=self.get_total_prefill_busy_us(),
            total_received_reqs=received.reqs,
            total_received_tokens=received.tokens,
            total_storage_prefetch_hit_tokens=storage_hit_tokens,
            total_storage_prefetch_unfulfilled_tokens=storage_unfulfilled_tokens,
            total_backuped_tokens=backuped_tokens,
            total_backup_dropped_tokens=backup_dropped_tokens,
            gpu_cache_eviction_age_s=(
                self.get_gpu_cache_eviction_age_s()
                if self.get_gpu_cache_eviction_age_s is not None
                else None
            ),
            total_prefill_steps=self.get_total_prefill_steps()
            if self.get_total_prefill_steps
            else 0,
            num_waiting_prefetch_tokens=pf.num_waiting_prefetch_tokens,
            total_prefetch_tokens=pf.total_prefetch_tokens,
            total_prefetch_busy_us=pf.total_prefetch_busy_us,
            total_prefetch_reqs=pf.total_prefetch_reqs,
            decode_moments=decode_moments,
            decode_moments_gang=decode_moments_gang,
        )
