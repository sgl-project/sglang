from __future__ import annotations

import dataclasses
import logging
import math
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

import msgspec

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import EPLB_BALANCEDNESS_WINDOW_SIZES
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.forward_pass_metrics import (
    ScheduledRequestMetrics,
    WelfordAccumulator,
    wrap_forward_with_fpm,
)
from sglang.srt.observability.metrics_collector import (
    DPCooperationInfo,
    QueueCount,
    SchedulerMetricsCollector,
    SchedulerMetricsCollectorContext,
    SchedulerStats,
    compute_routing_key_stats,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SchedulerStageMetricsRecorder,
)
from sglang.srt.runtime_context import (
    exports_expert_balancedness_to_prometheus,
    get_context,
    get_disagg,
    get_observability,
    get_parallel,
    get_spec,
    logs_expert_balancedness_to_server_log,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.device_timer import DeviceTimer
from sglang.srt.utils.scheduler_status_logger import SchedulerStatusLogger

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
    from sglang.srt.managers.utils import EmbeddingBatchResult


logger = logging.getLogger(__name__)


RECORD_STEP_TIME = envs.SGLANG_RECORD_STEP_TIME.get()
LOG_FORWARD_ITERS = envs.SGLANG_LOG_FORWARD_ITERS.get()
_SPEC_DECODE_SNAPSHOT_ALGORITHMS = (
    SpeculativeAlgorithm.EAGLE,
    SpeculativeAlgorithm.EAGLE3,
    SpeculativeAlgorithm.DFLASH,
    SpeculativeAlgorithm.DSPARK,
    SpeculativeAlgorithm.STANDALONE,
)
ENABLE_METRICS_DEVICE_TIMER = envs.SGLANG_ENABLE_METRICS_DEVICE_TIMER.get()
CACHE_HIT_RATE_WINDOW_SECONDS = envs.SGLANG_CACHE_HIT_RATE_WINDOW_SECONDS.get()
# gen_throughput is computed only on decode-stats ticks; when decode is starved
# (e.g. long chunked-prefill stretches) the last window's value would otherwise
# be re-exported indefinitely. 30s is far above any healthy decode-stats gap,
# so past it the true recent decode throughput is ~0.
GEN_THROUGHPUT_STALENESS_SECONDS = 30.0
# Update scheduler time counters every 1 second.
_SCHEDULER_TIME_ACCOUNTING_INTERVAL_NS = 1_000_000_000


class _CacheHitRateWindow:
    def __init__(self) -> None:
        self.samples = deque()
        self.hit_tokens = 0
        self.total_tokens = 0

    def add(self, hit_tokens: int, total_tokens: int, now: float) -> float:
        if total_tokens > 0:
            self.samples.append((now, hit_tokens, total_tokens))
            self.hit_tokens += hit_tokens
            self.total_tokens += total_tokens

        cutoff = now - CACHE_HIT_RATE_WINDOW_SECONDS
        while self.samples and self.samples[0][0] <= cutoff:
            _, expired_hit_tokens, expired_total_tokens = self.samples.popleft()
            self.hit_tokens -= expired_hit_tokens
            self.total_tokens -= expired_total_tokens

        return self.hit_tokens / self.total_tokens if self.total_tokens > 0 else 0.0


def _decode_total_seq_lens(batch: ScheduleBatch) -> int:
    """Sync-free sum of seq_lens for decode metrics."""
    if batch.seq_lens_cpu is not None:
        return int(batch.seq_lens_cpu.sum().item())
    return sum(req.seqlen for req in batch.reqs)


def _prefill_attention_pairs(batch: ScheduleBatch) -> int:
    """Causal query-key pairs: each chunk against its cached prefix, plus
    the causal pairs within the chunk itself."""
    return sum(
        extend_len * prefix_len + extend_len * (extend_len + 1) // 2
        for prefix_len, extend_len in zip(
            batch.prefix_lens, batch.extend_lens, strict=True
        )
    )


@dataclasses.dataclass
class PrefillStats:
    """Stats for logging prefill batch metrics."""

    log_input_tokens: int
    log_hit_tokens: int
    new_token_ratio: float
    num_running_reqs: QueueCount
    num_new_seqs: int  # len(can_run_list)
    reprocessed_log_input_tokens: int = 0
    reprocessed_log_hit_tokens: int = 0
    log_device_hit_tokens: int = 0
    log_host_hit_tokens: int = 0
    log_storage_hit_tokens: int = 0
    num_pending_tokens: int = 0
    log_replay_tokens: int = 0
    # Unfinished running requests. Unless mixed chunk merges them into this
    # batch, they wait for its prefill step; finished ones are only filtered
    # out before the next decode, so num_running_reqs can overcount them.
    # Under overlap, requests that finish on the decode step still in flight
    # are not marked yet and count once.
    num_waiting_decode_reqs: int = 0

    @classmethod
    def from_adder(
        cls,
        adder: PrefillAdder,
        running_reqs: List[Req],
        enable_priority_scheduling: bool = False,
        num_pending_tokens: int = 0,
    ):
        return cls(
            log_input_tokens=adder.log_input_tokens,
            log_replay_tokens=adder.log_replay_tokens,
            log_hit_tokens=adder.log_hit_tokens,
            reprocessed_log_input_tokens=adder.reprocessed_log_input_tokens,
            reprocessed_log_hit_tokens=adder.reprocessed_log_hit_tokens,
            log_device_hit_tokens=adder.log_device_hit_tokens,
            log_host_hit_tokens=adder.log_host_hit_tokens,
            log_storage_hit_tokens=adder.log_storage_hit_tokens,
            new_token_ratio=adder.new_token_ratio,
            num_running_reqs=QueueCount.from_reqs(
                running_reqs, enable_priority_scheduling
            ),
            num_new_seqs=len(adder.can_run_list),
            num_pending_tokens=num_pending_tokens,
            num_waiting_decode_reqs=sum(
                1 for req in running_reqs if not req.finished()
            ),
        )


@dataclass(slots=True)
class _SchedulerTimeAccountingSnapshot:
    start_ns: int
    last_sample_ns: int
    start_process_cpu_ns: int
    accumulate_idle_ns: int
    # Whether the last sample was idle (for example, no work on the engine).
    is_idle: bool

    @classmethod
    def init(
        cls, now_ns: int, now_process_cpu_ns: int, is_idle: bool
    ) -> _SchedulerTimeAccountingSnapshot:
        return cls(
            start_ns=now_ns,
            last_sample_ns=now_ns,
            start_process_cpu_ns=now_process_cpu_ns,
            accumulate_idle_ns=0,
            is_idle=is_idle,
        )

    def sample(self, now_ns: int, is_idle: bool) -> None:
        if self.is_idle:
            self.accumulate_idle_ns += now_ns - self.last_sample_ns
        self.last_sample_ns = now_ns
        self.is_idle = is_idle

    def should_record(self, now_ns: int) -> bool:
        return now_ns - self.start_ns >= _SCHEDULER_TIME_ACCOUNTING_INTERVAL_NS

    def reset(self, now_ns: int, now_process_cpu_ns: int, is_idle: bool) -> None:
        self.start_ns = now_ns
        self.last_sample_ns = now_ns
        self.start_process_cpu_ns = now_process_cpu_ns
        self.accumulate_idle_ns = 0
        self.is_idle = is_idle


class _ForwardOccupancyLogWindow(msgspec.Struct):
    start_ns: int
    gpu_seconds: float = 0.0
    idle_ns: int = 0
    batch_count: int = 0

    def reset(self, now_ns: int) -> None:
        self.start_ns = now_ns
        self.gpu_seconds = 0.0
        self.idle_ns = 0
        self.batch_count = 0

    def log_string(self, now_ns: int, ongoing_idle_ns: int = 0) -> str:
        wall_ns = now_ns - self.start_ns
        if wall_ns > 0:
            # Both denominators include the entire window, including idle gaps.
            gpu_ns = self.gpu_seconds * 1e9
            idle_ns = self.idle_ns + ongoing_idle_ns
            fwd_occupancy = min(gpu_ns / wall_ns * 100, 100.0)
            fwd_idle_occupancy = min((gpu_ns + idle_ns) / wall_ns * 100, 100.0)
        else:
            fwd_occupancy = 0.0
            fwd_idle_occupancy = 0.0
        return (
            f"fwd occupancy: {fwd_occupancy:.2f}%"
            f", fwd+idle occupancy: {fwd_idle_occupancy:.2f}%"
        )


def _is_forward_pass_metrics_rank() -> bool:
    """Attention TP and CP rank 0 on the final PP stage: one sample per batch.

    The TP, CP and PP ranks of an attention DP group all run the same batch.
    Shared by the FPM publisher and the Prometheus forward-pass series so the
    two cannot drift onto different ranks.
    """
    parallel = get_parallel()
    return (
        parallel.attn_tp_rank == 0
        and parallel.attn_cp_rank == 0
        and parallel.pp_rank == parallel.pp_size - 1
    )


def _forward_pass_composition(batch: ScheduleBatch) -> Tuple[int, int]:
    """Scheduled prefill tokens and decode requests of one forward pass.

    Constant time, and independent of `seq_lens_cpu`, which spec-v2 overlap
    may leave as None.
    """
    mode = batch.forward_mode
    if mode.is_decode():
        return 0, len(batch.reqs)
    if not mode.is_extend():
        return 0, 0
    stats = batch.prefill_stats
    prefill_tokens = stats.log_input_tokens if stats is not None else 0
    # Set on mixed batches, and on decode batches that DP attention runs as
    # 1-token extends (those have no prefill_stats).
    return prefill_tokens, len(batch.decoding_reqs or [])


def _forward_pass_phase(prefill_tokens: int, decode_reqs: int) -> str:
    """Label the scheduling composition of one forward pass."""
    if prefill_tokens > 0 and decode_reqs > 0:
        return "mixed"
    if prefill_tokens > 0:
        return "prefill_only"
    if decode_reqs > 0:
        return "decode_only"
    return "other"


@dataclass(kw_only=True)
class SchedulerMetricsReporter:
    scheduler: Scheduler
    metrics_collector_context: SchedulerMetricsCollectorContext
    metrics_collector: Optional[SchedulerMetricsCollector]
    num_retracted_reqs: int = 0
    num_paused_reqs: int = 0

    def __post_init__(self) -> None:
        self.enable_metrics = self.metrics_collector_context.enable_metrics
        self.is_stats_logging_rank = (
            self.metrics_collector_context.is_stats_logging_rank
        )
        self.current_scheduler_metrics_enabled = (
            self.metrics_collector_context.current_scheduler_metrics_enabled
        )
        # Without the rank condition every PP stage and CP rank exports its own
        # sample of the same batch under the same series, and queries that
        # aggregate over those labels blend them and inflate the sample count.
        self.forward_pass_metrics_enabled = (
            self.current_scheduler_metrics_enabled and _is_forward_pass_metrics_rank()
        )
        parallel = get_parallel()
        # The max/mean token ratio is engine-wide; one scheduler reports it.
        self.reports_dp_token_imbalance_ratio = (
            parallel.attn_dp_rank == 0
            and parallel.attn_tp_rank == 0
            and parallel.attn_cp_rank == 0
        )
        self._init_metrics()
        self._install_device_timer_on_runners()
        # Keep log history after the existing async result copy so reporting does
        # not synchronize the model stream once per generated token.
        self._eplb_balancedness_history = [
            deque(maxlen=window_size) for window_size in EPLB_BALANCEDNESS_WINDOW_SIZES
        ]
        self.cache_hit_rate_window = _CacheHitRateWindow()
        # Windowed rate for waiting-queue load estimation only; the exported
        # cache_hit_rate stats keep their per-report semantics.
        self.recent_cache_hit_rate = 0.0

    def _current_gen_throughput(self, now: float) -> float:
        """last_gen_throughput, decayed to 0 once decode-stats stop arriving.

        Mirrors the pause-path zeroing in Scheduler.pause_generation: a stale
        decode window must not keep exporting its throughput forever.
        """
        if now - self.last_decode_stats_tic > GEN_THROUGHPUT_STALENESS_SECONDS:
            self.last_gen_throughput = 0.0
        return self.last_gen_throughput

    def _init_metrics(self):
        # Basic stats
        self.forward_ct_decode = 0
        self.num_generated_tokens = 0
        self.last_decode_stats_tic = time.perf_counter()
        self.last_prefill_stats_tic = time.perf_counter()
        self.last_gen_throughput: float = 0.0
        self.last_input_throughput: float = 0.0
        self.step_time_dict = defaultdict(list)  # Dict[batch size -> step time]
        self.stats = SchedulerStats()
        self._graph_backend_label = {
            "cpu": "cpu graph",
            "npu": "npu graph",
            "musa": "musa graph",
        }.get(getattr(self.scheduler, "device", ""), "cuda graph")

        # Cumulative spec-decoding counters (reset every decode_log_interval).
        # `*_accept_tokens` includes accepted drafts and non-draft output tokens;
        # `*_correct_drafts` counts accepted draft proposals only.
        self.spec_num_accept_tokens = 0  # per-log-interval
        self.spec_num_correct_drafts = 0
        self.spec_num_forward_ct = 0
        self.spec_total_num_accept_tokens = 0  # lifetime
        self.spec_total_num_forward_ct = 0
        self.spec_num_block_accept_tokens = 0
        self.spec_num_cap_tokens = 0

        # For PD disaggregation
        self.kv_transfer_speed_gb_s: float = 0.0
        self.kv_transfer_latency_ms: float = 0.0

        self.enable_mfu_metrics = False
        self.decode_log_interval = get_observability().decode_log_interval

        if self.enable_metrics:
            self.enable_mfu_metrics = get_observability().enable_mfu_metrics
            if self.enable_mfu_metrics:
                self._init_estimated_perf_constants()
                self._mfu_log_flops = 0.0
                self._mfu_log_read_bytes = 0.0
                self._mfu_log_write_bytes = 0.0

        self.fwd_occupancy = float("nan")
        self._scheduler_time_accounting: Optional[_SchedulerTimeAccountingSnapshot] = (
            None
        )
        self.forward_pass_device_timer: Optional[DeviceTimer] = None
        self._forward_occupancy_log_window: Optional[_ForwardOccupancyLogWindow] = None

        if ENABLE_METRICS_DEVICE_TIMER:
            self._device_timer_window_batch_count = 0
            self._device_timer_window_gpu_time = 0.0
            self._device_timer_window_start = None
            # Keep wall-time log accounting separate from the existing gauge.
            self._forward_occupancy_log_window = _ForwardOccupancyLogWindow(
                start_ns=time.monotonic_ns()
            )

            def _wrap_execution_reporter(**kwargs):
                self._device_timer_window_gpu_time += kwargs["t"]
                self._forward_occupancy_log_window.gpu_seconds += kwargs["t"]
                if self.enable_metrics:
                    self.metrics_collector.increment_forward_execution_seconds(**kwargs)

            self.forward_pass_device_timer = DeviceTimer(
                reporter=_wrap_execution_reporter,
            )
        self.scheduler_stage_metrics = SchedulerStageMetricsRecorder(
            enabled=self.enable_metrics,
            query_forward_active=(
                self.forward_pass_device_timer.is_active
                if self.enable_metrics
                and self.forward_pass_device_timer is not None
                and self.scheduler.device == "cuda"
                else None
            ),
        )

        self._init_fpm()
        self._init_forward_pass_prometheus_timing()

        self.scheduler_status_logger = SchedulerStatusLogger.maybe_create(
            enable_metrics=self.enable_metrics
        )

    def _install_device_timer_on_runners(self):
        if self.forward_pass_device_timer is None:
            return
        timer = self.forward_pass_device_timer
        self.scheduler.tp_worker.model_runner.device_timer = timer
        if self.scheduler.draft_worker is not None:
            dw = getattr(self.scheduler.draft_worker, "draft_worker", None)
            if dw is not None:
                if hasattr(dw, "draft_runner"):
                    dw.draft_runner.device_timer = timer
                for r in getattr(dw, "draft_runner_list", []):
                    r.device_timer = timer

    def _init_fpm(self):
        """Initialize Forward Pass Metrics (FPM) publisher if configured."""
        self.scheduler.enable_fpm = False
        if (
            get_observability().enable_forward_pass_metrics
            and _is_forward_pass_metrics_rank()
        ):
            from sglang.srt.observability.forward_pass_metrics import (
                _FpmPublisherThread,
            )

            self.scheduler._fpm_dp_rank = (
                get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
            )
            self.scheduler._fpm_worker_id = (
                get_observability().forward_pass_metrics_worker_id
            )
            base_endpoint = get_observability().forward_pass_metrics_ipc_name
            if base_endpoint is None:
                ipc_path = tempfile.NamedTemporaryFile(delete=False).name
                base_endpoint = f"ipc://{ipc_path}"
                get_context().override(
                    "metrics_reporter.ipc_endpoint",
                    forward_pass_metrics_ipc_name=base_endpoint,
                )
            endpoint = f"{base_endpoint}.{self.scheduler._fpm_dp_rank}"
            self.scheduler._fpm_publisher = _FpmPublisherThread(
                endpoint,
                worker_id=self.scheduler._fpm_worker_id,
                dp_rank=self.scheduler._fpm_dp_rank,
            )
            if self.forward_pass_device_timer is None:
                self.forward_pass_device_timer = DeviceTimer()
            self.scheduler.enable_fpm = True
            self.scheduler.run_batch = wrap_forward_with_fpm(
                self.scheduler.run_batch, self.forward_pass_device_timer
            )
            logger.info(
                "FPM: ZMQ PUB bound on %s (dp_rank=%d)",
                endpoint,
                self.scheduler._fpm_dp_rank,
            )

    def _init_forward_pass_prometheus_timing(self):
        """Subscribe the Prometheus forward-pass series to the device timer.

        The device timer brackets the model forward itself, so it is the only
        source here whose interval is bounded by the batch's own forward. A
        monotonic clock read from the scheduler loop cannot be: on the steady
        state overlap path the loop selects and launches batch n+1 before it
        processes n's result, so any wall interval ending at result processing
        carries n+1's scheduling and launch work.

        Completed segments are kept with their start ordinal and claimed by the
        batch whose `run_batch` launched them, not drained in bulk: under
        overlap n+1's forward can already have finished when n's result is
        processed, and a bulk drain would charge it to n.

        Must run after `_init_fpm`, which installs the timer when FPM is on but
        the metrics device timer env flag is not.
        """
        self._forward_pass_device_segments: deque = deque()
        self._forward_pass_num_reported = 0
        self._forward_pass_uses_device_timer = False
        if not self.forward_pass_metrics_enabled:
            return
        if self.forward_pass_device_timer is None:
            return

        def _forward_pass_prometheus_reporter(t, **_kwargs):
            # The timer reports segments in start order, so the call count is
            # the segment's ordinal.
            self._forward_pass_device_segments.append(
                (self._forward_pass_num_reported, t)
            )
            self._forward_pass_num_reported += 1

        self.forward_pass_device_timer.add_reporter(_forward_pass_prometheus_reporter)
        self._forward_pass_uses_device_timer = True

    def forward_timer_ordinal(self) -> Optional[int]:
        """Ordinal of the next device-timed forward segment, or None if untimed."""
        if not self._forward_pass_uses_device_timer:
            return None
        return self.forward_pass_device_timer.num_started

    def stamp_forward_timer_span(
        self, batch: ScheduleBatch, begin: Optional[int]
    ) -> None:
        """Record the device-timer segments `run_batch` launched for `batch`."""
        if begin is not None:
            batch.forward_timer_span = (
                begin,
                self.forward_pass_device_timer.num_started,
            )

    def _take_forward_pass_device_time(self, batch: ScheduleBatch) -> Optional[float]:
        """Return the device time of this batch's own forward segments.

        Segments launched after this batch stay queued for the batch that owns
        them; unclaimed earlier ones are dropped. Returns None unless every
        segment in the batch's span has completed, so a partial or borrowed
        interval is never exported. Never waits on the device.
        """
        if not self._forward_pass_uses_device_timer:
            return None
        self.forward_pass_device_timer._report()
        span = batch.forward_timer_span
        if span is None:
            return None
        begin, end = span
        segments = self._forward_pass_device_segments
        claimed = 0
        elapsed = 0.0
        while segments and segments[0][0] < end:
            ordinal, seconds = segments.popleft()
            if ordinal >= begin:
                claimed += 1
                elapsed += seconds
        if claimed == 0 or claimed != end - begin:
            return None
        return elapsed

    def snapshot_spec_decode_metrics(self, batch, result):
        if not self.scheduler.enable_fpm:
            return

        if batch.spec_algorithm not in _SPEC_DECODE_SNAPSHOT_ALGORITHMS:
            return

        # Before settling this result, token history includes one pending token
        # outside KV. Unlike kv_committed_len, it survives in-flight retraction.
        decode_kv = WelfordAccumulator()
        for req in batch.reqs:
            decode_kv.add(req.seqlen - 1)
        result.fpm_scheduled_requests = ScheduledRequestMetrics(
            num_decode_requests=decode_kv.count,
            sum_decode_kv_tokens=decode_kv.total,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    def _build_scheduled_request_metrics(self, batch: ScheduleBatch, result=None):
        snapshot = getattr(result, "fpm_scheduled_requests", None)
        if snapshot is not None:
            return snapshot

        num_prefill_requests = 0
        sum_prefill_tokens = 0
        sum_prefill_kv_tokens = 0
        prefill_lengths = WelfordAccumulator()

        # convert_decode_to_extend (DP attention) leaves a decode batch in EXTEND
        # mode with every request in decoding_reqs; it still only decodes.
        is_decode_viewed_as_extend = batch.forward_mode == ForwardMode.EXTEND and bool(
            batch.decoding_reqs
        )

        if batch.forward_mode.is_mixed():
            decode_req_ids = {id(req) for req in batch.decoding_reqs or []}
            prefill_reqs = [req for req in batch.reqs if id(req) not in decode_req_ids]
        elif batch.forward_mode.is_extend() and not is_decode_viewed_as_extend:
            prefill_reqs = batch.reqs
        else:
            prefill_reqs = []

        if prefill_reqs:
            stats = batch.prefill_stats
            for req in prefill_reqs:
                prefill_lengths.add(len(req.origin_input_ids))
            num_prefill_requests = stats.num_new_seqs if stats else len(prefill_reqs)
            sum_prefill_tokens = stats.log_input_tokens if stats else 0
            # Prefill reqs lead batch.reqs, so they own the head of prefix_lens;
            # each req's own prefix was already advanced by result processing.
            sum_prefill_kv_tokens = sum(batch.prefix_lens[: len(prefill_reqs)])

        decode_kv = WelfordAccumulator()
        if batch.forward_mode.is_mixed():
            for req in batch.decoding_reqs or []:
                decode_kv.add(req.seqlen)
        elif batch.forward_mode.is_decode() or is_decode_viewed_as_extend:
            # Sync-free spec-v2 lens leave decode batches without a host mirror.
            if batch.seq_lens_cpu is None:
                for req in batch.reqs:
                    decode_kv.add(req.seqlen)
            else:
                for sl in batch.seq_lens_cpu:
                    decode_kv.add(int(sl))

        return ScheduledRequestMetrics(
            num_prefill_requests=num_prefill_requests,
            sum_prefill_tokens=sum_prefill_tokens,
            var_prefill_length=prefill_lengths.variance(),
            sum_prefill_kv_tokens=sum_prefill_kv_tokens,
            num_decode_requests=decode_kv.count,
            sum_decode_kv_tokens=decode_kv.total,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    def _build_queued_request_metrics(self):
        from sglang.srt.observability.forward_pass_metrics import (
            QueuedRequestMetrics,
            WelfordAccumulator,
        )

        prefill_q = WelfordAccumulator()
        decode_q = WelfordAccumulator()
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            for req in self.scheduler.disagg_prefill_bootstrap_queue.queue:
                prefill_q.add(len(req.origin_input_ids))
            for req in self.scheduler.waiting_queue:
                prefill_q.add(len(req.origin_input_ids))
        elif self.scheduler.disaggregation_mode == DisaggregationMode.DECODE:
            for req in self.scheduler.disagg_decode_prealloc_queue.queue:
                decode_q.add(req.seqlen)
            for req in self.scheduler.disagg_decode_transfer_queue.queue:
                decode_q.add(req.seqlen)
        else:
            for req in self.scheduler.waiting_queue:
                if len(req.output_ids) > 0:
                    decode_q.add(req.seqlen)
                else:
                    prefill_q.add(len(req.origin_input_ids))

        return QueuedRequestMetrics(
            num_prefill_requests=prefill_q.count,
            sum_prefill_tokens=prefill_q.total,
            var_prefill_length=prefill_q.variance(),
            num_decode_requests=decode_q.count,
            sum_decode_kv_tokens=decode_q.total,
            var_decode_kv_tokens=decode_q.variance(),
        )

    def _active_spec_config_snapshot(self) -> dict[str, int]:
        """Read the currently active speculative decoding configuration."""
        draft_worker = self.scheduler.draft_worker
        if draft_worker is None:
            return {
                "num_steps": 0,
                "num_draft_tokens": 0,
            }

        # Fallback to the published `spec` bag if draft_worker does not have
        # the attributes.
        num_steps = getattr(
            draft_worker, "speculative_num_steps", get_spec().speculative_num_steps
        )
        num_draft_tokens = getattr(
            draft_worker,
            "speculative_num_draft_tokens",
            get_spec().speculative_num_draft_tokens,
        )

        return {
            "num_steps": num_steps or 0,
            "num_draft_tokens": num_draft_tokens or 0,
        }

    def record_retractions(
        self, reqs: Sequence[Req], *, aborted: Sequence[Req] = ()
    ) -> None:
        """Count resumed rows separately from retractions without a recovery path."""
        self.num_retracted_reqs = len(reqs)
        if not self.enable_metrics:
            return
        num_unresumable = sum(
            req.to_finish.status_code == HTTPStatus.SERVICE_UNAVAILABLE
            for req in aborted
        )
        if num_unresumable:
            self.metrics_collector.increment_retraction_aborts(num_unresumable)
        if reqs:
            self.metrics_collector.increment_retracted_reqs(
                num_retracted_reqs=len(reqs),
                num_retracted_input_tokens=sum(
                    len(req.origin_input_ids) for req in reqs
                ),
                num_retracted_output_tokens=sum(len(req.output_ids) for req in reqs),
            )

    def update_spec_metrics(
        self,
        bs: int,
        num_correct_drafts: int,
        num_accept_tokens: int,
        num_block_accept_tokens: int = 0,
        num_cap_tokens: int = 0,
    ):
        self.spec_num_accept_tokens += num_accept_tokens
        self.spec_num_correct_drafts += num_correct_drafts
        self.spec_num_forward_ct += bs
        self.spec_num_block_accept_tokens += num_block_accept_tokens
        self.spec_num_cap_tokens += num_cap_tokens

    def _init_estimated_perf_constants(self) -> None:
        model_config = self.scheduler.model_config
        hf_text_config = model_config.hf_text_config

        hidden_size = float(model_config.hidden_size)
        num_layers = float(getattr(model_config, "num_attention_layers", 0))
        head_dim = float(getattr(model_config, "head_dim", 0))
        num_attn_heads = float(
            model_config.get_num_attention_heads(get_parallel().tp_size)
        )
        num_kv_heads = float(model_config.get_num_kv_heads(get_parallel().tp_size))
        intermediate_size = getattr(hf_text_config, "intermediate_size", None)
        if intermediate_size is None:
            intermediate_size = getattr(hf_text_config, "ffn_hidden_size", 0)
        intermediate_size = float(intermediate_size)

        dtype_num_bytes = getattr(model_config.dtype, "itemsize", None)
        if dtype_num_bytes is None:
            dtype_num_bytes = 2
        # Keep this estimator lightweight and consistent with current server dtype.
        # KV cache quantization-aware bytes can be added in a follow-up.
        act_bytes = float(dtype_num_bytes)
        w_bytes = float(dtype_num_bytes)
        cache_bytes = float(dtype_num_bytes)

        # Linear-layer FLOPs per token on one GPU.
        attn_linear_flops = (
            2.0 * hidden_size * head_dim * (num_attn_heads + 2.0 * num_kv_heads)
            + 2.0 * hidden_size * head_dim * num_attn_heads
        )
        mlp_flops = (
            6.0 * hidden_size * intermediate_size if intermediate_size > 0 else 0.0
        )
        self._linear_flops_per_token = max(
            0.0, (attn_linear_flops + mlp_flops) * num_layers
        )

        # Attention dot-product FLOPs coefficient to multiply token-context product.
        # attn_qk + attn_av = 4 * q * TC * d * L
        self._attn_dot_flops_coeff = 4.0 * num_attn_heads * head_dim * num_layers

        # KV cache bytes (write one K and one V vector per generated token).
        self._kv_cache_bytes_per_token = (
            2.0 * num_layers * num_kv_heads * head_dim * cache_bytes
        )

        # Weight read bytes per token.
        self._weight_read_bytes_per_token = (
            hidden_size
            * head_dim
            * (num_attn_heads + 2.0 * num_kv_heads)
            * w_bytes
            * num_layers
            + hidden_size * head_dim * num_attn_heads * w_bytes * num_layers
            + (
                3.0 * hidden_size * intermediate_size * w_bytes * num_layers
                if intermediate_size > 0
                else 0.0
            )
        )

        # Activation movement bytes per token (coarse approximation).
        self._qkv_act_bytes_per_token = (
            hidden_size * act_bytes * num_layers
            + (num_attn_heads + 2.0 * num_kv_heads) * head_dim * act_bytes * num_layers
            + head_dim * num_attn_heads * act_bytes * num_layers
            + hidden_size * act_bytes * num_layers
        )
        self._ffn_act_bytes_per_token = (
            3.0 * intermediate_size * act_bytes * num_layers
            if intermediate_size > 0
            else 0.0
        )

        # Prefill reads Q/K/V activations from on-device memory.
        self._prefill_attn_act_read_per_token = (
            (num_attn_heads + 2.0 * num_kv_heads) * head_dim * act_bytes * num_layers
        )

        # Decode reads Q from activation memory; K/V reads are from KV cache.
        self._decode_q_read_bytes_per_token = (
            num_attn_heads * head_dim * act_bytes * num_layers
        )

    def _estimate_prefill_perf(self, batch) -> Tuple[float, float, float]:
        if batch is None or batch.extend_lens is None:
            return 0.0, 0.0, 0.0
        tokens = max(0, int(sum(batch.extend_lens)))
        if tokens == 0:
            return 0.0, 0.0, 0.0

        context_product = float(_prefill_attention_pairs(batch))
        flops = (
            tokens * self._linear_flops_per_token
            + self._attn_dot_flops_coeff * context_product
        )

        # The chunk's queries share one pass over the cached prefix, so charge the
        # prefix KV once per chunk -- not once per query-key pair.
        prefix_kv_tokens = float(sum(batch.prefix_lens))
        read_bytes = (
            tokens * self._weight_read_bytes_per_token
            + tokens * self._qkv_act_bytes_per_token
            + tokens * self._prefill_attn_act_read_per_token
            + prefix_kv_tokens * self._kv_cache_bytes_per_token
        )
        write_bytes = (
            tokens * self._kv_cache_bytes_per_token
            + tokens * self._qkv_act_bytes_per_token
            + tokens * self._ffn_act_bytes_per_token
        )
        return flops, read_bytes, write_bytes

    def _estimate_decode_perf(
        self, batch: ScheduleBatch, num_tokens: int
    ) -> Tuple[float, float, float]:
        tokens = max(0, int(num_tokens))
        if tokens == 0:
            return 0.0, 0.0, 0.0

        total_context = float(_decode_total_seq_lens(batch))
        flops = (
            tokens * self._linear_flops_per_token
            + self._attn_dot_flops_coeff * total_context
        )
        read_bytes = (
            tokens * self._weight_read_bytes_per_token
            + tokens * self._qkv_act_bytes_per_token
            + tokens * self._decode_q_read_bytes_per_token
            + total_context * self._kv_cache_bytes_per_token
        )
        write_bytes = (
            tokens * self._kv_cache_bytes_per_token
            + tokens * self._qkv_act_bytes_per_token
            + tokens * self._ffn_act_bytes_per_token
        )
        return flops, read_bytes, write_bytes

    def _prefill_sol_suffix(self, batch, elapsed_s: float) -> str:
        """Hook: model-specific speed-of-light % suffix for the prefill log line.
        Call ``_prefill_attention_pairs(batch)`` for the exact causal
        attention pair-count. No model arch here, so returns "";
        a subclass may override it."""
        return ""

    def _decode_sol_suffix(self, batch, elapsed_s: float) -> str:
        """Hook: model-specific speed-of-light % suffix for the decode log line.
        ``elapsed_s`` is per-iteration. No model arch here, so returns "";
        a subclass may override it."""
        return ""

    def reset_metrics(self):
        self.forward_ct_decode = 0
        self.num_generated_tokens = 0
        self.spec_num_accept_tokens = 0
        self.spec_num_correct_drafts = 0
        self.spec_num_forward_ct = 0
        self.spec_total_num_accept_tokens = 0
        self.spec_total_num_forward_ct = 0
        self.spec_num_block_accept_tokens = 0
        self.spec_num_cap_tokens = 0

    def report_prefill_stats(
        self,
        batch: Optional[ScheduleBatch],
        prefill_stats: PrefillStats,
        can_run_cuda_graph: bool,
        dp_cooperation_info: Optional[DPCooperationInfo] = None,
    ):
        if (
            not self.is_stats_logging_rank
            and not self.current_scheduler_metrics_enabled
        ):
            return

        now = time.perf_counter()
        gap_latency = now - self.last_prefill_stats_tic
        self.last_prefill_stats_tic = now
        self.last_input_throughput = (
            (prefill_stats.log_input_tokens + prefill_stats.log_replay_tokens)
            / gap_latency
            if gap_latency > 0
            else 0.0
        )

        pool_stats = self.scheduler.pool_stats_observer.get_pool_stats()
        token_usage_msg = ", ".join(pool_stats.get_prefill_usage_msg_parts()) + ", "

        self.stats.new_token_ratio = prefill_stats.new_token_ratio
        batch_iter = (
            batch.forward_iter
            if batch is not None and batch.forward_iter is not None
            else self.scheduler.forward_ct
        )
        iter_msg = f" [{batch_iter}]" if LOG_FORWARD_ITERS else ""

        msg = (
            f"Prefill batch{iter_msg}, "
            f"#new-seq: {prefill_stats.num_new_seqs}, "
            f"#new-token: {prefill_stats.log_input_tokens}, "
            f"#cached-token: {prefill_stats.log_hit_tokens}, "
            f"{token_usage_msg}"
            f"#running-req: {prefill_stats.num_running_reqs.total}, "
            f"#queue-req: {len(self.scheduler.waiting_queue)}, "
            f"#pending-token: {prefill_stats.num_pending_tokens}, "
        )

        if prefill_stats.log_replay_tokens:
            msg += f"#replay-token: {prefill_stats.log_replay_tokens}, "
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            msg += f"#bootstrap-req: {len(self.scheduler.disagg_prefill_bootstrap_queue.queue)}, "
            msg += (
                f"#inflight-req: {len(self.scheduler.disagg_prefill_transfer_queue)}, "
            )
            num_optimistic = sum(1 for r in batch.reqs if r.pending_bootstrap)
            msg += f"#optimistic-req: {num_optimistic}, "

        if (
            get_disagg().language_only
            and get_disagg().encoder_transfer_backend == "zmq_to_scheduler"
        ):
            msg += (
                f"waiting-image-req: {len(self.scheduler.mm_receiver.waiting_list)}, "
            )

        msg += f"{self._graph_backend_label}: {can_run_cuda_graph}, "
        msg += f"input throughput (token/s): {self.last_input_throughput:.2f}"

        if self.enable_mfu_metrics and gap_latency > 0:
            # Prefer the SoL suffix when it carries content: it scores FLOPs against
            # each forward's actual GPU span (device timer). The wall-clock est.
            # TFLOPS below divides FLOPs by gap_latency -- the inter-log interval on
            # the async scheduler loop, which is decoupled from this forward's
            # execution -- so it disagrees with the SoL. Omit it when SoL is present.
            sol_suffix = self._prefill_sol_suffix(batch, gap_latency)
            if sol_suffix:
                msg += sol_suffix
            else:
                flops, _, _ = self._estimate_prefill_perf(batch)
                tflops_per_s = flops / gap_latency / 1e12
                msg += f", est. prefill TFLOPS/s (per GPU): {tflops_per_s:.2f}"

        if ENABLE_METRICS_DEVICE_TIMER:
            # Poll completed forward events before formatting, without synchronizing.
            self.forward_pass_device_timer._report()
            msg += ", " + self.forward_occupancy_log_string()

        if self.is_stats_logging_rank:
            logger.info(msg)
        if self.current_scheduler_metrics_enabled:
            self.metrics_collector.increment_prefill_cuda_graph_pass(
                value=can_run_cuda_graph
            )
            self.metrics_collector.increment_realtime_tokens(
                prefill_compute_tokens=(
                    prefill_stats.log_input_tokens + prefill_stats.log_replay_tokens
                ),
                prefill_cache_tokens=prefill_stats.log_hit_tokens,
                dp_cooperation_info=dp_cooperation_info,
            )
            if self.enable_mfu_metrics:
                flops, read_bytes, write_bytes = self._estimate_prefill_perf(batch)
                self.metrics_collector.increment_estimated_perf(
                    num_flops_per_gpu=flops,
                    num_read_bytes_per_gpu=read_bytes,
                    num_write_bytes_per_gpu=write_bytes,
                )

            priority_enabled = self.scheduler.enable_priority_scheduling
            effective_input_tokens = (
                prefill_stats.log_input_tokens
                - prefill_stats.reprocessed_log_input_tokens
            )
            effective_hit_tokens = (
                prefill_stats.log_hit_tokens - prefill_stats.reprocessed_log_hit_tokens
            )
            total_tokens = effective_input_tokens + effective_hit_tokens
            cache_hit_rate = (
                effective_hit_tokens / total_tokens if total_tokens > 0 else 0.0
            )
            self.recent_cache_hit_rate = self.cache_hit_rate_window.add(
                effective_hit_tokens,
                total_tokens,
                now,
            )
            self.metrics_collector.increment_effective_prefill_tokens(
                input_tokens=effective_input_tokens,
                device_hit_tokens=prefill_stats.log_device_hit_tokens,
                host_hit_tokens=prefill_stats.log_host_hit_tokens,
                storage_hit_tokens=prefill_stats.log_storage_hit_tokens,
            )

            # Basics
            if (
                self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL
                and batch is not None
            ):
                # running_batch is never populated in PD prefill, so count the
                # current forward batch instead.
                self.stats.num_running_reqs = QueueCount.from_reqs(
                    batch.reqs, priority_enabled
                )
            else:
                self.stats.num_running_reqs = prefill_stats.num_running_reqs
            self._update_queue_stats(priority_enabled)
            self.stats.cache_hit_rate = cache_hit_rate
            # Refresh here too: prefill-heavy stretches can run long between
            # decode-stats ticks, and the gauge must decay rather than hold.
            self.stats.gen_throughput = self._current_gen_throughput(now)

            # Memory pool usage ratios / Absolute token counts
            pool_stats.update_scheduler_stats(self.stats)

            # Retract
            self.stats.num_retracted_reqs = self.num_retracted_reqs
            self.stats.num_paused_reqs = self.num_paused_reqs
            self.num_retracted_reqs = self.num_paused_reqs = 0

            # PD disaggregation
            if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                self.stats.kv_transfer_speed_gb_s = self.kv_transfer_speed_gb_s
                self.stats.kv_transfer_latency_ms = self.kv_transfer_latency_ms
            elif self.scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                self._update_decode_queue_stats(priority_enabled)

            # Utilization / LoRA / HiCache
            self._calculate_utilization()
            self.stats.fwd_occupancy = self.fwd_occupancy
            self._update_lora_metrics()
            self._log_hicache_stats()
            self.metrics_collector.log_stats(self.stats)
            self.scheduler.kv_events_publisher.emit_kv_metrics()
        self.scheduler.kv_events_publisher.publish_kv_events()

    def report_decode_stats(
        self,
        can_run_cuda_graph: bool,
        running_batch: ScheduleBatch = None,
        num_generated_tokens: int = 0,
    ):
        batch = running_batch or self.scheduler.running_batch

        # Every-iteration work: realtime token counting + status logger
        if self.current_scheduler_metrics_enabled:
            decode_tokens = num_generated_tokens
            self.metrics_collector.increment_realtime_tokens(
                # TODO unify this w/ the bumping logic in `Scheduler.num_generated_tokens` accumulator
                decode_tokens=decode_tokens,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            if not batch.spec_algorithm.is_none():
                self.metrics_collector.increment_realtime_spec_verify_calls(
                    batch.batch_size()
                )
            if self.enable_mfu_metrics:
                flops, read_bytes, write_bytes = self._estimate_decode_perf(
                    batch, decode_tokens
                )
                self.metrics_collector.increment_estimated_perf(
                    num_flops_per_gpu=flops,
                    num_read_bytes_per_gpu=read_bytes,
                    num_write_bytes_per_gpu=write_bytes,
                )
                self._mfu_log_flops += flops
                self._mfu_log_read_bytes += read_bytes
                self._mfu_log_write_bytes += write_bytes

            if x := self.scheduler_status_logger:
                x.maybe_dump(batch, self.scheduler.waiting_queue)

        # Periodic work: log + heavy metrics at decode_log_interval
        if self.forward_ct_decode % self.decode_log_interval != 0:
            return
        if (
            not self.is_stats_logging_rank
            and not self.current_scheduler_metrics_enabled
        ):
            return

        gap_latency = time.perf_counter() - self.last_decode_stats_tic
        self.last_decode_stats_tic = time.perf_counter()
        self.last_gen_throughput = self.num_generated_tokens / gap_latency

        self.num_generated_tokens = 0
        num_running_reqs = len(batch.reqs)

        pool_stats = self.scheduler.pool_stats_observer.get_pool_stats()
        token_usage_msg = ", ".join(pool_stats.get_decode_usage_msg_parts()) + ", "

        if RECORD_STEP_TIME:
            self.step_time_dict[num_running_reqs].append(
                gap_latency / self.decode_log_interval
            )

        batch_iter = (
            batch.forward_iter
            if batch is not None and batch.forward_iter is not None
            else self.scheduler.forward_ct
        )
        iter_msg = f" [{batch_iter}]" if LOG_FORWARD_ITERS else ""
        msg = f"Decode batch{iter_msg}, #running-req: {num_running_reqs}, {token_usage_msg}"

        spec_num_steps = 0
        spec_num_draft_tokens = 0
        if self.scheduler.spec_algorithm.is_none():
            spec_accept_length = 0
            spec_accept_rate = 0
            spec_cap_length = 0
            spec_block_accept_length = 0
        else:
            spec_accept_length = (
                self.spec_num_accept_tokens / self.spec_num_forward_ct
                if self.spec_num_forward_ct
                else 0
            )
            num_correct_drafts = self.spec_num_correct_drafts
            if get_spec().speculative_num_draft_tokens:
                draft_per_round = get_spec().speculative_num_draft_tokens - 1
            else:
                draft_per_round = get_spec().speculative_num_steps or 0
            total_draft_tokens = self.spec_num_forward_ct * draft_per_round
            spec_accept_rate = (
                num_correct_drafts / total_draft_tokens if total_draft_tokens > 0 else 0
            )
            spec_cap_length = (
                self.spec_num_cap_tokens / self.spec_num_forward_ct
                if self.spec_num_forward_ct > 0
                else 0
            )
            from sglang.srt.speculative.ragged_verify import (
                RaggedVerifyMode,
                read_ragged_verify_mode,
            )

            spec_block_accept_length = (
                self.spec_num_block_accept_tokens / self.spec_num_forward_ct
                if self.spec_num_forward_ct > 0
                and read_ragged_verify_mode() is RaggedVerifyMode.CAP_ACCEPT
                else 0
            )
            self.spec_total_num_accept_tokens += self.spec_num_accept_tokens
            self.spec_total_num_forward_ct += self.spec_num_forward_ct
            self.spec_num_accept_tokens = self.spec_num_correct_drafts = 0
            self.spec_num_forward_ct = 0
            self.spec_num_block_accept_tokens = 0
            self.spec_num_cap_tokens = 0
            msg += f"accept len: {spec_accept_length:.2f}, accept rate: {spec_accept_rate:.2f}, "
            if spec_cap_length > 0:
                msg += f"cap len: {spec_cap_length:.2f}, "
            if spec_block_accept_length > 0:
                msg += f"block accept len: {spec_block_accept_length:.2f}, "
            draft_worker = self.scheduler.draft_worker
            if draft_worker is not None:
                spec_suffix = draft_worker.spec_metrics_log_suffix()
                if spec_suffix:
                    msg += f"{spec_suffix}, "

            if self.current_scheduler_metrics_enabled:
                spec_snapshot = self._active_spec_config_snapshot()
                spec_num_steps = spec_snapshot["num_steps"]
                spec_num_draft_tokens = spec_snapshot["num_draft_tokens"]

        if self.scheduler.disaggregation_mode == DisaggregationMode.DECODE:
            self._update_decode_queue_stats(self.scheduler.enable_priority_scheduling)
            msg += f"pre-allocated usage: {self.scheduler.disagg_decode_prealloc_queue.num_tokens_pre_allocated / self.scheduler.max_total_num_tokens:.2f}, "
            msg += f"#prealloc-req: {len(self.scheduler.disagg_decode_prealloc_queue.queue)}, "
            msg += f"#transfer-req: {len(self.scheduler.disagg_decode_transfer_queue.queue)}, "
            if get_disagg().disaggregation_decode_host_receive_threshold < 1:
                msg += f"#host-receive-req: {self.stats.num_decode_host_receive_queue_reqs.total}, "
            msg += f"#retracted-req: {len(self.scheduler.disagg_decode_prealloc_queue.retracted_queue)}, "

        if (
            get_disagg().language_only
            and get_disagg().encoder_transfer_backend == "zmq_to_scheduler"
        ):
            msg += (
                f"waiting-image-req: {len(self.scheduler.mm_receiver.waiting_list)}, "
            )

        msg += (
            f"{self._graph_backend_label}: {can_run_cuda_graph}, "
            f"gen throughput (token/s): {self.last_gen_throughput:.2f}, "
            f"#queue-req: {len(self.scheduler.waiting_queue)}"
        )

        if self.enable_mfu_metrics and gap_latency > 0:
            flops_per_s = self._mfu_log_flops / gap_latency
            read_bytes_per_s = self._mfu_log_read_bytes / gap_latency
            write_bytes_per_s = self._mfu_log_write_bytes / gap_latency
            tflops_per_s = flops_per_s / 1e12
            read_gb_per_s = read_bytes_per_s / 1e9
            write_gb_per_s = write_bytes_per_s / 1e9
            msg += (
                f", est. decode TFLOPS/s (per GPU): {tflops_per_s:.2f}, "
                f"est. read BW (GB/s per GPU): {read_gb_per_s:.2f}, "
                f"est. write BW (GB/s per GPU): {write_gb_per_s:.2f}"
            )
            msg += self._decode_sol_suffix(
                batch,
                gap_latency / max(1, self.decode_log_interval),
            )
            self._mfu_log_flops = 0.0
            self._mfu_log_read_bytes = 0.0
            self._mfu_log_write_bytes = 0.0

        if ENABLE_METRICS_DEVICE_TIMER:
            # Poll completed forward events before formatting, without synchronizing.
            self.forward_pass_device_timer._report()
            msg += ", " + self.forward_occupancy_log_string()

        if self.is_stats_logging_rank:
            logger.info(msg)
        if self.current_scheduler_metrics_enabled:
            priority_enabled = self.scheduler.enable_priority_scheduling

            # Basics
            self.stats.num_running_reqs = QueueCount.from_reqs(
                batch.reqs, priority_enabled
            )
            self._update_queue_stats(priority_enabled)
            self.stats.gen_throughput = self.last_gen_throughput
            # cache_hit_rate is prefill-owned (per-report semantics); decode
            # ticks must not reset it, or the exported gauge reads 0 whenever
            # a decode report lands between prefill reports.
            self.stats.decode_sum_seq_lens = _decode_total_seq_lens(batch)

            # Memory pool usage ratios / Absolute token counts
            pool_stats.update_scheduler_stats(self.stats)

            # Speculative decoding
            self.stats.spec_accept_length = spec_accept_length
            self.stats.spec_accept_rate = spec_accept_rate
            self.stats.spec_cap_length = spec_cap_length
            self.stats.spec_block_accept_length = spec_block_accept_length
            self.stats.spec_num_steps = spec_num_steps
            self.stats.spec_num_draft_tokens = spec_num_draft_tokens

            # Retract
            self.stats.num_retracted_reqs = self.num_retracted_reqs
            self.stats.num_paused_reqs = self.num_paused_reqs
            self.num_retracted_reqs = self.num_paused_reqs = 0

            # Streaming session metrics
            self.stats.num_streaming_sessions = (
                self.scheduler.pool_stats_observer.streaming_session_count()
            )
            self.stats.streaming_session_held_tokens = (
                self.scheduler.pool_stats_observer.session_held_tokens()
            )

            # Routing key metrics
            # (to reduce the overhead, we only compute this when all requests have routing_key)
            if all(r.routing_key is not None for r in batch.reqs):
                running_routing_keys = [r.routing_key for r in batch.reqs]
                waiting_routing_keys = [
                    r.routing_key for r in self.scheduler.waiting_queue
                ]
                (
                    self.stats.num_unique_running_routing_keys,
                    self.stats.routing_key_running_req_counts,
                ) = compute_routing_key_stats(running_routing_keys)
                _, self.stats.routing_key_all_req_counts = compute_routing_key_stats(
                    running_routing_keys + waiting_routing_keys
                )

            # Utilization / LoRA / HiCache
            self._calculate_utilization()
            self.stats.fwd_occupancy = self.fwd_occupancy
            self._update_lora_metrics()
            self._log_hicache_stats()
            self.metrics_collector.log_stats(self.stats)
            self.scheduler.kv_events_publisher.emit_kv_metrics()
        self.scheduler.kv_events_publisher.publish_kv_events()

    def log_batch_result_stats(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        if (
            self.current_scheduler_metrics_enabled
            and (dp_balance_stats := batch.dp_balance_stats) is not None
        ):
            self.metrics_collector.observe_dp_balance(dp_balance_stats)
            if self.reports_dp_token_imbalance_ratio:
                self.metrics_collector.observe_dp_token_imbalance_ratio(
                    dp_balance_stats
                )

        if not isinstance(result, GenerationBatchResult):
            return

        if (m := result.expert_distribution_metrics) is not None:
            balancedness = m.eplb_balancedness.item()

            if logs_expert_balancedness_to_server_log():
                if m.reset_server_log_history:
                    for history in self._eplb_balancedness_history:
                        history.clear()
                for history in self._eplb_balancedness_history:
                    history.append(balancedness)
                balancedness_history_means = {
                    history.maxlen: sum(history) / len(history)
                    for history in self._eplb_balancedness_history
                    if len(history) > 0
                }
                assert m.gpu_physical_count_sum is not None
                gpu_physical_count_sum = m.gpu_physical_count_sum.item()

                logger.info(
                    f"[Expert Balancedness] "
                    f"forward_pass_id={m.forward_pass_id} "
                    f"current_pass_balancedness={balancedness:.03f} "
                    f"{''.join(f'last_{size}_average_balancedness={value:.03f} ' for size, value in balancedness_history_means.items())} "
                    f"gpu_physical_count_sum={gpu_physical_count_sum}"
                )

            if self.enable_metrics and exports_expert_balancedness_to_prometheus():
                assert self.metrics_collector is not None
                self.metrics_collector.increment_eplb_balancedness(
                    forward_mode=batch.forward_mode.name.lower(),
                    balancedness=balancedness,
                )

    def observe_forward_pass_interference(self, batch: ScheduleBatch):
        """Export this batch's two per-step timings as separate metrics.

        They are separate because they measure different things and only one of
        them is forward time:

        * forward pass duration (and its decode-side view, decode step latency)
          is the device-timed duration of *this* batch's forward segments, as
          stamped by `run_batch`. It stays bounded by that forward on both
          `event_loop_overlap` branches even when the next batch's forward has
          already completed, so it answers "did co-scheduled prefill stretch
          the model step".
        * schedule-to-result latency runs from the start of this batch's
          scheduling decision to the end of its result processing. Under
          overlap that span also covers the next batch's scheduling and launch,
          which is a real pipeline cost worth watching but must never be read
          as forward time.
        """
        if not self.forward_pass_metrics_enabled:
            return

        # Claim unconditionally once the timer is subscribed so the segment
        # queue stays bounded even without a collector.
        forward_seconds = self._take_forward_pass_device_time(batch)
        if self.metrics_collector is None:
            return

        schedule_to_result_seconds = (
            max(0.0, time.monotonic() - batch.fpm_start_time)
            if batch.fpm_start_time > 0
            else None
        )
        if forward_seconds is None and schedule_to_result_seconds is None:
            return

        prefill_tokens, decode_reqs = _forward_pass_composition(batch)
        phase = _forward_pass_phase(prefill_tokens, decode_reqs)

        if forward_seconds is not None:
            # Without mixed chunk, a prefill pass runs alone while the running
            # decode batch waits for it.
            waiting_decode_reqs = (
                batch.prefill_stats.num_waiting_decode_reqs
                if phase == "prefill_only" and batch.prefill_stats is not None
                else 0
            )
            self.metrics_collector.observe_forward_pass_interference(
                duration_seconds=forward_seconds,
                phase=phase,
                prefill_tokens=prefill_tokens,
                decode_reqs=decode_reqs,
                waiting_decode_reqs=waiting_decode_reqs,
            )
        if schedule_to_result_seconds is not None:
            self.metrics_collector.observe_schedule_to_result_latency(
                duration_seconds=schedule_to_result_seconds,
                phase=phase,
                prefill_tokens=prefill_tokens,
                decode_reqs=decode_reqs,
            )

    def _emit_forward_pass_metrics(
        self,
        batch: ScheduleBatch,
        result=None,
    ):
        """Snapshot request statistics and publish this result's instrumented GPU span."""
        if not self.scheduler.enable_fpm:
            return

        from sglang.srt.observability.forward_pass_metrics import ForwardPassMetrics

        timing = result.fpm_timing
        if timing is None or timing.num_intervals == 0:
            return

        fpm = ForwardPassMetrics(
            worker_id=self.scheduler._fpm_worker_id,
            dp_rank=self.scheduler._fpm_dp_rank,
            wall_time=0.0,
            scheduled_requests=self._build_scheduled_request_metrics(batch, result),
            queued_requests=self._build_queued_request_metrics(),
            iteration_id=batch.dp_step_id,
        )
        timing.publish_when_ready(fpm, self.scheduler._fpm_publisher)

    def _shutdown_fpm(self):
        """Shut down the FPM publisher thread."""
        if self.scheduler.enable_fpm:
            self.forward_pass_device_timer._report()
            self.scheduler._fpm_publisher.shutdown()

    def _log_hicache_stats(self):
        """Populate HiCache host-tier stats on self.stats.

        These are pushed to Prometheus by SchedulerMetricsCollector.log_stats().
        """
        if not self.scheduler.enable_hierarchical_cache:
            return

        host_pool = getattr(self.scheduler.tree_cache, "full_kv_pool_host", None)
        assert host_pool is not None, "Host pool not found"
        host_total = host_pool.logical_size
        self.stats.hicache_host_used_tokens = host_total - host_pool.available_size()
        self.stats.hicache_host_total_tokens = host_total

        mamba_host_pool = None
        if (
            isinstance(self.scheduler.tree_cache, UnifiedRadixCache)
            and self.scheduler.tree_cache.host_pool_group is not None
        ):
            entry = self.scheduler.tree_cache.host_pool_group.entry_map.get(
                PoolName.MAMBA
            )
            mamba_host_pool = None if entry is None else entry.host_pool
        if mamba_host_pool is not None:
            mamba_total = mamba_host_pool.logical_size
            self.stats.hicache_host_mamba_used_states = (
                mamba_total - mamba_host_pool.available_size()
            )
            self.stats.hicache_host_mamba_total_states = mamba_total

    def _update_lora_metrics(self):
        """Update LoRA pool metrics for monitoring and autoscaling."""
        if not self.scheduler.enable_lora:
            return

        try:
            lora_manager = self.scheduler.tp_worker.model_runner.lora_manager
            if lora_manager is None or lora_manager.memory_pool is None:
                return

            mem_pool = lora_manager.memory_pool
            slots_total = mem_pool.max_device_loras

            # Count active adapters, not idle adapters cached in the pool.
            active_lora_ids = set()

            # Include prefills not yet merged into their running microbatches.
            if get_parallel().pp_size > 1:
                active_lora_ids.update(
                    req.lora_id
                    for req in self.scheduler._get_all_pp_reqs()
                    if req.lora_id is not None
                )
            # For normal mode, check running_batch
            elif self.scheduler.running_batch:
                if hasattr(self.scheduler.running_batch, "reqs"):
                    for req in self.scheduler.running_batch.reqs:
                        if hasattr(req, "lora_id") and req.lora_id is not None:
                            active_lora_ids.add(req.lora_id)

            slots_used = len(active_lora_ids)
            utilization = slots_used / slots_total if slots_total > 0 else 0.0

            self.stats.lora_pool_slots_used = slots_used
            self.stats.lora_pool_slots_total = slots_total
            self.stats.lora_pool_utilization = utilization

        except Exception as e:
            logger.warning(f"Failed to update LoRA metrics: {e}")

    def _calculate_utilization(self):
        max_running_requests = self.scheduler.get_max_running_requests()
        self.stats.max_running_requests = max_running_requests
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            self.stats.utilization = -1
        else:
            self.stats.utilization = max(
                self.stats.num_running_reqs.total / max_running_requests,
                self.stats.token_usage / 0.9,
            )

    def forward_occupancy_log_string(self) -> str:
        now_ns = time.monotonic_ns()
        accounting = self._scheduler_time_accounting
        ongoing_idle_ns = (
            now_ns - accounting.last_sample_ns
            if accounting is not None and accounting.is_idle
            else 0
        )
        return self._forward_occupancy_log_window.log_string(
            now_ns=now_ns, ongoing_idle_ns=ongoing_idle_ns
        )

    def update_device_timer(self):
        if self.forward_pass_device_timer is not None:
            self.forward_pass_device_timer._report()
        if not ENABLE_METRICS_DEVICE_TIMER:
            return
        now = time.perf_counter()
        if self._device_timer_window_batch_count == 0:
            # Window start: keep the last published value instead of NaN-ing
            # the gauge. Readers sample it asynchronously, and the window
            # boundary can phase-lock with the decode-log cadence, turning a
            # one-tick NaN into NaN on every log line. NaN is published only
            # when truly stale (_reset_device_timer_window after idle).
            self._device_timer_window_start = now
            self._device_timer_window_gpu_time = 0.0
        else:
            cpu_time = now - self._device_timer_window_start
            if cpu_time > 0:
                self.fwd_occupancy = min(
                    self._device_timer_window_gpu_time / cpu_time * 100, 100
                )
        self._device_timer_window_batch_count += 1
        if self._device_timer_window_batch_count >= self.decode_log_interval:
            self._device_timer_window_batch_count = 0

        window = self._forward_occupancy_log_window
        window.batch_count += 1
        if window.batch_count >= self.decode_log_interval:
            # Close the log window after this batch's log. The next window
            # starts now, before its first forward.
            window.reset(time.monotonic_ns())

    def start_scheduler_time_accounting(self) -> None:
        if not (self.enable_metrics or ENABLE_METRICS_DEVICE_TIMER):
            return
        now_wall_ns = time.monotonic_ns()
        self._scheduler_time_accounting = _SchedulerTimeAccountingSnapshot.init(
            now_wall_ns, time.process_time_ns() if self.enable_metrics else 0, True
        )
        if ENABLE_METRICS_DEVICE_TIMER:
            self.forward_pass_device_timer._report()
            self._forward_occupancy_log_window.reset(now_wall_ns)
        self.scheduler_stage_metrics.start(now_wall_ns)

    def record_scheduler_active(self, event_ns: int) -> None:
        """End CPU-side idle at event_ns (monotonic nanoseconds)."""
        if self.scheduler.enable_fpm:
            self.scheduler._fpm_publisher.set_idle(False)
        self._record_scheduler_time(is_idle=False, event_ns=event_ns)

    def record_scheduler_idle(self, event_ns: Optional[int] = None) -> None:
        """Start CPU-side idle at event_ns (default: current monotonic time)."""
        if self.scheduler.enable_fpm:
            self.scheduler._fpm_publisher.set_idle(True)
        self._record_scheduler_time(
            is_idle=True,
            event_ns=time.monotonic_ns() if event_ns is None else event_ns,
        )

    def _record_scheduler_time(self, is_idle: bool, event_ns: int) -> None:
        if not (self.enable_metrics or ENABLE_METRICS_DEVICE_TIMER):
            return

        now_wall_ns = time.monotonic_ns()
        accounting = self._scheduler_time_accounting
        if accounting is None:
            self._scheduler_time_accounting = _SchedulerTimeAccountingSnapshot.init(
                now_wall_ns,
                time.process_time_ns() if self.enable_metrics else 0,
                is_idle,
            )
            if ENABLE_METRICS_DEVICE_TIMER:
                self._forward_occupancy_log_window.reset(now_wall_ns)
            self.scheduler_stage_metrics.start(now_wall_ns)
            return

        # CRIU restore can move monotonic time below the saved baseline.
        # Skip the unknowable gap, but flush buffered idle and stage totals
        # before rebasing. drain() also preserves the current stage.
        clock_reset = now_wall_ns < accounting.last_sample_ns
        if clock_reset:
            accounting.last_sample_ns = now_wall_ns
            if ENABLE_METRICS_DEVICE_TIMER:
                self._forward_occupancy_log_window.reset(now_wall_ns)
                # perf_counter() reads the same clock, so restart its window too.
                self._device_timer_window_batch_count = 0
            if not self.enable_metrics:
                accounting.reset(now_wall_ns, 0, is_idle)

        # Clamp delayed events to the still-unaccounted wall-time range.
        event_ns = max(accounting.last_sample_ns, min(event_ns, now_wall_ns))
        if ENABLE_METRICS_DEVICE_TIMER and is_idle and not accounting.is_idle:
            # Drain the completed burst once, then retain the new idle
            # window across polls so the next request includes its idle gap.
            self.forward_pass_device_timer._report()
            self._forward_occupancy_log_window.reset(event_ns)

        idle_ns_before = accounting.accumulate_idle_ns
        accounting.sample(event_ns, is_idle)
        # Reporting and stage drains stay at now, after any completed receive span.
        accounting.sample(now_wall_ns, is_idle)
        if ENABLE_METRICS_DEVICE_TIMER:
            self._forward_occupancy_log_window.idle_ns += (
                accounting.accumulate_idle_ns - idle_ns_before
            )
        if not self.enable_metrics or (
            not clock_reset and not accounting.should_record(now_wall_ns)
        ):
            return

        now_process_cpu_ns = time.process_time_ns()
        elapsed_process_cpu_ns = now_process_cpu_ns - accounting.start_process_cpu_ns
        if elapsed_process_cpu_ns < 0:
            # CRIU restore restarts the process CPU clock near zero, so its
            # reading is the CPU time since restore. Never decrement the counter.
            elapsed_process_cpu_ns = now_process_cpu_ns
        if accounting.accumulate_idle_ns > 0:
            self.metrics_collector.increment_scheduler_idle_seconds(
                accounting.accumulate_idle_ns / 1e9
            )
        self.metrics_collector.increment_scheduler_process_cpu_seconds(
            elapsed_process_cpu_ns / 1e9
        )
        for (stage, overlap), elapsed_wall_ns in self.scheduler_stage_metrics.drain(
            now_wall_ns
        ).items():
            self.metrics_collector.increment_scheduler_stage_seconds(
                stage=stage, seconds=elapsed_wall_ns / 1e9, forward_overlap=overlap
            )
        accounting.reset(now_wall_ns, now_process_cpu_ns, is_idle)

    def _reset_device_timer_window(self):
        """Exclude idle time and invalidate the last forward-occupancy sample."""
        if ENABLE_METRICS_DEVICE_TIMER:
            self._device_timer_window_batch_count = 0
            self.fwd_occupancy = float("nan")
            self.stats.fwd_occupancy = float("nan")

    def _update_queue_stats(self, priority_enabled: bool) -> None:
        lists = self.scheduler.request_lists()
        self.stats.num_queue_reqs = QueueCount.from_reqs(
            lists[ListKind.WAITING], priority_enabled
        )
        self.stats.num_grammar_queue_reqs = len(lists[ListKind.GRAMMAR])
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            self.stats.num_prefill_bootstrap_queue_reqs = QueueCount.from_reqs(
                lists[ListKind.PD_BOOTSTRAP], priority_enabled
            )
            self.stats.num_prefill_inflight_queue_reqs = QueueCount.from_reqs(
                lists[ListKind.PD_SENDING], priority_enabled
            )
            self.stats.num_prefill_bootstrap_reserved_reqs = (
                self.scheduler.disagg_prefill_bootstrap_queue.num_reserved_reqs
            )

    def _update_decode_queue_stats(self, priority_enabled: bool) -> None:
        transfer_queue = self.scheduler.disagg_decode_transfer_queue.queue
        self.stats.num_decode_prealloc_queue_reqs = QueueCount.from_reqs(
            self.scheduler.disagg_decode_prealloc_queue.queue, priority_enabled
        )
        self.stats.num_decode_transfer_queue_reqs = QueueCount.from_reqs(
            transfer_queue, priority_enabled
        )
        self.stats.num_decode_deferred_kv_release_reqs = (
            self.scheduler.disagg_decode_transfer_queue.num_pending_deferred_releases()
        )
        host_reqs = (
            [d.req for d in transfer_queue.items() if d.host_staged]
            if get_disagg().disaggregation_decode_host_receive_threshold < 1
            else []
        )
        self.stats.num_decode_host_receive_queue_reqs = QueueCount.from_reqs(
            host_reqs, priority_enabled
        )
        self.stats.pending_prealloc_token_usage = (
            self.scheduler.disagg_decode_prealloc_queue.num_tokens_pending_prealloc
            / self.scheduler.max_total_num_tokens
        )
        pool_stats = self.scheduler.pool_stats_observer.get_pool_stats()
        full_tokens, window_tokens = (
            self.scheduler.disagg_decode_prealloc_queue.pre_allocated_token_counts(
                tuple(window.sub_pool for window in pool_stats.windows)
            )
        )
        self.stats.prealloc_full_token_usage = (
            full_tokens / pool_stats.full_capacity if pool_stats.full_capacity else 0.0
        )
        # Each window's pending rows, by that window's own cursor.
        self.stats.prealloc_window_token_usage = {
            window.name: (
                window_tokens[window.sub_pool] / window.capacity
                if window.capacity
                else 0.0
            )
            for window in pool_stats.windows
        }
        target = pool_stats.target_window_stats()
        self.stats.prealloc_swa_token_usage = (
            0.0
            if target is None
            else self.stats.prealloc_window_token_usage[target.name]
        )

    def _maybe_log_idle_metrics(self):
        """Reset forward timing and publish idle metrics when needed."""
        if self.scheduler.enable_fpm:
            self.forward_pass_device_timer._report()
        # Preserve the transition so the rate limit cannot leave a finite idle gauge.
        is_fwd_occupancy_stale = ENABLE_METRICS_DEVICE_TIMER and not math.isnan(
            self.stats.fwd_occupancy
        )
        self._reset_device_timer_window()
        if not self.current_scheduler_metrics_enabled:
            return
        if self.scheduler_status_logger is not None:
            self.scheduler_status_logger.maybe_dump(
                self.scheduler.running_batch, self.scheduler.waiting_queue
            )
        # The running-reqs gauge holds the last batch report until the next
        # one (on PD prefill that is the last forward-batch snapshot, which
        # no later report zeroes). If it disagrees with running_batch -- the
        # true idle value -- publish now instead of waiting out the window.
        gauge_stale = self.stats.num_running_reqs.total != len(
            self.scheduler.running_batch.reqs
        )
        if (
            not gauge_stale
            and not is_fwd_occupancy_stale
            and time.perf_counter() <= self.metrics_collector.last_log_time + 30
        ):
            return

        self.scheduler.pool_stats_observer.get_pool_stats().update_scheduler_stats(
            self.stats
        )
        self.stats.num_streaming_sessions = (
            self.scheduler.pool_stats_observer.streaming_session_count()
        )
        self.stats.streaming_session_held_tokens = (
            self.scheduler.pool_stats_observer.session_held_tokens()
        )

        priority_enabled = self.scheduler.enable_priority_scheduling
        self.stats.num_running_reqs = QueueCount.from_reqs(
            self.scheduler.running_batch.reqs, priority_enabled
        )
        self.stats.gen_throughput = 0
        # The cap can change while idle, through /set_internal_state.
        self._calculate_utilization()
        self._update_queue_stats(priority_enabled)
        if self.scheduler.disaggregation_mode == DisaggregationMode.DECODE:
            self._update_decode_queue_stats(priority_enabled)
        # Host pools change without a batch (e.g. /flush_cache); refresh before
        # publishing so the gauges do not hold the last batch's values.
        self._log_hicache_stats()
        self.metrics_collector.log_stats(self.stats)
        self.scheduler.kv_events_publisher.emit_kv_metrics()
