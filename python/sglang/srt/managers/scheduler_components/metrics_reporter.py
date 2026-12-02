from __future__ import annotations

import dataclasses
import logging
import math
import tempfile
import time
import types
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple, Union

import msgspec

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import EPLB_BALANCEDNESS_WINDOW_SIZES
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_busy_clock import (
    PrefillBusyClock,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.shortest_prefill_load import ShortestPrefillLoadScaling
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
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler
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
_DEVICE_TIMER_FIFO_MAXLEN = 256
_DEVICE_TIMER_FIFO_MAX_AGE_S = 5.0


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


def _prefill_mm_encoder_terms(
    batch: ScheduleBatch,
    vit_linear_flops_per_patch: float,
    vit_attn_dot_flops_coeff: float,
    vit_weight_read_bytes_once: float,
    audio_encoder_flops_per_item: float,
    audio_encoder_weight_read_bytes_once: float,
) -> Tuple[float, float]:
    """Additive vision/audio encoder FLOPs and one-time weight-read bytes for this
    prefill chunk. Each multimodal item is charged exactly once, in whichever
    chunk's [prefix_len, prefix_len + extend_len) window contains its first
    token (via item.offsets) -- req.multimodal_inputs persists unchanged across
    a request's later chunks under chunked prefill, so a naive per-chunk scan
    would otherwise recharge the same item's encoder cost more than once."""
    if (
        vit_linear_flops_per_patch == 0.0
        and vit_attn_dot_flops_coeff == 0.0
        and vit_weight_read_bytes_once == 0.0
        and audio_encoder_flops_per_item == 0.0
        and audio_encoder_weight_read_bytes_once == 0.0
    ):
        return 0.0, 0.0

    vit_linear_patches = 0.0
    vit_attn_pairs = 0.0
    audio_item_count = 0
    has_vision_item = False
    has_audio_item = False

    for req, prefix_len, extend_len in zip(
        getattr(batch, "reqs", None) or [], batch.prefix_lens, batch.extend_lens
    ):
        mm_inputs = getattr(req, "multimodal_inputs", None)
        if mm_inputs is None:
            continue
        for item in mm_inputs.mm_items:
            offsets = getattr(item, "offsets", None)
            if offsets and not (
                prefix_len <= offsets[0][0] < prefix_len + extend_len
            ):
                continue
            if item.is_audio():
                audio_item_count += 1
                has_audio_item = True
            elif item.is_image() or item.is_video():
                grid_thw = getattr(
                    item,
                    "image_grid_thw" if item.is_image() else "video_grid_thw",
                    None,
                )
                if grid_thw is None:
                    continue
                has_vision_item = True
                for row in grid_thw:
                    t, h, w = (int(x) for x in row)
                    vit_linear_patches += t * h * w
                    vit_attn_pairs += t * (h * w) ** 2

    flops = (
        vit_linear_patches * vit_linear_flops_per_patch
        + vit_attn_pairs * vit_attn_dot_flops_coeff
        + audio_item_count * audio_encoder_flops_per_item
    )
    read_bytes = (
        vit_weight_read_bytes_once if has_vision_item else 0.0
    ) + (audio_encoder_weight_read_bytes_once if has_audio_item else 0.0)
    return flops, read_bytes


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


@dataclass(kw_only=True)
class SchedulerMetricsReporter:
    scheduler: Scheduler
    metrics_collector_context: SchedulerMetricsCollectorContext
    metrics_collector: Optional[SchedulerMetricsCollector]
    num_retracted_reqs: int = 0
    num_paused_reqs: int = 0
    # Runs whether or not metrics are enabled.
    prefill_busy_clock: PrefillBusyClock = dataclasses.field(
        default_factory=PrefillBusyClock
    )
    # Set by the scheduler once its policy exists; None when load scaling is off.
    shortest_prefill_load_scaling: Optional[ShortestPrefillLoadScaling] = None

    def __post_init__(self) -> None:
        self.enable_metrics = self.metrics_collector_context.enable_metrics
        self.is_stats_logging_rank = (
            self.metrics_collector_context.is_stats_logging_rank
        )
        self.current_scheduler_metrics_enabled = (
            self.metrics_collector_context.current_scheduler_metrics_enabled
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
        # FIFO of (recorded-at, GPU elapsed seconds) per completed forward, by
        # category; drained by _consume_device_gpu_time for _prefill_sol_suffix.
        self._device_timer_elapsed_by_category: Dict[
            str, Deque[Tuple[float, float]]
        ] = defaultdict(lambda: deque(maxlen=_DEVICE_TIMER_FIFO_MAXLEN))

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
                # Only append for "extend", and only when report_prefill_stats()
                # can actually reach _consume_device_gpu_time to drain it.
                if (
                    kwargs.get("category") == "extend"
                    and self.enable_mfu_metrics
                    and (
                        self.is_stats_logging_rank
                        or self.current_scheduler_metrics_enabled
                    )
                ):
                    self._device_timer_elapsed_by_category["extend"].append(
                        (time.perf_counter(), kwargs["t"])
                    )
                if self.enable_metrics:
                    self.metrics_collector.increment_forward_execution_seconds(**kwargs)

            self.forward_pass_device_timer = DeviceTimer(
                reporter=_wrap_execution_reporter,
            )
        self.scheduler_stage_metrics = SchedulerStageMetricsRecorder(
            enabled=self.enable_metrics,
            query_forward_active=(
                self.forward_pass_device_timer.is_active
                if self.enable_metrics and self.forward_pass_device_timer is not None
                else None
            ),
        )

        self._init_fpm()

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
            and get_parallel().attn_tp_rank == 0
            and get_parallel().pp_rank == get_parallel().pp_size - 1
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
        # Per-layer attention/MLP/Mamba split for hybrid architectures (dedicated
        # vs. bundled FFN labeling, see has_dedicated_ffn_layers below).
        layers_block_type = getattr(hf_text_config, "layers_block_type", None)
        _EXCLUSIVE_HYBRID_BLOCK_TYPES = {"mamba", "attention", "mlp", "moe"}
        # Whether the dedicated-FFN layers are actually routed MoE, per the
        # layer-type labels -- not hf_text_config's moe fields, which a config
        # class may default to MoE-shaped values regardless of a checkpoint's
        # real layers_block_type (e.g. NemotronHConfig). None means unknown,
        # defer to hf_text_config (prior behavior).
        layer_types_confirm_moe = None
        if (
            layers_block_type
            and set(layers_block_type) <= _EXCLUSIVE_HYBRID_BLOCK_TYPES
        ):
            num_attn_layers = float(layers_block_type.count("attention"))
            has_dedicated_ffn_layers = any(
                t in ("mlp", "moe") for t in layers_block_type
            )
            num_mlp_layers = (
                float(layers_block_type.count("mlp") + layers_block_type.count("moe"))
                if has_dedicated_ffn_layers
                else num_layers
            )
            if has_dedicated_ffn_layers:
                layer_types_confirm_moe = "moe" in layers_block_type
        else:
            # Check model_config (sglang-computed) before hf_text_config (native field).
            full_attention_layer_ids = getattr(
                model_config, "full_attention_layer_ids", None
            )
            if full_attention_layer_ids is None:
                full_attention_layer_ids = getattr(
                    hf_text_config, "full_attention_layer_ids", None
                )
            if full_attention_layer_ids is None:
                # No hybrid metadata is also the normal state for plain dense
                # models, where this fallback is correct, not degraded -- debug,
                # not warning, since we can't tell the two cases apart here.
                logger.debug(
                    "Could not determine hybrid attention/MLP layer split for "
                    "model %s (no recognized layers_block_type convention and "
                    "no full_attention_layer_ids on model_config or "
                    "hf_text_config); estimated MFU/MBU metrics will assume "
                    "every layer is a full attention+MLP transformer layer, "
                    "which may be inaccurate for hybrid architectures.",
                    getattr(model_config, "model_path", type(model_config).__name__),
                )
            num_attn_layers = (
                float(len(full_attention_layer_ids))
                if full_attention_layer_ids is not None
                else num_layers
            )
            num_mlp_layers = num_layers

        if layer_types_confirm_moe is None:
            # Dense siblings of a shared MoE-defaulting config class (e.g.
            # Qwen3.5-9B's Qwen3_5TextConfig extends Qwen3NextConfig, which
            # hardcodes num_experts_per_tok=10/moe_intermediate_size=512/
            # num_experts=512) can't be disambiguated via layers_block_type
            # the way NemotronH is -- key off the architecture name instead.
            _DENSE_ARCHITECTURES_WITH_UNRELIABLE_MOE_DEFAULTS = {
                "Qwen3_5ForConditionalGeneration",
            }
            model_architectures = (
                getattr(getattr(model_config, "hf_config", None), "architectures", None)
                or []
            )
            if any(
                arch in _DENSE_ARCHITECTURES_WITH_UNRELIABLE_MOE_DEFAULTS
                for arch in model_architectures
            ):
                layer_types_confirm_moe = False

        # Pure Mamba/SSM stacks have no MLP sublayer; zero both rather than
        # fabricating FFN cost from intermediate_size (the SSM expand dim there).
        if getattr(model_config, "attention_arch", None) == AttentionArch.SSM:
            num_mlp_layers = 0.0
            num_attn_layers = 0.0

        head_dim = float(getattr(model_config, "head_dim", 0))
        num_attn_heads = float(
            model_config.get_num_attention_heads(get_parallel().tp_size)
        )
        num_kv_heads = float(model_config.get_num_kv_heads(get_parallel().tp_size))
        intermediate_size = getattr(hf_text_config, "intermediate_size", None)
        if intermediate_size is None:
            intermediate_size = getattr(hf_text_config, "ffn_hidden_size", 0)
        raw_intermediate_size = float(intermediate_size)
        intermediate_size = raw_intermediate_size / max(1, get_parallel().tp_size)

        dtype_num_bytes = getattr(model_config.dtype, "itemsize", None)
        if dtype_num_bytes is None:
            dtype_num_bytes = 2
        # Keep this estimator lightweight and consistent with current server dtype.
        # KV cache quantization-aware bytes can be added in a follow-up.
        act_bytes = float(dtype_num_bytes)
        w_bytes = float(dtype_num_bytes)
        cache_bytes = float(dtype_num_bytes)

        # Weight-only quantization (GPTQ/AWQ/compressed-tensors): derive the
        # compression ratio from the weight bit-width, not global_compression_ratio
        # (a whole-model average that understates the matmul-weight savings).
        hf_quant_config = getattr(model_config, "hf_quant_config", None) or {}
        weight_bits = (
            hf_quant_config.get("bits")
            or hf_quant_config.get("num_bits")
            or hf_quant_config.get("w_bit")
        )
        if weight_bits is None:
            for group in (hf_quant_config.get("config_groups") or {}).values():
                weight_bits = (group or {}).get("weights", {}).get("num_bits")
                if weight_bits:
                    break
        weight_compression_ratio = (
            (dtype_num_bytes * 8) / float(weight_bits) if weight_bits else None
        )
        if weight_compression_ratio and weight_compression_ratio > 1:
            w_bytes = float(dtype_num_bytes) / float(weight_compression_ratio)

        # MLA has a shared per-token KV latent (not per-head K/V like GQA).
        is_mla = getattr(model_config, "attention_arch", None) == AttentionArch.MLA
        if is_mla and num_attn_heads > 0:
            kv_lora_rank = float(getattr(model_config, "kv_lora_rank", 0) or 0)
            qk_rope_head_dim = float(getattr(model_config, "qk_rope_head_dim", 0) or 0)
            qk_nope_head_dim = getattr(model_config, "qk_nope_head_dim", None)
            qk_nope_head_dim = (
                float(qk_nope_head_dim)
                if qk_nope_head_dim is not None
                else max(0.0, head_dim - qk_rope_head_dim)
            )
            v_head_dim = getattr(model_config, "v_head_dim", None)
            v_head_dim = (
                float(v_head_dim)
                if v_head_dim is not None
                else hidden_size / num_attn_heads
            )
            qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
            q_lora_rank = float(getattr(hf_text_config, "q_lora_rank", 0) or 0)

            if q_lora_rank > 0:
                q_proj_flops = 2.0 * hidden_size * q_lora_rank + 2.0 * q_lora_rank * (
                    num_attn_heads * qk_head_dim
                )
                q_proj_weight_elems = hidden_size * q_lora_rank + q_lora_rank * (
                    num_attn_heads * qk_head_dim
                )
            else:
                q_proj_flops = 2.0 * hidden_size * num_attn_heads * qk_head_dim
                q_proj_weight_elems = hidden_size * num_attn_heads * qk_head_dim

            kv_a_dim = kv_lora_rank + qk_rope_head_dim
            kv_a_proj_flops = 2.0 * hidden_size * kv_a_dim
            kv_a_proj_weight_elems = hidden_size * kv_a_dim
            kv_b_out_dim = num_attn_heads * (qk_nope_head_dim + v_head_dim)
            kv_b_proj_flops = 2.0 * kv_lora_rank * kv_b_out_dim
            kv_b_proj_weight_elems = kv_lora_rank * kv_b_out_dim
            o_proj_flops = 2.0 * num_attn_heads * v_head_dim * hidden_size
            o_proj_weight_elems = num_attn_heads * v_head_dim * hidden_size

            attn_linear_flops = (
                q_proj_flops + kv_a_proj_flops + kv_b_proj_flops + o_proj_flops
            )
            attn_linear_weight_elems_per_layer = (
                q_proj_weight_elems
                + kv_a_proj_weight_elems
                + kv_b_proj_weight_elems
                + o_proj_weight_elems
            )
            attn_dot_flops_per_layer = 2.0 * num_attn_heads * (qk_head_dim + v_head_dim)
            kv_cache_elems_per_token_per_layer = kv_a_dim
        else:
            attn_linear_flops = (
                2.0 * hidden_size * head_dim * (num_attn_heads + 2.0 * num_kv_heads)
                + 2.0 * hidden_size * head_dim * num_attn_heads
            )
            attn_linear_weight_elems_per_layer = attn_linear_flops / 2.0
            attn_dot_flops_per_layer = 4.0 * num_attn_heads * head_dim
            kv_cache_elems_per_token_per_layer = 2.0 * num_kv_heads * head_dim

        # MoE FFN: num_experts_per_tok routed experts (+ shared experts) at
        # moe_intermediate_size, not the dense intermediate_size.
        moe_tp_size = max(1, get_parallel().moe_tp_size)
        moe_intermediate_size = getattr(hf_text_config, "moe_intermediate_size", None)
        num_experts_per_tok = getattr(hf_text_config, "num_experts_per_tok", None)
        if moe_intermediate_size is None and num_experts_per_tok:
            total_experts = (
                getattr(hf_text_config, "num_experts", None)
                or getattr(hf_text_config, "num_local_experts", None)
                or getattr(hf_text_config, "n_routed_experts", None)
            )
            if total_experts:
                moe_intermediate_size = raw_intermediate_size
        if (
            moe_intermediate_size
            and num_experts_per_tok
            and layer_types_confirm_moe is not False
        ):
            moe_intermediate_size = float(moe_intermediate_size) / moe_tp_size
            shared_expert_count = float(
                getattr(hf_text_config, "n_shared_experts", None)
                or getattr(hf_text_config, "num_shared_experts", None)
                or getattr(hf_text_config, "moe_num_shared_experts", None)
                or 0
            )
            active_expert_units = float(num_experts_per_tok) + shared_expert_count
            # MoE experts are gated (SwiGLU) for every architecture special-cased here.
            mlp_weight_mult = 3.0
            mlp_flops = 6.0 * hidden_size * moe_intermediate_size * active_expert_units
            mlp_weight_elems_per_layer = (
                mlp_weight_mult
                * hidden_size
                * moe_intermediate_size
                * active_expert_units
            )
            ffn_act_intermediate_size = moe_intermediate_size * active_expert_units
        else:
            # Gated (3-matrix SwiGLU) vs. plain 2-matrix FFN; keyed off architecture
            # since hidden_act alone can't distinguish them. Default to gated.
            _NON_GATED_MLP_ARCHITECTURES = {
                "GPT2LMHeadModel",
                "GPTBigCodeForCausalLM",
                "Starcoder2ForCausalLM",
                "ApertusForCausalLM",
                "ArceeForCausalLM",
                "OPTForCausalLM",
                "PhiForCausalLM",
                "NemotronHForCausalLM",
            }
            model_architectures = (
                getattr(getattr(model_config, "hf_config", None), "architectures", None)
                or []
            )
            is_gated_mlp = not any(
                arch in _NON_GATED_MLP_ARCHITECTURES for arch in model_architectures
            )
            mlp_flop_mult = 6.0 if is_gated_mlp else 4.0
            mlp_weight_mult = 3.0 if is_gated_mlp else 2.0
            mlp_flops = (
                mlp_flop_mult * hidden_size * intermediate_size
                if intermediate_size > 0
                else 0.0
            )
            mlp_weight_elems_per_layer = (
                mlp_weight_mult * hidden_size * intermediate_size
                if intermediate_size > 0
                else 0.0
            )
            ffn_act_intermediate_size = intermediate_size

        self._linear_flops_per_token = max(
            0.0, attn_linear_flops * num_attn_layers + mlp_flops * num_mlp_layers
        )

        # Attention dot-product FLOPs coefficient to multiply token-context product.
        self._attn_dot_flops_coeff = attn_dot_flops_per_layer * num_attn_layers

        # KV cache bytes per generated token (num_attn_layers, not num_layers).
        self._kv_cache_bytes_per_token = (
            kv_cache_elems_per_token_per_layer * num_attn_layers * cache_bytes
        )

        # Weight read bytes per token.
        self._weight_read_bytes_per_token = (
            attn_linear_weight_elems_per_layer * w_bytes * num_attn_layers
            + mlp_weight_elems_per_layer * w_bytes * num_mlp_layers
        )

        # Activation movement bytes per token (coarse approximation). The
        # qkv/attention terms scale with the attention layer count; the FFN
        # term scales with the MLP layer count -- same split as the weight-
        # read/KV-cache bytes above, not the unsplit total layer count.
        self._qkv_act_bytes_per_token = (
            hidden_size * act_bytes * num_attn_layers
            + (num_attn_heads + 2.0 * num_kv_heads)
            * head_dim
            * act_bytes
            * num_attn_layers
            + head_dim * num_attn_heads * act_bytes * num_attn_layers
            + hidden_size * act_bytes * num_attn_layers
        )
        self._ffn_act_bytes_per_token = (
            mlp_weight_mult * ffn_act_intermediate_size * act_bytes * num_mlp_layers
            if ffn_act_intermediate_size > 0
            else 0.0
        )

        # Prefill reads Q/K/V activations from on-device memory.
        self._prefill_attn_act_read_per_token = (
            (num_attn_heads + 2.0 * num_kv_heads)
            * head_dim
            * act_bytes
            * num_attn_layers
        )

        # Decode reads Q from activation memory; K/V reads are from KV cache.
        self._decode_q_read_bytes_per_token = (
            num_attn_heads * head_dim * act_bytes * num_attn_layers
        )

        self._init_estimated_mm_encoder_perf_constants(w_bytes)

    def _init_estimated_mm_encoder_perf_constants(self, w_bytes: float) -> None:
        """Vision/audio encoder FLOPs/bytes constants, additive to the text-decoder
        constants above. Narrowly scoped to the Qwen2-VL/2.5-VL/3-VL vision-tower
        family (also reused unmodified by sarashina2_vision/points_v15_chat) and
        Qwen2-Audio's audio encoder -- see SGLANGT-2104. Zero for every other model.
        """
        model_config = self.scheduler.model_config
        hf_config = getattr(model_config, "hf_config", None)
        vision_config = getattr(hf_config, "vision_config", None)
        audio_config = getattr(hf_config, "audio_config", None)
        model_architectures = getattr(hf_config, "architectures", None) or []

        self._vit_linear_flops_per_patch = 0.0
        self._vit_attn_dot_flops_coeff = 0.0
        self._vit_weight_read_bytes_once = 0.0
        if vision_config is None:
            logger.debug(
                "model %s has no vision_config on hf_config; estimated MFU/MBU "
                "will not account for a vision encoder tower, which is expected "
                "for non-multimodal models.",
                getattr(model_config, "model_path", type(model_config).__name__),
            )
        else:
            # Qwen2-VL (and its direct reuses, sarashina2_vision/points_v15_chat)
            # size vision blocks off embed_dim, using hidden_size only as the
            # patch-merger's output width. Qwen2.5-VL/Qwen3-VL have no embed_dim
            # and size blocks off hidden_size directly.
            vit_hidden_size = getattr(vision_config, "embed_dim", None)
            if vit_hidden_size is None:
                vit_hidden_size = getattr(vision_config, "hidden_size", 0)
            vit_hidden_size = float(vit_hidden_size or 0)
            vit_num_heads = float(getattr(vision_config, "num_heads", 0) or 0)
            vit_depth = float(getattr(vision_config, "depth", 0) or 0)
            vit_intermediate_size = getattr(vision_config, "intermediate_size", None)
            if vit_intermediate_size is None:
                # Qwen2-VL has no intermediate_size field; derive it from mlp_ratio.
                mlp_ratio = float(getattr(vision_config, "mlp_ratio", 4.0) or 4.0)
                vit_intermediate_size = vit_hidden_size * mlp_ratio
            vit_intermediate_size = float(vit_intermediate_size or 0)

            if vit_hidden_size > 0 and vit_num_heads > 0 and vit_depth > 0:
                vit_head_dim = vit_hidden_size / vit_num_heads

                # Qwen2.5-VL's vision MLP is gated SwiGLU (gate_proj/up_proj/
                # down_proj); the rest of the family is plain 2-matrix (fc1/fc2).
                _GATED_VISION_MLP_ARCHITECTURES = {
                    "Qwen2_5_VLForConditionalGeneration"
                }
                is_vision_mlp_gated = any(
                    arch in _GATED_VISION_MLP_ARCHITECTURES
                    for arch in model_architectures
                )
                vit_mlp_flop_mult = 6.0 if is_vision_mlp_gated else 4.0
                vit_mlp_weight_mult = 3.0 if is_vision_mlp_gated else 2.0

                # Full MHA throughout this vision-tower family (no GQA reduction).
                vit_attn_linear_flops_per_layer = (
                    8.0 * vit_hidden_size * vit_hidden_size
                )
                vit_attn_linear_weight_elems_per_layer = (
                    4.0 * vit_hidden_size * vit_hidden_size
                )
                vit_mlp_flops_per_layer = (
                    vit_mlp_flop_mult * vit_hidden_size * vit_intermediate_size
                )
                vit_mlp_weight_elems_per_layer = (
                    vit_mlp_weight_mult * vit_hidden_size * vit_intermediate_size
                )

                self._vit_linear_flops_per_patch = vit_depth * (
                    vit_attn_linear_flops_per_layer + vit_mlp_flops_per_layer
                )
                # Caller sums t * (h*w)**2 across grid rows (not (t*h*w)**2 for
                # the whole item): each temporal frame attends only within itself,
                # not across frames (see utils.py's compute_cu_seqlens_from_grid_numpy).
                # Exact for images (t=1); for multi-frame video this also ignores
                # Qwen2.5-VL's windowed-attention layers, treating every layer as
                # full per-frame attention -- a documented approximation, since
                # this file has no existing sliding-window-attention modeling.
                self._vit_attn_dot_flops_coeff = vit_depth * (
                    4.0 * vit_num_heads * vit_head_dim
                )
                self._vit_weight_read_bytes_once = (
                    vit_depth
                    * (
                        vit_attn_linear_weight_elems_per_layer
                        + vit_mlp_weight_elems_per_layer
                    )
                    * w_bytes
                )

        self._audio_encoder_flops_per_item = 0.0
        self._audio_encoder_weight_read_bytes_once = 0.0
        if (
            audio_config is None
            and "Qwen2AudioForConditionalGeneration" in model_architectures
        ):
            # Mirror qwen2_audio.py's own HF-default fallback construction, so a
            # partially-populated config doesn't silently zero out this term.
            audio_config = types.SimpleNamespace(
                num_mel_bins=128,
                num_hidden_layers=32,
                hidden_size=1280,
                num_attention_heads=20,
                intermediate_size=5120,
                max_source_positions=1500,
            )
        if audio_config is not None:
            audio_hidden = float(getattr(audio_config, "hidden_size", 0) or 0)
            audio_heads = float(
                getattr(audio_config, "num_attention_heads", 0) or 0
            )
            audio_intermediate = float(
                getattr(audio_config, "intermediate_size", 0) or 0
            )
            audio_layers = float(getattr(audio_config, "num_hidden_layers", 0) or 0)
            audio_positions = float(
                getattr(audio_config, "max_source_positions", 1500) or 1500
            )
            audio_mel_bins = float(getattr(audio_config, "num_mel_bins", 128) or 128)

            if audio_hidden > 0 and audio_heads > 0 and audio_layers > 0:
                audio_head_dim = audio_hidden / audio_heads
                # Qwen2-Audio force-pads/truncates every clip to a fixed 30s mel
                # window. conv1 stride=1, conv2 stride=2 are Qwen2AudioEncoder
                # architecture constants, not config fields.
                mel_frames = 2.0 * audio_positions

                conv1_flops = 2.0 * mel_frames * 3.0 * audio_mel_bins * audio_hidden
                conv2_flops = 2.0 * audio_positions * 3.0 * audio_hidden * audio_hidden
                audio_attn_linear_flops_per_layer = 8.0 * audio_hidden * audio_hidden
                audio_attn_linear_weight_elems_per_layer = (
                    4.0 * audio_hidden * audio_hidden
                )
                # Non-gated (fc1/fc2) MLP; bidirectional (no causal mask) full MHA.
                audio_mlp_flops_per_layer = 4.0 * audio_hidden * audio_intermediate
                audio_mlp_weight_elems_per_layer = 2.0 * audio_hidden * audio_intermediate

                self._audio_encoder_flops_per_item = (
                    conv1_flops
                    + conv2_flops
                    + audio_layers
                    * (audio_attn_linear_flops_per_layer + audio_mlp_flops_per_layer)
                    * audio_positions
                    + audio_layers
                    * (4.0 * audio_heads * audio_head_dim)
                    * (audio_positions**2)
                )
                self._audio_encoder_weight_read_bytes_once = (
                    audio_layers
                    * (
                        audio_attn_linear_weight_elems_per_layer
                        + audio_mlp_weight_elems_per_layer
                    )
                    * w_bytes
                )

    def _estimate_prefill_perf(self, batch) -> Tuple[float, float, float]:
        if batch is None or batch.extend_lens is None:
            return 0.0, 0.0, 0.0
        tokens = max(0, int(sum(batch.extend_lens)))
        if tokens == 0:
            return 0.0, 0.0, 0.0

        context_product = float(_prefill_attention_pairs(batch))
        mm_flops, mm_read_bytes = _prefill_mm_encoder_terms(
            batch,
            self._vit_linear_flops_per_patch,
            self._vit_attn_dot_flops_coeff,
            self._vit_weight_read_bytes_once,
            self._audio_encoder_flops_per_item,
            self._audio_encoder_weight_read_bytes_once,
        )
        flops = (
            tokens * self._linear_flops_per_token
            + self._attn_dot_flops_coeff * context_product
            + mm_flops
        )

        # The chunk's queries share one pass over the cached prefix, so charge the
        # prefix KV once per chunk -- not once per query-key pair.
        prefix_kv_tokens = float(sum(batch.prefix_lens))
        read_bytes = (
            self._weight_read_bytes_per_token
            + tokens * self._qkv_act_bytes_per_token
            + tokens * self._prefill_attn_act_read_per_token
            + prefix_kv_tokens * self._kv_cache_bytes_per_token
            + mm_read_bytes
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
            self._weight_read_bytes_per_token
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

    def _consume_device_gpu_time(self, category: str) -> Optional[float]:
        """Pop the next FIFO-ordered per-forward GPU elapsed time (seconds) for
        `category`, discarding stale entries. Returns None if unavailable."""
        if self.forward_pass_device_timer is None:
            return None
        # Poll completed events before reading, without synchronizing.
        self.forward_pass_device_timer._report()
        queue = self._device_timer_elapsed_by_category.get(category)
        if not queue:
            return None
        now = time.perf_counter()
        while queue:
            recorded_at, elapsed = queue.popleft()
            if now - recorded_at <= _DEVICE_TIMER_FIFO_MAX_AGE_S:
                return elapsed
        return None

    def _prefill_sol_suffix(self, batch, elapsed_s: float) -> str:
        """Device-timer-based replacement for the wall-clock `est. prefill
        TFLOPS/s` estimate: divides by this forward's own GPU time instead of
        the inter-log-line gap. Falls back to "" when the device timer is
        unavailable, letting the caller use the wall-clock estimate."""
        device_elapsed_s = self._consume_device_gpu_time("extend")
        if device_elapsed_s is None or device_elapsed_s <= 0:
            return ""
        flops, _, _ = self._estimate_prefill_perf(batch)
        tflops_per_s = flops / device_elapsed_s / 1e12
        return f", est. prefill TFLOPS/s (per GPU): {tflops_per_s:.2f}"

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
            spec_accept_length = self.spec_num_accept_tokens / self.spec_num_forward_ct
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
            if self.scheduler.spec_algorithm.is_dspark():
                draft_worker = self.scheduler.draft_worker
                if draft_worker is not None:
                    estimate_suffix = draft_worker.block_accept_estimate_log_suffix()
                    if estimate_suffix:
                        msg += f"{estimate_suffix}, "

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
            # Get LoRA memory pool stats
            lora_manager = self.scheduler.tp_worker.model_runner.lora_manager
            if lora_manager is None or lora_manager.memory_pool is None:
                return

            mem_pool = lora_manager.memory_pool
            slots_total = mem_pool.max_loras_per_batch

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

            # Count active adapters (excluding None for base model)
            slots_used = len(active_lora_ids)
            utilization = slots_used / slots_total if slots_total > 0 else 0.0

            # Update stats
            self.stats.lora_pool_slots_used = slots_used
            self.stats.lora_pool_slots_total = slots_total
            self.stats.lora_pool_utilization = utilization

        except Exception as e:
            logger.warning(f"Failed to update LoRA metrics: {e}")

    def _calculate_utilization(self):
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            self.stats.utilization = -1
        else:
            # TODO: max_running_requests_under_SLO has no setter — sglang:utilization stuck at 0 (regressed #22713).
            max_under_slo = getattr(
                self.scheduler, "max_running_requests_under_SLO", None
            )
            if max_under_slo is not None and max_under_slo > 0:
                self.stats.utilization = max(
                    self.stats.num_running_reqs.total / max_under_slo,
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
        self.prefill_busy_clock.mark_busy(event_ns)
        if self.scheduler.enable_fpm:
            self.scheduler._fpm_publisher.set_idle(False)
        self._record_scheduler_time(is_idle=False, event_ns=event_ns)

    def record_scheduler_idle(self) -> None:
        """Start CPU-side idle at the current monotonic time."""
        now_ns = self.prefill_busy_clock.mark_idle()
        if self.scheduler.enable_fpm:
            self.scheduler._fpm_publisher.set_idle(True)
        self._record_scheduler_time(is_idle=True, event_ns=now_ns)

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

    def _update_shortest_prefill_load_stats(self, has_waiting: bool) -> None:
        load = self.shortest_prefill_load_scaling
        if load is None:
            return
        policy = self.scheduler.policy
        # The policy refreshes the backlog only on passes that have prefill work,
        # so it holds its last value once the queue drains.
        backlog = (
            policy.shortest_prefill_backlog
            if has_waiting or self.scheduler.chunked_req is not None
            else 0
        )
        budget = load.token_budget(
            backlog,
            page_size=self.scheduler.page_size,
            align=self.scheduler.truncation_align_size,
        )
        self.stats.shortest_prefill_backlog_tokens = backlog
        self.stats.shortest_prefill_class_boundary_tokens = load.class_boundary(backlog)
        self.stats.shortest_prefill_token_budget = (
            load.chunk_tokens if budget is None else budget
        )

    def _update_queue_stats(self, priority_enabled: bool) -> None:
        lists = self.scheduler.request_lists()
        self.stats.num_queue_reqs = QueueCount.from_reqs(
            lists[ListKind.WAITING], priority_enabled
        )
        self.stats.num_grammar_queue_reqs = len(lists[ListKind.GRAMMAR])
        self._update_shortest_prefill_load_stats(bool(lists[ListKind.WAITING]))
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            self.stats.num_prefill_bootstrap_queue_reqs = QueueCount.from_reqs(
                lists[ListKind.PD_BOOTSTRAP], priority_enabled
            )
            self.stats.num_prefill_inflight_queue_reqs = QueueCount.from_reqs(
                lists[ListKind.PD_SENDING], priority_enabled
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
        self._update_queue_stats(priority_enabled)
        if self.scheduler.disaggregation_mode == DisaggregationMode.DECODE:
            self._update_decode_queue_stats(priority_enabled)
        # Host pools change without a batch (e.g. /flush_cache); refresh before
        # publishing so the gauges do not hold the last batch's values.
        self._log_hicache_stats()
        self.metrics_collector.log_stats(self.stats)
        self.scheduler.kv_events_publisher.emit_kv_metrics()
