import dataclasses
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import get_bool_env_var

if TYPE_CHECKING:
    from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector

_DEBUG_LOG = get_bool_env_var("SGLANG_PREFILL_DELAYER_DEBUG_LOG")

logger = logging.getLogger(__name__)


class RecentPrefillBatchSizeTracker:
    """Track the largest of the latest non-empty prefill attempts.

    The default window keeps 16 attempts. Successful admissions use their
    actual batch size; rejected attempts use a conservative local estimate.
    Decode-only and idle scheduler passes do not age the high-watermark.
    """

    def __init__(self, window_size: int = 16):
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        self._recent_attempt_sizes = deque(maxlen=window_size)

    @property
    def max_prefill_bs(self) -> int:
        return max(self._recent_attempt_sizes, default=0)

    def observe_attempt(self, attempted_prefill_bs: int) -> int:
        if attempted_prefill_bs <= 0:
            raise ValueError(
                "attempted_prefill_bs must be positive for a non-empty attempt, "
                f"got {attempted_prefill_bs}"
            )
        self._recent_attempt_sizes.append(attempted_prefill_bs)
        return self.max_prefill_bs


@dataclass(frozen=True)
class _State:
    delayed_count: int = 0
    start_time: float = field(default_factory=time.perf_counter)

    def bump_delayed_count(self) -> "_State":
        return dataclasses.replace(self, delayed_count=self.delayed_count + 1)


class _NegotiateOutput(NamedTuple):
    next_state: Optional[_State]
    input_estimation: str
    output_allow: bool
    output_reason: str
    num_prefillable: int
    num_token_watermark_force_allow: int
    # Accumulated wait of the prefill being released on this pass. Carried
    # explicitly because `next_state` is None on every release path and thus
    # cannot convey it to the metrics observation.
    wait_forward_passes: int = 0
    wait_seconds: float = 0.0


COALESCE_REASONS = frozenset(
    {
        "interval",
        "no_decode",
        "kv_high",
        "ttft",
        "partial",
        "stall_unaligned",
        "align",
        "fill",
        "stall",
        "fill_wait",
        "barrier",
    }
)


@dataclass(frozen=True)
class CoalesceParams:
    dp_size: int
    chunk: int
    interval: int
    fill_ratio: float = 0.9
    stall_ticks: int = 10
    ttft_ticks: int = 200
    coalesce_disagg_prefill: bool = False

    @property
    def partial_ticks(self) -> int:
        return max(self.ttft_ticks // 2, 1)


@dataclass(frozen=True)
class CoalesceState:
    interval_remaining: int = 0
    hold_ticks: int = 0
    stall: int = 0
    prev_pending: int = 0
    prev_num_prefillable: int = 0
    prev_queue: int = 0


def decide_coalesce(
    state: CoalesceState,
    params: CoalesceParams,
    *,
    armed: bool,
    prefillable: Sequence[int],
    running: Sequence[int],
    pending: Sequence[int],
    queue: Sequence[int],
    partial: Sequence[int],
    kv_high: Sequence[int],
    force_release: bool = False,
    poll_empty: bool = False,
) -> Tuple[CoalesceState, bool, str]:
    """One coalesce tick from the DP-gathered per-rank state; identical on every rank.

    Decode interval, then must-fire bounds, then the alignment gate, then the fill goal
    (ATOM's prefill_delayer decision table without its cost gate).
    """
    remaining = params.interval if armed else state.interval_remaining
    num_prefillable = sum(1 for p in prefillable if p)
    running_decode = sum(running)
    group_pending = sum(min(p, params.chunk) for p, f in zip(pending, prefillable) if f)
    group_queue = sum(queue)
    work_changed = (
        group_pending > state.prev_pending
        or num_prefillable != state.prev_num_prefillable
        or group_queue > state.prev_queue
    )
    stall = 0 if work_changed else state.stall + 1
    base = dataclasses.replace(
        state,
        interval_remaining=max(remaining - 1, 0),
        stall=stall,
        prev_pending=group_pending,
        prev_num_prefillable=num_prefillable,
        prev_queue=group_queue,
    )

    def fire(reason: str):
        return dataclasses.replace(base, hold_ticks=0, stall=0), True, reason

    def hold(reason: str, count: bool = True):
        ticks = state.hold_ticks + 1 if count else state.hold_ticks
        return dataclasses.replace(base, hold_ticks=ticks), False, reason

    if force_release:
        return fire("barrier")
    if num_prefillable == 0:
        # PP can still receive a frame behind a running full chunk,
        # or advance bootstrap. Neither counts toward the fill target.
        if (
            poll_empty
            and state.hold_ticks < params.ttft_ticks
            and stall < params.stall_ticks
        ):
            return hold("fill_wait")
        return fire("")
    if remaining > 0 and running_decode > 0:
        return hold("interval", count=False)
    if running_decode == 0:
        if not params.coalesce_disagg_prefill or group_queue == 0:
            return fire("no_decode")
        if any(partial):
            return fire("partial")
    if any(k and f for k, f in zip(kv_high, prefillable)):
        return fire("kv_high")
    if state.hold_ticks >= params.ttft_ticks:
        return fire("ttft")
    if any(partial) and state.hold_ticks >= params.partial_ticks:
        return fire("partial")
    if num_prefillable < params.dp_size:
        unreachable = sum(1 for f, r in zip(prefillable, running) if not f and r == 0)
        if unreachable > 0 and stall >= params.stall_ticks:
            return fire("stall_unaligned")
        return hold("align")
    if group_pending >= params.fill_ratio * params.chunk * num_prefillable:
        return fire("fill")
    if stall >= params.stall_ticks:
        return fire("stall")
    return hold("fill_wait")


class PrefillDelayer:
    def __init__(
        self,
        max_delay_passes: int,
        token_usage_low_watermark: Optional[float],
        metrics_collector: Optional["SchedulerMetricsCollector"] = None,
        debug_log_enabled: bool = True,
        chunk_tokens: Optional[int] = None,
        decode_interval: int = 0,
    ):
        self._max_delay_passes = max_delay_passes
        self._token_usage_low_watermark = token_usage_low_watermark
        self._debug_log_enabled = _DEBUG_LOG and debug_log_enabled
        # Queue-based trigger is opt-in: activates only when queue_min_ratio
        # is explicitly set. Additive with the slot-based trigger.
        self._queue_min_ratio = get_schedule().prefill_delayer_queue_min_ratio
        # Fall back to 5000ms if unset; this is a local safety cap, not a
        # semantic default, so we don't surface it via ServerArgs.
        self._max_delay_ms = get_schedule().prefill_delayer_max_delay_ms
        if self._max_delay_ms is None:
            self._max_delay_ms = 5000.0
        self._queue_trigger_enabled = self._queue_min_ratio is not None
        self._prefill_max_requests = get_schedule().prefill_max_requests
        logger.info(
            f"PrefillDelayer initialized with "
            f"max_delay_passes={self._max_delay_passes} "
            f"token_usage_low_watermark={self._token_usage_low_watermark} "
            f"queue_min_ratio={self._queue_min_ratio} "
            f"max_delay_ms={self._max_delay_ms} "
            f"queue_trigger_enabled={self._queue_trigger_enabled}"
        )
        parallel = get_parallel()
        self.num_dp_ranks = parallel.num_dp_ranks
        self.attn_dp_enabled = parallel.attn_dp_enabled
        dp_size_dim = self.num_dp_ranks if self.attn_dp_enabled else 1

        schedule = get_schedule()
        self.coalesce = schedule.prefill_delayer_mode == "coalesce"
        self.pp_coalesce = self.coalesce and parallel.pp_size > 1
        assert self.coalesce or not schedule.disable_overlap_schedule, (
            "To use PrefillDelayer in legacy mode, disable_overlap_schedule must be False."
        )
        # Gather on CPU unless the overlap scheduler opts into NCCL.
        use_nccl = (
            not schedule.disable_overlap_schedule
            and envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
        )
        tp_group = parallel.tp_group
        if use_nccl:
            self._gather_group = tp_group.device_group
            self._gather_device = tp_group.device
        else:
            self._gather_group = tp_group.cpu_group
            self._gather_device = "cpu"

        # Fields packed per rank into the all-gather tensor: prefillable,
        # token_watermark_force_allow, running_batch, max_prefill_bs,
        # waiting_queue_len, queue_timeout_expired. The gather spans the TP
        # group, whose ranks are laid out DP-major over attn_cp_size * attn_tp_size.
        self._global_info_buffer = torch.empty(
            (dp_size_dim, parallel.attn_cp_size * parallel.attn_tp_size, 6),
            dtype=torch.int64,
            device=self._gather_device,
        )

        self._metrics_collector = metrics_collector

        self._curr_state: Optional[_State] = None
        self._holding = False
        self.skip_first_delayer = True

        if self.coalesce:
            if chunk_tokens is None or chunk_tokens <= 0:
                raise ValueError(
                    "--prefill-delayer-mode coalesce requires a positive prefill token budget"
                )
            disagg = get_disagg()
            coalesce_disagg_prefill = (
                disagg.disaggregation_mode == "prefill"
                and disagg.optimistic_prefill_attempts == 0
                and disagg.disaggregation_decode_allocation_policy == "early"
            )
            self._coalesce_params = CoalesceParams(
                dp_size=dp_size_dim,
                chunk=chunk_tokens,
                interval=decode_interval,
                fill_ratio=schedule.prefill_delayer_fill_ratio,
                stall_ticks=schedule.prefill_delayer_stall_ticks,
                ttft_ticks=schedule.prefill_delayer_ttft_ticks,
                coalesce_disagg_prefill=coalesce_disagg_prefill,
            )
            self._kv_high_watermark = schedule.prefill_delayer_kv_high_watermark
            self._coalesce_state = CoalesceState()
            self._coalesce_armed = False
            # Per rank: prefillable, running, pending tokens, waiting queue, partial, kv_high.
            # PP also gathers a veto and a reason to poll an empty slot.
            self._coalesce_buffer = torch.empty(
                (
                    dp_size_dim,
                    parallel.attn_cp_size * parallel.attn_tp_size,
                    8 if self.pp_coalesce else 6,
                ),
                dtype=torch.int64,
                device=self._gather_device,
            )
            logger.info(f"PrefillDelayer coalesce mode: {self._coalesce_params}")

    @property
    def is_holding(self) -> bool:
        """The last negotiation held prefill, including uncounted interval passes."""
        return self._holding

    def _negotiate_should_allow_prefill(
        self,
        local_prefillable: bool,
        token_usage: float,
        running_batch: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: int = 0,
        waiting_queue_len: int = 0,
    ) -> _NegotiateOutput:
        out = self._negotiate_should_allow_prefill_pure(
            prev_state=self._curr_state,
            local_prefillable=local_prefillable,
            token_usage=token_usage,
            running_batch=running_batch,
            max_prefill_bs=max_prefill_bs,
            max_running_requests=max_running_requests,
            waiting_queue_len=waiting_queue_len,
        )
        self._curr_state = out.next_state
        self._holding = not out.output_allow
        return out

    # (Almost) pure function, do not modify self state
    def _negotiate_should_allow_prefill_pure(
        self,
        prev_state: Optional[_State],
        local_prefillable: bool,
        token_usage: float,
        running_batch: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: int = 0,
        waiting_queue_len: int = 0,
    ) -> _NegotiateOutput:
        # Compute local states
        local_token_watermark_force_allow = (
            local_prefillable
            and ((x := self._token_usage_low_watermark) is not None)
            and (token_usage < x)
        )

        # Gather global states
        tp0_info = self._gather_info(
            local_prefillable=local_prefillable,
            local_token_watermark_force_allow=local_token_watermark_force_allow,
            running_batch=running_batch,
            max_prefill_bs=max_prefill_bs,
            waiting_queue_len=waiting_queue_len,
            queue_timeout_expired=(
                self._queue_trigger_enabled
                and prev_state is not None
                and (time.perf_counter() - prev_state.start_time) * 1000.0
                >= self._max_delay_ms
            ),
        )
        global_prefillable = tp0_info[:, 0]
        global_token_watermark_force_allow = tp0_info[:, 1]
        global_running_batch = tp0_info[:, 2]
        global_max_prefill_bs = tp0_info[:, 3]
        global_waiting_queue_len = tp0_info[:, 4]

        # Compute derived global states
        if global_prefillable.min().item() > 0:
            prefillable_status = "all"
        elif global_prefillable.max().item() == 0:
            prefillable_status = "none"
        else:
            prefillable_status = "mixed"
        global_exists_token_watermark_force_allow = (
            global_token_watermark_force_allow.max().item() > 0
        )
        debug_info = dict(
            input_estimation=prefillable_status,
            num_prefillable=global_prefillable.sum().item(),
            num_token_watermark_force_allow=global_token_watermark_force_allow.sum().item(),
        )

        # Wait accumulated so far, taken from prev_state. Release paths attach
        # this so the wait histograms observe the real value; delay paths leave
        # the defaults (0) since the wait isn't finished and isn't observed.
        wait_info = dict(
            wait_forward_passes=prev_state.delayed_count if prev_state else 0,
            wait_seconds=(
                (time.perf_counter() - prev_state.start_time) if prev_state else 0.0
            ),
        )

        # Compute outputs
        if prefillable_status == "all":
            # Safety valve: low KV usage means GPU is underutilized, skip
            # delay. Mirrors the check in the "mixed" branch.
            if global_exists_token_watermark_force_allow:
                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="token_watermark",
                    **debug_info,
                    **wait_info,
                )

            if not self.attn_dp_enabled:
                max_running_requests = (
                    max_running_requests + self.num_dp_ranks - 1
                ) // self.num_dp_ranks

            global_running_batch_max = int(global_running_batch.max().item())
            global_max_prefill_bs_max = int(global_max_prefill_bs.max().item())
            global_waiting_queue_max = int(global_waiting_queue_len.max().item())

            # Queue-based trigger: delay prefill until the waiting queue
            # reaches queue_min = min(running_req * ratio, max_prefill_bs),
            # capped by a wall-clock timeout to bound worst-case TTFT.
            # Targets workloads where decode requests finish one-at-a-time
            # and fragment prefill into many tiny batches.
            queue_condition = False
            if self._queue_trigger_enabled and global_running_batch_max > 0:
                queue_capacity = (
                    self._prefill_max_requests
                    if self._prefill_max_requests is not None
                    else global_max_prefill_bs_max
                )
                queue_min_effective = min(
                    int(global_running_batch_max * self._queue_min_ratio),
                    queue_capacity,
                )
                queue_condition = (
                    queue_min_effective > 0
                    and global_waiting_queue_max < queue_min_effective
                )
                if queue_condition and tp0_info[:, 5].max().item() > 0:
                    queue_condition = False

            slot_condition = (
                max_running_requests - global_running_batch_max
                < global_max_prefill_bs_max
            )

            if slot_condition or queue_condition:
                # When the "max_decode_bs - running_bs < max_prefill_bs" condition is met,
                # the first merge_batch causes the decoding to fail to reach the maximum batch size.
                if self.skip_first_delayer:
                    self.skip_first_delayer = False
                else:
                    # Bound the wait like the "mixed" branch: on a saturated
                    # engine slot_condition may never turn false, so cap the
                    # delay by max_delay_passes.
                    prev_delayed_count = prev_state.delayed_count if prev_state else 0
                    if prev_delayed_count < self._max_delay_passes - 1:
                        next_state = prev_state or _State()
                        next_state = next_state.bump_delayed_count()
                        return _NegotiateOutput(
                            next_state=next_state,
                            output_allow=False,
                            output_reason="delay",
                            **debug_info,
                        )
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="wait_timeout",
                        **debug_info,
                        **wait_info,
                    )
            exist_previous_wait = prev_state is not None
            return _NegotiateOutput(
                next_state=None,
                output_allow=True,
                output_reason="wait_success" if exist_previous_wait else "no_wait",
                **debug_info,
                **wait_info,
            )
        elif prefillable_status == "none":
            return _NegotiateOutput(
                next_state=None,
                # It does not matter whether we allow or not, thus we allow for simplicity
                output_allow=True,
                output_reason="",
                **debug_info,
                **wait_info,
            )
        elif prefillable_status == "mixed":
            if global_exists_token_watermark_force_allow:
                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="token_watermark",
                    **debug_info,
                    **wait_info,
                )

            prev_delayed_count = prev_state.delayed_count if prev_state else 0
            if prev_delayed_count < self._max_delay_passes - 1:
                next_state = prev_state or _State()
                next_state = next_state.bump_delayed_count()
                return _NegotiateOutput(
                    next_state=next_state,
                    output_allow=False,
                    output_reason="delay",
                    **debug_info,
                )
            else:
                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="wait_timeout",
                    **debug_info,
                    **wait_info,
                )
        else:
            raise NotImplementedError

    def _gather_info(
        self,
        local_prefillable: bool,
        local_token_watermark_force_allow: bool,
        running_batch: int = 0,
        max_prefill_bs: int = 0,
        waiting_queue_len: int = 0,
        queue_timeout_expired: bool = False,
    ):
        local_info = torch.tensor(
            [
                int(local_prefillable),
                int(local_token_watermark_force_allow),
                running_batch,
                max_prefill_bs,
                waiting_queue_len,
                int(queue_timeout_expired),
            ],
            device=self._gather_device,
            dtype=torch.int64,
        )
        all_gather_single(
            self._global_info_buffer.flatten(),
            local_info,
            group=self._gather_group,
        )
        tp0_info = self._global_info_buffer[:, 0, :]
        return tp0_info

    def arm_decode_interval(self) -> None:
        """A prefill ran on some DP rank this pass (the flag is DP-synchronized)."""
        self._coalesce_armed = True

    def negotiate_coalesce(
        self,
        *,
        local_prefillable: bool,
        running_batch: int,
        pending_tokens: int,
        waiting_queue_len: int,
        partial: bool,
        token_usage: float,
        force_release: bool = False,
        poll_empty: bool = False,
    ) -> _NegotiateOutput:
        local_info = torch.tensor(
            [
                int(local_prefillable),
                running_batch,
                min(pending_tokens, self._coalesce_params.chunk),
                waiting_queue_len,
                int(partial),
                int(token_usage >= self._kv_high_watermark),
                *([int(force_release), int(poll_empty)] if self.pp_coalesce else []),
            ],
            device=self._gather_device,
            dtype=torch.int64,
        )
        all_gather_single(
            self._coalesce_buffer.flatten(), local_info, group=self._gather_group
        )
        if self.pp_coalesce:
            # Event completion and pressure can vary within a replica,
            # so even an idle lane can veto the hold.
            flags = self._coalesce_buffer[:, :, 5:]
            force_release = bool(flags[:, :, :2].any())
            poll_empty = bool(flags[:, :, 2].any())
        cols = self._coalesce_buffer[:, 0, :].T.tolist()
        prev = self._coalesce_state
        self._coalesce_state, allow, reason = decide_coalesce(
            prev,
            self._coalesce_params,
            armed=self._coalesce_armed,
            prefillable=cols[0],
            running=cols[1],
            pending=cols[2],
            queue=cols[3],
            partial=cols[4],
            kv_high=cols[5],
            force_release=force_release,
            poll_empty=poll_empty,
        )
        self._coalesce_armed = False
        self._holding = not allow
        return _NegotiateOutput(
            next_state=None,
            input_estimation="coalesce",
            output_allow=allow,
            output_reason=reason,
            num_prefillable=sum(1 for p in cols[0] if p),
            num_token_watermark_force_allow=0,
            wait_forward_passes=prev.hold_ticks if allow else 0,
        )


class PrefillDelayerSinglePassExecutor:
    def __init__(
        self,
        prefill_delayer: PrefillDelayer,
        token_usage: float,
        running_batch: int = 0,
        waiting_queue_len: int = 0,
    ):
        self._prefill_delayer = prefill_delayer
        self._token_usage = token_usage
        self._running_batch = running_batch
        self._waiting_queue_len = waiting_queue_len
        self._result: Optional[_NegotiateOutput] = None
        self._attempted_prefill_bs = 0

    @property
    def _called(self) -> bool:
        return self._result is not None

    def negotiate_coalesce(
        self, *, local_prefillable: bool, pending_tokens: int, partial: bool
    ) -> bool:
        """Coalesce mode: the single negotiation of this pass (every DP rank calls it once)."""
        assert self._prefill_delayer.coalesce and not self._called
        self._result = self._prefill_delayer.negotiate_coalesce(
            local_prefillable=local_prefillable,
            running_batch=self._running_batch,
            pending_tokens=pending_tokens,
            waiting_queue_len=self._waiting_queue_len,
            partial=partial,
            token_usage=self._token_usage,
        )
        return self._result.output_allow

    def finalize(self, *, actual_prefill_bs: int) -> int:
        if not self._called:
            if self._prefill_delayer.coalesce:
                self.negotiate_coalesce(
                    local_prefillable=False, pending_tokens=0, partial=False
                )
            else:
                self.negotiate_should_allow_prefill(local_prefillable=False)

        _record_single_pass_result(
            actual_execution=actual_prefill_bs > 0,
            output=self._result,
            metrics_collector=self._prefill_delayer._metrics_collector,
            debug_log_enabled=self._prefill_delayer._debug_log_enabled,
        )
        return actual_prefill_bs or self._attempted_prefill_bs

    def _estimate_attempted_prefill_bs(
        self,
        *,
        running_batch: int,
        max_running_requests: int,
        waiting_queue_len: int,
    ) -> int:
        local_max_running_requests = max_running_requests
        if not self._prefill_delayer.attn_dp_enabled:
            local_max_running_requests = (
                max_running_requests + self._prefill_delayer.num_dp_ranks - 1
            ) // self._prefill_delayer.num_dp_ranks

        # The delayer negotiates before PrefillAdder materializes can_run_list,
        # so a rejected pass has no exact batch size. This upper bound is exact
        # when the waiting queue is the limiter (for example, two queued
        # requests after a cached BS=10 spike), and it never exceeds the local
        # request slots available to the candidate batch.
        free_slots = max(local_max_running_requests - running_batch, 1)
        non_empty_queue_len = max(waiting_queue_len, 1)
        return min(non_empty_queue_len, free_slots)

    def negotiate_should_allow_prefill(
        self,
        local_prefillable: bool,
        running_batch: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: int = 0,
        waiting_queue_len: int = 0,
    ) -> bool:
        if local_prefillable:
            self._attempted_prefill_bs = max(
                self._attempted_prefill_bs,
                self._estimate_attempted_prefill_bs(
                    running_batch=running_batch,
                    max_running_requests=max_running_requests,
                    waiting_queue_len=waiting_queue_len,
                ),
            )
        if not self._called:
            assert not self._prefill_delayer.coalesce, (
                "coalesce mode negotiates once a pass via negotiate_coalesce"
            )
            self._result = self._prefill_delayer._negotiate_should_allow_prefill(
                local_prefillable=local_prefillable,
                token_usage=self._token_usage,
                running_batch=running_batch,
                max_prefill_bs=max_prefill_bs,
                max_running_requests=max_running_requests,
                waiting_queue_len=waiting_queue_len,
            )
        return self._result.output_allow


def _record_single_pass_result(
    actual_execution: bool,
    output: _NegotiateOutput,
    metrics_collector: Optional["SchedulerMetricsCollector"],
    *,
    debug_log_enabled: bool,
) -> None:
    if debug_log_enabled:
        if output.output_allow and (output.output_reason == "wait_timeout"):
            logger.info(
                f"PrefillDelayer timeout thus not forbid prefill "
                f"(num_prefillable={output.num_prefillable}, "
                f"actual_execution={actual_execution})"
            )
        elif output.output_allow and (output.output_reason == "token_watermark"):
            logger.info(
                f"PrefillDelayer force allow prefill due to low watermark. "
                f"(num_prefillable={output.num_prefillable}, "
                f"num_token_watermark_force_allow={output.num_token_watermark_force_allow}, "
                f"actual_execution={actual_execution})"
            )
        else:
            assert output.output_reason in {
                "",
                "wait_success",
                "no_wait",
                "delay",
                *COALESCE_REASONS,
            }

    if metrics_collector is not None:
        metrics_collector.observe_prefill_delayer_outcome(
            forward_passes=output.wait_forward_passes,
            wait_seconds=output.wait_seconds,
            input_estimation=output.input_estimation,
            output_allow=output.output_allow,
            output_reason=output.output_reason,
            actual_execution=actual_execution,
        )
