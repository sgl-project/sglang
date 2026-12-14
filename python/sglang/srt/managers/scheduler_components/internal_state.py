"""Readback and runtime updates for the scheduler's internal state.

Holds the live ``Scheduler`` because both sides answer about the state at call
time; it only reads it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from sglang.srt.environ import envs, exportable_env_vars
from sglang.srt.managers.io_struct import (
    GetInternalStateReq,
    GetInternalStateReqOutput,
    SetInternalStateReq,
    SetInternalStateReqOutput,
)
from sglang.srt.managers.scheduler_components.memory_usage import build_memory_usage
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
)
from sglang.srt.server_args import compute_world_size, redact_server_args_secrets
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# The CUDA graph phases whose captured memory a PD router attributes to decode.
_DECODE_GRAPH_PHASES = ("decode", "target_verify", "draft_decode", "draft_extend")


# Keys that change the admission cap: they resize the min-free-slots default
# and reopen a batch marked full under the old cap.
_ADMISSION_CAP_KEYS = frozenset({"pp_max_micro_batch_size", "max_running_requests_cap"})


class UpdateRejected(Exception):
    """A requested update is not applicable to this scheduler."""


class SchedulerInternalStateController:
    def __init__(self, scheduler: Scheduler, record_step_time: bool) -> None:
        self.scheduler = scheduler
        self.record_step_time = record_step_time

    # ---------------------------------------------------------------- readback

    def get_internal_state(self, recv_req: GetInternalStateReq):
        # Resolved config (pristine server_args + post-publish overrides) so a
        # readback reflects values changed via /set_internal_state, not startup.
        # Every reader reports it (`internal_states` in `/server_info` and
        # `Engine.get_server_info`), so the credentials stay out.
        state = redact_server_args_secrets(get_context().resolved_server_args_dict())
        for contribute in (
            self._add_topology,
            self._add_scheduling,
            self._add_memory_usage,
            self._add_disaggregation,
            self._add_elastic_ep,
            self._add_speculative,
            self._add_step_times,
            self._add_rust_server,
            self._add_env_vars,
        ):
            contribute(state)
        # A bound signal handler is not msgpack-serializable, and no reader
        # consumes it.
        state.pop("custom_sigquit_handler", None)
        return GetInternalStateReqOutput(internal_state=msgspec_to_builtins(state))

    def _add_topology(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        state["world_size"] = compute_world_size(
            dp_size=get_parallel().dp_size,
            tp_size=get_parallel().tp_size,
            pp_size=get_parallel().pp_size,
        )
        state["startup_time"] = scheduler.startup_time
        state["effective_max_running_requests_per_dp"] = scheduler.max_running_requests
        state["last_gen_throughput"] = scheduler.metrics_reporter.last_gen_throughput

    def _add_scheduling(self, state: Dict[str, Any]) -> None:
        state["effective_chunked_prefill_size"] = self.scheduler.chunked_prefill_size

    def _add_memory_usage(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        draft_worker = scheduler.draft_worker
        state["memory_usage"] = build_memory_usage(
            weight_gb=scheduler.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_gb=scheduler.token_to_kv_pool_allocator.get_kvcache().mem_usage,
            startup_available_gb=scheduler.startup_available_gpu_memory_gb,
            token_capacity=scheduler.max_total_num_tokens,
            token_capacity_swa=scheduler.swa_tokens_per_layer,
            token_capacity_window=scheduler.window_token_capacities(),
            target_graph_memory_usage=scheduler.tp_worker.graph_memory_usage,
            draft_graph_memory_usage=(
                None if draft_worker is None else draft_worker.graph_memory_usage
            ),
        )

    def _add_disaggregation(self, state: Dict[str, Any]) -> None:
        # PD role switch: report this instance's role and the decode CUDA graph
        # batch sizes it captured, which a router feeds back as
        # PdRoleSwitchReqInput.decode_cuda_graph_bs.
        mode = self.scheduler.disaggregation_mode
        graph_memory = state["memory_usage"]["graph"]
        state["disaggregation_mode"] = mode.value
        # Last chunks this PP prefill stage sent at forward end
        # (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND).
        early_send = self.scheduler.disagg_prefill_early_send_stats
        if early_send is not None:
            state["pp_pd_prefill_early_sends"] = early_send["early"]
        state["decode_cuda_graph_bs"] = (
            self.scheduler.tp_worker.get_decode_cuda_graph_bs()
        )
        state["decode_cuda_graph_memory_gb"] = round(
            sum(graph_memory[phase] for phase in _DECODE_GRAPH_PHASES), 3
        )
        prealloc_queue = self.scheduler.disagg_decode_prealloc_queue
        if prealloc_queue is not None:
            state["decode_prefix_reuse"] = {
                "published": prealloc_queue.published_destinations,
                "prefix": prealloc_queue.prefix_destinations,
                "prefix_tokens": prealloc_queue.prefix_destination_tokens,
            }

    def _add_elastic_ep(self, state: Dict[str, Any]) -> None:
        if get_exec().moe.elastic_ep_backend is None:
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        state["is_scaling_elastic_ep"] = ElasticEPStateManager.is_scaling()
        state["effective_ep_size"] = ElasticEPStateManager.get_effective_ep_size()
        state["pending_ep_size"] = ElasticEPStateManager.get_pending_ep_size()
        state["scale_phase"] = ElasticEPStateManager.get_scale_phase()
        state["elastic_ep_last_error"] = ElasticEPStateManager.get_last_error()

    def _add_speculative(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        if scheduler.spec_algorithm.is_none():
            return
        accept_length = self._average_accept_length()
        if accept_length is not None:
            state["avg_spec_accept_length"] = accept_length
        if (
            scheduler.spec_algorithm.is_dflash_family()
            and scheduler.draft_worker is not None
        ):
            info_record = scheduler.draft_worker.dump_info_records()
            if info_record is not None:
                state["dspark_info_record"] = info_record
            if scheduler.spec_algorithm.is_dflash():
                self._add_dflash_sparse_verify(state)

    def _add_dflash_sparse_verify(self, state: Dict[str, Any]) -> None:
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        draft_worker = self.scheduler.draft_worker
        if isinstance(draft_worker, DFlashWorkerV2):
            sparse_verify_ct = draft_worker.sparse_verify_ct
            if sparse_verify_ct is not None:
                state["dflash_sparse_verify_ct"] = sparse_verify_ct

    def _add_step_times(self, state: Dict[str, Any]) -> None:
        if self.record_step_time:
            state["step_time_dict"] = self.scheduler.metrics_reporter.step_time_dict

    def _add_rust_server(self, state: Dict[str, Any]) -> None:
        if self.scheduler.rust_server is not None:
            state["rust_mm_transport"] = self.scheduler.rust_server.mm_transport_stats()
            state["rust_server_startup_time"] = self.scheduler.rust_server.startup_time

    def _add_env_vars(self, state: Dict[str, Any]) -> None:
        if envs.SGLANG_EXPOSE_OWN_ENV_VARS.get():
            state["env_vars"] = exportable_env_vars()

    # ------------------------------------------------------------------ update

    def set_internal_state(self, recv_req: SetInternalStateReq):
        handlers = self._update_handlers()
        requested = recv_req.server_args
        try:
            for key, value in requested.items():
                handler = handlers.get(key)
                if handler is None:
                    raise UpdateRejected(f"Updating {key} is not supported.")
                # A validator that does not expect None would raise on it and
                # take down the scheduler loop.
                if value is None and not handler.accepts_none:
                    raise UpdateRejected(f"Updating {key} to null is not supported.")
                handler.validate(key, value)
        except UpdateRejected as rejection:
            logger.warning(str(rejection))
            return SetInternalStateReqOutput(updated=False)

        # Worker commands apply directly; config keys land in one override.
        overrides = {}
        for key, value in requested.items():
            overrides.update(handlers[key].apply(key, value) or {})
        if overrides:
            get_context().override(source="update_server_args", **overrides)
            logger.info(f"Config updated via context override: {overrides}")
            if overrides.keys() & _ADMISSION_CAP_KEYS:
                self.scheduler.init_min_free_slots_delayer()
                # A batch marked full under the old cap would stay closed until
                # a running request leaves, even if the cap went up.
                self.scheduler.running_batch.batch_is_full = False
        return SetInternalStateReqOutput(updated=True)

    def _update_handlers(self) -> Dict[str, _UpdateHandler]:
        return {
            "pp_max_micro_batch_size": _UpdateHandler(
                self._validate_pp_micro_batch_size, _override
            ),
            "max_running_requests_cap": _UpdateHandler(
                self._validate_max_running_requests_cap, _override, accepts_none=True
            ),
            "speculative_accept_threshold_single": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "speculative_accept_threshold_acc": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "dspark_force_budget_frac": _UpdateHandler(
                self._validate_dspark_budget_frac,
                self._apply_dspark_budget_frac,
                accepts_none=True,
            ),
            "dspark_clear_info_records": _UpdateHandler(
                self._validate_dspark_clear_records, self._apply_dspark_clear_records
            ),
            "chunked_prefill_size": _UpdateHandler(
                self._validate_chunked_prefill_size, self._apply_chunked_prefill_size
            ),
            "prefill_decode_interval": _UpdateHandler(
                self._validate_prefill_decode_interval,
                self._apply_prefill_decode_interval,
            ),
            "prefill_decode_interval_min_bs": _UpdateHandler(
                self._validate_prefill_decode_interval,
                self._apply_prefill_decode_interval_min_bs,
            ),
        }

    def _validate_pp_micro_batch_size(self, key: str, value: Any) -> None:
        upper = self.scheduler.max_running_requests // get_parallel().pp_size
        if value < 1 or value > upper:
            raise UpdateRejected(
                f"Updating {key} to {value} is rejected because it is out of "
                f"the valid range [1, {upper}]."
            )

    def _validate_max_running_requests_cap(self, key: str, value: Any) -> None:
        # None lifts the cap. The cap is global, like --max-running-requests,
        # and a rank share above max_running_requests would need memory that
        # startup did not reserve.
        if value is None:
            return
        if get_parallel().pp_size > 1:
            raise UpdateRejected(
                f"Updating {key} is rejected under pipeline parallelism; "
                "update pp_max_micro_batch_size instead."
            )
        attn_dp_size = get_parallel().attn_dp_size
        upper = (self.scheduler.max_running_requests + 1) * attn_dp_size - 1
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not (1 <= value <= upper)
        ):
            raise UpdateRejected(
                f"Updating {key} to {value} is rejected because it is out of "
                f"the valid range [1, {upper}]."
            )

    def _validate_accept_threshold(self, key: str, value: Any) -> None:
        # A relaxed threshold stops acceptance from sampling exactly from the
        # target policy, which is what a captured sampling mask describes.
        if not self.scheduler.spec_algorithm.is_dflash() or float(value) == 1.0:
            return
        if self._has_active_sampling_mask_request():
            raise UpdateRejected(
                f"Updating {key} is rejected while DFlash sampling-mask "
                "requests are active."
            )

    def _apply_accept_threshold(self, key: str, value: Any) -> Dict[str, Any]:
        # Acceptance statistics describe the previous threshold; start over.
        accept_length = self._average_accept_length()
        if accept_length is not None:
            logger.info(f"avg_spec_accept_length={accept_length}")
        metrics_reporter = self.scheduler.metrics_reporter
        metrics_reporter.spec_total_num_accept_tokens = (
            metrics_reporter.spec_total_num_forward_ct
        ) = 0
        return {key: value}

    def _validate_dspark_budget_frac(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "set_dspark_forced_budget_frac")
        if value is not None and not (0.0 < float(value) <= 1.0):
            raise UpdateRejected(f"{key} must be in (0, 1] or null, got {value}.")
        simulate_acc_len = envs.SGLANG_SIMULATE_ACC_LEN.get()
        if value is not None and simulate_acc_len > 0 and simulate_acc_len != 1.0:
            # A pinned budget trims verify lengths, and a simulated correct_len
            # above 0 can run past them.
            raise UpdateRejected(
                f"{key} cannot pin a verify budget with "
                f"SGLANG_SIMULATE_ACC_LEN={simulate_acc_len}; use 1.0 or unset it."
            )

    def _apply_dspark_budget_frac(self, key: str, value: Any) -> None:
        # A worker command, not a server arg: keep it out of the override.
        self.scheduler.draft_worker.set_dspark_forced_budget_frac(
            None if value is None else float(value)
        )

    def _validate_dspark_clear_records(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "clear_info_records")

    def _apply_dspark_clear_records(self, key: str, value: Any) -> None:
        if value:
            self.scheduler.draft_worker.clear_info_records()

    def _require_dspark_worker(self, key: str, command: str) -> None:
        if not self.scheduler.spec_algorithm.is_dflash_family() or not hasattr(
            self.scheduler.draft_worker, command
        ):
            raise UpdateRejected(f"{key} requires a DSpark or DFLASH draft worker.")

    def _validate_chunked_prefill_size(self, key: str, value: Any) -> None:
        size = _whole(key, value, minimum=1)
        scheduler = self.scheduler
        if get_disagg().disaggregation_mode == "decode":
            raise UpdateRejected(f"Updating {key} is rejected on a PD decode server.")
        if scheduler.chunked_prefill_size is None:
            raise UpdateRejected(
                f"Updating {key} is rejected because chunked prefill is off."
            )
        if getattr(scheduler, "dynamic_chunk_sizer", None) is not None:
            raise UpdateRejected(
                f"Updating {key} is rejected because dynamic chunking sizes "
                "each pipeline stage's chunks."
            )
        if _coalescing(scheduler):
            raise UpdateRejected(
                f"Updating {key} is rejected because the coalescing prefill "
                "delayer plans chunks of the launch size."
            )
        launch = get_schedule().chunked_prefill_size
        if size > launch:
            raise UpdateRejected(
                f"Updating {key} to {size} is rejected: it can be lowered from "
                f"its launch value {launch}, which buffers were sized from, "
                "but not raised above it."
            )
        if size % scheduler.page_size:
            raise UpdateRejected(
                f"Updating {key} to {size} is rejected: it must be a multiple "
                f"of the page size {scheduler.page_size}."
            )
        align = scheduler.truncation_align_size
        if align is not None and size < align:
            raise UpdateRejected(
                f"Updating {key} to {size} is rejected: chunks are aligned to "
                f"{align} tokens, so a prompt longer than {size} tokens could "
                "never be scheduled."
            )

    def _apply_chunked_prefill_size(self, key: str, value: Any) -> None:
        # The scheduler's per-batch chunk only: readers of the config size
        # buffers from it, so it keeps the launch value.
        self.scheduler.chunked_prefill_size = int(value)

    def _validate_prefill_decode_interval(self, key: str, value: Any) -> None:
        _whole(key, value, minimum=0)
        if self.scheduler.require_mlp_sync:
            # The ranks keep the interval's cadence in step, and an update
            # reaches them at different passes.
            raise UpdateRejected(
                f"Updating {key} is rejected under data-parallel attention."
            )
        if _coalescing(self.scheduler):
            raise UpdateRejected(
                f"Updating {key} is rejected because the coalescing prefill "
                "delayer counts the interval."
            )

    def _apply_prefill_decode_interval(self, key: str, value: Any) -> Dict[str, Any]:
        interval = int(value)
        scheduler = self.scheduler
        scheduler.prefill_decode_interval = interval
        # A shorter interval does not wait out the rest of a longer one.
        scheduler._prefill_decode_interval_remaining = min(
            scheduler._prefill_decode_interval_remaining, interval
        )
        return {key: interval}

    def _apply_prefill_decode_interval_min_bs(
        self, key: str, value: Any
    ) -> Dict[str, Any]:
        self.scheduler.prefill_decode_interval_min_bs = int(value)
        return {key: int(value)}

    # ------------------------------------------------------------------ shared

    def _average_accept_length(self) -> Optional[float]:
        metrics_reporter = self.scheduler.metrics_reporter
        if (
            self.scheduler.spec_algorithm.is_none()
            or metrics_reporter.spec_total_num_forward_ct <= 0
        ):
            return None
        return (
            metrics_reporter.spec_total_num_accept_tokens
            / metrics_reporter.spec_total_num_forward_ct
        )

    def _has_active_sampling_mask_request(self) -> bool:
        """Whether any unfinished live request holds a sampling mask."""
        return any(
            req.return_sampling_mask and not req.finished()
            for reqs in self.scheduler.request_lists().values()
            for req in reqs
        )


class _UpdateHandler:
    def __init__(
        self,
        validate: Callable[[str, Any], None],
        apply: Callable[[str, Any], Optional[Dict[str, Any]]],
        accepts_none: bool = False,
    ) -> None:
        self.validate = validate
        self.apply = apply
        self.accepts_none = accepts_none


def _override(key: str, value: Any) -> Dict[str, Any]:
    return {key: value}


def _whole(key: str, value: Any, *, minimum: int) -> int:
    """``value`` as a whole number of at least ``minimum``."""
    if isinstance(value, bool) or not float(value).is_integer() or value < minimum:
        raise UpdateRejected(
            f"{key} must be a whole number of at least {minimum}, got {value}."
        )
    return int(value)


def _coalescing(scheduler: Scheduler) -> bool:
    prefill_delayer = getattr(scheduler, "prefill_delayer", None)
    return prefill_delayer is not None and prefill_delayer.coalesce
