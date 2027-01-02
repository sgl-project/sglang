import heapq
import importlib
import json
import time
from copy import copy
from dataclasses import asdict
from functools import partial, wraps
from typing import Any

from sglang_simulator.compat import validate_simulator_server_args
from sglang_simulator.hook import (
    BaseHook,
    is_class_hook_matched,
    validate_required_class_hooks,
)
from sglang_simulator.hook.utils import get_obj_from_args
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.forward_timing import (
    SIM_PP_TIMING_KEY,
    ForwardTiming,
)
from sglang_simulator.simulation.sglang.parallel import is_pp_rank_zero
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager
from sglang_simulator.simulation.sglang.speculative import (
    SIM_PP_DRAFTS_KEY,
    apply_verify_result,
    reserve_correct_drafts,
)
from sglang_simulator.simulation.types import (
    RequestStats,
    SimulationMode,
)
from sglang_simulator.simulation.utils import calc_iteration_metrics, calc_metrics
from sglang_simulator.utils import get_logger
from sglang_simulator.utils.json import CustomJsonEncoder

# Idle step used when no KV transfer completion is pending.
IDLE_CLOCK_STEP_S = 0.005

logger = get_logger("sgl_simulator")


def simulation_mode_log_message(mode: SimulationMode) -> str:
    return f"SGLang Simulator simulation mode: {mode.value}"


def _notify_offline_l3_clock(
    scheduler,
    *,
    starting: bool = False,
    finished: bool = False,
    sync_from_pp_zero: bool = False,
) -> None:
    if not getattr(scheduler, "enable_hicache_storage", False):
        return
    controller = getattr(
        getattr(scheduler, "tree_cache", None), "cache_controller", None
    )
    backend = getattr(controller, "storage_backend", None)
    backend = getattr(backend, "_backend", backend)
    hook = getattr(backend, "on_offline_clock", None)
    if hook is not None:
        hook(
            StateManager.get_global_clock(),
            starting=starting,
            finished=finished,
            sync_from_pp_zero=sync_from_pp_zero,
        )


def _extract_simulation_timing(result):
    timing = getattr(result, "simulation_timing", None)
    if timing is not None:
        return timing
    timing = getattr(getattr(result, "logits_output", None), "simulation_timing", None)
    if timing is not None:
        return timing
    return getattr(
        getattr(result, "pp_hidden_states_proxy_tensors", None),
        "simulation_timing",
        None,
    )


def _aggregate_stage_predictor_metrics(stage_metrics: tuple[dict, ...]) -> dict:
    """Aggregate per-stage predictor metrics (e.g. ReplayTimePredictor) across PP ranks."""
    non_empty = [m for m in stage_metrics if m]
    if not non_empty:
        return {}
    if any("replay_exact_match_steps" in m for m in non_empty):
        hits = sum(int(m.get("replay_exact_match_steps", 0)) for m in non_empty)
        misses = sum(int(m.get("replay_miss_steps", 0)) for m in non_empty)
        zero_fb = sum(int(m.get("replay_zero_fallback_steps", 0)) for m in non_empty)
        knn_fb = sum(int(m.get("replay_knn_fallback_steps", 0)) for m in non_empty)
        total = hits + misses
        return {
            "replay_exact_match_steps": hits,
            "replay_miss_steps": misses,
            "replay_zero_fallback_steps": zero_fb,
            "replay_knn_fallback_steps": knn_fb,
            "replay_fallback_rate": misses / total if total else 0.0,
            "replay_stage_metrics": [dict(m) for m in stage_metrics],
        }
    merged: dict = {}
    for m in non_empty:
        merged.update(m)
    return merged


class C_SglangPrefillAdderHook(BaseHook):
    HOOK_CLASS_NAME = r"^PrefillAdder$"
    HOOK_MODULE_NAME = (
        r"^sglang\.srt\.managers\."
        r"(?:schedule_policy|scheduler_components\.prefill_admission)$"
    )
    REGEX = True

    @classmethod
    def hook(cls, target):
        original_add_one_req = target.add_one_req

        def wrapped_add_one_req(self, req, *args, **kwargs):
            if is_pp_rank_zero():
                req_infos = request_stats_manager.get_req_stats(req.rid)
                if req_infos.queue_end == -1:
                    req_infos.before_adder_device_hit_len = req.prefix_len
                    req_infos.final_host_hit_len = req.host_hit_length

            return original_add_one_req(self, req, *args, **kwargs)

        target.add_one_req = wrapped_add_one_req


class ReqDispatcher:
    _instance = None
    _initialized = False

    def __new__(cls, mode):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, mode: SimulationMode):
        if self.__class__._initialized:
            return

        self.mode = mode
        # If the simulation mode is `BLOCKING`, all requests are released immediately.
        # If the simulation mode is `OFFLINE`, only control requests, such as `flush_cache`
        # and `server_info`, are released immediately.
        self.immediate_release_requests = []
        self.future_queue: list[
            tuple[float, int, Any]
        ] = []  # tuple(created time, salt, request)
        self.offline_recv_all_requests = False
        self.profile_active = False

    @staticmethod
    def simulation_created_time_s(simulation_args: dict) -> float:
        if "created_time_ms" in simulation_args:
            return simulation_args["created_time_ms"] / 1000.0
        return simulation_args["created_time"]

    def has_next(self) -> bool:
        return len(self.future_queue) > 0

    def next_req_from_future_ts(self) -> float:
        return self.future_queue[0][0]

    def reset(self) -> None:
        self.immediate_release_requests.clear()
        self.future_queue.clear()
        self.offline_recv_all_requests = False

    def add(self, reqs: list):
        if self.mode == SimulationMode.BLOCKING:
            self.immediate_release_requests.extend(reqs)
        elif self.mode == SimulationMode.OFFLINE:
            if self.offline_recv_all_requests:
                self.immediate_release_requests.extend(reqs)
                return

            gen_requests = []
            time.sleep(0.05)  # waiting requests

            for req in reqs:
                if req.__class__.__name__ == "TokenizedGenerateReqInput":
                    gen_requests.append(req)
                else:
                    # Such as: /profile_start, /flush_cache, etc.
                    self.immediate_release_requests.append(req)

            # Add requests to future queue
            for req in gen_requests:
                sim_params = None
                if req.sampling_params.custom_params is not None:
                    sim_params = req.sampling_params.custom_params.get("simulation")
                if sim_params is None:
                    # There are some warm-up requests when starting the server without --skip-server-warmup.
                    self.immediate_release_requests.append(req)
                    logger.warning(
                        "Failed to extract the simulation parameters required for simulation from the request. Ignore this warning if the request is a warm-up request."
                    )
                    continue
                if sim_params.get("queue_start"):
                    logger.debug(
                        "Add request to waiting queue with custom queue start timestamp."
                    )

                self.future_queue.append(
                    (
                        sim_params.get("queue_start")
                        or self.simulation_created_time_s(sim_params),
                        time.time_ns(),  # The request is not comparable, so add the salt to avoid comparison.
                        req,
                    )
                )

            if len(self.future_queue) != 0:
                _, _, gen_req = self.future_queue[-1]
                total_request = gen_req.sampling_params.custom_params["simulation"][
                    "total_request"
                ]

                if len(self.future_queue) == total_request:
                    self.offline_recv_all_requests = True
                    heapq.heapify(self.future_queue)
                    logger.info("All requests received. Starting simulation now.")
                else:
                    logger.info(
                        f"Offline simulation mode enabled. {total_request} requests expected in total. Received {len(self.future_queue)} requests so far."
                    )

    def dispatch(self) -> list:
        recv_reqs = []

        recv_reqs.extend(self.immediate_release_requests)
        self.immediate_release_requests.clear()

        if self.mode == SimulationMode.OFFLINE and self.offline_recv_all_requests:
            # Process the arrived requests only after all requests have been added to the future queue
            current_timestamp = StateManager.get_global_clock()
            while len(self.future_queue) > 0:
                enqueue_time, _, req = self.future_queue[0]
                if enqueue_time > current_timestamp:
                    break
                recv_reqs.append(req)
                heapq.heappop(self.future_queue)

        now = time.time()
        for req in recv_reqs:
            if req.__class__.__name__ in [
                "BatchTokenizedGenerateReqInput",
                "TokenizedGenerateReqInput",
            ]:
                simulation_args = None
                if req.sampling_params.custom_params is not None:
                    simulation_args = req.sampling_params.custom_params.get(
                        "simulation"
                    )
                # The warm-up request might not include any simulation arguments.
                if simulation_args is None:
                    if self.mode != SimulationMode.BLOCKING or not self.profile_active:
                        continue
                    simulation_args = {}
                req_stats = request_stats_manager.get_req_stats(req.rid)
                req_stats.rid = req.rid
                req_stats.input_length = len(req.input_ids)
                req_stats.output_length = req.sampling_params.max_new_tokens

                if self.mode == SimulationMode.BLOCKING:
                    req_stats.created_time = simulation_args.get(
                        "server_created_time", now
                    )
                    req_stats.last_event_time = req_stats.created_time
                    req_stats.queue_start = now
                elif self.mode == SimulationMode.OFFLINE:
                    req_stats.created_time = self.simulation_created_time_s(
                        simulation_args
                    )
                    req_stats.last_event_time = req_stats.created_time
                    # Align with the real queue start timestamp if queue_start is not None. For debugging only.
                    queue_start = simulation_args.get("queue_start")
                    if queue_start is not None:
                        StateManager.set_global_clock(queue_start)
                    req_stats.queue_start = StateManager.get_global_clock()

        if recv_reqs and StateManager.get_last_real_time_ts() == 0:
            StateManager.set_last_real_time_ts(time.time())
            # An OFFLINE clock is 0 after a reset and may already sit at the first
            # arrival; rewinding it would serve that request before it arrived.
            if self.mode == SimulationMode.BLOCKING:
                StateManager.set_global_clock(now)

        return recv_reqs


class C_SchedulerRequestReceiver(BaseHook):
    HOOK_CLASS_NAME = "SchedulerRequestReceiver"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler_components.request_receiver"

    # Older SGLang versions receive requests directly on Scheduler; that path is
    # patched by C_SchedulerHook instead.
    REQUIRED = False

    REQ_DISPATCHER: ReqDispatcher = ReqDispatcher(
        SimulationMode(Envs.simulation_mode())
    )

    # Set by the owning scheduler after the native worker establishes its context.
    output_length_policy = None
    context_len = None

    @classmethod
    def hook(cls, target):
        pull_raw = target._pull_raw_reqs

        def pull_and_sample(self):
            raw = pull_raw(self)
            requests = raw[0] if isinstance(raw, tuple) else raw
            policy = cls.output_length_policy
            if not requests or policy is None:
                return raw
            from sglang.srt.managers.io_struct import (
                BatchTokenizedGenerateReqInput,
                TokenizedGenerateReqInput,
            )

            # Only the ingress leader owns this policy. Assign the budget before
            # any TP broadcast, PP relay or deferred request behind a pause.
            for item in requests:
                for req in (
                    item.batch
                    if isinstance(item, BatchTokenizedGenerateReqInput)
                    else (item,)
                ):
                    if (
                        isinstance(req, TokenizedGenerateReqInput)
                        and req.sampling_params.max_new_tokens != 0
                    ):
                        params = copy(req.sampling_params)
                        params.max_new_tokens = policy.sample(
                            max_length=cls.context_len
                        )
                        req.sampling_params = params
            return raw

        target._pull_raw_reqs = pull_and_sample
        if Envs.simulation_mode() == "BLOCKING":
            return
        original_recv_requests = target.recv_requests

        def wrapped_recv_requests(self, *args, **kwargs):
            recv_reqs = original_recv_requests(self, *args, **kwargs)
            # Non-zero PP stages receive already-admitted requests relayed from
            # the previous stage; pass them through verbatim to keep PP in step.
            if not is_pp_rank_zero():
                return recv_reqs
            C_SchedulerRequestReceiver.REQ_DISPATCHER.add(recv_reqs)
            return C_SchedulerRequestReceiver.REQ_DISPATCHER.dispatch()

        target.recv_requests = wrapped_recv_requests


class C_SchedulerHook(BaseHook):
    HOOK_CLASS_NAME = "Scheduler"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler"

    ITERATION_STATS: list[dict] = []
    TOTAL_PREDICTOR_TIME_COST = 0
    GET_NEW_BATCH_PREFILL_TIME_COST = 0

    # Reported in a prefill instance's metrics.json; the PD runner builds KV
    # waves from it.
    KV_LAYOUT: dict | None = None
    PP_STAGE_PREDICTOR_METRICS: tuple[dict, ...] | None = None
    SIM_MODE = SimulationMode(Envs.simulation_mode())
    # Shared singleton instance with `C_SchedulerRequestReceiver.REQ_DISPATCHER`.
    REQ_DISPATCHER = ReqDispatcher(SIM_MODE)

    @classmethod
    def hook(cls, target):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        offline = cls.SIM_MODE == SimulationMode.OFFLINE
        request_stats_manager.retain_history = offline
        original_init = target.__init__
        original_recv_requests = getattr(target, "recv_requests", None)
        original_process_batch_result = target.process_batch_result
        original_process_disagg_prefill_transfer_queue = getattr(
            target, "process_disagg_prefill_transfer_queue", None
        )
        original_pp_launch_batch = getattr(target, "_pp_launch_batch", None)
        original_pp_prepare_tensor_dict = getattr(
            target, "_pp_prepare_tensor_dict", None
        )
        original_pp_prep_batch_result = getattr(target, "_pp_prep_batch_result", None)
        original_pp_make_skip_output_result = getattr(
            target, "_pp_make_skip_output_result", None
        )
        original_pp_result_done_event = getattr(target, "_pp_result_done_event", None)

        def wrapped_init(self, *args, **kwargs):
            logger.info(simulation_mode_log_message(C_SchedulerHook.SIM_MODE))
            # Supported entry points prepare the final config before publication.
            server_args = get_obj_from_args(
                "sglang.srt.server_args.ServerArgs", *args, **kwargs
            )
            validate_simulator_server_args(server_args)
            seed = server_args.random_seed or 0
            self.sim_output_length = ConfigManager.get_output_length_policy(seed)
            self.sim_draft_distribution = ConfigManager.get_correct_drafts_distribution(
                seed
            )
            original_init(self, *args, **kwargs)
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            self.sim_shared_length = parallel.pp_size > 1 or parallel.attn_tp_size > 1
            C_SchedulerRequestReceiver.context_len = self.model_config.context_len
            C_SchedulerRequestReceiver.output_length_policy = (
                self.sim_output_length
                if self.sim_shared_length
                and parallel.pp_rank == 0
                and parallel.attn_tp_rank == 0
                and self.disaggregation_mode != DisaggregationMode.PREFILL
                and self.sim_output_length.mode != "request"
                else None
            )
            if self.sim_draft_distribution.enabled and self.rust_server is None:
                from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

                self.output_streamer.spec_algorithm = SpeculativeAlgorithm.EAGLE
            validate_required_class_hooks()
            if not offline:
                return
            if original_recv_requests is None and not is_class_hook_matched(
                C_SchedulerRequestReceiver
            ):
                raise RuntimeError(
                    "SGLang Simulator could not hook a request receiver. The "
                    "simulator must be adapted to this SGLang revision."
                )

            if self.server_args.disaggregation_mode == "prefill":
                kv_args = self.disagg_prefill_bootstrap_queue.kv_manager.kv_args
                C_SchedulerHook.KV_LAYOUT = {
                    "page_size": kv_args.page_size,
                    "bytes_per_token": sum(kv_args.kv_item_lens) / kv_args.page_size,
                    "chunked_prefill_size": self.chunked_prefill_size,
                }

        def _flush_buffer_mode_writes(scheduler) -> None:
            buf_pipe = getattr(
                getattr(scheduler, "tree_cache", None), "buffer_pipeline", None
            )
            if buf_pipe is not None:
                buf_pipe.flush_pending_writes()

        def _can_drain_hicache_locally(scheduler) -> bool:
            if not hasattr(scheduler, "_process_hicache_events"):
                return False
            if getattr(getattr(scheduler, "pp_group", None), "world_size", 1) == 1:
                return True
            tree_cache = getattr(scheduler, "tree_cache", None)
            if getattr(tree_cache, "host_memory_mode", None) != "buffer_only":
                return False
            deadline_fn = getattr(tree_cache, "_storage_deadline_candidates", None)
            if (
                getattr(tree_cache, "prefetch_stop_policy", None) == "timeout"
                and callable(deadline_fn)
                and deadline_fn()
            ):
                return False
            return not getattr(tree_cache, "ongoing_prefetch", None)

        def _has_pending_hicache_writes(scheduler) -> bool:
            if not getattr(scheduler, "enable_hicache_storage", False):
                return False
            tree_cache = getattr(scheduler, "tree_cache", None)
            controller = getattr(tree_cache, "cache_controller", None)
            if controller is None or not getattr(controller, "enable_storage", False):
                return False
            buf_pipe = getattr(tree_cache, "buffer_pipeline", None)
            backup_q = getattr(controller, "backup_queue", None)
            ack_backup_q = getattr(controller, "ack_backup_queue", None)
            return bool(
                getattr(tree_cache, "queued_backups", None)
                or getattr(tree_cache, "ongoing_write_through", None)
                or getattr(tree_cache, "ongoing_backup", None)
                or getattr(buf_pipe, "pending_write_queue", None)
                or getattr(buf_pipe, "ongoing_write_through", None)
                or getattr(buf_pipe, "ongoing_backup", None)
                or getattr(controller, "write_queue", None)
                or getattr(controller, "ack_write_queue", None)
                or (backup_q is not None and not backup_q.empty())
                or (ack_backup_q is not None and not ack_backup_q.empty())
            )

        def process_timed_result(self, batch, result, *args, **kwargs):
            has_reqs = batch is not None and bool(getattr(batch, "reqs", None))
            if has_reqs:
                self._sim_profile_ran_batch = True
            if (
                self.sim_draft_distribution.enabled
                and batch is not None
                and batch.forward_mode.is_decode()
                and batch.reqs
            ):
                from sglang.srt.managers.scheduler_components.batch_result_processor import (
                    _record_spec_verify,
                )

                # An overlap launch can precede the retirement of a finishing row.
                for req, count in zip(
                    batch.reqs, result.num_correct_drafts_per_req_cpu, strict=True
                ):
                    if self.still_in_batch(req):
                        _record_spec_verify(
                            req, count, block_accept_len=None, cap_len=None
                        )
            timing = _extract_simulation_timing(result)
            if timing is None:
                ret = original_process_batch_result(
                    self, batch, result, *args, **kwargs
                )
                if has_reqs:
                    _flush_buffer_mode_writes(self)
                return ret
            if is_pp_rank_zero():
                StateManager.set_current_inference_dur(timing.duration)
            if (
                not offline
                and result.copy_done is None
                and batch is not None
                and batch.forward_mode.is_idle()
            ):
                # An idle attention rank has no token to copy to the host. It
                # polls for the next batch while its peer finishes the step.
                # The simulated runner retains the device deadline for the next launch.
                return original_process_batch_result(
                    self, batch, result, *args, **kwargs
                )
            # Preserve native launches and result ordering. Wait on the simulated
            # deadline when SGLang synchronizes the host copy.
            timing.native_event = result.copy_done
            result.copy_done = timing
            try:
                ret = original_process_batch_result(
                    self, batch, result, *args, **kwargs
                )
                if has_reqs:
                    _flush_buffer_mode_writes(self)
                return ret
            finally:
                result.copy_done = timing.native_event

        create_req = target._create_generation_req

        def create_generation_req(self, *args, **kwargs):
            req = create_req(self, *args, **kwargs)
            # Use the assembled prompt (including session history) before beam
            # validation consumes the budget and replaces the leader's params.
            params = req.sampling_params
            if (
                self.disaggregation_mode != DisaggregationMode.PREFILL
                and params.max_new_tokens != 0
                and self.sim_output_length.mode != "request"
            ):
                remaining = max(0, self.max_req_len - len(req.origin_input_ids))
                length = (
                    min(params.max_new_tokens, remaining)
                    if self.sim_shared_length
                    else self.sim_output_length.sample(max_length=remaining)
                )
                params.max_new_tokens = length
                params.min_new_tokens = min(params.min_new_tokens, length)
                params.ignore_eos = True
            return req

        init_length = target.init_req_max_new_tokens

        def init_req_max_new_tokens(self, req):
            init_length(self, req)
            if (
                offline
                and self.sim_output_length.mode != "request"
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                request_stats_manager.get_req_stats(req.rid).output_length = (
                    req.beam_group.max_new_tokens
                    if req.beam_group is not None
                    else req.sampling_params.max_new_tokens
                )

        run_batch = target.run_batch

        def run_speculative_batch(self, batch, pp_proxy_tensors=None):
            if pp_proxy_tensors is None:
                result = run_batch(self, batch)
            else:
                result = run_batch(self, batch, pp_proxy_tensors)
            if (
                self.sim_draft_distribution.enabled
                and batch is not None
                and batch.forward_mode.is_decode()
                and batch.reqs
            ):
                from sglang.srt.runtime_context import get_parallel

                parallel = get_parallel()
                upstream = None
                if parallel.pp_rank:
                    upstream = pp_proxy_tensors.tensors[SIM_PP_DRAFTS_KEY]
                reserved = reserve_correct_drafts(
                    batch, self.sim_draft_distribution, upstream, parallel.attn_tp_group
                )
                if parallel.pp_size == 1:
                    apply_verify_result(self, batch, result, reserved, reserved)
                else:
                    result.simulation_reserved_drafts = {
                        req.rid: count
                        for req, count in zip(batch.reqs, reserved, strict=True)
                    }
                    if not self.pp_group.is_last_rank:
                        result.pp_hidden_states_proxy_tensors.tensors[
                            SIM_PP_DRAFTS_KEY
                        ] = result.simulation_reserved_drafts
            return result

        target.run_batch = run_speculative_batch
        target._create_generation_req = create_generation_req
        target.init_req_max_new_tokens = init_req_max_new_tokens

        def wrapped_pp_launch_batch(
            self, mb_id, cur_batch, pp_proxy_tensors, mb_metadata, last_rank_comm_queue
        ):
            result, event = original_pp_launch_batch(
                self,
                mb_id,
                cur_batch,
                pp_proxy_tensors,
                mb_metadata,
                last_rank_comm_queue,
            )
            stage_timing = _extract_simulation_timing(result)
            md = mb_metadata[mb_id]
            if hasattr(result, "simulation_reserved_drafts"):
                md.simulation_reserved_drafts = result.simulation_reserved_drafts
            if md is not None and stage_timing is not None:
                md._sim_pp_stage_timing = stage_timing
                if offline:
                    md._sim_pp_preprocess = getattr(
                        result,
                        "simulation_preprocess",
                        C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST,
                    )
                    md._sim_pp_l2_stats = getattr(
                        result,
                        "simulation_l2_stats",
                        StateManager.pop_hicache_l2_load_stats(),
                    )
                    md._sim_pp_prefill_ends = getattr(
                        result, "simulation_prefill_ends", None
                    )
            return result, event

        def wrapped_pp_prepare_tensor_dict(self, result, batch):
            tensor_dict = original_pp_prepare_tensor_dict(self, result, batch)
            if hasattr(result, "simulation_reserved_drafts"):
                tensor_dict[SIM_PP_DRAFTS_KEY] = result.simulation_reserved_drafts
            timing = _extract_simulation_timing(result)
            if timing is not None:
                tensor_dict[SIM_PP_TIMING_KEY] = timing.to_pp_payload()
            return tensor_dict

        def wrapped_pp_prep_batch_result(self, batch, mb_metadata, pp_outputs):
            output_result = original_pp_prep_batch_result(
                self, batch, mb_metadata, pp_outputs
            )
            if hasattr(mb_metadata, "simulation_reserved_drafts"):
                reserved = mb_metadata.simulation_reserved_drafts
                accepted = pp_outputs.tensors[SIM_PP_DRAFTS_KEY]
                apply_verify_result(
                    self,
                    batch,
                    output_result,
                    [reserved[req.rid] for req in batch.reqs],
                    [accepted[req.rid] for req in batch.reqs],
                )
            # Read without popping: non-last ranks forward pp_outputs.tensors
            # around the PP ring on the next iteration.
            payload = (
                pp_outputs.tensors.get(SIM_PP_TIMING_KEY)
                if pp_outputs is not None
                else None
            )
            if payload is not None:
                timing = ForwardTiming.from_pp_payload(
                    payload, mode=C_SchedulerHook.SIM_MODE
                )
                if not is_pp_rank_zero():
                    # PP0 already synchronized this output before relaying it
                    # around the ring; avoid re-sleeping on stale payloads.
                    timing.synchronized = True
                output_result.simulation_timing = timing
                if mb_metadata is not None:
                    mb_metadata._sim_pp_output_timing = timing
                    if offline:
                        output_result.simulation_preprocess = getattr(
                            mb_metadata, "_sim_pp_preprocess", 0.0
                        )
                        output_result.simulation_l2_stats = getattr(
                            mb_metadata,
                            "_sim_pp_l2_stats",
                            StateManager.pop_hicache_l2_load_stats(),
                        )
                        prefill_ends = getattr(
                            mb_metadata, "_sim_pp_prefill_ends", None
                        )
                        if prefill_ends is not None:
                            output_result.simulation_prefill_ends = prefill_ends
            return output_result

        def wrapped_pp_make_skip_output_result(self, batch, mb_metadata):
            next_pp_outputs, batch_result, d2h_event = (
                original_pp_make_skip_output_result(self, batch, mb_metadata)
            )
            stage_timing = (
                getattr(mb_metadata, "_sim_pp_stage_timing", None)
                if mb_metadata is not None
                else None
            )
            if stage_timing is not None:
                batch_result.simulation_timing = stage_timing
                if offline:
                    batch_result.simulation_preprocess = getattr(
                        mb_metadata, "_sim_pp_preprocess", 0.0
                    )
                    batch_result.simulation_l2_stats = getattr(
                        mb_metadata,
                        "_sim_pp_l2_stats",
                        StateManager.pop_hicache_l2_load_stats(),
                    )
            return next_pp_outputs, batch_result, d2h_event

        def wrapped_pp_result_done_event(
            self, mb_metadata, *, side_stream: bool = False
        ):
            native_event = original_pp_result_done_event(
                self, mb_metadata, side_stream=side_stream
            )
            if mb_metadata is None:
                return native_event
            timing = getattr(mb_metadata, "_sim_pp_output_timing", None)
            if timing is not None:
                mb_metadata._sim_pp_output_timing = None
            elif side_stream:
                timing = getattr(mb_metadata, "_sim_pp_stage_timing", None)
            if timing is not None:
                timing.native_event = native_event
                return timing
            return native_event

        target.__init__ = wrapped_init
        target.process_batch_result = process_timed_result
        if original_process_disagg_prefill_transfer_queue is not None:

            @wraps(original_process_disagg_prefill_transfer_queue)
            def wrapped_process_disagg_prefill_transfer_queue(self, *args, **kwargs):
                done_reqs = original_process_disagg_prefill_transfer_queue(
                    self, *args, **kwargs
                )
                if done_reqs:
                    _flush_buffer_mode_writes(self)
                return done_reqs

            target.process_disagg_prefill_transfer_queue = (
                wrapped_process_disagg_prefill_transfer_queue
            )
        if original_pp_launch_batch is not None:
            target._pp_launch_batch = wrapped_pp_launch_batch
        if original_pp_prepare_tensor_dict is not None:
            target._pp_prepare_tensor_dict = wrapped_pp_prepare_tensor_dict
        if original_pp_prep_batch_result is not None:
            target._pp_prep_batch_result = wrapped_pp_prep_batch_result
        if original_pp_make_skip_output_result is not None:
            target._pp_make_skip_output_result = wrapped_pp_make_skip_output_result
        if original_pp_result_done_event is not None:
            target._pp_result_done_event = wrapped_pp_result_done_event
        if hasattr(target, "_pp_pd_early_send_enabled"):
            # Simulator replaces Mooncake RDMA with FakeKVSender and has no GPU
            # stream/Event D2H pipeline on CPU.
            target._pp_pd_early_send_enabled = lambda self: False
        if not offline:
            return

        original_prefetch_kvcache = target._prefetch_kvcache
        original_get_new_batch_prefill = target.get_new_batch_prefill
        original_get_new_prebuilt_batch = target.get_new_prebuilt_batch
        original_run_batch = target.run_batch
        original_init_request_dispatcher = target.init_request_dispatcher

        def wrapped_recv_requests(self, *args, **kwargs) -> list:
            recv_reqs = original_recv_requests(self, *args, **kwargs)
            if not is_pp_rank_zero():
                return recv_reqs
            C_SchedulerHook.REQ_DISPATCHER.add(recv_reqs)
            return C_SchedulerHook.REQ_DISPATCHER.dispatch()

        def _has_inflight_results(scheduler) -> bool:
            return bool(
                getattr(scheduler, "result_queue", ())
                or getattr(scheduler, "inflight_steps", ())
            )

        def _has_active_pipeline_or_prefill_state(scheduler) -> bool:
            bootstrap_q = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
            return (
                any(mb is not None for mb in getattr(scheduler, "mbs", ()))
                or any(
                    not rmb.is_empty() for rmb in getattr(scheduler, "running_mbs", ())
                )
                or _has_inflight_results(scheduler)
                or getattr(scheduler, "chunked_req", None) is not None
                or bool(getattr(scheduler, "chunked_reqs", None))
                or bool(bootstrap_q is not None and getattr(bootstrap_q, "queue", None))
                or bool(getattr(scheduler, "disagg_prefill_transfer_queue", None))
                or bool(getattr(scheduler, "disagg_prefill_inflight_queue", None))
            )

        def waits_without_batch(scheduler, running_batch) -> bool:
            """No batch runs, but a request waits to be scheduled or for its KV."""
            if _has_inflight_results(scheduler):
                return False
            decode_queues = (
                scheduler.disagg_decode_prealloc_queue,
                scheduler.disagg_decode_transfer_queue,
            )
            return len(running_batch.reqs) == 0 and (
                len(scheduler.waiting_queue) > 0
                or any(
                    queue is not None and len(queue.queue) > 0
                    for queue in decode_queues
                )
            )

        def idle_advance() -> float:
            # Land exactly on the next KV transfer completion, since a fixed step
            # would round every transfer up, but never past the next arrival.
            now = StateManager.get_global_clock()
            target = StateManager.next_pending_transfer_completion(now)
            if target is None:
                return IDLE_CLOCK_STEP_S

            if C_SchedulerHook.REQ_DISPATCHER.has_next():
                target = min(
                    target, C_SchedulerHook.REQ_DISPATCHER.next_req_from_future_ts()
                )

            return max(0.0, target - now)

        def _is_pp_stage_idle(scheduler, new_batch, running_batch) -> bool:
            return (
                new_batch is None
                and len(running_batch.reqs) == 0
                and not _has_active_pipeline_or_prefill_state(scheduler)
                and not _has_pending_hicache_writes(scheduler)
            )

        def account_new_batch(scheduler, new_batch, running_batch) -> None:
            """Record queueing for an admitted batch, or move an idle clock."""
            now = time.time()
            if new_batch is not None:
                for req in new_batch.reqs:
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    if req_stats.queue_end == -1:
                        req_stats.final_device_hit_len = req.cached_tokens
                        req_stats.queue_end = StateManager.get_global_clock()
                    else:
                        # Chunked request
                        pass
            elif waits_without_batch(scheduler, running_batch):
                # Prefetching, or a decode instance waiting on a KV cache transfer:
                # those requests sit in the transfer queue, not in waiting_queue.
                advance = idle_advance()
                StateManager.step_global_clock(advance)
                StateManager.set_current_inference_dur(advance)
            else:
                # Idle stage, there are some requests pendding in the future queue.
                if (
                    C_SchedulerHook.REQ_DISPATCHER.has_next()
                    and not _has_active_pipeline_or_prefill_state(scheduler)
                    and len(running_batch.reqs) == 0
                ):
                    next_created_time = (
                        C_SchedulerHook.REQ_DISPATCHER.next_req_from_future_ts()
                    )
                    if getattr(scheduler, "enable_hicache_storage", False):
                        if getattr(
                            getattr(scheduler, "pp_group", None), "world_size", 1
                        ) == 1 and hasattr(scheduler, "_process_hicache_events"):
                            for _ in range(3):
                                scheduler._process_hicache_events(
                                    should_retry_storage_prefetch=False
                                )
                        else:
                            waits = getattr(scheduler, "_sim_idle_write_waits", 0)
                            if _has_pending_hicache_writes(scheduler) and waits < 2000:
                                scheduler._sim_idle_write_waits = waits + 1
                                wait_t0 = time.time()
                                time.sleep(0.0005)
                                StateManager.record_prediction_time(
                                    time.time() - wait_t0
                                )
                                return
                            scheduler._sim_idle_write_waits = 0
                    # Host work can consume the idle gap; do not charge it again after the jump.
                    last_real_time = StateManager.get_last_real_time_ts()
                    if last_real_time and not ConfigManager.ignore_cpu_overhead():
                        StateManager.step_global_clock(
                            StateManager.elapsed_without_prediction(now)
                        )
                    StateManager.set_global_clock(
                        max(StateManager.get_global_clock(), next_created_time + 1e-6)
                    )
                    StateManager.set_last_real_time_ts(now)
            _notify_offline_l3_clock(scheduler)

        def wrapped_get_new_batch_prefill(self, *args, **kwargs):
            start = time.perf_counter()
            result = original_get_new_batch_prefill(self, *args, **kwargs)
            C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST = (
                time.perf_counter() - start
            )
            # Accept both a plan wrapper and a direct batch return value.
            new_batch = getattr(result, "batch_to_run", result)
            # A plan reports the running batch before self.running_batch is updated.
            running_batch = getattr(result, "running_batch", self.running_batch)
            if not is_pp_rank_zero():
                if _is_pp_stage_idle(self, new_batch, running_batch):
                    _notify_offline_l3_clock(self, sync_from_pp_zero=True)
                return result

            account_new_batch(self, new_batch, running_batch)
            logger.debug(
                f"Get new batch prefill: global iteration={StateManager.get_iteration()}, "
                f"new batch={new_batch.batch_size() if new_batch is not None else 0}, "
                f"waiting queue={len(self.waiting_queue)}"
            )

            return result

        def wrapped_get_new_prebuilt_batch(self, *args, **kwargs):
            start = time.perf_counter()
            new_batch = original_get_new_prebuilt_batch(self, *args, **kwargs)
            C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST = (
                time.perf_counter() - start
            )
            if not is_pp_rank_zero():
                if _is_pp_stage_idle(self, new_batch, self.running_batch):
                    _notify_offline_l3_clock(self, sync_from_pp_zero=True)
                return new_batch

            account_new_batch(self, new_batch, self.running_batch)
            if new_batch is not None:
                for req in new_batch.reqs:
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    # A single-token request finishes next, with no forward to record its service time.
                    if (
                        req_stats.output_length == 1
                        and not req_stats.gen_token_latencies
                    ):
                        req_stats.last_event_time = req_stats.queue_end
                        req_stats.gen_token_latencies.append(
                            req_stats.queue_end - req_stats.created_time
                        )
            logger.debug(
                f"Get new prebuilt batch: global iteration={StateManager.get_iteration()}, "
                f"new batch={new_batch.batch_size() if new_batch is not None else 0}, "
                f"prealloc queue={len(self.disagg_decode_prealloc_queue.queue)}, "
                f"transfer queue={len(self.disagg_decode_transfer_queue.queue)}"
            )
            return new_batch

        def wrapped_prefetch_kvcache(self, req, *args, **kwargs):
            ret = original_prefetch_kvcache(self, req, *args, **kwargs)
            if is_pp_rank_zero():
                req_stats = request_stats_manager.get_req_stats(req.rid)
                req_stats.recv_device_hit_len = req.prefix_len
                req_stats.recv_host_hit_len = req.host_hit_length
            return ret

        def wrapped_run_batch(self, batch, *args, **kwargs):
            record_early_sends = (
                self.server_args.disaggregation_mode == "prefill"
                and batch is not None
                and batch.forward_mode.is_extend()
            )
            sent_before = (
                [req.start_send_idx for req in batch.reqs] if record_early_sends else []
            )

            result = original_run_batch(self, batch, *args, **kwargs)

            if record_early_sends:
                # The overlap loop can schedule the next chunk on the same Req
                # before consuming this result. Keep the launch-time boundaries.
                result.simulation_prefill_ends = [req.extend_end for req in batch.reqs]
                # SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX sends a cached
                # prefix before the forward; the clock still reads the batch start.
                batch_start = StateManager.get_global_clock()
                for req, before in zip(batch.reqs, sent_before):
                    # A prior in-flight chunk can also advance start_send_idx.
                    # Its completion is recorded with that chunk's own result.
                    if before < req.start_send_idx <= req.cached_tokens:
                        req_stats = request_stats_manager.get_req_stats(req.rid)
                        req_stats.kv_prefill_chunks.append(
                            {"t": batch_start, "extend_end": req.start_send_idx}
                        )

            if _extract_simulation_timing(result) is not None:
                # The overlap loop may schedule a second batch before consuming
                # this one. Associate pre-forward work with its own result.
                result.simulation_preprocess = (
                    C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST
                )
                result.simulation_l2_stats = StateManager.pop_hicache_l2_load_stats()
            return result

        def wrapped_process_batch_result(self, batch, result, *args, **kwargs):
            # Decode starts with a token from prefill. A redundant in-flight
            # batch may also retire after the final token has been committed.
            decode_lengths = (
                [len(req.output_ids) for req in batch.reqs]
                if batch is not None
                and (
                    self.server_args.disaggregation_mode == "decode"
                    or self.sim_draft_distribution.enabled
                )
                else None
            )
            timing = _extract_simulation_timing(result)
            if timing is not None and is_pp_rank_zero():
                StateManager.inc_iteration()
                C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST += timing.prediction_cost
            process_batch_result_start = time.perf_counter()
            ret = process_timed_result(self, batch, result, *args, **kwargs)
            process_batch_result_end = time.perf_counter()

            if not is_pp_rank_zero():
                if timing is not None and batch is not None and len(batch.reqs) > 0:
                    StateManager.set_global_clock(
                        max(StateManager.get_global_clock(), timing.ready_at)
                    )
                    _notify_offline_l3_clock(self)
                return ret

            if batch is not None:
                if len(batch.reqs) == 0:
                    return ret

                if timing is None:
                    hicache_l2_load_dur = StateManager.pop_hicache_l2_load_dur()
                    hicache_l2_visible_load_dur = hicache_l2_load_dur
                    hicache_l2_load_stats = StateManager.pop_hicache_l2_load_stats()
                    preprocess = C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST
                else:
                    hicache_l2_load_dur = timing.load_duration
                    hicache_l2_visible_load_dur = timing.visible_load
                    hicache_l2_load_stats = result.simulation_l2_stats
                    preprocess = result.simulation_preprocess
                hicache_l2_backup_dur = StateManager.pop_hicache_l2_backup_dur()
                current_inference_dur = StateManager.get_current_inference_dur()
                now = time.time()
                cpu_overhead = 0.0
                if not ConfigManager.ignore_cpu_overhead():
                    cpu_overhead = StateManager.elapsed_without_prediction(now)
                    StateManager.step_global_clock(cpu_overhead)
                if timing is None:
                    StateManager.step_global_clock(current_inference_dur)
                StateManager.set_last_real_time_ts(now)
                request_response_time = StateManager.get_global_clock()
                _notify_offline_l3_clock(self)
                # Record Prefill EXTEND completions. The runner converts these
                # events into page-aligned KV waves after the Prefill pass.
                prefill_ends = getattr(result, "simulation_prefill_ends", None)
                # Request statistics
                for index, req in enumerate(batch.reqs):
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    if prefill_ends is not None:
                        req_stats.kv_prefill_chunks.append(
                            {
                                "t": request_response_time,
                                "extend_end": prefill_ends[index],
                            }
                        )
                    previous_length = decode_lengths[index] if decode_lengths else 0
                    if len(req.output_ids) > previous_length:
                        req_stats.gen_token_latencies.append(
                            request_response_time
                            - req_stats.last_event_time  # queue duration
                        )
                        if self.sim_draft_distribution.enabled:
                            req_stats.gen_token_latencies.extend(
                                [0.0] * (len(req.output_ids) - previous_length - 1)
                            )
                        req_stats.last_event_time = request_response_time
                # Iteration statistics
                iter_record = {
                    "requests": timing.batch.request_info() if timing else [],
                    "forward_latency": current_inference_dur,
                    "l2_load_latency": hicache_l2_load_dur,
                    "l2_visible_load_latency": hicache_l2_visible_load_dur,
                    "l2_blocking_wall_latency": timing.blocked_load_wall
                    if timing
                    else 0.0,
                    **hicache_l2_load_stats,
                    "l2_backup_latency": hicache_l2_backup_dur,
                    "preprocess_latency": preprocess,
                    "postprocess_latency": max(
                        process_batch_result_end - process_batch_result_start,
                        0.0,
                    ),
                    "cpu_overhead": cpu_overhead,
                }
                if (
                    self.sim_draft_distribution.enabled
                    and batch.forward_mode.is_decode()
                ):
                    iter_record["num_correct_drafts_per_req"] = (
                        result.num_correct_drafts_per_req_cpu
                    )
                if timing is not None and len(timing.stage_durations) > 1:
                    iter_record["stage_latencies"] = list(timing.stage_durations)
                    iter_record["pp_comm_latency"] = timing.comm_duration
                if timing is not None and timing.stage_predictor_metrics:
                    C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS = (
                        timing.stage_predictor_metrics
                    )
                C_SchedulerHook.ITERATION_STATS.append(iter_record)
            else:
                now = time.time()
                if not ConfigManager.ignore_cpu_overhead():
                    StateManager.step_global_clock(
                        StateManager.elapsed_without_prediction(now)
                    )
                StateManager.set_last_real_time_ts(now)

            return ret

        def override_profile(self, req, *args, **kwargs):
            runner = self.tp_worker.model_runner
            predictor = runner.simulation_predictor
            dispatched_stats = [
                item
                for item in request_stats_manager.get_all_req_stats()
                if item.rid and item.input_length > 0 and item.created_time >= 0
            ]
            # SGLangBenchmarkRunner invokes start_profile() to both start and
            # flush a pass, whereas HTTP serving pairs START_PROFILE/STOP_PROFILE.
            # Keep START_PROFILE idempotent until at least one request is dispatched.
            has_activity = bool(dispatched_stats) or getattr(
                self, "_sim_profile_ran_batch", False
            )
            is_starting = req.req_type.name == "START_PROFILE" and not (
                C_SchedulerHook.REQ_DISPATCHER.profile_active and has_activity
            )
            if not is_starting:
                if _can_drain_hicache_locally(self):
                    # ingest_requests() runs before get_next_batch_to_run(); drain
                    # final-batch D2H -> L3 writes and ACKs (up to 3 ticks for
                    # buffer_only mode) in lockstep across TP/CP ranks before reset.
                    for _ in range(3):
                        self._process_hicache_events(
                            should_retry_storage_prefetch=False
                        )
                else:
                    tree_cache = getattr(self, "tree_cache", None)
                    writing_check = getattr(tree_cache, "writing_check", None)
                    if writing_check is not None:
                        writing_check(write_back=True)
                    controller = getattr(tree_cache, "cache_controller", None)
                    drain_backup = getattr(controller, "handle_backup_operation", None)
                    if drain_backup is not None:
                        drain_backup()
                _notify_offline_l3_clock(self, finished=True)
            stats: list[RequestStats] = dispatched_stats if is_pp_rank_zero() else []
            output_dir = Envs.output_dir()
            error = None

            if is_pp_rank_zero():
                iterations = C_SchedulerHook.ITERATION_STATS
                cost = C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST
                if C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS is not None:
                    counters = _aggregate_stage_predictor_metrics(
                        C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS
                    )
                else:
                    counters = predictor.get_metrics() if predictor is not None else {}

                if stats:
                    stats.sort(key=lambda req: req.created_time)
                    min_created_time = stats[0].created_time
                    # Align timestamps
                    for item in stats:
                        item.created_time -= min_created_time
                        item.queue_start -= min_created_time
                        item.queue_end -= min_created_time
                        item.last_event_time -= min_created_time
                        for chunk in item.kv_prefill_chunks:
                            chunk["t"] -= min_created_time

                    metrics = calc_metrics(stats)
                    metrics["time_cost"] = (
                        time.time() - StateManager.get_last_flush_time_ts()
                    )
                    metrics["predictor_time_cost"] = cost
                    metrics.update(calc_iteration_metrics(iterations, metrics))
                    metrics.update(counters)
                    if C_SchedulerHook.KV_LAYOUT is not None:
                        metrics["kv_layout"] = C_SchedulerHook.KV_LAYOUT

                    try:
                        with open(f"{output_dir}/metrics.json", "w") as f:
                            f.write(json.dumps(metrics, cls=CustomJsonEncoder) + "\n")

                        with open(f"{output_dir}/iteration.jsonl", "w") as f:
                            for item in iterations:
                                f.write(json.dumps(item) + "\n")

                        with open(f"{output_dir}/request.jsonl", "w") as f:
                            for item in stats:
                                f.write(json.dumps(asdict(item)) + "\n")

                        logger.info(f"Simulation results saved to {output_dir}.")

                    except (OSError, TypeError, ValueError) as exc:
                        logger.exception("Failed to write the simulator profile")
                        error = str(exc)

            result = {"total_request": len(stats), "output_directory": output_dir}
            self._sim_profile_ran_batch = False
            runner.simulation_ready_at = 0.0
            StateManager.reset()
            StateManager.set_last_flush_time_ts(time.time())
            request_stats_manager.reset()
            C_SchedulerHook.ITERATION_STATS.clear()
            C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS = None
            C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST = 0
            C_SchedulerHook.REQ_DISPATCHER.reset()
            C_SchedulerHook.REQ_DISPATCHER.profile_active = is_starting
            if is_starting:
                _notify_offline_l3_clock(self, starting=True)
            if predictor is not None:
                predictor.reset_metrics()

            ProfileReqOutput = getattr(
                importlib.import_module("sglang.srt.managers.io_struct"),
                "ProfileReqOutput",
            )
            return ProfileReqOutput(
                success=error is None,
                message=error
                if error is not None
                else json.dumps(result, cls=CustomJsonEncoder),
            )

        def wrapped_init_request_dispatcher(self, *args, **kwargs):
            ret = original_init_request_dispatcher(self, *args, **kwargs)

            _request_dispatcher = getattr(self, "_request_dispatcher", None)

            if _request_dispatcher is not None:
                for ty in _request_dispatcher._mapping.keys():
                    if ty.__name__ == "ProfileReq":
                        _request_dispatcher._mapping[ty] = partial(
                            override_profile, self
                        )
            return ret

        target.get_new_batch_prefill = wrapped_get_new_batch_prefill
        target.get_new_prebuilt_batch = wrapped_get_new_prebuilt_batch
        target.run_batch = wrapped_run_batch
        target.process_batch_result = wrapped_process_batch_result
        target._prefetch_kvcache = wrapped_prefetch_kvcache
        target.init_request_dispatcher = wrapped_init_request_dispatcher

        if original_recv_requests:
            target.recv_requests = wrapped_recv_requests


class C_ScheduleBatchHook(BaseHook):
    HOOK_CLASS_NAME = "ScheduleBatch"
    HOOK_MODULE_NAME = "sglang.srt.managers.schedule_batch"

    @classmethod
    def hook(cls, target):
        from sglang_simulator.compat import is_cpu_engine_enabled

        if not is_cpu_engine_enabled():
            return
        import torch
        from torch.overrides import TorchFunctionMode

        class CpuBatchTransfers(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.pin_memory:
                    return args[0]
                return func(*args, **(kwargs or {}))

        prepare = target.prepare_for_decode

        def prepare_for_decode(self, *args, **kwargs):
            # Hybrid state tracking pins its host mask before copying it. Both
            # the producer and consumer of that mask are on CPU in this mode.
            with CpuBatchTransfers():
                return prepare(self, *args, **kwargs)

        target.prepare_for_decode = prepare_for_decode
