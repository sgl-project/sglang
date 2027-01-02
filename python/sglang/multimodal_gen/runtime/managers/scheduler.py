# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import dataclasses
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from enum import Enum
from typing import Any, Callable, Iterator, List

import msgspec
import torch
import zmq

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
    SchedulerDisaggMixin,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    encode_message,
    local_types,
)
from sglang.multimodal_gen.runtime.distributed.utils import broadcast_pyobj
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    AutoResidencyReq,
    GetDisaggStatsReq,
    ListLorasReq,
    MergeLoraWeightsReq,
    ReleaseRealtimeSessionReq,
    SetLoraReq,
    ShutdownReq,
    StartProfileReq,
    StopProfileReq,
    UnmergeLoraWeightsReq,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
    GetWeightsChecksumReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorCheckerReqInput,
    UpdateWeightFromTensorReqInput,
)
from sglang.multimodal_gen.runtime.ipc.array import (
    is_local_endpoint,
    spill_large_arrays_to_file_refs,
)
from sglang.multimodal_gen.runtime.ipc.cuda import (
    materialize_cuda_refs,
    release_retained_producer_tensors,
    spill_cuda_tensors,
)
from sglang.multimodal_gen.runtime.managers.cpu_worker import CPUWorker
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    PLACEMENT_STATUS_CACHE_HIT,
)
from sglang.multimodal_gen.runtime.managers.progress_reporter import (
    get_progress_reporter,
    init_progress_reporter,
)
from sglang.multimodal_gen.runtime.managers.request_cancel import (
    init_request_cancel,
    poll_cancellations,
)
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.dynamic_batch_admission import (
    BatchAdmissionController,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.pi05_segment_scheduler import (
    Pi05SegmentSchedulerMixin,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.request_gc import (
    request_gc,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.request_watchdog import (
    init_execution_reporter,
    install_stack_dump_handler,
)
from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics
from sglang.multimodal_gen.runtime.observability.profiler import maybe_record_function
from sglang.multimodal_gen.runtime.observability.trace_wrapper import (
    DiffStage,
    trace_slice,
)
from sglang.multimodal_gen.runtime.pipelines_core import Req
from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
    normalize_output_seeds,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    BatchMetricsWindow,
    OutputBatch,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    slice_rollout_trajectory_range,
)
from sglang.multimodal_gen.runtime.post_training.scheduler_post_training_mixin import (
    SchedulerPostTrainingMixin,
)
from sglang.multimodal_gen.runtime.server_args import (
    PortArgs,
    ServerArgs,
    configure_media_url_policy,
    set_global_server_args,
)
from sglang.multimodal_gen.runtime.utils.common import get_zmq_socket
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.warmup.server import (
    SchedulerWarmupMixin,
    get_first_generation_req,
    is_warmup_req,
    should_return_warmup_result,
)

logger = init_logger(__name__)

_MAX_RECV_REQS_PER_POLL = 1024
_BATCH_METRICS_LOG_INTERVAL = 5
# Each pending finalize pins one request's output tensor on the GPU; arbitrary,
# picked to bound that memory while still hiding one save behind one forward.
_MAX_INFLIGHT_FINALIZES = 2
# Longest an idle loop with a finalize in flight goes without checking for requests.
_FINALIZE_IDLE_WAIT_S = 0.001


class _DeferredOutput(msgspec.Struct):
    """Forward result whose materialization and reply run off the event loop.

    Never crosses the IPC boundary: the finalize thread runs finalize() and
    then replies with the inner OutputBatch itself.
    """

    output_batch: OutputBatch
    finalize: Callable[[], None]


@dataclasses.dataclass(frozen=True)
class _SequentiallyReturnedOutputs:
    outputs: Iterator[OutputBatch]


class Scheduler(
    Pi05SegmentSchedulerMixin,
    SchedulerWarmupMixin,
    SchedulerPostTrainingMixin,
    SchedulerDisaggMixin,
):
    """
    Runs the main event loop for the rank 0 worker.
    It listens for external requests via ZMQ and coordinates with other workers.
    This class does NOT manage worker processes.
    """

    # instances built without __init__ (tests) still get a lock for the socket
    _socket_lock = threading.Lock()

    metrics: DiffusionMetrics | None = None

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        port_args: PortArgs,
        local_rank: int | None = None,
    ):
        from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
            local_types_for_server,
        )

        self._local_types = local_types_for_server(server_args)
        self.server_args = server_args

        # local_rank is the physical GPU index for torch.cuda.set_device.
        # In non-disagg mode, it equals gpu_id. In disagg mode, it may differ
        # (e.g., denoiser rank 0 on physical GPU 1).
        if local_rank is None:
            local_rank = gpu_id

        set_global_server_args(server_args=server_args)
        configure_media_url_policy(server_args)

        # Each DP replica is a contiguous rank block (dp is the outermost
        # layout axis); its first rank binds the replica's ingress, and the
        # sp/cfg/tp broadcast relay in recv_reqs -- replica-internal by
        # construction -- fans requests out within the replica only.
        gpus_per_replica = max(1, server_args.num_gpus // server_args.dp_size)
        self.dp_replica = gpu_id // gpus_per_replica
        self.context = zmq.Context(io_threads=2)
        if gpu_id % gpus_per_replica == 0:
            endpoint = server_args.scheduler_endpoint_for(self.dp_replica)
            # router allocates identify (envelope) for each connection
            # Clients connect to the configured endpoint, so never move to another port.
            self.receiver, actual_endpoint = get_zmq_socket(
                self.context, zmq.ROUTER, endpoint, True, same_port=True
            )
            logger.info(
                f"Scheduler (dp replica {self.dp_replica}) bind at endpoint: "
                f"{actual_endpoint}"
            )
            if server_args.progress_endpoint is not None:
                init_progress_reporter(
                    context=self.context, endpoint=server_args.progress_endpoint
                )
            reporter = init_execution_reporter(
                self.context, server_args, self.dp_replica
            )
            if reporter is not None:
                self._dispatch_items = reporter.watch_dispatch(self._dispatch_items)
                # grouped requests may execute lazily while the results are returned
                self._return_results_sequentially = reporter.watch_dispatch(
                    self._return_results_sequentially
                )
        else:
            self.receiver = None
        install_stack_dump_handler(server_args)
        if server_args.cancel_endpoint is not None:
            # every rank takes part in each stop decision; only the driver
            # receives the cancelled request ids
            init_request_cancel(
                endpoint=server_args.cancel_endpoint,
                context=self.context if self.receiver is not None else None,
            )
        from sglang.multimodal_gen.runtime.platforms import current_platform

        Exec_worker = CPUWorker if current_platform.is_cpu() else GPUWorker
        worker = Exec_worker(
            local_rank=local_rank,
            master_port=port_args.master_port,
            rank=gpu_id,
            server_args=server_args,
        )
        self.worker = worker
        self.metrics = worker.metrics
        self.gpu_id = gpu_id
        self._show_warmup_progress = gpu_id == 0
        self._running = True

        self.request_handlers = {
            AutoResidencyReq: self._handle_auto_residency,
            SetLoraReq: self._handle_set_lora,
            MergeLoraWeightsReq: self._handle_merge_lora,
            UnmergeLoraWeightsReq: self._handle_unmerge_lora,
            StartProfileReq: self._handle_start_profile,
            StopProfileReq: self._handle_stop_profile,
            Req: self._handle_generation,
            ListLorasReq: self._handle_list_loras,
            ShutdownReq: self._handle_shutdown,
            ReleaseRealtimeSessionReq: self._handle_release_realtime_session,
            GetDisaggStatsReq: self._handle_get_disagg_stats,
            UpdateWeightFromDiskReqInput: self._handle_update_weights_from_disk,
            UpdateWeightFromTensorReqInput: self._handle_update_weights_from_tensor,
            UpdateWeightFromTensorCheckerReqInput: (
                self._handle_update_weights_from_tensor_checker
            ),
            GetWeightsChecksumReqInput: self._handle_get_weights_checksum,
            ReleaseMemoryOccupationReqInput: self._handle_release_memory_occupation,
            ResumeMemoryOccupationReqInput: self._handle_resume_memory_occupation,
        }

        # FIFO queue entries: (identity, request, enqueue_ts_s)
        self.waiting_queue: deque[tuple[bytes | None, Any, float]] = deque()
        self._pi05_arrivals: dict[int, tuple[float, int]] = {}
        self._pi05_sequence = 0
        self._batching_max_size = server_args.batching_max_size
        self._batching_delay_s = server_args.batching_delay_ms / 1000.0
        self._batch_metrics_enabled = server_args.enable_batching_metrics
        self._batch_metrics_window = BatchMetricsWindow()
        self._batch_admission = BatchAdmissionController(server_args, gpu_id=local_rank)
        self._poller = zmq.Poller()
        if self.receiver is not None:
            self._poller.register(self.receiver, zmq.POLLIN)

        self.req_based_warmup_scheduled = False
        # warmup progress tracking
        self._warmup_total = 0
        self._warmup_processed = 0
        self._warmup_progress_bar: Any | None = None
        self._logged_server_ready_after_warmup = False
        self._checked_bcg_capture = False

        # Maximum consecutive errors before terminating the event loop
        self._max_consecutive_errors = 3
        self._consecutive_error_count = 0

        self._async_output_save = isinstance(self.worker, GPUWorker) and (
            server_args.async_output_save or self.worker.overlap_image_encoding
        )
        self._finalize_executor: ThreadPoolExecutor | None = None
        self._inflight_finalizes: deque[Future] = deque()
        # The finalize thread replies on the event loop's ROUTER socket, and a
        # zmq socket must never be used by two threads at once.
        self._socket_lock = threading.Lock()
        if self._async_output_save:
            self._finalize_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="sgl-diffusion-finalize"
            )

        self._init_disagg_state(server_args, local_rank)

        if self._batch_metrics_enabled:
            logger.info(
                "Dynamic batch metrics enabled; logging summary every %d dispatches.",
                _BATCH_METRICS_LOG_INTERVAL,
            )

    def get_disagg_metrics(self) -> dict | None:
        """Return disagg role metrics snapshot, or None if not in disagg mode."""
        if self._disagg_metrics is None:
            return None
        return self._disagg_metrics.snapshot().to_dict()

    def _handle_get_disagg_stats(self, _reqs: List[Any]) -> OutputBatch:
        """Handle stats request — return disagg metrics via OutputBatch.output."""
        stats = self.get_disagg_metrics()
        return OutputBatch(
            output=stats or {"role": "monolithic", "message": "not in disagg mode"}
        )

    def _handle_auto_residency(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        if not isinstance(self.worker, GPUWorker):
            return OutputBatch(error="auto residency requires a GPU worker")
        if req.action == "check_cache":
            result = self.worker.check_auto_residency_cache()
            if (
                isinstance(result.output, dict)
                and result.output.get("status") == PLACEMENT_STATUS_CACHE_HIT
            ):
                self._finish_warmup_progress_bar()
            return result
        if req.action == "rollback":
            return self.worker.rollback_auto_residency()
        if req.action in ("apply", "validate"):
            return self.worker.apply_auto_residency(
                validate_only=req.action == "validate"
            )
        return OutputBatch(error=f"Unknown auto residency action: {req.action!r}")

    def _handle_set_lora(self, reqs: List[Any]) -> OutputBatch:
        # TODO: return set status
        # TODO: return with SetLoRAResponse or something more appropriate
        req = reqs[0]
        return self.worker.set_lora(
            req.lora_nickname,
            req.lora_path,
            req.target,
            req.strength,
            req.merge_mode,
            req.lora_alpha,
        )

    def _handle_merge_lora(self, reqs: List[Any]):
        req = reqs[0]
        return self.worker.merge_lora_weights(req.target, req.strength)

    def _handle_unmerge_lora(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        return self.worker.unmerge_lora_weights(req.target)

    def _handle_list_loras(self, _reqs: List[Any]) -> OutputBatch:
        return self.worker.list_loras()

    def _handle_shutdown(self, _reqs: List[Any]) -> OutputBatch:
        self._running = False
        return OutputBatch()

    def _handle_start_profile(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        return self.worker.start_profile(
            output_dir=req.output_dir,
            profile_id=req.profile_id,
            activities=req.activities,
            with_stack=req.with_stack,
            record_shapes=req.record_shapes,
        )

    def _handle_stop_profile(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        return self.worker.stop_profile(export_trace=req.export_trace)

    def _handle_release_realtime_session(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        return self.worker.release_realtime_session(req.session_id)

    def _handle_update_weights_from_disk(self, reqs: List[Any]) -> OutputBatch:
        """Handle update_weights_from_disk request for RL workflows."""
        if self.worker.is_sleeping():
            raise RuntimeError(
                "Cannot update weights while the server is sleeping. "
                "Call resume_memory_occupation first."
            )
        return super()._handle_update_weights_from_disk(reqs)

    @staticmethod
    def _normalize_generation_reqs(reqs: list[Any]) -> list[Req]:
        if len(reqs) == 1 and isinstance(reqs[0], list):
            return reqs[0]
        return reqs

    def _dispatch_single_request(self, req_or_group: Any) -> OutputBatch:
        if isinstance(req_or_group, list):
            if not all(isinstance(req, Req) for req in req_or_group):
                return OutputBatch(
                    error=f"Unknown request group type: {type(req_or_group)}"
                )
            return self._handle_generation(req_or_group, allow_dynamic_batching=False)

        handler = self.request_handlers.get(type(req_or_group))
        if handler is None:
            return OutputBatch(error=f"Unknown request type: {type(req_or_group)}")
        return handler([req_or_group])

    def _dispatch_items(
        self, items: list[tuple[bytes | None, Any]]
    ) -> OutputBatch | list[OutputBatch] | _SequentiallyReturnedOutputs:
        """Dispatch ready queue items; several plain `Req`s form one dynamic batch."""
        reqs = [item[1] for item in items]
        if len(reqs) > 1 and all(isinstance(req, Req) for req in reqs):
            return self._handle_generation(reqs, allow_dynamic_batching=True)
        if len(reqs) > 1:
            return [self._dispatch_single_request(req) for req in reqs]
        return self._dispatch_single_request(reqs[0])

    def _handle_generation(
        self, reqs: list[Any], *, allow_dynamic_batching: bool = True
    ):
        """Dispatch generation requests, merging compatible requests when allowed."""
        reqs = self._normalize_generation_reqs(reqs)
        if (
            allow_dynamic_batching
            and len(reqs) > 1
            and any(req.cancellable for req in reqs)
        ):
            # filter before merging; a running mixed batch cannot stop just one member
            errors = [GPUWorker._cancel_error(req) for req in reqs]
            if any(error is not None for error in errors):
                live = [req for req, error in zip(reqs, errors) if error is None]
                outputs = (
                    self._handle_generation(
                        live, allow_dynamic_batching=allow_dynamic_batching
                    )
                    if live
                    else []
                )
                streaming = isinstance(outputs, _SequentiallyReturnedOutputs)
                if streaming:
                    outputs = outputs.outputs
                elif not isinstance(outputs, list):
                    outputs = [outputs]
                live_outputs = iter(outputs)
                restored = (
                    OutputBatch(error=str(error), cancelled=True)
                    if error is not None
                    else next(live_outputs)
                    for error in errors
                )
                return (
                    _SequentiallyReturnedOutputs(restored)
                    if streaming
                    else list(restored)
                )
        if self._async_output_save:
            # continuous forward/save overlap must occasionally leave GC enabled
            if request_gc.needs_collection_window() or any(
                req.is_warmup or req.extra.get("server_internal_prewarm")
                for req in reqs
            ):
                while self._inflight_finalizes:
                    self._inflight_finalizes.popleft().result()
            # Reserve capacity before any forward allocates another output.
            # The single finalize worker completes futures in FIFO order.
            while len(self._inflight_finalizes) >= _MAX_INFLIGHT_FINALIZES:
                self._inflight_finalizes.popleft().result()
            self._reap_finalizes()
        if self.worker.is_sleeping():
            raise RuntimeError(
                "Server is sleeping. Call resume_memory_occupation first."
            )
        warmup_reqs = [req for req in reqs if req.is_warmup]
        if warmup_reqs:
            self._ensure_warmup_progress_bar(warmup_reqs[0])
        progress_reporter = get_progress_reporter()
        if progress_reporter is not None:
            for req in reqs:
                if req.report_progress and not req.is_warmup:
                    progress_reporter.start(request_ids=req.client_request_ids())

        # Use the head request trace context for scheduler-side dispatch work.
        req = reqs[0]
        req.trace_ctx.rebuild_thread_context()
        with trace_slice(
            req.trace_ctx,
            DiffStage.SCHEDULER_DISPATCH,
            thread_finish_flag=True,
        ):
            if (
                len(reqs) == 1
                and self.server_args.pipeline_config.supports_sequential_multi_output_inference()
                and max(1, int(req.num_outputs_per_prompt or 1)) > 1
            ):
                return _SequentiallyReturnedOutputs(
                    self._iter_grouped_outputs_sequentially(reqs)
                )

            if len(reqs) == 1 or not allow_dynamic_batching:
                if self._async_output_save and len(reqs) == 1:
                    return self._execute_forward_with_deferred_save(reqs)
                return self.worker.execute_forward(reqs)

            if self.server_args.pipeline_config.supports_native_grouped_requests():
                return self._execute_generation_grouped(reqs)

            merged_req = self._try_merge_generation_reqs(reqs)
            if merged_req is None:
                return self._execute_generation_sequential(reqs)

            batch_size = len(reqs)
            try:
                output_batch = self.worker.execute_forward([merged_req])
                if output_batch.cancelled:
                    # the worker logged the cancel
                    return self._build_dynamic_batch_error_outputs(
                        reqs=reqs, error_msg=output_batch.error, cancelled=True
                    )
                if output_batch.error:
                    if output_batch.active_request_indices is not None:
                        try:
                            active_indices = [
                                int(idx) for idx in output_batch.active_request_indices
                            ]
                        except (TypeError, ValueError):
                            active_indices = []
                        active_set = set(active_indices)
                        if (
                            active_set
                            and len(active_set) == len(active_indices)
                            and len(active_set) < len(reqs)
                            and all(0 <= idx < len(reqs) for idx in active_set)
                        ):
                            logger.error(
                                "Dynamic batch execution returned error for active "
                                "member(s): %s",
                                output_batch.error,
                            )
                            return [
                                OutputBatch(
                                    error=output_batch.error,
                                    fatal_error=output_batch.fatal_error,
                                )
                                if req_index in active_set
                                else OutputBatch(
                                    error=str(
                                        RequestCancelledError(
                                            original_req.client_request_ids()
                                        )
                                    ),
                                    cancelled=True,
                                )
                                for req_index, original_req in enumerate(reqs)
                            ]
                    logger.error(
                        "Dynamic batch execution returned error. Skipping sequential fallback and returning errors: %s",
                        output_batch.error,
                    )
                    return self._build_dynamic_batch_error_outputs(
                        reqs=reqs,
                        error_msg=output_batch.error,
                    )

                split_outputs = self._split_batched_output(output_batch, reqs)
                if split_outputs is None:
                    logger.error(
                        "Failed to split dynamic batched output cleanly. Skipping sequential fallback and returning errors."
                    )
                    return self._build_dynamic_batch_error_outputs(
                        reqs=reqs,
                        error_msg="Dynamic batching failed: could not split merged output.",
                    )

                logger.info(
                    "Processed dynamic batch of %d/%d request(s) with max_delay=%.2fms",
                    batch_size,
                    self._batching_max_size,
                    self._batching_delay_s * 1000.0,
                )
                return split_outputs
            except Exception as e:
                logger.error(
                    "Dynamic batching failed (%s). Skipping sequential fallback and returning errors.",
                    e,
                    exc_info=True,
                )
                return self._build_dynamic_batch_error_outputs(
                    reqs=reqs,
                    error_msg=f"Dynamic batching failed: {e}",
                )

    def _execute_generation_grouped(
        self, reqs: List[Req]
    ) -> List[OutputBatch] | _SequentiallyReturnedOutputs:
        batch_size = len(reqs)
        if self.server_args.pipeline_config.supports_sequential_dit_inference():
            return _SequentiallyReturnedOutputs(
                self._iter_grouped_outputs_sequentially(reqs)
            )

        try:
            output_batch = self.worker.execute_forward(reqs)
            if output_batch.cancelled:
                # the worker logged the cancel
                return self._build_dynamic_batch_error_outputs(
                    reqs=reqs, error_msg=output_batch.error, cancelled=True
                )
            if output_batch.error:
                logger.error(
                    "Native grouped execution returned error. Returning per-request errors: %s",
                    output_batch.error,
                )
                return self._build_dynamic_batch_error_outputs(
                    reqs=reqs,
                    error_msg=output_batch.error,
                )

            split_outputs = self._split_batched_output(output_batch, reqs)
            if split_outputs is None:
                logger.error(
                    "Failed to split native grouped output cleanly. Returning per-request errors."
                )
                return self._build_dynamic_batch_error_outputs(
                    reqs=reqs,
                    error_msg="Native grouped execution failed: could not split output.",
                )

            logger.info(
                "Processed native grouped batch of %d/%d request(s) with max_delay=%.2fms",
                batch_size,
                self._batching_max_size,
                self._batching_delay_s * 1000.0,
            )
            return split_outputs
        except Exception as e:
            logger.error(
                "Native grouped execution failed (%s). Returning per-request errors.",
                e,
                exc_info=True,
            )
            return self._build_dynamic_batch_error_outputs(
                reqs=reqs,
                error_msg=f"Native grouped execution failed: {e}",
            )

    def _iter_grouped_outputs_sequentially(
        self, reqs: List[Req]
    ) -> Iterator[OutputBatch]:
        yield from self.worker.execute_forward_sequentially(reqs)
        logger.info(
            "Processed native grouped batch sequentially: %d/%d request(s) "
            "with max_delay=%.2fms",
            len(reqs),
            self._batching_max_size,
            self._batching_delay_s * 1000.0,
        )

    def _execute_generation_sequential(self, reqs: List[Req]) -> List[OutputBatch]:
        return [self.worker.execute_forward([req]) for req in reqs]

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(
            len(ordered) - 1,
            max(0, int(round((percentile / 100.0) * (len(ordered) - 1)))),
        )
        return ordered[index]

    def _freeze_signature_value(self, value: Any):
        """Convert a value into a hashable, order-stable form for signature comparison."""
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, dict):
            return {
                str(k): self._freeze_signature_value(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        if isinstance(value, (list, tuple)):
            return tuple(self._freeze_signature_value(v) for v in value)
        return repr(value)

    def _sampling_param_signature_items(self, req: Req) -> list[tuple[str, Any]] | None:
        """Return per-field sampling-param signature items, skipping batch_sig_exclude fields."""
        sp = req.sampling_params
        if sp is None or not dataclasses.is_dataclass(sp) or isinstance(sp, type):
            return None

        sp_fields = dataclasses.fields(sp)

        exclude_num_outputs = (
            self.server_args.pipeline_config.supports_sequential_dit_inference()
        )
        return [
            (f.name, self._freeze_signature_value(getattr(sp, f.name, None)))
            for f in sp_fields
            if not f.metadata.get("batch_sig_exclude", False)
            and not (exclude_num_outputs and f.name == "num_outputs_per_prompt")
            and not (
                self._pi05_segments_enabled()
                and self._is_pi05_segment_request(req)
                and f.name == "num_inference_steps"
            )
        ]

    def _diffusers_kwargs_signature_value(self, req: Req) -> Any:
        return self._freeze_signature_value((req.extra or {}).get("diffusers_kwargs"))

    def _build_dynamic_batch_signature(self, req: Req) -> tuple[Any, ...] | None:
        """Build the request compatibility signature for dynamic batching.

        The signature is built from batch-shared `SamplingParams` fields, plus
        generation-affecting `extra.diffusers_kwargs` and profiling settings
        used by grouped execution.
        """
        signature_items = self._sampling_param_signature_items(req)
        if signature_items is None:
            return None

        profile_signature = (
            (True, req.profile_all_stages, req.num_profiled_timesteps)
            if req.profile
            else (False,)
        )
        signature_items.append(("profiling", profile_signature))

        if req.extra:
            diffusers_kwargs = req.extra.get("diffusers_kwargs")
            if diffusers_kwargs:
                signature_items.append(
                    (
                        "diffusers_kwargs",
                        self._freeze_signature_value(diffusers_kwargs),
                    )
                )

        return tuple(signature_items)

    def _get_cached_signature(self, req: Req) -> tuple[Any, ...] | None:
        if not req.allows_dynamic_batching(self.server_args.batching_mode):
            return None
        cached = getattr(req, "_dynamic_batch_sig", None)
        if cached is not None:
            return cached
        sig = self._build_dynamic_batch_signature(req)
        req._dynamic_batch_sig = sig  # type: ignore[attr-defined]
        return sig

    def _find_sampling_param_mismatch_field(
        self, base_req: Req, candidate_req: Req
    ) -> str | None:
        base_items = self._sampling_param_signature_items(base_req)
        candidate_items = self._sampling_param_signature_items(candidate_req)
        if base_items is None or candidate_items is None:
            return None

        if len(base_items) != len(candidate_items):
            return "sampling_params"

        for (name, base_value), (candidate_name, candidate_value) in zip(
            base_items, candidate_items
        ):
            if name != candidate_name:
                return "sampling_params"
            if base_value != candidate_value:
                return f"sampling_params.{name}"

        base_diffusers_kwargs = self._diffusers_kwargs_signature_value(base_req)
        candidate_diffusers_kwargs = self._diffusers_kwargs_signature_value(
            candidate_req
        )
        if base_diffusers_kwargs != candidate_diffusers_kwargs:
            return "extra.diffusers_kwargs"

        if base_req.profile:
            base_profile = (
                True,
                base_req.profile_all_stages,
                base_req.num_profiled_timesteps,
            )
        else:
            base_profile = (False,)

        if candidate_req.profile:
            candidate_profile = (
                True,
                candidate_req.profile_all_stages,
                candidate_req.num_profiled_timesteps,
            )
        else:
            candidate_profile = (False,)
        if base_profile != candidate_profile:
            return "profiling"

        return None

    def _get_dynamic_batch_reject_reason(
        self, base_req: Req, candidate_req: Req
    ) -> str | None:
        """Return the first reason `candidate_req` cannot batch with `base_req`, or None."""
        if self._can_dynamic_batch(base_req, candidate_req):
            return None

        if base_req.is_warmup or candidate_req.is_warmup:
            return "warmup"
        if any(
            req.sampling_params is not None
            and not req.allows_dynamic_batching(self.server_args.batching_mode)
            for req in (base_req, candidate_req)
        ):
            return "request_batching_disabled"
        if self._requires_sequential_multi_output(base_req, candidate_req):
            return "sequential_multi_output"
        if not self._pipeline_supports_dynamic_batching_for_request(
            base_req, candidate_req
        ):
            return "pipeline_request_unsupported"
        if self._has_realtime_session(base_req) or self._has_realtime_session(
            candidate_req
        ):
            return "realtime_session"
        if not isinstance(base_req.prompt, str) or not isinstance(
            candidate_req.prompt, str
        ):
            return "prompt_type"
        if self._has_unbatchable_image_conditioning(base_req, candidate_req):
            return "image_conditioning"
        if base_req.return_file_paths_only != candidate_req.return_file_paths_only:
            return "return_file_paths_only"

        base_sig = self._get_cached_signature(base_req)
        candidate_sig = self._get_cached_signature(candidate_req)
        if base_sig is None or candidate_sig is None:
            return "signature_unavailable"

        return (
            self._find_sampling_param_mismatch_field(base_req, candidate_req)
            or "signature_mismatch"
        )

    @staticmethod
    def _has_realtime_session(req: Req) -> bool:
        return bool(req.realtime_session_id) or req.session is not None

    def _has_unbatchable_image_conditioning(
        self, base_req: Req, candidate_req: Req
    ) -> bool:
        """True when either request carries image conditioning that this
        pipeline cannot keep per-request inside a merged dynamic batch."""
        if self.server_args.pipeline_config.supports_batching_image_conditioning():
            return False
        return (
            getattr(base_req, "image_path", None) is not None
            or getattr(candidate_req, "image_path", None) is not None
        )

    def _requires_sequential_multi_output(self, *reqs: Req) -> bool:
        pipeline_config = self.server_args.pipeline_config
        return (
            pipeline_config.supports_sequential_multi_output_inference()
            and not pipeline_config.supports_sequential_dit_inference()
            and any(max(1, int(req.num_outputs_per_prompt or 1)) > 1 for req in reqs)
        )

    def _pipeline_supports_dynamic_batching_for_request(self, *reqs: Req) -> bool:
        checker = getattr(
            self.server_args.pipeline_config,
            "supports_dynamic_batching_for_request",
            None,
        )
        return not callable(checker) or all(checker(req) for req in reqs)

    def _can_dynamic_batch(self, base_req: Req, candidate_req: Req) -> bool:
        """Return whether `candidate_req` can be merged into a batch with `base_req`."""
        if base_req.is_warmup or candidate_req.is_warmup:
            return False
        if self._requires_sequential_multi_output(base_req, candidate_req):
            return False

        if not self._pipeline_supports_dynamic_batching_for_request(
            base_req, candidate_req
        ):
            return False

        if self._has_realtime_session(base_req) or self._has_realtime_session(
            candidate_req
        ):
            return False

        if not isinstance(base_req.prompt, str) or not isinstance(
            candidate_req.prompt, str
        ):
            return False

        if self._has_unbatchable_image_conditioning(base_req, candidate_req):
            return False
        if base_req.return_file_paths_only != candidate_req.return_file_paths_only:
            return False

        base_sig = self._get_cached_signature(base_req)
        cand_sig = self._get_cached_signature(candidate_req)
        return base_sig is not None and base_sig == cand_sig

    def _record_batch_dispatch_metrics(
        self,
        request_count: int,
        output_count: int,
        queue_wait_ms: float,
        effective_max_output_count: int,
        reject_reasons: list[str] | None = None,
        stop_reason: str | None = None,
    ) -> None:
        if self.metrics is not None:
            self.metrics.observe_batch(request_count, stop_reason)
        if not self._batch_metrics_enabled:
            return

        effective_max_output_count = max(1, effective_max_output_count)
        logger.info(
            "Dynamic batch dispatch: requests=%d, outputs=%d/%d, "
            "user_max_outputs=%d, queue_wait=%.2fms, stop_reason=%s",
            request_count,
            output_count,
            effective_max_output_count,
            self._batching_max_size,
            max(queue_wait_ms, 0.0),
            stop_reason or "unspecified",
        )

        window = self._batch_metrics_window
        window.dispatches += 1
        window.total_requests += request_count
        window.total_outputs += output_count
        window.total_capacity += effective_max_output_count
        if request_count > 1:
            window.merged_dispatches += 1
        if (
            self._dynamic_batching_enabled()
            and output_count >= effective_max_output_count
        ):
            window.full_dispatches += 1
        window.wait_times_ms.append(max(queue_wait_ms, 0.0))
        if reject_reasons:
            window.reject_reasons.update(reject_reasons)

        if window.dispatches >= _BATCH_METRICS_LOG_INTERVAL:
            self._log_batch_metrics_summary()

    def _log_batch_metrics_summary(self) -> None:
        if not self._batch_metrics_enabled:
            return

        window = self._batch_metrics_window
        if window.dispatches == 0:
            return

        avg_requests = window.total_requests / window.dispatches
        avg_outputs = window.total_outputs / window.dispatches
        utilization = window.total_outputs / max(1, window.total_capacity)
        avg_wait_ms = sum(window.wait_times_ms) / len(window.wait_times_ms)
        p95_wait_ms = self._percentile(window.wait_times_ms, 95.0)
        merged_rate = window.merged_dispatches / window.dispatches
        full_rate = window.full_dispatches / window.dispatches
        top_rejects = ", ".join(
            f"{reason}={count}"
            for reason, count in window.reject_reasons.most_common(5)
        )
        if not top_rejects:
            top_rejects = "none"

        logger.info(
            "Dynamic batch stats (last %d dispatches): avg_requests=%.2f, "
            "avg_outputs=%.2f, merged_rate=%.1f%%, full_rate=%.1f%%, "
            "utilization=%.1f%%, wait_avg=%.2fms, wait_p95=%.2fms, "
            "top_rejects=%s",
            window.dispatches,
            avg_requests,
            avg_outputs,
            merged_rate * 100.0,
            full_rate * 100.0,
            utilization * 100.0,
            avg_wait_ms,
            p95_wait_ms,
            top_rejects,
        )
        self._batch_metrics_window = BatchMetricsWindow()

    def _build_dynamic_batch_error_outputs(
        self,
        reqs: List[Req],
        error_msg: str,
        cancelled: bool = False,
    ) -> List[OutputBatch]:
        return [OutputBatch(error=error_msg, cancelled=cancelled) for _ in reqs]

    def _should_return_lightweight_warmup_result(self, processed_req: Any) -> bool:
        req = get_first_generation_req(processed_req)
        return (req is not None and bool(req.extra.get("server_internal_prewarm"))) or (
            is_warmup_req(processed_req) and should_return_warmup_result(processed_req)
        )

    @request_gc.defer()
    def return_result(
        self,
        output_batch: OutputBatch,
        identity: bytes | None = None,
        should_not_return: bool = False,
    ):
        """
        replies to client, only on rank 0
        """
        if not should_not_return and self.receiver is not None and identity is not None:
            with maybe_record_function("REPLY spill+msgpack+send"):
                # if the server is local, use temp file to spill the frame array
                # instead of leaving it in OutputBatch to be encoded later
                if is_local_endpoint(self.server_args.scheduler_endpoint):
                    with self._record_return_stage(
                        output_batch, "Scheduler.return_result.spill_arrays"
                    ):
                        output_batch.output = spill_large_arrays_to_file_refs(
                            output_batch.output, identity
                        )

                with self._record_return_stage(
                    output_batch, "Scheduler.return_result.spill_cuda"
                ):
                    # The previous reply has already been mapped: the client
                    # only sends the next hop after materializing the last one.
                    release_retained_producer_tensors()
                    spill_cuda_tensors(output_batch, in_place=True)
                with self._record_return_stage(
                    output_batch, "Scheduler.return_result.msgpack"
                ):
                    payload = encode_message(output_batch)

                with (
                    self._record_return_stage(
                        output_batch, "Scheduler.return_result.send"
                    ),
                    self._socket_lock,
                ):
                    self.receiver.send_multipart([identity, b"", payload])

    @staticmethod
    def _req_label(items: list) -> str:
        """Short request tag for profiler span names."""
        req = items[0][1] if items else None
        if isinstance(req, list) and req:
            req = req[0]
        # request_id is Optional; server warmup and bare server-test
        # requests arrive without one.
        if isinstance(req, Req) and req.request_id:
            return req.request_id[:8]
        return type(req).__name__

    def _return_item_result(
        self,
        item: tuple[bytes | None, Any],
        output_batch: OutputBatch,
    ) -> None:
        identity, processed_req = item
        if self.metrics is not None:
            self.metrics.finish(id(processed_req), error=output_batch.error is not None)
        is_warmup = is_warmup_req(processed_req)
        self._log_warmup_result(output_batch, processed_req, is_warmup)
        if not is_warmup and self._req_based_warmup_failed:
            self._req_based_warmup_failed = False
            if output_batch.metrics is not None:
                output_batch.metrics.warmup_failed = True

        if self._should_return_lightweight_warmup_result(processed_req):
            output_batch.drop_payload_for_warmup()
            self.return_result(output_batch, identity, should_not_return=False)
        else:
            self.return_result(output_batch, identity, should_not_return=is_warmup)

    def _execute_forward_with_deferred_save(
        self, reqs: list[Req]
    ) -> OutputBatch | _DeferredOutput:
        output = self.worker.execute_forward(reqs, defer_finalize=True)
        finalize = self.worker.take_deferred_finalize()
        if finalize is None:
            return output
        assert isinstance(output, OutputBatch)
        return _DeferredOutput(output_batch=output, finalize=finalize)

    def _submit_deferred_reply(
        self,
        *,
        item: tuple[bytes | None, Any],
        deferred: _DeferredOutput,
    ) -> None:
        assert self._finalize_executor is not None
        future = self._finalize_executor.submit(
            self._finalize_and_reply, item=item, deferred=deferred
        )
        self._inflight_finalizes.append(future)

    @request_gc.defer()
    def _finalize_and_reply(
        self,
        *,
        item: tuple[bytes | None, Any],
        deferred: _DeferredOutput,
    ) -> None:
        """Runs on the finalize thread; must never raise.

        Replies as soon as the output is saved instead of waiting for the event
        loop, which may be inside the next request's forward for its whole length.
        """
        try:
            deferred.finalize()
        except Exception as e:
            logger.error("Deferred output finalize failed: %s", e, exc_info=True)
            deferred.output_batch.error = f"Deferred output finalize failed: {e}"
            # never ship device tensors through the reply path
            deferred.output_batch.output = None
            deferred.output_batch.audio = None
        try:
            self._return_item_result(item, deferred.output_batch)
        except zmq.ZMQError as e:
            logger.error(f"ZMQ error sending deferred reply: {e}")
        except Exception as e:
            logger.error("Deferred reply failed: %s", e, exc_info=True)

    def _wait_idle(self, timeout_s: float) -> None:
        """Wait up to timeout_s for a new request or an in-flight finalize."""
        if self._inflight_finalizes:
            # Never wait holding _socket_lock: the finalize thread needs it to
            # reply, and threading.Lock is not fair, so polling under it and
            # re-taking it right after starves the reply.
            wait(
                self._inflight_finalizes,
                timeout=min(timeout_s, _FINALIZE_IDLE_WAIT_S),
                return_when=FIRST_COMPLETED,
            )
        elif self.receiver is not None:
            with self._socket_lock:
                self._poller.poll(timeout=timeout_s * 1000.0)
        else:
            time.sleep(timeout_s)

    def _reap_finalizes(self) -> None:
        while self._inflight_finalizes and self._inflight_finalizes[0].done():
            self._inflight_finalizes.popleft()

    def _drain_deferred_replies(self) -> None:
        if not self._async_output_save:
            return
        while self._inflight_finalizes:
            self._inflight_finalizes.popleft().result()
        if self._finalize_executor is not None:
            self._finalize_executor.shutdown(wait=True)

    def _return_results_sequentially(
        self,
        items: list[tuple[bytes | None, Any]],
        outputs: Iterator[OutputBatch],
    ) -> None:
        output_iter = iter(outputs)
        try:
            for index, item in enumerate(items):
                output_batch, error = self._fetch_next_output(output_iter)
                if error is not None:
                    self._return_sequential_errors(items[index:], error)
                    return

                assert output_batch is not None
                self._return_item_result(item, output_batch)
                del output_batch
        finally:
            close = getattr(output_iter, "close", None)
            if close is not None:
                close()

    @staticmethod
    def _fetch_next_output(
        output_iter: Iterator[OutputBatch],
    ) -> tuple[OutputBatch | None, str | None]:
        try:
            return next(output_iter), None
        except StopIteration:
            error = (
                "Grouped execution returned fewer outputs than requests "
                "while processing sequentially."
            )
            logger.error(error)
            return None, error
        except Exception as e:
            error = f"Failed to execute grouped requests sequentially: {e}"
            logger.error(error, exc_info=True)
            return None, error

    def _return_sequential_errors(
        self,
        items: list[tuple[bytes | None, Any]],
        error: str,
    ) -> None:
        for item in items:
            self._return_item_result(item, OutputBatch(error=error))

    @contextmanager
    def _record_return_stage(
        self, output_batch: OutputBatch, stage_name: str
    ) -> Iterator[None]:
        """helper function to record a stage metric"""
        start_time = time.perf_counter()
        yield
        if output_batch.metrics is not None:
            output_batch.metrics.record_stage(
                stage_name, time.perf_counter() - start_time
            )

    def _try_merge_generation_reqs(self, reqs: List[Req]) -> Req | None:
        """Create a batched generation request from compatible requests.

        Per-request seeds and output paths are stored in `extra` so downstream
        stages can preserve request ordering.
        """
        if len(reqs) <= 1:
            return reqs[0] if reqs else None

        base_req = reqs[0]
        for req in reqs[1:]:
            if not self._can_dynamic_batch(base_req, req):
                return None

        dynamic_batch_seeds: list[int | list[int]] = []
        try:
            for req in reqs:
                if max(1, int(req.num_outputs_per_prompt or 1)) == 1:
                    dynamic_batch_seeds.append(
                        normalize_output_seeds(
                            req.seed,
                            num_outputs_per_prompt=1,
                        )[0]
                    )
                else:
                    dynamic_batch_seeds.append(req.seed)
        except (TypeError, ValueError):
            return None

        merged_req = deepcopy(base_req)
        merged_req.prompt = [req.prompt for req in reqs]

        merged_req.extra = deepcopy(merged_req.extra)
        merged_req.extra["dynamic_batch_seeds"] = dynamic_batch_seeds
        merged_req.extra["dynamic_batch_original_request_ids"] = [
            req.request_id for req in reqs
        ]
        merged_req.extra["dynamic_batch_active_request_indices"] = list(
            range(len(reqs))
        )
        merged_req.extra["dynamic_batch_num_outputs_per_request"] = [
            max(1, int(req.num_outputs_per_prompt or 1)) for req in reqs
        ]
        merged_req.extra["dynamic_batch_member_cancellable"] = [
            bool(req.cancellable and req.request_id is not None) for req in reqs
        ]
        merged_req.extra["dynamic_batch_member_report_progress"] = [
            bool(req.report_progress and req.request_id is not None) for req in reqs
        ]
        merged_req.return_file_paths_only = base_req.return_file_paths_only
        if merged_req.return_file_paths_only:
            dynamic_output_paths: list[str] = []
            for req in reqs:
                for output_idx in range(req.num_outputs_per_prompt):
                    dynamic_output_paths.append(
                        req.output_file_path(req.num_outputs_per_prompt, output_idx)
                    )
            merged_req.extra["dynamic_batch_output_paths"] = dynamic_output_paths
        merged_req.merged_request_ids = [
            req.request_id
            for req in reqs
            if req.report_progress and req.request_id is not None
        ]
        merged_req.report_progress = bool(merged_req.merged_request_ids)
        # The batch stops only when each member is cancelled, so the ids must
        # name each member. video_api sets report_progress with cancellable,
        # so each cancellable member is in merged_request_ids; the length check
        # keeps that true if another caller sets cancellable alone.
        merged_req.cancellable = all(req.cancellable for req in reqs) and len(
            merged_req.merged_request_ids
        ) == len(reqs)
        merged_req.request_id = f"dynamic_batch::{merged_req.request_id}"

        return merged_req

    @staticmethod
    def _count_first_dim(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return len(value)

        shape = getattr(value, "shape", None)
        if shape is not None:
            try:
                if len(shape) > 0:
                    return int(shape[0])
            except Exception:
                return None
        return None

    def _slice_batched_value(
        self, value: Any, start: int, end: int, total_items: int
    ) -> Any:
        if value is None:
            return None

        if isinstance(value, (list, tuple)):
            if len(value) == total_items:
                sliced = value[start:end]
                return list(sliced) if isinstance(value, list) else tuple(sliced)
            return deepcopy(value)

        value_items = self._count_first_dim(value)
        if value_items == total_items:
            try:
                return value[start:end]
            except Exception:
                pass

        # Scalar / non-batched metadata
        return deepcopy(value)

    def _split_batched_output(
        self, output_batch: OutputBatch, reqs: List[Req]
    ) -> List[OutputBatch] | None:
        """Split a merged result back into the original request order.

        When ``output_batch.active_request_indices`` records a strict subset of
        requests that survived mid-batch compaction, dropped slots receive
        cancelled ``OutputBatch`` entries while surviving slots keep their exact
        output mapping (including multi-output jobs).
        """
        per_req_counts = [max(1, int(req.num_outputs_per_prompt or 1)) for req in reqs]
        if output_batch.active_request_indices is None:
            active_request_indices = list(range(len(reqs)))
        else:
            try:
                active_request_indices = [
                    int(index) for index in output_batch.active_request_indices
                ]
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid dynamic batch active_request_indices: %s",
                    output_batch.active_request_indices,
                )
                return None

        if (
            not active_request_indices
            or len(set(active_request_indices)) != len(active_request_indices)
            or any(index < 0 or index >= len(reqs) for index in active_request_indices)
        ):
            logger.warning(
                "Invalid dynamic batch active_request_indices: %s",
                active_request_indices,
            )
            return None

        active_offsets: dict[int, tuple[int, int]] = {}
        active_positions: dict[int, int] = {}
        total_items = 0
        for active_pos, req_index in enumerate(active_request_indices):
            req_count = per_req_counts[req_index]
            active_offsets[req_index] = (total_items, total_items + req_count)
            active_positions[req_index] = active_pos
            total_items += req_count

        output_items = self._count_first_dim(output_batch.output)
        output_path_items = self._count_first_dim(output_batch.output_file_paths)

        # Non-output ranks neither keep tensor outputs nor save files, so an
        # empty result is expected there; only metadata needs to be split.
        is_empty_non_output_rank = (
            output_batch.output is None
            and output_batch.output_file_paths is None
            and not self.worker.is_output_rank
        )
        if (
            output_items is None
            and output_path_items is None
            and not is_empty_non_output_rank
        ):
            logger.warning(
                "Batched output has neither tensor outputs nor output_file_paths; cannot split safely."
            )
            return None

        if output_items is not None and output_items != total_items:
            logger.warning(
                "Unexpected batched output size: got %s items, expected %s",
                output_items,
                total_items,
            )
            return None
        if output_path_items is not None and output_path_items != total_items:
            logger.warning(
                "Unexpected batched output_file_paths size: got %s items, expected %s",
                output_path_items,
                total_items,
            )
            return None

        outputs: list[OutputBatch] = []
        for req_index, req in enumerate(reqs):
            if req_index not in active_offsets:
                outputs.append(
                    OutputBatch(
                        error=str(RequestCancelledError(req.client_request_ids())),
                        cancelled=True,
                    )
                )
                continue

            start, end = active_offsets[req_index]
            active_pos = active_positions[req_index]
            if output_batch.metrics_list is not None:
                if len(output_batch.metrics_list) == len(active_request_indices):
                    metrics = deepcopy(output_batch.metrics_list[active_pos])
                elif req_index < len(output_batch.metrics_list):
                    metrics = deepcopy(output_batch.metrics_list[req_index])
                else:
                    metrics = deepcopy(output_batch.metrics)
            else:
                metrics = deepcopy(output_batch.metrics)
            split = OutputBatch(
                output=self._slice_batched_value(
                    output_batch.output, start, end, total_items
                ),
                audio=self._slice_batched_value(
                    output_batch.audio, start, end, total_items
                ),
                audio_sample_rate=output_batch.audio_sample_rate,
                fps=output_batch.fps,
                action_pred=self._slice_batched_value(
                    output_batch.action_pred, start, end, total_items
                ),
                trajectory_timesteps=self._slice_batched_value(
                    output_batch.trajectory_timesteps, start, end, total_items
                ),
                trajectory_latents=self._slice_batched_value(
                    output_batch.trajectory_latents, start, end, total_items
                ),
                trajectory_decoded=self._slice_batched_value(
                    output_batch.trajectory_decoded, start, end, total_items
                ),
                error=output_batch.error,
                output_file_paths=self._slice_batched_value(
                    output_batch.output_file_paths, start, end, total_items
                ),
                output_image_bytes=self._slice_batched_value(
                    output_batch.output_image_bytes, start, end, total_items
                ),
                metrics=metrics,
                noise_pred=self._slice_batched_value(
                    output_batch.noise_pred, start, end, total_items
                ),
                rollout_trajectory_data=slice_rollout_trajectory_range(
                    output_batch.rollout_trajectory_data, start, end
                ),
                peak_memory_mb=output_batch.peak_memory_mb,
            )
            if split.metrics is not None:
                split.metrics.request_id = req.request_id
            outputs.append(split)

        return outputs

    def _dynamic_batching_enabled(self) -> bool:
        """Return whether this server and pipeline can use dynamic batching.

        This is the coarse gate; request-level checks decide which requests can
        actually be merged.
        """
        pipeline_config = self.server_args.pipeline_config
        supports_dynamic_batching = getattr(
            pipeline_config, "supports_dynamic_batching", None
        )
        if callable(supports_dynamic_batching):
            return self._batch_admission.enabled and supports_dynamic_batching()
        return self._batch_admission.enabled

    def get_next_batch_to_run(self) -> list[tuple[bytes | None, Any]] | None:
        """Return the next dispatchable queue item or dynamic batch.

        Returns None when the head request is waiting for more compatible
        requests within the configured batching delay.
        """
        if self._pi05_segments_enabled():
            return self._get_next_pi05_segment_batch()
        if not self.waiting_queue:
            return None

        if not self._dynamic_batching_enabled():
            identity, req, enqueue_time = self.waiting_queue.popleft()
            if isinstance(req, Req):
                output_count = max(1, int(req.num_outputs_per_prompt or 1))
                self._record_batch_dispatch_metrics(
                    request_count=1,
                    output_count=output_count,
                    queue_wait_ms=(time.monotonic() - enqueue_time) * 1000.0,
                    effective_max_output_count=output_count,
                    stop_reason="dynamic_disabled",
                )
            return [(identity, req)]

        identity, req, enqueue_time = self.waiting_queue[0]
        if not isinstance(req, Req):
            identity, req, _ = self.waiting_queue.popleft()
            return [(identity, req)]

        # If the head request itself is not eligible for dynamic batching
        # (e.g., image-conditioned i2i request), dispatch it immediately.
        if not self._can_dynamic_batch(req, req):
            identity, req, head_enqueue_time = self.waiting_queue.popleft()
            reject_reasons: list[str] = []
            if self._batch_metrics_enabled:
                reason = self._get_dynamic_batch_reject_reason(req, req)
                if reason is not None:
                    reject_reasons.append(f"head:{reason}")
            output_count = max(1, int(req.num_outputs_per_prompt or 1))
            self._record_batch_dispatch_metrics(
                request_count=1,
                output_count=output_count,
                queue_wait_ms=(time.monotonic() - head_enqueue_time) * 1000.0,
                effective_max_output_count=output_count,
                reject_reasons=reject_reasons,
                stop_reason=reject_reasons[0] if reject_reasons else "head_ineligible",
            )
            return [(identity, req)]

        compatible_indices: list[int] = [0]
        compatible_reqs: list[Req] = [req]
        reject_reasons: list[str] = []
        for idx in range(1, len(self.waiting_queue)):
            if len(
                compatible_indices
            ) >= self._batching_max_size or self._batch_admission.batch_is_full(
                compatible_reqs
            ):
                break
            _identity, candidate_req, _enqueue_time = self.waiting_queue[idx]
            if isinstance(candidate_req, Req) and self._can_dynamic_batch(
                req, candidate_req
            ):
                admission_reject = self._batch_admission.reject_reason_for_candidate(
                    compatible_reqs, candidate_req
                )
                if admission_reject is None:
                    compatible_indices.append(idx)
                    compatible_reqs.append(candidate_req)
                elif self._batch_metrics_enabled:
                    reject_reasons.append(admission_reject)
            elif self._batch_metrics_enabled and isinstance(candidate_req, Req):
                reason = self._get_dynamic_batch_reject_reason(req, candidate_req)
                if reason is not None:
                    reject_reasons.append(reason)

        batch_len = len(compatible_indices)

        oldest_wait_s = time.monotonic() - enqueue_time

        should_wait_for_more = (
            batch_len < self._batching_max_size
            and not self._batch_admission.batch_is_full(compatible_reqs)
            and oldest_wait_s < self._batching_delay_s
        )
        if should_wait_for_more:
            return None

        batch_items: list[tuple[bytes | None, Any]] = [None] * batch_len
        for pos, idx in enumerate(reversed(compatible_indices)):
            item_identity, item_req, _ = self.waiting_queue[idx]
            batch_items[batch_len - 1 - pos] = (item_identity, item_req)
            del self.waiting_queue[idx]
        stop_reason = self._batch_admission.limit_reason_for_batch(compatible_reqs)
        if stop_reason is None:
            if batch_len >= self._batching_max_size:
                stop_reason = "max_size"
            elif reject_reasons:
                stop_reason = reject_reasons[0]
            elif oldest_wait_s >= self._batching_delay_s:
                stop_reason = "delay"
            else:
                stop_reason = "ready"
        self._record_batch_dispatch_metrics(
            request_count=batch_len,
            output_count=sum(
                max(1, int(req.num_outputs_per_prompt or 1)) for req in compatible_reqs
            ),
            queue_wait_ms=oldest_wait_s * 1000.0,
            effective_max_output_count=self._batch_admission.max_admissible_batch_size(
                compatible_reqs[0]
            ),
            reject_reasons=reject_reasons,
            stop_reason=stop_reason,
        )
        return batch_items

    @staticmethod
    def _normalize_received_payload(
        identity: bytes, reqs: Any
    ) -> list[tuple[bytes, Any]]:
        """Normalize client payloads into queue entries.

        A single-item `[Req]` is one request; a multi-item `list[Req]` remains
        grouped as one logical request.
        """
        if not isinstance(reqs, list):
            return [(identity, reqs)]
        if not reqs:
            return []
        if all(isinstance(req, Req) for req in reqs):
            # AsyncSchedulerClient sends ordinary single requests as [Req].
            # Only multi-item list[Req] payloads represent a grouped multi-output request.
            if len(reqs) == 1:
                return [(identity, reqs[0])]
            return [(identity, reqs)]
        return [(identity, req) for req in reqs]

    _local_types = local_types()

    def _local_generator_device(self) -> torch.device | None:
        worker = getattr(self, "worker", None)
        local_rank = getattr(worker, "local_rank", None)
        if local_rank is None:
            return None
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if current_platform.is_cpu():
            return None
        return torch.device(f"{current_platform.device_type}:{local_rank}")

    def recv_reqs(self) -> List[tuple[bytes, Any]]:
        """
        For non-main schedulers, reqs are broadcasted from main using
        broadcast_pyobj. ``comfyui_mode`` multi-rank instead keeps CUDA
        tensors on NCCL so per-step latents do not travel through the gloo group.
        """
        if self.receiver is not None:
            poll_cancellations()
            recv_reqs: list[tuple[bytes, Any]] = []
            received: list[list[bytes]] = []
            with self._socket_lock:
                while len(received) < _MAX_RECV_REQS_PER_POLL:
                    try:
                        received.append(self.receiver.recv_multipart(zmq.NOBLOCK))
                    except zmq.Again:
                        break
            for parts in received:
                # ignore probes without a complete REQ envelope
                if len(parts) != 3 or parts[1] != b"":
                    continue
                identity, _, payload = parts
                try:
                    items = self._normalize_received_payload(
                        identity, decode_message(payload, self._local_types)
                    )
                    if not items:
                        raise ValueError("request list cannot be empty")
                    # isolate decoding/IPC failures before broadcasting to other ranks
                    items = materialize_cuda_refs(
                        items, device=self._local_generator_device()
                    )
                except Exception as exc:
                    error = f"Invalid scheduler request: {type(exc).__name__}: {exc}"
                    logger.warning(error)
                    try:
                        with self._socket_lock:
                            self.receiver.send_multipart(
                                [
                                    identity,
                                    b"",
                                    encode_message(OutputBatch(error=error)),
                                ],
                                zmq.NOBLOCK,
                            )
                    except zmq.ZMQError:
                        logger.warning("Could not reply to invalid scheduler request")
                    continue
                recv_reqs.extend(items)
        else:
            recv_reqs = None

        if self.server_args.comfyui_mode and self._is_multi_rank():
            recv_reqs = self._broadcast_recv_reqs(recv_reqs)
        else:
            # TODO: fix this condition
            if self.server_args.sp_degree != 1:
                recv_reqs = broadcast_pyobj(
                    recv_reqs,
                    self.worker.sp_group.rank,
                    self.worker.sp_cpu_group,
                    types=self._local_types,
                    src=self.worker.sp_group.ranks[0],
                )

            if self.server_args.enable_cfg_parallel:
                recv_reqs = broadcast_pyobj(
                    recv_reqs,
                    self.worker.cfg_group.rank,
                    self.worker.cfg_cpu_group,
                    types=self._local_types,
                    src=self.worker.cfg_group.ranks[0],
                )

            if self.server_args.tp_size > 1:
                recv_reqs = broadcast_pyobj(
                    recv_reqs,
                    self.worker.tp_group.rank,
                    self.worker.tp_cpu_group,
                    types=self._local_types,
                    src=self.worker.tp_group.ranks[0],
                )

            if self.server_args.pp_size > 1:
                recv_reqs = broadcast_pyobj(
                    recv_reqs,
                    self.worker.pp_group.rank,
                    self.worker.pp_cpu_group,
                    types=self._local_types,
                    src=self.worker.pp_group.ranks[0],
                )

        assert recv_reqs is not None

        return recv_reqs

    def event_loop(self) -> None:
        """
        The main event loop that listens for ZMQ requests.
        Handles abortion
        """
        if self.server_args.stage_role:
            from sglang.multimodal_gen.runtime.disaggregation.deployment.worker import (
                run_stage_worker,
            )

            return run_stage_worker(self)

        # Pool mode: all roles use the pool event loop
        if self._disagg_role != RoleType.MONOLITHIC:
            self._disagg_event_loop()
            return

        if self.receiver is not None:
            logger.debug("Driver scheduler of dp replica %d listening", self.dp_replica)

        release_cache_if_idle = getattr(self.worker, "release_cache_if_idle", None)
        if release_cache_if_idle is not None:
            self.worker.defer_cache_release = True

        while self._running:
            self._reap_finalizes()

            # Update queue depth for metrics
            if self._disagg_metrics:
                self._disagg_metrics.update_queue_depth(len(self.waiting_queue))

            # 1: receive requests
            try:
                new_reqs = self.recv_reqs()
                new_reqs = self.process_received_reqs_with_req_based_warmup(new_reqs)
                now = time.monotonic()
                self.waiting_queue.extend(
                    [(identity, req, now) for identity, req in new_reqs]
                )
                if self.metrics is not None:
                    for _, req_or_group in new_reqs:
                        req = get_first_generation_req(req_or_group)
                        if req is not None:
                            self.metrics.enqueue(
                                id(req_or_group), is_warmup=req.is_warmup, now=now
                            )
                # Reset error count on success
                self._consecutive_error_count = 0
            except Exception as e:
                self._consecutive_error_count += 1
                logger.error(
                    f"Error receiving requests in scheduler event loop "
                    f"(attempt {self._consecutive_error_count}/{self._max_consecutive_errors}): {e}",
                    exc_info=True,
                )
                if self._consecutive_error_count >= self._max_consecutive_errors:
                    logger.error(
                        f"Maximum consecutive errors ({self._max_consecutive_errors}) reached. "
                        "Terminating scheduler event loop."
                    )
                    raise RuntimeError(
                        f"Scheduler terminated after {self._max_consecutive_errors} "
                        f"consecutive errors. Last error: {e}"
                    ) from e
                continue

            # 2: execute, make sure a reply is always sent
            items = self.get_next_batch_to_run()
            if not items:
                release_wait_s = None
                if (
                    release_cache_if_idle is not None
                    and not self.waiting_queue
                    and not self._inflight_finalizes
                ):
                    release_wait_s = release_cache_if_idle()
                if self.waiting_queue and self._dynamic_batching_enabled():
                    oldest_ts = self.waiting_queue[0][2]
                    elapsed_ms = (time.monotonic() - oldest_ts) * 1000.0
                    remaining_ms = max(0, self._batching_delay_s * 1000.0 - elapsed_ms)
                    if remaining_ms > 0:
                        self._wait_idle(remaining_ms / 1000.0)
                elif self._inflight_finalizes:
                    # An idle hot spin convoys the finalize thread: each of its
                    # short GIL-holding ops waits a full switch interval, which
                    # turns a sub-second save into minutes. Yield instead.
                    self._wait_idle(_FINALIZE_IDLE_WAIT_S)
                elif (
                    not self.waiting_queue
                    and self.receiver is not None
                    and not self._is_multi_rank()
                    and self.server_args.sleep_on_idle
                ):
                    # Wait instead of spinning a core. Multi rank replicas keep
                    # spinning because their other ranks time their idle cache
                    # release by this loop's iterations.
                    with self._socket_lock:
                        self._poller.poll(
                            timeout=(
                                1000
                                if release_wait_s is None
                                else min(release_wait_s * 1000.0, 1000)
                            )
                        )
                continue

            if self.metrics is not None:
                for _, req in items:
                    self.metrics.dispatch(id(req))
                    if (
                        isinstance(req, list)
                        and get_first_generation_req(req) is not None
                    ):
                        self.metrics.observe_batch(1, "request_group")
            if self._pi05_segments_enabled() and all(
                self._is_pi05_segment_request(req) for _, req in items
            ):
                completed = self._run_pi05_segment(items)
                for item, output in completed:
                    try:
                        self._return_item_result(item, output)
                    except zmq.ZMQError as exc:
                        logger.error(
                            "ZMQ error returning completed pi05 actions: %s", exc
                        )
                continue

            try:
                with maybe_record_function(
                    f"REQ {self._req_label(items)} dispatch+forward"
                ):
                    handler_result = self._dispatch_items(items)
            except Exception as e:
                logger.error(
                    f"Error executing request in scheduler event loop: {e}",
                    exc_info=True,
                )
                handler_result = OutputBatch(error=str(e))

            if isinstance(handler_result, _SequentiallyReturnedOutputs):
                try:
                    self._return_results_sequentially(items, handler_result.outputs)
                except zmq.ZMQError as e:
                    logger.error(f"ZMQ error sending replies sequentially: {e}")
                finally:
                    if self.metrics is not None:
                        for _, req in items:
                            self.metrics.finish(id(req), error=True)
                continue

            if isinstance(handler_result, list):
                output_batches = handler_result
            else:
                output_batches = [handler_result]

            if len(output_batches) != len(items):
                logger.error(
                    "Handler returned %d output(s) for %d request(s). Returning error for unmatched requests.",
                    len(output_batches),
                    len(items),
                )
                output_batches = [
                    OutputBatch(
                        error=(
                            f"Internal scheduler error: expected {len(items)} outputs, "
                            f"got {len(output_batches)}."
                        )
                    )
                    for _ in items
                ]

            # 3. return results
            try:
                for item, output_batch in zip(items, output_batches, strict=True):
                    if isinstance(output_batch, _DeferredOutput):
                        self._submit_deferred_reply(item=item, deferred=output_batch)
                    else:
                        self._return_item_result(item, output_batch)
            except zmq.ZMQError as e:
                # Reply failed; log and keep loop alive to accept future requests
                logger.error(f"ZMQ error sending reply: {e}")
                continue
            finally:
                if self.metrics is not None:
                    for _, req in items:
                        self.metrics.finish(id(req), error=True)

        self._drain_deferred_replies()
        self._log_batch_metrics_summary()

        if self.receiver is not None:
            self.receiver.close()
        self._cleanup_disagg()
        self.context.destroy(linger=0)

    def _handle_release_memory_occupation(self, _reqs: List[Any]) -> OutputBatch:
        logger.info(f"[SLEEP] handle_release_memory_occupation on rank={self.gpu_id}")
        return OutputBatch(output=self.worker.release_memory_occupation())

    def _handle_resume_memory_occupation(self, _reqs: List[Any]) -> OutputBatch:
        logger.info(f"[WAKE] handle_resume_memory_occupation on rank={self.gpu_id}")
        return OutputBatch(output=self.worker.resume_memory_occupation())
