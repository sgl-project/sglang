from __future__ import annotations

import logging
import time
import traceback
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Thread
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

import msgspec
import torch

from sglang.srt.constants import (
    GPU_MEMORY_ALL_TYPES,
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_KV_CACHE,
    GPU_MEMORY_TYPE_WEIGHTS,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.distributed.communication_op import (
    control_request_all_gather_object,
    control_request_barrier,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BeginWeightUpdateReqInput,
    BeginWeightUpdateReqOutput,
    ChecksumInfo,
    CheckWeightsReqInput,
    CheckWeightsReqOutput,
    DestroyWeightsUpdateGroupReqInput,
    DestroyWeightsUpdateGroupReqOutput,
    EndWeightUpdateReqInput,
    EndWeightUpdateReqOutput,
    GetWeightsByNameReqInput,
    GetWeightsByNameReqOutput,
    InitWeightsUpdateGroupReqInput,
    InitWeightsUpdateGroupReqOutput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeMemoryOccupationReqOutput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromIPCReqOutput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.mm_schedule import drop_held_video_tails
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    unwrap_local_serialized_tensors,
)
from sglang.srt.model_executor.runner_utils.pool import (
    sync_graph_pool_reader_events,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.model_loader.weight_utils import get_online_weight_load_group
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel, is_control_broadcast_local
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)
# PP object channels: ordinary traffic uses 0, legacy verdicts use 1.
_SESSION_TAG = 2


@dataclass
class _PreparedSessionControl:
    request: Union[BeginWeightUpdateReqInput, EndWeightUpdateReqInput]
    data: Optional[Union[List[Tuple[str, Any]], _WeightUpdateSession]]
    error: Optional[str]


@dataclass
class PipelineWeightSession:
    request: Union[
        BeginWeightUpdateReqInput, EndWeightUpdateReqInput, UpdateWeightFromDiskReqInput
    ]
    data: Optional[Union[List[Tuple[str, Any]], _WeightUpdateSession, Dict[int, Any]]]
    future: Optional[Future]
    output: Optional[
        Union[
            BeginWeightUpdateReqOutput,
            EndWeightUpdateReqOutput,
            UpdateWeightFromDiskReqOutput,
        ]
    ] = None
    disk_sources_prepared: bool = False


def exchange_pipeline_session(value, *, pp_rank, pp_size, tp_size, dp_offset, group):
    """Exchange CPU verdicts on a separate tag without blocking the PP loop.

    Only a control-cohort leader runs this thread. No runner, device operation,
    runtime context or collective is accessed here. The loop must stay free to
    receive older disaggregation consensus messages on the ordinary channel.
    """
    from sglang.srt.utils.process_group import point_to_point_pyobj

    future = Future()

    def run():
        rank = pp_rank * tp_size + dp_offset
        previous = ((pp_rank - 1) % pp_size) * tp_size + dp_offset
        following = ((pp_rank + 1) % pp_size) * tp_size + dp_offset

        def send(data):
            point_to_point_pyobj(
                [data], rank, group, src=rank, dst=following, tag=_SESSION_TAG
            )

        def receive():
            return point_to_point_pyobj(
                [], rank, group, src=previous, dst=rank, tag=_SESSION_TAG
            )[0]

        try:
            values = [value] if pp_rank == 0 else [*receive(), value]
            send(values)
            if pp_rank == 0:
                values = receive()
                send(values)
            else:
                values = receive()
                if pp_rank != pp_size - 1:
                    send(values)
            future.set_result(values)
        except BaseException as error:
            future.set_exception(error)

    Thread(target=run, name="pp-weight-session", daemon=True).start()
    return future


# The SchedulerWeightUpdaterManager methods Engine.collective_rpc may call.
RPC_METHODS = ("save_remote_model", "save_sharded_model")


def _merge_checksum_payloads(role_payloads: List[Tuple[str, Dict]]) -> Dict:
    merged: Dict[str, str] = {}
    parallelism_infos = []
    for role, p in role_payloads:
        for name, chk in p["checksums"].items():
            # only draft roles are prefixed, so target keys stay stable
            key = name if role == "target" else f"{role}.{name}"
            if key in merged:
                raise ValueError(f"checksum key collision: {key}")
            merged[key] = chk
        parallelism_infos.append(p["parallelism_info"])
    return {
        "checksums": merged,
        "per_gpu_checksum": overall_checksum(merged),
        "parallelism_info": parallelism_infos,
    }


def _parse_runner_selector(selector: str) -> Set[str]:
    if selector == "all":
        return {"target", "draft"}
    if selector in ("target", "draft"):
        return {selector}
    raise ValueError(
        f"invalid selector {selector!r}; expected 'target', 'draft', or 'all'"
    )


class PluginWeightUpdateContext(msgspec.Struct, frozen=True):
    """What a platform weight transport sees on one TP rank."""

    # (role, model runner) of each runner the request selects: "target", then any "draft"
    # runners; read-only, except a transport that writes parameters itself
    runners: List[Tuple[str, ModelRunner]]
    tp_rank: int
    tp_size: int
    # per-rank storage kept across calls (e.g. registered receive buffers)
    state: Dict[str, Any]


class _WeightUpdateSession(msgspec.Struct, frozen=True):
    # recorded at begin so end finalizes the same runners
    selector: str
    loaded_weights: bool = False
    # A rejected native bucket still differs from an out-of-band writer:
    # end must not rerun the model's non-idempotent whole-model hook.
    native_update_attempted: bool = False


@dataclass(kw_only=True, slots=True)
class SchedulerWeightUpdaterManager:
    tp_worker: Any
    spec_worker: Any
    memory_saver_adapter: Any
    flush_cache: Callable[..., bool]
    is_fully_idle: Callable[..., bool]
    scheduler: Optional[Any] = None
    metrics_collector: Optional[Any] = None
    offload_tags: set = field(default_factory=set)
    stashed_model_static_state: Any = None
    # replicated on every TP rank, so a rejected call returns on all ranks before any barrier
    _session: Optional[_WeightUpdateSession] = None
    _plugin_state: Dict[str, Any] = field(default_factory=dict)
    tp_cpu_group: Any = field(init=False)
    _pending_rejected_receive: Optional[UpdateWeightsFromDistributedReqInput] = None
    _held_control_requests: List[Any] = field(default_factory=list)
    _pending_session_control: Optional[
        Union[
            BeginWeightUpdateReqInput,
            EndWeightUpdateReqInput,
            UpdateWeightFromDiskReqInput,
        ]
    ] = None
    _session_control_dispatched: bool = False
    _prepared_session_control: Optional[_PreparedSessionControl] = None
    _session_decision: Optional[
        Union[BeginWeightUpdateReqInput, EndWeightUpdateReqInput]
    ] = None
    _session_terminal: bool = False

    def __post_init__(self) -> None:
        self.tp_cpu_group = get_parallel().tp_group.cpu_group

    def has_pending_rejected_receive(self) -> bool:
        return self._pending_rejected_receive is not None

    def take_held_control_requests(
        self, received: Optional[List[Any]] = None
    ) -> List[Any]:
        # The ordinary poll passes its list through without copying it. Only
        # requests held behind an earlier operation need prepending.
        requests = [] if received is None else received
        if (
            self._held_control_requests
            and not self.has_pending_rejected_receive()
            and self._pending_session_control is None
        ):
            held, self._held_control_requests = self._held_control_requests, []
            held.extend(requests)
            requests = held
        return requests

    def start_pipeline_session_control(self, request) -> None:
        if self._pending_session_control is None and isinstance(
            request,
            (
                BeginWeightUpdateReqInput,
                EndWeightUpdateReqInput,
                UpdateWeightFromDiskReqInput,
            ),
        ):
            self._pending_session_control = request

    def defer_control_request(self, recv_req) -> bool:
        if self._session_control_dispatched:
            pending = self._pending_session_control
            assert pending is not None
            is_session_control = isinstance(
                recv_req, (BeginWeightUpdateReqInput, EndWeightUpdateReqInput)
            )
            matches = (
                is_session_control
                and type(recv_req) is type(pending)
                and recv_req.rid == pending.rid
            )
            if (
                matches
                and getattr(pending, "phase", "execute") == "prepare"
                and recv_req.phase in ("commit", "cancel")
                and not self._session_terminal
            ):
                if get_parallel().pp_size > 1:
                    # A following preparation can arrive before the loop polls
                    # this decision. Hold it consistently on every PP stage.
                    self._session_terminal = True
                    self._session_decision = recv_req
                    return True
                return False
            if (
                is_session_control
                and getattr(pending, "phase", "execute") == "prepare"
                and not matches
                and not self._session_terminal
            ):
                # Another tokenizer's preparation must fail promptly rather
                # than hold the communicator needed to finish this transaction.
                cancelled = recv_req.phase == "cancel"
                if get_parallel().pp_size == 1 or get_parallel().pp_rank == 0:
                    self.scheduler.send_control_output(
                        self.session_control_output(
                            recv_req,
                            cancelled,
                            "Success"
                            if cancelled
                            else "Another weight-update preparation is in progress.",
                        ),
                        recv_req,
                    )
                return True
            # A following request cannot change readiness or session state
            # between the pipeline preflight and opening the session.
            self._held_control_requests.append(recv_req)
            return True
        if self.has_pending_rejected_receive():
            # Keep later pause/destroy/session controls behind the receive.
            # Work and aborts must still reach batch sync while it is pending.
            if isinstance(
                recv_req,
                (
                    AbortReq,
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                ),
            ):
                return False
            self._held_control_requests.append(recv_req)
            return True
        if not (
            isinstance(recv_req, UpdateWeightsFromDistributedReqInput)
            and recv_req.receive_only_error
            and is_control_broadcast_local()
            and get_parallel().pp_size == 1
            and self.scheduler.require_mlp_sync
            and not self.scheduler.pause_state.paused
        ):
            return False
        from sglang.srt.managers.scheduler_components.dp_attn import (
            should_skip_scheduler_all_gather,
        )

        if should_skip_scheduler_all_gather(get_parallel().num_dp_ranks):
            return False
        self._pending_rejected_receive = recv_req
        return True

    def drain_pending_rejected_receive(self) -> None:
        # Called only after the batch-sync metadata says every active DP shard
        # has this round. No shard can be waiting in that sync while we receive.
        request = self._pending_rejected_receive
        assert request is not None
        result = self.update_weights_from_distributed(request)
        self._pending_rejected_receive = None
        self.scheduler.send_control_output(result, request)

    @contextmanager
    def _observe_weight_load(self, source: str) -> Iterator[None]:
        # Edge-trigger weight_load_duration_seconds at the end of each
        # update_weights_from_* call. Engine is paused during the update so
        # the periodic log_stats path can't carry this.
        # `source` distinguishes disk vs distributed vs tensor vs ipc.
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.metrics_collector is not None:
                self.metrics_collector.observe_weight_load(
                    time.perf_counter() - t0, source
                )

    def flush_cache_after_weight_update(
        self, recv_req, success: bool, message: str
    ) -> Tuple[bool, str]:
        """Flush the cache the old weights produced. A flush refused because
        requests are still running or queued fails the update call."""
        # Held encoder rows came from the old weights, flush or not.
        drop_held_video_tails()
        if recv_req.flush_cache and not self.flush_cache(
            empty_cache=recv_req.torch_empty_cache
        ):
            return False, (
                "Weights were updated, but the cache was not flushed because "
                "requests are still running or queued. Retract or finish them, "
                "then call /flush_cache."
            )
        return success, message

    def _refresh_draft_weight_copies(self) -> None:
        """Let the draft re-copy weights it derived from the model (a DFlash2
        draft's hot lm_head rows). Runs on the stage that hosts the draft after
        any update path that may have written weights, failed ones included."""
        if self.spec_worker is not None:
            self.spec_worker.refresh_weight_copies()

    def record_weight_version_after_update(self, weight_version: Optional[str]) -> None:
        self.scheduler.record_weight_version_change(new_version=weight_version)

    def flush_skipped_pipeline_update(self, request, output):
        flushed, message = self._run_native_update(
            lambda: self.flush_cache_after_weight_update(request, True, "Success")
        )
        if flushed and output.cache_flush_attempted:
            return output
        return msgspec.structs.replace(
            output,
            success=output.success and flushed,
            message=output.message if flushed else f"{output.message} | {message}",
            cache_flush_attempted=True,
        )

    def _agree_native_update(self, success: bool, message: str) -> Tuple[bool, str]:
        parallel = get_parallel()
        if parallel.tp_size == 1:
            return success, message
        # With local control broadcast, other attention-DP shards may still be
        # running batch synchronization. Only the ranks handling this request
        # can participate in its outcome agreement.
        error = None if success else f"TP rank {parallel.tp_rank}: {message}"
        errors = [
            error
            for error in control_request_all_gather_object(error)
            if error is not None
        ]
        return (False, " | ".join(dict.fromkeys(errors))) if errors else (True, message)

    def _run_native_update(
        self, update: Callable[[], Tuple[bool, str]]
    ) -> Tuple[bool, str]:
        # An unexpected exception propagates at once to the scheduler's termination path:
        # a peer may be in a collective (graph capture) that a gather here would not join.
        try:
            success, message = update()
        except Exception:
            logger.exception("Native weight update failed on this TP rank")
            raise
        return self._agree_native_update(success, message)

    def _run_native_load(
        self,
        update: Callable[[], Tuple[bool, str]],
        *,
        session_load: bool,
        load_started: Optional[Callable[[], bool]],
    ) -> Tuple[bool, str, bool]:
        try:
            success, message = update()
        except Exception:
            logger.exception("Native weight load failed on this TP rank")
            raise
        if success and session_load:
            # Native loaders already ran their local post-load hooks. A peer's
            # refusal must not make end_weight_update run those hooks again.
            self._session = msgspec.structs.replace(self._session, loaded_weights=True)
        started = success or load_started is None or load_started()
        parallel = get_parallel()
        if parallel.tp_size == 1:
            return success, message, started
        error = None if success else f"TP rank {parallel.tp_rank}: {message}"
        outcomes = control_request_all_gather_object((error, started))
        errors = [error for error, _ in outcomes if error is not None]
        if errors:
            success, message = False, " | ".join(dict.fromkeys(errors))
        return success, message, any(started for _, started in outcomes)

    def _update_native_runners(
        self,
        recv_req,
        *,
        selector: str,
        update: Callable[[Any], Tuple[bool, str]],
        session_load: bool = False,
        release_weights: Optional[Callable[[], None]] = None,
        after_load: Optional[Callable[[Any], None]] = None,
        load_started: Optional[Callable[[], bool]] = None,
        readiness_checked: bool = False,
    ) -> Tuple[bool, str, bool, bool]:
        if recv_req.flush_cache and not readiness_checked:
            ready, message = self._agree_native_update(
                self.is_fully_idle(ignore_waiting=self.scheduler.pause_state.paused),
                "Required cache flush is not ready. Drain pending requests and cache "
                "operations, then retry the weight update.",
            )
            if not ready:
                if release_weights is not None:
                    release_weights()
                return False, message, False, False
        success, message = True, "Success"
        # A PP stage with no selected draft must still invalidate its prefix
        # cache: another stage may have loaded that draft. TP-only disk loads
        # can prove a refusal preceded every possible model write.
        may_have_written = get_parallel().pp_size > 1
        for _, runner in self._select_runners(selector):
            # Agree after each runner: a peer that failed the target must not
            # leave successful ranks entering the draft's loading operations.
            success, message, started = self._run_native_load(
                lambda: update(runner),
                session_load=session_load,
                load_started=load_started,
            )
            may_have_written |= started
            if not success:
                break
            if after_load is not None:
                # Graph warmup can contain TP collectives. Every peer must
                # agree that this runner loaded before any enters recapture.
                after_load(runner)

        if release_weights is not None:
            release_weights()

        if not session_load:
            self._refresh_draft_weight_copies()
        weights_loaded = success
        if weights_loaded:
            self.record_weight_version_after_update(recv_req.weight_version)
        if may_have_written and not recv_req.flush_cache:
            # Keeping KV does not preserve encoder rows made by the old weights.
            drop_held_video_tails()
        cache_flush_attempted = may_have_written and recv_req.flush_cache
        if cache_flush_attempted:
            # A failed loader may already have written weights. All ranks must
            # enter invalidation, including those whose local loader failed.
            flushed, flush_message = self._run_native_update(
                lambda: self.flush_cache_after_weight_update(recv_req, True, "Success")
            )
            if not flushed:
                message = flush_message if success else f"{message} | {flush_message}"
                success = False
        return success, message, weights_loaded, cache_flush_attempted

    @staticmethod
    def _normalize_disk_load_format(recv_req):
        # Match LoadConfig before classifying distributed loader prerequisites.
        if isinstance(recv_req.load_format, str):
            recv_req.load_format = recv_req.load_format.lower()

    @staticmethod
    def _uses_collective_disk_loader(recv_req):
        return recv_req.load_format in ("instanttensor", "fastsafetensors")

    def _prepare_disk_weights(self, recv_req):
        """Agree on local loader preparation before any rank enters its iterator."""
        self._normalize_disk_load_format(recv_req)
        error = self._weight_update_error("update_weights_from_disk")
        prepared_weights = {}
        if self._uses_collective_disk_loader(recv_req):
            ready, message = self._agree_native_update(
                error is None, error or "Success"
            )
            if not ready:
                return False, message, {}
            # Capture the receiving cohort before a runner's model scope.
            load_group = get_online_weight_load_group()
            for _, runner in self._select_runners("all"):
                try:
                    prepared_weights[id(runner)] = (
                        runner.weight_updater.prepare_weights_from_disk(
                            recv_req.model_path,
                            recv_req.load_format,
                            load_group=load_group,
                        )
                    )
                    ready, message = True, "Success"
                except Exception as prepare_error:
                    ready, message = (
                        False,
                        f"Failed to prepare weights: {prepare_error}",
                    )
                ready, message = self._agree_native_update(ready, message)
                if not ready:
                    return False, message, {}
        elif error is not None:
            return False, error, {}
        return True, "Success", prepared_weights

    def update_weights_from_disk(
        self,
        recv_req: UpdateWeightFromDiskReqInput,
        *,
        readiness_checked: bool = False,
        prepared_weights: Optional[Dict[int, Any]] = None,
    ):
        """In-place update of the weights from disk."""
        self._normalize_disk_load_format(recv_req)
        if (
            recv_req.recapture_cuda_graph
            and is_control_broadcast_local()
            and get_parallel().num_dp_ranks > 1
        ):
            return UpdateWeightFromDiskReqOutput(
                success=False,
                message="Graph recapture requires global control broadcast across attention-DP shards.",
            )
        if get_parallel().pp_size > 1:
            if recv_req.weight_version is not None:
                return UpdateWeightFromDiskReqOutput(
                    success=False,
                    message="Versioned weight updates are not supported with pipeline parallelism.",
                )
            idle, message = (
                (True, "Success")
                if readiness_checked
                else self._agree_native_update(
                    self.is_fully_idle(
                        ignore_waiting=self.scheduler.pause_state.paused
                    ),
                    "Pipeline disk reload requires an idle engine.",
                )
            )
            if not idle:
                return UpdateWeightFromDiskReqOutput(success=False, message=message)
        if prepared_weights is None:
            ready, message, prepared_weights = self._prepare_disk_weights(recv_req)
            if not ready:
                return UpdateWeightFromDiskReqOutput(success=False, message=message)
        with self._observe_weight_load("disk"):
            self.scheduler.wait_for_launched_forward()
            load_group = get_online_weight_load_group()
            started = False

            def on_load_start():
                nonlocal started
                started = True

            def load(runner):
                nonlocal started
                started = False
                return runner.weight_updater.update_weights_from_disk(
                    recv_req.model_path,
                    recv_req.load_format,
                    recapture_cuda_graph=False,
                    on_load_start=on_load_start,
                    prepared=prepared_weights.get(id(runner)),
                    load_group=load_group,
                )

            try:
                success, message, weights_loaded, cache_flush_attempted = (
                    self._update_native_runners(
                        recv_req,
                        selector="all",
                        update=load,
                        load_started=lambda: started,
                        readiness_checked=readiness_checked,
                        after_load=(
                            lambda runner: (
                                runner.weight_updater.recapture_cuda_graph_if_requested(
                                    True
                                )
                            )
                        )
                        if recv_req.recapture_cuda_graph
                        else None,
                    )
                )
            finally:
                if recv_req.recapture_cuda_graph:
                    self.scheduler.emit_graph_memory_usage()
            if not success:
                logger.error(message)
            return UpdateWeightFromDiskReqOutput(
                success=success,
                message=message,
                weights_loaded=weights_loaded,
                cache_flush_attempted=cache_flush_attempted,
                num_paused_requests=0,
            )

    def init_weights_update_group(self, recv_req: InitWeightsUpdateGroupReqInput):
        """Initialize the online model parameter update group."""
        success, message = self.tp_worker.init_weights_update_group(recv_req)
        return InitWeightsUpdateGroupReqOutput(success=success, message=message)

    def destroy_weights_update_group(
        self,
        recv_req: DestroyWeightsUpdateGroupReqInput,
    ):
        """Destroy the online model parameter update group."""
        success, message = self.tp_worker.destroy_weights_update_group(recv_req)
        return DestroyWeightsUpdateGroupReqOutput(success=success, message=message)

    def _select_runners(self, selector: str = "all") -> List[Tuple[str, Any]]:
        roles = _parse_runner_selector(selector)
        runners: List[Tuple[str, Any]] = []
        if "target" in roles:
            runners += self.tp_worker.weight_update_runners()
        if "draft" in roles and self.spec_worker is not None:
            runners += self.spec_worker.weight_update_runners()
        return runners

    def _derived_copy_write_error(
        self,
        runners: List[Tuple[str, Any]],
        named_tensors: List[Tuple[str, Any]],
        load_format: Optional[str],
        selector: str,
    ) -> Optional[str]:
        """A direct write of a weight the draft only derives from the target is
        dropped on the draft and re-derived after the update, so writing the draft
        without the target would silently keep the old weights."""
        if load_format != "direct" or "target" in _parse_runner_selector(selector):
            return None
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            derived_weight_copy_names,
        )

        sent = {name for name, _ in named_tensors}
        for _, runner in runners:
            derived = derived_weight_copy_names(runner.model) & sent
            if derived:
                return (
                    f"update_weights_from_tensor: {', '.join(sorted(derived))} "
                    "is derived from the target weights, so a draft-only direct "
                    "update cannot change it; send it with selector='all'."
                )
        return None

    def _weight_update_error(self, op: str, selector: str = "all") -> Optional[str]:
        if (
            "draft" in _parse_runner_selector(selector)
            and self.spec_worker is not None
            and self.spec_worker.draft_weight_update_error is not None
        ):
            return self.spec_worker.draft_weight_update_error
        # Validate every selected runner before the first restore or write.
        # Shared modules carry their dependent model's constraints as well.
        for _, runner in self._select_runners(selector):
            error = runner.weight_updater.load_rejection(op)
            if error is not None:
                return error
        return None

    def update_weights_from_distributed(
        self,
        recv_req: UpdateWeightsFromDistributedReqInput,
    ) -> Tuple[bool, str]:
        """Update the online model parameter, fanning out to the selected runners."""
        receive_only_error = getattr(recv_req, "receive_only_error", None) or None
        if self._session is None and receive_only_error is None:
            return UpdateWeightsFromDistributedReqOutput(
                success=False,
                message="update_weights_from_distributed must run between "
                "begin_weight_update() and end_weight_update()",
            )
        if receive_only_error is None:
            self._session = msgspec.structs.replace(
                self._session, native_update_attempted=True
            )
        if not len(recv_req.names) == len(recv_req.dtypes) == len(recv_req.shapes):
            return UpdateWeightsFromDistributedReqOutput(
                success=False,
                message="Weight update metadata must have equal lengths: "
                f"names={len(recv_req.names)}, dtypes={len(recv_req.dtypes)}, "
                f"shapes={len(recv_req.shapes)}",
            )
        if error := self._weight_update_error(
            "update_weights_from_distributed", recv_req.selector
        ):
            return UpdateWeightsFromDistributedReqOutput(success=False, message=error)
        with self._observe_weight_load("distributed"):
            self.scheduler.wait_for_launched_forward()
            # only the target runner joined the update group; drafts load its receive
            target = self.tp_worker.model_runner.weight_updater
            try:
                weights = target.receive_weights_from_distributed(
                    names=recv_req.names,
                    dtypes=recv_req.dtypes,
                    shapes=recv_req.shapes,
                    group_name=recv_req.group_name,
                    load_format=recv_req.load_format,
                )
            except Exception:
                # A peer may still be in the trainer broadcast. Propagate to
                # scheduler termination instead of waiting in a different collective.
                logger.exception("Failed to receive weights on this TP rank")
                raise
            if receive_only_error is not None:
                # Drain the trainer's wire operation without installing rejected weights.
                return UpdateWeightsFromDistributedReqOutput(
                    success=False, message=receive_only_error, weights_loaded=False
                )
            success, message, weights_loaded, cache_flush_attempted = (
                self._update_native_runners(
                    recv_req,
                    selector=recv_req.selector,
                    update=lambda runner: (
                        runner.weight_updater.load_weights_from_distributed(weights)
                    ),
                    session_load=True,
                )
            )
            return UpdateWeightsFromDistributedReqOutput(
                success=success, message=message, weights_loaded=weights_loaded
            )

    def _load_into_selected_runners(
        self, weights: List[Tuple[str, torch.Tensor]], selector: str
    ) -> Tuple[bool, str]:
        """Load tensors the target runner received into every selected runner."""
        success, message = True, "Succeeded to update parameter online."
        for _, runner in self._select_runners(selector):
            success, message = runner.weight_updater.load_weights_from_distributed(
                weights
            )
            if not success:
                break
        return success, message

    def _deserialize_tensor_payload(self, recv_req: UpdateWeightsFromTensorReqInput):
        # Every rank must consume its own producer reference, even when it
        # hosts no selected runner or a preceding stage refused the update.
        try:
            tensors = self.tp_worker.deserialize_own_rank(
                recv_req.serialized_named_tensors
            )
            if recv_req.load_format != "flattened_bucket":
                tensors = unwrap_local_serialized_tensors(
                    tensors, device=self.tp_worker.model_runner.device
                )
            return tensors
        except Exception:
            logger.exception("Failed to deserialize weights on this TP rank")
            raise

    def discard_tensor_payload(self, recv_req: UpdateWeightsFromTensorReqInput) -> None:
        self._deserialize_tensor_payload(recv_req)

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        """Update the online model parameter from tensors on the selected runners."""
        if error := getattr(recv_req, "receive_only_error", None):
            self.discard_tensor_payload(recv_req)
            return UpdateWeightsFromTensorReqOutput(success=False, message=error)
        if error := self._pipeline_idle_error(recv_req):
            self.discard_tensor_payload(recv_req)
            return UpdateWeightsFromTensorReqOutput(success=False, message=error)
        if self._session is None:
            self.discard_tensor_payload(recv_req)
            return UpdateWeightsFromTensorReqOutput(
                success=False,
                message="update_weights_from_tensor must run between "
                "begin_weight_update() and end_weight_update()",
            )
        self._session = msgspec.structs.replace(
            self._session, native_update_attempted=True
        )
        if error := self._weight_update_error(
            "update_weights_from_tensor", recv_req.selector
        ):
            return UpdateWeightsFromTensorReqOutput(success=False, message=error)
        with self._observe_weight_load("tensor"):
            self.scheduler.wait_for_launched_forward()
            named_tensors = self._deserialize_tensor_payload(recv_req)
            if recv_req.load_format == "direct" and recv_req.selector == "draft":
                error = self._derived_copy_write_error(
                    self._select_runners(recv_req.selector),
                    named_tensors,
                    recv_req.load_format,
                    recv_req.selector,
                )
                ready, message = self._agree_native_update(
                    error is None, error or "Success"
                )
                if not ready:
                    return UpdateWeightsFromTensorReqOutput(
                        success=False, message=message
                    )

            def release_weights():
                nonlocal named_tensors
                # Match the native path: release rebuilt IPC tensors before
                # torch_empty_cache runs during the cache flush.
                del named_tensors

            # Deserialization either succeeds or raises; there is no recoverable
            # outcome to agree on before the per-runner load agreement below.
            success, message, weights_loaded, cache_flush_attempted = (
                self._update_native_runners(
                    recv_req,
                    selector=recv_req.selector,
                    update=lambda runner: (
                        runner.weight_updater.update_weights_from_tensor(
                            named_tensors=named_tensors,
                            load_format=recv_req.load_format,
                        )
                    ),
                    session_load=True,
                    release_weights=release_weights,
                )
            )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromTensorReqOutput(
                success=success,
                message=message,
                weights_loaded=weights_loaded,
                cache_flush_attempted=cache_flush_attempted,
            )

    def update_weights_from_ipc(self, recv_req: UpdateWeightsFromIPCReqInput):
        """Update the online model parameter from IPC for checkpoint-engine integration."""
        if error := self._weight_update_error("update_weights_from_ipc"):
            return UpdateWeightsFromIPCReqOutput(success=False, message=error)
        with self._observe_weight_load("ipc"):
            self.scheduler.wait_for_launched_forward()
            success, message, weights_loaded, cache_flush_attempted = (
                self._update_native_runners(
                    recv_req,
                    selector="all",
                    update=lambda runner: runner.weight_updater.update_weights_from_ipc(
                        recv_req
                    ),
                )
            )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromIPCReqOutput(
                success=success, message=message, weights_loaded=weights_loaded
            )

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.tp_worker.get_weights_by_name(recv_req)
        return GetWeightsByNameReqOutput(parameter=parameter)

    def _pipeline_idle_error(self, recv_req) -> Optional[str]:
        if get_parallel().pp_size == 1:
            return None
        if getattr(recv_req, "weight_version", None) is not None:
            return (
                "Versioned weight updates are not supported with pipeline parallelism."
            )
        idle, message = self._agree_native_update(
            self.is_fully_idle(ignore_waiting=self.scheduler.pause_state.paused),
            "Pipeline weight updates require an idle engine.",
        )
        return None if idle else message

    def prepare_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Check readiness without unpacking weights or opening a session."""
        if error := self._pipeline_idle_error(recv_req):
            return error, []
        if self._session is not None:
            return (
                "a weight-update session is already open; call end_weight_update() first",
                [],
            )
        runners = self._select_runners(recv_req.selector)
        # Restoring packed weights already mutates storage. Validate all
        # selected and shared-model constraints before preparing the session.
        error = self._weight_update_error("begin_weight_update", recv_req.selector)
        ready, message = self._agree_native_update(error is None, error or "Success")
        return (None, runners) if ready else (message, [])

    def open_weight_update(self, recv_req: BeginWeightUpdateReqInput, runners):
        # The caller holds subsequent inputs until every stage has passed
        # prepare_weight_update; do not recheck transient predicates here.
        self.scheduler.wait_for_launched_forward()
        for _, runner in runners:
            runner.weight_updater.begin_weight_update()
        self._session = _WeightUpdateSession(selector=recv_req.selector)
        control_request_barrier()
        return BeginWeightUpdateReqOutput(success=True, message="Success")

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners."""
        return self._run_session_control(recv_req)

    def prepare_end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        if error := self._pipeline_idle_error(recv_req):
            return error, None
        if self._session is None:
            return (
                "no weight-update session is open; call begin_weight_update() first",
                None,
            )
        return None, self._session

    def finish_end_weight_update(self, recv_req, session):
        run_post_load = not (session.loaded_weights or session.native_update_attempted)
        self.scheduler.wait_for_launched_forward()
        errors = []
        for role, runner in self._select_runners(session.selector):
            error = runner.weight_updater.end_weight_update(run_post_load=run_post_load)
            if error is not None:
                errors.append(f"{role}: {error}")
        self._session = None
        # Session writes (tensor, distributed, plugin) all land before this point.
        self._refresh_draft_weight_copies()
        error = " | ".join(errors) or None
        if error is not None:
            logger.error(error)
        # each group's replying rank must carry the outcome of every rank in its group
        group_errors = [
            e for e in control_request_all_gather_object(error) if e is not None
        ]
        return EndWeightUpdateReqOutput(
            success=not group_errors,
            message=" | ".join(dict.fromkeys(group_errors)) or "Success",
        )

    def end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        """Close only after the same readiness decision as begin."""
        return self._run_session_control(recv_req)

    @staticmethod
    def session_control_output(request, success, message):
        output_type = (
            BeginWeightUpdateReqOutput
            if isinstance(request, BeginWeightUpdateReqInput)
            else EndWeightUpdateReqOutput
        )
        return output_type(success=success, message=message)

    def prepare_session_control(self, request):
        if isinstance(request, UpdateWeightFromDiskReqInput):
            self._normalize_disk_load_format(request)
            error = self._weight_update_error("update_weights_from_disk")
            if error is None and not self.is_fully_idle(
                ignore_waiting=self.scheduler.pause_state.paused
            ):
                error = "Pipeline disk reload requires an idle engine."
            ready, message = self._agree_native_update(
                error is None, error or "Success"
            )
            return (None, None) if ready else (message, None)
        if request.phase in ("commit", "cancel"):
            prepared = self._prepared_session_control
            if (
                prepared is None
                or type(request) is not type(prepared.request)
                or request.rid != prepared.request.rid
            ):
                return (
                    (None, None)
                    if request.phase == "cancel"
                    else ("No matching prepared weight-update operation.", None)
                )
            return (
                (None, None)
                if request.phase == "cancel"
                else (prepared.error, prepared.data)
            )
        if request.phase == "prepare" and request.rid is None:
            return "Session preparation requires an operation id.", None
        return (
            self.prepare_weight_update(request)
            if isinstance(request, BeginWeightUpdateReqInput)
            else self.prepare_end_weight_update(request)
        )

    def remember_session_preparation(self, request, data, error):
        self._prepared_session_control = _PreparedSessionControl(request, data, error)
        self._pending_session_control = request
        self._session_control_dispatched = True

    def commit_session_control(self, request, data):
        return (
            self.open_weight_update(request, data)
            if isinstance(request, BeginWeightUpdateReqInput)
            else self.finish_end_weight_update(request, data)
        )

    def clear_session_control(self):
        self._pending_session_control = None
        self._session_control_dispatched = False
        self._prepared_session_control = None
        self._session_decision = None
        self._session_terminal = False

    def _run_session_control(self, request):
        error, data = self.prepare_session_control(request)
        if request.phase == "prepare":
            if request.rid is None:
                return self.session_control_output(request, False, error)
            self.remember_session_preparation(request, data, error)
            return self.session_control_output(
                request, error is None, error or "Success"
            )
        if request.phase == "cancel" or error is not None:
            output = self.session_control_output(
                request, error is None, error or "Success"
            )
        else:
            output = self.commit_session_control(request, data)
        if request.phase in ("commit", "cancel"):
            self.clear_session_control()
        return output

    def plugin_weight_update(self, recv_req: PluginWeightUpdateReqInput):
        """Receive weights through a platform transport, then load them as update_weights_from_distributed does."""
        if self._session is None:
            return PluginWeightUpdateReqOutput(
                success=False,
                message="plugin_weight_update must run between "
                "begin_weight_update() and end_weight_update()",
            )
        handler = current_platform.get_weight_update_handlers().get(recv_req.handler)
        if handler is None:
            return PluginWeightUpdateReqOutput(
                success=False,
                message=f"this platform has no weight-update handler {recv_req.handler!r}",
            )
        runners = self._select_runners(recv_req.selector)
        # The load-side guards, before the transport runs: they are startup-determined and
        # rank-uniform, and a transport that writes parameters itself never reaches a load.
        for _, runner in runners:
            rejection = runner.weight_updater.load_rejection("plugin_weight_update")
            if rejection is not None:
                return PluginWeightUpdateReqOutput(success=False, message=rejection)
        context = PluginWeightUpdateContext(
            runners=runners,
            tp_rank=get_parallel().tp_rank,
            tp_size=get_parallel().tp_size,
            state=self._plugin_state,
        )
        with self._observe_weight_load("plugin"):
            self.scheduler.wait_for_launched_forward()
            try:
                weights = handler(context=context, payload=recv_req.payload)
                error = None
            except Exception as e:
                logger.exception("weight transport failed on this TP rank")
                weights, error = [], f"TP rank {context.tp_rank}: {e}"
            if error is None and not weights:
                # A successful direct writer supersedes any prior native bucket,
                # including a refused one. End must rebuild its derived weights.
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=False, native_update_attempted=False
                )
            if error is None and weights:
                loaded, message = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
                if not loaded:
                    error = f"TP rank {context.tp_rank}: {message}"
                else:
                    self._session = msgspec.structs.replace(
                        self._session, loaded_weights=True
                    )
            # only TP rank 0 replies, so its reply must carry every rank's outcome
            success, message, counts = self._agree_across_tp_ranks(
                error=error, count=len(weights)
            )
            if success:
                self.record_weight_version_after_update(recv_req.weight_version)
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            else:
                # each rank loads before the gather, so the ranks that did not fail already have
                message += "; the other TP ranks have loaded the bucket, redo it or retire the engine"
            return PluginWeightUpdateReqOutput(
                success=success,
                message=message,
                received_tensor_counts=counts if success else [],
            )

    def _agree_across_tp_ranks(
        self, *, error: Optional[str], count: int
    ) -> Tuple[bool, str, List[int]]:
        """Every rank reaches this gather, so one rank's failure fails all of them."""
        outcomes: List[Tuple[int, Optional[str]]] = [(0, None)] * get_parallel().tp_size
        torch.distributed.all_gather_object(
            outcomes, (count, error), group=self.tp_cpu_group
        )
        # an error several ranks hit (the same missing half, say) shows once
        errors = list(
            dict.fromkeys(error for _, error in outcomes if error is not None)
        )
        return (
            not errors,
            " | ".join(errors) or "Success",
            [count for count, _ in outcomes],
        )

    def release_memory_occupation(self, recv_req: ReleaseMemoryOccupationReqInput):
        scheduler = self.scheduler
        idle = self.is_fully_idle(
            ignore_waiting=scheduler is not None and scheduler.pause_state.paused
        )
        # A rank refusing alone would leave its peers in the barriers below.
        if not all(control_request_all_gather_object(idle)):
            return ReleaseMemoryOccupationReqOutput(
                success=False,
                message="Memory was not released because requests are still "
                "running or queued. Finish them, or pause generation in retract "
                "mode, then retry.",
            )

        tags = recv_req.tags

        if tags is None or len(tags) == 0:
            tags = GPU_MEMORY_ALL_TYPES

        # Only tags not yet released; each is recorded once its own release succeeds.
        tags = set(tags) - self.offload_tags

        if GPU_MEMORY_TYPE_KV_CACHE in tags:
            if scheduler is not None:
                # Held requests keep no KV and wait out the release.
                assert_empty(scheduler.request_lists(), PD_KINDS - {ListKind.PD_HELD})
                if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                    queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
                    if queue is not None:
                        queue.release_memory_occupation()
                elif scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                    queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
                    if queue is not None:
                        queue.release_memory_occupation()
            # A retraction backup may still read the KV arena on the device.
            torch.get_device_module().synchronize()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
            # Cannot be refused: its idle gate is the check at the top.
            self.flush_cache()
            self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            assert_weight_cache_inactive("release_memory_occupation")
            self.stashed_model_static_state = _export_static_state(
                self.tp_worker.model_runner.model
            )
            control_request_barrier()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            self.offload_tags.add(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            sync_graph_pool_reader_events()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.add(GPU_MEMORY_TYPE_CUDA_GRAPH)

        torch.get_device_module().synchronize()
        # The verdict leaves on return; every peer that received the request must have released by then.
        control_request_barrier()

        return ReleaseMemoryOccupationReqOutput(success=True, message="Success")

    def resume_memory_occupation(self, recv_req: ResumeMemoryOccupationReqInput):
        tags = recv_req.tags

        if tags is None or len(tags) == 0:
            tags = GPU_MEMORY_ALL_TYPES

        # Only released tags; each is cleared once its own resume succeeds.
        tags = self.offload_tags.intersection(tags)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            assert_weight_cache_inactive("resume_memory_occupation")
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_WEIGHTS)
            control_request_barrier()
            _import_static_state(
                self.tp_worker.model_runner.model,
                self.stashed_model_static_state,
            )
            del self.stashed_model_static_state
            self.offload_tags.discard(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_KV_CACHE in tags:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_KV_CACHE)
            if self.memory_saver_adapter.enabled:
                # CUDA graph padding uses row zero, so restore it to zero
                # after resuming the unbacked KV allocation.
                with torch.inference_mode():
                    for _, runner in self._select_runners():
                        runner.req_to_token_pool.req_to_token[0].zero_()
            scheduler = self.scheduler
            if scheduler is not None:
                if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                    queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
                    if queue is not None:
                        queue.resume_memory_occupation()
                elif scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                    queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
                    if queue is not None:
                        queue.resume_memory_occupation()
            self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)

        return ResumeMemoryOccupationReqOutput()

    def check_weights(self, recv_req: CheckWeightsReqInput):
        try:
            role_payloads = []
            for role, runner in self._select_runners(recv_req.selector):
                p = runner.check_weights(
                    action=recv_req.action,
                    allow_quant_error=recv_req.allow_quant_error,
                    skip_tensor_list=recv_req.skip_tensor_list,
                    role=role,
                    names=recv_req.names,
                )
                if p is not None:
                    role_payloads.append((role, p))
            payload = _merge_checksum_payloads(role_payloads) if role_payloads else None

            if payload is not None:
                # One ChecksumInfo per rank, so the wire shape is a uniform List[ChecksumInfo].
                payload = [
                    msgspec.convert(p, ChecksumInfo)
                    for p in control_request_all_gather_object(payload)
                ]
            return CheckWeightsReqOutput(
                success=True, message="Success.", payload=payload
            )
        except Exception as e:
            logger.warning(f"check_weights see error: {e}")
            traceback.print_exc()
            return CheckWeightsReqOutput(success=False, message=f"{e}")

    def save_remote_model(self, params):
        if _is_later_dp_replica():
            return
        url = params["url"]
        draft_runner = None
        draft_url = None
        if self.spec_worker is not None:
            draft_runners = self.spec_worker.weight_update_runners()
            if len(draft_runners) > 1:
                raise ValueError(
                    f"save_remote_model supports at most one draft runner, "
                    f"got {len(draft_runners)}: {[role for role, _ in draft_runners]}"
                )
            if draft_runners:
                draft_url = params.get("draft_url", None)
                assert draft_url is not None, (
                    "draft_url must be provided when draft model is enabled"
                )
                _, draft_runner = draft_runners[0]

        self.tp_worker.model_runner.weight_exporter.save_remote_model(url)
        if draft_runner is not None:
            draft_runner.weight_exporter.save_remote_model(draft_url)

    def save_sharded_model(self, params):
        if _is_later_dp_replica():
            return
        self.tp_worker.model_runner.weight_exporter.save_sharded_model(
            path=params["path"],
            pattern=params["pattern"],
            max_size=params["max_size"],
        )


def _is_later_dp_replica() -> bool:
    """A plain-DP replica after the first. Every replica holds the same weights
    under the same TP ranks, so only the first saves them; the others would
    write the same files."""
    parallel = get_parallel()
    return (
        parallel.num_dp_ranks > 1
        and not parallel.attn_dp_enabled
        and bool(parallel.dp_rank)
    )


def _export_static_state(model):
    return dict(
        buffers=[
            (name, buffer.detach().clone()) for name, buffer in model.named_buffers()
        ]
    )


def _import_static_state(model, static_params):
    with torch.inference_mode():
        self_named_buffers = dict(model.named_buffers())
        for name, tensor in static_params["buffers"]:
            self_named_buffers[name][...] = tensor
