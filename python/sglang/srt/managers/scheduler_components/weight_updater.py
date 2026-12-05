from __future__ import annotations

import logging
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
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
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    unwrap_local_serialized_tensors,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    is_control_broadcast_local,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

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


@dataclass(kw_only=True, slots=True)
class SchedulerWeightUpdaterManager:
    tp_worker: Any
    draft_worker: Any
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

    def __post_init__(self) -> None:
        self.tp_cpu_group = get_parallel().tp_group.cpu_group

    def has_pending_rejected_receive(self) -> bool:
        return self._pending_rejected_receive is not None

    def take_held_control_requests(
        self, received: Optional[List[Any]] = None
    ) -> List[Any]:
        # The ordinary poll passes its list through without copying it. Only
        # controls held behind a completed receive need prepending.
        if not self._held_control_requests or self.has_pending_rejected_receive():
            return [] if received is None else received
        requests, self._held_control_requests = self._held_control_requests, []
        if received:
            requests.extend(received)
        return requests

    def defer_control_request(self, recv_req) -> bool:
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
        if recv_req.flush_cache and not self.flush_cache(
            empty_cache=recv_req.torch_empty_cache
        ):
            return False, (
                "Weights were updated, but the cache was not flushed because "
                "requests are still running or queued. Retract or finish them, "
                "then call /flush_cache."
            )
        return success, message

    def record_weight_version_after_update(self, weight_version: Optional[str]) -> None:
        self.scheduler.record_weight_version_change(new_version=weight_version)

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

    def _update_native_runners(
        self,
        recv_req,
        *,
        selector: str,
        update: Callable[[Any], Tuple[bool, str]],
        session_load: bool = False,
        release_weights: Optional[Callable[[], None]] = None,
        after_load: Optional[Callable[[Any], None]] = None,
    ) -> Tuple[bool, str, bool]:
        success, message = True, "Success"
        attempted = False
        for _, runner in self._select_runners(selector):
            attempted = True
            # Agree after each runner: a peer that failed the target must not
            # leave successful ranks entering the draft's loading operations.
            success, message = self._run_native_update(lambda: update(runner))
            if not success:
                break
            if after_load is not None:
                # Graph warmup can contain TP collectives. Every peer must
                # agree that this runner loaded before any enters recapture.
                after_load(runner)

        if release_weights is not None:
            release_weights()

        weights_loaded = success
        if weights_loaded:
            if session_load:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
            self.record_weight_version_after_update(recv_req.weight_version)
        if attempted and recv_req.flush_cache:
            # A failed loader may already have written weights. All ranks must
            # enter invalidation, including those whose local loader failed.
            flushed, flush_message = self._run_native_update(
                lambda: self.flush_cache_after_weight_update(recv_req, True, "Success")
            )
            if not flushed:
                message = flush_message if success else f"{message} | {flush_message}"
                success = False
        return success, message, weights_loaded

    def update_weights_from_disk(self, recv_req: UpdateWeightFromDiskReqInput):
        """In-place update of the weights from disk."""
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
            if error := getattr(recv_req, "pp_load_error", None):
                return UpdateWeightFromDiskReqOutput(success=False, message=error)
            idle, message = self._agree_native_update(
                self.is_fully_idle(ignore_waiting=self.scheduler.pause_state.paused),
                "Pipeline disk reload requires an idle engine.",
            )
            if not idle:
                # The same request is relayed after dispatch. A later idle
                # stage must not reload behind a busy stage's refusal.
                recv_req.pp_load_error = message
                return UpdateWeightFromDiskReqOutput(success=False, message=message)
        with self._observe_weight_load("disk"):
            self.scheduler.wait_for_launched_forward()
            # Capture the receiving control cohort before a draft runner's
            # weight scope changes the active model's parallel topology.
            load_group = get_pp_stage_load_group()
            success, message, weights_loaded = self._update_native_runners(
                recv_req,
                selector="all",
                update=lambda runner: runner.weight_updater.update_weights_from_disk(
                    recv_req.model_path,
                    recv_req.load_format,
                    recapture_cuda_graph=False,
                    load_group=load_group,
                ),
                after_load=(
                    lambda runner: (
                        runner.weight_updater.recapture_cuda_graph_if_requested(True)
                    )
                )
                if recv_req.recapture_cuda_graph
                else None,
            )
            if not success:
                logger.error(message)
            if get_parallel().pp_size > 1 and not weights_loaded:
                # A refused loader can be stage-local (for example, a missing
                # checkpoint mount). Do not let later stages install a new
                # checkpoint after this stage has already reported failure.
                recv_req.pp_load_error = (
                    message or "An earlier pipeline stage failed to load weights."
                )
            return UpdateWeightFromDiskReqOutput(
                success=success,
                message=message,
                weights_loaded=weights_loaded,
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
        if "draft" in roles and self.draft_worker is not None:
            runners += self.draft_worker.weight_update_runners()
        return runners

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
            except Exception as e:
                success, message = False, f"Failed to receive weights: {e}"
                logger.error(message)
            else:
                success, message = True, "Success"
            success, message = self._agree_native_update(success, message)
            if receive_only_error is not None:
                # Match the trainer's collective, but never install a rejected
                # payload or alter an existing session/version/cache state.
                return UpdateWeightsFromDistributedReqOutput(
                    success=False,
                    message=receive_only_error
                    if success
                    else f"{receive_only_error} | {message}",
                    weights_loaded=False,
                )
            weights_loaded = False
            if success:
                success, message, weights_loaded = self._update_native_runners(
                    recv_req,
                    selector=recv_req.selector,
                    update=lambda runner: (
                        runner.weight_updater.load_weights_from_distributed(weights)
                    ),
                    session_load=True,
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

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        """Update the online model parameter from tensors on the selected runners."""
        if error := self._pipeline_idle_error(recv_req):
            return UpdateWeightsFromTensorReqOutput(success=False, message=error)
        if self._session is None:
            return UpdateWeightsFromTensorReqOutput(
                success=False,
                message="update_weights_from_tensor must run between "
                "begin_weight_update() and end_weight_update()",
            )
        with self._observe_weight_load("tensor"):
            self.scheduler.wait_for_launched_forward()
            try:
                named_tensors = self.tp_worker.deserialize_own_rank(
                    recv_req.serialized_named_tensors
                )
                runners = self._select_runners(recv_req.selector)
                # A PP stage hosting none of the selected runners must not open the handles.
                if runners and recv_req.load_format != "flattened_bucket":
                    named_tensors = unwrap_local_serialized_tensors(
                        named_tensors, device=self.tp_worker.model_runner.device
                    )
            except Exception:
                logger.exception("Failed to deserialize weights on this TP rank")
                raise

            def release_weights():
                nonlocal named_tensors
                # Match the native path: release rebuilt IPC tensors before
                # torch_empty_cache runs during the cache flush.
                del named_tensors

            # Deserialization either succeeds or raises; there is no recoverable
            # outcome to agree on before the per-runner load agreement below.
            success, message, weights_loaded = self._update_native_runners(
                recv_req,
                selector=recv_req.selector,
                update=lambda runner: runner.weight_updater.update_weights_from_tensor(
                    named_tensors=named_tensors,
                    load_format=recv_req.load_format,
                ),
                session_load=True,
                release_weights=release_weights,
            )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromTensorReqOutput(
                success=success, message=message, weights_loaded=weights_loaded
            )

    def update_weights_from_ipc(self, recv_req: UpdateWeightsFromIPCReqInput):
        """Update the online model parameter from IPC for checkpoint-engine integration."""
        with self._observe_weight_load("ipc"):
            self.scheduler.wait_for_launched_forward()
            success, message, weights_loaded = self._update_native_runners(
                recv_req,
                selector="all",
                update=lambda runner: runner.weight_updater.update_weights_from_ipc(
                    recv_req
                ),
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

    def _assert_weight_cache_inactive(self, op: str) -> None:
        """Reject freeing/restoring model weights while the CUDA IPC weight
        cache is active: the weights are shared with the daemon via CUDA IPC, so
        freeing them would leave the daemon and every peer pointing at released
        memory.
        """
        mode = get_model().weight_cache_mode
        if mode != "off":
            raise RuntimeError(
                f"[weight_cache] {op} of model weights is not supported while the "
                f"weight cache is active (--weight-cache-mode {mode}): the weights "
                f"are shared with the daemon via CUDA IPC, so freeing them would "
                f"corrupt the daemon's master copy and every co-attached engine. "
                f"Restart with --weight-cache-mode off to use this operation."
            )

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

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners."""
        if error := self._pipeline_idle_error(recv_req):
            return BeginWeightUpdateReqOutput(success=False, message=error)
        if self._session is not None:
            return BeginWeightUpdateReqOutput(
                success=False,
                message="a weight-update session is already open; "
                "call end_weight_update() first",
            )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        runners = self._select_runners(recv_req.selector)
        # Restoring packed weights already mutates storage. Check every runner
        # before touching any of them, including sessions used by P2P/RDMA
        # writers which bypass update_weights_from_tensor/distributed.
        error = None
        for _, runner in runners:
            error = _unsupported_derived_weight_cache_error(
                runner.weight_updater.get_model()
            )
            if error is not None:
                break
        ready, message = self._agree_native_update(error is None, error or "Success")
        if not ready:
            return BeginWeightUpdateReqOutput(success=False, message=message)
        self.scheduler.wait_for_launched_forward()
        for _, runner in runners:
            runner.weight_updater.begin_weight_update()
        self._session = _WeightUpdateSession(selector=recv_req.selector)
        control_request_barrier()
        return BeginWeightUpdateReqOutput(success=True, message="Success")

    def end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        """Finalize the runners begin opened; post_load_weights only if no load ran (P2P/RDMA)."""
        if error := self._pipeline_idle_error(recv_req):
            return EndWeightUpdateReqOutput(success=False, message=error)
        if self._session is None:
            return EndWeightUpdateReqOutput(
                success=False,
                message="no weight-update session is open; call begin_weight_update() first",
            )
        run_post_load = not self._session.loaded_weights
        self.scheduler.wait_for_launched_forward()
        errors = []
        for role, runner in self._select_runners(self._session.selector):
            error = runner.weight_updater.end_weight_update(run_post_load=run_post_load)
            if error is not None:
                errors.append(f"{role}: {error}")
        self._session = None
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
            if error is None and weights:
                loaded, message = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
                if not loaded:
                    error = f"TP rank {context.tp_rank}: {message}"
            # only TP rank 0 replies, so its reply must carry every rank's outcome
            success, message, counts = self._agree_across_tp_ranks(
                error=error, count=len(weights)
            )
            if success:
                if any(counts):
                    self._session = msgspec.structs.replace(
                        self._session, loaded_weights=True
                    )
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
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
            # Cannot be refused: its idle gate is the check at the top.
            self.flush_cache()
            self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            self._assert_weight_cache_inactive("release_memory_occupation")
            self.stashed_model_static_state = _export_static_state(
                self.tp_worker.model_runner.model
            )
            control_request_barrier()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            self.offload_tags.add(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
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
            self._assert_weight_cache_inactive("resume_memory_occupation")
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

        self.tp_worker.model_runner.weight_exporter.save_remote_model(url)

        if self.draft_worker is not None:
            draft_url = params.get("draft_url", None)
            assert draft_url is not None, (
                "draft_url must be provided when draft model is enabled"
            )
            self.draft_worker.model_runner.weight_exporter.save_remote_model(draft_url)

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
