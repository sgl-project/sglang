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
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.sleep_comm import (
    all_known_tags,
    make_sleep_comm_backend,
    resolve_release_tags,
)
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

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

    def __post_init__(self) -> None:
        self.tp_cpu_group = get_parallel().tp_group.cpu_group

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
        refresh = getattr(self.draft_worker, "refresh_weight_copies", None)
        if refresh is not None:
            refresh()

    def record_weight_version_after_update(self, weight_version: Optional[str]) -> None:
        self.scheduler.record_weight_version_change(new_version=weight_version)

    def update_weights_from_disk(self, recv_req: UpdateWeightFromDiskReqInput):
        """In-place update of the weights from disk."""
        if error := self._weight_update_error("update_weights_from_disk"):
            return UpdateWeightFromDiskReqOutput(
                success=False, message=error, num_paused_requests=0
            )
        with self._observe_weight_load("disk"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            target_updated = False
            for role, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_disk(
                    recv_req.model_path,
                    recv_req.load_format,
                    recapture_cuda_graph=recv_req.recapture_cuda_graph,
                )
                if not success:
                    break
                target_updated |= role == "target"
            self._refresh_draft_weight_copies()
            if success:
                self.record_weight_version_after_update(recv_req.weight_version)
            # the served weights changed even if a draft runner failed afterwards
            if target_updated:
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            if not success:
                logger.error(message)
            return UpdateWeightFromDiskReqOutput(
                success=success, message=message, num_paused_requests=0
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
        if "draft" in _parse_runner_selector(selector):
            error = getattr(self.draft_worker, "_draft_weight_update_error", None)
            if error is not None:
                return error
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
        if self._session is None:
            return UpdateWeightsFromDistributedReqOutput(
                success=False,
                message="update_weights_from_distributed must run between "
                "begin_weight_update() and end_weight_update()",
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
            except Exception as e:
                success, message = False, f"Failed to receive weights: {e}"
                logger.error(message)
            else:
                success, message = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
            if success:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
                self.record_weight_version_after_update(recv_req.weight_version)
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            return UpdateWeightsFromDistributedReqOutput(
                success=success, message=message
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
        if self._session is None:
            return UpdateWeightsFromTensorReqOutput(
                success=False,
                message="update_weights_from_tensor must run between "
                "begin_weight_update() and end_weight_update()",
            )
        if error := self._weight_update_error(
            "update_weights_from_tensor", recv_req.selector
        ):
            return UpdateWeightsFromTensorReqOutput(success=False, message=error)
        with self._observe_weight_load("tensor"):
            self.scheduler.wait_for_launched_forward()
            named_tensors = self.tp_worker.deserialize_own_rank(
                recv_req.serialized_named_tensors
            )
            runners = self._select_runners(recv_req.selector)
            if error := self._derived_copy_write_error(
                runners, named_tensors, recv_req.load_format, recv_req.selector
            ):
                return UpdateWeightsFromTensorReqOutput(success=False, message=error)
            # A PP stage hosting none of the selected runners must not open the handles.
            if runners and recv_req.load_format != "flattened_bucket":
                named_tensors = unwrap_local_serialized_tensors(
                    named_tensors, device=self.tp_worker.model_runner.device
                )
            success, message = True, "Success"
            for _, runner in runners:
                success, message = runner.weight_updater.update_weights_from_tensor(
                    named_tensors=named_tensors,
                    load_format=recv_req.load_format,
                )
                if not success:
                    break
            # Dropped before the flush, so torch_empty_cache can return their blocks.
            del named_tensors
            if success:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
                self.record_weight_version_after_update(recv_req.weight_version)
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromTensorReqOutput(success=success, message=message)

    def update_weights_from_ipc(self, recv_req: UpdateWeightsFromIPCReqInput):
        """Update the online model parameter from IPC for checkpoint-engine integration."""
        if error := self._weight_update_error("update_weights_from_ipc"):
            return UpdateWeightsFromIPCReqOutput(success=False, message=error)
        with self._observe_weight_load("ipc"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            target_updated = False
            for role, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_ipc(
                    recv_req
                )
                if not success:
                    break
                target_updated |= role == "target"
            self._refresh_draft_weight_copies()
            if success:
                self.record_weight_version_after_update(recv_req.weight_version)
            # the served weights changed even if a draft runner failed afterwards
            if target_updated:
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromIPCReqOutput(success=success, message=message)

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.tp_worker.get_weights_by_name(recv_req)
        return GetWeightsByNameReqOutput(parameter=parameter)

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners."""
        if self._session is not None:
            return BeginWeightUpdateReqOutput(
                success=False,
                message="a weight-update session is already open; "
                "call end_weight_update() first",
            )
        if error := self._weight_update_error("begin_weight_update", recv_req.selector):
            return BeginWeightUpdateReqOutput(success=False, message=error)
        self.scheduler.wait_for_launched_forward()
        for _, runner in self._select_runners(recv_req.selector):
            runner.weight_updater.begin_weight_update()
        self._session = _WeightUpdateSession(selector=recv_req.selector)
        control_request_barrier()
        return BeginWeightUpdateReqOutput(success=True, message="Success")

    def end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        """Finalize the runners begin opened; post_load_weights only if no load ran (P2P/RDMA)."""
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

    def _sleep_comm_backend(self):
        """The current platform's comm-tag executor, or None when it has none."""
        return make_sleep_comm_backend(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            scheduler=self.scheduler,
        )

    def release_memory_occupation(self, recv_req: ReleaseMemoryOccupationReqInput):
        scheduler = self.scheduler
        backend = self._sleep_comm_backend()
        backend_tag = backend.tag if backend is not None else None

        # Client-caused rejections are returned in the payload: raising here
        # would take down the scheduler event loop.
        error = None
        try:
            tags = resolve_release_tags(recv_req.tags)
            if backend_tag is not None and backend_tag in tags:
                reason = backend.unsupported_reason()
                if reason is not None:
                    if recv_req.tags:
                        raise ValueError(reason)
                    # A tag-less full release degrades instead of failing.
                    logger.info("%s Excluding it from the default tag set.", reason)
                    tags.remove(backend_tag)
        except ValueError as e:
            tags, error = None, str(e)

        if error is not None:
            return ReleaseMemoryOccupationReqOutput(success=False, message=error)

        idle = self.is_fully_idle(
            ignore_waiting=scheduler is not None and scheduler.pause_state.paused
        )
        if backend is not None and backend_tag in tags:
            # Only the comm backend runs world-group collectives, so only this
            # case joins a cross-rank vote. Every rank must enter it, idle or
            # not, or a refusing rank would leave its peers in the vote.
            if not backend.agree(idle):
                if idle:
                    error = (
                        "The release was refused on another rank of this process "
                        "set; see that rank's log."
                    )
                else:
                    error = (
                        "Memory was not released because requests are still "
                        "running or queued. Finish them, or pause generation in "
                        "retract mode, then retry."
                    )
                return ReleaseMemoryOccupationReqOutput(success=False, message=error)
        elif not all(control_request_all_gather_object(idle)):
            # A rank refusing alone would leave its peers in the barriers below.
            return ReleaseMemoryOccupationReqOutput(
                success=False,
                message="Memory was not released because requests are still "
                "running or queued. Finish them, or pause generation in retract "
                "mode, then retry.",
            )

        # Idempotent: skip tags that are already released.
        tags = [tag for tag in tags if tag not in self.offload_tags]
        comm_in_tags = backend_tag is not None and backend_tag in tags

        # Claim each tag as its step completes, so a partial failure is recorded.
        applied = set()
        try:
            error = self._release_tags(
                tags, comm_in_tags, backend, backend_tag, applied
            )
        finally:
            self.offload_tags |= applied

        if error is not None:
            return ReleaseMemoryOccupationReqOutput(success=False, message=error)
        return ReleaseMemoryOccupationReqOutput(success=True, message="Success")

    def _release_tags(
        self, tags, comm_in_tags, backend, backend_tag, applied
    ) -> Optional[str]:
        """Apply the tags, claiming each one in ``applied``; return an error."""
        scheduler = self.scheduler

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
            applied.add(GPU_MEMORY_TYPE_KV_CACHE)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            assert_weight_cache_inactive("release_memory_occupation")
            self.stashed_model_static_state = _export_static_state(
                self.tp_worker.model_runner.model
            )
            control_request_barrier()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            applied.add(GPU_MEMORY_TYPE_WEIGHTS)

        # The backend owns the graph lifecycle, so the memory saver must not
        # also pause this tag.
        graph_tag_owned_by_backend = comm_in_tags and backend.handles_cuda_graph
        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            sync_graph_pool_reader_events()
            if graph_tag_owned_by_backend:
                if GPU_MEMORY_TYPE_CUDA_GRAPH in self.offload_tags:
                    # Take the graphs back from the memory saver first.
                    self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
                self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
                applied.add(GPU_MEMORY_TYPE_CUDA_GRAPH)
            else:
                self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)
                applied.add(GPU_MEMORY_TYPE_CUDA_GRAPH)

        if comm_in_tags:
            try:
                backend.release()
            except Exception as e:  # noqa: BLE001 - never kill the scheduler loop
                logger.exception(
                    "Releasing the '%s' memory occupation tag failed.",
                    backend_tag,
                )
                # Half destroyed: leave the tag unclaimed so a retry re-runs it.
                return f"Releasing '{backend_tag}' failed: {e}"
            applied.add(backend_tag)

        torch.get_device_module().synchronize()
        # The verdict leaves on return; every peer that received the request
        # must have released by then.
        control_request_barrier()
        return None

    def resume_memory_occupation(self, recv_req: ResumeMemoryOccupationReqInput):
        backend = self._sleep_comm_backend()
        backend_tag = backend.tag if backend is not None else None
        try:
            if not recv_req.tags:
                # No tags means "resume what was released", not "resume all".
                tags = [tag for tag in all_known_tags() if tag in self.offload_tags]
            else:
                tags = resolve_release_tags(recv_req.tags)

            comm_released = backend_tag is not None and backend_tag in self.offload_tags
            if backend_tag is not None and (backend_tag in tags or comm_released):
                reason = backend.unsupported_reason()
                if reason is not None:
                    raise ValueError(reason)

            # Only tags that are still released are resumed; a repeated or
            # partially retried request drops the tags it already restored.
            requested = tags
            tags = [tag for tag in requested if tag in self.offload_tags]

            # Recapturing graphs reads weights and the KV cache, so the comm
            # rebuild waits for a request that brings them back.
            pending = (
                sorted(
                    (self.offload_tags & set(backend.resume_requires)) - set(requested)
                )
                if (comm_released and backend is not None)
                else []
            )

            if comm_released and backend_tag not in requested:
                if pending:
                    # A legacy client waking in stages: rebuild the comms on the
                    # request that completes the dependency set, not here.
                    logger.info(
                        "'%s' stays released until %s is/are resumed; the device "
                        "communication domains are rebuilt then.",
                        backend_tag,
                        pending,
                    )
                elif tags:
                    logger.info(
                        "'%s' was released; adding it to the resume tag set so "
                        "the device communication domains are rebuilt.",
                        backend_tag,
                    )
                    tags.append(backend_tag)
            elif pending:
                raise ValueError(
                    f"Resuming '{backend_tag}' recaptures the CUDA graphs, which "
                    f"needs the still-released tag(s) {pending} to be resumed in "
                    "the same request."
                )
            comm_in_tags = backend_tag is not None and backend_tag in tags
        except ValueError as e:
            # Request-local: no rank enters the backend, so do not join a world
            # collective (that would hang under pp). Log-only, no error channel.
            logger.warning("Refusing the resume memory occupation request: %s", e)
            return ResumeMemoryOccupationReqOutput()

        if comm_in_tags:
            # Validation passed; align the go decision across the ranks.
            if not backend.agree(True):
                logger.warning(
                    "The resume memory occupation request was refused on another "
                    "rank of this process set; see that rank's log."
                )
                return ResumeMemoryOccupationReqOutput()

        # Claim each tag as its step completes; a backend failure (logged in
        # place) only gates the cuda_graph claim below.
        applied = set()
        error = None
        try:
            error = self._resume_tags(tags, comm_in_tags, backend, backend_tag, applied)
        finally:
            self.offload_tags -= applied
            if error is None and comm_in_tags and backend.handles_cuda_graph:
                # Graphs were recaptured, so cuda_graph is no longer offloaded.
                self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)

        return ResumeMemoryOccupationReqOutput()

    def _resume_tags(
        self, tags, comm_in_tags, backend, backend_tag, applied
    ) -> Optional[str]:
        """Restore the tags, claiming each one in ``applied``; return an error."""
        # The backend recaptures the graphs itself, so skip the memory saver.
        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags and not (
            comm_in_tags and backend.handles_cuda_graph
        ):
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
            applied.add(GPU_MEMORY_TYPE_CUDA_GRAPH)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            assert_weight_cache_inactive("resume_memory_occupation")
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_WEIGHTS)
            control_request_barrier()
            _import_static_state(
                self.tp_worker.model_runner.model,
                self.stashed_model_static_state,
            )
            del self.stashed_model_static_state
            applied.add(GPU_MEMORY_TYPE_WEIGHTS)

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
            applied.add(GPU_MEMORY_TYPE_KV_CACHE)

        # Backend last: recapturing graphs needs the rebuilt comms and weights.
        if comm_in_tags:
            try:
                backend.resume()
            except Exception as e:  # noqa: BLE001 - never kill the scheduler loop
                logger.exception(
                    "Resuming the '%s' memory occupation tag failed.", backend_tag
                )
                # Half rebuilt: leave the tag unclaimed so a retry re-runs it.
                return f"Resuming '{backend_tag}' failed: {e}"
            applied.add(backend_tag)
        return None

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
