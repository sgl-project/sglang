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
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    unwrap_local_serialized_tensors,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_flags, get_parallel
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


_FLUSH_REFUSED = (
    "Cache flush refused while requests or cache operations are pending. "
    "Drain or retract requests and call /flush_cache. If the load was not "
    "confirmed on all ranks, retry the full weight update before resuming."
)


class _WeightUpdateSession(msgspec.Struct, frozen=True):
    # recorded at begin so end finalizes the same runners
    selector: str
    loaded_weights: bool = False
    initial_attempts: int = 0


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
    _update_attempts: int = 0
    _runner_epochs: Dict[str, str] = field(default_factory=dict)
    tp_cpu_group: Any = field(init=False)

    def __post_init__(self) -> None:
        self.tp_cpu_group = get_parallel().tp_group.cpu_group

    @contextmanager
    def _weight_load(self, source: str) -> Iterator[None]:
        # A rank-local failure must not skew the next successful retry's epoch.
        self._update_attempts += 1
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.metrics_collector is not None:
                self.metrics_collector.observe_weight_load(
                    time.perf_counter() - t0, source
                )

    def _finish_weight_load(
        self,
        recv_req,
        output,
        *,
        selector: str = "all",
        runner_updated: bool = False,
        outcomes: Optional[list[tuple[bool, bool]]] = None,
    ):
        """All ranks must invalidate the same KV before the next prefix lookup."""
        if outcomes is None:
            outcomes = control_request_all_gather_object(
                (output.success, runner_updated)
            )
        if output.success and not all(ok for ok, _ in outcomes):
            output.success = False
            output.message = (
                "Weight update failed on another rank. Retry the full update."
            )
        if output.success:
            self.scheduler.record_weight_version_change(
                new_version=recv_req.weight_version
            )
        loaded = any(ok for ok, _ in outcomes)
        changed = loaded or any(updated for _, updated in outcomes)
        if changed:
            # The target loads first when both roles are selected.
            self.move_storage_keys(
                recv_req.weight_version,
                recv_req.rid,
                "target" if not loaded and selector == "all" else selector,
            )

        return self._confirm_weight_update(
            recv_req,
            output,
            changed=changed,
            empty_cache=recv_req.torch_empty_cache if recv_req.flush_cache else None,
        )

    def _confirm_weight_update(
        self, recv_req, output, *, changed: bool, empty_cache: Optional[bool]
    ):
        def finish(loaded: bool, flushed: bool):
            if output.success and not loaded:
                output.success = False
                output.message = (
                    "Weight update failed on another rank. Retry the full update."
                )
            elif output.success and not flushed:
                output.success, output.message = False, _FLUSH_REFUSED
            return output

        if get_parallel().pp_size > 1:
            # Finish after the request reaches every stage, even without a reset.
            def confirm():
                vote = self.scheduler._pp_flush_vote
                idle, loaded, unchanged = vote(
                    [
                        empty_cache is None or self.scheduler._pp_flush_idle(),
                        output.success,
                        not changed,
                    ],
                    across_stages=True,
                )
                if not unchanged:
                    # Even a stage that failed to load must drop frozen hits
                    # with its peers, including when the reset is deferred.
                    get_flags().storage.needs_flush = True
                    get_flags().storage.needs_weight_retry = not loaded
                if empty_cache is not None and idle and not unchanged:
                    ok = self.flush_cache(empty_cache=empty_cache, pp_all_idle=True)
                    (idle,) = vote([ok], across_stages=True)
                return finish(bool(loaded), bool(idle))

            self.scheduler.defer_pp_control(recv_req, confirm)
            return None

        if changed:
            get_flags().storage.needs_flush = True
            get_flags().storage.needs_weight_retry = not output.success
        if empty_cache is None or not changed:
            return output
        if get_parallel().tp_size > 1:
            # A write-through copy may still be pending on only one rank.
            idle = self.is_fully_idle(ignore_waiting=self.scheduler.pause_state.paused)
            if not all(control_request_all_gather_object(idle)):
                return finish(output.success, False)
            flushed = self.flush_cache(empty_cache=empty_cache, pp_all_idle=True)
        else:
            flushed = self.flush_cache(empty_cache=empty_cache)
        return finish(output.success, flushed)

    def move_storage_keys(
        self, weight_version: Optional[str], update_id: Optional[str], selector: str
    ) -> None:
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if weight_version is None:
            # The frontend mints one ID before fanning the update out to ranks.
            assert update_id
            epoch = f"update:{update_id}"
        else:
            epoch = f"{self._update_attempts}:{weight_version}"
        for role in _parse_runner_selector(selector):
            self._runner_epochs[role] = epoch
        if selector != "all":
            # A draft-only version cannot identify the target's KV (and vice versa).
            pair = (self._runner_epochs.get("target"), self._runner_epochs.get("draft"))
            epoch = msgspec.json.encode(pair).decode()
        get_flags().storage.weight_epoch = epoch
        get_flags().storage.needs_flush = True
        if isinstance(self.scheduler.tree_cache, UnifiedRadixCache):
            self.scheduler.tree_cache.sync_storage_weight_epoch()

    def update_weights_from_disk(self, recv_req: UpdateWeightFromDiskReqInput):
        """In-place update of the weights from disk."""
        if error := self._weight_update_error("update_weights_from_disk"):
            return UpdateWeightFromDiskReqOutput(
                success=False, message=error, num_paused_requests=0
            )
        with self._weight_load("disk"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            runner_updated = False
            for _, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_disk(
                    recv_req.model_path,
                    recv_req.load_format,
                    recapture_cuda_graph=recv_req.recapture_cuda_graph,
                )
                if not success:
                    break
                runner_updated = True
            if not success:
                logger.error(message)
            output = UpdateWeightFromDiskReqOutput(
                success=success, message=message, num_paused_requests=0
            )
            return self._finish_weight_load(
                recv_req, output, runner_updated=runner_updated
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
    ) -> Optional[UpdateWeightsFromDistributedReqOutput]:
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
        with self._weight_load("distributed"):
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
                runner_updated = False
                logger.error(message)
            else:
                success, message, runner_updated = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
            if success:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
            output = UpdateWeightsFromDistributedReqOutput(
                success=success, message=message
            )
            return self._finish_weight_load(
                recv_req,
                output,
                selector=recv_req.selector,
                runner_updated=runner_updated,
            )

    def _load_into_selected_runners(
        self, weights: List[Tuple[str, torch.Tensor]], selector: str
    ) -> Tuple[bool, str, bool]:
        """Load tensors the target runner received into every selected runner."""
        success, message = True, "Succeeded to update parameter online."
        runner_updated = False
        for _, runner in self._select_runners(selector):
            success, message = runner.weight_updater.load_weights_from_distributed(
                weights
            )
            if not success:
                break
            runner_updated = True
        return success, message, runner_updated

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
        with self._weight_load("tensor"):
            self.scheduler.wait_for_launched_forward()
            named_tensors = self.tp_worker.deserialize_own_rank(
                recv_req.serialized_named_tensors
            )
            runners = self._select_runners(recv_req.selector)
            # A PP stage hosting none of the selected runners must not open the handles.
            if runners and recv_req.load_format != "flattened_bucket":
                named_tensors = unwrap_local_serialized_tensors(
                    named_tensors, device=self.tp_worker.model_runner.device
                )
            success, message = True, "Success"
            runner_updated = False
            for _, runner in runners:
                success, message = runner.weight_updater.update_weights_from_tensor(
                    named_tensors=named_tensors,
                    load_format=recv_req.load_format,
                )
                if not success:
                    break
                runner_updated = True
            # Dropped before the flush, so torch_empty_cache can return their blocks.
            del named_tensors
            if success:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
            else:
                logger.error(message)
            output = self._finish_weight_load(
                recv_req,
                UpdateWeightsFromTensorReqOutput(success=success, message=message),
                selector=recv_req.selector,
                runner_updated=runner_updated,
            )
            control_request_barrier()
            return output

    def update_weights_from_ipc(self, recv_req: UpdateWeightsFromIPCReqInput):
        """Update the online model parameter from IPC for checkpoint-engine integration."""
        if error := self._weight_update_error("update_weights_from_ipc"):
            return UpdateWeightsFromIPCReqOutput(success=False, message=error)
        with self._weight_load("ipc"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            runner_updated = False
            for _, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_ipc(
                    recv_req
                )
                if not success:
                    break
                runner_updated = True
            if not success:
                logger.error(message)
            output = self._finish_weight_load(
                recv_req,
                UpdateWeightsFromIPCReqOutput(success=success, message=message),
                runner_updated=runner_updated,
            )
            control_request_barrier()
            return output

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
        self._session = _WeightUpdateSession(
            selector=recv_req.selector, initial_attempts=self._update_attempts
        )
        control_request_barrier()
        return BeginWeightUpdateReqOutput(success=True, message="Success")

    def end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        """Finalize the runners begin opened; post_load_weights only if no load ran (P2P/RDMA)."""
        if self._session is None:
            return EndWeightUpdateReqOutput(
                success=False,
                message="no weight-update session is open; call begin_weight_update() first",
            )
        session = self._session
        direct_write = self._update_attempts == session.initial_attempts
        run_post_load = not session.loaded_weights
        self.scheduler.wait_for_launched_forward()
        errors = []
        for role, runner in self._select_runners(session.selector):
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
        output = EndWeightUpdateReqOutput(
            success=not group_errors,
            message=" | ".join(dict.fromkeys(group_errors)) or "Success",
        )
        if not direct_write:
            # A missing half of a fused weight can surface only at finalization.
            return self._confirm_weight_update(
                recv_req, output, changed=not output.success, empty_cache=None
            )
        # P2P/RDMA bypasses the load call that rotates keys and drops old prefixes.
        self._update_attempts += 1
        if output.success:
            self.move_storage_keys(None, recv_req.rid, session.selector)
        return self._confirm_weight_update(
            recv_req, output, changed=True, empty_cache=False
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
        with self._weight_load("plugin"):
            self.scheduler.wait_for_launched_forward()
            try:
                weights = handler(context=context, payload=recv_req.payload)
                error = None
            except Exception as e:
                logger.exception("weight transport failed on this TP rank")
                weights, error = [], f"TP rank {context.tp_rank}: {e}"
            runner_updated = False
            if error is None and weights:
                loaded, message, runner_updated = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
                if not loaded:
                    error = f"TP rank {context.tp_rank}: {message}"
            # only TP rank 0 replies, so its reply must carry every rank's outcome
            success, message, counts, outcomes = self._agree_across_tp_ranks(
                error=error, count=len(weights), runner_updated=runner_updated
            )
            if success and any(counts):
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
            elif not success:
                # each rank loads before the gather, so the ranks that did not fail already have
                message += "; the other TP ranks have loaded the bucket, redo it or retire the engine"
            output = PluginWeightUpdateReqOutput(
                success=success,
                message=message,
                received_tensor_counts=counts if success else [],
            )
            return self._finish_weight_load(
                recv_req,
                output,
                selector=recv_req.selector,
                outcomes=outcomes,
            )

    def _agree_across_tp_ranks(
        self, *, error: Optional[str], count: int, runner_updated: bool
    ) -> Tuple[bool, str, List[int], list[tuple[bool, bool]]]:
        """Every rank reaches this gather, so one rank's failure fails all of them."""
        outcomes = [(0, None, False)] * get_parallel().tp_size
        torch.distributed.all_gather_object(
            outcomes, (count, error, runner_updated), group=self.tp_cpu_group
        )
        # an error several ranks hit (the same missing half, say) shows once
        errors = list(
            dict.fromkeys(error for _, error, _ in outcomes if error is not None)
        )
        return (
            not errors,
            " | ".join(errors) or "Success",
            [count for count, _, _ in outcomes],
            [(error is None, updated) for _, error, updated in outcomes],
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
            assert_weight_cache_inactive("release_memory_occupation")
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
