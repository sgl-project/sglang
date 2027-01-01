from __future__ import annotations

import hashlib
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
import zmq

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
from sglang.srt.distributed.parallel_state import get_world_group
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
    PullWeightsReqInput,
    PullWeightsReqOutput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeMemoryOccupationReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromColocatedParamBytesReqInput,
    UpdateWeightsFromColocatedParamBytesReqOutput,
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
    LocalSerializedTensor,
    unwrap_local_serialized_tensors,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive
from sglang.srt.weight_sync.colocated_param_bytes import pull_param_bytes
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

# The SchedulerWeightUpdaterManager methods Engine.collective_rpc may call.
RPC_METHODS = ("save_remote_model", "save_sharded_model")


def _split_lora_named_tensors(named_tensors):
    """Partition a weight-update payload on the ``{lora_name}:`` prefix.

    The prefix is unconditional on streamed adapter tensors (it is both the
    routing discriminator and the stash grouping key), so a lora_A/lora_B
    tensor without one is a sender bug, not base data."""
    base_tensors, lora_tensors = [], []
    for name, tensor in named_tensors:
        prefix, sep, _ = name.partition(":")
        # An expert slab `<stack>[first:end]` has its colon inside the brackets.
        if sep and "[" not in prefix:
            lora_tensors.append((name, tensor))
        else:
            assert ".lora_A." not in name and ".lora_B." not in name, (
                f"LoRA tensor {name!r} arrived without a '{{lora_name}}:' prefix"
            )
            base_tensors.append((name, tensor))
    return base_tensors, lora_tensors


def _sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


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
    sync_base: bool = True
    pending_version: Optional[str] = None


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
    _lora_stash: Dict[str, Dict[str, torch.Tensor]] = field(default_factory=dict)
    _lora_applied_names: Dict[str, frozenset] = field(default_factory=dict)
    # to the colocated trainer; a PAIR socket does not reliably reconnect, so it is kept across syncs
    _colocated_pull_socket: Optional[zmq.Socket] = None
    _colocated_pull_socket_path: Optional[str] = None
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
        if self._session is not None:
            if weight_version is not None:
                self._session = msgspec.structs.replace(
                    self._session, pending_version=weight_version
                )
            return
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

    def pull_weights(self, recv_req: PullWeightsReqInput):
        """Sync this host's local checkpoint up to recv_req.target_version.

        Every rank runs the pull; a per-host file lock collapses co-located
        ranks to one pull. Success is gathered across the TP group (all nodes),
        so the reply only reports success once every host holds a verified
        checkpoint.
        """
        from sglang.srt.weight_sync import local_checkpoint

        server_args = self.tp_worker.model_runner.server_args
        try:
            local_checkpoint.pull(
                local_checkpoint_dir=recv_req.local_checkpoint_dir,
                base_dir=server_args.model_path,
                source_dir=recv_req.source_dir,
                target_version=recv_req.target_version,
                pre_read_hook=server_args.custom_pull_weights_pre_read_hook,
                stream_id=recv_req.stream_id,
            )
            success, message = True, "Success."
        except Exception:
            success, message = False, traceback.format_exc()
            logger.error(message)

        tp_size = (
            torch.distributed.get_world_size(group=self.tp_cpu_group)
            if torch.distributed.is_initialized()
            else 1
        )
        if tp_size > 1:
            results = [None] * tp_size
            torch.distributed.all_gather_object(
                results, (success, message), group=self.tp_cpu_group
            )
            success = all(ok for ok, _ in results)
            message = "; ".join(msg for ok, msg in results if not ok) or message
        return PullWeightsReqOutput(success=success, message=message)

    def _pp_weight_update_result(self, success, message):
        """Agree on a weight-update result across PP stages.

        Only the first stage replies to the tokenizer manager, so a failure on
        another stage would otherwise be acknowledged as a success.
        """
        if get_parallel().pp_size == 1:
            return success, message
        group = get_world_group().cpu_group
        results = [None] * torch.distributed.get_world_size(group=group)
        torch.distributed.all_gather_object(results, (success, message), group=group)
        failures = [
            f"rank {rank}: {detail}"
            for rank, (ok, detail) in enumerate(results)
            if not ok
        ]
        return not failures, "; ".join(failures) or message

    def init_weights_update_group(self, recv_req: InitWeightsUpdateGroupReqInput):
        """Initialize the online model parameter update group."""
        success, message = self.tp_worker.init_weights_update_group(recv_req)
        success, message = self._pp_weight_update_result(success, message)
        return InitWeightsUpdateGroupReqOutput(success=success, message=message)

    def destroy_weights_update_group(
        self,
        recv_req: DestroyWeightsUpdateGroupReqInput,
    ):
        """Destroy the online model parameter update group."""
        success, message = self.tp_worker.destroy_weights_update_group(recv_req)
        success, message = self._pp_weight_update_result(success, message)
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
    ) -> Tuple[bool, str]:
        """Update the online model parameter, fanning out to the selected runners.

        On a PP engine each stage receives its own layers, and every stage
        reports the same result, so one stage's failure fails the update.
        """
        ready, message = self._pp_weight_update_result(
            self._session is not None,
            "update_weights_from_distributed must run between "
            "begin_weight_update() and end_weight_update()",
        )
        if not ready:
            return UpdateWeightsFromDistributedReqOutput(success=False, message=message)
        error = self._weight_update_error(
            "update_weights_from_distributed", recv_req.selector
        )
        ready, message = self._pp_weight_update_result(error is None, error or "")
        if not ready:
            return UpdateWeightsFromDistributedReqOutput(success=False, message=message)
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
                base_tensors, lora_tensors = _split_lora_named_tensors(weights)
                if base_tensors:
                    assert self._session.sync_base, (
                        "base tensors arrived in a sync_base=False weight-update session"
                    )
                self._stash_lora_tensors(lora_tensors)
                success, message = True, "Succeeded to update parameter online."
                if base_tensors:
                    success, message = self._load_into_selected_runners(
                        base_tensors, recv_req.selector
                    )
            except Exception as e:
                success, message = False, f"Failed to receive or load weights: {e}"
                logger.error(message)
            success, message = self._pp_weight_update_result(success, message)
            if success:
                if base_tensors:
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
            load_format = recv_req.load_format
            # A PP stage hosting none of the selected runners must not open the handles.
            if runners and load_format != "flattened_bucket":
                named_tensors = unwrap_local_serialized_tensors(
                    named_tensors, device=self.tp_worker.model_runner.device
                )
            if load_format == "flattened_bucket":
                # Names live inside the bucket metadata, so the LoRA split must
                # run on the reconstructed tensors. A pure-base bucket keeps the
                # original payload and format (no behavior change).
                reconstructed = FlattenedTensorBucket(
                    flattened_tensor=named_tensors["flattened_tensor"],
                    metadata=named_tensors["metadata"],
                ).reconstruct_tensors()
                base_tensors, lora_tensors = _split_lora_named_tensors(reconstructed)
                if lora_tensors:
                    named_tensors, load_format = base_tensors, None
            else:
                base_tensors, lora_tensors = _split_lora_named_tensors(named_tensors)
                named_tensors = base_tensors
            self._stash_lora_tensors(lora_tensors, copy_tensors=True)
            success, message = True, "Success"
            if base_tensors:
                assert self._session.sync_base, (
                    "base tensors arrived in a sync_base=False weight-update session"
                )
                for _, runner in runners:
                    success, message = runner.weight_updater.update_weights_from_tensor(
                        named_tensors=named_tensors,
                        load_format=load_format,
                    )
                    if not success:
                        break
                if success:
                    self._session = msgspec.structs.replace(
                        self._session, loaded_weights=True
                    )
            # Dropped before the flush, so torch_empty_cache can return their blocks.
            del named_tensors
            if success:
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

    def update_weights_from_colocated_param_bytes(
        self, recv_req: UpdateWeightsFromColocatedParamBytesReqInput
    ):
        """Copy the param bytes the colocated trainer prepared in this rank's own layout into its published
        weights; the session's end runs the post-load pass, as after a P2P write."""
        if self._session is None or not self._session.sync_base:
            return UpdateWeightsFromColocatedParamBytesReqOutput(
                success=False,
                message="update_weights_from_colocated_param_bytes must run inside a "
                "sync_base weight-update session",
            )
        with self._observe_weight_load("colocated_param_bytes"):
            self.scheduler.wait_for_launched_forward()
            error = self._pull_colocated_param_bytes(recv_req)
            if error is not None:
                logger.error(error)
            # every rank in the control-broadcast group reaches the gather, failed or not
            errors = list(
                dict.fromkeys(
                    e for e in control_request_all_gather_object(error) if e is not None
                )
            )
            return UpdateWeightsFromColocatedParamBytesReqOutput(
                success=not errors, message="; ".join(errors) or "Success"
            )

    def _pull_colocated_param_bytes(
        self, recv_req: UpdateWeightsFromColocatedParamBytesReqInput
    ) -> Optional[str]:
        if recv_req.timeout_s <= 0:
            return f"timeout_s must be positive, got {recv_req.timeout_s}"
        runners = self._select_runners(self._session.selector)
        unpublished = [
            role
            for role, runner in runners
            if runner.remote_instance_weight_transporter.weight_locations is None
        ]
        if unpublished:
            return f"runners {unpublished} published no weight locations; start the engine with --enable-engine-info-bootstrap"
        device_uuid = current_platform.get_device_uuid(torch.cuda.current_device())
        if device_uuid not in recv_req.socket_paths_by_device_uuid:
            return f"no colocated trainer serves GPU {device_uuid}"
        socket_path = recv_req.socket_paths_by_device_uuid[device_uuid]
        try:
            error = pull_param_bytes(
                sock=self._get_colocated_pull_socket(
                    socket_path=socket_path, timeout_s=recv_req.timeout_s
                ),
                device_uuid=device_uuid,
                params_by_role={
                    role: dict(runner.model.named_parameters())
                    for role, runner in runners
                },
                published_nbytes_by_role={
                    role: {
                        name: numel * element_size
                        for name, (
                            _,
                            numel,
                            element_size,
                        ) in runner.remote_instance_weight_transporter.weight_locations.items()
                    }
                    for role, runner in runners
                },
            )
        except zmq.Again:
            error = f"no message from the colocated trainer at {socket_path} within {recv_req.timeout_s}s"
        except Exception as e:
            logger.exception("colocated param-byte pull failed")
            error = f"colocated param-byte pull failed: {e}"
        if error is not None:
            # a failed exchange can leave messages queued on the pair
            self._close_colocated_pull_socket()
        return error

    def _get_colocated_pull_socket(
        self, *, socket_path: str, timeout_s: float
    ) -> zmq.Socket:
        if self._colocated_pull_socket_path != socket_path:
            self._close_colocated_pull_socket()
        if self._colocated_pull_socket is None:
            self._colocated_pull_socket = zmq.Context.instance().socket(zmq.PAIR)
            self._colocated_pull_socket.setsockopt(zmq.LINGER, 0)
            self._colocated_pull_socket.connect(socket_path)
            self._colocated_pull_socket_path = socket_path
        timeout_ms = max(1, int(timeout_s * 1000))
        self._colocated_pull_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._colocated_pull_socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        return self._colocated_pull_socket

    def _close_colocated_pull_socket(self) -> None:
        if self._colocated_pull_socket is not None:
            self._colocated_pull_socket.close()
        self._colocated_pull_socket = None
        self._colocated_pull_socket_path = None

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.tp_worker.get_weights_by_name(recv_req)
        return GetWeightsByNameReqOutput(parameter=parameter)

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners, and return only once the
        device has finished the work already launched on it."""
        if self._session is not None:
            return BeginWeightUpdateReqOutput(
                success=False,
                message="a weight-update session is already open; "
                "call end_weight_update() first",
            )
        runners = self._select_runners(recv_req.selector)
        if recv_req.sync_base:
            if error := self._weight_update_error(
                "begin_weight_update", recv_req.selector
            ):
                return BeginWeightUpdateReqOutput(success=False, message=error)
        self._lora_stash = {}
        self.scheduler.wait_for_launched_forward()
        if recv_req.sync_base:
            for _, runner in runners:
                runner.weight_updater.begin_weight_update()
        # peers write the weights over RDMA, outside the engine's streams; an in_place pause leaves the last
        # overlapped forward running
        torch.get_device_module().synchronize()
        self._session = _WeightUpdateSession(
            selector=recv_req.selector, sync_base=recv_req.sync_base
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
        self.scheduler.wait_for_launched_forward()
        errors = []
        if self._session.sync_base:
            run_post_load = not self._session.loaded_weights
            for role, runner in self._select_runners(self._session.selector):
                error = runner.weight_updater.end_weight_update(
                    run_post_load=run_post_load
                )
                if error is not None:
                    errors.append(f"{role}: {error}")
        if recv_req.abort:
            self._lora_stash = {}
            lora_success, lora_message = True, "Aborted: streamed adapters discarded"
        else:
            lora_success, lora_message = self._apply_lora_stash(
                recv_req.expected_lora_checksums
            )
        if not lora_success:
            errors.append(lora_message)
        pending_version = self._session.pending_version
        self._session = None
        error = " | ".join(errors) or None
        if error is not None:
            logger.error(error)
        # each group's replying rank must carry the outcome of every rank in its group
        group_errors = [
            e for e in control_request_all_gather_object(error) if e is not None
        ]
        success = not group_errors
        if success and not recv_req.abort:
            self.record_weight_version_after_update(pending_version)
        return EndWeightUpdateReqOutput(
            success=success,
            message=" | ".join(dict.fromkeys(group_errors))
            or (lora_message if recv_req.abort else "Success"),
        )

    def forget_lora_adapter(self, lora_name: str) -> None:
        """Drop the partial-stream guard entry: a re-registered or unloaded name
        is a new adapter identity and may stream a different tensor set."""
        self._lora_applied_names.pop(lora_name, None)

    def _stash_lora_tensors(self, lora_tensors, *, copy_tensors: bool = False) -> None:
        copied_devices = set()
        for prefixed_name, tensor in lora_tensors:
            lora_name, hf_key = prefixed_name.split(":", 1)
            if isinstance(tensor, LocalSerializedTensor):
                tensor = tensor.get(get_parallel().tp_rank)
            assert isinstance(tensor, torch.Tensor), (
                f"streamed LoRA tensor {prefixed_name!r} must arrive as a plain tensor"
            )
            if copy_tensors:
                # the stash outlives this RPC, but an IPC sender may reuse the bucket once it replies
                tensor = tensor.clone()
                if tensor.is_cuda:
                    copied_devices.add(tensor.device)
            self._lora_stash.setdefault(lora_name, {})[hf_key] = tensor
        for device in copied_devices:
            torch.cuda.current_stream(device).synchronize()

    def _apply_lora_stash(
        self, expected_checksums: Optional[Dict[str, Dict[str, str]]]
    ) -> Tuple[bool, str]:
        """Hand each streamed adapter to the LoRA manager's whole-adapter entry
        point (config from registration, upsert in place), then clear the stash."""
        if expected_checksums is not None and set(expected_checksums) != set(
            self._lora_stash
        ):
            return False, (
                f"[LORA-CHECK] streamed adapters {sorted(self._lora_stash)} do not "
                f"match the expected manifest {sorted(expected_checksums)}"
            )
        if not self._lora_stash:
            return True, "Success"
        # The attribute only exists when LoRA is enabled at server start.
        lora_manager = getattr(self.tp_worker.model_runner, "lora_manager", None)
        if lora_manager is None:
            return False, "streamed LoRA tensors require --enable-lora"
        for lora_name in sorted(self._lora_stash):
            tensors = self._lora_stash[lora_name]
            names = frozenset(tensors)
            if expected_checksums is not None:
                expected = expected_checksums[lora_name]
                if set(expected) != set(tensors):
                    return False, (
                        f"[LORA-CHECK] adapter {lora_name!r}: streamed tensor names "
                        f"do not match the expected manifest"
                    )
                for name in sorted(tensors):
                    if _sha256_tensor(tensors[name]) != expected[name]:
                        return False, (
                            f"[LORA-CHECK] adapter {lora_name!r}: checksum mismatch for {name!r}"
                        )
            prev = self._lora_applied_names.get(lora_name)
            if prev is not None and prev != names:
                return False, (
                    f"streamed adapter {lora_name!r} arrived with a different tensor "
                    f"set than its previous sync (partial stream?)"
                )
            result = lora_manager.apply_streamed_adapter(lora_name, tensors)
            if not result.success:
                return False, result.error_message
            self._lora_applied_names[lora_name] = names
        self._lora_stash = {}
        return True, "Success"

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
            # flush_cache is a no-op once KV is tagged as offloaded, so flush before tagging.
            # Cannot be refused: its idle gate is the check at the top.
            self.flush_cache()
            # Cache-clearing kernels must finish before KV memory is unmapped.
            torch.get_device_module().synchronize()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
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
