from __future__ import annotations

import logging
import time
import traceback
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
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
    UpdateWeightsFromCacheReqInput,
    UpdateWeightsFromCacheReqOutput,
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
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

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
    _vmm_weights_suspended: bool = False
    _vmm_weights_corrupted: bool = False
    _vmm_hotswap_in_progress: bool = False
    _pending_dp_vmm_reqs: Deque[Tuple[str, Any]] = field(default_factory=deque)
    _dp_vmm_ready_to_execute: bool = False
    _pending_pp_vmm_reqs: Deque[Tuple[str, Any]] = field(default_factory=deque)
    _locally_resumed_tags: Set[str] = field(default_factory=set)
    _kv_flush_needed: bool = False
    tp_cpu_group: Any = field(init=False)

    @property
    def has_pending_dp_vmm_control(self) -> bool:
        return bool(getattr(self, "_pending_dp_vmm_reqs", None))

    @property
    def has_pending_pp_vmm_control(self) -> bool:
        return bool(getattr(self, "_pending_pp_vmm_reqs", None))

    @property
    def dp_vmm_ready_to_execute(self) -> bool:
        return bool(getattr(self, "_dp_vmm_ready_to_execute", False))

    def mark_dp_vmm_ready(self) -> None:
        self._dp_vmm_ready_to_execute = True

    def consume_dp_vmm_ready(self) -> bool:
        if not getattr(self, "_dp_vmm_ready_to_execute", False):
            return False
        self._dp_vmm_ready_to_execute = False
        return True

    def _use_world_group_for_vmm_control(self) -> bool:
        """Under pipeline parallelism (pp_size > 1, global control broadcast,
        standard event_loop_pp), VMM control requests defer until after
        _pp_send_reqs_to_next_stage and run atomically across ALL PP x TP x EP
        ranks on ``world_group.cpu_group``."""
        from sglang.srt.distributed.communication_op import is_control_broadcast_local

        try:
            parallel = get_parallel()
            if (
                getattr(parallel, "pp_size", 1) <= 1
                or getattr(parallel, "dwdp_size", 1) > 1
                or is_control_broadcast_local()
            ):
                return False
            world_group = parallel.world_group
            return world_group is not None and world_group.world_size > 1
        except (ValueError, RuntimeError):
            return False

    def _use_full_tp_group_for_vmm_control(self) -> bool:
        """Under DP-attention local control broadcast, VMM control requests
        rendezvous across ALL attention-DP ranks (via DPVmmControlVote or the
        paused/blocked loop), so all VMM votes & barriers span the FULL
        ``tp_group.cpu_group`` (covering all DP x attn_tp x EP ranks)."""
        from sglang.srt.distributed.communication_op import is_control_broadcast_local

        try:
            if not is_control_broadcast_local():
                return False
            parallel = get_parallel()
            if getattr(parallel, "pp_size", 1) > 1 or getattr(parallel, "dwdp_size", 1) > 1:
                return False
            tp_group = parallel.tp_group
            return tp_group is not None and tp_group.world_size > 1
        except (ValueError, RuntimeError):
            return False

    def _vmm_all_gather_object(self, obj: Any) -> List[Any]:
        if self._use_world_group_for_vmm_control():
            world_group = get_parallel().world_group
            per_rank = [None] * world_group.world_size
            torch.distributed.all_gather_object(
                per_rank, obj, group=world_group.cpu_group
            )
            return per_rank
        if self._use_full_tp_group_for_vmm_control():
            tp_group = get_parallel().tp_group
            per_rank = [None] * tp_group.world_size
            torch.distributed.all_gather_object(
                per_rank, obj, group=tp_group.cpu_group
            )
            return per_rank
        return control_request_all_gather_object(obj)

    def _vmm_barrier(self) -> None:
        if self._use_world_group_for_vmm_control():
            world_group = get_parallel().world_group
            torch.distributed.barrier(group=world_group.cpu_group)
            return
        if self._use_full_tp_group_for_vmm_control():
            tp_group = get_parallel().tp_group
            torch.distributed.barrier(group=tp_group.cpu_group)
            return
        control_request_barrier()

    def _is_vmm_idle(self, *, ignore_waiting: bool = False) -> bool:
        """Rank-local idle check for VMM hot-swap / Sleep / Wake.

        On PP > 1, also requires every slot in ``scheduler.last_mbs`` to be
        empty so an in-place Pause with an unfinished prefill in ``last_mbs``
        can never flush live KV allocations.
        """
        if not self.is_fully_idle(ignore_waiting=ignore_waiting):
            return False
        scheduler = self.scheduler
        if scheduler is not None:
            try:
                if get_parallel().pp_size > 1:
                    last_mbs = getattr(scheduler, "last_mbs", None)
                    if last_mbs is not None:
                        for mb in last_mbs:
                            if mb is None or mb.is_empty():
                                continue
                            reqs = getattr(mb, "reqs", None)
                            if reqs is None:
                                return False
                            if any(not req.finished() for req in reqs):
                                return False
            except (ValueError, RuntimeError):
                pass
        return True

    def _is_pp_weight_cache_client(self) -> bool:
        """Static launch-time flag (uniform across all PP stages!) indicating
        this PP engine was launched with weight_cache enabled (client or daemon).
        Using a static flag avoids deadlocking Release/Resume when one PP stage
        falls back from VMM to torch_ipc under --weight-cache-transport auto."""
        scheduler = self.scheduler
        if scheduler is None:
            return False
        sargs = getattr(scheduler, "server_args", None)
        if sargs is not None and getattr(sargs, "weight_cache_mode", None) in (
            "client",
            "daemon",
        ):
            return True
        return self._all_runners_vmm_hotswap(self._select_runners())

    def _should_defer_pp_vmm_control(self) -> bool:
        """True when a VMM control request under PP > 1 must defer out of
        ``process_input_requests`` until ``_pp_finish_vmm_control`` (after
        ``_pp_send_reqs_to_next_stage``) so all PP stages execute together on
        ``world_group.cpu_group``."""
        if not self._use_world_group_for_vmm_control():
            return False
        scheduler = self.scheduler
        if scheduler is None:
            return False
        if (
            getattr(scheduler, "disaggregation_mode", DisaggregationMode.NULL)
            != DisaggregationMode.NULL
        ):
            return False
        try:
            parallel = get_parallel()
            if getattr(parallel, "dp_size", 1) > 1 and not getattr(
                parallel, "attn_dp_enabled", False
            ):
                return False
        except (ValueError, RuntimeError):
            return False
        return True

    def _should_defer_dp_vmm_control(self) -> bool:
        """True when an incoming VMM control request under DP-attention local
        control broadcast must rendezvous via ``DPVmmControlVote`` in
        ``prepare_mlp_sync_batch`` so all DP ranks enter on the exact same tick."""
        from sglang.srt.distributed.communication_op import is_control_broadcast_local
        from sglang.srt.managers.scheduler_components.dp_attn import (
            should_skip_scheduler_all_gather,
        )

        try:
            if not is_control_broadcast_local():
                return False
            parallel = get_parallel()
            num_dp = getattr(parallel, "num_dp_ranks", 1)
            if (
                getattr(parallel, "pp_size", 1) > 1
                or getattr(parallel, "dwdp_size", 1) > 1
                or num_dp <= 1
                or should_skip_scheduler_all_gather(num_dp)
            ):
                return False
        except (ValueError, RuntimeError):
            return False
        scheduler = self.scheduler
        if scheduler is None:
            return False
        if (
            getattr(scheduler, "disaggregation_mode", DisaggregationMode.NULL)
            != DisaggregationMode.NULL
        ):
            return False
        if getattr(scheduler, "prefill_delayer", None) is not None:
            return False
        # Only bypass MLP-sync rendezvous when VMM serving is ALREADY blocked
        # uniformly across all DP ranks (e.g. Mode A Sleep); paused-via-ZMQ
        # ranks still rendezvous via DPVmmControlVote so [Pause, Swap] arriving
        # on different ticks across DP ranks can NEVER deadlock!
        if self.is_serving_blocked():
            return False
        return bool(getattr(scheduler, "require_mlp_sync", False))

    @staticmethod
    def _dp_vmm_req_identity(kind: str, recv_req: Any) -> Tuple[Any, ...]:
        if kind == "hotswap":
            tv_map = getattr(recv_req, "target_versions", None)
            return (
                "hotswap",
                getattr(recv_req, "op_id", None) or "",
                getattr(recv_req, "selector", "all"),
                getattr(recv_req, "target_version", None),
                None if tv_map is None else tuple(sorted(tv_map.items())),
            )
        if kind == "release":
            tags = getattr(recv_req, "tags", None)
            return (
                "release",
                tuple(sorted(tags)) if tags else tuple(sorted(GPU_MEMORY_ALL_TYPES)),
                bool(getattr(recv_req, "evict_weight_cache", False)),
            )
        if kind == "resume":
            tags = getattr(recv_req, "tags", None)
            wv_map = getattr(recv_req, "weight_versions", None)
            return (
                "resume",
                tuple(sorted(tags)) if tags else tuple(sorted(GPU_MEMORY_ALL_TYPES)),
                getattr(recv_req, "weight_version", None),
                None if wv_map is None else tuple(sorted(wv_map.items())),
            )
        return (kind,)

    def _vote_dp_vmm_identity(self, kind: str, recv_req: Any) -> Optional[str]:
        """When running under cross-DP or cross-PP world consensus, verify all
        participating ranks are executing the EXACT same control operation
        before any side effect or follow-up collective."""
        if not (
            self._use_full_tp_group_for_vmm_control()
            or self._use_world_group_for_vmm_control()
        ):
            return None
        ident = self._dp_vmm_req_identity(kind, recv_req)
        gathered_idents = self._vmm_all_gather_object(ident)
        unique_idents = set(gathered_idents)
        if len(unique_idents) != 1:
            rendered = sorted(repr(x) for x in unique_idents)
            return (
                "[weight_cache] ranks disagreed on VMM control "
                f"operation: {rendered}"
            )
        return None

    def execute_pending_pp_vmm_controls(self) -> None:
        """Run all queued PP > 1 VMM control requests at the post-send
        ``_pp_finish_vmm_control`` safe point on ``world_group.cpu_group``,
        fencing every stage before PP0 answers TokenizerManager."""
        pending = getattr(self, "_pending_pp_vmm_reqs", None)
        if not pending:
            return
        while pending:
            kind, recv_req = pending.popleft()
            if kind == "hotswap":
                output = self._update_weights_from_cache_impl(recv_req)
            elif kind == "release":
                output = self._release_memory_occupation_impl(recv_req)
            elif kind == "resume":
                output = self._resume_memory_occupation_impl(recv_req)
            else:
                raise RuntimeError(f"unknown pending PP VMM control kind {kind!r}")
            # Fence EVERY PP stage before PP0 replies HTTP 200 to TokenizerManager!
            self._vmm_barrier()
            scheduler = self.scheduler
            if (
                scheduler is not None
                and output is not None
                and scheduler.pp_group.is_first_rank
            ):
                scheduler.send_control_output(output, recv_req)

    def execute_pending_dp_vmm_control(self) -> None:
        """Run the head queued VMM control request after all attention-DP ranks
        rendezvoused at ``DPVmmControlVote.all_ready`` (or inside the paused /
        serving-blocked loop)."""
        pending = getattr(self, "_pending_dp_vmm_reqs", None)
        if not pending:
            return
        kind, recv_req = pending.popleft()
        if kind == "hotswap":
            output = self._update_weights_from_cache_impl(recv_req)
        elif kind == "release":
            output = self._release_memory_occupation_impl(recv_req)
        elif kind == "resume":
            output = self._resume_memory_occupation_impl(recv_req)
        else:
            raise RuntimeError(f"unknown pending DP VMM control kind {kind!r}")
        if self.scheduler is not None and output is not None:
            self.scheduler.send_control_output(output, recv_req)

    def drain_pending_dp_vmm_controls(self) -> None:
        """Drain queued DP VMM control requests while VMM serving remains
        uniformly blocked across all DP ranks. Stops immediately if a Wake
        unblocks serving so any follow-up Swap/Release goes back through the
        cross-DP ``DPVmmControlVote`` rendezvous."""
        self._dp_vmm_ready_to_execute = False
        while self.has_pending_dp_vmm_control and self.is_serving_blocked():
            self.execute_pending_dp_vmm_control()

    def is_serving_blocked(self) -> bool:
        """True when VMM weights are suspended, switching, or corrupted and
        no forward pass may be launched."""
        return bool(
            self._vmm_weights_suspended
            or self._vmm_weights_corrupted
            or self._vmm_hotswap_in_progress
        )

    def serving_block_reason(self) -> Optional[str]:
        if self._vmm_weights_corrupted:
            return (
                "VMM weights are corrupted after a failed hot-swap; "
                "restart the engine before serving."
            )
        if self._vmm_hotswap_in_progress:
            return "VMM weight hot-swap is currently in progress."
        if self._vmm_weights_suspended:
            return (
                "VMM weights are suspended via release_memory_occupation; "
                "call resume_memory_occupation before resuming generation."
            )
        return None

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
        self.scheduler.record_weight_version_change(new_version=weight_version)

    def update_weights_from_disk(self, recv_req: UpdateWeightFromDiskReqInput):
        """In-place update of the weights from disk."""
        rejection = self._update_rejection("update_weights_from_disk")
        if rejection is not None:
            return UpdateWeightFromDiskReqOutput(
                success=False, message=rejection, num_paused_requests=0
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
        if self._session is None:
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
        with self._observe_weight_load("tensor"):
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
        rejection = self._update_rejection("update_weights_from_ipc")
        if rejection is not None:
            return UpdateWeightsFromIPCReqOutput(success=False, message=rejection)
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

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.tp_worker.get_weights_by_name(recv_req)
        return GetWeightsByNameReqOutput(parameter=parameter)

    def _withdraw_published(self, runners) -> None:
        """An owner withdraws the version it publishes from its own memory
        before it writes (#50943 D2). Rank-uniform: see withdraw_before_write."""
        from sglang.srt.weight_cache.snapshot_loader import (
            SnapshotLoader,
            withdraw_before_write,
        )

        publishing = [
            loader
            for _, runner in runners
            if isinstance(loader := getattr(runner, "loader", None), SnapshotLoader)
            and loader.published_version is not None
        ]
        # Pipeline stages take a control request one after the other, and under
        # local control broadcast each DP-attention shard runs it in its own
        # step: a gather here would not reach every publishing rank. Keep
        # publishing so write_rejection refuses writes uniformly on every rank.
        from sglang.srt.distributed.communication_op import is_control_broadcast_local

        if not publishing or get_parallel().pp_size > 1 or is_control_broadcast_local():
            return
        for loader in publishing:
            withdraw_before_write(loader, gather=control_request_all_gather_object)

    @staticmethod
    def _replicated_peer_seed_rejection(op: str) -> Optional[str]:
        """Under replicated DP (dp_size > 1), only replica 0 publishes into the
        shared PeerRegistry and replicas have no cross-replica gather during
        control requests: refuse in-place writes uniformly on every replica so
        replica 1 can never update while replica 0 refuses."""
        from sglang.srt.weight_cache.peer import is_peer_seed

        if get_parallel().dp_size > 1 and is_peer_seed():
            return (
                f"[weight_cache] {op} is not supported on a replicated-DP "
                "(--dp-size > 1) R-Fork seed: replicas cannot coordinate a "
                "snapshot withdrawal across independent DP groups."
            )
        return None

    def _update_rejection(self, op: str) -> Optional[str]:
        """Why ``op`` may not update the selected runners' weights, or None.

        Rank-uniform, and asked before any side effect, so that every rank
        answers the request instead of raising."""
        dp_seed_err = self._replicated_peer_seed_rejection(op)
        if dp_seed_err is not None:
            return dp_seed_err
        self._withdraw_published(self._select_runners())
        for _, runner in self._select_runners():
            rejection = runner.weight_updater.load_rejection(op)
            if rejection is not None:
                return rejection
        return None

    @staticmethod
    def _all_runners_vmm_hotswap(runners: List[Tuple[str, Any]]) -> bool:
        return bool(runners) and all(
            bool(getattr(getattr(runner, "loader", None), "supports_vmm_hotswap", False))
            for _, runner in runners
        )

    def _vmm_static_topology_rejection(self) -> Optional[str]:
        """Static launch-time topology checks (guaranteed uniform across all
        ranks so they can safely reject locally before any collective)."""
        from sglang.srt.distributed.communication_op import is_control_broadcast_local

        try:
            parallel = get_parallel()
            if getattr(parallel, "dwdp_size", 1) > 1:
                return (
                    "[weight_cache] VMM hot-swap / Sleep-Wake does not yet "
                    "support DWDP (--dwdp-size > 1, which skips MLP sync all-gather)."
                )
            if getattr(parallel, "pp_size", 1) > 1:
                if is_control_broadcast_local():
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake does not yet "
                        "support combining --pp-size > 1 with DP-attention "
                        "local control broadcast."
                    )
                if getattr(parallel, "dp_size", 1) > 1 and not getattr(
                    parallel, "attn_dp_enabled", False
                ):
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake does not yet "
                        "support combining --pp-size > 1 with plain DP replicas "
                        "(--dp-size > 1 without DP-attention)."
                    )
                scheduler = self.scheduler
                if scheduler is None:
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake under "
                        "--pp-size > 1 requires scheduler coordination."
                    )
                if (
                    getattr(scheduler, "disaggregation_mode", DisaggregationMode.NULL)
                    != DisaggregationMode.NULL
                ):
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake under "
                        "--pp-size > 1 is not yet supported in disaggregated "
                        "prefill/decode event loops."
                    )
        except (ValueError, RuntimeError):
            pass
        try:
            if is_control_broadcast_local():
                from sglang.srt.managers.scheduler_components.dp_attn import (
                    should_skip_scheduler_all_gather,
                )

                parallel = get_parallel()
                num_dp = getattr(parallel, "num_dp_ranks", 1)
                scheduler = self.scheduler
                if num_dp > 1 and scheduler is None:
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake under DP-attention "
                        "local control broadcast requires scheduler coordination."
                    )
                if num_dp > 1 and should_skip_scheduler_all_gather(num_dp):
                    return (
                        "[weight_cache] VMM hot-swap / Sleep-Wake under DP-attention "
                        "local control broadcast is incompatible with "
                        "SGLANG_SCHEDULER_SKIP_ALL_GATHER=1."
                    )
                if num_dp > 1 and scheduler is not None:
                    if (
                        getattr(
                            scheduler, "disaggregation_mode", DisaggregationMode.NULL
                        )
                        != DisaggregationMode.NULL
                    ):
                        return (
                            "[weight_cache] VMM hot-swap / Sleep-Wake under DP-attention "
                            "local control broadcast is not yet supported in "
                            "disaggregated prefill/decode event loops."
                        )
                    if getattr(scheduler, "prefill_delayer", None) is not None:
                        return (
                            "[weight_cache] VMM hot-swap / Sleep-Wake under DP-attention "
                            "local control broadcast is not yet supported with "
                            "--enable-prefill-delayer."
                        )
        except (ValueError, RuntimeError):
            pass
        return None

    def _vmm_topology_rejection(self) -> Optional[str]:
        """Static topology + dynamic runtime state checks (evaluated inside
        voted preflight so partial-DP dynamic state like HiCache L3 never splits ranks)."""
        static_err = self._vmm_static_topology_rejection()
        if static_err is not None:
            return static_err
        scheduler = self.scheduler
        if scheduler is not None:
            tree_cache = getattr(scheduler, "tree_cache", None)
            if tree_cache is not None:
                controller = getattr(tree_cache, "cache_controller", None)
                has_l3 = (
                    getattr(tree_cache, "storage_backend", None) is not None
                    or getattr(controller, "storage_backend", None) is not None
                    or getattr(tree_cache, "linker", None) is not None
                    or getattr(tree_cache, "external_storage_linker", None) is not None
                )
                if has_l3:
                    return (
                        "[weight_cache] VMM hot-swap is refused while persistent HiCache "
                        "L3 storage is attached without version namespace isolation."
                    )
        return None

    def _weights_memory_rejection(self, op: str) -> Optional[str]:
        """Why the weights' memory may not be released, or None (rank-uniform)."""
        from sglang.srt.weight_cache.hotswap import check_hotswap_derived_caches
        from sglang.srt.weight_cache.snapshot_loader import (
            release_rejection,
            write_rejection,
        )

        dp_seed_err = self._replicated_peer_seed_rejection(op)
        if dp_seed_err is not None:
            return dp_seed_err
        runners = self._select_runners()
        if self._all_runners_vmm_hotswap(runners):
            if self._vmm_weights_corrupted:
                return (
                    f"[weight_cache] {op} rejected: weights are corrupted after a "
                    "prior failed hot-swap; restart the engine."
                )
            topo_err = self._vmm_topology_rejection()
            if topo_err is not None:
                return topo_err
            for _, runner in runners:
                model = getattr(runner, "model", None)
                if model is not None:
                    derived_err = check_hotswap_derived_caches(
                        model, runner=runner, draft_worker=self.draft_worker
                    )
                    if derived_err is not None:
                        return f"[weight_cache] {op} rejected: {derived_err}"
            return None
        mode = get_model().weight_cache_mode
        if mode != "off":
            # load_model_with_memory_saver drops the weights' CPU backup for the
            # weight cache before the lookup, whatever the load then takes.
            return (
                f"[weight_cache] {op} of model weights is not supported while the "
                f"weight cache is configured (--weight-cache-mode {mode}): the "
                "weights have no CPU backup to restore them from."
            )
        self._withdraw_published(runners)
        for _, runner in runners:
            loader = getattr(runner, "loader", None)
            rejection = write_rejection(loader, op, update=False) or release_rejection(
                loader, op, cpu_backup=get_exec().features.enable_weights_cpu_backup
            )
            if rejection is not None:
                return rejection
        return None

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners."""
        if self._session is not None:
            return BeginWeightUpdateReqOutput(
                success=False,
                message="a weight-update session is already open; "
                "call end_weight_update() first",
            )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
        from sglang.srt.weight_cache.snapshot_loader import write_rejection

        dp_seed_err = self._replicated_peer_seed_rejection("begin_weight_update")
        if dp_seed_err is not None:
            return BeginWeightUpdateReqOutput(success=False, message=dp_seed_err)
        runners = self._select_runners(recv_req.selector)
        self._withdraw_published(runners)
        # Restoring packed weights already mutates storage. Check every runner
        # before touching any of them, including sessions used by P2P/RDMA
        # writers which bypass update_weights_from_tensor/distributed: weights
        # loaded from a snapshot or shared with other engines, and derived-weight
        # caches an in-place write would leave stale.
        for _, runner in runners:
            loader = getattr(runner, "loader", None)
            error = write_rejection(
                loader, "begin_weight_update", update=True
            ) or _unsupported_derived_weight_cache_error(
                runner.weight_updater.get_model()
            )
            if error is not None:
                return BeginWeightUpdateReqOutput(success=False, message=error)
        self.scheduler.wait_for_launched_forward()
        for _, runner in runners:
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
        self._withdraw_published(runners)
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
        # Under PP > 1 with weight cache enabled (static launch config, uniform
        # across all stages even if one stage fell back to torch_ipc!), enforce
        # static topology gates BEFORE any collective and queue through the FIFO.
        if self._is_pp_weight_cache_client():
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ReleaseMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            if self._should_defer_pp_vmm_control():
                self._pending_pp_vmm_reqs.append(("release", recv_req))
                return None
        if self._all_runners_vmm_hotswap(self._select_runners()):
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ReleaseMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            if self.has_pending_dp_vmm_control or self._should_defer_dp_vmm_control():
                self._pending_dp_vmm_reqs.append(("release", recv_req))
                return None
        return self._release_memory_occupation_impl(recv_req)

    def _release_memory_occupation_impl(self, recv_req: ReleaseMemoryOccupationReqInput):
        local_is_vmm = self._all_runners_vmm_hotswap(self._select_runners())
        # Under PP > 1 with weight_cache client mode, ALL PP stages always vote
        # together on world_group.cpu_group (even if one stage fell back from
        # VMM to torch_ipc under --weight-cache-transport auto!).
        pp_world_mode = (
            self._use_world_group_for_vmm_control() and self._is_pp_weight_cache_client()
        )
        use_vmm_group = local_is_vmm or pp_world_mode
        if use_vmm_group:
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ReleaseMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            ident_err = self._vote_dp_vmm_identity("release", recv_req)
            if ident_err is not None:
                return ReleaseMemoryOccupationReqOutput(
                    success=False, message=ident_err
                )
        scheduler = self.scheduler
        idle = self._is_vmm_idle(
            ignore_waiting=scheduler is not None and scheduler.pause_state.paused
        )
        # A rank refusing alone would leave its peers in the barriers below.
        gather_fn = (
            self._vmm_all_gather_object
            if use_vmm_group
            else control_request_all_gather_object
        )
        barrier_fn = self._vmm_barrier if use_vmm_group else control_request_barrier
        if not all(gather_fn(idle)):
            return ReleaseMemoryOccupationReqOutput(
                success=False,
                message="Memory was not released because requests are still "
                "running or queued. Finish them, or pause generation in retract "
                "mode, then retry.",
            )

        tags = recv_req.tags

        if tags is None or len(tags) == 0:
            tags = GPU_MEMORY_ALL_TYPES

        # Separate newly-offloaded tags (rank-uniform) from tags that were only
        # locally resumed during an earlier partially-failed multi-rank wake.
        # Locally-resumed KV tags were already flushed during the original Sleep,
        # so re-pausing them must NOT re-enter flush_cache() on only one rank!
        locally_resumed = getattr(self, "_locally_resumed_tags", set())
        newly_released_tags = set(tags) - self.offload_tags
        repause_only_tags = set(tags) & locally_resumed
        tags = newly_released_tags | repause_only_tags
        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            # Vote pre-check across all control ranks BEFORE any tag moves or
            # _vmm_weights_suspended flips, so a single-rank refusal never leaves
            # peers hanging at the Sleep barrier.
            rejection = self._weights_memory_rejection("release_memory_occupation")
            all_rejections = gather_fn(rejection)
            errors = list(dict.fromkeys(r for r in all_rejections if r is not None))
            if errors:
                return ReleaseMemoryOccupationReqOutput(
                    success=False, message=" | ".join(errors)
                )

        vmm_suspend_error: Optional[str] = None
        need_kv_flush = bool(getattr(self, "_kv_flush_needed", False))
        if GPU_MEMORY_TYPE_KV_CACHE in tags or (
            GPU_MEMORY_TYPE_KV_CACHE in set(recv_req.tags or GPU_MEMORY_ALL_TYPES)
            and need_kv_flush
        ):
            if GPU_MEMORY_TYPE_KV_CACHE in newly_released_tags:
                self._kv_flush_needed = True
                need_kv_flush = True
            try:
                if GPU_MEMORY_TYPE_KV_CACHE in tags:
                    if scheduler is not None:
                        # Held requests keep no KV and wait out the release.
                        assert_empty(
                            scheduler.request_lists(), PD_KINDS - {ListKind.PD_HELD}
                        )
                        if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                            queue = getattr(
                                scheduler, "disagg_decode_prealloc_queue", None
                            )
                            if queue is not None:
                                queue.release_memory_occupation()
                        elif (
                            scheduler.disaggregation_mode == DisaggregationMode.PREFILL
                        ):
                            queue = getattr(
                                scheduler, "disagg_prefill_bootstrap_queue", None
                            )
                            if queue is not None:
                                queue.release_memory_occupation()
                    self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
                    # Record local pause BEFORE flush_cache() so a flush exception
                    # never misclassifies an already-unmapped KV allocator as active.
                    self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)
                    if hasattr(self, "_locally_resumed_tags"):
                        self._locally_resumed_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
                if need_kv_flush:
                    if not self.flush_cache():
                        raise RuntimeError("KV cache flush refused during release")
                    self._kv_flush_needed = False
            except BaseException as exc:
                vmm_suspend_error = f"KV cache release failed: {exc}"
                logger.exception("[weight_cache] KV cache release failed")

        released_allocs = 0
        remaining_leases = 0
        live_cache_bytes = 0
        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            runners = self._select_runners()
            if self._all_runners_vmm_hotswap(runners):
                # Mode A Sleep for vmm_fd zero-copy weights: skip _export_static_state
                # (avoids GPU clone retention and RO write faults on wake) and skip
                # memory_saver_adapter (weights are VMM-mapped from the daemon).
                # Lock serving BEFORE unmapping the first page so a partial
                # evict failure never leaves scheduling unlocked.
                self._vmm_weights_suspended = True
                barrier_fn()
                try:
                    for _, runner in runners:
                        tel = runner.loader.suspend_vmm(
                            evict_daemon=bool(recv_req.evict_weight_cache)
                        )
                        if isinstance(tel, dict):
                            released_allocs += int(tel.get("released_allocs", 0))
                            remaining_leases = max(
                                remaining_leases, int(tel.get("remaining_leases", 0))
                            )
                            live_cache_bytes = max(
                                live_cache_bytes, int(tel.get("live_cache_bytes", 0))
                            )
                except BaseException as exc:
                    vmm_suspend_error = f"{exc}"
                    logger.exception("[weight_cache] VMM suspend_vmm failed")
            else:
                self.stashed_model_static_state = _export_static_state(
                    self.tp_worker.model_runner.model
                )
                barrier_fn()
                self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            self.offload_tags.add(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            try:
                self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)
                self.offload_tags.add(GPU_MEMORY_TYPE_CUDA_GRAPH)
                if hasattr(self, "_locally_resumed_tags"):
                    self._locally_resumed_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
            except BaseException as exc:
                err_msg = f"CUDA Graph release failed: {exc}"
                vmm_suspend_error = (
                    f"{vmm_suspend_error} | {err_msg}"
                    if vmm_suspend_error
                    else err_msg
                )
                logger.exception("[weight_cache] CUDA Graph release failed")

        torch.get_device_module().synchronize()
        # Gather per-TP-rank VMM suspend/evict errors and telemetry across peers
        # instead of throwing early or returning only rank 0's counters. Also
        # union paused tags across ranks on partial failure so every PP/DP stage
        # stays uniform on offload_tags (and _pp_may_launch never splits!).
        gathered_suspend = gather_fn(
            (
                vmm_suspend_error,
                released_allocs,
                remaining_leases,
                live_cache_bytes,
                tuple(sorted(self.offload_tags)),
            )
        )
        suspend_errors = list(
            dict.fromkeys(err for err, _, _, _, _ in gathered_suspend if err is not None)
        )
        if suspend_errors:
            # Keep offload_tags rank-uniform: if ANY rank paused a tag, mark it
            # in offload_tags everywhere (and record tags that stayed active
            # locally in _locally_resumed_tags so retry/release handles them).
            union_offload: Set[str] = set()
            for _, _, _, _, r_tags in gathered_suspend:
                union_offload.update(r_tags)
            missing_locally = union_offload - self.offload_tags
            if missing_locally:
                self.offload_tags.update(missing_locally)
                if hasattr(self, "_locally_resumed_tags"):
                    self._locally_resumed_tags.update(missing_locally)
        per_tp_rank = [
            {
                "released_allocs": int(ra),
                "remaining_leases": int(rl),
                "live_cache_bytes": int(lb),
            }
            for _, ra, rl, lb, _ in gathered_suspend
        ]
        total_released = sum(r["released_allocs"] for r in per_tp_rank)
        max_leases = max((r["remaining_leases"] for r in per_tp_rank), default=0)
        total_live_bytes = sum(r["live_cache_bytes"] for r in per_tp_rank)
        barrier_fn()

        if suspend_errors:
            return ReleaseMemoryOccupationReqOutput(
                success=False,
                message=" | ".join(suspend_errors),
                released_allocs=total_released,
                remaining_leases=max_leases,
                live_cache_bytes=total_live_bytes,
                per_tp_rank=per_tp_rank,
            )

        return ReleaseMemoryOccupationReqOutput(
            success=True,
            message="Success",
            released_allocs=total_released,
            remaining_leases=max_leases,
            live_cache_bytes=total_live_bytes,
            per_tp_rank=per_tp_rank,
        )

    def _resolve_role_target_versions(
        self,
        runners: List[Tuple[str, Any]],
        *,
        target_version: Optional[str],
        target_versions_map: Optional[Dict[str, str]],
    ) -> Tuple[Optional[Dict[str, Optional[str]]], Optional[str]]:
        if target_versions_map is not None:
            return {role: target_versions_map.get(role) for role, _ in runners}, None
        if target_version is not None and len(runners) > 1:
            return None, (
                "[weight_cache] ambiguous single target_version with multiple runners "
                "(target + draft); pass explicit target_versions={'target': ..., 'draft': ...}."
            )
        return {role: target_version for role, _ in runners}, None

    def _execute_vmm_hotswap(
        self,
        *,
        runners: List[Tuple[str, Any]],
        target_version: Optional[str],
        target_versions_map: Optional[Dict[str, str]] = None,
        op_id: str,
        allow_delta: bool,
        kv_cache_available: bool = True,
        preserve_kv_on_eplb: bool = True,
        require_eplb_only: bool = False,
        fence_launched_forward: bool = False,
    ):
        """Run the 3-phase world-group VMM hot-swap across ``runners``."""
        from sglang.srt.weight_cache.hotswap import run_three_phase_hotswap

        prepared_by_role: Dict[str, Any] = {}
        target_versions: Dict[str, str] = {}
        need_recapture = False
        preflight_error: Optional[str] = None

        if fence_launched_forward:
            try:
                scheduler = self.scheduler
                if scheduler is not None and hasattr(
                    scheduler, "wait_for_launched_forward"
                ):
                    scheduler.wait_for_launched_forward()
                if torch.cuda.is_available():
                    torch.get_device_module().synchronize()
            except BaseException as exc:
                preflight_error = f"[weight_cache] forward fence failed: {exc}"

        if preflight_error is not None:
            pass
        elif self._vmm_weights_corrupted:
            preflight_error = (
                "[weight_cache] weights are in a corrupted state from an earlier "
                "failed hot-swap; restart the engine before serving or swapping again."
            )
        elif (topo_err := self._vmm_topology_rejection()) is not None:
            preflight_error = topo_err
        elif not self._all_runners_vmm_hotswap(runners):
            preflight_error = (
                "[weight_cache] hot-swap requires all selected runners to hold an "
                "active vmm_fd zero-copy weight cache mapping."
            )
        else:
            per_role_ver, ver_err = self._resolve_role_target_versions(
                runners,
                target_version=target_version,
                target_versions_map=target_versions_map,
            )
            if ver_err is not None:
                preflight_error = ver_err
            else:
                assert per_role_ver is not None
                try:
                    for role, runner in runners:
                        prep = runner.loader.prepare_hotswap(
                            model=getattr(runner, "model", None),
                            runner=runner,
                            draft_worker=self.draft_worker,
                            target_version=per_role_ver[role],
                            allow_delta=allow_delta,
                        )
                        prepared_by_role[role] = prep
                        target_versions[role] = prep.manifest.version
                        if prep.need_graph_recapture:
                            if not kv_cache_available:
                                raise RuntimeError(
                                    "[weight_cache] target snapshot changed plain attributes "
                                    "requiring CUDA Graph recapture, but KV cache is still "
                                    "offloaded; resume kv_cache together with weights."
                                )
                            if getattr(runner, "is_draft_worker", False) and not hasattr(
                                self.draft_worker, "recapture_cuda_graphs"
                            ):
                                raise RuntimeError(
                                    "[weight_cache] draft model plain-attribute change "
                                    "requires CUDA Graph recapture, which is not supported "
                                    "on this draft worker"
                                )
                            need_recapture = True
                except BaseException as exc:
                    preflight_error = f"{exc}"

        def _vote(
            phase: str, proposal: Any, local_error: Optional[str]
        ) -> Tuple[bool, List[Any], str]:
            gathered = self._vmm_all_gather_object((proposal, local_error))
            errors = list(
                dict.fromkeys(err for _, err in gathered if err is not None)
            )
            proposals = [prop for prop, _ in gathered]
            if errors:
                return False, proposals, f"[{phase}] " + " | ".join(errors)
            return True, proposals, "Success"

        local_preserve_kv = (
            preserve_kv_on_eplb
            and preflight_error is None
            and bool(prepared_by_role)
            and all(
                bool(getattr(prep, "is_eplb_only_swap", False))
                or not getattr(prep, "version_changed", True)
                for prep in prepared_by_role.values()
            )
        )
        # Under low-jitter in-place pause (live requests remain in running_batch
        # with active KV cache), ONLY KV-preserving, zero-recapture EPLB swaps
        # are safe: reject non-EPLB weight updates or graph recaptures in Vote 1
        # before any page is unmapped.
        if require_eplb_only and preflight_error is None:
            if not local_preserve_kv or need_recapture:
                preflight_error = (
                    "[weight_cache] in-place paused hot-swap is only permitted "
                    "for KV-preserving, zero-recapture dynamic EPLB swaps; "
                    "drain requests or pause in retract mode for non-EPLB updates."
                )
        consensus_preserve_kv = [False]

        def _on_v1_consensus(all_preserve: bool) -> None:
            consensus_preserve_kv[0] = all_preserve

        def _apply_local() -> None:
            # All rank-local failable work runs BEFORE Vote 2 (VMM remap,
            # private/host copy, plain scalar ops, validator.validate(),
            # expert_map adopt, and rank-uniform KV cache invalidation).
            version_changed = any(
                prep.version_changed for prep in prepared_by_role.values()
            )
            for role, runner in runners:
                runner.loader.apply_hotswap(
                    prepared_by_role[role],
                    model=getattr(runner, "model", None),
                )
            if version_changed and not consensus_preserve_kv[0]:
                # During Mode A Wake (_vmm_weights_suspended=True), Sleep
                # already drained & flushed all KV owners and blocked new
                # scheduling; any requests sitting in waiting_queue have never
                # allocated KV blocks, so flush safely with pp_all_idle=True.
                if self._vmm_weights_suspended:
                    flushed = self.flush_cache(pp_all_idle=True)
                else:
                    flushed = self.flush_cache()
                if not flushed:
                    raise RuntimeError(
                        "[weight_cache] cache flush refused during hot-swap; "
                        "refusing to serve stale KV cache with updated weights"
                    )

        def _post_remap_sync(any_recapture: bool) -> None:
            # Runs ONLY after Vote 2 passes on ALL ranks (safe for cross-rank collectives).
            for role, runner in runners:
                runner.loader.post_remap_sync(
                    prepared_by_role[role],
                    model=getattr(runner, "model", None),
                )
            if any_recapture:
                for role, runner in runners:
                    if getattr(runner, "is_draft_worker", False):
                        if hasattr(self.draft_worker, "recapture_cuda_graphs"):
                            self.draft_worker.recapture_cuda_graphs()
                        continue
                    has_graphs = (
                        getattr(runner, "decode_cuda_graph_runner", None) is not None
                        or getattr(runner, "prefill_cuda_graph_runner", None)
                        is not None
                    )
                    if has_graphs and hasattr(runner, "init_cuda_graphs"):
                        # Properly break runner<->backend reference cycles via
                        # release_decode_cuda_graph() so frozen GC heaps do not
                        # retain old captured graphs across recapture.
                        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
                            release_decode_cuda_graph,
                        )

                        decode_runner = getattr(
                            runner, "decode_cuda_graph_runner", None
                        )
                        eager_runner = getattr(runner, "eager_runner", None)
                        if decode_runner is not None:
                            release_decode_cuda_graph(
                                decode_runner=decode_runner,
                                eager_runner=eager_runner,
                            )
                        prefill_runner = getattr(
                            runner, "prefill_cuda_graph_runner", None
                        )
                        if (
                            prefill_runner is not None
                            and prefill_runner is not eager_runner
                            and hasattr(prefill_runner, "backend")
                            and hasattr(prefill_runner.backend, "cleanup")
                        ):
                            prefill_runner.backend.cleanup()
                        runner.decode_cuda_graph_runner = None
                        runner.prefill_cuda_graph_runner = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        runner.init_cuda_graphs()

        def _commit_local() -> None:
            for role, runner in runners:
                runner.loader.commit_hotswap(prepared_by_role[role])

        def _abort_local() -> None:
            for role, runner in runners:
                prep = prepared_by_role.get(role)
                if prep is not None:
                    runner.loader.abort_hotswap(prep)

        self._vmm_hotswap_in_progress = True
        try:
            result = run_three_phase_hotswap(
                op_id=op_id,
                target_versions=target_versions,
                need_graph_recapture=need_recapture,
                preflight_error=preflight_error,
                vote_fn=_vote,
                apply_local_fn=_apply_local,
                post_remap_sync_fn=_post_remap_sync,
                commit_local_fn=_commit_local,
                abort_local_fn=_abort_local,
                preserve_kv_eplb=local_preserve_kv,
                on_v1_consensus=_on_v1_consensus,
            )
        finally:
            self._vmm_hotswap_in_progress = False
        if result.weights_corrupted:
            self._vmm_weights_corrupted = True
        return result

    def update_weights_from_cache(
        self, recv_req: UpdateWeightsFromCacheReqInput
    ) -> Optional[UpdateWeightsFromCacheReqOutput]:
        """Mode B live RL hot-swap: remap VMM weights in place at the exact same VA."""
        topo_err = self._vmm_static_topology_rejection()
        if topo_err is not None:
            return UpdateWeightsFromCacheReqOutput(
                success=False, message=topo_err, op_id=recv_req.op_id or ""
            )
        if self.has_pending_pp_vmm_control or self._should_defer_pp_vmm_control():
            self._pending_pp_vmm_reqs.append(("hotswap", recv_req))
            return None
        if self.has_pending_dp_vmm_control or self._should_defer_dp_vmm_control():
            self._pending_dp_vmm_reqs.append(("hotswap", recv_req))
            return None
        return self._update_weights_from_cache_impl(recv_req)

    def _update_weights_from_cache_impl(
        self, recv_req: UpdateWeightsFromCacheReqInput
    ) -> UpdateWeightsFromCacheReqOutput:
        topo_err = self._vmm_static_topology_rejection()
        if topo_err is not None:
            return UpdateWeightsFromCacheReqOutput(
                success=False, message=topo_err, op_id=recv_req.op_id or ""
            )
        ident_err = self._vote_dp_vmm_identity("hotswap", recv_req)
        if ident_err is not None:
            return UpdateWeightsFromCacheReqOutput(
                success=False, message=ident_err, op_id=recv_req.op_id or ""
            )
        scheduler = self.scheduler
        paused = scheduler is not None and bool(scheduler.pause_state.paused)
        idle = self._is_vmm_idle(ignore_waiting=paused)
        gathered_state = self._vmm_all_gather_object((idle, paused))
        all_idle = all(r_idle for r_idle, _ in gathered_state)
        all_paused = all(r_paused for _, r_paused in gathered_state)
        in_place_eplb_mode = False
        if not all_idle:
            if all_paused and bool(recv_req.preserve_kv_on_eplb):
                # Low-jitter in-place EPLB drain: active long requests stay in
                # running_batch with 100% of their KV cache preserved. The
                # forward fence runs inside _execute_vmm_hotswap()'s preflight
                # try/except so any single-rank CUDA error still participates
                # cleanly in Vote 1 instead of stranding peers.
                in_place_eplb_mode = True
            else:
                return UpdateWeightsFromCacheReqOutput(
                    success=False,
                    message=(
                        "Weights were not swapped because requests are still running "
                        "or queued. Finish them, or pause generation, then retry."
                    ),
                    op_id=recv_req.op_id or "",
                )
        if self._vmm_weights_suspended:
            return UpdateWeightsFromCacheReqOutput(
                success=False,
                message=(
                    "Weights are currently suspended via release_memory_occupation; "
                    "call resume_memory_occupation to remap them."
                ),
                op_id=recv_req.op_id or "",
            )
        runners = self._select_runners(recv_req.selector)
        op_id = recv_req.op_id or "vmm_hotswap"
        with self._observe_weight_load("weight_cache"):
            result = self._execute_vmm_hotswap(
                runners=runners,
                target_version=recv_req.target_version,
                target_versions_map=recv_req.target_versions,
                op_id=op_id,
                allow_delta=recv_req.allow_delta,
                kv_cache_available=(GPU_MEMORY_TYPE_KV_CACHE not in self.offload_tags),
                preserve_kv_on_eplb=bool(recv_req.preserve_kv_on_eplb),
                require_eplb_only=in_place_eplb_mode,
                fence_launched_forward=in_place_eplb_mode,
            )
        return UpdateWeightsFromCacheReqOutput(
            success=result.success,
            message=result.message,
            op_id=result.op_id,
            recaptured_graphs=result.recaptured_graphs,
        )

    def _resume_kv_cache_region(self, *, keep_offload_tag: bool = False) -> None:
        locally_resumed = getattr(self, "_locally_resumed_tags", None)
        if locally_resumed is None:
            locally_resumed = set()
            self._locally_resumed_tags = locally_resumed
        if GPU_MEMORY_TYPE_KV_CACHE not in locally_resumed:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_KV_CACHE)
            locally_resumed.add(GPU_MEMORY_TYPE_KV_CACHE)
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
        if not keep_offload_tag:
            self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
            locally_resumed.discard(GPU_MEMORY_TYPE_KV_CACHE)
        if getattr(self, "_kv_flush_needed", False):
            if not self.flush_cache(pp_all_idle=True):
                raise RuntimeError("KV cache flush refused during resume")
            self._kv_flush_needed = False

    def resume_memory_occupation(self, recv_req: ResumeMemoryOccupationReqInput):
        # Enforce static topology gates BEFORE any collective or memory op,
        # and keep strict FIFO ordering with any queued release/hotswap.
        if self._is_pp_weight_cache_client():
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            if self._should_defer_pp_vmm_control():
                self._pending_pp_vmm_reqs.append(("resume", recv_req))
                return None
        if self._all_runners_vmm_hotswap(self._select_runners()):
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            if self.has_pending_dp_vmm_control or self._should_defer_dp_vmm_control():
                self._pending_dp_vmm_reqs.append(("resume", recv_req))
                return None
        return self._resume_memory_occupation_impl(recv_req)

    def _resume_memory_occupation_impl(self, recv_req: ResumeMemoryOccupationReqInput):
        local_is_vmm = self._all_runners_vmm_hotswap(self._select_runners())
        pp_world_mode = (
            self._use_world_group_for_vmm_control() and self._is_pp_weight_cache_client()
        )
        use_vmm_group = local_is_vmm or pp_world_mode
        if use_vmm_group:
            topo_err = self._vmm_static_topology_rejection()
            if topo_err is not None:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=topo_err
                )
            ident_err = self._vote_dp_vmm_identity("resume", recv_req)
            if ident_err is not None:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=ident_err
                )

        req_tags = recv_req.tags
        if req_tags is None or len(req_tags) == 0:
            req_tags = GPU_MEMORY_ALL_TYPES
        req_tags_set = set(req_tags)

        # Only released tags; each is cleared once its own resume succeeds.
        tags = self.offload_tags.intersection(req_tags_set)

        # For Mode A VMM wake or standalone KV/CUDA-Graph resume on VMM runners,
        # keep offload_tags rank-uniform until ALL ranks succeed and track
        # _locally_resumed_tags so retries never double-resume an already active
        # torch_memory_saver allocation AND never diverge on Gloo vs NCCL.
        locally_resumed = getattr(self, "_locally_resumed_tags", None)
        if locally_resumed is None:
            locally_resumed = set()
            self._locally_resumed_tags = locally_resumed

        kv_resumed_early = False
        if GPU_MEMORY_TYPE_WEIGHTS in req_tags_set and self._vmm_weights_suspended:
            pre_wake_err: Optional[str] = None
            resumed_cg_now = False
            resumed_kv_now = False
            try:
                if (
                    GPU_MEMORY_TYPE_CUDA_GRAPH in tags
                    and GPU_MEMORY_TYPE_CUDA_GRAPH not in locally_resumed
                ):
                    self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
                    locally_resumed.add(GPU_MEMORY_TYPE_CUDA_GRAPH)
                    resumed_cg_now = True
                if GPU_MEMORY_TYPE_KV_CACHE in tags:
                    self._resume_kv_cache_region(keep_offload_tag=True)
                    resumed_kv_now = True
                    kv_resumed_early = True
            except BaseException as exc:
                pre_wake_err = f"Pre-VMM-wake memory resume failed: {exc}"
            gathered_pre_errs = self._vmm_all_gather_object(pre_wake_err)
            errs = list(dict.fromkeys(e for e in gathered_pre_errs if e is not None))
            if errs:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=" | ".join(errs)
                )
            if resumed_cg_now or GPU_MEMORY_TYPE_CUDA_GRAPH in (tags & locally_resumed):
                self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
                locally_resumed.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
            if resumed_kv_now or GPU_MEMORY_TYPE_KV_CACHE in (tags & locally_resumed):
                self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
                locally_resumed.discard(GPU_MEMORY_TYPE_KV_CACHE)
        elif use_vmm_group and (
            GPU_MEMORY_TYPE_CUDA_GRAPH in req_tags_set
            or GPU_MEMORY_TYPE_KV_CACHE in req_tags_set
        ):
            standalone_err: Optional[str] = None
            try:
                if (
                    GPU_MEMORY_TYPE_CUDA_GRAPH in tags
                    and GPU_MEMORY_TYPE_CUDA_GRAPH not in locally_resumed
                ):
                    self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
                    locally_resumed.add(GPU_MEMORY_TYPE_CUDA_GRAPH)
                if GPU_MEMORY_TYPE_KV_CACHE in tags:
                    self._resume_kv_cache_region(keep_offload_tag=True)
                    kv_resumed_early = True
            except BaseException as exc:
                standalone_err = f"Memory resume failed: {exc}"
            gathered_errs = self._vmm_all_gather_object(standalone_err)
            errs = list(dict.fromkeys(e for e in gathered_errs if e is not None))
            if errs:
                return ResumeMemoryOccupationReqOutput(
                    success=False, message=" | ".join(errs)
                )
            if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
                self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
                locally_resumed.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)
            if GPU_MEMORY_TYPE_KV_CACHE in tags:
                self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
                locally_resumed.discard(GPU_MEMORY_TYPE_KV_CACHE)
        elif GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            if self._vmm_weights_suspended:
                runners = self._select_runners()
                result = self._execute_vmm_hotswap(
                    runners=runners,
                    target_version=recv_req.weight_version,
                    target_versions_map=recv_req.weight_versions,
                    op_id=f"resume:{recv_req.weight_version or 'latest'}",
                    allow_delta=False,
                    kv_cache_available=(GPU_MEMORY_TYPE_KV_CACHE not in self.offload_tags),
                )
                if not result.success:
                    return ResumeMemoryOccupationReqOutput(
                        success=False, message=result.message
                    )
                self._vmm_weights_suspended = False
            else:
                self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_WEIGHTS)
                control_request_barrier()
                _import_static_state(
                    self.tp_worker.model_runner.model,
                    self.stashed_model_static_state,
                )
                del self.stashed_model_static_state
            self.offload_tags.discard(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_KV_CACHE in tags and not kv_resumed_early:
            self._resume_kv_cache_region()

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
        if (reason := self.serving_block_reason()) is not None:
            raise RuntimeError(reason)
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
        if (reason := self.serving_block_reason()) is not None:
            raise RuntimeError(reason)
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
