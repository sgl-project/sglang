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
from sglang.srt.managers.mm_schedule import drop_held_video_tails
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.mem_cache.kv_cache_host_backup import KVCacheHostBackup
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    unwrap_local_serialized_tensors,
)
from sglang.srt.model_executor.runner_utils.pool import (
    sync_graph_pool_reader_events,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

# Host memory that must stay free for a KV cache backup, as a multiple of the
# KV cache size. The backup is pinned while other processes may grow too.
KV_CACHE_BACKUP_HOST_HEADROOM = 1.2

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
    # Whether the last release kept the prefix cache with its KV cache, and
    # the slots the allocator had free then; the resume compares them.
    kv_cache_backup_kept: bool = False
    kv_cache_free_slots: Optional[int] = None
    kv_cache_host_backup: Any = field(default_factory=KVCacheHostBackup)
    # replicated on every TP rank, so a rejected call returns on all ranks before any barrier
    _session: Optional[_WeightUpdateSession] = None
    _plugin_state: Dict[str, Any] = field(default_factory=dict)
    _warned_kv_cache_backup_unsupported: bool = False
    # Whether this updater holds the scheduler's batches back because it
    # released GPU memory; `pause_state` counts the holds, so a release and a
    # pause request do not unpause each other.
    _holds_batches_for_release: bool = False
    tp_cpu_group: Any = field(init=False)

    def _kv_cache_cpu_backup_enabled(self) -> bool:
        scheduler = self.scheduler
        return scheduler is not None and getattr(
            scheduler.server_args, "enable_kv_cache_cpu_backup", False
        )

    def _kv_cache_backup_refusal(self) -> str:
        """Why the backup must be skipped here; empty when it may run.

        A draft model keeps a second KV cache under the same tag and a PD
        instance holds slots for transfers in flight; the backup keeps the
        prefix cache, which must not survive on those servers, so they flush
        it as before.
        """
        if self.draft_worker is not None:
            return (
                "speculative decoding keeps a draft KV cache the backup does not cover"
            )
        if self.scheduler.disaggregation_mode != DisaggregationMode.NULL:
            return "a PD instance holds KV slots for transfers in flight"
        return ""

    def warn_kv_cache_backup_host_memory(self) -> None:
        """Warn at startup when the KV cache backup will not fit in host memory.

        The pause checks the same headroom again, because other processes may
        have taken the memory by then; this only reports a deployment that
        cannot work before anyone waits on it.
        """
        if not self._kv_cache_cpu_backup_enabled():
            return
        shortage = self._kv_cache_backup_host_memory_shortage()
        if shortage:
            logger.warning(
                "The KV cache backup is enabled, but %s. The next pause will "
                "flush the prefix cache instead of restoring it.",
                shortage,
            )

    def _kv_cache_copies_one_at_a_time(self) -> bool:
        """Whether the ranks copy the KV cache one rank at a time.

        Device-to-host copies running at the same time from the ranks of one
        host starve each other on some platforms, 4 GB/s per rank against
        36 GB/s alone, while on others each rank has its own copy engine and
        taking turns only makes the pause longer. ``auto`` measures both.

        The turns span the ranks that run a control request together, which is
        the TP group unless control is broadcast per DP shard; ranks of other
        shards copy at the same time, so the order only serializes within a
        shard there.
        """
        if self.kv_cache_host_backup.serial_copy is None:
            self.kv_cache_host_backup.serial_copy = self._measure_kv_cache_copy_order()
        # A measurement that could not be made leaves the ranks together, the
        # order that needs the fewest barriers, rather than guessing.
        return self.kv_cache_host_backup.serial_copy is True

    def _measure_kv_cache_copy_order(self) -> Optional[bool]:
        """Which order copies faster, or None when it could not be measured."""
        mode = getattr(
            getattr(self.scheduler, "server_args", None),
            "kv_cache_backup_copy_mode",
            "auto",
        )
        if mode != "auto":
            return mode == "serial"
        parallel = get_parallel()
        if parallel.tp_size == 1:
            return False
        together = self._time_kv_cache_copy(one_at_a_time=False)
        separately = self._time_kv_cache_copy(one_at_a_time=True)
        if together is None or separately is None:
            logger.warning(
                "The KV cache copy order could not be measured; the ranks copy "
                "together."
            )
            return None
        serial = separately < together * 0.8
        logger.info(
            "The ranks copy the KV cache %s: %.3f s together, %.3f s one at a time.",
            "one at a time" if serial else "together",
            together,
            separately,
        )
        return serial

    def _time_kv_cache_copy(self, one_at_a_time: bool) -> Optional[float]:
        """Seconds the slowest rank spends copying a probe of its own cache,
        or None when a rank had nothing to copy or could not copy it.

        Every rank runs the same barriers and the same gather whatever it has
        to copy: a rank that returns early would leave its peers waiting in
        them for good.
        """
        parallel = get_parallel()
        elapsed = 0.0
        valid = True
        for rank in range(parallel.tp_size if one_at_a_time else 1):
            if rank == parallel.tp_rank or not one_at_a_time:
                start = time.perf_counter()
                try:
                    valid = self.kv_cache_host_backup.probe()
                except Exception as error:
                    logger.error(
                        "Timing the KV cache copy failed (%r).", error, exc_info=True
                    )
                    valid = False
                elapsed = time.perf_counter() - start
            control_request_barrier()
        slowest = max(control_request_all_gather_object(elapsed))
        if not all(control_request_all_gather_object(valid)):
            return None
        return slowest

    def _kv_cache_backup_host_memory_shortage(self) -> str:
        """Why this rank cannot pin its KV cache backup; empty when it can.

        Pausing the KV cache copies it into memory pinned with cudaMallocHost,
        and torch_memory_saver exits the process when that allocation fails.
        """
        from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

        gb = 1024**3
        required_bytes = int(
            self.tp_worker.model_runner.token_to_kv_pool.mem_usage * gb
        )
        if required_bytes <= 0:
            return ""
        # The buffer of an earlier pause is already paid for: the next pause
        # takes no host memory, so it must not be refused for the memory the
        # first one pinned.
        if self.kv_cache_host_backup.pinned_bytes() >= required_bytes:
            return ""
        try:
            available_bytes = host_memory_headroom_bytes()
        except (OSError, RuntimeError):
            # Unknown headroom: let the pause try.
            return ""
        if available_bytes >= required_bytes * KV_CACHE_BACKUP_HOST_HEADROOM:
            return ""
        return (
            f"backing up the KV cache takes {required_bytes / gb:.1f} GB of pinned "
            f"host memory, or {required_bytes * KV_CACHE_BACKUP_HOST_HEADROOM / gb:.1f} "
            f"GB with headroom, but only {available_bytes / gb:.1f} GB is available"
        )

    def _discard_kv_cache_backup(self, reason: str, error: BaseException) -> None:
        logger.error(
            "%s (%r); the prefix cache is flushed instead.",
            reason,
            error,
            exc_info=True,
        )
        try:
            self.kv_cache_host_backup.discard()
        except Exception as discard_error:
            logger.error("Dropping the KV cache backup failed (%r).", discard_error)

    def _kv_cache_free_slots(self) -> Optional[int]:
        """The slots the allocator has free, or None when it cannot tell."""
        allocator = getattr(self.scheduler, "token_to_kv_pool_allocator", None)
        available_size = getattr(allocator, "available_size", None)
        return None if available_size is None else int(available_size())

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

    def _hold_batches_while_released(self) -> None:
        """Keep new batches off the released allocations until they are mapped
        again. A request that arrives while the release runs would otherwise be
        scheduled as soon as the release returns, and fault on the unmapped
        memory: the release takes seconds when it backs the KV cache up.
        """
        scheduler = self.scheduler
        if scheduler is None or self._holds_batches_for_release:
            return
        self._holds_batches_for_release = True
        scheduler.pause_state.hold()

    def _let_held_batches_go(self) -> None:
        if not self._holds_batches_for_release:
            return
        self._holds_batches_for_release = False
        self.scheduler.pause_state.unhold()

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
        message = "Success"

        if GPU_MEMORY_TYPE_KV_CACHE in tags:
            enabled = self._kv_cache_cpu_backup_enabled()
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
            refusal = self._kv_cache_backup_refusal() if enabled else ""
            if enabled:
                # A rank that refuses alone would skip the barriers below and
                # leave its peers in them, so the ranks agree on the verdict.
                refusal = next(
                    (
                        answer
                        for answer in control_request_all_gather_object(refusal)
                        if answer
                    ),
                    "",
                )
            if enabled and refusal and not self._warned_kv_cache_backup_unsupported:
                self._warned_kv_cache_backup_unsupported = True
                logger.warning(
                    "The KV cache is not backed up because %s; the prefix cache "
                    "is flushed instead.",
                    refusal,
                )
            if enabled and refusal:
                message = (
                    f"The KV cache was not backed up because {refusal}; the "
                    "prefix cache was flushed."
                )
            kept = False
            shortage = ""
            if enabled and not refusal:
                # The headroom check cannot see what the other ranks of this
                # host are about to pin, so it is a warning rather than a
                # gate: the release goes on without the backup, as it does when
                # the pinning itself fails, instead of leaving the memory
                # released and the trainer waiting for it.
                shortage = self._kv_cache_backup_host_memory_shortage()
                # Every rank runs this gather, so one rank's verdict holds on
                # all of them and they take the same path below.
                shortage = next(
                    (
                        answer
                        for answer in control_request_all_gather_object(shortage)
                        if answer
                    ),
                    "",
                )
                if shortage:
                    logger.warning(
                        "The KV cache is not backed up because %s; the prefix "
                        "cache is flushed instead.",
                        shortage,
                    )
                    message = (
                        f"The KV cache was not backed up because {shortage}; "
                        "the prefix cache was flushed."
                    )
            if enabled and not refusal and not shortage:
                # One pinned buffer for the whole cache: torch_memory_saver's
                # per-allocation backup spends most of the pause pinning it.
                pool = self.tp_worker.model_runner.token_to_kv_pool
                try:
                    # Pinning is host work, so the ranks do it together.
                    saved = self.kv_cache_host_backup.reserve(pool)
                except Exception as error:
                    # Nothing was paused yet, so the release goes on without
                    # the backup.
                    logger.error(
                        "Pinning the KV cache backup failed (%r); the prefix "
                        "cache is flushed instead.",
                        error,
                        exc_info=True,
                    )
                    saved = False
                # A rank that could not pin makes the others skip its copy:
                # they agree here, before anyone spends the bandwidth. The
                # gather runs whatever this rank pinned: a rank that skipped it
                # would leave its peers waiting in it for good.
                saved = all(control_request_all_gather_object(saved)) and saved
                # The ranks may take turns copying: see
                # _kv_cache_copies_one_at_a_time.
                parallel = get_parallel()
                try:
                    # Nothing to copy, so nothing to measure either: a probe
                    # on a pool that cannot be backed up only costs barriers.
                    one_at_a_time = saved and self._kv_cache_copies_one_at_a_time()
                except Exception as error:
                    logger.error(
                        "Choosing the KV cache copy order failed (%r); the "
                        "ranks copy together.",
                        error,
                        exc_info=True,
                    )
                    one_at_a_time = False
                for rank in range(parallel.tp_size if one_at_a_time else 1):
                    if (rank == parallel.tp_rank or not one_at_a_time) and saved:
                        try:
                            saved = self.kv_cache_host_backup.save(pool)
                        except Exception as error:
                            saved = False
                            # Still reach this turn's barrier: the other ranks
                            # wait in it for their own turn.
                            self._discard_kv_cache_backup(
                                "Copying the KV cache to its backup failed", error
                            )
                    control_request_barrier()
                # A rank that kept its tree while a peer flushed would match a
                # prefix the peer recomputes, so the ranks agree here as well.
                every_rank = all(control_request_all_gather_object(saved))
                saved = saved and every_rank
                if saved:
                    # The tree, the allocators and the requests' prefix indices
                    # stay as they are: the resume puts the KV of their slots
                    # back byte for byte, so they keep referring to valid
                    # cache whatever the tree cache is. Only the slots the
                    # allocator has free are remembered, to tell at the resume
                    # whether anything gave out or took slots meanwhile.
                    kept = True
                    self.kv_cache_free_slots = self._kv_cache_free_slots()
                else:
                    logger.warning(
                        "The KV cache cannot be backed up on every rank; "
                        "release_memory_occupation flushes the prefix cache instead."
                    )
                    message = (
                        "The KV cache was not backed up; the prefix cache was "
                        "flushed. See the scheduler log for the reason."
                    )
            self._hold_batches_while_released()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
            self.kv_cache_backup_kept = kept
            if not kept:
                # A release that skipped the backup, for want of host memory
                # say, leaves the copy of an earlier one behind: drop it, so
                # the resume does not spend a copy putting it back for a tree
                # it flushes anyway.
                try:
                    self.kv_cache_host_backup.discard()
                except Exception as error:
                    logger.error("Dropping the KV cache backup failed (%r).", error)
                # Cannot be refused: its idle gate is the check at the top. A
                # flush that raises anyway must not leave the tree pointing at
                # the paused KV cache, so the failure is logged and the resume
                # flushes again.
                try:
                    self.flush_cache()
                except Exception as error:
                    logger.error(
                        "Flushing the prefix cache while releasing the KV cache "
                        "failed (%r); it is flushed again on resume.",
                        error,
                        exc_info=True,
                    )
            self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            assert_weight_cache_inactive("release_memory_occupation")
            self.stashed_model_static_state = _export_static_state(
                self.tp_worker.model_runner.model
            )
            control_request_barrier()
            self._hold_batches_while_released()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            self.offload_tags.add(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            sync_graph_pool_reader_events()
            self._hold_batches_while_released()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.add(GPU_MEMORY_TYPE_CUDA_GRAPH)

        torch.get_device_module().synchronize()
        # The verdict leaves on return; every peer that received the request must have released by then.
        control_request_barrier()

        return ReleaseMemoryOccupationReqOutput(success=True, message=message)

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
            # The copies back into the cache contend the same way as the ones
            # out of it, so they keep the order the pause measured.
            parallel = get_parallel()
            one_at_a_time = self.kv_cache_host_backup.serial_copy
            restored = self.kv_cache_backup_kept
            for rank in range(parallel.tp_size if one_at_a_time else 1):
                if restored and (rank == parallel.tp_rank or not one_at_a_time):
                    try:
                        self.kv_cache_host_backup.restore()
                    except Exception as error:
                        # A cache copied back only in part is flushed below;
                        # this turn's barrier is still met so the other ranks
                        # get theirs.
                        self._discard_kv_cache_backup(
                            "Copying the KV cache back from its backup failed", error
                        )
                        restored = False
                control_request_barrier()
            # A rank whose copy failed recomputes what its peers match from
            # their backups, so every rank drops its tree when one could not.
            # The gather runs on every rank, with or without a copy of its own.
            restored = all(control_request_all_gather_object(restored)) and restored
            if restored:
                free_slots = self._kv_cache_free_slots()
                moved = (
                    self.kv_cache_free_slots is not None
                    and free_slots is not None
                    and free_slots != self.kv_cache_free_slots
                )
                # One rank's allocator moving would leave it matching prefixes
                # its peers recompute, so every rank drops the tree when one
                # did. The gather runs on all of them: `restored` came from one.
                moved = any(control_request_all_gather_object(moved))
                if moved:
                    logger.warning(
                        "The allocator had %s free slots before the release and "
                        "%s after the resume; the prefix cache is flushed "
                        "instead of being kept.",
                        self.kv_cache_free_slots,
                        free_slots,
                    )
                restored = not moved
            self.kv_cache_backup_kept = False
            self.kv_cache_free_slots = None
            flushed = True
            if not restored:
                # Released with no backup, or one that could not be put back.
                # A rank whose tree kept its stale prefixes must not answer
                # from them while its peers serve, so the ranks agree here too.
                flushed = self.flush_cache()
                flushed = all(control_request_all_gather_object(flushed)) and flushed
            if getattr(
                getattr(self.scheduler, "server_args", None),
                "kv_cache_backup_release_host_buffer",
                False,
            ):
                try:
                    self.kv_cache_host_backup.release()
                except Exception as error:
                    logger.error(
                        "Freeing the KV cache backup host buffer failed (%r).", error
                    )
            if not flushed:
                # The tree still refers to KV that was not restored. A batch
                # launched now would match those prefixes and read whatever the
                # remapped cache holds, so the batches stay held until another
                # resume flushes the tree.
                logger.error(
                    "Flushing the prefix cache after the resume failed; new "
                    "batches stay paused until the resume is retried."
                )
                return ResumeMemoryOccupationReqOutput(
                    success=False,
                    message="The prefix cache could not be flushed after the "
                    "resume, so it may refer to KV cache that was not restored. "
                    "New batches stay paused; retry /resume_memory_occupation.",
                )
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

        if not self.offload_tags:
            self._let_held_batches_go()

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
