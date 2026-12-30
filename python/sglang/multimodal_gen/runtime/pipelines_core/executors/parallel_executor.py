# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from typing import Any, Callable, List

import torch

from sglang.multimodal_gen.runtime.disaggregation.transport.request import local_types
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_cfg_group,
    get_cfg_sequence_parallel_group,
    get_classifier_free_guidance_rank,
    get_world_group,
    get_world_rank,
    use_sequence_parallel_group,
)
from sglang.multimodal_gen.runtime.distributed.utils import broadcast_pyobj
from sglang.multimodal_gen.runtime.managers.request_cancel import raise_if_cancelled
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.pipelines_core import Req
from sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor import (
    PipelineExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.device_errors import (
    DiffusionRuntimeError,
    is_out_of_memory_error,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _move_value_to_local_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        if value.device.type == "cpu":
            return value
        return value.to(device=device)
    if isinstance(value, torch.Generator):
        if value.device.type == "cpu":
            return value
        # Keep the sender's position in the random stream, not just its seed.
        generator = torch.Generator(device=device)
        generator.set_state(value.get_state())
        return generator
    if isinstance(value, list):
        return [_move_value_to_local_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value_to_local_device(item, device) for item in value)
    if isinstance(value, dict):
        return {
            key: _move_value_to_local_device(item, device)
            for key, item in value.items()
        }
    return value


def _relocate_batch_to_local_device(batch: Req) -> Req:
    """Move a broadcast batch's device tensors and generators to this rank's device.

    Unpickling restores them on the sender's device index.
    """
    device = get_local_torch_device()
    for field_name in batch.__dataclass_fields__:
        value = getattr(batch, field_name)
        setattr(batch, field_name, _move_value_to_local_device(value, device))
    return batch


def _capture_local_sessions(batch: Any):
    if isinstance(batch, Req):
        return batch.session
    if isinstance(batch, list):
        return [item.session if isinstance(item, Req) else None for item in batch]
    return None


def _detach_local_sessions(batch: Any):
    sessions = _capture_local_sessions(batch)
    if isinstance(batch, Req):
        batch.session = None
    elif isinstance(batch, list):
        for item in batch:
            if isinstance(item, Req):
                item.session = None
    return sessions


def _restore_local_sessions(batch: Any, sessions: Any) -> None:
    if isinstance(batch, Req):
        batch.session = sessions
    elif isinstance(batch, list) and isinstance(sessions, list):
        for item, session in zip(batch, sessions):
            if isinstance(item, Req):
                item.session = session


def _pack_rank0_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, RequestCancelledError):
        return {"kind": "cancelled", "request_ids": list(exc.request_ids)}
    if is_out_of_memory_error(exc):
        return {"kind": "oom", "message": str(exc)}
    if isinstance(exc, DiffusionRuntimeError):
        return {"kind": "runtime", "message": str(exc)}
    return {"kind": "error", "type": type(exc).__name__, "message": str(exc)}


def _raise_rank0_error(info: Any) -> None:
    if isinstance(info, dict):
        kind = info.get("kind")
        msg = info.get("message", "")
        if kind == "cancelled":
            raise RequestCancelledError(list(info.get("request_ids") or ()))
        if kind == "oom":
            raise torch.OutOfMemoryError(f"Error on rank 0: {msg}")
        if kind == "runtime":
            raise DiffusionRuntimeError(f"Error on rank 0: {msg}")
        err_type = info.get("type")
        if err_type:
            raise RuntimeError(f"Error on rank 0 ({err_type}): {msg}")
        raise RuntimeError(f"Error on rank 0: {msg}")
    raise RuntimeError(f"Error on rank 0: {info}")


class ParallelExecutor(PipelineExecutor):
    """
    The correctness of the execution relies on the parallelism_type declared by stages

    """

    def _execute_stages(
        self,
        stages: List[PipelineStage],
        batch: Any,
        server_args: ServerArgs,
        run_stage: Callable[[PipelineStage, Any], Any],
    ) -> Any:
        """Execute stages while respecting their declared parallelism type."""
        run_stage = self.stage_runner(server_args, run_stage)

        if server_args.enable_cfg_parallel:
            rank = get_classifier_free_guidance_rank()
        else:
            rank = get_world_rank()
        cfg_group = get_cfg_group()
        group = get_world_group()

        use_nvtx = self._should_use_stage_nvtx(batch, server_args)
        # Keep the input requests for cancellation and the broadcast schema.
        # A terminal stage can replace the batch with an OutputBatch on rank 0.
        requests = batch if isinstance(batch, list) else [batch]

        with self._component_residency_request(stages, batch, server_args):
            # TODO: decide when to gather on main when CFG_PARALLEL -> MAIN_RANK_ONLY
            for stage_index, stage in enumerate(stages):
                # all ranks must check before entering rank-selective stage branches
                raise_if_cancelled(requests)
                paradigm = stage.parallelism_type_for(batch)

                if paradigm == StageParallelismType.MAIN_RANK_ONLY:
                    if rank == 0:
                        # Only main rank executes, others just wait
                        batch = self._run_stage_with_executor_hooks(
                            stage,
                            stage_index,
                            batch,
                            server_args,
                            run_stage,
                            use_nvtx,
                        )
                    torch.distributed.barrier()

                elif paradigm == StageParallelismType.CFG_PARALLEL:
                    local_batch = batch
                    local_sessions = _capture_local_sessions(batch)
                    local_batch_fields = stage.cfg_parallel_local_batch_fields(
                        batch, server_args
                    )
                    # filter local batch fields and live realtime sessions from batch
                    if rank == 0:
                        local_field_values = (
                            {name: getattr(batch, name) for name in local_batch_fields}
                            if local_batch_fields
                            else {}
                        )
                        for name in local_batch_fields:
                            setattr(batch, name, None)
                        rank0_sessions = _detach_local_sessions(batch)
                    else:
                        local_field_values = {}
                        rank0_sessions = None

                    obj_list = [batch] if rank == 0 else []
                    try:
                        # `dist.broadcast(src=...)` expects a global rank for process groups.
                        broadcasted_list = broadcast_pyobj(
                            obj_list,
                            rank=get_world_rank(),
                            types=local_types(type(requests[0].sampling_params)),
                            dist_group=cfg_group.cpu_group,
                            src=cfg_group.ranks[0],
                        )
                    finally:
                        if rank == 0:
                            # resume live session and local batch fields on rank 0
                            _restore_local_sessions(batch, rank0_sessions)
                            for name, value in local_field_values.items():
                                setattr(batch, name, value)
                    if rank != 0:
                        batch = broadcasted_list[0]
                        _restore_local_sessions(batch, local_sessions)
                        for name in local_batch_fields:
                            setattr(batch, name, getattr(local_batch, name))
                    batch = self._run_stage_with_executor_hooks(
                        stage,
                        stage_index,
                        batch,
                        server_args,
                        run_stage,
                        use_nvtx,
                    )

                    torch.distributed.barrier()

                elif paradigm == StageParallelismType.REPLICATED:
                    batch = self._run_stage_with_executor_hooks(
                        stage,
                        stage_index,
                        batch,
                        server_args,
                        run_stage,
                        use_nvtx,
                    )
                elif paradigm == StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS:
                    cfg_sp_group = get_cfg_sequence_parallel_group()
                    if cfg_sp_group is None:
                        raise RuntimeError(
                            "SEQUENCE_PARALLEL_OVER_CFG_RANKS requires CFG "
                            "parallelism to be initialized"
                        )
                    with use_sequence_parallel_group(cfg_sp_group):
                        batch = self._run_stage_with_executor_hooks(
                            stage,
                            stage_index,
                            batch,
                            server_args,
                            run_stage,
                            use_nvtx,
                        )
                elif paradigm == StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS:
                    local_sessions = _capture_local_sessions(batch)
                    obj_list = []
                    if rank == 0:
                        # Only main rank executes, others just wait
                        try:
                            batch = self._run_stage_with_executor_hooks(
                                stage,
                                stage_index,
                                batch,
                                server_args,
                                run_stage,
                                use_nvtx,
                            )
                            obj_list = [True, batch]
                        except Exception as e:
                            obj_list = [False, _pack_rank0_error(e)]

                    # Keep live RealtimeSession objects local to each worker rank.
                    rank0_sessions = (
                        _detach_local_sessions(batch) if rank == 0 else None
                    )
                    try:
                        # Send batch to other ranks
                        broadcasted_list = broadcast_pyobj(
                            obj_list,
                            rank=rank,
                            dist_group=group.cpu_group,
                            src=0,
                            types=local_types(type(requests[0].sampling_params)),
                        )
                    finally:
                        if rank == 0:
                            _restore_local_sessions(batch, rank0_sessions)
                    success, broadcasted_batch = broadcasted_list

                    if not success:
                        _raise_rank0_error(broadcasted_batch)

                    if rank != 0:
                        batch = broadcasted_batch
                        if stage.relocate_broadcast_batch:
                            batch = _relocate_batch_to_local_device(batch)
                        _restore_local_sessions(batch, local_sessions)

                    torch.distributed.barrier()
                # every rank is back here, whichever ranks ran the stage
                self._check_peer_waits(stage)
            raise_if_cancelled(requests)
        return batch

    def execute(
        self,
        stages: List[PipelineStage],
        batch: Req,
        server_args: ServerArgs,
    ) -> OutputBatch:
        return self._execute_stages(
            stages,
            batch,
            server_args,
            lambda stage, current: stage(current, server_args),
        )

    def execute_group(
        self,
        stages: List[PipelineStage],
        batches: list[Req],
        server_args: ServerArgs,
    ):
        return self._execute_stages(
            stages,
            batches,
            server_args,
            lambda stage, current: stage.run_grouped_requests(current, server_args),
        )
