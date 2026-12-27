from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
)
from sglang.srt.runtime_context import engine_stage_tp_sizes, get_parallel
from sglang.srt.utils import MultiprocessingSerializer


def _engine_rank_trainer_lanes(
    stage_widths: Sequence[int], infer_tp_size: int
) -> list[int]:
    """Return the trainer lane supplying each engine rank's full-tensor IPC copy,
    in engine WORLD rank order."""
    if infer_tp_size < 1:
        raise ValueError(f"infer_tp_size must be positive, got {infer_tp_size}")
    if not stage_widths or any(width < 1 for width in stage_widths):
        raise ValueError(
            f"each pipeline stage requires a positive TP width, got {list(stage_widths)}"
        )
    return [lane % infer_tp_size for width in stage_widths for lane in range(width)]


async def update_weights(
    engine: Engine,
    params_batch: list[tuple[str, torch.Tensor]],
    device_mesh_key: str,
    device_mesh: DeviceMesh,
    load_format: Optional[str] = None,
):
    """
    Update weights for the inference engine.
    This function is designed to be stateless, so that the caller process could keep the stateful engine.
    The caller must hold an open weight-update session (engine.begin_weight_update() ...
    engine.end_weight_update()) around one or more calls.
    Example Use Case:
        - Multiple Producer Process will call this function in a SPMD style

    Args:
        engine: The inference engine created by the caller process.
        params_batch: A list of (name, tensor) tuples. We batched the tensors to avoid the overhead of cpu call.
        device_mesh_key: The key of the device mesh. Typically "tp" or "infer_tp"
        device_mesh: The device mesh.
        load_format: The format of the weights.
    """
    infer_tp_size = device_mesh[device_mesh_key].mesh.size()[0]
    infer_tp_rank = device_mesh[device_mesh_key].get_local_rank()
    tp_group = device_mesh[device_mesh_key].get_group()
    tp_rank_zero = device_mesh[device_mesh_key].mesh.tolist()[0]
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

    monkey_patch_torch_reductions()

    stage_widths_box = [
        list(engine_stage_tp_sizes(get_parallel())) if infer_tp_rank == 0 else None
    ]
    dist.broadcast_object_list(stage_widths_box, src=tp_rank_zero, group=tp_group)
    stage_widths = stage_widths_box[0]
    owner_lanes = _engine_rank_trainer_lanes(stage_widths, infer_tp_size)
    local_copies = owner_lanes.count(infer_tp_rank)

    # Each consuming engine rank needs its own independently serialized IPC
    # handle so producer-side CUDA-IPC refcounts drop cleanly after every load.
    named_tensors_batch = []
    for name, tensor in params_batch:
        tensor = _preprocess_tensor_for_update_weights(tensor.detach())
        named_tensors_batch.append(
            (
                name,
                [
                    MultiprocessingSerializer.serialize(tensor)
                    for _ in range(local_copies)
                ],
            )
        )

    if infer_tp_rank == 0:
        gathered_serialized_batches = [None for _ in range(infer_tp_size)]
    else:
        gathered_serialized_batches = None

    dist.gather_object(
        obj=named_tensors_batch,
        object_gather_list=gathered_serialized_batches,
        dst=tp_rank_zero,
        group=tp_group,
    )

    if infer_tp_rank == 0:
        expected_per_lane = [owner_lanes.count(lane) for lane in range(infer_tp_size)]
        logical_tensors = zip(*gathered_serialized_batches, strict=True)

        named_tensors = []
        for tensor_group in logical_tensors:
            name = tensor_group[0][0]
            for lane, (rank_part, expected) in enumerate(
                zip(tensor_group, expected_per_lane, strict=True)
            ):
                if len(rank_part[1]) != expected:
                    raise ValueError(
                        f"{name}: trainer lane {lane} provided {len(rank_part[1])} "
                        f"serialized copies, expected {expected}"
                    )
            per_lane_copies = [iter(rank_part[1]) for rank_part in tensor_group]
            named_tensors.append(
                (
                    name,
                    LocalSerializedTensor(
                        values=[next(per_lane_copies[lane]) for lane in owner_lanes]
                    ),
                )
            )

        update_weights_request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=engine.serialize_tensors_per_rank(
                named_tensors, load_format
            ),
            load_format=load_format,
        )

        return await engine.update_weights_from_tensor(update_weights_request)


def _preprocess_tensor_for_update_weights(tensor: torch.Tensor):
    """
    Preprocess the tensor for update weights.
    Example Use Case:
        - FSDP: we gather tensor by calling full_tensor in _preprocess_tensor_for_update_weights
        - Megatron: we do nothing here, assuming it is gathered when feed into this func

    Args:
        tensor: The tensor to be preprocessed.

    Returns:
        The full tensor if it is a DTensor, otherwise the original tensor.
    """
    if isinstance(tensor, DTensor):
        return tensor.full_tensor()
    return tensor
