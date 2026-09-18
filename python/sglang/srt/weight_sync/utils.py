import logging
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.utils.xpu_tensor_shm import release_unread, staged_xpu_segments

logger = logging.getLogger(__name__)


class _FailedBatch(NamedTuple):
    """Sent through the gather instead of a batch a rank failed to serialize."""

    error: str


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

    pp_size = [get_parallel().pp_size if infer_tp_rank == 0 else None]
    dist.broadcast_object_list(pp_size, src=tp_rank_zero, group=tp_group)
    pp_size = pp_size[0]

    is_root = infer_tp_rank == 0
    # Every rank's payloads reach their readers through the root rank's request,
    # so each payload's reader unlinks it (see utils/xpu_tensor_shm). Until that
    # request is sent they are the trainer's to unlink: a rank whose own
    # serialization fails unlinks what it staged, and the root unlinks
    # everything it gathered if the gather or building the request fails. A
    # no-op off XPU. Every rank then learns whether the root can send, so all of
    # them return or raise together.
    with staged_xpu_segments(producer_owned=False) as staging:
        named_tensors_batch, failure = _serialize_batch(params_batch, pp_size)
        if failure is not None:
            # Still gather, so no other rank is left waiting in the gather until
            # the process group times out, and the root learns of the failure.
            named_tensors_batch = _FailedBatch(
                f"trainer rank {infer_tp_rank}: {failure!r}"
            )

        if not is_root and failure is None:
            # The root holds them from the gather on.
            staging.hand_off()
        gathered_serialized_batches = (
            [None for _ in range(infer_tp_size)] if is_root else None
        )
        try:
            # [
            #   [ (name0, [ipc_tensor0_tp0_pp0, ...]), (name1, [ipc_tensor1_tp0_pp0, ...]) ],
            #   [ (name0, [ipc_tensor0_tp1_pp0, ...]), (name1, [ipc_tensor1_tp1_pp0, ...]) ],
            # ]
            dist.gather_object(
                obj=named_tensors_batch,
                object_gather_list=gathered_serialized_batches,
                dst=tp_rank_zero,
                group=tp_group,
            )
        except BaseException:
            if is_root:
                _release_gathered(gathered_serialized_batches, own_rank=infer_tp_rank)
            raise

        root_error = None
        if is_root:
            try:
                # Its own failure is among the gathered ones, so this names
                # every rank that failed.
                update_weights_request = _update_weights_request(
                    engine,
                    gathered_serialized_batches,
                    pp_size,
                    load_format,
                    own_failure=failure,
                )
            except BaseException as e:
                _release_gathered(gathered_serialized_batches, own_rank=infer_tp_rank)
                root_error = e
        # A healthy rank that returned while the root raised would go on to the
        # next training collective and wait there for the failed ranks.
        outcome = [None if root_error is None else repr(root_error)]
        try:
            dist.broadcast_object_list(outcome, src=tp_rank_zero, group=tp_group)
        except BaseException:
            if is_root and root_error is None:
                _release_gathered(gathered_serialized_batches, own_rank=infer_tp_rank)
            raise
        if root_error is not None:
            raise root_error
        if failure is not None:
            raise failure
        if outcome[0] is not None:
            raise RuntimeError(
                f"The trainer's root rank did not send the update: {outcome[0]}"
            )
        if not is_root:
            return None
        staging.hand_off()

    return await engine.update_weights_from_tensor(update_weights_request)


def _update_weights_request(
    engine: Engine,
    gathered_serialized_batches: list,
    pp_size: int,
    load_format: Optional[str],
    own_failure: Optional[BaseException] = None,
) -> UpdateWeightsFromTensorReqInput:
    failed = [b for b in gathered_serialized_batches if isinstance(b, _FailedBatch)]
    if failed:
        raise RuntimeError(
            "Serializing the weights failed on "
            + "; ".join(batch.error for batch in failed)
        ) from own_failure
    # Use zip(*) to "transpose" the data structure.
    # After transpose, the data structure is like:
    # [
    #   ( (name0, [ipc_tensor0_tp0_pp0, ...]), (name0, [ipc_tensor0_tp1_pp0, ...]) ),
    #   ( (name1, [ipc_tensor1_tp0_pp0, ...]), (name1, [ipc_tensor1_tp1_pp0, ...]) ),
    # ]
    logical_tensors = zip(*gathered_serialized_batches, strict=True)

    named_tensors = [
        # [
        #   (name0, LocalSerializedTensor(values=[ipc_tensor0_tp0_pp0, ipc_tensor0_tp1_pp0,
        #                                         ipc_tensor0_tp0_pp1, ipc_tensor0_tp1_pp1])),
        #   (name1, LocalSerializedTensor(values=[...])),
        # ]
        (
            tensor_group[0][0],
            LocalSerializedTensor(
                values=[
                    rank_part[1][pp_rank]
                    for pp_rank in range(pp_size)
                    for rank_part in tensor_group
                ]
            ),
        )
        for tensor_group in logical_tensors
    ]

    return UpdateWeightsFromTensorReqInput(
        serialized_named_tensors=engine.serialize_tensors_per_rank(
            named_tensors, load_format
        ),
        load_format=load_format,
    )


def _serialize_batch(
    params_batch: list[tuple[str, torch.Tensor]], pp_size: int
) -> tuple[list, Optional[Exception]]:
    """This rank's batch -- each tensor's name with one payload per pipeline
    stage, [(name0, [ipc_tensor0_tp0_pp0, ipc_tensor0_tp0_pp1]), ...] -- and the
    first error, if it failed.

    A DTensor's full_tensor() is a collective over the trainer ranks, so a rank
    whose serialization fails still takes part in it for every later tensor and
    only stops serializing: leaving the loop there, it left the other ranks
    waiting in the next tensor's collective until the process group timed out.
    """
    named_tensors_batch, failure = [], None
    for name, tensor in params_batch:
        try:
            tensor = _preprocess_tensor_for_update_weights(tensor.detach())
        except Exception as e:
            # A collective that failed cannot be joined again: stop here.
            return named_tensors_batch, failure if failure is not None else e
        if failure is not None:
            continue
        try:
            named_tensors_batch.append(
                (
                    name,
                    [
                        MultiprocessingSerializer.serialize(tensor)
                        for _ in range(pp_size)
                    ],
                )
            )
        except Exception as e:
            failure = e
    return named_tensors_batch, failure


def _release_gathered(gathered_serialized_batches, own_rank: int) -> None:
    """Release the other ranks' payloads the root gathered, which no reader
    will see now; its own staging is its block's to unlink. Best effort."""
    for rank, batch in enumerate(gathered_serialized_batches or ()):
        if rank == own_rank or not isinstance(batch, list):
            continue  # its own, one not received, or a failed rank's marker
        for entry in batch:
            try:
                _, copies = entry
                for payload in copies:
                    release_unread(payload)
            except Exception:
                logger.warning(
                    "Skipping a malformed entry while releasing gathered payloads",
                    exc_info=True,
                )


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
