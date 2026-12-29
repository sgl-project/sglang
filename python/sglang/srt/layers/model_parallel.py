"""
Common utilities for torch model parallelism.
"""

import logging
from typing import TYPE_CHECKING, Optional, Sequence

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

logger = logging.getLogger(__name__)

_DTENSOR_READY = False


def _ensure_dtensor():
    global _DTENSOR_READY, dt, ColwiseParallel, RowwiseParallel, parallelize_module
    global ColwiseParallelSharded, RowwiseParallelMaybeWait
    if _DTENSOR_READY:
        return
    try:
        import torch.distributed.tensor as _dt
    except ImportError:
        import torch.distributed._tensor as _dt
    from torch.distributed.tensor.parallel import ColwiseParallel as _ColwiseParallel
    from torch.distributed.tensor.parallel import RowwiseParallel as _RowwiseParallel
    from torch.distributed.tensor.parallel import (
        parallelize_module as _parallelize_module,
    )

    dt = _dt
    ColwiseParallel = _ColwiseParallel
    RowwiseParallel = _RowwiseParallel
    parallelize_module = _parallelize_module

    class _ColwiseParallelSharded(_ColwiseParallel):
        def _partition_linear_fn(self, name, module, device_mesh):
            for name, param in module.named_parameters():
                dtensor = dt.DTensor.from_local(param, device_mesh, [dt.Shard(0)])
                dist_param = torch.nn.Parameter(dtensor, requires_grad=False)
                module.register_parameter(name, dist_param)

    class _RowwiseParallelMaybeWait(_RowwiseParallel):
        def _partition_linear_fn(self, name, module, device_mesh):
            module.register_parameter(
                "weight",
                nn.Parameter(_shard_tensor(module.weight, device_mesh, [dt.Shard(1)])),
            )
            if module.bias is not None:
                module.register_parameter(
                    "bias",
                    nn.Parameter(
                        dt.distribute_tensor(module.bias, device_mesh, [dt.Replicate()])
                    ),
                )

        @staticmethod
        def _prepare_output_fn(
            output_layouts, use_local_output, mod, outputs, device_mesh
        ):
            outputs = super(
                _RowwiseParallelMaybeWait, _RowwiseParallelMaybeWait
            )._prepare_output_fn(
                output_layouts, use_local_output, mod, outputs, device_mesh
            )
            return torch.distributed._functional_collectives.wait_tensor(outputs)

    ColwiseParallelSharded = _ColwiseParallelSharded
    RowwiseParallelMaybeWait = _RowwiseParallelMaybeWait
    _DTENSOR_READY = True


def __getattr__(name: str):
    if name in (
        "dt",
        "ColwiseParallel",
        "RowwiseParallel",
        "parallelize_module",
        "ColwiseParallelSharded",
        "RowwiseParallelMaybeWait",
    ):
        _ensure_dtensor()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _shard_tensor(
    full_tensor: torch.Tensor,
    device_mesh: "DeviceMesh",
    placements: Sequence["dt.Shard"],
) -> "dt.DTensor":
    """
    Locally shards a full tensor based on indicated sharding arrangement, and
    returns a DTensor containing the local shard.

    .. warning:: This is a private API that is subject to change. It skips the
        communication otherwise required by `distribute_tensor`. It is only
        applicable to cases where all ranks have the same `full_tensor`. For
        example, in distributed inference all ranks load from the same
        checkpoint. This API will not check for data equality between ranks, it
        is thus user's responsibility to ensure the `full_tensor` is the same
        across ranks.

    Args:
        full_tensor (torch.Tensor): the full tensor to be sharded.
        device_mesh (:class:`DeviceMesh`): DeviceMesh to place the
            DTensor.  Must have same dimension as the number of placements.
        placements (Sequence[:class:`Shard`]): the placements that
            describes how to place the local tensor on DeviceMesh.

    Returns:
        A :class:`DTensor` object with the shard as its local tensor.

    Examples:
        >>> # xdoctest: +SKIP("need world_size and rank")
        >>> device_mesh = dist.init_device_mesh("cuda", (world_size,))
        >>> full_tensor = torch.arange(world_size, device=f"cuda:{rank}")
        >>> dtensor = _shard_tensor(full_tensor, device_mesh, [Shard(1)])
    """
    _ensure_dtensor()
    shape, offset = dt._utils.compute_local_shape_and_global_offset(
        full_tensor.shape, device_mesh, placements
    )
    slices = [
        slice(cur_offset, cur_offset + cur_shape)
        for cur_shape, cur_offset in zip(shape, offset)
    ]
    local_tensor = full_tensor[slices]
    return dt.DTensor.from_local(local_tensor, device_mesh, placements)


def tensor_parallel(
    module: torch.nn.Module,
    device_mesh: Optional["DeviceMesh"] = None,
):
    """
    Tensor parallelize the model across the given device mesh.
    Args:
        module (`torch.nn.Module`):
            The module to tensor parallelize.
        device_mesh (`torch.distributed.DeviceMesh`):
            The device mesh to use for tensor parallelism.
    """

    # Tensor parallelize a nn.Module based on the `_tp_plan` attribute of the module.
    # No op if `_tp_plan` attribute does not exist under the module.
    # This is a helper function to be used with `model.apply` to recursively
    # parallelize a model.
    _ensure_dtensor()

    def tplize(mod: torch.nn.Module) -> None:
        tp_plan = getattr(mod, "_tp_plan", None)
        if tp_plan is None:
            return
        for child_name, tp_style in tp_plan.items():
            submod = mod.get_submodule(child_name)
            if tp_style == "Colwise":
                parallelize_module(submod, device_mesh, ColwiseParallel())
            elif tp_style == "Rowwise":
                parallelize_module(submod, device_mesh, RowwiseParallelMaybeWait())
            elif tp_style == "Colwise_Sharded":
                parallelize_module(submod, device_mesh, ColwiseParallelSharded())
            else:
                raise ValueError(f"Unknown TP style {tp_style}")

    # `apply` is a native method of `nn.Module` that recursively applies a
    # function to every submodule.
    module.apply(tplize)


def apply_torch_tp(
    *,
    model: nn.Module,
    device: str,
    tp_size: int,
):
    logger.info(f"Enabling torch tensor parallelism on {tp_size} devices.")
    device_mesh = torch.distributed.init_device_mesh(device, (tp_size,))
    tensor_parallel(model, device_mesh)
