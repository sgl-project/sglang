"""Run one use of a component on dtype copies while its load-dtype originals stay put.

A component whose uses declare different dtypes cannot be cast in place: a Wan
I2V VAE encodes in fp32 and decodes in bf16, and casting it to bf16 for the
decode rounds the weights every later encode reads.
"""

import torch
from torch import nn

from sglang.multimodal_gen.runtime.platforms import current_platform

_COPIES_ATTR = "_use_dtype_copies"


def use_dtype_copies_dtype(module: nn.Module) -> torch.dtype | None:
    copies = module.__dict__.get(_COPIES_ATTR)
    return None if copies is None else copies[0]


def enter_use_dtype(
    module: nn.Module,
    dtype: torch.dtype,
    *,
    device: torch.device | None = None,
    originals_device: torch.device | None = None,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Point the module's tensors at ``dtype`` copies, on ``device`` when given.

    Floating tensors are cast and others only moved, as ``module.to`` would. The
    originals stay referenced until ``leave_use_dtype``, where they live or,
    once copied, on ``originals_device``. ``skip`` names parameters something
    else places, such as streamed layers.
    """
    leave_use_dtype(module)
    originals = []
    try:
        with torch.no_grad():
            for prefix, owner in module.named_modules():
                for kind, tensors in (
                    ("param", owner._parameters),
                    ("buffer", owner._buffers),
                ):
                    for name, tensor in list(tensors.items()):
                        if (
                            tensor is None
                            or (f"{prefix}.{name}" if prefix else name) in skip
                        ):
                            continue
                        target_dtype = (
                            dtype if tensor.is_floating_point() else tensor.dtype
                        )
                        target_device = tensor.device if device is None else device
                        # a tied parameter already points at its copy the second time
                        if (
                            tensor.dtype == target_dtype
                            and tensor.device == target_device
                        ):
                            continue
                        copy = tensor.detach().to(
                            target_device, dtype=target_dtype, non_blocking=True
                        )
                        original = tensor.data if kind == "param" else tensor
                        if (
                            originals_device is not None
                            and original.device != originals_device
                        ):
                            original = _move_original(original, originals_device)
                        originals.append((owner, kind, name, original))
                        if kind == "param":
                            tensor.data = copy
                        else:
                            owner._buffers[name] = copy
    except BaseException:
        # tensors already on copies are listed only here, out of leave_use_dtype's reach
        _point_at(originals)
        raise
    if originals:
        module.__dict__[_COPIES_ATTR] = (dtype, originals)


def _move_original(original: torch.Tensor, device: torch.device) -> torch.Tensor:
    if original.is_cuda:
        # its storage is freed on return; a side stream's copy must finish first
        original.record_stream(torch.cuda.current_stream(original.device))
    # pinned and async, as finishing the use would have moved it; on a shared
    # pool that pins a second copy, so take the synchronous pageable path there
    return original.to(
        device,
        non_blocking=not current_platform.device_shares_host_memory()
        and not (current_platform.is_xpu() and torch.device(device).type == "cpu"),
    )


def leave_use_dtype(module: nn.Module) -> bool:
    """Point the module back at its originals and drop the copies."""
    copies = module.__dict__.pop(_COPIES_ATTR, None)
    if copies is None:
        return False
    _point_at(copies[1])
    return True


def _point_at(originals: list[tuple[nn.Module, str, str, torch.Tensor]]) -> None:
    with torch.no_grad():
        for owner, kind, name, original in originals:
            if kind == "param":
                owner._parameters[name].data = original
            else:
                owner._buffers[name] = original
