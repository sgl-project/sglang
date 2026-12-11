"""Run one use of a component on dtype copies while its load-dtype originals stay put.

A component whose uses declare different dtypes cannot be cast in place: a Wan
I2V VAE encodes in fp32 and decodes in bf16, and casting it to bf16 for the
decode rounds the weights every later encode reads.
"""

import torch
from torch import nn

_COPIES_ATTR = "_use_dtype_copies"


def use_dtype_copies_dtype(module: nn.Module) -> torch.dtype | None:
    copies = module.__dict__.get(_COPIES_ATTR)
    return None if copies is None else copies[0]


def enter_use_dtype(
    module: nn.Module,
    dtype: torch.dtype,
    *,
    device: torch.device | None = None,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Point the module's tensors at ``dtype`` copies, on ``device`` when given.

    Floating tensors are cast and others only moved, as ``module.to`` would. The
    originals stay referenced wherever they live until ``leave_use_dtype``.
    ``skip`` names parameters something else places, such as streamed layers.
    """
    leave_use_dtype(module)
    originals = []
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
                    target_dtype = dtype if tensor.is_floating_point() else tensor.dtype
                    target_device = tensor.device if device is None else device
                    # a tied parameter already points at its copy the second time
                    if tensor.dtype == target_dtype and tensor.device == target_device:
                        continue
                    copy = tensor.detach().to(
                        target_device, dtype=target_dtype, non_blocking=True
                    )
                    if kind == "param":
                        originals.append((owner, kind, name, tensor.data))
                        tensor.data = copy
                    else:
                        originals.append((owner, kind, name, tensor))
                        owner._buffers[name] = copy
    if originals:
        module.__dict__[_COPIES_ATTR] = (dtype, originals)


def leave_use_dtype(module: nn.Module) -> bool:
    """Point the module back at its originals and drop the copies."""
    copies = module.__dict__.pop(_COPIES_ATTR, None)
    if copies is None:
        return False
    with torch.no_grad():
        for owner, kind, name, original in copies[1]:
            if kind == "param":
                owner._parameters[name].data = original
            else:
                owner._buffers[name] = original
    return True
