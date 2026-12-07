# SPDX-License-Identifier: Apache-2.0
import torch


def can_use_magi2_refiner_cuda(x: torch.Tensor) -> bool:
    """The BF16 JIT paths are validated for eager Hopper inference."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(x) is torch.Tensor
        and x.is_cuda
        and torch.version.cuda is not None
        and x.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )
