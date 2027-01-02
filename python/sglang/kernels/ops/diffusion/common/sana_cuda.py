# SPDX-License-Identifier: Apache-2.0
import torch


def can_use_sana_cuda(x: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.is_cuda
        and torch.version.hip is None
        and torch.version.cuda is not None
        and not x.is_neg()
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    )
