# SPDX-License-Identifier: Apache-2.0
import torch


def require_sm90(x: torch.Tensor) -> None:
    if (
        not x.is_cuda
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        raise ValueError("LingBot Hopper kernels require SM90")
