# SPDX-License-Identifier: Apache-2.0
import torch

REFINER_CUDA_CAPS = ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1))


def can_use_magi2_refiner_cuda(x: torch.Tensor) -> bool:
    """The BF16 JIT paths are validated for eager Hopper and Blackwell inference."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(x) is torch.Tensor
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(x.device) in REFINER_CUDA_CAPS
    )


def can_use_magi2_norm_weights(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    width: int,
) -> bool:
    if not (
        type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.device == x.device
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.is_contiguous()
    ):
        return False
    if modality_ids is None:
        return weight.shape == (width,)
    return (
        weight.shape == (3 * width,)
        and type(modality_ids) is torch.Tensor
        and modality_ids.device == x.device
        and modality_ids.dtype == torch.int64
        and modality_ids.shape == (x.shape[0],)
        and modality_ids.is_contiguous()
    )
