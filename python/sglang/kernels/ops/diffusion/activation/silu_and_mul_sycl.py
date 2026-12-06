"""sgl-kernel-xpu SiLU-and-mul; it rounds ``silu(gate)`` to bf16 before the multiply, as eager does."""

import torch
from sgl_kernel import silu_and_mul as _silu_and_mul


def can_use_silu_and_mul_sycl(x: torch.Tensor) -> bool:
    return (
        x.is_xpu
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] % 2 == 0
    )


def silu_and_mul_sycl(x: torch.Tensor) -> torch.Tensor:
    return _silu_and_mul(x)
