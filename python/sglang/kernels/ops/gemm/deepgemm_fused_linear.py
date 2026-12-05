"""DeepGEMM fused BF16 linears for hidden size 1024 and intermediate size 2816 (SM10x).

Every launch takes all SMs, so DeepGEMM's SM budget must be the whole device.
"""

import importlib.util
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.utils.custom_op import register_custom_op


def fused_linear_supported(hidden_size: int, intermediate_size: int) -> bool:
    """Whether the shape, this device and the installed DeepGEMM build fit these kernels."""
    arch = current_arch()
    return (
        (hidden_size, intermediate_size) == (1024, 2816)
        and arch.is_sm(10)
        and arch.num_sms >= 16
        and arch.num_sms % 2 == 0
        and importlib.util.find_spec("deep_gemm.experimental") is not None
    )


@register_custom_op(mutates_args=["out"])
def _dual_gemm_swiglu(
    x: torch.Tensor, gate_up_weight: torch.Tensor, out: torch.Tensor
) -> None:
    import deep_gemm

    deep_gemm.experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(x, gate_up_weight, out)


def dual_gemm_swiglu(x: torch.Tensor, gate_up_weight: torch.Tensor) -> torch.Tensor:
    """silu(x @ gate.T) * (x @ up.T), rounded to BF16 once, for any row count.

    ``gate_up_weight`` is [gate; up] of shape (5632, 1024); operands are 2-D and contiguous.
    """
    out = x.new_empty((x.shape[0], gate_up_weight.shape[0] // 2))
    _dual_gemm_swiglu(x, gate_up_weight, out)
    return out


@register_custom_op(mutates_args=["residual", "out"])
def _linear_add_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
) -> None:
    import deep_gemm

    if bias is None:
        deep_gemm.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(
            x, weight, norm_weight, residual, out
        )
    else:
        deep_gemm.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(
            x, weight, bias, norm_weight, residual, out
        )


def linear_add_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Round ``residual += x @ weight.T (+ bias)`` to BF16 once and return its RMSNorm (eps 1e-6).

    ``weight`` is (1024, 2816) without a bias and (1024, 1024) with one, for any row count.
    """
    out = torch.empty_like(residual)
    _linear_add_rmsnorm(x, weight, bias, norm_weight, residual, out)
    return out
