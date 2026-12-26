# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/activation.py
"""Custom activation functions."""

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

_is_cuda = current_platform.is_cuda()
_is_hip = current_platform.is_hip()
_is_npu = current_platform.is_npu()
_is_xpu = current_platform.is_xpu()

if _is_cuda:
    from sglang.kernels.ops.activation.activation import (
        gelu_tanh_and_mul_with_activation_rounding,
        silu_and_mul,
    )
elif _is_hip or _is_xpu:
    from sgl_kernel import silu_and_mul
elif _is_npu:
    from sgl_kernel_npu.operators import activation as npu_activation_ops


logger = init_logger(__name__)

# The eager ``gelu(tanh)`` and the multiply round the activation to the input
# dtype before multiplying, while the fused activation kernel multiplies in
# fp32. The rounding variant restores that boundary, so the fast path is
# bit-exact; the gate re-checks it on first sight per shape/dtype and disables
# permanently on a mismatch.
_GELU_TANH_MUL = BitExactFusionGate(
    "GeluAndMul tanh-gelu rounding fast path", per_signature=True
)
# The JIT act-and-mul kernel requires the per-rank width to be divisible by
# the vector width (32B on SM100+ -> 16 bf16/fp16 elements; the smaller arch
# width also divides 16).
_GELU_TANH_MUL_ALIGN = 16

# TODO (will): remove this dependency
from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp


@CustomOp.register("silu_and_mul")
class SiluAndMul(CustomOp):
    """An activation function for SwiGLU.

    The function computes x -> silu(x[:d]) * x[d:] where d = x.shape[-1] // 2.

    Shapes:
        x: (num_tokens, 2 * d) or (batch_size, seq_len, 2 * d)
        return: (num_tokens, d) or (batch_size, seq_len, d)
    """

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        silu_and_mul(x, out)
        return out

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        out = npu_activation_ops.swiglu(x)
        return out

    def forward_musa(self, x: torch.Tensor) -> torch.Tensor:
        return nn.SwishGLU()(x)

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        silu_and_mul(x, out)
        return out


@CustomOp.register("gelu_and_mul")
class GeluAndMul(CustomOp):
    """An activation function for GeGLU.

    The function computes x -> GELU(x[:d]) * x[d:] where d = x.shape[-1] // 2.

    Shapes:
        x: (batch_size, seq_len, 2 * d) or (num_tokens, 2 * d)
        return: (batch_size, seq_len, d) or (num_tokens, d)
    """

    def __init__(self, approximate: str = "none"):
        super().__init__()
        self.approximate = approximate
        if approximate not in ("none", "tanh"):
            raise ValueError(f"Unknown approximate mode: {approximate}")

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        hidden_size = x.shape[-1] // 2
        if (
            self.approximate == "tanh"
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.is_contiguous()
            and x.shape[-1] % 2 == 0
            and hidden_size % _GELU_TANH_MUL_ALIGN == 0
            and x.numel() < 2**31
        ):
            sig = (x.shape[-1], x.dtype, x.device)
            out_shape = x.shape[:-1] + (hidden_size,)

            def fused() -> torch.Tensor:
                out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
                gelu_tanh_and_mul_with_activation_rounding(x, out)
                return out

            return _GELU_TANH_MUL.run(
                fused,
                lambda: self.forward_native(x),
                sig=sig,
                equal=lambda a, b: torch.equal(
                    a.view(torch.int16), b.view(torch.int16)
                ),
                logger=logger,
            )
        return self.forward_native(x)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        y_npu, _ = npu_activation_ops.geglu(
            x,
            dim=-1,
            approximate=1 if self.approximate == "tanh" else 0,
            activate_left=True,
        )
        return y_npu

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        d = x.shape[-1] // 2
        return F.gelu(x[..., :d], approximate=self.approximate) * x[..., d:]

    def extra_repr(self) -> str:
        return f"approximate={repr(self.approximate)}"


@CustomOp.register("gelu_new")
class NewGELU(CustomOp):
    def forward_cuda(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def forward_xpu(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))


@CustomOp.register("quick_gelu")
class QuickGELU(CustomOp):
    # https://github.com/huggingface/transformers/blob/main/src/transformers/activations.py#L90
    def forward_cuda(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def forward_xpu(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        return x * torch.sigmoid(1.702 * x)


_ACTIVATION_REGISTRY = {
    "gelu": nn.GELU,
    "gelu_new": NewGELU,
    "gelu_pytorch_tanh": lambda: nn.GELU(approximate="tanh"),
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "quick_gelu": QuickGELU,
}


def get_act_fn(act_fn_name: str) -> nn.Module:
    """Get an activation function by name."""
    act_fn_name = act_fn_name.lower()
    if act_fn_name not in _ACTIVATION_REGISTRY:
        raise ValueError(f"Activation function {act_fn_name!r} is not supported.")

    return _ACTIVATION_REGISTRY[act_fn_name]()
