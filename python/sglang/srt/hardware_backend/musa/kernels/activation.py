from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tvm_ffi.module import Module


class TorchActivationModule:
    def __init__(self, dtype: torch.dtype, *, fast_math: bool):
        self.dtype = dtype
        self.fast_math = fast_math

    @staticmethod
    def _activate(x: torch.Tensor, op_name: str) -> torch.Tensor:
        if op_name == "silu":
            return torch.nn.functional.silu(x)
        if op_name == "gelu":
            return torch.nn.functional.gelu(x)
        if op_name == "gelu_tanh":
            return torch.nn.functional.gelu(x, approximate="tanh")
        raise ValueError(f"unsupported activation: {op_name}")

    def _gated(
        self, input: torch.Tensor, op_name: str, clamp_limit: float = 0.0
    ) -> torch.Tensor:
        hidden = input.shape[-1] // 2
        gate = input[..., :hidden].float()
        up = input[..., hidden:].float()
        if clamp_limit > 0:
            gate = gate.clamp_max(clamp_limit)
            up = up.clamp(min=-clamp_limit, max=clamp_limit)
        return (self._activate(gate, op_name) * up).to(input.dtype)

    def run_activation(self, input: torch.Tensor, out: torch.Tensor, op_name: str):
        out.copy_(self._gated(input, op_name))

    def run_activation_with_rounding(
        self,
        input: torch.Tensor,
        out: torch.Tensor,
        op_name: str,
        clamp_limit: float = 0.0,
    ):
        gate, up = input.chunk(2, dim=-1)
        # MUSA SiLU rounds differently if the gate is promoted before activation.
        if op_name != "silu":
            gate, up = gate.float(), up.float()
        if clamp_limit > 0:
            gate = gate.clamp_max(clamp_limit)
            up = up.clamp(min=-clamp_limit, max=clamp_limit)
        activated = self._activate(gate, op_name).to(input.dtype)
        out.copy_(activated * up)

    def run_activation_with_rounding_input_inplace(
        self, input: torch.Tensor, out: torch.Tensor, op_name: str
    ):
        self.run_activation_with_rounding(input, out, op_name)

    def run_activation_filtered(self, *args: object, **kwargs: object):
        raise NotImplementedError("filtered activation is not supported on MUSA")

    def run_activation_sorted_filtered(self, *args: object, **kwargs: object):
        raise NotImplementedError("filtered activation is not supported on MUSA")

    def run_unary_activation(
        self, input: torch.Tensor, out: torch.Tensor, op_name: str
    ):
        if op_name != "relu2":
            raise ValueError(f"unsupported unary activation: {op_name}")
        out.copy_(torch.relu(input).square())


def load_torch_native(dtype: torch.dtype, *, fast_math: bool) -> Module:
    return TorchActivationModule(dtype, fast_math=fast_math)
