from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_musa
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def activation_module(
    dtype: torch.dtype, *, fast_math: bool
) -> Module | _TorchActivationModule:
    if is_musa():
        return _TorchActivationModule(dtype, fast_math=fast_math)
    args = make_cpp_args(dtype, is_arch_support_pdl(), fast_math)
    return load_jit(
        "activation",
        *args,
        cuda_files=["elementwise/activation.cuh"],
        cuda_wrappers=[
            ("run_activation", f"ActivationKernel<{args}>::run_activation"),
            (
                "run_activation_with_rounding",
                f"ActivationKernel<{args}>::run_activation_with_rounding",
            ),
            (
                "run_activation_with_rounding_input_inplace",
                f"ActivationKernel<{args}>::run_activation_with_rounding_input_inplace",
            ),
            (
                "run_activation_filtered",
                f"ActivationKernel<{args}>::run_activation_filtered",
            ),
            (
                "run_activation_sorted_filtered",
                f"ActivationKernel<{args}>::run_activation_sorted_filtered",
            ),
            (
                "run_unary_activation",
                f"ActivationKernel<{args}>::run_unary_activation",
            ),
            (
                "build_silu_rounding_table",
                f"ActivationKernel<{args}>::build_silu_rounding_table",
            ),
            (
                "run_silu_and_mul_rounded_table_out",
                f"ActivationKernel<{args}>::run_silu_and_mul_rounded_table_out",
            ),
            (
                "run_silu_and_mul_rounded_table_input_inplace",
                f"ActivationKernel<{args}>::run_silu_and_mul_rounded_table_input_inplace",
            ),
        ],
    )


@cache_once
def _silu_rounding_table_supported(device_index: int) -> bool:
    # measured on sm_90 and sm_10x, where the expf + divide made the kernel
    # ALU-bound; the 128 KiB shared-memory table needs the opt-in carve-out
    props = torch.cuda.get_device_properties(device_index)
    return (
        torch.version.hip is None
        and props.major in (9, 10)
        and props.shared_memory_per_block_optin >= (1 << 16) * 2
    )


_silu_rounding_tables: dict[tuple[torch.dtype, int], torch.Tensor] = {}


def _silu_rounding_table(input: torch.Tensor) -> torch.Tensor | None:
    """Every 16-bit input's rounded SiLU for the rounding kernels, or None where
    the table kernel does not apply (also before a table exists under graph
    capture, which must not allocate it)."""
    if input.dtype not in (torch.bfloat16, torch.float16) or not input.is_cuda:
        return None
    key = (input.dtype, input.device.index)
    table = _silu_rounding_tables.get(key)
    if table is not None:
        return table
    if (
        not _silu_rounding_table_supported(input.device.index)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    table = torch.empty(1 << 16, dtype=input.dtype, device=input.device)
    activation_module(input.dtype, fast_math=False).build_silu_rounding_table(table)
    _silu_rounding_tables[key] = table
    return table


SUPPORTED_ACTIVATIONS = {"silu", "gelu", "gelu_tanh"}
SUPPORTED_UNARY_ACTIVATIONS = {"relu2"}


@register_custom_op(mutates_args=["out"])
def _run_activation_inplace(
    op_name: str, input: torch.Tensor, out: torch.Tensor
) -> None:
    hidden_size = input.shape[-1] // 2
    module = activation_module(input.dtype, fast_math=True)
    input_2d = input.view(-1, hidden_size * 2)
    out_2d = out.view(-1, hidden_size)
    module.run_activation(input_2d, out_2d, op_name)


@register_custom_op(mutates_args=["out"])
def _run_activation_with_rounding_inplace(
    op_name: str, input: torch.Tensor, out: torch.Tensor, clamp_limit: float = 0.0
) -> None:
    hidden_size = input.shape[-1] // 2
    # Fast-math changes FP16 SiLU at eager rounding boundaries on SM90.
    module = activation_module(input.dtype, fast_math=False)
    input_2d = input.view(-1, hidden_size * 2)
    out_2d = out.view(-1, hidden_size)
    table = (
        _silu_rounding_table(input) if op_name == "silu" and not clamp_limit else None
    )
    if table is not None:
        module.run_silu_and_mul_rounded_table_out(input_2d, out_2d, table)
        return
    module.run_activation_with_rounding(input_2d, out_2d, op_name, clamp_limit)


@register_custom_op(mutates_args=["input"])
def _run_silu_and_mul_with_rounding_inplace(input: torch.Tensor) -> None:
    hidden_size = input.shape[-1] // 2
    module = activation_module(input.dtype, fast_math=False)
    input_2d = input.view(-1, hidden_size * 2)
    table = _silu_rounding_table(input)
    if table is not None:
        module.run_silu_and_mul_rounded_table_input_inplace(
            input_2d, input_2d[:, :hidden_size], table
        )
        return
    module.run_activation_with_rounding_input_inplace(
        input_2d, input_2d[:, :hidden_size], "silu"
    )


@register_custom_op(mutates_args=["out"])
def _run_activation_filtered_inplace(
    op_name: str,
    input: torch.Tensor,
    out: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_step: int,
) -> None:
    hidden_size = input.shape[-1] // 2
    module = activation_module(input.dtype, fast_math=True)
    input_2d = input.view(-1, hidden_size * 2)
    out_2d = out.view(-1, hidden_size)
    module.run_activation_filtered(input_2d, out_2d, expert_ids, expert_step, op_name)


@register_custom_op(mutates_args=["out"])
def _run_activation_sorted_filtered_inplace(
    op_name: str,
    input: torch.Tensor,
    out: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_step: int,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
) -> None:
    hidden_size = input.shape[-1] // 2
    module = activation_module(input.dtype, fast_math=True)
    module.run_activation_sorted_filtered(
        input.view(-1, hidden_size * 2),
        out.view(-1, hidden_size),
        expert_ids,
        expert_step,
        sorted_token_ids,
        num_tokens_post_padded,
        num_valid_tokens,
        op_name,
    )


def run_activation(
    op_name: str,
    input: torch.Tensor,
    out: Optional[torch.Tensor],
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
    *,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
) -> torch.Tensor:
    """Apply ``op_name`` activation followed by element-wise multiplication.

    When ``expert_ids`` is provided, output rows are skipped for tokens whose
    routed expert id is ``-1``. ``expert_step`` is 1 for per-token routing and
    ``BLOCK_SIZE_M`` for sorted/TMA routing — i.e. ``expert_ids[token_id //
    expert_step]`` is consulted before computing each row.

    For the sorted, block-padded layout (``moe_align_block_size`` output with
    ``expert_step = BLOCK_SIZE_M``), also pass ``sorted_token_ids``,
    ``num_tokens_post_padded`` and ``num_valid_tokens`` (``topk_ids.numel()``)
    to skip the padding rows the down GEMM never reads; skipped rows of ``out``
    are left unwritten.
    """
    assert op_name in SUPPORTED_ACTIVATIONS, f"Unsupported activation: {op_name}"
    hidden_size = input.shape[-1] // 2
    if out is None:
        out = input.new_empty(*input.shape[:-1], hidden_size)
    if expert_ids is None:
        _run_activation_inplace(op_name, input, out)
    else:
        # The JIT kernel indexes expert ids as int32. Routing ids may arrive as
        # int64 (e.g. from torch.topk) and torch.compile realizes them at their
        # true dtype, so normalize here instead of asserting downstream.
        if expert_ids.dtype != torch.int32:
            expert_ids = expert_ids.to(torch.int32)
        if sorted_token_ids is None:
            _run_activation_filtered_inplace(
                op_name, input, out, expert_ids, expert_step
            )
        else:
            _run_activation_sorted_filtered_inplace(
                op_name,
                input,
                out,
                expert_ids,
                expert_step,
                sorted_token_ids,
                num_tokens_post_padded,
                num_valid_tokens,
            )
    return out


@register_custom_op(mutates_args=["out"])
def _run_unary_activation_inplace(
    op_name: str, input: torch.Tensor, out: torch.Tensor, fast_math: bool = True
) -> None:
    last = input.shape[-1]
    module = activation_module(input.dtype, fast_math=fast_math)
    module.run_unary_activation(input.view(-1, last), out.view(-1, last), op_name)


def run_unary_activation(
    op_name: str,
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    fast_math: bool = True,
) -> torch.Tensor:
    """Apply a standalone (non-gated) element-wise activation: ``out = act(input)``.

    Unlike :func:`run_activation`, there is no gate/up split — ``input`` and
    ``out`` share the same shape.
    """
    assert op_name in SUPPORTED_UNARY_ACTIVATIONS, (
        f"Unsupported unary activation: {op_name}"
    )
    if out is None:
        out = torch.empty_like(input)
    _run_unary_activation_inplace(op_name, input, out, fast_math)
    return out


def relu2(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    fast_math: bool = True,
) -> torch.Tensor:
    """Squared ReLU; disable fast math to preserve BF16 subnormal results."""
    return run_unary_activation("relu2", input, out, fast_math=fast_math)


def silu_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
    *,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
) -> torch.Tensor:
    return run_activation(
        "silu",
        input,
        out,
        expert_ids,
        expert_step,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_valid_tokens,
    )


def silu_and_mul_with_activation_rounding(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    clamp_limit: float = 0.0,
) -> torch.Tensor:
    hidden_size = input.shape[-1] // 2
    if out is None:
        out = input.new_empty(*input.shape[:-1], hidden_size)
    _run_activation_with_rounding_inplace("silu", input, out, clamp_limit)
    return out


def silu_and_mul_with_activation_rounding_(input: torch.Tensor) -> torch.Tensor:
    hidden_size = input.shape[-1] // 2
    _run_silu_and_mul_with_rounding_inplace(input)
    return input[..., :hidden_size]


def gelu_and_mul_with_activation_rounding(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    hidden_size = input.shape[-1] // 2
    if out is None:
        out = input.new_empty(*input.shape[:-1], hidden_size)
    _run_activation_with_rounding_inplace("gelu", input, out)
    return out


def gelu_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
    *,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
) -> torch.Tensor:
    return run_activation(
        "gelu",
        input,
        out,
        expert_ids,
        expert_step,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_valid_tokens,
    )


def gelu_tanh_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
    *,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
) -> torch.Tensor:
    return run_activation(
        "gelu_tanh",
        input,
        out,
        expert_ids,
        expert_step,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_valid_tokens,
    )


class _TorchActivationModule:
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
        if (
            op_name == "silu"
            and input.device.type == "musa"
            and input.dtype in (torch.float16, torch.bfloat16)
        ):
            from .rounded_silu_mul_musa import rounded_silu_mul

            rounded_silu_mul(input, out, clamp_limit)
            return
        hidden = input.shape[-1] // 2
        gate = input[..., :hidden].float()
        up = input[..., hidden:].float()
        if clamp_limit > 0:
            gate = gate.clamp_max(clamp_limit)
            up = up.clamp(min=-clamp_limit, max=clamp_limit)
        activated = self._activate(gate, op_name).to(input.dtype).float()
        out.copy_((activated * up).to(input.dtype))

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
