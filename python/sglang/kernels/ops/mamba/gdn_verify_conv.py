"""CUDA causal conv1d for GDN target-verify draft windows (width 4, SiLU, 4 or 8 tokens)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DRAFT_TOKENS = (4, 8)
_WIDTH = 4
_INDEX_DTYPES = (torch.int32, torch.int64)


@cache_once
def _jit_gdn_verify_conv_module(draft_token_num: int) -> Module:
    if draft_token_num not in _SUPPORTED_DRAFT_TOKENS:
        raise ValueError(
            f"Unsupported draft_token_num={draft_token_num}; expected one of {_SUPPORTED_DRAFT_TOKENS}"
        )
    args = make_cpp_args(is_arch_support_pdl(), draft_token_num)
    return load_jit(
        "gdn_verify_conv",
        *args,
        cuda_files=["mamba/gdn_verify_conv.cuh"],
        cuda_wrappers=[("conv", f"GdnVerifyConv<{args}>::run")],
    )


def _aligned_rows(t: torch.Tensor) -> bool:
    return t.data_ptr() % 4 == 0 and t.stride(0) % 2 == 0


def gdn_verify_conv_window(
    intermediate_conv_window: torch.Tensor,
) -> torch.Tensor | None:
    """Return the [rows, dim, draft_tokens + 2] storage behind the deduplicated window view, or None."""
    w = intermediate_conv_window
    if (
        w.ndim != 4
        or w.shape[1] not in _SUPPORTED_DRAFT_TOKENS
        or w.shape[3] != _WIDTH - 1
    ):
        return None
    cols = w.shape[1] + _WIDTH - 2
    if w.stride(1) != 1 or w.stride(3) != 1 or w.stride(2) != cols:
        return None
    return w.as_strided((w.shape[0], w.shape[2], cols), (w.stride(0), cols, 1))


def gdn_verify_conv_supported(
    *,
    x: torch.Tensor,
    conv_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation,
    window: torch.Tensor | None,
    draft_token_num: int,
    retrieve_next_token: torch.Tensor | None,
    conv_state_indices: torch.Tensor,
    window_indices: torch.Tensor,
) -> bool:
    dim = x.shape[-1]
    return (
        x.is_cuda
        and window is not None
        and bias is None
        and activation in ("silu", "swish", True)
        and retrieve_next_token is None
        and draft_token_num in _SUPPORTED_DRAFT_TOKENS
        and all(t.dtype == torch.bfloat16 for t in (x, conv_states, weight, window))
        and dim % 2 == 0
        and x.stride(-1) == 1
        and tuple(weight.shape) == (dim, _WIDTH)
        and weight.is_contiguous()
        and conv_states.ndim == 3
        and tuple(conv_states.shape[1:]) == (dim, _WIDTH - 1)
        and conv_states.stride(1) == _WIDTH - 1
        and conv_states.stride(2) == 1
        and window.shape[1] == dim
        and window.shape[2] == draft_token_num + _WIDTH - 2
        and conv_state_indices.dtype in _INDEX_DTYPES
        and window_indices.dtype in _INDEX_DTYPES
        and conv_state_indices.is_contiguous()
        and window_indices.is_contiguous()
        and all(_aligned_rows(t) for t in (x, weight, conv_states, window))
    )


def gdn_verify_conv(
    x: torch.Tensor,  # [rows * draft_tokens, dim] bf16, rows of draft_tokens
    conv_states: torch.Tensor,  # [slots, dim, 3] bf16
    weight: torch.Tensor,  # [dim, 4] bf16
    window: torch.Tensor,  # [window rows, dim, draft_tokens + 2] bf16
    conv_state_indices: torch.Tensor,  # [rows]
    window_indices: torch.Tensor,  # [rows]
    *,
    draft_token_num: int,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _jit_gdn_verify_conv_module(draft_token_num).conv(
        x,
        weight,
        conv_states,
        window,
        out,
        conv_state_indices,
        window_indices,
        pad_slot_id,
    )
    return out
