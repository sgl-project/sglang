from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _zero_moe_padding_rows_kernel(
    hidden_states,
    num_token_non_padded,
    stride_row,
    stride_col,
    hidden_size: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= tl.load(num_token_non_padded):
        cols = tl.arange(0, block)
        tl.store(
            hidden_states + row * stride_row + cols * stride_col,
            0.0,
            mask=cols < hidden_size,
        )


def zero_moe_padding_rows(
    hidden_states: torch.Tensor,
    num_token_non_padded: torch.Tensor,
) -> None:
    """Zero a local MoE input's padding, using its replay-updated valid-row count."""
    if hidden_states.ndim != 2 or num_token_non_padded.numel() != 1:
        raise ValueError("Expected a hidden-state matrix and a scalar valid-row count")
    if hidden_states.device != num_token_non_padded.device:
        raise ValueError("Hidden states and valid-row count must be on the same device")
    if hidden_states.device.type != "cuda":
        raise ValueError("Padding rows must be on a CUDA device")
    if num_token_non_padded.dtype not in (torch.int32, torch.int64):
        raise ValueError("The valid-row count must be an integer")
    rows, hidden_size = hidden_states.shape
    if rows == 0 or hidden_size == 0:
        return
    _zero_moe_padding_rows_kernel[(rows,)](
        hidden_states,
        num_token_non_padded,
        hidden_states.stride(0),
        hidden_states.stride(1),
        hidden_size,
        triton.next_power_of_2(hidden_size),
        num_warps=4,
    )
