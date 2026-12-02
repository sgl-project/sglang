"""Graph-safe writes to Jet's convolution cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_jet_state(
    cache,
    state,
    slots,
    cache_row_stride: tl.constexpr,
    cache_channel_stride: tl.constexpr,
    cache_window_stride: tl.constexpr,
    state_row_stride: tl.constexpr,
    state_channel_stride: tl.constexpr,
    state_window_stride: tl.constexpr,
    channels: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    channel = tl.program_id(1) * block_size + tl.arange(0, block_size)
    step = tl.program_id(2)
    mask = (channel < channels) & (slot > 0)
    value = tl.load(
        state
        + row * state_row_stride
        + channel * state_channel_stride
        + step * state_window_stride,
        mask=mask,
        other=0,
    )
    tl.store(
        cache
        + slot * cache_row_stride
        + channel * cache_channel_stride
        + step * cache_window_stride,
        value,
        mask=mask,
    )


def store_jet_state(
    cache: torch.Tensor, state: torch.Tensor, slots: torch.Tensor
) -> None:
    """Write 3-D state rows to positive cache slots."""
    rows, channels, window = state.shape
    block_size = 256
    _store_jet_state[(rows, triton.cdiv(channels, block_size), window)](
        cache,
        state,
        slots,
        *cache.stride(),
        *state.stride(),
        channels,
        block_size,
    )
