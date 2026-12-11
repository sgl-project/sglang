from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32

_IS_NVIDIA_CUDA = torch.version.cuda is not None and torch.version.hip is None
_QWEN4_MAX_SHORT_CONV_STATE_LEN = 16


@triton.jit
def _qwen4_decode_conv_kernel(
    x_ptr,
    weight_ptr,
    state_ptr,
    state_indices_ptr,
    residual_ptr,
    track_indices_ptr,
    output_ptr,
    num_slots,
    state_stride0,
    state_stride1,
    state_stride2,
    CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1).to(tl.int64) * BLOCK_CHANNELS + tl.arange(
        0, BLOCK_CHANNELS
    )
    channel_mask = channel < CHANNELS
    state_index = tl.load(state_indices_ptr + token).to(tl.int64)
    state_read_valid = (state_index >= 0) & (state_index < num_slots)
    state_write_valid = (state_index > 0) & (state_index < num_slots)

    x_native = tl.load(x_ptr + token * CHANNELS + channel, mask=channel_mask, other=0.0)
    x_f32 = x_native.to(tl.float32)

    acc = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
    if STATE_LEN > 0:
        state_base = state_index * state_stride0
        for k in tl.static_range(0, KERNEL_SIZE - 1):
            s_val = (
                tl.load(
                    state_ptr
                    + state_base
                    + channel * state_stride1
                    + (k * DILATION) * state_stride2,
                    mask=channel_mask & state_read_valid,
                    other=0.0,
                )
                .to(x_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            w_val = (
                tl.load(
                    weight_ptr + channel * KERNEL_SIZE + k,
                    mask=channel_mask,
                    other=0.0,
                )
                .to(x_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            acc += s_val * w_val

        state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
        state_mask = channel_mask[:, None] & (state_col < STATE_LEN)
        shifted_col = tl.minimum(state_col + 1, STATE_LEN - 1)
        shifted_old = tl.load(
            state_ptr
            + state_base
            + channel[:, None] * state_stride1
            + shifted_col * state_stride2,
            mask=state_mask & state_read_valid & (state_col < STATE_LEN - 1),
            other=0.0,
        ).to(x_ptr.dtype.element_ty)
        next_state = tl.where(state_col < STATE_LEN - 1, shifted_old, x_native[:, None])
        # Ensure all old state reads finish before advancing the in-place slot.
        tl.debug_barrier()
        tl.store(
            state_ptr
            + state_base
            + channel[:, None] * state_stride1
            + state_col * state_stride2,
            next_state,
            mask=state_mask & state_write_valid,
        )
        if HAS_TRACK:
            track_index = tl.load(track_indices_ptr + token).to(tl.int64)
            track_base = track_index * state_stride0
            track_write_valid = (track_index > 0) & (track_index < num_slots)
            tl.store(
                state_ptr
                + track_base
                + channel[:, None] * state_stride1
                + state_col * state_stride2,
                next_state,
                mask=state_mask & track_write_valid,
            )

    w_last = (
        tl.load(
            weight_ptr + channel * KERNEL_SIZE + (KERNEL_SIZE - 1),
            mask=channel_mask,
            other=0.0,
        )
        .to(x_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    acc += x_f32 * w_last

    conv = round_bf16_to_fp32(acc)
    out = round_bf16_to_fp32(conv * tl.sigmoid(conv))
    if HAS_RESIDUAL:
        res = tl.load(
            residual_ptr + token * CHANNELS + channel, mask=channel_mask, other=0.0
        ).to(tl.float32)
        out = out + res
    tl.store(output_ptr + token * CHANNELS + channel, out, mask=channel_mask)


def can_fuse_qwen4_decode_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    dilation: int,
    *,
    residual: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
) -> bool:
    """Return whether decode short-conv + SiLU (+ residual) can use one kernel."""

    return (
        _IS_NVIDIA_CUDA
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] > 0
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype in (x.dtype, torch.float32)
        and weight.ndim == 3
        and weight.shape[:2] == (x.shape[1], 1)
        and weight.shape[2] >= 1
        and weight.is_contiguous()
        and state.device == x.device
        and state.dtype in (torch.bfloat16, torch.float32)
        and state.ndim == 3
        and state.shape[0] > 0
        and state.shape[1] == x.shape[1]
        and 0 <= state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and isinstance(dilation, int)
        and dilation > 0
        and state.shape[2] == (weight.shape[2] - 1) * dilation
        and state_indices.device == x.device
        and state_indices.dtype in (torch.int32, torch.int64)
        and state_indices.ndim == 1
        and state_indices.shape[0] == x.shape[0]
        and state_indices.is_contiguous()
        and (
            residual is None
            or (
                residual.device == x.device
                and residual.dtype == x.dtype
                and residual.shape == x.shape
                and residual.is_contiguous()
            )
        )
        and (
            track_indices is None
            or (
                track_indices.device == x.device
                and track_indices.dtype in (torch.int32, torch.int64)
                and track_indices.ndim == 1
                and track_indices.shape[0] == x.shape[0]
                and track_indices.is_contiguous()
            )
        )
    )


def fused_qwen4_decode_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    dilation: int,
    *,
    residual: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run decode short-conv, state update, SiLU, and optional residual in one launch.

    The caller must guarantee that nonzero slots in ``state_indices`` are unique,
    nonzero slots in ``track_indices`` are unique, and the two sets of nonzero
    slots are disjoint. Slot zero and out-of-range/negative sentinel slots are
    never written.
    """

    if not can_fuse_qwen4_decode_conv(
        x,
        weight,
        state,
        state_indices,
        dilation,
        residual=residual,
        track_indices=track_indices,
    ):
        raise ValueError("unsupported input for fused Qwen4 decode convolution")
    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    state_len = state.shape[2]
    block_channels = 64
    _qwen4_decode_conv_kernel[(x.shape[0], triton.cdiv(x.shape[1], block_channels))](
        x,
        weight,
        state,
        state_indices,
        residual if residual is not None else x,
        track_indices if track_indices is not None else state_indices,
        output,
        state.shape[0],
        *state.stride(),
        CHANNELS=x.shape[1],
        KERNEL_SIZE=weight.shape[2],
        DILATION=dilation,
        STATE_LEN=state_len,
        HAS_RESIDUAL=residual is not None,
        HAS_TRACK=track_indices is not None,
        BLOCK_CHANNELS=block_channels,
        BLOCK_STATE_LEN=max(1, triton.next_power_of_2(state_len)),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _qwen4_varlen_conv_kernel(
    x_ptr,
    weight_ptr,
    state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    req_indices_ptr,
    token_offsets_ptr,
    residual_ptr,
    valid_ptr,
    output_ptr,
    num_tokens,
    num_slots,
    state_stride0,
    state_stride1,
    state_stride2,
    CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1).to(tl.int64) * BLOCK_CHANNELS + tl.arange(
        0, BLOCK_CHANNELS
    )
    mask = (token < num_tokens) & (channel < CHANNELS)
    req = tl.load(req_indices_ptr + token, mask=token < num_tokens, other=0).to(
        tl.int64
    )
    token_offset = tl.load(
        token_offsets_ptr + token, mask=token < num_tokens, other=0
    ).to(tl.int64)
    seq_start = tl.load(query_start_loc_ptr + req, mask=token < num_tokens, other=0).to(
        tl.int64
    )
    state_index = tl.load(state_indices_ptr + req, mask=token < num_tokens, other=0).to(
        tl.int64
    )
    state_read_valid = (state_index >= 0) & (state_index < num_slots)
    acc = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
    for weight_col in tl.static_range(0, KERNEL_SIZE):
        source_col = token_offset - (KERNEL_SIZE - 1 - weight_col) * DILATION
        from_tokens = source_col >= 0
        token_value = tl.load(
            x_ptr + (seq_start + source_col) * CHANNELS + channel,
            mask=mask & from_tokens,
            other=0.0,
        ).to(tl.float32)
        if STATE_LEN > 0:
            state_value = (
                tl.load(
                    state_ptr
                    + state_index * state_stride0
                    + channel * state_stride1
                    + (STATE_LEN + source_col) * state_stride2,
                    mask=mask & ~from_tokens & state_read_valid,
                    other=0.0,
                )
                .to(x_ptr.dtype.element_ty)
                .to(tl.float32)
            )
        else:
            state_value = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
        weight = (
            tl.load(
                weight_ptr + channel * KERNEL_SIZE + weight_col,
                mask=mask,
                other=0.0,
            )
            .to(x_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        acc += tl.where(from_tokens, token_value, state_value) * weight
    out = round_bf16_to_fp32(acc)
    if APPLY_SILU:
        out = round_bf16_to_fp32(out * tl.sigmoid(out))
    if HAS_RESIDUAL:
        res = tl.load(
            residual_ptr + token * CHANNELS + channel, mask=mask, other=0.0
        ).to(tl.float32)
        out = out + res
    if HAS_VALID:
        valid = tl.load(valid_ptr + token, mask=token < num_tokens, other=0)
        out = tl.where(valid, out, 0.0)
    tl.store(output_ptr + token * CHANNELS + channel, out, mask=mask)


@triton.jit
def _qwen4_varlen_state_writeback_kernel(
    x_ptr,
    state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    track_indices_ptr,
    track_offsets_ptr,
    num_slots,
    state_stride0,
    state_stride1,
    state_stride2,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    channel_1d = tl.program_id(1).to(tl.int64) * BLOCK_CHANNELS + tl.arange(
        0, BLOCK_CHANNELS
    )
    channel = channel_1d[:, None]
    state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
    channel_mask_1d = channel_1d < CHANNELS
    channel_mask = channel_mask_1d[:, None]
    state_mask = channel_mask & (state_col < STATE_LEN)
    state_index = tl.load(state_indices_ptr + req).to(tl.int64)
    state_read_valid = (state_index >= 0) & (state_index < num_slots)
    state_write_valid = (state_index > 0) & (state_index < num_slots)
    seq_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    length = tl.load(query_start_loc_ptr + req + 1).to(tl.int64) - seq_start
    state_base = state_index * state_stride0

    # A row can shift by less than STATE_LEN, so every old value must be
    # materialized before this program starts overwriting the in-place slot.
    old_state = tl.load(
        state_ptr + state_base + channel * state_stride1 + state_col * state_stride2,
        mask=state_mask & state_read_valid,
        other=0.0,
    ).to(x_ptr.dtype.element_ty)
    tl.debug_barrier()

    for output_col in tl.static_range(0, STATE_LEN):
        source_col = length - STATE_LEN + output_col
        old_col = STATE_LEN + source_col
        old_value = tl.sum(tl.where(state_col == old_col, old_state, 0.0), axis=1)
        token_value = tl.load(
            x_ptr + (seq_start + source_col) * CHANNELS + channel_1d,
            mask=channel_mask_1d
            & (length > 0)
            & state_write_valid
            & (source_col >= 0)
            & (source_col < length),
            other=0.0,
        )
        value = tl.where(source_col >= 0, token_value, old_value)
        tl.store(
            state_ptr
            + state_base
            + channel_1d * state_stride1
            + output_col * state_stride2,
            value,
            mask=channel_mask_1d & (length > 0) & state_write_valid,
        )

    if HAS_TRACK:
        track_index = tl.load(track_indices_ptr + req).to(tl.int64)
        track_offset = tl.load(track_offsets_ptr + req).to(tl.int64)
        track_base = track_index * state_stride0
        track_write_valid = (track_index > 0) & (track_index < num_slots)
        for output_col in tl.static_range(0, STATE_LEN):
            source_col = track_offset - STATE_LEN + output_col
            old_col = STATE_LEN + source_col
            old_value = tl.sum(tl.where(state_col == old_col, old_state, 0.0), axis=1)
            token_value = tl.load(
                x_ptr + (seq_start + source_col) * CHANNELS + channel_1d,
                mask=channel_mask_1d
                & (length > 0)
                & track_write_valid
                & (source_col >= 0)
                & (source_col < length),
                other=0.0,
            )
            value = tl.where(source_col >= 0, token_value, old_value)
            tl.store(
                state_ptr
                + track_base
                + channel_1d * state_stride1
                + output_col * state_stride2,
                value,
                mask=channel_mask_1d & (length > 0) & track_write_valid,
            )


def can_fuse_qwen4_varlen_conv(
    x,
    weight,
    state,
    state_indices,
    query_start_loc,
    req_indices,
    token_offsets,
    dilation,
):
    """Return whether ordinary PLE prefill can use the packed CUDA path."""

    requests = state_indices.shape[0] if state_indices.ndim == 1 else -1
    return (
        _IS_NVIDIA_CUDA
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] > 0
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype in (x.dtype, torch.float32)
        and weight.ndim == 3
        and weight.shape[:2] == (x.shape[1], 1)
        and weight.shape[2] >= 1
        and weight.is_contiguous()
        and state.device == x.device
        and state.dtype in (torch.bfloat16, torch.float32)
        and state.ndim == 3
        and state.shape[0] > 0
        and state.shape[1] == x.shape[1]
        and 0 <= state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and isinstance(dilation, int)
        and dilation > 0
        and state.shape[2] == (weight.shape[2] - 1) * dilation
        and state_indices.device == x.device
        and state_indices.dtype == torch.int64
        and state_indices.ndim == 1
        and state_indices.is_contiguous()
        and query_start_loc.device == x.device
        and query_start_loc.dtype == torch.int64
        and query_start_loc.shape == (requests + 1,)
        and query_start_loc.is_contiguous()
        and req_indices.device == x.device
        and req_indices.dtype == torch.int64
        and req_indices.shape == (x.shape[0],)
        and req_indices.is_contiguous()
        and token_offsets.device == x.device
        and token_offsets.dtype == torch.int64
        and token_offsets.shape == (x.shape[0],)
        and token_offsets.is_contiguous()
    )


def fused_qwen4_varlen_conv(
    x,
    weight,
    state,
    state_indices,
    query_start_loc,
    req_indices,
    token_offsets,
    dilation,
    *,
    track_indices=None,
    track_offsets=None,
    apply_silu: bool = False,
    residual: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
):
    """Compute packed PLE convolution and update main/radix state slots.

    This raw API intentionally validates only tensor metadata that is available
    without a device-to-host synchronization. The caller must guarantee that
    ``query_start_loc`` is a nondecreasing prefix sum starting at zero and
    ending at ``x.shape[0]``; every ``req_indices[t]`` is in
    ``[0, state_indices.shape[0])``; and every ``token_offsets[t]`` is in
    ``[0, query_start_loc[req + 1] - query_start_loc[req])`` for
    ``req = req_indices[t]``.

    The caller must also guarantee that nonzero main slots in
    ``state_indices`` are unique, nonzero radix slots in ``track_indices`` are
    unique, and the two sets of nonzero slots are disjoint. Slot zero is
    reserved for dummy or empty rows and is never written. These value-level
    contracts are not checked here because doing so would introduce host
    synchronization.
    """

    if not can_fuse_qwen4_varlen_conv(
        x,
        weight,
        state,
        state_indices,
        query_start_loc,
        req_indices,
        token_offsets,
        dilation,
    ):
        raise ValueError("unsupported input for Qwen4 packed-varlen convolution")
    has_track = track_indices is not None or track_offsets is not None
    if has_track and (
        track_indices is None
        or track_offsets is None
        or track_indices.device != x.device
        or track_offsets.device != x.device
        or track_indices.dtype != torch.int64
        or track_offsets.dtype != torch.int64
        or track_indices.shape != state_indices.shape
        or track_offsets.shape != state_indices.shape
        or not track_indices.is_contiguous()
        or not track_offsets.is_contiguous()
    ):
        raise ValueError("invalid Qwen4 packed-varlen track metadata")
    if residual is not None and (
        residual.device != x.device
        or residual.dtype != x.dtype
        or residual.shape != x.shape
        or not residual.is_contiguous()
    ):
        raise ValueError("invalid Qwen4 packed-varlen residual tensor")
    if valid_tokens is not None and (
        valid_tokens.device != x.device
        or valid_tokens.dtype != torch.bool
        or valid_tokens.shape != (x.shape[0],)
        or not valid_tokens.is_contiguous()
    ):
        raise ValueError("invalid Qwen4 packed-varlen valid_tokens mask")

    output = torch.empty_like(x)
    block_channels = 128
    state_len = state.shape[2]
    if x.shape[0]:
        _qwen4_varlen_conv_kernel[
            (x.shape[0], triton.cdiv(x.shape[1], block_channels))
        ](
            x,
            weight,
            state,
            state_indices,
            query_start_loc,
            req_indices,
            token_offsets,
            residual if residual is not None else x,
            valid_tokens if valid_tokens is not None else x,
            output,
            x.shape[0],
            state.shape[0],
            *state.stride(),
            CHANNELS=x.shape[1],
            KERNEL_SIZE=weight.shape[2],
            DILATION=dilation,
            STATE_LEN=state_len,
            APPLY_SILU=apply_silu,
            HAS_RESIDUAL=residual is not None,
            HAS_VALID=valid_tokens is not None,
            BLOCK_CHANNELS=block_channels,
            enable_fp_fusion=False,
        )

    requests = state_indices.shape[0]
    if requests and state_len > 0:
        writeback_channels = 64
        _qwen4_varlen_state_writeback_kernel[
            (requests, triton.cdiv(x.shape[1], writeback_channels))
        ](
            x,
            state,
            state_indices,
            query_start_loc,
            track_indices if has_track else state_indices,
            track_offsets if has_track else state_indices,
            state.shape[0],
            *state.stride(),
            CHANNELS=x.shape[1],
            STATE_LEN=state_len,
            HAS_TRACK=has_track,
            BLOCK_CHANNELS=writeback_channels,
            BLOCK_STATE_LEN=triton.next_power_of_2(state_len),
        )
    return output


@triton.jit
def _qwen4_verify_conv_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    state_ptr,
    indices_ptr,
    intermediate_indices_ptr,
    valid_ptr,
    intermediate_ptr,
    output_ptr,
    num_slots,
    num_cache_rows,
    state_stride0,
    state_stride1,
    state_stride2,
    weight_stride0,
    weight_stride2,
    index_stride,
    intermediate_index_stride,
    cache_stride0,
    cache_stride1,
    cache_stride2,
    cache_stride3,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    HAS_INTERMEDIATE: tl.constexpr,
    HAS_INTERMEDIATE_INDICES: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    ch = tl.program_id(1).to(tl.int64) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    ch_mask = ch < CHANNELS
    slot = tl.load(indices_ptr + req * index_stride).to(tl.int64)
    state_read_valid = (slot >= 0) & (slot < num_slots)

    cache_row = req
    cache_write_valid = (cache_row >= 0) & (cache_row < num_cache_rows)
    if HAS_INTERMEDIATE and STATE_LEN > 0:
        if HAS_INTERMEDIATE_INDICES:
            cache_row = tl.load(
                intermediate_indices_ptr + req * intermediate_index_stride
            ).to(tl.int64)
            cache_write_valid = (cache_row >= 0) & (cache_row < num_cache_rows)
        state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
        sc_mask = ch_mask[:, None] & (state_col < STATE_LEN) & cache_write_valid

    for step in range(0, WIDTH):
        token = req * WIDTH + step
        v = tl.load(valid_ptr + token)
        acc = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
        for k in tl.static_range(0, KERNEL_SIZE):
            col = step + k * DILATION
            from_state = col < STATE_LEN
            if STATE_LEN > 0:
                s_val = (
                    tl.load(
                        state_ptr
                        + slot * state_stride0
                        + ch * state_stride1
                        + col * state_stride2,
                        mask=ch_mask & from_state & state_read_valid,
                        other=0.0,
                    )
                    .to(x_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
            else:
                s_val = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
            x_val = tl.load(
                x_ptr + (req * WIDTH + col - STATE_LEN) * CHANNELS + ch,
                mask=ch_mask & ~from_state,
                other=0.0,
            ).to(tl.float32)
            w_val = (
                tl.load(
                    weight_ptr + ch * weight_stride0 + k * weight_stride2,
                    mask=ch_mask,
                    other=0.0,
                )
                .to(x_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            acc += tl.where(from_state, s_val, x_val) * w_val

        conv = round_bf16_to_fp32(acc)
        activated = round_bf16_to_fp32(conv * tl.sigmoid(conv))
        res = tl.load(residual_ptr + token * CHANNELS + ch, mask=ch_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            output_ptr + token * CHANNELS + ch,
            tl.where(v, activated + res, 0.0),
            mask=ch_mask,
        )

        if HAS_INTERMEDIATE and STATE_LEN > 0:
            col_2d = step + 1 + state_col
            from_state_2d = col_2d < STATE_LEN
            s_2d = tl.load(
                state_ptr
                + slot * state_stride0
                + ch[:, None] * state_stride1
                + col_2d * state_stride2,
                mask=sc_mask & from_state_2d & state_read_valid,
                other=0.0,
            ).to(x_ptr.dtype.element_ty)
            x_2d = tl.load(
                x_ptr + (req * WIDTH + col_2d - STATE_LEN) * CHANNELS + ch[:, None],
                mask=sc_mask & ~from_state_2d,
                other=0.0,
            )
            win = tl.where(v, tl.where(from_state_2d, s_2d, x_2d), 0)
            tl.store(
                intermediate_ptr
                + cache_row * cache_stride0
                + tl.full((), step, tl.int64) * cache_stride1
                + ch[:, None] * cache_stride2
                + state_col * cache_stride3,
                win,
                mask=sc_mask,
            )


def can_fuse_qwen4_verify_conv(
    x,
    residual,
    weight,
    state,
    state_indices,
    valid,
    width,
    dilation,
    intermediate,
    *,
    intermediate_state_indices: torch.Tensor | None = None,
):
    return (
        _IS_NVIDIA_CUDA
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] > 0
        and x.is_contiguous()
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
        and residual.is_contiguous()
        and isinstance(width, int)
        and 0 < width <= 32
        and x.shape[0] == state_indices.numel() * width
        and state_indices.ndim == 1
        and state_indices.dtype in (torch.int32, torch.int64)
        and state_indices.device == x.device
        and valid.shape == (x.shape[0],)
        and valid.dtype == torch.bool
        and valid.device == x.device
        and valid.is_contiguous()
        and state.ndim == 3
        and state.shape[0] > 0
        and state.shape[1] == x.shape[1]
        and state.device == x.device
        and state.dtype in (torch.bfloat16, torch.float32)
        and 0 <= state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and weight.ndim == 3
        and weight.shape[:2] == (x.shape[1], 1)
        and weight.shape[2] >= 1
        and weight.device == x.device
        and weight.dtype in (x.dtype, torch.float32)
        and isinstance(dilation, int)
        and dilation > 0
        and state.shape[2] == (weight.shape[2] - 1) * dilation
        and (
            intermediate is None
            or (
                intermediate.ndim == 4
                and intermediate.shape[0] >= state_indices.numel()
                and intermediate.shape[1] >= width
                and intermediate.shape[2:] == state.shape[1:]
                and intermediate.device == x.device
                and intermediate.dtype in (torch.bfloat16, torch.float32)
            )
        )
        and (
            intermediate_state_indices is None
            or (
                intermediate_state_indices.shape == state_indices.shape
                and intermediate_state_indices.dtype in (torch.int32, torch.int64)
                and intermediate_state_indices.device == x.device
            )
        )
    )


def fused_qwen4_verify_conv(
    x,
    residual,
    weight,
    state,
    state_indices,
    valid,
    width,
    dilation,
    intermediate,
    *,
    intermediate_state_indices: torch.Tensor | None = None,
):
    """Verify a draft block, fuse SiLU + residual, and save step windows."""
    if not can_fuse_qwen4_verify_conv(
        x,
        residual,
        weight,
        state,
        state_indices,
        valid,
        width,
        dilation,
        intermediate,
        intermediate_state_indices=intermediate_state_indices,
    ):
        raise ValueError("unsupported input for Qwen4 PLE verify convolution")
    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    requests = state_indices.numel()
    channels, state_len = state.shape[1:]
    block_channels = 64
    _qwen4_verify_conv_kernel[(requests, triton.cdiv(channels, block_channels))](
        x,
        residual,
        weight,
        state,
        state_indices,
        intermediate_state_indices,
        valid,
        intermediate if intermediate is not None else x,
        output,
        state.shape[0],
        intermediate.shape[0] if intermediate is not None else 0,
        *state.stride(),
        weight.stride(0),
        weight.stride(2),
        state_indices.stride(0),
        intermediate_state_indices.stride(0)
        if intermediate_state_indices is not None
        else 0,
        *(intermediate.stride() if intermediate is not None else (0, 0, 0, 0)),
        CHANNELS=channels,
        WIDTH=width,
        KERNEL_SIZE=weight.shape[2],
        DILATION=dilation,
        STATE_LEN=state_len,
        HAS_INTERMEDIATE=intermediate is not None,
        HAS_INTERMEDIATE_INDICES=intermediate_state_indices is not None,
        BLOCK_CHANNELS=block_channels,
        BLOCK_STATE_LEN=max(1, triton.next_power_of_2(state_len)),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
