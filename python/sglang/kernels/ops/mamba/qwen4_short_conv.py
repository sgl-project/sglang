from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import silu_f32

# The verify kernel uses NVIDIA PTX primitives (silu_f32) and registers as CUDA_ONLY.
_IS_NVIDIA_CUDA = torch.version.cuda is not None and torch.version.hip is None
_QWEN4_MAX_SHORT_CONV_STATE_LEN = 16


@triton.jit
def _round_bf16(x):
    """Hardware RNE round fp32 -> bf16 -> fp32 (preserves NaN bit patterns)."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _silu_bf16(x):
    """Match PyTorch CUDA bf16 F.silu bit-for-bit on normal values, NaN, and +/-inf."""
    out = _round_bf16(silu_f32(x))
    # silu_f32 calls cuda_expf (cvt.sat.f32.f32 clamps NaN to 0 and +inf to finite);
    # match ATen F.silu(NaN) = NaN and F.silu(-inf) = NaN explicitly.
    return tl.where((x != x) | (x == float("-inf")), float("nan"), out)


def _has_valid_intermediate_strides(
    intermediate: torch.Tensor,
    width: int,
    channels: int,
    state_len: int,
) -> bool:
    """Return whether 4D ``[rows, width, channels, state_len]`` cache is non-overlapping."""
    if state_len == 0:
        return True
    s0, s1, s2, s3 = intermediate.stride()
    return s3 > 0 and s2 >= state_len * s3 and s1 >= channels * s2 and s0 >= width * s1


@triton.jit
def _qwen4_short_conv_state_kernel(
    state_ptr,
    state_indices_ptr,
    x_ptr,
    conv_input_ptr,
    num_tokens,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)[:, None]
    state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
    channel_mask = (token < num_tokens) & (channel < CHANNELS)
    state_mask = channel_mask & (state_col < STATE_LEN)
    state_index = tl.load(state_indices_ptr + token, mask=token < num_tokens, other=0)
    state_base = state_index * CHANNELS * STATE_LEN
    state_offset = state_base + channel * STATE_LEN + state_col
    output_base = token * CHANNELS * (STATE_LEN + 1)
    output_offset = output_base + channel * (STATE_LEN + 1) + state_col

    # Materialize every old state value before advancing the in-place cache,
    # so the convolution input equals the native index_select + cat result.
    old_state = tl.load(state_ptr + state_offset, mask=state_mask, other=0.0)
    tl.store(conv_input_ptr + output_offset, old_state, mask=state_mask)
    x = tl.load(x_ptr + token * CHANNELS + channel, mask=channel_mask, other=0.0)
    tl.store(
        conv_input_ptr + output_base + channel * (STATE_LEN + 1) + STATE_LEN,
        x,
        mask=channel_mask,
    )
    tl.debug_barrier()

    # Slot 0 is the CUDA-graph padding slot and may appear in several rows;
    # its post-step value is unobservable, so skip it to avoid duplicate writers.
    update_mask = state_mask & (state_col < STATE_LEN - 1) & (state_index != 0)
    next_value = tl.load(
        conv_input_ptr + output_offset + 1, mask=update_mask, other=0.0
    )
    tl.store(state_ptr + state_offset, next_value, mask=update_mask)
    tl.store(
        state_ptr + state_base + channel * STATE_LEN + STATE_LEN - 1,
        x,
        mask=channel_mask & (state_index != 0),
    )


def can_fuse_qwen4_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> bool:
    """Return whether decode state movement can use the exact fused kernel."""

    return (
        state.is_cuda
        and state.dtype in (torch.bfloat16, torch.float16)
        and state.dim() == 3
        and state.is_contiguous()
        and 0 < state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and state_indices.is_cuda
        and state_indices.dtype == torch.long
        and state_indices.dim() == 1
        and state_indices.is_contiguous()
        and x.is_cuda
        and x.dtype == state.dtype
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape == (state_indices.shape[0], state.shape[1])
    )


def fused_qwen4_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Build ``[selected state, x]`` and advance real decode slots in one launch."""

    if not can_fuse_qwen4_short_conv_state(state, state_indices, x):
        raise ValueError("unsupported input for fused Qwen4 short-conv state")
    state_len = state.shape[2]
    conv_input = torch.empty(
        (x.shape[0], x.shape[1], state_len + 1),
        dtype=x.dtype,
        device=x.device,
    )
    if x.shape[0]:
        block_channels = 128
        block_state_len = triton.next_power_of_2(state_len)
        _qwen4_short_conv_state_kernel[
            (x.shape[0], triton.cdiv(x.shape[1], block_channels))
        ](
            state,
            state_indices,
            x,
            conv_input,
            x.shape[0],
            CHANNELS=state.shape[1],
            STATE_LEN=state_len,
            BLOCK_CHANNELS=block_channels,
            BLOCK_STATE_LEN=block_state_len,
            num_warps=8,
        )
    return conv_input


@triton.jit(do_not_specialize=["num_tokens"])
def _qwen4_varlen_conv_kernel(
    x_ptr,
    weight_ptr,
    state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    req_indices_ptr,
    token_offsets_ptr,
    output_ptr,
    num_tokens,
    CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    mask = (token < num_tokens) & (channel < CHANNELS)
    req = tl.load(req_indices_ptr + token, mask=token < num_tokens, other=0)
    token_offset = tl.load(token_offsets_ptr + token, mask=token < num_tokens, other=0)
    seq_start = tl.load(query_start_loc_ptr + req, mask=token < num_tokens, other=0)
    state_index = tl.load(state_indices_ptr + req, mask=token < num_tokens, other=0)
    acc = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
    for weight_col in tl.static_range(0, KERNEL_SIZE):
        source_col = token_offset - (KERNEL_SIZE - 1 - weight_col) * DILATION
        from_tokens = source_col >= 0
        token_value = tl.load(
            x_ptr + (seq_start + source_col) * CHANNELS + channel,
            mask=mask & from_tokens,
            other=0.0,
        ).to(tl.float32)
        state_value = tl.load(
            state_ptr
            + state_index * CHANNELS * STATE_LEN
            + channel * STATE_LEN
            + STATE_LEN
            + source_col,
            mask=mask & ~from_tokens,
            other=0.0,
        ).to(x_ptr.dtype.element_ty)
        state_value = state_value.to(tl.float32)
        weight = tl.load(
            weight_ptr + channel * KERNEL_SIZE + weight_col,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += tl.where(from_tokens, token_value, state_value) * weight
    tl.store(output_ptr + token * CHANNELS + channel, acc, mask=mask)


@triton.jit
def _qwen4_varlen_state_writeback_kernel(
    x_ptr,
    state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    track_indices_ptr,
    track_offsets_ptr,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    req = tl.program_id(0)
    channel_1d = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    channel = channel_1d[:, None]
    state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
    channel_mask_1d = channel_1d < CHANNELS
    channel_mask = channel_mask_1d[:, None]
    state_mask = channel_mask & (state_col < STATE_LEN)
    state_index = tl.load(state_indices_ptr + req)
    seq_start = tl.load(query_start_loc_ptr + req)
    length = tl.load(query_start_loc_ptr + req + 1) - seq_start
    state_base = state_index * CHANNELS * STATE_LEN

    # A row can shift by less than STATE_LEN, so every old value must be
    # materialized before this program starts overwriting the in-place slot.
    old_state = tl.load(
        state_ptr + state_base + channel * STATE_LEN + state_col,
        mask=state_mask,
        other=0.0,
    ).to(x_ptr.dtype.element_ty)
    tl.debug_barrier()

    for output_col in tl.static_range(0, STATE_LEN):
        source_col = length - STATE_LEN + output_col
        old_col = STATE_LEN + source_col
        old_value = tl.sum(tl.where(state_col == old_col, old_state, 0.0), axis=1)
        token_value = tl.load(
            x_ptr + (seq_start + source_col) * CHANNELS + channel_1d,
            mask=channel_mask_1d & (source_col >= 0),
            other=0.0,
        )
        value = tl.where(source_col >= 0, token_value, old_value)
        tl.store(
            state_ptr + state_base + channel_1d * STATE_LEN + output_col,
            value,
            mask=channel_mask_1d & (length > 0) & (state_index != 0),
        )

    if HAS_TRACK:
        track_index = tl.load(track_indices_ptr + req)
        track_offset = tl.load(track_offsets_ptr + req)
        track_base = track_index * CHANNELS * STATE_LEN
        for output_col in tl.static_range(0, STATE_LEN):
            source_col = track_offset - STATE_LEN + output_col
            old_col = STATE_LEN + source_col
            old_value = tl.sum(tl.where(state_col == old_col, old_state, 0.0), axis=1)
            token_value = tl.load(
                x_ptr + (seq_start + source_col) * CHANNELS + channel_1d,
                mask=channel_mask_1d & (source_col >= 0),
                other=0.0,
            )
            value = tl.where(source_col >= 0, token_value, old_value)
            tl.store(
                state_ptr + track_base + channel_1d * STATE_LEN + output_col,
                value,
                mask=channel_mask_1d & (length > 0) & (track_index != 0),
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
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.ndim == 3
        and weight.shape[:2] == (x.shape[1], 1)
        and weight.is_contiguous()
        and state.device == x.device
        and state.dtype in (torch.bfloat16, torch.float32)
        and state.ndim == 3
        and state.shape[1] == x.shape[1]
        and 0 < state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and state.is_contiguous()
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

    output = torch.empty_like(x)
    block_channels = 128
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
            output,
            x.shape[0],
            CHANNELS=x.shape[1],
            KERNEL_SIZE=weight.shape[2],
            DILATION=dilation,
            STATE_LEN=state.shape[2],
            BLOCK_CHANNELS=block_channels,
        )

    requests = state_indices.shape[0]
    if requests:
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
            CHANNELS=x.shape[1],
            STATE_LEN=state.shape[2],
            HAS_TRACK=has_track,
            BLOCK_CHANNELS=writeback_channels,
            BLOCK_STATE_LEN=triton.next_power_of_2(state.shape[2]),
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

        conv = _round_bf16(acc)
        activated = _silu_bf16(conv)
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
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    valid: torch.Tensor,
    width: int,
    dilation: int,
    intermediate: torch.Tensor | None,
    *,
    intermediate_state_indices: torch.Tensor | None = None,
) -> bool:
    """Return whether target-verify conv + SiLU + residual + window save can fuse.

    ``float32`` weights and states are cast to ``x.dtype`` (``bfloat16``), matching
    the native PyTorch fallback. Callers pass valid slot indices in
    ``[0, state.shape[0])`` and unique ``intermediate_state_indices`` in
    ``[0, intermediate.shape[0])``; kernel bounds checks on out-of-range indices
    are defense-in-depth memory safety.
    """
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
                and _has_valid_intermediate_strides(
                    intermediate, width, state.shape[1], state.shape[2]
                )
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
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    valid: torch.Tensor,
    width: int,
    dilation: int,
    intermediate: torch.Tensor | None,
    *,
    intermediate_state_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify a draft block, fuse SiLU + residual, and save step windows in one launch."""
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
        intermediate_state_indices
        if intermediate_state_indices is not None
        else state_indices,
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
