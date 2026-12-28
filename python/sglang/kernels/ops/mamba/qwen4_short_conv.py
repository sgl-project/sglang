from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32, silu_f32

# The decode and varlen kernels use NVIDIA PTX primitives (silu_f32) and
# register as CUDA_ONLY.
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


def _has_valid_state_strides(state: torch.Tensor) -> bool:
    """Return whether 3D ``[slots, channels, state_len]`` state has non-overlapping strides."""
    if state.shape[2] == 0:
        return True
    s0, s1, s2 = state.stride()
    return s2 > 0 and s1 >= state.shape[2] * s2 and s0 >= state.shape[1] * s1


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

    conv = _round_bf16(acc)
    out = _silu_bf16(conv)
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
    """Return whether decode short-conv + SiLU (+ residual) can use one kernel.

    ``float32`` weights and states are cast to ``x.dtype`` (``bfloat16``), matching
    the native PyTorch fallback. Callers pass valid slot indices in
    ``[0, state.shape[0])`` (slot 0 is reserved for read-only padding); kernel
    bounds checks on out-of-range indices are defense-in-depth memory safety.
    """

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
        and _has_valid_state_strides(state)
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
    out = _round_bf16(acc)
    if APPLY_SILU:
        out = _silu_bf16(out)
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
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
    *,
    track_indices: torch.Tensor | None = None,
    track_offsets: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
) -> bool:
    """Return whether ordinary PLE prefill can use the packed CUDA path.

    ``float32`` weights and states are cast to ``x.dtype`` (``bfloat16``), matching
    the native PyTorch fallback. Callers pass valid slot indices in
    ``[0, state.shape[0])`` (slot 0 is reserved for read-only padding); kernel
    bounds checks on out-of-range indices are defense-in-depth memory safety.
    """

    requests = state_indices.shape[0] if state_indices.ndim == 1 else -1
    has_track = track_indices is not None or track_offsets is not None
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
        and _has_valid_state_strides(state)
        and isinstance(dilation, int)
        and dilation > 0
        and state.shape[2] == (weight.shape[2] - 1) * dilation
        and state_indices.device == x.device
        and state_indices.dtype == torch.int64
        and state_indices.ndim == 1
        and (requests > 0 or x.shape[0] == 0)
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
        and (
            not has_track
            or (
                track_indices is not None
                and track_offsets is not None
                and track_indices.device == x.device
                and track_offsets.device == x.device
                and track_indices.dtype == torch.int64
                and track_offsets.dtype == torch.int64
                and track_indices.shape == state_indices.shape
                and track_offsets.shape == state_indices.shape
                and track_indices.is_contiguous()
                and track_offsets.is_contiguous()
            )
        )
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
            valid_tokens is None
            or (
                valid_tokens.device == x.device
                and valid_tokens.dtype == torch.bool
                and valid_tokens.shape == (x.shape[0],)
                and valid_tokens.is_contiguous()
            )
        )
    )


def fused_qwen4_varlen_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
    *,
    track_indices: torch.Tensor | None = None,
    track_offsets: torch.Tensor | None = None,
    apply_silu: bool = False,
    residual: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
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
    unique, and the two sets of nonzero slots are disjoint. Slot zero and
    out-of-range/negative sentinel slots are never written. These value-level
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
        track_indices=track_indices,
        track_offsets=track_offsets,
        residual=residual,
        valid_tokens=valid_tokens,
    ):
        raise ValueError("unsupported input for Qwen4 packed-varlen convolution")
    has_track = track_indices is not None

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
            BLOCK_STATE_LEN=max(1, triton.next_power_of_2(state_len)),
        )
    return output


@triton.jit
def _qwen4_verify_conv_prepare_kernel(
    x_ptr,
    state_ptr,
    indices_ptr,
    intermediate_indices_ptr,
    valid_ptr,
    conv_ptr,
    intermediate_ptr,
    state_stride0,
    state_stride1,
    state_stride2,
    index_stride,
    intermediate_index_stride,
    cache_stride0,
    cache_stride1,
    cache_stride2,
    cache_stride3,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    STATE_LEN: tl.constexpr,
    HAS_INTERMEDIATE: tl.constexpr,
    HAS_INTERMEDIATE_INDICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(indices_ptr + req * index_stride)
    channel = offsets // (STATE_LEN + WIDTH)
    col = offsets % (STATE_LEN + WIDTH)
    mask = channel < CHANNELS
    state = tl.load(
        state_ptr
        + slot * state_stride0
        + channel * state_stride1
        + col * state_stride2,
        mask & (col < STATE_LEN),
        other=0,
    ).to(x_ptr.dtype.element_ty)
    x = tl.load(
        x_ptr + (req * WIDTH + col - STATE_LEN) * CHANNELS + channel,
        mask & (col >= STATE_LEN),
        other=0,
    )
    tl.store(
        conv_ptr + req * CHANNELS * (STATE_LEN + WIDTH) + offsets,
        tl.where(col < STATE_LEN, state, x),
        mask,
    )
    if HAS_INTERMEDIATE and STATE_LEN > 0:
        cache_row = req
        if HAS_INTERMEDIATE_INDICES:
            cache_row = tl.load(
                intermediate_indices_ptr + req * intermediate_index_stride
            ).to(tl.int64)
        step = offsets // (CHANNELS * STATE_LEN)
        channel = (offsets // STATE_LEN) % CHANNELS
        state_col = offsets % STATE_LEN
        col = step + 1 + state_col
        mask = step < WIDTH
        valid = tl.load(valid_ptr + req * WIDTH + step, mask, other=0)
        state = tl.load(
            state_ptr
            + slot * state_stride0
            + channel * state_stride1
            + col * state_stride2,
            mask & (col < STATE_LEN),
            other=0,
        ).to(x_ptr.dtype.element_ty)
        x = tl.load(
            x_ptr + (req * WIDTH + col - STATE_LEN) * CHANNELS + channel,
            mask & (col >= STATE_LEN),
            other=0,
        )
        value = tl.where(valid, tl.where(col < STATE_LEN, state, x), 0)
        tl.store(
            intermediate_ptr
            + cache_row * cache_stride0
            + step * cache_stride1
            + channel * cache_stride2
            + state_col * cache_stride3,
            value,
            mask,
        )


@triton.jit
def _qwen4_verify_conv_finish_kernel(
    conv_ptr,
    residual_ptr,
    valid_ptr,
    output_ptr,
    num_elements,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_elements
    token = offsets // CHANNELS
    channel = offsets % CHANNELS
    req = token // WIDTH
    step = token % WIDTH
    conv = tl.load(
        conv_ptr + (req * CHANNELS + channel) * WIDTH + step, mask, other=0
    ).to(tl.float32)
    activated = round_bf16_to_fp32(conv * tl.sigmoid(conv))
    residual = tl.load(residual_ptr + offsets, mask, other=0).to(tl.float32)
    valid = tl.load(valid_ptr + token, mask, other=0)
    tl.store(output_ptr + offsets, tl.where(valid, activated + residual, 0), mask)


def can_fuse_qwen4_verify_conv(
    x, residual, weight, state, state_indices, valid, width, dilation, intermediate
):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
        and residual.is_contiguous()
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
        and state.shape[1] == x.shape[1]
        and state.device == x.device
        and state.dtype in (torch.bfloat16, torch.float32)
        and 0 <= state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and weight.ndim == 3
        and weight.shape[:2] == (x.shape[1], 1)
        and weight.device == x.device
        and weight.dtype == x.dtype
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
    """Verify a draft block and save step windows in request or batch rows."""
    if not can_fuse_qwen4_verify_conv(
        x, residual, weight, state, state_indices, valid, width, dilation, intermediate
    ):
        raise ValueError("unsupported input for Qwen4 PLE verify convolution")
    if intermediate_state_indices is not None and (
        intermediate_state_indices.shape != state_indices.shape
        or intermediate_state_indices.dtype not in (torch.int32, torch.int64)
        or intermediate_state_indices.device != x.device
    ):
        raise ValueError("invalid intermediate state indices for Qwen4 PLE verify")
    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    requests = state_indices.numel()
    channels, state_len = state.shape[1:]
    conv_input = torch.empty(
        (requests, channels, state_len + width), dtype=x.dtype, device=x.device
    )
    work = channels * max(
        state_len + width, width * state_len if intermediate is not None else 0
    )
    _qwen4_verify_conv_prepare_kernel[(requests, triton.cdiv(work, 256))](
        x,
        state,
        state_indices,
        intermediate_state_indices,
        valid,
        conv_input,
        intermediate if intermediate is not None else x,
        *state.stride(),
        state_indices.stride(0),
        intermediate_state_indices.stride(0)
        if intermediate_state_indices is not None
        else 0,
        *(intermediate.stride() if intermediate is not None else (0, 0, 0, 0)),
        CHANNELS=channels,
        WIDTH=width,
        STATE_LEN=state_len,
        HAS_INTERMEDIATE=intermediate is not None,
        HAS_INTERMEDIATE_INDICES=intermediate_state_indices is not None,
        BLOCK=256,
    )
    conv = torch.nn.functional.conv1d(
        conv_input, weight, dilation=dilation, groups=channels
    )
    _qwen4_verify_conv_finish_kernel[(triton.cdiv(x.numel(), 256),)](
        conv,
        residual,
        valid,
        output,
        x.numel(),
        CHANNELS=channels,
        WIDTH=width,
        BLOCK=256,
        enable_fp_fusion=False,
    )
    return output
