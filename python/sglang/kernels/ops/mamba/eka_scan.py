"""EKA-1 selective scan with a BF16 state transition at every token."""

import torch
import triton
import triton.language as tl


@triton.jit
def _eka_scan(
    XBC,
    Delta,
    Decay,
    D,
    State,
    Slots,
    Starts,
    HasPrefix,
    TrackSlots,
    TrackLengths,
    Y,
    num_prefills,
    num_prefill_tokens,
    stride_x,
    stride_state,
    stride_y,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if slot < 0:
        return
    head = tl.program_id(1)
    channel = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, SIZE)
    offset = (head * DIM + channel[:, None]) * SIZE + k[None, :]
    state_ptr = State + slot.to(tl.int64) * stride_state + offset
    start = num_prefill_tokens + row - num_prefills
    end = start + 1
    initial = True
    if Starts is not None:
        if row < num_prefills:
            start = tl.load(Starts + row)
            end = tl.load(Starts + row + 1)
            initial = tl.load(HasPrefix + row)
    state = tl.load(state_ptr, mask=initial, other=0.0)
    if TrackSlots is not None:
        dst = tl.load(TrackSlots + row, mask=row < num_prefills, other=-1)
        snapshot = tl.load(TrackLengths + row, mask=dst >= 0, other=0)
    skip = tl.load(D + head)
    group = head // (HEADS // GROUPS)
    for t in range(start, end):
        token = t.to(tl.int64)
        values = XBC + token * stride_x
        x = tl.load(values + head * DIM + channel)
        b = tl.load(values + HEADS * DIM + group * SIZE + k)
        c = tl.load(values + HEADS * DIM + (GROUPS + group) * SIZE + k)
        delta = tl.load(Delta + token * HEADS + head)
        decay = tl.load(Decay + token * HEADS + head)

        # Round each product except decay to BF16.
        # A chunkwise FP32 scan changes the next state and can flip routing.
        drive = (delta * b).to(tl.bfloat16)
        update = (drive[None, :] * x[:, None]).to(tl.bfloat16)
        state = (state.to(tl.float32) * decay + update).to(tl.bfloat16)
        product = (state * c[None, :]).to(tl.bfloat16)
        # PyTorch adds eight adjacent values in FP32 before warp reduction.
        # Pairwise sums can change expert selection.
        vec = tl.reshape(product.to(tl.float32), (BLOCK, SIZE // 8, 2, 2, 2))
        even, odd = tl.split(vec)
        p04, p26 = tl.split(even)
        p15, p37 = tl.split(odd)
        p0, p4 = tl.split(p04)
        p1, p5 = tl.split(p15)
        p2, p6 = tl.split(p26)
        p3, p7 = tl.split(p37)
        y = tl.sum(p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7, 1).to(tl.bfloat16)
        out_row = (head * DIM + channel).to(tl.int64)
        tl.store(Y + out_row * stride_y + t, y + x * skip)
        if TrackSlots is not None:
            if (dst >= 0) & (t + 1 - start == snapshot):
                tl.store(State + dst.to(tl.int64) * stride_state + offset, state)
    tl.store(state_ptr, state)


def eka_scan(
    xbc: torch.Tensor,
    delta: torch.Tensor,
    decay: torch.Tensor,
    skip: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    num_prefill_tokens: int,
    starts: torch.Tensor | None,
    has_prefix: torch.Tensor | None,
    track_slots: torch.Tensor | None,
    track_lengths: torch.Tensor | None,
) -> torch.Tensor:
    """Update live BF16 states and optional prefix checkpoints, skipping padding."""
    _, heads, dim, size = state.shape
    groups = (xbc.shape[1] - heads * dim) // (2 * size)
    assert state.dtype == torch.bfloat16 and state[0].is_contiguous()
    assert xbc.stride(1) == 1 and delta.is_contiguous() and decay.is_contiguous()
    assert dim % 16 == 0 and size == 128
    assert heads % groups == 0 and xbc.shape[1] == heads * dim + 2 * groups * size
    out = xbc.new_zeros((heads * dim, len(xbc)))
    _eka_scan[(len(slots), heads, dim // 16)](
        xbc,
        delta,
        decay,
        skip.contiguous(),
        state,
        slots.contiguous(),
        starts.contiguous() if starts is not None else None,
        has_prefix.contiguous() if has_prefix is not None else None,
        track_slots.contiguous() if track_slots is not None else None,
        track_lengths.contiguous() if track_lengths is not None else None,
        out,
        len(starts) - 1 if starts is not None else 0,
        num_prefill_tokens,
        xbc.stride(0),
        state.stride(0),
        out.stride(0),
        heads,
        dim,
        groups,
        size,
        16,
        enable_fp_fusion=False,
    )
    return out.T
