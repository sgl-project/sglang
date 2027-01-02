"""Prepare one Ling CSA speculative window per CTA, before accept lengths exist."""

import torch
import triton
import triton.language as tl


@triton.jit
def _stash_pooled(
    POOLED, CACHE, SLOTS, ACTIVE, VALID, WIDTH: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    if tl.load(ACTIVE + row) & tl.load(VALID + row):
        slot = tl.load(SLOTS + row).to(tl.int64)
        col = tl.arange(0, TILE)
        values = tl.load(POOLED + row * WIDTH + col, col < WIDTH, other=0)
        tl.store(CACHE + slot * WIDTH + col, values, col < WIDTH)


@triton.jit
def _prepare_verify_members_kernel(
    KEY,
    GATE,
    POS,
    BIAS,
    SLOTS,
    PREFIXES,
    GENERATIONS,
    ACTIVE,
    P_KEY,
    P_GATE,
    P_ANCHOR,
    P_COUNT,
    P_PREFIX,
    P_GEN,
    W_KEY,
    W_GATE,
    W_POS,
    W_GEN,
    TABLE,
    KEYS,
    LOGITS,
    ANCHORS,
    OUT_SLOTS,
    COMPLETE,
    VALID,
    KEY_STRIDES: tl.constexpr,
    GATE_STRIDES: tl.constexpr,
    POS_STRIDES: tl.constexpr,
    BIAS_STRIDES: tl.constexpr,
    META_STRIDES: tl.constexpr,
    TABLE_STRIDES: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    AXES: tl.constexpr,
    GROUPS: tl.constexpr,
    ROW_TILE: tl.constexpr,
    AXIS_TILE: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    active = tl.load(ACTIVE + row * META_STRIDES[3])
    slot = tl.where(active, tl.load(SLOTS + row * META_STRIDES[0]), 0).to(tl.int64)
    prefix = tl.load(PREFIXES + row * META_STRIDES[1]).to(tl.int64)
    gen = tl.load(GENERATIONS + row * META_STRIDES[2])
    valid_slot = (slot >= 0) & (slot < NUM_SLOTS) & ((~active) | (slot > 0))
    slot = tl.where(valid_slot, slot, 0)
    # R is a power of two. Also match torch.remainder on padding sentinels.
    carried = prefix & (R - 1)
    continuous = (
        (tl.load(P_PREFIX + slot) == prefix)
        & (tl.load(P_COUNT + slot) == carried)
        & (tl.load(P_GEN + slot) == gen)
    )
    valid = valid_slot & (tl.load(W_GEN + slot) < 0)
    valid &= (~active) | ((prefix >= 0) & ((prefix % 64 == 0) | continuous))

    i = tl.arange(0, ROW_TILE)
    d = tl.arange(0, D)
    axis = tl.arange(0, AXIS_TILE)
    in_row = row * W + i
    stage = valid & active & (i < W)
    wk = (slot * W + i[:, None]) * D + d[None, :]
    staged_keys = tl.load(
        KEY + in_row[:, None] * KEY_STRIDES[0] + d[None, :] * KEY_STRIDES[1],
        i[:, None] < W,
        other=0,
    )
    tl.store(W_KEY + wk, staged_keys, stage[:, None])
    if HAS_GATE:
        staged_gates = tl.load(
            GATE + in_row[:, None] * GATE_STRIDES[0] + d[None, :] * GATE_STRIDES[1],
            i[:, None] < W,
            other=0,
        ).to(tl.bfloat16)
        tl.store(W_GATE + wk, staged_gates, stage[:, None])
    positions = tl.load(
        POS + in_row[:, None] * POS_STRIDES[0] + axis[None, :] * POS_STRIDES[1],
        (i[:, None] < W) & (axis[None, :] < AXES),
        other=0,
    )
    tl.store(
        W_POS + (slot * W + i[:, None]) * AXES + axis[None, :],
        positions,
        stage[:, None] & (axis[None, :] < AXES),
    )
    # Finish checking the old generation on all warps before publishing the new one.
    tl.debug_barrier()
    # Multiple graph-padding rows share slot zero. Its generation stays empty.
    tl.store(W_GEN + slot, gen, valid & active)

    # Flatten all candidate blocks for this request. Incomplete candidates
    # retain the reference's clamped values; COMPLETE controls visibility.
    old = i < carried
    new_row = row * W + tl.minimum(tl.maximum(i - carried, 0), W - 1)
    pi = (slot * R + tl.minimum(i, R - 1))[:, None] * D + d[None, :]
    old_keys = tl.load(P_KEY + pi, old[:, None], other=0)
    new_keys = tl.load(
        KEY + new_row[:, None] * KEY_STRIDES[0] + d[None, :] * KEY_STRIDES[1]
    )
    out = (row * GROUPS * R + i[:, None]) * D + d[None, :]
    tl.store(
        KEYS + out, tl.where(old[:, None], old_keys, new_keys), i[:, None] < GROUPS * R
    )
    logits = tl.full((ROW_TILE, D), 0, tl.float32)
    if HAS_GATE:
        old_gate = tl.load(P_GATE + pi, old[:, None], other=0)
        new_gate = tl.load(
            GATE + new_row[:, None] * GATE_STRIDES[0] + d[None, :] * GATE_STRIDES[1]
        ).to(tl.bfloat16)
        logits = tl.where(old[:, None], old_gate, new_gate).to(tl.float32)
    if HAS_BIAS:
        logits += tl.load(
            BIAS + (i % R)[:, None] * BIAS_STRIDES[0] + d[None, :] * BIAS_STRIDES[1]
        ).to(tl.float32)
    tl.store(LOGITS + out, logits, i[:, None] < GROUPS * R)

    for g in tl.static_range(GROUPS):
        group_row = row * GROUPS + g
        start = g * R - carried
        t = row * W + tl.minimum(tl.maximum(start, 0), W - 1)
        anchor = tl.where(
            start < 0,
            tl.load(P_ANCHOR + slot * AXES + axis, axis < AXES, other=0),
            tl.load(
                POS + t * POS_STRIDES[0] + axis * POS_STRIDES[1], axis < AXES, other=0
            ),
        )
        # Directly produce contiguous [axes, blocks] for mRoPE.
        tl.store(
            ANCHORS + axis * (tl.num_programs(0) * GROUPS) + group_row,
            anchor,
            axis < AXES,
        )
        complete = active & (start + R <= W)
        col = tl.where(complete, prefix + start, 0)
        col_ok = (col >= 0) & (col < TABLE_COLS)
        valid &= col_ok
        token_slot = tl.load(
            TABLE + slot * TABLE_STRIDES[0] + col * TABLE_STRIDES[1], col_ok, other=0
        )
        tl.store(OUT_SLOTS + group_row, token_slot)
        tl.store(COMPLETE + group_row, complete)
    tl.store(VALID + row, valid)


def prepare_verify_members(
    raw_key,
    raw_gate,
    position_bias,
    token_positions,
    metadata,
    pending,
    workspace,
    req_to_token,
    ratio,
):
    """The cache allocator owns contiguous BF16 [slot, member, dim] arrays."""
    slots = metadata.request_slots
    bs, window = slots.numel(), workspace.window
    rows, dim = raw_key.shape
    axes = token_positions.shape[1]
    groups = triton.cdiv(window, ratio)
    if rows != bs * window or workspace.positions.shape[2] != axes:
        raise ValueError("Ling CSA verify workspace and input window shapes disagree")
    if raw_gate is not None and (
        raw_gate.shape != raw_key.shape
        or pending.raw_gate is None
        or workspace.raw_gate is None
    ):
        raise ValueError("Ling CSA verify gates must match the key and cache layouts")
    if position_bias is not None and position_bias.shape != (ratio, dim):
        raise ValueError("Ling CSA APE must have shape [compress_ratio, head_dim]")

    keys = raw_key.new_empty((bs * groups, ratio, dim))
    logits = torch.empty_like(keys, dtype=torch.float32)
    anchors = workspace.positions.new_empty((axes, bs * groups))
    token_slots = slots.new_empty(bs * groups, dtype=torch.int64)
    complete = slots.new_empty(bs * groups, dtype=torch.bool)
    valid = slots.new_empty(bs, dtype=torch.bool)
    vectors = (
        slots,
        metadata.prefix_lens,
        metadata.request_generations,
        metadata.active_request_mask,
    )
    _prepare_verify_members_kernel[(bs,)](
        raw_key,
        raw_gate,
        token_positions,
        position_bias,
        *vectors,
        pending.raw_key,
        pending.raw_gate,
        pending.block_start_position,
        pending.valid_count,
        pending.expected_prefix,
        pending.generation,
        workspace.raw_key,
        workspace.raw_gate,
        workspace.positions,
        workspace.generation,
        req_to_token,
        keys,
        logits,
        anchors,
        token_slots,
        complete,
        valid,
        raw_key.stride(),
        raw_gate.stride() if raw_gate is not None else (0, 0),
        token_positions.stride(),
        position_bias.stride() if position_bias is not None else (0, 0),
        tuple(v.stride(0) for v in vectors),
        req_to_token.stride(),
        min(
            req_to_token.shape[0], pending.raw_key.shape[0], workspace.raw_key.shape[0]
        ),
        req_to_token.shape[1],
        ratio,
        window,
        dim,
        axes,
        groups,
        triton.next_power_of_2(groups * ratio),
        triton.next_power_of_2(axes),
        raw_gate is not None,
        position_bias is not None,
    )
    torch._assert_async(
        valid.all(),
        "Ling CSA verify has a live stash, stale pending history or invalid slot",
    )
    # Commit can reorder requests. Keep the exact rounded keys by request slot
    # rather than repeating the FP32 softmax and reduction after acceptance.
    pooled = (torch.softmax(logits, dim=1) * keys).sum(dim=1).to(keys.dtype)
    _stash_pooled[(bs,)](
        pooled,
        workspace.pooled,
        slots.contiguous(),
        metadata.active_request_mask.contiguous(),
        valid,
        groups * dim,
        triton.next_power_of_2(groups * dim),
    )
    return pooled, anchors[0] if axes == 1 else anchors, token_slots, complete
