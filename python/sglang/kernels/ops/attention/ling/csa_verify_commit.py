"""Fuse accepted-window pooling and pending-tail updates for Ling CSA."""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _commit_kernel(
    P_KEY,
    P_GATE,
    P_POS,
    P_COUNT,
    P_PREFIX,
    P_GEN,
    W_KEY,
    W_GATE,
    W_POS,
    W_GEN,
    BIAS,
    SLOTS,
    PREFIXES,
    COMMITS,
    ACTIVE,
    GENERATIONS,
    TABLE,
    OUT_KEY,
    OUT_POS,
    OUT_SLOT,
    OUT_ACTIVE,
    ERRORS,
    TABLE_STRIDE: tl.constexpr,
    TABLE_COL_STRIDE: tl.constexpr,
    BS,
    R: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    AXES: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_A: tl.constexpr,
    WEIGHTED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CHECK_GENERATION: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row).to(tl.int64)
    prefix = tl.load(PREFIXES + row).to(tl.int64)
    enabled = tl.load(ACTIVE + row)
    length = tl.where(enabled, tl.minimum(tl.maximum(tl.load(COMMITS + row), 0), W), 0)
    staged = tl.load(W_GEN + slot)
    identity_ok = staged >= 0
    if CHECK_GENERATION:
        identity_ok = identity_ok & (staged == tl.load(GENERATIONS + row))
    carried = prefix % R
    expected = tl.load(P_PREFIX + slot)
    continuous = (expected == prefix) & (tl.load(P_COUNT + slot) == carried)
    page_aligned = (expected == -1) & (prefix % 64 == 0)
    valid = ((~enabled) | identity_ok) & ((length == 0) | continuous | page_aligned)
    tl.store(ERRORS + row, ~valid)

    members = tl.arange(0, BLOCK_R)
    heads = tl.arange(0, BLOCK_D)
    axes = tl.arange(0, BLOCK_A)
    shape_mask = (members[:, None] < R) & (heads[None, :] < D)
    total = carried + length
    old_anchor = tl.load(P_POS + slot * AXES + axes, axes < AXES, other=0)

    for group in range(GROUPS):
        first = group * R
        complete = valid & (length > 0) & (first + R <= total)
        out_row = row * GROUPS + group
        tl.store(OUT_ACTIVE + out_row, complete)
        if complete:
            offsets = first + members
            from_pending = offsets < carried
            pending_keys = tl.load(
                P_KEY + (slot * R + offsets[:, None]) * D + heads[None, :],
                shape_mask & from_pending[:, None],
                other=0,
            ).to(tl.float32)
            staged_keys = tl.load(
                W_KEY + (slot * W + offsets[:, None] - carried) * D + heads[None, :],
                shape_mask & (~from_pending[:, None]),
                other=0,
            ).to(tl.float32)
            keys = tl.where(from_pending[:, None], pending_keys, staged_keys)
            logits = tl.full((BLOCK_R, BLOCK_D), 0, tl.float32)
            if WEIGHTED:
                pending_gates = tl.load(
                    P_GATE + (slot * R + offsets[:, None]) * D + heads[None, :],
                    shape_mask & from_pending[:, None],
                    other=0,
                ).to(tl.float32)
                staged_gates = tl.load(
                    W_GATE
                    + (slot * W + offsets[:, None] - carried) * D
                    + heads[None, :],
                    shape_mask & (~from_pending[:, None]),
                    other=0,
                ).to(tl.float32)
                logits = tl.where(from_pending[:, None], pending_gates, staged_gates)
            if HAS_BIAS:
                logits += tl.load(
                    BIAS + members[:, None] * D + heads[None, :], shape_mask, other=0
                ).to(tl.float32)
            logits = tl.where(members[:, None] < R, logits, -float("inf"))
            weights = tl.exp(logits - tl.max(logits, axis=0)[None, :])
            weights = weights / tl.sum(weights, axis=0)[None, :]
            pooled = tl.sum(weights * keys, axis=0)
            tl.store(OUT_KEY + out_row * D + heads, pooled, heads < D)
            if first < carried:
                anchor = old_anchor
            else:
                anchor = tl.load(
                    W_POS + (slot * W + first - carried) * AXES + axes,
                    axes < AXES,
                    other=0,
                )
            token_slot = tl.load(
                TABLE
                + slot * TABLE_STRIDE
                + (prefix - carried + first) * TABLE_COL_STRIDE
            ).to(tl.int64)
        else:
            tl.store(OUT_KEY + out_row * D + heads, 0, heads < D)
            anchor = tl.full((BLOCK_A,), 0, tl.int64)
            token_slot = tl.full((), 0, tl.int64)
        tl.store(OUT_POS + axes * (BS * GROUPS) + out_row, anchor, axes < AXES)
        tl.store(OUT_SLOT + out_row, token_slot)

    if valid & (length > 0):
        tail = total % R
        first = total // R * R
        offsets = first + members
        from_pending = offsets < carried
        tail_mask = shape_mask & (members[:, None] < tail)
        pending_keys = tl.load(
            P_KEY + (slot * R + offsets[:, None]) * D + heads[None, :],
            tail_mask & from_pending[:, None],
            other=0,
        )
        staged_keys = tl.load(
            W_KEY + (slot * W + offsets[:, None] - carried) * D + heads[None, :],
            tail_mask & (~from_pending[:, None]),
            other=0,
        )
        keys = tl.where(from_pending[:, None], pending_keys, staged_keys)
        tl.store(
            P_KEY + (slot * R + members[:, None]) * D + heads[None, :], keys, shape_mask
        )
        if WEIGHTED:
            pending_gates = tl.load(
                P_GATE + (slot * R + offsets[:, None]) * D + heads[None, :],
                tail_mask & from_pending[:, None],
                other=0,
            )
            staged_gates = tl.load(
                W_GATE + (slot * W + offsets[:, None] - carried) * D + heads[None, :],
                tail_mask & (~from_pending[:, None]),
                other=0,
            )
            gates = tl.where(from_pending[:, None], pending_gates, staged_gates)
            tl.store(
                P_GATE + (slot * R + members[:, None]) * D + heads[None, :],
                gates,
                shape_mask,
            )
        if (tail > 0) & (first >= carried):
            anchor = tl.load(
                W_POS + (slot * W + first - carried) * AXES + axes, axes < AXES, other=0
            )
            tl.store(P_POS + slot * AXES + axes, anchor, axes < AXES)
        tl.store(P_COUNT + slot, tail)
        tl.store(P_PREFIX + slot, prefix + length)
        tl.store(P_GEN + slot, staged)
    if valid:
        tl.store(W_GEN + slot, -1)


def commit_verify_pending_cuda(
    workspace,
    pending,
    position_bias,
    req_to_token,
    ratio,
    slots,
    prefix,
    commits,
    enabled,
    generations,
):
    # The kernel computes offsets assuming contiguous per-layer tensors.
    tensors = [
        pending.raw_key,
        pending.block_start_position,
        pending.valid_count,
        pending.expected_prefix,
        pending.generation,
        workspace.raw_key,
        workspace.positions,
        workspace.generation,
        slots,
        prefix,
        commits,
        enabled,
    ]
    if pending.raw_gate is not None:
        tensors.extend([pending.raw_gate, workspace.raw_gate])
    if position_bias is not None:
        tensors.append(position_bias)
    if generations is not None:
        tensors.append(generations)
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("Ling CSA verify commit requires contiguous cache tensors")
    bs, dim = slots.numel(), pending.raw_key.shape[-1]
    axes, window = pending.block_start_position.shape[-1], workspace.window
    groups = (window + ratio - 1) // ratio
    rows = bs * groups
    pooled = pending.raw_key.new_empty((rows, dim))
    positions = torch.empty((axes, rows), device=slots.device, dtype=torch.int64)
    token_slots = torch.empty(rows, device=slots.device, dtype=torch.int64)
    active = torch.empty(rows, device=slots.device, dtype=torch.bool)
    errors = torch.empty(bs, device=slots.device, dtype=torch.bool)
    _commit_kernel[(bs,)](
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
        position_bias,
        slots,
        prefix,
        commits,
        enabled,
        generations,
        req_to_token,
        pooled,
        positions,
        token_slots,
        active,
        errors,
        TABLE_STRIDE=req_to_token.stride(0),
        TABLE_COL_STRIDE=req_to_token.stride(1),
        BS=bs,
        R=ratio,
        W=window,
        D=dim,
        AXES=axes,
        GROUPS=groups,
        BLOCK_R=triton.next_power_of_2(ratio),
        BLOCK_D=triton.next_power_of_2(dim),
        BLOCK_A=triton.next_power_of_2(axes),
        WEIGHTED=pending.raw_gate is not None,
        HAS_BIAS=position_bias is not None,
        CHECK_GENERATION=generations is not None,
        enable_fp_fusion=False,
    )
    if torch.version.hip is None:
        torch._assert_async(
            ~errors.any(),
            "Ling CSA verify commit: missing/stale stash or prefix disagreement",
        )
    elif (
        os.environ.get("SGLANG_LING_CSA_CHECK") == "1"
        and not torch.cuda.is_current_stream_capturing()
        and bool(errors.any().item())
    ):
        raise RuntimeError(
            "Ling CSA verify commit: missing/stale stash or prefix disagreement: "
            f"slots={slots.tolist()} prefix={prefix.tolist()} "
            f"commits={commits.tolist()} enabled={enabled.tolist()} "
            f"wgen={workspace.generation[slots].tolist()}"
        )
    workspace.generation[0].fill_(-1)
    return pooled, positions[0] if axes == 1 else positions, token_slots, active
