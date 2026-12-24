"""Ling CSA pooling, incremental raw state, and mathematical score reference.

No model weights or persistent cache are owned here. Complete blocks use the
request-local logical grid, while RoPE uses each block's first token position.
For ordinary text positions, that position equals the logical block start j*r.
"""

from dataclasses import dataclass

import torch


def average_pool_blocks(raw_key, compress_ratio, members=None):
    grouped = (
        raw_key.unflatten(0, (-1, compress_ratio))
        if members is None
        else raw_key[members]
    )
    return grouped.float().mean(dim=1).to(raw_key.dtype)


def weighted_pool_blocks(
    raw_key, raw_gate, position_bias, compress_ratio, members=None
):
    if raw_gate.shape != raw_key.shape:
        raise ValueError("Ling CSA raw key and pool gate shapes must agree")
    keys = (
        raw_key.unflatten(0, (-1, compress_ratio))
        if members is None
        else raw_key[members]
    )
    gates = (
        raw_gate.unflatten(0, (-1, compress_ratio))
        if members is None
        else raw_gate[members]
    )
    logits = gates.float()
    if position_bias is not None:
        if position_bias.shape != (compress_ratio, raw_key.shape[-1]):
            raise ValueError("Ling CSA APE must have shape [compress_ratio, head_dim]")
        logits = logits + position_bias.float().unsqueeze(0)
    return (torch.softmax(logits, dim=1) * keys).sum(dim=1).to(raw_key.dtype)


def pool_blocks(raw_key, raw_gate, position_bias, compress_ratio):
    if raw_gate is None:
        # Zero gates give uniform pooling weights when there is no position bias.
        raw_gate = torch.zeros_like(raw_key)
    return weighted_pool_blocks(raw_key, raw_gate, position_bias, compress_ratio)


def merge_pending_rows(pending, pending_len, chunk, compress_ratio):
    if not 0 <= pending_len < compress_ratio:
        raise ValueError("Ling CSA pending count is outside its block")
    rows = torch.cat((pending[:pending_len], chunk), dim=0)
    count = rows.shape[0] // compress_ratio
    return (
        rows[: count * compress_ratio],
        count,
        rows[count * compress_ratio :],
        rows.shape[0] % compress_ratio,
    )


def csa_valid_count(visible_lengths, compress_ratio, token_budget):
    return (visible_lengths // compress_ratio).clamp(
        max=token_budget // compress_ratio
    ) * compress_ratio + visible_lengths % compress_ratio


def select_and_expand_reference(
    block_logits, visible_lengths, compress_ratio, token_budget
):
    """Complete causal blocks plus the unfinished tail, packed and -1 padded."""
    if compress_ratio <= 1 or token_budget <= 0 or token_budget % compress_ratio:
        raise ValueError(
            "Ling CSA requires r > 1 and a positive token budget divisible by r"
        )
    n, blocks = block_logits.shape
    budget = token_budget // compress_ratio
    width = ((token_budget + compress_ratio - 2) // 128 + 1) * 128
    result = torch.full((n, width), -1, dtype=torch.int32, device=block_logits.device)
    for row in range(n):
        length = int(visible_lengths[row])
        complete = length // compress_ratio
        if complete > blocks:
            raise ValueError(
                "Ling CSA logits do not cover every visible complete block"
            )
        selected = torch.topk(
            block_logits[row, :complete].float(), min(complete, budget)
        ).indices
        expanded = (
            selected[:, None] * compress_ratio
            + torch.arange(compress_ratio, device=result.device)
        ).flatten()
        tail = torch.arange(complete * compress_ratio, length, device=result.device)
        tokens = torch.cat((expanded, tail)).to(torch.int32)
        result[row, : tokens.numel()] = tokens
    return result


def weighted_scores_reference(
    query, key, head_gate, *, query_scale=None, key_scale=None, softmax_scale=None
):
    """Actual Ling score: sum_h gate_h * relu(dot(q_h, k_block))."""
    q, k = query.float(), key.float()
    if query_scale is not None:
        q = q * query_scale.float()
    if key_scale is not None:
        k = k * key_scale.float()
    dot = torch.einsum("nhd,bd->nhb", q, k).relu()
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    return (dot * head_gate.float().unsqueeze(-1) * q.shape[1] ** -0.5).sum(1) * scale


@dataclass
class CompletedBlocks:
    raw_key: torch.Tensor
    rope_positions: torch.Tensor
    token_slots: torch.Tensor
    active_mask: torch.Tensor


def _token_positions(positions, pending, token_count, axes=None):
    """View rotary coordinates as [tokens, axes] without copying text inputs."""
    if axes is None:
        axes = pending.block_start_position.shape[1]
    expected = (token_count,) if axes == 1 else (3, token_count)
    if axes not in (1, 3) or tuple(positions.shape) != expected:
        raise ValueError(
            f"Ling CSA positions must have shape {expected} for {axes} position axes; "
            f"got {tuple(positions.shape)}"
        )
    return positions.reshape(-1, 1) if axes == 1 else positions.transpose(0, 1)


def _block_positions(anchors):
    if anchors.shape[1] == 1:
        return anchors[:, 0]
    # mRoPE kernels accept an axis stride but assume contiguous token columns.
    # A bare transpose of [blocks, 3] would leave token stride 3.
    return anchors.transpose(0, 1).contiguous()


def _check_pending(pending, request_slots, generations, prefix_lens, active, ratio):
    carried = prefix_lens % ratio
    continuous = (
        (pending.expected_prefix[request_slots] == prefix_lens)
        & (pending.valid_count[request_slots] == carried)
        & (pending.generation[request_slots] == generations)
    )
    # A page-aligned restore needs no raw history. An unaligned restore
    # must carry exactly this request generation's preceding raw members.
    valid = (~active) | (prefix_lens % 64 == 0) | continuous
    torch._assert_async(
        valid.all(),
        "Ling CSA pending history is missing or stale; restore a page-aligned prefix or the matching pending state",
    )


def update_verify_pending(
    workspace,
    pending,
    position_bias,
    req_to_token,
    ratio,
    *,
    request_slots,
    generations,
    prefix_lens,
    active,
    commit_lens,
    apply_completed=None,
):
    """Consolidate accepted verify rows on the current stream, without host reads.

    Completed blocks have a static upper bound per request; active_mask hides
    incomplete and rejected groups, just like build_verify_blocks. The carried
    raw tail is replaced only for requests accepting at least one row. Stash
    identity and prefix checks stay on device and consume each stash once.
    """
    device = pending.raw_key.device
    window = workspace.window
    slots = torch.as_tensor(request_slots, device=device, dtype=torch.int64)
    prefix = torch.as_tensor(prefix_lens, device=device, dtype=torch.int64)
    commits = torch.as_tensor(commit_lens, device=device, dtype=torch.int64)
    enabled = (
        torch.ones_like(slots, dtype=torch.bool)
        if active is None
        else torch.as_tensor(active, device=device, dtype=torch.bool)
    )
    generations = (
        None
        if generations is None
        else torch.as_tensor(generations, device=device, dtype=torch.int64)
    )
    if (
        slots.ndim != 1
        or prefix.shape != slots.shape
        or commits.shape != slots.shape
        or enabled.shape != slots.shape
        or (generations is not None and generations.shape != slots.shape)
    ):
        raise ValueError("Ling CSA verify commit inputs must be batch-aligned")
    if slots.numel() == 0:
        return

    if device.type == "cuda":
        from sglang.kernels.ops.attention.ling.csa_verify_commit import (
            commit_verify_pending_cuda,
        )

        completed = CompletedBlocks(
            *commit_verify_pending_cuda(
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
            )
        )
        if apply_completed is not None:
            apply_completed(completed)
        return

    staged = workspace.generation[slots]
    if generations is not None:
        torch._assert_async(
            ((~enabled) | (staged == generations)).all(),
            "Ling CSA verify stash identity disagrees with the recorded generations",
        )
    torch._assert_async(
        ((~enabled) | (staged >= 0)).all(),
        "Ling CSA verify stash is missing or already committed",
    )
    length = torch.where(enabled, commits.clamp(0, window), 0)
    changed = length > 0
    carried = prefix % ratio
    expected = pending.expected_prefix[slots]
    continuous = (expected == prefix) & (pending.valid_count[slots] == carried)
    page_aligned = (expected == -1) & (prefix % 64 == 0)
    torch._assert_async(
        ((~changed) | continuous | page_aligned).all(),
        "Ling CSA verify commit prefix disagreement",
    )

    total = carried + length
    complete_count = total // ratio
    groups = (window + ratio - 1) // ratio
    members = torch.arange(groups * ratio, device=device)[None, :]
    from_pending = members < carried[:, None]
    pending_members = members.clamp_max(ratio - 1)
    staged_members = (members - carried[:, None]).clamp(0, window - 1)
    keys = torch.where(
        from_pending[..., None],
        pending.raw_key[slots[:, None], pending_members],
        workspace.raw_key[slots[:, None], staged_members],
    )
    gates = None
    if pending.raw_gate is not None:
        gates = torch.where(
            from_pending[..., None],
            pending.raw_gate[slots[:, None], pending_members],
            workspace.raw_gate[slots[:, None], staged_members],
        ).flatten(0, 1)
    pooled = pool_blocks(keys.flatten(0, 1), gates, position_bias, ratio)

    starts = torch.arange(groups, device=device)[None, :] * ratio
    staged_starts = starts - carried[:, None]
    old_anchors = pending.block_start_position[slots]
    anchors = torch.where(
        (staged_starts < 0)[..., None],
        old_anchors[:, None, :],
        workspace.positions[slots[:, None], staged_starts.clamp(0, window - 1)],
    )
    complete = changed[:, None] & (starts + ratio <= total[:, None])
    # Mask before indexing: a rejected group can lie beyond the request's
    # allocated token range even though it fits the static verify layout.
    offsets = torch.where(complete, prefix[:, None] + staged_starts, 0)
    token_slots = req_to_token[slots[:, None], offsets].long()

    tail_len = total % ratio
    tail_first = complete_count * ratio
    tail_members = tail_first[:, None] + torch.arange(ratio, device=device)[None, :]
    tail_from_pending = tail_members < carried[:, None]
    tail_pending = tail_members.clamp_max(ratio - 1)
    tail_staged = (tail_members - carried[:, None]).clamp(0, window - 1)
    tail_valid = torch.arange(ratio, device=device)[None, :] < tail_len[:, None]
    tail_key = torch.where(
        tail_from_pending[..., None],
        pending.raw_key[slots[:, None], tail_pending],
        workspace.raw_key[slots[:, None], tail_staged],
    )
    tail_key = torch.where(tail_valid[..., None], tail_key, 0)
    pending.raw_key[slots] = torch.where(
        changed[:, None, None], tail_key, pending.raw_key[slots]
    )
    if pending.raw_gate is not None:
        tail_gate = torch.where(
            tail_from_pending[..., None],
            pending.raw_gate[slots[:, None], tail_pending],
            workspace.raw_gate[slots[:, None], tail_staged],
        )
        tail_gate = torch.where(tail_valid[..., None], tail_gate, 0)
        pending.raw_gate[slots] = torch.where(
            changed[:, None, None], tail_gate, pending.raw_gate[slots]
        )
    tail_anchor = torch.where(
        (tail_first < carried)[:, None],
        old_anchors,
        workspace.positions[slots, (tail_first - carried).clamp(0, window - 1)],
    )
    pending.block_start_position[slots] = torch.where(
        (changed & (tail_len > 0))[:, None], tail_anchor, old_anchors
    )
    pending.valid_count[slots] = torch.where(
        changed, tail_len, pending.valid_count[slots]
    ).to(pending.valid_count.dtype)
    pending.expected_prefix[slots] = torch.where(changed, prefix + length, expected).to(
        pending.expected_prefix.dtype
    )
    pending.generation[slots] = torch.where(
        changed, staged, pending.generation[slots]
    ).to(pending.generation.dtype)
    workspace.generation.index_fill_(0, slots, -1)
    workspace.generation[0].fill_(-1)

    if apply_completed is not None:
        apply_completed(
            CompletedBlocks(
                pooled,
                _block_positions(anchors.flatten(0, 1)),
                token_slots.flatten(),
                complete.flatten(),
            )
        )


def update_decode_pending(
    raw_key,
    raw_gate,
    position_bias,
    positions,
    metadata,
    pending,
    req_to_token,
    ratio,
):
    """Fixed-shape device-only decode update, safe under ordinary graph replay."""
    token_positions = _token_positions(positions, pending, raw_key.shape[0])
    active = metadata.active_request_mask
    generations = metadata.request_generations
    slots = torch.where(active, metadata.request_slots, 0).long()
    prefix = metadata.prefix_lens.long()
    _check_pending(pending, slots, generations, prefix, active, ratio)
    offsets = prefix % ratio
    safe_offsets = torch.where(active, offsets, 0)
    starts = active & (offsets == 0)
    complete = active & (offsets == ratio - 1)
    block_start = torch.where(active, prefix - offsets, 0)
    next_count = torch.where(active, (prefix + 1) % ratio, 0)
    next_prefix = torch.where(active, prefix + 1, 0)
    # Inactive rows may only address reserved dummy slot 0. The cached graph
    # reads all lengths, slots, positions, and masks from replay-updated tensors.
    pending.raw_key[slots, safe_offsets] = raw_key.to(pending.raw_key.dtype)
    if raw_gate is not None:
        pending.raw_gate[slots, safe_offsets] = raw_gate.to(pending.raw_gate.dtype)
    # Capture the actual position once, then carry it until the block completes.
    anchors = torch.where(
        starts.unsqueeze(-1),
        token_positions,
        pending.block_start_position[slots],
    )
    pending.block_start_position[slots] = anchors
    grouped_key = pending.raw_key[slots].flatten(0, 1)
    grouped_gate = (
        pending.raw_gate[slots].flatten(0, 1) if raw_gate is not None else None
    )
    pooled = pool_blocks(grouped_key, grouped_gate, position_bias, ratio)
    token_slots = req_to_token[slots, block_start].long()
    pending.valid_count[slots] = next_count.to(pending.valid_count.dtype)
    pending.expected_prefix[slots] = next_prefix.to(pending.expected_prefix.dtype)
    pending.generation[slots] = generations.to(pending.generation.dtype)
    return CompletedBlocks(pooled, _block_positions(anchors), token_slots, complete)


def update_extend_pending(
    raw_key, raw_gate, position_bias, positions, metadata, pending, req_to_token, ratio
):
    """Consume the backend's once-per-batch write plan for arbitrary chunks."""
    token_positions = _token_positions(positions, pending, raw_key.shape[0])
    active = metadata.active_request_mask
    slots = torch.where(active, metadata.request_slots, 0).long()
    _check_pending(
        pending,
        slots,
        metadata.request_generations,
        metadata.prefix_lens,
        active,
        ratio,
    )
    plan = metadata.write_plan
    if plan is None:
        raise ValueError("Ling CSA extend requires a backend compression write plan")
    # Snapshot before updating: completed straddling blocks and a new tail may
    # both reference the same old pending/anchor in this step.
    old_anchors = pending.block_start_position[slots]
    all_keys = torch.cat((pending.raw_key[slots].flatten(0, 1), raw_key), dim=0)
    all_gates = (
        torch.cat((pending.raw_gate[slots].flatten(0, 1), raw_gate), dim=0)
        if raw_gate is not None
        else None
    )
    if raw_gate is None:
        pooled = weighted_pool_blocks(
            all_keys, torch.zeros_like(all_keys), None, ratio, plan.completed_members
        )
    else:
        pooled = weighted_pool_blocks(
            all_keys, all_gates, position_bias, ratio, plan.completed_members
        )
    if raw_key.shape[0]:
        completed_anchors = torch.where(
            (plan.completed_anchor_rows >= 0).unsqueeze(-1),
            token_positions[plan.completed_anchor_rows.clamp_min(0)],
            old_anchors[plan.completed_requests],
        )
        tail_anchors = torch.where(
            (plan.pending_anchor_rows >= 0).unsqueeze(-1),
            token_positions[plan.pending_anchor_rows.clamp_min(0)],
            old_anchors,
        )
    else:
        # Empty extend has no current token to gather, including for -1 rows
        # that select the carried anchor. Preserve the existing pending tail.
        completed_anchors = old_anchors[plan.completed_requests]
        tail_anchors = old_anchors
    pending.raw_key[slots] = torch.where(
        plan.pending_member_mask.unsqueeze(-1), all_keys[plan.pending_members], 0
    )
    if raw_gate is not None:
        pending.raw_gate[slots] = torch.where(
            plan.pending_member_mask.unsqueeze(-1), all_gates[plan.pending_members], 0
        )
    pending.block_start_position[slots] = tail_anchors
    lengths = metadata.prefix_lens + metadata.extend_lens
    pending.valid_count[slots] = torch.where(active, lengths % ratio, 0).to(
        pending.valid_count.dtype
    )
    pending.expected_prefix[slots] = torch.where(active, lengths, 0).to(
        pending.expected_prefix.dtype
    )
    pending.generation[slots] = metadata.request_generations.to(
        pending.generation.dtype
    )
    locations = req_to_token[
        slots[plan.completed_requests], plan.completed_offsets
    ].long()
    return CompletedBlocks(
        pooled,
        _block_positions(completed_anchors),
        locations,
        torch.ones(pooled.shape[0], dtype=torch.bool, device=raw_key.device),
    )


def prepare_verify_blocks(
    raw_key,
    raw_gate,
    position_bias,
    positions,
    metadata,
    pending,
    req_to_token,
    ratio,
    *,
    workspace,
):
    """Stage the speculative window and prepare provisional keys on the same stream."""
    if (
        raw_key.is_cuda
        and torch.version.hip is None
        and raw_key.dtype == torch.bfloat16
        and raw_key.ndim == 2
        and raw_key.shape[1] == 128
        and ratio in (2, 4, 8)
        and 1 <= metadata.verify_window <= 16
        and workspace.window == metadata.verify_window
        and metadata.request_slots.numel() > 0
    ):
        from sglang.kernels.ops.attention.ling.csa_verify_prepare import (
            prepare_verify_members,
        )

        token_positions = _token_positions(positions, pending, raw_key.shape[0])
        keys, logits, anchors, slots, complete = prepare_verify_members(
            raw_key,
            raw_gate,
            position_bias,
            token_positions,
            metadata,
            pending,
            workspace,
            req_to_token,
            ratio,
        )
        # Keep the original CUDA softmax and sum, including FP32 reduction order.
        pooled = (torch.softmax(logits, dim=1) * keys).sum(dim=1).to(raw_key.dtype)
        return CompletedBlocks(pooled, anchors, slots, complete)

    stash_verify_pending(raw_key, raw_gate, positions, metadata, workspace)
    return build_verify_blocks(
        raw_key,
        raw_gate,
        position_bias,
        positions,
        metadata,
        pending,
        req_to_token,
        ratio,
    )


def build_verify_blocks(
    raw_key, raw_gate, position_bias, positions, metadata, pending, req_to_token, ratio
):
    """Pool the blocks completed by a uniform verify window without advancing state.

    Only blocks starting at or after the prefix's incomplete tail are written.
    As with speculative MLA KV, per-query causal lengths hide future blocks;
    rejected blocks remain beyond the committed length and are overwritten
    before they become visible again. Page-aligned prefix sharing never shares
    an incomplete block, so these writes cannot alter another request's prefix.
    """
    window = metadata.verify_window
    batch_size = metadata.request_slots.numel()
    token_positions = _token_positions(positions, pending, raw_key.shape[0])
    active = metadata.active_request_mask
    slots = torch.where(active, metadata.request_slots, 0).long()
    prefix = metadata.prefix_lens.long()
    _check_pending(pending, slots, metadata.request_generations, prefix, active, ratio)
    carried = prefix % ratio
    # A static upper bound keeps pooling and cache writes capture-safe. Rows
    # for incomplete groups are masked by CompletedBlocks.active_mask.
    groups = (window + ratio - 1) // ratio
    members = torch.arange(groups * ratio, device=raw_key.device)[None, :]
    rows = torch.arange(batch_size, device=raw_key.device)[:, None]
    from_pending = members < carried[:, None]
    window_members = (members - carried[:, None]).clamp(0, window - 1)
    pending_members = members.clamp_max(ratio - 1)
    keys = torch.where(
        from_pending[..., None],
        pending.raw_key[slots[:, None], pending_members],
        raw_key.reshape(batch_size, window, -1)[rows, window_members],
    )
    gates = None
    if raw_gate is not None:
        gates = torch.where(
            from_pending[..., None],
            pending.raw_gate[slots[:, None], pending_members],
            raw_gate.to(pending.raw_gate.dtype).reshape(batch_size, window, -1)[
                rows, window_members
            ],
        ).flatten(0, 1)
    pooled = pool_blocks(keys.flatten(0, 1), gates, position_bias, ratio)

    starts = torch.arange(groups, device=raw_key.device)[None, :] * ratio
    window_starts = starts - carried[:, None]
    anchors = torch.where(
        (window_starts < 0)[..., None],
        pending.block_start_position[slots, None, :],
        token_positions.reshape(batch_size, window, -1)[
            rows, window_starts.clamp(0, window - 1)
        ],
    )
    complete = active[:, None] & (starts + ratio <= carried[:, None] + window)
    offsets = torch.where(complete, prefix[:, None] + window_starts, 0)
    token_slots = req_to_token[slots[:, None], offsets].long()
    return CompletedBlocks(
        pooled,
        _block_positions(anchors.flatten(0, 1)),
        token_slots.flatten(),
        complete.flatten(),
    )


def stash_verify_pending(raw_key, raw_gate, positions, metadata, workspace):
    """Stage a fixed-size verify window for each request on the device.

    Request b occupies rows [b * window, (b + 1) * window). Inactive requests
    use slot 0 with generation -1. The pending tail stays unchanged until
    update_verify_pending commits the accepted rows.
    """
    window = workspace.window
    batch_size = metadata.request_slots.numel()
    if raw_key.shape[0] != batch_size * window:
        raise ValueError(
            "Ling CSA verify staging expects a uniform window: "
            f"rows={raw_key.shape[0]}, requests={batch_size}, window={window}"
        )
    token_positions = _token_positions(
        positions, None, raw_key.shape[0], axes=workspace.positions.shape[2]
    )
    active = metadata.active_request_mask
    slots = torch.where(active, metadata.request_slots, 0).long()
    # Each commit must clear its generation before the next window
    # reuses the slot, or a live request's staged rows could be lost.
    torch._assert_async(
        (workspace.generation[slots] < 0).all(),
        "Ling CSA verify workspace restaged before the previous window was consolidated",
    )
    key = raw_key.to(workspace.raw_key.dtype).reshape(batch_size, window, -1)
    workspace.raw_key[slots] = key
    if raw_gate is not None and workspace.raw_gate is not None:
        gate = raw_gate.to(workspace.raw_gate.dtype).reshape(batch_size, window, -1)
        workspace.raw_gate[slots] = gate
    workspace.positions[slots] = token_positions.reshape(batch_size, window, -1)
    workspace.generation[slots] = torch.where(
        active, metadata.request_generations, -1
    ).to(workspace.generation.dtype)


def expand_csa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Expand selected blocks into fixed-width, request-local token indices.

    Emits ``block*r + offset`` for every selected block, then unions the query's
    trailing incomplete block (at most ``r - 1`` tokens), which is always visible.
    Output width is ``token_topk + r - 1``; invalid slots are ``-1`` and all valid
    entries are kept contiguous at the front, as the downstream packing requires.
    """
    block_topk = (token_topk + compress_ratio - 1) // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    if block_indices.ndim != 2 or block_indices.shape[1] != block_topk:
        raise ValueError(
            f"expected block indices [M, {block_topk}], got "
            f"{tuple(block_indices.shape)}"
        )
    rows = block_indices.shape[0]
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError("query positions and sequence lengths must match top-k rows")

    device = block_indices.device
    blocks = block_indices.long()
    offsets = torch.arange(compress_ratio, device=device, dtype=torch.long)
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]

    query_positions = query_positions.to(device=device, dtype=torch.long)
    sequence_lengths = sequence_lengths.to(device=device, dtype=torch.long)
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=device, dtype=torch.long)
    visible_tokens = query_positions + 1
    tail_start = (
        torch.div(visible_tokens, compress_ratio, rounding_mode="floor")
        * compress_ratio
    )
    tail_count = visible_tokens - tail_start
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count.unsqueeze(1)) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat([expanded, tail], dim=1)
    # Move padding behind the valid tokens without changing their order.
    order = torch.arange(final_topk, device=device).unsqueeze(0).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + final_topk)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


def csa_block_causal_mask(
    num_blocks: int,
    query_positions: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Mask out blocks that extend past each query's causal prefix.

    Block j is complete when (j + 1) * compress_ratio <= query_position + 1.
    Expansion adds the visible partial tail separately.
    """
    blocks = torch.arange(num_blocks, device=query_positions.device, dtype=torch.long)
    complete = torch.div(
        query_positions.to(torch.long) + 1, compress_ratio, rounding_mode="floor"
    )
    return blocks.unsqueeze(0) < complete.unsqueeze(1)


def select_and_expand_eager(
    block_logits: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Select up to token_topk // compress_ratio complete blocks per query.

    When fewer blocks are visible, topk may also select masked scores.
    Replace those block IDs with -1 before expanding to request-local tokens.
    The output has width token_topk + compress_ratio - 1 with -1 padding.
    """
    if token_topk % compress_ratio != 0:
        raise ValueError(
            f"token_topk ({token_topk}) must be a multiple of compress_ratio "
            f"({compress_ratio})"
        )
    block_topk = token_topk // compress_ratio
    num_blocks = block_logits.shape[1]

    visible = csa_block_causal_mask(num_blocks, query_positions, compress_ratio)
    masked = block_logits.float().masked_fill(~visible, float("-inf"))

    k = min(block_topk, num_blocks)
    values, indices = torch.topk(masked, k, dim=-1)
    indices = torch.where(
        torch.isinf(values) & (values < 0), torch.full_like(indices, -1), indices
    )
    if k < block_topk:
        pad = torch.full(
            (block_logits.shape[0], block_topk - k),
            -1,
            device=indices.device,
            dtype=indices.dtype,
        )
        indices = torch.cat([indices, pad], dim=1)

    return expand_csa_block_indices(
        indices.to(torch.int32),
        query_positions,
        sequence_lengths,
        compress_ratio,
        token_topk,
    )
