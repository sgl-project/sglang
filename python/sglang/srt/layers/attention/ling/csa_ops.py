"""Pool completed blocks while retaining each request's uncompressed tail."""

import os

import msgspec
import torch

from sglang.kernels.ops.attention.ling import csa_verify_commit, csa_verify_prepare
from sglang.kernels.ops.attention.ling.csa_mqa import paged_views


def store_csa_index_keys(buffer, locations, keys, scales, active_mask):
    # Redirect unfinished graph rows to padding page 0.
    page_size = buffer.shape[1] // 132
    data, scale = paged_views(buffer, page_size, 128)
    slots = torch.where(active_mask, locations.long(), 0)
    pages, offsets = slots // page_size, slots % page_size
    data.view(torch.uint8)[pages, offsets] = keys.contiguous().view(torch.uint8)
    scale[pages, offsets] = scales.reshape(-1)


def gather_csa_index_keys(buffer, count, pages):
    page_size = buffer.shape[1] // 132
    data, scale = paged_views(buffer, page_size, 128)
    ids = pages[: (count + page_size - 1) // page_size].long()
    keys = data.view(torch.uint8)[ids].flatten(0, 1)[:count]
    return keys.view(torch.float8_e4m3fn), scale[ids].flatten()[:count]


def pool_blocks(keys, gates, bias, members=None):
    if members is not None:
        keys = keys[members]
        gates = gates[members] if gates is not None else None
    if gates is None:
        return keys.float().mean(1).to(keys.dtype)
    weights = torch.softmax(gates.float() + bias, dim=1)
    return (weights * keys).sum(1).to(keys.dtype)


class CompletedBlocks(msgspec.Struct):
    raw_key: torch.Tensor
    rope_positions: torch.Tensor
    token_slots: torch.Tensor
    active_mask: torch.Tensor


def _token_positions(positions, pending, token_count):
    axes = pending.block_start_position.shape[1]
    expected = (token_count,) if axes == 1 else (3, token_count)
    if positions.shape != expected:
        raise ValueError(f"Ling CSA positions must have shape {expected}")
    return positions.reshape(-1, 1) if axes == 1 else positions.T


def _block_positions(anchors):
    # mRoPE assumes contiguous token columns.
    if anchors.size(1) == 1:
        return anchors[:, 0]
    return anchors.transpose(0, 1).contiguous()


def _check_pending(pending, metadata, ratio):
    active = metadata.active_request_mask
    slots = torch.where(active, metadata.request_slots, 0).long()
    prefix = metadata.prefix_lens.long()
    continuous = (
        (pending.expected_prefix[slots] == prefix)
        & (pending.valid_count[slots] == prefix % ratio)
        & (pending.generation[slots] == metadata.request_generations)
    )
    valid = (~active) | (prefix % 64 == 0) | continuous
    if torch.version.hip is None:
        torch._assert_async(valid.all(), "Ling CSA pending history is missing or stale")
    elif (
        os.environ.get("SGLANG_LING_CSA_CHECK") == "1"
        and not torch.cuda.is_current_stream_capturing()
        and not bool(valid.all().item())
    ):
        raise RuntimeError(
            "Ling CSA pending history is missing or stale: "
            f"active={active.tolist()} slots={slots.tolist()} "
            f"prefix={prefix.tolist()} "
            f"exp_p={pending.expected_prefix[slots].tolist()} "
            f"vc={pending.valid_count[slots].tolist()}"
        )
    return slots, prefix


def update_decode_pending(
    raw_key, raw_gate, position_bias, positions, metadata, pending, req_to_token, ratio
):
    slots, prefix = _check_pending(pending, metadata, ratio)
    active = metadata.active_request_mask
    offsets = prefix % ratio
    starts = active & (offsets == 0)
    complete = active & (offsets == ratio - 1)
    block_start = torch.where(active, prefix - offsets, 0)
    pending.raw_key[slots, offsets] = raw_key
    if raw_gate is not None:
        pending.raw_gate[slots, offsets] = raw_gate
    anchors = torch.where(
        starts[:, None],
        _token_positions(positions, pending, len(raw_key)),
        pending.block_start_position[slots],
    )
    pending.block_start_position[slots] = anchors
    keys = pending.raw_key[slots]
    gates = pending.raw_gate[slots] if raw_gate is not None else None
    pooled = pool_blocks(keys, gates, position_bias)
    token_slots = req_to_token[slots, block_start].long()
    pending.valid_count[slots] = (prefix + 1) % ratio
    pending.expected_prefix[slots] = prefix + 1
    pending.generation[slots] = metadata.request_generations
    return CompletedBlocks(pooled, _block_positions(anchors), token_slots, complete)


def update_extend_pending(
    raw_key, raw_gate, position_bias, positions, metadata, pending, req_to_token, ratio
):
    slots, prefix = _check_pending(pending, metadata, ratio)
    plan = metadata.write_plan

    def append(cache, values):
        # Snapshot before replacing the carried members of straddling blocks.
        combined = torch.cat((cache[slots].flatten(0, 1), values))
        cache[slots] = torch.where(
            plan.pending_member_mask[..., None], combined[plan.pending_members], 0
        )
        return combined

    keys = append(pending.raw_key, raw_key)
    gates = append(pending.raw_gate, raw_gate) if raw_gate is not None else None
    pooled = pool_blocks(keys, gates, position_bias, plan.completed_members)
    old = pending.block_start_position[slots]
    coords = _token_positions(positions, pending, len(raw_key))

    def anchors(members, carried):
        row = members[:, 0] - len(slots) * ratio
        if not len(coords):
            return carried
        return torch.where(row[:, None] >= 0, coords[row.clamp_min(0)], carried)

    requests = plan.completed_requests
    completed = anchors(plan.completed_members, old[requests])
    pending.block_start_position[slots] = anchors(plan.pending_members, old)
    lengths = prefix + metadata.extend_lens
    pending.valid_count[slots] = lengths % ratio
    pending.expected_prefix[slots] = lengths
    pending.generation[slots] = metadata.request_generations
    locations = req_to_token[slots[requests], plan.completed_offsets].long()
    valid = torch.ones_like(locations, dtype=torch.bool)
    return CompletedBlocks(pooled, _block_positions(completed), locations, valid)


def prepare_verify_blocks(
    keys, gates, bias, positions, meta, tail, table, ratio, workspace
):
    if not keys.is_cuda:
        raise RuntimeError("Ling CSA verify requires CUDA or ROCm")

    coords = _token_positions(positions, tail, len(keys))
    # These verify operators are Triton and run on both CUDA and ROCm.
    result = csa_verify_prepare.prepare_verify_members(
        keys, gates, bias, coords, meta, tail, workspace, table, ratio
    )
    members, logits, anchors, slots, complete = result
    pooled = (torch.softmax(logits, dim=1) * members).sum(dim=1).to(keys.dtype)
    return CompletedBlocks(pooled, anchors, slots, complete)


def update_verify_pending(
    workspace, tail, bias, table, slots, prefix, commits, active, generations
):
    if not slots.is_cuda:
        raise RuntimeError("Ling CSA verify requires CUDA or ROCm")

    vectors = slots, prefix, commits, active, generations
    if any(t.shape != slots.shape for t in vectors):
        raise ValueError("Ling CSA verify commit inputs must be batch-aligned")
    ratio = tail.raw_key.size(1)
    result = csa_verify_commit.commit_verify_pending_cuda(
        workspace, tail, bias, table, ratio, *vectors
    )
    return CompletedBlocks(*result)
