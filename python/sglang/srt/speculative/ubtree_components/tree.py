# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The DeepSpec Authors
# See LICENSE in this directory for the original license.

"""GPU-resident batched UBTree construction and SGLang tree metadata."""

from __future__ import annotations

import math

import msgspec
import torch
import triton
import triton.language as tl

from sglang.srt.speculative.ubtree_components.config import MAX_TREE_TRITON_NUMEL

_FRONTIER_SCORE_TILE = 4096


class UBTreeBatch(msgspec.Struct):
    tokens: torch.Tensor
    parent_ids: torch.Tensor
    depths: torch.Tensor
    visibility: torch.Tensor
    retrieve_index: torch.Tensor
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor
    # Optional graph-owned pre-verify outputs.  They are populated only when
    # proposal construction is captured as the tail of the full draft graph.
    verify_positions: torch.Tensor | None = None
    preverify_staged: bool = False

    @property
    def batch_size(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def node_count(self) -> int:
        return int(self.tokens.shape[1])


@triton.jit
def _build_tree_metadata_kernel(
    parent_ids,
    visibility,
    retrieve_index,
    retrieve_next_token,
    retrieve_next_sibling,
    parent_stride_batch: tl.constexpr,
    visibility_stride_batch: tl.constexpr,
    visibility_stride_query: tl.constexpr,
    num_nodes: tl.constexpr,
    max_depth: tl.constexpr,
    block_size: tl.constexpr,
):
    program = tl.program_id(0)
    batch_index = program // num_nodes
    node = program % num_nodes
    keys = tl.arange(0, block_size)
    valid = keys < num_nodes
    parent_row = parent_ids + batch_index * parent_stride_batch

    # One program owns one tree row. Traverse the selected node's ancestor
    # chain for every candidate key, while the same lanes also find its first
    # child and next sibling. This replaces the per-node gather/copy/scatter
    # sequence with one graph node for all visibility and retrieval metadata.
    current = tl.full((block_size,), node, tl.int64)
    visible = valid & (keys == node)
    for _ in range(max_depth):
        active = current > 0
        safe_current = tl.where(active, current, 0)
        current = tl.load(parent_row + safe_current, mask=active, other=-1)
        visible |= active & (keys == current)

    output_row = (
        visibility
        + batch_index * visibility_stride_batch
        + node * visibility_stride_query
    )
    tl.store(output_row + keys, visible, mask=valid)

    candidate_parents = tl.load(parent_row + keys, mask=valid, other=-2)
    first_child = tl.min(
        tl.where(valid & (candidate_parents == node), keys, num_nodes), axis=0
    )
    node_parent = tl.load(parent_row + node)
    next_sibling = tl.min(
        tl.where(
            valid & (keys > node) & (candidate_parents == node_parent),
            keys,
            num_nodes,
        ),
        axis=0,
    )
    flat_index = batch_index * num_nodes + node
    tl.store(retrieve_index + flat_index, flat_index)
    tl.store(
        retrieve_next_token + flat_index,
        tl.where(first_child < num_nodes, first_child, -1),
    )
    tl.store(
        retrieve_next_sibling + flat_index,
        tl.where((node > 0) & (next_sibling < num_nodes), next_sibling, -1),
    )


def _tree_metadata(
    parent_ids: torch.Tensor, *, max_depth: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, nodes = parent_ids.shape
    visibility = torch.empty(
        (batch, nodes, nodes), dtype=torch.bool, device=parent_ids.device
    )
    retrieve_index = torch.empty_like(parent_ids)
    next_token = torch.empty_like(parent_ids)
    next_sibling = torch.empty_like(parent_ids)
    block_size = triton.next_power_of_2(nodes)
    _build_tree_metadata_kernel[(batch * nodes,)](
        parent_ids,
        visibility,
        retrieve_index,
        next_token,
        next_sibling,
        parent_stride_batch=parent_ids.stride(0),
        visibility_stride_batch=visibility.stride(0),
        visibility_stride_query=visibility.stride(1),
        num_nodes=nodes,
        max_depth=max_depth,
        block_size=block_size,
    )
    return visibility, retrieve_index, next_token, next_sibling


@triton.jit
def _score_frontier_kernel(
    edge_log_probs,
    candidate_indices,
    scores,
    expanded_scores,
    depth: tl.constexpr,
    depth_count: tl.constexpr,
    candidate_k: tl.constexpr,
    width: tl.constexpr,
    max_nodes: tl.constexpr,
    expansion_stride: tl.constexpr,
    active_expansion: tl.constexpr,
    expansion_block: tl.constexpr,
):
    """Build the flattened frontier scores consumed by exact torch.topk."""

    tile_index = tl.program_id(0).to(tl.int64)
    batch_index = tl.program_id(1).to(tl.int64)
    offsets = tile_index * expansion_block + tl.arange(0, expansion_block)
    valid = offsets < active_expansion
    parent_slots = offsets // candidate_k
    successors = offsets % candidate_k

    if depth == 0:
        frontier_candidates = tl.zeros((expansion_block,), tl.int64)
        frontier_scores = tl.zeros((expansion_block,), tl.float32)
    else:
        previous_start: tl.constexpr = 1 + (depth - 1) * width
        safe_parent_slots = tl.minimum(parent_slots, width - 1)
        previous_offsets = batch_index * max_nodes + previous_start + safe_parent_slots
        frontier_candidates = tl.load(
            candidate_indices + previous_offsets, mask=valid, other=0
        )
        frontier_scores = tl.load(
            scores + previous_offsets, mask=valid, other=-3.402823466e38
        )

    edge_offsets = (
        (batch_index * depth_count + depth) * candidate_k + frontier_candidates
    ) * candidate_k + successors
    edge_scores = tl.load(
        edge_log_probs + edge_offsets, mask=valid, other=-3.402823466e38
    )
    tl.store(
        expanded_scores + batch_index * expansion_stride + offsets,
        frontier_scores + edge_scores,
        mask=valid,
    )


@triton.jit
def _materialize_frontier_kernel(
    candidate_ids,
    chosen_flat,
    chosen_scores,
    tokens,
    parents,
    depths,
    candidate_indices,
    scores,
    depth: tl.constexpr,
    depth_count: tl.constexpr,
    candidate_k: tl.constexpr,
    width: tl.constexpr,
    max_nodes: tl.constexpr,
    rank_block: tl.constexpr,
):
    """Materialize one exact torch.topk result into the supertree buffers."""

    batch_index = tl.program_id(0)
    ranks = tl.arange(0, rank_block)
    valid = ranks < width
    topk_offsets = batch_index * width + ranks
    selected_flat = tl.load(chosen_flat + topk_offsets, mask=valid, other=0)
    selected_scores = tl.load(
        chosen_scores + topk_offsets, mask=valid, other=-3.402823466e38
    )
    parent_slots = selected_flat // candidate_k
    successors = selected_flat % candidate_k
    output_start: tl.constexpr = 1 + depth * width
    output_offsets = batch_index * max_nodes + output_start + ranks
    token_offsets = (batch_index * depth_count + depth) * candidate_k + successors
    if depth == 0:
        parent_nodes = tl.zeros((rank_block,), tl.int64)
    else:
        previous_start: tl.constexpr = 1 + (depth - 1) * width
        parent_nodes = previous_start + parent_slots

    tl.store(
        tokens + output_offsets,
        tl.load(candidate_ids + token_offsets, mask=valid, other=0),
        mask=valid,
    )
    tl.store(parents + output_offsets, parent_nodes, mask=valid)
    tl.store(depths + output_offsets, depth + 1, mask=valid)
    tl.store(candidate_indices + output_offsets, successors, mask=valid)
    tl.store(scores + output_offsets, selected_scores, mask=valid)


@triton.jit
def _select_tree_nodes_kernel(
    super_depths,
    super_scores,
    selected_old_ids,
    depth_bonus: tl.constexpr,
    budget: tl.constexpr,
    max_nodes: tl.constexpr,
    selected_nodes: tl.constexpr,
    selection_block: tl.constexpr,
    chosen_block: tl.constexpr,
):
    """Fuse descending stable global-budget selection and old-id sorting."""

    batch_index = tl.program_id(0)
    offsets = tl.arange(0, selection_block)
    old_nodes = offsets + 1
    valid = old_nodes < max_nodes
    source_offsets = batch_index * max_nodes + old_nodes
    values = tl.load(super_scores + source_offsets, mask=valid, other=-float("inf"))
    if depth_bonus != 0.0:
        old_depths = tl.load(super_depths + source_offsets, mask=valid, other=0)
        values += depth_bonus * old_depths.to(tl.float32)
    values = tl.where(valid, tl.maximum(values, -3.402823466e38), -float("inf"))

    chosen_slots = tl.arange(0, chosen_block)
    chosen_old = tl.full((chosen_block,), max_nodes, tl.int64)
    lane_ids = tl.arange(0, selection_block)
    # Descending stable argsort[:budget]: equal scores are consumed from the
    # lower old-node id first.
    for rank in tl.static_range(0, budget):
        chosen_lane = tl.argmax(values, axis=0, tie_break_left=True)
        chosen_old = tl.where(chosen_slots == rank, chosen_lane + 1, chosen_old)
        values = tl.where(lane_ids == chosen_lane, -float("inf"), values)
    chosen_old = tl.sort(chosen_old, dim=0, descending=False)

    tl.store(selected_old_ids + batch_index * selected_nodes, 0)
    tl.store(
        selected_old_ids + batch_index * selected_nodes + chosen_slots + 1,
        chosen_old,
        mask=chosen_slots < budget,
    )


@triton.jit
def _materialize_selected_tree_kernel(
    anchor_tokens,
    super_tokens,
    super_parents,
    super_depths,
    selected_old_ids,
    selected_tokens,
    selected_parents,
    selected_depths,
    anchor_stride: tl.constexpr,
    selected_nodes: tl.constexpr,
    super_stride: tl.constexpr,
    output_block: tl.constexpr,
    search_steps: tl.constexpr,
):
    """Gather selected rows and remap old parent ids to dense selected ids."""

    batch_index = tl.program_id(0)
    lanes = tl.arange(0, output_block)
    valid = lanes < selected_nodes
    non_root = valid & (lanes > 0)
    output_offsets = batch_index * selected_nodes + lanes
    selected_old = tl.load(selected_old_ids + output_offsets, mask=valid, other=0)
    # max_nodes is not needed here: every masked selected_old is valid.
    super_offsets = batch_index * super_stride + selected_old
    anchor = tl.load(anchor_tokens + batch_index * anchor_stride)
    token = tl.where(
        lanes == 0,
        anchor,
        tl.load(super_tokens + super_offsets, mask=non_root, other=0),
    )
    depth = tl.where(
        lanes == 0,
        0,
        tl.load(super_depths + super_offsets, mask=non_root, other=0),
    )
    parent_old = tl.where(
        lanes == 0,
        -1,
        tl.load(super_parents + super_offsets, mask=non_root, other=-1),
    )

    low = tl.zeros((output_block,), tl.int32)
    high = tl.full((output_block,), selected_nodes, tl.int32)
    for _ in tl.static_range(0, search_steps):
        middle = (low + high) // 2
        safe_middle = tl.minimum(middle, selected_nodes - 1)
        middle_old = tl.load(
            selected_old_ids + batch_index * selected_nodes + safe_middle,
            mask=valid,
            other=selected_nodes,
        )
        move_right = (low < high) & (middle_old < parent_old)
        low = tl.where(move_right, middle + 1, low)
        high = tl.where(move_right, high, middle)
    parent_new = tl.where(lanes == 0, -1, low)

    tl.store(selected_tokens + output_offsets, token, mask=valid)
    tl.store(selected_parents + output_offsets, parent_new, mask=valid)
    tl.store(selected_depths + output_offsets, depth, mask=valid)


def _build_ubtree_batch_fused(
    *,
    anchor_tokens: torch.Tensor,
    candidate_ids: torch.Tensor,
    edge_log_probs: torch.Tensor,
    budget: int,
    supertree_width: int,
    depth_bonus: float = 0.0,
) -> UBTreeBatch:
    batch, depth_count, candidate_k = candidate_ids.shape
    width = int(supertree_width)
    max_nodes = 1 + depth_count * width
    selected_nodes = int(budget) + 1
    device = candidate_ids.device

    super_tokens = torch.empty((batch, max_nodes), dtype=torch.long, device=device)
    super_parents = torch.empty_like(super_tokens)
    super_depths = torch.empty_like(super_tokens)
    candidate_indices = torch.empty_like(super_tokens)
    super_scores = torch.empty((batch, max_nodes), dtype=torch.float32, device=device)
    expansion_count = width * candidate_k
    expanded_scores = torch.empty(
        (batch, expansion_count), dtype=torch.float32, device=device
    )
    rank_block = triton.next_power_of_2(width)
    for depth in range(depth_count):
        active_expansion = candidate_k if depth == 0 else expansion_count
        expansion_block = min(
            triton.next_power_of_2(active_expansion), _FRONTIER_SCORE_TILE
        )
        grid = (triton.cdiv(active_expansion, expansion_block), batch)
        _score_frontier_kernel[grid](
            edge_log_probs,
            candidate_indices,
            super_scores,
            expanded_scores,
            depth=depth,
            depth_count=depth_count,
            candidate_k=candidate_k,
            width=width,
            max_nodes=max_nodes,
            expansion_stride=expansion_count,
            active_expansion=active_expansion,
            expansion_block=expansion_block,
            num_warps=8 if expansion_block >= 512 else 4,
        )
        # Keep the framework's exact CUDA top-k implementation and tie order.
        # Real GSM8K traces contain exact ties; replacing this with repeated
        # Triton argmax changes selected token order and can change generation.
        chosen_scores, chosen_flat = torch.topk(
            expanded_scores[:, :active_expansion], width, dim=-1, sorted=True
        )
        _materialize_frontier_kernel[(batch,)](
            candidate_ids,
            chosen_flat,
            chosen_scores,
            super_tokens,
            super_parents,
            super_depths,
            candidate_indices,
            super_scores,
            depth=depth,
            depth_count=depth_count,
            candidate_k=candidate_k,
            width=width,
            max_nodes=max_nodes,
            rank_block=rank_block,
            num_warps=1,
        )

    selected_tokens = torch.empty(
        (batch, selected_nodes), dtype=torch.long, device=device
    )
    selected_parents = torch.empty_like(selected_tokens)
    selected_depths = torch.empty_like(selected_tokens)
    selected_old_ids = torch.empty_like(selected_tokens)
    _select_tree_nodes_kernel[(batch,)](
        super_depths,
        super_scores,
        selected_old_ids,
        depth_bonus=float(depth_bonus),
        budget=int(budget),
        max_nodes=max_nodes,
        selected_nodes=selected_nodes,
        selection_block=triton.next_power_of_2(max_nodes - 1),
        chosen_block=triton.next_power_of_2(selected_nodes),
        num_warps=4,
    )
    output_block = triton.next_power_of_2(selected_nodes)
    _materialize_selected_tree_kernel[(batch,)](
        anchor_tokens,
        super_tokens,
        super_parents,
        super_depths,
        selected_old_ids,
        selected_tokens,
        selected_parents,
        selected_depths,
        anchor_stride=anchor_tokens.stride(0),
        selected_nodes=selected_nodes,
        super_stride=max_nodes,
        output_block=output_block,
        search_steps=int(selected_nodes).bit_length(),
        num_warps=4,
    )
    visibility, retrieve_index, next_token, next_sibling = _tree_metadata(
        selected_parents, max_depth=depth_count + 1
    )
    return UBTreeBatch(
        tokens=selected_tokens,
        parent_ids=selected_parents,
        depths=selected_depths,
        visibility=visibility,
        retrieve_index=retrieve_index,
        retrieve_next_token=next_token,
        retrieve_next_sibling=next_sibling,
    )


@torch.inference_mode()
def build_ubtree_batch(
    *,
    anchor_tokens: torch.Tensor,
    candidate_ids: torch.Tensor,
    edge_log_probs: torch.Tensor,
    budget: int,
    supertree_width: int,
    depth_bonus: float = 0.0,
) -> UBTreeBatch:
    """Build one fixed-size prefix-closed irregular tree per request on device."""

    if candidate_ids.ndim != 3 or edge_log_probs.ndim != 4:
        raise ValueError("candidate_ids/edge_log_probs must be rank 3/4")
    batch, depth_count, candidate_k = candidate_ids.shape
    if tuple(edge_log_probs.shape) != (
        batch,
        depth_count,
        candidate_k,
        candidate_k,
    ):
        raise ValueError("edge_log_probs must have shape [batch, depth, K, K]")
    if supertree_width <= 0 or supertree_width > candidate_k:
        raise ValueError("supertree_width must be in [1, candidate_k]")
    if budget <= 0 or budget > depth_count * supertree_width:
        raise ValueError("budget must be in [1, depth * supertree_width]")
    if depth_count * supertree_width > MAX_TREE_TRITON_NUMEL:
        raise ValueError(
            "depth * supertree_width exceeds Triton tensor limit "
            f"({MAX_TREE_TRITON_NUMEL})"
        )
    if budget + 1 > MAX_TREE_TRITON_NUMEL:
        raise ValueError(
            f"budget + 1 exceeds Triton tensor limit ({MAX_TREE_TRITON_NUMEL})"
        )
    if not math.isfinite(depth_bonus) or depth_bonus > 0:
        raise ValueError(
            "depth_bonus must be finite and non-positive for prefix closure"
        )
    return _build_ubtree_batch_fused(
        anchor_tokens=anchor_tokens,
        candidate_ids=candidate_ids,
        edge_log_probs=edge_log_probs,
        budget=budget,
        supertree_width=supertree_width,
        depth_bonus=depth_bonus,
    )


__all__ = [
    "UBTreeBatch",
    "build_ubtree_batch",
]
