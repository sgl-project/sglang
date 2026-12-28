# SPDX-License-Identifier: Apache-2.0
"""Ascend DFlash2 MegaTree search over the candidate transition lattice.

The best-first search kernel is adapted from vLLM Ascend's mega_tree.py
(https://github.com/vllm-project/vllm-ascend/pull/23324).
"""

import torch
import triton
import triton.language as tl

from sglang.srt.speculative.dflash_tree_layout import DFlashTree


@triton.jit
def _add_edge(prefix, edge):
    score = prefix + edge
    low = -3.4028234663852886e38
    return tl.where(score == score, tl.maximum(score, low), low)


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_tree_best_first_kernel(
    ids,
    values,
    slot_ids,
    out_tokens,
    out_depths,
    out_parents,
    out_num_nodes_ptr,
    out_visibility_ptr,
    out_first,
    out_sibling,
    budget,
    token_stride,
    DRAFT_DEPTH: tl.constexpr,
    NUM_CANDIDATES_PER_DEPTH: tl.constexpr,
    NUM_SORTED_CHILDREN: tl.constexpr,
    LANES: tl.constexpr,
    ID_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    lane = tl.arange(0, LANES)
    word = tl.arange(0, LANES // 32)
    pending = tl.where(lane == 0, _add_edge(0.0, tl.load(values)), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    first = tl.full((LANES,), -1, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    masks = tl.full((LANES // 32, LANES), 0, tl.uint32)
    # Child row probabilities are sorted. Adding the same prefix preserves
    # this order. Rounded ties are resolved in favor of the earlier child.
    for node in tl.range(1, budget + 1):
        best = tl.max(pending, 0)
        parent = tl.min(tl.where(pending == best, lane, LANES), 0)
        own = lane == parent
        cursor = tl.sum(tl.where(own, cursors, 0), 0)
        prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        depth = cursor // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
        row = ((depth + 1) * NUM_CANDIDATES_PER_DEPTH + slot) * NUM_SORTED_CHILDREN
        next_score = _add_edge(
            prefix,
            tl.load(
                values
                + tl.minimum(
                    cursor + 1,
                    DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1,
                )
            ),
        )
        child_score = _add_edge(
            best,
            tl.load(
                values
                + tl.minimum(
                    row,
                    DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1,
                )
            ),
        )
        next_score = tl.where(
            cursor % NUM_SORTED_CHILDREN < NUM_SORTED_CHILDREN - 1,
            next_score,
            -float("inf"),
        )
        child_score = tl.where(depth + 1 < DRAFT_DEPTH, child_score, -float("inf"))
        pending = tl.where(
            lane == node, child_score, tl.where(own, next_score, pending)
        )
        cursors = tl.where(lane == node, row, tl.where(own, cursor + 1, cursors))
        prefixes = tl.where(lane == node, best, prefixes)
        previous = tl.sum(tl.where(own, first, 0), 0)
        first = tl.where(own, node, first)
        # Parent IDs use the lane capacity as their radix. The final node
        # never becomes a parent, even when its ID equals LANES.
        record = (
            depth * NUM_CANDIDATES_PER_DEPTH
            + slot
            + ID_BLOCK * (parent + LANES * (previous + 1))
        )
        descriptor = tl.where(lane == node - 1, record, descriptor)
        inherited = tl.sum(tl.where(lane[None, :] + 1 == parent, masks, 0), 1).to(
            tl.uint32
        )
        bit = tl.full((), 1, tl.uint32) << ((node - 1) % 32)
        visible = inherited | tl.where(word == (node - 1) // 32, bit, 0)
        masks = tl.where(lane[None, :] == node - 1, visible[:, None], masks)

    token_index = descriptor % ID_BLOCK
    all_tokens = tl.arange(0, ID_BLOCK)
    ids_ub = tl.load(
        ids + all_tokens, all_tokens < DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH, other=0
    ).to(tl.int32)
    valid = lane < budget
    tl.store(
        out_tokens + req * token_stride + lane, tl.gather(ids_ub, token_index, 0), valid
    )
    tl.store(
        out_depths + req * budget + lane,
        token_index // NUM_CANDIDATES_PER_DEPTH + 1,
        valid,
    )
    tl.store(out_parents + req * budget + lane, descriptor // ID_BLOCK % LANES, valid)
    tl.store(out_num_nodes_ptr + req, budget)
    out_first += req * (budget + 1)
    out_sibling += req * (budget + 1)
    tl.store(out_first + lane, first, valid)
    tl.store(out_first + budget, -1)
    sibling = descriptor // (ID_BLOCK * LANES) - 1
    tl.store(
        out_sibling + lane,
        tl.where(lane == 0, -1, tl.gather(sibling, tl.maximum(lane - 1, 0), 0)),
        valid,
    )
    tl.store(out_sibling + budget, tl.sum(tl.where(lane == budget - 1, sibling, 0), 0))
    bits = tl.arange(0, 32)
    for w in tl.static_range(LANES // 32):
        columns = w * 32 + bits
        mask_word = tl.sum(tl.where(word[:, None] == w, masks, 0), 0).to(tl.uint32)
        visibility = (mask_word[:, None] >> bits[None, :]) & 1
        tl.store(
            out_visibility_ptr
            + (req * budget + lane[:, None]) * budget
            + columns[None, :],
            visibility,
            valid[:, None] & (columns[None, :] < budget),
        )


def build_dflash_tree(
    candidate_ids: torch.Tensor,
    edge_logits: torch.Tensor,
    out: DFlashTree,
    *,
    block_size: int = 16,
) -> DFlashTree:
    """Fill persistent buffers from CandidateSelector.build_lattice scores."""
    batch_size, depth, candidates = candidate_ids.shape
    budget = out.tokens.shape[1]
    full_depth = block_size - 1
    if block_size not in (8, 12, 16):
        raise ValueError("Unsupported MegaTree draft block size")
    if candidates != 64 or depth not in (min(budget, full_depth), full_depth):
        raise ValueError(
            f"DFlash MegaTree expects 64 candidates and {min(budget, full_depth)} "
            f"reachable draft steps or the full {full_depth} steps"
        )
    if edge_logits.shape != (batch_size, depth, candidates, candidates):
        raise ValueError(
            "DFlash MegaTree requires a square transition lattice per step"
        )
    if out.tokens.shape[0] != batch_size:
        raise ValueError("DFlash MegaTree output batch must match the lattice")
    if candidate_ids.device.type != "npu":
        raise ValueError("DFlash MegaTree search requires Ascend NPU")
    if batch_size == 0:
        return out

    lanes = max(32, triton.next_power_of_2(budget))
    width = min(candidates, lanes)
    values, child_slots = torch.topk(
        edge_logits.float().log_softmax(dim=-1), width, dim=-1, sorted=True
    )
    _build_tree_best_first_kernel[(batch_size,)](
        candidate_ids.contiguous(),
        values,
        child_slots,
        out.tokens,
        out.depths,
        out.parents,
        out.num_nodes,
        out.visibility.view(torch.int8),
        out.first_child,
        out.next_sibling,
        budget,
        out.tokens.stride(0),
        depth,
        candidates,
        width,
        lanes,
        triton.next_power_of_2(depth * candidates),
        enable_auto_bind_sub_block=False,
    )
    return out
