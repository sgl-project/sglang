# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fork primitives for beam member rows (share-on-fork KV).

Members are not requests: each is one physical req_to_token row spawned
decode-ready after the leader's prefill -- no member prefill; its first
decode step computes the selected token's KV like normal decode.

- alias: members share immutable prompt KV. With paged QSA, each row needs
  its own writable copy of an unaligned prompt tail.
- reparent: remap req_to_token onto the parent's immutable history, and copy
  the last partial QSA page when siblings would otherwise write the same page.
  Reclaim orphaned slots or pages off the launch path.
- free: sharing means several rows can name one slot, so the decode region is
  owned by the GROUP and released once, deduped; the aliased prompt stays the
  leader's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from sglang.srt.beam_search.beam_group import BeamGroup
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool


class StagedOrphans(NamedTuple):
    """A remap's before/after mapping, awaiting the deferred set difference."""

    tick: int
    old_mapping: torch.Tensor
    new_mapping: torch.Tensor


# Margin so row-side length limits can never truncate before the coordinator's
# deterministic advance_final.
MEMBER_LENGTH_MARGIN = 4


def neutral_member_sampling_params(leader_params):
    """Raw logprob scoring, and no leader-side finish path: the coordinator owns
    all stop/length semantics, so stops are stripped and ignore_eos forced."""
    from sglang.srt.sampling.sampling_params import SamplingParams

    return SamplingParams(
        max_new_tokens=(leader_params.max_new_tokens or 0) + MEMBER_LENGTH_MARGIN,
        temperature=1.0,
        top_p=1.0,
        min_p=0.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        min_new_tokens=0,
        n=1,
        ignore_eos=True,
        skip_special_tokens=leader_params.skip_special_tokens,
        spaces_between_special_tokens=leader_params.spaces_between_special_tokens,
    )


def alias_members_prompt_kv(
    req_to_token: torch.Tensor,
    dst_rows: torch.Tensor,
    leader_row: int,
    prompt_len: int,
) -> None:
    """One indexed copy for all members, which share leader_row + prompt_len.
    Any tree lock stays the leader's; members never touch the tree."""
    req_to_token[dst_rows, :prompt_len] = req_to_token[leader_row, :prompt_len]


def free_member_rows(group, storage) -> None:
    """Release the decode-suffix KV plus the member row slots through the KV
    storage. Idempotent; must run while the leader's kv info still carries the
    lockstep allocated length."""
    if group.member_rows is None:
        return
    leader = group.leader
    start = group.prompt_len
    end = leader.kv.kv_allocated_len
    if group.page_size > 1:
        if end > start:
            page_size = group.page_size
            page_start = start // page_size * page_size
            table = storage.requests.req_to_token
            slots = table[group.all_rows, page_start:end:page_size]
            storage.free_tokens(slots.flatten().unique())
            if group.prompt_tail_slots is not None:
                table[leader.kv.req_pool_idx, page_start:start] = (
                    group.prompt_tail_slots
                )
                group.prompt_tail_slots = None
            leader.kv.set_row_len(start)
    elif end > start:
        # The rewind below is required: without it the leader's own per-Req
        # release frees this decode region a second time.
        retained = group.retained_kv_columns
        if retained is None:
            slots = storage.requests.req_to_token[group.all_rows, start:end]
            storage.free_tokens(slots.flatten().unique())
        else:
            unremapped = start + len(retained)
            assert unremapped <= end
            parts = retained
            if unremapped < end:
                slots = storage.requests.req_to_token[group.all_rows, unremapped:end]
                parts = [*retained, slots.flatten()]
            storage.free_tokens(torch.cat(parts) if len(parts) > 1 else parts[0])
            retained.clear()
        leader.kv.set_row_len(start)
    storage.release_rows(group.member_rows_cpu.tolist())
    group.member_rows = None
    group.member_rows_cpu = None
    group.all_rows = None


def remap_kv_mapping(
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    parent_idx: torch.Tensor,
    prefix_len: int,
    seq_len: int,
):
    """Returns (old_mapping, new_mapping) so the caller can reclaim the slots no
    surviving row references any more."""
    # Rows are length-synchronized, so a survivor's history is exactly its
    # parent's window, including the token just computed at seq_len-1.
    old_mapping = req_to_token[rows, prefix_len:seq_len]
    new_mapping = old_mapping[parent_idx]
    req_to_token[rows, prefix_len:seq_len] = new_mapping
    return old_mapping, new_mapping


def clone_paged_prompt_tail(
    *,
    group: BeamGroup,
    req_to_token: torch.Tensor,
    pool: QSATokenToKVPool,
    new_slots: torch.Tensor,
) -> None:
    page_size = group.page_size
    tail_len = group.prompt_len % page_size
    start = group.prompt_len - tail_len
    rows = group.all_rows
    assert tail_len and rows is not None and group.prompt_tail_slots is None
    original = req_to_token[
        group.leader.kv.req_pool_idx, start : group.prompt_len
    ].clone()
    target = new_slots.view(group.beam_width, page_size)[:, :tail_len]
    pool.copy_beam_page_prefix(src=original.expand_as(target), dst=target)
    group.prompt_tail_slots = original
    req_to_token[rows, start : group.prompt_len] = target.to(req_to_token.dtype)


def remap_paged_kv(
    *,
    group: BeamGroup,
    req_to_token: torch.Tensor,
    pool: QSATokenToKVPool,
    parents: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_size = group.page_size
    rows = group.all_rows
    start = group.prompt_len // page_size * page_size
    tail_start = seq_len // page_size * page_size
    complete = req_to_token[rows, start:tail_start]
    inherited = complete[parents]
    req_to_token[rows, start:tail_start] = inherited
    if tail_start < seq_len:
        # Complete pages can alias; the next token appends into the partial page.
        old_tail = req_to_token[rows, tail_start]
        new_tail, _, _ = plan_state_forks(slots=old_tail, parents=parents)
        offsets = torch.arange(seq_len - tail_start, device=rows.device)
        target = new_tail[:, None] + offsets
        pool.copy_beam_page_prefix(src=old_tail[parents, None] + offsets, dst=target)
        req_to_token[rows, tail_start:seq_len] = target.to(req_to_token.dtype)
    return complete[:, ::page_size], inherited[:, ::page_size]


def plan_state_forks(
    *,
    slots: torch.Tensor,
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Give one child each parent's slot and use dead slots for its siblings."""
    width = slots.numel()
    rows = torch.arange(width, dtype=parents.dtype, device=parents.device)
    first_child = torch.full_like(rows, width).scatter_reduce_(
        0, parents, rows, reduce="amin"
    )
    inherits = first_child[parents] == rows
    dead = first_child == width
    # Pack dead rows by prefix sum without synchronizing for a dynamic shape.
    dead_rank = dead.cumsum(0) - 1
    dead_rows = rows.new_zeros(width + 1)
    dead_rows.scatter_(0, torch.where(dead, dead_rank, width), rows)
    clone_rank = (~inherits).cumsum(0) - 1
    src = slots[parents]
    dst = slots[dead_rows[clone_rank.clamp_min(0)]]
    return (
        torch.where(inherits, src, dst),
        torch.where(inherits, 0, src),
        torch.where(inherits, 0, dst),
    )


def collect_orphan_slots(old_mapping: torch.Tensor, new_mapping: torch.Tensor):
    """Slots referenced before the remap and by nobody after it. Data-dependent
    shape (unique/isin), so it synchronizes -- keep it off the launch path."""
    old_slots = old_mapping.flatten().unique()
    new_slots = new_mapping.flatten().unique()
    return old_slots[~torch.isin(old_slots, new_slots)]
