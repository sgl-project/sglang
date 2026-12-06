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
"""Beam helpers over ScheduleBatch: member-row tail layout, append/strip, retract,
beam-only check.

Everything here mutates or reads ScheduleBatch, but lives outside it so the
batch class carries only the beam_tail field and one-line hook calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, NamedTuple

import msgspec
import torch

from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class BeamTailEntry(NamedTuple):
    group: Any
    leader_idx: int  # index into batch.reqs
    start: int  # tail-relative
    end: int


class BeamTail(msgspec.Struct):
    num_base_rows: int
    entries: List[BeamTailEntry]  # one per group, in batch order


def append_beam_tail(batch: ScheduleBatch) -> None:
    """Append every live group's member rows after the reqs-aligned rows, so the
    decode forward (allocation, relay resolve, attention) covers them."""
    # Reqs-sized host metadata (sampling_info, top_logprobs_nums, rids, ...) is
    # intentionally NOT extended; the worker slices the tail off before sampling.
    assert batch.beam_tail is None
    entries = []
    tails = []
    tails_cpu = []
    leader_idx = []
    widths = []
    t = 0
    for i, req in enumerate(batch.reqs):
        group = req.beam_group
        if group is None or group.member_rows is None or group.retired:
            continue
        m = group.num_member_rows
        entries.append(BeamTailEntry(group, i, t, t + m))
        tails.append(group.member_rows)
        tails_cpu.append(group.member_rows_cpu)
        leader_idx.append(i)
        widths.append(m)
        t += m
    if not entries:
        return

    leader_idx_dev = async_h2d(leader_idx, dtype=torch.int64, device=batch.device)
    widths_dev = async_h2d(widths, dtype=torch.int64, device=batch.device)

    batch.req_pool_indices = torch.cat([batch.req_pool_indices, *tails])
    batch.req_pool_indices_cpu = torch.cat([batch.req_pool_indices_cpu, *tails_cpu])
    # output_size avoids a device-to-host read of the repeat counts (overlap host sync).
    batch.seq_lens = torch.cat(
        [
            batch.seq_lens,
            torch.repeat_interleave(
                batch.seq_lens[leader_idx_dev], widths_dev, output_size=t
            ),
        ]
    )
    if batch.seq_lens_cpu is not None:
        leader_idx_cpu = torch.tensor(leader_idx, dtype=torch.int64)
        widths_cpu = torch.tensor(widths, dtype=torch.int64)
        batch.seq_lens_cpu = torch.cat(
            [
                batch.seq_lens_cpu,
                torch.repeat_interleave(batch.seq_lens_cpu[leader_idx_cpu], widths_cpu),
            ]
        )
    batch.orig_seq_lens = torch.cat(
        [
            batch.orig_seq_lens,
            torch.repeat_interleave(
                batch.orig_seq_lens[leader_idx_dev], widths_dev, output_size=t
            ),
        ]
    )
    batch.seq_lens_sum = None
    batch.beam_tail = BeamTail(num_base_rows=len(batch.reqs), entries=entries)


def strip_beam_tail(batch: ScheduleBatch) -> None:
    """Restore the 1:1 reqs<->rows layout. Called at the entry of every batch
    mutation (filter / merge / prepare), so the tail spans one forward."""
    tail = batch.beam_tail
    if tail is None:
        return
    n = tail.num_base_rows
    assert n == len(batch.reqs), "reqs changed while a beam tail was attached"
    batch.beam_tail = None
    batch.req_pool_indices = batch.req_pool_indices[:n]
    batch.req_pool_indices_cpu = batch.req_pool_indices_cpu[:n]
    batch.seq_lens = batch.seq_lens[:n]
    if batch.seq_lens_cpu is not None:
        batch.seq_lens_cpu = batch.seq_lens_cpu[:n]
    batch.orig_seq_lens = batch.orig_seq_lens[:n]
    if batch.input_ids is not None:
        batch.input_ids = batch.input_ids[:n]
    batch.out_cache_loc = None
    batch.seq_lens_sum = None


def beam_launch_complete(req: Req) -> bool:
    """A launch-complete group leaves the batch: the overlap scheduler would
    otherwise run a forward for a group with no step left."""
    group = req.beam_group
    return group is not None and group.launch_complete()


def extra_beam_decode_tokens(reqs, *, page_size: int) -> int:
    tokens = 0
    for req in reqs:
        group = req.beam_group
        if group is None or group.member_rows is None:
            continue
        end = req.kv.kv_allocated_len
        if end % page_size == 0:
            tokens += group.num_member_rows * page_size
        elif end == group.prompt_len:
            tokens += group.beam_width * page_size
    return tokens


def prepare_paged_beam_decode(batch: ScheduleBatch) -> None:
    from sglang.srt.beam_search.fork import clone_paged_prompt_tail
    from sglang.srt.mem_cache.allocation import alloc_token_slots
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    tail = batch.beam_tail
    assert tail is not None
    allocator = batch.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    assert isinstance(pool, QSATokenToKVPool)
    for entry in tail.entries:
        group = entry.group
        if group.prompt_tail_slots is None and group.prompt_len % group.page_size:
            assert group.leader.kv.kv_allocated_len == group.prompt_len
            slots = alloc_token_slots(
                batch.tree_cache, group.beam_width * group.page_size
            )
            clone_paged_prompt_tail(
                group=group,
                req_to_token=batch.req_to_token_pool.req_to_token,
                pool=pool,
                new_slots=slots,
            )


def is_beam_only_batch(batch: ScheduleBatch) -> bool:
    """Every reqs-aligned row is a beam leader, so the sampler has no reader."""
    tail = batch.beam_tail
    if tail is not None:
        return len(tail.entries) == tail.num_base_rows
    mode = batch.forward_mode
    return (
        mode.is_extend()
        and not mode.is_mixed()
        and all(req.beam_group is not None for req in batch.reqs)
    )


def beam_retraction_order(sorted_indices: List[int], reqs: List[Req]) -> List[int]:
    """Beam groups are not retractable -- members alias the leader's prompt KV.
    Keep them, retract normal reqs first; the caller aborts the group instead."""
    if not any(reqs[i].beam_group is not None for i in sorted_indices):
        return sorted_indices
    return [i for i in sorted_indices if reqs[i].beam_group is not None] + [
        i for i in sorted_indices if reqs[i].beam_group is None
    ]


def beam_decode_budget(req: Req, normal_budget: int) -> int:
    group = req.beam_group
    beam_budget = None if group is None else group.decode_slot_budget()
    return normal_budget if beam_budget is None else beam_budget
