"""KV layout of the STANDALONE draft.

The draft is a plain language model over the request's own tokens, so its slot i
holds token i. An EAGLE draft instead pairs token i + 1 with the target's hidden
state i in slot i. The STANDALONE draft therefore also writes the bonus token that
the target has sampled but not forwarded yet, one slot past the target's KV.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch

from sglang.srt.speculative.eagle_utils import alloc_spec_rows
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def reserve_prefill_bonus_slots(batch: ScheduleBatch) -> None:
    """Allocate the slot past every prompt that ends in this batch. Admission
    covers it: `request_demand` charges one page past the prompt."""
    page_size = batch.token_to_kv_pool_allocator.page_size
    allocated_lens = [req.kv.kv_allocated_len for req in batch.reqs]
    target_lens = [
        length if req is batch.chunked_req else ceil_align(length + 1, page_size)
        for req, length in zip(batch.reqs, allocated_lens, strict=True)
    ]
    alloc_spec_rows(batch, allocated_lens=allocated_lens, target_lens=target_lens)


def prefill_batch_with_bonus(
    batch: ScheduleBatch, *, bonus_tokens: torch.Tensor, req_to_token: torch.Tensor
) -> ScheduleBatch:
    """The draft's prefill: the target's rows, then the bonus token of every
    prompt that ends in this batch, in the slot reserved for it."""
    num_bonus = [int(req is not batch.chunked_req) for req in batch.reqs]
    bonus_slots = req_to_token[batch.req_pool_indices.long(), batch.seq_lens.long()]

    def append_bonus(rows: torch.Tensor, bonus: torch.Tensor) -> torch.Tensor:
        bonus = bonus.to(rows.dtype)
        pieces = []
        for i, row in enumerate(rows.split(batch.extend_lens)):
            pieces += [row, bonus[i : i + num_bonus[i]]]
        return torch.cat(pieces)

    num_bonus_cpu = torch.tensor(
        num_bonus,
        dtype=batch.seq_lens.dtype,
        pin_memory=is_pin_memory_available(batch.device),
    )
    draft_batch = copy.copy(batch)
    draft_batch.input_ids = append_bonus(batch.input_ids, bonus_tokens)
    draft_batch.out_cache_loc = append_bonus(batch.out_cache_loc, bonus_slots)
    draft_batch.extend_lens = [
        length + num for length, num in zip(batch.extend_lens, num_bonus, strict=True)
    ]
    draft_batch.extend_num_tokens = batch.extend_num_tokens + sum(num_bonus)
    # A blocking copy would wait for the target's forward.
    draft_batch.seq_lens = batch.seq_lens + num_bonus_cpu.to(
        batch.device, non_blocking=True
    )
    draft_batch.seq_lens_cpu = batch.seq_lens_cpu + num_bonus_cpu
    draft_batch.seq_lens_sum = int(draft_batch.seq_lens_cpu.sum())
    # The per-token logprob inputs describe the target's rows.
    draft_batch.return_logprob = False
    draft_batch.extend_input_logprob_token_ids = None
    # STANDALONE has no attention DP, so each list holds this rank's count.
    if batch.global_num_tokens is not None:
        draft_batch.global_num_tokens = [draft_batch.extend_num_tokens]
    if batch.draft_global_num_tokens is not None:
        draft_batch.draft_global_num_tokens = [draft_batch.extend_num_tokens]
    return draft_batch


def decode_batch_past_bonus(batch: ScheduleBatch) -> ScheduleBatch:
    """The draft's decode: its KV already holds the bonus token in slot
    ``seq_lens``, so its write window starts one slot after the target's."""
    draft_batch = copy.copy(batch)
    draft_batch.seq_lens = batch.seq_lens + 1
    if batch.seq_lens_cpu is not None:
        draft_batch.seq_lens_cpu = batch.seq_lens_cpu + 1
    if batch.seq_lens_sum is not None:
        draft_batch.seq_lens_sum = batch.seq_lens_sum + len(batch.seq_lens)
    return draft_batch
