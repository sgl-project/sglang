from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all
from sglang.srt.layers.nvlink_vocab_gather import vp_group_verify_plan

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput


def resolve_verify_shards(
    group: GroupCoordinator,
    output: LogitsProcessorOutput | None,
    draft_logits: torch.Tensor | None,
    *,
    bs: int,
    slots: int,
    draft_vocab_size: int,
    can_accept: bool,
    need_full_draft: bool,
) -> tuple[bool, torch.Tensor | None]:
    """Run the same collective sequence for active and idle (bs=0) peers."""
    shard = output.next_token_logits_vocab_shard if output is not None else None
    use_shards, gather_draft = vp_group_verify_plan(
        group,
        can_vp_sharded=can_accept,
        has_target_shard=shard is not None,
        has_draft_shard=draft_logits is not None,
        need_draft_fallback=need_full_draft,
    )
    if use_shards:
        return True, None
    if shard is not None:
        output.next_token_logits = row_all_to_all(
            group,
            output.next_token_logits,
            local_rows=bs * slots,
            vocab_size=shard.vocab_size,
            softcap=None,
        )
        output.next_token_logits_vocab_shard = None
    if not gather_draft:
        return False, None
    assert draft_logits is not None
    gamma = draft_logits.shape[1]
    vocab = shard.vocab_size if shard is not None else draft_vocab_size
    full = row_all_to_all(
        group,
        draft_logits.flatten(0, 1),
        local_rows=bs * gamma,
        vocab_size=vocab,
        softcap=None,
    )
    return False, full.view(bs, gamma, vocab)
