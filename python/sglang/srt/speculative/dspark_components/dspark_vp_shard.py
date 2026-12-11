from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.communication.dspark_sharded_accept import (
    accept_sampling_sharded,
)
from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all
from sglang.srt.layers.nvlink_vocab_gather import (
    pack_and_gather_verify_meta,
    vp_group_verify_plan,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.models.dspark import VocabShard
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise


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


def accept_vp_shards(
    vp_group: GroupCoordinator,
    shard: VocabShard,
    noise: DraftNoise,
    *,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    slots: int,
    candidates: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    cutoff_verify_lens: torch.Tensor | None = None,
    simulated_num_correct_drafts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather peer metadata, sample stacked logits, and return this rank's live rows."""
    vp_size = vp_group.world_size
    vp_rank = vp_group.rank_in_group
    bs = candidates.shape[0] if candidates is not None else 0
    bsg = target_logits.shape[0] // (vp_size * slots)
    vp_cands, vp_temps, vp_sim_lens = pack_and_gather_verify_meta(
        shard.gather.gather_stacked,
        bsg=bsg,
        slots=slots,
        device=target_logits.device,
        candidates=candidates,
        temperatures=temperatures,
        simulated_num_correct_drafts=simulated_num_correct_drafts,
    )
    vp_len, vp_bonus, vp_trim = accept_sampling_sharded(
        candidates=vp_cands,
        target_logits=target_logits,
        draft_logits=draft_logits[: vp_size * bsg],
        temperatures=vp_temps,
        vocab_start=shard.start,
        width=shard.width,
        gather_stacked=shard.gather.gather_stacked,
        key=noise.key,
        offset=noise.offset,
        target_sharded=True,
        simulated_num_correct_drafts=vp_sim_lens,
    )
    start = vp_rank * bsg
    local_len = vp_len[start : start + bs]
    local_bonus = vp_bonus[start : start + bs]
    local_trim = vp_trim[start : start + bs]
    if cutoff_verify_lens is not None:
        assert candidates is not None
        cap = cutoff_verify_lens[:bs].to(local_len.dtype) - 1
        capped = torch.minimum(local_len, cap)
        local_trim = local_len - capped
        trimmed = capped < local_len
        row_idx = torch.arange(bs, device=candidates.device)
        col_idx = torch.clamp(capped + 1, max=slots - 1).long()
        local_bonus = torch.where(trimmed, candidates[row_idx, col_idx], local_bonus)
        local_len = capped
    return local_len, local_bonus, local_trim
