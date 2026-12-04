from __future__ import annotations

from typing import Any

import torch


def apply_draft_token_penalties(
    next_token_logits: torch.Tensor,
    candidates: torch.Tensor,
    sampling_info: Any,
) -> None:
    """Apply penalties from the draft tokens of a verify block to its rows, in place.

    ``candidates[:, 0]`` is the root: the token committed by the previous verify step
    (its bonus token). ``candidates[:, 1:]`` are the drafts. Verify row ``j`` is the
    target's distribution at input position ``j``, conditioned on ``candidates[0..j]``.

    The precomputed ``acc_*_penalties`` already cover the committed context, and the
    root is part of it: every committed token, bonus included, is fed to the
    penalizers after each verify step. Row ``j`` therefore adds exactly the drafts
    ``candidates[1..j]``; row 0 adds nothing.

    Presence and repetition penalties are set-based: a draft token is applied once per
    row, and not at all when the committed state already holds it. Frequency penalties
    count every draft occurrence.
    """
    presence_penalties = getattr(sampling_info, "draft_presence_penalties", None)
    frequency_penalties = getattr(sampling_info, "draft_frequency_penalties", None)
    repetition_penalties = getattr(sampling_info, "draft_repetition_penalties", None)
    if (
        presence_penalties is None
        and frequency_penalties is None
        and repetition_penalties is None
    ):
        return

    bs, draft_token_num = candidates.shape
    if draft_token_num <= 1:
        return

    logits = next_token_logits.view(bs, draft_token_num, -1)
    device = logits.device
    positions = torch.arange(draft_token_num, device=device)

    # duplicate[b, d] is true when an earlier DRAFT position (1..d-1) already holds the
    # same token, so presence/repetition penalties are applied once per token. The root
    # is not compared: it is in the committed state, which the token_is_present /
    # token_already_scaled checks below cover.
    same_token = candidates[:, :, None] == candidates[:, None, :]
    earlier_draft = (positions[None, :] < positions[:, None]) & (positions[None, :] >= 1)
    duplicate = (same_token & earlier_draft[None, :, :]).any(dim=2)

    base_presence = getattr(sampling_info, "draft_cumulated_presence_penalties", None)
    base_repetition = getattr(
        sampling_info, "draft_cumulated_repetition_penalties", None
    )

    for draft_pos in range(1, draft_token_num):
        tokens = candidates[:, draft_pos]
        # Rows draft_pos .. draft_token_num-1 are conditioned on this draft token.
        tail_len = draft_token_num - draft_pos
        row_indices = torch.arange(bs, device=device).unsqueeze(1).expand(bs, tail_len)
        position_indices = (
            torch.arange(draft_pos, draft_token_num, device=device)
            .unsqueeze(0)
            .expand(bs, tail_len)
        )
        token_indices = tokens.unsqueeze(1).expand(bs, tail_len)
        tail = logits[row_indices, position_indices, token_indices]
        tail_shape = tail.shape

        set_mask = (~duplicate[:, draft_pos]).unsqueeze(1).expand(tail_shape)

        if presence_penalties is not None:
            token_is_present = torch.zeros((bs,), dtype=torch.bool, device=device)
            if base_presence is not None:
                token_is_present = (
                    base_presence.gather(1, tokens.unsqueeze(1)).squeeze(1) != 0
                )
            presence_mask = set_mask & ~token_is_present.unsqueeze(1)
            tail = tail - (
                presence_penalties.to(tail.dtype) * presence_mask.to(tail.dtype)
            )

        if frequency_penalties is not None:
            # Frequency counts each draft occurrence, duplicates included.
            tail = tail - frequency_penalties.to(tail.dtype)

        if repetition_penalties is not None:
            token_already_scaled = torch.zeros((bs,), dtype=torch.bool, device=device)
            if base_repetition is not None:
                token_already_scaled = (
                    base_repetition.gather(1, tokens.unsqueeze(1)).squeeze(1) != 1.0
                )
            repetition_mask = set_mask & ~token_already_scaled.unsqueeze(1)
            scale = repetition_penalties.to(tail.dtype)
            scaled = torch.where(tail < 0, tail * scale, tail / scale)
            tail = torch.where(repetition_mask, scaled, tail)

        logits[row_indices, position_indices, token_indices] = tail
