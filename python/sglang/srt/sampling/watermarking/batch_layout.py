from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch


def num_prefill_rows(batch: ScheduleBatch) -> int:
    """The leading rows of the batch that prefill; the rest decode. 0 unless the
    batch extends."""
    if not batch.forward_mode.is_extend_without_speculative():
        return 0
    if batch.forward_mode.is_mixed():
        return len(batch.reqs) - len(batch.mix_running_indices_cpu)
    if batch.decoding_reqs is not None:
        return 0
    return len(batch.reqs)


def seed_and_commit_masks(
    reqs: Sequence[Req], num_prefill_rows: int
) -> tuple[list[bool], list[bool]]:
    """Per row, whether it seeds (its prefill completes in this step) and whether
    it commits (every row but an unfinished prefill chunk)."""
    seeds = [
        index < num_prefill_rows and req.extend_is_final
        for index, req in enumerate(reqs)
    ]
    commits = [index >= num_prefill_rows or seed for index, seed in enumerate(seeds)]
    return seeds, commits
