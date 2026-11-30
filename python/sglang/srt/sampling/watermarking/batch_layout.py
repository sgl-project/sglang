from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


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
