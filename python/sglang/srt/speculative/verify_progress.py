"""Committed sequence progress, independent of draft KV allocation and padding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.runtime_context import get_spec, max_speculative_num_draft_tokens

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo


def max_decode_span(algorithm: SpeculativeAlgorithm | CustomSpecAlgo) -> int | None:
    """Maximum sequence advance in one launch, including adaptive growth."""
    if algorithm.is_none():
        return 1
    width = max_speculative_num_draft_tokens()
    if width is None:
        return None
    if algorithm.is_dflash():
        spec = get_spec()
        if spec.speculative_dflash_tree_budget is not None:
            # Only one path can commit, even when the tree has more rows.
            return min(width, spec.speculative_dflash_block_size)
    # UNO commits a clean root before the verify window.
    return width + int(algorithm.is_uno())


class VerifyProgress(msgspec.Struct, frozen=True):
    """Depths (start, end] retained from verify after processing this row.

    A root committed before verify moves the sequence but has no verify
    snapshot. The bonus token counts towards the verified span.
    """

    start: int
    end: int
    # Grammar termination can shorten the host output after device writes.
    device_end: int

    @property
    def fully_committed(self) -> bool:
        return self.end == self.device_end

    @classmethod
    def from_result(
        cls, req: Req, result: GenerationBatchResult, i: int
    ) -> VerifyProgress | None:
        """Read after updating the output history. Ordinary decode has no verify."""
        if result.num_correct_drafts_per_req_cpu is None:
            return None
        num_non_draft = result.num_non_draft_tokens_per_req
        num_accept = result.num_correct_drafts_per_req_cpu[i] + num_non_draft
        # Grammar can retain less than the worker committed to its live state.
        retained = num_accept if req.grammar is None else len(result.output_ids[i])
        verify_len = max(retained - (num_non_draft - 1), 0)
        end = req.seqlen - 1
        return cls(
            start=end - verify_len, end=end, device_end=end + num_accept - retained
        )
