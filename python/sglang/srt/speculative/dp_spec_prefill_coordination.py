"""Plan token counts for prefill and speculative decoding across DP ranks."""

from typing import List, Optional

import msgspec
import torch


class DPSpecPrefillCoordinationPlan(msgspec.Struct, frozen=True):
    # Counts from the scheduler: prefill token counts or decode request counts.
    counts: List[int]
    logprob_counts: List[int]
    prefills: torch.Tensor
    draft_width: int
    verify_width: int
    dspark_prefill_mask: Optional[List[bool]] = None
    dspark_draft_mask: Optional[List[bool]] = None
    draft_logprob_counts: Optional[List[int]] = None

    @classmethod
    def for_dspark(cls, counts, logprob_counts, prefills, draft_width, verify_width):
        plan = cls(counts, logprob_counts, prefills, draft_width, verify_width)
        if not plan.heterogeneous:
            return plan
        return msgspec.structs.replace(
            plan,
            dspark_prefill_mask=prefills.bool().tolist(),
            dspark_draft_mask=[False] * len(counts),
        )

    @property
    def heterogeneous(self):
        return any(p and n for p, n in zip(self.prefills, self.counts)) and any(
            not p and n for p, n in zip(self.prefills, self.counts)
        )

    def phase_counts(self, phase):
        if phase == "draft":
            tokens = [
                0 if p else n * self.draft_width
                for p, n in zip(self.prefills, self.counts)
            ]
            return tokens, tokens
        if phase not in ("target", "draft_extend"):
            raise ValueError("Unknown DP speculative phase")
        logprob_source = (
            self.draft_logprob_counts
            if phase == "draft_extend" and self.draft_logprob_counts is not None
            else self.logprob_counts
        )
        return (
            [
                n if p else n * self.verify_width
                for p, n in zip(self.prefills, self.counts)
            ],
            [
                n if p else n * self.verify_width
                for p, n in zip(self.prefills, logprob_source)
            ],
        )

    def apply(self, batch, phase, rank, *, local_only):
        tokens, logprobs = self.phase_counts(phase)
        prefill_mask = (
            self.dspark_draft_mask if phase == "draft" else self.dspark_prefill_mask
        )
        # Local drafts and EP-only batches retain only this rank's counts.
        if local_only:
            tokens, logprobs = [tokens[rank]], [logprobs[rank]]
            if prefill_mask is not None:
                prefill_mask = [prefill_mask[rank]]
        batch.global_num_tokens = tokens
        batch.global_num_tokens_for_logprob = logprobs
        batch.dp_spec_prefill_coordination_applied = True
        batch.dp_spec_prefill_coordination_prefills = prefill_mask
        batch.is_extend_in_batch = True
        batch.can_run_decode_cuda_graph = False
        batch.can_run_dp_prefill_cuda_graph = False
