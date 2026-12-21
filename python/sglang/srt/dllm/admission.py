"""Select dLLM work for one scheduling pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    BlockConstraint,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.mem_cache.allocation import reuses_block_kv
from sglang.srt.mem_cache.capacity import capacity_decision
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.dllm.config import DllmConfig
    from sglang.srt.managers.req import Req


def block_quota(config: DllmConfig, *, input_tokens: int) -> int:
    if config.requires_separate_context_encoding:
        return input_tokens
    return config.max_running_requests * config.block_size


class DllmAdmission:
    """Apply block boundaries while the common adder owns locks and accounting."""

    def __init__(self, config: DllmConfig, adder: PrefillAdder):
        self.adder = adder
        self._width = config.block_size
        self._separate = config.requires_separate_context_encoding

    def _incoming_block(self, req: Req) -> BlockConstraint:
        # A host hit can move the prefix under the adder's temporary pin.
        if not self._separate:
            return BlockConstraint(width=self._width)
        if req.is_dllm_prefill():
            return BlockConstraint(
                width=req.dllm_block_offset, end=req.dllm_block_offset
            )
        return BlockConstraint(
            width=self._width, end=len(req.full_untruncated_fill_ids)
        )

    def add_incoming(
        self, req: Req, *, truncation_align_size: int | None
    ) -> PrefillOutcome:
        return self.adder.add_one_req(
            req,
            has_chunked_req=True,
            truncation_align_size=truncation_align_size,
            block=self._incoming_block(req),
        )

    def add_staged_reqs(self, reqs: list[Req]) -> AddReqResult:
        # Even after a refusal, a later block can reuse its existing KV.
        result = AddReqResult.CONTINUE
        for req in reqs:
            if self.add_staged(req) == AddReqResult.NO_TOKEN:
                result = AddReqResult.NO_TOKEN
        return result

    @capacity_decision
    def add_staged(self, req: Req) -> AddReqResult:
        memory = self.adder.memory_budget
        reuses_kv = reuses_block_kv(req)
        memory.prepare_block_for_pricing(req)
        step = req.next_dllm_step()
        context = step.mode == ForwardMode.EXTEND
        width = None if context else step.width
        limit = memory.block_limit(
            req,
            compute_tokens=self.adder.rem_block_tokens,
            width=width,
            aligned=not self._separate,
            reuses_kv=reuses_kv,
        )
        if limit <= 0:
            return AddReqResult.NO_TOKEN

        # On a revisit the input can extend past the retained block.
        length = len(req.full_untruncated_fill_ids) - req.prefix_len
        if req.dllm_incomplete_ids:
            length = len(req.dllm_incomplete_ids)
        elif context:
            length = min(length, step.width)
        if length > limit and (
            req.dllm_incomplete_ids or (self._separate and not context)
        ):
            return AddReqResult.NO_TOKEN

        extend = min(length, limit)
        decode_tokens = (
            memory.block_decode_tokens(req, end=req.prefix_len + extend)
            if extend == length
            else 0
        )
        self.adder.commit_staged_block(
            req, extend_len=extend, max_new_tokens=decode_tokens, reuses_kv=reuses_kv
        )
        if not memory.can_scan_blocks(
            req,
            compute_tokens=self.adder.rem_block_tokens,
            width=width,
            aligned=not self._separate,
        ):
            return AddReqResult.NO_TOKEN
        return AddReqResult.CONTINUE
