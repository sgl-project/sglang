"""Select dLLM work for one scheduling pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.dllm.blocks import OutputBlocks
from sglang.srt.managers.scheduler_components.prefill_admission import (
    CLIP_MAX_NEW_TOKENS,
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
        self.blocked_on_kv = False
        self._width = config.block_size
        self._separate = config.requires_separate_context_encoding

    def _output_span(self, req: Req) -> int:
        remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        return OutputBlocks.at_input(req.dllm_config, req.seqlen).span(
            min(remaining, CLIP_MAX_NEW_TOKENS)
        )

    def _incoming_block(self, req: Req) -> BlockConstraint:
        # A host hit can move the prefix under the adder's temporary pin.
        # Synthetic masks cover output positions already priced in the span.
        width, end = self._width, None
        if self._separate:
            if req.is_dllm_prefill():
                width, end = None, req.dllm_block_offset
            else:
                end = len(req.full_untruncated_fill_ids)
        return BlockConstraint(
            width=width,
            end=end,
            input_tokens=req.seqlen,
            output_tokens=self._output_span(req),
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

        # On a revisit the input can extend past the retained block.
        length = len(req.full_untruncated_fill_ids) - req.prefix_len
        if req.dllm_incomplete_ids:
            length = len(req.dllm_incomplete_ids)
        elif context:
            length = min(length, step.width)
        minimum = 1 if context else step.width
        if limit < minimum:
            if (
                not reuses_kv
                and req.kv.holds_kv
                and self.adder.rem_block_tokens >= minimum
            ):
                self.blocked_on_kv = True
            return AddReqResult.NO_TOKEN

        extend = min(length, limit)
        # Reserve only positions beyond this block. An unfinished context
        # will return for its next slice before any output can be generated.
        decode_tokens = (
            max(0, req.seqlen + self._output_span(req) - (req.prefix_len + extend))
            if extend == length
            else 0
        )
        self.adder.commit_staged_block(
            req, extend_len=extend, max_new_tokens=decode_tokens, reuses_kv=reuses_kv
        )
        if not self._can_try_incoming(req, width=width):
            return AddReqResult.NO_TOKEN
        return AddReqResult.CONTINUE

    def _can_try_incoming(self, req: Req, *, width: int | None) -> bool:
        remaining = self.adder.rem_block_tokens
        if remaining <= 0:
            return False
        memory = self.adder.memory_budget
        # A mixed pass can still use retained KV. With per-request pricing,
        # a different prefix can change the cost of the next write.
        if not self._separate or memory.prices_by_demand:
            return True
        return (
            memory.block_limit(
                req,
                compute_tokens=remaining,
                width=width,
                aligned=False,
                reuses_kv=False,
            )
            > 0
        )
