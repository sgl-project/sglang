"""Select dLLM work for one scheduling pass."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from sglang.srt.dllm.blocks import DllmStep, OutputBlocks
from sglang.srt.dllm.config import uses_multi_block_prefill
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
    from sglang.srt.mem_cache.prefill_match import MatchScope


def block_quota(
    config: DllmConfig, *, input_tokens: int, is_prefill: bool | None = None
) -> int:
    if config.requires_separate_context_encoding:
        if is_prefill is False:
            return config.max_running_requests * config.block_size
        return input_tokens
    block_width = config.prefill_block_size if is_prefill else config.block_size
    return config.max_running_requests * block_width


class DllmAdmission:
    """Apply block boundaries while the common adder owns locks and accounting."""

    def __init__(self, config: DllmConfig, adder: PrefillAdder):
        self.adder = adder
        self.blocked_on_kv = False
        self._width = config.block_size
        self._prefill_width = max(config.block_size, config.prefill_block_size)
        self._separate = config.requires_separate_context_encoding
        self._multi_block = uses_multi_block_prefill(config)

    def _prefill_align(self) -> int:
        return math.lcm(self.adder.page_size, self._width)

    def _output_span(self, req: Req) -> int:
        remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        return OutputBlocks.at_input(req.dllm_config, req.seqlen).span(
            min(remaining, CLIP_MAX_NEW_TOKENS)
        )

    def _incoming_block(self, req: Req) -> BlockConstraint:
        # A host hit can move the prefix under the adder's temporary pin.
        # Synthetic masks cover output positions already priced in the span.
        width, end, align = self._width, None, None
        if self._separate:
            if req.is_dllm_prefill():
                width, end = None, req.dllm_block_offset
            else:
                end = len(req.full_untruncated_fill_ids)
        elif self._multi_block and req.is_dllm_prefill():
            width = self._prefill_width
            end = req.seqlen // self._width * self._width
            align = self._width
        return BlockConstraint(
            width=width,
            end=end,
            align=align,
            input_tokens=req.seqlen,
            output_tokens=self._output_span(req),
        )

    def add_incoming(
        self,
        req: Req,
        *,
        truncation_align_size: int | None,
        match: MatchScope | None = None,
    ) -> PrefillOutcome:
        return self.adder.add_one_req(
            req,
            has_chunked_req=True,
            truncation_align_size=truncation_align_size,
            block=self._incoming_block(req),
            match=match,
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
        separate_context = self._separate and step.mode == ForwardMode.EXTEND
        block_prefill = self._multi_block and step.is_prefill
        align = self._prefill_align() if block_prefill else 1
        minimum = 1 if separate_context else (align if block_prefill else step.width)
        if self.adder.rem_block_tokens < minimum or (
            block_prefill and self.adder.rem_input_tokens < minimum
        ):
            return AddReqResult.NO_TOKEN
        limit = step.width if reuses_kv else self._fresh_limit(req, step)
        if limit <= 0:
            if req.kv.holds_kv:
                self.blocked_on_kv = True
            return AddReqResult.NO_TOKEN

        # On a revisit the input can extend past the retained block.
        length = len(req.full_untruncated_fill_ids) - req.prefix_len
        if req.dllm_incomplete_ids:
            length = len(req.dllm_incomplete_ids)
        elif step.mode == ForwardMode.EXTEND:
            length = min(length, step.width)
        extend = min(length, limit)
        if block_prefill:
            extend = extend // align * align
            if extend <= 0:
                if req.kv.holds_kv:
                    self.blocked_on_kv = True
                return AddReqResult.NO_TOKEN
        if separate_context and not self.adder.mm_patches_fit(
            req, req.prefix_len, req.prefix_len + extend
        ):
            return AddReqResult.NO_TOKEN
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
        if not self._can_try_incoming(req, step):
            return AddReqResult.NO_TOKEN
        return AddReqResult.CONTINUE

    def _fresh_limit(self, req: Req, step: DllmStep) -> int:
        memory = self.adder.memory_budget
        remaining = self.adder.rem_block_tokens
        if self._separate and step.mode == ForwardMode.EXTEND:
            return memory.max_extend_tokens(req, limit=remaining)
        if self._multi_block and step.is_prefill:
            align = self._prefill_align()
            budget = min(remaining, self.adder.rem_input_tokens, step.width)
            budget = budget // align * align
            if budget < align:
                return 0
            if budget == align:
                return align if memory.can_fit_block(req, width=align) else 0
            max_mem = memory.max_extend_tokens(req, limit=budget)
            extend = max(align, min(budget, max_mem) // align * align)
            if memory.can_fit_block(req, width=extend):
                return extend
            if extend > align and memory.can_fit_block(req, width=align):
                return align
            return 0
        if remaining < step.width or not memory.can_fit_block(
            req, width=step.width, check_current=self._separate
        ):
            return 0
        return step.width

    def _can_try_incoming(self, req: Req, step: DllmStep) -> bool:
        if self.adder.rem_block_tokens <= 0:
            return False
        if self._multi_block and step.is_prefill and self.adder.rem_input_tokens <= 0:
            return False
        # A mixed pass can still use retained KV. With per-request pricing,
        # a different prefix can change the cost of the next write.
        if not self._separate or self.adder.memory_budget.prices_by_demand:
            return True
        return self._fresh_limit(req, step) > 0
