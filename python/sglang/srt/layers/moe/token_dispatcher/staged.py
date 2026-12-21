from __future__ import annotations

from abc import abstractmethod

import torch

from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    DispatchOutput,
)
from sglang.srt.layers.moe.topk import TopKOutput


class StagedDispatcher(BaseDispatcher):
    """Split all-to-all dispatch and combine into launch and completion phases."""

    @abstractmethod
    def _get_impl(self):
        pass

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> DispatchOutput:
        self.dispatch_a(hidden_states, topk_output)
        return self.dispatch_b()

    def dispatch_a(self, hidden_states: torch.Tensor, topk_output: TopKOutput):
        assert self._stage == self._stages.INITIAL
        self._stage = self._stages.AFTER_DISPATCH_A
        self._dispatch_intermediate_state = self._get_impl().dispatch_a(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )

    def dispatch_b(self):
        assert self._stage == self._stages.AFTER_DISPATCH_A
        self._stage = self._stages.AFTER_DISPATCH_B
        inner_state = self._dispatch_intermediate_state
        del self._dispatch_intermediate_state
        return self._get_impl().dispatch_b(*inner_state)

    def combine(self, combine_input: CombineInput) -> torch.Tensor:
        self.combine_a(combine_input)
        return self.combine_b()

    def combine_a(self, combine_input: CombineInput):
        hidden_states, topk_ids, topk_weights = combine_input
        assert self._stage == self._stages.AFTER_DISPATCH_B
        self._stage = self._stages.AFTER_COMBINE_A
        self._combine_intermediate_state = self._get_impl().combine_a(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )

    def combine_b(self):
        assert self._stage == self._stages.AFTER_COMBINE_A
        self._stage = self._stages.INITIAL
        inner_state = self._combine_intermediate_state
        del self._combine_intermediate_state
        return self._get_impl().combine_b(*inner_state)
