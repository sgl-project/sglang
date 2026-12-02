"""Strict-thinking grammar wrapper for Ergo."""

import torch

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject


class ErgoReasonerGrammarObject(ReasonerGrammarObject):
    """Strict thinking for Ergo requires a non-empty reasoning block.

    The reasoning close ``<ctrl2>`` is masked until at least one reasoning token
    has been generated. When the thinking budget is exhausted the close is
    allowed regardless, so the block always terminates.
    """

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        super().fill_vocab_mask(vocab_mask, idx)
        if (
            self.enable_token_filter
            and self._block_is_empty()
            and self._can_think_more()
        ):
            self.token_filter_fn(
                vocab_mask,
                list(self.think_end_ids),
                idx,
                is_allowed=False,
                reset_vocab_mask=False,
            )

    def _block_is_empty(self) -> bool:
        return (
            self._is_thinking()
            and self._matched_think_end_tokens == 0
            and self.tokens_in_think == len(self._opening)
        )
