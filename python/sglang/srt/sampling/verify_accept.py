"""What a speculative verify accepted."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch
from typing_extensions import Self

from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.speculative.dspark_components.dspark_logprobs import (
    dspark_selected_logprobs,
)

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class VerifyAccept(msgspec.Struct, frozen=True):
    """A verify's accept as `VerifyStep` reads it, in one of two shapes:
    `TreeAccept` and `BlockAccept`, each defining its ``tokens``. ``accept_lens``
    [bs] counts the bonus token."""

    tokens: torch.Tensor
    accept_lens: torch.Tensor

    @property
    def width(self) -> int:
        raise NotImplementedError

    def accept_tokens(self) -> torch.Tensor:
        """[bs, width]; row i's first ``accept_lens[i]`` are its accepted tokens."""
        raise NotImplementedError

    def accept_mask(self) -> torch.Tensor:
        positions = torch.arange(self.width, device=self.accept_lens.device)
        return positions < self.accept_lens[:, None]

    def accept_rows(self) -> torch.Tensor:
        """[bs, width]: the verify row (of its flat logits) each position of
        ``accept_tokens`` came from."""
        raise NotImplementedError

    def first_row_only(self, batch_indices: torch.Tensor) -> Self:
        """This accept with each request in ``batch_indices`` cut to its first token,
        which sampling drew from the first row's own distribution. Returns new
        tensors and leaves this accept's as they are: they may be views of static
        graph or ring buffers."""
        raise NotImplementedError

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        """Writes the accepted tokens' logprobs into ``logits_output``."""
        raise NotImplementedError


class TreeAccept(VerifyAccept):
    """A tree verify's (EAGLE, NGRAM) accept: ``tokens`` are its flat
    per-position predictions and ``accept_index`` [bs, width] indexes them, -1
    past the accepted path."""

    accept_index: torch.Tensor

    @property
    def width(self) -> int:
        return self.accept_index.shape[1]

    def accept_tokens(self) -> torch.Tensor:
        return self.tokens[self.accept_index]

    def accept_rows(self) -> torch.Tensor:
        return self.accept_index

    def first_row_only(self, batch_indices: torch.Tensor) -> Self:
        accept_index = self.accept_index.clone()
        accept_index[:, 1:].index_fill_(0, batch_indices, -1)
        return msgspec.structs.replace(
            self,
            accept_lens=self.accept_lens.index_fill(0, batch_indices, 1),
            accept_index=accept_index,
        )

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        flat_accept_idx = self.accept_index.long().reshape(-1)
        compute_spec_logprobs(
            batch,
            logits_output,
            logits_output.next_token_logits[flat_accept_idx],
            self.tokens[flat_accept_idx],
            self.width,
        )


class BlockAccept(VerifyAccept):
    """A block verify's (DFlash, DSpark, DFly) accept, per request: the first
    ``num_correct_drafts`` drafts match the target, ``bonus_tokens`` follows
    them, and the first ``accept_lens`` tokens of ``tokens`` [bs, width]
    commit: ``num_correct_drafts + 1``, or one for a request that
    ``first_row_only`` cuts."""

    num_correct_drafts: torch.Tensor
    bonus_tokens: torch.Tensor
    # prefix_lens + accept_lens: every producer writes it so, and
    # first_row_only reads the prefix back from it.
    new_seq_lens: torch.Tensor
    # The accepted drafts a planned verify length cut; None without a cutoff.
    cap_trim_lens: Optional[torch.Tensor] = None

    @property
    def width(self) -> int:
        return self.tokens.shape[1]

    def accept_tokens(self) -> torch.Tensor:
        return self.tokens

    def accept_rows(self) -> torch.Tensor:
        return torch.arange(
            self.tokens.numel(), dtype=torch.int32, device=self.tokens.device
        ).view_as(self.tokens)

    def first_row_only(self, batch_indices: torch.Tensor) -> Self:
        """Unlike the cutoff (``cap_trim_lens``), the verify ran the full width.
        ``num_correct_drafts`` stays whole: the acceptance estimators read it."""
        cut = torch.zeros_like(self.accept_lens, dtype=torch.bool)
        cut.index_fill_(0, batch_indices, True)
        return msgspec.structs.replace(
            self,
            accept_lens=torch.where(cut, 1, self.accept_lens),
            bonus_tokens=torch.where(
                cut, self.tokens[:, 0].to(self.bonus_tokens.dtype), self.bonus_tokens
            ),
            new_seq_lens=torch.where(
                cut,
                self.new_seq_lens - self.accept_lens.to(self.new_seq_lens.dtype) + 1,
                self.new_seq_lens,
            ),
        )

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        bs = len(batch.seq_lens)
        width = self.width
        next_token_logits = logits_output.next_token_logits
        assert next_token_logits.shape[0] == bs * width, (
            f"block layout expects {bs * width} logits rows, got "
            f"{next_token_logits.shape[0]}"
        )
        fast_logprobs = dspark_selected_logprobs(batch, next_token_logits, self.tokens)
        if fast_logprobs is not None:
            logits_output.next_token_logprobs = fast_logprobs
            return
        compute_spec_logprobs(
            batch,
            logits_output,
            next_token_logits,
            self.tokens.reshape(-1),
            width,
        )
