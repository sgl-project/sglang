"""What a speculative verify accepted."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.layers.logprob_processor import compute_spec_logprobs

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class VerifyAccept(msgspec.Struct):
    """A verify's accept as `VerifyStep` reads it, in one of two shapes:
    `TreeAccept` and `ChainAccept`."""

    @property
    def accept_lens(self) -> torch.Tensor:
        """[bs], including the bonus token."""
        raise NotImplementedError

    def accept_tokens(self) -> torch.Tensor:
        """[bs, width]; row i's first ``accept_lens[i]`` are its accepted tokens."""
        raise NotImplementedError

    def accept_mask(self) -> torch.Tensor:
        """[bs, width] bool, set at the accepted positions of ``accept_tokens``."""
        raise NotImplementedError

    def accept_rows(self) -> torch.Tensor:
        """[bs, width]: the verify row (of its flat logits) each position of
        ``accept_tokens`` came from."""
        raise NotImplementedError

    def restrict_to_first_row(self, indices: torch.Tensor) -> None:
        """Cut the accept of each request in ``indices`` to its first token: the
        first row's own distribution, so sampling stays exact."""
        raise NotImplementedError

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        """The accepted tokens' logprobs, into ``logits_output``."""
        raise NotImplementedError


class TreeAccept(VerifyAccept, frozen=True):
    """A tree verify's (EAGLE, NGRAM) accept: ``tokens`` are its flat
    per-position predictions and ``accept_index`` [bs, width] indexes them, -1
    past the accepted path."""

    tokens: torch.Tensor
    accept_lens: torch.Tensor
    accept_index: torch.Tensor

    def accept_tokens(self) -> torch.Tensor:
        return self.tokens[self.accept_index]

    def accept_mask(self) -> torch.Tensor:
        return self.accept_index >= 0

    def accept_rows(self) -> torch.Tensor:
        return self.accept_index

    def restrict_to_first_row(self, indices: torch.Tensor) -> None:
        """In place."""
        self.accept_lens.index_fill_(0, indices, 1)
        self.accept_index[:, 1:].index_fill_(0, indices, -1)

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        flat_accept_idx = self.accept_index.long().reshape(-1)
        compute_spec_logprobs(
            batch,
            logits_output,
            logits_output.next_token_logits[flat_accept_idx],
            self.tokens[flat_accept_idx],
            self.accept_index.shape[1],
        )


class ChainAccept(VerifyAccept):
    """A chain verify's (DFlash, DSpark, DFly) accept, per request: the first
    ``correct_len`` drafts match the target, ``bonus`` follows them, and the
    first ``commit_lens`` tokens of ``out_tokens`` [bs, width] commit:
    ``correct_len + 1``, or one for a request that ``restrict_to_first_row``
    cuts."""

    correct_len: torch.Tensor
    bonus: torch.Tensor
    commit_lens: torch.Tensor
    out_tokens: torch.Tensor
    # prefix_lens + commit_lens: every producer writes it so, and
    # restrict_to_first_row reads the prefix back from it.
    new_seq_lens: torch.Tensor
    # The accepted drafts a planned verify length cut; None without a cutoff.
    cap_trim_lens: Optional[torch.Tensor] = None

    @property
    def accept_lens(self) -> torch.Tensor:
        return self.commit_lens

    def accept_tokens(self) -> torch.Tensor:
        return self.out_tokens

    def accept_mask(self) -> torch.Tensor:
        positions = torch.arange(
            self.out_tokens.shape[1], device=self.out_tokens.device
        )
        return positions < self.commit_lens[:, None]

    def accept_rows(self) -> torch.Tensor:
        """Out token (b, j) comes from verify row ``b * width + j``."""
        return torch.arange(
            self.out_tokens.numel(), dtype=torch.int32, device=self.out_tokens.device
        ).view_as(self.out_tokens)

    def restrict_to_first_row(self, indices: torch.Tensor) -> None:
        """Commits ``out_tokens[:, 0]``. The verify ran the full width and the
        cut follows the accept, unlike the cutoff (``cap_trim_lens``), which
        verifies fewer rows; ``correct_len`` stays whole: the acceptance
        estimators read it. Replaces ``commit_lens``, ``bonus``, and
        ``new_seq_lens`` with new tensors: the accept's may be views of static
        graph or ring buffers."""
        cut = torch.zeros_like(self.commit_lens, dtype=torch.bool)
        cut.index_fill_(0, indices, True)
        self.new_seq_lens = torch.where(
            cut,
            self.new_seq_lens - self.commit_lens.to(self.new_seq_lens.dtype) + 1,
            self.new_seq_lens,
        )
        self.commit_lens = torch.where(cut, 1, self.commit_lens)
        self.bonus = torch.where(
            cut, self.out_tokens[:, 0].to(self.bonus.dtype), self.bonus
        )

    def compute_logprobs(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        bs = len(batch.seq_lens)
        width = self.out_tokens.shape[1]
        next_token_logits = logits_output.next_token_logits
        # Guards the layout contract the identity gather rests on: out token
        # (b, j) must come from logits row b * width + j.
        assert next_token_logits.shape[0] == bs * width, (
            f"chain layout expects {bs * width} logits rows, got "
            f"{next_token_logits.shape[0]}"
        )
        compute_spec_logprobs(
            batch,
            logits_output,
            next_token_logits,
            self.out_tokens.reshape(-1),
            width,
        )
