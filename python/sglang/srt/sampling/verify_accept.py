"""What a speculative verify accepted."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch


class VerifyAccept(msgspec.Struct, frozen=True):
    """A tree verify (EAGLE, NGRAM) gives ``tokens`` as its flat per-position
    predictions and ``accept_index`` [bs, width] into them, -1 past the
    accepted path. A chain verify (DFlash, DSpark) gives ``tokens`` as its
    [bs, width] blocks and no ``accept_index``: each row accepts a prefix."""

    tokens: torch.Tensor
    # [bs], including the bonus token.
    accept_lens: torch.Tensor
    accept_index: Optional[torch.Tensor] = None

    def accept_tokens(self) -> torch.Tensor:
        """[bs, width]; row i's first ``accept_lens[i]`` are its accepted tokens."""
        if self.accept_index is None:
            return self.tokens
        return self.tokens[self.accept_index]

    def accept_mask(self) -> torch.Tensor:
        """[bs, width] bool, set at the accepted positions of ``accept_tokens``."""
        if self.accept_index is not None:
            return self.accept_index >= 0
        positions = torch.arange(self.tokens.shape[1], device=self.tokens.device)
        return positions < self.accept_lens[:, None]

    def restrict_to_first_row(self, indices: torch.Tensor) -> None:
        """Cut the tree accept of each request in ``indices`` to its first token,
        in place: the first row's own distribution, so sampling stays exact. The
        verify ran the full width and the cut follows the accept, unlike the
        cutoff (``ChainAccept.cap_trim_lens``), which verifies fewer rows."""
        self.accept_lens.index_fill_(0, indices, 1)
        self.accept_index[:, 1:].index_fill_(0, indices, -1)

    def as_commit(self) -> VerifyAccept:
        return self


class ChainAccept(msgspec.Struct):
    """A chain verify's (DFlash, DSpark) accept, per request: the first
    ``correct_len`` drafts match the target, ``bonus`` follows them, and the
    first ``commit_lens`` tokens of ``out_tokens`` [bs, width] commit:
    ``correct_len + 1``, or one for a request that ``restrict_to_first_row``
    cuts."""

    correct_len: torch.Tensor
    bonus: torch.Tensor
    commit_lens: torch.Tensor
    out_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    # The accepted drafts a planned verify length cut; None without a cutoff.
    cap_trim_lens: Optional[torch.Tensor] = None
    # DSpark's verify epilogue wrote the accept and ran its commits (the verify
    # graph's fold, or the sampling-accept region, eager at warmup and at
    # uncaptured sizes); its tensors are views of the epilogue's buffers.
    in_graph: bool = False

    def restrict_to_first_row(self, indices: torch.Tensor) -> None:
        """Cut the accept of each request in ``indices`` to its first token,
        ``out_tokens[:, 0]`` (see ``VerifyAccept.restrict_to_first_row``).
        ``correct_len`` stays whole: the acceptance estimators read it. Replaces
        ``commit_lens``, ``bonus``, and ``new_seq_lens`` with new tensors: the
        accept's may be views of static graph or ring buffers."""
        # The epilogue committed the uncut accept; both of its paths require
        # that no stage edits the logits, so no custom logit processor runs.
        assert not self.in_graph, "an epilogue accept cannot be cut"
        first_row_only = torch.zeros_like(self.commit_lens, dtype=torch.bool)
        first_row_only.index_fill_(0, indices, True)
        commit_lens = torch.where(first_row_only, 1, self.commit_lens)
        # new_seq_lens is prefix_lens + commit_lens.
        self.new_seq_lens = self.new_seq_lens + (commit_lens - self.commit_lens).to(
            self.new_seq_lens.dtype
        )
        self.commit_lens = commit_lens
        self.bonus = torch.where(
            first_row_only, self.out_tokens[:, 0].to(self.bonus.dtype), self.bonus
        )

    def as_commit(self) -> VerifyAccept:
        """What ``VerifyStep.commit`` takes."""
        return VerifyAccept(tokens=self.out_tokens, accept_lens=self.commit_lens)
