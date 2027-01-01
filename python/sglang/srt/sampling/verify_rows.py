"""How a target verify's rows relate to its drafts, read by the sampling stages."""

from __future__ import annotations

from typing import Optional, Protocol

import msgspec
import torch


class _TreeVerifyInput(Protocol):
    """The fields of an EAGLE or NGRAM verify input that `VerifyRows.tree` reads."""

    draft_token: torch.Tensor
    draft_token_num: int
    positions: Optional[torch.Tensor]
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor
    custom_mask: torch.Tensor


class VerifyRows(msgspec.Struct, frozen=True):
    """Verify row ``b * width + j`` is request b's draft node j.

    A tree carries both its links and its mask; a block carries neither, and its
    row j follows row j - 1. A tensor may be a buffer the target forward fills
    after the bind (DFly drafts its candidates inside the forward), so read the
    tensors only from `VerifyStep.adjust` on. A field the forward rebinds is not
    followed: EAGLE's attention metadata may replace `custom_mask` with a copy
    padded past the real rows, and the watermark reads only the real rows.
    """

    # [bs, width]; column 0 is the request's last committed token.
    draft_tokens: torch.Tensor
    # Each row's position, flat for a tree and [bs, width] for a block; only the
    # watermark reads it.
    positions: Optional[torch.Tensor]
    # [bs, width] tree links, -1 for none; None for a block.
    next_child: Optional[torch.Tensor]
    next_sibling: Optional[torch.Tensor]
    # The tree's attention mask; None for a block.
    custom_mask: Optional[torch.Tensor]
    # `custom_mask` has the FULL_MASK layout, prefix columns included.
    full_mask: bool
    # Chain topology is known from the speculative configuration, without a
    # device-to-host check of the tree links.
    is_chain: bool = False

    @classmethod
    def tree(
        cls, verify_input: _TreeVerifyInput, *, full_mask: bool, is_chain: bool = False
    ) -> VerifyRows:
        return cls(
            draft_tokens=verify_input.draft_token.reshape(
                -1, verify_input.draft_token_num
            ),
            positions=verify_input.positions,
            next_child=verify_input.retrieve_next_token,
            next_sibling=verify_input.retrieve_next_sibling,
            custom_mask=verify_input.custom_mask,
            full_mask=full_mask,
            is_chain=is_chain,
        )

    @classmethod
    def block(
        cls, draft_tokens: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> VerifyRows:
        return cls(
            draft_tokens=draft_tokens,
            positions=positions,
            next_child=None,
            next_sibling=None,
            custom_mask=None,
            full_mask=False,
            is_chain=True,
        )

    @property
    def width(self) -> int:
        return self.draft_tokens.shape[1]

    @property
    def is_block(self) -> bool:
        return self.next_child is None
