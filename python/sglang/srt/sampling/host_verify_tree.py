"""The verify tree copied to the host, and the uncommitted output ids derived
from it."""

from __future__ import annotations

from typing import List, Tuple

import torch

from sglang.srt.utils.device import async_d2h


class HostVerifyTree:
    """The verify tree on the host, for the grammar bitmask and the custom logit
    processors' uncommitted output ids (``VerifyStep.adjust``).

    ``from_device`` starts an async copy, so build it as soon as the ids exist;
    ``from_host`` is for algorithms that build the tree there (NGRAM).
    """

    def __init__(self, host: Tuple[torch.Tensor, ...], done_event):
        self._host = host
        self._done = done_event

    @classmethod
    def from_device(
        cls,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> HostVerifyTree:
        tensors = (retrieve_next_token, retrieve_next_sibling, draft_tokens)
        host = tuple(async_d2h(t) for t in tensors)
        # Sources may be mixed -- an algorithm can synthesize part of the tree on
        # the host -- so the event has to key off whichever one is on device.
        device = next((t.device for t in tensors if t.device.type != "cpu"), None)
        if device is None:
            return cls(host, None)
        done = torch.get_device_module(device).Event()
        done.record()
        return cls(host, done)

    @classmethod
    def from_host(
        cls,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> HostVerifyTree:
        return cls((retrieve_next_token, retrieve_next_sibling, draft_tokens), None)

    @classmethod
    def from_block(
        cls, draft_tokens: torch.Tensor, *, mask_invalid: bool = False
    ) -> HostVerifyTree:
        """Degenerate tree for a block verify: node i's only child is i + 1.

        ``draft_tokens`` is (bs, width) with column 0 the already-committed
        token, so mask rows line up with the target's logits rows one-for-one.
        Dense blocks have fixed host links. Inactive drafts use negative IDs.
        """
        bs, width = draft_tokens.shape
        device = draft_tokens.device if mask_invalid else "cpu"
        next_token = torch.full((bs, width), -1, dtype=torch.int64, device=device)
        next_token[:, :-1] = torch.arange(1, width, dtype=torch.int64, device=device)
        if mask_invalid:
            next_token[:, :-1].masked_fill_(draft_tokens[:, 1:] < 0, -1)
        next_sibling = torch.full((bs, width), -1, dtype=torch.int64)
        return cls.from_device(next_token, next_sibling, draft_tokens)

    def resolve(self) -> Tuple[torch.Tensor, ...]:
        if self._done is not None:
            self._done.synchronize()
        return self._host

    def uncommitted_output_ids(
        self, pending_output_ids: List[List[int]]
    ) -> List[List[int]]:
        """Per verify row, the request's `pending_output_ids`, then the draft path
        from the root (excluded: the last committed token) to the row's node."""
        retrieve_next_token, retrieve_next_sibling, draft_tokens = self.resolve()
        uncommitted_output_ids = []
        for next_token, next_sibling, tokens, pending in zip(
            retrieve_next_token.tolist(),
            retrieve_next_sibling.tolist(),
            draft_tokens.tolist(),
            pending_output_ids,
        ):
            prefixes = [list(pending) for _ in tokens]
            stack = [0]
            while stack:
                node = stack.pop()
                child = next_token[node]
                while child != -1:
                    prefixes[child] = [*prefixes[node], tokens[child]]
                    stack.append(child)
                    child = next_sibling[child]
            uncommitted_output_ids.extend(prefixes)
        return uncommitted_output_ids
