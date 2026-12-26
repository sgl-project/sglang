"""The verify tree copied to the host, and the uncommitted output ids derived
from it."""

from __future__ import annotations

from typing import List, Tuple

import torch

from sglang.srt.utils.device import async_d2h

_LINEAR_CHAIN_LINKS_CACHE: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_linear_chain_links(bs: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    cached = _LINEAR_CHAIN_LINKS_CACHE.get(width)
    if cached is None or cached[0].shape[0] < bs:
        cap = max(bs, 64 if cached is None else int(cached[0].shape[0]) * 2)
        next_token = torch.full((cap, width), -1, dtype=torch.int64, device="cpu")
        if width > 1:
            next_token[:, :-1] = torch.arange(1, width, dtype=torch.int64, device="cpu")
        next_sibling = torch.full((cap, width), -1, dtype=torch.int64, device="cpu")
        cached = (next_token, next_sibling)
        _LINEAR_CHAIN_LINKS_CACHE[width] = cached
    return cached[0][:bs], cached[1][:bs]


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
    def from_block(cls, draft_tokens: torch.Tensor) -> HostVerifyTree:
        """Degenerate tree for a block verify: node i's only child is i + 1.

        ``draft_tokens`` is (bs, width) with column 0 the already-committed
        token, so mask rows line up with the target's logits rows one-for-one.
        Only the tokens need a copy; the links are fixed by the shape.
        """
        bs, width = draft_tokens.shape
        next_token, next_sibling = _get_linear_chain_links(bs, width)
        if draft_tokens.device.type == "cpu":
            return cls((next_token, next_sibling, draft_tokens), None)
        host_tokens = async_d2h(draft_tokens)
        done = torch.get_device_module(draft_tokens.device).Event()
        done.record()
        return cls((next_token, next_sibling, host_tokens), done)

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
