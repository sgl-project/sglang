"""The verify tree copied to the host, and the row prefixes derived from it."""

from __future__ import annotations

from typing import List, Tuple

import torch

from sglang.srt.utils.device import async_d2h as _async_d2h


class HostVerifyTree:
    """The verify tree on the host, for the grammar bitmask and the custom logit
    processors' row prefixes (``VerifyStep.build_row_inputs``).

    ``from_device`` starts an async copy, so build it before the target verify
    launch; ``from_host`` is for algorithms that build the tree there (NGRAM).
    """

    def __init__(self, host: Tuple[torch.Tensor, ...], done_event):
        self._host = host
        self._done = done_event

    @classmethod
    def from_device(
        cls,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        draft_token: torch.Tensor,
    ) -> HostVerifyTree:
        tensors = (retrieve_next_token, retrieve_next_sibling, draft_token)
        host = tuple(_async_d2h(t) for t in tensors)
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
        draft_token: torch.Tensor,
    ) -> HostVerifyTree:
        return cls((retrieve_next_token, retrieve_next_sibling, draft_token), None)

    @classmethod
    def from_linear_chain(cls, verify_ids_2d: torch.Tensor) -> HostVerifyTree:
        """Degenerate tree for chain-verify algorithms: node i's only child is i + 1.

        ``verify_ids_2d`` is (bs, chain_len) with column 0 the already-committed
        token, so mask rows line up with the target's logits rows one-for-one.
        Only the ids need a copy; the links are fixed by the shape.
        """
        bs, chain_len = verify_ids_2d.shape
        next_token = torch.full((bs, chain_len), -1, dtype=torch.int64)
        next_token[:, :-1] = torch.arange(1, chain_len, dtype=torch.int64)
        next_sibling = torch.full((bs, chain_len), -1, dtype=torch.int64)
        return cls.from_device(next_token, next_sibling, verify_ids_2d)

    def resolve(self) -> Tuple[torch.Tensor, ...]:
        if self._done is not None:
            self._done.synchronize()
        return self._host


def verify_row_prefixes(
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    draft_tokens: torch.Tensor,
) -> List[List[int]]:
    """Per verify row, the draft tokens on the path from the root to the row's
    node, the root excluded: it is the request's last committed token. A chain's
    row j gets drafts 1..j. The arguments are the (bs, num_draft_tokens) host tree.
    """
    row_prefixes = []
    for next_token, next_sibling, tokens in zip(
        retrieve_next_token.tolist(),
        retrieve_next_sibling.tolist(),
        draft_tokens.tolist(),
    ):
        prefixes = [[] for _ in tokens]
        stack = [0]
        while stack:
            node = stack.pop()
            child = next_token[node]
            while child != -1:
                prefixes[child] = [*prefixes[node], tokens[child]]
                stack.append(child)
                child = next_sibling[child]
        row_prefixes.extend(prefixes)
    return row_prefixes
