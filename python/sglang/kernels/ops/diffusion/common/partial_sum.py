# SPDX-License-Identifier: Apache-2.0
"""A two-rank row-parallel output left unreduced for the kernel that reads it.

The all-reduce after a row-parallel layer on two ranks leaves, at every
element, the BF16 rounding of the two ranks' partial sums added in fp32. An
epilogue kernel that loads its input through ``load_partial_sum`` with
``HAS_PEER`` set reads both partials and rounds their sum the same way, so it
writes the bytes it would have written after the all-reduce, and the separate
reduce pass and its transfer are gone.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


class PartialSum(NamedTuple):
    """This rank's and the peer's partial sums of a row-parallel layer's output,
    before the all-reduce; ``theirs`` may be mapped from the peer's device. Both
    are contiguous and have the output's shape."""

    mine: torch.Tensor
    theirs: torch.Tensor

    def reduce(self) -> torch.Tensor:
        """The all-reduced output."""
        return self.mine + self.theirs


class PipelinedPartialSum(PartialSum):
    """Two-stage ``PartialSum`` whose first ``split_row`` rows arrive before the tail.

    Allows row-independent epilogue kernels to process ``[:split_row]`` on the
    compute stream while the copy engine finishes pushing ``[split_row:]``.
    Unpacking still yields ``(mine, theirs)`` and ``isinstance(..., PartialSum)``
    stays ``True``; non-pipelined consumers call ``wait_all()`` before reading.
    """

    split_row: int
    wait_first: Callable[[], None]
    wait_rest: Callable[[], None]

    def __new__(
        cls,
        mine: torch.Tensor,
        theirs: torch.Tensor,
        *,
        split_row: int,
        wait_first: Callable[[], None],
        wait_rest: Callable[[], None],
    ):
        self = super().__new__(cls, mine, theirs)
        self.split_row = split_row
        self.wait_first = wait_first
        self.wait_rest = wait_rest
        return self

    def wait_all(self) -> None:
        self.wait_rest()

    def reduce(self) -> torch.Tensor:
        self.wait_all()
        return self.mine + self.theirs


def split_partials(x: "torch.Tensor | PartialSum"):
    """``(mine, theirs)`` for a ``PartialSum``, ``(x, None)`` for a tensor.

    Pure inspection helper (does not wait on ``PipelinedPartialSum``)."""
    if isinstance(x, PartialSum):
        return x.mine, x.theirs
    return x, None


def wait_partials(x: "torch.Tensor | PartialSum") -> None:
    """Ensure all rows of a ``PipelinedPartialSum`` have arrived before reading."""
    if isinstance(x, PipelinedPartialSum):
        x.wait_all()


@triton.jit
def load_partial_sum(ptrs, peer_ptrs, mask, HAS_PEER: tl.constexpr):
    """The value at ``ptrs``; with ``HAS_PEER``, the sum of the partials at
    ``ptrs`` and ``peer_ptrs`` rounded as a two-rank all-reduce leaves it."""
    x = tl.load(ptrs, mask=mask, other=0.0)
    if HAS_PEER:
        y = tl.load(peer_ptrs, mask=mask, other=0.0)
        x = (x.to(tl.float32) + y.to(tl.float32)).to(x.dtype)
    return x
