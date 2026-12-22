# SPDX-License-Identifier: Apache-2.0
"""Whole-head expert partition shared by checkpoint loading and HCCL."""

import torch
import torch.nn.functional as F


def head_range(heads: int, size: int, rank: int) -> tuple[int, int]:
    if not 0 <= rank < size <= heads:
        raise ValueError(f"Invalid MAGI-2 EP partition: {heads=}, {size=}, {rank=}")
    width, extra = divmod(heads, size)
    start = rank * width + min(rank, extra)
    return start, start + width + int(rank < extra)


def pack_heads(heads: torch.Tensor, size: int) -> torch.Tensor:
    """Pad only the wire layout so HCCL can use equal splits on all peers."""
    tokens, count, dim = heads.shape
    width, extra = divmod(count, size)
    if not extra:
        return heads.reshape(tokens, size, width, dim)
    split = extra * (width + 1)
    first = heads[:, :split].reshape(tokens, extra, width + 1, dim)
    last = heads[:, split:].reshape(tokens, size - extra, width, dim)
    return torch.cat((first, F.pad(last, (0, 0, 0, 1))), dim=1)


def unpack_heads(received: torch.Tensor, count: int) -> torch.Tensor:
    tokens, size, width, dim = received.shape
    extra = count % size
    if not extra:
        return received.reshape(tokens, count * dim)
    return torch.cat(
        (received[:, :extra].flatten(1), received[:, extra:, : width - 1].flatten(1)),
        dim=1,
    )
