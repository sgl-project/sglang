# SPDX-License-Identifier: Apache-2.0
"""Row-preserving recursive doubling for small CPU metadata exchanges."""

import torch


def try_recursive_doubling_rows(
    output: torch.Tensor, local_row: torch.Tensor, group: torch.distributed.ProcessGroup
) -> bool:
    """All-gather small integer rows without assuming equal TP/CP metadata.

    Return False without modifying output for unsupported layouts. All ranks
    must select the same protocol and serialize calls on this process group.
    """
    size = group.size()
    if (
        size <= 2
        or size & (size - 1)
        or group.name() != "gloo"
        or local_row.device.type != "cpu"
        or output.device.type != "cpu"
        or local_row.dtype not in (torch.int32, torch.int64)
        or output.dtype != local_row.dtype
        or local_row.ndim != 1
        or local_row.numel() == 0
        or output.numel() != size * local_row.numel()
        or not local_row.is_contiguous()
        or not output.is_contiguous()
        or output.numel() * output.element_size() > 4096
    ):
        return False

    rank = group.rank()
    rows = output.view(size, local_row.numel())
    rows[rank].copy_(local_row)
    block_size = 1
    while block_size < size:
        peer = rank ^ block_size
        # At this point each rank owns the complete aligned block containing
        # itself. Its XOR peer owns the adjacent block of the same size.
        start = rank & ~(block_size - 1)
        peer_start = peer & ~(block_size - 1)
        send_rows = rows[start : start + block_size].view(-1)
        receive_rows = rows[peer_start : peer_start + block_size].view(-1)
        # The regions are disjoint. Finish both operations before extending
        # the block, so an in-flight send is never overwritten by a receive.
        receive = group.recv([receive_rows], peer, 0)
        send = group.send([send_rows], peer, 0)
        receive.wait()
        send.wait()
        block_size *= 2
    return True
